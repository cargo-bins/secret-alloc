//! Allocator adapters that add zero-on-free to memory from anywhere.

use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::{self, NonNull};
use zeroize::Zeroize;

/// Wraps any [`Allocator`] so that every byte it hands out is zeroed before it
/// goes back to `A`.
///
/// - Each block is handed out at exactly the requested length, so a caller
///   never writes into excess capacity that this wrapper would not know to wipe.
/// - `deallocate` zeroes the block first.
/// - `grow` and `shrink` never let `A` move the data, because `A` might leave
///   the old copy unwiped. They allocate a new block, copy, then zero and free
///   the old one.
///
/// This only controls what happens to the bytes. Whether they can be swapped
/// out or end up in a core dump depends on `A`: wrap a [`sys`](crate::sys)
/// allocator, or one built on top of one, for that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ZeroOnDealloc<A>(pub A);

fn wipe(p: NonNull<u8>, len: usize) {
    if len != 0 {
        // SAFETY: callers pass memory of a live block they own.
        unsafe { core::slice::from_raw_parts_mut(p.as_ptr(), len) }.zeroize();
    }
}

impl<A: Allocator> ZeroOnDealloc<A> {
    /// # Safety
    /// As [`Allocator::grow`] / [`Allocator::shrink`]: `ptr` is a live block of
    /// `old`, and `keep <= min(old.size(), new.size())`.
    unsafe fn moved(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
        keep: usize,
        zeroed: bool,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let p = if zeroed {
            self.allocate_zeroed(new)?
        } else {
            self.allocate(new)?
        };
        // SAFETY: distinct live blocks; keep fits both.
        unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), p.cast::<u8>().as_ptr(), keep) };
        // SAFETY: caller's contract.
        unsafe { self.deallocate(ptr, old) };
        Ok(p)
    }
}

// SAFETY: blocks come from `A` and stay valid until they are given back to it;
// the wrapper only narrows the returned length and adds zeroing.
unsafe impl<A: Allocator> Allocator for ZeroOnDealloc<A> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let p = self.0.allocate(layout)?;
        Ok(NonNull::slice_from_raw_parts(p.cast(), layout.size()))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let p = self.0.allocate_zeroed(layout)?;
        Ok(NonNull::slice_from_raw_parts(p.cast(), layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // We handed out exactly layout.size() bytes, so that is all that was used.
        wipe(ptr, layout.size());
        // SAFETY: caller's contract.
        unsafe { self.0.deallocate(ptr, layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract; old.size() <= new.size().
        unsafe { self.moved(ptr, old, new, old.size(), false) }
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: as in grow.
        unsafe { self.moved(ptr, old, new, old.size(), true) }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract; new.size() <= old.size().
        unsafe { self.moved(ptr, old, new, new.size(), false) }
    }
}
