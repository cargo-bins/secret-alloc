//! An allocator that exists only while it has live blocks.

use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::NonNull;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Creates the allocator `A` (with `make`) on the first allocation, and drops
/// it, returning its memory, once the last block is freed.
///
/// Wrap an allocator that keeps all its memory, such as a
/// [`SizeClass`](crate::SizeClass), to give that memory back between uses. For a heap over
/// [`sys::MemfdSecret`](crate::sys::MemfdSecret) that matters beyond memory
/// use: a `memfd_secret` file blocks hibernation for as long as it exists.
/// The process-wide pools behind [`SecretAlloc`](crate::SecretAlloc) are
/// wrapped like this unless [`PoolConfig::reserve_bytes`](crate::PoolConfig)
/// asks for memory up front.
///
/// Every call takes this wrapper's lock, on top of whatever `A` does. Creating
/// and dropping `A` happen under that lock too, so a program that keeps
/// allocating and freeing a single block pays for both every time.
pub struct Reclaim<A, F = fn() -> A> {
    make: F,
    state: Mutex<State<A>>,
}

pub(crate) struct State<A> {
    pub(crate) inner: Option<A>,
    /// Blocks handed out by `inner` and not freed yet.
    live: usize,
    /// Set by [`Reclaim::pin`]: keep `inner` for good.
    pinned: bool,
}

impl<A, F> Reclaim<A, F> {
    pub const fn new(make: F) -> Self {
        Reclaim {
            make,
            state: Mutex::new(State {
                inner: None,
                live: 0,
                pinned: false,
            }),
        }
    }

    /// Never panics on poison: an allocator must not unwind.
    pub(crate) fn lock(&self) -> MutexGuard<'_, State<A>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `f` on the current allocator, if there is one.
    pub fn inspect<R>(&self, f: impl FnOnce(Option<&A>) -> R) -> R {
        f(self.lock().inner.as_ref())
    }

    /// Number of blocks handed out and not freed yet.
    pub fn live(&self) -> usize {
        self.lock().live
    }
}

impl<A, F: Fn() -> A> Reclaim<A, F> {
    /// Create the allocator if there is none, run `f` on it, and keep it from
    /// then on, even with no live blocks.
    pub fn pin<R>(&self, f: impl FnOnce(&A) -> R) -> R {
        let mut s = self.lock();
        s.pinned = true;
        f(s.inner.get_or_insert_with(&self.make))
    }
}

impl<A> State<A> {
    fn release_if_unused(&mut self) {
        if self.live == 0 && !self.pinned {
            self.inner = None;
        }
    }
}

impl<A: Allocator, F: Fn() -> A> Reclaim<A, F> {
    fn new_block(
        &self,
        f: impl FnOnce(&A) -> Result<NonNull<[u8]>, AllocError>,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let mut s = self.lock();
        let r = f(s.inner.get_or_insert_with(&self.make));
        match r {
            Ok(_) => s.live += 1,
            // Do not keep a fresh allocator that could not serve anything.
            Err(_) => s.release_if_unused(),
        }
        r
    }

    fn with_live<R>(&self, f: impl FnOnce(&A) -> R) -> R {
        let s = self.lock();
        f(s.inner.as_ref().expect("a live block implies an allocator"))
    }
}

// SAFETY: blocks come from `A`, which is only dropped once none is live, and
// every call reaches the `A` that handed the block out.
unsafe impl<A: Allocator, F: Fn() -> A> Allocator for Reclaim<A, F> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.new_block(|a| a.allocate(layout))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.new_block(|a| a.allocate_zeroed(layout))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        let mut s = self.lock();
        let a = s.inner.as_ref().expect("a live block implies an allocator");
        // SAFETY: forwarded from our caller.
        unsafe { a.deallocate(ptr, layout) };
        s.live -= 1;
        s.release_if_unused();
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.grow(ptr, old, new) })
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.grow_zeroed(ptr, old, new) })
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.shrink(ptr, old, new) })
    }
}

impl<A: core::fmt::Debug, F> core::fmt::Debug for Reclaim<A, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.lock();
        f.debug_struct("Reclaim")
            .field("inner", &s.inner)
            .field("live", &s.live)
            .field("pinned", &s.pinned)
            .finish_non_exhaustive()
    }
}
