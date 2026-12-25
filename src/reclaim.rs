//! An allocator that exists only while it has live blocks.

use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::NonNull;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// An allocator that can tell when none of its blocks is live, so that
/// [`Reclaim`] can drop it.
///
/// # Safety
/// `is_idle` returning `true` means that no block this allocator handed out
/// is live: dropping it then invalidates nothing a caller still uses.
///
/// Blocks a fork child lost (memory the child does not have) need not count
/// as live. If they don't, a free or resize of such a block can later reach a
/// newer allocator built by the same [`Reclaim`], or none: the allocator must
/// then tolerate being handed a block it does not know (as `SizeClass` does,
/// by ignoring it).
pub unsafe trait Idle: Allocator {
    fn is_idle(&self) -> bool;
}

// SAFETY: `ZeroOnDealloc` hands out exactly `A`'s blocks.
unsafe impl<A: Idle> Idle for crate::wrap::ZeroOnDealloc<A> {
    fn is_idle(&self) -> bool {
        self.0.is_idle()
    }
}

/// Creates the allocator `A` (with `make`) on the first allocation, and drops
/// it, returning its memory, once it has no live block.
///
/// Wrap an allocator that keeps all its memory, such as a
/// [`SizeClass`](crate::SizeClass), to give that memory back between uses.
/// For a heap over [`sys::MemfdSecret`](crate::sys::MemfdSecret) that matters
/// beyond memory use: a `memfd_secret` file blocks hibernation for as long as
/// it exists. The process-wide pools behind
/// [`SecretAlloc`](crate::SecretAlloc) and every
/// [`SecretHeap`](crate::SecretHeap) are wrapped like this (a heap with
/// [`keep_memory`](crate::HeapConfig::keep_memory) is pinned from the start).
///
/// Zero-sized blocks never reach `A`. Freeing a block that is not live (a
/// double free) is left to `A`, or ignored when there is no `A`.
///
/// # Cost
///
/// Every call takes this wrapper's lock, on top of whatever `A` does.
/// Creating and dropping `A` happen under it too, so a program that keeps
/// allocating and freeing a lone block pays for both every time. A lone
/// 32-byte allocation and free through the process-wide pools (release
/// build, Linux 6.18):
///
/// | backing | kept heap | `Reclaim` |
/// |---|---|---|
/// | `memfd_secret` | 72 ns | ~280 µs |
/// | `mlock` | 60 ns | ~18 µs |
/// | plain | 68 ns | ~21 µs |
///
/// With another block live it costs about the same as a kept heap. Keep one
/// block alive across a burst, or [`pin`](Reclaim::pin) the allocator, where
/// that matters.
///
/// # Rules
///
/// - `make` must not panic or use this allocator.
/// - `A` runs under this lock, including any callback of its own: those must
///   not use this allocator either.
/// - A `Reclaim` in use by another thread while forking leaves its lock held
///   in the child, which then deadlocks on it (with the `fork` feature, the
///   handlers take the process-wide pools' locks across fork).
pub struct Reclaim<A, F = fn() -> A> {
    make: F,
    state: Mutex<State<A>>,
}

pub(crate) struct State<A> {
    pub(crate) inner: Option<A>,
    /// Set by [`Reclaim::pin`]: keep `inner` for good.
    pinned: bool,
}

impl<A, F> Reclaim<A, F> {
    #[cfg_attr(not(feature = "unstable"), allow(dead_code))]
    pub const fn new(make: F) -> Self {
        Self::with_pinned(make, false)
    }

    /// `pinned`: keep the allocator from its creation on.
    pub(crate) const fn with_pinned(make: F, pinned: bool) -> Self {
        Reclaim {
            make,
            state: Mutex::new(State {
                inner: None,
                pinned,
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
}

impl<A: Idle> State<A> {
    fn release_if_idle(&mut self) {
        if !self.pinned && self.inner.as_ref().is_some_and(A::is_idle) {
            self.inner = None;
        }
    }
}

impl<A: Idle, F: Fn() -> A> Reclaim<A, F> {
    /// Create the allocator if there is none and run `f` on it. If `f`
    /// succeeds, keep the allocator from then on, even when it is idle.
    #[cfg_attr(not(feature = "unstable"), allow(dead_code))]
    pub fn pin<R, E>(&self, f: impl FnOnce(&A) -> Result<R, E>) -> Result<R, E> {
        let mut s = self.lock();
        let r = f(s.inner.get_or_insert_with(&self.make));
        match r {
            Ok(_) => s.pinned = true,
            Err(_) => s.release_if_idle(),
        }
        r
    }

    /// Create the allocator if there is none and run `f` on it. If `f`
    /// fails, an idle allocator is dropped again; otherwise it stays until a
    /// free leaves it idle.
    pub(crate) fn with_created<R, E>(&self, f: impl FnOnce(&A) -> Result<R, E>) -> Result<R, E> {
        let mut s = self.lock();
        let r = f(s.inner.get_or_insert_with(&self.make));
        if r.is_err() {
            s.release_if_idle();
        }
        r
    }

    fn new_block(
        &self,
        layout: Layout,
        f: impl FnOnce(&A) -> Result<NonNull<[u8]>, AllocError>,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0));
        }
        let mut s = self.lock();
        let r = f(s.inner.get_or_insert_with(&self.make));
        if r.is_err() {
            // Do not keep a fresh allocator that could not serve anything.
            s.release_if_idle();
        }
        r
    }

    /// A call on a live block: there must be an allocator.
    fn with_live<R>(&self, f: impl FnOnce(&A) -> Result<R, AllocError>) -> Result<R, AllocError> {
        f(self.lock().inner.as_ref().ok_or(AllocError)?)
    }
}

// SAFETY: blocks come from `A`, which is only dropped once it is idle, and
// every call on a live block reaches the `A` that handed it out (blocks lost
// in a fork child aside, see `Idle`). Zero-sized blocks are dangling and need
// no allocator.
unsafe impl<A: Idle, F: Fn() -> A> Allocator for Reclaim<A, F> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.new_block(layout, |a| a.allocate(layout))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.new_block(layout, |a| a.allocate_zeroed(layout))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let mut s = self.lock();
        // None: a double free after the last block went; nothing to do.
        if let Some(a) = s.inner.as_ref() {
            // SAFETY: forwarded from our caller.
            unsafe { a.deallocate(ptr, layout) };
            s.release_if_idle();
        }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            return self.allocate(new);
        }
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.grow(ptr, old, new) })
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            return self.allocate_zeroed(new);
        }
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.grow_zeroed(ptr, old, new) })
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if new.size() == 0 {
            // SAFETY: forwarded from our caller.
            unsafe { self.deallocate(ptr, old) };
            return Ok(NonNull::slice_from_raw_parts(new.dangling_ptr(), 0));
        }
        // SAFETY: forwarded from our caller.
        self.with_live(|a| unsafe { a.shrink(ptr, old, new) })
    }
}

impl<A: core::fmt::Debug, F> core::fmt::Debug for Reclaim<A, F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = self.lock();
        f.debug_struct("Reclaim")
            .field("inner", &s.inner)
            .field("pinned", &s.pinned)
            .finish_non_exhaustive()
    }
}
