//! OS page allocators: one type per mechanism, plus [`Best`] on top of them.
//!
//! Every allocation is its own mapping, rounded up to whole pages, with a
//! `PROT_NONE` guard page on each side and spare address space after it, so
//! that it can grow in place by committing more (no copy). It is zeroed before it is unmapped,
//! and its tail is zeroed when it shrinks. These are page-granular: use them
//! for large buffers, or as the memory under a pooling strategy such as
//! [`SecretAlloc`](crate::SecretAlloc).
//!
//! Live mappings are recorded in a process-wide table. A fork child does not
//! inherit them (`MADV_DONTFORK`); with the `fork` feature it fences their
//! addresses off and treats freeing them as a no-op, as the pools do.
//!
//! Limits:
//! - Each live [`MemfdSecret`] (or `memfd_secret`-backed [`Best`]) allocation
//!   keeps its own file descriptor open so that it can grow, so about a
//!   thousand of them reach the usual `RLIMIT_NOFILE` soft limit of 1024. Then
//!   `MemfdSecret` fails and `Best` falls back to `mlock`. Use a
//!   [`SizeClass`](crate::SizeClass) for many small allocations.
//! - On Windows a process can only lock about its minimum working set
//!   (roughly 200 KiB by default), so `VirtualLock` fails after a few
//!   allocations unless the application raises it with
//!   `SetProcessWorkingSetSize`. This crate does not change it for you.

use crate::backing::{BackingKind, Mapping, page_size};
use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use zeroize::Zeroize;

pub(crate) struct Registry {
    /// Sorted by base address.
    live: Vec<Mapping>,
    /// Inherited from before a fork; capacity for every live mapping is
    /// reserved up front so the fork child never allocates.
    #[cfg(feature = "fork")]
    dead: Vec<Mapping>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    live: Vec::new(),
    #[cfg(feature = "fork")]
    dead: Vec::new(),
});

pub(crate) fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Registry {
    fn find(&self, addr: usize) -> Result<usize, usize> {
        self.live
            .binary_search_by_key(&addr, |m| m.base.addr().get())
    }

    #[cfg(feature = "fork")]
    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(crate) fn reset_after_fork(&mut self) {
        for m in &mut self.live {
            m.tombstone();
        }
        // Capacity was reserved in `map`.
        self.dead.append(&mut self.live);
    }

    /// Record a new mapping; on failure it is unmapped again.
    fn insert(&mut self, m: Mapping) -> Result<NonNull<u8>, AllocError> {
        let base = m.base;
        let addr = base.addr().get();
        #[cfg(feature = "fork")]
        let fork_ok = {
            let dead_needed = self.live.len() + 1;
            // A failed tombstone could let the kernel reuse an inherited
            // address.
            self.dead.try_reserve(dead_needed).is_ok()
                && !self
                    .dead
                    .iter()
                    .any(|d| m.overlaps(d.base.addr().get(), d.len))
        };
        #[cfg(not(feature = "fork"))]
        let fork_ok = true;
        if self.live.try_reserve(1).is_err() || !fork_ok {
            // SAFETY: just mapped, nothing uses it.
            unsafe { m.unmap() };
            return Err(AllocError);
        }
        let Err(at) = self.find(addr) else {
            // A stale record at this address: only in a fork child without
            // the `fork` feature, which must not allocate.
            // SAFETY: just mapped, nothing uses it.
            unsafe { m.unmap() };
            return Err(AllocError);
        };
        self.live.insert(at, m);
        Ok(base)
    }

    fn remove(&mut self, addr: usize) -> Option<Mapping> {
        self.find(addr).ok().map(|i| self.live.remove(i))
    }

    fn len_of(&self, addr: usize) -> Option<usize> {
        self.find(addr).ok().map(|i| self.live[i].len)
    }

    /// Make the mapping at `addr` at least `want` bytes long in place, by
    /// committing more of its reservation. Returns the new length.
    ///
    /// This commits (and for `memfd_secret`, prefaults) under the registry
    /// lock, so a large in-place grow holds up every other sys allocation,
    /// free and (with the `fork` feature) fork meanwhile. Moving it out would need care with `len`
    /// against a concurrent fork's tombstone.
    fn extend(&mut self, addr: usize, want: usize) -> Option<usize> {
        let i = self.find(addr).ok()?;
        let m = &mut self.live[i];
        if want > m.len {
            let add = (want - m.len).checked_next_multiple_of(page_size())?;
            m.grow(add).ok()?;
        }
        Some(m.len)
    }
}

static MEMFD_UNSUPPORTED: AtomicBool = AtomicBool::new(false);

/// Map outside the registry lock: no pointer into the mapping exists before
/// it is recorded, and its pages are `MADV_DONTFORK` before they are
/// writable, so a fork in between has nothing to fence.
fn map(
    len: usize,
    reserve: usize,
    kind: BackingKind,
    guard: bool,
) -> Result<NonNull<u8>, AllocError> {
    #[cfg(feature = "fork")]
    {
        crate::fork::register();
        if !crate::fork::registered() {
            return Err(AllocError);
        }
    }
    let m = Mapping::new(len, reserve.max(len), kind, guard).map_err(|e| {
        if kind == BackingKind::MemfdSecret
            && (e.kind() == std::io::ErrorKind::Unsupported
                || e.raw_os_error() == Some(libc::EPERM))
        {
            MEMFD_UNSUPPORTED.store(true, Ordering::Relaxed);
        }
        AllocError
    })?;
    registry().insert(m)
}

/// Address space reserved for an allocation of `len` bytes, so that it can
/// grow in place: four times the size (at least 1 MiB) on 64-bit targets,
/// where unused address space costs nothing; exactly `len` elsewhere.
fn reserve_for(len: usize) -> usize {
    if usize::BITS >= 64 && !cfg!(miri) {
        len.saturating_mul(4)
            .max(1 << 20)
            .next_multiple_of(page_size())
    } else {
        len
    }
}

fn wipe(p: *mut u8, len: usize) {
    if len != 0 {
        // SAFETY: callers pass a range inside a live mapping that nobody uses.
        unsafe { core::slice::from_raw_parts_mut(p, len) }.zeroize();
    }
}

fn dangling(layout: Layout) -> NonNull<[u8]> {
    NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0)
}

/// Map a new allocation from the first of `kinds` that works.
fn allocate(kinds: &[BackingKind], layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    allocate_with(kinds, layout, None, true)
}

/// Like [`allocate`], reserving `reserve` bytes of address space (default:
/// [`reserve_for`]) to grow into, with or without guard pages.
fn allocate_with(
    kinds: &[BackingKind],
    layout: Layout,
    reserve: Option<usize>,
    guard: bool,
) -> Result<NonNull<[u8]>, AllocError> {
    if layout.size() == 0 {
        return Ok(dangling(layout));
    }
    let page = page_size();
    if layout.align() > page {
        return Err(AllocError);
    }
    let len = layout
        .size()
        .checked_next_multiple_of(page)
        .ok_or(AllocError)?;
    let reserve = match reserve {
        Some(r) => r.checked_next_multiple_of(page).ok_or(AllocError)?,
        None => reserve_for(len),
    };
    for &kind in kinds {
        if kind == BackingKind::MemfdSecret && MEMFD_UNSUPPORTED.load(Ordering::Relaxed) {
            continue;
        }
        if let Ok(p) = map(len, reserve, kind, guard) {
            // Fresh mappings are zero.
            return Ok(NonNull::slice_from_raw_parts(p, len));
        }
    }
    Err(AllocError)
}

/// # Safety
/// As [`Allocator::deallocate`].
unsafe fn deallocate(ptr: NonNull<u8>, layout: Layout) {
    if layout.size() != 0 {
        // Unknown addresses (inherited from before a fork, or not ours) are
        // ignored: dealloc must not panic. Wipe and unmap outside the lock.
        let m = registry().remove(ptr.addr().get());
        if let Some(m) = m {
            wipe(m.base.as_ptr(), m.len);
            // SAFETY: the caller gave the allocation back; nothing uses it.
            unsafe { m.unmap() };
        }
    }
}

/// Grow the allocation at `ptr` to at least `new.size()` bytes without moving
/// it; returns its new length.
fn grow_in_place(ptr: NonNull<u8>, old: Layout, new: Layout) -> Result<usize, AllocError> {
    if old.size() == 0 || !ptr.addr().get().is_multiple_of(new.align()) {
        return Err(AllocError);
    }
    registry()
        .extend(ptr.addr().get(), new.size())
        .ok_or(AllocError)
}

/// Memory for a pooling allocator such as [`SizeClass`](crate::SizeClass): an
/// [`Allocator`] that can also grow a block without moving it and say how its
/// blocks are backed. Every method has a default, so any allocator can be a
/// source with an empty `unsafe impl` (its blocks then never grow in place).
///
/// # Safety
/// - `allocate_growable` returns zeroed memory, like `allocate_zeroed`.
/// - `grow_in_place` returning `Ok(len)` means the block at `ptr` is now
///   `len >= new.size()` bytes long at the same address, the bytes past the
///   length last returned for this block are zero, and its layout for
///   `deallocate` is `len` bytes with `new.align()`.
/// - `inherited_by_fork_children` returning `true` means a fork child can
///   still use and free this allocator's blocks (a wrapper over a `sys`
///   allocator must return `false`).
/// - `wipes_on_deallocate` returning `true` means `deallocate` zeroes the
///   whole block.
pub unsafe trait Source: Allocator {
    /// A zeroed block of at least `layout.size()` bytes that can later grow in
    /// place up to about `reserve` bytes.
    fn allocate_growable(
        &self,
        layout: Layout,
        reserve: usize,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let _ = reserve;
        self.allocate_zeroed(layout)
    }

    /// Grow the block at `ptr` from `old` to at least `new` without moving it.
    ///
    /// # Safety
    /// As [`Allocator::grow`]: `ptr` is a live block of this allocator with
    /// layout `old`, and `new.size() >= old.size()`.
    unsafe fn grow_in_place(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<usize, AllocError> {
        let _ = (ptr, old, new);
        Err(AllocError)
    }

    /// Mechanisms tried for a new block, strongest first (empty if unknown).
    fn backings(&self) -> &[BackingKind] {
        &[]
    }

    /// Whether a fork child can still use this allocator's blocks, as with
    /// ordinary heap memory. If not, a heap over it forgets its memory in a
    /// fork child; if so, it keeps using it there.
    fn inherited_by_fork_children(&self) -> bool {
        true
    }

    /// Whether `deallocate` zeroes the block itself, so a heap over it need
    /// not wipe it first.
    fn wipes_on_deallocate(&self) -> bool {
        false
    }

    /// How the live block at `ptr` is backed, if known.
    fn backing_of(&self, ptr: NonNull<u8>) -> Option<BackingKind> {
        let _ = ptr;
        None
    }
}

// SAFETY: forwards to `A`.
unsafe impl<A: Source + ?Sized> Source for &A {
    fn allocate_growable(
        &self,
        layout: Layout,
        reserve: usize,
    ) -> Result<NonNull<[u8]>, AllocError> {
        (**self).allocate_growable(layout, reserve)
    }
    unsafe fn grow_in_place(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<usize, AllocError> {
        unsafe { (**self).grow_in_place(ptr, old, new) }
    }
    fn backings(&self) -> &[BackingKind] {
        (**self).backings()
    }
    fn backing_of(&self, ptr: NonNull<u8>) -> Option<BackingKind> {
        (**self).backing_of(ptr)
    }
    fn inherited_by_fork_children(&self) -> bool {
        (**self).inherited_by_fork_children()
    }
    fn wipes_on_deallocate(&self) -> bool {
        (**self).wipes_on_deallocate()
    }
}

// SAFETY: defaults only.
unsafe impl Source for std::alloc::Global {}
// SAFETY: defaults only.
unsafe impl Source for std::alloc::System {}

/// # Safety
/// As [`Allocator::grow`].
unsafe fn grow(
    kinds: &[BackingKind],
    ptr: NonNull<u8>,
    old: Layout,
    new: Layout,
    zeroed: bool,
) -> Result<NonNull<[u8]>, AllocError> {
    // In place: within the committed part, or by committing more of the
    // reservation (zero, and no copy left behind).
    if old.size() != 0
        && ptr.addr().get().is_multiple_of(new.align())
        && let Some(len) = registry().extend(ptr.addr().get(), new.size())
    {
        if zeroed {
            // The caller may have used the excess we handed out.
            // SAFETY: inside the mapping.
            wipe(
                unsafe { ptr.as_ptr().add(old.size()) },
                new.size() - old.size(),
            );
        }
        return Ok(NonNull::slice_from_raw_parts(ptr, len));
    }
    // A fresh mapping is zero past old.size(), so grow_zeroed needs nothing more.
    let p = allocate(kinds, new)?;
    // SAFETY: distinct allocations; old.size() <= new.size().
    unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), p.cast::<u8>().as_ptr(), old.size()) };
    // SAFETY: caller's contract; the old copy is zeroed before it is unmapped.
    unsafe { deallocate(ptr, old) };
    Ok(p)
}

/// # Safety
/// As [`Allocator::shrink`].
unsafe fn shrink(
    kinds: &[BackingKind],
    ptr: NonNull<u8>,
    old: Layout,
    new: Layout,
) -> Result<NonNull<[u8]>, AllocError> {
    if new.size() == 0 {
        // SAFETY: caller's contract.
        unsafe { deallocate(ptr, old) };
        return Ok(dangling(new));
    }
    if !ptr.addr().get().is_multiple_of(new.align()) {
        let p = allocate(kinds, new)?;
        // SAFETY: distinct allocations; new.size() <= old.size().
        unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), p.cast::<u8>().as_ptr(), new.size()) };
        // SAFETY: caller's contract.
        unsafe { deallocate(ptr, old) };
        return Ok(p);
    }
    let len = registry().len_of(ptr.addr().get()).ok_or(AllocError)?;
    // SAFETY: inside the mapping; the caller no longer uses the tail.
    wipe(unsafe { ptr.as_ptr().add(new.size()) }, len - new.size());
    Ok(NonNull::slice_from_raw_parts(ptr, len))
}

macro_rules! sys_allocator {
    ($(#[$m:meta])* $name:ident, $kinds:expr) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $name;

        $(#[$m])*
        impl $name {
            const KINDS: &[BackingKind] = $kinds;
        }

        // SAFETY: every mapping stays valid until it is deallocated, and all
        // operations go through the shared registry, so copies of the handle
        // are interchangeable.
        $(#[$m])*
        unsafe impl Allocator for $name {
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                allocate(Self::KINDS, layout)
            }
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                unsafe { deallocate(ptr, layout) }
            }
            unsafe fn grow(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                unsafe { grow(Self::KINDS, ptr, old, new, false) }
            }
            unsafe fn grow_zeroed(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                unsafe { grow(Self::KINDS, ptr, old, new, true) }
            }
            unsafe fn shrink(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                unsafe { shrink(Self::KINDS, ptr, old, new) }
            }
        }

        // SAFETY: fresh mappings and newly committed pages are zero.
        $(#[$m])*
        unsafe impl Source for $name {
            fn allocate_growable(
                &self,
                layout: Layout,
                reserve: usize,
            ) -> Result<NonNull<[u8]>, AllocError> {
                allocate_with(Self::KINDS, layout, Some(reserve), true)
            }
            unsafe fn grow_in_place(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<usize, AllocError> {
                grow_in_place(ptr, old, new)
            }
            fn backings(&self) -> &[BackingKind] {
                Self::KINDS
            }
            fn backing_of(&self, ptr: NonNull<u8>) -> Option<BackingKind> {
                backing_of(ptr)
            }
            fn inherited_by_fork_children(&self) -> bool {
                false
            }
            fn wipes_on_deallocate(&self) -> bool {
                true
            }
        }
    };
}

/// The mechanisms of a heap or process-wide pool, chosen at run time from its
/// [`HeapConfig`](crate::HeapConfig).
#[derive(Debug)]
pub(crate) struct Kinds {
    pub(crate) kinds: Vec<BackingKind>,
    pub(crate) guard: bool,
    /// Test-only: the kinds that do not fail as if unsupported.
    #[cfg(test)]
    pub(crate) working: Vec<BackingKind>,
}

impl Kinds {
    fn usable(&self) -> &[BackingKind] {
        #[cfg(test)]
        return &self.working;
        #[cfg(not(test))]
        &self.kinds
    }
}

// SAFETY: as the sys allocators.
unsafe impl Allocator for Kinds {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        allocate_with(self.usable(), layout, None, self.guard)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { deallocate(ptr, layout) }
    }
}

// SAFETY: as the sys allocators.
unsafe impl Source for Kinds {
    fn allocate_growable(
        &self,
        layout: Layout,
        reserve: usize,
    ) -> Result<NonNull<[u8]>, AllocError> {
        allocate_with(self.usable(), layout, Some(reserve), self.guard)
    }
    unsafe fn grow_in_place(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<usize, AllocError> {
        #[cfg(test)]
        if backing_of(ptr).is_some_and(|k| !self.working.contains(&k)) {
            return Err(AllocError);
        }
        grow_in_place(ptr, old, new)
    }
    fn backings(&self) -> &[BackingKind] {
        &self.kinds
    }
    fn backing_of(&self, ptr: NonNull<u8>) -> Option<BackingKind> {
        backing_of(ptr)
    }
    fn inherited_by_fork_children(&self) -> bool {
        false
    }
    fn wipes_on_deallocate(&self) -> bool {
        true
    }
}

sys_allocator! {
    /// Linux `memfd_secret`: pages removed from the kernel direct map, never swapped.
    #[cfg(target_os = "linux")]
    MemfdSecret, &[BackingKind::MemfdSecret]
}
sys_allocator! {
    /// Anonymous pages locked with `mlock`, kept out of fork children and,
    /// where the OS allows, out of core dumps.
    #[cfg(unix)]
    Mlock, &[BackingKind::Mlocked]
}
sys_allocator! {
    /// Pages locked into the working set with `VirtualLock`. Limited by the
    /// process's minimum working set size, about 200 KiB by default: raise it
    /// with `SetProcessWorkingSetSize` before locking more.
    #[cfg(windows)]
    VirtualLock, &[BackingKind::Mlocked]
}
sys_allocator! {
    /// Ordinary pages: zeroed on free and excluded from core dumps where the
    /// OS allows, but they may be swapped out.
    Plain, &[BackingKind::Plain]
}
sys_allocator! {
    /// The strongest mechanism that works, for each allocation: `memfd_secret`,
    /// then `mlock` / `VirtualLock`. Never plain pages; use [`BestOrPlain`] to allow them.
    Best, &[BackingKind::MemfdSecret, BackingKind::Mlocked]
}
sys_allocator! {
    /// Like [`Best`], but falls back to plain pages as a last resort.
    BestOrPlain, &[BackingKind::MemfdSecret, BackingKind::Mlocked, BackingKind::Plain]
}

/// Which mechanism backs the live sys allocation at `ptr`.
pub fn backing_of(ptr: NonNull<u8>) -> Option<BackingKind> {
    let reg = registry();
    reg.find(ptr.addr().get()).ok().map(|i| reg.live[i].kind)
}
