//! OS page allocators: one type per mechanism, plus [`Best`] on top of them.
//!
//! Every allocation is its own mapping, rounded up to whole pages, with a
//! `PROT_NONE` guard page on each side and spare address space after it, so
//! that it can grow in place by committing more (no copy). It is zeroed before it is unmapped,
//! and its tail is zeroed when it shrinks. These are page-granular: use them
//! for large buffers, or as the memory under a pooling strategy such as
//! [`SecretAlloc`](crate::SecretAlloc).
//!
//! Live mappings are recorded in a process-wide table, so that a fork child
//! (which does not inherit them: `MADV_DONTFORK`) fences their addresses off
//! and treats freeing them as a no-op, as the pools do.
//!
//! Limits:
//! - Each live [`MemfdSecret`] (or `memfd_secret`-backed [`Best`]) allocation
//!   keeps its own file descriptor open so that it can grow, so about a
//!   thousand of them reach the usual `RLIMIT_NOFILE` soft limit of 1024. Then
//!   `MemfdSecret` fails and `Best` falls back to `mlock`. Use a
//!   [`Heap`](crate::Heap) for many small allocations.
//! - On Windows a process can only lock about its minimum working set
//!   (roughly 200 KiB by default), so [`VirtualLock`] fails after a few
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
    dead: Vec<Mapping>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    live: Vec::new(),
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

    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(crate) fn reset_after_fork(&mut self) {
        for m in &mut self.live {
            m.tombstone();
        }
        // Capacity was reserved in `map`.
        self.dead.append(&mut self.live);
    }

    fn map(&mut self, len: usize, kind: BackingKind) -> Result<NonNull<u8>, AllocError> {
        crate::fork::register();
        if !crate::fork::registered() {
            return Err(AllocError);
        }
        self.live.try_reserve(1).map_err(|_| AllocError)?;
        let dead_needed = self.live.len() + 1;
        self.dead.try_reserve(dead_needed).map_err(|_| AllocError)?;
        // Under the lock, so a fork cannot happen between mapping and recording.
        let m = Mapping::new(len, reserve_for(len), kind, true).map_err(|e| {
            if kind == BackingKind::MemfdSecret
                && (e.kind() == std::io::ErrorKind::Unsupported
                    || e.raw_os_error() == Some(libc::EPERM))
            {
                MEMFD_UNSUPPORTED.store(true, Ordering::Relaxed);
            }
            AllocError
        })?;
        let base = m.base;
        let addr = base.addr().get();
        if self
            .dead
            .iter()
            .any(|d| m.overlaps(d.base.addr().get(), d.len))
        {
            // A failed tombstone let the kernel reuse an inherited address.
            // SAFETY: just mapped, nothing uses it.
            unsafe { m.unmap() };
            return Err(AllocError);
        }
        let at = self.find(addr).unwrap_err();
        self.live.insert(at, m);
        Ok(base)
    }

    /// Zero and unmap the live mapping at `addr`. Unknown addresses (inherited
    /// from before a fork, or not ours) are ignored: dealloc must not panic.
    fn unmap(&mut self, addr: usize) {
        if let Ok(i) = self.find(addr) {
            let m = self.live.remove(i);
            wipe(m.base.as_ptr(), m.len);
            // SAFETY: the caller gave the allocation back; nothing uses it.
            unsafe { m.unmap() };
        }
    }

    fn len_of(&self, addr: usize) -> Option<usize> {
        self.find(addr).ok().map(|i| self.live[i].len)
    }

    /// Make the mapping at `addr` at least `want` bytes long in place, by
    /// committing more of its reservation. Returns the new length.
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
    let mut reg = registry();
    for &kind in kinds {
        if kind == BackingKind::MemfdSecret && MEMFD_UNSUPPORTED.load(Ordering::Relaxed) {
            continue;
        }
        if let Ok(p) = reg.map(len, kind) {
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
        registry().unmap(ptr.addr().get());
    }
}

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
    };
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
