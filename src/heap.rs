//! [`Heap`]: secret memory regions (or a fixed buffer) plus a pluggable
//! [`Strategy`]. The heap owns the memory, the lock, fork handling and every
//! byte of zeroing; the strategy only decides where blocks go.

use crate::backing::{BackingKind, Mapping, default_region_bytes};
use crate::strategy::{Fail, SizeClass, Strategy};
use crate::{Backend, PoolConfig, PoolStats};
use core::alloc::{AllocError, Allocator, Layout};
use core::mem::ManuallyDrop;
use core::ptr::{self, NonNull};
use std::sync::{Mutex, MutexGuard, PoisonError};
use zeroize::Zeroize;

/// Default growth step when a strategy needs more memory.
const DEFAULT_CHUNK: usize = 64 * 1024;

/// An [`Allocator`] over secret memory, laid out by strategy `S`.
///
/// Memory comes from one contiguous reservation per region, committed from its
/// start as needed: the newest region grows in place, so large blocks stay
/// contiguous and a block at its end can grow without a copy. A new region is
/// only mapped when the newest one cannot grow (reservation used up, or the
/// backing failed); each region uses the strongest backing that works.
///
/// The heap hands out exactly the requested length, zeroes every block before
/// the strategy sees it again, wipes the tail of an in-place shrink, and falls
/// back to allocate + copy + wipe when a strategy cannot resize in place.
///
/// After `fork`, the child cannot use the parent's regions (they are not
/// inherited), and the fork handlers close every region's `memfd_secret` file
/// in the child. The process-wide pools behind [`SecretAlloc`](crate::SecretAlloc)
/// are reset by the fork handlers too. Any other heap resets itself on its next
/// use (or drop) in the child; it must not be in use by another thread while
/// forking, or the child deadlocks on its lock.
pub struct Heap<S: Strategy = SizeClass>(Mutex<Inner<S>>);

pub(crate) struct Inner<S: Strategy> {
    cfg: PoolConfig,
    /// Backings this heap may use, strongest first.
    pub(crate) kinds: Vec<BackingKind>,
    page: usize,
    regions: Vec<Mapping>,
    /// Regions inherited from the parent before fork (now PROT_NONE
    /// placeholders); frees there are no-ops.
    dead: Vec<Mapping>,
    /// A caller-provided buffer instead of OS regions ([`SliceAlloc`](crate::SliceAlloc)).
    fixed: Option<NonNull<[u8]>>,
    memfd_unsupported: bool,
    weakest: Option<BackingKind>,
    /// Set when `weakest` got weaker; the callback runs after the lock is released.
    pending_degrade: Option<BackingKind>,
    foreign_frees: usize,
    /// `fork::generation()` this heap's regions belong to.
    generation: u64,
    /// Dropped before the regions are unmapped.
    strategy: ManuallyDrop<S>,
}

// SAFETY: the raw pointers are addresses of memory this heap owns (or borrows
// exclusively, for `fixed`); all access is under the lock.
unsafe impl<S: Strategy> Send for Inner<S> {}

fn wipe(p: NonNull<u8>, len: usize) {
    if len != 0 {
        // SAFETY: callers pass a range of a block the caller just gave back or
        // still owns, under the heap lock.
        unsafe { core::slice::from_raw_parts_mut(p.as_ptr(), len) }.zeroize();
    }
}

fn slice(p: NonNull<u8>, len: usize) -> NonNull<[u8]> {
    NonNull::slice_from_raw_parts(p, len)
}

impl<S: Strategy> Inner<S> {
    fn new(cfg: PoolConfig, kinds: &[BackingKind], default_min: BackingKind, strategy: S) -> Self {
        let min = cfg.min_backing.unwrap_or(default_min);
        let kinds = kinds.iter().copied().filter(|k| *k <= min).collect();
        Inner {
            cfg,
            kinds,
            page: crate::backing::page_size(),
            regions: Vec::new(),
            dead: Vec::new(),
            fixed: None,
            memfd_unsupported: false,
            weakest: None,
            pending_degrade: None,
            foreign_frees: 0,
            generation: crate::fork::generation(),
            strategy: ManuallyDrop::new(strategy),
        }
    }

    fn simulated_off(&self, kind: BackingKind) -> bool {
        #[cfg(test)]
        return match kind {
            BackingKind::MemfdSecret => self.cfg.simulate_no_memfd_secret,
            BackingKind::Mlocked => self.cfg.simulate_no_mlock,
            BackingKind::Plain => false,
        };
        #[cfg(not(test))]
        {
            let _ = kind;
            false
        }
    }

    fn check_fork(&mut self) {
        if self.generation != crate::fork::generation() {
            self.reset_after_fork();
        }
    }

    /// Fork child: the regions do not exist here (not inherited). Forget them
    /// without munmap and fence their addresses off. Avoids the global heap:
    /// metadata is moved or leaked, not freed or allocated.
    pub(crate) fn reset_after_fork(&mut self) {
        self.generation = crate::fork::generation();
        if self.fixed.is_some() {
            // A caller's buffer is inherited like any other memory.
            return;
        }
        for r in &mut self.regions {
            // If this fails, map_region refuses new regions that overlap.
            r.tombstone();
        }
        // Capacity was reserved in map_region.
        self.dead.append(&mut self.regions);
        self.strategy.forget_all();
        self.weakest = None;
        self.pending_degrade = None;
    }

    fn owns(&self, addr: usize) -> bool {
        match self.fixed {
            Some(f) => addr.wrapping_sub(f.cast::<u8>().addr().get()) < f.len(),
            None => self.regions.iter().any(|r| r.contains(addr)),
        }
    }

    fn is_dead(&self, addr: usize) -> bool {
        self.dead.iter().any(|d| d.contains(addr))
    }

    // ---------- memory ----------

    /// Give the strategy at least `min` more bytes: by growing the newest
    /// region in place, or (unless `extend_only`) by mapping a new one.
    fn add_memory(&mut self, min: usize, extend_only: bool) -> Result<(), AllocError> {
        if self.fixed.is_some() {
            return Err(AllocError);
        }
        let exact = min
            .max(1)
            .checked_next_multiple_of(self.page)
            .ok_or(AllocError)?;
        let chunk = self.cfg.chunk_bytes.unwrap_or(DEFAULT_CHUNK);
        let add = if extend_only {
            exact
        } else {
            exact.max(chunk.next_multiple_of(self.page))
        };
        if let Some(i) = self.regions.len().checked_sub(1)
            && !self.simulated_off(self.regions[i].kind)
        {
            let r = &mut self.regions[i];
            let room = r.reserved - r.len;
            // Prefer a whole chunk, but take just what is needed if that is all
            // the reservation has left.
            let grow = if extend_only {
                exact
            } else {
                add.min(room).max(exact)
            };
            let old = r.len;
            if grow <= room && r.grow(grow).is_ok() {
                // SAFETY: the newly committed part of the region.
                let mem = slice(unsafe { r.base.add(old) }, grow);
                return self.strategy.add(mem).map_err(|_| AllocError);
            }
        }
        if extend_only {
            return Err(AllocError);
        }
        self.map_region(add)
    }

    fn map_region(&mut self, len: usize) -> Result<(), AllocError> {
        if !crate::fork::registered() {
            // Without the fork handlers a child would reuse unmapped regions.
            return Err(AllocError);
        }
        self.regions.try_reserve(1).map_err(|_| AllocError)?;
        // reset_after_fork moves every region into `dead` and must not allocate.
        let dead_needed = self.regions.len() + 1;
        self.dead.try_reserve(dead_needed).map_err(|_| AllocError)?;
        let reserve = self
            .cfg
            .region_bytes
            .unwrap_or_else(default_region_bytes)
            .next_multiple_of(self.page)
            .max(len);
        for i in 0..self.kinds.len() {
            let kind = self.kinds[i];
            if (kind == BackingKind::MemfdSecret && self.memfd_unsupported)
                || self.simulated_off(kind)
            {
                continue;
            }
            match Mapping::new(len, reserve, kind, !self.cfg.no_guard_pages) {
                Ok(map) => {
                    // After a fork whose placeholder failed, a new region could land on
                    // inherited addresses; stale frees would then hit live blocks.
                    if self
                        .dead
                        .iter()
                        .any(|d| map.overlaps(d.base.addr().get(), d.len))
                    {
                        // SAFETY: just mapped, nothing uses it.
                        unsafe { map.unmap() };
                        return Err(AllocError);
                    }
                    if self.strategy.add(slice(map.base, map.len)).is_err() {
                        // SAFETY: the strategy did not take it.
                        unsafe { map.unmap() };
                        return Err(AllocError);
                    }
                    if self.weakest.is_none_or(|w| kind.is_weaker_than(w)) {
                        self.weakest = Some(kind);
                        if i != 0 {
                            self.pending_degrade = Some(kind);
                        }
                    }
                    self.regions.push(map);
                    return Ok(());
                }
                // Unsupported: ENOSYS (old kernel, secretmem.enable=0 or unsupported
                // arch) or no /dev/zero to prefault with; EPERM: seccomp.
                // Memlock exhaustion (EAGAIN at mmap, or EFAULT while prefaulting on
                // newer kernels) is retried next time.
                Err(e) if kind == BackingKind::MemfdSecret => {
                    if e.kind() == std::io::ErrorKind::Unsupported
                        || e.raw_os_error() == Some(libc::EPERM)
                    {
                        self.memfd_unsupported = true;
                    }
                }
                Err(_) => {}
            }
        }
        Err(AllocError)
    }

    // ---------- blocks ----------

    fn alloc(&mut self, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        for _ in 0..3 {
            match self.strategy.allocate(layout) {
                Ok(p) => return Ok(p),
                Err(Fail::NeedMemory(n)) => self.add_memory(n, false)?,
                Err(Fail::No) => break,
            }
        }
        Err(AllocError)
    }

    fn dealloc(&mut self, ptr: NonNull<u8>, layout: Layout) {
        let addr = ptr.addr().get();
        if !self.owns(addr) || !self.strategy.is_live(ptr) {
            // Inherited from before fork: the memory is gone, nothing to wipe.
            // Otherwise not ours, or a double free: must not unwind or abort
            // from here; count it.
            if !self.is_dead(addr) {
                self.foreign_frees += 1;
            }
            return;
        }
        // We handed out exactly layout.size() bytes.
        wipe(ptr, layout.size());
        // SAFETY: a live block of the strategy, now zero.
        unsafe { self.strategy.deallocate(ptr, layout) };
    }

    fn live(&self, ptr: NonNull<u8>) -> bool {
        self.owns(ptr.addr().get()) && self.strategy.is_live(ptr)
    }

    /// New block, copy `keep` bytes, wipe and free the old one.
    fn moved(
        &mut self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
        keep: usize,
        zeroed: bool,
    ) -> Result<NonNull<u8>, AllocError> {
        let np = self.alloc(new)?;
        if zeroed && !S::FREE_IS_ZERO {
            // SAFETY: inside the new block.
            wipe(unsafe { np.add(keep) }, new.size() - keep);
        }
        // SAFETY: distinct live blocks; keep fits both.
        unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), np.as_ptr(), keep) };
        self.dealloc(ptr, old);
        Ok(np)
    }

    fn grow(
        &mut self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
        zeroed: bool,
    ) -> Result<NonNull<u8>, AllocError> {
        if !self.live(ptr) {
            return Err(AllocError);
        }
        if ptr.addr().get().is_multiple_of(new.align()) {
            for attempt in 0..2 {
                // SAFETY: live block of layout `old`, aligned for `new`.
                match unsafe { self.strategy.grow_in_place(ptr, old, new) } {
                    Ok(()) => {
                        if zeroed && !S::FREE_IS_ZERO {
                            // SAFETY: inside the grown block.
                            wipe(unsafe { ptr.add(old.size()) }, new.size() - old.size());
                        }
                        return Ok(ptr);
                    }
                    Err(Fail::NeedMemory(n))
                        if attempt == 0 && self.add_memory(n, true).is_ok() => {}
                    Err(_) => break,
                }
            }
        }
        self.moved(ptr, old, new, old.size(), zeroed)
    }

    fn shrink(
        &mut self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocError> {
        if !self.live(ptr) {
            return Err(AllocError);
        }
        // SAFETY: live block of layout `old`, aligned for `new`, 0 < new <= old.
        if ptr.addr().get().is_multiple_of(new.align())
            && unsafe { self.strategy.shrink_in_place(ptr, old, new) }
        {
            // Still under the lock, so nobody got the tail yet.
            // SAFETY: the old block's tail.
            wipe(unsafe { ptr.add(new.size()) }, old.size() - new.size());
            return Ok(ptr);
        }
        self.moved(ptr, old, new, new.size(), false)
    }

    // ---------- misc ----------

    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<BackingKind, AllocError> {
        self.add_memory(self.strategy.reserve_bytes(bytes), false)?;
        self.weakest.ok_or(AllocError)
    }

    pub(crate) fn backing_kind(&self) -> Option<BackingKind> {
        self.weakest
    }

    pub(crate) fn stats(&self) -> PoolStats {
        let mut s = PoolStats {
            regions: self.regions.len(),
            foreign_frees: self.foreign_frees,
            dead_bytes: self.dead.iter().map(|d| d.len).sum(),
            ..Default::default()
        };
        for r in &self.regions {
            *match r.kind {
                BackingKind::MemfdSecret => &mut s.memfd_secret_bytes,
                BackingKind::Mlocked => &mut s.mlocked_bytes,
                BackingKind::Plain => &mut s.plain_bytes,
            } += r.len;
        }
        self.strategy.stats(&mut s);
        s
    }

    #[cfg(test)]
    pub(crate) fn page_size(&self) -> usize {
        self.page
    }

    /// Test-only: read heap memory through the region's own pointer, so that
    /// reading a freed block is not a use of a dangling user pointer.
    #[cfg(test)]
    pub(crate) fn peek(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        let r = self
            .regions
            .iter()
            .find(|r| r.contains(addr) && addr + len <= r.end())?;
        let off = addr - r.base.addr().get();
        // SAFETY: inside the region; test code only.
        Some(unsafe { core::slice::from_raw_parts(r.base.as_ptr().add(off), len) }.to_vec())
    }
}

#[cfg(test)]
impl Inner<SizeClass> {
    pub(crate) fn all_free_memory_zero(&self) -> bool {
        self.strategy.all_free_memory_zero()
    }
}

impl<S: Strategy> Drop for Inner<S> {
    fn drop(&mut self) {
        // In a fork child that has not used the heap yet, `regions` are the
        // parent's: the child may have mapped something into the holes they
        // left. Reset first, which fences and forgets them.
        self.check_fork();
        // A strategy's Drop may still look at the memory it managed.
        // SAFETY: not used again.
        unsafe { ManuallyDrop::drop(&mut self.strategy) };
        for r in &self.regions {
            // SAFETY: a Heap is only dropped once nothing borrows it any more.
            unsafe { r.unmap() };
        }
        if let Some(f) = self.fixed {
            // Strategy metadata or anything else left in the caller's buffer.
            // SAFETY: borrowed exclusively for the heap's lifetime.
            unsafe { &mut *f.as_ptr() }.zeroize();
        }
    }
}

impl<S: Strategy> Heap<S> {
    /// A heap that tries `memfd_secret`, then `mlock`, then (if
    /// `cfg.min_backing` allows) plain pages, like [`Auto`](crate::Auto).
    pub fn new(strategy: S, cfg: PoolConfig) -> Self {
        Self::with_backend::<crate::Auto>(strategy, cfg)
    }

    /// A heap using the backings of `B`.
    pub fn with_backend<B: Backend>(strategy: S, cfg: PoolConfig) -> Self {
        Self::from_parts(cfg, B::KINDS, B::DEFAULT_MIN, strategy)
    }

    pub(crate) fn from_parts(
        cfg: PoolConfig,
        kinds: &[BackingKind],
        default_min: BackingKind,
        strategy: S,
    ) -> Self {
        crate::fork::register();
        Heap(Mutex::new(Inner::new(cfg, kinds, default_min, strategy)))
    }

    /// A heap over a fixed, zeroed buffer that never grows.
    ///
    /// # Safety
    /// `buf` stays valid, zero-filled and unused by anyone else for the heap's
    /// whole lifetime.
    pub(crate) unsafe fn fixed(buf: NonNull<[u8]>, mut strategy: S) -> Result<Self, AllocError> {
        strategy.add(buf).map_err(|_| AllocError)?;
        let mut inner = Inner::new(PoolConfig::default(), &[], BackingKind::Plain, strategy);
        inner.fixed = Some(buf);
        Ok(Heap(Mutex::new(inner)))
    }

    /// Never panics on poison: an allocator must not unwind.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner<S>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `f` under the lock (after a fork check), then the `on_degrade`
    /// callback (if the heap just started using a weaker backing) after the
    /// lock is released.
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut Inner<S>) -> R) -> R {
        let mut g = self.lock();
        g.check_fork();
        let r = f(&mut g);
        let pending = g.pending_degrade.take().zip(g.cfg.on_degrade);
        drop(g);
        if let Some((kind, cb)) = pending {
            // Allocator methods must not unwind.
            if std::panic::catch_unwind(|| cb(kind)).is_err() {
                std::process::abort();
            }
        }
        r
    }

    /// Map at least `bytes` up front; returns the weakest backing in use.
    pub fn reserve(&self, bytes: usize) -> Result<BackingKind, AllocError> {
        self.with(|h| h.reserve(bytes))
    }

    /// Weakest backing this heap has used so far (`None` before its first region).
    pub fn backing_kind(&self) -> Option<BackingKind> {
        self.with(|h| h.backing_kind())
    }

    pub fn stats(&self) -> PoolStats {
        self.with(|h| h.stats())
    }
}

// SAFETY:
// * blocks stay valid until deallocated/reallocated, or the Heap is dropped
//   (which requires that no `&Heap` allocator is alive);
// * blocks come from the strategy, whose contract makes them disjoint and
//   inside memory the heap owns;
// * failed grow/shrink leave the old block untouched (the old block is only
//   wiped after the new one was obtained, or on an in-place path);
// * nothing in here panics on a valid call.
unsafe impl<S: Strategy> Allocator for Heap<S> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(slice(layout.dangling_ptr(), 0));
        }
        let p = self.with(|h| h.alloc(layout))?;
        Ok(slice(p, layout.size()))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let p = self.allocate(layout)?;
        if !S::FREE_IS_ZERO {
            wipe(p.cast(), layout.size());
        }
        Ok(p)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            self.with(|h| h.dealloc(ptr, layout));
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
        let p = self.with(|h| h.grow(ptr, old, new, false))?;
        Ok(slice(p, new.size()))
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
        let p = self.with(|h| h.grow(ptr, old, new, true))?;
        Ok(slice(p, new.size()))
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if new.size() == 0 {
            // SAFETY: caller's contract.
            unsafe { self.deallocate(ptr, old) };
            return Ok(slice(new.dangling_ptr(), 0));
        }
        let p = self.with(|h| h.shrink(ptr, old, new))?;
        Ok(slice(p, new.size()))
    }
}
