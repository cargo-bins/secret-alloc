//! [`SizeClass`]: a pooling allocator over memory from an underlying
//! [`Source`] allocator.

use crate::backing::{BackingKind, default_region_bytes, page_size};
use crate::contract::{ensures, invariant, is_zero};
use crate::pages::{Fail, Pages};
use crate::sys::Source;
use crate::{PoolStats, SizeClassConfig};
use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::{self, NonNull};
use std::sync::{Mutex, MutexGuard, PoisonError};
use zeroize::Zeroize;

/// Default growth step when the heap needs more memory.
const DEFAULT_CHUNK: usize = 64 * 1024;

/// A pooling [`Allocator`] for secrets: it takes memory from the underlying
/// allocator `A` (by default [`sys::Best`](crate::sys::Best)) in chunks and
/// lays blocks out inside them, power-of-two size classes for small blocks and
/// first-fit page runs for large ones.
///
/// It asks `A` for a chunk with room to grow
/// ([`Source::allocate_growable`]) and then grows the newest chunk in place
/// ([`Source::grow_in_place`]), so memory stays contiguous, large blocks fit,
/// and a block at the end can grow without a copy. A new chunk is only taken
/// when the newest one cannot grow.
///
/// It hands out exactly the requested length, zeroes every block when it is
/// freed (so free memory is always zero), wipes the tail of an in-place
/// shrink, wipes the old block when a resize has to move, and wipes every
/// chunk before giving it back to `A`. Its own metadata lives on the ordinary
/// heap.
///
/// After `fork`, memory from the [`sys`](crate::sys) allocators is gone in the
/// child (and their files are closed). The process-wide pools behind
/// [`SecretAlloc`](crate::SecretAlloc) are reset by the fork handlers. Any
/// other `SizeClass` over such a source forgets its chunks on its next use (or
/// drop) in the child; over a source whose memory the child inherits
/// ([`Source::inherited_by_fork_children`], e.g. `Global`), it keeps using
/// them. It must not be in use by another thread while forking, or the child
/// deadlocks on its lock.
///
/// Other allocators can be used as strategies too: wrap one that takes its
/// memory from a [`sys`](crate::sys) allocator in
/// [`ZeroOnDealloc`](crate::ZeroOnDealloc).
pub struct SizeClass<A: Source = crate::sys::Best> {
    source: A,
    inner: Mutex<Inner>,
}

struct Chunk {
    mem: NonNull<[u8]>,
    kind: Option<BackingKind>,
}

pub(crate) struct Inner {
    cfg: SizeClassConfig,
    /// Alignment of chunks.
    page: usize,
    chunks: Vec<Chunk>,
    /// Chunks from before a fork (address, length): gone or not ours any more;
    /// frees there are no-ops.
    dead: Vec<(usize, usize)>,
    /// The only chunk is a caller's buffer ([`SliceAlloc`](crate::SliceAlloc)):
    /// never returned, never grown.
    fixed: bool,
    /// The source's memory is gone in a fork child
    /// ([`Source::inherited_by_fork_children`]).
    forget_on_fork: bool,
    weakest: Option<BackingKind>,
    /// Set when `weakest` got weaker; the callback runs after the lock is released.
    pending_degrade: Option<BackingKind>,
    foreign_frees: usize,
    /// `fork::generation()` this heap's chunks belong to.
    generation: u64,
    pages: Pages,
    /// Test-only: skip the invariant (it walks every page) in tests that
    /// make big heaps and check something else.
    #[cfg(test)]
    pub(crate) skip_invariant: bool,
}

// SAFETY: the raw pointers are addresses of memory this heap owns (or borrows
// exclusively, when `fixed`); all access is under the lock.
unsafe impl Send for Inner {}

fn wipe(p: NonNull<u8>, len: usize) {
    if len != 0 {
        // SAFETY: callers pass a range of memory the heap owns and nobody else
        // uses, under the heap lock.
        unsafe { core::slice::from_raw_parts_mut(p.as_ptr(), len) }.zeroize();
    }
}

fn slice(p: NonNull<u8>, len: usize) -> NonNull<[u8]> {
    NonNull::slice_from_raw_parts(p, len)
}

/// Layout of a chunk of `len` bytes; `Err` if `len` is too large (it is a
/// multiple of the page size, a power of two). Allocator methods must not
/// panic, and safe code can ask for sizes near `isize::MAX`.
fn layout(len: usize, page: usize) -> Result<Layout, AllocError> {
    Layout::from_size_align(len, page).map_err(|_| AllocError)
}

/// Layout of a chunk we already hold, which was valid when we got it.
fn held_layout(len: usize, page: usize) -> Layout {
    // SAFETY: `page` is a power of two, and the source returned `len` bytes
    // for a valid layout with this alignment, so `len` fits in `isize`.
    unsafe { Layout::from_size_align_unchecked(len, page) }
}

impl Inner {
    fn new(cfg: SizeClassConfig, forget_on_fork: bool) -> Self {
        let pages = Pages::with_page_size(cfg.page_bytes.unwrap_or_else(page_size));
        Inner {
            cfg,
            page: page_size(),
            chunks: Vec::new(),
            dead: Vec::new(),
            fixed: false,
            forget_on_fork,
            weakest: None,
            pending_degrade: None,
            foreign_frees: 0,
            generation: crate::fork::generation(),
            pages,
            #[cfg(test)]
            skip_invariant: false,
        }
    }

    fn check_fork(&mut self) {
        if self.generation != crate::fork::generation() {
            self.reset_after_fork();
        }
    }

    /// Fork child: forget every chunk (the sys allocators have fenced theirs
    /// off) and all bookkeeping. Runs inside the fork child handler for the
    /// process-wide pools, so it neither allocates nor frees.
    pub(crate) fn reset_after_fork(&mut self) {
        self.generation = crate::fork::generation();
        if !self.forget_on_fork {
            // Ordinary memory (or a caller's buffer) is inherited: keep using
            // it, and keep wiping it.
            return;
        }
        // Capacity was reserved in new_chunk.
        let chunks = self.chunks.drain(..);
        self.dead
            .extend(chunks.map(|c| (c.mem.cast::<u8>().addr().get(), c.mem.len())));
        self.pages.forget_all();
        self.weakest = None;
        self.pending_degrade = None;
    }

    /// The heap's invariant, on top of the bookkeeping's:
    /// - chunks are disjoint from each other and from the dead ranges;
    /// - every page the bookkeeping manages lies in a chunk, so a live block
    ///   is always memory the heap owns (no separate ownership check needed);
    /// - `dead` has room for every chunk, so the fork child reset never
    ///   allocates.
    pub(crate) fn invariant(&self) -> Result<(), &'static str> {
        #[cfg(test)]
        if self.skip_invariant {
            return Ok(());
        }
        self.pages.invariant()?;
        let range = |c: &Chunk| {
            let a = c.mem.cast::<u8>().addr().get();
            (a, a + c.mem.len())
        };
        for (i, c) in self.chunks.iter().enumerate() {
            let (a, e) = range(c);
            if self.chunks[..i]
                .iter()
                .map(range)
                .any(|(b, f)| a < f && b < e)
                || self.dead.iter().any(|&(b, l)| a < b + l && b < e)
            {
                return Err("chunks overlap each other or dead ranges");
            }
        }
        for (start, len) in self.pages.areas() {
            // Adjacent chunks can share an area: walk across them.
            let mut at = start;
            while at < start + len {
                let Some((_, e)) = self
                    .chunks
                    .iter()
                    .map(range)
                    .find(|&(a, e)| a <= at && at < e)
                else {
                    return Err("managed memory outside every chunk");
                };
                at = e;
            }
        }
        if self.forget_on_fork && self.dead.capacity() < self.dead.len() + self.chunks.len() {
            return Err("the fork reset could allocate");
        }
        Ok(())
    }

    /// For the exhaustive check: the bookkeeping's whole state.
    #[cfg(test)]
    pub(crate) fn state_key(&self) -> Vec<u64> {
        self.pages.state_key()
    }

    /// For the refinement checks: the heap as the spec sees it.
    #[cfg(test)]
    pub(crate) fn view(&self) -> crate::spec::View {
        crate::spec::View {
            live: self.pages.live_blocks(),
            managed: self.pages.areas().collect(),
        }
    }

    fn is_dead(&self, addr: usize) -> bool {
        self.dead.iter().any(|&(a, l)| addr.wrapping_sub(a) < l)
    }

    // ---------- memory ----------

    /// Give the bookkeeping at least `min` more bytes: by growing the newest
    /// chunk in place, or (unless `extend_only`) by taking a new one.
    fn add_memory<A: Source>(
        &mut self,
        src: &A,
        min: usize,
        extend_only: bool,
    ) -> Result<(), AllocError> {
        if self.fixed {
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
            // Too large to round up: let `layout` refuse it.
            exact.max(
                chunk
                    .checked_next_multiple_of(self.page)
                    .unwrap_or(usize::MAX),
            )
        };
        if let Some(last) = self.chunks.last_mut() {
            let (base, old) = (last.mem.cast::<u8>(), last.mem.len());
            // Prefer a whole chunk, but take just what is needed if that is all
            // the source has room for.
            for grow in [add, exact] {
                let Some(want) = old.checked_add(grow) else {
                    continue;
                };
                let Ok(new) = layout(want, self.page) else {
                    continue;
                };
                // SAFETY: a live block of `src` with this layout.
                let r = unsafe { src.grow_in_place(base, held_layout(old, self.page), new) };
                if let Ok(len) = r {
                    last.mem = slice(base, len);
                    // SAFETY: the newly added part of the chunk.
                    let mem = slice(unsafe { base.add(old) }, len - old);
                    // If the bookkeeping cannot use it, it stays in the chunk unused.
                    return self.pages.add(mem).map_err(|_| AllocError);
                }
                if grow == exact {
                    break;
                }
            }
        }
        if extend_only {
            return Err(AllocError);
        }
        self.new_chunk(src, add)
    }

    fn new_chunk<A: Source>(&mut self, src: &A, len: usize) -> Result<(), AllocError> {
        if !crate::fork::registered() {
            // Without the fork handlers a child would reuse chunks it lost.
            return Err(AllocError);
        }
        self.chunks.try_reserve(1).map_err(|_| AllocError)?;
        // reset_after_fork moves every chunk into `dead` and must not allocate.
        let dead_needed = self.chunks.len() + 1;
        self.dead.try_reserve(dead_needed).map_err(|_| AllocError)?;
        let reserve = self
            .cfg
            .region_bytes
            .unwrap_or_else(default_region_bytes)
            .max(len);
        let mem = src.allocate_growable(layout(len, self.page)?, reserve)?;
        let base = mem.cast::<u8>();
        let give_back = || {
            // SAFETY: just allocated with this layout (the length it returned
            // fits), and still zero.
            unsafe { src.deallocate(base, held_layout(mem.len(), self.page)) }
        };
        // After a fork whose fencing failed, a new chunk could land on
        // inherited addresses; stale frees would then hit live blocks.
        let (start, end) = (base.addr().get(), base.addr().get() + mem.len());
        if self.dead.iter().any(|&(a, l)| start < a + l && a < end) {
            give_back();
            return Err(AllocError);
        }
        if self.pages.add(mem).is_err() {
            give_back();
            return Err(AllocError);
        }
        let kind = src.backing_of(base);
        if let Some(k) = kind
            && self.weakest.is_none_or(|w| k.is_weaker_than(w))
        {
            self.weakest = Some(k);
            if src.backings().first().is_some_and(|first| *first != k) {
                self.pending_degrade = Some(k);
            }
        }
        self.chunks.push(Chunk { mem, kind });
        Ok(())
    }

    // ---------- blocks ----------

    fn alloc<A: Source>(&mut self, src: &A, layout: Layout) -> Result<NonNull<u8>, AllocError> {
        let r = self.alloc_inner(src, layout);
        if let Ok(p) = r {
            // What makes `allocate_zeroed` free: free memory is always zero.
            // SAFETY: a new block of this size, not handed out yet.
            ensures!(unsafe { is_zero(p, layout.size()) }, "new block is zero");
        }
        r
    }

    fn alloc_inner<A: Source>(
        &mut self,
        src: &A,
        layout: Layout,
    ) -> Result<NonNull<u8>, AllocError> {
        for _ in 0..3 {
            match self.pages.allocate(layout) {
                Ok(p) => return Ok(p),
                Err(Fail::NeedMemory(n)) => self.add_memory(src, n, false)?,
                Err(Fail::No) => break,
            }
        }
        Err(AllocError)
    }

    fn dealloc(&mut self, ptr: NonNull<u8>, layout: Layout) {
        let Some(block) = self.pages.live(ptr) else {
            // Inherited from before fork: the memory is gone, nothing to wipe.
            // Otherwise not ours, or a double free: must not unwind or abort
            // from here; count it.
            if !self.is_dead(ptr.addr().get()) {
                self.foreign_frees += 1;
            }
            return;
        };
        // We handed out exactly layout.size() bytes, and the block is in a
        // chunk (invariant), so the memory is ours to wipe.
        wipe(ptr, layout.size().min(block.capacity()));
        block.deallocate();
    }

    /// New block, copy `keep` bytes, wipe and free the old one.
    fn moved<A: Source>(
        &mut self,
        src: &A,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
        keep: usize,
    ) -> Result<NonNull<u8>, AllocError> {
        // Free memory is zero, so the new block is zero past `keep`.
        let np = self.alloc(src, new)?;
        // SAFETY: distinct live blocks; keep fits both.
        unsafe { ptr::copy_nonoverlapping(ptr.as_ptr(), np.as_ptr(), keep) };
        self.dealloc(ptr, old);
        Ok(np)
    }

    fn grow<A: Source>(
        &mut self,
        src: &A,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocError> {
        let r = self.grow_inner(src, ptr, old, new);
        if let Ok(p) = r {
            // What makes `grow_zeroed` free.
            // SAFETY: the block is now at least `new.size()` bytes.
            ensures!(
                unsafe { is_zero(p.add(old.size()), new.size() - old.size()) },
                "bytes added by grow are zero"
            );
        }
        r
    }

    fn grow_inner<A: Source>(
        &mut self,
        src: &A,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocError> {
        for attempt in 0..2 {
            // Adding memory changes the bookkeeping, so the proof that the
            // block is live is taken again after it (it still is).
            let Some(block) = self.pages.live(ptr) else {
                return Err(AllocError);
            };
            if !ptr.addr().get().is_multiple_of(new.align()) {
                break;
            }
            match block.grow_in_place(new) {
                // The added bytes were free, so they are zero.
                Ok(()) => return Ok(ptr),
                Err(Fail::NeedMemory(n))
                    if attempt == 0 && self.add_memory(src, n, true).is_ok() => {}
                Err(_) => break,
            }
        }
        self.moved(src, ptr, old, new, old.size())
    }

    fn shrink<A: Source>(
        &mut self,
        src: &A,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocError> {
        let Some(block) = self.pages.live(ptr) else {
            return Err(AllocError);
        };
        // 0 < new <= old <= the block's capacity.
        if ptr.addr().get().is_multiple_of(new.align()) && block.shrink_in_place(new) {
            // Still under the lock, so nobody got the tail yet.
            // SAFETY: the old block's tail.
            wipe(unsafe { ptr.add(new.size()) }, old.size() - new.size());
            return Ok(ptr);
        }
        self.moved(src, ptr, old, new, new.size())
    }

    // ---------- misc ----------

    pub(crate) fn reserve<A: Source>(
        &mut self,
        src: &A,
        bytes: usize,
    ) -> Result<Option<BackingKind>, AllocError> {
        self.add_memory(src, self.pages.bytes_to_map(bytes), false)?;
        Ok(self.weakest)
    }

    pub(crate) fn backing_kind(&self) -> Option<BackingKind> {
        self.weakest
    }

    pub(crate) fn stats(&self) -> PoolStats {
        let mut s = PoolStats {
            regions: self.chunks.len(),
            foreign_frees: self.foreign_frees,
            dead_bytes: self.dead.iter().map(|d| d.1).sum(),
            ..Default::default()
        };
        for c in &self.chunks {
            *match c.kind {
                Some(BackingKind::MemfdSecret) => &mut s.memfd_secret_bytes,
                Some(BackingKind::Mlocked) => &mut s.mlocked_bytes,
                Some(BackingKind::Plain) | None => &mut s.plain_bytes,
            } += c.mem.len();
        }
        self.pages.stats(&mut s);
        s
    }

    #[cfg(test)]
    pub(crate) fn page_size(&self) -> usize {
        self.page
    }

    /// Test-only: the bookkeeping's page size.
    #[cfg(test)]
    pub(crate) fn block_page_size(&self) -> usize {
        self.pages.page_size()
    }

    /// Test-only: read heap memory through the chunk's own pointer, so that
    /// reading a freed block is not a use of a dangling user pointer.
    #[cfg(test)]
    pub(crate) fn peek(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        // The range can span adjacent chunks.
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let at = addr + out.len();
            let c = self
                .chunks
                .iter()
                .find(|c| at.wrapping_sub(c.mem.cast::<u8>().addr().get()) < c.mem.len())?;
            let off = at - c.mem.cast::<u8>().addr().get();
            let n = (len - out.len()).min(c.mem.len() - off);
            // SAFETY: inside the chunk; test code only.
            out.extend_from_slice(unsafe {
                core::slice::from_raw_parts(c.mem.cast::<u8>().as_ptr().add(off), n)
            });
        }
        Some(out)
    }

    #[cfg(test)]
    pub(crate) fn all_free_memory_zero(&self) -> bool {
        self.pages.all_free_memory_zero()
    }
}

impl<A: Source> Drop for SizeClass<A> {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        // In a fork child that has not used the heap yet, the chunks are the
        // parent's: gone, or fenced off. Forget them instead of returning them.
        inner.check_fork();
        let wipes = !inner.fixed && self.source.wipes_on_deallocate();
        for c in inner.chunks.drain(..) {
            if !wipes {
                // Free memory is zero already; this wipes whatever is still live.
                // SAFETY: nothing borrows the heap any more.
                unsafe { &mut *c.mem.as_ptr() }.zeroize();
            }
            if !inner.fixed {
                // SAFETY: a live block of the source with this layout.
                unsafe {
                    self.source
                        .deallocate(c.mem.cast(), held_layout(c.mem.len(), inner.page))
                };
            }
        }
    }
}

impl SizeClass {
    /// A heap over [`sys::Best`](crate::sys::Best) with the default config.
    pub fn new() -> Self {
        Self::new_in(crate::sys::Best)
    }
}

impl Default for SizeClass {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: Source> SizeClass<A> {
    /// A heap taking its memory from `source`.
    pub fn new_in(source: A) -> Self {
        Self::with_config(source, SizeClassConfig::default())
    }

    /// A heap taking its memory from `source`, with settings.
    pub fn with_config(source: A, cfg: SizeClassConfig) -> Self {
        crate::fork::register();
        let forget_on_fork = !source.inherited_by_fork_children();
        SizeClass {
            source,
            inner: Mutex::new(Inner::new(cfg, forget_on_fork)),
        }
    }

    /// The underlying allocator.
    pub fn source(&self) -> &A {
        &self.source
    }

    /// Never panics on poison: an allocator must not unwind.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run `f` under the lock (after a fork check), then the `on_degrade`
    /// callback (if the heap just started using a weaker backing) after the
    /// lock is released.
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut Inner, &A) -> R) -> R {
        let mut g = self.lock();
        g.check_fork();
        let r = f(&mut g, &self.source);
        // Every operation goes through here, under the lock: checking the
        // invariant on the way out checks it before the next one too.
        invariant!(g);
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

    /// Take at least `bytes` from the source up front; returns the weakest
    /// backing in use, if the source reports one.
    pub fn reserve(&self, bytes: usize) -> Result<Option<BackingKind>, AllocError> {
        self.with(|h, src| h.reserve(src, bytes))
    }

    /// Weakest backing this heap has used so far (`None` before its first
    /// chunk, or if the source does not say).
    pub fn backing_kind(&self) -> Option<BackingKind> {
        self.with(|h, _| h.backing_kind())
    }

    pub fn stats(&self) -> PoolStats {
        self.with(|h, _| h.stats())
    }
}

impl SizeClass<crate::slice::NoSource> {
    /// A heap over a fixed, zeroed buffer that never grows.
    ///
    /// # Safety
    /// `buf` stays valid, zero-filled and unused by anyone else for the heap's
    /// whole lifetime.
    pub(crate) unsafe fn fixed(buf: NonNull<[u8]>, page: usize) -> Result<Self, AllocError> {
        let mut inner = Inner::new(
            SizeClassConfig {
                page_bytes: Some(page),
                ..Default::default()
            },
            false,
        );
        inner.pages.add(buf).map_err(|_| AllocError)?;
        inner.fixed = true;
        inner.chunks.push(Chunk {
            mem: buf,
            kind: None,
        });
        Ok(SizeClass {
            source: crate::slice::NoSource,
            inner: Mutex::new(inner),
        })
    }
}

// SAFETY:
// * blocks stay valid until deallocated/reallocated, or the heap is dropped
//   (which requires that no `&SizeClass` allocator is alive);
// * blocks come from the page bookkeeping, which keeps them disjoint and
//   inside chunks the heap owns;
// * failed grow/shrink leave the old block untouched (the old block is only
//   wiped after the new one was obtained, or on an in-place path);
// * nothing in here panics on a valid call.
unsafe impl<A: Source> Allocator for SizeClass<A> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(slice(layout.dangling_ptr(), 0));
        }
        let p = self.with(|h, src| h.alloc(src, layout))?;
        Ok(slice(p, layout.size()))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // Free memory is always zero.
        self.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            self.with(|h, _| h.dealloc(ptr, layout));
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
        let p = self.with(|h, src| h.grow(src, ptr, old, new))?;
        Ok(slice(p, new.size()))
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // The bytes past `old.size()` were free (zero) or are fresh.
        unsafe { self.grow(ptr, old, new) }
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
        let p = self.with(|h, src| h.shrink(src, ptr, old, new))?;
        Ok(slice(p, new.size()))
    }
}

// SAFETY: `Pages` counts every block it hands out until it is freed; in a fork
// child `check_fork` forgets the parent's blocks first, which the child cannot
// use anyway.
unsafe impl<A: Source> crate::reclaim::Idle for SizeClass<A> {
    fn is_idle(&self) -> bool {
        self.with(|h, _| h.pages.is_idle())
    }
}
