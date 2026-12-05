//! The pool: a page heap over OS regions, plus power-of-two size classes carved
//! out of single pages. All metadata lives on the ordinary heap, outside the
//! secret pages, so a free block is always entirely zero.

use crate::backing::{BackingKind, Mapping};
use crate::{PoolConfig, PoolStats};
use core::alloc::{AllocError, Allocator, Layout};
use core::ptr::{self, NonNull};
use std::sync::{Mutex, MutexGuard, PoisonError};
use zeroize::Zeroize;

/// Smallest size class: 16 bytes.
const MIN_SHIFT: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Free,
    /// Page split into slots of one size class; index into `Inner::spans`.
    Small(u32),
    /// First page of a run of this many pages.
    Head(u32),
    Tail,
}

struct Region {
    map: Mapping,
    pages: Vec<Page>,
}

struct Span {
    region: u32,
    page: u32,
    shift: u32,
    used: u32,
    /// One bit per slot; bits past the last slot are pre-set.
    bits: Vec<u64>,
}

impl Span {
    fn slots(&self, page: usize) -> u32 {
        (page >> self.shift) as u32
    }
}

/// Where a live block sits.
#[derive(Clone, Copy)]
enum Loc {
    Small {
        span: u32,
        slot: u32,
    },
    Run {
        region: usize,
        page: usize,
        pages: usize,
    },
}

#[derive(Clone, Copy)]
struct Block {
    region: usize,
    /// Byte offset of the block start inside the region.
    off: usize,
    cap: usize,
    loc: Loc,
}

pub(crate) struct Inner {
    cfg: PoolConfig,
    /// Backings this pool may use, strongest first.
    kinds: Vec<BackingKind>,
    page: usize,
    regions: Vec<Region>,
    spans: Vec<Span>,
    free_spans: Vec<u32>,
    /// Per size class: spans with at least one free slot.
    partial: Vec<Vec<u32>>,
    /// Address ranges inherited from the parent before fork; frees there are no-ops.
    dead: Vec<(usize, usize)>,
    memfd_unsupported: bool,
    weakest: Option<BackingKind>,
    foreign_frees: usize,
}

pub(crate) struct Pool(Mutex<Inner>);

fn wipe(p: *mut u8, len: usize) {
    if len != 0 {
        // SAFETY: callers pass a range inside a region that no live block covers.
        unsafe { core::slice::from_raw_parts_mut(p, len) }.zeroize();
    }
}

fn dangling(align: usize) -> NonNull<u8> {
    // SAFETY: align is a non-zero power of two.
    unsafe { NonNull::new_unchecked(ptr::without_provenance_mut(align)) }
}

fn slice(p: NonNull<u8>, len: usize) -> NonNull<[u8]> {
    NonNull::slice_from_raw_parts(p, len)
}

impl Inner {
    fn new(cfg: PoolConfig, kinds: &[BackingKind], default_min: BackingKind) -> Self {
        let min = cfg.min_backing.unwrap_or(default_min);
        let kinds = kinds.iter().copied().filter(|k| *k <= min).collect();
        let page = crate::backing::page_size();
        let classes = (page / 2).trailing_zeros().saturating_sub(MIN_SHIFT) as usize + 1;
        Inner {
            cfg,
            kinds,
            page,
            regions: Vec::new(),
            spans: Vec::new(),
            free_spans: Vec::new(),
            partial: (0..classes).map(|_| Vec::new()).collect(),
            dead: Vec::new(),
            memfd_unsupported: false,
            weakest: None,
            foreign_frees: 0,
        }
    }

    fn at(&self, region: usize, off: usize) -> NonNull<u8> {
        // SAFETY: off is inside the region; the pointer keeps the region's provenance.
        unsafe { self.regions[region].map.base.add(off) }
    }

    // ---------- region / page heap ----------

    fn map_region(&mut self, pages: usize) -> Result<usize, AllocError> {
        let len = pages.checked_mul(self.page).ok_or(AllocError)?;
        u32::try_from(pages).map_err(|_| AllocError)?;
        self.regions.try_reserve(1).map_err(|_| AllocError)?;
        let mut page_meta = Vec::new();
        page_meta.try_reserve_exact(pages).map_err(|_| AllocError)?;
        page_meta.resize(pages, Page::Free);

        for i in 0..self.kinds.len() {
            let kind = self.kinds[i];
            let skip = match kind {
                BackingKind::MemfdSecret => {
                    self.memfd_unsupported || self.cfg.simulate_no_memfd_secret
                }
                BackingKind::Mlocked => self.cfg.simulate_no_mlock,
                BackingKind::Plain => false,
            };
            if skip {
                continue;
            }
            match Mapping::new(len, kind, !self.cfg.no_guard_pages) {
                Ok(map) => {
                    if self.weakest.is_none_or(|w| kind > w) {
                        self.weakest = Some(kind);
                        if i != 0
                            && let Some(cb) = self.cfg.on_degrade
                        {
                            cb(kind);
                        }
                    }
                    self.regions.push(Region {
                        map,
                        pages: page_meta,
                    });
                    return Ok(self.regions.len() - 1);
                }
                // ENOSYS: old kernel, secretmem.enable=0 or unsupported arch; EPERM: seccomp.
                // EAGAIN/ENOMEM (RLIMIT_MEMLOCK) are transient and retried next time.
                Err(e) if kind == BackingKind::MemfdSecret => {
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) {
                        self.memfd_unsupported = true;
                    }
                }
                Err(_) => {}
            }
        }
        Err(AllocError)
    }

    fn first_fit(pages: &[Page], n: usize) -> Option<usize> {
        let mut run = 0;
        for (i, p) in pages.iter().enumerate() {
            run = if *p == Page::Free { run + 1 } else { 0 };
            if run == n {
                return Some(i + 1 - n);
            }
        }
        None
    }

    fn alloc_pages(&mut self, n: usize) -> Result<(usize, usize), AllocError> {
        for (r, reg) in self.regions.iter().enumerate() {
            if let Some(p) = Self::first_fit(&reg.pages, n) {
                return Ok((r, p));
            }
        }
        let chunk = self
            .cfg
            .chunk_bytes
            .unwrap_or(64 * 1024)
            .div_ceil(self.page)
            .max(1);
        Ok((self.map_region(n.max(chunk))?, 0))
    }

    // ---------- allocation ----------

    fn alloc(&mut self, layout: Layout) -> Result<(NonNull<u8>, usize), AllocError> {
        let need = layout.size().max(layout.align());
        if need <= self.page / 2 {
            let shift = need.next_power_of_two().trailing_zeros().max(MIN_SHIFT);
            self.alloc_small(shift)
        } else if layout.align() <= self.page {
            let n = layout.size().div_ceil(self.page);
            let (r, p) = self.alloc_pages(n)?;
            let pages = &mut self.regions[r].pages;
            pages[p] = Page::Head(n as u32);
            pages[p + 1..p + n].fill(Page::Tail);
            Ok((self.at(r, p * self.page), n * self.page))
        } else {
            Err(AllocError)
        }
    }

    fn alloc_small(&mut self, shift: u32) -> Result<(NonNull<u8>, usize), AllocError> {
        let class = (shift - MIN_SHIFT) as usize;
        let sid = match self.partial[class].last() {
            Some(&s) => s,
            None => self.new_span(shift)?,
        };
        let page = self.page;
        let span = &mut self.spans[sid as usize];
        let (w, word) = span
            .bits
            .iter_mut()
            .enumerate()
            .find(|(_, w)| **w != u64::MAX)
            .ok_or(AllocError)?;
        let bit = word.trailing_ones();
        *word |= 1 << bit;
        span.used += 1;
        let slot = w * 64 + bit as usize;
        let (region, off) = (
            span.region as usize,
            span.page as usize * page + (slot << shift),
        );
        if span.used == span.slots(page) {
            self.partial[class].pop();
        }
        Ok((self.at(region, off), 1 << shift))
    }

    fn new_span(&mut self, shift: u32) -> Result<u32, AllocError> {
        let slots = self.page >> shift;
        let mut bits = Vec::new();
        bits.try_reserve_exact(slots.div_ceil(64))
            .map_err(|_| AllocError)?;
        bits.resize(slots.div_ceil(64), 0u64);
        if !slots.is_multiple_of(64) {
            *bits.last_mut().unwrap_or(&mut 0) = !0 << (slots % 64);
        }
        self.spans.try_reserve(1).map_err(|_| AllocError)?;
        self.partial[(shift - MIN_SHIFT) as usize]
            .try_reserve(1)
            .map_err(|_| AllocError)?;
        let (r, p) = self.alloc_pages(1)?;
        let span = Span {
            region: r as u32,
            page: p as u32,
            shift,
            used: 0,
            bits,
        };
        let sid = match self.free_spans.pop() {
            Some(s) => {
                self.spans[s as usize] = span;
                s
            }
            None => {
                self.spans.push(span);
                (self.spans.len() - 1) as u32
            }
        };
        self.regions[r].pages[p] = Page::Small(sid);
        self.partial[(shift - MIN_SHIFT) as usize].push(sid);
        Ok(sid)
    }

    // ---------- lookup ----------

    fn is_dead(&self, addr: usize) -> bool {
        self.dead.iter().any(|&(s, l)| addr.wrapping_sub(s) < l)
    }

    fn block(&self, addr: usize) -> Option<Block> {
        let (region, reg) = self
            .regions
            .iter()
            .enumerate()
            .find(|(_, r)| addr.wrapping_sub(r.map.base.addr().get()) < r.map.len)?;
        let off = addr - reg.map.base.addr().get();
        let page = off / self.page;
        match reg.pages[page] {
            Page::Small(sid) => {
                let span = &self.spans[sid as usize];
                let slot = ((off % self.page) >> span.shift) as u32;
                let start = page * self.page + ((slot as usize) << span.shift);
                (start == off && span.bits[slot as usize / 64] & (1 << (slot % 64)) != 0).then_some(
                    Block {
                        region,
                        off,
                        cap: 1 << span.shift,
                        loc: Loc::Small { span: sid, slot },
                    },
                )
            }
            Page::Head(n) if off.is_multiple_of(self.page) => Some(Block {
                region,
                off,
                cap: n as usize * self.page,
                loc: Loc::Run {
                    region,
                    page,
                    pages: n as usize,
                },
            }),
            _ => None,
        }
    }

    // ---------- free ----------

    fn dealloc(&mut self, addr: usize) {
        if self.is_dead(addr) {
            return;
        }
        match self.block(addr) {
            Some(b) => self.free_block(b),
            // Not ours / double free. Must not unwind or abort from here; count it.
            None => self.foreign_frees += 1,
        }
    }

    fn free_block(&mut self, b: Block) {
        // Zero the whole slot / run, not just layout.size(): the caller may have
        // used the excess we returned, or shrunk the block in place.
        wipe(self.at(b.region, b.off).as_ptr(), b.cap);
        match b.loc {
            Loc::Small { span: sid, slot } => {
                let page = self.page;
                let span = &mut self.spans[sid as usize];
                let was_full = span.used == span.slots(page);
                span.bits[slot as usize / 64] &= !(1 << (slot % 64));
                span.used -= 1;
                let class = (span.shift - MIN_SHIFT) as usize;
                if span.used == 0 {
                    // Every slot is zero, so the page goes back to the page heap as-is.
                    let (r, p) = (span.region as usize, span.page as usize);
                    span.bits = Vec::new();
                    let list = &mut self.partial[class];
                    if let Some(i) = list.iter().position(|&s| s == sid) {
                        list.swap_remove(i);
                    }
                    self.regions[r].pages[p] = Page::Free;
                    self.free_spans.push(sid);
                } else if was_full {
                    // Capacity reserved in new_span, so this never reallocates.
                    self.partial[class].push(sid);
                }
            }
            Loc::Run {
                region,
                page,
                pages,
            } => {
                self.regions[region].pages[page..page + pages].fill(Page::Free);
            }
        }
    }

    // ---------- realloc ----------

    fn moved(
        &mut self,
        b: Block,
        new: Layout,
        keep: usize,
    ) -> Result<(NonNull<u8>, usize), AllocError> {
        let (np, ncap) = self.alloc(new)?;
        // SAFETY: distinct live blocks never overlap; keep <= both sizes.
        unsafe { ptr::copy_nonoverlapping(self.at(b.region, b.off).as_ptr(), np.as_ptr(), keep) };
        // The old block goes through the normal zeroing path.
        self.free_block(b);
        Ok((np, ncap))
    }

    fn grow(
        &mut self,
        addr: usize,
        old: Layout,
        new: Layout,
        zeroed: bool,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let b = self.block(addr).ok_or(AllocError)?;
        if addr.is_multiple_of(new.align()) && new.align() <= self.page {
            if new.size() <= b.cap {
                if zeroed {
                    wipe(
                        self.at(b.region, b.off + old.size()).as_ptr(),
                        new.size() - old.size(),
                    );
                }
                return Ok(slice(self.at(b.region, b.off), b.cap));
            }
            // A run can extend into free pages right after it; those are already zero.
            if let Loc::Run {
                region,
                page,
                pages,
            } = b.loc
            {
                let need = new.size().div_ceil(self.page);
                let meta = &mut self.regions[region].pages;
                if page + need <= meta.len()
                    && meta[page + pages..page + need]
                        .iter()
                        .all(|p| *p == Page::Free)
                {
                    meta[page] = Page::Head(need as u32);
                    meta[page + pages..page + need].fill(Page::Tail);
                    if zeroed {
                        wipe(
                            self.at(b.region, b.off + old.size()).as_ptr(),
                            b.cap - old.size(),
                        );
                    }
                    return Ok(slice(self.at(b.region, b.off), need * self.page));
                }
            }
        }
        // Never realloc in place through the OS: always allocate, copy, then zero
        // and free the old block ourselves. The new block is already zero past
        // old.size(), so grow_zeroed needs nothing extra.
        self.moved(b, new, old.size()).map(|(p, n)| slice(p, n))
    }

    fn shrink(&mut self, addr: usize, new: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let b = self.block(addr).ok_or(AllocError)?;
        if new.size() == 0 {
            self.free_block(b);
            return Ok(slice(dangling(new.align()), 0));
        }
        if !addr.is_multiple_of(new.align()) || new.align() > self.page {
            // Only reachable with a stricter new alignment (Vec never does this).
            return self.moved(b, new, new.size()).map(|(p, n)| slice(p, n));
        }
        wipe(
            self.at(b.region, b.off + new.size()).as_ptr(),
            b.cap - new.size(),
        );
        match b.loc {
            Loc::Small { .. } => Ok(slice(self.at(b.region, b.off), b.cap)),
            Loc::Run {
                region,
                page,
                pages,
            } => {
                // Trailing whole pages are zero now: give them back.
                let keep = new.size().div_ceil(self.page);
                let meta = &mut self.regions[region].pages;
                meta[page] = Page::Head(keep as u32);
                meta[page + keep..page + pages].fill(Page::Free);
                Ok(slice(self.at(b.region, b.off), keep * self.page))
            }
        }
    }

    // ---------- misc ----------

    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<BackingKind, AllocError> {
        let want = bytes.div_ceil(self.page).max(1);
        let free: usize = self
            .regions
            .iter()
            .map(|r| r.pages.iter().filter(|p| **p == Page::Free).count())
            .sum();
        if free < want {
            self.map_region(want - free)?;
        }
        self.weakest.ok_or(AllocError)
    }

    pub(crate) fn backing_kind(&self) -> Option<BackingKind> {
        self.weakest
    }

    pub(crate) fn stats(&self) -> PoolStats {
        let mut s = PoolStats {
            regions: self.regions.len(),
            foreign_frees: self.foreign_frees,
            ..Default::default()
        };
        for r in &self.regions {
            *match r.map.kind {
                BackingKind::MemfdSecret => &mut s.memfd_secret_bytes,
                BackingKind::Mlocked => &mut s.mlocked_bytes,
                BackingKind::Plain => &mut s.plain_bytes,
            } += r.map.len;
            for p in &r.pages {
                match p {
                    Page::Free => s.free_pages += 1,
                    Page::Small(sid) => {
                        let span = &self.spans[*sid as usize];
                        s.small_blocks += span.used as usize;
                        s.small_bytes += (span.used as usize) << span.shift;
                        s.span_pages += 1;
                    }
                    Page::Head(n) => {
                        s.runs += 1;
                        s.run_bytes += *n as usize * self.page;
                    }
                    Page::Tail => {}
                }
            }
        }
        s.dead_bytes = self.dead.iter().map(|d| d.1).sum();
        s
    }

    /// Fork child: the regions do not exist here (MADV_DONTFORK). Forget them
    /// without munmap and fence their addresses off.
    pub(crate) fn reset_after_fork(&mut self) {
        for r in self.regions.drain(..) {
            r.map.tombstone();
            self.dead.push((r.map.base.addr().get(), r.map.len));
        }
        self.spans.clear();
        self.free_spans.clear();
        self.partial.iter_mut().for_each(Vec::clear);
        self.weakest = None;
    }

    #[cfg(test)]
    pub(crate) fn page_size(&self) -> usize {
        self.page
    }

    /// Test-only: read pool memory through the region's own pointer, so that
    /// reading a freed block is not a use of a dangling user pointer.
    #[cfg(test)]
    pub(crate) fn peek(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        let r = self.regions.iter().find(|r| {
            let base = r.map.base.addr().get();
            addr >= base && addr + len <= base + r.map.len
        })?;
        let off = addr - r.map.base.addr().get();
        // SAFETY: inside the region; test code only.
        Some(unsafe { core::slice::from_raw_parts(r.map.base.as_ptr().add(off), len) }.to_vec())
    }

    /// Test-only: with no live allocations, every mapped byte must be zero.
    #[cfg(test)]
    pub(crate) fn all_free_memory_zero(&self) -> bool {
        self.regions.iter().all(|r| {
            r.pages.iter().enumerate().all(|(i, p)| {
                let page = self
                    .peek(r.map.base.addr().get() + i * self.page, self.page)
                    .unwrap();
                match p {
                    Page::Free => page.iter().all(|b| *b == 0),
                    Page::Small(sid) => {
                        let span = &self.spans[*sid as usize];
                        (0..span.slots(self.page) as usize).all(|s| {
                            span.bits[s / 64] & (1 << (s % 64)) != 0
                                || page[s << span.shift..(s + 1) << span.shift]
                                    .iter()
                                    .all(|b| *b == 0)
                        })
                    }
                    _ => true,
                }
            })
        })
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        for r in &self.regions {
            // SAFETY: a Pool is only dropped once nothing borrows it any more.
            unsafe { r.map.unmap() };
        }
    }
}

impl Pool {
    pub(crate) fn new(cfg: PoolConfig, kinds: &[BackingKind], default_min: BackingKind) -> Self {
        Pool(Mutex::new(Inner::new(cfg, kinds, default_min)))
    }

    /// Never panics on poison: an allocator must not unwind.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// SAFETY:
// * blocks stay valid until deallocated/reallocated, or the Pool is dropped
//   (which requires that no `&Pool` allocator is alive);
// * blocks are disjoint and inside one OS mapping;
// * allocate_zeroed is correct because every free byte is zero;
// * failed grow/shrink leave the old block untouched (zeroing only happens
//   after the new block was obtained, or on an in-place path that cannot fail);
// * nothing in here panics on a valid call.
unsafe impl Allocator for Pool {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(slice(layout.dangling_ptr(), 0));
        }
        let (p, n) = self.lock().alloc(layout)?;
        Ok(slice(p, n))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // Free blocks are all zero by construction: no memset.
        self.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            self.lock().dealloc(ptr.addr().get());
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
        self.lock().grow(ptr.addr().get(), old, new, false)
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
        self.lock().grow(ptr.addr().get(), old, new, true)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            return Ok(slice(new.dangling_ptr(), 0));
        }
        self.lock().shrink(ptr.addr().get(), new)
    }
}
