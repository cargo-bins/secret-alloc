//! Allocation strategies: how blocks are laid out inside the memory a
//! [`Heap`](crate::Heap) gives them. The heap owns the memory, the lock, fork
//! handling and all zeroing; a strategy only does bookkeeping.

use crate::PoolStats;
use core::alloc::Layout;
use core::ptr::NonNull;

/// Why [`Strategy::allocate`] or [`Strategy::grow_in_place`] did not succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fail {
    /// It would work with at least this many more bytes. For `allocate`, the
    /// heap adds that much memory (or more), either right after the newest
    /// memory or as a fresh area, and retries, so ask for enough to work in
    /// fresh memory. For `grow_in_place`, the heap tries to add exactly that
    /// much right after the newest memory and retries; the strategy should
    /// only ask when the block ends there.
    NeedMemory(usize),
    /// More memory would not help (unsupported layout, no room for metadata,
    /// or no in-place path).
    No,
}

/// Bookkeeping for blocks inside memory handed over with [`add`](Self::add).
///
/// The [`Heap`](crate::Heap) zeroes every byte it hands out before passing the
/// block back to the strategy, wipes the tail right after an in-place shrink, and
/// falls back to allocate + copy + wipe whenever an in-place resize fails. So a
/// strategy never needs to know that the data is secret.
///
/// # Safety
///
/// - `allocate` returns a pointer aligned to `layout.align()`, inside memory
///   given to `add`, with `layout.size()` bytes that do not overlap any other
///   live block.
/// - `grow_in_place`/`shrink_in_place` returning `Ok` mean the block now has
///   the new layout at the same address, with the same guarantees.
/// - The heap only passes blocks back with the layout it last got for them.
/// - If [`FREE_IS_ZERO`](Self::FREE_IS_ZERO) is true, the strategy never writes
///   to the memory it manages (metadata lives elsewhere), so memory outside
///   live blocks stays zero.
/// - `shrink_in_place` never writes to the bytes past `new.size()`: the heap
///   wipes them right after, which would destroy anything stored there.
/// - [`forget_all`](Self::forget_all) must not allocate, free or touch the
///   managed memory: it runs in a fork child, where that memory is gone, and
///   for the process-wide pools inside the `fork` child handler, where another
///   thread may have held the allocator's lock. Metadata on the ordinary heap
///   is leaked rather than freed.
/// - The strategy's `Drop` may still read the managed memory: the heap drops
///   the strategy before it unmaps anything. After `forget_all` it must not.
pub unsafe trait Strategy: Send {
    /// See the trait's safety section. Lets the heap skip zeroing for
    /// `allocate_zeroed` and `grow_zeroed`.
    const FREE_IS_ZERO: bool = false;

    /// New memory to manage, zero-filled. Often it directly follows memory
    /// added before (the heap grows its newest region in place when it can).
    /// May allocate metadata on the ordinary heap. On error the memory is not
    /// used, and the heap may unmap it, so the strategy must not keep it; return
    /// an error rather than `Ok` if none of it is usable.
    fn add(&mut self, mem: NonNull<[u8]>) -> Result<(), Fail>;

    /// Whether `ptr` is the start of a live block. The heap checks this before
    /// it wipes and frees, so a double or foreign free inside the managed
    /// memory is counted instead of wiping someone else's block. Return `true`
    /// if the strategy cannot tell.
    fn is_live(&self, ptr: NonNull<u8>) -> bool {
        let _ = ptr;
        true
    }

    /// How much fresh memory [`Heap::reserve`](crate::Heap::reserve) maps so
    /// that `bytes` of it are usable: the same slack the strategy adds to
    /// [`Fail::NeedMemory`], e.g. room to align to its own page. Returning
    /// too little only makes `reserve` less useful, never unsafe.
    fn bytes_to_map(&self, bytes: usize) -> usize {
        bytes
    }

    /// A block for `layout` (`layout.size() > 0`).
    fn allocate(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail>;

    /// # Safety
    /// `ptr` is a live block of this strategy with layout `layout`. Its bytes
    /// are already zero.
    unsafe fn deallocate(&mut self, ptr: NonNull<u8>, layout: Layout);

    /// Grow the block at `ptr` from `old` to `new` without moving it.
    ///
    /// # Safety
    /// `ptr` is a live block with layout `old`; `new.size() >= old.size()`
    /// and `ptr` is aligned to `new.align()`.
    unsafe fn grow_in_place(
        &mut self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<(), Fail> {
        let _ = (ptr, old, new);
        Err(Fail::No)
    }

    /// Shrink the block at `ptr` from `old` to `new` without moving it. Must
    /// not write to the bytes past `new.size()`: the heap wipes them right
    /// after, under the same lock (return `false` if the tail needs metadata).
    ///
    /// # Safety
    /// `ptr` is a live block with layout `old`; `0 < new.size() <= old.size()`
    /// and `ptr` is aligned to `new.align()`.
    unsafe fn shrink_in_place(&mut self, ptr: NonNull<u8>, old: Layout, new: Layout) -> bool {
        let _ = (ptr, old, new);
        false
    }

    /// Forget all memory and blocks (fork child). See the safety section: this
    /// must not free, because the process-wide pools call it inside the
    /// `fork` child handler.
    fn forget_all(&mut self);

    /// Fill in the strategy-specific parts of [`PoolStats`].
    fn stats(&self, stats: &mut PoolStats) {
        let _ = stats;
    }
}

/// Smallest size class: 16 bytes.
const MIN_SHIFT: u32 = 4;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Free,
    /// Page split into slots of one size class; index into `spans`.
    Small(u32),
    /// First page of a run of this many pages.
    Head(u32),
    Tail,
}

struct Area {
    base: NonNull<u8>,
    pages: Vec<Page>,
}

impl Area {
    fn end(&self, page: usize) -> usize {
        self.base.addr().get() + self.pages.len() * page
    }
}

struct Span {
    area: u32,
    page: u32,
    shift: u32,
    used: u32,
    /// One bit per slot; bits past the last slot are pre-set.
    bits: Vec<u64>,
    /// Links in the per-class list of spans with a free slot (no allocation
    /// needed to add or remove, so `deallocate` never allocates).
    prev: u32,
    next: u32,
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
    /// `pages` whole pages starting at page `page` of the block's area.
    Run {
        page: usize,
        pages: usize,
    },
}

#[derive(Clone, Copy)]
struct Block {
    area: usize,
    page_in_area: usize,
    loc: Loc,
}

/// The default strategy: a first-fit page heap over contiguous areas, plus
/// power-of-two size classes (16 bytes to half a page) carved out of single
/// pages with a bitmap each. All metadata lives on the ordinary heap, so free
/// memory stays zero. Multi-page blocks grow in place into free pages after
/// them, including memory the heap adds by extending the newest region.
pub struct SizeClass {
    page: usize,
    /// How far a region start (OS page aligned) can be from a page boundary.
    slack: usize,
    /// Added bytes too few for a whole page yet: the end of the last add,
    /// kept in case the next add continues it.
    tail: Option<(NonNull<u8>, usize)>,
    areas: Vec<Area>,
    spans: Vec<Span>,
    free_spans: Vec<u32>,
    /// Per size class: head of the list of spans with at least one free slot.
    partial: Vec<u32>,
}

// SAFETY: the raw pointers are only addresses of memory owned by the heap.
unsafe impl Send for SizeClass {}

impl Default for SizeClass {
    fn default() -> Self {
        Self::new()
    }
}

impl SizeClass {
    /// Pages of the OS page size.
    pub fn new() -> Self {
        Self::with_page_size(crate::backing::page_size())
    }

    /// Pages of `page` bytes (a power of two, at least 64), e.g. smaller ones
    /// for a small [`SliceAlloc`](crate::SliceAlloc) buffer. Pages larger than
    /// the OS page work too: memory is used from the first `page` boundary on.
    pub fn with_page_size(page: usize) -> Self {
        assert!(page.is_power_of_two() && page >= 64, "bad page size");
        let classes = (page / 2).trailing_zeros().saturating_sub(MIN_SHIFT) as usize + 1;
        SizeClass {
            page,
            slack: page.saturating_sub(crate::backing::page_size()),
            tail: None,
            areas: Vec::new(),
            spans: Vec::new(),
            free_spans: Vec::new(),
            partial: vec![NONE; classes],
        }
    }

    fn at(&self, area: usize, page: usize) -> NonNull<u8> {
        // SAFETY: inside the area; keeps the area's provenance.
        unsafe { self.areas[area].base.add(page * self.page) }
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

    fn alloc_pages(&mut self, n: usize) -> Result<(usize, usize), Fail> {
        for (a, area) in self.areas.iter().enumerate() {
            if let Some(p) = Self::first_fit(&area.pages, n) {
                return Ok((a, p));
            }
        }
        // Ask for the whole run: the heap may have to map a fresh region rather
        // than extend the newest one. If it does extend it, free pages already
        // at its end just make the new run start earlier. A fresh region is only
        // OS page aligned: add enough to reach the first page boundary.
        Err(Fail::NeedMemory(n * self.page + self.slack))
    }

    fn list_push(&mut self, class: usize, sid: u32) {
        let head = self.partial[class];
        let span = &mut self.spans[sid as usize];
        (span.prev, span.next) = (NONE, head);
        if head != NONE {
            self.spans[head as usize].prev = sid;
        }
        self.partial[class] = sid;
    }

    fn list_remove(&mut self, class: usize, sid: u32) {
        let span = &mut self.spans[sid as usize];
        let (prev, next) = (span.prev, span.next);
        (span.prev, span.next) = (NONE, NONE);
        match prev {
            NONE => self.partial[class] = next,
            p => self.spans[p as usize].next = next,
        }
        if next != NONE {
            self.spans[next as usize].prev = prev;
        }
    }

    fn alloc_small(&mut self, shift: u32) -> Result<NonNull<u8>, Fail> {
        let class = (shift - MIN_SHIFT) as usize;
        let sid = match self.partial[class] {
            NONE => self.new_span(shift)?,
            s => s,
        };
        let page = self.page;
        let span = &mut self.spans[sid as usize];
        let (w, word) = span
            .bits
            .iter_mut()
            .enumerate()
            .find(|(_, w)| **w != u64::MAX)
            .ok_or(Fail::No)?;
        let bit = word.trailing_ones();
        *word |= 1 << bit;
        span.used += 1;
        let slot = w * 64 + bit as usize;
        let (area, pg) = (span.area as usize, span.page as usize);
        if span.used == span.slots(page) {
            self.list_remove(class, sid);
        }
        // SAFETY: the slot is inside the span's page.
        Ok(unsafe { self.at(area, pg).add(slot << shift) })
    }

    fn new_span(&mut self, shift: u32) -> Result<u32, Fail> {
        let slots = self.page >> shift;
        let mut bits = Vec::new();
        bits.try_reserve_exact(slots.div_ceil(64))
            .map_err(|_| Fail::No)?;
        bits.resize(slots.div_ceil(64), 0u64);
        if !slots.is_multiple_of(64) {
            *bits.last_mut().unwrap_or(&mut 0) = !0 << (slots % 64);
        }
        self.spans.try_reserve(1).map_err(|_| Fail::No)?;
        // Room for every span id, so freeing a span never reallocates.
        let ids = self.spans.len() + 1;
        self.free_spans
            .try_reserve(ids.saturating_sub(self.free_spans.len()))
            .map_err(|_| Fail::No)?;
        let (a, p) = self.alloc_pages(1)?;
        let span = Span {
            area: a as u32,
            page: p as u32,
            shift,
            used: 0,
            bits,
            prev: NONE,
            next: NONE,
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
        self.areas[a].pages[p] = Page::Small(sid);
        self.list_push((shift - MIN_SHIFT) as usize, sid);
        Ok(sid)
    }

    fn block(&self, addr: usize) -> Option<Block> {
        let (area, a) =
            self.areas.iter().enumerate().find(|(_, a)| {
                addr.wrapping_sub(a.base.addr().get()) < a.pages.len() * self.page
            })?;
        let off = addr - a.base.addr().get();
        let page = off / self.page;
        // Only the exact start of a live block counts.
        let loc = match a.pages[page] {
            Page::Small(sid) => {
                let span = &self.spans[sid as usize];
                let slot = (off % self.page) >> span.shift;
                let live = span.bits[slot / 64] & (1 << (slot % 64)) != 0;
                if !live || off % self.page != slot << span.shift {
                    return None;
                }
                Loc::Small {
                    span: sid,
                    slot: slot as u32,
                }
            }
            Page::Head(n) if off.is_multiple_of(self.page) => Loc::Run {
                page,
                pages: n as usize,
            },
            _ => return None,
        };
        Some(Block {
            area,
            page_in_area: page,
            loc,
        })
    }

    /// Test-only: with no live allocations, every managed byte must be zero.
    #[cfg(test)]
    pub(crate) fn all_free_memory_zero(&self) -> bool {
        self.areas.iter().enumerate().all(|(a, area)| {
            area.pages.iter().enumerate().all(|(i, p)| {
                // SAFETY: test code; whole managed pages.
                let page =
                    unsafe { core::slice::from_raw_parts(self.at(a, i).as_ptr(), self.page) };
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

// SAFETY: see the comments on each method; metadata lives on the ordinary heap.
unsafe impl Strategy for SizeClass {
    const FREE_IS_ZERO: bool = true;

    fn add(&mut self, mem: NonNull<[u8]>) -> Result<(), Fail> {
        // Use whole pages only. Bytes left at the end are kept for the next add
        // if it continues this one (the heap extending the region in place).
        let (mut ptr, mut len) = (mem.cast::<u8>(), mem.len());
        let start = ptr.addr().get();
        let continues = match self.tail {
            Some((t, t_len)) if t.addr().get() + t_len == start => {
                (ptr, len) = (t, t_len + len);
                true
            }
            _ => self.areas.last().is_some_and(|a| a.end(self.page) == start),
        };
        let start = ptr.addr().get();
        let skip = start.next_multiple_of(self.page) - start;
        let n = len.saturating_sub(skip) / self.page;
        if n == 0 {
            if !continues {
                return Err(Fail::No);
            }
            self.tail = Some((ptr, len));
            return Ok(());
        }
        u32::try_from(n).map_err(|_| Fail::No)?;
        // SAFETY: skip + n * page <= len, inside the memory added so far.
        let (base, rest) = unsafe { (ptr.add(skip), ptr.add(skip + n * self.page)) };
        let rest_len = len - skip - n * self.page;
        if let Some(last) = self.areas.last_mut()
            && last.end(self.page) == base.addr().get()
            && u32::try_from(last.pages.len() + n).is_ok()
        {
            last.pages.try_reserve(n).map_err(|_| Fail::No)?;
            last.pages.resize(last.pages.len() + n, Page::Free);
        } else {
            let mut pages = Vec::new();
            pages.try_reserve_exact(n).map_err(|_| Fail::No)?;
            pages.resize(n, Page::Free);
            self.areas.try_reserve(1).map_err(|_| Fail::No)?;
            self.areas.push(Area { base, pages });
        }
        self.tail = (rest_len > 0).then_some((rest, rest_len));
        Ok(())
    }

    fn is_live(&self, ptr: NonNull<u8>) -> bool {
        self.block(ptr.addr().get()).is_some()
    }

    fn bytes_to_map(&self, bytes: usize) -> usize {
        bytes.saturating_add(self.slack)
    }

    fn allocate(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail> {
        let need = layout.size().max(layout.align());
        if need <= self.page / 2 {
            let shift = need.next_power_of_two().trailing_zeros().max(MIN_SHIFT);
            self.alloc_small(shift)
        } else if layout.align() <= self.page {
            let n = layout.size().div_ceil(self.page);
            let (a, p) = self.alloc_pages(n)?;
            let pages = &mut self.areas[a].pages;
            pages[p] = Page::Head(n as u32);
            pages[p + 1..p + n].fill(Page::Tail);
            Ok(self.at(a, p))
        } else {
            Err(Fail::No)
        }
    }

    unsafe fn deallocate(&mut self, ptr: NonNull<u8>, _: Layout) {
        let Some(b) = self.block(ptr.addr().get()) else {
            return;
        };
        match b.loc {
            Loc::Small { span: sid, slot } => {
                let page = self.page;
                let span = &mut self.spans[sid as usize];
                // Full spans are not in the list (alloc_small takes them out).
                let was_full = span.used == span.slots(page);
                span.bits[slot as usize / 64] &= !(1 << (slot % 64));
                span.used -= 1;
                let (class, empty) = ((span.shift - MIN_SHIFT) as usize, span.used == 0);
                let only = self.partial[class] == sid && span.next == NONE;
                if was_full {
                    self.list_push(class, sid);
                } else if empty && !only {
                    // Every slot is zero, so the page goes back to the page heap
                    // as-is. The last span of a class stays, to avoid churn.
                    self.list_remove(class, sid);
                    let span = &mut self.spans[sid as usize];
                    span.bits = Vec::new();
                    self.areas[b.area].pages[b.page_in_area] = Page::Free;
                    // new_span keeps capacity for every span id, so no reallocation.
                    self.free_spans.push(sid);
                }
            }
            Loc::Run { page, pages } => {
                self.areas[b.area].pages[page..page + pages].fill(Page::Free);
            }
        }
    }

    unsafe fn grow_in_place(
        &mut self,
        ptr: NonNull<u8>,
        _: Layout,
        new: Layout,
    ) -> Result<(), Fail> {
        let b = self.block(ptr.addr().get()).ok_or(Fail::No)?;
        if new.align() > self.page {
            return Err(Fail::No);
        }
        match b.loc {
            Loc::Small { span, .. } => {
                // Stays in its slot if it fits.
                if new.size() <= 1 << self.spans[span as usize].shift {
                    Ok(())
                } else {
                    Err(Fail::No)
                }
            }
            Loc::Run { page, pages } => {
                // Extend into free pages right after it; those are zero.
                let need = new.size().div_ceil(self.page);
                let meta = &mut self.areas[b.area].pages;
                let free_after = meta[page + pages..]
                    .iter()
                    .take_while(|p| **p == Page::Free)
                    .count();
                if pages + free_after >= need {
                    meta[page] = Page::Head(need as u32);
                    meta[page + pages..page + need].fill(Page::Tail);
                    Ok(())
                } else if page + pages + free_after == meta.len() && b.area == self.areas.len() - 1
                {
                    // At the end of the newest area: more memory there helps.
                    Err(Fail::NeedMemory((need - pages - free_after) * self.page))
                } else {
                    Err(Fail::No)
                }
            }
        }
    }

    unsafe fn shrink_in_place(&mut self, ptr: NonNull<u8>, _: Layout, new: Layout) -> bool {
        let Some(b) = self.block(ptr.addr().get()) else {
            return false;
        };
        if new.align() > self.page {
            return false;
        }
        match b.loc {
            // Stays in its slot.
            Loc::Small { .. } => true,
            Loc::Run { page, pages } => {
                // Trailing whole pages: the heap wipes them before it unlocks.
                let keep = new.size().div_ceil(self.page);
                let meta = &mut self.areas[b.area].pages;
                meta[page] = Page::Head(keep as u32);
                meta[page + keep..page + pages].fill(Page::Free);
                true
            }
        }
    }

    fn forget_all(&mut self) {
        // Moved or leaked, never freed: see the trait's safety section.
        core::mem::forget(core::mem::take(&mut self.areas));
        core::mem::forget(core::mem::take(&mut self.spans));
        self.tail = None;
        self.free_spans.clear();
        self.partial.fill(NONE);
    }

    fn stats(&self, s: &mut PoolStats) {
        for a in &self.areas {
            for p in &a.pages {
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
    }
}
