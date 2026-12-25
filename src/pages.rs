//! Page bookkeeping for [`SizeClass`](crate::SizeClass): where blocks go
//! inside the memory the heap gives it. Metadata lives on the ordinary heap,
//! so memory outside live blocks stays zero. It never touches block contents;
//! the heap does all zeroing.

use crate::PoolStats;
use core::alloc::Layout;
use core::ptr::NonNull;

/// Why [`Pages::allocate`] or [`Pages::grow_in_place`] did not succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fail {
    /// It would work with at least this many more bytes. For `allocate`, enough
    /// to work in fresh memory; for `grow_in_place`, right after the newest
    /// memory (only asked when the block ends there).
    NeedMemory(usize),
    /// More memory would not help.
    No,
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

/// Page sizes the bookkeeping supports (`Backend::init` checks this too, since
/// a pool's heap is only built at its first allocation, where it must not
/// panic).
pub(crate) fn valid_page_size(page: usize) -> bool {
    page.is_power_of_two() && page >= 64
}

/// A first-fit page heap over contiguous areas, plus power-of-two size classes
/// (16 bytes to half a page) carved out of single pages with a bitmap each.
/// Multi-page blocks grow in place into free pages after them, including
/// memory the heap adds by extending its newest chunk.
pub(crate) struct Pages {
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
    /// Blocks handed out and not freed.
    live: usize,
}

// SAFETY: the raw pointers are only addresses of memory owned by the heap.
unsafe impl Send for Pages {}

impl Pages {
    /// Pages of `page` bytes (a power of two, at least 64), e.g. smaller ones
    /// for a small [`SliceAlloc`](crate::SliceAlloc) buffer. Pages larger than
    /// the OS page work too: memory is used from the first `page` boundary on.
    pub(crate) fn with_page_size(page: usize) -> Self {
        assert!(valid_page_size(page), "bad page size");
        let classes = (page / 2).trailing_zeros().saturating_sub(MIN_SHIFT) as usize + 1;
        Pages {
            page,
            slack: page.saturating_sub(crate::backing::page_size()),
            tail: None,
            areas: Vec::new(),
            spans: Vec::new(),
            free_spans: Vec::new(),
            partial: vec![NONE; classes],
            live: 0,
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

impl Pages {
    pub(crate) fn add(&mut self, mem: NonNull<[u8]>) -> Result<(), Fail> {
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

    pub(crate) fn is_live(&self, ptr: NonNull<u8>) -> bool {
        self.block(ptr.addr().get()).is_some()
    }

    pub(crate) fn bytes_to_map(&self, bytes: usize) -> usize {
        bytes.saturating_add(self.slack)
    }

    pub(crate) fn allocate(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail> {
        let r = self.allocate_block(layout);
        self.live += r.is_ok() as usize;
        r
    }

    /// No block is live.
    pub(crate) fn is_idle(&self) -> bool {
        self.live == 0
    }

    fn allocate_block(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail> {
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

    pub(crate) unsafe fn deallocate(&mut self, ptr: NonNull<u8>, _: Layout) {
        let Some(b) = self.block(ptr.addr().get()) else {
            return;
        };
        self.live -= 1;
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

    pub(crate) unsafe fn grow_in_place(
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

    pub(crate) unsafe fn shrink_in_place(
        &mut self,
        ptr: NonNull<u8>,
        _: Layout,
        new: Layout,
    ) -> bool {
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

    #[cfg(feature = "fork")]
    pub(crate) fn forget_all(&mut self) {
        // Moved or leaked, never freed: this runs in the fork child handler.
        core::mem::forget(core::mem::take(&mut self.areas));
        core::mem::forget(core::mem::take(&mut self.spans));
        self.tail = None;
        self.free_spans.clear();
        self.partial.fill(NONE);
        self.live = 0;
    }

    pub(crate) fn stats(&self, s: &mut PoolStats) {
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
