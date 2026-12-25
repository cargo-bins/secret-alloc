//! Page bookkeeping for [`SizeClass`](crate::SizeClass): where blocks go
//! inside the memory the heap gives it. Metadata lives on the ordinary heap,
//! so memory outside live blocks stays zero. It never touches block contents;
//! the heap does all zeroing.

use crate::PoolStats;
use crate::contract::{ensures, is_zero, requires};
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

/// The size class (as a shift) of a small block: the smallest power of two,
/// at least 16, that holds `layout`'s size and alignment.
///
/// The contracts of these arithmetic helpers are proved for every input by
/// the Kani harnesses in `src/proofs.rs`, and checked in debug builds.
pub(crate) fn size_class(layout: Layout) -> u32 {
    requires!(layout.size() != 0 && layout.size().max(layout.align()) <= 1 << 30);
    let need = layout.size().max(layout.align());
    let shift = need.next_power_of_two().trailing_zeros().max(MIN_SHIFT);
    ensures!(
        1 << shift >= layout.size() && (1usize << shift).is_multiple_of(layout.align()),
        "the slot holds the block and is aligned for it"
    );
    ensures!(
        shift == MIN_SHIFT || 1 << (shift - 1) < need,
        "no smaller class would do"
    );
    shift
}

/// Whole pages of `page` bytes in the `len` bytes at `start`: how many bytes
/// to skip to the first page boundary, and how many pages follow.
pub(crate) fn whole_pages(start: usize, len: usize, page: usize) -> (usize, usize) {
    requires!(page.is_power_of_two());
    requires!(
        start.checked_add(len).is_some(),
        "memory does not wrap around"
    );
    let skip = start.wrapping_neg() & (page - 1);
    let n = len.saturating_sub(skip) / page;
    ensures!(skip < page);
    ensures!(
        n == 0 || (start + skip).is_multiple_of(page) && skip + n * page <= len,
        "the pages are aligned and inside the memory"
    );
    ensures!(
        len.saturating_sub(skip) - n * page < page,
        "as many pages as fit"
    );
    (skip, n)
}

/// The slot that starts at offset `off` of a span page with slots of
/// `1 << shift` bytes; `None` if `off` is not the start of a slot.
pub(crate) fn slot_at(off: usize, shift: u32) -> Option<usize> {
    requires!(shift < usize::BITS);
    let slot = off >> shift;
    let r = (slot << shift == off).then_some(slot);
    ensures!(
        r.map_or(!off.is_multiple_of(1 << shift), |s| s << shift == off),
        "exactly the slot starts decode, each to its own slot"
    );
    r
}

/// Bits set in the last bitmap word of a span with `slots` slots: those past
/// the last slot, so a full word means a full span.
pub(crate) fn last_word_padding(slots: usize) -> u64 {
    requires!(slots != 0);
    let r = match slots % 64 {
        0 => 0,
        r => !0 << r,
    };
    // Bit `b` of the last word is slot `(slots - 1) / 64 * 64 + b`.
    ensures!(
        (0..64).all(|b| (r >> b & 1 != 0) == ((slots - 1) / 64 * 64 + b >= slots)),
        "exactly the bits past the last slot are set"
    );
    r
}

/// Pages of `page` bytes needed for `size` bytes.
pub(crate) fn pages_for(size: usize, page: usize) -> usize {
    // Layout sizes are at most isize::MAX, so rounding up cannot overflow.
    requires!(size != 0 && size <= isize::MAX as usize && page <= 1 << 30);
    let n = size.div_ceil(page);
    ensures!(
        n >= 1 && (n - 1) * page < size && size <= n * page,
        "enough pages, and not one more"
    );
    n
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
    page.is_power_of_two() && (64..=1 << 30).contains(&page)
}

/// Proof that `ptr` is the start of a live block of these [`Pages`], from
/// [`Pages::live`]. It holds the bookkeeping's `&mut`, so nothing can free,
/// move or resize the block while the proof exists, and it is used up by the
/// operation it enables. The operations on a live block take it instead of an
/// `unsafe` "`ptr` is live" precondition: the type checker checks the proof.
pub(crate) struct Live<'a> {
    pages: &'a mut Pages,
    ptr: NonNull<u8>,
    b: Block,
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
    /// Pages of `page` bytes (a power of two, 64 bytes to 1 GiB), e.g. smaller ones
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

    #[cfg(test)]
    pub(crate) fn page_size(&self) -> usize {
        self.page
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
        if let Some(last) = bits.last_mut() {
            *last = last_word_padding(slots);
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
                let slot = slot_at(off % self.page, span.shift)?;
                if span.bits[slot / 64] & (1 << (slot % 64)) == 0 {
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

    /// Usable bytes of a live block: its slot or its run.
    fn capacity(&self, b: Block) -> usize {
        match b.loc {
            Loc::Small { span, .. } => 1 << self.spans[span as usize].shift,
            Loc::Run { pages, .. } => pages * self.page,
        }
    }

    /// The bookkeeping's invariant, checked after every heap operation in
    /// tests (see [`crate::contract`]):
    /// - areas are page aligned, non-empty and disjoint;
    /// - each area's pages are free pages, single-page spans that point back
    ///   at their page, and runs (a `Head(n)` and `n - 1` `Tail`s) that end
    ///   inside the area;
    /// - every span in use has a consistent bitmap and count, and is in its
    ///   class's free-slot list exactly when it has a free slot;
    /// - unused span ids are distinct, and `free_spans` has room for every
    ///   span id, so freeing never allocates;
    /// - `live` counts the live blocks.
    pub(crate) fn invariant(&self) -> Result<(), &'static str> {
        // Which span ids are free (each at most once).
        let mut free = vec![false; self.spans.len()];
        for &sid in &self.free_spans {
            let f = free
                .get_mut(sid as usize)
                .ok_or("free span id out of range")?;
            if core::mem::replace(f, true) {
                return Err("span id freed twice");
            }
        }
        let used_spans = self.areas_invariant(&free)?;
        self.spans_invariant(&free)?;
        self.lists_invariant(&free, used_spans)?;
        let mut st = PoolStats::default();
        self.stats(&mut st);
        if self.live != st.small_blocks + st.runs {
            return Err("live count is not the number of live blocks");
        }
        Ok(())
    }

    /// Areas and their pages; returns how many pages are spans.
    fn areas_invariant(&self, free: &[bool]) -> Result<usize, &'static str> {
        let page = self.page;
        let mut used_spans = 0;
        for (i, a) in self.areas.iter().enumerate() {
            let base = a.base.addr().get();
            if !base.is_multiple_of(page) || a.pages.is_empty() {
                return Err("area not page aligned, or empty");
            }
            if self.areas[..i]
                .iter()
                .any(|o| base < o.end(page) && o.base.addr().get() < a.end(page))
            {
                return Err("areas overlap");
            }
            // One pass: `tails` counts the run pages still to come.
            let mut tails = 0;
            for (j, p) in a.pages.iter().enumerate() {
                match *p {
                    Page::Tail if tails > 0 => tails -= 1,
                    Page::Tail => return Err("tail page outside a run"),
                    _ if tails > 0 => return Err("run pages are not tails"),
                    Page::Free => {}
                    Page::Head(0) => return Err("empty run"),
                    Page::Head(n) => tails = n - 1,
                    Page::Small(sid) => {
                        let s = self.spans.get(sid as usize).ok_or("no such span")?;
                        if (s.area as usize, s.page as usize) != (i, j) || free[sid as usize] {
                            return Err("span does not point back at its page");
                        }
                        used_spans += 1;
                    }
                }
            }
            if tails > 0 {
                return Err("run ends past its area");
            }
        }
        Ok(used_spans)
    }

    fn spans_invariant(&self, free: &[bool]) -> Result<(), &'static str> {
        let page = self.page;
        for (sid, s) in self.spans.iter().enumerate() {
            if free[sid] {
                continue;
            }
            let at = self
                .areas
                .get(s.area as usize)
                .and_then(|a| a.pages.get(s.page as usize));
            if at != Some(&Page::Small(sid as u32)) {
                return Err("span in use is not on its page");
            }
            if s.shift < MIN_SHIFT || 1 << s.shift > page / 2 {
                return Err("span size class out of range");
            }
            let slots = s.slots(page) as usize;
            if s.bits.len() != slots.div_ceil(64) {
                return Err("span bitmap has the wrong length");
            }
            let (pad, mask) = (s.bits.len() * 64 - slots, last_word_padding(slots));
            if s.bits[s.bits.len() - 1] & mask != mask {
                return Err("span bitmap padding not set");
            }
            let set: u32 = s.bits.iter().map(|w| w.count_ones()).sum();
            if (set as usize).checked_sub(pad) != Some(s.used as usize) {
                return Err("span count differs from its bitmap");
            }
        }
        Ok(())
    }

    /// Each class's list: well linked, and exactly its spans with a free slot.
    /// Span ids are each in use (`used_spans`) or free, and freeing never
    /// allocates.
    fn lists_invariant(&self, free: &[bool], used_spans: usize) -> Result<(), &'static str> {
        let page = self.page;
        let mut listed = 0;
        for (class, &head) in self.partial.iter().enumerate() {
            let (mut prev, mut sid) = (NONE, head);
            while sid != NONE {
                let s = self.spans.get(sid as usize).ok_or("list names no span")?;
                if s.prev != prev
                    || (s.shift - MIN_SHIFT) as usize != class
                    || s.used >= s.slots(page)
                    || free[sid as usize]
                {
                    return Err("free-slot list broken");
                }
                listed += 1;
                if listed > self.spans.len() {
                    return Err("free-slot list has a cycle");
                }
                (prev, sid) = (sid, s.next);
            }
        }
        let open = self
            .spans
            .iter()
            .enumerate()
            .filter(|(i, s)| !free[*i] && s.used < s.slots(page))
            .count();
        if listed != open {
            return Err("a span with a free slot is not listed");
        }
        if used_spans + self.free_spans.len() != self.spans.len() {
            return Err("span ids neither in use nor free");
        }
        if self.free_spans.capacity() < self.spans.len() {
            return Err("freeing a span could allocate");
        }
        Ok(())
    }

    /// Start and length of each area (all managed memory).
    pub(crate) fn areas(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.areas
            .iter()
            .map(|a| (a.base.addr().get(), a.pages.len() * self.page))
    }

    /// For the exhaustive check: everything that decides what the bookkeeping
    /// does next, with addresses relative to the first area. Two states with
    /// the same key behave the same from then on.
    #[cfg(test)]
    pub(crate) fn state_key(&self) -> Vec<u64> {
        let base = self.areas.first().map_or(0, |a| a.base.addr().get());
        let mut k = Vec::new();
        for a in &self.areas {
            k.push((a.base.addr().get() - base) as u64);
            k.extend(a.pages.iter().map(|p| match *p {
                Page::Free => 0,
                Page::Tail => 1,
                Page::Head(n) => 2 | (n as u64) << 8,
                Page::Small(sid) => 3 | (sid as u64) << 8,
            }));
        }
        k.push(u64::MAX);
        for s in &self.spans {
            k.extend([s.area, s.page, s.shift, s.used, s.prev, s.next].map(u64::from));
            k.push(s.bits.len() as u64);
            k.extend(&s.bits);
        }
        k.push(u64::MAX);
        k.extend(self.free_spans.iter().map(|&s| u64::from(s)));
        k.push(u64::MAX);
        k.extend(self.partial.iter().map(|&s| u64::from(s)));
        k.extend(
            self.tail
                .map(|(t, l)| [(t.addr().get() - base) as u64, l as u64])
                .into_iter()
                .flatten(),
        );
        k
    }

    /// For the refinement checks: start and usable length of each live block.
    #[cfg(test)]
    pub(crate) fn live_blocks(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (a, area) in self.areas.iter().enumerate() {
            for (i, p) in area.pages.iter().enumerate() {
                let base = self.at(a, i).addr().get();
                match *p {
                    Page::Small(sid) => {
                        let s = &self.spans[sid as usize];
                        for slot in 0..s.slots(self.page) as usize {
                            if s.bits[slot / 64] & (1 << (slot % 64)) != 0 {
                                out.push((base + (slot << s.shift), 1 << s.shift));
                            }
                        }
                    }
                    Page::Head(n) => out.push((base, n as usize * self.page)),
                    Page::Free | Page::Tail => {}
                }
            }
        }
        out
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
    /// Take `mem` (zeroed, and not managed yet) for blocks.
    pub(crate) fn add(&mut self, mem: NonNull<[u8]>) -> Result<(), Fail> {
        // SAFETY: the caller hands the memory over; nobody else uses it.
        requires!(
            unsafe { is_zero(mem.cast(), mem.len()) },
            "memory added to the heap is zero"
        );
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
        let (skip, n) = whole_pages(start, len, self.page);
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

    /// The proof that `ptr` starts a live block, if it does.
    pub(crate) fn live(&mut self, ptr: NonNull<u8>) -> Option<Live<'_>> {
        let b = self.block(ptr.addr().get())?;
        Some(Live {
            pages: self,
            ptr,
            b,
        })
    }

    pub(crate) fn bytes_to_map(&self, bytes: usize) -> usize {
        bytes.saturating_add(self.slack)
    }

    /// A new block for `layout` (size > 0), aligned, of at least its size,
    /// disjoint from every live block (by the invariant).
    pub(crate) fn allocate(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail> {
        requires!(layout.size() != 0);
        let r = self.allocate_inner(layout);
        if let Ok(p) = r {
            self.live += 1;
            ensures!(
                p.addr().get().is_multiple_of(layout.align()),
                "new block is aligned"
            );
            ensures!(
                self.block(p.addr().get())
                    .is_some_and(|b| self.capacity(b) >= layout.size()),
                "new block is live and large enough"
            );
        }
        r
    }

    /// No block is live.
    pub(crate) fn is_idle(&self) -> bool {
        self.live == 0
    }

    fn allocate_inner(&mut self, layout: Layout) -> Result<NonNull<u8>, Fail> {
        if layout.size().max(layout.align()) <= self.page / 2 {
            self.alloc_small(size_class(layout))
        } else if layout.align() <= self.page {
            let n = pages_for(layout.size(), self.page);
            let (a, p) = self.alloc_pages(n)?;
            let pages = &mut self.areas[a].pages;
            pages[p] = Page::Head(n as u32);
            pages[p + 1..p + n].fill(Page::Tail);
            Ok(self.at(a, p))
        } else {
            Err(Fail::No)
        }
    }

    fn free(&mut self, b: Block) {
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

    fn grow(&mut self, b: Block, new: Layout) -> Result<(), Fail> {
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
                let need = pages_for(new.size(), self.page);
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

    fn shrink(&mut self, b: Block, new: Layout) -> bool {
        if new.align() > self.page {
            return false;
        }
        match b.loc {
            // Stays in its slot.
            Loc::Small { .. } => true,
            Loc::Run { page, pages } => {
                // Trailing whole pages: the heap wipes them before it unlocks.
                let keep = pages_for(new.size(), self.page);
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

impl Live<'_> {
    /// Usable bytes from the start of the block.
    pub(crate) fn capacity(&self) -> usize {
        self.pages.capacity(self.b)
    }

    /// Free the block. Its memory must be zero again (the heap wipes it).
    pub(crate) fn deallocate(self) {
        let (pages, b, addr) = (self.pages, self.b, self.ptr.addr().get());
        // SAFETY: a live block, which the heap does not use any more.
        requires!(
            unsafe { is_zero(self.ptr, pages.capacity(b)) },
            "freed block is zero"
        );
        pages.free(b);
        ensures!(pages.block(addr).is_none(), "freed block is not live");
    }

    /// Make the block at least `new.size()` bytes without moving it. The
    /// added bytes were free, so they are zero.
    pub(crate) fn grow_in_place(self, new: Layout) -> Result<(), Fail> {
        let (pages, b, addr) = (self.pages, self.b, self.ptr.addr().get());
        let r = pages.grow(b, new);
        ensures!(
            pages
                .block(addr)
                .is_some_and(|b| r.is_err() || pages.capacity(b) >= new.size()),
            "grown block is live, at the same address, and large enough"
        );
        r
    }

    /// Make the block `new.size()` bytes (0 < size <= its capacity) without
    /// moving it, if `new.align()` allows. Pages it no longer needs become
    /// free: the heap must wipe them before anyone else can allocate.
    pub(crate) fn shrink_in_place(self, new: Layout) -> bool {
        requires!(new.size() != 0 && new.size() <= self.capacity());
        let (pages, b, addr) = (self.pages, self.b, self.ptr.addr().get());
        let r = pages.shrink(b, new);
        ensures!(
            pages
                .block(addr)
                .is_some_and(|b| pages.capacity(b) >= new.size()),
            "shrunk block is live and keeps the new size"
        );
        r
    }
}
