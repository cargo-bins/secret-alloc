//! Refinement tests: long random operation sequences on real heaps. After
//! each step the spec ([`crate::spec`]) takes the same step with the address
//! the heap chose, and the abstraction relation must hold: same live blocks,
//! same contents, every other managed byte zero. The heap's own contracts and
//! invariant are checked on every operation as well.

use crate::spec::Spec;
use crate::sys::Source;
use crate::{SizeClass, SizeClassConfig};
use core::alloc::{Allocator, Layout};
use core::ptr::NonNull;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Never zero, so a byte that survives a free is always caught.
    fn byte(&mut self) -> u8 {
        (self.next() % 255) as u8 + 1
    }
}

/// Mostly small blocks, some runs, now and then an alignment the heap must
/// refuse (above its page size).
fn layout(rng: &mut Rng, page: usize, min: usize) -> Layout {
    let size = min.max(match rng.below(4) {
        0 => 1 + rng.below(16),
        1 => 1 + rng.below(page / 2),
        2 => 1 + rng.below(page),
        _ => 1 + rng.below(4 * page),
    });
    let align = 1 << rng.below(page.trailing_zeros() as usize + 2);
    Layout::from_size_align(size, align).unwrap()
}

struct Run<'h, A: Source> {
    heap: &'h SizeClass<A>,
    spec: Spec,
    /// Layout of each live block, for the calls that need it.
    layouts: Vec<(NonNull<u8>, Layout)>,
    rng: Rng,
    page: usize,
}

impl<A: Source> Run<'_, A> {
    fn check(&self) {
        let g = self.heap.lock();
        if let Err(what) = self
            .spec
            .refined_by(&g.view(), |a, l| g.peek(a, l).expect("inside a chunk"))
        {
            panic!("refinement broken: {what}");
        }
    }

    /// The client fills a block with fresh "secrets".
    fn fill(&mut self, p: NonNull<u8>, len: usize) {
        for off in 0..len {
            let b = self.rng.byte();
            // SAFETY: a live block of `len` bytes that this client owns.
            unsafe { p.add(off).write(b) };
            self.spec.write(p.addr().get(), off, b);
        }
    }

    fn step(&mut self) {
        let page = self.page;
        let pick = |rng: &mut Rng, n| rng.below(n);
        match self.rng.below(10) {
            0..=3 => {
                let l = layout(&mut self.rng, page, 1);
                let r = self.heap.allocate(l);
                let got = r.ok().map(|p| p.cast::<u8>());
                if let Ok(p) = r {
                    assert_eq!(p.len(), l.size(), "exactly the requested length");
                }
                self.spec.allocate(l, got.map(|p| p.addr().get())).unwrap();
                if let Some(p) = got {
                    self.layouts.push((p, l));
                    self.fill(p, l.size());
                }
            }
            _ if self.layouts.is_empty() => {}
            4..=5 => {
                let (p, l) = self
                    .layouts
                    .swap_remove(pick(&mut self.rng, self.layouts.len()));
                // SAFETY: a live block of `l`.
                unsafe { self.heap.deallocate(p, l) };
                self.spec.deallocate(p.addr().get(), l).unwrap();
            }
            k => {
                let i = pick(&mut self.rng, self.layouts.len());
                let (p, old) = self.layouts[i];
                let grow = k <= 7;
                let new = if grow {
                    layout(&mut self.rng, page, old.size())
                } else {
                    let size = 1 + self.rng.below(old.size());
                    let align = 1 << self.rng.below(page.trailing_zeros() as usize + 2);
                    Layout::from_size_align(size, align).unwrap()
                };
                // SAFETY: a live block of `old`; sizes ordered as required.
                let r = unsafe {
                    if grow {
                        self.heap.grow(p, old, new)
                    } else {
                        self.heap.shrink(p, old, new)
                    }
                };
                let got = r.ok().map(|q| q.cast::<u8>());
                let addr = got.map(|q| q.addr().get());
                if grow {
                    self.spec.grow(p.addr().get(), old, new, addr).unwrap();
                } else {
                    self.spec.shrink(p.addr().get(), old, new, addr).unwrap();
                }
                if let Some(q) = got {
                    self.layouts[i] = (q, new);
                    if grow {
                        self.fill(q, new.size());
                    }
                }
            }
        }
    }
}

fn refines<A: Source>(heap: &SizeClass<A>, seed: u64, steps: usize) {
    let page = heap.lock().block_page_size();
    let mut run = Run {
        heap,
        spec: Spec::default(),
        layouts: Vec::new(),
        rng: Rng(seed),
        page,
    };
    for _ in 0..steps {
        run.step();
        run.check();
    }
    assert!(
        !run.spec.blocks().is_empty() || steps < 10,
        "sequence too short"
    );
    for (p, l) in core::mem::take(&mut run.layouts) {
        // SAFETY: a live block of `l`.
        unsafe { heap.deallocate(p, l) };
        run.spec.deallocate(p.addr().get(), l).unwrap();
    }
    // Nothing live: every managed byte must be zero, and no page lost.
    run.check();
    check_nothing_lost(heap);
    assert_eq!(heap.stats().foreign_frees, 0);
}

/// With nothing live, every page is free except at most one kept span per
/// size class: a span that empties out (beyond that one) or a freed run
/// that is not given back would be a leak the spec cannot see.
fn check_nothing_lost<A: Source>(heap: &SizeClass<A>) {
    let page = heap.lock().block_page_size();
    let classes = (page / 2).trailing_zeros() as usize - 3;
    let s = heap.stats();
    assert_eq!((s.small_blocks, s.runs), (0, 0), "nothing is live");
    assert!(
        s.span_pages <= classes,
        "{} empty spans kept for {classes} size classes",
        s.span_pages
    );
}

/// Under Miri, a few steps: enough to run every path with its unsafe code
/// once or twice, not to search for logic bugs.
fn steps(n: usize) -> usize {
    if cfg!(miri) { n / 100 } else { n }
}

/// A fixed buffer (as in `SliceAlloc`), several page sizes.
#[test]
fn fixed_buffer_refines_spec() {
    let cases = [(64, 2048, 1), (256, 8192, 2), (4096, 64 * 1024, 3)];
    for (page, len, seed) in cases.into_iter().take(if cfg!(miri) { 1 } else { 3 }) {
        let mut buf = vec![0u8; len + page];
        let mem = NonNull::from(&mut buf[..]);
        // SAFETY: zeroed, outlives the heap, used by nobody else.
        let heap = unsafe { SizeClass::fixed(mem, page) }.unwrap();
        refines(&heap, seed, steps(3000));
    }
}

/// Over `Global`: no in-place chunk growth, many small chunks.
#[test]
fn heap_over_global_refines_spec() {
    let heap = SizeClass::with_config(
        std::alloc::Global,
        SizeClassConfig {
            chunk_bytes: Some(4096),
            page_bytes: Some(512),
            ..Default::default()
        },
    );
    refines(&heap, 4, steps(3000));
}

/// Over a sys allocator: chunks grow in place, and new ones are taken when
/// the reservation is used up.
#[test]
fn heap_over_sys_refines_spec() {
    let os = crate::backing::page_size();
    let heap = SizeClass::with_config(
        crate::sys::Plain,
        SizeClassConfig {
            chunk_bytes: Some(os),
            region_bytes: Some(8 * os),
            ..Default::default()
        },
    );
    refines(&heap, 5, steps(1500));
}

/// One client call in the exhaustive check: layouts by index into `LAYOUTS`,
/// blocks by index into the live list.
#[derive(Clone, Copy, Debug)]
enum Op {
    Alloc(usize),
    Free(usize),
    Grow(usize, usize),
    Shrink(usize, usize),
}

/// Small blocks of each class, runs, and sizes just past each boundary;
/// alignments up to twice the page (which the heap must refuse).
const SIZES: [usize; 9] = [1, 16, 17, 32, 33, 64, 65, 128, 129];
const ALIGNS: [usize; 4] = [1, 32, 64, 128];
const PAGE: usize = 64;
const HEAP_PAGES: usize = 4;

fn small_layout(i: usize) -> Layout {
    Layout::from_size_align(SIZES[i / ALIGNS.len()], ALIGNS[i % ALIGNS.len()]).unwrap()
}

/// Aligned to the largest alignment asked for, so every replay of a sequence
/// sees the same layout.
#[repr(align(128))]
struct Buf(
    #[expect(dead_code, reason = "read through the heap's pointer")] [u8; HEAP_PAGES * PAGE],
);

/// A tiny heap, the spec, and the client's live blocks after a sequence of
/// calls. Dropped heap first, then its buffer.
struct Small {
    heap: SizeClass<crate::slice::NoSource>,
    _buf: OwnedBuf,
    spec: Spec,
    live: Vec<(NonNull<u8>, Layout)>,
}

/// Owns the heap's buffer through a raw pointer: moving a `Box` would retag
/// it and invalidate the pointer the heap holds (Stacked Borrows).
struct OwnedBuf(NonNull<Buf>);

impl Drop for OwnedBuf {
    fn drop(&mut self) {
        // SAFETY: from Box::leak, dropped once, after the heap.
        drop(unsafe { Box::from_raw(self.0.as_ptr()) });
    }
}

impl Small {
    fn new() -> Self {
        let buf = NonNull::from(Box::leak(Box::new(Buf([0; HEAP_PAGES * PAGE]))));
        let mem = NonNull::slice_from_raw_parts(buf.cast::<u8>(), HEAP_PAGES * PAGE);
        // SAFETY: zeroed, owned by `Small`, dropped after the heap.
        let heap = unsafe { SizeClass::fixed(mem, PAGE) }.unwrap();
        Small {
            heap,
            _buf: OwnedBuf(buf),
            spec: Spec::default(),
            live: Vec::new(),
        }
    }

    fn apply(&mut self, op: Op, fill: u8) {
        let resize = |i: usize, l: usize, grow: bool, s: &mut Self| {
            let (p, old) = s.live[i];
            let new = small_layout(l);
            // SAFETY: a live block of `old`; sizes ordered as required.
            let r = unsafe {
                if grow {
                    s.heap.grow(p, old, new)
                } else {
                    s.heap.shrink(p, old, new)
                }
            };
            let got = r.ok().map(|q| q.cast::<u8>());
            let to = got.map(|q| q.addr().get());
            let step = if grow { Spec::grow } else { Spec::shrink };
            step(&mut s.spec, p.addr().get(), old, new, to).unwrap();
            if let Some(q) = got {
                s.live[i] = (q, new);
                if grow {
                    // Secrets in the added bytes too.
                    s.fill(q, old.size(), new.size(), fill);
                }
            }
        };
        match op {
            Op::Alloc(l) => {
                let l = small_layout(l);
                let got = self.heap.allocate(l).ok().map(|p| p.cast::<u8>());
                self.spec.allocate(l, got.map(|p| p.addr().get())).unwrap();
                if let Some(p) = got {
                    // A whole block of secrets.
                    self.fill(p, 0, l.size(), fill);
                    self.live.push((p, l));
                }
            }
            Op::Free(i) => {
                let (p, l) = self.live.remove(i);
                // SAFETY: a live block of `l`.
                unsafe { self.heap.deallocate(p, l) };
                self.spec.deallocate(p.addr().get(), l).unwrap();
            }
            Op::Grow(i, l) => resize(i, l, true, self),
            Op::Shrink(i, l) => resize(i, l, false, self),
        }
    }

    /// The client writes `fill` into bytes `from..to` of the live block `p`.
    fn fill(&mut self, p: NonNull<u8>, from: usize, to: usize, fill: u8) {
        // SAFETY: a live block of at least `to` bytes.
        unsafe { p.add(from).write_bytes(fill, to - from) };
        for off in from..to {
            self.spec.write(p.addr().get(), off, fill);
        }
    }

    /// With nothing live, no memory may be lost (see [`check_nothing_lost`]),
    /// and any block of up to a page must fit. (The spec lets any call fail,
    /// so this is checked apart from it.)
    fn check_progress(&self) {
        if !self.live.is_empty() {
            return;
        }
        check_nothing_lost(&self.heap);
        for l in (0..SIZES.len() * ALIGNS.len()).map(small_layout) {
            if l.size() <= PAGE && l.align() <= PAGE {
                let p = self.heap.allocate(l).expect("an empty heap has room");
                // SAFETY: just allocated with `l`.
                unsafe { self.heap.deallocate(p.cast(), l) };
            }
        }
    }

    /// What identifies the state (contents aside): the blocks with their
    /// requested lengths, and the bookkeeping's whole internal state.
    fn key(&self) -> (Vec<(usize, usize, usize)>, Vec<u64>) {
        let g = self.heap.lock();
        let view = g.view();
        let base = view.managed[0].0;
        let mut k: Vec<_> = view
            .live
            .iter()
            .map(|&(a, cap)| {
                let len = self
                    .spec
                    .blocks()
                    .iter()
                    .find(|b| b.addr == a)
                    .map_or(0, |b| b.bytes.len());
                (a - base, cap, len)
            })
            .collect();
        k.sort_unstable();
        (k, g.state_key())
    }

    fn check(&self) {
        let g = self.heap.lock();
        if let Err(what) = self
            .spec
            .refined_by(&g.view(), |a, l| g.peek(a, l).unwrap())
        {
            panic!("refinement broken: {what}");
        }
    }
}

fn replay(path: &[Op]) -> Small {
    let mut s = Small::new();
    for (i, op) in path.iter().enumerate() {
        s.apply(*op, i as u8 + 1);
    }
    s
}

/// Model checking by enumeration: from an empty four-page heap, every
/// sequence of calls over the layouts above that reaches a new state, up to
/// `depth` calls, refines the spec (and keeps every contract and invariant).
/// A state is the blocks with their lengths plus the bookkeeping's whole
/// internal state; states that differ only in contents are explored once.
fn explore(depth: usize) -> usize {
    let mut seen = std::collections::HashSet::new();
    let mut frontier = vec![Vec::new()];
    for _ in 0..depth {
        let mut next = Vec::new();
        for path in frontier {
            let live = replay(&path).live;
            let layouts = 0..SIZES.len() * ALIGNS.len();
            let mut ops: Vec<Op> = layouts.clone().map(Op::Alloc).collect();
            for (i, (_, l)) in live.iter().enumerate() {
                ops.push(Op::Free(i));
                for n in layouts.clone() {
                    let size = small_layout(n).size();
                    if size >= l.size() {
                        ops.push(Op::Grow(i, n));
                    }
                    if size <= l.size() {
                        ops.push(Op::Shrink(i, n));
                    }
                }
            }
            for op in ops {
                let mut p = path.clone();
                p.push(op);
                let s = replay(&p);
                s.check();
                if seen.insert(s.key()) {
                    s.check_progress();
                    next.push(p);
                }
            }
        }
        frontier = next;
    }
    seen.len()
}

#[test]
#[cfg_attr(miri, ignore = "hundreds of thousands of sequences")]
fn every_new_state_up_to_four_calls_refines_spec() {
    // 29,525 states.
    assert!(explore(4) > 25_000);
}

/// Depth 5 reaches more paths (e.g. an empty span going back to the page
/// heap): 156,648 states, about 11 s in release builds. CI runs it with
/// `--ignored`.
#[test]
#[ignore = "slow in debug builds; run with --release -- --ignored"]
fn every_new_state_up_to_five_calls_refines_spec() {
    assert!(explore(5) > 150_000);
}

/// The spec lets any call fail; this is the other direction for a fresh
/// heap: the whole heap as one block, and as blocks of each small class.
#[test]
fn fresh_heap_hands_out_all_its_memory() {
    let whole = Layout::from_size_align(HEAP_PAGES * PAGE, PAGE).unwrap();
    let s = Small::new();
    let p = s.heap.allocate(whole).expect("whole heap as one run");
    // SAFETY: just allocated with `whole`.
    unsafe { s.heap.deallocate(p.cast(), whole) };
    for size in [16, 32] {
        let s = Small::new();
        let l = Layout::from_size_align(size, 1).unwrap();
        for _ in 0..HEAP_PAGES * PAGE / size {
            s.heap.allocate(l).expect("every slot of the heap");
        }
    }
}
