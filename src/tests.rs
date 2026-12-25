use super::*;
#[allow(unused_imports)]
use crate::{
    heap::SizeClassConfig,
    reclaim::{Idle, Reclaim},
    slice::SliceAlloc,
    sys::Source,
    wrap::ZeroOnDealloc,
};

/// Test data only; never a real secret.
const PATTERN: u8 = 0xA5;

/// Pool-logic tests use ordinary pages: on newer kernels memfd_secret is
/// charged per user, and parallel tests would eat each other's budget.
fn pool_new(cfg: HeapConfig, kinds: &[BackingKind], min: BackingKind) -> Pool {
    Pool::from_parts(&cfg, kinds, min)
}

fn plain() -> Pool {
    pool_new(HeapConfig::default(), Plain::KINDS, Plain::DEFAULT_MIN)
}

fn auto(cfg: HeapConfig) -> Pool {
    pool_new(cfg, Auto::KINDS, Auto::DEFAULT_MIN)
}

fn zero(pool: &Pool, addr: usize, len: usize) -> bool {
    pool.lock()
        .peek(addr, len)
        .expect("inside pool")
        .iter()
        .all(|b| *b == 0)
}

#[test]
fn allocate_zeroed_and_reuse_is_zero() {
    let pool = plain();
    for size in [1, 16, 17, 100, 2048, 4096, 10_000] {
        let l = Layout::from_size_align(size, 8).unwrap();
        let p = pool.allocate_zeroed(l).unwrap();
        assert!(p.len() >= size);
        unsafe {
            assert!(p.as_ref().iter().all(|b| *b == 0));
            // Dirty the whole returned slice (including excess), free, take it again.
            p.cast::<u8>().as_ptr().write_bytes(PATTERN, p.len());
            pool.deallocate(p.cast(), l);
        }
        let q = pool.allocate(l).unwrap();
        assert_eq!(q.cast::<u8>(), p.cast::<u8>(), "same slot reused");
        unsafe {
            assert!(
                q.as_ref().iter().all(|b| *b == 0),
                "free block was not zero (size {size})"
            );
            pool.deallocate(q.cast(), l);
        }
    }
    assert!(pool.lock().all_free_memory_zero());
}

#[test]
fn exact_length_is_handed_out_and_wiped() {
    let pool = plain();
    let l = Layout::from_size_align(20, 1).unwrap();
    let p = pool.allocate(l).unwrap();
    // No excess: the caller can never write past what the heap wipes.
    assert_eq!(p.len(), 20);
    let addr = p.cast::<u8>().addr().get();
    unsafe {
        p.cast::<u8>().as_ptr().write_bytes(PATTERN, 20);
        pool.deallocate(p.cast(), l);
    }
    // The whole 32-byte slot is zero again.
    assert!(zero(&pool, addr, 32));
}

#[test]
fn vec_growth_leaves_no_copies() {
    let pool = plain();
    let mut v: Vec<u8, _> = Vec::new_in(&pool);
    let mut moves = 0;
    let mut last = (v.as_ptr().addr(), v.capacity());
    for i in 0..20_000u32 {
        v.push(PATTERN ^ i as u8);
        let now = (v.as_ptr().addr(), v.capacity());
        if now.0 != last.0 && last.1 != 0 {
            moves += 1;
            // The old block (whole slot/run) must be zero right after the move.
            let cap = last.1.next_power_of_two().max(16);
            let pg = pool.lock().page_size();
            let span = if cap <= pg / 2 {
                cap
            } else {
                last.1.div_ceil(pg) * pg
            };
            assert!(
                zero(&pool, last.0, span),
                "old block at move {moves} not wiped"
            );
        }
        last = now;
    }
    assert!(moves >= 3, "expected several moves, got {moves}");
    drop(v);
    assert!(pool.lock().all_free_memory_zero());
}

#[test]
fn large_runs_grow_in_place_when_followed_by_free_pages() {
    let pool = plain();
    let pg = pool.lock().page_size();
    let mut v: Vec<u8, _> = Vec::with_capacity_in(2 * pg, &pool);
    let p0 = v.as_ptr();
    v.resize(2 * pg, PATTERN);
    v.reserve_exact(2 * pg); // 4 pages, next pages in the 64 KiB region are free
    assert_eq!(v.as_ptr(), p0, "run should have been extended in place");
    assert!(v.iter().all(|b| *b == PATTERN));
}

#[test]
fn shrink_wipes_tail_and_returns_pages() {
    let pool = plain();
    let pg = pool.lock().page_size();

    // Small slot: pointer kept, tail zeroed.
    let mut v: Vec<u8, _> = Vec::with_capacity_in(64, &pool);
    v.resize(64, PATTERN);
    let p = v.as_ptr().addr();
    v.truncate(10);
    v.shrink_to_fit();
    assert_eq!(v.as_ptr().addr(), p);
    assert!(zero(&pool, p + 10, 54));
    assert!(v.iter().all(|b| *b == PATTERN));

    // Run: trailing pages are zeroed and given back.
    let mut w: Vec<u8, _> = Vec::with_capacity_in(4 * pg, &pool);
    w.resize(4 * pg, PATTERN);
    let q = w.as_ptr().addr();
    let before = pool.lock().stats().free_pages;
    w.truncate(pg + 1);
    w.shrink_to_fit();
    assert_eq!(w.as_ptr().addr(), q);
    assert_eq!(pool.lock().stats().free_pages, before + 2);
    assert!(zero(&pool, q + pg + 1, 3 * pg - 1));

    // shrink to zero frees.
    w.clear();
    w.shrink_to_fit();
    assert!(zero(&pool, q, pg));
}

#[test]
fn shrink_with_stricter_alignment_moves() {
    let pool = plain();
    // 64-byte slots are 64-aligned; ask for 32 bytes at 128 alignment.
    let old = Layout::from_size_align(64, 8).unwrap();
    let new = Layout::from_size_align(32, 128).unwrap();
    let mut seen_unaligned = false;
    let mut held = Vec::new();
    for _ in 0..4 {
        let p = pool.allocate(old).unwrap();
        if !p.cast::<u8>().addr().get().is_multiple_of(128) {
            seen_unaligned = true;
            unsafe {
                p.cast::<u8>().as_ptr().write_bytes(PATTERN, 64);
                let q = pool.shrink(p.cast(), old, new).unwrap();
                assert_eq!(q.cast::<u8>().addr().get() % 128, 0);
                assert!(q.as_ref()[..32].iter().all(|b| *b == PATTERN));
                assert!(zero(&pool, p.cast::<u8>().addr().get(), 64));
                pool.deallocate(q.cast(), new);
            }
        } else {
            held.push(p);
        }
    }
    assert!(seen_unaligned);
    for p in held {
        unsafe { pool.deallocate(p.cast(), old) };
    }
    assert!(pool.lock().all_free_memory_zero());
}

#[test]
fn alignment_limits_and_zero_size() {
    let pool = plain();
    let pg = pool.lock().page_size();
    let a = pool
        .allocate(Layout::from_size_align(8, pg).unwrap())
        .unwrap();
    assert_eq!(a.cast::<u8>().addr().get() % pg, 0);
    assert!(
        pool.allocate(Layout::from_size_align(8, 2 * pg).unwrap())
            .is_err()
    );
    let z = pool
        .allocate(Layout::from_size_align(0, 64).unwrap())
        .unwrap();
    assert_eq!(z.len(), 0);
    unsafe {
        pool.deallocate(z.cast(), Layout::from_size_align(0, 64).unwrap());
        pool.deallocate(a.cast(), Layout::from_size_align(8, pg).unwrap());
    }
    assert_eq!(pool.lock().stats().foreign_frees, 0);
}

#[test]
fn box_drop_wipes() {
    let pool = plain();
    let b = Box::new_in([PATTERN; 48], &pool);
    let addr = (&raw const *b).addr();
    drop(b);
    assert!(zero(&pool, addr, 64));
}

#[test]
fn small_alloc_free_loop_keeps_one_span() {
    let pool = plain();
    let l = Layout::new::<[u8; 32]>();
    for _ in 0..100 {
        let p = pool.allocate(l).unwrap();
        unsafe { pool.deallocate(p.cast(), l) };
    }
    let s = pool.lock().stats();
    assert_eq!((s.span_pages, s.small_blocks), (1, 0));
    // A second span empties out: it goes back, the first stays.
    let slots = pool.lock().page_size() / 32;
    let ps: Vec<_> = (0..slots + 1).map(|_| pool.allocate(l).unwrap()).collect();
    assert_eq!(pool.lock().stats().span_pages, 2);
    for p in ps {
        unsafe { pool.deallocate(p.cast(), l) };
    }
    assert_eq!(pool.lock().stats().span_pages, 1);
    assert!(pool.lock().all_free_memory_zero());
}

#[test]
fn double_free_is_counted_not_fatal() {
    let pool = plain();
    let l = Layout::new::<u64>();
    let p = pool.allocate(l).unwrap();
    unsafe {
        pool.deallocate(p.cast(), l);
        pool.deallocate(p.cast(), l);
    }
    assert_eq!(pool.lock().stats().foreign_frees, 1);
}

#[test]
fn stress_threads_keep_invariant() {
    let pool = plain();
    // Thousands of pages: walking them on every operation takes ~10 s. The
    // refinement tests check the invariant; this one checks threads.
    pool.lock().skip_invariant = true;
    let threads = if cfg!(miri) { 2 } else { 8 };
    let iters = if cfg!(miri) { 60 } else { 3000 };
    std::thread::scope(|s| {
        for t in 0..threads {
            let pool = &pool;
            s.spawn(move || {
                let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ t;
                let mut live: Vec<Vec<u8, &Pool>> = Vec::new();
                for _ in 0..iters {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    match rng % 4 {
                        0 | 1 => {
                            let n = (rng >> 8) as usize % 9000 + 1;
                            let mut v = Vec::with_capacity_in(n / 2 + 1, pool);
                            v.resize(n, PATTERN);
                            live.push(v);
                        }
                        2 if !live.is_empty() => {
                            let i = (rng >> 16) as usize % live.len();
                            let v = &mut live[i];
                            assert!(v.iter().all(|b| *b == PATTERN));
                            v.truncate(v.len() / 3);
                            v.shrink_to_fit();
                        }
                        _ if !live.is_empty() => {
                            let i = (rng >> 16) as usize % live.len();
                            live.swap_remove(i);
                        }
                        _ => {}
                    }
                }
            });
        }
    });
    let s = pool.lock().stats();
    assert_eq!((s.small_blocks, s.runs, s.foreign_frees), (0, 0, 0));
    assert!(pool.lock().all_free_memory_zero());
}

#[test]
fn try_helpers_do_not_abort() {
    let cfg = HeapConfig {
        simulate_no_memfd_secret: true,
        simulate_no_mlock: true,
        ..Default::default()
    };
    let pool = auto(cfg);
    assert!(try_vec_with_capacity::<u8, _>(10, &pool).is_err());
    let mut v: Vec<u8, _> = Vec::new_in(&pool);
    assert!(v.try_push(1u8).is_err());
    assert!(v.try_extend_from_slice(&[1, 2, 3]).is_err());
    assert!(try_box_in(5u32, &pool).is_err());
}

#[test]
fn secret_debug_is_redacted() {
    let pool = plain();
    let mut v = try_vec_with_capacity::<u8, _>(16, &pool).unwrap();
    v.extend_from_slice(b"test pattern");
    let s = Secret::new(v);
    assert_eq!(format!("{s:?}"), "Secret([REDACTED])");
    assert_eq!(format!("{:?}", Some(&s)), "Some(Secret([REDACTED]))");
    assert_eq!(s.expose_str(), Ok("test pattern"));
    assert_eq!(s.into_inner().len(), 12);
}

/// Hands out its data a few bytes at a time, with an `Interrupted` in between.
struct Trickle<'a> {
    data: &'a [u8],
    interrupt: bool,
}

impl std::io::Read for Trickle<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.interrupt = !self.interrupt;
        if self.interrupt {
            return Err(std::io::ErrorKind::Interrupted.into());
        }
        let n = buf.len().min(self.data.len()).min(7);
        buf[..n].copy_from_slice(&self.data[..n]);
        self.data = &self.data[n..];
        Ok(n)
    }
}

#[test]
fn read_helpers_fill_secret_memory() {
    let data: Vec<u8> = (0..100u8).collect();
    let pool = plain();
    let mut v = Vec::new_in(&pool);
    v.extend_from_slice(b"ab");
    let mut r = Trickle {
        data: &data,
        interrupt: false,
    };
    assert_eq!(try_read_to_end(&mut r, &mut v).unwrap(), 100);
    assert_eq!(&v[..2], b"ab");
    assert_eq!(&v[2..], &data[..]);

    // One byte of room past the data: no growth just to see the end.
    let mut v = try_vec_with_capacity(101, &pool).unwrap();
    let cap = v.capacity();
    let mut r: &[u8] = &data;
    assert_eq!(try_read_to_end(&mut r, &mut v).unwrap(), 100);
    assert_eq!((&v[..], v.capacity()), (&data[..], cap));

    let mut r = Trickle {
        data: &data,
        interrupt: false,
    };
    let v = try_read_exact(&mut r, 50, &pool).unwrap();
    assert_eq!(&v[..], &data[..50]);
    let e = try_read_exact(&mut r, 51, &pool).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[test]
fn read_helpers_report_out_of_memory() {
    let pool = auto(HeapConfig {
        simulate_no_memfd_secret: true,
        simulate_no_mlock: true,
        ..Default::default()
    });
    let mut r: &[u8] = b"test pattern";
    let mut v = Vec::new_in(&pool);
    let e = try_read_to_end(&mut r, &mut v).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
    let e = try_read_exact(&mut r, 4, &pool).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
}

// ---------- real backings (Linux only) ----------

#[test]
fn sys_plain_wipes_on_shrink_and_grows() {
    use crate::sys;
    let a = sys::Plain;
    let l = Layout::from_size_align(100, 8).unwrap();
    let p = a.allocate(l).unwrap();
    let page = p.len();
    assert!(page >= 100);
    let base = p.cast::<u8>();
    unsafe {
        assert!(p.as_ref().iter().all(|b| *b == 0));
        // The whole returned slice is ours to use, excess included.
        base.as_ptr().write_bytes(PATTERN, page);
        let small = Layout::from_size_align(10, 8).unwrap();
        let q = a.shrink(base, l, small).unwrap();
        assert_eq!(q.cast::<u8>(), base, "shrinks in place");
        assert!(q.as_ref()[10..].iter().all(|b| *b == 0), "tail wiped");
        // Dirty the excess again; grow_zeroed in place must still give zeros.
        base.as_ptr().write_bytes(PATTERN, page);
        let r = a.grow_zeroed(base, small, l).unwrap();
        assert_eq!(r.cast::<u8>(), base, "grows in place within the page");
        assert!(r.as_ref()[..10].iter().all(|b| *b == PATTERN));
        assert!(r.as_ref()[10..100].iter().all(|b| *b == 0));
        // Past the committed pages: commits more of the reservation in place
        // (the heap mock under Miri reserves nothing extra, so it moves there).
        let big = Layout::from_size_align(page + 1, 8).unwrap();
        let m = a.grow(base, l, big).unwrap();
        if !cfg!(miri) {
            assert_eq!(m.cast::<u8>(), base, "grows into its reservation");
        }
        assert!(m.as_ref()[..10].iter().all(|b| *b == PATTERN));
        assert!(m.as_ref()[page..].iter().all(|b| *b == 0));
        // Past the reservation: moves, keeps the data.
        let huge =
            Layout::from_size_align(if cfg!(miri) { 3 * page } else { 64 << 20 }, 8).unwrap();
        let h = a.grow(m.cast(), big, huge).unwrap();
        assert_ne!(h.cast::<u8>(), m.cast::<u8>());
        assert!(h.as_ref()[..10].iter().all(|b| *b == PATTERN));
        a.deallocate(h.cast(), huge);
    }
    let mut v: Vec<u8, sys::Plain> = Vec::new_in(sys::Plain);
    v.extend_from_slice(b"test pattern, not a secret");
    v.resize(3 * page, PATTERN);
    v.truncate(4);
    v.shrink_to_fit();
    assert_eq!(&v[..], b"test");
}

/// Inner allocator for ZeroOnDealloc tests: refuses to move data itself and
/// checks that every block comes back zeroed.
#[derive(Default)]
struct CheckZero {
    frees: core::cell::Cell<usize>,
}

unsafe impl Allocator for CheckZero {
    fn allocate(&self, l: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // Over-allocate, to check that the wrapper hides the excess.
        let big = Layout::from_size_align(l.size() + 32, l.align()).unwrap();
        let p = std::alloc::Global.allocate(big)?;
        unsafe { p.cast::<u8>().as_ptr().write_bytes(PATTERN, p.len()) };
        Ok(p)
    }
    unsafe fn deallocate(&self, p: NonNull<u8>, l: Layout) {
        let bytes = unsafe { core::slice::from_raw_parts(p.as_ptr(), l.size()) };
        assert!(bytes.iter().all(|b| *b == 0), "freed without zeroing");
        self.frees.set(self.frees.get() + 1);
        let big = Layout::from_size_align(l.size() + 32, l.align()).unwrap();
        unsafe { std::alloc::Global.deallocate(p, big) }
    }
    unsafe fn grow(
        &self,
        _: NonNull<u8>,
        _: Layout,
        _: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        panic!("ZeroOnDealloc must not let the inner allocator move data")
    }
    unsafe fn shrink(
        &self,
        _: NonNull<u8>,
        _: Layout,
        _: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        panic!("ZeroOnDealloc must not let the inner allocator move data")
    }
}

#[test]
fn zero_on_dealloc_wipes_every_block() {
    let inner = CheckZero::default();
    let a = ZeroOnDealloc(&inner);
    let l = Layout::from_size_align(24, 8).unwrap();
    let p = a.allocate(l).unwrap();
    assert_eq!(p.len(), 24, "exact length, no excess");
    let z = a.allocate_zeroed(l).unwrap();
    assert!(unsafe { z.as_ref() }.iter().all(|b| *b == 0));
    unsafe {
        a.deallocate(z.cast(), l);
        a.deallocate(p.cast(), l);
    }
    let mut v: Vec<u8, _> = Vec::new_in(ZeroOnDealloc(&inner));
    v.extend_from_slice(b"test pattern, not a secret");
    v.resize(1000, PATTERN); // grows (moves) several times
    v.truncate(4);
    v.shrink_to_fit();
    assert_eq!(&v[..], b"test");
    drop(v);
    assert!(inner.frees.get() >= 5);
}

#[test]
fn newest_region_grows_in_place_and_blocks_grow_with_it() {
    let pg = plain().lock().page_size();
    let pool = pool_new(
        HeapConfig {
            chunk_bytes: Some(pg),
            region_bytes: Some(256 * pg),
            ..Default::default()
        },
        Plain::KINDS,
        BackingKind::Plain,
    );
    // A block at the end of the newest region grows by committing more of the
    // region: no copy, however far it grows (within the reservation).
    let mut v: Vec<u8, _> = Vec::with_capacity_in(pg, &pool);
    v.resize(pg, PATTERN);
    let p0 = v.as_ptr();
    for pages in [2, 5, 17, 64] {
        v.reserve_exact(pages * pg - v.len());
        v.resize(pages * pg, PATTERN);
        assert_eq!(v.as_ptr(), p0, "moved at {pages} pages");
    }
    assert_eq!(pool.lock().stats().regions, 1);
    // Small blocks and more runs keep using the same contiguous region.
    let w: Vec<Vec<u8, _>> = (0..20)
        .map(|i| {
            let mut x = Vec::with_capacity_in(i * 300 + 1, &pool);
            x.push(1);
            x
        })
        .collect();
    assert_eq!(pool.lock().stats().regions, 1);
    drop((v, w));
    assert!(pool.lock().all_free_memory_zero());
    // Past the reservation: a second region.
    let big = Layout::from_size_align(300 * pg, 8).unwrap();
    let b = pool.allocate(big).unwrap();
    assert_eq!(pool.lock().stats().regions, 2);
    unsafe { pool.deallocate(b.cast(), big) };
}

/// allocator-api2's view of a core allocator (talc implements and expects
/// allocator-api2's `Allocator` trait).
#[derive(Debug)]
struct Api2<A>(A);

unsafe impl<A: Allocator> allocator_api2::alloc::Allocator for Api2<A> {
    fn allocate(&self, l: Layout) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        self.0
            .allocate(l)
            .map_err(|_| allocator_api2::alloc::AllocError)
    }
    unsafe fn deallocate(&self, p: NonNull<u8>, l: Layout) {
        unsafe { self.0.deallocate(p, l) }
    }
}

/// The core view of an allocator-api2 allocator, asserting that every block
/// comes back zeroed.
struct CoreChecked<A> {
    inner: A,
    frees: core::cell::Cell<usize>,
}

unsafe impl<A: allocator_api2::alloc::Allocator> Allocator for CoreChecked<A> {
    fn allocate(&self, l: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.inner.allocate(l).map_err(|_| AllocError)
    }
    unsafe fn deallocate(&self, p: NonNull<u8>, l: Layout) {
        let bytes = unsafe { core::slice::from_raw_parts(p.as_ptr(), l.size()) };
        assert!(bytes.iter().all(|b| *b == 0), "freed without zeroing");
        self.frees.set(self.frees.get() + 1);
        unsafe { self.inner.deallocate(p, l) }
    }
}

/// A third-party allocator as the strategy: talc, taking its memory from a
/// sys allocator, with zero-on-free from the wrapper.
#[test]
#[cfg_attr(miri, ignore = "talc's pointer tricks are out of scope here")]
fn third_party_strategy_over_a_sys_allocator() {
    let talc = talc::TalcCell::new(talc::source::AllocatorSource::with_block_size(
        Api2(sys::Plain),
        64 << 10,
    ));
    let checked = CoreChecked {
        inner: &talc,
        frees: Default::default(),
    };
    let a = ZeroOnDealloc(&checked);
    let mut v: Vec<u8, _> = Vec::new_in(&a);
    v.extend_from_slice(b"test pattern, not a secret");
    v.resize(100_000, PATTERN); // more than one talc block; moves
    v.truncate(4);
    v.shrink_to_fit();
    assert_eq!(&v[..], b"test");
    let b = Box::new_in([PATTERN; 40], &a);
    drop((v, b));
    // Grow, shrink, and the two drops.
    assert_eq!(checked.frees.get(), 4);
}

/// Sizes near `isize::MAX` fail instead of panicking: rounding them up to a
/// page makes a size `Layout` refuses.
#[test]
fn huge_requests_fail_without_panicking() {
    assert!(
        try_vec_with_capacity::<u8, _>(isize::MAX as usize, SecretAlloc::<Plain>::new()).is_err()
    );
    let heap = SizeClass::with_config(
        sys::Plain,
        SizeClassConfig {
            chunk_bytes: Some(usize::MAX),
            ..Default::default()
        },
    );
    assert!(heap.allocate(Layout::new::<u64>()).is_err());
}

/// `Reclaim` creates its allocator on the first allocation and drops it once
/// it is idle, unless pinned. Zero-sized blocks and double frees do not keep
/// it alive or drop it early.
#[test]
fn reclaim_exists_only_while_blocks_are_live() {
    let heap = Reclaim::new(|| SizeClass::new_in(std::alloc::Global));
    let exists = || heap.inspect(|a| a.is_some());
    assert!(!exists());
    // A failed first allocation does not keep the allocator around. (Miri
    // stops on a huge allocation instead of failing it.)
    if !cfg!(miri) {
        let huge = Layout::from_size_align(isize::MAX as usize / 2, 8).unwrap();
        assert!(heap.allocate(huge).is_err());
        assert!(!exists());
    }
    // Box never frees a zero-sized value; it must not count.
    drop(Box::new_in((), &heap));
    assert!(!exists());

    let mut v: Vec<u8, _> = Vec::new_in(&heap);
    v.extend_from_slice(b"test pattern, not a secret");
    let b = Box::new_in(7u64, &heap);
    v.resize(10_000, PATTERN);
    drop(v);
    assert!(exists());

    // A double free of another block must not drop the heap under `b`.
    let l = Layout::new::<u64>();
    let p = heap.allocate(l).unwrap().cast::<u8>();
    unsafe {
        heap.deallocate(p, l);
        heap.deallocate(p, l);
    }
    assert!(exists() && *b == 7);
    drop(b);
    assert!(!exists());
    // A double free with no allocator left is ignored.
    unsafe { heap.deallocate(p, l) };
    assert!(!exists());

    // A failed pin does not pin; a successful one keeps the heap.
    assert!(heap.pin(|_| Err::<(), _>(())).is_err());
    assert!(!exists());
    heap.pin(|a| a.reserve(4096)).unwrap();
    drop(Box::new_in(7u64, &heap));
    assert!(exists());
}

/// Our heap over an allocator that is not a sys one: no in-place chunk
/// growth, chunks wiped and returned on drop.
#[test]
fn size_class_over_any_allocator() {
    let heap = SizeClass::with_config(
        std::alloc::Global,
        SizeClassConfig {
            chunk_bytes: Some(4096),
            ..Default::default()
        },
    );
    let mut v: Vec<u8, _> = Vec::new_in(&heap);
    v.extend_from_slice(b"test pattern, not a secret");
    v.resize(20_000, PATTERN);
    let w: Vec<Box<u64, _>> = (0..100).map(|i| Box::new_in(i, &heap)).collect();
    assert!(heap.stats().regions >= 2);
    assert_eq!(heap.backing_kind(), None);
    assert!(w.iter().enumerate().all(|(i, b)| **b == i as u64));
    drop((v, w));
    assert!(heap.lock().all_free_memory_zero());
}

#[test]
fn slice_alloc_wipes_its_buffer() {
    let mut buf = [core::mem::MaybeUninit::new(PATTERN); 8192];
    {
        let a = SliceAlloc::with_page_size(&mut buf, 512).unwrap();
        let mut v: Vec<u8, _> = Vec::new_in(&a);
        v.extend_from_slice(b"test pattern, not a secret");
        v.resize(1500, PATTERN);
        let b = Box::new_in([PATTERN; 40], &a);
        assert_eq!(v.len(), 1500);
        drop(b);
        // Never grows past the buffer.
        assert!(try_vec_with_capacity::<u8, _>(16 * 1024, &a).is_err());
    }
    assert!(buf.iter().all(|b| unsafe { b.assume_init() } == 0));
}

#[test]
fn slice_alloc_refuses_buffers_without_a_whole_page() {
    use core::mem::MaybeUninit;
    #[repr(align(1024))]
    struct Aligned([MaybeUninit<u8>; 2048]);
    let mut buf = Aligned([MaybeUninit::new(PATTERN); 2048]);
    // Smaller than one page.
    assert!(SliceAlloc::with_page_size(&mut buf.0[..1000], 1024).is_err());
    // Big enough, but no page boundary with a whole page after it.
    assert!(SliceAlloc::with_page_size(&mut buf.0[1..1100], 1024).is_err());
    // A whole page.
    let a = SliceAlloc::with_page_size(&mut buf.0[1..2048], 1024).unwrap();
    let b = Box::new_in(7u64, &a);
    assert_eq!(*b, 7);
}

/// Strategy pages larger than the OS page: a region start is only OS page
/// aligned, so the strategy asks for enough to reach its first page, and keeps
/// the rest for when the region grows.
#[test]
fn strategy_pages_larger_than_os_pages() {
    let os = plain().lock().page_size();
    let page = 16 * os;
    let heap = SizeClass::with_config(
        sys::Plain,
        SizeClassConfig {
            chunk_bytes: Some(os),
            page_bytes: Some(page),
            ..Default::default()
        },
    );
    let mut held = Vec::new();
    for size in [16, 3 * page, 100, page + 1, 2 * page] {
        let mut v = try_vec_with_capacity::<u8, _>(size, &heap).unwrap();
        v.resize(size, PATTERN);
        held.push(v);
    }
    let s = heap.stats();
    assert_eq!(s.regions, 1);
    // Spans for the 16 and 128 byte classes, runs of 3 + 2 + 2 pages.
    assert_eq!((s.span_pages, s.runs, s.run_bytes), (2, 3, 7 * page));
    // Every committed byte is a strategy page, except the bytes before the
    // first page boundary and the end that does not make a whole page yet.
    let pages = s.free_pages + s.span_pages + s.run_bytes / page;
    let lost = s.plain_bytes - pages * page;
    assert!(lost < 2 * page, "{lost} bytes not usable");
    // `reserve` maps enough to hold a whole page too.
    let heap = SizeClass::with_config(
        sys::Plain,
        SizeClassConfig {
            page_bytes: Some(page),
            ..Default::default()
        },
    );
    heap.reserve(page).unwrap();
    assert!(heap.stats().free_pages >= 1);
}

#[cfg(all(unix, not(miri)))]
mod unix {
    use super::*;

    /// Run `f` in a forked child; return its wait status.
    pub(super) fn in_child(f: impl FnOnce() -> i32) -> i32 {
        unsafe {
            match libc::fork() {
                0 => libc::_exit(f()),
                pid => {
                    let mut st = 0;
                    assert_eq!(libc::waitpid(pid, &mut st, 0), pid);
                    st
                }
            }
        }
    }

    pub(super) fn exit_code(st: i32) -> i32 {
        assert!(libc::WIFEXITED(st), "child died: status {st:#x}");
        libc::WEXITSTATUS(st)
    }

    /// Memory from before a fork is not inherited (`MADV_DONTFORK` or
    /// `minherit`): touching it in the child faults.
    #[test]
    fn inherited_pointers_fault_in_child() {
        let mut v: SecretBytes<Plain> = Vec::with_capacity_in(64, SecretAlloc::new());
        v.extend_from_slice(b"not a real secret, test pattern");
        let addr = v.as_ptr().addr();
        let st = in_child(|| {
            // In a grandchild, so that a crash anywhere else cannot pass for it.
            let gc = in_child(|| {
                unsafe { core::ptr::read_volatile(addr as *const u8) };
                50
            });
            if libc::WIFSIGNALED(gc) && [libc::SIGSEGV, libc::SIGBUS].contains(&libc::WTERMSIG(gc))
            {
                0
            } else {
                51
            }
        });
        assert_eq!(exit_code(st), 0);
        assert_eq!(&v[..], b"not a real secret, test pattern");
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
mod linux {
    use super::*;

    /// Kernels before 6.5 (or with `secretmem.enable=0`, or under seccomp) have no memfd_secret.
    fn memfd_secret_available() -> bool {
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) };
        if fd < 0 {
            eprintln!("memfd_secret unavailable, skipping");
            return false;
        }
        unsafe { libc::close(fd as i32) };
        true
    }

    #[test]
    fn backing_levels_by_simulation() {
        let kinds = |cfg: HeapConfig| {
            let pool = auto(cfg);
            let r = pool.allocate(Layout::new::<u64>()).map(|p| unsafe {
                pool.deallocate(p.cast(), Layout::new::<u64>());
            });
            (r.is_ok(), pool.lock().backing_kind())
        };
        let base = HeapConfig::default();
        let no_memfd = HeapConfig {
            simulate_no_memfd_secret: true,
            ..base.clone()
        };
        let none = HeapConfig {
            simulate_no_mlock: true,
            ..no_memfd.clone()
        };
        assert_eq!(kinds(no_memfd), (true, Some(BackingKind::Mlocked)));
        assert_eq!(kinds(none.clone()), (false, None));
        let plain = HeapConfig {
            min_backing: Some(BackingKind::Plain),
            ..none
        };
        assert_eq!(kinds(plain), (true, Some(BackingKind::Plain)));
    }

    #[test]
    fn fixed_backends_never_fall_back() {
        let only = |kinds: &'static [BackingKind], cfg: HeapConfig| {
            let pool = pool_new(cfg, kinds, kinds[0]);
            let ok = try_vec_with_capacity::<u8, _>(8, &pool).is_ok();
            (ok, pool.lock().backing_kind())
        };
        let no_mlock = HeapConfig {
            simulate_no_mlock: true,
            ..Default::default()
        };
        let no_memfd = HeapConfig {
            simulate_no_memfd_secret: true,
            ..Default::default()
        };
        assert_eq!(only(Mlocked::KINDS, no_mlock), (false, None));
        assert_eq!(only(MemfdSecret::KINDS, no_memfd), (false, None));
        assert_eq!(
            only(Plain::KINDS, HeapConfig::default()),
            (true, Some(BackingKind::Plain))
        );
        // min_backing: Auto restricted to memfd_secret behaves like MemfdSecret.
        let strict = HeapConfig {
            min_backing: Some(BackingKind::MemfdSecret),
            simulate_no_memfd_secret: true,
            ..Default::default()
        };
        assert_eq!(only(Auto::KINDS, strict), (false, None));
    }

    /// The default build's promise for `fork` + `exec` (as in
    /// `std::process::Command`): the program run gets no `memfd_secret` file.
    #[test]
    fn exec_child_gets_no_memfd_secret_file() {
        let pool = pool_new(
            HeapConfig::default(),
            MemfdSecret::KINDS,
            BackingKind::MemfdSecret,
        );
        let Ok(mut v) = try_vec_with_capacity::<u8, _>(64, &pool) else {
            eprintln!("memfd_secret unavailable or refused, skipping");
            return;
        };
        v.extend_from_slice(b"test pattern, not a secret");
        let out = std::process::Command::new("sh")
            .args(["-c", "ls -l /proc/$$/fd"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let fds = String::from_utf8_lossy(&out.stdout);
        assert!(!fds.is_empty());
        assert!(!fds.contains("secretmem"), "{fds}");
    }

    #[test]
    fn global_pools_are_separate_per_backend() {
        if !memfd_secret_available() {
            return;
        }
        let a: SecretBytes<MemfdSecret> = try_bytes_from(b"test pattern").unwrap();
        let b: SecretBytes<Plain> = try_bytes_from(b"test pattern").unwrap();
        assert_eq!(MemfdSecret::backing_kind(), Some(BackingKind::MemfdSecret));
        assert_eq!(Plain::backing_kind(), Some(BackingKind::Plain));
        assert!(
            MemfdSecret::stats().memfd_secret_bytes > 0 && MemfdSecret::stats().plain_bytes == 0
        );
        assert_eq!(a, b);
    }

    #[test]
    fn memfd_secret_is_used_when_available() {
        if !memfd_secret_available() {
            return;
        }
        let pool = auto(HeapConfig::default());
        let v = try_vec_with_capacity::<u8, _>(100, &pool).unwrap();
        assert_eq!(pool.lock().backing_kind(), Some(BackingKind::MemfdSecret));
        drop(v);
    }

    #[test]
    fn sys_best_prefers_memfd_secret() {
        use crate::sys;
        let l = Layout::from_size_align(64, 8).unwrap();
        let p = sys::Best.allocate(l).unwrap().cast::<u8>();
        let want = if memfd_secret_available() {
            BackingKind::MemfdSecret
        } else {
            BackingKind::Mlocked
        };
        assert_eq!(sys::backing_of(p), Some(want));
        // Guard pages on both sides.
        let pg = crate::backing::page_size();
        assert_eq!(maps_perms(p.addr().get() - 1).as_deref(), Some("---p"));
        assert_eq!(maps_perms(p.addr().get() + pg).as_deref(), Some("---p"));
        // No check that `p` is unregistered now: another test's mapping may
        // take the address as soon as it is unmapped.
        unsafe { sys::Best.deallocate(p, l) };
    }

    /// A `memfd_secret` region grows in place: each extension maps the next
    /// part of the file and moves it into place, one VMA however often.
    #[test]
    fn memfd_secret_region_grows_in_place() {
        if !memfd_secret_available() {
            return;
        }
        let pg = crate::backing::page_size();
        let pool = pool_new(
            HeapConfig {
                chunk_bytes: Some(pg),
                region_bytes: Some(256 * pg),
                ..Default::default()
            },
            MemfdSecret::KINDS,
            BackingKind::MemfdSecret,
        );
        let Ok(mut v) = try_vec_with_capacity::<u8, _>(pg, &pool) else {
            eprintln!("memfd_secret mapping refused (RLIMIT_MEMLOCK?), skipping");
            return;
        };
        v.resize(pg, PATTERN);
        let p0 = v.as_ptr();
        for pages in 2..=64 {
            v.reserve_exact(pages * pg - v.len());
            v.resize(pages * pg, PATTERN);
            assert_eq!(v.as_ptr(), p0, "moved at {pages} pages");
        }
        assert!(v.iter().all(|b| *b == PATTERN));
        let (start, end) = (p0.addr(), p0.addr() + v.len());
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let vmas = maps
            .lines()
            .filter(|l| {
                let (s, e) = l.split_once(' ').unwrap().0.split_once('-').unwrap();
                let (s, e) = (
                    usize::from_str_radix(s, 16).unwrap(),
                    usize::from_str_radix(e, 16).unwrap(),
                );
                s < end && start < e
            })
            .count();
        assert_eq!(vmas, 1);
        assert_eq!(pool.lock().stats().regions, 1);
    }

    fn maps_perms(addr: usize) -> Option<String> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        maps.lines().find_map(|l| {
            let (range, rest) = l.split_once(' ')?;
            let (s, e) = range.split_once('-')?;
            let (s, e) = (
                usize::from_str_radix(s, 16).ok()?,
                usize::from_str_radix(e, 16).ok()?,
            );
            (s <= addr && addr < e).then(|| rest[..4].to_owned())
        })
    }

    #[test]
    fn guard_pages_surround_regions() {
        let pg = plain().lock().page_size();
        let mut cases = vec![
            (Plain::KINDS, BackingKind::Plain, true, "rw-p"),
            (Plain::KINDS, BackingKind::Plain, false, "rw-p"),
        ];
        if memfd_secret_available() {
            // The shared secretmem mapping sits between the private placeholders.
            cases.push((MemfdSecret::KINDS, BackingKind::MemfdSecret, true, "rw-s"));
        }
        for (kinds, min, guard, perms) in cases {
            let pool = pool_new(
                HeapConfig {
                    chunk_bytes: Some(pg),
                    no_guard_pages: !guard,
                    ..Default::default()
                },
                kinds,
                min,
            );
            let v: Vec<u8, _> = Vec::with_capacity_in(pg, &pool);
            let (start, end) = (v.as_ptr().addr(), v.as_ptr().addr() + pg);
            assert_eq!(maps_perms(start).as_deref(), Some(perms));
            // Without guards the neighbours are whatever the kernel put there.
            if guard {
                assert_eq!(maps_perms(start - 1).as_deref(), Some("---p"));
                assert_eq!(maps_perms(end).as_deref(), Some("---p"));
            }
        }
    }

    /// Tests whose fork child allocates: they need the `fork` feature.
    #[cfg(feature = "fork")]
    mod fork {
        use super::super::unix::{exit_code, in_child};
        use super::*;
        use std::sync::atomic::Ordering;

        /// Real RLIMIT_MEMLOCK exhaustion. Older kernels refuse the mmap (EAGAIN);
        /// newer ones (7.3+, backports) charge pages per user at first touch and
        /// SIGBUS past the limit, which the prefault turns into a failed mapping.
        /// Either way: allocations fail or fall back, and nothing gets SIGBUS.
        #[test]
        fn memlock_exhaustion_never_sigbus() {
            if !memfd_secret_available() {
                return;
            }
            let st = in_child(|| unsafe {
                // As root, become nobody: a fresh per-user budget, and no CAP_IPC_LOCK
                // (older kernels let it bypass the limit).
                let fresh_user = libc::geteuid() == 0;
                if fresh_user && libc::setresuid(65534, 65534, 65534) != 0 {
                    return 10;
                }
                let lim = libc::rlimit {
                    rlim_cur: 64 * 1024,
                    rlim_max: 64 * 1024,
                };
                if libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) != 0 {
                    return 11;
                }
                let chunk = HeapConfig {
                    chunk_bytes: Some(16 * 1024),
                    ..Default::default()
                };
                let fill = |v: &mut Vec<u8, &Pool>| v.resize(v.capacity(), PATTERN);

                // memfd_secret only: at most 64 KiB worth, committed 16 KiB at a time
                // into one contiguous region (3-page blocks pack: five fit), then
                // Err (never SIGBUS). With a fresh user budget, exactly five fit; as
                // an ordinary user, other processes may already hold part of it.
                let pool = pool_new(chunk.clone(), MemfdSecret::KINDS, BackingKind::MemfdSecret);
                let mut held = Vec::new();
                for _ in 0..16 {
                    match try_vec_with_capacity::<u8, _>(12 * 1024, &pool) {
                        Ok(mut v) => {
                            fill(&mut v);
                            held.push(v);
                        }
                        Err(_) => break,
                    }
                }
                if held.len() > 5 || (fresh_user && held.len() != 5) {
                    return 12;
                }
                drop(held);
                drop(pool);

                // Auto down to Plain: everything succeeds and is writable.
                let pool = auto(HeapConfig {
                    min_backing: Some(BackingKind::Plain),
                    ..chunk
                });
                let mut held = Vec::new();
                for _ in 0..16 {
                    let Ok(mut v) = try_vec_with_capacity::<u8, _>(12 * 1024, &pool) else {
                        return 13;
                    };
                    fill(&mut v);
                    held.push(v);
                }
                if pool.lock().backing_kind() != Some(BackingKind::Plain) {
                    return 14;
                }
                0
            });
            assert_eq!(exit_code(st), 0);
        }

        /// Child: pool is reset, inherited pointers fault, freeing them is a no-op,
        /// new allocations work. Parent: data intact.
        #[test]
        fn fork_resets_pool_and_fences_parent_memory() {
            let mut v: SecretBytes = Vec::with_capacity_in(64, SecretAlloc::new());
            v.extend_from_slice(b"not a real secret, test pattern");
            let addr = v.as_ptr().addr();
            let st = in_child(|| {
                let s = Auto::stats();
                if s.regions != 0 || s.dead_bytes == 0 {
                    return 20;
                }
                // No Default for Vec<T, A>, so no mem::take. Dropping inherited memory is a no-op.
                let w = std::mem::replace(&mut v, Vec::new_in(SecretAlloc::new()));
                drop(w);
                if Auto::stats().foreign_frees != 0 {
                    return 21;
                }
                let mut n: SecretBytes = Vec::new_in(SecretAlloc::new());
                n.extend_from_slice(b"child");
                if n.as_ptr().addr() == addr {
                    return 22; // fenced address must not be reused
                }
                // The old range must be held by a PROT_NONE placeholder, not just a hole.
                if maps_perms(addr).as_deref() != Some("---p") {
                    return 24;
                }
                // Must SIGSEGV: the range is PROT_NONE now. Fault in a grandchild,
                // so that a crash anywhere above cannot pass for this one. This also
                // runs the reset path a second time (fork of a fork child).
                let gc = in_child(|| {
                    // Second reset: the child's own region is fenced as well.
                    let (s, child_addr) = (Auto::stats(), n.as_ptr().addr());
                    if s.regions != 0 || maps_perms(child_addr).as_deref() != Some("---p") {
                        return 26;
                    }
                    unsafe { core::ptr::read_volatile(addr as *const u8) };
                    23
                });
                if !(libc::WIFSIGNALED(gc) && libc::WTERMSIG(gc) == libc::SIGSEGV) {
                    // Pass the grandchild's own code through (e.g. 26) so the failure says which.
                    return if libc::WIFEXITED(gc) {
                        libc::WEXITSTATUS(gc)
                    } else {
                        25
                    };
                }
                0
            });
            assert_eq!(exit_code(st), 0);
            assert_eq!(&v[..], b"not a real secret, test pattern");
        }

        /// A sys allocation from before fork is fenced in the child, and freeing it
        /// there is a no-op.
        #[test]
        fn sys_allocations_are_fenced_after_fork() {
            use crate::sys;
            let l = Layout::from_size_align(64, 8).unwrap();
            let p = sys::Plain.allocate(l).unwrap().cast::<u8>();
            unsafe { p.as_ptr().write_bytes(PATTERN, 64) };
            let addr = p.addr().get();
            let st = in_child(|| {
                if sys::backing_of(p).is_some() {
                    return 30;
                }
                unsafe { sys::Plain.deallocate(p, l) };
                if maps_perms(addr).as_deref() != Some("---p") {
                    return 31;
                }
                0
            });
            assert_eq!(exit_code(st), 0);
            assert!(
                unsafe { core::slice::from_raw_parts(p.as_ptr(), 64) }
                    .iter()
                    .all(|b| *b == PATTERN)
            );
            unsafe { sys::Plain.deallocate(p, l) };
        }

        /// A heap that is not one of the process-wide pools resets itself on its
        /// first use in a fork child.
        #[test]
        fn user_heaps_reset_lazily_after_fork() {
            let heap = SizeClass::new_in(sys::Plain);
            let l = Layout::from_size_align(64, 8).unwrap();
            let p = heap.allocate(l).unwrap().cast::<u8>();
            unsafe { p.as_ptr().write_bytes(PATTERN, 64) };
            let addr = p.addr().get();
            let st = in_child(|| {
                unsafe { heap.deallocate(p, l) };
                let s = heap.stats();
                if s.regions != 0 || s.dead_bytes == 0 || s.foreign_frees != 0 {
                    return 40;
                }
                if maps_perms(addr).as_deref() != Some("---p") {
                    return 41;
                }
                let q = heap.allocate(l).unwrap();
                if q.cast::<u8>().addr().get() == addr {
                    return 42;
                }
                0
            });
            assert_eq!(exit_code(st), 0);
            assert!(
                unsafe { core::slice::from_raw_parts(p.as_ptr(), 64) }
                    .iter()
                    .all(|b| *b == PATTERN)
            );
            unsafe { heap.deallocate(p, l) };
        }

        /// Dropping a heap in a fork child before using it must not give the
        /// parent's (uninherited) chunks back: they are fenced off, and must stay
        /// so.
        #[test]
        fn dropping_a_heap_in_a_fork_child_keeps_the_fence() {
            let heap = SizeClass::new_in(sys::Plain);
            let l = Layout::from_size_align(64, 8).unwrap();
            let p = heap.allocate(l).unwrap().cast::<u8>();
            let addr = p.addr().get();
            let st = in_child(|| {
                if maps_perms(addr).as_deref() != Some("---p") {
                    return 60;
                }
                drop(heap);
                if maps_perms(addr).as_deref() != Some("---p") {
                    return 61;
                }
                0
            });
            assert_eq!(exit_code(st), 0);
        }

        /// A heap over ordinary memory keeps it in a fork child: blocks from
        /// before the fork stay usable and are freed (and wiped) normally there.
        #[test]
        fn heap_over_global_keeps_its_memory_in_a_fork_child() {
            let heap = SizeClass::new_in(std::alloc::Global);
            let mut v: Vec<u8, _> = Vec::new_in(&heap);
            v.extend_from_slice(b"test pattern, not a secret");
            let before = heap.stats();
            let st = in_child(|| {
                if heap.stats() != before || v[..4] != *b"test" {
                    return 62;
                }
                v.resize(4096, PATTERN);
                drop(v);
                if !heap.lock().all_free_memory_zero() || heap.stats().regions == 0 {
                    return 63;
                }
                0
            });
            assert_eq!(exit_code(st), 0);
        }

        /// Number of open `memfd_secret` files.
        fn secret_fds() -> usize {
            std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|e| std::fs::read_link(e.ok()?.path()).ok())
                .filter(|t| t.to_string_lossy().contains("secretmem"))
                .count()
        }

        /// A fork child's pool forgets the parent's blocks, so once the child
        /// frees its own secrets it holds no `memfd_secret` file, even though the
        /// parent's blocks are never freed there.
        #[test]
        fn fork_child_releases_its_own_memfd() {
            if !memfd_secret_available() {
                return;
            }
            let parent: SecretBytes<MemfdSecret> = match try_bytes_from(b"test pattern") {
                Ok(v) => v,
                Err(_) => return eprintln!("memfd_secret mapping refused, skipping"),
            };
            let st = in_child(|| {
                let mine: SecretBytes<MemfdSecret> = match try_bytes_from(b"test pattern") {
                    Ok(v) => v,
                    Err(_) => return 0,
                };
                if secret_fds() == 0 {
                    return 80;
                }
                drop(mine);
                secret_fds() as i32
            });
            assert_eq!(exit_code(st), 0);
            drop(parent);
        }

        /// A fork child closes every region's `memfd_secret` file right away,
        /// including those of a heap it never touches.
        #[test]
        fn fork_child_closes_heap_memfds() {
            if !memfd_secret_available() {
                return;
            }
            let heap = SizeClass::new_in(sys::MemfdSecret);
            let l = Layout::from_size_align(64, 8).unwrap();
            let Ok(p) = heap.allocate(l) else {
                eprintln!("memfd_secret mapping refused (RLIMIT_MEMLOCK?), skipping");
                return;
            };
            assert!(secret_fds() > 0);
            let st = in_child(|| secret_fds() as i32);
            assert_eq!(exit_code(st), 0);
            unsafe { heap.deallocate(p.cast(), l) };
        }

        /// Stress test for the windows between the `sys` allocators creating or
        /// mapping memory and the fork handlers seeing it. One thread keeps
        /// creating `memfd_secret` heaps and another keeps allocating `mlock`ed
        /// blocks while this one forks: no child may hold a `memfd_secret` file
        /// or mapping, or a writable copy of an `mlock`ed block. The memfd mapping
        /// window is hit about once in 30000 forks. About 8 s in release; run with
        /// `--ignored`.
        #[test]
        #[ignore]
        fn fork_never_races_memfd_creation_or_mapping() {
            use std::sync::atomic::AtomicBool;
            /// Not a size any other mapping in the test process has.
            const MLOCK_BYTES: usize = 272 * 1024;
            static STOP: AtomicBool = AtomicBool::new(false);
            let memfd = memfd_secret_available().then(|| {
                std::thread::spawn(|| {
                    let l = Layout::from_size_align(64, 8).unwrap();
                    while !STOP.load(Ordering::Relaxed) {
                        let heap = SizeClass::with_config(
                            sys::MemfdSecret,
                            SizeClassConfig {
                                region_bytes: Some(1 << 16),
                                ..Default::default()
                            },
                        );
                        if let Ok(p) = heap.allocate(l) {
                            unsafe { heap.deallocate(p.cast(), l) };
                        }
                    }
                })
            });
            let mlock = std::thread::spawn(|| {
                let l = Layout::from_size_align(MLOCK_BYTES, 8).unwrap();
                while !STOP.load(Ordering::Relaxed) {
                    if let Ok(p) = sys::Mlock.allocate(l) {
                        unsafe { sys::Mlock.deallocate(p.cast(), l) };
                    }
                }
            });
            let (mut leaked, mut copied) = (0, 0);
            for _ in 0..10_000 {
                let st = in_child(|| {
                    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
                    let secret = secret_fds() + maps.matches("secretmem").count();
                    let copy = maps.lines().any(|l| {
                        let mut it = l.split_whitespace();
                        let (range, perms) = (it.next().unwrap(), it.next().unwrap());
                        let (a, b) = range.split_once('-').unwrap();
                        let len = usize::from_str_radix(b, 16).unwrap()
                            - usize::from_str_radix(a, 16).unwrap();
                        perms.starts_with("rw") && len == MLOCK_BYTES
                    });
                    (secret.min(1) + 2 * copy as usize) as i32
                });
                let c = exit_code(st);
                leaked += (c & 1 != 0) as usize;
                copied += (c & 2 != 0) as usize;
            }
            STOP.store(true, Ordering::Relaxed);
            if let Some(t) = memfd {
                t.join().unwrap();
            }
            mlock.join().unwrap();
            assert_eq!(leaked, 0, "children with a secretmem file or mapping");
            assert_eq!(copied, 0, "children with a copy of an mlocked block");
        }

        /// `VmFlags` of the mapping that holds `addr`, from `/proc/self/smaps`.
        fn vm_flags(addr: usize) -> Option<String> {
            let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
            let mut inside = false;
            for l in smaps.lines() {
                if let Some(flags) = l.strip_prefix("VmFlags:") {
                    if inside {
                        return Some(flags.trim().to_owned());
                    }
                } else if let Some((range, _)) = l.split_once(' ')
                    && let Some((s, e)) = range.split_once('-')
                    && let (Ok(s), Ok(e)) =
                        (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                {
                    inside = s <= addr && addr < e;
                }
            }
            None
        }

        /// A failed in-place grow leaves the rest of the reservation as it was:
        /// `PROT_NONE` and inherited by fork children (no `dc`), not a hole.
        #[test]
        fn failed_mlock_grow_keeps_the_placeholder_inherited() {
            let st = in_child(|| unsafe {
                // A tiny mlock budget, without CAP_IPC_LOCK (which ignores it).
                let lim = libc::rlimit {
                    rlim_cur: 64 << 10,
                    rlim_max: 64 << 10,
                };
                if libc::setrlimit(libc::RLIMIT_MEMLOCK, &lim) != 0 {
                    return 70;
                }
                if libc::geteuid() == 0 && (libc::setgid(65534) != 0 || libc::setuid(65534) != 0) {
                    return 71;
                }
                let pg = crate::backing::page_size();
                let Ok(p) =
                    sys::Mlock.allocate_growable(Layout::from_size_align(pg, pg).unwrap(), 4 << 20)
                else {
                    return 72;
                };
                let (ptr, len) = (p.cast::<u8>(), p.len());
                let old = Layout::from_size_align(len, pg).unwrap();
                let new = Layout::from_size_align(1 << 20, pg).unwrap();
                if sys::Mlock.grow_in_place(ptr, old, new).is_ok() {
                    return 73;
                }
                let tail = ptr.addr().get() + len;
                if maps_perms(tail).as_deref() != Some("---p") {
                    return 74;
                }
                match vm_flags(tail) {
                    Some(f) if !f.split(' ').any(|f| f == "dc") => {}
                    _ => return 75,
                }
                sys::Mlock.deallocate(ptr, old);
                0
            });
            assert_eq!(exit_code(st), 0);
        }
    }
}
