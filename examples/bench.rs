//! Rough timing: alloc+free throughput vs Global (zeroing cost dominates big sizes).
use secret_alloc::{Auto, Backend, BackingKind, PoolConfig, SecretAlloc, init};
use std::time::Instant;

fn main() {
    let kind = init(PoolConfig {
        min_backing: Some(BackingKind::Plain),
        reserve_bytes: 1 << 20,
        ..Default::default()
    });
    println!("backing: {kind:?} / {:?}", Auto::backing_kind());
    for size in [32usize, 1024, 64 * 1024] {
        let n = 200_000 / (size / 32).clamp(1, 1000);
        let t = Instant::now();
        for _ in 0..n {
            let mut v: Vec<u8, _> = Vec::with_capacity_in(size, SecretAlloc::<Auto>::new());
            v.resize(size, 1);
            std::hint::black_box(&v);
        }
        let s = t.elapsed() / n as u32;
        let t = Instant::now();
        for _ in 0..n {
            let mut v: Vec<u8> = Vec::with_capacity(size);
            v.resize(size, 1);
            std::hint::black_box(&v);
        }
        let g = t.elapsed() / n as u32;
        println!("{size:>6} B: SecretAlloc {s:?}/op, Global {g:?}/op");
    }
}
