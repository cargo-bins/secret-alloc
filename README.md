# secret-alloc

A Rust [`Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html) for secrets.

**Status: prototype, not published.**

Layers, bottom up:

- `sys`: one page-granular allocator per OS mechanism (`memfd_secret`, `mlock`, `VirtualLock`, plain pages) and `sys::Best`, which picks the strongest that works.
- Strategies are allocators over an underlying allocator. `SizeClass<A>` takes chunks from any `Source` `A` (default `sys::Best`), grows its newest chunk in place so memory stays contiguous, zeroes every freed block, and keeps in-place grow/shrink. Other allocators that take memory from a `sys` allocator (e.g. `talc` with `AllocatorSource`) plug in wrapped in `ZeroOnDealloc`.
- Wrappers: `Reclaim<A>` (creates an `Idle` allocator such as `SizeClass` on first use and drops it, returning its memory, once it has no live block), `SliceAlloc` (`SizeClass` layout over your own buffer) and `ZeroOnDealloc<A>` (zero-on-free for any allocator).
- `SecretAlloc`: a zero-sized handle (like `Global`) to a process-wide `SizeClass` per backend.

Every freed byte is zeroed, including the old block when a `Vec` grows and moves. Pages are excluded from core dumps where the OS allows and are not inherited by `fork` children.

Needs Rust 1.100 (stable `Allocator` trait).

The heap is checked against a small spec (refinement), with contracts on its bookkeeping and Kani proofs of its arithmetic: see [docs/verification.md](docs/verification.md).

Notes:

- A `memfd_secret` file blocks hibernation while it exists. The process-wide pools are wrapped in `Reclaim`: they create their memory on the first allocation and give it back (closing the file) when their last block is freed. With `reserve_bytes`, `init` maps memory up front and that pool keeps it until exit.
- On Windows, `VirtualLock` only locks up to the process's minimum working set (about 200 KiB by default). Raise it with `SetProcessWorkingSetSize` if you need more locked memory, or allocations fall back to (or, by default, fail instead of using) plain pages.
- Each live `sys::MemfdSecret` allocation holds its own file descriptor; use a `SizeClass` or `SecretAlloc` for many small secrets.
- Since Linux 7.3 (and stable backports) `memfd_secret` pages are charged to the user's `RLIMIT_MEMLOCK` when first touched, and an access past the limit is `SIGBUS`. Heaps prefault every extension from the kernel side, so running out shows up as a failed allocation (or a fallback) instead.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
