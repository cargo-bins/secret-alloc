# secret-alloc

A Rust [`Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html) for secrets.

**Status: prototype, not published.** Needs Rust 1.100 (stable `Allocator` trait).

Pages are kept out of swap (and on Linux out of the kernel's direct map, with `memfd_secret`), excluded from core dumps where the OS allows, never inherited by `fork` children, and every freed byte is zeroed, including the old block when a `Vec` grows and moves.

```rust
use secret_alloc::{Secret, SecretAlloc, SecretBytes, try_read_to_end};

// Unbuffered: `Stdin` and `BufReader` keep a copy in their own buffer.
let mut file = std::fs::File::open("key.bin")?;
let mut key: Secret<SecretBytes> = Secret::new(Vec::new_in(SecretAlloc::new()));
try_read_to_end(&mut file, key.expose_mut())?;
println!("{key:?}"); // Secret([REDACTED])
```

- `SecretAlloc<B>`: a zero-sized handle (like `Global`) to a process-wide pool per backend (`Auto`, `MemfdSecret`, `Mlocked`, `Plain`) with fixed settings. Libraries should use `SecretAlloc<Auto>` and leave configuration to the application.
- `SecretHeap<B>`: a heap the application owns and configures (`HeapConfig`); allocate from `&heap`. There is no global configuration.
- `Secret<T>`: keeps a value out of `Debug` output; read it with `expose`.
- `try_read_to_end`, `try_read_exact`, `try_vec_with_capacity`, `TryVecExt`, `try_box_in`: fail instead of aborting when secret memory runs out (likely, with a small `RLIMIT_MEMLOCK`). Read from an unbuffered source (a `File`, a socket): `Stdin` and `BufReader` leave a copy in their own buffer on the ordinary heap.

## Choosing settings

Heaps create their memory on the first allocation and give it back when their last block is freed. On Linux that matters: a `memfd_secret` file blocks hibernation for as long as it exists. The price is that a lone block allocated and freed over and over pays for a new heap each time (about 280 µs with `memfd_secret`, 20 µs with `mlock`, against 70 ns while the heap stays):

- Desktop programs and tools: the default. Memory is only held while secrets are.
- Servers that allocate secrets per request: a `SecretHeap` with `keep_memory: true`, and `heap.reserve(n)` at startup to find out early whether (and with which backing) memory is available.

## Limits

- Not for `#[global_allocator]`: locked memory is limited (`RLIMIT_MEMLOCK`, often 8 MiB).
- Since Linux 7.3 (and stable backports), `memfd_secret` pages count against `RLIMIT_MEMLOCK` per user, shared by all of that user's processes. Heaps prefault every extension, so running out shows up as a failed allocation (or a fallback to `mlock`), never as `SIGBUS`.
- The kernel cannot pin `memfd_secret` pages: `O_DIRECT` I/O into them, io_uring registered buffers and `vmsplice` fail with `EFAULT`. Plain `read`/`write` work.
- On Windows, `VirtualLock` only locks up to the process's minimum working set (about 200 KiB by default). Raise it with `SetProcessWorkingSetSize` if you need more.
- Tested on Linux 6.18 and 7.0 (x86_64), macOS and Windows in CI; FreeBSD and NetBSD are only type-checked.

## fork

Without the `fork` feature, a fork child must not use any allocator from this crate, nor free memory from before the fork: it should only `exec` or `_exit`. Until then it still holds the parent's `memfd_secret` file descriptors (they are close-on-exec). That covers `std::process::Command`. It rules out daemonizing (forking and carrying on in the child) after the first secret was allocated: the child's other mappings can land where the parent's secret memory was, and the heaps would hand out blocks inside them, silently. A program that daemonizes must do so before its first secret, or enable `fork`.

With the `fork` feature, `pthread_atfork` handlers close those files in the child, fence the old addresses off with `PROT_NONE`, and reset the process-wide pools, so the child can keep allocating; a `SecretHeap` resets itself on its next use there. Touching a secret from before the fork still faults. The handlers do not take a `SecretHeap`'s lock: if another thread is using one while the process forks, the child hangs on it as soon as it touches that heap. Fork only while no other thread uses a `SecretHeap`, or use `SecretAlloc` in programs that fork. The handlers are registered by the process's first allocation from this crate, so a fork at the same time as that allocation can miss them and hang the child: make one allocation (any backend) before another thread may fork.

## Layers

With the `unstable` feature the layers underneath are public (their API may change):

- `sys`: one page-granular allocator per OS mechanism (`memfd_secret`, `mlock`, `VirtualLock`, plain pages) and `sys::Best`, which picks the strongest that works.
- `SizeClass<A>`: a heap over any `Source` `A`; grows its newest chunk in place so memory stays contiguous, zeroes every freed block, keeps in-place grow/shrink.
- `Reclaim<A>`: creates an `Idle` allocator on first use and drops it once it has no live block.
- `SliceAlloc` (a `SizeClass` over your own buffer) and `ZeroOnDealloc<A>` (zero-on-free for any allocator, e.g. `talc` over a `sys` allocator).

The heap is checked against a small spec (refinement), with contracts on its bookkeeping and Kani proofs of its arithmetic: see [docs/verification.md](docs/verification.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
