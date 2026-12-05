# secret-alloc

A Rust [`Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html) for secrets.

**Status: prototype, not published.**

`SecretAlloc` is a zero-sized handle (like `Global`) to a process-wide pool of secret memory:

- every freed byte is zeroed, including the old block when a `Vec` grows and moves;
- pages come from Linux `memfd_secret` when available (removed from the kernel direct map, never swapped), then `mlock`ed anonymous pages, and only if allowed, ordinary pages;
- pool pages are excluded from core dumps and are not inherited by `fork` children.

Needs Rust 1.100 (stable `Allocator` trait).

Notes:

- A live `memfd_secret` mapping blocks hibernation, and pools keep their regions, so a process that used `memfd_secret` blocks hibernation until it exits.
- Since Linux 7.3 (and stable backports) `memfd_secret` pages are charged to the user's `RLIMIT_MEMLOCK` when first touched, and an access past the limit is `SIGBUS`. The pool prefaults every region from the kernel side, so running out shows up as a failed allocation (or a fallback) instead.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.
