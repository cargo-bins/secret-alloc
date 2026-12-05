# secret-alloc

A Rust [`Allocator`](https://doc.rust-lang.org/std/alloc/trait.Allocator.html) for secrets.

**Status: prototype, not published.**

`SecretAlloc` is a zero-sized handle (like `Global`) to a process-wide pool of secret memory:

- every freed byte is zeroed, including the old block when a `Vec` grows and moves;
- pages come from Linux `memfd_secret` when available (removed from the kernel direct map, never swapped), then `mlock`ed anonymous pages, and only if allowed, ordinary pages;
- pool pages are excluded from core dumps and are not inherited by `fork` children.

Needs Rust 1.100 (stable `Allocator` trait).
