# How secret-alloc checks itself

Three methods, each where it pays off. None of them covers everything, so
this page also says what is left out.

## 1. Refinement against a simple spec

`src/spec.rs` is the spec: a list of live blocks, each with a start address
and its contents. The address of a new block is the heap's choice; the spec
only says which choices are allowed:

| call | on success | on failure |
|---|---|---|
| `allocate(l)` | a new block, aligned, apart from every live block, all zero | nothing changes |
| `deallocate(p, l)` | block `p` is gone | — |
| `grow(p, old, new)` | `p` replaced by an aligned block apart from the others, with `p`'s bytes then zeros | nothing changes |
| `shrink(p, old, new)` | the same, keeping `p`'s first `new.size()` bytes | nothing changes |

The abstraction relation links the real heap to the spec: the heap's live
blocks start exactly where the spec's do and hold the spec's contents, and
**every other byte the heap manages is zero**. That last part is the secret
part: no freed, shrunk-off or moved-from byte keeps a secret.

`src/refine.rs` checks the refinement step by step: each call on the real
heap is replayed on the spec with the address the heap chose, and the
relation must hold after every step. It runs

- from an empty four-page heap, every sequence of calls over 36 layouts
  (sizes around each class and page boundary, alignments up to twice the
  page) that reaches a new state: up to four calls in `cargo test` (29,525
  states, about 9 s in debug builds), up to five in CI's release run of the ignored
  tests (156,648 states, about 11 s). A state is the live blocks with their
  lengths plus the bookkeeping's whole internal state (page map, spans,
  free lists); states that differ only in contents are explored once;
- long random sequences on a fixed buffer (three page sizes), on a heap over
  `Global` (many chunks), and on a heap over `sys::Plain` (chunks that grow
  in place, then new chunks).

The clients write non-zero bytes into every block they get, including the
bytes a grow adds, so a byte that survives a free is always caught.

The spec lets any call fail, so refinement alone says nothing about running
out of memory too early or losing memory. Three checks cover that direction:
a fresh heap hands out all its memory (as one block, and as blocks of each
small class); whenever nothing is live (in the exhaustive check, and at the
end of each random run) every page is free except at most one kept span per
size class; and in the exhaustive check an empty heap has room for any
block of up to a page.

## 2. Design by contract

`src/contract.rs` has three macros, with no proc-macro dependency:

- `requires!(cond, "what")`: a precondition, the caller's obligation;
- `ensures!(cond, "what")`: a postcondition, the callee's promise;
- `invariant!(x)`: `x.invariant()` holds.

Cheap pre- and postconditions are checked in debug builds and in this
crate's tests (also the release-mode ones). The ones that
scan memory ("this memory is zero") and the invariants, which walk all the
bookkeeping, are only checked in this crate's tests, after every heap
operation: dependencies build unoptimised in debug builds, and a 64 MiB
allocation took 302 ms instead of 0.4 ms with the scans on. Release builds
check nothing. Under Miri the invariants are skipped, the memory scans only
look at the first 256 bytes, and the refinement tests run a few dozen steps:
otherwise the Miri run takes hours. A broken contract panics in tests
and under Kani, and aborts in other debug builds (allocator methods must not
unwind).

The contracts state what the code relies on but used to say only in
comments, for example:

- memory added to the heap is zero (the `Source` safety contract);
- a new block is zero, which is what makes `allocate_zeroed` free;
- the bytes `grow` adds are zero, which is what makes `grow_zeroed` free;
- a freed block is zero again before the bookkeeping takes it back;
- `free_spans` and `dead` have room reserved, so freeing and the fork child
  reset never allocate;
- every managed page lies in a chunk the heap owns, which made the separate
  ownership check on every free and resize unnecessary.

## 3. Proof-carrying code

Two kinds of proofs travel with the code, and something other than the
author checks each one.

- **Proofs the type checker checks.** `pages::Live` is a proof that a pointer
  is the start of a live block. Only `Pages::live` makes one, after looking
  the block up. It holds the bookkeeping's `&mut`, so nothing can change the
  block while it exists, and the operation it enables (`deallocate`,
  `grow_in_place`, `shrink_in_place`) uses it up. These three used to be
  `unsafe fn`s with "`ptr` is a live block" as a precondition; now they are
  safe, and a heap that adds memory between two attempts has to look the
  block up again, because the borrow checker ends the old proof.
- **Proofs Kani checks.** `src/proofs.rs` has one harness per arithmetic
  helper the bookkeeping relies on to keep blocks inside their memory,
  aligned, and apart (`size_class`, `whole_pages`, `slot_at`,
  `last_word_padding`, `pages_for`). Each harness proves, for every input that
  meets the helper's `requires!`, that it meets its `ensures!` and never
  overflows or panics. The proofs that matter most are `whole_pages` and
  `pages_for`; those of `slot_at`, `last_word_padding` and `size_class`
  mostly restate the code, and are there to catch a later edit that breaks
  it. CI runs them (`cargo kani`, about 20 s once Kani is installed) when
  that code changes. Writing them found one edge: the old page-boundary
  rounding overflowed for memory in the last page of the address space. No
  mainstream OS gives user space that page, but it now uses
  `start.wrapping_neg() & (page - 1)` anyway.

## What is not covered

- The page table itself is beyond Kani: nested `Vec`s make even a four-page
  heap run the model checker out of memory. Its sequences are checked by
  enumeration (bounded) and random testing, not proved.
- The `sys` layer (mappings, `mlock`, `memfd_secret`), `fork` handling and
  threads are covered by the existing tests only.
- Release builds do not check contracts, and users' debug builds only check
  the cheap ones.
- Running out of memory too early is only checked from an empty heap (see
  above), not after arbitrary sequences.

## Running it

```sh
cargo test                  # contracts, invariants, refinement checks
cargo install --locked kani-verifier@0.68.0 && cargo kani setup
cargo kani                  # the proofs
```
