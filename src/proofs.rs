//! Kani proofs: the code carries its proofs, and CI checks them (`cargo kani`).
//!
//! Each harness proves, for every input that meets a function's
//! preconditions, that the function meets its postconditions (`ensures!`)
//! and never overflows or panics. The functions are the arithmetic the page
//! bookkeeping relies on to keep blocks inside their memory, aligned, and
//! apart; the same contracts are checked at run time in debug builds.
//!
//! The page table itself (nested `Vec`s) is too much for Kani: even a
//! four-page heap runs the model checker out of memory. Operation sequences
//! on it are checked by `src/refine.rs` instead: every sequence that reaches
//! a new state on a small heap, up to a depth, and long random sequences on
//! real heaps, against the spec, with all contracts and invariants on.

use crate::pages::{last_word_padding, pages_for, size_class, slot_at, whole_pages};
use core::alloc::Layout;

/// Any page size the bookkeeping accepts (a power of two, at least 64), up
/// to 1 GiB.
fn any_page() -> usize {
    let shift: u32 = kani::any();
    kani::assume((6..=30).contains(&shift));
    1 << shift
}

/// A size class for `page`: 16 bytes up to half a page.
fn any_class(page: usize) -> u32 {
    let shift: u32 = kani::any();
    kani::assume((4..30).contains(&shift) && 1 << shift <= page / 2);
    shift
}

#[kani::proof]
fn size_class_contract() {
    let (size, shift): (usize, u32) = (kani::any(), kani::any());
    kani::assume(shift <= 30);
    let Ok(layout) = Layout::from_size_align(size, 1 << shift) else {
        return;
    };
    kani::assume(size != 0 && size.max(layout.align()) <= 1 << 30);
    size_class(layout);
}

#[kani::proof]
fn whole_pages_contract() {
    let (start, len): (usize, usize) = (kani::any(), kani::any());
    kani::assume(start.checked_add(len).is_some());
    whole_pages(start, len, any_page());
}

#[kani::proof]
fn slot_at_contract() {
    let page = any_page();
    let off: usize = kani::any();
    kani::assume(off < page);
    if let Some(slot) = slot_at(off, any_class(page)) {
        // And the slot is one of the page's.
        assert!(slot << 4 < page);
    }
}

#[kani::proof]
#[kani::unwind(65)]
fn last_word_padding_contract() {
    let page = any_page();
    last_word_padding(page >> any_class(page));
}

#[kani::proof]
fn pages_for_contract() {
    let size: usize = kani::any();
    kani::assume(size != 0 && size <= isize::MAX as usize);
    pages_for(size, any_page());
}
