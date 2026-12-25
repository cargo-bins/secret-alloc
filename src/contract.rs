//! Design by contract, without a proc-macro dependency.
//!
//! - [`requires!`]: a precondition, the caller's obligation.
//! - [`ensures!`]: a postcondition, the callee's promise.
//! - [`invariant!`]: a type's invariant (its `invariant()` method returns
//!   `Err(what)` when broken), checked after every operation.
//!
//! Pre- and postconditions are checked in debug builds and in this crate's
//! tests, except the ones that scan memory ([`is_zero`]); those and the
//! invariants, which walk all bookkeeping, only in this crate's tests.
//! Other release builds check nothing,
//! so a contract must never be the only thing that keeps memory safe: that is
//! carried by types ([`crate::pages::Live`]) or proved (`src/proofs.rs`).
//! Under Kani every contract the proofs reach is a proof obligation.
//!
//! A broken contract is a bug in this crate (or, for `requires!` on a safe
//! function, in its caller inside this crate). Tests and Kani report it as a
//! panic. In other debug builds it aborts instead, because allocator methods
//! must not unwind.

/// Report a broken contract. Cold, so the checks stay out of the hot path.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn violated(kind: &str, what: &str) -> ! {
    if cfg!(kani) {
        // A constant message: formatting would make Kani explore `fmt`.
        let _ = (kind, what);
        panic!("contract violated");
    }
    if cfg!(test) {
        panic!("{kind} violated: {what}");
    }
    std::eprintln!(
        "secret-alloc: {kind} violated: {what} at {}",
        core::panic::Location::caller()
    );
    std::process::abort()
}

/// Precondition: `requires!(cond)` or `requires!(cond, "what it means")`.
macro_rules! requires {
    ($cond:expr $(,)?) => {
        $crate::contract::check!("precondition", $cond, stringify!($cond))
    };
    ($cond:expr, $what:literal $(,)?) => {
        $crate::contract::check!("precondition", $cond, $what)
    };
}

/// Postcondition: `ensures!(cond)` or `ensures!(cond, "what it means")`.
macro_rules! ensures {
    ($cond:expr $(,)?) => {
        $crate::contract::check!("postcondition", $cond, stringify!($cond))
    };
    ($cond:expr, $what:literal $(,)?) => {
        $crate::contract::check!("postcondition", $cond, $what)
    };
}

/// `invariant!(self)`: the value's `invariant()` holds.
macro_rules! invariant {
    ($v:expr) => {
        // Not under Miri: the walk is safe code, and slow there.
        if cfg!(all(test, not(miri)))
            && let Err(what) = $v.invariant()
        {
            $crate::contract::violated("invariant", what);
        }
    };
}

macro_rules! check {
    ($kind:literal, $cond:expr, $what:expr) => {
        // Tests check them in release builds too (the slow refinement runs).
        if cfg!(any(debug_assertions, test)) && !$cond {
            $crate::contract::violated($kind, $what);
        }
    };
}

pub(crate) use {check, ensures, invariant, requires};

/// For contracts on secret memory: are these bytes all zero?
///
/// The scan is O(len), and dependencies build unoptimised in debug builds
/// (a 64 MiB allocation went from 0.4 to 302 ms), so it only runs in this
/// crate's tests and is `true` elsewhere. Under Miri it scans the first
/// `MIRI_SCAN` bytes: enough to keep checking the zeroing of the heap mock
/// that unsupported platforms use, without taking hours.
///
/// # Safety
/// `len` readable bytes at `p` that nobody writes concurrently.
pub(crate) unsafe fn is_zero(p: core::ptr::NonNull<u8>, len: usize) -> bool {
    const MIRI_SCAN: usize = 256;
    if !cfg!(test) {
        return true;
    }
    let len = if cfg!(miri) { len.min(MIRI_SCAN) } else { len };
    // SAFETY: caller's contract.
    unsafe { core::slice::from_raw_parts(p.as_ptr(), len) }
        .iter()
        .all(|b| *b == 0)
}
