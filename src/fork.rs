//! fork(2) handling for the global pool.
//!
//! Regions are `MADV_DONTFORK`, so a child does not get them. The handlers
//! hold the pool lock across fork (so the child never inherits it locked) and
//! reset the child's pool, fencing the old addresses off with `PROT_NONE`.

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use crate::POOLS;
    use crate::pool::Inner;
    use std::cell::RefCell;
    use std::sync::{MutexGuard, Once};

    thread_local! {
        static HELD: RefCell<Vec<MutexGuard<'static, Inner>>> = const { RefCell::new(Vec::new()) };
    }

    // Pools are always locked in POOLS order, so this cannot deadlock.
    extern "C" fn prepare() {
        HELD.with_borrow_mut(|held| {
            held.extend(POOLS.iter().filter_map(|p| p.get()).map(|p| p.lock()))
        });
    }
    extern "C" fn parent() {
        HELD.with_borrow_mut(Vec::clear);
    }
    extern "C" fn child() {
        HELD.with_borrow_mut(|held| {
            held.iter_mut().for_each(|g| g.reset_after_fork());
            held.clear();
        });
    }

    pub(crate) fn register() {
        static ONCE: Once = Once::new();
        // SAFETY: handlers are plain functions with C ABI that do not unwind.
        ONCE.call_once(|| unsafe {
            libc::pthread_atfork(Some(prepare), Some(parent), Some(child));
        });
    }
}

#[cfg(not(all(target_os = "linux", not(miri))))]
mod imp {
    pub(crate) fn register() {}
}

pub(crate) use imp::register;
