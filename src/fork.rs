//! fork(2) handling.
//!
//! Regions are `MADV_DONTFORK`, so a child does not get them. The handlers
//! hold every pool lock across fork (so the child never inherits one locked)
//! and reset the child's pools, fencing the old addresses off with `PROT_NONE`.
//! Pool creation holds [`CREATE`], which `prepare` takes first, so a pool cannot
//! appear (and map regions) between `prepare` and the fork.

use std::sync::{Mutex, MutexGuard, PoisonError};

static CREATE: Mutex<()> = Mutex::new(());

/// Held while a pool is created and published.
pub(crate) fn creating() -> MutexGuard<'static, ()> {
    CREATE.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::CREATE;
    use crate::POOLS;
    use crate::pool::Inner;
    use core::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{MutexGuard, Once, PoisonError};

    type Guards = (
        MutexGuard<'static, ()>,
        [Option<MutexGuard<'static, Inner>>; 4],
    );

    /// Written only while `CREATE` is held (by `prepare`, until `parent`/`child`),
    /// so one forking thread owns it at a time. A plain static: no allocation,
    /// no TLS destructor registration inside the handlers.
    struct Held(UnsafeCell<Option<Guards>>);
    // SAFETY: see above.
    unsafe impl Sync for Held {}
    static HELD: Held = Held(UnsafeCell::new(None));
    static REGISTERED: AtomicBool = AtomicBool::new(false);

    extern "C" fn prepare() {
        let create = CREATE.lock().unwrap_or_else(PoisonError::into_inner);
        // Always in POOLS order, so this cannot deadlock with another prepare.
        let pools = core::array::from_fn(|i| POOLS[i].get().map(|p| p.lock()));
        // SAFETY: CREATE is held.
        unsafe { *HELD.0.get() = Some((create, pools)) };
    }
    extern "C" fn parent() {
        // SAFETY: CREATE is still held by this thread (inside HELD).
        drop(unsafe { (*HELD.0.get()).take() });
    }
    extern "C" fn child() {
        // SAFETY: as in parent.
        if let Some((create, mut pools)) = unsafe { (*HELD.0.get()).take() } {
            pools
                .iter_mut()
                .flatten()
                .for_each(|g| g.reset_after_fork());
            drop(pools);
            drop(create);
        }
    }

    pub(crate) fn register() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: handlers are plain C-ABI functions that do not unwind.
            let r = unsafe { libc::pthread_atfork(Some(prepare), Some(parent), Some(child)) };
            REGISTERED.store(r == 0, Ordering::Release);
        });
    }

    pub(crate) fn registered() -> bool {
        REGISTERED.load(Ordering::Acquire)
    }
}

#[cfg(not(all(target_os = "linux", not(miri))))]
mod imp {
    pub(crate) fn register() {}
    pub(crate) fn registered() -> bool {
        true
    }
}

pub(crate) use imp::{register, registered};
