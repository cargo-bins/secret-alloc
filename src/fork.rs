//! fork(2) handling.
//!
//! Regions are `MADV_DONTFORK`, so a child does not get them. The handlers
//! hold every pool lock, the [`sys`](crate::sys) registry and (on Linux) the
//! list of open `memfd_secret` files across fork, so the child never inherits
//! one locked. The child closes every listed file, including those of heaps
//! that reset lazily, and resets its pools, fencing the old addresses off with
//! `PROT_NONE`.
//! Pool creation holds [`CREATE`], which `prepare` takes first, so a pool cannot
//! appear (and map regions) between `prepare` and the fork.
//!
//! Forks that skip `pthread_atfork` (`_Fork`, raw `clone`/`clone3`) still do
//! not get the regions, but they keep the `memfd_secret` files open until
//! they exec (the files are `O_CLOEXEC`), and their pools are not reset.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

static CREATE: Mutex<()> = Mutex::new(());

/// Bumped in every fork child. A heap whose regions belong to an older
/// generation resets itself before its next use.
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Held while a pool is created and published.
pub(crate) fn creating() -> MutexGuard<'static, ()> {
    CREATE.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(all(unix, not(miri)))]
mod imp {
    use super::CREATE;
    use crate::POOLS;
    use crate::heap::Inner;
    use crate::strategy::SizeClass;
    use crate::sys::{Registry, registry};
    use core::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{MutexGuard, Once, PoisonError};

    #[cfg(target_os = "linux")]
    type MemFds = MutexGuard<'static, Vec<libc::c_int>>;
    #[cfg(not(target_os = "linux"))]
    type MemFds = ();

    type Guards = (
        MutexGuard<'static, ()>,
        [Option<MutexGuard<'static, Inner<SizeClass>>>; 4],
        MutexGuard<'static, Registry>,
        MemFds,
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
        // Then the registry: nothing takes a pool lock while holding it.
        let sys = registry();
        // Last: taken under any heap's lock or the registry, never the other way.
        #[cfg(target_os = "linux")]
        let fds = crate::backing::memfds();
        #[cfg(not(target_os = "linux"))]
        let fds = ();
        // SAFETY: CREATE is held.
        unsafe { *HELD.0.get() = Some((create, pools, sys, fds)) };
    }
    extern "C" fn parent() {
        // SAFETY: CREATE is still held by this thread (inside HELD).
        drop(unsafe { (*HELD.0.get()).take() });
    }
    extern "C" fn child() {
        // SAFETY: as in parent.
        super::GENERATION.fetch_add(1, Ordering::AcqRel);
        if let Some((create, mut pools, mut sys, fds)) = unsafe { (*HELD.0.get()).take() } {
            // Every region's memfd_secret file, including those of heaps that
            // reset lazily: the child must not keep the parent's secrets open.
            #[cfg(target_os = "linux")]
            {
                let mut fds = fds;
                for fd in fds.drain(..) {
                    // SAFETY: registered region files; their Mappings forget
                    // them in reset_after_fork.
                    unsafe { libc::close(fd) };
                }
            }
            #[cfg(not(target_os = "linux"))]
            let () = fds;
            pools
                .iter_mut()
                .flatten()
                .for_each(|g| g.reset_after_fork());
            sys.reset_after_fork();
            drop(sys);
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

#[cfg(not(all(unix, not(miri))))]
mod imp {
    pub(crate) fn register() {}
    pub(crate) fn registered() -> bool {
        true
    }
}

pub(crate) use imp::{register, registered};
