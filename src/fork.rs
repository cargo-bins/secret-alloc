//! fork(2) handling.
//!
//! Regions are `MADV_DONTFORK`, so a child does not get them. The handlers
//! hold every pool lock (the [`Reclaim`](crate::Reclaim) wrapper's, which
//! guards the heap inside), the [`sys`](crate::sys) registry and (on Linux) the
//! list of open `memfd_secret` files across fork, so the child never inherits
//! one locked. The child closes every listed file, including those of heaps
//! that reset lazily, and resets its pools; the `sys` registry fences the old
//! addresses off with `PROT_NONE`.
//!
//! Forks that skip `pthread_atfork` (`_Fork`, raw `clone`/`clone3`) still do
//! not get the regions, but they keep the `memfd_secret` files open until
//! they exec (the files are `O_CLOEXEC`), and their pools are not reset.

use std::sync::atomic::{AtomicU64, Ordering};

/// Bumped in every fork child. A heap whose regions belong to an older
/// generation resets itself before its next use.
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// The list of open `memfd_secret` files, closed in the fork child.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) mod memfds {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// Every open memfd_secret file of a region. The fork handlers hold this lock
    /// across fork and the child closes them all, so a child never keeps the
    /// parent's secret files open, whether or not it ever touches the heap that
    /// owned them.
    static MEMFDS: Mutex<Vec<libc::c_int>> = Mutex::new(Vec::new());

    pub(crate) struct MemFds(MutexGuard<'static, Vec<libc::c_int>>);

    pub(crate) fn memfds() -> MemFds {
        MemFds(MEMFDS.lock().unwrap_or_else(PoisonError::into_inner))
    }

    impl MemFds {
        /// Room to list one more file, so that listing it cannot fail.
        pub(crate) fn reserve(&mut self) -> std::io::Result<()> {
            self.0
                .try_reserve(1)
                .map_err(|_| std::io::ErrorKind::OutOfMemory.into())
        }

        pub(crate) fn push(&mut self, fd: libc::c_int) {
            self.0.push(fd);
        }

        pub(crate) fn remove(&mut self, fd: libc::c_int) {
            if let Some(i) = self.0.iter().position(|f| *f == fd) {
                self.0.swap_remove(i);
            }
        }

        /// Fork child: close every listed file. Their `Mapping`s forget them in
        /// `reset_after_fork`.
        pub(crate) fn close_all(&mut self) {
            for fd in self.0.drain(..) {
                // SAFETY: listed region files, owned by their `SecretFd`s, which
                // never close them in the child.
                unsafe { libc::close(fd) };
            }
        }
    }
}

#[cfg(all(unix, not(miri)))]
mod imp {
    use crate::Pool;
    use crate::reclaim::State;
    use crate::sys::{Registry, registry};
    use core::cell::Cell;
    use core::mem::ManuallyDrop;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{MutexGuard, Once};

    #[cfg(target_os = "linux")]
    use super::memfds::{MemFds, memfds};
    #[cfg(not(target_os = "linux"))]
    type MemFds = ();

    type Guards = (
        [MutexGuard<'static, State<Pool>>; 4],
        MutexGuard<'static, Registry>,
        MemFds,
    );

    thread_local! {
        /// The locks `prepare` took, until `parent` or `child` (which run on the
        /// same thread, or its copy in the child) release them. `ManuallyDrop`
        /// so the slot has no destructor: nothing is registered or allocated in
        /// the handlers, and it is never "already destroyed" (it only holds
        /// guards between `prepare` and `parent`/`child`).
        static HELD: Cell<ManuallyDrop<Option<Guards>>> =
            const { Cell::new(ManuallyDrop::new(None)) };
    }

    fn take_held() -> Option<Guards> {
        ManuallyDrop::into_inner(HELD.replace(ManuallyDrop::new(None)))
    }

    static REGISTERED: AtomicBool = AtomicBool::new(false);

    extern "C" fn prepare() {
        // Always in POOLS order, so this cannot deadlock with another prepare.
        let pools = core::array::from_fn(|i| crate::POOLS[i].lock());
        // Then the registry: nothing takes a pool lock while holding it.
        let sys = registry();
        // Last: taken under any heap's lock or the registry, never the other way.
        #[cfg(target_os = "linux")]
        let fds = memfds();
        #[cfg(not(target_os = "linux"))]
        let fds = ();
        HELD.set(ManuallyDrop::new(Some((pools, sys, fds))));
    }
    extern "C" fn parent() {
        drop(take_held());
    }
    extern "C" fn child() {
        super::GENERATION.fetch_add(1, Ordering::AcqRel);
        if let Some((pools, mut sys, fds)) = take_held() {
            // Every region's memfd_secret file, including those of heaps that
            // reset lazily: the child must not keep the parent's secrets open.
            #[cfg(target_os = "linux")]
            {
                let mut fds = fds;
                fds.close_all();
            }
            #[cfg(not(target_os = "linux"))]
            let () = fds;
            // Nobody reaches a pool's heap without its wrapper's lock, which
            // we hold, so its own lock is free.
            for heap in pools.iter().filter_map(|g| g.inner.as_ref()) {
                heap.lock().reset_after_fork();
            }
            sys.reset_after_fork();
            drop(sys);
            drop(pools);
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
