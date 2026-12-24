//! Own test binary: it lowers RLIMIT_MEMLOCK (and drops root) for the whole
//! process, and needs a fresh `Auto` pool.

/// `init` with a reserve reports a degrade right away.
#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn init_reports_a_degrade() {
    use secret_alloc::{Auto, Backend, BackingKind, PoolConfig, SizeClassConfig};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn on_degrade(kind: BackingKind) {
        assert_eq!(kind, BackingKind::Plain);
        CALLS.fetch_add(1, Ordering::Relaxed);
    }

    // No memlock budget, and no CAP_IPC_LOCK to ignore it.
    unsafe {
        let none = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &none), 0);
        if libc::geteuid() == 0 {
            assert_eq!(libc::setgid(65534), 0);
            assert_eq!(libc::setuid(65534), 0);
        }
    }
    let cfg = PoolConfig {
        min_backing: Some(BackingKind::Plain),
        reserve_bytes: 1,
        size_class: SizeClassConfig {
            on_degrade: Some(on_degrade),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(Auto::init(cfg), Ok(Some(BackingKind::Plain)));
    assert_eq!(CALLS.load(Ordering::Relaxed), 1);
}
