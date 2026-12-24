//! Own test binary: it lowers RLIMIT_MEMLOCK (and drops root) for the whole
//! process, and needs a fresh `Auto` pool.

#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn on_degrade_may_use_the_pool() {
    use secret_alloc::{
        Auto, Backend, BackingKind, PoolConfig, SecretBytes, SizeClassConfig, try_bytes_from,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn on_degrade(kind: BackingKind) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        assert_eq!(kind, BackingKind::Plain);
        // Both used to deadlock: the callback ran under the pool's lock.
        let _ = Auto::stats();
        let v: SecretBytes = try_bytes_from(b"test pattern").unwrap();
        drop(v);
    }

    // No memlock budget, and no CAP_IPC_LOCK to ignore it: memfd_secret and
    // mlock both fail, so the pool degrades to plain pages.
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
        size_class: SizeClassConfig {
            on_degrade: Some(on_degrade),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(Auto::init(cfg), Ok(None));

    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Each lone allocation builds a new heap, which degrades again.
        for _ in 0..100 {
            let v: SecretBytes = try_bytes_from(b"test pattern").unwrap();
            drop(v);
        }
        tx.send(()).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(30))
        .expect("allocations hung: on_degrade deadlocked");
    // Once per backing in the process, not once per heap.
    assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(Auto::stats().regions, 0);

    // A fork child reports again.
    let st = unsafe {
        match libc::fork() {
            0 => {
                let v: SecretBytes = try_bytes_from(b"test pattern").unwrap();
                drop(v);
                libc::_exit(CALLS.load(Ordering::Relaxed) as i32)
            }
            pid => {
                let mut st = 0;
                assert_eq!(libc::waitpid(pid, &mut st, 0), pid);
                st
            }
        }
    };
    assert!(libc::WIFEXITED(st), "child died: {st:#x}");
    assert_eq!(libc::WEXITSTATUS(st), 2);
}
