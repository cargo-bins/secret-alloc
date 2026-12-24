//! Own test binary: the process-wide pools start out empty here.

/// `init` maps nothing by default, so no `memfd_secret` file exists (and
/// hibernation is not blocked) until the first allocation.
#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn init_creates_no_memfd_secret_file_until_first_use() {
    use secret_alloc::{Backend, MemfdSecret, PoolConfig, SecretAlloc, SecretBytes};

    fn secret_fds() -> usize {
        std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|e| std::fs::read_link(e.ok()?.path()).ok())
            .filter(|t| t.to_string_lossy().contains("secretmem"))
            .count()
    }

    assert_eq!(MemfdSecret::init(PoolConfig::default()), Ok(None));
    assert_eq!(secret_fds(), 0);
    assert_eq!(MemfdSecret::stats().regions, 0);

    let mut v: SecretBytes<MemfdSecret> = Vec::new_in(SecretAlloc::new());
    if v.try_reserve(64).is_err() {
        eprintln!("memfd_secret unavailable or refused, skipping the second half");
        return;
    }
    v.extend_from_slice(b"test pattern, not a secret");
    assert_eq!(secret_fds(), 1);
}
