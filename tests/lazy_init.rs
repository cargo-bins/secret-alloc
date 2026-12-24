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

    // The last free drops the pool's heap, closing the file again.
    drop(v);
    assert_eq!(secret_fds(), 0);
    assert_eq!(MemfdSecret::stats().regions, 0);
}

#[test]
fn init_maps_the_reserve() {
    use secret_alloc::{Backend, BackingKind, Plain, PoolConfig, SecretBytes, try_bytes_from};

    let cfg = PoolConfig {
        reserve_bytes: 1,
        ..Default::default()
    };
    assert_eq!(Plain::init(cfg), Ok(Some(BackingKind::Plain)));
    assert_eq!(Plain::stats().regions, 1);

    // A reserved pool keeps its memory when it becomes empty.
    let v: SecretBytes<Plain> = try_bytes_from(b"test pattern").unwrap();
    drop(v);
    assert_eq!(Plain::stats().regions, 1);
}

/// A bad page size is refused by `init` (before the heap is first built,
/// where it could only panic), and the pool is not created.
#[test]
fn init_checks_the_page_size() {
    use secret_alloc::{Backend, InitError, Mlocked, PoolConfig, SizeClassConfig};

    let bad = PoolConfig {
        size_class: SizeClassConfig {
            page_bytes: Some(100),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(Mlocked::init(bad), Err(InitError::PageBytes));
    // Above the bookkeeping's 1 GiB cap.
    let huge = PoolConfig {
        size_class: SizeClassConfig {
            page_bytes: Some(1 << 31),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(Mlocked::init(huge), Err(InitError::PageBytes));
    assert_eq!(Mlocked::init(PoolConfig::default()), Ok(None));
}
