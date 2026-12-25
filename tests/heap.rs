//! Own test binary: the process-wide pools start out empty here.

#[cfg(all(target_os = "linux", not(miri)))]
fn secret_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|e| std::fs::read_link(e.ok()?.path()).ok())
        .filter(|t| t.to_string_lossy().contains("secretmem"))
        .count()
}

/// No `memfd_secret` file exists (so hibernation is not blocked) until the
/// first allocation, and none after the last free.
#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn global_pool_holds_memfd_secret_only_while_in_use() {
    use secret_alloc::{Backend, MemfdSecret, SecretAlloc, SecretBytes};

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
fn heap_reserve_and_keep_memory() {
    use secret_alloc::{BackingKind, HeapConfig, Plain, SecretHeap, try_vec_with_capacity};

    // Without keep_memory: the reserve stays until the heap next becomes idle.
    let heap = SecretHeap::<Plain>::new(HeapConfig::default()).unwrap();
    assert_eq!(heap.stats().regions, 0);
    assert_eq!(heap.reserve(1), Ok(BackingKind::Plain));
    assert_eq!(heap.stats().regions, 1);
    assert_eq!(heap.backing_kind(), Some(BackingKind::Plain));
    // A failed allocation or reserve does not take the reserve away.
    assert!(try_vec_with_capacity::<u8, _>(isize::MAX as usize, &heap).is_err());
    assert!(heap.reserve(isize::MAX as usize).is_err());
    assert_eq!(heap.stats().regions, 1);
    drop(try_vec_with_capacity::<u8, _>(8, &heap).unwrap());
    assert_eq!(heap.stats().regions, 0);
    assert_eq!(heap.backing_kind(), None);

    // With keep_memory: kept from the first allocation on.
    let cfg = HeapConfig {
        keep_memory: true,
        ..Default::default()
    };
    let heap = SecretHeap::<Plain>::new(cfg).unwrap();
    assert_eq!(heap.stats().regions, 0);
    drop(try_vec_with_capacity::<u8, _>(8, &heap).unwrap());
    assert_eq!(heap.stats().regions, 1);
}

/// Heaps are independent of each other and of the process-wide pool.
#[test]
fn heaps_are_separate() {
    use secret_alloc::{Backend, HeapConfig, Plain, SecretHeap, try_vec_with_capacity};

    let a = SecretHeap::<Plain>::new(HeapConfig::default()).unwrap();
    let b = SecretHeap::<Plain>::new(HeapConfig::default()).unwrap();
    let v = try_vec_with_capacity::<u8, _>(8, &a).unwrap();
    assert_eq!(a.stats().regions, 1);
    assert_eq!(b.stats().regions, 0);
    assert_eq!(Plain::stats().regions, 0);
    drop(v);
}

/// Bad settings are refused up front, not at the first allocation (where the
/// heap could only fail or panic).
#[test]
fn heap_checks_its_config() {
    use secret_alloc::{BackingKind, ConfigError, HeapConfig, Mlocked, Plain, SecretHeap};

    let bad = HeapConfig {
        page_bytes: Some(100),
        ..Default::default()
    };
    assert_eq!(
        SecretHeap::<Mlocked>::new(bad).unwrap_err(),
        ConfigError::PageBytes
    );
    // Above the bookkeeping's 1 GiB cap.
    let huge = HeapConfig {
        page_bytes: Some(1 << 31),
        ..Default::default()
    };
    assert_eq!(
        SecretHeap::<Mlocked>::new(huge).unwrap_err(),
        ConfigError::PageBytes
    );
    let stronger = HeapConfig {
        min_backing: Some(BackingKind::Mlocked),
        ..Default::default()
    };
    assert_eq!(
        SecretHeap::<Plain>::new(stronger).unwrap_err(),
        ConfigError::NoBacking
    );
}
