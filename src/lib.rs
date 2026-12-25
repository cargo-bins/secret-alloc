//! Memory for secrets: an [`Allocator`] whose pages are kept out of swap
//! (and, on Linux, out of the kernel's direct map with `memfd_secret`),
//! excluded from core dumps where the OS allows, and zeroed before they are
//! reused or given back.
//!
//! ```
//! use secret_alloc::{Secret, SecretBytes, try_bytes_from};
//!
//! let Ok(bytes) = try_bytes_from(b"not a real key") else {
//!     // No locked memory here (e.g. `RLIMIT_MEMLOCK` is 0).
//!     return;
//! };
//! let key: Secret<SecretBytes> = Secret::new(bytes);
//! assert_eq!(format!("{key:?}"), "Secret([REDACTED])");
//! assert_eq!(key.expose().len(), 14);
//! ```
//!
//! # Which allocator
//!
//! - [`SecretAlloc<B>`] is a zero-sized handle (like `Global`) to a
//!   process-wide pool per backend `B`, with fixed settings. Libraries should
//!   use it, with the default backend [`Auto`]:
//!
//!   | backend | tries | weakest allowed |
//!   |---|---|---|
//!   | [`Auto`] (default) | `memfd_secret`, then `mlock` | `mlock` |
//!   | [`MemfdSecret`] | `memfd_secret` only | — |
//!   | [`Mlocked`] | `mlock`ed (Windows: `VirtualLock`ed) pages only | — |
//!   | [`Plain`] | ordinary pages (zero on free only) | — |
//!
//! - [`SecretHeap<B>`] is a heap you own and configure ([`HeapConfig`]);
//!   allocate from `&heap`. There is no global configuration, so two parts
//!   of a program cannot fight over it.
//!
//! Both create their memory on the first allocation and give it back when
//! their last block is freed (unless [`HeapConfig::keep_memory`] says
//! otherwise). That matters on Linux: a `memfd_secret` file blocks
//! hibernation for as long as it exists. The price is that a lone block
//! that is allocated and freed over and over costs a new heap every time
//! (about 280 µs with `memfd_secret`, 20 µs with `mlock`, against 70 ns while
//! the heap stays). A program that does that per request should keep one
//! block alive, or use a `SecretHeap` with `keep_memory`.
//!
//! # Handling secrets
//!
//! - Wrap values in [`Secret`]: its `Debug` does not print the contents.
//!   [`SecretVec`], [`SecretBox`] and [`SecretBytes`] alone are plain `Vec` and
//!   `Box` types, whose `Debug` does, and `.to_vec()` or `.clone()` into a
//!   std type copies the secret onto the ordinary heap.
//! - Read secrets straight into secret memory with [`try_read_to_end`] or
//!   [`try_read_exact`], not through a `Vec<u8>` or `String` first, and
//!   from an unbuffered reader (a `File`, a socket): `Stdin` and `BufReader`
//!   keep a copy in their own buffer on the ordinary heap.
//! - `Vec::push` and friends abort when an allocation fails, which is likely
//!   with a small `RLIMIT_MEMLOCK`: use the `try_` helpers.
//!
//! # Limits
//!
//! - Do not use it as `#[global_allocator]`: `RLIMIT_MEMLOCK` is far too
//!   small for a whole process.
//! - Linux `memfd_secret` memory cannot be pinned by the kernel
//!   (`get_user_pages`): `O_DIRECT` reads into it, io_uring registered
//!   buffers and `vmsplice` fail with `EFAULT`. Ordinary `read`/`write` work.
//! - Since Linux 7.3 (and stable backports) `memfd_secret` pages count
//!   against `RLIMIT_MEMLOCK` per user, shared by all of that user's
//!   processes (often 8 MiB in total). Tested on Linux 6.18 and 7.0.
//! - **fork:** pages are never inherited by a child, and `memfd_secret` files
//!   are close-on-exec. Without the `fork` feature, a child must not use any
//!   allocator from this crate (nor free or touch memory from before the
//!   fork): it should only `exec` or `_exit` (as `std::process::Command`
//!   does), and until it does it still holds the parent's `memfd_secret`
//!   files. So a program that daemonizes must do so before its first secret,
//!   or enable `fork`: otherwise the child's heaps can hand out blocks inside
//!   its other mappings, silently.
//!
//!   With the `fork` feature, `fork` handlers close those files in the
//!   child, fence the old addresses off and reset the process-wide pools, so
//!   the child can keep allocating; a [`SecretHeap`] resets itself on its
//!   next use there. Touching a secret from before the fork still faults. The
//!   handlers do not take a `SecretHeap`'s lock: one in use by another thread
//!   while the process forks hangs the child when it touches that heap. They
//!   are registered by the process's first allocation from this crate, so a
//!   fork at the same time as that allocation can miss them and hang the
//!   child: make one allocation (any backend) before another thread may
//!   fork.
//!
//! # Layers
//!
//! With the `unstable` feature the layers underneath are public: `sys` (one
//! page-granular allocator per OS mechanism), `SizeClass` (a heap over any
//! such source), `Reclaim` (creates an allocator on first use, drops it when
//! idle), `SliceAlloc` and `ZeroOnDealloc`. Their API may change.

// Kani's pinned nightly predates the 1.100 stabilisation of `Allocator`.
#![cfg_attr(kani, feature(allocator_api))]
// Without `unstable`, parts of the layers are only used through the public
// types; `--all-features` builds still catch real dead code.
#![cfg_attr(not(feature = "unstable"), allow(dead_code))]

use core::alloc::{AllocError, Allocator, Layout};
use core::marker::PhantomData;
use core::ptr::NonNull;
use std::collections::TryReserveError;

mod backing;
mod contract;
#[cfg(feature = "fork")]
mod fork;
mod heap;
mod pages;
#[cfg(kani)]
mod proofs;
mod read;
mod reclaim;
#[cfg(test)]
mod refine;
mod secret;
mod slice;
#[cfg(test)]
mod spec;
#[cfg(feature = "unstable")]
pub mod sys;
#[cfg(not(feature = "unstable"))]
mod sys;
#[cfg(test)]
mod tests;
mod wrap;

pub use backing::BackingKind;
pub use read::{try_read_exact, try_read_to_end};
pub use secret::Secret;

#[cfg(not(feature = "unstable"))]
use {
    heap::{SizeClass, SizeClassConfig},
    reclaim::Reclaim,
};
#[cfg(feature = "unstable")]
pub use {
    heap::{SizeClass, SizeClassConfig},
    reclaim::{Idle, Reclaim},
    slice::SliceAlloc,
    sys::Source,
    wrap::ZeroOnDealloc,
};

/// The heap inside a [`SecretHeap`] or a process-wide pool.
pub(crate) type Pool = SizeClass<sys::Kinds>;

impl Pool {
    /// A heap over the backings in `kinds` that `cfg.min_backing` (default
    /// `default_min`) allows.
    pub(crate) fn from_parts(
        cfg: &HeapConfig,
        kinds: &[BackingKind],
        default_min: BackingKind,
    ) -> Self {
        let min = cfg.min_backing.unwrap_or(default_min);
        let kinds: Vec<_> = kinds.iter().copied().filter(|k| *k <= min).collect();
        let src = sys::Kinds {
            #[cfg(test)]
            working: kinds
                .iter()
                .copied()
                .filter(|k| !cfg.simulated_off(*k))
                .collect(),
            kinds,
            guard: !cfg.no_guard_pages,
        };
        SizeClass::with_config(src, cfg.size_class())
    }
}

/// Settings for a [`SecretHeap`].
#[derive(Clone, Debug, Default)]
pub struct HeapConfig {
    /// Weakest backing the heap may use; allocations fail rather than go
    /// below it. `None` means the backend's default (`Mlocked` for [`Auto`]).
    pub min_backing: Option<BackingKind>,
    /// Keep all memory the heap takes until it is dropped. By default the
    /// heap gives its memory back (closing any `memfd_secret` file, which
    /// blocks hibernation) whenever its last block is freed, and takes new
    /// memory on the next allocation.
    pub keep_memory: bool,
    /// Disable the `PROT_NONE` page before and after every chunk.
    pub no_guard_pages: bool,
    /// How much to take at a time when the heap needs memory (default 64 KiB).
    pub chunk_bytes: Option<usize>,
    /// Address space to keep for each chunk to grow into in place (default
    /// 1 GiB on 64-bit targets, 16 MiB elsewhere).
    pub region_bytes: Option<usize>,
    /// Page size of the heap's bookkeeping (a power of two, 64 bytes to 1 GiB;
    /// default: the OS page size). Small blocks share a page; larger ones are
    /// runs of whole pages.
    pub page_bytes: Option<usize>,
    #[cfg(test)]
    pub(crate) simulate_no_memfd_secret: bool,
    #[cfg(test)]
    pub(crate) simulate_no_mlock: bool,
}

impl HeapConfig {
    fn size_class(&self) -> SizeClassConfig {
        SizeClassConfig {
            chunk_bytes: self.chunk_bytes,
            region_bytes: self.region_bytes,
            page_bytes: self.page_bytes,
        }
    }

    #[cfg(test)]
    fn simulated_off(&self, kind: BackingKind) -> bool {
        match kind {
            BackingKind::MemfdSecret => self.simulate_no_memfd_secret,
            BackingKind::Mlocked => self.simulate_no_mlock,
            BackingKind::Plain => false,
        }
    }
}

/// Why [`SecretHeap::new`] refused a [`HeapConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// `page_bytes` is not a power of two in the supported range.
    PageBytes,
    /// `min_backing` rules out every backing of this backend.
    NoBacking,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            ConfigError::PageBytes => "unsupported page_bytes",
            ConfigError::NoBacking => "min_backing rules out every backing",
        })
    }
}

impl std::error::Error for ConfigError {}

/// Counters from [`SecretHeap::stats`] or [`Backend::stats`]. `regions`
/// counts chunks. They describe the heap's current memory and start over
/// when it gives its memory back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub regions: usize,
    pub memfd_secret_bytes: usize,
    pub mlocked_bytes: usize,
    pub plain_bytes: usize,
    pub free_pages: usize,
    /// Pages split into size-class slots.
    pub span_pages: usize,
    pub small_blocks: usize,
    pub small_bytes: usize,
    /// Multi-page allocations.
    pub runs: usize,
    pub run_bytes: usize,
    /// Address space fenced off after fork (inherited, now unmapped).
    pub dead_bytes: usize,
    /// Frees of pointers the heap does not know: bugs, double frees, or, in a
    /// fork child, blocks from before the fork that reach a heap built since.
    pub foreign_frees: usize,
}

/// The heap of a [`SecretHeap`]: built from its config when first needed.
type HeapOf = Reclaim<Pool, Box<dyn Fn() -> Pool + Send + Sync>>;

/// A secret heap you own, over the backings of `B`. Allocate from `&heap`:
///
/// ```
/// use secret_alloc::{HeapConfig, SecretHeap, try_vec_with_capacity};
///
/// let heap = SecretHeap::<secret_alloc::Plain>::new(HeapConfig::default())?;
/// let v = try_vec_with_capacity::<u8, _>(32, &heap)?;
/// # drop(v);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Dropping it while blocks are live is prevented by the borrow. It must not
/// be in use by another thread while the process forks.
pub struct SecretHeap<B: Backend = Auto> {
    heap: HeapOf,
    _backend: PhantomData<B>,
}

impl<B: Backend> SecretHeap<B> {
    pub fn new(cfg: HeapConfig) -> Result<Self, ConfigError> {
        if cfg.page_bytes.is_some_and(|p| !pages::valid_page_size(p)) {
            return Err(ConfigError::PageBytes);
        }
        let min = cfg.min_backing.unwrap_or(B::DEFAULT_MIN);
        if !B::KINDS.iter().any(|k| *k <= min) {
            return Err(ConfigError::NoBacking);
        }
        let keep = cfg.keep_memory;
        let make = move || Pool::from_parts(&cfg, B::KINDS, B::DEFAULT_MIN);
        Ok(SecretHeap {
            heap: Reclaim::with_pinned(Box::new(make), keep),
            _backend: PhantomData,
        })
    }

    /// Map at least `bytes` now (to find out early whether, and with what,
    /// the heap can get memory). Returns the weakest backing in use. Unless
    /// `keep_memory` is set, the memory goes back when the heap next becomes
    /// idle.
    pub fn reserve(&self, bytes: usize) -> Result<BackingKind, AllocError> {
        self.heap
            .with_created(|p| p.reserve(bytes))?
            .ok_or(AllocError)
    }

    /// Weakest backing the heap's current memory uses (`None` while it has
    /// none).
    pub fn backing_kind(&self) -> Option<BackingKind> {
        self.heap.inspect(|p| p?.backing_kind())
    }

    pub fn stats(&self) -> PoolStats {
        self.heap
            .inspect(|p| p.map(SizeClass::stats))
            .unwrap_or_default()
    }
}

impl<B: Backend> core::fmt::Debug for SecretHeap<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SecretHeap").finish_non_exhaustive()
    }
}

macro_rules! forward_allocator {
    ($ty:ty) => {
        // SAFETY: forwards every call to the same heap.
        unsafe impl<B: Backend> Allocator for $ty {
            #[inline]
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                let h = self.shared();
                h.allocate(layout)
            }
            #[inline]
            fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                let h = self.shared();
                h.allocate_zeroed(layout)
            }
            #[inline]
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                let h = self.shared();
                unsafe { h.deallocate(ptr, layout) }
            }
            #[inline]
            unsafe fn grow(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                let h = self.shared();
                unsafe { h.grow(ptr, old, new) }
            }
            #[inline]
            unsafe fn grow_zeroed(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                let h = self.shared();
                unsafe { h.grow_zeroed(ptr, old, new) }
            }
            #[inline]
            unsafe fn shrink(
                &self,
                ptr: NonNull<u8>,
                old: Layout,
                new: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                let h = self.shared();
                unsafe { h.shrink(ptr, old, new) }
            }
        }
    };
}

impl<B: Backend> SecretHeap<B> {
    #[inline]
    fn shared(&self) -> &HeapOf {
        &self.heap
    }
}

impl<B: Backend> SecretAlloc<B> {
    #[inline]
    fn shared(&self) -> &'static GlobalPool {
        &POOLS[B::INDEX]
    }
}

forward_allocator!(SecretHeap<B>);
forward_allocator!(SecretAlloc<B>);

/// The heap behind [`SecretAlloc`], with fixed settings.
pub(crate) type GlobalPool = Reclaim<Pool>;

const fn global_pool<B: Backend>() -> GlobalPool {
    Reclaim::new(|| Pool::from_parts(&HeapConfig::default(), B::KINDS, B::DEFAULT_MIN))
}

mod sealed {
    pub trait Sealed {
        const INDEX: usize;
    }
}

/// Which memory a [`SecretAlloc`] or [`SecretHeap`] uses. Sealed: one of
/// [`Auto`], [`MemfdSecret`], [`Mlocked`], [`Plain`].
pub trait Backend: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// Backings tried for new memory, strongest first.
    const KINDS: &'static [BackingKind];
    /// Weakest backing allowed when the config does not say.
    const DEFAULT_MIN: BackingKind;

    /// Weakest backing the process-wide pool's current memory uses (`None`
    /// while it has none).
    fn backing_kind() -> Option<BackingKind> {
        POOLS[Self::INDEX].inspect(|p| p?.backing_kind())
    }

    /// Counters of the process-wide pool's current memory.
    fn stats() -> PoolStats {
        POOLS[Self::INDEX]
            .inspect(|p| p.map(SizeClass::stats))
            .unwrap_or_default()
    }
}

macro_rules! backends {
    ($($(#[$m:meta])* $name:ident = $idx:literal, [$($kind:ident),+], $min:ident;)+) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $name;
        impl sealed::Sealed for $name {
            const INDEX: usize = $idx;
        }
        impl Backend for $name {
            const KINDS: &'static [BackingKind] = &[$(BackingKind::$kind),+];
            const DEFAULT_MIN: BackingKind = BackingKind::$min;
        }
    )+
        /// One pool per backend, indexed by `Sealed::INDEX`. They create their
        /// heaps lazily, so they can simply exist from the start.
        pub(crate) static POOLS: [GlobalPool; [$($idx),+].len()] = [$(global_pool::<$name>()),+];

        // Each backend's INDEX is its place in POOLS.
        const _: () = {
            let mut i = 0;
            $(
                assert!(<$name as sealed::Sealed>::INDEX == i);
                i += 1;
            )+
            let _ = i;
        };
    };
}

backends! {
    /// `memfd_secret`, falling back to `mlock`, and to plain pages only if
    /// a [`SecretHeap`]'s `min_backing` allows it.
    Auto = 0, [MemfdSecret, Mlocked, Plain], Mlocked;
    /// `memfd_secret` only.
    MemfdSecret = 1, [MemfdSecret], MemfdSecret;
    /// `mlock`ed anonymous pages only.
    Mlocked = 2, [Mlocked], Mlocked;
    /// Ordinary pages: zero on free, no swap or direct-map protection.
    Plain = 3, [Plain], Plain;
}

/// Handle to the process-wide pool of backend `B`. It has fixed settings;
/// use a [`SecretHeap`] for others.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SecretAlloc<B: Backend = Auto>(PhantomData<B>);

impl<B: Backend> SecretAlloc<B> {
    pub const fn new() -> Self {
        SecretAlloc(PhantomData)
    }
}

pub type SecretVec<T, B = Auto> = Vec<T, SecretAlloc<B>>;
pub type SecretBox<T, B = Auto> = Box<T, SecretAlloc<B>>;
/// Use instead of `String` (which has no allocator parameter).
pub type SecretBytes<B = Auto> = SecretVec<u8, B>;

/// Fallible helpers: `Vec::push` and friends abort on allocation failure.
pub fn try_vec_with_capacity<T, A: Allocator>(
    cap: usize,
    alloc: A,
) -> Result<Vec<T, A>, TryReserveError> {
    let mut v = Vec::new_in(alloc);
    v.try_reserve_exact(cap)?;
    Ok(v)
}

pub fn try_bytes_from<B: Backend>(src: &[u8]) -> Result<SecretBytes<B>, TryReserveError> {
    let mut v = try_vec_with_capacity(src.len(), SecretAlloc::new())?;
    v.extend_from_slice(src);
    Ok(v)
}

pub trait TryVecExt<T> {
    fn try_push(&mut self, value: T) -> Result<(), TryReserveError>;
    fn try_extend_from_slice(&mut self, src: &[T]) -> Result<(), TryReserveError>
    where
        T: Clone;
}

impl<T, A: Allocator> TryVecExt<T> for Vec<T, A> {
    fn try_push(&mut self, value: T) -> Result<(), TryReserveError> {
        self.try_reserve(1)?;
        self.push(value);
        Ok(())
    }
    fn try_extend_from_slice(&mut self, src: &[T]) -> Result<(), TryReserveError>
    where
        T: Clone,
    {
        self.try_reserve(src.len())?;
        self.extend_from_slice(src);
        Ok(())
    }
}

/// `Box::try_new_in` is still unstable (allocator_ext); this is the stable equivalent.
pub fn try_box_in<T, A: Allocator>(value: T, alloc: A) -> Result<Box<T, A>, (T, AllocError)> {
    let layout = Layout::new::<T>();
    match alloc.allocate(layout) {
        Ok(p) => {
            let p = p.cast::<T>().as_ptr();
            // SAFETY: freshly allocated for T's layout (or dangling for a ZST).
            unsafe {
                p.write(value);
                Ok(Box::from_raw_in(p, alloc))
            }
        }
        Err(e) => Err((value, e)),
    }
}
