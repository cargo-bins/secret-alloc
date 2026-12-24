//! Prototype secret allocator, in layers:
//!
//! 1. **[`sys`]: OS mechanisms**, one page-granular [`Allocator`] each, plus
//!    [`sys::Best`] which picks the strongest that works:
//!
//!    | platform | mechanisms |
//!    |---|---|
//!    | Linux | `sys::MemfdSecret`, `sys::Mlock`, [`sys::Plain`] |
//!    | macOS, FreeBSD, DragonFly, NetBSD, OpenBSD | `sys::Mlock`, [`sys::Plain`] |
//!    | Windows | `sys::VirtualLock`, [`sys::Plain`] |
//!
//!    Elsewhere (and under Miri) a heap mock that reports
//!    [`BackingKind::Plain`] is used.
//!    Each allocation reserves address space after it and grows in place by
//!    committing more of it. They also implement [`Source`], which lets a
//!    pooling allocator ask for that growth explicitly.
//! 2. **Strategies: allocators over an underlying allocator.** [`SizeClass<A>`]
//!    takes chunks from any [`Source`] `A` (default [`sys::Best`]) and grows
//!    its newest chunk in place, so memory stays contiguous; it zeroes every
//!    block it gets back and keeps in-place grow/shrink. Any other allocator
//!    that takes its memory from a `sys` allocator works too (e.g. `talc` with
//!    its `AllocatorSource`), wrapped in [`ZeroOnDealloc`]. Such an allocator
//!    knows nothing about `fork`: if it keeps metadata inside its memory (as
//!    talc does), its first use in a fork child faults, because that memory is
//!    fenced off there.
//!    These keep all the memory they ever took.
//! 3. **Wrappers:** [`Reclaim`] creates an allocator that can tell when it is
//!    [`Idle`] (such as `SizeClass`) on its first allocation and drops it (returning its memory) when its last block is freed;
//!    [`SliceAlloc`] lays blocks out like `SizeClass` in a buffer you provide;
//!    [`ZeroOnDealloc`] adds zero-on-free to any allocator (giving up in-place
//!    grow/shrink).
//! 4. **[`SecretAlloc<B>`]**: a zero-sized handle to one process-wide
//!    `Reclaim<SizeClass>` per backend `B`:
//!
//!    | backend | tries | default minimum |
//!    |---|---|---|
//!    | [`Auto`] (default) | `memfd_secret`, then `mlock`, then plain | `Mlocked` |
//!    | [`MemfdSecret`] | `memfd_secret` only | — |
//!    | [`Mlocked`] | `mlock`ed anonymous pages only | — |
//!    | [`Plain`] | ordinary pages (zero on free only) | — |
//!
//!    [`PoolConfig::min_backing`] sets the weakest backing a pool may use.
//!
//! Every byte handed out is zeroed before it is reused, and reallocation never
//! leaves an unzeroed copy behind.
//!
//! Do not register it as `#[global_allocator]`: `RLIMIT_MEMLOCK` is far too
//! small for a whole process.
//!
//! A `memfd_secret` file blocks hibernation for as long as it exists. The
//! process-wide pools create theirs on the first allocation and close them
//! when their last block is freed, so hibernation is blocked only while
//! secrets are stored. With [`PoolConfig::reserve_bytes`], [`Backend::init`]
//! maps memory up front instead, and that pool keeps it until the process
//! exits.

// Kani's pinned nightly predates the 1.100 stabilisation of `Allocator`.
#![cfg_attr(kani, feature(allocator_api))]

use core::alloc::{AllocError, Allocator, Layout};
use core::marker::PhantomData;
use core::ptr::NonNull;
use std::collections::TryReserveError;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

mod backing;
mod contract;
mod fork;
mod heap;
mod pages;
#[cfg(kani)]
mod proofs;
mod reclaim;
#[cfg(test)]
mod refine;
mod slice;
#[cfg(test)]
mod spec;
pub mod sys;
#[cfg(test)]
mod tests;
mod wrap;

pub use backing::BackingKind;
pub use heap::SizeClass;
pub use reclaim::{Idle, Reclaim};
pub use slice::SliceAlloc;
pub use sys::Source;
pub use wrap::ZeroOnDealloc;

pub(crate) type Pool = SizeClass<sys::Kinds>;

/// A process-wide pool: its heap is created on first use and dropped
/// (closing its `memfd_secret` files) whenever it becomes idle, unless `init`
/// reserved memory up front.
pub(crate) struct GlobalPool {
    heap: Reclaim<Pool, Box<dyn Fn() -> Pool + Send + Sync>>,
    /// The user's callback. The heap itself only notes a degrade in
    /// [`DEGRADED`], under the `Reclaim` lock; [`report_degrade`] calls this
    /// after that lock is released.
    on_degrade: Option<fn(BackingKind)>,
}

/// Per pool: weakest backing a heap noted since the last report, as
/// `kind as u8 + 1` (0: none).
static DEGRADED: [AtomicU8; 4] = [const { AtomicU8::new(0) }; 4];
/// Per pool: weakest backing reported to `on_degrade` in this process.
static REPORTED: [AtomicU8; 4] = [const { AtomicU8::new(0) }; 4];

/// The global heaps' `on_degrade`: runs under the pool's locks, so it only
/// records the backing.
fn note_degrade<B: Backend>(kind: BackingKind) {
    DEGRADED[B::INDEX].fetch_max(kind as u8 + 1, Ordering::AcqRel);
}

/// Call the user's `on_degrade` for a backing weaker than any reported
/// before, outside every pool lock. Once per backing, even though heaps come
/// and go.
#[inline]
fn report_degrade<B: Backend>(pool: &GlobalPool) {
    if DEGRADED[B::INDEX].load(Ordering::Relaxed) != 0 {
        report_degrade_slow::<B>(pool);
    }
}

#[cold]
fn report_degrade_slow<B: Backend>(pool: &GlobalPool) {
    let noted = DEGRADED[B::INDEX].swap(0, Ordering::AcqRel);
    if noted <= REPORTED[B::INDEX].fetch_max(noted, Ordering::AcqRel) {
        return;
    }
    let kind = BackingKind::ALL[noted as usize - 1];
    if let Some(cb) = pool.on_degrade {
        // Allocator methods must not unwind.
        if std::panic::catch_unwind(|| cb(kind)).is_err() {
            std::process::abort();
        }
    }
}

/// Fork child: report degrades again, as the heaps start over.
#[cfg_attr(not(all(unix, not(miri))), allow(dead_code))]
pub(crate) fn reset_degrade_after_fork() {
    for a in DEGRADED.iter().chain(&REPORTED) {
        a.store(0, Ordering::Relaxed);
    }
}

impl Pool {
    /// A pool over the backings in `kinds` that `cfg.min_backing` (default
    /// `default_min`) allows.
    pub(crate) fn from_parts(
        cfg: PoolConfig,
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
        SizeClass::with_config(src, cfg.size_class)
    }
}

/// Settings for a process-wide pool ([`Backend::init`]): which memory it
/// uses, plus the settings of its [`SizeClass`] heap.
#[derive(Clone, Debug, Default)]
pub struct PoolConfig {
    /// Weakest backing the pool may use; allocations fail rather than go
    /// below it. `None` means the backend's default (`Mlocked` for [`Auto`]).
    pub min_backing: Option<BackingKind>,
    /// Bytes mapped up front by [`Backend::init`]. The default, 0, maps
    /// nothing until the first allocation, and gives the memory back (closing
    /// any `memfd_secret` file, which blocks hibernation) whenever the pool
    /// becomes empty. Otherwise the pool keeps its memory for good.
    pub reserve_bytes: usize,
    /// Disable the `PROT_NONE` page before and after every chunk.
    pub no_guard_pages: bool,
    /// The pool's heap.
    pub size_class: SizeClassConfig,
    #[cfg(test)]
    pub(crate) simulate_no_memfd_secret: bool,
    #[cfg(test)]
    pub(crate) simulate_no_mlock: bool,
}

/// Settings for a [`SizeClass`] ([`SizeClass::with_config`]), also used by the
/// process-wide pools ([`PoolConfig::size_class`]).
#[derive(Clone, Debug, Default)]
pub struct SizeClassConfig {
    /// How much to take at a time when the heap needs memory (default 64 KiB).
    pub chunk_bytes: Option<usize>,
    /// Address space to keep for each chunk to grow into in place (default
    /// 1 GiB on 64-bit targets, 16 MiB elsewhere), for sources that can.
    pub region_bytes: Option<usize>,
    /// Page size of the heap's bookkeeping (a power of two, 64 bytes to 1 GiB;
    /// default: the OS page size). Small blocks share a page; larger ones are
    /// runs of whole pages.
    pub page_bytes: Option<usize>,
    /// Called, after the pool lock is released, each time the pool starts
    /// using a backing weaker than any it used before and weaker than its
    /// first choice (so at most twice for [`Auto`]; again in a fork child).
    /// Calls from different threads can overlap and arrive out of order
    /// (`Plain` before `Mlocked`), so keep the weakest backing seen.
    /// A panic in it aborts the process.
    pub on_degrade: Option<fn(BackingKind)>,
}

#[cfg(test)]
impl PoolConfig {
    fn simulated_off(&self, kind: BackingKind) -> bool {
        match kind {
            BackingKind::MemfdSecret => self.simulate_no_memfd_secret,
            BackingKind::Mlocked => self.simulate_no_mlock,
            BackingKind::Plain => false,
        }
    }
}

/// Counters from [`Backend::stats`] or [`SizeClass::stats`]. `regions` counts
/// chunks; memory whose source does not report its backing counts as
/// `plain_bytes`.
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
    /// Frees of pointers the pool does not know: bugs, double frees, or, in a
    /// fork child, blocks from before the fork that reach a heap built since.
    pub foreign_frees: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum InitError {
    /// The pool already exists (configured by an earlier `init`, even one
    /// that failed after the page size check, or created by a first
    /// allocation).
    AlreadyInitialized,
    /// `size_class.page_bytes` is not a power of two of at least 64. The pool
    /// is not created.
    PageBytes,
    /// `min_backing` rules out every backing this backend has.
    NoBacking,
    /// `pthread_atfork` failed; the pool refuses to map memory.
    AtFork,
    /// Could not map the reserve with the allowed backings.
    Reserve,
}

/// One pool per backend, indexed by `Sealed::INDEX`.
static POOLS: [OnceLock<GlobalPool>; 4] = [const { OnceLock::new() }; 4];

mod sealed {
    pub trait Sealed {
        const INDEX: usize;
    }
}

/// Where a [`SecretAlloc`] gets its pages. Sealed: one of [`Auto`],
/// [`MemfdSecret`], [`Mlocked`], [`Plain`].
pub trait Backend: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// Backings tried for a new region, strongest first.
    const KINDS: &'static [BackingKind];
    /// `min_backing` when the config leaves it unset.
    const DEFAULT_MIN: BackingKind;

    /// Configure this backend's pool. Must run before the first allocation
    /// from it. Maps memory only if `cfg.reserve_bytes` is not 0, and then
    /// returns the weakest backing in use; otherwise returns `None`, and a
    /// backing that does not work only shows up as a failed allocation. Set
    /// `reserve_bytes` to find out here instead.
    fn init(cfg: PoolConfig) -> Result<Option<BackingKind>, InitError> {
        let reserve = cfg.reserve_bytes;
        let min = cfg.min_backing.unwrap_or(Self::DEFAULT_MIN);
        // The heap is only built at the first allocation, where a panic must
        // not happen: check what `Pages` would assert on.
        if cfg
            .size_class
            .page_bytes
            .is_some_and(|p| !pages::valid_page_size(p))
        {
            return Err(InitError::PageBytes);
        }
        let mut created = false;
        let pool = new_pool::<Self>(|| {
            created = true;
            cfg
        });
        if !created {
            return Err(InitError::AlreadyInitialized);
        }
        if !fork::registered() {
            return Err(InitError::AtFork);
        }
        if !Self::KINDS.iter().any(|k| *k <= min) {
            return Err(InitError::NoBacking);
        }
        if reserve == 0 {
            return Ok(None);
        }
        let r = pool
            .heap
            .pin(|p| p.with(|h, src| h.reserve(src, reserve)))
            .map_err(|_| InitError::Reserve);
        report_degrade::<Self>(pool);
        r
    }

    /// Weakest backing the pool's current heap has used (`None` while the
    /// pool holds no memory).
    fn backing_kind() -> Option<BackingKind> {
        POOLS[Self::INDEX]
            .get()?
            .heap
            .inspect(|p| p?.lock().backing_kind())
    }

    /// Counters of the pool's current heap. They start over whenever the pool
    /// gives its memory back (all zero while it holds none).
    fn stats() -> PoolStats {
        POOLS[Self::INDEX]
            .get()
            .and_then(|p| p.heap.inspect(|p| Some(p?.lock().stats())))
            .unwrap_or_default()
    }
}

fn pool<B: Backend>() -> &'static GlobalPool {
    match POOLS[B::INDEX].get() {
        Some(p) => p,
        None => new_pool::<B>(PoolConfig::default),
    }
}

/// Create and publish `B`'s pool (if nobody did yet) while holding the fork
/// creation lock, so `fork` never sees a half-created pool.
fn new_pool<B: Backend>(cfg: impl FnOnce() -> PoolConfig) -> &'static GlobalPool {
    fork::register();
    let _creating = fork::creating();
    POOLS[B::INDEX].get_or_init(|| {
        let mut cfg = cfg();
        let on_degrade = cfg.size_class.on_degrade.replace(note_degrade::<B>);
        GlobalPool {
            heap: Reclaim::new(Box::new(move || {
                Pool::from_parts(cfg.clone(), B::KINDS, B::DEFAULT_MIN)
            })),
            on_degrade,
        }
    })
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
    )+};
}

backends! {
    /// `memfd_secret`, falling back to `mlock`, and to plain pages only if
    /// `min_backing` allows it.
    Auto = 0, [MemfdSecret, Mlocked, Plain], Mlocked;
    /// `memfd_secret` only.
    MemfdSecret = 1, [MemfdSecret], MemfdSecret;
    /// `mlock`ed anonymous pages only.
    Mlocked = 2, [Mlocked], Mlocked;
    /// Ordinary pages: zero on free, no swap or direct-map protection.
    Plain = 3, [Plain], Plain;
}

/// Shorthand for `Auto::init`.
pub fn init(cfg: PoolConfig) -> Result<Option<BackingKind>, InitError> {
    Auto::init(cfg)
}

/// Handle to the process-wide pool of backend `B`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SecretAlloc<B: Backend = Auto>(PhantomData<B>);

impl<B: Backend> SecretAlloc<B> {
    pub const fn new() -> Self {
        SecretAlloc(PhantomData)
    }
}

// SAFETY: forwards to the backend's pool, which lives for the rest of the process.
unsafe impl<B: Backend> Allocator for SecretAlloc<B> {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let pool = pool::<B>();
        let r = pool.heap.allocate(layout);
        report_degrade::<B>(pool);
        r
    }
    #[inline]
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let pool = pool::<B>();
        let r = pool.heap.allocate_zeroed(layout);
        report_degrade::<B>(pool);
        r
    }
    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { pool::<B>().heap.deallocate(ptr, layout) }
    }
    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let pool = pool::<B>();
        let r = unsafe { pool.heap.grow(ptr, old, new) };
        report_degrade::<B>(pool);
        r
    }
    #[inline]
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let pool = pool::<B>();
        let r = unsafe { pool.heap.grow_zeroed(ptr, old, new) };
        report_degrade::<B>(pool);
        r
    }
    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // A shrink can move the block, which may take new memory.
        let pool = pool::<B>();
        let r = unsafe { pool.heap.shrink(ptr, old, new) };
        report_degrade::<B>(pool);
        r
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
