//! OS memory backing for pool regions.

use core::ptr::NonNull;
use std::io;

/// Which kind of memory backs a region, strongest first (so `Ord` puts the
/// strongest first; use [`BackingKind::is_weaker_than`] to compare).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingKind {
    /// Linux `memfd_secret`: removed from the kernel direct map, never swapped.
    MemfdSecret,
    /// Anonymous pages locked with `mlock`, excluded from core dumps.
    Mlocked,
    /// Ordinary pages (still zeroed on free, still excluded from core dumps where possible).
    Plain,
}

impl BackingKind {
    pub fn is_weaker_than(self, other: BackingKind) -> bool {
        self > other
    }
}

/// One mapped region: `len` usable bytes at `base`, optionally surrounded by one
/// `PROT_NONE` guard page on each side (`area`).
#[derive(Debug)]
pub(crate) struct Mapping {
    pub(crate) base: NonNull<u8>,
    pub(crate) len: usize,
    pub(crate) kind: BackingKind,
    area: NonNull<u8>,
    area_len: usize,
}

// SAFETY: a Mapping is plain address-range bookkeeping; access is synchronised by the pool.
unsafe impl Send for Mapping {}

pub(crate) fn page_size() -> usize {
    imp::page_size()
}

impl Mapping {
    pub(crate) fn new(len: usize, kind: BackingKind, guard: bool) -> io::Result<Self> {
        imp::map(len, kind, guard)
    }

    /// # Safety
    /// Nothing may use the region afterwards.
    pub(crate) unsafe fn unmap(&self) {
        unsafe { imp::unmap(self) }
    }

    /// After fork the region is gone in the child (`MADV_DONTFORK`). Put a
    /// `PROT_NONE` placeholder there so the address range is never reused and
    /// stale pointers fault instead of hitting a new allocation. Returns false
    /// if the placeholder could not be mapped (e.g. ENOMEM).
    pub(crate) fn tombstone(&self) -> bool {
        imp::tombstone(self)
    }

    pub(crate) fn overlaps(&self, start: usize, len: usize) -> bool {
        let base = self.area.addr().get();
        start < base + self.area_len && base < start + len
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::*;
    use core::ptr::null_mut;
    use libc::{
        MAP_ANONYMOUS, MAP_FAILED, MAP_FIXED_NOREPLACE, MAP_NORESERVE, MAP_PRIVATE, MAP_SHARED,
        PROT_NONE, PROT_READ, PROT_WRITE, c_int, c_void,
    };

    pub(super) fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    fn check(p: *mut c_void) -> io::Result<*mut u8> {
        if p == MAP_FAILED {
            Err(io::Error::last_os_error())
        } else {
            Ok(p.cast())
        }
    }

    unsafe fn placeholder(at: *mut u8, len: usize, extra: c_int) -> io::Result<*mut u8> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | extra;
        check(unsafe { libc::mmap(at.cast(), len, PROT_NONE, flags, -1, 0) })
    }

    pub(super) fn map(len: usize, kind: BackingKind, guard: bool) -> io::Result<Mapping> {
        let g = if guard { page_size() } else { 0 };
        let area_len = len + 2 * g;
        // Reserve the whole area as PROT_NONE first and fill the middle in a way that
        // either succeeds or leaves the placeholder untouched. The area never has a
        // hole, so the munmap on failure cannot hit another thread's new mapping.
        // No MAP_NORESERVE: making it writable later then charges overcommit normally.
        // SAFETY: fresh mapping at a kernel-chosen address.
        let area = unsafe { placeholder(null_mut(), area_len, 0)? };
        // SAFETY: area..area+area_len is ours.
        let data = unsafe { area.add(g) };
        let r = unsafe {
            match kind {
                BackingKind::MemfdSecret => map_memfd_secret(data, len),
                BackingKind::Mlocked => make_rw(data, len, true),
                BackingKind::Plain => make_rw(data, len, false),
            }
        };
        // memfd_secret VMAs already get VM_DONTDUMP from the kernel; harmless to repeat.
        // MADV_DONTFORK (not WIPEONFORK) for every kind: WIPEONFORK does not work on the
        // shared memfd_secret mapping, and one rule for all kinds keeps fork handling simple.
        // SAFETY: data..data+len is a mapping we own.
        let r = r.and_then(|()| unsafe {
            libc::madvise(data.cast(), len, libc::MADV_DONTDUMP);
            if libc::madvise(data.cast(), len, libc::MADV_DONTFORK) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
        if let Err(e) = r {
            // SAFETY: the area is still exclusively ours and has no holes.
            unsafe { libc::munmap(area.cast(), area_len) };
            return Err(e);
        }
        Ok(Mapping {
            // SAFETY: mmap never returns null on success here.
            base: unsafe { NonNull::new_unchecked(data) },
            len,
            kind,
            area: unsafe { NonNull::new_unchecked(area) },
            area_len,
        })
    }

    /// `mprotect` on the placeholder either succeeds or changes nothing.
    unsafe fn make_rw(data: *mut u8, len: usize, lock: bool) -> io::Result<()> {
        if unsafe { libc::mprotect(data.cast(), len, PROT_READ | PROT_WRITE) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // mlock also faults every page in, so later writes cannot fail.
        if lock && unsafe { libc::mlock(data.cast(), len) } != 0 {
            let e = io::Error::last_os_error();
            unsafe {
                libc::munlock(data.cast(), len);
                libc::mprotect(data.cast(), len, PROT_NONE);
            }
            return Err(e);
        }
        Ok(())
    }

    unsafe fn map_memfd_secret(data: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: plain syscall.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) } as c_int;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // Map at a kernel-chosen address first: a failure there leaves nothing behind.
        // Older kernels fail with EAGAIN here when RLIMIT_MEMLOCK would be exceeded.
        let tmp = unsafe {
            if libc::ftruncate(fd, len as libc::off_t) != 0 {
                Err(io::Error::last_os_error())
            } else {
                check(libc::mmap(
                    null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    fd,
                    0,
                ))
            }
        };
        // The mapping keeps the file alive; the fd is not needed any more.
        unsafe { libc::close(fd) };
        let tmp = tmp?;
        let r = unsafe { prefault(tmp, len) }.and_then(|()| {
            // Move it over the placeholder in one step (no hole in between).
            let flags = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
            check(unsafe { libc::mremap(tmp.cast(), len, len, flags, data) }).map(drop)
        });
        if r.is_err() {
            // SAFETY: tmp is our own mapping; dropping it releases its memlock charge.
            unsafe { libc::munmap(tmp.cast(), len) };
        }
        r
    }

    /// Linux 7.3 (and stable backports, e.g. Debian 6.1.192/6.12.113, Ubuntu 7.0
    /// azure) charge memfd_secret pages to the user's RLIMIT_MEMLOCK when a page is
    /// first touched, and a failed charge is SIGBUS on that access; mmap no longer
    /// returns EAGAIN. MADV_POPULATE_WRITE is EINVAL on secretmem (no GUP). So
    /// touch every page from the kernel by reading /dev/zero into it: a failed
    /// fault there is just EFAULT. Pages are zero either way.
    unsafe fn prefault(p: *mut u8, len: usize) -> io::Result<()> {
        let path = c"/dev/zero";
        let z = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if z < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut done = 0;
        let r = loop {
            if done == len {
                break Ok(());
            }
            match unsafe { libc::read(z, p.add(done).cast(), len - done) } {
                n if n > 0 => done += n as usize,
                0 => break Err(io::ErrorKind::UnexpectedEof.into()),
                _ => {
                    let e = io::Error::last_os_error();
                    if e.kind() != io::ErrorKind::Interrupted {
                        break Err(e);
                    }
                }
            }
        };
        unsafe { libc::close(z) };
        r
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe { libc::munmap(m.area.as_ptr().cast(), m.area_len) };
    }

    pub(super) fn tombstone(m: &Mapping) -> bool {
        // NOREPLACE: only fill the hole DONTFORK left; never replace anything.
        // SAFETY: only maps where nothing is mapped.
        unsafe { placeholder(m.base.as_ptr(), m.len, MAP_FIXED_NOREPLACE | MAP_NORESERVE).is_ok() }
    }
}

/// Miri / non-Linux mock: heap memory reported as `Plain`.
#[cfg(any(not(target_os = "linux"), miri))]
mod imp {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) fn map(len: usize, kind: BackingKind, _guard: bool) -> io::Result<Mapping> {
        if kind != BackingKind::Plain {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let layout =
            Layout::from_size_align(len, page_size()).map_err(|_| io::ErrorKind::InvalidInput)?;
        // SAFETY: len > 0.
        let p = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(io::ErrorKind::OutOfMemory)?;
        Ok(Mapping {
            base: p,
            len,
            kind,
            area: p,
            area_len: len,
        })
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe {
            dealloc(
                m.area.as_ptr(),
                Layout::from_size_align_unchecked(m.area_len, page_size()),
            )
        }
    }

    pub(super) fn tombstone(_: &Mapping) -> bool {
        true
    }
}
