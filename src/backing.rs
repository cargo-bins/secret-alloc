//! OS memory backing for pool regions.

use core::ptr::NonNull;
use std::io;

/// Which kind of memory backs a region, strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingKind {
    /// Linux `memfd_secret`: removed from the kernel direct map, never swapped.
    MemfdSecret,
    /// Anonymous pages locked with `mlock`, excluded from core dumps.
    Mlocked,
    /// Ordinary pages (still zeroed on free, still excluded from core dumps where possible).
    Plain,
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
    /// stale pointers fault instead of hitting a new allocation.
    pub(crate) fn tombstone(&self) {
        imp::tombstone(self)
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
mod imp {
    use super::*;
    use core::ptr::null_mut;
    use libc::{
        MAP_ANONYMOUS, MAP_FAILED, MAP_FIXED, MAP_FIXED_NOREPLACE, MAP_NORESERVE, MAP_PRIVATE,
        MAP_SHARED, PROT_NONE, PROT_READ, PROT_WRITE, c_int, c_void,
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
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | extra;
        check(unsafe { libc::mmap(at.cast(), len, PROT_NONE, flags, -1, 0) })
    }

    pub(super) fn map(len: usize, kind: BackingKind, guard: bool) -> io::Result<Mapping> {
        let g = if guard { page_size() } else { 0 };
        let area_len = len + 2 * g;
        // Reserve the whole area as PROT_NONE first; the data pages are then
        // mapped over the middle with MAP_FIXED, leaving the guard pages.
        // SAFETY: fresh mapping at a kernel-chosen address.
        let area = unsafe { placeholder(null_mut(), area_len, 0)? };
        // SAFETY: area..area+area_len is ours.
        let data = unsafe { area.add(g) };
        let r = unsafe {
            match kind {
                BackingKind::MemfdSecret => map_memfd_secret(data, len),
                BackingKind::Mlocked => map_anon(data, len, true),
                BackingKind::Plain => map_anon(data, len, false),
            }
        };
        if let Err(e) = r {
            // SAFETY: the area is still exclusively ours.
            unsafe { libc::munmap(area.cast(), area_len) };
            return Err(e);
        }
        // memfd_secret VMAs already get VM_DONTDUMP from the kernel; harmless to repeat.
        // MADV_DONTFORK (not WIPEONFORK) for every kind: WIPEONFORK does not work on the
        // shared memfd_secret mapping, and one rule for all kinds keeps fork handling simple.
        // SAFETY: data..data+len is a mapping we own.
        unsafe {
            libc::madvise(data.cast(), len, libc::MADV_DONTDUMP);
            if libc::madvise(data.cast(), len, libc::MADV_DONTFORK) != 0 {
                let e = io::Error::last_os_error();
                libc::munmap(area.cast(), area_len);
                return Err(e);
            }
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

    unsafe fn map_memfd_secret(data: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: plain syscall.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) } as c_int;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let r = (|| unsafe {
            if libc::ftruncate(fd, len as libc::off_t) != 0 {
                return Err(io::Error::last_os_error());
            }
            // The RLIMIT_MEMLOCK check (EAGAIN) happens before the kernel touches the
            // placeholder under MAP_FIXED, so a failure here leaves the reservation intact.
            check(libc::mmap(
                data.cast(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_FIXED,
                fd,
                0,
            ))
            .map(drop)
        })();
        // The mapping keeps the file alive; the fd is not needed any more.
        unsafe { libc::close(fd) };
        r
    }

    unsafe fn map_anon(data: *mut u8, len: usize, lock: bool) -> io::Result<()> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
        check(unsafe { libc::mmap(data.cast(), len, PROT_READ | PROT_WRITE, flags, -1, 0) })?;
        if lock && unsafe { libc::mlock(data.cast(), len) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe { libc::munmap(m.area.as_ptr().cast(), m.area_len) };
    }

    pub(super) fn tombstone(m: &Mapping) {
        // NOREPLACE: if the range still exists (DONTFORK failed), leave it alone and
        // never write to it: a shared memfd_secret page would still be the parent's.
        // SAFETY: only maps where nothing is mapped.
        let _ = unsafe { placeholder(m.base.as_ptr(), m.len, MAP_FIXED_NOREPLACE) };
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

    pub(super) fn tombstone(_: &Mapping) {}
}
