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
    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(crate) fn tombstone(&self) -> bool {
        imp::tombstone(self)
    }

    pub(crate) fn overlaps(&self, start: usize, len: usize) -> bool {
        let base = self.area.addr().get();
        start < base + self.area_len && base < start + len
    }
}

/// Unix: `mmap` + `mlock`, `memfd_secret` on Linux. Fork safety needs a way to
/// keep regions out of children (`MADV_DONTFORK` / `minherit`).
#[cfg(all(
    any(
        target_os = "linux",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd"
    ),
    not(miri)
))]
mod imp {
    use super::*;
    use core::ptr::null_mut;
    use libc::{
        MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_NONE, PROT_READ, PROT_WRITE, c_int, c_void,
    };
    #[cfg(target_os = "linux")]
    use libc::{MAP_FIXED_NOREPLACE, MAP_NORESERVE, MAP_SHARED};
    #[cfg(target_os = "linux")]
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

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
        // Reserve the whole area as PROT_NONE first, then fill the middle. Each fill
        // step either succeeds or leaves the placeholder untouched, except a failed
        // mremap (see below), so the munmap on failure cannot hit another thread's
        // new mapping.
        // No MAP_NORESERVE: making it writable later then charges overcommit normally.
        // SAFETY: fresh mapping at a kernel-chosen address.
        let area = unsafe { placeholder(null_mut(), area_len, 0)? };
        // SAFETY: area..area+area_len is ours.
        let data = unsafe { area.add(g) };
        let r = match kind {
            #[cfg(target_os = "linux")]
            BackingKind::MemfdSecret => unsafe { map_memfd_secret(data, len) },
            #[cfg(not(target_os = "linux"))]
            BackingKind::MemfdSecret => Err(Fill::Intact(io::ErrorKind::Unsupported.into())),
            BackingKind::Mlocked => unsafe { make_rw(data, len, true) }.map_err(Fill::Intact),
            BackingKind::Plain => unsafe { make_rw(data, len, false) }.map_err(Fill::Intact),
        };
        // SAFETY: data..data+len is a mapping we own.
        let r = r.and_then(|()| unsafe { no_dump_no_fork(data, len) }.map_err(Fill::Intact));
        match r {
            Ok(()) => {}
            Err(Fill::Intact(e)) => {
                // SAFETY: the area is still exclusively ours and has no holes.
                unsafe { libc::munmap(area.cast(), area_len) };
                return Err(e);
            }
            Err(Fill::Hole(e)) => {
                // The middle may be partly unmapped and already reused by another
                // thread: unmap only the guard pages and leak the middle's address
                // range (it holds no memory of ours).
                unsafe {
                    if g != 0 {
                        libc::munmap(area.cast(), g);
                        libc::munmap(data.add(len).cast(), g);
                    }
                }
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

    /// Keep the pages out of core dumps (best effort) and out of fork children
    /// (required: see `fork`).
    unsafe fn no_dump_no_fork(data: *mut u8, len: usize) -> io::Result<()> {
        let ok = |r: c_int| {
            if r == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        };
        cfg_select! {
            target_os = "linux" => unsafe {
                // memfd_secret VMAs already get VM_DONTDUMP from the kernel; harmless
                // to repeat. MADV_DONTFORK (not WIPEONFORK) for every kind:
                // WIPEONFORK does not work on the shared memfd_secret mapping, and
                // one rule for all kinds keeps fork handling simple.
                libc::madvise(data.cast(), len, libc::MADV_DONTDUMP);
                ok(libc::madvise(data.cast(), len, libc::MADV_DONTFORK))
            }
            target_vendor = "apple" => unsafe {
                // No core-dump exclusion on Darwin.
                ok(libc::minherit(data.cast(), len, libc::VM_INHERIT_NONE))
            }
            any(target_os = "freebsd", target_os = "dragonfly") => unsafe {
                libc::madvise(data.cast(), len, libc::MADV_NOCORE);
                ok(libc::minherit(data.cast(), len, libc::INHERIT_NONE))
            }
            _ => unsafe { ok(libc::minherit(data.cast(), len, libc::MAP_INHERIT_NONE)) }
        }
    }

    /// How a failed fill left the placeholder.
    enum Fill {
        /// Untouched: the whole area can be unmapped.
        Intact(io::Error),
        /// Possibly partly unmapped (failed mremap).
        #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
        Hole(io::Error),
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

    #[cfg(target_os = "linux")]
    unsafe fn map_memfd_secret(data: *mut u8, len: usize) -> Result<(), Fill> {
        let tmp = unsafe { map_memfd_secret_tmp(len) }.map_err(Fill::Intact)?;
        // Move it over the placeholder in one step. mremap unmaps the target before
        // it can still fail (e.g. ENOMEM in move_vma), so a failure here may leave
        // a hole.
        let flags = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
        let r = check(unsafe { libc::mremap(tmp.cast(), len, len, flags, data) });
        r.map(drop).map_err(|e| {
            // SAFETY: a failed mremap leaves the source in place; dropping it
            // releases its memlock charge.
            unsafe { libc::munmap(tmp.cast(), len) };
            Fill::Hole(e)
        })
    }

    /// A prefaulted memfd_secret mapping of `len` bytes at a kernel-chosen address.
    /// A failure leaves nothing behind.
    #[cfg(target_os = "linux")]
    unsafe fn map_memfd_secret_tmp(len: usize) -> io::Result<*mut u8> {
        // Opened per region: a process-wide fd could be closed or replaced behind
        // our back (closefrom, close_range, dup2), and one transient error (EMFILE)
        // would be cached for good. Only a missing or forbidden /dev/zero means the
        // pages can never be prefaulted (see `prefault`); report that like a missing
        // syscall so the pool stops trying memfd_secret.
        let zero = dev_zero().map_err(|e| match e.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied => {
                io::ErrorKind::Unsupported.into()
            }
            _ => e,
        })?;
        // SAFETY: plain syscall.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) } as c_int;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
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
        unsafe { prefault(zero.as_raw_fd(), tmp, len) }.inspect_err(|_| {
            // SAFETY: tmp is our own mapping; dropping it releases its memlock charge.
            unsafe { libc::munmap(tmp.cast(), len) };
        })?;
        Ok(tmp)
    }

    /// Opens `/dev/zero` without touching the heap.
    #[cfg(target_os = "linux")]
    fn dev_zero() -> io::Result<OwnedFd> {
        // SAFETY: plain open of a constant path.
        let fd = unsafe { libc::open(c"/dev/zero".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd was just opened and is owned by nobody else.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    /// Linux 7.3 (and stable backports, e.g. Debian 6.1.192/6.12.113, Ubuntu 7.0
    /// azure) charge memfd_secret pages to the user's RLIMIT_MEMLOCK when a page is
    /// first touched, and a failed charge is SIGBUS on that access; mmap no longer
    /// returns EAGAIN. MADV_POPULATE_WRITE is EINVAL on secretmem (no GUP). So
    /// touch every page from the kernel by reading /dev/zero into it: a failed
    /// fault there is just EFAULT. Pages are zero either way.
    #[cfg(target_os = "linux")]
    unsafe fn prefault(zero: c_int, p: *mut u8, len: usize) -> io::Result<()> {
        let mut done = 0;
        while done < len {
            match unsafe { libc::read(zero, p.add(done).cast(), len - done) } {
                n if n > 0 => done += n as usize,
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                _ => {
                    let e = io::Error::last_os_error();
                    if e.kind() != io::ErrorKind::Interrupted {
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe { libc::munmap(m.area.as_ptr().cast(), m.area_len) };
    }

    pub(super) fn tombstone(m: &Mapping) -> bool {
        // NOREPLACE: only fill the hole DONTFORK left; never replace anything.
        // Elsewhere the address is only a hint, which never replaces either.
        #[cfg(target_os = "linux")]
        let flags = MAP_FIXED_NOREPLACE | MAP_NORESERVE;
        #[cfg(not(target_os = "linux"))]
        let flags = 0;
        // SAFETY: only maps where nothing is mapped.
        let at = m.base.as_ptr();
        match unsafe { placeholder(at, m.len, flags) } {
            Ok(p) if p == at => true,
            Ok(p) => {
                // The kernel put it elsewhere (a plain hint, or before Linux 4.17
                // where NOREPLACE is only a hint too).
                // SAFETY: p is the mapping just created.
                unsafe { libc::munmap(p.cast(), m.len) };
                false
            }
            Err(_) => false,
        }
    }
}

/// Windows: `VirtualAlloc`, plus `VirtualLock` for `Mlocked`. No fork.
#[cfg(all(windows, not(miri)))]
mod imp {
    use super::*;
    use core::ptr::null_mut;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualLock,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    pub(super) fn page_size() -> usize {
        // SAFETY: GetSystemInfo fills the struct and cannot fail.
        let mut info: SYSTEM_INFO = unsafe { core::mem::zeroed() };
        unsafe { GetSystemInfo(&mut info) };
        info.dwPageSize as usize
    }

    pub(super) fn map(len: usize, kind: BackingKind, guard: bool) -> io::Result<Mapping> {
        if kind == BackingKind::MemfdSecret {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let g = if guard { page_size() } else { 0 };
        let area_len = len + 2 * g;
        // Reserve the whole area as no-access, then commit the middle.
        // SAFETY: fresh reservation at a system-chosen address.
        let area = unsafe { VirtualAlloc(null_mut(), area_len, MEM_RESERVE, PAGE_NOACCESS) };
        if area.is_null() {
            return Err(io::Error::last_os_error());
        }
        let area = area.cast::<u8>();
        // SAFETY: inside the reservation.
        let data = unsafe { area.add(g) };
        let r = unsafe {
            if VirtualAlloc(data.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null() {
                Err(io::Error::last_os_error())
            } else if kind == BackingKind::Mlocked && VirtualLock(data.cast(), len) == 0 {
                // Limited by the process's minimum working set size.
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        };
        if let Err(e) = r {
            // SAFETY: our reservation; releasing it also decommits and unlocks.
            unsafe { VirtualFree(area.cast(), 0, MEM_RELEASE) };
            return Err(e);
        }
        Ok(Mapping {
            // SAFETY: VirtualAlloc returned non-null.
            base: unsafe { NonNull::new_unchecked(data) },
            len,
            kind,
            area: unsafe { NonNull::new_unchecked(area) },
            area_len,
        })
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe { VirtualFree(m.area.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(super) fn tombstone(_: &Mapping) -> bool {
        true
    }
}

/// Miri and other targets: heap memory reported as `Plain`.
#[cfg(any(
    miri,
    not(any(
        any(
            target_os = "linux",
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "netbsd",
            target_os = "openbsd"
        ),
        windows
    ))
))]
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

    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(super) fn tombstone(_: &Mapping) -> bool {
        true
    }
}
