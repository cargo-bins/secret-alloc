//! OS memory backing: one contiguous reservation per region, committed lazily
//! from its start.

use core::ptr::NonNull;
use std::io;

/// Which kind of memory backs a region, strongest first (so `Ord` puts the
/// strongest first; use [`BackingKind::is_weaker_than`] to compare).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingKind {
    /// Linux `memfd_secret`: removed from the kernel direct map, never swapped.
    MemfdSecret,
    /// Pages locked in memory (`mlock` / `VirtualLock`), excluded from core dumps
    /// where the OS allows.
    Mlocked,
    /// Ordinary pages (still zeroed on free, still excluded from core dumps where possible).
    Plain,
}

impl BackingKind {
    pub fn is_weaker_than(self, other: BackingKind) -> bool {
        self > other
    }
}

/// One region: `reserved` bytes of address space at `base`, of which the first
/// `len` are usable; optionally one `PROT_NONE` guard page on each side
/// (`area`). Until the region is full, the uncommitted rest of the reservation
/// is the guard at its end.
#[derive(Debug)]
pub(crate) struct Mapping {
    pub(crate) base: NonNull<u8>,
    pub(crate) len: usize,
    pub(crate) reserved: usize,
    pub(crate) kind: BackingKind,
    area: NonNull<u8>,
    #[cfg_attr(not(any(feature = "fork", all(unix, not(miri)))), allow(dead_code))]
    area_len: usize,
    /// The memfd_secret file behind the region, kept to extend it. Closed
    /// when the mapping is dropped.
    #[cfg(all(target_os = "linux", not(miri)))]
    fd: Option<imp::SecretFd>,
}

// SAFETY: a Mapping is plain address-range bookkeeping; access is synchronised
// by its owner.
unsafe impl Send for Mapping {}

pub(crate) fn page_size() -> usize {
    imp::page_size()
}

/// Every open memfd_secret file of a region. The fork handlers hold this lock
/// across fork and the child closes them all, so a child never keeps the
/// parent's secret files open, whether or not it ever touches the heap that
/// owned them.
#[cfg(all(target_os = "linux", not(miri), feature = "fork"))]
pub(crate) static MEMFDS: std::sync::Mutex<Vec<libc::c_int>> = std::sync::Mutex::new(Vec::new());

#[cfg(all(target_os = "linux", not(miri), feature = "fork"))]
pub(crate) fn memfds() -> std::sync::MutexGuard<'static, Vec<libc::c_int>> {
    MEMFDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Mapping {
    /// Reserve `reserved` bytes (a multiple of the page size) and commit none.
    pub(crate) fn reserve(reserved: usize, kind: BackingKind, guard: bool) -> io::Result<Self> {
        imp::reserve(reserved, kind, guard)
    }

    /// Commit the next `add` bytes (a multiple of the page size, at most
    /// `reserved - len`). New memory is zero. On failure nothing changes,
    /// except that a region that cannot be restored stops growing
    /// (`reserved == len`).
    pub(crate) fn grow(&mut self, add: usize) -> io::Result<()> {
        if add > self.reserved - self.len {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        imp::grow(self, add)?;
        self.len += add;
        Ok(())
    }

    /// Reserve `reserved` bytes and commit the first `len`.
    pub(crate) fn new(
        len: usize,
        reserved: usize,
        kind: BackingKind,
        guard: bool,
    ) -> io::Result<Self> {
        let mut m = Self::reserve(reserved.max(len), kind, guard)?;
        if let Err(e) = m.grow(len) {
            // SAFETY: nothing uses it yet.
            unsafe { m.unmap() };
            return Err(e);
        }
        Ok(m)
    }

    /// Unmap the region. Its file is closed when the `Mapping` is dropped.
    ///
    /// # Safety
    /// Nothing may use the region afterwards.
    pub(crate) unsafe fn unmap(&self) {
        unsafe { imp::unmap(self) }
    }

    /// After fork the region is gone in the child (`MADV_DONTFORK`). Put a
    /// `PROT_NONE` placeholder there so the address range is never reused and
    /// stale pointers fault instead of hitting a new allocation. Returns false
    /// if the placeholder could not be mapped (e.g. ENOMEM). Forgets the
    /// region's file, which the fork child handler has closed; does not
    /// allocate.
    #[cfg(feature = "fork")]
    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(crate) fn tombstone(&mut self) -> bool {
        imp::tombstone(self)
    }

    #[cfg(feature = "fork")]
    pub(crate) fn overlaps(&self, start: usize, len: usize) -> bool {
        let base = self.area.addr().get();
        start < base + self.area_len && base < start + len
    }

    /// Address of the end of the usable part.
    #[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
    pub(crate) fn end(&self) -> usize {
        self.base.addr().get() + self.len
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
    #[cfg(target_os = "linux")]
    use libc::MAP_SHARED;
    use libc::{
        MAP_ANONYMOUS, MAP_FAILED, MAP_PRIVATE, PROT_NONE, PROT_READ, PROT_WRITE, c_int, c_void,
    };
    #[cfg(all(target_os = "linux", feature = "fork"))]
    use libc::{MAP_FIXED_NOREPLACE, MAP_NORESERVE};
    #[cfg(target_os = "linux")]
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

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

    fn ok(r: c_int) -> io::Result<()> {
        if r == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    unsafe fn placeholder(at: *mut u8, len: usize, extra: c_int) -> io::Result<*mut u8> {
        let flags = MAP_PRIVATE | MAP_ANONYMOUS | extra;
        check(unsafe { libc::mmap(at.cast(), len, PROT_NONE, flags, -1, 0) })
    }

    /// A region's memfd_secret file, listed in [`memfds`] for as long as it is
    /// open. Dropping it unlists and closes it.
    #[cfg(target_os = "linux")]
    #[derive(Debug)]
    pub(crate) struct SecretFd(c_int);

    #[cfg(target_os = "linux")]
    impl SecretFd {
        /// With the `fork` feature, created under the [`memfds`] lock, which
        /// the fork handlers take: a fork from another thread happens either
        /// before the file exists or after it is listed (and the child closes
        /// it).
        fn create(size: usize) -> io::Result<Self> {
            #[cfg(feature = "fork")]
            let mut fds = memfds();
            #[cfg(feature = "fork")]
            fds.try_reserve(1).map_err(|_| io::ErrorKind::OutOfMemory)?;
            let raw = memfd_secret(size)?.into_raw_fd();
            #[cfg(feature = "fork")]
            fds.push(raw);
            Ok(SecretFd(raw))
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for SecretFd {
        fn drop(&mut self) {
            #[cfg(feature = "fork")]
            let mut fds = memfds();
            #[cfg(feature = "fork")]
            if let Some(i) = fds.iter().position(|f| *f == self.0) {
                fds.swap_remove(i);
            }
            // Close before unlocking: a fork in between would inherit an
            // unlisted file (hence a raw fd, not an OwnedFd closed after this).
            // SAFETY: owned by this value.
            unsafe { libc::close(self.0) };
        }
    }

    pub(super) fn reserve(reserved: usize, kind: BackingKind, guard: bool) -> io::Result<Mapping> {
        #[cfg(target_os = "linux")]
        let fd = match kind {
            BackingKind::MemfdSecret => Some(SecretFd::create(reserved)?),
            _ => None,
        };
        #[cfg(not(target_os = "linux"))]
        if kind == BackingKind::MemfdSecret {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let g = if guard { page_size() } else { 0 };
        let area_len = reserved
            .checked_add(2 * g)
            .ok_or(io::ErrorKind::OutOfMemory)?;
        // The whole area starts as PROT_NONE and is committed from the start of
        // the data part as the region grows. No MAP_NORESERVE: committing later
        // then charges overcommit normally. PROT_NONE private pages cost nothing.
        // SAFETY: fresh mapping at a kernel-chosen address.
        let area = unsafe { placeholder(null_mut(), area_len, 0) }?;
        Ok(Mapping {
            // SAFETY: inside the area; mmap never returns null on success here.
            base: unsafe { NonNull::new_unchecked(area.add(g)) },
            len: 0,
            reserved,
            kind,
            area: unsafe { NonNull::new_unchecked(area) },
            area_len,
            #[cfg(target_os = "linux")]
            fd,
        })
    }

    pub(super) fn grow(m: &mut Mapping, add: usize) -> io::Result<()> {
        if add == 0 {
            return Ok(());
        }
        // SAFETY: inside the reservation.
        let data = unsafe { m.base.as_ptr().add(m.len) };
        let lock = match m.kind {
            #[cfg(target_os = "linux")]
            BackingKind::MemfdSecret => return unsafe { grow_memfd_secret(m, data, add) },
            #[cfg(not(target_os = "linux"))]
            BackingKind::MemfdSecret => unreachable!("not reserved"),
            BackingKind::Mlocked => true,
            BackingKind::Plain => false,
        };
        // SAFETY: data..data+add is our PROT_NONE placeholder.
        unsafe {
            // DONTFORK before the pages are writable: sys maps outside the
            // registry lock, so a fork can happen anywhere in here, and a child
            // must never get these pages (mlock faults them all in).
            no_dump_no_fork(data, add)?;
            make_rw(data, add, lock).inspect_err(|_| allow_fork(data, add))
        }
    }

    /// Undo [`no_dump_no_fork`] on a placeholder that stays unused, so that it
    /// is inherited like the rest of the reservation.
    unsafe fn allow_fork(data: *mut u8, len: usize) {
        cfg_select! {
            target_os = "linux" => unsafe {
                libc::madvise(data.cast(), len, libc::MADV_DODUMP);
                libc::madvise(data.cast(), len, libc::MADV_DOFORK);
            }
            target_vendor = "apple" => unsafe {
                libc::minherit(data.cast(), len, libc::VM_INHERIT_COPY);
            }
            any(target_os = "freebsd", target_os = "dragonfly") => unsafe {
                libc::madvise(data.cast(), len, libc::MADV_CORE);
                libc::minherit(data.cast(), len, libc::INHERIT_COPY);
            }
            _ => unsafe {
                libc::minherit(data.cast(), len, libc::MAP_INHERIT_COPY);
            }
        }
    }

    /// Keep the pages out of core dumps (best effort) and out of fork children
    /// (required: see `fork`).
    unsafe fn no_dump_no_fork(data: *mut u8, len: usize) -> io::Result<()> {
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

    /// `mprotect` on the placeholder either succeeds or changes nothing.
    unsafe fn make_rw(data: *mut u8, len: usize, lock: bool) -> io::Result<()> {
        ok(unsafe { libc::mprotect(data.cast(), len, PROT_READ | PROT_WRITE) })?;
        // mlock also faults every page in, so later writes cannot fail.
        if lock && unsafe { libc::mlock(data.cast(), len) } != 0 {
            let e = io::Error::last_os_error();
            unsafe { make_none(data, len) };
            return Err(e);
        }
        Ok(())
    }

    /// Back to an untouched placeholder. The pages were never handed out.
    unsafe fn make_none(data: *mut u8, len: usize) {
        unsafe {
            libc::munlock(data.cast(), len);
            // Drop the (zero) pages, then the access.
            libc::madvise(data.cast(), len, libc::MADV_DONTNEED);
            libc::mprotect(data.cast(), len, PROT_NONE);
        }
    }

    /// A memfd_secret file of `size` bytes, after checking that its pages can
    /// be prefaulted. Its size is set once, for the whole reservation:
    /// secretmem refuses to resize a file. Pages are only allocated (and
    /// charged) when a mapping of them is first touched.
    #[cfg(target_os = "linux")]
    fn memfd_secret(size: usize) -> io::Result<OwnedFd> {
        // Only a missing or forbidden /dev/zero means the pages can never be
        // prefaulted (see `prefault`); report that like a missing syscall so the
        // pool stops trying memfd_secret.
        drop(dev_zero().map_err(|e| match e.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied => {
                io::Error::from(io::ErrorKind::Unsupported)
            }
            _ => e,
        })?);
        // SAFETY: plain syscall.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) } as c_int;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fresh fd, owned by nobody else.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        let size = libc::off_t::try_from(size).map_err(|_| io::ErrorKind::OutOfMemory)?;
        ok(unsafe { libc::ftruncate(fd.as_raw_fd(), size) })?;
        Ok(fd)
    }

    /// Map the next part of the file at a kernel-chosen address, prefault it,
    /// then move it to the end of the region in one step.
    #[cfg(target_os = "linux")]
    unsafe fn grow_memfd_secret(m: &mut Mapping, data: *mut u8, add: usize) -> io::Result<()> {
        let fd = m.fd.as_ref().expect("memfd region has a file").0;
        let off = m.len as libc::off_t;
        // Opened per extension: a process-wide fd could be closed or replaced
        // behind our back (closefrom, close_range, dup2), and one transient error
        // (EMFILE) must not count as "unsupported".
        let zero = dev_zero()?;
        // Older kernels fail with EAGAIN here when RLIMIT_MEMLOCK would be exceeded.
        let prot = PROT_READ | PROT_WRITE;
        // Until DONTFORK is set, hold the lock the fork handlers take, so that
        // a fork from another thread never gets a shared view of the file.
        #[cfg(feature = "fork")]
        let fds = memfds();
        let tmp = check(unsafe { libc::mmap(null_mut(), add, prot, MAP_SHARED, fd, off) })?;
        // Pages a failed prefault did fault in stay in the file (zero) and are
        // reused by the next attempt at this offset.
        let undo_tmp = || unsafe {
            libc::munmap(tmp.cast(), add);
        };
        // DONTFORK/DONTDUMP move with the mapping on mremap.
        if let Err(e) = unsafe { no_dump_no_fork(tmp, add) } {
            undo_tmp();
            return Err(e);
        }
        #[cfg(feature = "fork")]
        drop(fds);
        if let Err(e) = unsafe { prefault(zero.as_raw_fd(), tmp, add) } {
            undo_tmp();
            return Err(e);
        }
        // mremap unmaps the target before it can still fail (e.g. ENOMEM in
        // move_vma), so a failure here may leave a hole after the usable part.
        let flags = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
        if let Err(e) = check(unsafe { libc::mremap(tmp.cast(), add, add, flags, data) }) {
            undo_tmp();
            unsafe { give_up_tail(m) };
            return Err(e);
        }
        Ok(())
    }

    /// The tail of the reservation (after the usable part) may have a hole that
    /// another thread's mapping can fill: never grow into it or unmap it again.
    /// Its address range (and the trailing guard) is leaked.
    #[cfg(target_os = "linux")]
    unsafe fn give_up_tail(m: &mut Mapping) {
        let keep = m.end() - m.area.addr().get();
        m.reserved = m.len;
        m.area_len = keep;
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

    #[cfg(feature = "fork")]
    pub(super) fn tombstone(m: &mut Mapping) -> bool {
        // The fork child handler already closed it (see `MEMFDS`): don't close
        // it again, the number may belong to a new file by now.
        #[cfg(target_os = "linux")]
        core::mem::forget(m.fd.take());
        if m.len == 0 {
            // Nothing was committed; the placeholders were inherited as they are.
            return true;
        }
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

/// Windows: `VirtualAlloc` reserve, then commit, plus `VirtualLock` for
/// `Mlocked`. No fork.
#[cfg(all(windows, not(miri)))]
mod imp {
    use super::*;
    use core::ptr::null_mut;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualLock,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    pub(super) fn page_size() -> usize {
        // SAFETY: GetSystemInfo fills the struct and cannot fail.
        let mut info: SYSTEM_INFO = unsafe { core::mem::zeroed() };
        unsafe { GetSystemInfo(&mut info) };
        info.dwPageSize as usize
    }

    pub(super) fn reserve(reserved: usize, kind: BackingKind, guard: bool) -> io::Result<Mapping> {
        if kind == BackingKind::MemfdSecret {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let g = if guard { page_size() } else { 0 };
        let area_len = reserved
            .checked_add(2 * g)
            .ok_or(io::ErrorKind::OutOfMemory)?;
        // SAFETY: fresh reservation at a system-chosen address.
        let area = unsafe { VirtualAlloc(null_mut(), area_len, MEM_RESERVE, PAGE_NOACCESS) };
        if area.is_null() {
            return Err(io::Error::last_os_error());
        }
        let area = area.cast::<u8>();
        Ok(Mapping {
            // SAFETY: inside the reservation; VirtualAlloc returned non-null.
            base: unsafe { NonNull::new_unchecked(area.add(g)) },
            len: 0,
            reserved,
            kind,
            area: unsafe { NonNull::new_unchecked(area) },
            area_len,
        })
    }

    pub(super) fn grow(m: &mut Mapping, add: usize) -> io::Result<()> {
        if add == 0 {
            return Ok(());
        }
        // SAFETY: inside the reservation.
        let data = unsafe { m.base.as_ptr().add(m.len) }.cast();
        unsafe {
            if VirtualAlloc(data, add, MEM_COMMIT, PAGE_READWRITE).is_null() {
                return Err(io::Error::last_os_error());
            }
            // Limited by the process's minimum working set size.
            if m.kind == BackingKind::Mlocked && VirtualLock(data, add) == 0 {
                let e = io::Error::last_os_error();
                VirtualFree(data, add, MEM_DECOMMIT);
                return Err(e);
            }
        }
        Ok(())
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        // Releasing also decommits and unlocks.
        unsafe { VirtualFree(m.area.as_ptr().cast(), 0, MEM_RELEASE) };
    }

    #[cfg(feature = "fork")]
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) fn tombstone(_: &mut Mapping) -> bool {
        true
    }
}

/// Miri and other targets: heap memory reported as `Plain`, allocated for the
/// whole reservation up front.
#[cfg(any(
    miri,
    not(any(
        target_os = "linux",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd",
        windows
    ))
))]
mod imp {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) fn reserve(reserved: usize, kind: BackingKind, _guard: bool) -> io::Result<Mapping> {
        if kind != BackingKind::Plain {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let layout = Layout::from_size_align(reserved.max(1), page_size())
            .map_err(|_| io::ErrorKind::InvalidInput)?;
        // SAFETY: non-zero size.
        let p = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(io::ErrorKind::OutOfMemory)?;
        Ok(Mapping {
            base: p,
            len: 0,
            reserved,
            kind,
            area: p,
            area_len: reserved.max(1),
        })
    }

    pub(super) fn grow(_: &mut Mapping, _: usize) -> io::Result<()> {
        Ok(())
    }

    pub(super) unsafe fn unmap(m: &Mapping) {
        unsafe {
            dealloc(
                m.area.as_ptr(),
                Layout::from_size_align_unchecked(m.area_len, page_size()),
            )
        }
    }

    #[cfg(feature = "fork")]
    #[cfg_attr(any(miri, not(unix)), allow(dead_code))]
    pub(super) fn tombstone(_: &mut Mapping) -> bool {
        true
    }
}

/// Address space reserved per region by default: plenty to grow into on 64-bit
/// (where it costs nothing until committed), modest elsewhere and in the heap mock.
pub(crate) const fn default_region_bytes() -> usize {
    if cfg!(any(
        miri,
        not(any(
            target_os = "linux",
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "netbsd",
            target_os = "openbsd",
            windows
        ))
    )) {
        1 << 20
    } else if usize::BITS >= 64 {
        1 << 30
    } else {
        16 << 20
    }
}
