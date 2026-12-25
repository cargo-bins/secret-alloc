//! Reading secrets straight into a `Vec` in secret memory, without
//! aborting when the allocator runs out.

use core::alloc::Allocator;
use std::io::{self, ErrorKind, Read};

fn out_of_memory() -> io::Error {
    io::Error::new(ErrorKind::OutOfMemory, "secret allocation failed")
}

/// Like [`Read::read_to_end`], but fails with [`ErrorKind::OutOfMemory`]
/// instead of aborting when `buf` cannot grow. Returns the number of bytes
/// appended. On error, the bytes read so far stay in `buf`.
///
/// This function keeps the bytes only in `buf`, but the reader may keep its
/// own copy: pass an unbuffered one (a `File`, a socket), not `Stdin` or a
/// `BufReader`, whose buffers are on the ordinary heap and never wiped.
///
/// Reserve at least one byte more than the expected length first, to avoid
/// growing (moving, and wiping the old block) just to see the end of the
/// input. When the length is known, use [`try_read_exact`].
pub fn try_read_to_end<R: Read + ?Sized, A: Allocator>(
    r: &mut R,
    buf: &mut Vec<u8, A>,
) -> io::Result<usize> {
    let start = buf.len();
    // `buf[..len]` is data; the rest of `buf` is zeroed room for the reader,
    // zeroed once and not again for every read.
    let mut len = start;
    let res = loop {
        if len == buf.len() {
            if len == buf.capacity() && buf.try_reserve(32).is_err() {
                break Err(out_of_memory());
            }
            buf.resize(buf.capacity(), 0);
        }
        match r.read(&mut buf[len..]) {
            Ok(0) => break Ok(len - start),
            Ok(n) => len += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => break Err(e),
        }
    };
    buf.truncate(len);
    res
}

/// Read exactly `len` bytes into a new `Vec` in `alloc` (from an unbuffered
/// reader, as for [`try_read_to_end`]). Fails with
/// [`ErrorKind::OutOfMemory`] instead of aborting, and with
/// [`ErrorKind::UnexpectedEof`] if the reader ends early (the partial bytes
/// are freed, and so wiped if `alloc` wipes).
pub fn try_read_exact<R: Read + ?Sized, A: Allocator>(
    r: &mut R,
    len: usize,
    alloc: A,
) -> io::Result<Vec<u8, A>> {
    let mut v = crate::try_vec_with_capacity(len, alloc).map_err(|_| out_of_memory())?;
    v.resize(len, 0);
    r.read_exact(&mut v)?;
    Ok(v)
}
