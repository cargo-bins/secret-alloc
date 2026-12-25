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
/// The bytes only ever live in `buf` (no intermediate buffer). Reserve the
/// expected length first to avoid moving them while growing (a move wipes
/// the old block).
pub fn try_read_to_end<R: Read + ?Sized, A: Allocator>(
    r: &mut R,
    buf: &mut Vec<u8, A>,
) -> io::Result<usize> {
    let start = buf.len();
    loop {
        if buf.len() == buf.capacity() {
            buf.try_reserve(buf.len().max(32))
                .map_err(|_| out_of_memory())?;
        }
        let len = buf.len();
        // Within capacity: no reallocation. Zeroed so the reader gets
        // initialised memory.
        buf.resize(buf.capacity(), 0);
        let res = r.read(&mut buf[len..]);
        let n = *res.as_ref().unwrap_or(&0);
        buf.truncate(len + n);
        match res {
            Ok(0) => return Ok(buf.len() - start),
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// Read exactly `len` bytes into a new `Vec` in `alloc`. Fails with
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
