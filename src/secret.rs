//! [`Secret`]: a wrapper that keeps a value out of `Debug` output.

use core::alloc::Allocator;
use core::fmt;

/// A value that should not be printed: `Debug` shows `Secret([REDACTED])`,
/// and there is no `Display` or `Deref`, so reading it takes an explicit
/// [`expose`](Secret::expose).
///
/// It does not change where the value lives: put the value itself in secret
/// memory (a [`SecretVec`](crate::SecretVec), [`SecretBox`](crate::SecretBox)
/// or a collection in a [`SecretHeap`](crate::SecretHeap)), and it is wiped
/// when freed. A `Secret` of an ordinary type (an array on the stack, a
/// `String`) is only kept out of logs.
#[derive(Clone, Default)]
pub struct Secret<T>(T);

impl<T> Secret<T> {
    pub const fn new(value: T) -> Self {
        Secret(value)
    }

    pub fn expose(&self) -> &T {
        &self.0
    }

    pub fn expose_mut(&mut self) -> &mut T {
        &mut self.0
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> From<T> for Secret<T> {
    fn from(value: T) -> Self {
        Secret(value)
    }
}

impl<T> fmt::Debug for Secret<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret([REDACTED])")
    }
}

impl<A: Allocator> Secret<Vec<u8, A>> {
    /// The bytes as UTF-8 text (there is no `String` with an allocator).
    pub fn expose_str(&self) -> Result<&str, core::str::Utf8Error> {
        core::str::from_utf8(&self.0)
    }
}
