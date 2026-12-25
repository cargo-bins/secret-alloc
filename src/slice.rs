//! [`SliceAlloc`]: a heap over a caller-provided buffer.

use crate::heap::SizeClass;
use crate::sys::Source;
use core::alloc::{AllocError, Allocator, Layout};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

/// The source of a [`SliceAlloc`]: never gives out any memory.
#[derive(Debug)]
pub(crate) struct NoSource;

// SAFETY: never hands out memory.
unsafe impl Allocator for NoSource {
    fn allocate(&self, _: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }
    unsafe fn deallocate(&self, _: NonNull<u8>, _: Layout) {}
}

// SAFETY: defaults only, and nothing is ever allocated.
unsafe impl Source for NoSource {}

/// An [`Allocator`] over memory you provide: a stack buffer, a `static`, or
/// memory you mapped yourself. Blocks are laid out like in [`SizeClass`],
/// every block is zeroed when it is freed, and the whole buffer is zeroed when
/// the `SliceAlloc` is dropped. It never grows.
///
/// How well the bytes are protected (swap, core dumps, other processes) is up
/// to where the buffer lives.
pub struct SliceAlloc<'a> {
    heap: SizeClass<NoSource>,
    _buf: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

impl<'a> SliceAlloc<'a> {
    /// Manage `buf` in pages of the OS page size. Zeroes the buffer first.
    /// Fails if it does not hold one whole page.
    pub fn new(buf: &'a mut [MaybeUninit<u8>]) -> Result<Self, AllocError> {
        Self::with_page_size(buf, crate::backing::page_size())
    }

    /// Manage `buf` in pages of `page` bytes (a power of two, 64 bytes to 1 GiB), e.g.
    /// smaller ones for a small buffer. Zeroes the buffer first. Fails if it
    /// does not hold one whole page.
    pub fn with_page_size(buf: &'a mut [MaybeUninit<u8>], page: usize) -> Result<Self, AllocError> {
        // The bookkeeping relies on free memory being zero.
        buf.fill(MaybeUninit::new(0));
        // SAFETY: just initialised.
        let bytes = unsafe { &mut *(buf as *mut [MaybeUninit<u8>] as *mut [u8]) };
        // SAFETY: `buf` is borrowed exclusively for 'a, which outlives the heap.
        let heap = unsafe { SizeClass::fixed(NonNull::from(bytes), page)? };
        Ok(SliceAlloc {
            heap,
            _buf: PhantomData,
        })
    }
}

// SAFETY: forwards to the heap, whose memory is the buffer borrowed for 'a.
unsafe impl Allocator for SliceAlloc<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.heap.allocate(layout)
    }
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.heap.allocate_zeroed(layout)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { self.heap.deallocate(ptr, layout) }
    }
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.heap.grow(ptr, old, new) }
    }
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.heap.grow_zeroed(ptr, old, new) }
    }
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.heap.shrink(ptr, old, new) }
    }
}
