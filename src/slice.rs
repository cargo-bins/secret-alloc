//! [`SliceAlloc`]: a heap over a caller-provided buffer.

use crate::heap::Heap;
use crate::strategy::{SizeClass, Strategy};
use core::alloc::{AllocError, Allocator, Layout};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

/// An [`Allocator`] over memory you provide: a stack buffer, a `static`, or
/// memory you mapped yourself. Blocks are laid out by strategy `S`, every
/// block is zeroed when it is freed, and the whole buffer is zeroed when the
/// `SliceAlloc` is dropped. It never grows.
///
/// How well the bytes are protected (swap, core dumps, other processes) is up
/// to where the buffer lives.
pub struct SliceAlloc<'a, S: Strategy = SizeClass> {
    heap: Heap<S>,
    _buf: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

impl<'a, S: Strategy> SliceAlloc<'a, S> {
    /// Manage `buf` with `strategy`. Zeroes the buffer first. Fails if the
    /// strategy cannot use it (e.g. too small for one of its pages, or no room
    /// for metadata).
    pub fn new(buf: &'a mut [MaybeUninit<u8>], strategy: S) -> Result<Self, AllocError> {
        // Strategies are given zeroed memory.
        buf.fill(MaybeUninit::new(0));
        // SAFETY: just initialised.
        let bytes = unsafe { &mut *(buf as *mut [MaybeUninit<u8>] as *mut [u8]) };
        // SAFETY: `buf` is borrowed exclusively for 'a, which outlives the heap.
        let heap = unsafe { Heap::fixed(NonNull::from(bytes), strategy)? };
        Ok(SliceAlloc {
            heap,
            _buf: PhantomData,
        })
    }
}

// SAFETY: forwards to the heap, whose memory is the buffer borrowed for 'a.
unsafe impl<S: Strategy> Allocator for SliceAlloc<'_, S> {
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
