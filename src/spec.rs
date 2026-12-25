//! The simple spec that [`SizeClass`](crate::SizeClass) (and so every pool and
//! [`SliceAlloc`](crate::SliceAlloc)) refines.
//!
//! Abstract state: the live blocks, each with its start, alignment and
//! contents. The address an allocation gets is the implementation's choice;
//! the spec only says which choices are allowed:
//!
//! | operation | on success | on failure |
//! |---|---|---|
//! | `allocate(l)` | new block at an `l.align()`-aligned address, disjoint from every live block, all zero | nothing changes |
//! | `deallocate(p, l)` | block `p` (of `l.size()` bytes) is gone | — |
//! | `grow(p, old, new)` | block `p` replaced by one aligned for `new`, disjoint from the others, with `p`'s bytes then zeros | nothing changes |
//! | `shrink(p, old, new)` | block `p` replaced by one aligned for `new`, disjoint from the others, with `p`'s first `new.size()` bytes | nothing changes |
//!
//! Any operation may fail. The secret part is the abstraction relation
//! ([`Spec::refined_by`]): the implementation's live blocks start exactly where
//! the spec's do, hold the spec's contents, and **every other byte the heap
//! manages is zero**. So no freed, shrunk-off or moved-from byte keeps a
//! secret, whatever the clients wrote.
//!
//! The refinement is checked step by step (`src/refine.rs`): after each
//! operation on the real heap, the spec takes the same operation with the
//! address the heap chose, and the relation must still hold. That runs for
//! every sequence of operations on a small heap that reaches a new state (up
//! to four or five operations), and for long random sequences on real heaps.

use core::alloc::Layout;

/// Why a step or the relation failed.
pub(crate) type Violation = &'static str;

/// A live block and its contents.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub(crate) addr: usize,
    pub(crate) bytes: Vec<u8>,
}

impl Block {
    fn end(&self) -> usize {
        self.addr + self.bytes.len()
    }
}

#[derive(Default, Debug)]
pub(crate) struct Spec {
    live: Vec<Block>,
}

/// What the implementation exposes for the relation: its live blocks (start,
/// usable length) and the memory it manages (start, length).
#[derive(Default, Debug)]
pub(crate) struct View {
    pub(crate) live: Vec<(usize, usize)>,
    pub(crate) managed: Vec<(usize, usize)>,
}

impl Spec {
    pub(crate) fn blocks(&self) -> &[Block] {
        &self.live
    }

    fn find(&self, addr: usize) -> Option<usize> {
        self.live.iter().position(|b| b.addr == addr)
    }

    /// A new block at `addr` with `len` bytes is allowed next to every live
    /// block except the one at index `except`.
    fn fits(
        &self,
        addr: usize,
        len: usize,
        align: usize,
        except: Option<usize>,
    ) -> Result<(), Violation> {
        if !addr.is_multiple_of(align) {
            return Err("block not aligned");
        }
        let end = addr.checked_add(len).ok_or("block wraps around")?;
        let overlaps = self
            .live
            .iter()
            .enumerate()
            .any(|(i, b)| Some(i) != except && addr < b.end() && b.addr < end);
        if overlaps {
            return Err("block overlaps a live block");
        }
        Ok(())
    }

    pub(crate) fn allocate(&mut self, l: Layout, got: Option<usize>) -> Result<(), Violation> {
        if let Some(addr) = got {
            self.fits(addr, l.size(), l.align(), None)?;
            self.live.push(Block {
                addr,
                bytes: vec![0; l.size()],
            });
        }
        Ok(())
    }

    /// The client's side: `addr` must be a live block of `l.size()` bytes.
    pub(crate) fn deallocate(&mut self, addr: usize, l: Layout) -> Result<(), Violation> {
        let i = self.find(addr).ok_or("free of a block that is not live")?;
        if self.live[i].bytes.len() != l.size() {
            return Err("free with the wrong size");
        }
        self.live.swap_remove(i);
        Ok(())
    }

    fn resize(
        &mut self,
        addr: usize,
        old: Layout,
        new: Layout,
        got: Option<usize>,
    ) -> Result<(), Violation> {
        let i = self
            .find(addr)
            .ok_or("resize of a block that is not live")?;
        if self.live[i].bytes.len() != old.size() {
            return Err("resize with the wrong old size");
        }
        if let Some(to) = got {
            self.fits(to, new.size(), new.align(), Some(i))?;
            let b = &mut self.live[i];
            b.addr = to;
            // Kept: the first new.size() bytes. Added: zeros.
            b.bytes.resize(new.size(), 0);
        }
        Ok(())
    }

    pub(crate) fn grow(
        &mut self,
        addr: usize,
        old: Layout,
        new: Layout,
        got: Option<usize>,
    ) -> Result<(), Violation> {
        if new.size() < old.size() {
            return Err("grow to a smaller size");
        }
        self.resize(addr, old, new, got)
    }

    pub(crate) fn shrink(
        &mut self,
        addr: usize,
        old: Layout,
        new: Layout,
        got: Option<usize>,
    ) -> Result<(), Violation> {
        if new.size() > old.size() {
            return Err("shrink to a larger size");
        }
        self.resize(addr, old, new, got)
    }

    /// The client writes `byte` at offset `off` of block `addr`.
    pub(crate) fn write(&mut self, addr: usize, off: usize, byte: u8) {
        let i = self.find(addr).expect("write to a live block");
        self.live[i].bytes[off] = byte;
    }

    /// The heap's live blocks start exactly at the spec's, hold at least their
    /// length, and lie in memory the heap manages.
    fn same_blocks(&self, view: &View) -> Result<(), Violation> {
        if view.live.len() != self.live.len() {
            return Err("live block count differs");
        }
        for b in &self.live {
            let &(_, cap) = view
                .live
                .iter()
                .find(|(a, _)| *a == b.addr)
                .ok_or("spec block not live in the heap")?;
            if cap < b.bytes.len() {
                return Err("heap block shorter than the spec's");
            }
            if !view
                .managed
                .iter()
                .any(|&(a, l)| a <= b.addr && b.end() <= a + l)
            {
                return Err("block outside the managed memory");
            }
        }
        Ok(())
    }

    /// The whole abstraction relation: the same blocks, with the spec's
    /// contents, and every other managed byte zero (`read(addr, len)` returns
    /// the heap's memory).
    pub(crate) fn refined_by(
        &self,
        view: &View,
        read: impl Fn(usize, usize) -> Vec<u8>,
    ) -> Result<(), Violation> {
        self.same_blocks(view)?;
        let mut live: Vec<&Block> = self.live.iter().collect();
        live.sort_unstable_by_key(|b| b.addr);
        for b in &live {
            if read(b.addr, b.bytes.len()) != b.bytes {
                return Err("block contents differ");
            }
        }
        // Every managed byte outside the live blocks is zero.
        let end_marker = |end| Block {
            addr: end,
            bytes: Vec::new(),
        };
        for &(start, len) in &view.managed {
            let (end, mut at) = (start + len, start);
            let stop = end_marker(end);
            let inside = live
                .iter()
                .copied()
                .filter(|b| b.end() > start && b.addr < end);
            for b in inside.chain([&stop]) {
                if b.addr > at && read(at, b.addr - at).iter().any(|x| *x != 0) {
                    return Err("managed byte outside live blocks is not zero");
                }
                at = at.max(b.end());
            }
        }
        Ok(())
    }
}
