//! What a [`SizeClass`](super::SizeClass) needs to survive `fork` (the `fork`
//! feature).

use super::{AllocError, Inner, Source};

pub(super) struct State {
    /// Chunks from before a fork (address, length): gone or not ours any more;
    /// frees there are no-ops.
    dead: Vec<(usize, usize)>,
    /// The source's memory is gone in a fork child
    /// (`Source::inherited_by_fork_children`).
    forget_on_fork: bool,
    /// `fork::generation()` this heap's chunks belong to.
    generation: u64,
}

impl State {
    pub(super) fn new<A: Source>(source: &A) -> Self {
        State {
            dead: Vec::new(),
            forget_on_fork: !source.inherited_by_fork_children(),
            generation: crate::fork::generation(),
        }
    }

    /// Before a heap with `chunks` chunks (counting the new one) takes a new
    /// one.
    pub(super) fn before_new_chunk(&mut self, chunks: usize) -> Result<(), AllocError> {
        if !crate::fork::registered() {
            // Without the fork handlers a child would reuse chunks it lost.
            return Err(AllocError);
        }
        // reset_after_fork moves every chunk into `dead` and must not allocate.
        self.dead.try_reserve(chunks).map_err(|_| AllocError)
    }

    /// After a fork whose fencing failed, a new chunk could land on inherited
    /// addresses; stale frees would then hit live blocks.
    pub(super) fn overlaps_dead(&self, start: usize, len: usize) -> bool {
        self.dead
            .iter()
            .any(|&(a, l)| start < a + l && a < start + len)
    }

    pub(super) fn is_dead(&self, addr: usize) -> bool {
        self.dead.iter().any(|&(a, l)| addr.wrapping_sub(a) < l)
    }

    /// Fork part of `Inner::invariant`, for a heap with `chunks` chunks.
    pub(super) fn invariant(&self, chunks: usize) -> Result<(), &'static str> {
        if self.forget_on_fork && self.dead.capacity() < self.dead.len() + chunks {
            return Err("the fork reset could allocate");
        }
        Ok(())
    }

    pub(super) fn dead_bytes(&self) -> usize {
        self.dead.iter().map(|d| d.1).sum()
    }
}

impl Inner {
    pub(super) fn check_fork(&mut self) {
        if self.fork.generation != crate::fork::generation() {
            self.reset_after_fork();
        }
    }

    /// Fork child: forget every chunk (the sys allocators have fenced theirs
    /// off) and all bookkeeping. Runs inside the fork child handler for the
    /// process-wide pools, so it neither allocates nor frees.
    pub(crate) fn reset_after_fork(&mut self) {
        self.fork.generation = crate::fork::generation();
        if !self.fork.forget_on_fork {
            // Ordinary memory (or a caller's buffer) is inherited: keep using
            // it, and keep wiping it.
            return;
        }
        // Capacity was reserved in before_new_chunk.
        let chunks = self.chunks.drain(..);
        self.fork
            .dead
            .extend(chunks.map(|c| (c.mem.cast::<u8>().addr().get(), c.mem.len())));
        self.pages.forget_all();
        self.weakest = None;
    }
}
