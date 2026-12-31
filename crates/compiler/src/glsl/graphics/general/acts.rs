//! What a compute shader does to memory that other threads see, too.
//!
//! Expressions are computed when somebody needs them, and in any order. The
//! acts here have the order of the source code: a load finds what an earlier
//! store has left there. A list of them stands beside the nodes, and those
//! that load something have nodes for their results.
use super::*;
use g31_bifrost::{atomic::Operation, isa::Place as Memory};
use std::ops::Range;

/// Acts of a shader, with those in all copies of a loop.
pub(in crate::glsl::graphics) const MAX_ACTS: usize = 2048;
/// Each act has four slots for its results.
pub(in crate::glsl::graphics) const GENERAL_ACT_BASE: u16 = GENERAL_LOOP_PLACEHOLDER + 1;
pub(super) const TOO_MANY_ACTS: &str = "too many accesses to memory";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::glsl::graphics) enum Deed {
    /// So many words from the address on.
    Load(u8),
    Store(u8),
    /// Combine a word with the first operand. `CompSwap` compares it with the
    /// second one. The result is the old word.
    Change(Operation),
    /// What follows waits for all accesses before.
    Fence,
    /// All threads of the workgroup have to get here before one goes on.
    Barrier,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::glsl::graphics) struct Act {
    pub deed: Deed,
    pub memory: Memory,
    /// The number of its buffer, if it is in one.
    pub buffer: usize,
    /// Nodes with the address and the operands. Only `sources` says which of
    /// them count.
    pub address: usize,
    pub data: [usize; 4],
    /// Zero in threads that do not do it.
    pub guard: Option<usize>,
    pub line: usize,
}

impl Act {
    fn operands(&self) -> usize {
        match self.deed {
            Deed::Load(_) | Deed::Fence | Deed::Barrier => 0,
            Deed::Store(words) => usize::from(words),
            Deed::Change(Operation::CompSwap) => 2,
            Deed::Change(_) => 1,
        }
    }
    /// The nodes that have to be known before.
    pub fn sources(&self) -> impl Iterator<Item = usize> {
        let place = !matches!(self.deed, Deed::Fence | Deed::Barrier);
        let data = self.data.into_iter().take(self.operands());
        place
            .then_some(self.address)
            .into_iter()
            .chain(data)
            .chain(self.guard)
    }
    pub fn map_sources(&mut self, mut f: impl FnMut(usize) -> usize) {
        if !matches!(self.deed, Deed::Fence | Deed::Barrier) {
            self.address = f(self.address);
        }
        let count = self.operands();
        for node in self.data[..count].iter_mut().chain(&mut self.guard) {
            *node = f(*node);
        }
    }
    /// Whether it matters even if nobody needs its results.
    pub fn has_effect(&self) -> bool {
        !matches!(self.deed, Deed::Load(_))
    }
}

impl Shader<'_> {
    /// The act that a node is a result of.
    pub(in crate::glsl::graphics) fn act_of(&self, node: Expr) -> Option<usize> {
        match node {
            Expr::Input(_, slot @ GENERAL_ACT_BASE..) => {
                Some(usize::from(slot - GENERAL_ACT_BASE) / 4)
                    .filter(|&k| k < self.compute.acts.len())
            }
            _ => None,
        }
    }

    /// The outermost loop that does the act `k`, among those in the body of the
    /// loop `inside` or in the whole shader. A loop comes in the list behind
    /// those that are a part of it.
    pub(in crate::glsl::graphics) fn loop_around(
        &self,
        k: usize,
        inside: Option<usize>,
    ) -> Option<usize> {
        let loops = &self.general_loops[..inside.unwrap_or(self.general_loops.len())];
        loops.iter().rposition(|l| l.acts.contains(&k))
    }

    /// Whether the loop `inner` changes memory as a part of the loop `outer`.
    pub(in crate::glsl::graphics) fn acts_within(&self, inner: usize, outer: usize) -> bool {
        let [a, b] = [inner, outer].map(|lid| self.general_loops[lid].acts.clone());
        inner < outer && b.contains(&a.start) && self.has_effects(a)
    }

    /// The nodes with the results of each act.
    pub(in crate::glsl::graphics) fn act_results(&self) -> Vec<[Option<usize>; 4]> {
        let mut results = vec![[None; 4]; self.compute.acts.len()];
        for (i, &node) in self.nodes.iter().enumerate() {
            if let Some(k) = self.act_of(node)
                && let Expr::Input(_, slot) = node
            {
                results[k][usize::from(slot - GENERAL_ACT_BASE) % 4] = Some(i);
            }
        }
        results
    }

    /// Whether a thread can change the buffer with the number `k`.
    pub(in crate::glsl::graphics) fn changes_buffer(&self, k: usize) -> bool {
        self.compute.acts.iter().any(|act| {
            let changes = matches!(act.deed, Deed::Store(_) | Deed::Change(_));
            changes && act.memory == Memory::Global && act.buffer == k
        })
    }

    /// Whether something in `acts` changes memory or waits.
    pub(in crate::glsl::graphics) fn has_effects(&self, acts: Range<usize>) -> bool {
        self.compute.acts[acts].iter().any(Act::has_effect)
    }
}

impl Reader<'_> {
    /// Add an act for the threads that get here. Returns the nodes of its
    /// results, of which `results` says how many there are.
    pub(super) fn act(
        &mut self,
        deed: Deed,
        (memory, buffer): (Memory, usize),
        address: usize,
        data: &[usize],
        results: (usize, Type),
        line: usize,
    ) -> Result<[usize; 4]> {
        let mut act = Act {
            deed,
            memory,
            buffer,
            address,
            data: [address; 4],
            guard: None,
            line,
        };
        act.data[..data.len()].copy_from_slice(data);
        let (count, ty) = results;
        // A load that nobody needs does no harm, and neither does a fence.
        if act.has_effect() && deed != Deed::Fence {
            act.guard = self.full_discard_active(None, line)?;
            match act.guard.and_then(|guard| self.const_bool(guard)) {
                Some(true) => act.guard = None,
                Some(false) => return Ok([self.word(0, line)?; 4]),
                None => {}
            }
        }
        let k = self.compute.acts.len();
        if k >= MAX_ACTS {
            return Err(error(line, TOO_MANY_ACTS));
        }
        self.compute.acts.push(act);
        let mut nodes = [0; 4];
        for (lane, node) in nodes.iter_mut().enumerate().take(count) {
            let slot = GENERAL_ACT_BASE + (4 * k + lane) as u16;
            *node = self.p.push(Expr::Input(ty, slot), line)?;
        }
        Ok(nodes)
    }
}
