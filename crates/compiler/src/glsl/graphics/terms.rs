//! Under which conditions the nodes of a shader matter.
//!
//! The graph has both arms of every selection. What only one arm reads matters
//! where the condition has that value.
use super::*;
use general::GENERAL_LOOKUP_BASE;

/// Conditions with the value that they must have, two bits for each: the first
/// for conditions that must hold, the second for those that must not.
pub(super) type Terms = u128;
const MAX_CONDITIONS: usize = Terms::BITS as usize / 2;

/// What has to hold for the nodes of a shader to matter.
pub(super) struct Needs {
    pub conditions: Vec<usize>,
    /// The number of a node in `conditions`.
    number: Vec<Option<usize>>,
    /// Everybody who reads a node knows that these hold.
    pub terms: Vec<Terms>,
}

impl Needs {
    /// None for a shader without selections. `roots` are what it exports. What
    /// a loop reads matters where its results do, or with `loops_run` always.
    pub(super) fn new(
        shader: &Shader<'_>,
        live: &[bool],
        roots: &[usize],
        loops_run: bool,
    ) -> Option<Self> {
        let nodes = &shader.nodes;
        // Selections come after what they select from, so that this starts
        // with the outermost ones.
        let mut conditions = Vec::new();
        let mut number = vec![None; nodes.len()];
        for i in (0..nodes.len()).rev().filter(|&i| live[i]) {
            if let Expr::FSelect { cond, .. } = nodes[i]
                && number[cond].is_none()
                && conditions.len() < MAX_CONDITIONS
            {
                number[cond] = Some(conditions.len());
                conditions.push(cond);
            }
        }
        if conditions.is_empty() {
            return None;
        }
        let mut needs = Self {
            conditions,
            number,
            terms: vec![Terms::MAX; nodes.len()],
        };
        for &root in roots {
            needs.terms[root] = 0;
        }
        needs.follow(shader, live, loops_run);
        Some(needs)
    }

    /// Follow the uses of all nodes from the end of the shader to its start.
    fn follow(&mut self, shader: &Shader<'_>, live: &[bool], loops_run: bool) {
        let mut lookups = vec![Terms::MAX; shader.lookups.len()];
        let start = if loops_run { 0 } else { Terms::MAX };
        let mut loops = vec![start; shader.general_loops.len()];
        // Uses only take terms away. A second round finds nothing new unless
        // there are lookups or loops, whose results share their terms.
        loop {
            let mut changed = false;
            for i in (0..shader.nodes.len()).rev().filter(|&i| live[i]) {
                let node = shader.nodes[i];
                let mut terms = self.terms[i];
                if let Expr::Input(_, slot) = node
                    && shader.lookup_of(node).is_some()
                {
                    let all = &mut lookups[usize::from(slot - GENERAL_LOOKUP_BASE) / 4];
                    *all &= terms;
                    terms = *all;
                }
                if let Some(id) = shader.loop_of(node) {
                    loops[id] &= terms;
                    terms = loops[id];
                }
                changed |= self.terms[i] != terms;
                self.terms[i] = terms;
                let mut read = |node: usize, terms: Terms| {
                    changed |= self.terms[node] & !terms != 0;
                    self.terms[node] &= terms;
                };
                match node {
                    Expr::FSelect { cond, yes, no } => {
                        read(cond, terms);
                        let own = |side| {
                            let bit = |k| (1 as Terms) << (2 * k + side);
                            self.number[cond].map_or(0, bit)
                        };
                        read(yes, terms | own(0));
                        read(no, terms | own(1));
                    }
                    _ => node.sources().for_each(|s| read(s, terms)),
                }
                if let Some(lookup) = shader.lookup_of(node) {
                    lookup.for_each_source(|s| read(s, terms));
                }
                if let Some(id) = shader.loop_of(node) {
                    let of = &shader.general_loops[id];
                    of.reads(|j| live[of.phis[j]]).for_each(|s| read(s, terms));
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// What has to hold for each arm of a selection, if its condition has a
    /// number.
    pub(super) fn arms(&self, cond: usize) -> Option<[Terms; 2]> {
        self.number[cond].map(|k| [1 << (2 * k), 2 << (2 * k)])
    }

    /// The arm that a selection takes wherever it matters, if that is known.
    pub(super) fn only_arm(&self, shader: &Shader<'_>, selection: usize) -> Option<usize> {
        let Expr::FSelect { cond, yes, no } = shader.nodes[selection] else {
            return None;
        };
        match self.terms[selection] >> (2 * self.number[cond]?) & 3 {
            0 => None,
            2 => Some(no),
            // With both, nobody needs it at all.
            _ => Some(yes),
        }
    }
}
