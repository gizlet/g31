//! Last-resort register allocation for straight-line fragment SSA. A slot
//! holds an immutable 32-bit value until its last use, even across refills.
use super::{GenEmitter, Op, Result, Stage, TEMP_SENTINEL, error};
use crate::Expr;

pub(super) struct Spills {
    readers: Vec<Vec<usize>>,
    offsets: Vec<Option<u16>>,
    free: Vec<u16>,
    bytes: u32,
}

impl Spills {
    fn new(nodes: &[Expr], order: impl Iterator<Item = usize>) -> Self {
        let mut readers = vec![Vec::new(); nodes.len()];
        for (i, id) in order.enumerate() {
            for s in nodes[id].sources() {
                readers[s].push(i);
            }
        }
        Self {
            readers,
            offsets: vec![None; nodes.len()],
            free: Vec::new(),
            bytes: 0,
        }
    }

    // Remaining use counts include each repeated operand. Non-ALU users
    // (including exports) have no SSA index and may be kept in TL longer.
    fn next_use(&self, node: usize, remaining: u32) -> usize {
        let readers = &self.readers[node];
        readers
            .get(readers.len().saturating_sub(remaining as usize))
            .copied()
            .unwrap_or(usize::MAX)
    }

    pub(super) fn offset(&self, node: usize) -> Option<u16> {
        self.offsets[node]
    }

    fn assign(&mut self, node: usize, line: usize) -> Result<u16> {
        let offset = if let Some(slot) = self.free.pop() {
            slot
        } else {
            let slot = u16::try_from(self.bytes)
                .map_err(|_| error(line, "fragment spill offset exceeds TL limit"))?;
            self.bytes += 4;
            slot
        };
        self.offsets[node] = Some(offset);
        Ok(offset)
    }

    pub(super) fn release(&mut self, node: usize) {
        if let Some(offset) = self.offsets[node].take() {
            self.free.push(offset);
        }
    }
}

impl GenEmitter<'_> {
    pub(super) fn spill_reg(&mut self, pinned: u64, line: usize) -> Result<u8> {
        if !self.wide_regs {
            return Err(error(
                line,
                "register pressure exceeds 28-register general limit",
            ));
        }
        // Branch and loop emitters snapshot register ownership. They would
        // need path-specific spill maps and dominance checks at each merge.
        if self.shader.stage != Stage::Fragment
            || self.demand.is_some()
            || self.next_label != 0
            || !self.shader.general_loops.is_empty()
            || self.in_loop
        {
            return Err(error(
                line,
                "register pressure exceeds 60-register general limit",
            ));
        }
        let avoid = pinned | self.reserved_mask;
        let pool = self.pool();
        let spills = self
            .spills
            .get_or_insert_with(|| Spills::new(&self.shader.nodes, 0..self.shader.nodes.len()));
        let (reg, node) = pool
            .iter()
            .filter_map(|&r| {
                let node = self.owner[usize::from(r)]?;
                (avoid & (1u64 << r) == 0 && node != TEMP_SENTINEL && self.rem_uses[node] != 0)
                    .then_some((r, node))
            })
            .max_by_key(|&(_, node)| {
                let next = spills.next_use(node, self.rem_uses[node]);
                let clean = spills.offset(node).is_some();
                // Evicting an already-spilled value saves a TL store (1 fill vs
                // 1 store + 1 fill), so prefer clean victims unless needed much sooner.
                let score = if clean { next.saturating_add(64) } else { next };
                (score, clean)
            })
            .ok_or(error(line, "all fragment registers pinned"))?;
        if spills.offset(node).is_none() {
            let offset = spills.assign(node, line)?;
            self.emit(Op::ThreadLocal {
                reg,
                offset,
                store: true,
            })?;
        }
        self.free_node(node);
        Ok(reg)
    }
}

/// A small tree of single-use ALU expressions ending at a shared value or an
/// output. Dependencies refer to other groups and are counted once per tree.
#[derive(Clone, Default)]
struct Tree {
    members: Vec<usize>,
    inputs: Vec<usize>,
    users: Vec<usize>,
    waiting: usize,
    remaining: usize,
    last_read: Option<usize>,
}

impl Tree {
    // Sink computations toward their first consumer while extending at
    // most one low-fanout input. A delayed result saves one register
    // throughout the gap, offsetting that operand. Bound both movement and
    // per-input fanout so work stays linear in the size of the SSA graph.
    fn sink(trees: &[Self], schedule: &mut [usize]) {
        const DISTANCE: usize = 256;
        let mut pos = vec![0; trees.len()];
        for (i, &id) in schedule.iter().enumerate() {
            pos[id] = i;
        }
        for _ in 0..4 {
            let mut moved = false;
            for i in (0..schedule.len()).rev() {
                let tree = &trees[schedule[i]];
                let Some(first_use) = tree.users.iter().map(|&u| pos[u]).min() else {
                    continue;
                };
                debug_assert!(first_use > i);
                let mut to = if tree.inputs.is_empty() {
                    first_use - 1
                } else {
                    (first_use - 1).min(i + DISTANCE)
                };
                // The second earliest last use marks the first point where
                // two inputs would outlive their previous consumers.
                let mut earliest = to;
                for &s in &tree.inputs {
                    let users = &trees[s].users;
                    // Widely shared inputs usually stay live. Do not rescan
                    // unbounded use lists in this per-operand heuristic.
                    if users.len() > 16 {
                        continue;
                    }
                    let last = users.iter().map(|&u| pos[u]).max().unwrap();
                    if last < to {
                        to = earliest.max(last);
                        earliest = earliest.min(last);
                    }
                }
                if to > i {
                    schedule[i..=to].rotate_left(1);
                    for j in i..=to {
                        pos[schedule[j]] = j;
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

impl GenEmitter<'_> {
    /// Retry a spilling straight-line fragment shader. Grouping single-use
    /// chains keeps their temporaries local. Schedule the ready tree that
    /// retires the most inputs while touching few new ones. Reusing recent
    /// inputs also reduces reloads when the live set exceeds the register file.
    pub(super) fn spill_order(&mut self, need: &[bool]) -> Vec<usize> {
        let nodes = &self.shader.nodes;
        let n = nodes.len();
        let pending = |i: usize| {
            need[i]
                && self.rem_uses[i] != 0
                && self.node_reg[i].is_none()
                && !self.is_remat(nodes[i])
        };
        // Break long reductions into bounded pieces so different chains can
        // consume common inputs before they are spilled.
        const TREE_LIMIT: usize = 8;
        let mut size = vec![0; n];
        for (i, expr) in nodes.iter().enumerate() {
            if pending(i) && self.rem_uses[i] == 1 {
                let count = 1 + expr.sources().map(|s| size[s]).sum::<usize>();
                if count < TREE_LIMIT {
                    size[i] = count;
                }
            }
        }
        let mut root: Vec<_> = (0..n).collect();
        for (i, expr) in nodes.iter().enumerate().rev() {
            if pending(i) {
                for s in expr.sources().filter(|&s| size[s] > 0) {
                    root[s] = root[i];
                }
            }
        }
        let mut trees = vec![Tree::default(); n];
        for (i, expr) in nodes.iter().enumerate() {
            if !pending(i) {
                continue;
            }
            let t = root[i];
            trees[t].members.push(i);
            for s in expr.sources().filter(|&s| pending(s)) {
                let dep = root[s];
                if dep != t && !trees[t].inputs.contains(&dep) {
                    trees[t].inputs.push(dep);
                    trees[dep].users.push(t);
                }
            }
        }
        let mut ready = Vec::new();
        for (i, tree) in trees.iter_mut().enumerate() {
            tree.waiting = tree.inputs.len();
            tree.remaining = tree.users.len();
            if tree.waiting == 0 && !tree.members.is_empty() {
                ready.push(i);
            }
        }
        let mut schedule = Vec::with_capacity(n);
        let mut step = 0;
        while !ready.is_empty() {
            const WINDOW: usize = 32;
            let priority = |&(_, &id): &(usize, &usize)| {
                let mut score = 0i32;
                for &s in &trees[id].inputs {
                    let input = &trees[s];
                    if input.remaining == 1 {
                        score += WINDOW as i32;
                    }
                    if let Some(last) = input.last_read {
                        score += WINDOW.saturating_sub(step - last) as i32;
                    } else {
                        score -= WINDOW as i32;
                    }
                }
                (score, core::cmp::Reverse(id))
            };
            let (pick, _) = ready
                .iter()
                .enumerate()
                .take(128)
                .max_by_key(priority)
                .unwrap();
            let i = ready.swap_remove(pick);
            schedule.push(i);
            for j in 0..trees[i].inputs.len() {
                let s = trees[i].inputs[j];
                trees[s].remaining -= 1;
                trees[s].last_read = Some(step);
            }
            for j in 0..trees[i].users.len() {
                let u = trees[i].users[j];
                trees[u].waiting -= 1;
                if trees[u].waiting == 0 {
                    ready.push(u);
                }
            }
            step += 1;
        }
        Tree::sink(&trees, &mut schedule);
        let mut order = Vec::with_capacity(n);
        for i in schedule {
            order.extend_from_slice(&trees[i].members);
        }
        self.spills = Some(Spills::new(nodes, order.iter().copied()));
        order
    }
}

#[cfg(test)]
mod tests {
    use super::Tree;

    #[test]
    fn sink_producers_until_the_first_use_or_two_dying_inputs() {
        // 0 and 1 can wait until the independent 2+3 tree completes. Moving
        // that sum past 5 would keep both of its inputs live across 5.
        let mut trees = vec![Tree::default(); 7];
        let edges = [(0, 6), (1, 5), (2, 4), (3, 4), (4, 6)];
        for (input, user) in edges {
            trees[input].users.push(user);
            trees[user].inputs.push(input);
        }
        let mut order = [0, 1, 2, 3, 4, 5, 6];
        Tree::sink(&trees, &mut order);
        assert_eq!(order, [2, 3, 4, 1, 5, 0, 6]);
    }

    #[test]
    fn retiming_keeps_every_edge_of_a_shared_expression() {
        let mut trees = vec![Tree::default(); 200];
        for i in 4..trees.len() {
            for input in [i / 4, (i - 1) / 2, 0] {
                if !trees[i].inputs.contains(&input) {
                    trees[i].inputs.push(input);
                    trees[input].users.push(i);
                }
            }
        }
        let mut order: Vec<_> = (0..trees.len()).collect();
        Tree::sink(&trees, &mut order);
        let mut seen = vec![false; trees.len()];
        for i in order {
            assert!(!seen[i]);
            assert!(trees[i].inputs.iter().all(|&s| seen[s]));
            seen[i] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }
}
