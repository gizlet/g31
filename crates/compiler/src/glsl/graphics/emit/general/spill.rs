//! What becomes of values when there are more of them than registers.
//!
//! A value that has to leave its register goes to the private memory of the
//! thread. What costs a few instructions on uniforms is computed again. Such a
//! home holds for the rest of the shader, so that a value can leave its
//! register again at any time without another store.
//!
//! Pixels can jump over a block, and a loop starts again with the registers it
//! had. So a value from outside cannot get its home in there. Enough registers
//! have to be free before that, and nobody knows how many before the code is
//! there: see `Spilling::Always`.
use super::{GenEmitter, Op, Result, Shader, Stage, StoredLane, TEMP_SENTINEL, error, joint};
use crate::Expr;

/// Where values may leave their registers before their last use.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Spilling {
    Never,
    /// In a fragment shader without branches.
    Straight,
    /// Everywhere. Blocks and loops start with that many free registers if
    /// possible.
    Always {
        room: u8,
    },
}

/// Instructions that a value may cost to be computed again.
const CHEAP: u8 = 3;

#[derive(Clone)]
pub(super) struct Spills {
    readers: Vec<Vec<usize>>,
    offsets: Vec<Option<u16>>,
    free: Vec<u16>,
    /// The variables of the shader that are in memory come first.
    start: u32,
    bytes: u32,
    /// Values that depend on uniforms only, and are not worth any memory.
    cheap: Vec<bool>,
}

impl Spills {
    fn new(shader: &Shader<'_>, order: impl Iterator<Item = usize>) -> Self {
        let nodes = &shader.nodes;
        let start = shader.compute.private_bytes.next_multiple_of(4);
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
            start,
            bytes: start,
            cheap: vec![false; nodes.len()],
        }
    }

    // Remaining use counts include each repeated operand. Non-ALU users
    // (including exports) have no SSA index and may be kept in TL longer.
    // In a loop the counts of values from outside say nothing.
    fn next_use(&self, node: usize, remaining: u32, now: usize) -> usize {
        let readers = &self.readers[node];
        let next = if remaining >= FOREVER {
            readers.partition_point(|&at| at <= now)
        } else {
            readers.len().saturating_sub(remaining as usize)
        };
        readers.get(next).copied().unwrap_or(usize::MAX)
    }

    pub(super) fn offset(&self, node: usize) -> Option<u16> {
        self.offsets[node]
    }

    pub(super) fn has_home(&self, node: usize) -> bool {
        self.offsets[node].is_some() || self.cheap[node]
    }

    /// The nodes that have a place in memory.
    pub(super) fn stored(&self) -> impl Iterator<Item = usize> {
        let nodes = self.offsets.iter().enumerate();
        nodes.filter_map(|(node, offset)| offset.map(|_| node))
    }

    fn assign(&mut self, node: usize, line: usize) -> Result<u16> {
        let offset = self.slot(line)?;
        self.offsets[node] = Some(offset);
        Ok(offset)
    }

    /// A word that nobody uses.
    fn slot(&mut self, line: usize) -> Result<u16> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        let slot = u16::try_from(self.bytes)
            .map_err(|_| error(line, "spill offset exceeds the limit of private memory"))?;
        self.bytes += 4;
        Ok(slot)
    }

    pub(super) fn release(&mut self, node: usize) {
        if let Some(offset) = self.offsets[node].take() {
            self.free.push(offset);
        }
    }

    /// Forget what a loop has stored.
    pub(super) fn return_to(&mut self, before: &Self) {
        self.offsets.clone_from(&before.offsets);
        let mut used = vec![false; self.bytes as usize / 4];
        used[..self.start as usize / 4].fill(true);
        for offset in self.offsets.iter().flatten() {
            used[usize::from(offset / 4)] = true;
        }
        let slots = (0..).zip(used).filter(|&(_, used)| !used);
        self.free = slots.map(|(i, _)| 4 * i as u16).collect();
    }
}

/// How often a value is read that a loop must not lose.
pub(super) const FOREVER: u32 = u32::MAX / 2;

impl GenEmitter<'_> {
    /// Let values leave their registers everywhere.
    pub(super) fn start_spilling(&mut self) {
        let nodes = &self.shader.nodes;
        let mut spills = Spills::new(self.shader, 0..nodes.len());
        let mut cost = vec![u8::MAX; nodes.len()];
        for (i, &node) in nodes.iter().enumerate() {
            cost[i] = match node {
                _ if self.is_remat(node) => 0,
                Expr::Input(..)
                | Expr::UniformLoad { .. }
                | Expr::GlobalInvocationX
                | Expr::LaneId
                | Expr::ClperOld(..) => u8::MAX,
                _ => node.sources().fold(1, |sum, s| cost[s].saturating_add(sum)),
            };
            if (1..=CHEAP).contains(&cost[i]) && self.live_nodes[i] {
                spills.cheap[i] = true;
                // Its operands are computed with it each time.
                node.sources().for_each(|s| self.rem_uses[s] -= 1);
            }
        }
        self.spills = Some(spills);
    }

    /// Whether a value can get back into a register from everywhere.
    pub(super) fn has_home(&self, node: usize) -> bool {
        self.spills.as_ref().is_some_and(|s| s.has_home(node))
    }

    /// Whether the instructions of a node have been emitted, or come when
    /// somebody needs the value.
    pub(super) fn is_known(&self, node: usize) -> bool {
        self.node_reg[node].is_some() || self.has_home(node)
    }

    /// Take a register from a value that can wait for it.
    pub(super) fn spill_reg(&mut self, pinned: u64, line: usize) -> Result<u8> {
        match self.spilling {
            Spilling::Always { .. } => {}
            _ if !self.wide_regs => {
                return Err(error(
                    line,
                    "register pressure exceeds 28-register general limit",
                ));
            }
            Spilling::Straight
                if self.shader.stage == Stage::Fragment
                    && self.demand.is_none()
                    && self.next_label == 0
                    && self.shader.general_loops.is_empty()
                    && !self.in_loop =>
            {
                if self.spills.is_none() {
                    let all = 0..self.shader.nodes.len();
                    self.spills = Some(Spills::new(self.shader, all));
                }
            }
            _ => {
                return Err(error(
                    line,
                    "register pressure exceeds 60-register general limit",
                ));
            }
        }
        let reg = self
            .victim(pinned, |_| false)
            .ok_or(error(line, "all registers pinned"))?;
        self.evict(reg)?;
        Ok(reg)
    }

    /// The register whose value is needed last, those that are `needed` soon
    /// only if there is no other one.
    fn victim(&self, pinned: u64, needed: impl Fn(usize) -> bool) -> Option<u8> {
        let avoid = pinned | self.reserved_mask;
        let spills = self.spills.as_ref()?;
        let owned = self.pool().iter().filter_map(|&r| {
            let node = self.owner[usize::from(r)]?;
            (avoid & (1u64 << r) == 0
                && node != TEMP_SENTINEL
                && self.rem_uses[node] != 0
                && (self.is_movable(node) || spills.has_home(node)))
            .then_some((r, node))
        });
        let (reg, _) = owned.max_by_key(|&(_, node)| {
            let next = spills.next_use(node, self.rem_uses[node], self.now);
            let clean = spills.has_home(node);
            // Evicting an already-spilled value saves a TL store (1 fill vs
            // 1 store + 1 fill), so prefer clean victims unless needed much sooner.
            let score = if clean { next.saturating_add(64) } else { next };
            (!needed(node), score, clean)
        })?;
        Some(reg)
    }

    /// Store the value of a register if it has no other home yet.
    pub(super) fn evict(&mut self, reg: u8) -> Result<()> {
        let node = self.owner[usize::from(reg)].filter(|&node| node != TEMP_SENTINEL);
        let node = node.ok_or(error(1, "register without a value"))?;
        let line = self.shader.lines[node];
        if !self.has_home(node) {
            let spills = self.spills.as_mut();
            let offset = spills
                .ok_or(error(line, "register without another place"))?
                .assign(node, line)?;
            self.emit(Op::ThreadLocal {
                reg,
                offset,
                store: true,
            })?;
        }
        self.free_node(node);
        Ok(())
    }

    /// Bring a value back into a register, if it has a home.
    pub(super) fn refill(&mut self, node: usize, pinned: u64) -> Result<Option<u8>> {
        if !self.has_home(node) {
            return Ok(None);
        }
        let reg = self.alloc_from_home(node, pinned)?;
        self.owner[usize::from(reg)] = Some(node);
        self.node_reg[node] = Some(reg);
        self.bound_in[node] = self.blocks;
        Ok(Some(reg))
    }

    /// A temporary register with the value of a node that has a home.
    fn alloc_from_home(&mut self, node: usize, pinned: u64) -> Result<u8> {
        let offset = self.spills.as_ref().and_then(|s| s.offset(node));
        let Some(offset) = offset else {
            return self.recompute(node, None, pinned);
        };
        let reg = self.alloc_temp(pinned, self.shader.lines[node])?;
        self.emit(Op::ThreadLocal {
            reg,
            offset,
            store: false,
        })?;
        Ok(reg)
    }

    /// Compute a cheap value from uniforms, whatever is in the registers. The
    /// result goes to `place` or a temporary register.
    fn recompute(&mut self, node: usize, place: Option<u8>, pinned: u64) -> Result<u8> {
        let expr = self.shader.nodes[node];
        let line = self.shader.lines[node];
        let mut operands: Vec<(usize, u8)> = Vec::with_capacity(3);
        let mut pins = pinned;
        for s in expr.sources() {
            if operands.iter().any(|&(known, _)| known == s) {
                continue;
            }
            let reg = if self.is_remat(self.shader.nodes[s]) {
                self.materialize(s, pins)?.0
            } else {
                self.recompute(s, None, pins)?
            };
            operands.push((s, reg));
            pins |= 1u64 << reg;
        }
        operands.iter().for_each(|&(_, reg)| self.free_temp(reg));
        let dst = match place {
            Some(dst) => dst,
            None => self.alloc_temp(pinned, line)?,
        };
        let reg = |s: usize| {
            let found = operands.iter().find(|&&(known, _)| known == s);
            found.map_or(dst, |&(_, reg)| reg)
        };
        self.emit(match expr {
            Expr::FNma(a, b, c) => Op::NegativeProduct {
                dst,
                inputs: [a, b, c].map(reg),
            },
            Expr::ToSigned(x) | Expr::ToUnsigned(x) | Expr::Exact(x) => {
                Op::Move { dst, src: reg(x) }
            }
            _ => Op::Arithmetic {
                dst,
                op: joint::instruction(&self.shader.nodes, node, reg, line)?,
            },
        })?;
        Ok(dst)
    }

    /// Put a value that has a home into a register that nobody reads. It is one
    /// of those that are `pinned`.
    pub(super) fn fill(&mut self, dst: u8, node: usize, pinned: u64) -> Result<()> {
        if let Some(offset) = self.spills.as_ref().and_then(|s| s.offset(node)) {
            return self.emit(Op::ThreadLocal {
                reg: dst,
                offset,
                store: false,
            });
        }
        self.recompute(node, Some(dst), pinned).map(|_| ())
    }

    pub(super) fn free_count(&self) -> usize {
        let free = |&&r: &&u8| {
            self.owner[usize::from(r)].is_none() && self.reserved_mask & (1u64 << r) == 0
        };
        self.pool().iter().filter(free).count()
    }

    /// Free registers for a block or a loop that comes next. Values that it
    /// needs keep theirs if possible, and those that are `pinned` always.
    pub(super) fn make_room(&mut self, pinned: u64, needed: impl Fn(usize) -> bool) -> Result<()> {
        let Spilling::Always { room } = self.spilling else {
            return Ok(());
        };
        while self.free_count() < usize::from(room) {
            let Some(reg) = self.victim(pinned, &needed) else {
                break;
            };
            self.evict(reg)?;
        }
        Ok(())
    }

    /// Bring values back that a loop reads that many times, as long as there
    /// are more registers than its body may need.
    pub(super) fn refill_for_loop(&mut self, uses: &[u32]) -> Result<()> {
        let Spilling::Always { room } = self.spilling else {
            return Ok(());
        };
        let waits = |&i: &usize| uses[i] > 0 && self.node_reg[i].is_none() && self.has_home(i);
        let mut nodes: Vec<_> = (0..uses.len()).filter(waits).collect();
        nodes.sort_by_key(|&i| std::cmp::Reverse(uses[i]));
        for node in nodes {
            if self.free_count() <= usize::from(room) {
                break;
            }
            self.refill(node, 0)?;
        }
        Ok(())
    }

    /// The lanes of a loop that get registers, and those that have to be in memory.
    /// Its body needs some registers, too.
    pub(super) fn lanes_in_registers(&self, phis: &[usize]) -> (Vec<usize>, Vec<usize>) {
        const LEAST: usize = 8;
        let all = (0..phis.len()).collect();
        let Spilling::Always { room } = self.spilling else {
            return (all, Vec::new());
        };
        let usable = |&&r: &&u8| {
            self.reserved_mask & (1u64 << r) == 0
                && match self.owner[usize::from(r)] {
                    None => true,
                    Some(TEMP_SENTINEL) => false,
                    Some(node) => self.is_movable(node) || self.has_home(node),
                }
        };
        let most = self.pool().iter().filter(usable).count();
        let most = most.saturating_sub(LEAST.max(room.into()));
        if phis.len() <= most {
            return (all, Vec::new());
        }
        let mut chosen: Vec<usize> = all;
        chosen.sort_by_key(|&j| std::cmp::Reverse(self.rem_uses[phis[j]]));
        let mut rest = chosen.split_off(most);
        chosen.sort_unstable();
        rest.sort_unstable();
        (chosen, rest)
    }

    /// Give the lane `phi` of a loop its place in memory, with the value of `init`.
    pub(super) fn store_lane(&mut self, phi: usize, init: usize) -> Result<u16> {
        let line = self.shader.lines[phi];
        let (reg, temporary) = self.materialize(init, 0)?;
        let spills = self.spills.as_mut();
        let spills = spills.ok_or(error(line, "register without another place"))?;
        let offset = spills.assign(phi, line)?;
        self.emit(Op::ThreadLocal {
            reg,
            offset,
            store: true,
        })?;
        if temporary {
            self.free_temp(reg);
        }
        Ok(offset)
    }

    /// Copy the old values of lanes that become the new ones of `stored` to places
    /// where the next iteration does not write.
    pub(super) fn pass_on(
        &mut self,
        stored: &[StoredLane],
        phis: &[usize],
    ) -> Result<Vec<Option<u16>>> {
        let mut passed = vec![None; stored.len()];
        for (lane, place) in stored.iter().zip(&mut passed) {
            if !phis.contains(&lane.next) {
                continue;
            }
            let line = self.shader.lines[lane.phi];
            let (reg, temporary) = self.materialize(lane.next, 0)?;
            let spills = self.spills.as_mut().expect("lanes in memory");
            let offset = spills.slot(line)?;
            self.emit(Op::ThreadLocal {
                reg,
                offset,
                store: true,
            })?;
            if temporary {
                self.free_temp(reg);
            }
            *place = Some(offset);
        }
        Ok(passed)
    }

    /// Store the values for the next iteration. Registers in `pinned` have theirs.
    pub(super) fn store_next(
        &mut self,
        stored: &[StoredLane],
        passed: &[Option<u16>],
        pinned: u64,
    ) -> Result<()> {
        // What only waits for its place has no other value to read any more.
        let order = [false, true].into_iter().flat_map(|late| {
            let lanes = stored.iter().zip(passed);
            lanes.filter(move |(_, from)| from.is_some() == late)
        });
        for (lane, from) in order {
            let (reg, temporary) = match *from {
                None => self.materialize(lane.next, pinned)?,
                Some(offset) => {
                    let reg = self.alloc_temp(pinned, self.shader.lines[lane.phi])?;
                    self.emit(Op::ThreadLocal {
                        reg,
                        offset,
                        store: false,
                    })?;
                    (reg, true)
                }
            };
            self.emit(Op::ThreadLocal {
                reg,
                offset: lane.slot,
                store: true,
            })?;
            if temporary {
                self.free_temp(reg);
            }
        }
        Ok(())
    }

    /// The results of a loop are where its lanes were.
    pub(super) fn leave_lanes(&mut self, stored: &[StoredLane]) {
        for lane in stored {
            let spills = self.spills.as_mut().expect("lanes in memory");
            if self.rem_uses[lane.out] > 0 {
                spills.offsets[lane.out] = spills.offsets[lane.phi].take();
            } else {
                spills.release(lane.phi);
            }
        }
    }

    /// Nobody needs the value any more.
    pub(super) fn drop_value(&mut self, node: usize) {
        self.rem_uses[node] = 0;
        self.free_node(node);
        if let Some(spills) = &mut self.spills {
            spills.release(node);
        }
    }

    /// Take values out of the registers that only the pixels of the current
    /// block have there. They all have another home.
    pub(super) fn leave_refilled(&mut self) {
        for node in self.owner.into_iter().flatten() {
            if node != TEMP_SENTINEL && !self.is_allowed(node) && self.is_movable(node) {
                debug_assert!(self.has_home(node));
                self.free_node(node);
            }
        }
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
            need[i] && self.rem_uses[i] != 0 && !self.is_known(i) && !self.is_remat(nodes[i])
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
        self.spills = Some(Spills::new(self.shader, order.iter().copied()));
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
