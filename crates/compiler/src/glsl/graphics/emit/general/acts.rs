//! Accesses to memory that other threads see, too.
//!
//! What changes memory has the order of the source code. A load waits until
//! somebody needs its value, but at most until the next change: nobody knows
//! whether that is at the same address.
//!
//! Changes that only some threads make are in a block, together with what
//! nobody else needs. The others jump over it.
use super::*;
use crate::glsl::graphics::general::{Act, Deed};
use g31_bifrost::{atomic::Operation, isa::Place};
use std::ops::Range;

/// Registers that have to stay free for arithmetic while loads are on their
/// way that nobody needs yet.
const SPARE: usize = 12;
/// Values that a block may need from outside. They all have registers when it
/// starts.
const MOST_INPUTS: usize = 12;

/// Operands in registers, until somebody has read them.
struct Operands {
    pins: u64,
    /// Registers with their nodes, or temporary ones.
    taken: Vec<(u8, Option<usize>)>,
}

impl Operands {
    fn new(pins: u64) -> Self {
        Self {
            pins,
            taken: Vec::with_capacity(8),
        }
    }
    fn add(&mut self, reg: u8, node: Option<usize>) {
        self.pins |= 1 << reg;
        self.taken.push((reg, node));
    }
}

/// Acts that the same threads do.
struct Block {
    acts: Range<usize>,
    /// The nodes that nobody else needs, and the results of the acts.
    own: Vec<bool>,
    /// What has to be known before.
    inputs: Vec<usize>,
    /// The first act that cannot be in the block, if there is one.
    late: Option<usize>,
}

impl GenEmitter<'_> {
    fn take(&mut self, node: usize, operands: &mut Operands) -> Result<u8> {
        let (reg, temporary) = self.materialize(node, operands.pins)?;
        operands.add(reg, (!temporary).then_some(node));
        Ok(reg)
    }

    fn let_go(&mut self, operands: Operands) {
        for (reg, node) in operands.taken {
            match node {
                Some(node) => self.dec_use(node),
                None => self.free_temp(reg),
            }
        }
    }

    /// The nodes with results of the act `k` that somebody will read.
    fn wanted_results(&self, k: usize) -> [Option<usize>; 4] {
        let wanted = |&node: &usize| self.live_nodes[node] && self.rem_uses[node] > 0;
        self.act_results[k].map(|node| node.filter(wanted))
    }

    /// Do everything in `range` that changes memory. This is the body of the
    /// loop `inside`, or the whole shader.
    pub(super) fn emit_acts(&mut self, range: Range<usize>, inside: Option<usize>) -> Result<()> {
        let shader = self.shader;
        // The loads before this one have been done if somebody needs them.
        let mut first = range.start;
        let mut next = range.start;
        while next < range.end {
            let k = next;
            let around = shader.loop_around(k, inside);
            let acts = around.map_or(k..k + 1, |lid| shader.general_loops[lid].acts.clone());
            next = acts.end;
            if !shader.has_effects(acts) {
                continue;
            }
            if let Some(lid) = around {
                self.finish_loads(first..k, inside)?;
                if !self.loop_done[lid] {
                    self.emit_loop(lid)?;
                }
            } else if let Some(guard) = shader.compute.acts[k].guard {
                let block = self.plan_block(k..range.end, inside);
                next = block.acts.end;
                self.emit_acts_block(first, block, guard, inside)?;
            } else {
                self.eval_phase(&self.operands(k))?;
                self.finish_loads(first..k, inside)?;
                self.emit_effect(k)?;
            }
            first = next;
        }
        Ok(())
    }

    /// The nodes that an act reads, but not what decides whether a thread does
    /// it.
    fn operands(&self, k: usize) -> Vec<usize> {
        let act = Act {
            guard: None,
            ..self.shader.compute.acts[k]
        };
        act.sources().collect()
    }

    /// Do the loads in `range` that somebody needs later. In a block these are
    /// the ones that only the block needs.
    fn finish_loads(&mut self, range: Range<usize>, inside: Option<usize>) -> Result<()> {
        let shader = self.shader;
        let mut targets = Vec::new();
        let mut k = range.start;
        while k < range.end {
            let Some(lid) = shader.loop_around(k, inside) else {
                if !self.act_done[k] {
                    let wanted = self.wanted_results(k).into_iter().flatten();
                    targets.extend(wanted.filter(|&node| self.is_ours(node)));
                }
                k += 1;
                continue;
            };
            let l = &shader.general_loops[lid];
            if !self.loop_done[lid] {
                let wanted = |&&out: &&usize| self.rem_uses[out] > 0 && self.is_ours(out);
                targets.extend(l.outs.iter().filter(wanted));
            }
            k = l.acts.end;
        }
        if targets.is_empty() {
            return Ok(());
        }
        self.eval_phase(&targets)
    }

    /// Whether the block of acts around this instruction, if there is one, has
    /// the node for itself.
    pub(super) fn is_ours(&self, node: usize) -> bool {
        self.own.is_empty() || self.own[node]
    }

    /// The first act in `range` and those behind it that the same threads do.
    fn plan_block(&self, range: Range<usize>, inside: Option<usize>) -> Block {
        let shader = self.shader;
        let acts = &shader.compute.acts;
        let start = range.start;
        let mut end = start + 1;
        for k in start + 1..range.end {
            if shader.loop_around(k, inside).is_some() {
                break;
            }
            let act = &acts[k];
            if act.has_effect() {
                if act.guard != acts[start].guard || matches!(act.deed, Deed::Fence | Deed::Barrier)
                {
                    break;
                }
                end = k + 1;
            }
        }
        loop {
            let block = self.block_of(start..end);
            let effects = |to: usize| (start..to).rfind(|&k| acts[k].has_effect());
            let shorter = if block.inputs.len() > MOST_INPUTS {
                start + (end - start) / 2
            } else if let Some(k) = block.late {
                k
            } else {
                return block;
            };
            // The first act stays, whatever it needs.
            end = effects(shorter.max(start + 1)).map_or(start + 1, |k| k + 1);
            if end == start + 1 {
                return self.block_of(start..end);
            }
        }
    }

    /// Find out what only the acts in a range need.
    fn block_of(&self, acts: Range<usize>) -> Block {
        let shader = self.shader;
        let n = shader.nodes.len();
        let open = |i: usize| !self.is_known(i) && !self.is_remat(shader.nodes[i]);
        let effects = |k: &usize| shader.compute.acts[*k].has_effect();
        // Reads by the acts and by what only they need.
        let mut uses = vec![0; n];
        for k in acts.clone().filter(effects) {
            self.operands(k).iter().for_each(|&s| uses[s] += 1);
        }
        let mut own = vec![false; n];
        let mut inputs = Vec::new();
        let mut late = None;
        for i in (0..n).rev() {
            let node = shader.nodes[i];
            let whole = |i: usize| uses[i] == self.rem_uses[i];
            if let Some(k) = shader.act_of(node) {
                // Together with the last of its results that comes here.
                if self.results(k).min() != Some(i) || !open(i) {
                    continue;
                }
                let here = acts.contains(&k);
                if here && effects(&k) {
                    // The act leaves them in a register, also for others.
                    self.results(k).for_each(|lane| own[lane] = true);
                } else if self.results(k).all(whole) {
                    self.results(k).for_each(|lane| own[lane] = true);
                    uses[shader.compute.acts[k].address] += 1;
                } else {
                    if self.results(k).any(|lane| uses[lane] > 0) {
                        inputs.extend(self.results(k));
                    }
                    if here {
                        // It has to come before the acts behind it, but also
                        // in threads that jump.
                        late = Some(k);
                    }
                }
            } else if uses[i] == 0 || !open(i) {
                continue;
            } else if whole(i)
                && shader.lookup_of(node).is_none()
                && shader.loop_of(node).is_none()
                && !self.comes_with_others(node)
            {
                own[i] = true;
                node.sources().for_each(|s| uses[s] += 1);
            } else {
                inputs.push(i);
            }
        }
        if late.is_none() {
            late = self.awaited(&acts, &inputs);
        }
        Block {
            acts,
            own,
            inputs,
            late,
        }
    }

    /// Whether the lanes of a vector come together, some of them perhaps for somebody
    /// else. A tile and the place in a point are vectors, too.
    fn comes_with_others(&self, node: Expr) -> bool {
        let Expr::Input(_, slot) = node else {
            return false;
        };
        match self.shader.stage {
            Stage::Vertex => (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot),
            Stage::Fragment => {
                (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot)
                    || (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot)
                    || (GENERAL_TILE_BASE..GENERAL_TILE_BASE + 4).contains(&slot)
            }
            _ => false,
        }
    }

    /// The first of the acts in a range whose result one of `nodes` needs.
    fn awaited(&self, acts: &Range<usize>, nodes: &[usize]) -> Option<usize> {
        let shader = self.shader;
        let mut seen = vec![false; shader.nodes.len()];
        let mut stack = nodes.to_vec();
        let mut first = None;
        while let Some(i) = stack.pop() {
            if self.is_known(i) || std::mem::replace(&mut seen[i], true) {
                continue;
            }
            let node = shader.nodes[i];
            stack.extend(node.sources());
            if let Some(lookup) = shader.lookup_of(node) {
                lookup.for_each_source(|s| stack.push(s));
            }
            if let Some(id) = shader.loop_of(node) {
                stack.extend(shader.general_loops[id].reads(|_| true));
            }
            if let Some(k) = shader.act_of(node) {
                stack.push(shader.compute.acts[k].address);
                if acts.contains(&k) {
                    first = Some(first.map_or(k + 1, |old: usize| old.min(k + 1)));
                }
            }
        }
        first
    }

    /// The nodes with results of an act that somebody reads.
    fn results(&self, k: usize) -> impl Iterator<Item = usize> {
        self.wanted_results(k).into_iter().flatten()
    }

    /// Do the acts of a block, with a jump over all of them. `first` is the
    /// first load that may wait.
    fn emit_acts_block(
        &mut self,
        first: usize,
        block: Block,
        guard: usize,
        inside: Option<usize>,
    ) -> Result<()> {
        let Block {
            acts, own, inputs, ..
        } = block;
        self.flush_mat_base_cache();
        let mut before = inputs;
        before.push(guard);
        self.eval_phase(&before)?;
        // Loads that others need, too.
        let outer = std::mem::replace(&mut self.own, own.iter().map(|own| !own).collect());
        let loads = self.finish_loads(first..acts.start, inside);
        self.own = own;
        loads?;
        self.make_room(0, |node| before.contains(&node))?;
        let end = self.alloc_label();
        self.emit_test(guard, true, end, 0)?;
        self.enter_block();
        let mut from = first;
        for k in acts {
            if !self.shader.compute.acts[k].has_effect() {
                continue;
            }
            self.eval_phase(&self.operands(k))?;
            self.finish_loads(from..k, inside)?;
            self.emit_effect(k)?;
            if !self.is_remat(self.shader.nodes[guard]) {
                self.dec_use(guard);
            }
            from = k + 1;
        }
        self.leave_block();
        self.own = outer;
        self.emit(Op::Label(end))
    }

    /// Start loads side by side that somebody needs soon, as long as there are
    /// enough registers.
    pub(super) fn load_early(&mut self, mut acts: Vec<usize>, need: &[bool]) -> Result<()> {
        if acts.len() < 2 || matches!(self.spilling, Spilling::Always { .. }) {
            return Ok(());
        }
        let shader = self.shader;
        // The address of a load can depend on what another one finds.
        let mut waits = vec![false; shader.nodes.len()];
        for (i, &node) in shader.nodes.iter().enumerate() {
            waits[i] = need[i]
                && !self.is_known(i)
                && (shader.act_of(node).is_some()
                    || shader.lookup_of(node).is_some()
                    || node.sources().any(|s| waits[s]));
        }
        acts.sort_unstable();
        for k in acts {
            let act = &shader.compute.acts[k];
            if act.has_effect() || waits[act.address] {
                continue;
            }
            let lanes = self.wanted_results(k);
            let count = if lanes[1..].iter().any(Option::is_some) {
                4
            } else {
                1
            };
            if self.free_count() < SPARE + count {
                break;
            }
            self.emit_act(k, 0)?;
        }
        Ok(())
    }

    /// Load what somebody needs now.
    pub(super) fn emit_act(&mut self, k: usize, pinned: u64) -> Result<()> {
        let act = self.shader.compute.acts[k];
        if act.has_effect() || self.act_done[k] {
            return Err(error(act.line, "this value in memory is gone"));
        }
        self.act_done[k] = true;
        let lanes = self.wanted_results(k);
        let words = lanes.iter().rposition(Option::is_some).map_or(1, |i| i + 1);
        let mut operands = Operands::new(pinned);
        let address = self.take(act.address, &mut operands)?;
        let reg = match words {
            1 => self.alloc_reg(operands.pins, act.line)?,
            _ => self.alloc_quad(operands.pins, act.line)?,
        };
        self.emit(Op::Memory {
            store: false,
            words: words as u8,
            reg,
            address,
            place: act.memory,
        })?;
        self.let_go(operands);
        for (node, reg) in lanes.into_iter().zip(reg..) {
            if let Some(node) = node {
                self.bind_node(node, reg);
            }
        }
        Ok(())
    }

    /// Put values into `room` registers one behind the other, that a message
    /// may change.
    fn stage(
        &mut self,
        values: &[usize],
        room: u8,
        operands: &mut Operands,
        line: usize,
    ) -> Result<u8> {
        let first = match room {
            1 => self.alloc_reg(operands.pins, line)?,
            _ => self.alloc_quad(operands.pins, line)?,
        };
        let regs: Vec<_> = (first..first + room).collect();
        for &reg in &regs {
            self.owner[usize::from(reg)] = Some(TEMP_SENTINEL);
            operands.add(reg, None);
        }
        self.move_nodes_to_regs(values, &regs[..values.len()], line)?;
        for &node in values {
            if !self.is_remat(self.shader.nodes[node]) {
                self.dec_use(node);
            }
        }
        Ok(first)
    }

    /// The same for a message that only reads the values. They may be there.
    fn stage_to_store(
        &mut self,
        values: &[usize],
        operands: &mut Operands,
        line: usize,
    ) -> Result<u8> {
        let first = match *values {
            [value] => return self.take(value, operands),
            _ => self.node_reg[values[0]],
        };
        if let Some(first) = first
            && (first..)
                .zip(values)
                .all(|(reg, &v)| self.node_reg[v] == Some(reg))
        {
            for &value in values {
                self.take(value, operands)?;
            }
            return Ok(first);
        }
        self.stage(values, values.len() as u8, operands, line)
    }

    /// Change memory, or wait for others. The operands have been computed, and
    /// only threads that take part get here.
    fn emit_effect(&mut self, k: usize) -> Result<()> {
        self.act_done[k] = true;
        let act = self.shader.compute.acts[k];
        let line = act.line;
        let mut operands = Operands::new(0);
        let mut result = None;
        let message = match act.deed {
            Deed::Load(_) => return Err(error(line, "a load is no effect")),
            Deed::Fence => Op::Fence,
            Deed::Barrier => Op::Barrier,
            Deed::Store(words) => {
                let address = self.take(act.address, &mut operands)?;
                let values = &act.data[..usize::from(words)];
                Op::Memory {
                    store: true,
                    words,
                    reg: self.stage_to_store(values, &mut operands, line)?,
                    address,
                    place: act.memory,
                }
            }
            Deed::Change(op @ (Operation::Exchange | Operation::CompSwap)) => {
                let compare = op == Operation::CompSwap;
                let words = 1 + u8::from(compare);
                let address = self.take(act.address, &mut operands)?;
                let values = &act.data[..usize::from(words)];
                let reg = self.stage(values, words, &mut operands, line)?;
                result = Some((reg, None));
                Op::Exchange {
                    compare,
                    reg,
                    address,
                    place: act.memory,
                }
            }
            Deed::Change(op) => {
                let mut address = self.take(act.address, &mut operands)?;
                if act.memory == Place::Workgroup {
                    let global = self.alloc_temp(operands.pins, line)?;
                    operands.add(global, None);
                    self.emit(Op::WorkgroupAddress {
                        dst: global,
                        src: address,
                    })?;
                    address = global;
                }
                let reg = self.stage(&act.data[..1], 2, &mut operands, line)?;
                result = Some((reg, Some(Alu::AtomicResult(op, reg, reg + 1))));
                Op::Atomic {
                    op,
                    reg,
                    address,
                    place: act.memory,
                }
            }
        };
        self.emit(message)?;
        if let Some((reg, op)) = result
            && let Some(node) = self.wanted_results(k)[0]
        {
            if let Some(op) = op {
                self.emit(Op::Arithmetic { dst: reg, op })?;
            }
            self.free_temp(reg);
            self.bind_node(node, reg);
        }
        self.let_go(operands);
        Ok(())
    }
}
