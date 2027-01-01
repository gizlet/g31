//! Blocks of a shader that a quad jumps over if none of its pixels needs them.
//!
//! The graph has both arms of every selection. What only one arm reads matters
//! where the condition has that value. Where many nodes wait for the same
//! condition, they are emitted as a block with a jump over it. A lookup needs
//! the coordinates of the neighbors of a pixel to find its level. With one in
//! the block, the pixels of a quad jump together or not at all.
//!
//! The selection stays behind the block. After a jump it finds anything in the
//! registers that the block would have written, and takes the other arm. So a
//! block must not contain a node that somebody reads without that condition,
//! and must not move a value that was there before it.
use super::*;
use crate::glsl::graphics::terms::Needs;

/// Instructions that the blocks of a condition must save on average, for
/// conditions that can differ between pixels, and for those of the whole draw.
const WORTH: [u32; 2] = [5, 4];
/// Instructions that the jump over one of the blocks must save.
const SMALLEST: u32 = 2;
/// What a lookup costs in instructions.
const LOOKUP: u32 = 8;
/// Rounds that a loop is assumed to take.
const ROUNDS: u32 = 8;
const MOST_LEAVES: u32 = 256;

/// What has to hold for the nodes of a shader to matter.
pub(super) struct Demand {
    conditions: Vec<usize>,
    /// Whether a condition has one value for the whole draw.
    fixed: Vec<bool>,
    /// Terms of nodes that read something in the other pixels of a quad.
    crossing: Terms,
    terms: Vec<Terms>,
    /// Values that a node can be, with selections in the arms of selections.
    leaves: Vec<u32>,
    /// The loops that a node belongs to, one bit for each.
    bodies: Vec<u64>,
    loops: Vec<Whole>,
}

/// A loop as seen from outside.
#[derive(Clone, Default)]
struct Whole {
    /// What it needs before it starts.
    inputs: Vec<usize>,
    weight: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Before,
    /// In the block for pixels where the condition holds, or in the other one.
    Inside(usize),
    Behind,
}

fn weight(node: Expr) -> u32 {
    match node {
        Expr::Literal(..) | Expr::ToSigned(_) | Expr::ToUnsigned(_) | Expr::Exact(_) => 0,
        Expr::Input(_, 4..=59) => 0,
        // Lookups and loops count as a whole.
        Expr::Input(_, GENERAL_LOOKUP_BASE..) => 0,
        Expr::UniformLoad { .. } => 2,
        _ => 1,
    }
}

impl Demand {
    /// None if no block would be worth its test. `roots` are what the shader
    /// exports, and `slots` tells which varyings are loaded together.
    pub(super) fn new(
        shader: &Shader<'_>,
        live: &[bool],
        roots: &[usize],
        slots: &[Option<(u8, u8)>],
    ) -> Option<Self> {
        let nodes = &shader.nodes;
        let n = nodes.len();
        let needs = Needs::new(shader, live, roots, false)?;
        let mut leaves = vec![1u32; n];
        for (i, &node) in nodes.iter().enumerate() {
            if let Expr::FSelect { cond, yes, no } = node
                && let Some(own) = needs.arms(cond)
            {
                // An arm that others read, too, is not a part of the choice.
                let count = |arm: usize, own: Terms| {
                    if needs.terms[arm] & own != 0 {
                        leaves[arm]
                    } else {
                        1
                    }
                };
                leaves[i] = (count(yes, own[0]) + count(no, own[1])).min(MOST_LEAVES);
            }
        }
        let Needs {
            conditions, terms, ..
        } = needs;
        let mut demand = Self {
            leaves,
            fixed: Vec::new(),
            crossing: 0,
            terms,
            bodies: vec![0; n],
            loops: vec![Whole::default(); shader.general_loops.len()],
            conditions,
        };
        demand.join_inputs(shader, live, slots);
        demand.look_at_loops(shader, live);

        let mut fixed = vec![false; n];
        for (i, &node) in nodes.iter().enumerate() {
            fixed[i] = match node {
                Expr::Literal(..) | Expr::Input(_, 4..=59) => true,
                Expr::Input(..) | Expr::GlobalInvocationX | Expr::LaneId | Expr::ClperOld(..) => {
                    false
                }
                _ => node.sources().all(|s| fixed[s]),
            };
        }
        demand.fixed = demand.conditions.iter().map(|&c| fixed[c]).collect();
        if shader.stage == Stage::Fragment {
            for i in (0..n).filter(|&i| live[i]) {
                if matches!(nodes[i], Expr::ClperOld(..))
                    || shader.lookup_of(nodes[i]).is_some_and(|l| l.implicit())
                {
                    demand.crossing |= demand.terms[i];
                }
            }
        }

        let all = (0..n).filter(|&i| live[i] && demand.bodies[i] == 0);
        let weights = demand.weights(shader, all, 0);
        (!demand.good(&weights).is_empty()).then_some(demand)
    }

    /// One instruction loads all lanes of a varying or attribute slot.
    fn join_inputs(&mut self, shader: &Shader<'_>, live: &[bool], slots: &[Option<(u8, u8)>]) {
        let vertex = shader.stage == Stage::Vertex;
        let group = |node: Expr| match node {
            Expr::Input(_, slot @ ATTRIBUTE_BASE..ATTRIBUTE_END) if vertex => {
                Some(usize::from(slot - ATTRIBUTE_BASE) / 4)
            }
            Expr::Input(_, slot @ GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE) if !vertex => {
                let name = usize::from(slot - GENERAL_VARYING_BASE) / 4;
                slots.get(name)?.map(|(slot, _)| usize::from(slot))
            }
            _ => None,
        };
        let mut all = [Terms::MAX; {
            let [attributes, varyings] = [MAX_DECLARED_ATTRIBUTES, MAX_VARYINGS];
            if attributes > varyings {
                attributes
            } else {
                varyings
            }
        }];
        for pass in 0..2 {
            for (i, &node) in shader.nodes.iter().enumerate().filter(|&(i, _)| live[i]) {
                if let Some(k) = group(node) {
                    if pass == 0 {
                        all[k] &= self.terms[i];
                    }
                    self.terms[i] = all[k];
                } else if !vertex
                    && matches!(node, Expr::Input(_, slot)
                        if (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot)
                            || (GENERAL_TILE_BASE..GENERAL_TILE_BASE + 4).contains(&slot))
                {
                    // These need registers that other values can have.
                    self.terms[i] = 0;
                }
            }
        }
    }

    fn look_at_loops(&mut self, shader: &Shader<'_>, live: &[bool]) {
        let lanes = |id: usize| {
            let of = &shader.general_loops[id];
            of.reads(|j| live[of.phis[j]])
        };
        for (id, of) in shader.general_loops.iter().enumerate() {
            let phis: Vec<_> = of.phis.iter().copied().filter(|&p| live[p]).collect();
            if !of.outs.iter().any(|&o| live[o]) {
                continue;
            }
            let changes = shader.changes_with(&phis, id);
            let mut seen = vec![false; shader.nodes.len()];
            let mut stack: Vec<_> = lanes(id).collect();
            while let Some(i) = stack.pop() {
                if std::mem::replace(&mut seen[i], true) {
                    continue;
                }
                if !changes[i] {
                    self.loops[id].inputs.push(i);
                    continue;
                }
                let node = shader.nodes[i];
                self.bodies[i] |= 1 << id;
                self.loops[id].weight += ROUNDS * weight(node);
                stack.extend(node.sources());
                if let Some(lookup) = shader.lookup_of(node) {
                    self.loops[id].weight += ROUNDS * LOOKUP;
                    lookup.for_each_source(|s| stack.push(s));
                }
                if let Some(inner) = shader.loop_of(node) {
                    stack.extend(lanes(inner));
                }
            }
        }
    }

    /// What has to be known for a node, with a loop as one step.
    fn for_each_source(&self, shader: &Shader<'_>, i: usize, mut f: impl FnMut(usize)) {
        let node = shader.nodes[i];
        node.sources().for_each(&mut f);
        if let Some(lookup) = shader.lookup_of(node) {
            lookup.for_each_source(&mut f);
        }
        if let Some(id) = shader.loop_of(node) {
            self.loops[id].inputs.iter().copied().for_each(f);
        }
    }

    /// The instructions that wait for each term, except those in `held`.
    fn weights(
        &self,
        shader: &Shader<'_>,
        nodes: impl Iterator<Item = usize>,
        held: Terms,
    ) -> [u32; Terms::BITS as usize] {
        let mut weights = [0; Terms::BITS as usize];
        let mut counted = (0 as Lookups, 0u64);
        for i in nodes {
            let mut terms = self.terms[i] & !held;
            if terms == 0 {
                continue;
            }
            let own = self.weight(shader, i, &mut counted);
            while terms != 0 {
                weights[terms.trailing_zeros() as usize] += own;
                terms &= terms - 1;
            }
        }
        weights
    }

    /// `counted` holds the lookups and loops that have been counted already.
    fn weight(&self, shader: &Shader<'_>, i: usize, counted: &mut (Lookups, u64)) -> u32 {
        let node = shader.nodes[i];
        if let Expr::Input(_, slot) = node
            && shader.lookup_of(node).is_some()
        {
            let bit = 1 << (usize::from(slot - GENERAL_LOOKUP_BASE) / 4);
            let new = counted.0 & bit == 0;
            counted.0 |= bit;
            return if new { LOOKUP } else { 0 };
        }
        if let Some(id) = shader.loop_of(node) {
            let new = counted.1 & 1 << id == 0;
            counted.1 |= 1 << id;
            return if new { self.loops[id].weight } else { 0 };
        }
        weight(node)
    }

    /// The conditions that can have enough instructions behind them, the best
    /// first.
    fn good(&self, weights: &[u32]) -> Vec<usize> {
        let both = |k: usize| weights[2 * k] + weights[2 * k + 1];
        let mut numbers: Vec<_> = (0..self.conditions.len())
            .filter(|&k| both(k) >= self.worth(k))
            .collect();
        numbers.sort_by_key(|&k| (std::cmp::Reverse(both(k)), k));
        numbers
    }

    fn worth(&self, condition: usize) -> u32 {
        WORTH[usize::from(self.fixed[condition])]
    }
}

/// The blocks of one condition.
struct Plan {
    /// Its number.
    condition: usize,
    places: Vec<Place>,
    /// Whether pixels where it holds have a block, and the others.
    sides: [bool; 2],
}

/// A selection that the blocks write, each its own arm.
struct Merge {
    node: usize,
    /// None as long as no arm has a value.
    reg: Option<u8>,
    /// Which register that should be. It is free until then.
    place: Option<u8>,
    /// The arm that is in the register already, if the block of the other arm
    /// still reads it.
    old: Option<usize>,
}

/// A register that is 1.0 in pixels that do not want a block, and 0.0 in others.
#[derive(Clone, Copy)]
struct Others {
    reg: u8,
    /// Whether nobody else needs the register.
    temporary: bool,
}

impl GenEmitter<'_> {
    /// Whether the node can get a register now, together with others.
    pub(super) fn is_open(&self, node: usize) -> bool {
        self.live_nodes[node] && self.rem_uses[node] > 0 && self.is_allowed(node)
    }

    /// Whether everybody who reads the node knows that the conditions of the
    /// current blocks hold.
    pub(super) fn is_allowed(&self, node: usize) -> bool {
        let demand = self.demand;
        self.is_ours(node) && demand.is_none_or(|demand| self.held & !demand.terms[node] == 0)
    }

    /// Between these two are instructions that some threads jump over.
    pub(super) fn enter_block(&mut self) {
        // The scheduler waits for all messages where paths part or join.
        self.pending_tex_dead = [0; MAX_GENERAL_LOOKUPS];
        self.blocks += 1;
    }

    pub(super) fn leave_block(&mut self) {
        self.flush_mat_base_cache();
        self.leave_refilled();
        self.end_block();
    }

    fn end_block(&mut self) {
        self.blocks -= 1;
        self.pending_tex_dead = [0; MAX_GENERAL_LOOKUPS];
        for node in self.owner.into_iter().flatten() {
            if node != TEMP_SENTINEL {
                self.bound_in[node] = self.bound_in[node].min(self.blocks);
            }
        }
    }

    /// Whether a value can get another register. One from outside of a block
    /// has to be where it was if the block does not run.
    pub(super) fn is_movable(&self, node: usize) -> bool {
        self.bound_in[node] == self.blocks
    }

    /// The conditions without which nobody needs the results `outs` of a loop,
    /// each with its term, as far as they are known here and not tested yet.
    /// Where a block did not run, what the loop reads can be anything, so that
    /// it might never end.
    pub(super) fn loop_tests(&self, outs: &[usize]) -> Vec<(usize, Terms)> {
        let Some(demand) = self.demand else {
            return Vec::new();
        };
        // All results that somebody reads have the same terms.
        let terms = outs
            .iter()
            .fold(Terms::MAX, |all, &o| all & demand.terms[o]);
        let waits = |&(_, term): &(usize, Terms)| terms & !self.sure & term != 0;
        // One that is not known has no blocks yet.
        let known = |&(cond, _): &(usize, Terms)| {
            self.has_value(cond)
                || self.is_open(cond) && demand.bodies[cond] & !self.open_loops == 0
        };
        let conditions = demand.conditions.iter().enumerate();
        conditions
            .flat_map(|(k, &cond)| [(cond, 1 << (2 * k)), (cond, 2 << (2 * k))])
            .filter(waits)
            .filter(known)
            .collect()
    }

    /// Leave pixels that do not need a loop out of it. They keep what is in
    /// the registers `kept`.
    pub(super) fn test_loop(&mut self, outs: &[usize], exit: u16, kept: u64) -> Result<()> {
        for (cond, term) in self.loop_tests(outs) {
            let wanted = term.trailing_zeros().is_multiple_of(2);
            self.emit_test(cond, wanted, exit, kept)?;
            self.sure |= term;
        }
        Ok(())
    }

    fn has_value(&self, node: usize) -> bool {
        self.is_known(node) || self.is_remat(self.shader.nodes[node])
    }

    /// What a selection has for pixels where the condition holds, and for the
    /// others.
    fn arms(&self, selection: usize) -> [usize; 2] {
        match self.shader.nodes[selection] {
            Expr::FSelect { yes, no, .. } => [yes, no],
            _ => unreachable!("only selections have arms"),
        }
    }

    /// What `targets` depend on and has no value yet, in order.
    fn missing(&self, demand: &Demand, targets: impl Iterator<Item = usize>) -> Vec<usize> {
        let mut seen = vec![false; self.shader.nodes.len()];
        let mut found = Vec::new();
        let mut stack: Vec<_> = targets.collect();
        while let Some(i) = stack.pop() {
            if self.rem_uses[i] > 0 && !self.has_value(i) && !std::mem::replace(&mut seen[i], true)
            {
                found.push(i);
                demand.for_each_source(self.shader, i, |s| stack.push(s));
            }
        }
        found.sort_unstable();
        found
    }

    /// Find the blocks of a condition in what is `missing`.
    fn plan(&self, demand: &Demand, missing: &[usize], condition: usize) -> Option<Plan> {
        let cond = demand.conditions[condition];
        // A block or a loop around this one has decided it, or it belongs to a
        // loop that has not started yet.
        if (self.held | self.sure) >> (2 * condition) & 3 != 0
            || missing.binary_search(&cond).is_err() && !self.has_value(cond)
        {
            return None;
        }
        let shares = missing.iter().filter_map(|&i| match self.shader.nodes[i] {
            Expr::FSelect {
                cond: own, yes, no, ..
            } if own == cond => Some([yes, no].map(|arm| demand.leaves[arm])),
            _ => None,
        });
        let [yes, no] = shares.max_by_key(|s| s[0] + s[1]).unwrap_or([1; 2]);
        let mut sides = [true; 2];
        loop {
            // Something outside can depend on a block, and a part of what
            // waits for the condition on that. This part comes later.
            let mut places = vec![Place::Before; self.shader.nodes.len()];
            let mut counted = (0, 0);
            let mut sizes = [0; 2];
            for &i in missing {
                let (mut after, mut behind) = ([false; 2], false);
                demand.for_each_source(self.shader, i, |s| match places[s] {
                    Place::Inside(side) => after[side] = true,
                    Place::Behind => behind = true,
                    Place::Before => {}
                });
                let side = match demand.terms[i] >> (2 * condition) & 3 {
                    // Nobody needs it, so that it can stay with what it reads.
                    3 => (0..2).find(|&side| after[side]),
                    terms => (0..2).find(|&side| terms >> side & 1 != 0),
                };
                places[i] = match side {
                    Some(side) if sides[side] && !behind && !after[1 - side] => {
                        sizes[side] += demand.weight(self.shader, i, &mut counted);
                        Place::Inside(side)
                    }
                    _ if behind || after != [false; 2] => Place::Behind,
                    _ => Place::Before,
                };
            }
            // With several values to choose from, all are taken to be as
            // likely. The last arm of a long chain is seldom left out.
            let saved = [sizes[0] * no / (yes + no), sizes[1] * yes / (yes + no)];
            if saved[0] + saved[1] < demand.worth(condition) || places[cond] != Place::Before {
                return None;
            }
            // A small arm does without a jump.
            let large = [0, 1].map(|side| sides[side] && saved[side] >= SMALLEST);
            if large == sides {
                return Some(Plan {
                    condition,
                    places,
                    sides,
                });
            }
            sides = large;
        }
    }

    /// What the blocks of a plan read and has to be known before them.
    fn inputs(&self, demand: &Demand, plan: &Plan) -> Vec<usize> {
        let mut inputs = vec![demand.conditions[plan.condition]];
        for (i, place) in plan.places.iter().enumerate() {
            if matches!(place, Place::Inside(_)) {
                demand.for_each_source(self.shader, i, |s| {
                    if plan.places[s] == Place::Before && !self.has_value(s) {
                        inputs.push(s);
                    }
                });
            }
        }
        inputs.sort_unstable();
        inputs.dedup();
        inputs
    }

    /// Whether the blocks have the arms of a selection for themselves. The
    /// other arms have to be known before.
    fn arms_inside(&self, demand: &Demand, plan: &Plan, selection: usize) -> [bool; 2] {
        let arms = self.arms(selection);
        [0, 1].map(|side| {
            plan.places[arms[side]] == Place::Inside(side)
                && self.is_last(demand, plan, arms[side], side, &[])
        })
    }

    /// Whether a selection is the last that reads this arm, besides the block of
    /// `side` and the nodes that are emitted `before` the blocks.
    fn is_last(
        &self,
        demand: &Demand,
        plan: &Plan,
        arm: usize,
        side: usize,
        before: &[usize],
    ) -> bool {
        if self.rem_uses[arm] == 1 {
            return true;
        }
        let mut uses = 1;
        let mut lookups: Lookups = 0;
        for (i, &place) in plan.places.iter().enumerate() {
            if place != Place::Inside(side) && before.binary_search(&i).is_err() {
                continue;
            }
            let node = self.shader.nodes[i];
            uses += node.sources().filter(|&s| s == arm).count() as u32;
            if let Expr::Input(_, slot) = node
                && let Some(lookup) = self.shader.lookup_of(node)
            {
                // All its results share one use.
                let bit = 1 << (usize::from(slot - GENERAL_LOOKUP_BASE) / 4);
                if lookups & bit == 0 {
                    lookup.for_each_source(|s| uses += u32::from(s == arm));
                }
                lookups |= bit;
            }
            if let Some(id) = self.shader.loop_of(node)
                && demand.loops[id].inputs.contains(&arm)
            {
                return false;
            }
        }
        self.rem_uses[arm] == uses
    }

    /// Emit blocks of what `targets` need, if there are good ones.
    pub(super) fn emit_block(&mut self, targets: &[usize]) -> Result<bool> {
        let Some(demand) = self.demand else {
            return Ok(false);
        };
        let missing = self.missing(demand, targets.iter().copied());
        let decided = self.held | self.sure;
        let weights = demand.weights(self.shader, missing.iter().copied(), decided);
        for condition in demand.good(&weights) {
            let Some(plan) = self.plan(demand, &missing, condition) else {
                continue;
            };
            let cond = demand.conditions[condition];
            let mut inputs = self.inputs(demand, &plan);
            let before = self.missing(demand, inputs.iter().copied());
            let mut merges = Vec::new();
            for &node in &missing {
                let Expr::FSelect { cond: own, .. } = self.shader.nodes[node] else {
                    continue;
                };
                if own != cond || plan.places[node] != Place::Behind {
                    continue;
                }
                // Both arms can use one register if nobody else reads them.
                // A constant is as cheap behind the blocks as before them.
                let inside = self.arms_inside(demand, &plan, node);
                let arms = self.arms(node);
                let known = |side: usize| {
                    plan.places[arms[side]] == Place::Before
                        && !self.is_remat(self.shader.nodes[arms[side]])
                        && self.is_last(demand, &plan, arms[side], 1 - side, &before)
                };
                if inside != [false; 2] && (0..2).all(|side| inside[side] || known(side)) {
                    inputs.extend((0..2).filter(|&side| !inside[side]).map(|side| arms[side]));
                    merges.push(Merge {
                        node,
                        reg: None,
                        place: None,
                        old: None,
                    });
                }
            }
            self.flush_mat_base_cache();
            self.eval_phase(&inputs)?;
            for merge in &mut merges {
                merge.place = self.final_reg(merge.node);
            }
            self.emit_plan(demand, &plan, &mut merges, targets, None)?;
            for merge in merges {
                if let Some(place) = merge.place.filter(|_| merge.place != merge.reg) {
                    self.free_temp(place);
                }
                let reg = merge
                    .reg
                    .ok_or(error(1, "register of a selection missing"))?;
                self.free_temp(reg);
                self.bind_node(merge.node, reg);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Where a selection has to be at the end of the shader, if that is free. No
    /// value has to move there then.
    fn final_reg(&mut self, node: usize) -> Option<u8> {
        let lane = self.finals.iter().position(|&last| last == Some(node))?;
        let taken = self.reserved_mask | self.pending_dead_mask();
        if self.owner[lane].is_some() || taken >> lane & 1 != 0 {
            return None;
        }
        self.owner[lane] = Some(TEMP_SENTINEL);
        Some(lane as u8)
    }

    /// Emit the blocks of a plan, whose inputs have values. They write the
    /// selections in `merges`, but not in the pixels that `keep` tells.
    fn emit_plan(
        &mut self,
        demand: &Demand,
        plan: &Plan,
        merges: &mut [Merge],
        targets: &[usize],
        mut keep: Option<Others>,
    ) -> Result<()> {
        let cond = demand.conditions[plan.condition];
        let terms = [0, 1].map(|side| (1 as Terms) << (2 * plan.condition + side));
        let together =
            demand.crossing & (terms[0] | terms[1]) != 0 && !demand.fixed[plan.condition];
        let outputs = self.outputs(demand, plan, merges, targets);
        let reserved_mask = self.reserved_mask;

        // Arms without a block. The block of the other arm writes over them.
        let inside: Vec<_> = merges
            .iter()
            .map(|merge| self.arms_inside(demand, plan, merge.node))
            .collect();
        for (merge, inside) in merges.iter_mut().zip(&inside) {
            let arms = self.arms(merge.node);
            for side in (0..2).filter(|&side| !inside[side]) {
                let arm = arms[side];
                if merge.reg.is_none()
                    && self.rem_uses[arm] > 1
                    && self.node_reg[arm].is_some()
                    && !self.has_home(arm)
                    && self.is_last(demand, plan, arm, 1 - side, &[])
                {
                    // The block of the other side reads it and writes over it.
                    merge.reg = self.node_reg[arm];
                    merge.old = Some(arm);
                    self.reserved_mask |= merge.reg.map_or(0, |reg| 1 << reg);
                } else {
                    self.write_arm(arm, merge, keep)?;
                }
            }
        }

        // Pixels that jump have the values from before in the same places.
        if matches!(self.spilling, Spilling::Always { .. }) {
            let mut needed = vec![false; self.shader.nodes.len()];
            needed[cond] = true;
            for (i, place) in plan.places.iter().enumerate() {
                if matches!(place, Place::Inside(_)) {
                    demand.for_each_source(self.shader, i, |s| needed[s] = true);
                }
            }
            self.make_room(kept(merges), |node| needed[node])?;
        }

        let own_one = together && self.keep_one(merges)?;
        let (middle, end) = (self.alloc_label(), self.alloc_label());
        // The selections do not read the condition any more.
        let mut uses = if self.is_remat(self.shader.nodes[cond]) {
            0
        } else {
            merges.len() as u32
        };
        let mut tests = [None; 2];
        // Where no pixel wants the first block, none is added to `keep`. So
        // that block can do it, in the same register.
        let grows = keep.filter(|keep| together && keep.temporary && plan.sides == [true; 2]);
        if together {
            let last = usize::from(plan.sides[1] && grows.is_none());
            for side in (0..=last).filter(|&side| plan.sides[side]) {
                let last = side == last && grows.is_none();
                tests[side] = Some(self.other_pixels(cond, side, keep, last)?);
            }
            tests[1] = tests[1].or(grows);
            keep = None;
            uses = self.release_condition(cond, uses, &mut tests);
        } else if let Some(others) = keep
            && merges.len() > 1
            && outputs.iter().all(|list| list.is_empty())
        {
            // Without the pixels that want something else, the blocks can
            // write the registers directly.
            self.jump(
                Op::BranchIfZero {
                    cond: others.reg,
                    invert: true,
                    target: end,
                },
                kept(merges),
            )?;
            self.give_back(others);
            keep = None;
        }
        for side in (0..2).filter(|&side| plan.sides[side]) {
            let first = side == 0 && plan.sides[1];
            let behind = if first { middle } else { end };
            if let Some(others) = tests[side] {
                let growing = grows.filter(|_| first).map_or(0, |keep| 1 << keep.reg);
                self.jump(
                    Op::BranchIfAll {
                        cond: others.reg,
                        target: behind,
                    },
                    kept(merges) | growing,
                )?;
            } else if first || !plan.sides[0] || !plan.sides[1] {
                self.emit_test(cond, side == 0, behind, kept(merges))?;
                uses = self.release_condition(cond, uses, &mut tests);
            }
            if side == 1 && plan.sides[0] {
                self.emit(Op::Label(middle))?;
            }

            let (held, sure) = (self.held, self.sure);
            self.held |= terms[side];
            if !together {
                self.sure |= terms[side];
            }
            self.enter_block();
            let mut arms: Vec<_> = merges
                .iter_mut()
                .zip(&inside)
                .filter(|(_, inside)| inside[side])
                .map(|(merge, _)| Merge {
                    node: self.arms(merge.node)[side],
                    reg: merge.reg,
                    place: merge.place,
                    old: merge.old.take(),
                })
                .collect();
            let last = !first || together && grows.is_none();
            let own = tests[side].or(keep).map(|others| Others {
                temporary: others.temporary && last,
                ..others
            });
            self.emit_arms(demand, &mut arms, &outputs[side], own)?;
            if let (true, Some(keep), Some(others)) = (first, grows, tests[side]) {
                let one = self.alloc_temp(1 << others.reg, self.shader.lines[cond])?;
                self.emit(Op::Literal {
                    dst: one,
                    bits: 1f32.to_bits(),
                })?;
                self.emit(Op::Arithmetic {
                    dst: keep.reg,
                    op: Alu::Pick {
                        cond: others.reg,
                        yes: keep.reg,
                        no: one,
                    },
                })?;
                self.free_temp(one);
                self.give_back(others);
            }
            let mut arms = arms.into_iter();
            for (merge, inside) in merges.iter_mut().zip(&inside) {
                if inside[side] {
                    merge.reg = arms.next().and_then(|arm| arm.reg);
                }
            }
            self.flush_mat_base_cache();
            self.leave_refilled();
            if first {
                self.make_room(kept(merges), |_| false)?;
            }
            self.end_block();
            (self.held, self.sure) = (held, sure);
            // A pixel alone does not need the other block then.
            if first && !together {
                self.jump(Op::Jump { target: end }, kept(merges))?;
            }
        }
        self.emit(Op::Label(end))?;
        self.reserved_mask = reserved_mask;
        if let Some(one) = self.one.take_if(|_| own_one) {
            self.free_temp(one);
        }
        for _ in 0..uses {
            self.dec_use(cond);
        }
        Ok(())
    }

    /// Whether a condition compares with a number that is a constant of its
    /// instruction.
    fn has_constant(&self, cond: usize) -> bool {
        let number =
            |node: usize| matches!(self.shader.nodes[node], Expr::Literal(_, bits) if bits != 0);
        matches!(self.shader.nodes[cond], Expr::FCompare(_, a, b) if number(a) || number(b))
    }

    /// Have 1.0 in a register if many conditions follow each other. A tuple has two
    /// constants. If a test needs one of them only, the jump fits in with its
    /// distance. Tells whether there was no such register before.
    fn keep_one(&mut self, merges: &[Merge]) -> Result<bool> {
        const MANY: usize = 3;
        const FREE: usize = 10;
        let Some(first) = merges.first().filter(|_| self.one.is_none()) else {
            return Ok(false);
        };
        let nodes = &self.shader.nodes;
        let chain = std::iter::successors(Some(first.node), |&node| match nodes[node] {
            Expr::FSelect { no, .. } => Some(no),
            _ => None,
        });
        let tests = chain.filter(
            |&node| matches!(nodes[node], Expr::FSelect { cond, .. } if self.has_constant(cond)),
        );
        let tests = tests.count();
        let free =
            |&&r: &&u8| self.reserved_mask >> r & 1 == 0 && self.owner[usize::from(r)].is_none();
        if tests < MANY || self.pool().iter().filter(free).count() < FREE {
            return Ok(false);
        }
        let one = self.alloc_temp(0, self.shader.lines[first.node])?;
        self.emit(Op::Literal {
            dst: one,
            bits: 1f32.to_bits(),
        })?;
        self.one = Some(one);
        Ok(true)
    }

    /// Give the register of a condition back after its tests, if `uses` are
    /// the last that wait for it. Returns those that still need it.
    fn release_condition(
        &mut self,
        cond: usize,
        uses: u32,
        tests: &mut [Option<Others>; 2],
    ) -> u32 {
        // A loop in one of the blocks has to test it again.
        if uses == 0 || self.rem_uses[cond] != uses || !self.shader.general_loops.is_empty() {
            return uses;
        }
        let reg = self.node_reg[cond];
        self.drop_value(cond);
        // It can be a test itself.
        for others in tests.iter_mut().flatten() {
            if Some(others.reg) == reg {
                others.temporary = true;
                self.owner[usize::from(others.reg)] = Some(TEMP_SENTINEL);
            }
        }
        0
    }

    fn give_back(&mut self, others: Others) {
        if others.temporary {
            self.free_temp(others.reg);
        }
    }

    /// What the code behind the blocks reads of them, besides `merges`.
    fn outputs(
        &self,
        demand: &Demand,
        plan: &Plan,
        merges: &[Merge],
        targets: &[usize],
    ) -> [Vec<usize>; 2] {
        let mut outputs = [Vec::new(), Vec::new()];
        let mut read = |s: usize| {
            if let Place::Inside(side) = plan.places[s] {
                outputs[side].push(s);
            }
        };
        for (i, &place) in plan.places.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && !self.has_value(i)
                && demand.bodies[i] & !self.open_loops == 0
                && !merges.iter().any(|merge| merge.node == i)
            {
                demand.for_each_source(self.shader, i, |s| {
                    if plan.places[s] != place {
                        read(s);
                    }
                });
            }
        }
        targets.iter().for_each(|&t| read(t));
        for list in &mut outputs {
            list.sort_unstable();
            list.dedup();
        }
        outputs
    }

    /// Emit one block: the values of `arms`, and `outputs`. Gives the register
    /// in `keep` back.
    fn emit_arms(
        &mut self,
        demand: &Demand,
        arms: &mut [Merge],
        outputs: &[usize],
        keep: Option<Others>,
    ) -> Result<()> {
        if let Some(plan) = self.ladder(demand, arms, outputs) {
            // The arms of the next condition write the same registers.
            let mut inputs = self.inputs(demand, &plan);
            for arm in arms.iter() {
                let inside = self.arms_inside(demand, &plan, arm.node);
                let known = self.arms(arm.node);
                inputs.extend((0..2).filter(|&side| !inside[side]).map(|side| known[side]));
            }
            self.eval_phase(&inputs)?;
            self.emit_plan(demand, &plan, arms, outputs, keep)?;
            for arm in arms {
                self.rem_uses[arm.node] = 0;
            }
            return self.eval_phase(outputs);
        }
        let nodes: Vec<_> = arms.iter().map(|arm| arm.node).collect();
        let regs: Vec<_> = arms.iter().map_while(|arm| arm.reg.or(arm.place)).collect();
        // The first values can go to the other pixels as well.
        let first = arms.iter().all(|arm| arm.reg.is_none());
        if (keep.is_none() || first)
            && outputs.is_empty()
            && !arms.is_empty()
            && regs.len() == arms.len()
        {
            // Until then the block can use the registers for anything, best
            // for the values themselves.
            for (arm, &reg) in arms.iter().zip(&regs) {
                if arm.old.is_none() {
                    self.owner[usize::from(reg)] = None;
                }
            }
            let place = self.lookup_of_arms(arms);
            let outer = std::mem::replace(&mut self.arm_quad, place);
            self.eval_phase(&nodes)?;
            self.arm_quad = outer;
            self.take_over(arms)?;
            let line = self.shader.lines[nodes[0]];
            for (arm, &reg) in arms.iter().zip(&regs) {
                if arm.old.is_some() {
                    continue;
                }
                match self.owner[usize::from(reg)] {
                    Some(node) if nodes.contains(&node) => {}
                    Some(node) if node != TEMP_SENTINEL && self.has_home(node) => {
                        self.free_node(node);
                    }
                    Some(_) => return Err(error(line, "register in use by code after a block")),
                    None => {}
                }
            }
            self.move_nodes_to_regs(&nodes, &regs, line)?;
            nodes.iter().for_each(|&node| self.release(node));
            for (arm, reg) in arms.iter_mut().zip(regs) {
                self.owner[usize::from(reg)] = Some(TEMP_SENTINEL);
                arm.reg = Some(reg);
            }
            if let Some(others) = keep {
                self.give_back(others);
            }
            return Ok(());
        }
        let mut targets = nodes;
        targets.extend(outputs);
        self.eval_phase(&targets)?;
        self.take_over(arms)?;
        for arm in arms {
            self.write_arm(arm.node, arm, keep)?;
        }
        if let Some(others) = keep {
            self.give_back(others);
        }
        Ok(())
    }

    /// Let the selections have the registers of their old values.
    fn take_over(&mut self, arms: &[Merge]) -> Result<()> {
        for arm in arms {
            if let (Some(old), Some(reg)) = (arm.old, arm.reg) {
                if self.rem_uses[old] != 1 || self.node_reg[old] != Some(reg) {
                    let line = self.shader.lines[old];
                    return Err(error(line, "register in use by code after a block"));
                }
                self.drop_value(old);
                self.owner[usize::from(reg)] = Some(TEMP_SENTINEL);
            }
        }
        Ok(())
    }

    /// The lookup whose result can go to the registers of `arms`, and the
    /// first of the four registers.
    fn lookup_of_arms(&self, arms: &[Merge]) -> Option<(usize, u8)> {
        let mut place = None;
        for arm in arms {
            let Expr::Input(_, slot @ GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END) =
                self.shader.nodes[arm.node]
            else {
                continue;
            };
            let lane = slot - GENERAL_LOOKUP_BASE;
            let reg = arm.reg.or(arm.place)?;
            let own = (usize::from(lane / 4), reg.checked_sub(lane as u8 % 4)?);
            if *place.get_or_insert(own) != own {
                return None;
            }
        }
        place.filter(|(_, base)| self.quad_bases().contains(base))
    }

    /// The blocks of the next condition if all `arms` are selections on it.
    fn ladder(&self, demand: &Demand, arms: &[Merge], outputs: &[usize]) -> Option<Plan> {
        let Expr::FSelect { cond, .. } = self.shader.nodes[arms.first()?.node] else {
            return None;
        };
        let condition = demand.conditions.iter().position(|&c| c == cond)?;
        let on_it = |arm: &Merge| {
            matches!(self.shader.nodes[arm.node], Expr::FSelect { cond: own, .. } if own == cond)
                && !self.has_value(arm.node)
                && self.rem_uses[arm.node] == 1
                && arm.old.is_none()
        };
        if !arms.iter().all(on_it) {
            return None;
        }
        let nodes = arms
            .iter()
            .map(|arm| arm.node)
            .chain(outputs.iter().copied());
        let missing = self.missing(demand, nodes);
        let plan = self.plan(demand, &missing, condition)?;
        let known = |arm: &Merge| {
            let inside = self.arms_inside(demand, &plan, arm.node);
            let arms = self.arms(arm.node);
            inside != [false; 2]
                && (0..2).all(|side| inside[side] || plan.places[arms[side]] == Place::Before)
        };
        arms.iter().all(known).then_some(plan)
    }

    /// Put a value into the register of a selection, but not in pixels that
    /// `keep` tells. They have another arm.
    fn write_arm(&mut self, node: usize, to: &mut Merge, keep: Option<Others>) -> Result<()> {
        let line = self.shader.lines[node];
        let Some(dst) = to.reg else {
            // The others get theirs later, and that writes over this one.
            let own = self.node_reg[node].filter(|_| self.rem_uses[node] == 1);
            to.reg = Some(if let Some(place) = to.place {
                self.move_nodes_to_regs(&[node], &[place], line)?;
                self.release(node);
                place
            } else if let Some(own) = own {
                self.drop_value(node);
                self.owner[usize::from(own)] = Some(TEMP_SENTINEL);
                own
            } else {
                let dst = self.alloc_temp(0, line)?;
                self.move_nodes_to_regs(&[node], &[dst], line)?;
                self.release(node);
                dst
            });
            return Ok(());
        };
        let Some(Others { reg: keep, .. }) = keep else {
            self.move_nodes_to_regs(&[node], &[dst], line)?;
            self.release(node);
            return Ok(());
        };
        let (value, temporary) = self.materialize(node, 1 << dst | 1 << keep)?;
        self.emit(Op::Arithmetic {
            dst,
            op: Alu::Pick {
                cond: keep,
                yes: dst,
                no: value,
            },
        })?;
        if temporary {
            self.free_temp(value);
        }
        self.release(node);
        Ok(())
    }

    fn release(&mut self, node: usize) {
        if !self.is_remat(self.shader.nodes[node]) {
            self.dec_use(node);
        }
    }

    /// The pixels that do not want this side of a condition, and those in
    /// `keep`. Gives the register of `keep` back if this is the `last` test.
    fn other_pixels(
        &mut self,
        cond: usize,
        side: usize,
        keep: Option<Others>,
        last: bool,
    ) -> Result<Others> {
        let line = self.shader.lines[cond];
        let (reg, temporary) = self.materialize(cond, 0)?;
        if side == 1 && keep.is_none() && joint::is_flag(&self.shader.nodes, cond, 8) {
            if temporary || !matches!(self.spilling, Spilling::Always { .. }) {
                return Ok(Others { reg, temporary });
            }
            // The condition can leave its register before the test.
            let dst = self.alloc_temp(1 << reg, line)?;
            self.emit(Op::Move { dst, src: reg })?;
            return Ok(Others {
                reg: dst,
                temporary: true,
            });
        }
        // A selection takes any number above 0 for a condition that holds.
        let pins = 1u64 << reg | keep.map_or(0, |keep| 1 << keep.reg);
        let known = self.one.filter(|_| self.has_constant(cond));
        let one = match known {
            Some(one) => one,
            None => self.alloc_temp(pins, line)?,
        };
        if known.is_none() {
            self.emit(Op::Literal {
                dst: one,
                bits: 1f32.to_bits(),
            })?;
        }
        let rest = if let Some(keep) = keep {
            keep.reg
        } else {
            let zero = self.alloc_temp(pins | 1 << one, line)?;
            self.emit(Op::Literal { dst: zero, bits: 0 })?;
            self.free_temp(zero);
            zero
        };
        // The result can go where one of the operands was.
        if known.is_none() {
            self.free_temp(one);
        }
        if temporary {
            self.free_temp(reg);
        }
        if let Some(keep) = keep.filter(|_| last) {
            self.give_back(keep);
        }
        let dst = self.alloc_temp(0, line)?;
        let [yes, no] = if side == 0 { [rest, one] } else { [one, rest] };
        let op = if joint::is_flag(&self.shader.nodes, cond, 8) {
            Alu::Pick { cond: reg, yes, no }
        } else {
            Alu::FSelect { cond: reg, yes, no }
        };
        self.emit(Op::Arithmetic { dst, op })?;
        Ok(Others {
            reg: dst,
            temporary: true,
        })
    }

    /// Jump to `target` if `cond` is not `wanted`, each pixel for itself.
    pub(super) fn emit_test(
        &mut self,
        cond: usize,
        wanted: bool,
        target: u16,
        kept: u64,
    ) -> Result<()> {
        let others = if joint::is_flag(&self.shader.nodes, cond, 8) {
            let (reg, temporary) = self.materialize(cond, 0)?;
            Others { reg, temporary }
        } else {
            // Not zero where it holds.
            self.other_pixels(cond, 1, None, true)?
        };
        self.jump(
            Op::BranchIfZero {
                cond: others.reg,
                invert: !wanted,
                target,
            },
            kept,
        )?;
        self.give_back(others);
        Ok(())
    }

    /// Emit a jump over a block. Behind it, nothing that the block would have
    /// written has a value but the registers in `_kept`.
    fn jump(&mut self, op: Op, _kept: u64) -> Result<()> {
        #[cfg(test)]
        self.jumps.push((self.ops.len(), _kept));
        self.emit(op)
    }
}

/// The registers of selections that have a value already.
fn kept(merges: &[Merge]) -> u64 {
    let regs = merges.iter().filter_map(|merge| merge.reg);
    regs.fold(0, |mask, reg| mask | 1 << reg)
}
