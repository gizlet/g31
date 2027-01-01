//! Schedule all components of a pure arithmetic vector in SSA order.
//! This keeps loop-carried values near their next uses. Per-lane DFS can
//! keep every iteration of one accumulator until another starts.
use super::*;
mod fold;
mod trig;

/// Whether a value can only be 1.0 or 0.0.
pub(super) fn is_flag(nodes: &[Expr], id: usize, depth: u8) -> bool {
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let both = |a, b| is_flag(nodes, a, depth) && is_flag(nodes, b, depth);
    match nodes[id] {
        Expr::FCompare(..) => true,
        Expr::Literal(_, bits) => bits == 0 || bits == 1f32.to_bits(),
        Expr::FMin(a, b) | Expr::FMax(a, b) | Expr::FMul(a, b) => both(a, b),
        Expr::FSelect { yes, no, .. } => both(yes, no),
        Expr::FSub(one, a) => {
            matches!(nodes[one], Expr::Literal(_, bits) if bits == 1f32.to_bits())
                && is_flag(nodes, a, depth)
        }
        _ => false,
    }
}

/// An instruction that computes the node `id` from the registers of its sources.
pub(super) fn instruction(
    nodes: &[Expr],
    id: usize,
    r: impl Fn(usize) -> u8,
    line: usize,
) -> Result<Alu> {
    let op = arithmetic(nodes[id], r, line)?;
    Ok(match (nodes[id], op) {
        (Expr::FSelect { cond: test, .. }, Alu::FSelect { cond, yes, no })
            if is_flag(nodes, test, 6) =>
        {
            Alu::Pick { cond, yes, no }
        }
        _ => op,
    })
}

pub(super) fn arithmetic(e: Expr, r: impl Fn(usize) -> u8, line: usize) -> Result<Alu> {
    Ok(match e {
        Expr::IAdd(x, y) | Expr::SAdd(x, y) => Alu::Add(r(x), r(y)),
        Expr::ISub(x, y) | Expr::SSub(x, y) => Alu::Sub(r(x), r(y)),
        Expr::IMul(x, y) | Expr::SMul(x, y) => Alu::Mul(r(x), r(y)),
        Expr::Bitwise(op, x, y) => Alu::Bitwise {
            op,
            left: r(x),
            right: r(y),
        },
        Expr::IntegerToFloat { input, signed } => Alu::IntegerToFloat {
            src: r(input),
            signed,
        },
        Expr::FloatToInt { input, signed } => Alu::FloatToInt {
            src: r(input),
            signed,
        },
        Expr::FloatToIntNearest(x) => Alu::FloatToIntNearest(r(x)),
        Expr::FExp { fixed, scaled } => Alu::FExp {
            fixed: r(fixed),
            scaled: r(scaled),
        },
        Expr::FrexpeLog(x) => Alu::FrexpeLog(r(x)),
        Expr::FAddLScale(a, b) => Alu::FAddLScale(r(a), r(b)),
        Expr::FLogD(x) => Alu::FLogD(r(x)),
        Expr::FAbs(x) => Alu::FAbs(r(x)),
        Expr::Bits(bits, x) => Alu::Bits(bits, r(x)),
        Expr::Scale(x, exponent) => Alu::Scale {
            src: r(x),
            exponent: r(exponent),
        },
        Expr::FCompare(cmp, x, y) => Alu::FCompare(cmp, r(x), r(y)),
        Expr::FSelect { cond, yes, no } => Alu::FSelect {
            cond: r(cond),
            yes: r(yes),
            no: r(no),
        },
        Expr::ClampIndex { input, limit } => Alu::ClampIndex {
            src: r(input),
            limit,
        },
        Expr::FAdd(x, y) => Alu::FAdd(r(x), r(y)),
        Expr::FSub(x, y) => Alu::FSub(r(x), r(y)),
        Expr::FMul(x, y) => Alu::FMul(r(x), r(y)),
        Expr::Reciprocal(x) => Alu::Reciprocal(r(x)),
        Expr::ReciprocalSqrt(x) => Alu::ReciprocalSqrt(r(x)),
        Expr::Floor(x) => Alu::Floor(r(x)),
        Expr::RoundEven(x) => Alu::RoundEven(r(x)),
        Expr::SinTable(x) => Alu::SinTable(r(x)),
        Expr::CosTable(x) => Alu::CosTable(r(x)),
        Expr::FMin(x, y) => Alu::FMin(r(x), r(y)),
        Expr::FMax(x, y) => Alu::FMax(r(x), r(y)),
        Expr::Fma(x, y, z) => Alu::Fma(r(x), r(y), r(z)),
        Expr::LaneId => Alu::LaneId,
        Expr::ClperOld(data, lane) => Alu::ClperOld {
            data: r(data),
            lane: r(lane),
        },
        _ => return Err(error(line, "invalid graphics instruction type")),
    })
}

fn allocate(free: &mut u16, line: usize) -> Result<u8> {
    if *free == 0 {
        return Err(error(
            line,
            "register pressure exceeds vector graphics limit",
        ));
    }
    let reg = free.trailing_zeros() as u8;
    *free &= !(1 << reg);
    Ok(reg)
}

fn reload(e: Expr) -> bool {
    matches!(e, Expr::Literal(..) | Expr::Input(_, 4..=59 | 80..=95))
}

// Place two fresh literal words together before scalar rematerialization
// interns either elsewhere. Never insert padding or move an existing slot.
fn reserve_pair(slots: &mut Vec<Push>, factor: Expr, bias: Expr) {
    use crate::Type::F32;
    if let (Expr::Literal(F32, x), Expr::Literal(F32, y)) = (factor, bias)
        && x != y
        && slots.len() < 64
        && slots.len().is_multiple_of(2)
        && !slots.contains(&Push::Literal(x))
        && !slots.contains(&Push::Literal(y))
    {
        slots.extend([Push::Literal(x), Push::Literal(y)]);
    }
}

// Only remove the loads emitted for this exact node. Register allocation
// and the lifetime of every persistent source have already been decided.
fn paired(dst: u8, op: Alu, loads: &[Op], slots: &[Push]) -> Option<Op> {
    let Alu::Fma(src, factor, bias) = op else {
        return None;
    };
    let [Op::Push { dst: x, word: lo }, Op::Push { dst: y, word: hi }] = *loads else {
        return None;
    };
    (src != factor
        && src != bias
        && factor != bias
        && [x, y] == [factor, bias]
        && lo.is_multiple_of(2)
        && hi == lo + 1
        && matches!(
            slots.get(usize::from(lo)..=usize::from(hi)),
            Some([Push::Literal(_), Push::Literal(_)])
        ))
    .then_some(Op::FmaPair {
        dst,
        src,
        pair: lo / 2,
    })
}

fn literal_pair(dst: u8, op: Alu, loads: &[Op], slots: &[Push]) -> Option<Op> {
    let Alu::Fma(src, mul, add) = op else {
        return None;
    };
    let [x, y] = *loads else { return None };
    if src == mul || src == add || mul == add || !(x.is_extended() || y.is_extended()) {
        return None;
    }
    let word = |load, lane| match load {
        Op::Literal { dst, bits } if dst == lane => Some(bits),
        Op::Push { dst, word } if dst == lane => match *slots.get(usize::from(word))? {
            Push::Literal(bits) => Some(bits),
            _ => None,
        },
        _ => None,
    };
    Some(Op::FmaLiterals {
        dst,
        src,
        mul: word(x, mul)?,
        add: word(y, add)?,
    })
}

/// Each pure node can use the first identical ordered expression that
/// dominates it. Expr equality includes the type, literal bits and every
/// source in order. Do not fold, commute or contract float operations.
fn representatives(nodes: &[Expr]) -> Option<Vec<usize>> {
    let mut map = reserve(nodes.len()).ok()?;
    let mut seen = std::collections::HashMap::new();
    seen.try_reserve(nodes.len()).ok()?;
    for (i, &expr) in nodes.iter().enumerate() {
        if expr.sources().any(|s| s >= i) {
            return None;
        }
        let key = expr.remap(&map);
        map.push(*seen.entry(key).or_insert(i));
    }
    (seen.len() != nodes.len()).then_some(map)
}

impl Emitter<'_> {
    fn ensure(
        &mut self,
        id: usize,
        regs: &mut [u8],
        free: &mut u16,
        resident: &mut Option<u8>,
        constants: Option<&[Option<u32>]>,
    ) -> Result<()> {
        if regs[id] != u8::MAX {
            return Ok(());
        }
        let line = self.shader.lines[id];
        let dst = allocate(free, line)?;
        if let Some(bits) = constants.and_then(|v| v[id]) {
            // Preserve the complete push layout from the validated link.
            // Unrepresented constants travel in the clause itself.
            let op = self
                .slots
                .iter()
                .position(|p| *p == Push::Literal(bits))
                .map_or(Op::Literal { dst, bits }, |word| Op::Push {
                    dst,
                    word: word as u8,
                });
            self.emit(op)?;
            regs[id] = dst;
            return Ok(());
        }
        match self.shader.nodes[id] {
            Expr::Literal(_, bits) => {
                let op = self.literal(dst, bits, line)?;
                self.emit(op)?;
            }
            Expr::Input(_, slot @ 4..=59) => self.emit(Op::Push {
                dst,
                word: self.uniform_map[usize::from(slot - 4)],
            })?,
            Expr::Input(_, slot @ 80..=95) if resident.is_some() => {
                // Only LD_ATTR writes r8..11 while computing mesh outputs.
                let index = (slot - super::super::ATTRIBUTE_BASE) / 4;
                let index = index as u8;
                let fresh = resident.replace(index) != Some(index);
                if fresh {
                    self.emit(Op::AttributeAt(index))?;
                }
                self.emit(Op::Move {
                    dst,
                    src: 8 + (slot % 4) as u8,
                })?;
            }
            Expr::Input(_, _) if self.shader.stage == Stage::Vertex => {
                // Attribute loads may replace r8..11. They cannot touch
                // this schedule's live temporaries outside that bank.
                self.scalar_with(id, dst, 0)?;
            }
            _ => return Err(error(line, "unsupported vector shader input")),
        }
        regs[id] = dst;
        Ok(())
    }

    /// Reuse the validated push image and the exact projection tail.
    /// Input slots for block loads and dynamic tables are not unique IDs.
    pub(super) fn compact_mesh(&mut self, mut value: Value) {
        let s = self.shader;
        if s.point_size.is_some()
            || value.len != 4
            || s.main.len != 4
            || s.nodes
                .iter()
                .any(|e| matches!(e, Expr::Input(_, i) if !matches!(i, 4..=59 | 80..=95)))
        {
            return;
        }
        let Ok(ops) = reserve(4096) else { return };
        let old = std::mem::replace(&mut self.instructions, ops);
        let words = self.slots.len();
        let raw = self.cuts.position_raw;
        value.idx[4..8].copy_from_slice(&s.main.idx[..4]);
        value.len = 8;
        let map = representatives(&s.nodes);
        let slots_ok = |len: usize| {
            if s.fast_opt { len <= 64 } else { len == words }
        };
        if self.schedule(value, map.as_deref(), None, false).is_err()
            || self.instructions.len() >= raw
            || !slots_ok(self.slots.len())
        {
            self.instructions = old;
            self.slots.truncate(words);
            return;
        }
        self.cuts.position_raw = self.instructions.len();
        self.instructions.extend_from_slice(&old[raw..]);
    }

    /// Split a four-attribute mesh vertex shader into separate Bifrost v7 IDVS
    /// Position VS (writes `gl_Position` via preloaded `r58..r59` `ST_CVT`) and
    /// Varying VS (secondary shader, writes `varying 1` only for visible verts).
    /// Both share `self.slots` so primary and secondary RSD FAU preloads match.
    pub(super) fn idvs_split(&mut self, varying: Value) -> Option<(Vec<Op>, Vec<Op>)> {
        let s = self.shader;
        if !s.fast_opt
            || s.stage != Stage::Vertex
            || s.language == Language::Spirv
            || s.attributes.is_empty()
            || s.point_size.is_some()
            || varying.len != 4
            || s.main.len != 4
            || s.nodes
                .iter()
                .any(|e| matches!(e, Expr::Input(_, i) if !matches!(i, 4..=59 | 80..=95)))
        {
            return None;
        }
        let saved_ops = std::mem::take(&mut self.instructions);
        let saved_slots = self.slots.len();
        let map = representatives(&s.nodes);

        // Position VS: compute only gl_Position; never touch r56..r59 (r58..r59 hold pos addr).
        let pos_ok = self
            .schedule_inner(
                s.main.clone(),
                map.as_deref(),
                None,
                true,
                &[],
                Some(&[48, 52, 8]),
            )
            .is_ok();
        let mut pos_ops = std::mem::take(&mut self.instructions);
        if !pos_ok {
            self.instructions = saved_ops;
            self.slots.truncate(saved_slots);
            return None;
        }
        let perspective = s.nodes[s.main.idx[3]] != Expr::Literal(crate::Type::F32, 1f32.to_bits());
        if perspective {
            pos_ops.push(Op::Arithmetic {
                dst: 3,
                op: Alu::Reciprocal(3),
            });
            for (bound, op) in [(-32768f32, Alu::FMax(3, 4)), (32768f32, Alu::FMin(3, 4))] {
                let bits = bound.to_bits();
                let word =
                    if let Some(idx) = self.slots.iter().position(|p| *p == Push::Literal(bits)) {
                        idx as u8
                    } else {
                        if self.slots.len() >= 64 {
                            self.instructions = saved_ops;
                            self.slots.truncate(saved_slots);
                            return None;
                        }
                        let idx = self.slots.len() as u8;
                        self.slots.push(Push::Literal(bits));
                        idx
                    };
                pos_ops.extend([Op::Push { dst: 4, word }, Op::Arithmetic { dst: 3, op }]);
            }
            for axis in 0..3 {
                pos_ops.push(Op::Arithmetic {
                    dst: axis,
                    op: Alu::FMul(axis, 3),
                });
            }
        }
        for axis in 0..3 {
            pos_ops.push(Op::Viewport(axis));
        }
        // SNAP4 + RegisterFormat::F32 conversion descriptor for IDVS position store.
        pos_ops.push(Op::Literal {
            dst: 4,
            bits: 0x0105_e000,
        });
        pos_ops.push(Op::StoreIdvsPosition);

        // Varying VS (secondary shader): compute only varying 1; r58..r59 are free here.
        let var_ok = self
            .schedule_inner(
                varying,
                map.as_deref(),
                None,
                true,
                &[],
                Some(&[48, 52, 56, 8]),
            )
            .is_ok();
        let mut var_ops = std::mem::take(&mut self.instructions);
        self.instructions = saved_ops;
        if !var_ok || self.slots.len() > 64 {
            self.slots.truncate(saved_slots);
            return None;
        }
        var_ops.extend([Op::VaryingAddress(1), Op::StoreVarying]);
        Some((pos_ops, var_ops))
    }

    pub(super) fn pack_joint(&mut self, value: Value) -> Result<()> {
        let s = self.shader;
        if s.fast_opt {
            let start = self.instructions.len();
            let words = self.slots.len();
            let map = representatives(&s.nodes);
            let embedded = s.stage == Stage::Fragment;
            if self
                .schedule_with_aliases(value.clone(), map.as_deref(), None, embedded, &[])
                .is_ok()
            {
                return Ok(());
            }
            self.instructions.truncate(start);
            self.slots.truncate(words);
        }
        let start = self.instructions.len();
        self.pack_baseline(value.clone())?;
        let s = self.shader;
        if s.stage != Stage::Fragment
            || !s.fragment_alu.const_fold
            || s.outputs.entries.len() != 1
            || s.outputs.builtin.is_some()
            || !s.discards.is_empty()
            || s.sampler.is_some()
            || s.clip_count != 0
        {
            return Ok(());
        }
        let Some(table) = &s.trig else { return Ok(()) };
        let map = representatives(&s.nodes);
        let Some(cuts) = fold::measured(&s.nodes, map.as_deref(), table) else {
            return Ok(());
        };
        let Ok(mut candidate) = reserve(4096) else {
            return Ok(());
        };
        candidate.extend_from_slice(&self.instructions[..start]);
        let mut old = std::mem::replace(&mut self.instructions, candidate);
        let words = self.slots.len();
        if self
            .schedule(value.clone(), map.as_deref(), Some(&cuts), true)
            .is_err()
            || self.slots.len() != words
            || self.instructions.len()
                + self.instructions.iter().filter(|v| v.is_extended()).count()
                >= old.len()
        {
            self.instructions = old;
            self.slots.truncate(words);
        } else if s.fragment_alu.trig_share
            && let Some(aliases) = map
                .as_deref()
                .and_then(|m| trig::aliases(&s.nodes, m, &cuts))
        {
            // Reuse the discarded buffer. Keep the measured program if
            // a longer live range would spill or change its push image.
            old.truncate(start);
            std::mem::swap(&mut self.instructions, &mut old);
            let scheduled =
                self.schedule_with_aliases(value, map.as_deref(), Some(&cuts), true, &aliases);
            let size = |ops: &[Op]| ops.len() + ops.iter().filter(|op| op.is_extended()).count();
            if scheduled.is_err()
                || self.slots.len() != words
                || size(&self.instructions) >= size(&old)
            {
                self.instructions = old;
                self.slots.truncate(words);
            }
        }
        Ok(())
    }

    fn pack_baseline(&mut self, value: Value) -> Result<()> {
        if self.shader.stage == Stage::Fragment {
            let map = representatives(&self.shader.nodes);
            // Sharing values can extend live ranges. If that exhausts
            // registers, discard the partial schedule and keep the original.
            let start = self.instructions.len();
            let words = self.slots.len();
            if self.shader.fragment_alu.const_fold
                && self.shader.outputs.entries.len() == 1
                && self.shader.outputs.builtin.is_none()
                && let Some(cuts) = fold::plan(
                    &self.shader.nodes,
                    map.as_deref(),
                    &value.idx[..value.len],
                    &self.slots,
                )
            {
                // Keep the baseline's error boundary. Different literal
                // pairings can also undo forwarding, so require a net win.
                let baseline = self
                    .schedule(value.clone(), map.as_deref(), None, false)
                    .is_ok();
                let limit = self.instructions.len();
                self.instructions.truncate(start);
                self.slots.truncate(words);
                if baseline
                    && self
                        .schedule(value.clone(), map.as_deref(), Some(&cuts), false)
                        .is_ok()
                    && self.instructions.len() < limit
                {
                    return Ok(());
                }
                self.instructions.truncate(start);
                self.slots.truncate(words);
            }
            if let Some(map) = map {
                if self
                    .schedule(value.clone(), Some(&map), None, false)
                    .is_ok()
                {
                    return Ok(());
                }
                self.instructions.truncate(start);
                self.slots.truncate(words);
            }
        }
        self.schedule(value, None, None, false)
    }

    fn schedule(
        &mut self,
        value: Value,
        map: Option<&[usize]>,
        cuts: Option<&[Option<u32>]>,
        embedded: bool,
    ) -> Result<()> {
        self.schedule_with_aliases(value, map, cuts, embedded, &[])
    }

    fn schedule_with_aliases(
        &mut self,
        value: Value,
        map: Option<&[usize]>,
        cuts: Option<&[Option<u32>]>,
        embedded: bool,
        aliases: &[Option<usize>],
    ) -> Result<()> {
        self.schedule_inner(value, map, cuts, embedded, aliases, None)
    }

    fn schedule_inner(
        &mut self,
        mut value: Value,
        map: Option<&[usize]>,
        cuts: Option<&[Option<u32>]>,
        embedded: bool,
        aliases: &[Option<usize>],
        idvs_attr_bases: Option<&[u8]>,
    ) -> Result<()> {
        let constants = if embedded { cuts } else { None };
        let source = self.shader;
        if let Some(map) = map {
            for root in &mut value.idx[..value.len] {
                *root = *map.get(*root).ok_or(error(1, "invalid vector result"))?;
            }
        }
        let roots = &value.idx[..value.len];
        let ordered = source.nodes.iter().enumerate().map(|(i, &node)| {
            let op = map.map_or(node, |m| node.remap(m));
            match (aliases.get(i), op) {
                (Some(Some(previous)), Expr::Fma(_, slope, base)) => {
                    Expr::Fma(*previous, slope, base)
                }
                _ => op,
            }
        });
        let vertex = source.stage == Stage::Vertex;
        let mesh = (source.mesh_alu || (source.fast_opt && vertex)) && roots.len() == 8;
        let fau_pairs = source.fragment_alu.fau_pairs || source.fast_opt;
        let dual_alu = source.fragment_alu.dual_alu && !source.fast_opt;
        let uniform_alu = source.fragment_alu.uniform_alu && !source.fast_opt;
        let mut resident = mesh.then_some(u8::MAX);
        if roots.is_empty() || (roots.len() > 4 && !mesh) {
            return Err(error(1, "expected a pure arithmetic vector"));
        }
        let mut free = if vertex { 0xf0ffu16 } else { u16::MAX };
        let mut uses = reserve(source.nodes.len()).map_err(|_| error(1, "out of memory"))?;
        let mut regs = reserve(source.nodes.len()).map_err(|_| error(1, "out of memory"))?;
        uses.resize(source.nodes.len(), 0u16);
        regs.resize(source.nodes.len(), u8::MAX);
        for &root in roots {
            uses[root] += 1;
        }
        let mut fixed = 0u16;
        for (i, node) in ordered.clone().enumerate().rev() {
            if uses[i] == 0 || cuts.is_some_and(|cuts| cuts[i].is_some()) {
                continue;
            }
            if let Expr::Input(_, slot @ (0..4 | COLOR_INPUT..=65)) = node {
                let r = if slot < 4 {
                    8 + slot as u8
                } else if slot >= POINT_INPUT {
                    12 + (slot - POINT_INPUT) as u8
                } else {
                    12 + (slot - COLOR_INPUT) as u8
                };
                if fixed & (1 << r) != 0 {
                    return Err(error(source.lines[i], "duplicate vector input"));
                }
                fixed |= 1 << r;
                free &= !(1 << r);
                regs[i] = r;
            } else if !source.fast_opt
                && fau_pairs
                && let Expr::Fma(_, y, z) = node
            {
                reserve_pair(&mut self.slots, source.nodes[y], source.nodes[z]);
            } else if !source.fast_opt
                && dual_alu
                && let Some(cuts) = cuts
                && let Expr::FAdd(a, b) | Expr::FSub(a, b) = node
            {
                // A new literal must not split both constants of a
                // potential two-issue multiply and following add.
                for (input, bias) in [(a, b), (b, a)] {
                    if cuts[input].is_none()
                        && let Expr::FMul(x, y) = source.nodes[input]
                    {
                        reserve_pair(&mut self.slots, source.nodes[x], source.nodes[bias]);
                        reserve_pair(&mut self.slots, source.nodes[y], source.nodes[bias]);
                    }
                }
            }
            for s in node.sources() {
                uses[s] += 1;
            }
        }
        if source.fast_opt && self.slots.len() < 64 {
            // Prioritize repeated FMA literal pairs and hot single literals in the
            // 64-word FAU bank so hot loop constants never spill to embedded quadwords.
            let mut pair_counts: Vec<((u32, u32), u16)> = Vec::new();
            let mut single_counts: Vec<(u32, u16)> = Vec::new();
            for (i, node) in ordered.clone().enumerate() {
                if uses[i] == 0 {
                    continue;
                }
                if let Expr::Fma(_, y, z) = node
                    && let (Expr::Literal(crate::Type::F32, a), Expr::Literal(crate::Type::F32, b)) =
                        (source.nodes[y], source.nodes[z])
                    && a != b
                {
                    if let Some((_, c)) = pair_counts.iter_mut().find(|(p, _)| *p == (a, b)) {
                        *c = c.saturating_add(1);
                    } else {
                        pair_counts.push(((a, b), 1));
                    }
                } else if let Expr::Literal(crate::Type::F32, bits) = node {
                    if let Some((_, c)) = single_counts.iter_mut().find(|(b, _)| *b == bits) {
                        *c = c.saturating_add(uses[i]);
                    } else {
                        single_counts.push((bits, uses[i]));
                    }
                }
            }
            pair_counts.sort_by_key(|a| std::cmp::Reverse(a.1));
            single_counts.sort_by_key(|a| std::cmp::Reverse(a.1));
            // Reserve hot pairs (count >= 2) first, aligning an odd FAU count with a hot single literal.
            for &((a, b), count) in &pair_counts {
                if count < 2 {
                    break;
                }
                if self.slots.contains(&Push::Literal(a)) || self.slots.contains(&Push::Literal(b))
                {
                    continue;
                }
                if !self.slots.len().is_multiple_of(2)
                    && self.slots.len() + 3 <= 64
                    && let Some(&(sbits, _)) = single_counts.iter().find(|&&(bits, _)| {
                        bits != a && bits != b && !self.slots.contains(&Push::Literal(bits))
                    })
                {
                    self.slots.push(Push::Literal(sbits));
                }
                reserve_pair(
                    &mut self.slots,
                    Expr::Literal(crate::Type::F32, a),
                    Expr::Literal(crate::Type::F32, b),
                );
            }
            // Reserve remaining hot single literals (uses >= 2) so they don't spill.
            for &(bits, count) in &single_counts {
                if count < 2 || self.slots.len() >= 64 {
                    break;
                }
                if !self.slots.contains(&Push::Literal(bits)) {
                    self.slots.push(Push::Literal(bits));
                }
            }
            // Finally reserve single-use FMA literal pairs while FAU slots remain.
            for &((a, b), count) in &pair_counts {
                if count >= 2 || self.slots.len() + 2 > 64 {
                    continue;
                }
                reserve_pair(
                    &mut self.slots,
                    Expr::Literal(crate::Type::F32, a),
                    Expr::Literal(crate::Type::F32, b),
                );
            }
        }
        // Preload each used mesh vertex attribute once into the Bifrost v7
        // 32-per-thread split register banks (`r48..r59` + `r8..r11`) in
        // first-use order so the DAG scheduler pipelines all LD_ATTR_IMM
        // loads across distinct scoreboard slots with zero reloads.
        // (`r16..r47` do not exist in `32 Per Thread` mode; `r61..r62` hold IDs.)
        const ATTR_BASE: [u8; 4] = [48, 52, 56, 8];
        let preloaded_attrs = idvs_attr_bases.is_some()
            || (mesh
                && source.fast_opt
                && !roots
                    .iter()
                    .any(|&r| matches!(source.nodes[r], Expr::Input(_, 92..=95))));
        if preloaded_attrs {
            let mut attr_order = [u8::MAX; 4];
            let mut n_attrs = 0usize;
            let mut record_attr = |slot: u16| {
                let idx = (slot - super::super::ATTRIBUTE_BASE) / 4;
                let idx = idx as u8;
                if !attr_order[..n_attrs].contains(&idx) {
                    attr_order[n_attrs] = idx;
                    n_attrs += 1;
                }
            };
            for (i, node) in ordered.clone().enumerate() {
                if uses[i] == 0 || matches!(node, Expr::Input(..) | Expr::Literal(..)) {
                    continue;
                }
                for s in node.sources() {
                    if let Expr::Input(_, slot @ 80..=95) = source.nodes[s] {
                        record_attr(slot);
                    }
                }
            }
            for (i, node) in ordered.clone().enumerate() {
                if uses[i] == 0 {
                    continue;
                }
                if let Expr::Input(_, slot @ 80..=95) = node {
                    record_attr(slot);
                }
            }
            let mut base_for_attr = ATTR_BASE;
            if let Some(bases) = idvs_attr_bases {
                if n_attrs > bases.len() {
                    return Err(error(
                        1,
                        "IDVS attribute preload exceeds safe register banks",
                    ));
                }
                for (pos, &idx) in attr_order[..n_attrs].iter().enumerate() {
                    base_for_attr[usize::from(idx)] = bases[pos];
                }
            }
            for (i, node) in ordered.clone().enumerate() {
                if uses[i] == 0 {
                    continue;
                }
                if let Expr::Input(_, slot @ 80..=95) = node {
                    let idx = (slot - super::super::ATTRIBUTE_BASE) / 4;
                    let lane = (slot - super::super::ATTRIBUTE_BASE) % 4;
                    regs[i] = base_for_attr[usize::from(idx)] + lane as u8;
                }
            }
            for &idx in &attr_order[..n_attrs] {
                self.emit(Op::AttributeInto {
                    index: idx,
                    dst_base: base_for_attr[usize::from(idx)],
                })?;
            }
        }
        // EC0 competes with the one FAU pair per tuple. Reuse at most
        // one uniform across the repeated expressions, without moving
        // work to the CPU or extending the uniform bank.
        let saved = if aliases.is_empty() && !(source.fast_opt && free.count_ones() >= 10) {
            None
        } else {
            source
                .nodes
                .iter()
                .enumerate()
                .filter(|(i, n)| uses[*i] >= 3 && matches!(n, Expr::Input(_, 4..=59)))
                .max_by_key(|(i, _)| uses[*i])
                .map(|(i, _)| i)
        };
        if let Some(id) = saved {
            self.ensure(id, &mut regs, &mut free, &mut resident, constants)?;
        }
        let mut previous = None;
        for (i, node) in ordered.enumerate() {
            if uses[i] == 0 || matches!(node, Expr::Input(..) | Expr::Literal(..)) {
                continue;
            }
            if let Some(word) = cuts.and_then(|cuts| cuts[i]) {
                if embedded {
                    continue;
                }
                let dst = allocate(&mut free, source.lines[i])?;
                let op = self.literal(dst, word, source.lines[i])?;
                self.emit(op)?;
                regs[i] = dst;
                previous = None;
                continue;
            }
            let forward = dual_alu
                && previous.is_some_and(|id| uses[id] == 1 && node.sources().any(|s| s == id));
            let start = self.instructions.len();
            for s in node.sources() {
                self.ensure(s, &mut regs, &mut free, &mut resident, constants)?;
            }
            let line = source.lines[i];
            let fnma = match node {
                Expr::FNma(a, b, c) => Some([regs[a], regs[b], regs[c]]),
                _ => None,
            };
            let op = if fnma.is_some() {
                None
            } else {
                Some(arithmetic(node, |s| regs[s], line)?)
            };
            // One clause reads every port before writing its result.
            // Rematerialize FAU literals and uniform or attribute inputs.
            for s in node.sources() {
                uses[s] -= 1;
                let r = regs[s];
                let keep = saved == Some(s)
                    || (mesh || preloaded_attrs)
                        && matches!(source.nodes[s], Expr::Input(_, 80..=95));
                if r < 16
                    && !(preloaded_attrs && (8..12).contains(&r))
                    && (uses[s] == 0
                        || !keep && reload(source.nodes[s])
                        || constants.is_some_and(|v| v[s].is_some()))
                {
                    if !vertex || !(8..12).contains(&r) {
                        free |= 1 << r;
                    }
                    regs[s] = u8::MAX;
                }
            }
            let dst = allocate(&mut free, line)?;
            // A rematerialized scalar never survives this node. Read a
            // matching FAU pair or fold just the last push as before.
            if let Some(inputs) = fnma {
                self.emit(Op::NegativeProduct { dst, inputs })?;
            } else if matches!(aliases.get(i), Some(Some(_))) {
                let Alu::Fma(a, b, c) = op.unwrap() else {
                    return Err(error(line, "unexpected correction"));
                };
                self.emit(Op::NegativeProduct {
                    dst,
                    inputs: [a, b, c],
                })?;
            } else {
                let op = op.unwrap();
                if embedded
                    && let Some(pair) =
                        literal_pair(dst, op, &self.instructions[start..], &self.slots)
                {
                    self.instructions.truncate(start);
                    self.emit(pair)?;
                } else if embedded
                    && matches!(
                        op,
                        Alu::FAdd(..) | Alu::FSub(..) | Alu::FMul(..) | Alu::Fma(..)
                    )
                    && let Some(&Op::Literal { dst: src, bits }) = self.instructions[start..].last()
                {
                    self.instructions.pop();
                    self.emit(Op::ArithmeticLiteral { dst, op, src, bits })?;
                } else if (fau_pairs || mesh || preloaded_attrs)
                    && let Some(pair) = paired(dst, op, &self.instructions[start..], &self.slots)
                {
                    self.instructions.truncate(start);
                    self.emit(pair)?;
                } else if (!vertex || mesh || preloaded_attrs)
                    && matches!(
                        op,
                        Alu::FAdd(..) | Alu::FSub(..) | Alu::FMul(..) | Alu::Fma(..)
                    )
                    && let Some(&Op::Push { dst: src, word }) = self.instructions[start..].last()
                {
                    self.instructions.pop();
                    self.emit(Op::ArithmeticPush { dst, op, src, word })?;
                } else {
                    self.emit(Op::Arithmetic { dst, op })?;
                }
            }
            // No intervening push or message is allowed. A single
            // remaining use counts output roots too, so no later lane
            // can observe the discarded physical register write.
            previous = Some(i);
            if forward
                && start != 0
                && self.instructions.len() == start + 1
                && let Some(pair) = self.instructions[start - 1]
                    .forward_to(self.instructions[start])
                    .or_else(|| {
                        if uniform_alu && embedded {
                            self.instructions[start - 1]
                                .forward_literal_to(self.instructions[start])
                        } else {
                            None
                        }
                    })
            {
                self.instructions[start - 1] = pair;
                self.instructions.pop();
                previous = None;
            }
            regs[i] = dst;
        }
        let roots = if mesh {
            // Finish every load before reusing the attribute bank. LEA
            // writes r4..6 and ST_CVT reads the varying from r0..3.
            for &id in roots {
                self.ensure(id, &mut regs, &mut free, &mut resident, constants)?;
            }
            let (varying, position) = roots.split_at(4);
            for (i, &id) in position.iter().enumerate() {
                let src = regs[id];
                self.emit(Op::Move {
                    dst: 8 + i as u8,
                    src,
                })?;
                if src < 16 && !varying.contains(&id) {
                    free |= 1 << src;
                }
            }
            varying
        } else {
            roots
        };
        // Parallel copy. Evacuate results in the output bank before any
        // destination overwrites another live lane or a repeated swizzle.
        free &= !15;
        for &root in roots {
            self.ensure(root, &mut regs, &mut free, &mut resident, constants)?;
            let src = regs[root];
            if src < 4 {
                let dst = allocate(&mut free, source.lines[root])?;
                self.emit(Op::Move { dst, src })?;
                regs[root] = dst;
            }
        }
        for dst in 0..4 {
            let src = regs[*roots.get(usize::from(dst)).unwrap_or(&roots[0])];
            self.emit(Op::Move { dst, src })?;
        }
        if mesh {
            self.emit(Op::VaryingAddress(1))?;
            self.emit(Op::StoreVarying)?;
            for dst in 0..4 {
                self.emit(Op::Move { dst, src: 8 + dst })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Type;

    #[test]
    fn pair_allocation_preserves_preexisting_slots_literal_bits_and_capacity() {
        let mut slots = vec![Push::Uniform(1), Push::Block(0)];
        let make = |bits| Expr::Literal(Type::F32, bits);
        let positive = make(0);
        let negative = make(0x8000_0000);
        reserve_pair(&mut slots, positive, positive);
        reserve_pair(&mut slots, positive, Expr::Literal(Type::U32, 1));
        assert_eq!(slots.len(), 2);
        reserve_pair(&mut slots, positive, negative);
        assert_eq!(
            slots,
            [
                Push::Uniform(1),
                Push::Block(0),
                Push::Literal(0),
                Push::Literal(0x8000_0000)
            ]
        );
        reserve_pair(&mut slots, negative, make(1));
        assert_eq!(slots.len(), 4);
        for (len, expected) in [(61, 61), (62, 64), (63, 63), (64, 64)] {
            let mut words = vec![Push::Uniform(1); len];
            reserve_pair(&mut words, positive, negative);
            assert_eq!(words.len(), expected);
            assert!(words[..len].iter().all(|&v| v == Push::Uniform(1)));
        }
    }

    #[test]
    fn pair_requires_two_private_loads_in_exact_fma_operand_order() {
        let op = Alu::Fma(7, 2, 3);
        let load = |dst, word| Op::Push { dst, word };
        let slots = [
            Push::Uniform(0),
            Push::Block(1),
            Push::Literal(3),
            Push::Literal(4),
        ];
        let loads = [load(2, 2), load(3, 3)];
        let want = Op::FmaPair {
            dst: 7,
            src: 7,
            pair: 1,
        };
        assert_eq!(paired(7, op, &loads, &slots), Some(want));
        for wrong in [
            [load(2, 0), load(3, 1)], // dynamic inputs
            [load(2, 1), load(3, 2)], // across two FAU pairs
            [load(2, 4), load(3, 5)], // out of range
            [load(2, 3), load(3, 2)], // swapped halves
            [load(3, 2), load(2, 3)], // swapped registers
        ] {
            assert_eq!(paired(7, op, &wrong, &slots), None);
        }
        assert_eq!(paired(7, op, &loads[..1], &slots), None);
        assert_eq!(paired(7, Alu::FMul(2, 3), &loads, &slots), None);
        assert_eq!(paired(7, Alu::Fma(2, 2, 3), &loads, &slots), None);
    }

    #[test]
    fn reuse_keeps_float_bits_operand_order_and_type() {
        use Expr::*;
        let nodes = [
            Literal(Type::F32, 0),
            Literal(Type::F32, 0x8000_0000),
            Literal(Type::F32, 0x7fc0_0001),
            Literal(Type::F32, 0x7fc0_0002),
            Literal(Type::U32, 0),
            Literal(Type::F32, 0x7fc0_0001),
            FAdd(0, 2),
            FAdd(2, 0),
            FAdd(0, 5),
            FAdd(1, 2),
            Fma(6, 2, 3),
            Fma(8, 5, 3),
            Fma(2, 8, 3),
        ];
        assert_eq!(
            representatives(&nodes).unwrap(),
            [0, 1, 2, 3, 4, 2, 6, 7, 6, 9, 10, 10, 12]
        );
        assert!(representatives(&nodes[..5]).is_none());
        assert!(representatives(&[Floor(usize::MAX)]).is_none());
    }
}
