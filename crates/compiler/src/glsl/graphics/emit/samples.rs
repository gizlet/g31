//! A texture result owns r0..3 until the next TEX message. Schedule
//! independent UV expressions just before each lookup and keep only the
//! scalar values used by a later lookup phase or the final export.
use super::super::lookups::UV;
use super::*;
use crate::Type;
mod compact;
pub(super) use compact::compact;

// r8..11 are the interpolation staging registers. Save cross-sample
// values only in r4..7 and r12..15.
const CARRY: u16 = 0xf0f0;
const SAVED_UV: u16 = 3 << 14;

fn table<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut items = reserve(n).map_err(|_| error(1, "out of memory"))?;
    items.resize(n, value);
    Ok(items)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn fp16_exact_enough(v: f32) -> bool {
    if !v.is_finite() {
        return false;
    }
    let back = f16_to_f32(f32_to_f16(v));
    (back - v).abs() <= 1e-3 * v.abs().max(1.0)
}

/// Whether a texel times this weight plus the bias is the same in half floats, for a color
/// from 0 to 1. A smaller weight has fewer bits there, and texels that are larger than any
/// half float only matter if even the largest one does not leave that range.
pub(super) fn fp16_weighs(weight: f32, bias: f32) -> bool {
    let (size, largest) = (weight.abs(), 65504.0);
    size == 0.0 || size >= 1.0 / 16384.0 && size * largest - bias.abs() >= 1.0
}

/// Collect a pure additive sum of distinct lookup outputs at `lane`.
/// Returns `Some(bitmask_of_lookups)` when `id` is a sum of distinct lookup lanes.
fn collect_lookup_sum(
    nodes: &[Expr],
    lookups: &[super::super::lookups::Lookup],
    id: usize,
    lane: usize,
) -> Option<u8> {
    if let Some(p) = lookups
        .iter()
        .position(|t| t.result(id) == Some(lane as u8))
    {
        return (p < 8).then_some(1u8 << p);
    }
    match nodes[id] {
        Expr::FAdd(a, b) => {
            let ma = collect_lookup_sum(nodes, lookups, a, lane)?;
            let mb = collect_lookup_sum(nodes, lookups, b, lane)?;
            (ma & mb == 0).then_some(ma | mb)
        }
        _ => None,
    }
}

/// Match `scale * sum(lookups[p][lane]) + bias` or constant `bias`.
fn extract_linear_channel(
    nodes: &[Expr],
    lookups: &[super::super::lookups::Lookup],
    id: usize,
    lane: usize,
) -> Option<(f32, f32, u8)> {
    if let Expr::Literal(Type::F32, bits) = nodes[id] {
        return Some((0.0, f32::from_bits(bits), 0));
    }
    if let Some(m) = collect_lookup_sum(nodes, lookups, id, lane) {
        return Some((1.0, 0.0, m));
    }
    match nodes[id] {
        Expr::FMul(a, b) => match (nodes[a], nodes[b]) {
            (Expr::Literal(Type::F32, bits), _) => {
                let m = collect_lookup_sum(nodes, lookups, b, lane)?;
                Some((f32::from_bits(bits), 0.0, m))
            }
            (_, Expr::Literal(Type::F32, bits)) => {
                let m = collect_lookup_sum(nodes, lookups, a, lane)?;
                Some((f32::from_bits(bits), 0.0, m))
            }
            _ => None,
        },
        Expr::Fma(a, b, c) => {
            let Expr::Literal(Type::F32, cbits) = nodes[c] else {
                return None;
            };
            let bias = f32::from_bits(cbits);
            match (nodes[a], nodes[b]) {
                (Expr::Literal(Type::F32, bits), _) => {
                    let m = collect_lookup_sum(nodes, lookups, b, lane)?;
                    Some((f32::from_bits(bits), bias, m))
                }
                (_, Expr::Literal(Type::F32, bits)) => {
                    let m = collect_lookup_sum(nodes, lookups, a, lane)?;
                    Some((f32::from_bits(bits), bias, m))
                }
                _ => None,
            }
        }
        Expr::FAdd(a, b) => {
            if let Expr::Literal(Type::F32, cbits) = nodes[a] {
                let (s, b0, m) = extract_linear_channel(nodes, lookups, b, lane)?;
                return Some((s, b0 + f32::from_bits(cbits), m));
            }
            if let Expr::Literal(Type::F32, cbits) = nodes[b] {
                let (s, b0, m) = extract_linear_channel(nodes, lookups, a, lane)?;
                return Some((s, b0 + f32::from_bits(cbits), m));
            }
            None
        }
        _ => None,
    }
}

/// Recognize affine `uv_lane * scale + offset` (either `Fma` or `FAdd(FMul, off)`).
fn match_affine_uv(nodes: &[Expr], id: usize) -> Option<(u8, Expr, Expr)> {
    let as_uv = |n: usize| match nodes[n] {
        Expr::Input(Type::F32, slot @ UV..=87) if slot - UV < 2 => Some((slot - UV) as u8),
        _ => None,
    };
    let is_const_or_uniform = |e: Expr| {
        matches!(
            e,
            Expr::Input(Type::F32, 4..=59) | Expr::Literal(Type::F32, _)
        )
    };
    let match_mul = |a: usize, b: usize| -> Option<(u8, Expr)> {
        if let Some(u) = as_uv(a)
            && is_const_or_uniform(nodes[b])
        {
            return Some((u, nodes[b]));
        }
        if let Some(u) = as_uv(b)
            && is_const_or_uniform(nodes[a])
        {
            return Some((u, nodes[a]));
        }
        None
    };
    match nodes[id] {
        Expr::Fma(a, b, c) if is_const_or_uniform(nodes[c]) => {
            let (u, s) = match_mul(a, b)?;
            Some((u, s, nodes[c]))
        }
        Expr::FAdd(a, b) => {
            if let Expr::FMul(x, y) = nodes[a]
                && is_const_or_uniform(nodes[b])
                && let Some((u, s)) = match_mul(x, y)
            {
                return Some((u, s, nodes[b]));
            }
            if let Expr::FMul(x, y) = nodes[b]
                && is_const_or_uniform(nodes[a])
                && let Some((u, s)) = match_mul(x, y)
            {
                return Some((u, s, nodes[a]));
            }
            None
        }
        _ => None,
    }
}

impl Emitter<'_> {
    pub(super) fn sample_sequence(&mut self, colors: Slots) -> Result<()> {
        if self.try_sample_sequence_fp16(colors)? {
            return Ok(());
        }
        if self.shader.lookups.len() > 1 {
            // Reserving a pair for UV can shorten the available carry bank.
            // Keep the reload schedule for programs needing all eight slots.
            let start = self.instructions.len();
            let words = self.slots.len();
            if self.sample_phases(colors, true).is_ok() {
                return Ok(());
            }
            self.instructions.truncate(start);
            self.slots.truncate(words);
        }
        self.sample_phases(colors, false)
    }

    /// Parallel FP16 multi-sample path: RSD `LD_VAR` preloads `vUv` into `r0:r1`,
    /// hoists shared `vUv * scale` products into `r8..r11`, fires 2..=4 independent
    /// `TEXS_2D.f16.skip` concurrently into `r2:r3, r4:r5, r6:r7, r0:r1`, then
    /// reduces with `FADD.v2f16`, scales/biases with `FMA.v2f16`, and blends FP16.
    fn try_sample_sequence_fp16(&mut self, colors: Slots) -> Result<bool> {
        let s = self.shader;
        let k = s.lookups.len();
        if !s.fast_opt
            || s.disable_fp16_blend
            || s.language == Language::Spirv
            || s.alpha_test.is_some()
            || !s.discards.is_empty()
            || s.sample_point
            || s.color_varying.is_some()
            || s.input
                .is_some_and(|v| v.interpolation == Interpolation::Flat)
            || !(2..=4).contains(&k)
        {
            return Ok(false);
        }
        let Some(root) = colors.primary[0]
            .and_then(|id| s.outputs.entries[id].value.clone())
            .filter(|v| v.len == 4 && colors.mask() == 1 && colors.secondary.is_none())
        else {
            return Ok(false);
        };
        let full_mask = (1u8 << k) - 1;
        let mut scale = [0.0f32; 4];
        let mut bias = [0.0f32; 4];
        for lane in 0..4 {
            let Some((sc, bi, m)) =
                extract_linear_channel(&s.nodes, &s.lookups, root.idx[lane], lane)
            else {
                return Ok(false);
            };
            let exact = fp16_exact_enough(sc) && fp16_exact_enough(bi) && fp16_weighs(sc, bi);
            if (m != 0 && m != full_mask) || !exact {
                return Ok(false);
            }
            scale[lane] = sc;
            bias[lane] = bi;
        }
        // Verify all lookup coordinates are independent of lookup results.
        let n = s.nodes.len();
        let mut ready = table(n, 0u8)?;
        for (i, node) in s.nodes.iter().enumerate() {
            if let Some(p) = s.lookups.iter().position(|tex| tex.result(i).is_some()) {
                ready[i] = (p + 1) as u8;
            } else {
                ready[i] = node.sources().map(|dep| ready[dep]).max().unwrap_or(0);
            }
        }
        for tex in &s.lookups {
            if tex.unit >= 2 || ready[tex.uv[0]] != 0 || ready[tex.uv[1]] != 0 {
                return Ok(false);
            }
        }

        // Detect shared affine `(uv_reg, scale_expr)` products across the lookups
        // and reserve up to 4 carry registers in `r8..r11`.
        let mut affine: [[Option<(u8, Expr, Expr)>; 2]; 4] = [[None; 2]; 4];
        let mut keys: Vec<(u8, Expr, usize)> = Vec::new();
        for (p, tex) in s.lookups.iter().enumerate() {
            for lane in 0..2 {
                if let Some((u, sc, off)) = match_affine_uv(&s.nodes, tex.uv[lane]) {
                    affine[p][lane] = Some((u, sc, off));
                    if let Some(entry) = keys.iter_mut().find(|e| e.0 == u && e.1 == sc) {
                        entry.2 += 1;
                    } else {
                        keys.push((u, sc, 1));
                    }
                }
            }
        }
        let mut hoisted: Vec<(u8, Expr, u8, bool)> = Vec::new();
        for (u, sc, count) in keys {
            if count >= 2 && hoisted.len() < 4 {
                let reg = 8 + hoisted.len() as u8;
                hoisted.push((u, sc, reg, false));
            }
        }

        let start_ops = self.instructions.len();
        let start_slots = self.slots.len();
        let mut binding = table(n, None::<u8>)?;
        for (i, node) in s.nodes.iter().enumerate() {
            if let Expr::Input(Type::F32, slot @ UV..=87) = *node
                && slot - UV < 2
            {
                binding[i] = Some((slot - UV) as u8); // vUv preloaded into r0:r1
            }
        }

        let emit_body = (|| -> Result<()> {
            // For k == 4 (2+2 texture wave), r6:r7 are completely free (results use
            // r2:r3, r4:r5, r4:r5, r0:r1). Pre-compute lookup 2's affine UVs into
            // r6:r7 inside clause 1 (before TEX1) so its ALU overlaps with TEX0
            // instead of stalling after the wave-0 wait.
            let precompute_uv2 = k == 4
                && (0..2).all(|lane| {
                    affine[2][lane]
                        .is_some_and(|(u, sc, _)| hoisted.iter().any(|e| e.0 == u && e.1 == sc))
                });
            let emit_hoisted_for =
                |this: &mut Self, hoisted: &mut [(u8, Expr, u8, bool)], p: usize| -> Result<()> {
                    for aff in affine[p].iter().flatten() {
                        let (u, sc, _) = *aff;
                        if let Some((_, _, reg, emitted)) =
                            hoisted.iter_mut().find(|e| e.0 == u && e.1 == sc)
                            && !*emitted
                        {
                            let r = *reg;
                            *emitted = true;
                            match sc {
                                Expr::Input(Type::F32, slot @ 4..=59) => {
                                    let word = this.uniform_map[usize::from(slot - 4)];
                                    this.emit(Op::ArithmeticPush {
                                        dst: r,
                                        op: Alu::FMul(u, 15),
                                        src: 15,
                                        word,
                                    })?;
                                }
                                Expr::Literal(Type::F32, bits) => {
                                    this.emit(Op::ArithmeticLiteral {
                                        dst: r,
                                        op: Alu::FMul(u, 15),
                                        src: 15,
                                        bits,
                                    })?;
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                    Ok(())
                };
            let emit_affine_uv = |this: &mut Self,
                                  hoisted: &[(u8, Expr, u8, bool)],
                                  p: usize,
                                  base: u8|
             -> Result<()> {
                let tex = &s.lookups[p];
                for lane in 0..2 {
                    let dst = base + lane as u8;
                    if let Some((u, sc, off)) = affine[p][lane]
                        && let Some(&(_, _, hreg, _)) =
                            hoisted.iter().find(|e| e.0 == u && e.1 == sc)
                    {
                        match off {
                            Expr::Input(Type::F32, slot @ 4..=59) => {
                                let word = this.uniform_map[usize::from(slot - 4)];
                                this.emit(Op::ArithmeticPush {
                                    dst,
                                    op: Alu::FAdd(hreg, 15),
                                    src: 15,
                                    word,
                                })?;
                            }
                            Expr::Literal(Type::F32, bits) => {
                                this.emit(Op::ArithmeticLiteral {
                                    dst,
                                    op: Alu::FAdd(hreg, 15),
                                    src: 15,
                                    bits,
                                })?;
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        this.scalar_bound(tex.uv[lane], dst, 0xc000, &binding)?;
                    }
                }
                Ok(())
            };

            for (p, tex) in s.lookups.iter().enumerate() {
                let uv = if precompute_uv2 && p == 2 {
                    [6, 7]
                } else {
                    emit_hoisted_for(self, &mut hoisted, p)?;
                    emit_affine_uv(self, &hoisted, p, 12)?;
                    if precompute_uv2 && p == 1 {
                        emit_hoisted_for(self, &mut hoisted, 2)?;
                        emit_affine_uv(self, &hoisted, 2, 6)?;
                    }
                    [12, 13]
                };
                let dst_pair = if k == 4 {
                    match p {
                        0 => 2,
                        1 => 4,
                        2 => 4,
                        3 => 0,
                        _ => unreachable!(),
                    }
                } else if p + 1 == k {
                    0
                } else {
                    2 * (p as u8 + 1)
                };
                self.emit(Op::Sample2DF16 {
                    unit: tex.unit,
                    dst_pair,
                    uv,
                    skip: true,
                })?;
                if k == 4 && p == 1 {
                    // Reduce the first pair (typically texture 0) before
                    // issuing the second pair (texture 1), cutting L1 tex
                    // cache thrashing in half while overlapping FADD with UV2.
                    self.emit(Op::FAddV2F16 { dst: 2, a: 2, b: 4 })?;
                    self.emit(Op::FAddV2F16 { dst: 3, a: 3, b: 5 })?;
                }
            }

            // Balanced FP16 vector sum across the `k` result pairs into r0:r1.
            match k {
                2 => {
                    self.emit(Op::FAddV2F16 { dst: 0, a: 2, b: 0 })?;
                    self.emit(Op::FAddV2F16 { dst: 1, a: 3, b: 1 })?;
                }
                3 => {
                    self.emit(Op::FAddV2F16 { dst: 2, a: 2, b: 4 })?;
                    self.emit(Op::FAddV2F16 { dst: 3, a: 3, b: 5 })?;
                    self.emit(Op::FAddV2F16 { dst: 0, a: 2, b: 0 })?;
                    self.emit(Op::FAddV2F16 { dst: 1, a: 3, b: 1 })?;
                }
                4 => {
                    self.emit(Op::FAddV2F16 { dst: 0, a: 0, b: 4 })?;
                    self.emit(Op::FAddV2F16 { dst: 1, a: 1, b: 5 })?;
                    self.emit(Op::FAddV2F16 { dst: 0, a: 2, b: 0 })?;
                    self.emit(Op::FAddV2F16 { dst: 1, a: 3, b: 1 })?;
                }
                _ => unreachable!(),
            }

            // Scale + bias for (r, g) in r0 and (b, a) in r1.
            for pair in 0..2usize {
                let s0 = scale[2 * pair];
                let s1 = scale[2 * pair + 1];
                let b0 = bias[2 * pair];
                let b1 = bias[2 * pair + 1];
                if (s0, b0, s1, b1) != (1.0, 0.0, 1.0, 0.0) {
                    let mul = pack_v2f16(s0, s1);
                    let add = if b0 == 0.0 && b1 == 0.0 {
                        0x8000_8000
                    } else {
                        pack_v2f16(b0, b1)
                    };
                    self.emit(Op::FmaV2F16Literals {
                        dst: pair as u8,
                        src: pair as u8,
                        mul,
                        add,
                    })?;
                }
            }
            self.emit(Op::AlphaTestF16 { src: 1, hi: true })?;
            self.emit(Op::BlendTargetF16(0))
        })();

        if emit_body.is_err() {
            self.instructions.truncate(start_ops);
            self.slots.truncate(start_slots);
            return Ok(false);
        }
        self.preload_override = Some(g31_bifrost::raster::FragmentConfig::ld_var(0, false, 2));
        self.fp16_blend = true;
        Ok(true)
    }

    fn sample_phases(&mut self, colors: Slots, keep_uv: bool) -> Result<()> {
        let s = self.shader;
        let root = colors.primary[0]
            .and_then(|id| s.outputs.entries[id].value.clone())
            .filter(|v| v.len == 4 && colors.mask() == 1 && colors.secondary.is_none())
            .ok_or(error(
                1,
                "texture expressions require one color at location zero",
            ))?;
        let n = s.nodes.len();
        // A node becomes available when all of its samples have run.
        // The last required phase is the latest of its immediate users.
        let mut ready = table(n, 0u8)?;
        let mut until = table(n, 0u8)?;
        let mut binding = table(n, None::<u8>)?;
        for (i, node) in s.nodes.iter().enumerate() {
            if let Some(p) = s.lookups.iter().position(|tex| tex.result(i).is_some()) {
                ready[i] = (p + 1) as u8;
            } else {
                ready[i] = node.sources().map(|dep| ready[dep]).max().unwrap_or(0);
            }
            if let Expr::Input(Type::F32, slot @ UV..=87) = *node {
                binding[i] = Some(if keep_uv { 14 } else { 8 } + (slot - UV) as u8);
            }
        }
        for &i in &root.idx[..4] {
            until[i] = u8::MAX;
        }
        for (i, node) in s.nodes.iter().enumerate().rev() {
            if until[i] == 0 {
                continue;
            }
            for dep in node.sources() {
                until[dep] = until[dep].max(ready[i]);
            }
        }

        let mut available = CARRY;
        let interp = if s
            .input
            .is_some_and(|v| v.interpolation == Interpolation::Flat)
        {
            Op::InterpolateFlat(0)
        } else {
            Op::Interpolate
        };
        if keep_uv {
            // No value in r8..11 is assumed to survive a TEX. The two
            // source lanes stay in r14..15 until the final coordinates.
            self.emit(interp)?;
            self.emit(Op::Move { dst: 14, src: 8 })?;
            self.emit(Op::Move { dst: 15, src: 9 })?;
            available &= !SAVED_UV;
        }
        for (p, tex) in s.lookups.iter().enumerate() {
            let phase = p as u8 + 1;
            if keep_uv {
                // The previous sample has already been evacuated to carry.
                // r0..3 and r10..11 can be used as scratch. Never overwrite
                // the other coordinate, even for swizzles of the input.
                for (lane, &id) in tex.uv.iter().enumerate() {
                    if p == 0 && s.nodes[id] == Expr::Input(Type::F32, UV + lane as u16) {
                        continue;
                    }
                    self.scalar_bound(id, 8 + lane as u8, available | 0x0c0f, &binding)?;
                }
            } else {
                self.emit(interp)?;
                for (lane, &id) in tex.uv.iter().enumerate() {
                    self.scalar_bound(id, lane as u8, available | 0x0c0c, &binding)?;
                }
                self.emit(Op::Move { dst: 8, src: 0 })?;
                self.emit(Op::Move { dst: 9, src: 1 })?;
            }
            self.emit(Op::Sample2DAt(tex.unit))?;
            // finish_lookups rejects references to raw UV in color results.
            if keep_uv && p + 1 == s.lookups.len() {
                available |= SAVED_UV;
            }
            for lane in 0..4 {
                binding[tex.first + lane] = Some(lane as u8);
            }
            for i in 0..n {
                if ready[i] != phase || until[i] <= phase {
                    continue;
                }
                if available == 0 {
                    return Err(error(tex.line, "too many live sampled components"));
                }
                let dst = available.trailing_zeros() as u8;
                available &= !(1u16 << dst);
                self.scalar_bound(i, dst, available | 0x0f00, &binding)?;
                binding[i] = Some(dst);
            }
            // Drop values after the last use, not when their producer
            // happens to be visited in the next scalar's expression.
            for i in 0..n {
                if ready[i] != 0
                    && until[i] <= phase
                    && let Some(reg) = binding[i].take()
                {
                    available |= (1u16 << reg) & CARRY;
                }
            }
        }
        for (lane, &id) in root.idx[..4].iter().enumerate() {
            self.scalar_bound(id, lane as u8, available | 0x0f00, &binding)?;
        }
        self.emit(Op::AlphaTest)?;
        self.emit(Op::BlendTarget(0))
    }
}
