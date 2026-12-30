//! General 28-register Bifrost v7 emitter and linker for `Profile::General`.
//!
//! Supports 1..=4 vertex attributes of arbitrary width, 0..=3 smooth/flat
//! varyings (with subset varying matching between VS and FS), 0..=4 `sampler2D`
//! uniforms with up to 8 texture lookups, uniform arrays (`LOAD.i128` +
//! `ClampIndex`), uniform push overflow (`LOAD.i32`), `FCompare`, `FSelect`,
//! `FloatToInt`, and direct encoding through `general::encode`.
use super::*;
use crate::Type;
mod offset;
mod spill;
mod tiles;
use crate::glsl::graphics::{
    ATTRIBUTE_BASE, SamplerKind,
    general::{
        ATTRIBUTE_END, GENERAL_FACING, GENERAL_FRAG_COORD_W, GENERAL_FRAG_COORD_X,
        GENERAL_FRAG_COORD_Y, GENERAL_FRAG_COORD_Z, GENERAL_INSTANCE_ID, GENERAL_LOOKUP_BASE,
        GENERAL_LOOKUP_END, GENERAL_LOOP_VAR_BASE, GENERAL_POINT_COORD, GENERAL_TILE_BASE,
        GENERAL_UBO_TAG, GENERAL_VARYING_BASE, GeneralUniform, Lookups, MAX_ATTRIBUTES,
        MAX_GENERAL_LOOKUPS, MAX_GENERAL_LOOPS, MAX_SAMPLERS, MAX_VARYINGS, Varying,
    },
    lookups,
};
use g31_bifrost::isa::schedule::general as sched;
pub use tiles::TilePosition;

/// Samplers that the short form of a lookup can name.
const SHORT_UNITS: u8 = 8;

/// 28 work registers (`r0..r15`, `r48..r59`); `r60` is reserved for `ATEST`.
const POOL: [u8; 28] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59,
];

/// 60 work registers (`r0..r59`) for Bifrost v7 64-register-per-thread fallback.
const POOL_60: [u8; 60] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
];

/// 63 work registers (`r0..r59`, `r61..r63`) for Bifrost v7 64-register fragment shaders
/// (`r60` stays reserved for `ATEST`/`BLEND` coverage).
const POOL_63: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63,
];

/// Valid `dst_base` starting registers for 4-register async loads (`AttributeInto`,
/// `InterpolateInto`, `Sample2DInto`, `LoadUniform { quad: true }`).
const QUAD_BASES: [u8; 22] = [
    48, 52, 56, 0, 4, 8, 12, 49, 50, 51, 53, 54, 55, 1, 2, 3, 5, 6, 7, 9, 10, 11,
];

/// Valid `dst_base` starting registers for 4-register async loads in 64-register mode
/// (15 4-aligned bases first, preferring high registers to keep `r0..r15` open).
const QUAD_BASES_60: [u8; 57] = [
    48, 52, 56, 44, 40, 36, 32, 28, 24, 20, 16, 0, 4, 8, 12, 49, 50, 51, 53, 54, 55, 45, 46, 47,
    41, 42, 43, 37, 38, 39, 33, 34, 35, 29, 30, 31, 25, 26, 27, 21, 22, 23, 17, 18, 19, 13, 14, 15,
    1, 2, 3, 5, 6, 7, 9, 10, 11,
];

const TEMP_SENTINEL: usize = usize::MAX;

/// Match `idx = (raw * stride) + row_off` where `stride` is `2..=4` and
/// `row_off < stride`, returning `(raw, scaled, cast_inner, mul_node, stride, row_off, is_add)`.
#[allow(clippy::type_complexity)]
fn decompose_strided_vec4_index(
    nodes: &[Expr],
    idx: usize,
) -> Option<(usize, usize, Option<usize>, usize, u16, usize, bool)> {
    let (scaled, row_off, is_add) = match nodes[idx] {
        Expr::IAdd(a, b) | Expr::SAdd(a, b) => match (nodes[a], nodes[b]) {
            (_, Expr::Literal(_, k)) if k < 4 => (a, k as usize, true),
            (Expr::Literal(_, k), _) if k < 4 => (b, k as usize, true),
            _ => (idx, 0, false),
        },
        _ => (idx, 0, false),
    };
    let (cast_inner, mul_node) = match nodes[scaled] {
        Expr::ToSigned(inner) | Expr::ToUnsigned(inner) => (Some(inner), inner),
        _ => (None, scaled),
    };
    let (raw, stride) = match nodes[mul_node] {
        Expr::IMul(a, b) | Expr::SMul(a, b) => match (nodes[a], nodes[b]) {
            (_, Expr::Literal(_, m)) if (2..=4).contains(&m) => (a, m as u16),
            (Expr::Literal(_, m), _) if (2..=4).contains(&m) => (b, m as u16),
            _ => return None,
        },
        Expr::Bitwise(g31_bifrost::isa::Bitwise::Shl, a, b) => match nodes[b] {
            Expr::Literal(_, s) if (1..=2).contains(&s) => (a, 1u16 << s),
            _ => return None,
        },
        Expr::IAdd(a, b) | Expr::SAdd(a, b) if a == b => (a, 2u16),
        _ => return None,
    };
    if row_off >= usize::from(stride) {
        return None;
    }
    Some((raw, scaled, cast_inner, mul_node, stride, row_off, is_add))
}

/// Resolve a static-offset `Expr::UniformLoad` (no dynamic index, or a constant
/// literal array index) to its linked uniform buffer word offset.
fn static_uniform_linked_word(
    shader: &Shader<'_>,
    uniform_linked_word: &[u16],
    ubo_linked_word: &[u16],
    expr: Expr,
) -> Option<u16> {
    let Expr::UniformLoad {
        base_word,
        dynamic_index,
        stride_words,
        lane,
        array_len,
    } = expr
    else {
        return None;
    };
    let static_elem_off: u32 = match dynamic_index {
        None => 0,
        Some(idx_node) => match shader.nodes[idx_node] {
            Expr::Literal(_, k) => {
                let elem = if k >= u32::from(array_len) { 0 } else { k };
                elem * u32::from(stride_words)
            }
            _ => return None,
        },
    };
    let base = if base_word >= GENERAL_UBO_TAG {
        *ubo_linked_word.get(usize::from(base_word - GENERAL_UBO_TAG))?
    } else {
        *uniform_linked_word.get(usize::from(base_word))?
    };
    u16::try_from(u32::from(base) + static_elem_off + u32::from(lane)).ok()
}

struct GenEmitter<'a> {
    shader: &'a Shader<'a>,
    ops: Vec<Op>,
    slots: Vec<Push>,
    /// Stage-local `Expr::Input(_, 4..58)` push slot -> index in `self.slots`.
    push_map: [u8; 56],
    /// Sorted `(linked_word, push_slot)` for static `UniformLoad` words promoted into FAU push.
    promoted_push: Vec<(u16, u8)>,
    /// Stage-local `general_uniforms` index -> linked `Program` word offset.
    uniform_linked_word: Vec<u16>,
    /// Stage-local `general_ubo_slices` index -> linked `Program` word offset.
    ubo_linked_word: Vec<u16>,
    /// Stage-local `general_uniforms` index -> whether read from uniform buffer.
    ubuf_slots: Option<(u8, u8)>, // (lo_slot, hi_slot)
    /// For VS: declared attr index -> hardware attr index (0..8).
    attr_hw_slot: Vec<Option<u8>>,
    /// For FS: declared varying index -> (hardware varying slot 0..3, lane offset 0..4).
    var_loc: Vec<Option<(u8, u8)>>,
    /// For FS: whether hardware varying slot `s` is flat-interpolated.
    var_slot_flat: [bool; MAX_VARYINGS],
    /// For FS: lookup index -> compacted sampler unit (0..4).
    lookup_unit: Vec<Option<u8>>,
    live_nodes: Vec<bool>,
    rem_uses: Vec<u32>,
    node_reg: Vec<Option<u8>>,
    owner: [Option<usize>; 64],
    spills: Option<spill::Spills>,
    reserved_mask: u64,
    /// Optional `FS_PUSH` word index holding `(y_scale, y_bias)` for `gl_FragCoord.y`.
    frag_coord_y_slot: Option<u8>,
    /// Optional `VS_PUSH` word index holding base `gl_InstanceID` offset (`Push::InstanceId`).
    instance_id_slot: Option<u8>,
    attr_done: [bool; MAX_ATTRIBUTES],
    var_done: [bool; MAX_VARYINGS],
    lookup_done: [bool; MAX_GENERAL_LOOKUPS],
    /// Dead-lane register bits for in-flight texture lookups (cleared when any
    /// live lane of lookup `k` is materialized, avoiding WAW scoreboard stalls).
    pending_tex_dead: [u64; MAX_GENERAL_LOOKUPS],
    loop_done: [bool; MAX_GENERAL_LOOPS],
    next_label: u16,
    in_loop: bool,
    point_coord_loaded: bool,
    tile_loaded: bool,
    any_tile_load: bool,
    tex_skip_mask: Lookups,
    quad_hint: Option<u8>,
    wide_regs: bool,
    compact_alu: bool,
    r03_lits: [Option<u32>; 4],
    mrt_reused_lit: bool,
    /// Single-register cached `mat4` (`stride_words == 16`) base addresses
    /// `((u_idx, idx_node, array_len), base_reg, remaining_cols, remaining_lanes)`
    /// so narrow skinning shaders share `ClampIndex + Shl + ubuf_lo` across columns
    /// without needing to hold all 12–16 matrix lanes simultaneously.
    mat_base_cache: Vec<MatBaseEntry>,
    /// Roots that the code after the current phase needs. A branch must not
    /// drop their values, and must not sample a texture in one arm only if
    /// they read it.
    later: Vec<usize>,
    /// Selections that enclosing branches replace. What they need in the
    /// current arm is a target of its own.
    replaced: Vec<bool>,
    /// Whether a branch may skip one side of a selection.
    branches: bool,
}

#[derive(Clone, Copy)]
struct MatBaseEntry {
    u_idx: u16,
    idx_node: usize,
    array_len: u16,
    reg: u8,
    rem_cols: u8,
    rem_lanes: u8,
}

#[derive(Clone, Debug)]
struct PackedVarying {
    interpolation: Interpolation,
    lanes: Vec<usize>,
}

impl<'a> GenEmitter<'a> {
    #[inline]
    fn pool(&self) -> &'static [u8] {
        if self.wide_regs {
            if self.shader.stage == Stage::Fragment {
                &POOL_63
            } else {
                &POOL_60
            }
        } else {
            &POOL
        }
    }

    #[inline]
    fn quad_bases(&self) -> &'static [u8] {
        if self.wide_regs {
            &QUAD_BASES_60
        } else {
            &QUAD_BASES
        }
    }

    #[inline]
    fn aligned_quad_count(&self) -> usize {
        if self.wide_regs { 15 } else { 7 }
    }

    #[inline]
    fn pending_dead_mask(&self) -> u64 {
        let mut m = 0u64;
        for &bits in &self.pending_tex_dead {
            m |= bits;
        }
        m
    }

    fn emit(&mut self, op: Op) -> Result<()> {
        if self.ops.len() >= 16384 {
            return Err(error(1, "general shader instruction limit"));
        }
        match op {
            Op::Literal { dst, bits } if dst < 4 => {
                self.r03_lits[usize::from(dst)] = Some(bits);
            }
            Op::Blend | Op::BlendTarget(_) | Op::BlendTargetDual(_) | Op::BlendTargetF16(_) => {
                if !self.shader.fixed_function_mrt {
                    self.r03_lits = [None; 4];
                }
            }
            Op::AlphaTest
            | Op::AlphaTestF16 { .. }
            | Op::EmitDepth(_)
            | Op::EmitDepthOnly
            | Op::EmitDepthStencil
            | Op::Discard(..)
            | Op::DiscardNegative(_)
            | Op::VaryingAddress(_)
            | Op::StoreVarying
            | Op::StoreVaryingN(_)
            | Op::StoreIdvsPosition => {}
            Op::Literal { dst, .. }
            | Op::Move { dst, .. }
            | Op::Push { dst, .. }
            | Op::SignedPush { dst, .. }
            | Op::SelectWord { dst, .. }
            | Op::Arithmetic { dst, .. }
            | Op::ArithmeticPush { dst, .. }
            | Op::ArithmeticLiteral { dst, .. }
            | Op::FmaLiterals { dst, .. }
            | Op::NegativeProduct { dst, .. }
            | Op::FmaPair { dst, .. }
            | Op::FMulV2F16Push { dst, .. }
            | Op::FMulV2F16PushSwz { dst, .. }
            | Op::FmaV2F16Push { dst, .. }
            | Op::FMulV2F16 { dst, .. }
            | Op::FAddV2F16 { dst, .. }
            | Op::FmaV2F16Literals { dst, .. } => {
                if dst < 4 {
                    self.r03_lits[usize::from(dst)] = None;
                }
            }
            Op::AttributeInto { dst_base, .. }
            | Op::InterpolateInto { dst_base, .. }
            | Op::Sample2DInto { dst_base, .. }
            | Op::Texc { dst_base, .. }
            | Op::LoadTile { dst_base, .. } => {
                for k in 0..4u8 {
                    let r = dst_base.saturating_add(k);
                    if r < 4 {
                        self.r03_lits[usize::from(r)] = None;
                    }
                }
            }
            Op::LoadUniform { quad, dst_base, .. } => {
                let cnt = if quad { 4u8 } else { 1u8 };
                for k in 0..cnt {
                    let r = dst_base.saturating_add(k);
                    if r < 4 {
                        self.r03_lits[usize::from(r)] = None;
                    }
                }
            }
            Op::Sample2DF16 { dst_pair, .. } => {
                for k in 0..2u8 {
                    let r = dst_pair.saturating_add(k);
                    if r < 4 {
                        self.r03_lits[usize::from(r)] = None;
                    }
                }
            }
            _ => {
                self.r03_lits = [None; 4];
            }
        }
        self.ops.push(op);
        Ok(())
    }

    fn alloc_label(&mut self) -> u16 {
        let id = self.next_label;
        self.next_label = self.next_label.wrapping_add(1);
        id
    }

    fn move_nodes_to_regs(&mut self, nodes: &[usize], dst_regs: &[u8], line: usize) -> Result<()> {
        self.move_nodes_to_regs_opts(nodes, dst_regs, false, line)
    }

    fn move_nodes_to_regs_opts(
        &mut self,
        nodes: &[usize],
        dst_regs: &[u8],
        reuse_r03_lits: bool,
        line: usize,
    ) -> Result<()> {
        #[derive(Clone, Copy)]
        enum SrcVal {
            Reg(u8),
            Lit(u32),
            Push(u8),
        }
        let mut vals = Vec::with_capacity(nodes.len());
        for &n in nodes {
            let expr = self.shader.nodes[n];
            let v = match expr {
                Expr::Literal(_, bits) => SrcVal::Lit(bits),
                Expr::Input(_, slot @ 4..=59) => SrcVal::Push(self.push_map[usize::from(slot - 4)]),
                _ if let Some(slot) = self.promoted_push_slot(expr) => SrcVal::Push(slot),
                _ => {
                    let r = self.node_reg[n]
                        .ok_or(error(line, "branch/loop value missing register"))?;
                    SrcVal::Reg(r)
                }
            };
            vals.push(v);
        }
        let mut reg_moves: Vec<(u8, u8)> = Vec::new();
        for (&dst, &v) in dst_regs.iter().zip(&vals) {
            if let SrcVal::Reg(src) = v
                && src != dst
            {
                reg_moves.push((dst, src));
            }
        }
        while !reg_moves.is_empty() {
            if let Some(pos) = reg_moves
                .iter()
                .position(|&(d, _)| !reg_moves.iter().any(|&(_, s)| s == d))
            {
                let (dst, src) = reg_moves.swap_remove(pos);
                self.emit(Op::Move { dst, src })?;
            } else {
                // Some destinations have their final value already.
                let mut busy = dst_regs.iter().fold(0u64, |mask, &r| mask | (1 << r));
                for &(_, s) in &reg_moves {
                    busy |= 1u64 << s;
                }
                let tmp = self.alloc_temp(busy, line)?;
                let (_, src) = reg_moves[0];
                self.emit(Op::Move { dst: tmp, src })?;
                for &mut (_, ref mut s) in &mut reg_moves {
                    if *s == src {
                        *s = tmp;
                    }
                }
                self.free_temp(tmp);
            }
        }
        for (&dst, &v) in dst_regs.iter().zip(&vals) {
            match v {
                SrcVal::Lit(bits) => {
                    if reuse_r03_lits && dst < 4 && self.r03_lits[usize::from(dst)] == Some(bits) {
                        self.mrt_reused_lit = true;
                    } else {
                        self.emit(Op::Literal { dst, bits })?;
                    }
                }
                SrcVal::Push(word) => self.emit(Op::Push { dst, word })?,
                SrcVal::Reg(_) => {}
            }
        }
        Ok(())
    }

    fn flush_mat_base_cache(&mut self) {
        while let Some(ent) = self.mat_base_cache.pop() {
            self.free_temp(ent.reg);
            self.rem_uses[ent.idx_node] =
                self.rem_uses[ent.idx_node].saturating_add(u32::from(ent.rem_lanes));
        }
    }

    /// Mark every node that has to be known for `roots`, but nothing behind
    /// values in registers and those that `stop` names.
    fn mark_needed(&self, marked: &mut [bool], roots: Vec<usize>, stop: &[bool]) {
        let mut stack = roots;
        while let Some(i) = stack.pop() {
            if i >= marked.len() || std::mem::replace(&mut marked[i], true) {
                continue;
            }
            if self.node_reg[i].is_some() || self.replaced[i] || stop[i] {
                continue;
            }
            let node = self.shader.nodes[i];
            stack.extend(node.sources());
            if let Some(lookup) = self.shader.lookup_of(node)
                && let Expr::Input(_, slot) = node
                && !self.lookup_done[usize::from(slot - GENERAL_LOOKUP_BASE) / 4]
            {
                lookup.for_each_source(|s| stack.push(s));
            }
            if let Some(id) = self.shader.loop_of(node)
                && !self.loop_done[id]
            {
                let l = &self.shader.general_loops[id];
                stack.extend(l.reads(|j| self.live_nodes[l.phis[j]]));
            }
        }
    }

    /// Evaluate `targets` without losing what `then` needs.
    fn eval_before(&mut self, targets: &[usize], then: &[usize]) -> Result<()> {
        let known = self.later.len();
        self.later.extend_from_slice(then);
        let done = self.eval_phase(targets);
        self.later.truncate(known);
        done
    }

    fn emit_loop(&mut self, lid: usize) -> Result<()> {
        self.flush_mat_base_cache();
        self.loop_done[lid] = true;
        let lp = &self.shader.general_loops[lid];
        let line = lp.line;
        let n = self.shader.nodes.len();

        // Keep only loop-carried phis that are marked live by `mark_general_live_roots`
        // (dead temporary phis would waste registers, back-edge moves, and block
        // loop-internal `FSelect` short-circuiting).
        let live_idx: Vec<usize> = (0..lp.phis.len())
            .filter(|&j| self.live_nodes[lp.phis[j]])
            .collect();
        let live_init: Vec<usize> = live_idx.iter().map(|&j| lp.init[j]).collect();
        let live_phis: Vec<usize> = live_idx.iter().map(|&j| lp.phis[j]).collect();
        let live_next: Vec<usize> = live_idx.iter().map(|&j| lp.next[j]).collect();
        let live_outs: Vec<usize> = live_idx.iter().map(|&j| lp.outs[j]).collect();

        // Mark every SSA node that transitively depends on `live_phis` (`in_loop`).
        let in_loop = self.shader.changes_with(&live_phis);

        // Collect all loop-body roots and hoist every loop-invariant operand before `L_head`.
        let mut body_roots = Vec::with_capacity(live_next.len() + 2);
        body_roots.push(lp.cond);
        body_roots.extend_from_slice(&live_next);
        if let Some(b) = lp.broken {
            body_roots.push(b);
        }
        let mut body_need = vec![false; n];
        for &r in &body_roots {
            if r < n {
                body_need[r] = true;
            }
        }
        let mut nested = Vec::new();
        loop {
            // Coordinates always precede the results of their lookup.
            for i in (0..n).rev() {
                if body_need[i] && in_loop[i] {
                    for s in self.shader.nodes[i].sources() {
                        body_need[s] = true;
                    }
                    if let Some(lookup) = self.shader.lookup_of(self.shader.nodes[i]) {
                        lookup.for_each_source(|s| body_need[s] = true);
                    }
                }
            }
            // The body of a nested loop is a part of this one.
            let known = nested.len();
            for (id, l) in self.shader.general_loops.iter().enumerate() {
                if id != lid
                    && !nested.contains(&id)
                    && l.outs.iter().any(|&o| in_loop[o] && body_need[o])
                {
                    nested.push(id);
                    for node in l.reads(|j| self.live_nodes[l.phis[j]]) {
                        body_need[node] = true;
                    }
                }
            }
            if nested.len() == known {
                break;
            }
        }
        let mut pre_targets: Vec<usize> = live_init.clone();
        let mut inv_uses = vec![0u32; n];
        for &r in &body_roots {
            if r < n && !in_loop[r] {
                pre_targets.push(r);
                inv_uses[r] += 1;
            }
        }
        for i in 0..n {
            if body_need[i] && in_loop[i] {
                for s in self.shader.nodes[i].sources() {
                    if !in_loop[s] {
                        pre_targets.push(s);
                        inv_uses[s] += 1;
                    }
                }
            }
        }
        for &id in &nested {
            let l = &self.shader.general_loops[id];
            for node in l.reads(|j| self.live_nodes[l.phis[j]]) {
                if !in_loop[node] {
                    pre_targets.push(node);
                    inv_uses[node] += 1;
                }
            }
        }
        // All results of a lookup share one use of each coordinate.
        for (k, lookup) in self.shader.lookups.iter().enumerate() {
            let slots = GENERAL_LOOKUP_BASE + 4 * k as u16;
            let used = (0..n).any(|i| {
                body_need[i]
                    && in_loop[i]
                    && matches!(self.shader.nodes[i], Expr::Input(_, s) if s & !3 == slots)
            });
            if used {
                lookup.for_each_source(|s| {
                    if !in_loop[s] {
                        pre_targets.push(s);
                        inv_uses[s] += 1;
                    }
                });
            }
        }
        self.eval_phase(&pre_targets)?;

        // Allocate dedicated loop-carried registers and initialize them from `live_init`.
        let m = live_phis.len();
        let mut loop_regs = Vec::with_capacity(m);
        let mut loop_regs_mask = 0u64;
        for _ in 0..m {
            let r = self.alloc_temp(loop_regs_mask, line)?;
            loop_regs.push(r);
            loop_regs_mask |= 1u64 << r;
        }
        self.move_nodes_to_regs(&live_init, &loop_regs, line)?;
        for &init_n in &live_init {
            if !self.is_remat(self.shader.nodes[init_n]) {
                self.dec_use(init_n);
            }
        }

        // Pin all currently live pre-loop registers + `loop_regs` across the loop body
        // so loop invariants stay intact across every iteration.
        let mut inv_live_mask = loop_regs_mask;
        for &r in self.pool() {
            if let Some(u) = self.owner[usize::from(r)]
                && u != TEMP_SENTINEL
            {
                inv_live_mask |= 1u64 << r;
            }
        }
        let saved_reserved = self.reserved_mask;
        let saved_owner = self.owner;
        let saved_node_reg = self.node_reg.clone();
        let saved_rem_uses = self.rem_uses.clone();
        let saved_lookup_done = self.lookup_done;
        let saved_tex_dead = self.pending_tex_dead;
        let saved_loop_done = self.loop_done;

        self.reserved_mask |= inv_live_mask;
        for &r in self.pool() {
            if let Some(u) = self.owner[usize::from(r)]
                && u != TEMP_SENTINEL
            {
                self.rem_uses[u] = u32::MAX / 2;
            }
        }
        for (j, &phi_n) in live_phis.iter().enumerate() {
            let r = loop_regs[j];
            self.owner[usize::from(r)] = Some(phi_n);
            self.node_reg[phi_n] = Some(r);
            self.rem_uses[phi_n] = u32::MAX / 2;
        }

        let l_body = self.alloc_label();
        let l_check = self.alloc_label();
        let l_exit = self.alloc_label();
        // Loop rotation: jump once to the condition check at the bottom so each
        // loop iteration ends with a single conditional back-edge `BRANCHZ.ne`
        // (eliminating the per-iteration unconditional `JUMP`).
        self.emit(Op::Jump { target: l_check })?;
        self.emit(Op::Label(l_body))?;
        let prev_in_loop = self.in_loop;
        self.in_loop = true;

        // Evaluate early-break exit before the loop body when safe so `broken`
        // short-circuits immediately without executing the rest of the iteration
        // (and leaves any shared induction expressions live in registers).
        if lp.early_break
            && let Some(b) = lp.broken
        {
            self.eval_before(&[b], &live_next)?;
            let (rb, tb) = self.materialize(b, 0)?;
            self.emit(Op::BranchIfZero {
                cond: rb,
                invert: true,
                target: l_exit,
            })?;
            if tb {
                self.free_temp(rb);
            } else if !self.is_remat(self.shader.nodes[b]) {
                self.dec_use(b);
            }
        }

        // Evaluate `live_next` + optional `lp.broken` inside the loop body.
        let mut iter_targets = live_next.clone();
        if !lp.early_break
            && let Some(b) = lp.broken
        {
            iter_targets.push(b);
        }
        self.eval_phase(&iter_targets)?;

        let brk_reg = if !lp.early_break
            && let Some(b) = lp.broken
        {
            let (rb, tb) = self.materialize(b, loop_regs_mask)?;
            if (loop_regs_mask & (1u64 << rb)) != 0 {
                let t = self.alloc_temp(loop_regs_mask, line)?;
                self.emit(Op::Move { dst: t, src: rb })?;
                if tb {
                    self.free_temp(rb);
                }
                Some((t, true))
            } else {
                Some((rb, tb))
            }
        } else {
            None
        };

        self.move_nodes_to_regs(&live_next, &loop_regs, line)?;

        if let Some((rb, tb)) = brk_reg {
            self.emit(Op::BranchIfZero {
                cond: rb,
                invert: true,
                target: l_exit,
            })?;
            if tb {
                self.free_temp(rb);
            }
        }

        // Reset temporary `in_loop` register state before `L_check` (which is also
        // entered directly from the pre-loop `Jump { target: l_check }`).
        self.lookup_done = saved_lookup_done;
        self.pending_tex_dead = saved_tex_dead;
        self.loop_done = saved_loop_done;
        self.owner = saved_owner;
        self.node_reg = saved_node_reg.clone();
        self.rem_uses = saved_rem_uses.clone();
        for &r in self.pool() {
            if let Some(u) = self.owner[usize::from(r)]
                && u != TEMP_SENTINEL
            {
                self.rem_uses[u] = u32::MAX / 2;
            }
        }
        for (j, &phi_n) in live_phis.iter().enumerate() {
            let r = loop_regs[j];
            self.owner[usize::from(r)] = Some(phi_n);
            self.node_reg[phi_n] = Some(r);
            self.rem_uses[phi_n] = u32::MAX / 2;
        }

        self.emit(Op::Label(l_check))?;
        self.eval_phase(&[lp.cond])?;
        let (rc, tc) = self.materialize(lp.cond, 0)?;
        self.emit(Op::BranchIfZero {
            cond: rc,
            invert: true,
            target: l_body,
        })?;
        if tc {
            self.free_temp(rc);
        } else if !self.is_remat(self.shader.nodes[lp.cond]) {
            self.dec_use(lp.cond);
        }
        self.emit(Op::Label(l_exit))?;
        self.in_loop = prev_in_loop;

        // Restore pre-loop allocator state, retire loop-only invariants, and bind `lp.outs`.
        self.lookup_done = saved_lookup_done;
        self.pending_tex_dead = saved_tex_dead;
        self.loop_done = saved_loop_done;
        self.reserved_mask = saved_reserved;
        self.owner = saved_owner;
        self.node_reg = saved_node_reg;
        self.rem_uses = saved_rem_uses;
        for &r in &loop_regs {
            self.free_temp(r);
        }
        for (u, &cnt) in inv_uses.iter().enumerate() {
            if cnt > 0 && !self.is_remat(self.shader.nodes[u]) {
                for _ in 0..cnt {
                    self.dec_use(u);
                }
            }
        }
        for (j, &out_n) in live_outs.iter().enumerate() {
            if self.rem_uses[out_n] > 0 {
                self.bind_node(out_n, loop_regs[j]);
            }
        }
        Ok(())
    }

    fn compute_node_lookups(&self, need: &[bool]) -> Vec<Lookups> {
        let n = self.shader.nodes.len();
        let mut lks = vec![0; n];
        for (i, &e) in self.shader.nodes.iter().enumerate() {
            if !need[i] || self.node_reg[i].is_some() {
                continue;
            }
            if let Expr::Input(_, slot) = e
                && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
            {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if k < self.shader.lookups.len() && !self.lookup_done[k] {
                    lks[i] = 1 << k;
                }
            } else {
                let mut m = 0;
                for s in e.sources() {
                    m |= lks[s];
                }
                lks[i] = m;
            }
        }
        lks
    }

    fn emit_branch_target(
        &mut self,
        vals: &[usize],
        dst_regs: &[u8],
        live_after_mask: u64,
        l_join: u16,
        force_split: bool,
        line: usize,
    ) -> Result<()> {
        let mut shared_cond: Option<usize> = None;
        let mut can_split = true;
        for &v in vals {
            if let Expr::FSelect { cond, .. } = self.shader.nodes[v] {
                if let Some(prev) = shared_cond {
                    if prev != cond {
                        can_split = false;
                        break;
                    }
                } else {
                    shared_cond = Some(cond);
                }
            }
        }
        if can_split && let Some(cond) = shared_cond {
            let n = self.shader.nodes.len();
            let mut sub_need = vec![false; n];
            for &v in vals {
                if self.node_reg[v].is_none() {
                    sub_need[v] = true;
                }
            }
            for i in (0..n).rev() {
                if sub_need[i] && self.node_reg[i].is_none() {
                    for s in self.shader.nodes[i].sources() {
                        if self.node_reg[s].is_none() {
                            sub_need[s] = true;
                        }
                    }
                }
            }
            let lks = self.compute_node_lookups(&sub_need);
            if lks[cond] == 0 {
                let mut yes_vals = Vec::with_capacity(vals.len());
                let mut no_vals = Vec::with_capacity(vals.len());
                let mut y_lks = 0;
                let mut n_lks = 0;
                for &v in vals {
                    if let Expr::FSelect { cond: c, yes, no } = self.shader.nodes[v]
                        && c == cond
                    {
                        yes_vals.push(yes);
                        no_vals.push(no);
                        y_lks |= lks[yes];
                        n_lks |= lks[no];
                    } else {
                        yes_vals.push(v);
                        no_vals.push(v);
                    }
                }
                if force_split || (y_lks ^ n_lks) != 0 {
                    self.eval_before(&[cond], &[&yes_vals[..], &no_vals].concat())?;
                    let (rc, tc) = self.materialize(cond, live_after_mask)?;
                    let l_else = self.alloc_label();
                    self.emit(Op::BranchIfZero {
                        cond: rc,
                        invert: false,
                        target: l_else,
                    })?;
                    if tc {
                        self.free_temp(rc);
                    } else if !self.is_remat(self.shader.nodes[cond]) {
                        self.dec_use(cond);
                    }

                    let snap_node_reg = self.node_reg.clone();
                    let snap_owner = self.owner;
                    let snap_rem_uses = self.rem_uses.clone();
                    let snap_lookup_done = self.lookup_done;
                    let snap_var_done = self.var_done;
                    let snap_attr_done = self.attr_done;
                    let snap_point_coord = self.point_coord_loaded;
                    let snap_tile_loaded = self.tile_loaded;
                    let snap_reserved = self.reserved_mask;

                    self.reserved_mask |= live_after_mask;
                    self.emit_branch_target(
                        &yes_vals,
                        dst_regs,
                        live_after_mask,
                        l_join,
                        false,
                        line,
                    )?;
                    self.emit(Op::Jump { target: l_join })?;

                    self.node_reg = snap_node_reg;
                    self.owner = snap_owner;
                    self.rem_uses = snap_rem_uses;
                    self.lookup_done = snap_lookup_done;
                    self.var_done = snap_var_done;
                    self.attr_done = snap_attr_done;
                    self.point_coord_loaded = snap_point_coord;
                    self.tile_loaded = snap_tile_loaded;
                    self.reserved_mask = snap_reserved | live_after_mask;
                    self.emit(Op::Label(l_else))?;
                    self.emit_branch_target(
                        &no_vals,
                        dst_regs,
                        live_after_mask,
                        l_join,
                        false,
                        line,
                    )?;
                    return Ok(());
                }
            }
        }

        if let Some(&base) = dst_regs.first()
            && self.quad_bases().contains(&base)
            && !vals.is_empty()
            && vals.len() <= 4
            && vals.len() == dst_regs.len()
            && dst_regs
                .iter()
                .enumerate()
                .all(|(k, &r)| usize::from(r) == usize::from(base) + k)
            && ((0xfu64 << base) & (self.reserved_mask | self.pending_dead_mask())) == 0
            && (0..4).all(|j| self.owner[usize::from(base + j)] != Some(TEMP_SENTINEL))
            && let Expr::Input(_, first_slot) = self.shader.nodes[vals[0]]
            && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&first_slot)
            && (first_slot - GENERAL_LOOKUP_BASE).is_multiple_of(4)
        {
            let k = usize::from(first_slot - GENERAL_LOOKUP_BASE) / 4;
            if k < self.shader.lookups.len()
                && !self.lookup_done[k]
                && matches!(self.shader.lookups[k].kind, lookups::LookupKind::Sample2D)
                && vals.iter().enumerate().all(|(pos, &v)| {
                    matches!(self.shader.nodes[v], Expr::Input(_, s) if s == first_slot + pos as u16)
                })
                && let Some(unit) = self.lookup_unit[k].filter(|&unit| unit < SHORT_UNITS)
                && let (Some(ru), Some(rv)) = (
                    self.node_reg[self.shader.lookups[k].uv[0]],
                    self.node_reg[self.shader.lookups[k].uv[1]],
                )
            {
                // Leaf branch directly yields lanes 0..vals.len() of a single `Sample2D`
                // into a quad that is dead past the merge; `TEXS.2D` reads `uv`
                // synchronously before writing `dst_base`, eliminating branch-end moves.
                self.lookup_done[k] = true;
                self.emit(Op::Sample2DInto {
                    unit,
                    dst_base: base,
                    uv: [ru, rv],
                    skip: (self.tex_skip_mask & (1 << k)) != 0,
                })?;
                for j in 0..4u8 {
                    let r = usize::from(base + j);
                    if let Some(old) = self.owner[r].take()
                        && old != TEMP_SENTINEL
                    {
                        self.node_reg[old] = None;
                    }
                }
                return Ok(());
            }
        }

        let prev_hint = self.quad_hint;
        if let Some(&base) = dst_regs.first()
            && self.quad_bases().contains(&base)
            && dst_regs
                .iter()
                .enumerate()
                .all(|(k, &r)| usize::from(r) == usize::from(base) + k)
        {
            self.quad_hint = Some(base);
        }
        // The moves below are one more use, also where an arm reads the
        // selection that this branch replaces.
        for &v in vals {
            self.rem_uses[v] = self.rem_uses[v].saturating_add(1);
        }
        let res = self.eval_phase(vals);
        self.quad_hint = prev_hint;
        res?;
        self.move_nodes_to_regs(vals, dst_regs, line)?;
        for &v in vals {
            self.rem_uses[v] -= 1;
        }
        Ok(())
    }

    fn try_emit_branching_selects(&mut self, targets: &[usize], need: &[bool]) -> Result<bool> {
        // A vertex shader computes one output after the other. A lookup inside
        // of a branch would be missing for the next one.
        if self.shader.stage == Stage::Vertex && !self.shader.lookups.is_empty() {
            return Ok(false);
        }
        let n = self.shader.nodes.len();
        let lks = self.compute_node_lookups(need);

        // Prefer the texture-guarding `FSelect` that skips the most exclusive
        // lookups while sharing the fewest lookups between its two arms (so
        // inner conditional sample blocks like `warp`/`aberr` split before an
        // outer optional sample like `paper` hoists all of them unconditionally).
        let mut pivot: Option<(usize, usize, bool)> = None;
        let mut best_score: Option<(u32, u32, usize)> = None;
        let mut seen_conds: Vec<usize> = Vec::new();
        for i in (0..n).rev() {
            if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                continue;
            }
            if let Expr::FSelect { cond, yes, no } = self.shader.nodes[i]
                && lks[cond] == 0
                && (lks[yes] ^ lks[no]) != 0
                && !seen_conds.contains(&cond)
            {
                seen_conds.push(cond);
                let mut g_cnt = 0usize;
                let mut gy = 0;
                let mut gn = 0;
                for j in 0..n {
                    if need[j]
                        && self.node_reg[j].is_none()
                        && self.rem_uses[j] > 0
                        && let Expr::FSelect {
                            cond: c,
                            yes: y,
                            no: nn,
                        } = self.shader.nodes[j]
                        && c == cond
                        && (lks[y] ^ lks[nn]) != 0
                    {
                        g_cnt += 1;
                        gy |= lks[y];
                        gn |= lks[nn];
                    }
                }
                let excl_cnt = (gy ^ gn).count_ones();
                if g_cnt == 0 || g_cnt > 4 || excl_cnt == 0 {
                    continue;
                }
                let shared_cnt = (gy & gn).count_ones();
                // Maximize excl_cnt, minimize shared_cnt, break ties by highest i.
                let score = (excl_cnt, u32::MAX - shared_cnt, i);
                if best_score.is_none_or(|b| score > b) {
                    best_score = Some(score);
                    pivot = Some((i, cond, true));
                }
            }
        }
        // In fragment shaders (outside loops), lower a uniform-condition `FSelect`
        // that guards a dynamic `UniformLoad` (with a cheap <= 2-op alternate arm)
        // so uniform early-outs skip index arithmetic and `LOAD.i128` memory reads.
        if pivot.is_none() && self.shader.stage == Stage::Fragment && !self.in_loop {
            let mut is_uniform = vec![false; n];
            let mut has_dyn_uload = vec![false; n];
            for (k, &ek) in self.shader.nodes.iter().enumerate() {
                has_dyn_uload[k] = matches!(
                    ek,
                    Expr::UniformLoad {
                        dynamic_index: Some(_),
                        ..
                    }
                ) || ek.sources().any(|s| has_dyn_uload[s]);
                is_uniform[k] = match ek {
                    Expr::Literal(..) => true,
                    Expr::Input(_, slot) => (4..=59).contains(&slot),
                    Expr::UniformLoad { dynamic_index, .. } => {
                        dynamic_index.is_none_or(|d| is_uniform[d])
                    }
                    Expr::GlobalInvocationX | Expr::LaneId | Expr::ClperOld(..) => false,
                    _ => ek.sources().all(|s| is_uniform[s]),
                };
            }
            for i in (0..n).rev() {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                if let Expr::FSelect { cond, yes, no } = self.shader.nodes[i]
                    && lks[cond] == 0
                    && is_uniform[cond]
                    && (has_dyn_uload[yes] ^ has_dyn_uload[no])
                {
                    let cheap = if has_dyn_uload[yes] { no } else { yes };
                    let mut rc = vec![false; n];
                    rc[cheap] = true;
                    let mut cnt = 0usize;
                    for k in (0..n).rev() {
                        if rc[k] && self.node_reg[k].is_none() {
                            let ek = self.shader.nodes[k];
                            if !self.is_remat(ek) && !matches!(ek, Expr::Input(..)) {
                                cnt += 1;
                                if cnt > 2 {
                                    break;
                                }
                            }
                            for s in ek.sources() {
                                if self.node_reg[s].is_none() {
                                    rc[s] = true;
                                }
                            }
                        }
                    }
                    if cnt <= 2 {
                        pivot = Some((i, cond, false));
                        break;
                    }
                }
            }
        }
        // In vertex shaders (outside loops), lower heavy single-sided `FSelect`
        // groups (one arm <= 3 exclusive ops, the other >= 18 exclusive ALU ops,
        // e.g. optional grass sway or per-vertex lamp lighting) to `BRANCHZ` so
        // untaken warps skip the heavy body completely in both IDVS stages.
        if pivot.is_none()
            && self.shader.stage == Stage::Vertex
            && !self.in_loop
            && !self.wide_regs
            && self.shader.fast_opt
        {
            let mut seen_vs_conds: Vec<usize> = Vec::new();
            for i in 0..n {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                let Expr::FSelect { cond, .. } = self.shader.nodes[i] else {
                    continue;
                };
                if seen_vs_conds.contains(&cond) {
                    continue;
                }
                seen_vs_conds.push(cond);
                let mut g = Vec::new();
                let mut total_stage_selects = 0usize;
                for j in 0..n {
                    if self.live_nodes[j]
                        && self.node_reg[j].is_none()
                        && self.rem_uses[j] > 0
                        && matches!(self.shader.nodes[j], Expr::FSelect { cond: c, .. } if c == cond)
                    {
                        total_stage_selects += 1;
                        if need[j] {
                            g.push(j);
                        }
                    }
                }
                // Only split when the current phase covers every live select on `cond`
                // (avoiding duplicating a shared heavy arm across separate VS output phases).
                if g.is_empty() || g.len() > 4 || g.len() != total_stage_selects {
                    continue;
                }
                let mut in_g = vec![false; n];
                for &id in &g {
                    in_g[id] = true;
                }
                let mut ry = vec![false; n];
                let mut rn = vec![false; n];
                for &id in &g {
                    if let Expr::FSelect { yes, no, .. } = self.shader.nodes[id] {
                        ry[yes] = true;
                        rn[no] = true;
                    }
                }
                for r in [&mut ry, &mut rn] {
                    for k in (0..n).rev() {
                        if r[k] && self.node_reg[k].is_none() {
                            for s in self.shader.nodes[k].sources() {
                                if self.node_reg[s].is_none() {
                                    r[s] = true;
                                }
                            }
                        }
                    }
                }
                // Do not split if `cond` itself depends on an arm (impossible in SSA)
                // or if another unmaterialized `FSelect` sits inside the heavy arm
                // before it has had a chance to split? No, forward order handles inner first.
                let mut out_need = vec![false; n];
                if cond < n && self.node_reg[cond].is_none() {
                    out_need[cond] = true;
                }
                for &t in targets {
                    if t < n && !in_g[t] && self.node_reg[t].is_none() {
                        out_need[t] = true;
                    }
                }
                for k in (0..n).rev() {
                    if out_need[k] && self.node_reg[k].is_none() {
                        for s in self.shader.nodes[k].sources() {
                            if !in_g[s] && self.node_reg[s].is_none() {
                                out_need[s] = true;
                            }
                        }
                    }
                }
                let count_excl = |a: &[bool], b: &[bool]| -> usize {
                    (0..n)
                        .filter(|&k| {
                            a[k] && !b[k]
                                && !out_need[k]
                                && self.node_reg[k].is_none()
                                && !self.is_remat(self.shader.nodes[k])
                                && !matches!(self.shader.nodes[k], Expr::Input(..))
                        })
                        .count()
                };
                let cy = count_excl(&ry, &rn);
                let cn = count_excl(&rn, &ry);
                if (cy >= 18 && cn <= 3) || (cn >= 18 && cy <= 3) {
                    pivot = Some((g[0], cond, false));
                    break;
                }
            }
        }
        // Inside loops, also short-circuit `FSelect` with one cheap side (<= 2 ops)
        // and one heavy exclusive ALU side (>= 6 ops, e.g. `c_mid && (i % 3 == cell_mod3)`).
        if pivot.is_none() && self.in_loop {
            for i in 0..n {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                if let Expr::FSelect { cond, yes, no } = self.shader.nodes[i] {
                    // Only split inside a loop on a condition that is already materialized
                    // (e.g. a hoisted loop-invariant) so we never evaluate and discard an
                    // expensive condition before the branch only to recompute it after merge.
                    if self.node_reg[cond].is_none() {
                        continue;
                    }
                    let mut ry = vec![false; n];
                    let mut rn = vec![false; n];
                    ry[yes] = true;
                    rn[no] = true;
                    for r in [&mut ry, &mut rn] {
                        for k in (0..n).rev() {
                            if r[k] && self.node_reg[k].is_none() {
                                for s in self.shader.nodes[k].sources() {
                                    if self.node_reg[s].is_none() {
                                        r[s] = true;
                                    }
                                }
                            }
                        }
                    }
                    let mut out_need = vec![false; n];
                    for &t in targets {
                        if t < n && t != i && self.node_reg[t].is_none() {
                            out_need[t] = true;
                        }
                    }
                    for k in (0..n).rev() {
                        if out_need[k] && self.node_reg[k].is_none() {
                            for s in self.shader.nodes[k].sources() {
                                if s != i && self.node_reg[s].is_none() {
                                    out_need[s] = true;
                                }
                            }
                        }
                    }
                    let count_excl = |a: &[bool], b: &[bool]| -> usize {
                        (0..n)
                            .filter(|&k| {
                                a[k] && !b[k]
                                    && !out_need[k]
                                    && self.node_reg[k].is_none()
                                    && !self.is_remat(self.shader.nodes[k])
                                    && !matches!(self.shader.nodes[k], Expr::Input(..))
                            })
                            .count()
                    };
                    let cy = count_excl(&ry, &rn);
                    let cn = count_excl(&rn, &ry);
                    if (cy >= 5 && cn <= 1) || (cn >= 5 && cy <= 1) {
                        pivot = Some((i, cond, false));
                        break;
                    }
                }
            }
        }
        let Some((_, cond, is_tex_pivot)) = pivot else {
            return Ok(false);
        };
        self.flush_mat_base_cache();

        let mut group = Vec::new();
        for i in 0..n {
            if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                continue;
            }
            if let Expr::FSelect { cond: c, yes, no } = self.shader.nodes[i]
                && c == cond
                && (!is_tex_pivot || (lks[yes] ^ lks[no]) != 0)
            {
                group.push(i);
            }
        }
        let mut in_group = vec![false; n];
        for &g in &group {
            in_group[g] = true;
        }
        // Leave out selections that only an arm of the others reads.
        let mut outside_need = vec![false; n];
        let roots = targets.iter().chain(&self.later).copied().collect();
        self.mark_needed(&mut outside_need, roots, &in_group);
        group.retain(|&g| outside_need[g]);
        if group.is_empty() || group.len() > 4 {
            return Ok(false);
        }
        in_group.fill(false);
        for &g in &group {
            in_group[g] = true;
            outside_need[g] = false;
        }

        let mut all_y = 0;
        let mut all_n = 0;
        for &g in &group {
            if let Expr::FSelect { yes, no, .. } = self.shader.nodes[g] {
                all_y |= lks[yes];
                all_n |= lks[no];
            }
        }
        let excl = all_y ^ all_n;
        if is_tex_pivot && excl == 0 {
            return Ok(false);
        }

        for i in 0..n {
            if outside_need[i]
                && let Expr::Input(_, slot) = self.shader.nodes[i]
                && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
            {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if (excl & (1 << k)) != 0 {
                    return Ok(false);
                }
            }
        }

        // Hoist shared pure subexpressions used by BOTH `yes` and `no` (e.g. `luv`, `idx`, `band`)
        // plus any lookup shared by both branches ONCE before the ladder.
        let mut reach_y = vec![false; n];
        let mut reach_n = vec![false; n];
        for &g in &group {
            if let Expr::FSelect { yes, no, .. } = self.shader.nodes[g] {
                reach_y[yes] = true;
                reach_n[no] = true;
            }
        }
        for reach in [&mut reach_y, &mut reach_n] {
            for i in (0..n).rev() {
                if reach[i] && self.node_reg[i].is_none() {
                    for s in self.shader.nodes[i].sources() {
                        reach[s] = true;
                    }
                    if let Expr::Input(_, slot) = self.shader.nodes[i]
                        && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
                    {
                        let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                        if k < self.shader.lookups.len() {
                            self.shader.lookups[k].for_each_source(|s| reach[s] = true);
                        }
                    }
                }
            }
        }
        let mut hoist = Vec::new();
        for i in 0..n {
            let shared_arms = reach_y[i] && reach_n[i];
            let shared_vs_out =
                self.shader.stage == Stage::Vertex && (reach_y[i] || reach_n[i]) && outside_need[i];
            if (shared_arms || shared_vs_out)
                && lks[i] == 0
                && self.node_reg[i].is_none()
                && !self.is_remat(self.shader.nodes[i])
                && !matches!(
                    self.shader.nodes[i],
                    Expr::Input(..) | Expr::FCompare(..) | Expr::FSelect { .. }
                )
            {
                hoist.push(i);
            }
        }
        // Its registers are fixed. Loaded in an arm, it could overwrite a value
        // that is needed after the branch.
        if self.shader.stage == Stage::Fragment && !self.point_coord_loaded {
            hoist.extend((0..n).filter(|&i| {
                (reach_y[i] || reach_n[i])
                    && self.node_reg[i].is_none()
                    && matches!(self.shader.nodes[i], Expr::Input(_, slot)
                        if (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot))
            }));
        }
        let shared_lks = all_y & all_n;
        if shared_lks != 0 {
            for (i, node) in self.shader.nodes.iter().enumerate().take(n) {
                if let Expr::Input(_, slot) = *node
                    && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
                {
                    let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                    if (shared_lks & (1 << k)) != 0 {
                        hoist.push(i);
                    }
                }
            }
        }
        if !hoist.is_empty() {
            self.eval_before(&hoist, targets)?;
        }

        let mut live_after_mask = self.reserved_mask;
        for &r in self.pool() {
            if let Some(u) = self.owner[usize::from(r)]
                && (u == TEMP_SENTINEL
                    || outside_need[u]
                    || (self.shader.stage == Stage::Vertex && self.rem_uses[u] > 0)
                    || (self.reserved_mask & (1u64 << r)) != 0)
            {
                live_after_mask |= 1u64 << r;
            }
        }

        let l_join = self.alloc_label();
        let mut dst_regs = Vec::with_capacity(group.len());
        let mut dst_mask = 0u64;
        for _ in 0..group.len() {
            let r = self
                .pool()
                .iter()
                .copied()
                .find(|&r| ((live_after_mask | self.reserved_mask | dst_mask) & (1u64 << r)) == 0)
                .ok_or(error(1, "no destination registers for conditional branch"))?;
            dst_regs.push(r);
            dst_mask |= 1u64 << r;
        }

        let pre_owner = self.owner;
        let pre_node_reg = self.node_reg.clone();
        let pre_rem_uses = (self.shader.stage == Stage::Vertex).then(|| self.rem_uses.clone());
        let pre_reserved = self.reserved_mask;
        let pre_var_done = self.var_done;
        let pre_attr_done = self.attr_done;
        let pre_point_coord = self.point_coord_loaded;
        let pre_tile_loaded = self.tile_loaded;
        let pre_lookup_done = self.lookup_done;
        let pre_pending_dead = self.pending_tex_dead;

        let known = self.later.len();
        self.later.extend_from_slice(targets);
        for &g in &group {
            self.replaced[g] = true;
        }
        // The condition comes first. It may use up a value that the code after
        // the branch reads again, but must not reuse its register.
        self.reserved_mask |= live_after_mask;
        self.emit_branch_target(&group, &dst_regs, live_after_mask, l_join, true, 1)?;
        for &g in &group {
            self.replaced[g] = false;
        }
        self.later.truncate(known);
        self.emit(Op::Label(l_join))?;

        self.reserved_mask = pre_reserved;
        if let Some(rem) = pre_rem_uses {
            self.rem_uses = rem;
        }
        self.var_done = pre_var_done;
        self.attr_done = pre_attr_done;
        self.point_coord_loaded = pre_point_coord;
        self.tile_loaded = pre_tile_loaded;
        self.lookup_done = pre_lookup_done;
        self.pending_tex_dead = pre_pending_dead;
        self.owner = [None; 64];
        self.node_reg = vec![None; n];
        for &r in self.pool() {
            if (live_after_mask & (1u64 << r)) != 0
                && let Some(u) = pre_owner[usize::from(r)]
            {
                self.owner[usize::from(r)] = Some(u);
                if u != TEMP_SENTINEL {
                    self.node_reg[u] = pre_node_reg[u];
                }
            }
        }
        if self.shader.stage == Stage::Vertex {
            for (idx, &node) in self.shader.nodes.iter().enumerate() {
                if self.rem_uses[idx] > 0
                    && self.node_reg[idx].is_none()
                    && let Expr::Input(_, slot) = node
                    && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot)
                {
                    let a = usize::from(slot - ATTRIBUTE_BASE) / 4;
                    if a < self.attr_done.len() {
                        self.attr_done[a] = false;
                    }
                }
            }
        }
        for k in 0..self.shader.lookups.len() {
            if (excl & (1 << k)) != 0 {
                self.lookup_done[k] = true;
            }
        }
        for (&g, &r) in group.iter().zip(&dst_regs) {
            self.bind_node(g, r);
        }
        Ok(true)
    }

    fn alloc_reg(&mut self, avoid_mask: u64, line: usize) -> Result<u8> {
        if let Some(r) = self.free_reg(avoid_mask) {
            return Ok(r);
        }
        self.spill_reg(avoid_mask, line)
    }

    fn free_reg(&self, avoid_mask: u64) -> Option<u8> {
        let avoid = avoid_mask | self.reserved_mask;
        let dead = self.pending_dead_mask();
        // Prefer high registers (r48..r59) then r7..r15 then r0..r6 so r0..r6 stay
        // open for VaryingAddress / StoreVarying / BlendTarget as often as possible.
        // Within that order, prefer registers inside an already-partially-occupied
        // 4-aligned quad (e.g. r56..57 when IDVS reserves r58..59, or the dead `.w`
        // lane of a vec3 attr) so intact 4-aligned quads stay available for vec4
        // `LoadUniform`/`Sample2DInto`/`AttributeInto` without eviction moves.
        let quad_partial = |r: u8| -> bool {
            let base = usize::from(r & !3);
            (base..base + 4)
                .any(|q| self.owner[q].is_some() || (self.reserved_mask & (1u64 << q)) != 0)
        };
        if dead != 0 {
            let strict = avoid | dead;
            for &r in self.pool().iter().rev() {
                if self.owner[usize::from(r)].is_none()
                    && (strict & (1u64 << r)) == 0
                    && quad_partial(r)
                {
                    return Some(r);
                }
            }
            for &r in self.pool().iter().rev() {
                if self.owner[usize::from(r)].is_none() && (strict & (1u64 << r)) == 0 {
                    return Some(r);
                }
            }
        }
        for &r in self.pool().iter().rev() {
            if self.owner[usize::from(r)].is_none() && (avoid & (1u64 << r)) == 0 && quad_partial(r)
            {
                return Some(r);
            }
        }
        self.pool()
            .iter()
            .rev()
            .copied()
            .find(|&r| self.owner[usize::from(r)].is_none() && (avoid & (1u64 << r)) == 0)
    }

    fn alloc_temp(&mut self, avoid_mask: u64, line: usize) -> Result<u8> {
        let r = self.alloc_reg(avoid_mask, line)?;
        self.owner[usize::from(r)] = Some(TEMP_SENTINEL);
        Ok(r)
    }

    fn free_temp(&mut self, r: u8) {
        if self.owner[usize::from(r)] == Some(TEMP_SENTINEL) {
            self.owner[usize::from(r)] = None;
        }
    }

    fn bind_node(&mut self, node: usize, reg: u8) {
        debug_assert!(self.owner[usize::from(reg)].is_none());
        self.owner[usize::from(reg)] = Some(node);
        self.node_reg[node] = Some(reg);
    }

    fn free_node(&mut self, node: usize) {
        if let Some(r) = self.node_reg[node].take()
            && self.owner[usize::from(r)] == Some(node)
        {
            self.owner[usize::from(r)] = None;
        }
    }

    fn dec_use(&mut self, node: usize) {
        if self.rem_uses[node] > 0 {
            self.rem_uses[node] -= 1;
            if self.rem_uses[node] == 0 {
                self.free_node(node);
                if let Some(spills) = &mut self.spills {
                    spills.release(node);
                }
            }
        }
    }

    /// Relocate any live SSA node currently occupying a register in `mask`
    /// to a free register outside `mask | pinned`.
    fn vacate_mask(&mut self, mask: u64, pinned: u64, line: usize) -> Result<()> {
        let avoid = mask | pinned | self.reserved_mask;
        for &r in self.pool() {
            if (mask & (1u64 << r)) == 0 {
                continue;
            }
            match self.owner[usize::from(r)] {
                None => {}
                Some(TEMP_SENTINEL) => {
                    return Err(error(line, "cannot vacate pinned temporary register"));
                }
                Some(node) => {
                    let dst = self.alloc_reg(avoid, line)?;
                    self.emit(Op::Move { dst, src: r })?;
                    self.owner[usize::from(r)] = None;
                    self.owner[usize::from(dst)] = Some(node);
                    self.node_reg[node] = Some(dst);
                }
            }
        }
        Ok(())
    }

    /// Allocate 4 consecutive registers starting at a valid Bifrost staging base,
    /// vacating at most a few live SSA values if no contiguous 4-reg gap exists.
    fn alloc_quad(&mut self, pinned: u64, line: usize) -> Result<u8> {
        let pinned = pinned | self.reserved_mask;
        if let Some(base) = self.quad_hint
            && ((0xfu64 << base) & pinned) == 0
            && (0..4).all(|k| self.owner[usize::from(base + k)].is_none())
        {
            return Ok(base);
        }
        // Fast path: find an already-free 4-reg block (preferring blocks that do
        // not overlap dead lanes of still-in-flight texture lookups).
        let dead = self.pending_dead_mask();
        if dead != 0 {
            let strict = pinned | dead;
            for &base in self.quad_bases() {
                let mask = 0xfu64 << base;
                if (mask & strict) != 0 {
                    continue;
                }
                if (0..4).all(|k| self.owner[usize::from(base + k)].is_none()) {
                    return Ok(base);
                }
            }
        }
        for &base in self.quad_bases() {
            let mask = 0xfu64 << base;
            if (mask & pinned) != 0 {
                continue;
            }
            if (0..4).all(|k| self.owner[usize::from(base + k)].is_none()) {
                return Ok(base);
            }
        }
        // Fallback: choose the block with fewest occupied non-temp regs and vacate them.
        let mut best: Option<(u8, usize)> = None;
        for &base in self.quad_bases() {
            let mask = 0xfu64 << base;
            if (mask & pinned) != 0 {
                continue;
            }
            if (0..4).any(|k| self.owner[usize::from(base + k)] == Some(TEMP_SENTINEL)) {
                continue;
            }
            let busy = (0..4)
                .filter(|&k| self.owner[usize::from(base + k)].is_some())
                .count();
            if best.is_none_or(|(_, b)| busy < b) {
                best = Some((base, busy));
            }
        }
        let (base, _) = best.ok_or(error(line, "no 4-register block available"))?;
        self.vacate_mask(0xfu64 << base, pinned, line)?;
        Ok(base)
    }

    fn emit_attr(&mut self, decl_idx: usize, pinned: u64, line: usize) -> Result<()> {
        self.attr_done[decl_idx] = true;
        let hw_idx = self.attr_hw_slot[decl_idx].ok_or(error(line, "inactive vertex attribute"))?;
        let base = usize::from(ATTRIBUTE_BASE) + 4 * decl_idx;
        let mut lanes = [None; 4];
        for (i, &expr) in self.shader.nodes.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && let Expr::Input(_, slot) = expr
            {
                let s = usize::from(slot);
                if s >= base && s < base + 4 {
                    lanes[s - base] = Some(i);
                }
            }
        }
        let dst_base = self.alloc_quad(pinned, line)?;
        self.emit(Op::AttributeInto {
            index: hw_idx,
            dst_base,
        })?;
        for (l, node_opt) in lanes.into_iter().enumerate() {
            if let Some(n) = node_opt {
                self.bind_node(n, dst_base + l as u8);
            }
        }
        Ok(())
    }

    // Map the same active lanes for an explicit LD_VAR or a renderer preload.
    fn bind_varying_slot(&mut self, hw_slot: u8, dst_base: u8) -> u8 {
        self.var_done[usize::from(hw_slot)] = true;
        let mut lanes = [None; 4];
        for (i, &expr) in self.shader.nodes.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && let Expr::Input(_, slot) = expr
                && (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot)
            {
                let decl_idx = usize::from(slot - GENERAL_VARYING_BASE) / 4;
                let local_lane = usize::from(slot - GENERAL_VARYING_BASE) % 4;
                if let Some((s, lane_off)) = self.var_loc.get(decl_idx).copied().flatten()
                    && s == hw_slot
                    && usize::from(lane_off) + local_lane < 4
                {
                    lanes[usize::from(lane_off) + local_lane] = Some(i);
                }
            }
        }
        let mut components = 0;
        for (lane, node) in lanes.into_iter().enumerate() {
            if let Some(n) = node {
                self.bind_node(n, dst_base + lane as u8);
                components = lane as u8 + 1;
            }
        }
        components
    }

    // On v7 the second RSD message supplies r4..r7 independently of the
    // first varying in r0..r3. VAR_TEX consumes the first two smooth lanes
    // of its hardware slot, with the same implicit LOD and FP32 result as
    // TEXS_2D. Otherwise preload the next smooth varying directly.
    fn preload_second(&mut self) -> Result<u16> {
        use g31_bifrost::raster::FragmentConfig;
        if self.wide_regs || !self.shader.fast_opt {
            return Ok(0);
        }
        if let [lk] = self.shader.lookups.as_slice() {
            if self.tex_skip_mask != 1
                || self.lookup_unit[0] != Some(0)
                || !matches!(
                    lk.kind,
                    lookups::LookupKind::Sample2D | lookups::LookupKind::Bias { .. }
                )
            {
                return Ok(0);
            }
            let [u, v] = lk.uv;
            if lk.kind == lookups::LookupKind::Sample2D
                && let Expr::Input(Type::F32, x) = self.shader.nodes[u]
                && (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&x)
                && (x - GENERAL_VARYING_BASE).is_multiple_of(4)
                && self.shader.nodes[v] == Expr::Input(Type::F32, x + 1)
                && self.rem_uses[u] == 1
                && self.rem_uses[v] == 1
                && let Some((slot, 0)) = self.var_loc[usize::from(x - GENERAL_VARYING_BASE) / 4]
                && slot != 0
                && !self.var_slot_flat[usize::from(slot)]
            {
                self.lookup_done[0] = true;
                self.dec_use(u);
                self.dec_use(v);
                self.bind_lookup_lanes(0, 4);
                self.pending_tex_dead[0] = 0;
                // Start a remaining color interpolation before the first ALU
                // operation that reads one of the preloaded results.
                if slot > 1 && !self.var_slot_flat[1] {
                    self.emit_varying_slot(1, 0, 1)?;
                }
                return Ok(FragmentConfig::var_tex(slot, 0, false, true, false));
            }
            // When slot 0 already supplies both coordinates, TEX can issue in
            // the first clause and the other LD_VAR can run while it is pending.
            if self.node_reg[u].is_some() && self.node_reg[v].is_some() {
                return Ok(0);
            }
        } else if !self.shader.lookups.is_empty() {
            return Ok(0);
        }
        if !self.var_slot_flat[1] && self.var_loc.iter().flatten().any(|&(s, _)| s == 1) {
            let components = self.bind_varying_slot(1, 4);
            if components > 0 {
                return Ok(FragmentConfig::ld_var(1, false, components));
            }
        }
        Ok(0)
    }

    fn emit_varying_slot(&mut self, hw_slot: u8, pinned: u64, line: usize) -> Result<()> {
        let flat = self.var_slot_flat[usize::from(hw_slot)];
        let dst_base = if hw_slot == 0
            && !flat
            && self.ops.is_empty()
            && ((0xfu64 & (pinned | self.reserved_mask)) == 0)
            && (0..4).all(|k| self.owner[k].is_none())
        {
            0
        } else {
            self.alloc_quad(pinned, line)?
        };
        self.emit(Op::InterpolateInto {
            slot: hw_slot,
            dst_base,
            flat,
        })?;
        self.bind_varying_slot(hw_slot, dst_base);
        Ok(())
    }

    fn emit_point_coord(&mut self, pinned: u64, line: usize) -> Result<()> {
        self.point_coord_loaded = true;
        let mut pc_lanes = [None; 2];
        for (i, &expr) in self.shader.nodes.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && let Expr::Input(_, slot) = expr
                && (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot)
            {
                pc_lanes[usize::from(slot - GENERAL_POINT_COORD)] = Some(i);
            }
        }
        self.vacate_mask((1 << 8) | (1 << 9), pinned, line)?;
        self.emit(Op::PointCoord)?;
        for (l, node_opt) in pc_lanes.into_iter().enumerate() {
            if let Some(n) = node_opt {
                self.bind_node(n, 8 + l as u8);
            }
        }
        Ok(())
    }

    fn emit_tile_load(&mut self, pinned: u64, line: usize) -> Result<()> {
        self.tile_loaded = true;
        self.any_tile_load = true;
        let mut lanes = [None; 4];
        for (i, &expr) in self.shader.nodes.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && let Expr::Input(_, slot) = expr
                && (GENERAL_TILE_BASE..GENERAL_TILE_BASE + 4).contains(&slot)
            {
                lanes[usize::from(slot - GENERAL_TILE_BASE)] = Some(i);
            }
        }
        let dst_base = self.alloc_quad(pinned, line)?;
        let qmask = 0xfu64 << dst_base;
        let pixel = self.alloc_temp(pinned | qmask, line)?;
        let mask = self.alloc_temp(pinned | qmask | (1u64 << pixel), line)?;
        let cov = self.alloc_temp(pinned | qmask | (1u64 << pixel) | (1u64 << mask), line)?;
        self.emit(Op::Literal {
            dst: pixel,
            bits: 0xff00_0000,
        })?;
        self.emit(Op::Literal {
            dst: mask,
            bits: 31,
        })?;
        self.emit(Op::Arithmetic {
            dst: cov,
            op: Alu::Bitwise {
                left: 60,
                right: mask,
                op: g31_bifrost::isa::Bitwise::And,
            },
        })?;
        self.free_temp(mask);
        self.emit(Op::LoadTile {
            dst_base,
            pixel,
            cov,
        })?;
        self.free_temp(cov);
        self.free_temp(pixel);
        for (l, node_opt) in lanes.into_iter().enumerate() {
            if let Some(n) = node_opt {
                self.bind_node(n, dst_base + l as u8);
            }
        }
        Ok(())
    }

    /// Build a second topological order for straight-line fragment arithmetic
    /// when source order exhausted the narrow registers. Finish independent
    /// expression chains before starting more of them. Inputs stay lazy and
    /// repeated operands (e.g. x*x) contribute a single dependency.
    fn compact_alu_order(&self, need: &[bool]) -> Vec<usize> {
        let nodes = &self.shader.nodes;
        let pending = |i: usize| {
            need[i]
                && self.node_reg[i].is_none()
                && self.rem_uses[i] != 0
                && !matches!(
                    nodes[i],
                    Expr::Input(..) | Expr::Literal(..) | Expr::UniformLoad { .. }
                )
        };
        let mut users = vec![Vec::new(); nodes.len()];
        let mut waiting = vec![0u8; nodes.len()];
        let mut operands = vec![0u8; nodes.len()];
        let mut ready = Vec::new();
        for (i, &expr) in nodes.iter().enumerate() {
            if !pending(i) {
                continue;
            }
            let mut seen = [usize::MAX; 3];
            for s in expr.sources() {
                if seen.contains(&s) || self.is_remat(nodes[s]) {
                    continue;
                }
                seen[usize::from(operands[i])] = s;
                operands[i] += 1;
                if pending(s) {
                    users[s].push(i);
                    waiting[i] += 1;
                }
            }
            if waiting[i] == 0 {
                ready.push(i);
            }
        }
        let mut order = Vec::with_capacity(nodes.len());
        // Prefer instructions that immediately unblock a consumer, breaking
        // ties by the number of register inputs they can retire and then by
        // later SSA position (closer to the outputs). Keep the search bounded.
        const SEARCH_LIMIT: usize = 64;
        while !ready.is_empty() {
            let candidates = ready.iter().enumerate().rev().take(SEARCH_LIMIT);
            let priority = |&(_, &id): &(usize, &usize)| {
                let unblocks = users[id]
                    .iter()
                    .take(SEARCH_LIMIT)
                    .filter(|&&u| waiting[u] == 1)
                    .count();
                (unblocks, operands[id], id)
            };
            let (pick, _) = candidates.max_by_key(priority).unwrap();
            let i = ready.swap_remove(pick);
            order.push(i);
            for &u in &users[i] {
                waiting[u] -= 1;
                if waiting[u] == 0 {
                    ready.push(u);
                }
            }
        }
        order
    }

    /// Evaluate all not-yet-computed SSA nodes reachable from `targets`.
    fn eval_phase(&mut self, targets: &[usize]) -> Result<()> {
        let n = self.shader.nodes.len();
        'restart: loop {
            let mut need = vec![false; n];
            for &t in targets {
                if t < n && self.node_reg[t].is_none() {
                    need[t] = true;
                }
            }
            let mut need_lookup = [false; MAX_GENERAL_LOOKUPS];
            let mut need_loop = [false; MAX_GENERAL_LOOPS];
            loop {
                for i in (0..n).rev() {
                    if need[i] && self.node_reg[i].is_none() {
                        for s in self.shader.nodes[i].sources() {
                            if self.node_reg[s].is_none() {
                                need[s] = true;
                            }
                        }
                    }
                }
                let mut added = false;
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if need[i]
                        && self.node_reg[i].is_none()
                        && let Expr::Input(_, slot) = e
                    {
                        if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) {
                            let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                            if k < self.shader.lookups.len()
                                && !self.lookup_done[k]
                                && !need_lookup[k]
                            {
                                need_lookup[k] = true;
                                self.shader.lookups[k].for_each_source(|s| {
                                    if self.node_reg[s].is_none() {
                                        need[s] = true;
                                    }
                                });
                                added = true;
                            }
                        } else if let Some(lid) = self.shader.loop_of(e)
                            && !self.loop_done[lid]
                            && !need_loop[lid]
                        {
                            need_loop[lid] = true;
                            added = true;
                        }
                    }
                }
                if !added {
                    break;
                }
            }
            // Emit any needed `GeneralLoop` in program order before evaluating post-loop nodes.
            for (lid, &want) in need_loop.iter().enumerate() {
                if want && !self.loop_done[lid] {
                    let known = self.later.len();
                    self.later.extend_from_slice(targets);
                    self.emit_loop(lid)?;
                    self.later.truncate(known);
                    continue 'restart;
                }
            }
            // Lower conditional texture / uniform-gated dynamic-UBO `FSelect` trees
            // (or heavy loop-internal branches) to `BRANCHZ`.
            let has_dyn_uload = self.shader.stage == Stage::Fragment
                && !self.in_loop
                && need.iter().enumerate().any(|(i, &w)| {
                    w && self.node_reg[i].is_none()
                        && matches!(
                            self.shader.nodes[i],
                            Expr::UniformLoad {
                                dynamic_index: Some(_),
                                ..
                            }
                        )
                });
            if self.branches
                && ((self.shader.stage == Stage::Fragment
                    && (need_lookup.iter().any(|&b| b) || has_dyn_uload))
                    || (self.shader.stage == Stage::Vertex && self.shader.fast_opt)
                    || self.in_loop)
                && self.try_emit_branching_selects(targets, &need)?
            {
                continue 'restart;
            }
            // Pre-issue concurrent vertex attribute loads when register pressure is low
            // so Bifrost hardware overlaps all LD_ATTR messages across scoreboard slots.
            if self.shader.stage == Stage::Vertex {
                let mut attr_need = [false; MAX_ATTRIBUTES];
                let mut attr_lanes = 0usize;
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if need[i]
                        && self.node_reg[i].is_none()
                        && self.rem_uses[i] > 0
                        && let Expr::Input(_, slot) = e
                        && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot)
                    {
                        let d = usize::from(slot - ATTRIBUTE_BASE) / 4;
                        if !self.attr_done[d] {
                            attr_need[d] = true;
                            attr_lanes += 1;
                        }
                    }
                }
                let attr_count = attr_need.iter().filter(|&&b| b).count();
                if attr_count >= 2 && attr_lanes <= 14 {
                    for (d, &want) in attr_need.iter().enumerate() {
                        if want && !self.attr_done[d] {
                            self.emit_attr(d, 0, 1)?;
                        }
                    }
                }
            }
            // Pre-compute lookup dependence so fragment shaders can pre-issue
            // independent `Sample2D` lookups in concurrent waves of 4 (matching
            // scoreboard slots 0..3) both before consumption starts and whenever
            // the stream reaches the next un-emitted lookup wave.
            let mut dep_lookup: Vec<bool> = Vec::new();
            let preissue_tex_wave = |this: &mut Self,
                                     need_lookup: &[bool],
                                     dep_lookup: &[bool],
                                     start_k: usize|
             -> Result<()> {
                // Keep independent lookups together by sampler to preserve texture
                // cache locality. In narrow mode allow up to four same-unit
                // results in flight. Keep the smaller wave for the wide-register
                // fallback to limit pressure on hard-to-allocate shaders.
                let mut total_indep = 0usize;
                let mut unit_mask = 0u32;
                for (k, &want) in need_lookup.iter().enumerate() {
                    if want
                        && matches!(this.shader.lookups[k].kind, lookups::LookupKind::Sample2D)
                        && !dep_lookup[this.shader.lookups[k].uv[0]]
                        && !dep_lookup[this.shader.lookups[k].uv[1]]
                    {
                        total_indep += 1;
                        if let Some(u) = this.lookup_unit[k]
                            && u < 32
                        {
                            unit_mask |= 1u32 << u;
                        }
                    }
                }
                // TEXC also carries a Z coordinate, layer or reference value.
                // Issue a wave only if every source is independent. Keep the
                // wide-register fallback lazy if the extra results do not fit.
                let staged = !this.in_loop
                    && !this.wide_regs
                    && total_indep == 0
                    && need_lookup.iter().enumerate().all(|(k, &want)| {
                        if !want {
                            return true;
                        }
                        let lk = this.shader.lookups[k];
                        let mut independent = matches!(
                            lk.kind,
                            lookups::LookupKind::Volume { .. }
                                | lookups::LookupKind::Shadow { .. }
                                | lookups::LookupKind::Array {
                                    lod: lookups::ArrayLod::Implicit | lookups::ArrayLod::Zero,
                                    ..
                                }
                        );
                        lk.for_each_source(|s| independent &= !dep_lookup[s]);
                        independent
                    });
                let split_by_unit = total_indep >= 4 && unit_mask.count_ones() >= 2;
                let wave_cap = if (split_by_unit && !this.wide_regs) || staged {
                    4
                } else if split_by_unit {
                    2
                } else {
                    5
                };
                let mut batch = [0usize; 5];
                let mut batch_len = 0usize;
                let mut first_unit: Option<u8> = None;
                for (k, &want) in need_lookup.iter().enumerate().skip(start_k) {
                    if want
                        && !this.lookup_done[k]
                        && batch_len < wave_cap
                        && (staged
                            || matches!(this.shader.lookups[k].kind, lookups::LookupKind::Sample2D))
                        && !dep_lookup[this.shader.lookups[k].uv[0]]
                        && !dep_lookup[this.shader.lookups[k].uv[1]]
                    {
                        let u = this.lookup_unit[k];
                        if split_by_unit && batch_len > 0 && first_unit.is_some() && u != first_unit
                        {
                            break;
                        }
                        if first_unit.is_none() {
                            first_unit = u;
                        }
                        batch[batch_len] = k;
                        batch_len += 1;
                    }
                }
                // On 2-tap-per-unit multi-unit waves (e.g. 2+2 trilinear sampling
                // across two large textures), serialize one lookup per wave so only
                // one texture's 16x16 tile footprint occupies Mali-G31's 16 KB L1
                // texture cache at a time across concurrent warps.
                if batch_len < 2 || (split_by_unit && batch_len == 2) {
                    return Ok(());
                }
                let n = this.shader.nodes.len();
                let materialize_sources = |this: &mut Self, k: usize| -> Result<()> {
                    let mut one_need = vec![false; n];
                    this.shader.lookups[k].for_each_source(|src| {
                        if this.node_reg[src].is_none() && this.rem_uses[src] > 0 {
                            one_need[src] = true;
                        }
                    });
                    for i in (0..n).rev() {
                        if one_need[i] && this.node_reg[i].is_none() {
                            for s in this.shader.nodes[i].sources() {
                                if this.node_reg[s].is_none() && this.rem_uses[s] > 0 {
                                    one_need[s] = true;
                                }
                            }
                        }
                    }
                    for i in 0..n {
                        if !one_need[i] || this.node_reg[i].is_some() || this.rem_uses[i] == 0 {
                            continue;
                        }
                        let e = this.shader.nodes[i];
                        if this.is_remat(e)
                            || matches!(e, Expr::Input(..) | Expr::UniformLoad { .. })
                        {
                            continue;
                        }
                        let (r, is_temp) = this.materialize(i, 0)?;
                        if is_temp {
                            this.free_temp(r);
                        }
                    }
                    Ok(())
                };
                // For 4-tap-per-unit waves (e.g. 4+4 `tex_compressed`), keep
                // paired coordinate materialization (`chunks(2)`) so integer/UV
                // arithmetic dual-issues.
                let paired = split_by_unit && !this.wide_regs && batch_len > 2;
                for group in batch[..batch_len].chunks(if paired { 2 } else { 1 }) {
                    for &k in group {
                        if this.lookup_done[k] {
                            continue;
                        }
                        materialize_sources(this, k)?;
                    }
                    for &k in group {
                        if !this.lookup_done[k] {
                            this.emit_lookup(k, 0)?;
                        }
                    }
                }
                Ok(())
            };
            if self.shader.stage == Stage::Fragment
                && need_lookup.iter().filter(|&&b| b).count() >= 2
            {
                dep_lookup = vec![false; n];
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if let Expr::Input(_, slot) = e
                        && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
                    {
                        dep_lookup[i] = true;
                    } else if e.sources().any(|s| dep_lookup[s]) {
                        dep_lookup[i] = true;
                    }
                }
                preissue_tex_wave(self, &need_lookup, &dep_lookup, 0)?;
            } else if self.shader.stage == Stage::Fragment
                && !self.in_loop
                && !self.wide_regs
                && let Some(k) = need_lookup.iter().position(|&want| want)
                && matches!(self.shader.lookups[k].kind, lookups::LookupKind::Sample2D)
                && self.shader.lookups[k].uv.iter().all(|&id| {
                    matches!(self.shader.nodes[id], Expr::Input(_, slot)
                        if (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot))
                })
            {
                // A lone sample with direct varying coordinates can run alongside
                // independent shading math. Leave computed UVs and the high-pressure
                // fallback on the original lazy path.
                self.emit_lookup(k, 0)?;
            }
            // Mark pure condition nodes used solely as `FSelect.cond` so long
            // `if/else if` ladders materialize each condition right before its
            // consuming `FSelect` rather than pinning all N conditions at once.
            let mut only_select_cond = vec![true; n];
            let mut has_select_cond_use = vec![false; n];
            for (i, &e) in self.shader.nodes.iter().enumerate() {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                match e {
                    Expr::FSelect { cond, yes, no } => {
                        has_select_cond_use[cond] = true;
                        only_select_cond[yes] = false;
                        only_select_cond[no] = false;
                    }
                    _ => {
                        for s in e.sources() {
                            only_select_cond[s] = false;
                        }
                    }
                }
            }
            // Also defer `UniformLoad.dynamic_index` expressions (and their
            // `decompose_strided_vec4_index` chains) when used exclusively by
            // `UniformLoad` nodes so `emit_uniform_load` can share a single
            // clamped base address across all rows of a strided vec4 table.
            let mut uload_only = vec![false; n];
            for (i, &e) in self.shader.nodes.iter().enumerate() {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                if let Expr::UniformLoad {
                    dynamic_index: Some(d),
                    ..
                } = e
                {
                    uload_only[d] = true;
                    if let Some((_, sc, cast_in, mul_n, _, _, _)) =
                        decompose_strided_vec4_index(&self.shader.nodes, d)
                    {
                        uload_only[sc] = true;
                        if let Some(c) = cast_in {
                            uload_only[c] = true;
                        }
                        uload_only[mul_n] = true;
                    }
                }
            }
            for (i, &e) in self.shader.nodes.iter().enumerate() {
                if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                    continue;
                }
                if matches!(e, Expr::UniformLoad { .. }) || uload_only[i] {
                    continue;
                }
                for s in e.sources() {
                    uload_only[s] = false;
                }
            }
            // Defer UV-only subexpressions of un-emitted lookups so later lookups'
            // UVs do not pin registers before earlier in-flight lookups are consumed.
            let mut uv_only = vec![false; n];
            if !dep_lookup.is_empty() {
                let mut stack = Vec::new();
                for (k, &want) in need_lookup.iter().enumerate() {
                    if want && !self.lookup_done[k] {
                        for u in self.shader.lookups[k].uv {
                            if u < n && !uv_only[u] && self.node_reg[u].is_none() {
                                uv_only[u] = true;
                                stack.push(u);
                            }
                        }
                    }
                }
                while let Some(id) = stack.pop() {
                    for s in self.shader.nodes[id].sources() {
                        if s < n && need[s] && !uv_only[s] && self.node_reg[s].is_none() {
                            uv_only[s] = true;
                            stack.push(s);
                        }
                    }
                }
                let mut non_uv = vec![false; n];
                let mut nstack = Vec::new();
                for &t in targets {
                    if t < n && !non_uv[t] {
                        non_uv[t] = true;
                        nstack.push(t);
                    }
                }
                for (k, &want) in need_lookup.iter().enumerate() {
                    if want && !self.lookup_done[k] {
                        self.shader.lookups[k].for_each_source(|s| {
                            if !self.shader.lookups[k].uv.contains(&s) && s < n && !non_uv[s] {
                                non_uv[s] = true;
                                nstack.push(s);
                            }
                        });
                    }
                }
                while let Some(id) = nstack.pop() {
                    if let Expr::Input(_, slot) = self.shader.nodes[id]
                        && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
                    {
                        continue;
                    }
                    for s in self.shader.nodes[id].sources() {
                        if s < n && need[s] && !non_uv[s] {
                            non_uv[s] = true;
                            nstack.push(s);
                        }
                    }
                }
                for i in 0..n {
                    if non_uv[i] {
                        uv_only[i] = false;
                    }
                }
            }
            for &t in targets {
                if t < n {
                    only_select_cond[t] = false;
                    uload_only[t] = false;
                    uv_only[t] = false;
                }
            }
            for k in 0..self.shader.lookups.len() {
                if need_lookup[k] {
                    self.shader.lookups[k].for_each_source(|s| {
                        only_select_cond[s] = false;
                        uload_only[s] = false;
                    });
                }
            }
            // Defer `LD_TILE`-dependent nodes until after all independent ALU and
            // texture work so the Bifrost `slot 7` (`ELDEST_COLOUR`) color-lock
            // critical section only spans the final blend math.
            let mut dep_tile = vec![false; n];
            let mut any_tile = false;
            if self.shader.stage == Stage::Fragment && !self.tile_loaded {
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if !need[i] || self.node_reg[i].is_some() || self.rem_uses[i] == 0 {
                        continue;
                    }
                    if matches!(e, Expr::Input(_, slot) if (GENERAL_TILE_BASE..GENERAL_TILE_BASE + 4).contains(&slot))
                        || e.sources().any(|s| dep_tile[s])
                    {
                        dep_tile[i] = true;
                        any_tile = true;
                    }
                }
            }
            let passes: &[bool] = if any_tile { &[false, true] } else { &[false] };
            let order = (self.compact_alu
                && !any_tile
                && self.next_label == 0
                && need_lookup
                    .iter()
                    .enumerate()
                    .all(|(k, &want)| !want || self.lookup_done[k]))
            .then(|| {
                if self.wide_regs {
                    self.spill_order(&need)
                } else {
                    self.compact_alu_order(&need)
                }
            });
            for &tile_pass in passes {
                for pos in 0..order.as_ref().map_or(n, Vec::len) {
                    let i = order.as_ref().map_or(pos, |ids| ids[pos]);
                    if !need[i]
                        || self.node_reg[i].is_some()
                        || self.rem_uses[i] == 0
                        || dep_tile[i] != tile_pass
                    {
                        continue;
                    }
                    let e = self.shader.nodes[i];
                    if self.is_remat(e)
                        || matches!(
                            e,
                            Expr::Input(..) | Expr::UniformLoad { .. } | Expr::FCompare(..)
                        )
                        || (has_select_cond_use[i] && only_select_cond[i])
                        || uload_only[i]
                        || uv_only[i]
                    {
                        // Keep inputs, uniform-buffer loads, and select conditions lazy
                        // until their first consumer so they do not pin registers across
                        // the entire shader.
                        continue;
                    }
                    if !dep_lookup.is_empty() {
                        let mut next_k = None;
                        for s in e.sources() {
                            if let Expr::Input(_, slot) = self.shader.nodes[s]
                                && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
                            {
                                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                                if !self.lookup_done[k] && next_k.is_none_or(|cur| k < cur) {
                                    next_k = Some(k);
                                }
                            }
                        }
                        if let Some(k) = next_k {
                            preissue_tex_wave(self, &need_lookup, &dep_lookup, k)?;
                        }
                    }
                    let (r, is_temp) = self.materialize(i, 0)?;
                    if is_temp {
                        self.free_temp(r);
                    }
                    if !dep_lookup.is_empty() {
                        let dead = self.pending_dead_mask();
                        let has_free_quad = self
                            .quad_bases()
                            .iter()
                            .take(self.aligned_quad_count())
                            .any(|&b| {
                                let qm = 0xfu64 << b;
                                (qm & (self.reserved_mask | dead)) == 0
                                    && (0..4).all(|off| self.owner[usize::from(b + off)].is_none())
                            });
                        let multi_unit_4 = {
                            let mut cnt = 0usize;
                            let mut um = 0u32;
                            for (k, &want) in need_lookup.iter().enumerate() {
                                if want
                                    && matches!(
                                        self.shader.lookups[k].kind,
                                        lookups::LookupKind::Sample2D
                                    )
                                    && !dep_lookup[self.shader.lookups[k].uv[0]]
                                    && !dep_lookup[self.shader.lookups[k].uv[1]]
                                {
                                    cnt += 1;
                                    if let Some(u) = self.lookup_unit[k]
                                        && u < 32
                                    {
                                        um |= 1u32 << u;
                                    }
                                }
                            }
                            cnt >= 4 && um.count_ones() >= 2
                        };
                        if has_free_quad
                            && !multi_unit_4
                            && let Some((next_u, _)) =
                                need_lookup.iter().enumerate().find(|&(k, &want)| {
                                    want && !self.lookup_done[k]
                                        && matches!(
                                            self.shader.lookups[k].kind,
                                            lookups::LookupKind::Sample2D
                                        )
                                        && !dep_lookup[self.shader.lookups[k].uv[0]]
                                        && !dep_lookup[self.shader.lookups[k].uv[1]]
                                })
                        {
                            self.emit_lookup(next_u, 0)?;
                        }
                    }
                }
            }
            // Ensure any still-live target that itself is a bare input/static-load is materialized.
            for &t in targets {
                if t < n
                    && self.rem_uses[t] > 0
                    && self.node_reg[t].is_none()
                    && !self.is_remat(self.shader.nodes[t])
                {
                    let (r, is_temp) = self.materialize(t, 0)?;
                    if is_temp {
                        self.free_temp(r);
                    }
                }
            }
            break 'restart;
        }
        Ok(())
    }

    #[inline]
    fn promoted_slot_for_word(&self, word: u16) -> Option<u8> {
        self.promoted_push
            .binary_search_by_key(&word, |&(w, _)| w)
            .ok()
            .map(|i| self.promoted_push[i].1)
    }

    #[inline]
    fn promoted_push_slot(&self, expr: Expr) -> Option<u8> {
        if self.promoted_push.is_empty() {
            return None;
        }
        let w = static_uniform_linked_word(
            self.shader,
            &self.uniform_linked_word,
            &self.ubo_linked_word,
            expr,
        )?;
        self.promoted_slot_for_word(w)
    }

    fn is_remat(&self, expr: Expr) -> bool {
        matches!(expr, Expr::Literal(..) | Expr::Input(_, 4..=59))
            || self.promoted_push_slot(expr).is_some()
    }

    /// Materialize `node` into a register. Returns `(reg, is_temp)`.
    /// Temp registers (for rematerialized literals/FAU push words) must be
    /// freed by the caller via `free_temp` immediately after emitting the consumer.
    fn materialize(&mut self, node: usize, pinned: u64) -> Result<(u8, bool)> {
        if let Some(r) = self.node_reg[node] {
            if let Expr::Input(_, slot) = self.shader.nodes[node]
                && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
            {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if k < self.pending_tex_dead.len() {
                    self.pending_tex_dead[k] = 0;
                }
            }
            return Ok((r, false));
        }
        let expr = self.shader.nodes[node];
        let line = self.shader.lines[node];
        if let Some(offset) = self.spills.as_ref().and_then(|s| s.offset(node)) {
            let reg = self.alloc_reg(pinned, line)?;
            self.emit(Op::ThreadLocal {
                reg,
                offset,
                store: false,
            })?;
            self.bind_node(node, reg);
            return Ok((reg, false));
        }
        match expr {
            Expr::Literal(_, bits) => {
                let r = self.alloc_temp(pinned, line)?;
                self.emit(Op::Literal { dst: r, bits })?;
                Ok((r, true))
            }
            Expr::Input(_, slot @ 4..=59) => {
                let word = self.push_map[usize::from(slot - 4)];
                let r = self.alloc_temp(pinned, line)?;
                self.emit(Op::Push { dst: r, word })?;
                Ok((r, true))
            }
            Expr::Input(_, slot)
                if self.shader.stage == Stage::Vertex
                    && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot) =>
            {
                let decl_idx = usize::from(slot - ATTRIBUTE_BASE) / 4;
                if !self.attr_done[decl_idx] {
                    self.emit_attr(decl_idx, pinned, line)?;
                }
                let r = self.node_reg[node]
                    .ok_or(error(line, "vertex attribute lane missing after load"))?;
                Ok((r, false))
            }
            Expr::Input(_, slot)
                if self.shader.stage == Stage::Fragment
                    && (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot) =>
            {
                let decl_idx = usize::from(slot - GENERAL_VARYING_BASE) / 4;
                let (hw_slot, _) = self
                    .var_loc
                    .get(decl_idx)
                    .copied()
                    .flatten()
                    .ok_or(error(line, "inactive fragment varying"))?;
                if !self.var_done[usize::from(hw_slot)] {
                    self.emit_varying_slot(hw_slot, pinned, line)?;
                }
                let r = self.node_reg[node].ok_or(error(
                    line,
                    "fragment varying lane missing after interpolate",
                ))?;
                Ok((r, false))
            }
            Expr::Input(_, slot)
                if self.shader.stage == Stage::Fragment
                    && (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot) =>
            {
                if !self.point_coord_loaded {
                    self.emit_point_coord(pinned, line)?;
                }
                let r = self.node_reg[node].ok_or(error(line, "gl_PointCoord lane missing"))?;
                Ok((r, false))
            }
            Expr::Input(_, GENERAL_FRAG_COORD_X) if self.shader.stage == Stage::Fragment => {
                let mask = self.alloc_temp(pinned, line)?;
                self.emit(Op::Literal {
                    dst: mask,
                    bits: 0xFFFF,
                })?;
                let xi = self.alloc_temp(pinned | (1u64 << mask), line)?;
                self.emit(Op::Arithmetic {
                    dst: xi,
                    op: Alu::Bitwise {
                        left: 59,
                        right: mask,
                        op: g31_bifrost::isa::Bitwise::And,
                    },
                })?;
                self.free_temp(mask);
                self.emit(Op::Arithmetic {
                    dst: xi,
                    op: Alu::IntegerToFloat {
                        src: xi,
                        signed: false,
                    },
                })?;
                let half = self.alloc_temp(pinned | (1u64 << xi), line)?;
                self.emit(Op::Literal {
                    dst: half,
                    bits: 0.5f32.to_bits(),
                })?;
                let dst = self.alloc_reg(pinned | (1u64 << xi) | (1u64 << half), line)?;
                self.emit(Op::Arithmetic {
                    dst,
                    op: Alu::FAdd(xi, half),
                })?;
                self.free_temp(half);
                self.free_temp(xi);
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Floor(inner) | Expr::FloatToInt { input: inner, .. }
                if self.shader.stage == Stage::Fragment
                    && self.node_reg[inner].is_none()
                    && matches!(
                        self.shader.nodes[inner],
                        Expr::Input(_, GENERAL_FRAG_COORD_X)
                    ) =>
            {
                let mask = self.alloc_temp(pinned, line)?;
                self.emit(Op::Literal {
                    dst: mask,
                    bits: 0xffff,
                })?;
                let dst = self.alloc_reg(pinned | (1u64 << mask), line)?;
                self.emit(Op::Arithmetic {
                    dst,
                    op: Alu::Bitwise {
                        left: 59,
                        right: mask,
                        op: g31_bifrost::isa::Bitwise::And,
                    },
                })?;
                self.free_temp(mask);
                // Truncating the nonnegative half-pixel center is exactly the
                // raw x index. Only floor() needs a floating-point result.
                if matches!(expr, Expr::Floor(_)) {
                    self.emit(Op::Arithmetic {
                        dst,
                        op: Alu::IntegerToFloat {
                            src: dst,
                            signed: false,
                        },
                    })?;
                }
                self.dec_use(inner);
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Input(_, GENERAL_FRAG_COORD_Y) if self.shader.stage == Stage::Fragment => {
                let y_slot = self
                    .frag_coord_y_slot
                    .ok_or(error(line, "missing gl_FragCoord.y push slots"))?;
                let s16 = self.alloc_temp(pinned, line)?;
                self.emit(Op::Literal { dst: s16, bits: 16 })?;
                let yi = self.alloc_temp(pinned | (1u64 << s16), line)?;
                self.emit(Op::Arithmetic {
                    dst: yi,
                    op: Alu::Bitwise {
                        left: 59,
                        right: s16,
                        op: g31_bifrost::isa::Bitwise::Shr,
                    },
                })?;
                self.free_temp(s16);
                self.emit(Op::Arithmetic {
                    dst: yi,
                    op: Alu::IntegerToFloat {
                        src: yi,
                        signed: false,
                    },
                })?;
                let scale = self.alloc_temp(pinned | (1u64 << yi), line)?;
                self.emit(Op::Push {
                    dst: scale,
                    word: y_slot,
                })?;
                let bias = self.alloc_temp(pinned | (1u64 << yi) | (1u64 << scale), line)?;
                self.emit(Op::Push {
                    dst: bias,
                    word: y_slot + 1,
                })?;
                let dst = self.alloc_reg(
                    pinned | (1u64 << yi) | (1u64 << scale) | (1u64 << bias),
                    line,
                )?;
                self.emit(Op::Arithmetic {
                    dst,
                    op: Alu::Fma(yi, scale, bias),
                })?;
                self.free_temp(bias);
                self.free_temp(scale);
                self.free_temp(yi);
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Input(_, slot @ (GENERAL_FRAG_COORD_Z | GENERAL_FRAG_COORD_W))
                if self.shader.stage == Stage::Fragment =>
            {
                let dst = self.alloc_reg(pinned, line)?;
                self.emit(Op::FragCoordInto {
                    dst,
                    w: slot == GENERAL_FRAG_COORD_W,
                })?;
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Input(_, GENERAL_FACING) if self.shader.stage == Stage::Fragment => {
                let dst = self.alloc_reg(pinned, line)?;
                self.emit(Op::Move { dst, src: 58 })?;
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Input(_, GENERAL_INSTANCE_ID) if self.shader.stage == Stage::Vertex => {
                let dst = self.alloc_reg(pinned, line)?;
                self.emit(Op::Move { dst, src: 62 })?;
                if let Some(word) = self.instance_id_slot {
                    let tmp = self.alloc_temp(pinned | (1u64 << dst), line)?;
                    self.emit(Op::Push { dst: tmp, word })?;
                    self.emit(Op::Arithmetic {
                        dst,
                        op: Alu::Add(dst, tmp),
                    })?;
                    self.free_temp(tmp);
                }
                self.bind_node(node, dst);
                Ok((dst, false))
            }
            Expr::Input(_, slot) if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) => {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if !self.lookup_done[k] {
                    self.emit_lookup(k, pinned)?;
                }
                let r = self.node_reg[node]
                    .ok_or(error(line, "texture lookup lane missing after sample"))?;
                Ok((r, false))
            }
            Expr::Input(_, GENERAL_LOOP_VAR_BASE..) => {
                Err(error(line, "loop value missing register"))
            }
            Expr::Input(_, slot)
                if self.shader.stage == Stage::Fragment
                    && (GENERAL_TILE_BASE..GENERAL_TILE_BASE + 4).contains(&slot) =>
            {
                if !self.tile_loaded {
                    self.emit_tile_load(pinned, line)?;
                }
                let r = self.node_reg[node]
                    .ok_or(error(line, "tilebuffer lane missing after LD_TILE"))?;
                Ok((r, false))
            }
            Expr::UniformLoad {
                base_word,
                dynamic_index,
                stride_words,
                lane,
                array_len,
            } => {
                if let Some(word) = self.promoted_push_slot(expr) {
                    let r = self.alloc_temp(pinned, line)?;
                    self.emit(Op::Push { dst: r, word })?;
                    return Ok((r, true));
                }
                self.emit_uniform_load(
                    node,
                    base_word,
                    dynamic_index,
                    stride_words,
                    lane,
                    array_len,
                    pinned,
                    line,
                )?;
                let r = self.node_reg[node]
                    .ok_or(error(line, "uniform buffer lane missing after load"))?;
                Ok((r, false))
            }
            _ => {
                self.eval_alu_node(node, pinned)?;
                let r = self.node_reg[node].ok_or(error(line, "node missing after eval"))?;
                Ok((r, false))
            }
        }
    }

    fn emit_lookup(&mut self, k: usize, pinned: u64) -> Result<()> {
        self.lookup_done[k] = true;
        let lookup = self.shader.lookups[k];
        let unit = self.lookup_unit[k].ok_or(error(lookup.line, "inactive texture lookup"))?;
        let u_bits = u32::from(unit) | (u32::from(unit) << 4);
        // Reserve one free aligned quad while computing UV operands if enough
        // free registers exist outside it, so UV temps do not split the quad.
        let dead = self.pending_dead_mask();
        let reserved_quad_mask =
            if self.node_reg[lookup.uv[0]].is_none() || self.node_reg[lookup.uv[1]].is_none() {
                self.quad_bases()
                    .iter()
                    .take(self.aligned_quad_count())
                    .copied()
                    .find_map(|b| {
                        let qm = 0xfu64 << b;
                        if (qm & (pinned | self.reserved_mask | dead)) == 0
                            && (0..4).all(|off| self.owner[usize::from(b + off)].is_none())
                        {
                            let outside_free = self
                                .pool()
                                .iter()
                                .filter(|&&r| {
                                    ((qm | pinned | self.reserved_mask | dead) & (1u64 << r)) == 0
                                        && self.owner[usize::from(r)].is_none()
                                })
                                .count();
                            (outside_free >= 4).then_some(qm)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0)
            } else {
                0
            };
        let uv_pin = pinned | reserved_quad_mask;
        let (ru, tu) = self.materialize(lookup.uv[0], uv_pin)?;
        let pin_u = pinned | (1u64 << ru);
        let (rv, tv) = self.materialize(lookup.uv[1], uv_pin | (1u64 << ru))?;
        let pin_uv = pin_u | (1u64 << rv);
        let dst_base = match lookup.kind {
            lookups::LookupKind::Sample2D if unit >= SHORT_UNITS => {
                self.emit_access(lookups::Access::PLAIN, unit, [ru, rv], pin_uv, lookup.line)?
            }
            lookups::LookupKind::Sample2D => {
                let dst_base = self.alloc_quad(pin_uv, lookup.line)?;
                self.emit(Op::Sample2DInto {
                    unit,
                    dst_base,
                    uv: [ru, rv],
                    skip: (self.tex_skip_mask & (1 << k)) != 0,
                })?;
                dst_base
            }
            lookups::LookupKind::Bias { bias } | lookups::LookupKind::Lod { lod: bias } => {
                let is_bias = matches!(lookup.kind, lookups::LookupKind::Bias { .. });
                let desc = (if is_bias { 0xf458_7800 } else { 0xf448_7800 }) | u_bits;
                if let Expr::Literal(Type::F32, bits) = self.shader.nodes[bias] {
                    self.dec_use(bias);
                    let fixed88 = ((f32::from_bits(bits).clamp(-16.0, 16.0) * 256.0).round() as i32
                        as u32)
                        & 0xffff;
                    let dst_base = self.alloc_quad(pin_uv, lookup.line)?;
                    self.emit(Op::Literal {
                        dst: dst_base,
                        bits: fixed88,
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: desc,
                    })?;
                    self.emit(Op::Texc {
                        dst_base,
                        uv: [ru, rv],
                        desc_reg: dst_base + 1,
                        sr_count: 1,
                        implicit_lod: is_bias,
                    })?;
                    dst_base
                } else {
                    let (rlod, tlod) = self.materialize(bias, pin_uv)?;
                    let pin_all = pin_uv | (1u64 << rlod);
                    let dst_base = self.alloc_quad(pin_all, lookup.line)?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: (-16.0f32).to_bits(),
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::FMax(rlod, dst_base + 1),
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: 16.0f32.to_bits(),
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::FMin(dst_base, dst_base + 1),
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: 256.0f32.to_bits(),
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::FMul(dst_base, dst_base + 1),
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::FloatToInt {
                            src: dst_base,
                            signed: true,
                        },
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: 0xffff,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::Bitwise {
                            left: dst_base,
                            right: dst_base + 1,
                            op: g31_bifrost::isa::Bitwise::And,
                        },
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: desc,
                    })?;
                    self.emit(Op::Texc {
                        dst_base,
                        uv: [ru, rv],
                        desc_reg: dst_base + 1,
                        sr_count: 1,
                        implicit_lod: is_bias,
                    })?;
                    if tlod {
                        self.free_temp(rlod);
                    } else {
                        self.dec_use(bias);
                    }
                    dst_base
                }
            }
            lookups::LookupKind::Grad { ddx, ddy } => {
                let (rdx0, tdx0) = self.materialize(ddx[0], pin_uv)?;
                let p1 = pin_uv | (1u64 << rdx0);
                let (rdx1, tdx1) = self.materialize(ddx[1], p1)?;
                let p2 = p1 | (1u64 << rdx1);
                let (rdy0, tdy0) = self.materialize(ddy[0], p2)?;
                let p3 = p2 | (1u64 << rdy0);
                let (rdy1, tdy1) = self.materialize(ddy[1], p3)?;
                let p4 = p3 | (1u64 << rdy1);
                let dst_base = self.alloc_quad(p4, lookup.line)?;
                self.emit(Op::Move {
                    dst: dst_base,
                    src: rdy0,
                })?;
                self.emit(Op::Move {
                    dst: dst_base + 1,
                    src: rdy1,
                })?;
                self.emit(Op::Literal {
                    dst: dst_base + 2,
                    bits: 0xf409_c800 | u_bits,
                })?;
                self.emit(Op::Texc {
                    dst_base,
                    uv: [rdx0, rdx1],
                    desc_reg: dst_base + 2,
                    sr_count: 2,
                    implicit_lod: false,
                })?;
                self.emit(Op::Literal {
                    dst: dst_base + 1,
                    bits: 0xf448_7800 | u_bits,
                })?;
                self.emit(Op::Texc {
                    dst_base,
                    uv: [ru, rv],
                    desc_reg: dst_base + 1,
                    sr_count: 1,
                    implicit_lod: false,
                })?;
                for (r, tmp, nid) in [
                    (rdx0, tdx0, ddx[0]),
                    (rdx1, tdx1, ddx[1]),
                    (rdy0, tdy0, ddy[0]),
                    (rdy1, tdy1, ddy[1]),
                ] {
                    if tmp {
                        self.free_temp(r);
                    } else {
                        self.dec_use(nid);
                    }
                }
                dst_base
            }
            lookups::LookupKind::Fetch { lod, layer: None } => {
                let desc = 0xf418_6800 | u_bits;
                if let Expr::Literal(Type::I32 | Type::U32, w) = self.shader.nodes[lod] {
                    self.dec_use(lod);
                    let dst_base = self.alloc_quad(pin_uv, lookup.line)?;
                    self.emit(Op::Literal {
                        dst: dst_base,
                        bits: w.wrapping_shl(8),
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: desc,
                    })?;
                    self.emit(Op::Texc {
                        dst_base,
                        uv: [ru, rv],
                        desc_reg: dst_base + 1,
                        sr_count: 1,
                        implicit_lod: false,
                    })?;
                    dst_base
                } else {
                    let (rlod, tlod) = self.materialize(lod, pin_uv)?;
                    let pin_all = pin_uv | (1u64 << rlod);
                    let dst_base = self.alloc_quad(pin_all, lookup.line)?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: 8,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::Bitwise {
                            left: rlod,
                            right: dst_base + 1,
                            op: g31_bifrost::isa::Bitwise::Shl,
                        },
                    })?;
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: desc,
                    })?;
                    self.emit(Op::Texc {
                        dst_base,
                        uv: [ru, rv],
                        desc_reg: dst_base + 1,
                        sr_count: 1,
                        implicit_lod: false,
                    })?;
                    if tlod {
                        self.free_temp(rlod);
                    } else {
                        self.dec_use(lod);
                    }
                    dst_base
                }
            }
            lookups::LookupKind::Fetch {
                lod,
                layer: Some(layer),
            } => {
                // Mesa pan_nir_lower_tex.c: BIFROST_TEX_OP_FETCH + array=1
                // (0xf41a_6800), SR0 = BI_TEX_SR_LOD (lod << 8), SR1 = BI_TEX_SR_ARRAY (u32 layer).
                let desc = 0xf41a_6800 | u_bits;
                let (lod_lit, lod_reg) =
                    if let Expr::Literal(Type::I32 | Type::U32, w) = self.shader.nodes[lod] {
                        self.dec_use(lod);
                        (Some(w), None)
                    } else {
                        let (r, tmp) = self.materialize(lod, pin_uv)?;
                        (None, Some((r, tmp)))
                    };
                let pin1 = pin_uv | lod_reg.map_or(0, |(r, _)| 1u64 << r);
                let (layer_lit, layer_reg) =
                    if let Expr::Literal(Type::I32 | Type::U32, w) = self.shader.nodes[layer] {
                        self.dec_use(layer);
                        (Some(w), None)
                    } else {
                        let (r, tmp) = self.materialize(layer, pin1)?;
                        (None, Some((r, tmp)))
                    };
                let pin_all = pin1 | layer_reg.map_or(0, |(r, _)| 1u64 << r);
                let dst_base = self.alloc_quad(pin_all, lookup.line)?;
                if let Some(w) = lod_lit {
                    self.emit(Op::Literal {
                        dst: dst_base,
                        bits: w.wrapping_shl(8),
                    })?;
                } else if let Some((rlod, _)) = lod_reg {
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: 8,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: dst_base,
                        op: Alu::Bitwise {
                            left: rlod,
                            right: dst_base + 1,
                            op: g31_bifrost::isa::Bitwise::Shl,
                        },
                    })?;
                }
                if let Some(w) = layer_lit {
                    self.emit(Op::Literal {
                        dst: dst_base + 1,
                        bits: w,
                    })?;
                } else if let Some((rlayer, _)) = layer_reg {
                    self.emit(Op::Move {
                        dst: dst_base + 1,
                        src: rlayer,
                    })?;
                }
                self.emit(Op::Literal {
                    dst: dst_base + 2,
                    bits: desc,
                })?;
                self.emit(Op::Texc {
                    dst_base,
                    uv: [ru, rv],
                    desc_reg: dst_base + 2,
                    sr_count: 2,
                    implicit_lod: false,
                })?;
                if let Some((rlayer, tlayer)) = layer_reg {
                    if tlayer {
                        self.free_temp(rlayer);
                    } else {
                        self.dec_use(layer);
                    }
                }
                if let Some((rlod, tlod)) = lod_reg {
                    if tlod {
                        self.free_temp(rlod);
                    } else {
                        self.dec_use(lod);
                    }
                }
                dst_base
            }
            lookups::LookupKind::Volume { z } | lookups::LookupKind::Shadow { reference: z } => {
                // Mesa pan_nir_lower_tex.c, BI_TEX_SR_Z_COORD / BI_TEX_SR_SHADOW.
                // Each uses one FP32 staging register with implicit LOD. The
                // shadow operation writes only the scalar comparison result.
                let desc = match lookup.kind {
                    lookups::LookupKind::Volume { .. } => 0xf47c_7800,
                    _ => 0x1479_7800,
                } | u_bits;
                let (rz, tz) = self.materialize(z, pin_uv | reserved_quad_mask)?;
                let dst_base = self.alloc_quad(pin_uv | (1u64 << rz), lookup.line)?;
                self.emit(Op::Move {
                    dst: dst_base,
                    src: rz,
                })?;
                self.emit(Op::Literal {
                    dst: dst_base + 1,
                    bits: desc,
                })?;
                self.emit(Op::Texc {
                    dst_base,
                    uv: [ru, rv],
                    desc_reg: dst_base + 1,
                    sr_count: 1,
                    implicit_lod: true,
                })?;
                if tz {
                    self.free_temp(rz);
                } else {
                    self.dec_use(z);
                }
                dst_base
            }
            lookups::LookupKind::Any(access) => {
                self.emit_access(access, unit, [ru, rv], pin_uv, lookup.line)?
            }
            lookups::LookupKind::Array { layer, lod } => match lod {
                lookups::ArrayLod::Implicit | lookups::ArrayLod::Zero => {
                    let zero_lod = matches!(lod, lookups::ArrayLod::Zero);
                    let desc = (if zero_lod { 0xf46a_7800 } else { 0xf47a_7800 }) | u_bits;
                    if let Expr::Literal(Type::F32, bits) = self.shader.nodes[layer] {
                        self.dec_use(layer);
                        let idx = (f32::from_bits(bits).max(0.0) + 0.5) as u32;
                        let dst_base = self.alloc_quad(pin_uv, lookup.line)?;
                        self.emit(Op::Literal {
                            dst: dst_base,
                            bits: idx,
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: desc,
                        })?;
                        self.emit(Op::Texc {
                            dst_base,
                            uv: [ru, rv],
                            desc_reg: dst_base + 1,
                            sr_count: 1,
                            implicit_lod: !zero_lod,
                        })?;
                        dst_base
                    } else {
                        let (rlayer, tlayer) = self.materialize(layer, pin_uv)?;
                        let pin_all = pin_uv | (1u64 << rlayer);
                        let dst_base = self.alloc_quad(pin_all, lookup.line)?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: 0.5f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FAdd(rlayer, dst_base + 1),
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: 0.0f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FMax(dst_base, dst_base + 1),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FloatToInt {
                                src: dst_base,
                                signed: false,
                            },
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: desc,
                        })?;
                        self.emit(Op::Texc {
                            dst_base,
                            uv: [ru, rv],
                            desc_reg: dst_base + 1,
                            sr_count: 1,
                            implicit_lod: !zero_lod,
                        })?;
                        if tlayer {
                            self.free_temp(rlayer);
                        } else {
                            self.dec_use(layer);
                        }
                        dst_base
                    }
                }
                lookups::ArrayLod::Bias(bias) | lookups::ArrayLod::Explicit(bias) => {
                    let is_bias = matches!(lod, lookups::ArrayLod::Bias(_));
                    let desc = (if is_bias { 0xf45a_7800 } else { 0xf44a_7800 }) | u_bits;
                    let (bias_lit, bias_reg) =
                        if let Expr::Literal(Type::F32, bits) = self.shader.nodes[bias] {
                            self.dec_use(bias);
                            let fixed88 = ((f32::from_bits(bits).clamp(-16.0, 16.0) * 256.0).round()
                                as i32 as u32)
                                & 0xffff;
                            (Some(fixed88), None)
                        } else {
                            let (r, tmp) = self.materialize(bias, pin_uv)?;
                            (None, Some((r, tmp)))
                        };
                    let pin1 = pin_uv | bias_reg.map_or(0, |(r, _)| 1u64 << r);
                    let (layer_lit, layer_reg) =
                        if let Expr::Literal(Type::F32, bits) = self.shader.nodes[layer] {
                            self.dec_use(layer);
                            let idx = (f32::from_bits(bits).max(0.0) + 0.5) as u32;
                            (Some(idx), None)
                        } else {
                            let (r, tmp) = self.materialize(layer, pin1)?;
                            (None, Some((r, tmp)))
                        };
                    let pin_all = pin1 | layer_reg.map_or(0, |(r, _)| 1u64 << r);
                    let dst_base = self.alloc_quad(pin_all, lookup.line)?;
                    if let Some(fixed88) = bias_lit {
                        self.emit(Op::Literal {
                            dst: dst_base,
                            bits: fixed88,
                        })?;
                    } else if let Some((rbias, _)) = bias_reg {
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: (-16.0f32).to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FMax(rbias, dst_base + 1),
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: 16.0f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FMin(dst_base, dst_base + 1),
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: 256.0f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FMul(dst_base, dst_base + 1),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::FloatToInt {
                                src: dst_base,
                                signed: true,
                            },
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: 0xffff,
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base,
                            op: Alu::Bitwise {
                                left: dst_base,
                                right: dst_base + 1,
                                op: g31_bifrost::isa::Bitwise::And,
                            },
                        })?;
                    }
                    if let Some(idx) = layer_lit {
                        self.emit(Op::Literal {
                            dst: dst_base + 1,
                            bits: idx,
                        })?;
                    } else if let Some((rlayer, _)) = layer_reg {
                        self.emit(Op::Literal {
                            dst: dst_base + 2,
                            bits: 0.5f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base + 1,
                            op: Alu::FAdd(rlayer, dst_base + 2),
                        })?;
                        self.emit(Op::Literal {
                            dst: dst_base + 2,
                            bits: 0.0f32.to_bits(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base + 1,
                            op: Alu::FMax(dst_base + 1, dst_base + 2),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: dst_base + 1,
                            op: Alu::FloatToInt {
                                src: dst_base + 1,
                                signed: false,
                            },
                        })?;
                    }
                    self.emit(Op::Literal {
                        dst: dst_base + 2,
                        bits: desc,
                    })?;
                    self.emit(Op::Texc {
                        dst_base,
                        uv: [ru, rv],
                        desc_reg: dst_base + 2,
                        sr_count: 2,
                        implicit_lod: is_bias,
                    })?;
                    if let Some((rlayer, tlayer)) = layer_reg {
                        if tlayer {
                            self.free_temp(rlayer);
                        } else {
                            self.dec_use(layer);
                        }
                    }
                    if let Some((rbias, tbias)) = bias_reg {
                        if tbias {
                            self.free_temp(rbias);
                        } else {
                            self.dec_use(bias);
                        }
                    }
                    dst_base
                }
            },
        };
        if tu {
            self.free_temp(ru);
        } else {
            self.dec_use(lookup.uv[0]);
        }
        if tv {
            self.free_temp(rv);
        } else {
            self.dec_use(lookup.uv[1]);
        }
        self.bind_lookup_lanes(k, dst_base);
        Ok(())
    }

    /// Get where a vertex shader stores this output, in r4 to r6.
    fn varying_address(&mut self, slot: usize) -> Result<()> {
        if slot < 16 {
            return self.emit(Op::VaryingAddress(slot as u8));
        }
        self.emit(Op::Literal {
            dst: 4,
            bits: slot as u32,
        })?;
        self.emit(Op::VaryingAddressOf(4))
    }

    /// A lookup with any operands. They have to be in this order in front of
    /// the result: third coordinate, level, depth to compare, layer, offset.
    fn emit_access(
        &mut self,
        access: lookups::Access,
        unit: u8,
        uv: [u8; 2],
        pinned: u64,
        line: usize,
    ) -> Result<u8> {
        use lookups::ArrayLod;
        let fixed = |v: f32| ((v.clamp(-16.0, 16.0) * 256.0).round() as i32 as u32) & 0xffff;
        // What becomes of the number in a node.
        #[derive(Clone, Copy)]
        enum Form {
            Float,
            /// Level as 8:8 fixed point.
            Level,
            /// Level of a texel, in the same place.
            Texel,
            Layer,
        }
        let level = match access.lod {
            ArrayLod::Bias(v) | ArrayLod::Explicit(v) if access.fetch => Some((v, Form::Texel)),
            ArrayLod::Bias(v) | ArrayLod::Explicit(v) => Some((v, Form::Level)),
            ArrayLod::Implicit | ArrayLod::Zero => None,
        };
        let operands = [
            access.z.map(|v| (v, Form::Float)),
            level,
            access.reference.map(|v| (v, Form::Float)),
            access.layer.map(|v| (v, Form::Layer)),
        ];
        let mut pins = pinned;
        let mut sources = Vec::with_capacity(4);
        for (node, form) in operands.into_iter().flatten() {
            if let Expr::Literal(_, bits) = self.shader.nodes[node] {
                self.dec_use(node);
                let number = f32::from_bits(bits);
                sources.push(Err(match form {
                    Form::Float => bits,
                    Form::Level => fixed(number),
                    Form::Texel => bits.wrapping_shl(8),
                    Form::Layer => (number.max(0.0) + 0.5) as u32,
                }));
                continue;
            }
            let (reg, temporary) = self.materialize(node, pins)?;
            pins |= 1u64 << reg;
            sources.push(Ok((reg, form, temporary, node)));
        }
        sources.extend(access.offset.map(Err));
        let count = sources.len() as u8;
        if count > 3 {
            return Err(error(line, "too many operands of a texture lookup"));
        }
        let base = self.alloc_quad(pins, line)?;
        // The place of the description holds constants until then.
        let spare = base + count;
        for (dst, source) in (base..).zip(&sources) {
            let (src, form) = match *source {
                Err(bits) => {
                    self.emit(Op::Literal { dst, bits })?;
                    continue;
                }
                Ok((src, form, ..)) => (src, form),
            };
            let literal = |this: &mut Self, bits| this.emit(Op::Literal { dst: spare, bits });
            let arithmetic = |this: &mut Self, op| this.emit(Op::Arithmetic { dst, op });
            match form {
                Form::Float => self.emit(Op::Move { dst, src })?,
                Form::Level => {
                    literal(self, (-16.0f32).to_bits())?;
                    arithmetic(self, Alu::FMax(src, spare))?;
                    literal(self, 16.0f32.to_bits())?;
                    arithmetic(self, Alu::FMin(dst, spare))?;
                    literal(self, 256.0f32.to_bits())?;
                    arithmetic(self, Alu::FMul(dst, spare))?;
                    arithmetic(
                        self,
                        Alu::FloatToInt {
                            src: dst,
                            signed: true,
                        },
                    )?;
                    literal(self, 0xffff)?;
                    arithmetic(
                        self,
                        Alu::Bitwise {
                            left: dst,
                            right: spare,
                            op: g31_bifrost::isa::Bitwise::And,
                        },
                    )?;
                }
                Form::Texel => {
                    literal(self, 8)?;
                    arithmetic(
                        self,
                        Alu::Bitwise {
                            left: src,
                            right: spare,
                            op: g31_bifrost::isa::Bitwise::Shl,
                        },
                    )?;
                }
                Form::Layer => {
                    literal(self, 0.5f32.to_bits())?;
                    arithmetic(self, Alu::FAdd(src, spare))?;
                    literal(self, 0)?;
                    arithmetic(self, Alu::FMax(dst, spare))?;
                    arithmetic(
                        self,
                        Alu::FloatToInt {
                            src: dst,
                            signed: false,
                        },
                    )?;
                }
            }
        }
        let operation = lookups::Operation {
            fetch: access.fetch,
            volume: access.z.is_some(),
            array: access.layer.is_some(),
            shadow: access.reference.is_some(),
            offset: access.offset.is_some(),
            lod: access.lod,
        };
        self.emit(Op::Literal {
            dst: spare,
            bits: operation.encode(unit),
        })?;
        self.emit(Op::Texc {
            dst_base: base,
            uv,
            desc_reg: spare,
            sr_count: count,
            implicit_lod: operation.implicit(),
        })?;
        for (reg, _, temporary, node) in sources.into_iter().flatten() {
            if temporary {
                self.free_temp(reg);
            } else {
                self.dec_use(node);
            }
        }
        Ok(base)
    }

    fn bind_lookup_lanes(&mut self, k: usize, dst_base: u8) {
        // Bind all live lanes of lookup `k` and record dead lanes to avoid WAW stalls.
        let base_slot = GENERAL_LOOKUP_BASE + 4 * k as u16;
        let mut live_lanes_mask = 0u8;
        for (i, &e) in self.shader.nodes.iter().enumerate() {
            if self.live_nodes[i]
                && self.rem_uses[i] > 0
                && let Expr::Input(_, s) = e
                && s >= base_slot
                && s < base_slot + 4
            {
                let lane = (s - base_slot) as u8;
                self.bind_node(i, dst_base + lane);
                live_lanes_mask |= 1u8 << lane;
            }
        }
        let mut dead_bits = 0u64;
        for lane in 0..4u8 {
            if (live_lanes_mask & (1u8 << lane)) == 0 {
                dead_bits |= 1u64 << (dst_base + lane);
            }
        }
        self.pending_tex_dead[k] = dead_bits;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_uniform_load(
        &mut self,
        node: usize,
        u_idx: u16,
        dynamic_index: Option<usize>,
        stride_words: u8,
        lane: u8,
        array_len: u16,
        pinned: u64,
        line: usize,
    ) -> Result<()> {
        let (ubuf_lo_slot, ubuf_hi_slot) = self
            .ubuf_slots
            .ok_or(error(line, "missing uniform buffer push slots"))?;
        let linked_word = if u_idx >= GENERAL_UBO_TAG {
            self.ubo_linked_word[usize::from(u_idx - GENERAL_UBO_TAG)]
        } else {
            self.uniform_linked_word[usize::from(u_idx)]
        };

        let mut static_elem_off: u32 = 0;
        let dynamic_index = match dynamic_index {
            Some(idx_node) => {
                if let Expr::Literal(_, k) = self.shader.nodes[idx_node] {
                    let elem = if k >= u32::from(array_len) { 0 } else { k };
                    static_elem_off = elem * u32::from(stride_words);
                    None
                } else {
                    Some(idx_node)
                }
            }
            None => None,
        };

        if let Some(idx_node) = dynamic_index {
            // For mat4 arrays (`stride_words == 16`), share the base address
            // `(clamped << 6) + ubuf_lo + base0` across all live columns — either
            // loading all columns in a concurrent wave when ample free regs remain,
            // or caching the single `mat_base` register across per-column loads
            // when register pressure is tight (e.g. 32-reg IDVS skinning VS).
            if stride_words == 16 && lane < 16 {
                let mut cols = [[None::<usize>; 4]; 4];
                let mut col_counts = [0usize; 4];
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if self.live_nodes[i]
                        && self.rem_uses[i] > 0
                        && self.node_reg[i].is_none()
                        && let Expr::UniformLoad {
                            base_word: b,
                            dynamic_index: d,
                            stride_words: s,
                            lane: l,
                            array_len: a,
                        } = e
                        && b == u_idx
                        && d == Some(idx_node)
                        && s == 16
                        && a == array_len
                        && l < 16
                    {
                        cols[usize::from(l / 4)][usize::from(l % 4)] = Some(i);
                        col_counts[usize::from(l / 4)] += 1;
                    }
                }
                let cur_col = usize::from(lane / 4);
                let live_cols = col_counts.iter().filter(|&&c| c > 0).count();
                let total_lanes: usize = col_counts.iter().sum();
                // Fast hit: reuse already-computed `mat_base` register for this column.
                if let Some(pos) = self.mat_base_cache.iter().position(|e| {
                    e.u_idx == u_idx && e.idx_node == idx_node && e.array_len == array_len
                }) {
                    let mat_base = self.mat_base_cache[pos].reg;
                    let pin_base = pinned | (1u64 << mat_base);
                    let col_lanes = cols[cur_col];
                    let cnt = col_counts[cur_col];
                    let (addr_c, addr_is_temp) = if cur_col == 0 {
                        (mat_base, false)
                    } else {
                        let off = self.alloc_temp(pin_base, line)?;
                        self.emit(Op::Literal {
                            dst: off,
                            bits: (cur_col as u32) * 16,
                        })?;
                        let ac = self.alloc_temp(pin_base | (1u64 << off), line)?;
                        self.emit(Op::Arithmetic {
                            dst: ac,
                            op: Alu::Add(mat_base, off),
                        })?;
                        self.free_temp(off);
                        (ac, true)
                    };
                    if cnt > 1 {
                        let dst_base = self.alloc_quad(pin_base | (1u64 << addr_c), line)?;
                        self.emit(Op::LoadUniform {
                            quad: true,
                            dst_base,
                            addr_lo: addr_c,
                            hi_word: ubuf_hi_slot,
                        })?;
                        for (l, n_opt) in col_lanes.into_iter().enumerate() {
                            if let Some(n) = n_opt {
                                self.bind_node(n, dst_base + l as u8);
                            }
                        }
                        if addr_is_temp {
                            self.free_temp(addr_c);
                        }
                    } else {
                        let (l, n) = col_lanes
                            .into_iter()
                            .enumerate()
                            .find_map(|(l, o)| o.map(|n| (l, n)))
                            .unwrap();
                        let addr_lane = if l == 0 {
                            addr_c
                        } else {
                            let loff = self.alloc_temp(pin_base | (1u64 << addr_c), line)?;
                            self.emit(Op::Literal {
                                dst: loff,
                                bits: (l as u32) * 4,
                            })?;
                            let al = self
                                .alloc_temp(pin_base | (1u64 << addr_c) | (1u64 << loff), line)?;
                            self.emit(Op::Arithmetic {
                                dst: al,
                                op: Alu::Add(addr_c, loff),
                            })?;
                            self.free_temp(loff);
                            if addr_is_temp {
                                self.free_temp(addr_c);
                            }
                            al
                        };
                        let dst = self.alloc_reg(pin_base | (1u64 << addr_lane), line)?;
                        self.emit(Op::LoadUniform {
                            quad: false,
                            dst_base: dst,
                            addr_lo: addr_lane,
                            hi_word: ubuf_hi_slot,
                        })?;
                        if l != 0 {
                            self.free_temp(addr_lane);
                        } else if addr_is_temp {
                            self.free_temp(addr_c);
                        }
                        self.bind_node(n, dst);
                    }
                    self.mat_base_cache[pos].rem_cols =
                        self.mat_base_cache[pos].rem_cols.saturating_sub(1);
                    self.mat_base_cache[pos].rem_lanes =
                        self.mat_base_cache[pos].rem_lanes.saturating_sub(cnt as u8);
                    if self.mat_base_cache[pos].rem_cols == 0 {
                        let ent = self.mat_base_cache.swap_remove(pos);
                        self.free_temp(ent.reg);
                    }
                    return Ok(());
                }

                let free_regs = self
                    .pool()
                    .iter()
                    .filter(|&&r| {
                        (self.reserved_mask & (1u64 << r)) == 0
                            && self.owner[usize::from(r)].is_none()
                    })
                    .count();
                let load_all = live_cols > 1 && free_regs >= total_lanes + 6;
                let cache_one = !load_all
                    && live_cols > 1
                    && !self.in_loop
                    && self.mat_base_cache.len() < 4
                    && free_regs >= col_counts[cur_col] + 2;
                if load_all || cache_one {
                    let (idx_reg, idx_temp) = self.materialize(idx_node, pinned)?;
                    let pin_idx = pinned | (1u64 << idx_reg);
                    let provably_in_bounds = matches!(
                        self.shader.nodes[idx_node],
                        Expr::Bitwise(g31_bifrost::isa::Bitwise::And, a, b)
                            if matches!(self.shader.nodes[a], Expr::Literal(_, m) if m < u32::from(array_len))
                                || matches!(self.shader.nodes[b], Expr::Literal(_, m) if m < u32::from(array_len))
                    );
                    let (clamped, clamped_is_temp) = if provably_in_bounds {
                        (idx_reg, false)
                    } else {
                        let c = self.alloc_temp(pin_idx, line)?;
                        self.emit(Op::Arithmetic {
                            dst: c,
                            op: Alu::ClampIndex {
                                src: idx_reg,
                                limit: u32::from(array_len),
                            },
                        })?;
                        (c, true)
                    };
                    let pin_c = pinned | (1u64 << clamped);
                    let sh = self.alloc_temp(pin_c, line)?;
                    let mat_base = if clamped_is_temp {
                        clamped
                    } else {
                        self.alloc_temp(pin_c | (1u64 << sh), line)?
                    };
                    self.emit(Op::Literal { dst: sh, bits: 6 })?;
                    self.emit(Op::Arithmetic {
                        dst: mat_base,
                        op: Alu::Bitwise {
                            left: clamped,
                            right: sh,
                            op: g31_bifrost::isa::Bitwise::Shl,
                        },
                    })?;
                    self.free_temp(sh);
                    let base0 = u32::from(linked_word) * 4;
                    if base0 != 0 {
                        let off_reg = self.alloc_temp(pinned | (1u64 << mat_base), line)?;
                        self.emit(Op::Literal {
                            dst: off_reg,
                            bits: base0,
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: mat_base,
                            op: Alu::Add(mat_base, off_reg),
                        })?;
                        self.free_temp(off_reg);
                    }
                    let lo_reg = self.alloc_temp(pinned | (1u64 << mat_base), line)?;
                    self.emit(Op::Push {
                        dst: lo_reg,
                        word: ubuf_lo_slot,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: mat_base,
                        op: Alu::Add(mat_base, lo_reg),
                    })?;
                    self.free_temp(lo_reg);

                    if cache_one {
                        let pin_base = pinned | (1u64 << mat_base);
                        let col_lanes = cols[cur_col];
                        let cnt = col_counts[cur_col];
                        let (addr_c, addr_is_temp) = if cur_col == 0 {
                            (mat_base, false)
                        } else {
                            let off = self.alloc_temp(pin_base, line)?;
                            self.emit(Op::Literal {
                                dst: off,
                                bits: (cur_col as u32) * 16,
                            })?;
                            let ac = self.alloc_temp(pin_base | (1u64 << off), line)?;
                            self.emit(Op::Arithmetic {
                                dst: ac,
                                op: Alu::Add(mat_base, off),
                            })?;
                            self.free_temp(off);
                            (ac, true)
                        };
                        if cnt > 1 {
                            let dst_base = self.alloc_quad(pin_base | (1u64 << addr_c), line)?;
                            self.emit(Op::LoadUniform {
                                quad: true,
                                dst_base,
                                addr_lo: addr_c,
                                hi_word: ubuf_hi_slot,
                            })?;
                            for (l, n_opt) in col_lanes.into_iter().enumerate() {
                                if let Some(n) = n_opt {
                                    self.bind_node(n, dst_base + l as u8);
                                }
                            }
                            if addr_is_temp {
                                self.free_temp(addr_c);
                            }
                        } else {
                            let (l, n) = col_lanes
                                .into_iter()
                                .enumerate()
                                .find_map(|(l, o)| o.map(|n| (l, n)))
                                .unwrap();
                            let addr_lane = if l == 0 {
                                addr_c
                            } else {
                                let loff = self.alloc_temp(pin_base | (1u64 << addr_c), line)?;
                                self.emit(Op::Literal {
                                    dst: loff,
                                    bits: (l as u32) * 4,
                                })?;
                                let al = self.alloc_temp(
                                    pin_base | (1u64 << addr_c) | (1u64 << loff),
                                    line,
                                )?;
                                self.emit(Op::Arithmetic {
                                    dst: al,
                                    op: Alu::Add(addr_c, loff),
                                })?;
                                self.free_temp(loff);
                                if addr_is_temp {
                                    self.free_temp(addr_c);
                                }
                                al
                            };
                            let dst = self.alloc_reg(pin_base | (1u64 << addr_lane), line)?;
                            self.emit(Op::LoadUniform {
                                quad: false,
                                dst_base: dst,
                                addr_lo: addr_lane,
                                hi_word: ubuf_hi_slot,
                            })?;
                            if l != 0 {
                                self.free_temp(addr_lane);
                            } else if addr_is_temp {
                                self.free_temp(addr_c);
                            }
                            self.bind_node(n, dst);
                        }
                        self.mat_base_cache.push(MatBaseEntry {
                            u_idx,
                            idx_node,
                            array_len,
                            reg: mat_base,
                            rem_cols: (live_cols - 1) as u8,
                            rem_lanes: (total_lanes - cnt) as u8,
                        });
                        if idx_temp {
                            self.free_temp(idx_reg);
                        } else {
                            for _ in 0..total_lanes {
                                self.dec_use(idx_node);
                            }
                        }
                        return Ok(());
                    }

                    // Pre-compute column addresses before the LoadUniform wave so `IADD`
                    // runs in idle ADD slots and packs constants into one clause.
                    let mut col_addrs = [None::<(u8, bool)>; 4];
                    let mut pin_loaded = pinned | (1u64 << mat_base);
                    let precompute_addrs = free_regs >= total_lanes + live_cols + 4;
                    if precompute_addrs {
                        for col in 0..4 {
                            if col_counts[col] == 0 {
                                continue;
                            }
                            if col == 0 {
                                col_addrs[col] = Some((mat_base, false));
                            } else {
                                let off = self.alloc_temp(pin_loaded, line)?;
                                self.emit(Op::Literal {
                                    dst: off,
                                    bits: (col as u32) * 16,
                                })?;
                                let ac = self.alloc_temp(pin_loaded | (1u64 << off), line)?;
                                self.emit(Op::Arithmetic {
                                    dst: ac,
                                    op: Alu::Add(mat_base, off),
                                })?;
                                self.free_temp(off);
                                pin_loaded |= 1u64 << ac;
                                col_addrs[col] = Some((ac, true));
                            }
                        }
                    }
                    for (col, lanes) in cols.into_iter().enumerate() {
                        if col_counts[col] == 0 {
                            continue;
                        }
                        let (addr_c, addr_is_temp) = if let Some(pair) = col_addrs[col] {
                            pair
                        } else if col == 0 {
                            (mat_base, false)
                        } else {
                            let off = self.alloc_temp(pin_loaded, line)?;
                            self.emit(Op::Literal {
                                dst: off,
                                bits: (col as u32) * 16,
                            })?;
                            let ac = self.alloc_temp(pin_loaded | (1u64 << off), line)?;
                            self.emit(Op::Arithmetic {
                                dst: ac,
                                op: Alu::Add(mat_base, off),
                            })?;
                            self.free_temp(off);
                            (ac, true)
                        };
                        let quad = col_counts[col] > 1;
                        if quad {
                            let dst_base = self.alloc_quad(pin_loaded | (1u64 << addr_c), line)?;
                            self.emit(Op::LoadUniform {
                                quad: true,
                                dst_base,
                                addr_lo: addr_c,
                                hi_word: ubuf_hi_slot,
                            })?;
                            for (l, n_opt) in lanes.into_iter().enumerate() {
                                if let Some(n) = n_opt {
                                    let r = dst_base + l as u8;
                                    self.bind_node(n, r);
                                    pin_loaded |= 1u64 << r;
                                }
                            }
                        } else {
                            let (l, n) = lanes
                                .into_iter()
                                .enumerate()
                                .find_map(|(l, o)| o.map(|n| (l, n)))
                                .unwrap();
                            let addr_lane = if l == 0 {
                                addr_c
                            } else {
                                let loff = self.alloc_temp(pin_loaded | (1u64 << addr_c), line)?;
                                self.emit(Op::Literal {
                                    dst: loff,
                                    bits: (l as u32) * 4,
                                })?;
                                let al = self.alloc_temp(
                                    pin_loaded | (1u64 << addr_c) | (1u64 << loff),
                                    line,
                                )?;
                                self.emit(Op::Arithmetic {
                                    dst: al,
                                    op: Alu::Add(addr_c, loff),
                                })?;
                                self.free_temp(loff);
                                if addr_is_temp {
                                    self.free_temp(addr_c);
                                }
                                al
                            };
                            let dst = self.alloc_reg(pin_loaded | (1u64 << addr_lane), line)?;
                            self.emit(Op::LoadUniform {
                                quad: false,
                                dst_base: dst,
                                addr_lo: addr_lane,
                                hi_word: ubuf_hi_slot,
                            })?;
                            if l != 0 {
                                self.free_temp(addr_lane);
                            } else if addr_is_temp {
                                self.free_temp(addr_c);
                            }
                            self.bind_node(n, dst);
                            pin_loaded |= 1u64 << dst;
                            continue;
                        }
                        if addr_is_temp {
                            pin_loaded &= !(1u64 << addr_c);
                            self.free_temp(addr_c);
                        }
                    }
                    self.free_temp(mat_base);
                    if idx_temp {
                        self.free_temp(idx_reg);
                    } else {
                        for _ in 0..total_lanes {
                            self.dec_use(idx_node);
                        }
                    }
                    return Ok(());
                }
            }

            // For strided vec4 arrays (`u[b * s + k]`, `s` in `2..=4`, `k < s`,
            // `array_len % s == 0`, e.g. 4x3 bone palettes and rigged-part tables),
            // clamp `b` once to `array_len / s` and share `b * (s * 16) + ubuf_lo + base0`
            // across all live rows when enough free registers remain.
            if stride_words == 4
                && let Some((raw_idx, scaled_node, cast_inner, mul_node, stride, _, _)) =
                    decompose_strided_vec4_index(&self.shader.nodes, idx_node)
                && array_len >= stride
                && array_len.is_multiple_of(stride)
                && self.node_reg[scaled_node].is_none()
                && cast_inner.is_none_or(|c| self.node_reg[c].is_none())
                && self.node_reg[mul_node].is_none()
            {
                let mut rows = [[None::<usize>; 4]; 4];
                let mut row_counts = [0usize; 4];
                let mut row_idx = [None::<(usize, bool)>; 4];
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if self.live_nodes[i]
                        && self.rem_uses[i] > 0
                        && self.node_reg[i].is_none()
                        && let Expr::UniformLoad {
                            base_word: b,
                            dynamic_index: Some(d),
                            stride_words: 4,
                            lane: l,
                            array_len: a,
                        } = e
                        && b == u_idx
                        && a == array_len
                        && l < 4
                        && self.node_reg[d].is_none()
                        && let Some((r, sc, _, _, st, roff, is_add)) =
                            decompose_strided_vec4_index(&self.shader.nodes, d)
                        && r == raw_idx
                        && sc == scaled_node
                        && st == stride
                        && row_idx[roff].is_none_or(|(prev_d, _)| prev_d == d)
                    {
                        rows[roff][usize::from(l)] = Some(i);
                        row_counts[roff] += 1;
                        row_idx[roff] = Some((d, is_add));
                    }
                }
                let live_rows = row_counts.iter().filter(|&&c| c > 0).count();
                let total_lanes: usize = row_counts.iter().sum();
                let free_regs = self
                    .pool()
                    .iter()
                    .filter(|&&r| {
                        (self.reserved_mask & (1u64 << r)) == 0
                            && self.owner[usize::from(r)].is_none()
                    })
                    .count();
                if live_rows > 1 && free_regs > total_lanes {
                    let limit = u32::from(array_len / stride);
                    let (raw_reg, raw_temp) = self.materialize(raw_idx, pinned)?;
                    let pin_raw = pinned | (1u64 << raw_reg);
                    let provably_in_bounds = matches!(
                        self.shader.nodes[raw_idx],
                        Expr::Bitwise(g31_bifrost::isa::Bitwise::And, a, b)
                            if matches!(self.shader.nodes[a], Expr::Literal(_, m) if m < limit)
                                || matches!(self.shader.nodes[b], Expr::Literal(_, m) if m < limit)
                    );
                    let (clamped, clamped_is_temp) = if provably_in_bounds {
                        (raw_reg, false)
                    } else {
                        let c = self.alloc_temp(pin_raw, line)?;
                        self.emit(Op::Arithmetic {
                            dst: c,
                            op: Alu::ClampIndex {
                                src: raw_reg,
                                limit,
                            },
                        })?;
                        (c, true)
                    };
                    let pin_c = pinned | (1u64 << clamped);
                    let stride_bytes = u32::from(stride) * 16;
                    let step_reg = self.alloc_temp(pin_c, line)?;
                    let mat_base = if clamped_is_temp {
                        clamped
                    } else {
                        self.alloc_temp(pin_c | (1u64 << step_reg), line)?
                    };
                    if stride_bytes.is_power_of_two() {
                        self.emit(Op::Literal {
                            dst: step_reg,
                            bits: stride_bytes.trailing_zeros(),
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: mat_base,
                            op: Alu::Bitwise {
                                left: clamped,
                                right: step_reg,
                                op: g31_bifrost::isa::Bitwise::Shl,
                            },
                        })?;
                    } else {
                        self.emit(Op::Literal {
                            dst: step_reg,
                            bits: stride_bytes,
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: mat_base,
                            op: Alu::Mul(clamped, step_reg),
                        })?;
                    }
                    self.free_temp(step_reg);
                    if raw_temp {
                        self.free_temp(raw_reg);
                    }
                    // Release bypassed intermediate index uses before `alloc_quad`
                    // so `raw_idx`'s register is immediately reclaimable if dead.
                    let dec_dead = |this: &mut Self, n: usize| -> bool {
                        if this.rem_uses[n] == 0 {
                            return false;
                        }
                        this.rem_uses[n] -= 1;
                        if this.rem_uses[n] == 0 {
                            if this.node_reg[n].is_some() {
                                this.free_node(n);
                                return false;
                            }
                            return true;
                        }
                        false
                    };
                    let mut scaled_dropped = false;
                    for (roff, &cnt) in row_counts.iter().enumerate() {
                        if cnt == 0 {
                            continue;
                        }
                        let (d, is_add) = row_idx[roff].unwrap();
                        if is_add {
                            for _ in 0..cnt {
                                if dec_dead(self, d) && dec_dead(self, scaled_node) {
                                    scaled_dropped = true;
                                }
                            }
                        } else {
                            for _ in 0..cnt {
                                if dec_dead(self, scaled_node) {
                                    scaled_dropped = true;
                                }
                            }
                        }
                    }
                    if scaled_dropped && cast_inner.is_none_or(|c| dec_dead(self, c)) {
                        let mul_expr = self.shader.nodes[mul_node];
                        for s in mul_expr.sources() {
                            self.dec_use(s);
                        }
                    }
                    let base0 = u32::from(linked_word) * 4;
                    if base0 != 0 {
                        let off_reg = self.alloc_temp(pinned | (1u64 << mat_base), line)?;
                        self.emit(Op::Literal {
                            dst: off_reg,
                            bits: base0,
                        })?;
                        self.emit(Op::Arithmetic {
                            dst: mat_base,
                            op: Alu::Add(mat_base, off_reg),
                        })?;
                        self.free_temp(off_reg);
                    }
                    let lo_reg = self.alloc_temp(pinned | (1u64 << mat_base), line)?;
                    self.emit(Op::Push {
                        dst: lo_reg,
                        word: ubuf_lo_slot,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: mat_base,
                        op: Alu::Add(mat_base, lo_reg),
                    })?;
                    self.free_temp(lo_reg);

                    let mut pin_loaded = pinned | (1u64 << mat_base);
                    let mut row_addrs = [None::<(u8, bool)>; 4];
                    let precompute_rows = free_regs >= total_lanes + 2;
                    if precompute_rows {
                        for row in 0..4 {
                            if row_counts[row] == 0 {
                                continue;
                            }
                            if row == 0 {
                                row_addrs[row] = Some((mat_base, false));
                            } else {
                                let off = self.alloc_temp(pin_loaded, line)?;
                                self.emit(Op::Literal {
                                    dst: off,
                                    bits: (row as u32) * 16,
                                })?;
                                let ar = self.alloc_temp(pin_loaded | (1u64 << off), line)?;
                                self.emit(Op::Arithmetic {
                                    dst: ar,
                                    op: Alu::Add(mat_base, off),
                                })?;
                                self.free_temp(off);
                                pin_loaded |= 1u64 << ar;
                                row_addrs[row] = Some((ar, true));
                            }
                        }
                    }
                    let mut cur_row: usize = 0;
                    for (row, lanes) in rows.into_iter().enumerate() {
                        if row_counts[row] == 0 {
                            continue;
                        }
                        let (addr_r, addr_is_temp) = if let Some(pair) = row_addrs[row] {
                            pair
                        } else {
                            if row != cur_row {
                                let off = self.alloc_temp(pin_loaded, line)?;
                                self.emit(Op::Literal {
                                    dst: off,
                                    bits: ((row - cur_row) as u32) * 16,
                                })?;
                                self.emit(Op::Arithmetic {
                                    dst: mat_base,
                                    op: Alu::Add(mat_base, off),
                                })?;
                                self.free_temp(off);
                                cur_row = row;
                            }
                            (mat_base, false)
                        };
                        if row_counts[row] > 1 {
                            let dst_base = self.alloc_quad(pin_loaded | (1u64 << addr_r), line)?;
                            self.emit(Op::LoadUniform {
                                quad: true,
                                dst_base,
                                addr_lo: addr_r,
                                hi_word: ubuf_hi_slot,
                            })?;
                            for (l, n_opt) in lanes.into_iter().enumerate() {
                                if let Some(n) = n_opt {
                                    let r = dst_base + l as u8;
                                    self.bind_node(n, r);
                                    pin_loaded |= 1u64 << r;
                                }
                            }
                        } else {
                            let (l, n) = lanes
                                .into_iter()
                                .enumerate()
                                .find_map(|(l, o)| o.map(|n| (l, n)))
                                .unwrap();
                            let addr_lane = if l == 0 {
                                addr_r
                            } else {
                                let loff = self.alloc_temp(pin_loaded | (1u64 << addr_r), line)?;
                                self.emit(Op::Literal {
                                    dst: loff,
                                    bits: (l as u32) * 4,
                                })?;
                                let al = self.alloc_temp(
                                    pin_loaded | (1u64 << addr_r) | (1u64 << loff),
                                    line,
                                )?;
                                self.emit(Op::Arithmetic {
                                    dst: al,
                                    op: Alu::Add(addr_r, loff),
                                })?;
                                self.free_temp(loff);
                                if addr_is_temp {
                                    self.free_temp(addr_r);
                                }
                                al
                            };
                            let dst = self.alloc_reg(pin_loaded | (1u64 << addr_lane), line)?;
                            self.emit(Op::LoadUniform {
                                quad: false,
                                dst_base: dst,
                                addr_lo: addr_lane,
                                hi_word: ubuf_hi_slot,
                            })?;
                            if l != 0 {
                                self.free_temp(addr_lane);
                            } else if addr_is_temp {
                                self.free_temp(addr_r);
                            }
                            self.bind_node(n, dst);
                            pin_loaded |= 1u64 << dst;
                            continue;
                        }
                        if addr_is_temp {
                            pin_loaded &= !(1u64 << addr_r);
                            self.free_temp(addr_r);
                        }
                    }
                    self.free_temp(mat_base);
                    return Ok(());
                }
            }

            // Check whether multiple lanes in the same 4-word aligned column/vec4 are live.
            let col_base = lane & !3;
            // Elements of 16 bytes or a multiple start on a 16-byte boundary if
            // the first one does.
            let wide = matches!(stride_words, 4 | 16)
                || stride_words.is_multiple_of(4)
                    && (linked_word + u16::from(col_base)).is_multiple_of(4);
            let mut group = [None; 4];
            let mut group_count = 0usize;
            if wide {
                for (i, &e) in self.shader.nodes.iter().enumerate() {
                    if self.live_nodes[i]
                        && self.rem_uses[i] > 0
                        && self.node_reg[i].is_none()
                        && let Expr::UniformLoad {
                            base_word: b,
                            dynamic_index: d,
                            stride_words: s,
                            lane: l,
                            array_len: a,
                        } = e
                        && b == u_idx
                        && d == Some(idx_node)
                        && s == stride_words
                        && a == array_len
                        && l >= col_base
                        && l < col_base + 4
                    {
                        group[usize::from(l - col_base)] = Some(i);
                        group_count += 1;
                    }
                }
            }
            let quad = wide && group_count > 1;
            let (idx_reg, idx_temp) = self.materialize(idx_node, pinned)?;
            let pin_idx = pinned | (1u64 << idx_reg);

            // Skip hardware ClampIndex when the index is already bit-masked below `array_len`.
            let provably_in_bounds = matches!(
                self.shader.nodes[idx_node],
                Expr::Bitwise(g31_bifrost::isa::Bitwise::And, a, b)
                    if matches!(self.shader.nodes[a], Expr::Literal(_, m) if m < u32::from(array_len))
                        || matches!(self.shader.nodes[b], Expr::Literal(_, m) if m < u32::from(array_len))
            );
            let (clamped, clamped_is_temp) = if provably_in_bounds {
                (idx_reg, false)
            } else {
                let c = self.alloc_temp(pin_idx, line)?;
                self.emit(Op::Arithmetic {
                    dst: c,
                    op: Alu::ClampIndex {
                        src: idx_reg,
                        limit: u32::from(array_len),
                    },
                })?;
                (c, true)
            };
            let pin_c = pinned | (1u64 << clamped);

            // byte_off = clamped * (stride_words * 4), using Shl for power-of-two strides.
            let stride_bytes = u32::from(stride_words) * 4;
            let stride_reg = self.alloc_temp(pin_c, line)?;
            let addr_lo = self.alloc_temp(pin_c | (1u64 << stride_reg), line)?;
            if stride_bytes.is_power_of_two() {
                self.emit(Op::Literal {
                    dst: stride_reg,
                    bits: stride_bytes.trailing_zeros(),
                })?;
                self.emit(Op::Arithmetic {
                    dst: addr_lo,
                    op: Alu::Bitwise {
                        left: clamped,
                        right: stride_reg,
                        op: g31_bifrost::isa::Bitwise::Shl,
                    },
                })?;
            } else {
                self.emit(Op::Literal {
                    dst: stride_reg,
                    bits: stride_bytes,
                })?;
                self.emit(Op::Arithmetic {
                    dst: addr_lo,
                    op: Alu::Mul(clamped, stride_reg),
                })?;
            }
            self.free_temp(stride_reg);
            if clamped_is_temp {
                self.free_temp(clamped);
            }

            let lane_off = if quad { col_base } else { lane };
            let base_bytes = (u32::from(linked_word) + u32::from(lane_off)) * 4;
            if base_bytes != 0 {
                let off_reg = self.alloc_temp(pinned | (1u64 << addr_lo), line)?;
                self.emit(Op::Literal {
                    dst: off_reg,
                    bits: base_bytes,
                })?;
                self.emit(Op::Arithmetic {
                    dst: addr_lo,
                    op: Alu::Add(addr_lo, off_reg),
                })?;
                self.free_temp(off_reg);
            }
            let lo_reg = self.alloc_temp(pinned | (1u64 << addr_lo), line)?;
            self.emit(Op::Push {
                dst: lo_reg,
                word: ubuf_lo_slot,
            })?;
            self.emit(Op::Arithmetic {
                dst: addr_lo,
                op: Alu::Add(addr_lo, lo_reg),
            })?;
            self.free_temp(lo_reg);

            if quad {
                let dst_base = self.alloc_quad(pinned | (1u64 << addr_lo), line)?;
                self.emit(Op::LoadUniform {
                    quad: true,
                    dst_base,
                    addr_lo,
                    hi_word: ubuf_hi_slot,
                })?;
                self.free_temp(addr_lo);
                if idx_temp {
                    self.free_temp(idx_reg);
                } else {
                    for _ in 0..group_count {
                        self.dec_use(idx_node);
                    }
                }
                for (l, n_opt) in group.into_iter().enumerate() {
                    if let Some(n) = n_opt {
                        self.bind_node(n, dst_base + l as u8);
                    }
                }
            } else {
                let dst = self.alloc_reg(pinned | (1u64 << addr_lo), line)?;
                self.emit(Op::LoadUniform {
                    quad: false,
                    dst_base: dst,
                    addr_lo,
                    hi_word: ubuf_hi_slot,
                })?;
                self.free_temp(addr_lo);
                if idx_temp {
                    self.free_temp(idx_reg);
                } else {
                    self.dec_use(idx_node);
                }
                self.bind_node(node, dst);
            }
            return Ok(());
        }

        // Static offset load (uniform push overflow / static array / static UBO):
        // Vectorize 16-byte-aligned 4-word chunks into hardware `LOAD.i128` (`quad: true`)
        // and share incremented `addr_lo` across consecutive chunks of the same matrix/object
        // when register headroom permits.
        let word_u32 = u32::from(linked_word) + static_elem_off + u32::from(lane);
        let word = word_u32 as u16;
        let chunk_word = word & !3;
        let dead = self.pending_dead_mask();
        let free_regs = self
            .pool()
            .iter()
            .filter(|&&r| {
                ((pinned | self.reserved_mask | dead) & (1u64 << r)) == 0
                    && self.owner[usize::from(r)].is_none()
            })
            .count();

        // Collect all live, unmaterialized, non-promoted static chunks for the same
        // uniform/element (e.g. up to 4 columns of a `mat4` bone/view matrix).
        let mut same_chunks: Vec<(u16, [Option<usize>; 4], usize)> = Vec::new();
        {
            let mut add_node = |cw: u16, lane_idx: usize, nid: usize| {
                if let Some((_, arr, cnt)) = same_chunks.iter_mut().find(|(c, _, _)| *c == cw) {
                    if arr[lane_idx].is_none() {
                        arr[lane_idx] = Some(nid);
                        *cnt += 1;
                    }
                } else {
                    let mut arr = [None; 4];
                    arr[lane_idx] = Some(nid);
                    same_chunks.push((cw, arr, 1));
                }
            };
            add_node(chunk_word, usize::from(word & 3), node);
            for (i, &e) in self.shader.nodes.iter().enumerate() {
                if i == node
                    || !self.live_nodes[i]
                    || self.rem_uses[i] == 0
                    || self.node_reg[i].is_some()
                {
                    continue;
                }
                if let Expr::UniformLoad {
                    base_word: b,
                    dynamic_index: d,
                    stride_words: s,
                    array_len: a,
                    ..
                } = e
                    && b == u_idx
                    && s == stride_words
                    && a == array_len
                    && let Some(w) = static_uniform_linked_word(
                        self.shader,
                        &self.uniform_linked_word,
                        &self.ubo_linked_word,
                        e,
                    )
                    && self.promoted_slot_for_word(w).is_none()
                {
                    let elem_ok = match d {
                        None => static_elem_off == 0,
                        Some(di) => match self.shader.nodes[di] {
                            Expr::Literal(_, k) => {
                                let elem = if k >= u32::from(a) { 0 } else { k };
                                elem * u32::from(s) == static_elem_off
                            }
                            _ => false,
                        },
                    };
                    if elem_ok {
                        add_node(w & !3, usize::from(w & 3), i);
                    }
                }
            }
            same_chunks.sort_by_key(|&(cw, _, _)| cw);
        }

        let total_same_lanes: usize = same_chunks.iter().map(|&(_, _, c)| c).sum();
        if same_chunks.len() > 1 && same_chunks.len() <= 4 && free_regs >= total_same_lanes + 8 {
            let first_bytes = u32::from(same_chunks[0].0) * 4;
            let addr_lo = self.alloc_temp(pinned, line)?;
            if first_bytes == 0 {
                self.emit(Op::Push {
                    dst: addr_lo,
                    word: ubuf_lo_slot,
                })?;
            } else {
                self.emit(Op::Literal {
                    dst: addr_lo,
                    bits: first_bytes,
                })?;
                let lo_reg = self.alloc_temp(pinned | (1u64 << addr_lo), line)?;
                self.emit(Op::Push {
                    dst: lo_reg,
                    word: ubuf_lo_slot,
                })?;
                self.emit(Op::Arithmetic {
                    dst: addr_lo,
                    op: Alu::Add(addr_lo, lo_reg),
                })?;
                self.free_temp(lo_reg);
            }
            let mut pin_loaded = pinned | (1u64 << addr_lo);
            let mut prev_cw = same_chunks[0].0;
            for (ci, (cw, group, cnt)) in same_chunks.into_iter().enumerate() {
                if ci > 0 {
                    let delta = u32::from(cw - prev_cw) * 4;
                    let off = self.alloc_temp(pin_loaded, line)?;
                    self.emit(Op::Literal {
                        dst: off,
                        bits: delta,
                    })?;
                    self.emit(Op::Arithmetic {
                        dst: addr_lo,
                        op: Alu::Add(addr_lo, off),
                    })?;
                    self.free_temp(off);
                    prev_cw = cw;
                }
                if cnt > 1
                    && let Ok(dst_base) = self.alloc_quad(pin_loaded, line)
                {
                    self.emit(Op::LoadUniform {
                        quad: true,
                        dst_base,
                        addr_lo,
                        hi_word: ubuf_hi_slot,
                    })?;
                    for (l, n_opt) in group.into_iter().enumerate() {
                        if let Some(n) = n_opt {
                            let r = dst_base + l as u8;
                            self.bind_node(n, r);
                            pin_loaded |= 1u64 << r;
                        }
                    }
                } else {
                    for (l, n_opt) in group.into_iter().enumerate() {
                        let Some(n) = n_opt else { continue };
                        let (addr_lane, lane_is_temp) = if l == 0 {
                            (addr_lo, false)
                        } else {
                            let loff = self.alloc_temp(pin_loaded, line)?;
                            self.emit(Op::Literal {
                                dst: loff,
                                bits: (l as u32) * 4,
                            })?;
                            let al = self.alloc_temp(pin_loaded | (1u64 << loff), line)?;
                            self.emit(Op::Arithmetic {
                                dst: al,
                                op: Alu::Add(addr_lo, loff),
                            })?;
                            self.free_temp(loff);
                            (al, true)
                        };
                        let dst = self.alloc_reg(pin_loaded | (1u64 << addr_lane), line)?;
                        self.emit(Op::LoadUniform {
                            quad: false,
                            dst_base: dst,
                            addr_lo: addr_lane,
                            hi_word: ubuf_hi_slot,
                        })?;
                        if lane_is_temp {
                            self.free_temp(addr_lane);
                        }
                        self.bind_node(n, dst);
                        pin_loaded |= 1u64 << dst;
                    }
                }
            }
            self.free_temp(addr_lo);
            return Ok(());
        }

        // Single 16-byte chunk vectorized `LOAD.i128` (prefer same uniform first; when
        // registers are comfortable, also coalesce adjacent uniforms sharing the chunk).
        let mut group = same_chunks
            .into_iter()
            .find(|&(cw, _, _)| cw == chunk_word)
            .map(|(_, arr, _)| arr)
            .unwrap_or_else(|| {
                let mut arr = [None; 4];
                arr[usize::from(word & 3)] = Some(node);
                arr
            });
        if free_regs >= 8 && group.iter().any(Option::is_none) {
            for (i, &e) in self.shader.nodes.iter().enumerate() {
                if !self.live_nodes[i] || self.rem_uses[i] == 0 || self.node_reg[i].is_some() {
                    continue;
                }
                if let Some(w) = static_uniform_linked_word(
                    self.shader,
                    &self.uniform_linked_word,
                    &self.ubo_linked_word,
                    e,
                ) && (w & !3) == chunk_word
                    && self.promoted_slot_for_word(w).is_none()
                {
                    let l = usize::from(w & 3);
                    if group[l].is_none() {
                        group[l] = Some(i);
                    }
                }
            }
        }
        let group_count = group.iter().filter(|x| x.is_some()).count();
        let min_quad_free = if chunk_word == 0 { 5 } else { 6 };
        if group_count > 1
            && free_regs >= min_quad_free
            && let Ok(dst_base) = self.alloc_quad(pinned, line)
        {
            let quad_mask = 0xfu64 << dst_base;
            let chunk_bytes = u32::from(chunk_word) * 4;
            let addr_lo = self.alloc_temp(pinned | quad_mask, line)?;
            if chunk_bytes == 0 {
                self.emit(Op::Push {
                    dst: addr_lo,
                    word: ubuf_lo_slot,
                })?;
            } else {
                self.emit(Op::Literal {
                    dst: addr_lo,
                    bits: chunk_bytes,
                })?;
                let lo_reg = self.alloc_temp(pinned | quad_mask | (1u64 << addr_lo), line)?;
                self.emit(Op::Push {
                    dst: lo_reg,
                    word: ubuf_lo_slot,
                })?;
                self.emit(Op::Arithmetic {
                    dst: addr_lo,
                    op: Alu::Add(addr_lo, lo_reg),
                })?;
                self.free_temp(lo_reg);
            }
            self.emit(Op::LoadUniform {
                quad: true,
                dst_base,
                addr_lo,
                hi_word: ubuf_hi_slot,
            })?;
            self.free_temp(addr_lo);
            for (l, n_opt) in group.into_iter().enumerate() {
                if let Some(n) = n_opt {
                    self.bind_node(n, dst_base + l as u8);
                }
            }
            return Ok(());
        }

        // Scalar fallback -> LOAD.i32
        let offset_bytes = word_u32 * 4;
        let addr_lo = self.alloc_temp(pinned, line)?;
        if offset_bytes == 0 {
            self.emit(Op::Push {
                dst: addr_lo,
                word: ubuf_lo_slot,
            })?;
        } else {
            self.emit(Op::Literal {
                dst: addr_lo,
                bits: offset_bytes,
            })?;
            let lo_reg = self.alloc_temp(pinned | (1u64 << addr_lo), line)?;
            self.emit(Op::Push {
                dst: lo_reg,
                word: ubuf_lo_slot,
            })?;
            self.emit(Op::Arithmetic {
                dst: addr_lo,
                op: Alu::Add(addr_lo, lo_reg),
            })?;
            self.free_temp(lo_reg);
        }
        let dst = self.alloc_reg(pinned | (1u64 << addr_lo), line)?;
        self.emit(Op::LoadUniform {
            quad: false,
            dst_base: dst,
            addr_lo,
            hi_word: ubuf_hi_slot,
        })?;
        self.free_temp(addr_lo);
        self.bind_node(node, dst);
        Ok(())
    }

    fn eval_alu_node(&mut self, node: usize, pinned: u64) -> Result<()> {
        let expr = self.shader.nodes[node];
        let line = self.shader.lines[node];

        // Fast path under wide-register pressure: `Fma(reg, lit, lit)` / `Fma(lit, reg, lit)`
        // uses `Op::FmaLiterals` directly without allocating temporary registers for either
        // literal. Narrow shaders stay on `Op::Literal` so `peephole_block` can trade
        // literal vs push-uniform FAU folding freely.
        if self.wide_regs
            && let Expr::Fma(a, b, c) = expr
            && let Expr::Literal(_, add) = self.shader.nodes[c]
            && let Some((src_node, mul)) = match (self.shader.nodes[a], self.shader.nodes[b]) {
                (Expr::Literal(..), Expr::Literal(..)) => None,
                (Expr::Literal(_, mul), _) => Some((b, mul)),
                (_, Expr::Literal(_, mul)) => Some((a, mul)),
                _ => None,
            }
        {
            let (r, mut is_t) = self.materialize(src_node, pinned)?;
            let cur_pin = pinned | (1u64 << r);
            let dst = match self.free_reg(cur_pin) {
                Some(d) => d,
                None if is_t && ((pinned | self.reserved_mask) & (1u64 << r)) == 0 => {
                    self.owner[usize::from(r)] = None;
                    is_t = false;
                    r
                }
                None if !is_t
                    && !self.is_remat(self.shader.nodes[src_node])
                    && self.rem_uses[src_node] == 1
                    && ((pinned | self.reserved_mask) & (1u64 << r)) == 0 =>
                {
                    self.owner[usize::from(r)] = None;
                    self.node_reg[src_node] = None;
                    r
                }
                None => self.spill_reg(cur_pin, line)?,
            };
            self.emit(Op::FmaLiterals {
                dst,
                src: r,
                mul,
                add,
            })?;
            if is_t {
                self.free_temp(r);
            }
            if !self.is_remat(self.shader.nodes[src_node]) {
                self.dec_use(src_node);
            }
            self.bind_node(node, dst);
            return Ok(());
        }

        let mut srcs = [0usize; 3];
        let mut nsrcs = 0usize;
        for s in expr.sources() {
            srcs[nsrcs] = s;
            nsrcs += 1;
        }
        // Ops whose Bifrost lowering accepts one FAU literal operand directly
        // without allocating a temporary register (`src = 60` sentinel, never
        // allocated by `POOL` or `POOL_60`).
        const LIT_SENTINEL: u8 = 60;
        let accepts_lit = matches!(
            expr,
            Expr::Fma(..)
                | Expr::FMul(..)
                | Expr::FAdd(..)
                | Expr::FSub(..)
                | Expr::FMin(..)
                | Expr::FMax(..)
                | Expr::IAdd(..)
                | Expr::SAdd(..)
                | Expr::ISub(..)
                | Expr::SSub(..)
                | Expr::IMul(..)
                | Expr::SMul(..)
                | Expr::Bitwise(..)
                | Expr::FSelect { .. }
        );
        let embed_lit = if self.wide_regs && accepts_lit {
            srcs[..nsrcs]
                .iter()
                .find_map(|&s| match self.shader.nodes[s] {
                    Expr::Literal(_, bits) => Some(bits),
                    _ => None,
                })
        } else {
            None
        };

        let mut regs = [0u8; 3];
        let mut temps = [false; 3];
        let mut cur_pin = pinned;
        for k in 0..nsrcs {
            if let Some(bits) = embed_lit
                && matches!(self.shader.nodes[srcs[k]], Expr::Literal(_, b) if b == bits)
            {
                regs[k] = LIT_SENTINEL;
                temps[k] = false;
                continue;
            }
            // Reuse already-materialized reg if same source appears twice in this op.
            if let Some(prev) = (0..k).find(|&p| srcs[p] == srcs[k]) {
                regs[k] = regs[prev];
                temps[k] = false; // only free once (at `prev`)
            } else {
                let (r, is_t) = self.materialize(srcs[k], cur_pin)?;
                regs[k] = r;
                temps[k] = is_t;
                cur_pin |= 1u64 << r;
            }
        }

        // Release temp regs after emit; pick `dst` outside `cur_pin` (or reuse a temp or dying src).
        let dst = match self.free_reg(cur_pin) {
            Some(r) => r,
            None => {
                // First try reusing a temporary operand register (freed right after this op).
                let mut reuse_temp = None;
                for k in 0..nsrcs {
                    if temps[k] && ((pinned | self.reserved_mask) & (1u64 << regs[k])) == 0 {
                        reuse_temp = Some((k, regs[k]));
                        break;
                    }
                }
                if let Some((k, r)) = reuse_temp {
                    self.owner[usize::from(r)] = None;
                    temps[k] = false;
                    r
                } else {
                    // Prefer a dying source over evicting a live register.
                    let mut reuse = None;
                    for k in 0..nsrcs {
                        let s = srcs[k];
                        let occ = srcs[..nsrcs].iter().filter(|&&x| x == s).count() as u32;
                        if !temps[k]
                            && regs[k] != LIT_SENTINEL
                            && !self.is_remat(self.shader.nodes[s])
                            && self.rem_uses[s] == occ
                            && ((pinned | self.reserved_mask) & (1u64 << regs[k])) == 0
                        {
                            reuse = Some((regs[k], s));
                            break;
                        }
                    }
                    if let Some((r, dying)) = reuse {
                        // Pre-free dying source so `bind_node` owns `r` cleanly.
                        self.owner[usize::from(r)] = None;
                        self.node_reg[dying] = None;
                        r
                    } else {
                        self.spill_reg(cur_pin, line)?
                    }
                }
            }
        };

        let lookup_reg = |target: usize| -> u8 {
            for k in 0..nsrcs {
                if srcs[k] == target {
                    return regs[k];
                }
            }
            unreachable!("source must be in srcs")
        };

        match expr {
            Expr::FNma(a, b, c) => {
                self.emit(Op::NegativeProduct {
                    dst,
                    inputs: [lookup_reg(a), lookup_reg(b), lookup_reg(c)],
                })?;
            }
            Expr::ToSigned(x) | Expr::ToUnsigned(x) => {
                let src = lookup_reg(x);
                if dst != src {
                    self.emit(Op::Move { dst, src })?;
                }
            }
            _ => {
                let op = joint::arithmetic(expr, lookup_reg, line)?;
                if let Some(bits) = embed_lit {
                    self.emit(Op::ArithmeticLiteral {
                        dst,
                        op,
                        src: LIT_SENTINEL,
                        bits,
                    })?;
                } else {
                    self.emit(Op::Arithmetic { dst, op })?;
                }
            }
        }

        for k in 0..nsrcs {
            if temps[k] {
                self.free_temp(regs[k]);
            }
        }
        for &s in &srcs[..nsrcs] {
            if !self.is_remat(self.shader.nodes[s]) {
                self.dec_use(s);
            }
        }
        self.bind_node(node, dst);
        Ok(())
    }

    /// Place `values[0..count]` into `r0..r(count-1)` (and zero-fill `count..4`
    /// if `fill_four`), vacating `vacate_regs` of all unrelated live SSA nodes.
    fn place_outputs(
        &mut self,
        values: &[usize],
        fill_four: bool,
        vacate_regs: u64,
        line: usize,
    ) -> Result<()> {
        self.place_outputs_opts(values, fill_four, vacate_regs, false, line)
    }

    fn place_outputs_opts(
        &mut self,
        values: &[usize],
        fill_four: bool,
        vacate_regs: u64,
        reuse_r03_lits: bool,
        line: usize,
    ) -> Result<()> {
        // Evaluate all needed nodes before relocating outputs.
        self.eval_phase(values)?;
        // Only vacate `vacate_regs` lanes that lie outside `0..out_len` or hold an
        // SSA value that remains live *after* this export; dead/in-place lanes are
        // placed directly via cycle-safe `move_nodes_to_regs` with zero round-trips.
        let out_len = if fill_four { 4 } else { values.len() };
        let out_mask = if out_len >= 64 {
            u64::MAX
        } else {
            (1u64 << out_len) - 1
        };
        let mut need_vacate = vacate_regs & !out_mask;
        for r in 0..out_len {
            if let Some(owner) = self.owner[r] {
                let used_here = values.iter().filter(|&&v| v == owner).count() as u32;
                if self.rem_uses[owner] > used_here {
                    need_vacate |= 1u64 << r;
                }
            }
        }
        // What moves away must not go where an output comes to.
        self.vacate_mask(need_vacate, out_mask, line)?;
        let dst_regs = [0u8, 1, 2, 3];
        self.move_nodes_to_regs_opts(values, &dst_regs[..values.len()], reuse_r03_lits, line)?;
        for &n in values {
            if !self.is_remat(self.shader.nodes[n]) {
                self.dec_use(n);
            }
        }
        if fill_four {
            for lane in values.len()..4 {
                if reuse_r03_lits && self.r03_lits[lane] == Some(0) {
                    self.mrt_reused_lit = true;
                } else {
                    self.emit(Op::Literal {
                        dst: lane as u8,
                        bits: 0,
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Samplers that the shaders of a program use, in the order of their units.
#[derive(Default)]
struct Samplers {
    names: Vec<String>,
    kinds: Vec<SamplerKind>,
}

impl Samplers {
    /// Add what one of the shaders uses. Returns the unit of each lookup.
    fn add(&mut self, shader: &Shader<'_>, live: &[bool]) -> Result<Vec<Option<u8>>> {
        let declared = &shader.general_samplers;
        let mut used = vec![false; declared.len()];
        for (lookup, &live) in shader.lookups.iter().zip(live) {
            used[usize::from(lookup.unit)] |= live;
        }
        // The driver needs a sampler to know the size of its texture, and the
        // application sets all elements of an array at once.
        let array = |name: &str| name.rfind('[').map(|end| name[..end].to_owned());
        for (i, (name, _)) in declared.iter().enumerate() {
            let size = |u: &GeneralUniform<'_>| {
                u.name.strip_prefix(super::super::TEXTURE_SIZE) == Some(name)
            };
            used[i] |= shader.general_uniforms.iter().any(size);
        }
        for i in 0..used.len() {
            let name = array(&declared[i].0);
            used[i] |=
                name.is_some() && (0..used.len()).any(|k| used[k] && array(&declared[k].0) == name);
        }
        let mut units = vec![None; declared.len()];
        for (i, &(ref name, kind)) in declared.iter().enumerate() {
            if !used[i] {
                continue;
            }
            let known = self.names.iter().position(|old| old == name);
            if known.is_some_and(|k| self.kinds[k] != kind) {
                return Err(error(1, "sampler type differs between stages"));
            }
            units[i] = Some(known.unwrap_or(self.names.len()) as u8);
            if known.is_none() {
                self.names.push(owned(name)?);
                self.kinds.push(kind);
            }
        }
        if self.names.len() > MAX_SAMPLERS {
            return Err(error(1, "too many samplers in use"));
        }
        let unit = |lookup: &lookups::Lookup| units[usize::from(lookup.unit)];
        Ok(shader.lookups.iter().map(unit).collect())
    }
}

fn mark_general_live_roots(
    shader: &Shader<'_>,
    include_pos: bool,
    packed_vs_varyings: &[PackedVarying],
    include_point_size: bool,
) -> (Vec<bool>, Vec<bool>, Vec<u32>) {
    let n = shader.nodes.len();
    let mut live = vec![false; n];
    let mut roots = Vec::new();
    if shader.stage == Stage::Vertex {
        if include_pos {
            roots.extend_from_slice(&shader.main.idx[..shader.main.len]);
        }
        for v in packed_vs_varyings {
            roots.extend_from_slice(&v.lanes);
        }
        if include_point_size && let Some(ps) = shader.point_size {
            roots.push(ps);
        }
    } else {
        for v in shader.outputs.values() {
            roots.extend_from_slice(&v.idx[..v.len]);
        }
        for d in &shader.discards {
            roots.push(d.left);
            roots.push(d.right);
        }
        if let Some(z) = shader.frag_depth {
            roots.push(z);
        }
    }
    for &r in &roots {
        if r < n {
            live[r] = true;
        }
    }
    let mut live_lookups = vec![false; shader.lookups.len()];
    let mut live_loops = vec![false; shader.general_loops.len()];
    let mut live_phi_bits = vec![0u64; shader.general_loops.len()];
    loop {
        for i in (0..n).rev() {
            if live[i] {
                for s in shader.nodes[i].sources() {
                    if !live[s] {
                        live[s] = true;
                    }
                }
            }
        }
        let mut added = false;
        for (i, &e) in shader.nodes.iter().enumerate() {
            if live[i]
                && let Expr::Input(_, slot) = e
            {
                if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) {
                    let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                    if k < live_lookups.len() && !live_lookups[k] {
                        live_lookups[k] = true;
                        shader.lookups[k].for_each_source(|s| live[s] = true);
                        added = true;
                    }
                } else if let Some(lid) = shader.loop_of(e) {
                    {
                        let lp = &shader.general_loops[lid];
                        if !live_loops[lid] {
                            live_loops[lid] = true;
                            live[lp.cond] = true;
                            if let Some(b) = lp.broken {
                                live[b] = true;
                            }
                            added = true;
                        }
                        if let Some(j) = lp.outs.iter().position(|&o| o == i)
                            && (live_phi_bits[lid] & (1u64 << j)) == 0
                        {
                            live_phi_bits[lid] |= 1u64 << j;
                            live[lp.init[j]] = true;
                            live[lp.phis[j]] = true;
                            live[lp.next[j]] = true;
                            added = true;
                        }
                    }
                }
            }
        }
        for (lid, &active) in live_loops.iter().enumerate() {
            if active {
                let lp = &shader.general_loops[lid];
                for j in 0..lp.phis.len() {
                    if live[lp.phis[j]] && (live_phi_bits[lid] & (1u64 << j)) == 0 {
                        live_phi_bits[lid] |= 1u64 << j;
                        live[lp.init[j]] = true;
                        live[lp.next[j]] = true;
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    let mut rem_uses = vec![0u32; n];
    for &r in &roots {
        if r < n {
            rem_uses[r] += 1;
        }
    }
    for i in 0..n {
        if live[i] {
            for s in shader.nodes[i].sources() {
                rem_uses[s] += 1;
            }
        }
    }
    for (k, &active) in live_lookups.iter().enumerate() {
        if active {
            shader.lookups[k].for_each_source(|s| rem_uses[s] += 1);
        }
    }
    for (lid, &active) in live_loops.iter().enumerate() {
        if active {
            let lp = &shader.general_loops[lid];
            let bits = live_phi_bits[lid];
            for (j, (&init_n, &next_n)) in lp.init.iter().zip(&lp.next).enumerate() {
                if (bits & (1u64 << j)) != 0 {
                    rem_uses[init_n] += 1;
                    rem_uses[next_n] += 1;
                }
            }
            rem_uses[lp.cond] += 1;
            if let Some(b) = lp.broken {
                rem_uses[b] += 1;
            }
        }
    }
    (live, live_lookups, rem_uses)
}

fn scalar_of(class: super::super::Class, line: usize) -> Result<blocks::Scalar> {
    use super::super::Class;
    Ok(match class {
        Class::Float => blocks::Scalar::Float,
        Class::Sint => blocks::Scalar::Int,
        Class::Uint => blocks::Scalar::Uint,
        Class::Bool => blocks::Scalar::Bool,
        Class::Sampler(_) => return Err(error(line, "sampler in place of a number")),
    })
}

fn allocate_linked_uniform(
    u: &GeneralUniform<'_>,
    uniforms: &mut Vec<Uniform>,
    words: &mut usize,
) -> Result<(usize, u16)> {
    let scalar = scalar_of(u.class, u.line)?;
    if let Some((idx, old)) = uniforms
        .iter()
        .enumerate()
        .find(|(_, old)| old.name == u.name)
    {
        if usize::from(old.components) != u.width
            || usize::from(old.columns) != u.columns
            || usize::from(old.array_len) != u.array_len
            || old.scalar != scalar
        {
            return Err(error(u.line, "uniform type differs between stages"));
        }
        let word = old.word;
        if uniforms[idx].initial.is_empty() {
            uniforms[idx].initial.clone_from(&u.initial);
        }
        return Ok((idx, word));
    }
    // Align vec4/mat4 arrays and static-overflow vec4/mat4 uniforms to a 4-word
    // (16-byte) boundary for hardware LOAD.i128.
    if (u.array_len > 1 || u.push_slot.is_none()) && (u.width == 4 || u.width == 16) {
        *words = words.next_multiple_of(4);
    }
    let total = u
        .width
        .checked_mul(u.array_len)
        .ok_or(error(u.line, "uniform size overflow"))?;
    if *words + total > usize::from(u16::MAX) {
        return Err(error(u.line, "linked uniform buffer word limit"));
    }
    let word = *words as u16;
    let idx = uniforms.len();
    uniforms.push(Uniform {
        name: owned(&u.name)?,
        components: u.width as u8,
        columns: u.columns as u8,
        array_len: u.array_len as u16,
        word,
        scalar,
        initial: u.initial.clone(),
    });
    *words += total;
    Ok((idx, word))
}

/// An encoded shader as instructions. The versions of a vertex shader for only
/// the position or the varyings have no push constants of their own.
#[cfg(test)]
pub(in crate::glsl::graphics) struct Version {
    pub stage: Stage,
    pub ops: Vec<Op>,
    pub slots: Vec<Push>,
    /// What the hardware loads into r4 and those behind it before the start.
    pub message: u16,
}
#[cfg(test)]
thread_local! {
    pub(in crate::glsl::graphics) static VERSIONS: std::cell::RefCell<Vec<Version>> =
        const { std::cell::RefCell::new(Vec::new()) };
}
#[cfg(test)]
impl GenEmitter<'_> {
    fn keep_version(&self, message: u16) {
        let version = Version {
            stage: self.shader.stage,
            ops: self.ops.clone(),
            slots: self.slots.clone(),
            message,
        };
        VERSIONS.with_borrow_mut(|versions| versions.push(version));
    }
}

struct StageUniformPlan {
    live_push_slots: [bool; 56],
    uniform_linked_word: Vec<u16>,
    needs_ubuf: bool,
    needs_frag_pos: bool,
    needs_frag_y: bool,
    needs_facing: bool,
    reads_instance_id: bool,
}

fn plan_stage_uniforms(
    shader: &Shader<'_>,
    live_nodes: &[bool],
    uniforms: &mut Vec<Uniform>,
    words: &mut usize,
    ubuf_used_uniforms: &mut Vec<usize>,
) -> Result<StageUniformPlan> {
    let mut live_push_slots = [false; 56];
    let mut live_ubuf_uniform = vec![false; shader.general_uniforms.len()];
    let mut needs_ubuf = false;
    let mut needs_frag_pos = false;
    let mut needs_frag_y = false;
    let mut needs_facing = false;
    let mut reads_instance_id = false;
    for (i, &e) in shader.nodes.iter().enumerate() {
        if !live_nodes[i] {
            continue;
        }
        match e {
            Expr::Input(_, slot @ 4..=59) => {
                live_push_slots[usize::from(slot - 4)] = true;
            }
            Expr::Input(_, GENERAL_INSTANCE_ID)
                if shader.stage == Stage::Vertex && shader.language != Language::Spirv =>
            {
                reads_instance_id = true;
            }
            Expr::Input(_, GENERAL_FRAG_COORD_X) if shader.stage == Stage::Fragment => {
                needs_frag_pos = true;
            }
            Expr::Input(_, GENERAL_FRAG_COORD_Y) if shader.stage == Stage::Fragment => {
                needs_frag_pos = true;
                needs_frag_y = true;
            }
            Expr::Input(_, GENERAL_FACING) if shader.stage == Stage::Fragment => {
                needs_facing = true;
            }
            Expr::UniformLoad { base_word, .. } => {
                if base_word < GENERAL_UBO_TAG {
                    live_ubuf_uniform[usize::from(base_word)] = true;
                }
                needs_ubuf = true;
            }
            _ => {}
        }
    }

    let mut uniform_linked_word = vec![0u16; shader.general_uniforms.len()];
    for (u_idx, u) in shader.general_uniforms.iter().enumerate() {
        if let Some(first_slot) = u.push_slot {
            let start_off = usize::from(first_slot - 4);
            let any_live = (0..u.width).any(|k| live_push_slots[start_off + k]);
            if !any_live {
                continue;
            }
            let (_, linked_word) = allocate_linked_uniform(u, uniforms, words)?;
            uniform_linked_word[u_idx] = linked_word;
        } else if live_ubuf_uniform[u_idx] {
            let (linked_idx, linked_word) = allocate_linked_uniform(u, uniforms, words)?;
            uniform_linked_word[u_idx] = linked_word;
            if !ubuf_used_uniforms.contains(&linked_idx) {
                ubuf_used_uniforms.push(linked_idx);
            }
        }
    }
    Ok(StageUniformPlan {
        live_push_slots,
        uniform_linked_word,
        needs_ubuf,
        needs_frag_pos,
        needs_frag_y,
        needs_facing,
        reads_instance_id,
    })
}

struct StageBuilt {
    push: Vec<Push>,
    push_map: [u8; 56],
    promoted_push: Vec<(u16, u8)>,
    tuples: usize,
    fragment_config: g31_bifrost::raster::FragmentConfig,
    returns: [usize; 8],
    quad_helpers: bool,
    wide_regs: bool,
    mrt_reused_lit: bool,
}

/// Fast hardware `VAR_TEX` + `v2f16` path for general fragment shaders (including
/// specialized post-process variants) whose output is a non-negative constant-weighted
/// linear combination of 1 or 2 raw `vUv` (`slot 0`) `texture(uT, vUv)` samples
/// with optional `[0, 1]` clamping. Uses `Message Preload 1` (`r0:r1`) and optional
/// `Message Preload 2` (`r4:r5`) to eliminate explicit `LD_VAR`/`TEXS_2D.f32` clauses.
#[allow(clippy::too_many_arguments)]
fn try_build_general_var_tex_fp16(
    shader: &Shader<'_>,
    fs_var_loc: &[Option<(u8, u8)>],
    fs_var_slot_flat: [bool; MAX_VARYINGS],
    lookup_unit: &[Option<u8>],
    colors: Slots,
    code: &mut Vec<u8>,
) -> Option<StageBuilt> {
    use g31_bifrost::raster::FragmentConfig;

    if shader.stage != Stage::Fragment
        || !shader.fast_opt
        || shader.disable_fp16_blend
        || shader.language == Language::Spirv
        || !shader.discards.is_empty()
        || shader.frag_depth.is_some()
        || !shader.general_loops.is_empty()
        || colors.mask() != 1
        || colors.secondary.is_some()
        || fs_var_slot_flat[0]
    {
        return None;
    }
    let root = colors.primary[0]
        .and_then(|id| shader.outputs.entries[id].value)
        .filter(|v| v.len == 4)?;

    let nodes = &shader.nodes;

    // Collect every lookup referenced by the 4 output lanes.
    let mut live_lks: Vec<usize> = Vec::new();
    let mut stack = root.idx[..4].to_vec();
    let mut visited = vec![false; nodes.len()];
    while let Some(id) = stack.pop() {
        if id >= nodes.len() || visited[id] {
            continue;
        }
        visited[id] = true;
        if let Expr::Input(_, slot) = nodes[id] {
            if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if !live_lks.contains(&k) {
                    live_lks.push(k);
                }
            } else {
                // Any non-lookup input (uniform, varying, fragcoord, tile) declines.
                return None;
            }
        }
        for s in nodes[id].sources() {
            stack.push(s);
        }
    }
    if !(1..=2).contains(&live_lks.len()) {
        return None;
    }
    live_lks.sort_unstable();

    let mut units = [0u8; 2];
    for (idx, &k) in live_lks.iter().enumerate() {
        let lk = shader.lookups.get(k)?;
        let unit = lookup_unit.get(k).copied().flatten()?;
        if lk.kind != lookups::LookupKind::Sample2D || unit > 3 {
            return None;
        }
        let [u, v] = lk.uv;
        let Expr::Input(Type::F32, ux) = *nodes.get(u)? else {
            return None;
        };
        let Expr::Input(Type::F32, vy) = *nodes.get(v)? else {
            return None;
        };
        if !(GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&ux)
            || !(GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&vy)
            || !(ux - GENERAL_VARYING_BASE).is_multiple_of(4)
            || vy != ux + 1
        {
            return None;
        }
        let decl = usize::from(ux - GENERAL_VARYING_BASE) / 4;
        if fs_var_loc.get(decl).copied().flatten() != Some((0, 0)) {
            return None;
        }
        units[idx] = unit;
    }
    if live_lks.len() == 2 && units[0] == units[1] {
        return None;
    }
    // Canonicalize order so unit 0 always occupies preload 1 (r0:r1) when present.
    if live_lks.len() == 2 && units[1] < units[0] {
        live_lks.swap(0, 1);
        units.swap(0, 1);
    }

    let is_lit = |id: usize, val: f32| -> bool {
        matches!(nodes.get(id), Some(&Expr::Literal(Type::F32, b)) if f32::from_bits(b) == val)
    };
    let strip_unit_clamp = |mut id: usize| -> (usize, bool) {
        if let Some(&Expr::FMin(a, b)) = nodes.get(id) {
            let inner = if is_lit(b, 1.0) {
                Some(a)
            } else if is_lit(a, 1.0) {
                Some(b)
            } else {
                None
            };
            if let Some(m) = inner
                && let Some(&Expr::FMax(x, y)) = nodes.get(m)
            {
                if is_lit(y, 0.0) {
                    id = x;
                    return (id, true);
                } else if is_lit(x, 0.0) {
                    id = y;
                    return (id, true);
                }
            }
        }
        (id, false)
    };

    fn parse_linear(
        nodes: &[Expr],
        live_lks: &[usize],
        lane: usize,
        id: usize,
        depth: u8,
    ) -> Option<(f32, f32, f32)> {
        if depth > 16 {
            return None;
        }
        match *nodes.get(id)? {
            Expr::Literal(Type::F32, bits) => {
                let v = f32::from_bits(bits);
                v.is_finite().then_some((0.0, 0.0, v))
            }
            Expr::Input(Type::F32, slot)
                if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) =>
            {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                let ch = usize::from(slot - GENERAL_LOOKUP_BASE) % 4;
                if ch != lane {
                    return None;
                }
                if k == live_lks[0] {
                    Some((1.0, 0.0, 0.0))
                } else if live_lks.len() == 2 && k == live_lks[1] {
                    Some((0.0, 1.0, 0.0))
                } else {
                    None
                }
            }
            Expr::FAdd(a, b) => {
                let (a0, a1, ab) = parse_linear(nodes, live_lks, lane, a, depth + 1)?;
                let (b0, b1, bb) = parse_linear(nodes, live_lks, lane, b, depth + 1)?;
                Some((a0 + b0, a1 + b1, ab + bb))
            }
            Expr::FMul(a, b) => {
                if let Some(&Expr::Literal(Type::F32, bits)) = nodes.get(b) {
                    let s = f32::from_bits(bits);
                    let (x0, x1, xb) = parse_linear(nodes, live_lks, lane, a, depth + 1)?;
                    Some((x0 * s, x1 * s, xb * s))
                } else if let Some(&Expr::Literal(Type::F32, bits)) = nodes.get(a) {
                    let s = f32::from_bits(bits);
                    let (x0, x1, xb) = parse_linear(nodes, live_lks, lane, b, depth + 1)?;
                    Some((x0 * s, x1 * s, xb * s))
                } else {
                    None
                }
            }
            Expr::Fma(a, b, c) => {
                let (m0, m1, mb) = if let Some(&Expr::Literal(Type::F32, bits)) = nodes.get(b) {
                    let s = f32::from_bits(bits);
                    let (x0, x1, xb) = parse_linear(nodes, live_lks, lane, a, depth + 1)?;
                    (x0 * s, x1 * s, xb * s)
                } else if let Some(&Expr::Literal(Type::F32, bits)) = nodes.get(a) {
                    let s = f32::from_bits(bits);
                    let (x0, x1, xb) = parse_linear(nodes, live_lks, lane, b, depth + 1)?;
                    (x0 * s, x1 * s, xb * s)
                } else {
                    return None;
                };
                let (c0, c1, cb) = parse_linear(nodes, live_lks, lane, c, depth + 1)?;
                Some((m0 + c0, m1 + c1, mb + cb))
            }
            _ => None,
        }
    }

    let fp16_ok = |v: f32| -> bool {
        if !v.is_finite() || v < 0.0 || v > 64.0 {
            return false;
        }
        let h = super::f32_to_f16(v);
        // Decode IEEE-754 binary16 back to f32 to verify accuracy <= 0.001 (~0.25/255).
        let sign = u32::from(h >> 15) << 31;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x3ff);
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127 - 14;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3ff) << 13)
            }
        } else if exp == 31 {
            return false;
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        (f32::from_bits(bits) - v).abs() <= 0.001
    };

    let mut coeffs = [(0.0f32, 0.0f32, 0.0f32); 4];
    for lane in 0..4 {
        let (inner, clamped) = strip_unit_clamp(root.idx[lane]);
        let (w0, w1, b) = parse_linear(nodes, &live_lks, lane, inner, 0)?;
        if !fp16_ok(w0) || !fp16_ok(w1) || !fp16_ok(b) {
            return None;
        }
        if clamped && (w0 < 0.0 || w1 < 0.0 || b < 0.0) {
            return None;
        }
        coeffs[lane] = (w0, w1, b);
    }

    let mut ops: Vec<Op> = Vec::with_capacity(10);
    if live_lks.len() == 1 {
        for pair in 0..2u8 {
            let (w_lo, _, b_lo) = coeffs[usize::from(2 * pair)];
            let (w_hi, _, b_hi) = coeffs[usize::from(2 * pair + 1)];
            if (w_lo, b_lo, w_hi, b_hi) == (1.0, 0.0, 1.0, 0.0) {
                continue;
            }
            let mul = super::pack_v2f16(w_lo, w_hi);
            let add = if b_lo == 0.0 && b_hi == 0.0 {
                0x8000_8000
            } else {
                super::pack_v2f16(b_lo, b_hi)
            };
            ops.push(Op::FmaV2F16Literals {
                dst: pair,
                src: pair,
                mul,
                add,
            });
        }
    } else {
        for pair in 0..2u8 {
            let (w0_lo, w1_lo, b_lo) = coeffs[usize::from(2 * pair)];
            let (w0_hi, w1_hi, b_hi) = coeffs[usize::from(2 * pair + 1)];
            if (w0_lo, b_lo, w0_hi, b_hi) != (1.0, 0.0, 1.0, 0.0) {
                let mul = super::pack_v2f16(w0_lo, w0_hi);
                let add = if b_lo == 0.0 && b_hi == 0.0 {
                    0x8000_8000
                } else {
                    super::pack_v2f16(b_lo, b_hi)
                };
                ops.push(Op::FmaV2F16Literals {
                    dst: pair,
                    src: pair,
                    mul,
                    add,
                });
            }
            if w1_lo != 0.0 || w1_hi != 0.0 {
                let rhs = if w1_lo == 1.0 && w1_hi == 1.0 {
                    4 + pair
                } else {
                    ops.push(Op::FmaV2F16Literals {
                        dst: 2 + pair,
                        src: 4 + pair,
                        mul: super::pack_v2f16(w1_lo, w1_hi),
                        add: 0x8000_8000,
                    });
                    2 + pair
                };
                ops.push(Op::FAddV2F16 {
                    dst: pair,
                    a: pair,
                    b: rhs,
                });
            }
        }
    }
    ops.push(Op::AlphaTestF16 { src: 1, hi: true });
    ops.push(Op::BlendTargetF16(0));

    let code_start = code.len();
    let Ok(Some(enc)) = sched::encode(&ops, true, code) else {
        code.truncate(code_start);
        return None;
    };
    let message_preload = FragmentConfig::var_tex(0, units[0], true, true, false);
    let message_preload_2 = if live_lks.len() == 2 {
        FragmentConfig::var_tex(0, units[1], true, true, false)
    } else {
        0
    };
    Some(StageBuilt {
        push: Vec::new(),
        push_map: [0; 56],
        promoted_push: Vec::new(),
        tuples: enc.tuples,
        fragment_config: FragmentConfig {
            message_preload,
            message_preload_2,
            wait_6: enc.wait_6,
            wait_7: enc.wait_7,
            fp16_blend: true,
            preload_frag_pos: false,
            preload_facing: false,
            frag_coord_y_slot: None,
            vs_wide_regs: false,
            fs_wide_regs: enc.wide_regs,
            tls_per_thread: 0,
            writes_depth: false,
            reads_tile: false,
        },
        returns: enc.returns,
        quad_helpers: true,
        wide_regs: enc.wide_regs,
        mrt_reused_lit: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_general_stage(
    shader: &Shader<'_>,
    plan: StageUniformPlan,
    ubo_linked_word: Vec<u16>,
    packed_vs_varyings: &[PackedVarying],
    fs_var_loc: &[Option<(u8, u8)>],
    fs_var_slot_flat: [bool; MAX_VARYINGS],
    vs_attr_hw_slot: &[Option<u8>],
    lookup_unit: &[Option<u8>],
    live_nodes: Vec<bool>,
    rem_uses: Vec<u32>,
    colors: Slots,
    code: &mut Vec<u8>,
) -> Result<StageBuilt> {
    if shader.stage == Stage::Fragment
        && !plan.needs_ubuf
        && !plan.needs_frag_pos
        && !plan.needs_facing
        && !plan.live_push_slots.iter().any(|&b| b)
        && let Some(built) = try_build_general_var_tex_fp16(
            shader,
            fs_var_loc,
            fs_var_slot_flat,
            lookup_unit,
            colors,
            code,
        )
    {
        return Ok(built);
    }
    let mut slots = Vec::with_capacity(64);
    if shader.stage == Stage::Vertex {
        for axis in 0..2 {
            slots.extend([Push::Viewport(axis); 2]);
        }
        slots.extend([Push::Depth; 2]);
    }

    let mut push_map = [0u8; 56];
    for (u_idx, u) in shader.general_uniforms.iter().enumerate() {
        if let Some(first_slot) = u.push_slot {
            let start_off = usize::from(first_slot - 4);
            let linked_word = plan.uniform_linked_word[u_idx];
            for k in 0..u.width {
                if plan.live_push_slots[start_off + k] {
                    if slots.len() >= 64 {
                        return Err(error(u.line, "push uniform bank limit"));
                    }
                    push_map[start_off + k] = slots.len() as u8;
                    slots.push(Push::Uniform(linked_word + k as u16));
                }
            }
        }
    }

    // Promote static-offset `Expr::UniformLoad` words (overflow uniforms, constant-indexed
    // arrays, static UBO fields) into unused FAU push slots so they become zero-load FAU reads.
    let frag_y_reserve =
        (if plan.needs_frag_y { 3 } else { 0 }) + usize::from(plan.reads_instance_id);
    let mut promoted_push: Vec<(u16, u8)> = Vec::new();
    let mut still_needs_ubuf = false;
    if plan.needs_ubuf {
        let pos_live = if shader.stage == Stage::Vertex {
            let (pl, _, _) = mark_general_live_roots(shader, true, &[], false);
            pl
        } else {
            Vec::new()
        };
        let mut has_dynamic = false;
        let mut static_words: Vec<(u16, u32, u32, bool)> = Vec::new(); // (word, total_uses, max_uses, in_pos)
        for (i, &e) in shader.nodes.iter().enumerate() {
            if !live_nodes[i] {
                continue;
            }
            if matches!(e, Expr::UniformLoad { .. }) {
                if let Some(w) = static_uniform_linked_word(
                    shader,
                    &plan.uniform_linked_word,
                    &ubo_linked_word,
                    e,
                ) {
                    let uses = rem_uses[i];
                    let in_p = pos_live.get(i).copied().unwrap_or(false);
                    if let Some(ent) = static_words.iter_mut().find(|x| x.0 == w) {
                        ent.1 = ent.1.saturating_add(uses);
                        ent.2 = ent.2.max(uses);
                        ent.3 |= in_p;
                    } else {
                        static_words.push((w, uses, uses, in_p));
                    }
                } else {
                    has_dynamic = true;
                }
            }
        }
        static_words.sort_by_key(|x| x.0);

        if !has_dynamic && slots.len() + static_words.len() + frag_y_reserve <= 64 {
            // Every static UniformLoad fits directly in FAU push slots -> zero ubuf needed!
            for (w, _, _, _) in static_words {
                let s = slots.len() as u8;
                slots.push(Push::Uniform(w));
                promoted_push.push((w, s));
            }
        } else {
            still_needs_ubuf = has_dynamic || !static_words.is_empty();
            let mut budget = 64usize.saturating_sub(slots.len() + 2 + frag_y_reserve);
            if budget > 0 && !static_words.is_empty() {
                // Group into 16-byte chunks so each promoted chunk eliminates a full LOAD.i128.
                struct ChunkCand {
                    chunk: u16,
                    words: Vec<u16>,
                    total_uses: u32,
                    max_uses: u32,
                    any_in_pos: bool,
                }
                let mut chunks: Vec<ChunkCand> = Vec::new();
                for (w, uses, mu, in_p) in &static_words {
                    let cw = *w & !3;
                    if let Some(c) = chunks.last_mut().filter(|c| c.chunk == cw) {
                        c.words.push(*w);
                        c.total_uses = c.total_uses.saturating_add(*uses);
                        c.max_uses = c.max_uses.max(*mu);
                        c.any_in_pos |= *in_p;
                    } else {
                        chunks.push(ChunkCand {
                            chunk: cw,
                            words: vec![*w],
                            total_uses: *uses,
                            max_uses: *mu,
                            any_in_pos: *in_p,
                        });
                    }
                }
                chunks.sort_by(|a, b| {
                    b.any_in_pos
                        .cmp(&a.any_in_pos)
                        .then_with(|| (b.max_uses > 1).cmp(&(a.max_uses > 1)))
                        .then_with(|| {
                            let sa = u64::from(a.total_uses) * 4 / a.words.len() as u64;
                            let sb = u64::from(b.total_uses) * 4 / b.words.len() as u64;
                            sb.cmp(&sa)
                        })
                        .then_with(|| a.chunk.cmp(&b.chunk))
                });
                for c in chunks {
                    let clen = c.words.len();
                    if clen <= budget {
                        for w in c.words {
                            let s = slots.len() as u8;
                            slots.push(Push::Uniform(w));
                            promoted_push.push((w, s));
                        }
                        budget -= clen;
                    }
                }
                promoted_push.sort_by_key(|&(w, _)| w);
            }
            if !has_dynamic && promoted_push.len() == static_words.len() {
                still_needs_ubuf = false;
            }
        }
    }

    let ubuf_slots = if still_needs_ubuf {
        if slots.len() + 2 > 64 {
            return Err(error(1, "no push room for uniform buffer address"));
        }
        let lo = slots.len() as u8;
        slots.push(Push::UniformBufferLo);
        let hi = slots.len() as u8;
        slots.push(Push::UniformBufferHi);
        Some((lo, hi))
    } else {
        None
    };

    let frag_coord_y_slot = if plan.needs_frag_y {
        if slots.len() % 2 == 1 && slots.len() + 3 <= 64 {
            // Align `(y_scale, y_bias)` to one 64-bit FAU uniform slot so the
            // FMA computing `gl_FragCoord.y` reads both without an extra `Move`.
            slots.push(Push::FragCoordYScale);
        }
        if slots.len() + 2 > 64 {
            return Err(error(1, "no push room for gl_FragCoord.y transform"));
        }
        let s = slots.len() as u8;
        slots.push(Push::FragCoordYScale);
        slots.push(Push::FragCoordYBias);
        Some(s)
    } else {
        None
    };

    let instance_id_slot = if plan.reads_instance_id {
        if slots.len() >= 64 {
            return Err(error(1, "no push room for gl_InstanceID base"));
        }
        let s = slots.len() as u8;
        slots.push(Push::InstanceId);
        Some(s)
    } else {
        None
    };

    let n = shader.nodes.len();
    let tex_skip_mask = if shader.stage == Stage::Fragment
        && shader.discards.is_empty()
        && shader.general_loops.is_empty()
        && !shader.nodes.iter().any(|e| matches!(e, Expr::ClperOld(..)))
    {
        let mut lks: Vec<Lookups> = vec![0; n];
        for (i, &e) in shader.nodes.iter().enumerate() {
            if let Expr::Input(_, slot) = e
                && (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot)
            {
                let k = usize::from(slot - GENERAL_LOOKUP_BASE) / 4;
                if k < shader.lookups.len() {
                    lks[i] = 1 << k;
                }
            } else {
                let mut m = 0;
                for s in e.sources() {
                    m |= lks[s];
                }
                lks[i] = m;
            }
        }
        let mut dep_uv = 0;
        for lk in &shader.lookups {
            if matches!(
                lk.kind,
                lookups::LookupKind::Sample2D
                    | lookups::LookupKind::Volume { .. }
                    | lookups::LookupKind::Shadow { .. }
            ) {
                lk.for_each_source(|src| dep_uv |= lks[src]);
            }
        }
        let all = (0..shader.lookups.len()).fold(0, |all, k| all | 1 << k);
        all & !dep_uv
    } else {
        0
    };
    let mut last_reg_err = None;
    let code_start = code.len();
    let mut fallback: Option<(StageBuilt, Vec<u8>, usize)> = None;
    let can_reorder = shader.stage == Stage::Fragment
        && shader.general_loops.is_empty()
        && ubuf_slots.is_none()
        && shader.discards.is_empty()
        && shader.frag_depth.is_none()
        && colors.iter().count() == 1
        && colors.secondary.is_none();
    // Retry narrow allocation on register exhaustion. The wide retry targets
    // spill traffic and only runs after saving a working wide program.
    // Values can still get lost where the arms of a branch meet. As the last
    // resort, evaluate both sides of every selection.
    let mut branched = false;
    let attempts = [true, false].into_iter().flat_map(|branches| {
        [
            (branches, false, false, false),
            (branches, false, false, true),
            (branches, true, false, false),
            (branches, true, false, true),
            (branches, true, true, false),
        ]
    });
    for (branches, wide_regs, joint_varyings, compact_alu) in attempts {
        if !branches && (!branched || fallback.is_some()) {
            break;
        }
        if compact_alu && (!can_reorder || (wide_regs && fallback.is_none())) {
            continue;
        }
        if joint_varyings && (shader.stage != Stage::Vertex || packed_vs_varyings.len() <= 1) {
            continue;
        }
        code.truncate(code_start);
        let mut emitter = GenEmitter {
            shader,
            ops: Vec::with_capacity(512),
            slots: slots.clone(),
            push_map,
            promoted_push: promoted_push.clone(),
            uniform_linked_word: plan.uniform_linked_word.clone(),
            ubo_linked_word: ubo_linked_word.clone(),
            ubuf_slots,
            attr_hw_slot: vs_attr_hw_slot.to_vec(),
            var_loc: fs_var_loc.to_vec(),
            var_slot_flat: fs_var_slot_flat,
            lookup_unit: lookup_unit.to_vec(),
            live_nodes: live_nodes.clone(),
            rem_uses: rem_uses.clone(),
            node_reg: vec![None; n],
            owner: [None; 64],
            spills: None,
            // The hardware loads these registers before the shader starts.
            reserved_mask: u64::from(plan.needs_frag_pos) << 59
                | u64::from(plan.needs_facing) << 58,
            frag_coord_y_slot,
            instance_id_slot,
            attr_done: [false; MAX_ATTRIBUTES],
            var_done: [false; MAX_VARYINGS],
            lookup_done: [false; MAX_GENERAL_LOOKUPS],
            pending_tex_dead: [0; MAX_GENERAL_LOOKUPS],
            loop_done: [false; MAX_GENERAL_LOOPS],
            next_label: 0,
            in_loop: false,
            point_coord_loaded: false,
            tile_loaded: false,
            any_tile_load: false,
            tex_skip_mask,
            quad_hint: None,
            wide_regs,
            compact_alu,
            r03_lits: [None; 4],
            mrt_reused_lit: false,
            mat_base_cache: Vec::new(),
            later: Vec::new(),
            replaced: vec![false; n],
            branches,
        };

        let mut message_preload_2 = 0;
        let emit_res: Result<()> = (|| {
            if shader.stage == Stage::Vertex {
                if joint_varyings {
                    let all_lanes: Vec<usize> = packed_vs_varyings
                        .iter()
                        .flat_map(|pv| pv.lanes.iter().copied())
                        .collect();
                    emitter.eval_phase(&all_lanes)?;
                }
                // Export all packed varyings into slots 1..=streams
                for (i, pv) in packed_vs_varyings.iter().enumerate() {
                    emitter.place_outputs(&pv.lanes, true, 0x7f, 1)?;
                    emitter.varying_address(i + 1)?;
                    emitter.emit(Op::StoreVarying)?;
                }
                if let Some(ps) = shader.point_size {
                    emitter.place_outputs(&[ps], false, 0x7f, 1)?;
                    let largest = g31_bifrost::raster::MAX_POINT_SIZE;
                    for (bound, op) in [(1f32, Alu::FMax(0, 4)), (largest, Alu::FMin(0, 4))] {
                        emitter.emit(Op::Literal {
                            dst: 4,
                            bits: bound.to_bits(),
                        })?;
                        emitter.emit(Op::Arithmetic { dst: 0, op })?;
                    }
                    emitter.varying_address(1 + packed_vs_varyings.len())?;
                    emitter.emit(Op::StoreVaryingN(1))?;
                }
                // Export gl_Position into slot 0 (use inline literals for perspective bounds
                // so push bank stays full-capacity for uniforms).
                let pos = shader.main;
                emitter.place_outputs(&pos.idx[..4], false, 0x7f, 1)?;
                let perspective =
                    shader.nodes[pos.idx[3]] != Expr::Literal(crate::Type::F32, 1f32.to_bits());
                if perspective {
                    emitter.emit(Op::Arithmetic {
                        dst: 3,
                        op: Alu::Reciprocal(3),
                    })?;
                    emitter.emit(Op::Literal {
                        dst: 4,
                        bits: (-32768f32).to_bits(),
                    })?;
                    emitter.emit(Op::Arithmetic {
                        dst: 3,
                        op: Alu::FMax(3, 4),
                    })?;
                    emitter.emit(Op::Literal {
                        dst: 4,
                        bits: 32768f32.to_bits(),
                    })?;
                    emitter.emit(Op::Arithmetic {
                        dst: 3,
                        op: Alu::FMin(3, 4),
                    })?;
                    for axis in 0..3 {
                        emitter.emit(Op::Arithmetic {
                            dst: axis,
                            op: Alu::FMul(axis, 3),
                        })?;
                    }
                }
                for axis in 0..3 {
                    emitter.emit(Op::Viewport(axis))?;
                }
                emitter.emit(Op::VaryingAddress(0))?;
                emitter.emit(Op::StoreVarying)?;
            } else {
                // Fragment stage: pre-issue smooth varying slot 0 into r0..r3 while ops
                // are empty so `general::encode` promotes it to hardware `Message Preload 1`.
                if !fs_var_slot_flat[0] {
                    let has_slot0 = shader.nodes.iter().enumerate().any(|(i, &e)| {
                        emitter.live_nodes[i]
                            && emitter.rem_uses[i] > 0
                            && matches!(e, Expr::Input(_, slot) if (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot)
                                && fs_var_loc.get(usize::from(slot - GENERAL_VARYING_BASE) / 4).copied().flatten().is_some_and(|(s, _)| s == 0))
                    });
                    if has_slot0 {
                        emitter.emit_varying_slot(0, 0, 1)?;
                        message_preload_2 = emitter.preload_second()?;
                    }
                }
                // Hoist up to one hot scalar push uniform paired repeatedly with literals
                // (`Fma`/`FMul`/`FAdd`/`FSub`) into a register so consumers avoid FAU collisions.
                if shader.general_loops.is_empty() && emitter.pool().len() >= 16 {
                    let mut best: Option<(usize, u8, usize)> = None;
                    for (i, &e) in shader.nodes.iter().enumerate() {
                        if let Expr::Input(_, slot @ 4..=59) = e
                            && emitter.live_nodes[i]
                            && emitter.node_reg[i].is_none()
                        {
                            let mut hits = 0usize;
                            for (j, &u) in shader.nodes.iter().enumerate() {
                                if !emitter.live_nodes[j] {
                                    continue;
                                }
                                let paired = match u {
                                    Expr::Fma(a, b, c) => {
                                        (a == i || b == i || c == i)
                                            && [a, b, c].iter().any(|&s| {
                                                matches!(shader.nodes[s], Expr::Literal(..))
                                            })
                                    }
                                    Expr::FMul(a, b) | Expr::FAdd(a, b) | Expr::FSub(a, b) => {
                                        (a == i || b == i)
                                            && [a, b].iter().any(|&s| {
                                                matches!(shader.nodes[s], Expr::Literal(..))
                                            })
                                    }
                                    _ => false,
                                };
                                if paired {
                                    hits += 1;
                                }
                            }
                            if hits >= 3 && best.is_none_or(|(_, _, bh)| hits > bh) {
                                best = Some((i, slot as u8, hits));
                            }
                        }
                    }
                    if let Some((node, slot, _)) = best {
                        let free_regs = emitter
                            .pool()
                            .iter()
                            .filter(|&&r| {
                                (emitter.reserved_mask & (1u64 << r)) == 0
                                    && emitter.owner[usize::from(r)].is_none()
                            })
                            .count();
                        if free_regs >= 16
                            && let Ok(r) = emitter.alloc_reg(0, shader.lines[node])
                        {
                            let word = emitter.push_map[usize::from(slot - 4)];
                            emitter.emit(Op::Push { dst: r, word })?;
                            emitter.bind_node(node, r);
                        }
                    }
                }
                let lanes = |entry: usize| {
                    let value = shader.outputs.entries[entry].value.as_ref();
                    value.map_or(&[][..], |v| &v.idx[..v.len])
                };
                emitter.later.extend(shader.frag_depth);
                for entry in colors.primary.into_iter().chain([colors.secondary]) {
                    emitter.later.extend(entry.map_or(&[][..], lanes));
                }
                if !shader.discards.is_empty() {
                    let mut d_roots = Vec::with_capacity(shader.discards.len() * 2);
                    for d in &shader.discards {
                        d_roots.push(d.left);
                        d_roots.push(d.right);
                    }
                    emitter.eval_phase(&d_roots)?;
                    for d in &shader.discards {
                        let (rl, tl) = emitter.materialize(d.left, 0)?;
                        let (rr, tr) = emitter.materialize(d.right, 1u64 << rl)?;
                        emitter.emit(Op::Discard(d.cmp, rl, rr))?;
                        if tl {
                            emitter.free_temp(rl);
                        } else if !emitter.is_remat(shader.nodes[d.left]) {
                            emitter.dec_use(d.left);
                        }
                        if tr {
                            emitter.free_temp(rr);
                        } else if !emitter.is_remat(shader.nodes[d.right]) {
                            emitter.dec_use(d.right);
                        }
                    }
                }
                let targets: Vec<(u8, usize)> = colors.iter().collect();
                if targets.is_empty()
                    && colors.secondary.is_none()
                    && shader.discards.is_empty()
                    && shader.frag_depth.is_none()
                {
                    return Err(error(1, "missing fragment color export"));
                }
                if let Some(z) = shader.frag_depth {
                    emitter.eval_phase(&[z])?;
                }
                if targets.is_empty()
                    && colors.secondary.is_none()
                    && let Some(z) = shader.frag_depth
                {
                    let (rz, tz) = emitter.materialize(z, 1u64 << 3)?;
                    emitter.emit(Op::Literal {
                        dst: 3,
                        bits: 1.0f32.to_bits(),
                    })?;
                    emitter.emit(Op::AlphaTest)?;
                    emitter.emit(Op::EmitDepth(rz))?;
                    if tz {
                        emitter.free_temp(rz);
                    } else if !emitter.is_remat(shader.nodes[z]) {
                        emitter.dec_use(z);
                    }
                }
                if let Some(sec_i) = colors.secondary {
                    let sec_val = shader.outputs.entries[sec_i]
                        .value
                        .ok_or(error(1, "unassigned secondary fragment output"))?;
                    let prim_val = colors.primary[0]
                        .map(|ei| {
                            shader.outputs.entries[ei]
                                .value
                                .ok_or(error(1, "unassigned fragment output"))
                        })
                        .transpose()?;
                    let mut src_nodes = Vec::with_capacity(8);
                    let mut dst_regs = Vec::with_capacity(8);
                    if let Some(pv) = prim_val {
                        for (lane, &node) in pv.idx[..pv.len.min(4)].iter().enumerate() {
                            src_nodes.push(node);
                            dst_regs.push(lane as u8);
                        }
                    }
                    for (lane, &node) in sec_val.idx[..sec_val.len.min(4)].iter().enumerate() {
                        src_nodes.push(node);
                        dst_regs.push(4 + lane as u8);
                    }
                    emitter.later.clear();
                    emitter.later.extend(shader.frag_depth);
                    emitter.eval_phase(&src_nodes)?;
                    emitter.move_nodes_to_regs(&src_nodes, &dst_regs, 1)?;
                    let prim_len = prim_val.map_or(0, |pv| pv.len.min(4));
                    for lane in prim_len..4 {
                        emitter.emit(Op::Literal {
                            dst: lane as u8,
                            bits: 0,
                        })?;
                    }
                    for lane in sec_val.len.min(4)..4 {
                        emitter.emit(Op::Literal {
                            dst: 4 + lane as u8,
                            bits: 0,
                        })?;
                    }
                    for &n in &src_nodes {
                        if !emitter.is_remat(shader.nodes[n]) {
                            emitter.dec_use(n);
                        }
                    }
                    emitter.emit(Op::AlphaTest)?;
                    if let Some(z) = shader.frag_depth {
                        let (rz, tz) = emitter.materialize(z, 0xff)?;
                        emitter.emit(Op::EmitDepth(rz))?;
                        if tz {
                            emitter.free_temp(rz);
                        } else if !emitter.is_remat(shader.nodes[z]) {
                            emitter.dec_use(z);
                        }
                    }
                    emitter.emit(Op::BlendTargetDual(0))?;
                } else {
                    for (idx, (slot, entry_i)) in targets.iter().enumerate() {
                        let val = shader.outputs.entries[*entry_i]
                            .value
                            .ok_or(error(1, "unassigned fragment output"))?;
                        emitter.later.clear();
                        emitter.later.extend(shader.frag_depth.filter(|_| idx == 0));
                        for &(_, entry) in &targets[idx + 1..] {
                            emitter.later.extend(lanes(entry));
                        }
                        emitter.place_outputs_opts(
                            &val.idx[..val.len],
                            true,
                            0x0f,
                            idx > 0 && shader.fixed_function_mrt,
                            1,
                        )?;
                        if idx == 0 {
                            emitter.emit(Op::AlphaTest)?;
                            if let Some(z) = shader.frag_depth {
                                let (rz, tz) = emitter.materialize(z, 0x0f)?;
                                emitter.emit(Op::EmitDepth(rz))?;
                                if tz {
                                    emitter.free_temp(rz);
                                } else if !emitter.is_remat(shader.nodes[z]) {
                                    emitter.dec_use(z);
                                }
                            }
                        }
                        emitter.emit(Op::BlendTarget(*slot))?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(err) = emit_res {
            branched |= emitter.next_label != 0;
            if compact_alu {
                continue;
            }
            if err.reason.contains("register") || err.reason.contains("lane missing") {
                last_reg_err = Some(err);
                continue;
            }
            return Err(err);
        }

        let encoded = sched::encode(&emitter.ops, shader.stage == Stage::Fragment, code);
        if compact_alu && !matches!(encoded, Ok(Some(_))) {
            continue;
        }
        let enc = encoded
            .map_err(|_| error(1, "general Bifrost encoding failed"))?
            .ok_or(error(
                1,
                "general Bifrost scheduling rejected instruction sequence",
            ))?;

        // Preload 2 requires a valid preload 1. The wide fallback keeps
        // the original instruction stream if the scheduler declined it.
        if message_preload_2 != 0 && enc.ld_var_preload.is_none() {
            continue;
        }
        let frag_cfg = if shader.stage == Stage::Fragment {
            let message_preload = enc.ld_var_preload.map_or(0, |comps| {
                g31_bifrost::raster::FragmentConfig::ld_var(0, false, comps)
            });
            g31_bifrost::raster::FragmentConfig {
                message_preload,
                message_preload_2,
                wait_6: enc.wait_6,
                wait_7: enc.wait_7,
                fp16_blend: false,
                preload_frag_pos: plan.needs_frag_pos,
                preload_facing: plan.needs_facing,
                frag_coord_y_slot,
                vs_wide_regs: false,
                fs_wide_regs: enc.wide_regs,
                tls_per_thread: enc.tls_per_thread,
                writes_depth: shader.frag_depth.is_some(),
                reads_tile: emitter.any_tile_load,
            }
        } else {
            Default::default()
        };

        #[cfg(test)]
        emitter.keep_version(message_preload_2);
        let built = StageBuilt {
            push: emitter.slots,
            push_map: emitter.push_map,
            promoted_push: emitter.promoted_push,
            tuples: enc.tuples,
            fragment_config: frag_cfg,
            returns: enc.returns,
            quad_helpers: enc.has_quad_helpers,
            wide_regs: enc.wide_regs,
            mrt_reused_lit: emitter.mrt_reused_lit,
        };
        if enc.tls_per_thread != 0 || fallback.is_some() {
            let traffic = emitter
                .ops
                .iter()
                .filter(|op| matches!(op, Op::ThreadLocal { .. }))
                .count();
            if let Some((original, bytes, accesses)) = &fallback {
                if traffic >= *accesses
                    || enc.tls_per_thread > original.fragment_config.tls_per_thread
                    || enc.tuples > original.tuples
                    || code.len() - code_start > bytes.len()
                {
                    break;
                }
            } else if can_reorder
                && traffic >= 16
                && shader.lookups.is_empty()
                && !emitter.any_tile_load
            {
                // Keep the successfully encoded stage until a second schedule
                // proves it reduces TL traffic without raising other costs.
                fallback = Some((built, code.split_off(code_start), traffic));
                continue;
            }
        }
        return Ok(built);
    }
    if let Some((original, bytes, _)) = fallback {
        code.truncate(code_start);
        code.extend_from_slice(&bytes);
        return Ok(original);
    }
    Err(last_reg_err.unwrap_or_else(|| error(1, "register pressure exceeds 60-register limit")))
}

/// Emit split Bifrost v7 IDVS Position + Varying vertex shaders sharing the
/// unified VS push-uniform layout and attribute slots. Each sub-stage chooses
/// 32-reg (`wide=false`) when it fits, falling back independently to 64-reg.
#[allow(clippy::too_many_arguments)]
fn build_general_idvs(
    vertex: &Shader<'_>,
    push_map: [u8; 56],
    promoted_push: &[(u16, u8)],
    uniform_linked_word: &[u16],
    ubo_linked_word: &[u16],
    ubuf_slots: Option<(u8, u8)>,
    instance_id_slot: Option<u8>,
    vs_attr_hw_slot: &[Option<u8>],
    packed_vs_varyings: &[PackedVarying],
    code: &mut Vec<u8>,
) -> Option<(usize, usize, bool, bool)> {
    let start = code.len();
    let n = vertex.nodes.len();

    // 1. Position VS (primary): only gl_Position, r58..r59 reserved for IDVS pos addr.
    let (pos_live_base, _, pos_rem_base) = mark_general_live_roots(vertex, true, &[], false);
    let mut pos_result: Option<(usize, bool)> = None;
    for try_wide in [false, true] {
        code.truncate(start);
        let mut pos_em = GenEmitter {
            shader: vertex,
            ops: Vec::with_capacity(256),
            slots: Vec::new(),
            push_map,
            promoted_push: promoted_push.to_vec(),
            uniform_linked_word: uniform_linked_word.to_vec(),
            ubo_linked_word: ubo_linked_word.to_vec(),
            ubuf_slots,
            attr_hw_slot: vs_attr_hw_slot.to_vec(),
            var_loc: Vec::new(),
            var_slot_flat: [false; MAX_VARYINGS],
            lookup_unit: Vec::new(),
            live_nodes: pos_live_base.clone(),
            rem_uses: pos_rem_base.clone(),
            node_reg: vec![None; n],
            owner: [None; 64],
            spills: None,
            reserved_mask: (1u64 << 58) | (1u64 << 59),
            frag_coord_y_slot: None,
            instance_id_slot,
            attr_done: [false; MAX_ATTRIBUTES],
            var_done: [false; MAX_VARYINGS],
            lookup_done: [false; MAX_GENERAL_LOOKUPS],
            pending_tex_dead: [0; MAX_GENERAL_LOOKUPS],
            loop_done: [false; MAX_GENERAL_LOOPS],
            next_label: 0,
            in_loop: false,
            point_coord_loaded: false,
            tile_loaded: false,
            any_tile_load: false,
            tex_skip_mask: 0,
            quad_hint: None,
            wide_regs: try_wide,
            compact_alu: false,
            r03_lits: [None; 4],
            mrt_reused_lit: false,
            mat_base_cache: Vec::new(),
            later: Vec::new(),
            replaced: vec![false; n],
            branches: true,
        };
        let pos = vertex.main;
        if pos_em.place_outputs(&pos.idx[..4], false, 0x1f, 1).is_err() {
            continue;
        }
        let perspective =
            vertex.nodes[pos.idx[3]] != Expr::Literal(crate::Type::F32, 1f32.to_bits());
        let mut pos_ok = true;
        if perspective {
            let seq = [
                Op::Arithmetic {
                    dst: 3,
                    op: Alu::Reciprocal(3),
                },
                Op::Literal {
                    dst: 4,
                    bits: (-32768f32).to_bits(),
                },
                Op::Arithmetic {
                    dst: 3,
                    op: Alu::FMax(3, 4),
                },
                Op::Literal {
                    dst: 4,
                    bits: 32768f32.to_bits(),
                },
                Op::Arithmetic {
                    dst: 3,
                    op: Alu::FMin(3, 4),
                },
                Op::Arithmetic {
                    dst: 0,
                    op: Alu::FMul(0, 3),
                },
                Op::Arithmetic {
                    dst: 1,
                    op: Alu::FMul(1, 3),
                },
                Op::Arithmetic {
                    dst: 2,
                    op: Alu::FMul(2, 3),
                },
            ];
            for op in seq {
                if pos_em.emit(op).is_err() {
                    pos_ok = false;
                    break;
                }
            }
        }
        if !pos_ok {
            continue;
        }
        for axis in 0..3 {
            if pos_em.emit(Op::Viewport(axis)).is_err() {
                pos_ok = false;
                break;
            }
        }
        if !pos_ok
            || pos_em
                .emit(Op::Literal {
                    dst: 4,
                    bits: 0x0105_e000,
                })
                .is_err()
            || pos_em.emit(Op::StoreIdvsPosition).is_err()
        {
            continue;
        }
        let pos_entry = code.len();
        if let Some(enc) = sched::encode(&pos_em.ops, false, code).ok().flatten() {
            #[cfg(test)]
            pos_em.keep_version(0);
            pos_result = Some((pos_entry, enc.wide_regs));
            break;
        }
    }
    let Some((pos_entry, pos_wide)) = pos_result else {
        code.truncate(start);
        return None;
    };

    // 2. Varying VS (secondary): only packed varyings, r58..r59 free.
    let var_start = code.len();
    let (var_live_base, _, var_rem_base) =
        mark_general_live_roots(vertex, false, packed_vs_varyings, false);
    let mut var_result: Option<(usize, bool)> = None;
    for try_wide in [false, true] {
        code.truncate(var_start);
        let mut var_em = GenEmitter {
            shader: vertex,
            ops: Vec::with_capacity(256),
            slots: Vec::new(),
            push_map,
            promoted_push: promoted_push.to_vec(),
            uniform_linked_word: uniform_linked_word.to_vec(),
            ubo_linked_word: ubo_linked_word.to_vec(),
            ubuf_slots,
            attr_hw_slot: vs_attr_hw_slot.to_vec(),
            var_loc: Vec::new(),
            var_slot_flat: [false; MAX_VARYINGS],
            lookup_unit: Vec::new(),
            live_nodes: var_live_base.clone(),
            rem_uses: var_rem_base.clone(),
            node_reg: vec![None; n],
            owner: [None; 64],
            spills: None,
            reserved_mask: 0,
            frag_coord_y_slot: None,
            instance_id_slot,
            attr_done: [false; MAX_ATTRIBUTES],
            var_done: [false; MAX_VARYINGS],
            lookup_done: [false; MAX_GENERAL_LOOKUPS],
            pending_tex_dead: [0; MAX_GENERAL_LOOKUPS],
            loop_done: [false; MAX_GENERAL_LOOPS],
            next_label: 0,
            in_loop: false,
            point_coord_loaded: false,
            tile_loaded: false,
            any_tile_load: false,
            tex_skip_mask: 0,
            quad_hint: None,
            wide_regs: try_wide,
            compact_alu: false,
            r03_lits: [None; 4],
            mrt_reused_lit: false,
            mat_base_cache: Vec::new(),
            later: Vec::new(),
            replaced: vec![false; n],
            branches: true,
        };
        let mut var_ok = true;
        for (i, pv) in packed_vs_varyings.iter().enumerate() {
            if var_em.place_outputs(&pv.lanes, true, 0x7f, 1).is_err()
                || var_em.varying_address(i + 1).is_err()
                || var_em.emit(Op::StoreVarying).is_err()
            {
                var_ok = false;
                break;
            }
        }
        if !var_ok {
            continue;
        }
        let var_entry = code.len();
        if let Some(enc) = sched::encode(&var_em.ops, false, code).ok().flatten() {
            #[cfg(test)]
            var_em.keep_version(0);
            var_result = Some((var_entry, enc.wide_regs));
            break;
        }
    }
    let Some((var_entry, var_wide)) = var_result else {
        code.truncate(start);
        return None;
    };
    Some((pos_entry, var_entry, pos_wide, var_wide))
}

fn detect_position_bounds(
    vertex: &Shader<'_>,
    vs_plan: &StageUniformPlan,
    vs_attr_hw_slot: &[Option<u8>],
    has_affine: bool,
) -> (Option<super::LinearPos3D>, Option<Box<TilePosition>>) {
    use super::AffineTerm;
    let term_of = |idx: usize| match *vertex.nodes.get(idx)? {
        Expr::Literal(crate::Type::F32, bits) => {
            let f = f32::from_bits(bits);
            f.is_finite().then_some(AffineTerm::Const(f))
        }
        Expr::Input(_, slot @ 4..=59) => {
            let slot = slot as u8;
            for (u_idx, u) in vertex.general_uniforms.iter().enumerate() {
                if let Some(first) = u.push_slot
                    && slot >= first
                    && usize::from(slot - first) < u.width
                {
                    let word = vs_plan.uniform_linked_word[u_idx] + u16::from(slot - first);
                    return Some(AffineTerm::Uniform(word));
                }
            }
            None
        }
        Expr::UniformLoad {
            base_word,
            dynamic_index: None,
            lane,
            ..
        } => {
            if base_word & GENERAL_UBO_TAG == 0 {
                let u_idx = usize::from(base_word);
                let base = *vs_plan.uniform_linked_word.get(u_idx)?;
                Some(AffineTerm::Uniform(base + u16::from(lane)))
            } else {
                None
            }
        }
        _ => None,
    };
    let attr_of = |idx: usize| {
        if let Expr::Input(_, slot) = *vertex.nodes.get(idx)?
            && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot)
        {
            let rel = slot - ATTRIBUTE_BASE;
            let k = usize::from(rel / 4);
            let lane = (rel % 4) as u8;
            let hw = (*vs_attr_hw_slot.get(k)?)?;
            return Some((hw, lane));
        }
        None
    };
    let linear = super::detect_linear_pos3d_with(vertex, &term_of, &attr_of);
    let tiles = if has_affine || linear.is_some() || vertex.language == Language::Spirv {
        None
    } else {
        tiles::detect(vertex, &term_of, &attr_of).map(Box::new)
    };
    (linear, tiles)
}

fn detect_affine_pos2d(
    vertex: &Shader<'_>,
    vs_plan: &StageUniformPlan,
    vs_attr_hw_slot: &[Option<u8>],
) -> Option<super::AffinePos2D> {
    use super::AffineTerm;
    super::detect_affine_pos2d_with(
        vertex,
        |idx| match *vertex.nodes.get(idx)? {
            Expr::Literal(crate::Type::F32, bits) => {
                let f = f32::from_bits(bits);
                f.is_finite().then_some(AffineTerm::Const(f))
            }
            Expr::Input(_, slot @ 4..=59) => {
                let slot = slot as u8;
                for (u_idx, u) in vertex.general_uniforms.iter().enumerate() {
                    if let Some(first) = u.push_slot
                        && slot >= first
                        && usize::from(slot - first) < u.width
                    {
                        let word = vs_plan.uniform_linked_word[u_idx] + u16::from(slot - first);
                        return Some(AffineTerm::Uniform(word));
                    }
                }
                None
            }
            _ => None,
        },
        |idx| {
            if let Expr::Input(_, slot) = *vertex.nodes.get(idx)?
                && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot)
            {
                let rel = slot - ATTRIBUTE_BASE;
                let k = usize::from(rel / 4);
                let lane = (rel % 4) as u8;
                let hw = (*vs_attr_hw_slot.get(k)?)?;
                return Some((hw, lane));
            }
            None
        },
    )
}

/// Recognize only a single, draw-uniform lane compared with a literal.
/// The same matcher runs when discovering and applying a specialization,
/// so distinct conversions and offsets on the same lane cannot alias.
fn guard_expression(nodes: &[Expr], a: usize, b: usize) -> Option<(u8, GuardInput, u32, bool)> {
    let (value, literal, left) = match (nodes.get(a)?, nodes.get(b)?) {
        (expr, Expr::Literal(_, bits)) => (*expr, *bits, false),
        (Expr::Literal(_, bits), expr) => (*expr, *bits, true),
        _ => return None,
    };
    let (slot, input) = match value {
        Expr::Input(_, slot @ 4..=59) => (slot, GuardInput::Raw),
        Expr::FloatToInt { input, signed } => {
            let (slot, bias_bits) = match nodes[input] {
                Expr::Input(Type::F32, slot @ 4..=59) => (slot, 0),
                Expr::FAdd(l, r) => match (nodes[l], nodes[r]) {
                    (Expr::Input(Type::F32, slot @ 4..=59), Expr::Literal(Type::F32, bits))
                    | (Expr::Literal(Type::F32, bits), Expr::Input(Type::F32, slot @ 4..=59)) => {
                        (slot, bits)
                    }
                    _ => return None,
                },
                _ => return None,
            };
            (slot, GuardInput::Truncate { signed, bias_bits })
        }
        _ => return None,
    };
    Some((slot as u8, input, literal, left))
}

fn zero_bias_guard(slot: u8, word: u16) -> UniformGuard {
    UniformGuard {
        word,
        slot,
        input: GuardInput::Raw,
        cmp: g31_bifrost::isa::FloatCmp::Eq as u8,
        rhs_bits: 0,
        rhs_on_left: false,
    }
}

// A shared scale used for both division and multiple products is worth
// one variant bit. Keep the general program for every other value.
fn unit_scale(nodes: &[Expr], live: &[bool]) -> Option<u8> {
    let mut divisors = 0u64;
    let mut products = 0u64;
    let mut repeated = 0u64;
    let bit = |i: usize| match nodes[i] {
        Expr::Input(Type::F32, slot @ 4..=59) => 1u64 << slot,
        _ => 0,
    };
    for (&e, &used) in nodes.iter().zip(live) {
        if !used {
            continue;
        }
        match e {
            Expr::Reciprocal(a) => divisors |= bit(a),
            Expr::FMul(a, b) | Expr::Fma(a, b, _) | Expr::FNma(a, b, _) => {
                let mask = bit(a) | bit(b);
                repeated |= products & mask;
                products |= mask;
            }
            _ => (),
        }
    }
    let eligible = divisors & repeated;
    (eligible != 0).then(|| eligible.trailing_zeros() as u8)
}

fn detect_uniform_guards(
    fragment: &Shader<'_>,
    fs_live: &[bool],
    fs_plan: &StageUniformPlan,
) -> Vec<super::UniformGuard> {
    let n = fragment.nodes.len();
    let mut lks: Vec<Lookups> = vec![0; n];
    let mut has_dyn = vec![false; n];
    for (i, &e) in fragment.nodes.iter().enumerate() {
        let mut m = 0;
        let mut d = false;
        match e {
            Expr::Input(_, slot) if (GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END).contains(&slot) => {
                m |= 1 << (usize::from(slot - GENERAL_LOOKUP_BASE) / 4);
            }
            Expr::UniformLoad {
                dynamic_index: Some(_),
                ..
            } => d = true,
            _ => {}
        }
        for s in e.sources() {
            if s < n {
                m |= lks[s];
                d |= has_dyn[s];
            }
        }
        lks[i] = m;
        has_dyn[i] = d;
    }
    let word_of_slot = |slot: u8| -> Option<u16> {
        for (u_idx, u) in fragment.general_uniforms.iter().enumerate() {
            if let Some(first) = u.push_slot
                && slot >= first
                && usize::from(slot - first) < u.width
            {
                return Some(fs_plan.uniform_linked_word[u_idx] + u16::from(slot - first));
            }
        }
        None
    };
    let mut guards: Vec<super::UniformGuard> = Vec::new();
    let visit_cond = |root: usize, guards: &mut Vec<super::UniformGuard>| {
        let mut stack = vec![root];
        let mut steps = 0usize;
        while let Some(id) = stack.pop() {
            if guards.len() >= 6 || steps >= 32 || id >= n {
                break;
            }
            steps += 1;
            match fragment.nodes[id] {
                Expr::FCompare(cmp, a, b) => {
                    if let Some((slot, input, rhs_bits, rhs_on_left)) =
                        guard_expression(&fragment.nodes, a, b)
                        && let Some(word) = word_of_slot(slot)
                    {
                        let g = super::UniformGuard {
                            word,
                            input,
                            slot,
                            cmp: cmp as u8,
                            rhs_bits,
                            rhs_on_left,
                        };
                        if !guards.contains(&g) {
                            guards.push(g);
                        }
                    }
                }
                Expr::FMin(a, b) | Expr::FMax(a, b) | Expr::FMul(a, b) => {
                    stack.push(b);
                    stack.push(a);
                }
                Expr::FSub(one, inner) if matches!(fragment.nodes.get(one), Some(&Expr::Literal(crate::Type::F32, bits)) if f32::from_bits(bits) == 1.0) =>
                {
                    stack.push(inner);
                }
                Expr::FSelect { cond, yes, no } => {
                    stack.push(no);
                    stack.push(yes);
                    stack.push(cond);
                }
                _ => {}
            }
        }
    };
    // Each lane of a vector conditional is a separate FSelect. Specializing
    // their shared condition affects all lanes, so accumulate distinct ALU
    // nodes per arm while visiting selects with the same condition.
    let mut last_cond = None;
    let mut seen = [[usize::MAX; 16]; 2];
    let mut counts = [0usize; 2];
    let mut heavy_alu_branch = |cond: usize, yes: usize, no: usize| -> bool {
        if yes == no {
            return false;
        }
        if last_cond != Some(cond) {
            last_cond = Some(cond);
            counts = [0; 2];
        }
        let mut count_excl = |root: usize, other: usize, arm: usize| {
            let mut st = [0usize; 32];
            let visited = &mut seen[arm];
            let mut vlen = counts[arm];
            let mut sp = 1usize;
            st[0] = root;
            while sp > 0 && vlen < visited.len() {
                sp -= 1;
                let id = st[sp];
                if id >= n || id == other || visited[..vlen].contains(&id) {
                    continue;
                }
                if matches!(fragment.nodes[id], Expr::Literal(..) | Expr::Input(..)) {
                    continue;
                }
                visited[vlen] = id;
                vlen += 1;
                for s in fragment.nodes[id].sources() {
                    if s < n && sp < st.len() {
                        st[sp] = s;
                        sp += 1;
                    }
                }
            }
            counts[arm] = vlen;
            vlen
        };
        let cy = count_excl(yes, no, 0);
        let cn = count_excl(no, yes, 1);
        cy.max(cn) >= 12
    };
    for (i, &e) in fragment.nodes.iter().enumerate() {
        if !fs_live[i] {
            continue;
        }
        if let Expr::FSelect { cond, yes, no } = e
            && lks[cond] == 0
            && !has_dyn[cond]
            && ((lks[yes] ^ lks[no]) != 0
                || (has_dyn[yes] ^ has_dyn[no])
                || (n >= 64 && heavy_alu_branch(cond, yes, no)))
        {
            visit_cond(cond, &mut guards);
            if guards.len() >= 6 {
                break;
            }
        }
    }
    if guards.len() < 6
        && fragment.lookups.len() >= 4
        && let Some(g) = offset::detect(&fragment.nodes, fs_live, word_of_slot)
        && !guards.contains(&g)
    {
        guards.push(g);
    }
    // One bit covers both signed zeros. No per-value cache key is needed.
    if guards.len() < 6
        && let [lk] = fragment.lookups.as_slice()
        && let lookups::LookupKind::Bias { bias } = lk.kind
        && let Expr::Input(Type::F32, slot @ 4..=59) = fragment.nodes[bias]
        && fs_live[bias]
        && let Some(word) = word_of_slot(slot as u8)
    {
        let guard = zero_bias_guard(slot as u8, word);
        if !guards.contains(&guard) {
            guards.push(guard);
        }
    }
    if guards.is_empty()
        && !fragment.lookups.is_empty()
        && let Some(slot) = unit_scale(&fragment.nodes, fs_live)
        && let Some(word) = word_of_slot(slot)
    {
        guards.push(UniformGuard {
            word,
            slot,
            input: GuardInput::UnitScale,
            cmp: g31_bifrost::isa::FloatCmp::Eq as u8,
            rhs_bits: 1.0f32.to_bits(),
            rhs_on_left: false,
        });
    }
    // Existing texture variants take priority, including the dedicated
    // single-guard unit-scale path.
    if guards.len() < 6 && !matches!(guards.as_slice(),[g] if g.input == GuardInput::UnitScale) {
        crate::glsl::graphics::opt::pixel::detect(fragment, fs_live, word_of_slot, &mut guards);
    }
    guards
}

/// Detect a scalar `uint`/`int` stage control uniform (e.g. an ubershader
/// feature/light bitmask) that gates multiple live `FSelect` nodes solely
/// through integer/bitwise/compare/boolean expressions.
fn detect_spec_uniform(
    stage: &Shader<'_>,
    live: &[bool],
    plan: &StageUniformPlan,
) -> Option<super::VsSpecUniform> {
    use super::super::Class;
    let n = stage.nodes.len();
    if n < 64 {
        return None;
    }
    let mut cands: Vec<(usize, Option<u8>, bool)> = Vec::new();
    for (u_idx, u) in stage.general_uniforms.iter().enumerate() {
        if u.width == 1
            && u.array_len == 1
            && matches!(u.class, Class::Uint | Class::Sint)
            && cands.len() < 16
        {
            cands.push((u_idx, u.push_slot, u.class == Class::Uint));
        }
    }
    if cands.is_empty() {
        return None;
    }
    let mut pure = vec![0u16; n];
    let mut tainted = vec![false; n];
    for (i, &e) in stage.nodes.iter().enumerate() {
        match e {
            Expr::Literal(..) => {}
            Expr::Input(_, slot @ 4..=59) => {
                if let Some(k) = cands.iter().position(|&(_, ps, _)| ps == Some(slot as u8)) {
                    pure[i] = 1u16 << k;
                } else {
                    tainted[i] = true;
                }
            }
            Expr::UniformLoad {
                base_word,
                dynamic_index: None,
                lane: 0,
                ..
            } if base_word < GENERAL_UBO_TAG => {
                if let Some(k) = cands
                    .iter()
                    .position(|&(ui, _, _)| ui == usize::from(base_word))
                {
                    pure[i] = 1u16 << k;
                } else {
                    tainted[i] = true;
                }
            }
            Expr::Bitwise(_, a, b)
            | Expr::IAdd(a, b)
            | Expr::ISub(a, b)
            | Expr::IMul(a, b)
            | Expr::SAdd(a, b)
            | Expr::SSub(a, b)
            | Expr::SMul(a, b)
            | Expr::FCompare(_, a, b)
            | Expr::FAdd(a, b)
            | Expr::FSub(a, b)
            | Expr::FMul(a, b)
            | Expr::FMin(a, b)
            | Expr::FMax(a, b) => {
                pure[i] = pure[a] | pure[b];
                tainted[i] = tainted[a] || tainted[b];
            }
            Expr::FSelect { cond, yes, no } => {
                pure[i] = pure[cond] | pure[yes] | pure[no];
                tainted[i] = tainted[cond] || tainted[yes] || tainted[no];
            }
            _ => {
                tainted[i] = true;
            }
        }
    }
    let mut hits = [0u32; 16];
    for (i, &e) in stage.nodes.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if let Expr::FSelect { cond, yes, no } = e
            && yes != no
            && !tainted[cond]
            && pure[cond].count_ones() == 1
        {
            let k = pure[cond].trailing_zeros() as usize;
            hits[k] = hits[k].saturating_add(1);
        }
    }
    let (best_k, &best_hits) = hits[..cands.len()]
        .iter()
        .enumerate()
        .max_by_key(|&(_, h)| *h)?;
    if best_hits < 4 {
        return None;
    }
    let (u_idx, _, unsigned) = cands[best_k];
    Some(super::VsSpecUniform {
        word: plan.uniform_linked_word[u_idx],
        vs_uniform_idx: u_idx as u16,
        unsigned,
    })
}

pub(super) fn link_general(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    enabled: u8,
    binding: impl Fn(&str) -> Option<(u32, u32)>,
) -> Result<Program> {
    if !vertex.general || !fragment.general {
        return Err(error(1, "both stages must use general profile"));
    }
    if mask != 0 {
        return Err(error(1, "clip distances unsupported on general path"));
    }
    let mut opt_vs = crate::glsl::graphics::opt::optimize(vertex);
    let vs_const_specs = &vertex.vs_const_specs;
    let is_vs_specialized = !vs_const_specs.is_empty();
    let opt_vs2;
    let vertex = if is_vs_specialized && let Some(ref mut vs_mut) = opt_vs {
        let mut sub_any = false;
        for &(u_idx, unsigned, bits) in vs_const_specs {
            if let Some(u) = vs_mut.general_uniforms.get(usize::from(u_idx)).cloned() {
                let lit = Expr::Literal(
                    if unsigned {
                        crate::Type::U32
                    } else {
                        crate::Type::I32
                    },
                    bits,
                );
                for node in &mut vs_mut.nodes {
                    match *node {
                        Expr::Input(_, slot) if u.push_slot == u8::try_from(slot).ok() => {
                            *node = lit;
                            sub_any = true;
                        }
                        Expr::UniformLoad {
                            base_word,
                            dynamic_index: None,
                            lane: 0,
                            ..
                        } if base_word == u_idx => {
                            *node = lit;
                            sub_any = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        if sub_any {
            opt_vs2 = crate::glsl::graphics::opt::optimize(vs_mut);
            opt_vs2.as_ref().unwrap_or(vs_mut)
        } else {
            vs_mut as &Shader<'_>
        }
    } else {
        opt_vs.as_ref().unwrap_or(vertex)
    };
    let mut opt_fs = crate::glsl::graphics::opt::optimize(fragment);
    let guard_specs = &fragment.uniform_guard_specs;
    let fs_const_specs = &fragment.vs_const_specs;
    let is_specialized = !guard_specs.is_empty() || !fs_const_specs.is_empty();
    let opt_fs2;
    let fragment = if is_specialized && let Some(ref mut fs_mut) = opt_fs {
        let mut sub_any = false;
        for &(u_idx, unsigned, bits) in fs_const_specs {
            if let Some(u) = fs_mut.general_uniforms.get(usize::from(u_idx)).cloned() {
                let lit = Expr::Literal(
                    if unsigned {
                        crate::Type::U32
                    } else {
                        crate::Type::I32
                    },
                    bits,
                );
                for node in &mut fs_mut.nodes {
                    match *node {
                        Expr::Input(_, slot) if u.push_slot == u8::try_from(slot).ok() => {
                            *node = lit;
                            sub_any = true;
                        }
                        Expr::UniformLoad {
                            base_word,
                            dynamic_index: None,
                            lane: 0,
                            ..
                        } if base_word == u_idx => {
                            *node = lit;
                            sub_any = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        let len = fs_mut.nodes.len();
        for i in 0..len {
            if let Expr::FCompare(cmp, a, b) = fs_mut.nodes[i]
                && let Some((slot, input, rhs_bits, rhs_on_left)) =
                    guard_expression(&fs_mut.nodes, a, b)
                && let Some(&(_, taken)) = guard_specs.iter().find(|(g, _)| {
                    g.slot == slot
                        && g.input == input
                        && g.cmp == cmp as u8
                        && g.rhs_bits == rhs_bits
                        && g.rhs_on_left == rhs_on_left
                })
            {
                fs_mut.nodes[i] = Expr::Literal(
                    crate::Type::F32,
                    if taken {
                        1.0f32.to_bits()
                    } else {
                        0.0f32.to_bits()
                    },
                );
                sub_any = true;
            }
        }
        // A zero bias preserves implicit derivatives and sampler LOD state.
        // Keep the original uniform live for its other uses and never fold
        // explicit-LOD, transformed bias or nonzero bias into this opcode.
        for lk in &mut fs_mut.lookups {
            if let lookups::LookupKind::Bias { bias } = lk.kind
                && let Expr::Input(Type::F32, slot @ 4..=59) = fs_mut.nodes[bias]
                && guard_specs
                    .iter()
                    .any(|&(g, taken)| taken && g == zero_bias_guard(slot as u8, g.word))
            {
                lk.kind = lookups::LookupKind::Sample2D;
                sub_any = true;
            }
        }
        if let [(g, true)] = guard_specs.as_slice()
            && g.input == GuardInput::UnitScale
        {
            for e in &mut fs_mut.nodes {
                if *e == Expr::Input(Type::F32, g.slot.into()) {
                    *e = Expr::Literal(Type::F32, 1.0f32.to_bits());
                    sub_any = true;
                }
            }
        }
        sub_any |= offset::fold(&mut fs_mut.nodes, guard_specs);
        sub_any |= crate::glsl::graphics::opt::pixel::fold(fs_mut, guard_specs);
        if sub_any {
            opt_fs2 = crate::glsl::graphics::opt::optimize(fs_mut);
            opt_fs2.as_ref().unwrap_or(fs_mut)
        } else {
            fs_mut as &Shader<'_>
        }
    } else {
        opt_fs.as_ref().unwrap_or(fragment)
    };

    // 1. Validate cross-stage uniform name compatibility.
    for vu in &vertex.general_uniforms {
        if fragment.general_samplers.iter().any(|(n, _)| *n == vu.name) {
            return Err(error(vu.line, "sampler/uniform name collision"));
        }
        if let Some(fu) = fragment.general_uniforms.iter().find(|u| u.name == vu.name)
            && (fu.width != vu.width || fu.array_len != vu.array_len)
        {
            return Err(error(fu.line, "uniform type differs between stages"));
        }
    }

    for fu in &fragment.general_uniforms {
        if vertex.general_samplers.iter().any(|(n, _)| *n == fu.name) {
            return Err(error(fu.line, "sampler/uniform name collision"));
        }
    }

    // 2. Resolve fragment outputs.
    let broadcast = matches!(fragment.language, Language::Desktop(_))
        && fragment.outputs.builtin == Some(Builtin::Color);
    let mut colors = fragment.outputs.resolve(binding)?;
    if colors.mask() == 0 {
        return Err(error(1, "missing fragment output"));
    }
    if broadcast && enabled != 0 {
        colors.primary = std::array::from_fn(|i| (enabled & (1 << i) != 0).then_some(0));
    }
    let mut targets = reserve(8).map_err(|_| error(1, "out of memory"))?;
    for (location, i) in colors.iter() {
        if let Some(name) = fragment.outputs.entries[i].name {
            targets.push((location, 0, owned(name)?));
        }
    }
    if let Some(sec_i) = colors.secondary
        && let Some(name) = fragment.outputs.entries[sec_i].name
    {
        targets.push((0, 1, owned(name)?));
    }

    // 3. Fragment liveness -> active varyings & active samplers.
    let (fs_live, fs_live_lookups, fs_rem_uses) =
        mark_general_live_roots(fragment, false, &[], false);
    let mut fs_var_live = vec![false; fragment.general_varyings_in.len()];
    let mut fs_point_coord = false;
    for (i, &e) in fragment.nodes.iter().enumerate() {
        if !fs_live[i] {
            continue;
        }
        if let Expr::Input(_, slot) = e {
            if (GENERAL_VARYING_BASE..GENERAL_LOOKUP_BASE).contains(&slot) {
                let k = usize::from(slot - GENERAL_VARYING_BASE) / 4;
                if k < fs_var_live.len() {
                    fs_var_live[k] = true;
                }
            } else if (GENERAL_POINT_COORD..GENERAL_POINT_COORD + 2).contains(&slot) {
                fs_point_coord = true;
            }
        }
    }

    // Match active FS varyings to VS outputs and pack sub-vec4 varyings of matching
    // interpolation into shared 4-lane hardware slots (e.g. vec3 + float -> 1 vec4).
    let mut fs_var_loc: Vec<Option<(u8, u8)>> = vec![None; fragment.general_varyings_in.len()];
    let mut packed_vs_varyings: Vec<PackedVarying> = Vec::new();
    let mut fs_var_slot_flat = [false; MAX_VARYINGS];
    let mut first_varying_name: Option<String> = None;
    let mut flat_mask: u16 = 0;
    for (k, input) in fragment.general_varyings_in.iter().enumerate() {
        if !fs_var_live[k] {
            continue;
        }
        let decl = input.decl;
        let mut outputs = vertex.general_varyings_out.iter();
        let same = |v: &&Varying<'_>| match (v.location, input.location) {
            (Some(a), Some(b)) => a == b,
            _ => (v.decl.name, v.block, v.part) == (decl.name, input.block, input.part),
        };
        let Some(output) = outputs.find(same) else {
            return Err(error(decl.line, "fragment varying has no vertex producer"));
        };
        if output.decl.width != decl.width
            || output.class != input.class
            || !decl
                .interpolation
                .matches(output.decl.interpolation, vertex.language)
        {
            return Err(error(decl.line, "varying type or interpolation mismatch"));
        }
        let val = output
            .value
            .ok_or(error(decl.line, "vertex varying was never assigned"))?;
        if first_varying_name.is_none() {
            first_varying_name = Some(owned(decl.name)?);
        }
        if let Some((slot_idx, pv)) = packed_vs_varyings
            .iter_mut()
            .enumerate()
            .find(|(_, pv)| pv.interpolation == decl.interpolation && pv.lanes.len() + val.len <= 4)
        {
            let lane_off = pv.lanes.len() as u8;
            pv.lanes.extend_from_slice(&val.idx[..val.len]);
            fs_var_loc[k] = Some((slot_idx as u8, lane_off));
        } else {
            let hw_slot = packed_vs_varyings.len() as u8;
            if usize::from(hw_slot) >= MAX_VARYINGS {
                return Err(error(decl.line, "too many varyings"));
            }
            if decl.interpolation == Interpolation::Flat {
                flat_mask |= 1 << hw_slot;
                fs_var_slot_flat[usize::from(hw_slot)] = true;
            }
            fs_var_loc[k] = Some((hw_slot, 0));
            packed_vs_varyings.push(PackedVarying {
                interpolation: decl.interpolation,
                lanes: val.idx[..val.len].to_vec(),
            });
        }
    }

    // 4. Vertex liveness -> compact live attributes.
    let (vs_live, vs_live_lookups, vs_rem_uses) =
        mark_general_live_roots(vertex, true, &packed_vs_varyings, true);
    let mut samplers = Samplers::default();
    let lookup_unit = samplers.add(fragment, &fs_live_lookups)?;
    let vs_lookup_unit = samplers.add(vertex, &vs_live_lookups)?;
    let vertex_samples = vs_live_lookups.contains(&true);
    let Samplers {
        names: samplers,
        kinds: sampler_kinds,
    } = samplers;
    let mut vs_attr_live = vec![false; vertex.general_attrs.len()];
    for (i, &e) in vertex.nodes.iter().enumerate() {
        if !vs_live[i] {
            continue;
        }
        if let Expr::Input(_, slot) = e
            && (ATTRIBUTE_BASE..ATTRIBUTE_END).contains(&slot)
        {
            let k = usize::from(slot - ATTRIBUTE_BASE) / 4;
            if k < vs_attr_live.len() {
                vs_attr_live[k] = true;
            }
        }
    }
    if !vs_attr_live.iter().any(|&b| b) && !vs_attr_live.is_empty() {
        vs_attr_live[0] = true;
    }
    let mut vs_attr_hw_slot = vec![None; vertex.general_attrs.len()];
    let mut general_attributes: Vec<super::Attribute> = Vec::new();
    for (k, attribute) in vertex.general_attrs.iter().enumerate() {
        let decl = attribute.decl;
        if !vs_attr_live[k] {
            continue;
        }
        let hw = general_attributes.len() as u8;
        if usize::from(hw) >= MAX_ATTRIBUTES {
            return Err(error(decl.line, "too many vertex attributes"));
        }
        vs_attr_hw_slot[k] = Some(hw);
        general_attributes.push(super::Attribute {
            name: owned(decl.name)?,
            location: attribute.location,
            components: decl.width as u8,
            column: attribute.part,
            columns: attribute.columns,
            scalar: scalar_of(attribute.class, decl.line)?,
        });
    }

    // 5. Allocate default uniforms first, then link std140 UBO blocks at 16-byte boundary.
    let mut code = Vec::new();
    let mut uniforms = Vec::new();
    let mut words = 0usize;
    let mut ubuf_vertex_uniforms = Vec::new();
    let mut ubuf_fragment_uniforms = Vec::new();

    let vs_plan = plan_stage_uniforms(
        vertex,
        &vs_live,
        &mut uniforms,
        &mut words,
        &mut ubuf_vertex_uniforms,
    )?;
    let fs_plan = plan_stage_uniforms(
        fragment,
        &fs_live,
        &mut uniforms,
        &mut words,
        &mut ubuf_fragment_uniforms,
    )?;

    let mut blocks = if vertex.blocks.has_blocks() || fragment.blocks.has_blocks() {
        blocks::Interface::link(&vertex.blocks, &fragment.blocks)?
    } else {
        blocks::Interface::default()
    };
    let mut vs_ubo_linked_word = vec![0u16; vertex.general_ubo_slices.len()];
    let mut fs_ubo_linked_word = vec![0u16; fragment.general_ubo_slices.len()];
    if !blocks.blocks.is_empty() {
        let mut block_active = vec![(false, false); blocks.blocks.len()];
        let find_linked_block =
            |linked: &[blocks::Block], stage: &Shader<'_>, local_block: usize| -> Option<usize> {
                let name = stage.blocks.block_name(local_block)?;
                linked.iter().position(|b| b.name == name)
            };
        for (i, &e) in vertex.nodes.iter().enumerate() {
            if vs_live[i]
                && let Expr::UniformLoad { base_word, .. } = e
                && base_word >= GENERAL_UBO_TAG
            {
                let m = &vertex.general_ubo_slices[usize::from(base_word - GENERAL_UBO_TAG)];
                if let Some(bi) = find_linked_block(&blocks.blocks, vertex, m.block) {
                    block_active[bi].0 = true;
                }
            }
        }
        for (i, &e) in fragment.nodes.iter().enumerate() {
            if fs_live[i]
                && let Expr::UniformLoad { base_word, .. } = e
                && base_word >= GENERAL_UBO_TAG
            {
                let m = &fragment.general_ubo_slices[usize::from(base_word - GENERAL_UBO_TAG)];
                if let Some(bi) = find_linked_block(&blocks.blocks, fragment, m.block) {
                    block_active[bi].1 = true;
                }
            }
        }
        if block_active.iter().any(|&(v, f)| v || f) {
            words = words.next_multiple_of(4);
            let ubo_base_word = words;
            let block_starts = blocks.register_general_block_words(&block_active);
            words = words
                .checked_add(blocks.words.len())
                .ok_or(error(1, "linked UBO word limit"))?;
            if words > usize::from(u16::MAX) {
                return Err(error(1, "linked uniform buffer word limit"));
            }
            for (m_idx, m) in vertex.general_ubo_slices.iter().enumerate() {
                if let Some(bi) = find_linked_block(&blocks.blocks, vertex, m.block)
                    && let Some(start) = block_starts[bi]
                {
                    vs_ubo_linked_word[m_idx] = (ubo_base_word as u16) + start + m.word;
                }
            }
            for (m_idx, m) in fragment.general_ubo_slices.iter().enumerate() {
                if let Some(bi) = find_linked_block(&blocks.blocks, fragment, m.block)
                    && let Some(start) = block_starts[bi]
                {
                    fs_ubo_linked_word[m_idx] = (ubo_base_word as u16) + start + m.word;
                }
            }
        }
    }

    let uniform_guards = if fragment.fast_opt
        && !is_specialized
        && fragment.general_loops.is_empty()
        && fragment.language != Language::Spirv
        && blocks.blocks.is_empty()
    {
        detect_uniform_guards(fragment, &fs_live, &fs_plan)
    } else {
        Vec::new()
    };
    let vs_spec_cand = if vertex.fast_opt
        && !is_vs_specialized
        && vertex.general_loops.is_empty()
        && vertex.language != Language::Spirv
        && blocks.blocks.is_empty()
    {
        detect_spec_uniform(vertex, &vs_live, &vs_plan)
    } else {
        None
    };
    let fs_spec_cand = if fragment.fast_opt
        && !is_specialized
        && fragment.general_loops.is_empty()
        && fragment.language != Language::Spirv
        && blocks.blocks.is_empty()
    {
        detect_spec_uniform(fragment, &fs_live, &fs_plan)
    } else {
        None
    };
    let affine_pos2d = detect_affine_pos2d(vertex, &vs_plan, &vs_attr_hw_slot);
    let (linear_pos3d, tile_position) =
        detect_position_bounds(vertex, &vs_plan, &vs_attr_hw_slot, affine_pos2d.is_some());
    // 6. Emit VS and FS machine code.
    let want_idvs_meta = vertex.fast_opt
        && !packed_vs_varyings.is_empty()
        && vertex.point_size.is_none()
        && !vertex_samples;
    let idvs_uni_words = if want_idvs_meta {
        vs_plan.uniform_linked_word.clone()
    } else {
        Vec::new()
    };
    let idvs_ubo_words = if want_idvs_meta {
        vs_ubo_linked_word.clone()
    } else {
        Vec::new()
    };
    let vs_built = build_general_stage(
        vertex,
        vs_plan,
        vs_ubo_linked_word,
        &packed_vs_varyings,
        &[],
        [false; MAX_VARYINGS],
        &vs_attr_hw_slot,
        &vs_lookup_unit,
        vs_live,
        vs_rem_uses,
        colors,
        &mut code,
    )?;

    let fragment_entry = code.len();
    let mut fs_built = build_general_stage(
        fragment,
        fs_plan,
        fs_ubo_linked_word,
        &[],
        &fs_var_loc,
        fs_var_slot_flat,
        &[],
        &lookup_unit,
        fs_live,
        fs_rem_uses,
        colors,
        &mut code,
    )?;
    fs_built.fragment_config.vs_wide_regs = vs_built.wide_regs;

    let (idvs_entries, idvs_wide) = if want_idvs_meta {
        let ubuf_slots = vs_built
            .push
            .iter()
            .position(|p| *p == Push::UniformBufferLo)
            .and_then(|lo| {
                let hi = vs_built
                    .push
                    .iter()
                    .position(|p| *p == Push::UniformBufferHi)?;
                Some((lo as u8, hi as u8))
            });
        let instance_id_slot = vs_built
            .push
            .iter()
            .position(|p| *p == Push::InstanceId)
            .map(|i| i as u8);
        match build_general_idvs(
            vertex,
            vs_built.push_map,
            &vs_built.promoted_push,
            &idvs_uni_words,
            &idvs_ubo_words,
            ubuf_slots,
            instance_id_slot,
            &vs_attr_hw_slot,
            &packed_vs_varyings,
            &mut code,
        ) {
            Some((pos, var, pw, vw)) => (Some((pos, var)), (pw, vw)),
            None => (None, (false, false)),
        }
    } else {
        (None, (false, false))
    };

    let (first_attr_name, first_attr_width) = general_attributes
        .first()
        .map(|a| (a.name.clone(), a.components))
        .ok_or(error(1, "missing vertex attribute"))?;
    let sampler0 = samplers.first().cloned();
    let sampler1 = samplers.get(1).cloned();
    let general_streams = packed_vs_varyings.len() as u8;

    let push_flags = super::PushFlags::from_pushes(&vs_built.push, &fs_built.push, words);
    let fs_code_len = code.len().saturating_sub(fragment_entry);
    Ok(Program {
        code,
        fragment_entry,
        fragment_tuples: fs_built.tuples,
        fragment_schedule: Default::default(),
        reused_literals: 0,
        saved_sample_words: 0,
        uniforms,
        blocks: Arc::new(blocks),
        words,
        vertex_push: vs_built.push,
        captured_inputs: 0,
        fragment_push: fs_built.push,
        flat_integer: None,
        attribute: first_attr_name,
        attribute_active: true,
        attributes: Vec::new(),
        general_attributes,
        general_streams,
        samplers,
        sampler_kinds,
        ubuf_vertex_uniforms,
        ubuf_fragment_uniforms,
        position_width: first_attr_width,
        direct_clip_xy: false,
        affine_pos2d,
        linear_pos3d,
        tile_position,
        locations: [None; 3],
        color: None,
        targets,
        blend_returns: fs_built.returns,
        output_mask: colors.mask(),
        colorless: fragment.outputs.colorless,
        dual_source: colors.secondary.is_some(),
        broadcast,
        advanced: fragment.outputs.advanced,
        varying: first_varying_name,
        sampler: sampler0,
        second_sampler: sampler1,
        buffer_class: None,
        sampled_binding: None,
        uv: None,
        depth_restore: false,
        clip_mask: 0,
        user_discard: !fragment.discards.is_empty(),
        quad_helpers: fs_built.quad_helpers,
        point_size: vertex.point_size.is_some(),
        flat_mask,
        point_coord: fs_point_coord,
        capture: None,
        polygon: None,
        polygon_input: false,
        fast_scheduled: true,
        fragment_config: fs_built.fragment_config,
        idvs_entries,
        idvs_wide,
        raster_validated: std::sync::atomic::AtomicBool::new(false),
        uniform_guards,
        vs_spec_uniform: vs_spec_cand.filter(|_| vs_built.wide_regs || fragment_entry >= 2048),
        fs_spec_uniform: fs_spec_cand.filter(|_| fs_built.wide_regs || fs_code_len >= 768),
        mrt_preserves_regs: fs_built.mrt_reused_lit,
        vertex_samples,
        push_flags,
        id: next_program_id(),
    })
}
