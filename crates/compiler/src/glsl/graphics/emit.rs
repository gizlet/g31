//! Per-component liveness and input/output staging for linked shader pairs.
use super::{
    BLOCK_INPUT, COLOR_INPUT, DRAW_INPUT, POINT_INPUT, PRIMITIVE_INPUT, Result, Shader, Stage,
    Value, error, reserve,
};
use super::{Builtin, Interpolation, Language, SamplerKind, TexelClass, blocks, targets::Slots};
use crate::Expr;
use std::sync::Arc;
mod alpha;
pub use alpha::AlphaTest;
mod feedback;
mod general;
pub(super) use general::used_inputs;
pub use general::{DriverWord, Kernel, link_compute};
#[cfg(test)]
pub(super) use general::{TIGHT, VERSIONS};
mod geometry;
mod inputs;
mod joint;
mod literals;
pub use geometry::{link_evaluation, link_geometry};
mod polygon;
mod samples;
pub use feedback::{FeedbackOutput, FeedbackProgram, FeedbackVarying, link_with_feedback};
use g31_bifrost::isa::{Alu, GraphicsOp as Op, PREFETCH_PADDING};
use g31_bifrost::triangle::{self, list::Integers};
pub use polygon::PolygonProgram;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GuardInput {
    Raw,
    /// Positive float word ordering tests |offset| against a finite bound.
    Magnitude,
    /// An exact +1.0 permits substituting the entire scalar push lane.
    UnitScale,
    /// GLSL int/uint conversion, optionally after a constant FP32 add.
    Truncate {
        signed: bool,
        bias_bits: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniformGuard {
    /// Linked word offset in the caller's packed numeric uniform slice.
    pub word: u16,
    /// Fragment `Expr::Input` push slot (`4..=59`).
    pub slot: u8,
    /// `FloatCmp as u8` (`0=Eq, 1=Gt, 2=Ge, 3=IEq, 4=SGt, 5=SGe, 6=UGt, 7=UGe`).
    pub cmp: u8,
    /// Raw 32-bit literal operand bits.
    pub rhs_bits: u32,
    /// True when the literal is the LHS (`rhs <cmp> uniform`).
    pub rhs_on_left: bool,
    pub(super) input: GuardInput,
}

impl UniformGuard {
    /// A guard can only eliminate a shader comparison if the CPU can
    /// reproduce its operands. Keep the unspecialized program for NaNs,
    /// out-of-range conversions and rounding-sensitive additions.
    pub fn try_eval(self, val: f32) -> Option<bool> {
        let bits = match self.input {
            GuardInput::Raw | GuardInput::UnitScale => val.to_bits(),
            GuardInput::Magnitude => val.to_bits() & 0x7fff_ffff,
            GuardInput::Truncate { signed, bias_bits } => {
                let bias = f32::from_bits(bias_bits);
                let sum = val + bias;
                if !sum.is_finite()
                    || val.is_subnormal()
                    || bias.is_subnormal()
                    || sum.is_subnormal()
                    || f64::from(sum) != f64::from(val) + f64::from(bias)
                {
                    return None;
                }
                if signed {
                    if !(-2147483648.0..2147483648.0).contains(&sum) {
                        return None;
                    }
                    sum as i32 as u32
                } else {
                    if !(0.0..4294967296.0).contains(&sum) {
                        return None;
                    }
                    sum as u32
                }
            }
        };
        let (a_bits, b_bits) = if self.rhs_on_left {
            (self.rhs_bits, bits)
        } else {
            (bits, self.rhs_bits)
        };
        Some(match self.cmp {
            0 => f32::from_bits(a_bits) == f32::from_bits(b_bits),
            1 => f32::from_bits(a_bits) > f32::from_bits(b_bits),
            2 => f32::from_bits(a_bits) >= f32::from_bits(b_bits),
            3 => a_bits == b_bits,
            4 => (a_bits as i32) > (b_bits as i32),
            5 => (a_bits as i32) >= (b_bits as i32),
            6 => a_bits > b_bits,
            7 => a_bits >= b_bits,
            _ => return None,
        })
    }

    pub fn eval(self, val: f32) -> bool {
        self.try_eval(val).unwrap_or(false)
    }
}

/// Scalar integer vertex-stage control uniform (e.g. ubershader feature/light
/// bitmask) eligible for runtime specialization via exact constant folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsSpecUniform {
    /// Linked word offset in the caller's packed numeric uniform slice.
    pub word: u16,
    /// Vertex-stage `general_uniforms` index.
    pub vs_uniform_idx: u16,
    /// True for `uint` (`Type::U32`), false for `int` (`Type::I32`).
    pub unsigned: bool,
}

/// A vector that a vertex shader reads from a buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute {
    pub name: String,
    /// Location that the shader asks for.
    pub location: Option<u8>,
    pub components: u8,
    /// Number of this column of a matrix, and how many the matrix has.
    pub column: u8,
    pub columns: u8,
    pub scalar: super::blocks::Scalar,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Uniform {
    pub name: String,
    /// A scalar or vector occupies 1..=4 words. A column-major mat4
    /// occupies 16 consecutive words and a single GL uniform location.
    pub components: u8,
    /// Columns of a matrix, or 1.
    pub columns: u8,
    /// Array element count (`1` for non-array uniforms, `> 1` for uniform arrays).
    pub array_len: u16,
    /// Whether it is an array, which can have only one element.
    pub array: bool,
    /// Lengths of the arrays around these elements. The innermost ones become
    /// uniforms of their own at the end.
    pub(super) around: super::general::Lengths,
    /// Uniform offset in the caller's packed 32-bit word input slice.
    pub word: u16,
    /// Element scalar type (`Float`, `Int`, or `Uint`).
    pub scalar: super::blocks::Scalar,
    /// The words that it starts with if the shader names a value, else none.
    pub initial: Vec<u32>,
    /// Where a shader wants it, or its first element.
    pub location: Option<u16>,
}

/// What a shader says about one of its samplers.
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerPlace {
    /// Among the uniforms.
    pub location: Option<u16>,
    /// The texture unit that it starts with.
    pub unit: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Push {
    Uniform(u16),
    /// Two FP32 uniform components packed into one `v2f16` push word (lo, hi).
    UniformF16Pair(u16, u16),
    /// One FP32 uniform component in lo f16 and a constant raw f16 word in hi.
    UniformF16ConstHi(u16, u16),
    /// Low 32 bits of the draw's uniform buffer GPU virtual address.
    UniformBufferLo,
    /// High 32 bits of the draw's uniform buffer GPU virtual address.
    UniformBufferHi,
    /// `gl_FragCoord.y` window scale (`1.0` for FBO, `-1.0` when `flip_y`).
    FragCoordYScale,
    /// `gl_FragCoord.y` window bias (`0.5` for FBO, `height - 0.5` when `flip_y`).
    FragCoordYBias,
    // Stage-local word until both raster and capture have allocated
    // ordinary uniforms. The final link replaces every such entry.
    Block(usize),
    // Filled after raster and feedback-only uniforms, before block words.
    AlphaReference,
    PrimitiveId,
    InstanceId,
    TexelCount,
    /// Extent of a live textureSize query with no live texel loads.
    TexelExtent,
    FlatInteger,
    FlatInstance(u32),
    Draw(u8),
    Literal(u32),
    Viewport(u8),
    Depth,
}

/// Preserve the bit patterns provided by the command. For indexed draws
/// base_vertex carries the two's complement bits of vertexOffset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawParameters {
    pub base_vertex: u32,
    pub base_instance: u32,
    pub draw_index: u32,
}

#[derive(Clone, Copy)]
struct BufferPush {
    count: u32,
    flat: Option<(u32, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub enum AffineTerm {
    Const(f32),
    Uniform(u16),
    ScaleBias(u16, f32, f32),
}

impl AffineTerm {
    pub fn eval(self, values: &[f32]) -> Option<f32> {
        let v = match self {
            Self::Const(c) => c,
            Self::Uniform(word) => *values.get(usize::from(word))?,
            Self::ScaleBias(word, s, b) => (*values.get(usize::from(word))?) * s + b,
        };
        v.is_finite().then_some(v)
    }
}

/// Exact affine relationship between a single vertex attribute's `(x, y)` and
/// clip-space `gl_Position.xy / gl_Position.w` when `gl_Position.w` is a
/// positive compile-time constant and `gl_Position.z` is spatially constant.
#[derive(Clone, Copy, Debug)]
pub struct AffinePos2D {
    pub attr: u8,
    pub sx: AffineTerm,
    pub bx: AffineTerm,
    pub sy: AffineTerm,
    pub by: AffineTerm,
    pub z: AffineTerm,
    pub inv_w: f32,
}

impl AffinePos2D {
    pub fn z_in_clip(self, values: &[f32]) -> bool {
        self.z
            .eval(values)
            .is_some_and(|z| (z * self.inv_w).abs() <= 1.0)
    }
    pub fn eval(self, xy: [f32; 2], values: &[f32]) -> Option<[f32; 2]> {
        let sx = self.sx.eval(values)?;
        let bx = self.bx.eval(values)?;
        let sy = self.sy.eval(values)?;
        let by = self.by.eval(values)?;
        let x = (xy[0] * sx + bx) * self.inv_w;
        let y = (xy[1] * sy + by) * self.inv_w;
        (x.is_finite() && y.is_finite()).then_some([x, y])
    }
}

/// Exact affine relationship between a single vertex attribute's `(x, y, z, 1)`
/// and clip-space `gl_Position` (e.g. `mvp * vec4(vertexPosition, 1.0)`),
/// supporting general ortho/perspective matrices checked per draw.
#[derive(Clone, Copy, Debug)]
pub struct LinearPos3D {
    pub attr: u8,
    pub rows: [[AffineTerm; 4]; 4],
}

// Both vertex emitters clamp FRCP to ±32768. A smaller W would make a
// mathematical divide overestimate coverage. Also exclude reciprocals that
// can flush to zero before the position multiplies.
fn projection_inv_w(w: f32) -> Option<f32> {
    (1.0 / 32768.0..=1.0 / f32::MIN_POSITIVE)
        .contains(&w)
        .then(|| 1.0 / w)
}

impl LinearPos3D {
    pub fn eval_ndc(self, xyz: [f32; 3], values: &[f32]) -> Option<[f32; 3]> {
        let mut out = [0.0f32; 4];
        for (r, row) in self.rows.iter().enumerate() {
            let mut sum = 0.0f32;
            for (c, &term) in row.iter().enumerate() {
                let k = term.eval(values)?;
                let v = if c < 3 { xyz[c] } else { 1.0 };
                sum += k * v;
            }
            out[r] = sum;
        }
        let inv_w = projection_inv_w(out[3])?;
        let ndc = [out[0] * inv_w, out[1] * inv_w, out[2] * inv_w];
        (ndc[0].is_finite() && ndc[1].is_finite() && ndc[2].is_finite()).then_some(ndc)
    }
}

pub(super) fn detect_linear_pos3d_with(
    vertex: &Shader<'_>,
    term_of: &impl Fn(usize) -> Option<AffineTerm>,
    attr_of: &impl Fn(usize) -> Option<(u8, u8)>,
) -> Option<LinearPos3D> {
    if vertex.main.len < 4 {
        return None;
    }
    fn negate_term(t: AffineTerm) -> AffineTerm {
        match t {
            AffineTerm::Const(c) => AffineTerm::Const(-c),
            AffineTerm::Uniform(w) => AffineTerm::ScaleBias(w, -1.0, 0.0),
            AffineTerm::ScaleBias(w, s, b) => AffineTerm::ScaleBias(w, -s, -b),
        }
    }
    fn accum(
        nodes: &[Expr],
        idx: usize,
        neg: bool,
        term_of: &impl Fn(usize) -> Option<AffineTerm>,
        attr_of: &impl Fn(usize) -> Option<(u8, u8)>,
        attr: &mut Option<u8>,
        coeff: &mut [Option<AffineTerm>; 4],
    ) -> bool {
        let mut set_slot = |slot: usize, t: AffineTerm| -> bool {
            let t = if neg { negate_term(t) } else { t };
            if coeff[slot].is_some() {
                if let (Some(AffineTerm::Const(a)), AffineTerm::Const(b)) = (coeff[slot], t)
                    && (a + b).is_finite()
                {
                    coeff[slot] = Some(AffineTerm::Const(a + b));
                    return true;
                }
                return false;
            }
            coeff[slot] = Some(t);
            true
        };
        if let Some(t) = term_of(idx) {
            return set_slot(3, t);
        }
        if let Some((hw, lane)) = attr_of(idx) {
            if lane >= 3 || (*attr).is_some_and(|a| a != hw) {
                return false;
            }
            *attr = Some(hw);
            return set_slot(usize::from(lane), AffineTerm::Const(1.0));
        }
        match *nodes.get(idx).unwrap_or(&Expr::GlobalInvocationX) {
            Expr::FAdd(a, b) => {
                accum(nodes, a, neg, term_of, attr_of, attr, coeff)
                    && accum(nodes, b, neg, term_of, attr_of, attr, coeff)
            }
            Expr::FSub(a, b) => {
                accum(nodes, a, neg, term_of, attr_of, attr, coeff)
                    && accum(nodes, b, !neg, term_of, attr_of, attr, coeff)
            }
            Expr::FMul(a, b) => {
                let pair = attr_of(a)
                    .and_then(|al| term_of(b).map(|t| (al, t)))
                    .or_else(|| attr_of(b).and_then(|al| term_of(a).map(|t| (al, t))));
                if let Some(((hw, lane), t)) = pair {
                    if lane >= 3 || (*attr).is_some_and(|a| a != hw) {
                        return false;
                    }
                    *attr = Some(hw);
                    set_slot(usize::from(lane), t)
                } else {
                    false
                }
            }
            Expr::Fma(a, b, c) => {
                let pair = attr_of(a)
                    .and_then(|al| term_of(b).map(|t| (al, t)))
                    .or_else(|| attr_of(b).and_then(|al| term_of(a).map(|t| (al, t))));
                let Some(((hw, lane), t)) = pair else {
                    return false;
                };
                if lane >= 3 || (*attr).is_some_and(|a| a != hw) {
                    return false;
                }
                *attr = Some(hw);
                set_slot(usize::from(lane), t)
                    && accum(nodes, c, neg, term_of, attr_of, attr, coeff)
            }
            Expr::FNma(a, b, c) => {
                let pair = attr_of(a)
                    .and_then(|al| term_of(b).map(|t| (al, t)))
                    .or_else(|| attr_of(b).and_then(|al| term_of(a).map(|t| (al, t))));
                let Some(((hw, lane), t)) = pair else {
                    return false;
                };
                if lane >= 3 || (*attr).is_some_and(|a| a != hw) {
                    return false;
                }
                *attr = Some(hw);
                set_slot(usize::from(lane), negate_term(t))
                    && accum(nodes, c, neg, term_of, attr_of, attr, coeff)
            }
            _ => false,
        }
    }
    let mut attr = None;
    let mut rows = [[AffineTerm::Const(0.0); 4]; 4];
    for r in 0..4 {
        let mut coeff = [None; 4];
        if !accum(
            &vertex.nodes,
            vertex.main.idx[r],
            false,
            term_of,
            attr_of,
            &mut attr,
            &mut coeff,
        ) {
            return None;
        }
        for c in 0..4 {
            rows[r][c] = coeff[c].unwrap_or(AffineTerm::Const(0.0));
        }
    }
    Some(LinearPos3D { attr: attr?, rows })
}

pub(super) fn detect_affine_pos2d_with(
    vertex: &Shader<'_>,
    term_of: impl Fn(usize) -> Option<AffineTerm>,
    attr_of: impl Fn(usize) -> Option<(u8, u8)>,
) -> Option<AffinePos2D> {
    if vertex.main.len < 4 {
        return None;
    }
    let pos = vertex.main.idx.clone();
    let w = match vertex.nodes.get(pos[3])? {
        Expr::Literal(crate::Type::F32, bits) => f32::from_bits(*bits),
        _ => return None,
    };
    let inv_w = projection_inv_w(w)?;
    let parse_scaled = |idx: usize| -> Option<(u8, u8, AffineTerm)> {
        if let Some((hw, lane)) = attr_of(idx) {
            return Some((hw, lane, AffineTerm::Const(1.0)));
        }
        if let Expr::FMul(a, b) = *vertex.nodes.get(idx)? {
            if let (Some((hw, lane)), Some(s)) = (attr_of(a), term_of(b)) {
                return Some((hw, lane, s));
            }
            if let (Some(s), Some((hw, lane))) = (term_of(a), attr_of(b)) {
                return Some((hw, lane, s));
            }
        }
        None
    };
    let parse_affine = |idx: usize| -> Option<(u8, u8, AffineTerm, AffineTerm)> {
        if let Some((hw, lane, s)) = parse_scaled(idx) {
            return Some((hw, lane, s, AffineTerm::Const(0.0)));
        }
        match *vertex.nodes.get(idx)? {
            Expr::FAdd(a, b) => {
                if let (Some((hw, lane, s)), Some(bias)) = (parse_scaled(a), term_of(b)) {
                    return Some((hw, lane, s, bias));
                }
                if let (Some(bias), Some((hw, lane, s))) = (term_of(a), parse_scaled(b)) {
                    return Some((hw, lane, s, bias));
                }
            }
            Expr::FSub(a, b) => {
                if let (Some((hw, lane, s)), Some(AffineTerm::Const(bias))) =
                    (parse_scaled(a), term_of(b))
                {
                    return Some((hw, lane, s, AffineTerm::Const(-bias)));
                }
            }
            Expr::Fma(a, b, c) => {
                let bias = term_of(c)?;
                if let (Some((hw, lane)), Some(s)) = (attr_of(a), term_of(b)) {
                    return Some((hw, lane, s, bias));
                }
                if let (Some(s), Some((hw, lane))) = (term_of(a), attr_of(b)) {
                    return Some((hw, lane, s, bias));
                }
            }
            _ => {}
        }
        None
    };
    let (ax, lx, sx, bx) = parse_affine(pos[0])?;
    let (ay, ly, sy, by) = parse_affine(pos[1])?;
    let z = term_of(pos[2]).or_else(|| {
        if let Some(&Expr::Fma(a, b, c)) = vertex.nodes.get(pos[2])
            && let (Some(AffineTerm::Const(s)), Some(AffineTerm::Const(bias))) =
                (term_of(b), term_of(c))
            && let Some(AffineTerm::Uniform(word)) = term_of(a)
        {
            return Some(AffineTerm::ScaleBias(word, s, bias));
        }
        None
    })?;
    if ax != ay || lx != 0 || ly != 1 {
        return None;
    }
    Some(AffinePos2D {
        attr: ax,
        sx,
        bx,
        sy,
        by,
        z,
        inv_w,
    })
}

#[derive(Clone, Copy, Debug)]
enum FastPushOp {
    CopyRun { dst: u8, src: u16, len: u8 },
    F16Pair { dst: u8, lo: u16, hi: u16 },
    F16ConstHi { dst: u8, lo: u16, hi: u16 },
    UbufLo { dst: u8 },
    UbufHi { dst: u8 },
    Literal { dst: u8, bits: u32 },
    Viewport { dst: u8, axis: u8 },
    InstanceId { dst: u8 },
}

/// The constants for `slots`, one after the other. Returns their number.
fn push_words(
    slots: &[Push],
    viewport: [u32; 2],
    values: &[f32],
    ubuf_va: u64,
    instance: Option<u32>,
    out: &mut [u32; 64],
) -> Result<usize> {
    let padded = slots.len().next_multiple_of(2);
    if padded > out.len() {
        return Err(error(1, "push bank overflow"));
    }
    for (dst, s) in out[..slots.len()].iter_mut().zip(slots) {
        *dst = match *s {
            Push::Uniform(i) => values[usize::from(i)].to_bits(),
            Push::UniformF16Pair(lo, hi) => {
                pack_v2f16(values[usize::from(lo)], values[usize::from(hi)])
            }
            Push::UniformF16ConstHi(lo, hi) => {
                u32::from(f32_to_f16(values[usize::from(lo)])) | (u32::from(hi) << 16)
            }
            Push::UniformBufferLo => ubuf_va as u32,
            Push::UniformBufferHi => (ubuf_va >> 32) as u32,
            Push::FragCoordYScale => 1.0f32.to_bits(),
            Push::FragCoordYBias => 0.5f32.to_bits(),
            Push::Literal(bits) => bits,
            Push::Viewport(axis) => (viewport[usize::from(axis)] as f32 * 0.5).to_bits(),
            Push::Depth => 0.5f32.to_bits(),
            Push::InstanceId => instance.ok_or(error(1, "unsupported fast push slot"))?,
            Push::AlphaReference
            | Push::Block(_)
            | Push::PrimitiveId
            | Push::TexelCount
            | Push::TexelExtent
            | Push::FlatInteger
            | Push::FlatInstance(_)
            | Push::Draw(_) => return Err(error(1, "unsupported fast push slot")),
        };
    }
    if padded > slots.len() {
        out[slots.len()] = 0;
    }
    Ok(padded)
}

fn compile_fast_push(slots: &[Push], words: usize) -> Option<(Vec<FastPushOp>, u8)> {
    let padded = slots.len().next_multiple_of(2);
    if padded > 64 {
        return None;
    }
    let mut ops = Vec::with_capacity(slots.len().min(16));
    for (i, s) in slots.iter().enumerate() {
        let dst = i as u8;
        match *s {
            Push::Uniform(u) => {
                if usize::from(u) >= words {
                    return None;
                }
                if let Some(FastPushOp::CopyRun {
                    dst: prev_dst,
                    src,
                    len,
                }) = ops.last_mut()
                    && usize::from(*prev_dst) + usize::from(*len) == i
                    && src.checked_add(u16::from(*len)) == Some(u)
                    && *len < 64
                {
                    *len += 1;
                } else {
                    ops.push(FastPushOp::CopyRun {
                        dst,
                        src: u,
                        len: 1,
                    });
                }
            }
            Push::UniformF16Pair(lo, hi) => {
                if usize::from(lo) >= words || usize::from(hi) >= words {
                    return None;
                }
                ops.push(FastPushOp::F16Pair { dst, lo, hi });
            }
            Push::UniformF16ConstHi(lo, hi) => {
                if usize::from(lo) >= words {
                    return None;
                }
                ops.push(FastPushOp::F16ConstHi { dst, lo, hi });
            }
            Push::UniformBufferLo => ops.push(FastPushOp::UbufLo { dst }),
            Push::UniformBufferHi => ops.push(FastPushOp::UbufHi { dst }),
            Push::FragCoordYScale => ops.push(FastPushOp::Literal {
                dst,
                bits: 1.0f32.to_bits(),
            }),
            Push::FragCoordYBias | Push::Depth => ops.push(FastPushOp::Literal {
                dst,
                bits: 0.5f32.to_bits(),
            }),
            Push::Literal(bits) => ops.push(FastPushOp::Literal { dst, bits }),
            Push::Viewport(axis) => {
                if usize::from(axis) >= 2 {
                    return None;
                }
                ops.push(FastPushOp::Viewport { dst, axis });
            }
            Push::InstanceId => ops.push(FastPushOp::InstanceId { dst }),
            Push::AlphaReference
            | Push::Block(_)
            | Push::PrimitiveId
            | Push::TexelCount
            | Push::TexelExtent
            | Push::FlatInteger
            | Push::FlatInstance(_)
            | Push::Draw(_) => return None,
        }
    }
    if padded > slots.len() {
        ops.push(FastPushOp::Literal {
            dst: slots.len() as u8,
            bits: 0,
        });
    }
    Some((ops, padded as u8))
}

#[derive(Clone, Debug, Default)]
struct PushFlags {
    uses_uniform_buffer: bool,
    reads_primitive_id: bool,
    reads_instance_id: bool,
    fragment_reads_instance_id: bool,
    buffer_sampler: bool,
    extent_slot: Option<u8>,
    draw_slots: [Option<u8>; 3],
    vertex_fast: Option<(Vec<FastPushOp>, u8)>,
    fragment_fast: Option<(Vec<FastPushOp>, u8)>,
}

impl PushFlags {
    fn from_pushes(vertex_push: &[Push], fragment_push: &[Push], words: usize) -> Self {
        let fragment_reads_instance_id = fragment_push
            .iter()
            .any(|p| matches!(p, Push::FlatInstance(_)));
        Self {
            uses_uniform_buffer: vertex_push.contains(&Push::UniformBufferLo)
                || fragment_push.contains(&Push::UniformBufferLo),
            reads_primitive_id: fragment_push.contains(&Push::PrimitiveId),
            reads_instance_id: vertex_push.contains(&Push::InstanceId)
                || fragment_reads_instance_id,
            fragment_reads_instance_id,
            buffer_sampler: fragment_push
                .iter()
                .any(|p| matches!(p, Push::TexelCount | Push::TexelExtent)),
            extent_slot: fragment_push
                .iter()
                .position(|p| *p == Push::TexelExtent)
                .map(|i| i as u8),
            draw_slots: std::array::from_fn(|i| {
                vertex_push
                    .iter()
                    .position(|slot| *slot == Push::Draw(i as u8))
                    .map(|j| j as u8)
            }),
            vertex_fast: compile_fast_push(vertex_push, words),
            fragment_fast: compile_fast_push(fragment_push, words),
        }
    }
}

#[derive(Debug, Default)]
pub struct Program {
    code: Vec<u8>,
    fragment_entry: usize,
    fragment_tuples: usize,
    fragment_schedule: g31_bifrost::isa::schedule::Schedule,
    reused_literals: usize,
    saved_sample_words: usize,
    uniforms: Vec<Uniform>,
    blocks: Arc<blocks::Interface>,
    words: usize,
    vertex_push: Vec<Push>,
    // Generated geometry executes the application VS as an independent
    // capture. Its active default uniforms need no FAU slots on the bridge.
    captured_inputs: usize,
    fragment_push: Vec<Push>,
    flat_integer: Option<(String, Option<u32>)>,
    attribute: String,
    attribute_active: bool,
    attributes: Vec<(String, Option<u8>)>,
    general_attributes: Vec<Attribute>,
    integer_inputs: Integers,
    /// How the vectors between the stages of a general program lie in memory.
    varyings: Vec<triangle::Varying>,
    samplers: Vec<String>,
    sampler_kinds: Vec<(SamplerKind, TexelClass)>,
    sampler_places: Vec<SamplerPlace>,
    /// Those that each stage of a general program uses, one bit for each.
    vertex_samplers: u32,
    fragment_samplers: u32,
    uniform_locations: bool,
    ubuf_vertex_uniforms: Vec<usize>,
    ubuf_fragment_uniforms: Vec<usize>,
    position_width: u8,
    direct_clip_xy: bool,
    affine_pos2d: Option<AffinePos2D>,
    linear_pos3d: Option<LinearPos3D>,
    tile_position: Option<Box<general::TilePosition>>,
    positions: Option<Box<general::Positions>>,
    locations: [Option<u8>; 3],
    color: Option<String>,
    /// What a program with only a fragment stage takes from another one.
    inputs: Vec<super::StageVariable>,
    /// What it gives to the framebuffer, or to another program.
    outputs: Vec<super::StageVariable>,
    targets: Vec<(u8, u8, String)>,
    blend_returns: [usize; 8],
    output_mask: u8,
    colorless: bool,
    dual_source: bool,
    broadcast: bool,
    advanced: super::targets::BlendSupport,
    varying: Option<String>,
    sampler: Option<String>,
    second_sampler: Option<String>,
    buffer_class: Option<g31_bifrost::texel::Class>,
    sampled_binding: Option<(u32, u32)>,
    uv: Option<String>,
    depth_restore: bool,
    clip_mask: u8,
    user_discard: bool,
    quad_helpers: bool,
    point_size: bool,
    flat_mask: u16,
    point_coord: bool,
    capture: Option<FeedbackProgram>,
    polygon: Option<Box<polygon::Recipe>>,
    polygon_input: bool,
    fast_scheduled: bool,
    fragment_config: g31_bifrost::raster::FragmentConfig,
    /// Optional Bifrost v7 IDVS `(position_entry, varying_entry)` byte offsets
    /// appended after the fragment stage inside `code`.
    idvs_entries: Option<(usize, usize)>,
    /// Independent 64-register-per-thread flags `(position_wide, varying_wide)`
    /// for IDVS `VS + 16` primary (`13:12`) and secondary (`15:14`) fields.
    idvs_wide: (bool, bool),
    raster_validated: std::sync::atomic::AtomicBool,
    uniform_guards: Vec<UniformGuard>,
    vs_spec_uniform: Option<VsSpecUniform>,
    fs_spec_uniform: Option<VsSpecUniform>,
    mrt_preserves_regs: bool,
    vertex_samples: bool,
    push_flags: PushFlags,
    /// Such a program has one compute shader and no other stage. Its constants
    /// and uniforms are where others have those of the vertex shader.
    kernel: Option<Box<general::Kernel>>,
    id: u64,
}

/// Whether only the driver knows a uniform with this name.
fn is_hidden(name: &str) -> bool {
    use super::general::{IMAGE, STORAGE, TEXTURE_SIZE, WORKGROUPS};
    let own = [TEXTURE_SIZE, STORAGE, IMAGE];
    own.iter().any(|start| name.starts_with(start)) || name == WORKGROUPS
}

pub(super) fn next_program_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Program {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn fast_scheduled(&self) -> bool {
        self.fast_scheduled
    }
    /// Whether the vertex shader reads textures as well.
    pub fn samples_in_vertices(&self) -> bool {
        self.vertex_samples
    }
    pub fn mrt_preserves_regs(&self) -> bool {
        self.mrt_preserves_regs
    }
    pub fn uniform_guards(&self) -> &[UniformGuard] {
        &self.uniform_guards
    }
    pub fn vs_spec_uniform(&self) -> Option<VsSpecUniform> {
        self.vs_spec_uniform
    }
    pub fn fs_spec_uniform(&self) -> Option<VsSpecUniform> {
        self.fs_spec_uniform
    }
    /// Whether other code can replace this one for some values of uniforms.
    pub fn has_specializations(&self) -> bool {
        !self.uniform_guards.is_empty()
            || self.vs_spec_uniform.is_some()
            || self.fs_spec_uniform.is_some()
    }
    pub fn fragment_config(&self) -> g31_bifrost::raster::FragmentConfig {
        self.fragment_config
    }
    pub fn idvs_entries(&self) -> Option<(usize, usize)> {
        self.idvs_entries
    }
    pub fn idvs_wide(&self) -> (bool, bool) {
        self.idvs_wide
    }
    /// Exclusive end byte offset of the fragment stage (including its prefetch tail).
    pub fn fragment_end(&self) -> usize {
        self.idvs_entries.map_or(self.code.len(), |(pos, _)| pos)
    }
    pub fn raster_validated(&self) -> bool {
        self.raster_validated
            .load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn mark_raster_validated(&self) {
        self.raster_validated
            .store(true, std::sync::atomic::Ordering::Release);
    }
    /// Both stages, each with its own prefetch window. VS starts at 0.
    pub fn code(&self) -> &[u8] {
        if let Some(f) = self.feedback().filter(|_| self.vertex_only()) {
            return f.code();
        }
        &self.code
    }
    pub fn feedback(&self) -> Option<&FeedbackProgram> {
        self.capture.as_ref()
    }
    pub fn vertex_only(&self) -> bool {
        self.code.is_empty() && self.capture.is_some()
    }
    pub fn fragment_entry(&self) -> usize {
        if self.vertex_only() {
            return self.code().len();
        }
        self.fragment_entry
    }
    /// Executable tuples in this fragment stage. Format 12 constant
    /// quadwords and the trailing prefetch window are not instructions.
    pub fn fragment_tuples(&self) -> usize {
        self.fragment_tuples
    }
    /// Post-encoding groups, with their original register liveness and costs.
    pub fn fragment_schedule(&self) -> &g31_bifrost::isa::schedule::Schedule {
        &self.fragment_schedule
    }
    /// Number of EC0 payloads carried in existing literal push words.
    pub fn reused_literals(&self) -> usize {
        self.reused_literals
    }
    /// Original one-tuple clauses removed from normalized sampling.
    /// Admission and tile subdivision still charge these words.
    pub fn saved_sample_words(&self) -> usize {
        self.saved_sample_words
    }
    pub fn uniforms(&self) -> &[Uniform] {
        &self.uniforms
    }
    /// Those that an application can know about. The others come behind them.
    pub fn public_uniforms(&self) -> &[Uniform] {
        let count = self.uniforms.partition_point(|u| !is_hidden(&u.name));
        &self.uniforms[..count]
    }
    /// Full uniform-block reflection. The live block words occupy the
    /// trailing part of the linked input slice in `blocks().words` order.
    pub fn blocks(&self) -> &blocks::Interface {
        &self.blocks
    }
    fn constants(&self, stage: Stage) -> &[Push] {
        match stage {
            Stage::Vertex | Stage::Compute => &self.vertex_push,
            Stage::Fragment => &self.fragment_push,
        }
    }
    /// What a program of a compute shader has besides its uniforms.
    pub fn kernel(&self) -> Option<&general::Kernel> {
        self.kernel.as_deref()
    }
    /// Report stage membership from the live FAU words produced by the
    /// linker, including uniforms shared by both stages.
    pub fn uses_uniform(&self, stage: Stage, index: usize) -> bool {
        if (stage == Stage::Compute) != self.kernel.is_some() {
            return false;
        }
        let Some(uniform) = self.uniforms.get(index) else {
            let sampler = index - self.uniforms.len();
            return match stage {
                Stage::Vertex => self.vertex_samplers & (1 << sampler) != 0,
                Stage::Fragment if self.is_general() => {
                    self.fragment_samplers & (1 << sampler) != 0
                }
                _ => self.sampler_at(sampler).is_some(),
            };
        };
        let total = u16::from(uniform.components).saturating_mul(uniform.array_len);
        let words = uniform.word..uniform.word.saturating_add(total);
        if stage == Stage::Vertex && usize::from(uniform.word) < self.captured_inputs {
            return true;
        }
        let ubuf_list = match stage {
            Stage::Vertex | Stage::Compute => &self.ubuf_vertex_uniforms,
            Stage::Fragment => &self.ubuf_fragment_uniforms,
        };
        if ubuf_list.contains(&index) {
            return true;
        }
        self.constants(stage)
            .iter()
            .chain(
                self.feedback()
                    .filter(|_| stage == Stage::Vertex)
                    .into_iter()
                    .flat_map(|f| f.push.iter()),
            )
            .any(|slot| match *slot {
                Push::Uniform(i) => words.contains(&i),
                Push::UniformF16Pair(a, b) => words.contains(&a) || words.contains(&b),
                Push::UniformF16ConstHi(a, _) => words.contains(&a),
                _ => false,
            })
    }
    pub fn uniform_words(&self) -> usize {
        self.words
    }
    pub fn attribute(&self) -> &str {
        &self.attribute
    }
    /// Interface reflection only lists the position when a live output
    /// actually reads it, even when its declaration has a fixed location.
    pub fn active_attribute(&self) -> Option<&str> {
        self.attribute_active.then_some(self.attribute.as_str())
    }
    /// Explicit GLSL locations in logical position, UV, color order.
    /// API bindings and automatic allocation are resolved by the GL linker.
    pub fn attribute_locations(&self) -> [Option<u8>; 3] {
        self.locations
    }
    /// For the four independent, dense array inputs, each location is
    /// resolved at GL link time. Attribute widths are 3, 3, 4, 4.
    pub fn four_attributes(&self) -> Option<&[(String, Option<u8>)]> {
        (!self.attributes.is_empty()).then_some(&self.attributes)
    }
    /// General-profile active attributes in hardware slot order.
    pub fn general_attributes(&self) -> &[Attribute] {
        &self.general_attributes
    }
    /// Which of these the shader reads as integers.
    pub fn integer_inputs(&self) -> Integers {
        self.integer_inputs
    }
    /// Whether draws are the same with and without transform feedback, because
    /// only a form of its own writes to buffers.
    pub fn draws_apart(&self) -> bool {
        self.feedback().is_none() || self.is_general()
    }
    /// Whether this program was linked via the general 28-register backend.
    pub fn is_general(&self) -> bool {
        !self.general_attributes.is_empty()
    }
    /// Number of active varying streams exported by a general-profile program.
    pub fn general_streams(&self) -> u8 {
        self.varyings.len() as u8
    }
    /// Whether either stage loads uniforms from the draw's uniform buffer (`LOAD.i32`/`LOAD.i128`).
    #[inline]
    fn refresh_push_flags(&mut self) {
        self.push_flags =
            PushFlags::from_pushes(&self.vertex_push, &self.fragment_push, self.words);
    }

    pub fn uses_uniform_buffer(&self) -> bool {
        self.push_flags.uses_uniform_buffer
    }
    pub fn position_components(&self) -> u8 {
        self.position_width
    }
    /// The vertex stage exports (input.x, input.y, 0, 1) before the
    /// standard viewport transform. Derived positions are never assumed
    /// to follow the extent of their source attributes.
    pub fn direct_clip_xy(&self) -> bool {
        self.direct_clip_xy
    }
    pub fn affine_pos2d(&self) -> Option<AffinePos2D> {
        self.affine_pos2d
    }
    pub fn linear_pos3d(&self) -> Option<LinearPos3D> {
        self.linear_pos3d
    }
    /// Only bounds possible coverage. This cannot establish that any pixel is covered.
    pub fn tile_position(&self) -> Option<&general::TilePosition> {
        self.tile_position.as_deref()
    }
    /// What the CPU needs to follow single vertices, if it can.
    pub fn positions(&self) -> Option<&general::Positions> {
        self.positions.as_deref()
    }
    pub fn color_attribute(&self) -> Option<&str> {
        self.color.as_deref()
    }
    pub fn target(&self) -> Option<&str> {
        self.targets().next().map(|(_, name)| name)
    }

    /// Active user-defined fragment outputs in ascending location order.
    /// Built-ins are reflected by output_mask, never by an application name.
    pub fn targets(&self) -> impl ExactSizeIterator<Item = (u8, &str)> + '_ {
        self.targets
            .iter()
            .map(|(slot, _, name)| (*slot, name.as_str()))
    }
    /// Active outputs with their blend source indices. A secondary
    /// contributes to the same color target as the primary.
    pub fn indexed_targets(&self) -> impl ExactSizeIterator<Item = (u8, u8, &str)> + '_ {
        self.targets
            .iter()
            .map(|(slot, index, name)| (*slot, *index, name.as_str()))
    }
    pub(super) fn exchange_with_others(
        &mut self,
        inputs: Vec<super::StageVariable>,
        outputs: Vec<super::StageVariable>,
    ) {
        self.inputs = inputs;
        self.outputs = outputs;
    }
    /// What another program has to give to this one, which has no vertex stage. The
    /// attributes of others are not among them.
    pub fn inputs(&self) -> &[super::StageVariable] {
        &self.inputs
    }
    /// What the last stage gives to the framebuffer, or to another program.
    pub fn outputs(&self) -> &[super::StageVariable] {
        &self.outputs
    }
    pub fn dual_source(&self) -> bool {
        self.dual_source
    }
    /// Byte offset from code() of the clause following this BLEND.
    /// Bifrost terminates on a zero link. An absent target also returns 0.
    pub fn blend_return(&self, slot: usize) -> usize {
        self.blend_returns.get(slot).copied().unwrap_or_default()
    }
    /// The same return point relative to the fragment entry.
    pub fn blend_return_offset(&self, slot: usize) -> usize {
        self.blend_return(slot).saturating_sub(self.fragment_entry)
    }
    pub fn output_mask(&self) -> u8 {
        self.output_mask
    }
    /// The color targets that a draw may change. A shader that writes no
    /// color still has one output, for the coverage of its fragments.
    pub fn written_colors(&self) -> u8 {
        if self.colorless { 0 } else { self.output_mask }
    }
    /// Shader-side declaration only. Raster state and routing must also
    /// permit the equation at the point that the draw is recorded.
    pub fn supports_blend(&self, mode: g31_bifrost::blend::Advanced) -> bool {
        self.advanced.contains(mode)
    }
    pub fn broadcast_color(&self) -> bool {
        self.broadcast
    }
    /// If present, store to VS varying index 1 and load from FS varying
    /// index 0, both referencing one packed RGBA32F buffer (stride 16).
    pub fn varying(&self) -> Option<&str> {
        self.varying.as_deref()
    }
    /// GLSL sampler uniforms use tightly assigned descriptor ordinals.
    pub fn second_sampler(&self) -> Option<&str> {
        self.second_sampler.as_deref()
    }
    pub fn sampler_at(&self, slot: usize) -> Option<&str> {
        if !self.samplers.is_empty() {
            return self.samplers.get(slot).map(String::as_str);
        }
        match slot {
            0 => self.sampler(),
            1 => self.second_sampler(),
            _ => None,
        }
    }
    pub fn sampler_count(&self) -> usize {
        if !self.samplers.is_empty() {
            return self.samplers.len();
        }
        usize::from(self.sampler.is_some()) + usize::from(self.second_sampler.is_some())
    }
    pub fn sampler_kind(&self, slot: usize) -> SamplerKind {
        self.sampler_kinds
            .get(slot)
            .map_or(SamplerKind::Tex2D, |known| known.0)
    }
    /// What the shaders expect from the texture of this sampler.
    pub fn sampler_texels(&self, slot: usize) -> TexelClass {
        self.sampler_kinds
            .get(slot)
            .map_or(TexelClass::Float, |known| known.1)
    }
    pub fn sampler_place(&self, slot: usize) -> SamplerPlace {
        self.sampler_places.get(slot).copied().unwrap_or_default()
    }
    /// Whether a shader names the location of some uniform, which need not be
    /// among those in use.
    pub fn uniform_locations(&self) -> bool {
        self.uniform_locations
    }
    pub fn sampler(&self) -> Option<&str> {
        self.sampler.as_deref()
    }
    /// Vulkan descriptor set and binding for the fragment-stage combined
    /// image sampler. OpenGL programs use the sampler uniform instead.
    pub fn sampled_binding(&self) -> Option<(u32, u32)> {
        self.sampled_binding
    }
    pub fn uv_attribute(&self) -> Option<&str> {
        self.uv.as_deref()
    }
    pub fn restores_depth(&self) -> bool {
        self.depth_restore
    }
    /// A raster vertex shader writes the extra R16F point-size descriptor
    /// after position and all interpolated outputs. Point draws alone can
    /// select this array in place of the fixed width.
    pub fn writes_point_size(&self) -> bool {
        self.point_size
    }
    /// A fragment shader writes `gl_FragDepth` via `ZS_EMIT` (force-late depth).
    pub fn writes_depth(&self) -> bool {
        self.fragment_config.writes_depth
    }
    /// A fragment shader reads the tilebuffer via `LD_TILE` (`GL_EXT_shader_framebuffer_fetch`).
    pub fn reads_tile(&self) -> bool {
        self.fragment_config.reads_tile
    }
    /// LD_VAR_SPECIAL reads the hardware point coordinate, with no extra
    /// interpolation descriptor or vertex output.
    pub fn reads_point_coord(&self) -> bool {
        self.point_coord
    }
    /// Hardware flat inputs in fragment descriptor order. Position and
    /// point size are vertex-only. Clip distances always stay smooth.
    pub fn flat_mask(&self) -> u16 {
        self.flat_mask
    }
    pub fn clip_distance_mask(&self) -> u8 {
        self.clip_mask
    }
    /// User discard survives polygon expansion. Clip-distance tests are
    /// removed from the expanded raster program after geometric clipping.
    pub fn may_discard(&self) -> bool {
        self.clip_mask != 0 || self.user_discard
    }
    /// True when the fragment shader executes quad-level operations (`CLPER_OLD`
    /// for `dFdx`/`dFdy`/`fwidth`) that require 2x2 helper threads to stay alive.
    pub fn uses_quad_helpers(&self) -> bool {
        self.quad_helpers
    }
    pub fn interpolator_count(&self) -> usize {
        if self.is_general() {
            return self.varyings.len();
        }
        usize::from(self.varying.is_some())
            + usize::from(self.color.is_some())
            + (self.clip_mask.count_ones() as usize).div_ceil(4)
    }

    /// How an interpolant lies in the memory of a vertex, for encoders that let
    /// them follow each other. The shaders do not depend on it.
    pub fn stored_varying(&self, i: usize) -> triangle::Varying {
        self.varyings.get(i).copied().unwrap_or(triangle::Varying {
            numbers: triangle::Numbers::Floats,
            lanes: 4,
            offset: 16 * i as u16,
        })
    }
    /// The bytes of all interpolants of a vertex.
    pub fn varying_bytes(&self) -> usize {
        let last = self.interpolator_count().checked_sub(1);
        last.map_or(0, |last| {
            let last = self.stored_varying(last);
            usize::from(last.offset) + last.bytes()
        })
    }

    /// Return stage-local push words, padded to complete FAU register
    /// pairs. Do not reuse the corresponding allocations across live draws.
    pub fn push(&self, stage: Stage, viewport: [u32; 2], values: &[f32]) -> Result<Vec<u32>> {
        self.push_for_primitive(stage, viewport, values, 0)
    }

    /// Only a live fragment use requests the application primitive number.
    #[inline]
    pub fn reads_primitive_id(&self) -> bool {
        self.push_flags.reads_primitive_id
    }
    #[inline]
    pub fn reads_instance_id(&self) -> bool {
        self.push_flags.reads_instance_id
    }
    /// True when the fragment stage reads `Push::FlatInstance` (requires per-instance push).
    #[inline]
    pub fn fragment_reads_instance_id(&self) -> bool {
        self.push_flags.fragment_reads_instance_id
    }
    /// True when vertex `gl_InstanceID` reads hardware `r62` (+ optional base offset in push).
    #[inline]
    pub fn hw_instance_id(&self) -> bool {
        self.is_general() || (self.fast_scheduled && !self.push_flags.fragment_reads_instance_id)
    }
    /// This signed scalar is supplied as a per-primitive raw word. It
    /// does not consume a position, UV or color attribute stream.
    pub fn flat_integer_attribute(&self) -> Option<&str> {
        self.flat_integer.as_ref().map(|(name, _)| name.as_str())
    }
    pub fn flat_integer_location(&self) -> Option<u32> {
        self.flat_integer
            .as_ref()
            .and_then(|(_, location)| *location)
    }

    /// The original GL instance ordinal, shared by every primitive
    /// in this instance. Non-instanced draws supply zero.
    pub fn push_for_instance(
        &self,
        viewport: [u32; 2],
        values: &[f32],
        instance: u32,
    ) -> Result<Vec<u32>> {
        if instance > i32::MAX as u32 {
            return Err(error(1, "instance ordinal outside signed GL range"));
        }
        self.resolve_push(Stage::Vertex, viewport, values, Some(instance), None, None)
    }
    /// The caller supplies the original primitive number, before clipping
    /// and culling. Every derived polygon edge or point shares this value.
    pub fn push_for_primitive(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        id: u32,
    ) -> Result<Vec<u32>> {
        self.resolve_push(
            stage,
            viewport,
            values,
            (stage == Stage::Fragment).then_some(id),
            None,
            None,
        )
    }
    pub fn buffer_sampler_class(&self) -> Option<g31_bifrost::texel::Class> {
        self.buffer_class
    }
    pub fn buffer_sampler_type(&self) -> Option<u32> {
        use g31_bifrost::texel::Class;
        self.buffer_class.map(|class| match class {
            Class::Float => 0x8dc2, // GL_SAMPLER_BUFFER
            Class::Sint => 0x8dd0,  // GL_INT_SAMPLER_BUFFER
            Class::Uint => 0x8dd8,  // GL_UNSIGNED_INT_SAMPLER_BUFFER
        })
    }
    #[inline]
    pub fn buffer_sampler(&self) -> bool {
        self.push_flags.buffer_sampler
    }
    /// The sampler remains active for GL reflection and unit assignment.
    /// Only the draw-time count is required by the physical program.
    #[inline]
    pub fn size_only(&self) -> bool {
        self.push_flags.extent_slot.is_some()
    }
    /// Keep a size-only draw on the ordinary view path for comparison.
    /// This changes how the existing count is supplied. The instructions,
    /// active uniform list and count slot are identical in both modes.
    pub fn require_texel_storage(&mut self) {
        if let Some(slot) = self.extent_slot() {
            self.fragment_push[usize::from(slot)] = Push::TexelCount;
            self.refresh_push_flags();
            if let Some(recipe) = self.polygon.as_mut() {
                recipe.require_texel_storage();
            }
        }
    }
    #[inline]
    pub fn needs_sampled_image(&self) -> bool {
        self.sampler.is_some() && !self.size_only()
    }
    #[inline]
    pub fn extent_slot(&self) -> Option<u8> {
        self.push_flags.extent_slot
    }
    /// Use a count captured from the bound view. A live fetch always
    /// requires the descriptor-backed path including its bounds check.
    pub fn push_for_extent(
        &self,
        viewport: [u32; 2],
        values: &[f32],
        primitive: u32,
        count: u32,
    ) -> Result<Vec<u32>> {
        if !self.size_only() || !(1..=g31_bifrost::texel::MAX_TEXELS).contains(&count) {
            return Err(error(1, "invalid standalone texel extent"));
        }
        self.resolve_push(
            Stage::Fragment,
            viewport,
            values,
            Some(primitive),
            None,
            Some(BufferPush { count, flat: None }),
        )
    }
    /// Exact 64-bit pairs in a raster vertex renderer state's FAU preload.
    pub fn vertex_push_pairs(&self) -> u32 {
        self.vertex_push.len().div_ceil(2) as u32
    }
    /// Exact 64-bit pairs in the fragment renderer state's FAU preload.
    pub fn fragment_push_pairs(&self) -> u32 {
        self.fragment_push.len().div_ceil(2) as u32
    }
    pub fn texel_count_slot(&self) -> Option<u8> {
        self.fragment_push
            .iter()
            .position(|w| *w == Push::TexelCount)
            .map(|i| i as u8)
    }
    pub fn push_for_buffer(
        &self,
        viewport: [u32; 2],
        values: &[f32],
        id: u32,
        view: &g31_bifrost::texel::Prepared,
    ) -> Result<Vec<u32>> {
        if self.texel_count_slot().is_none() || self.buffer_class != Some(view.class()) {
            return Err(error(1, "missing buffer sampler"));
        }
        self.resolve_push(
            Stage::Fragment,
            viewport,
            values,
            Some(id),
            None,
            Some(BufferPush {
                count: view.texels(),
                flat: None,
            }),
        )
    }

    /// One assembled primitive. The caller selects the provoking vertex
    /// before this call and preserves the int bit pattern. Only v7 ALU
    /// instructions may combine the value with the instance ordinal.
    pub fn push_for_buffer_with_flat(
        &self,
        viewport: [u32; 2],
        values: &[f32],
        primitive: u32,
        view: &g31_bifrost::texel::Prepared,
        first: u32,
        instance: u32,
    ) -> Result<Vec<u32>> {
        if self.texel_count_slot().is_none()
            || self.buffer_class != Some(view.class())
            || self.flat_integer.is_none()
            || instance > i32::MAX as u32
        {
            return Err(error(1, "invalid flat integer buffer inputs"));
        }
        self.resolve_push(
            Stage::Fragment,
            viewport,
            values,
            Some(primitive),
            None,
            Some(BufferPush {
                count: view.texels(),
                flat: Some((first, instance)),
            }),
        )
    }
    /// Stage-local word offsets in BaseVertex, BaseInstance, DrawIndex order.
    /// An unused field has no storage. These are distinct from literals.
    #[inline]
    pub fn draw_slots(&self) -> [Option<u8>; 3] {
        self.push_flags.draw_slots
    }
    pub fn push_for_draw(&self, viewport: [u32; 2], params: DrawParameters) -> Result<Vec<u32>> {
        self.resolve_push(Stage::Vertex, viewport, &[], None, Some(params), None)
    }
    fn resolve_push(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        stage_id: Option<u32>,
        draw: Option<DrawParameters>,
        texels: Option<BufferPush>,
    ) -> Result<Vec<u32>> {
        if let Some(f) = self.feedback().filter(|_| self.vertex_only()) {
            if stage == Stage::Fragment {
                return Err(error(1, "capture-only program has no fragment stage"));
            }
            return f.push(values);
        }
        if values.len() != self.words {
            return Err(error(1, "uniform data size mismatch"));
        }
        if viewport.iter().any(|n| !(1..=65536).contains(n)) {
            return Err(error(1, "invalid viewport"));
        }
        let slots = self.constants(stage);
        let mut data = reserve(slots.len() + 1).map_err(|_| error(1, "out of memory"))?;
        for s in slots {
            data.push(match *s {
                Push::Uniform(i) => values[usize::from(i)].to_bits(),
                Push::UniformF16Pair(lo, hi) => {
                    pack_v2f16(values[usize::from(lo)], values[usize::from(hi)])
                }
                Push::UniformF16ConstHi(lo, hi) => {
                    u32::from(f32_to_f16(values[usize::from(lo)])) | (u32::from(hi) << 16)
                }
                Push::UniformBufferLo | Push::UniformBufferHi => {
                    return Err(error(1, "uniform buffer address required"));
                }
                Push::FragCoordYScale => 1.0f32.to_bits(),
                Push::FragCoordYBias => 0.5f32.to_bits(),
                Push::AlphaReference => return Err(error(1, "unresolved alpha reference")),
                Push::Block(_) => return Err(error(1, "unresolved block word")),
                Push::PrimitiveId => {
                    (stage_id.ok_or(error(1, "missing primitive number"))? as f32).to_bits()
                }
                Push::InstanceId => stage_id.ok_or(error(1, "missing GL instance ordinal"))?,
                Push::TexelCount | Push::TexelExtent => {
                    texels.ok_or(error(1, "missing texel buffer size"))?.count
                }
                Push::FlatInteger | Push::FlatInstance(_) => {
                    let (first, instance) = texels
                        .and_then(|v| v.flat)
                        .ok_or(error(1, "missing flat integer attribute"))?;
                    if *s == Push::FlatInteger {
                        first
                    } else {
                        instance
                    }
                }
                Push::Draw(index) => {
                    let p = draw.ok_or(error(1, "missing vertex draw parameters"))?;
                    [p.base_vertex, p.base_instance, p.draw_index][usize::from(index)]
                }
                Push::Literal(bits) => bits,
                Push::Viewport(axis) => (viewport[usize::from(axis)] as f32 * 0.5).to_bits(),
                Push::Depth => 0.5f32.to_bits(),
            });
        }
        if data.len() % 2 != 0 {
            data.push(0);
        }
        Ok(data)
    }

    pub fn has_fast_push(&self) -> bool {
        !self.vertex_only()
            && self.push_flags.vertex_fast.is_some()
            && self.push_flags.fragment_fast.is_some()
    }

    /// Zero-allocation uniform push resolution into a caller-supplied 64-word
    /// stack buffer for ordinary raster passes without per-primitive/draw IDs.
    pub fn push_into(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        out: &mut [u32; 64],
    ) -> Result<usize> {
        self.push_into_inner(stage, viewport, values, 0, None, out)
    }

    /// Zero-allocation push resolution supplying a GL instance ordinal
    /// (`Push::InstanceId`), e.g. `0` for hardware-instanced passes or the
    /// per-instance base ordinal for split draws.
    pub fn push_into_for_instance(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        instance: u32,
        out: &mut [u32; 64],
    ) -> Result<usize> {
        if instance > i32::MAX as u32 {
            return Err(error(1, "instance ordinal outside signed GL range"));
        }
        self.push_into_inner(stage, viewport, values, 0, Some(instance), out)
    }

    /// Zero-allocation push resolution supplying both the uniform buffer GPU
    /// address (`ubuf_va`) and a GL instance ordinal (`Push::InstanceId`).
    pub fn push_into_with_ubuf_for_instance(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        ubuf_va: u64,
        instance: u32,
        out: &mut [u32; 64],
    ) -> Result<usize> {
        if instance > i32::MAX as u32 {
            return Err(error(1, "instance ordinal outside signed GL range"));
        }
        self.push_into_inner(stage, viewport, values, ubuf_va, Some(instance), out)
    }

    /// Zero-allocation push resolution supplying the GPU virtual address of the
    /// uploaded uniform buffer (`ubuf_va`) for shaders using `LOAD.i32`/`LOAD.i128`.
    pub fn push_into_with_ubuf(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        ubuf_va: u64,
        out: &mut [u32; 64],
    ) -> Result<usize> {
        self.push_into_inner(stage, viewport, values, ubuf_va, None, out)
    }

    fn push_into_inner(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        ubuf_va: u64,
        instance: Option<u32>,
        out: &mut [u32; 64],
    ) -> Result<usize> {
        if self.vertex_only() || values.len() != self.words {
            return Err(error(1, "uniform data size mismatch"));
        }
        if viewport[0] == 0 || viewport[0] > 65536 || viewport[1] == 0 || viewport[1] > 65536 {
            return Err(error(1, "invalid viewport"));
        }
        let fast = match stage {
            Stage::Vertex | Stage::Compute => self.push_flags.vertex_fast.as_ref(),
            Stage::Fragment => self.push_flags.fragment_fast.as_ref(),
        };
        if let Some((ops, padded)) = fast {
            for &op in ops {
                match op {
                    FastPushOp::CopyRun { dst, src, len } => {
                        let d = usize::from(dst);
                        let s = usize::from(src);
                        let n = usize::from(len);
                        for (o, &v) in out[d..d + n].iter_mut().zip(&values[s..s + n]) {
                            *o = v.to_bits();
                        }
                    }
                    FastPushOp::F16Pair { dst, lo, hi } => {
                        out[usize::from(dst)] =
                            pack_v2f16(values[usize::from(lo)], values[usize::from(hi)]);
                    }
                    FastPushOp::F16ConstHi { dst, lo, hi } => {
                        out[usize::from(dst)] =
                            u32::from(f32_to_f16(values[usize::from(lo)])) | (u32::from(hi) << 16);
                    }
                    FastPushOp::UbufLo { dst } => {
                        out[usize::from(dst)] = ubuf_va as u32;
                    }
                    FastPushOp::UbufHi { dst } => {
                        out[usize::from(dst)] = (ubuf_va >> 32) as u32;
                    }
                    FastPushOp::Literal { dst, bits } => {
                        out[usize::from(dst)] = bits;
                    }
                    FastPushOp::Viewport { dst, axis } => {
                        out[usize::from(dst)] =
                            (viewport[usize::from(axis)] as f32 * 0.5).to_bits();
                    }
                    FastPushOp::InstanceId { dst } => {
                        out[usize::from(dst)] =
                            instance.ok_or(error(1, "unsupported fast push slot"))?;
                    }
                }
            }
            return Ok(usize::from(*padded));
        }
        let slots = self.constants(stage);
        push_words(slots, viewport, values, ubuf_va, instance, out)
    }

    pub fn push_with_ubuf(
        &self,
        stage: Stage,
        viewport: [u32; 2],
        values: &[f32],
        ubuf_va: u64,
    ) -> Result<Vec<u32>> {
        let mut buf = [0u32; 64];
        let n = self.push_into_with_ubuf(stage, viewport, values, ubuf_va, &mut buf)?;
        Ok(buf[..n].to_vec())
    }
}

pub(super) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 0xff {
        return sign
            | 0x7c00
            | if mant != 0 {
                0x0200 | ((mant >> 13) as u16)
            } else {
                0
            };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - exp16);
        let rounded = (m + 0x0fff + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    if rounded >= 0x800000 {
        let e = exp16 + 1;
        if e >= 31 {
            sign | 0x7c00
        } else {
            sign | ((e as u16) << 10)
        }
    } else {
        sign | ((exp16 as u16) << 10) | ((rounded >> 13) as u16)
    }
}

pub(super) fn pack_v2f16(lo: f32, hi: f32) -> u32 {
    u32::from(f32_to_f16(lo)) | (u32::from(f32_to_f16(hi)) << 16)
}

fn owned(name: &str) -> Result<String> {
    let mut s = String::new();
    s.try_reserve_exact(name.len())
        .map_err(|_| error(1, "out of memory"))?;
    s.push_str(name);
    Ok(s)
}

struct Emitter<'a> {
    shader: &'a Shader<'a>,
    instructions: Vec<Op>,
    slots: Vec<Push>,
    assigned: Vec<u8>,
    refs: Vec<u16>,
    cuts: polygon::Cuts,
    uniform_map: [u8; 56],
    primitive_slot: Option<u8>,
    draw_slots: [Option<u8>; 3],
    point_coord: bool,
    preload_override: Option<u16>,
    preload_override_2: Option<u16>,
    fp16_blend: bool,
}

impl Emitter<'_> {
    const SCALAR_LIMIT: &'static str = "register pressure exceeds scalar graphics limit";
    const CLAUSE_LIMIT: &'static str = "shader clause limit";

    fn emit(&mut self, op: Op) -> Result<()> {
        if self.instructions.len() >= 4096 {
            return Err(error(1, Self::CLAUSE_LIMIT));
        }
        self.instructions.push(op);
        Ok(())
    }

    fn literal(&mut self, dst: u8, bits: u32, line: usize) -> Result<Op> {
        let literal = Push::Literal(bits);
        let slot = if let Some(n) = self.slots.iter().position(|x| *x == literal) {
            n
        } else {
            if self.slots.len() >= 64 {
                if self.shader.fast_opt && self.shader.stage == Stage::Fragment {
                    return Ok(Op::Literal { dst, bits });
                }
                return Err(error(line, "push constant limit"));
            }
            self.slots.push(literal);
            self.slots.len() - 1
        };
        Ok(Op::Push {
            dst,
            word: slot as u8,
        })
    }

    fn scalar(&mut self, root: usize, target: u8) -> Result<()> {
        // Reserve r0..3 for stores and r8..11 for attribute/texel.
        // Preserve the secondary FS interpolant or the point coordinate
        // across the primary interpolation and texture lookup.
        let scratch = if self.shader.stage == Stage::Fragment && self.shader.color_varying.is_some()
        {
            0x00f0
        } else if self.point_coord {
            0xc0f0
        } else {
            0xf0f0
        };
        self.scalar_with(root, target, scratch)
    }

    fn scalar_with(&mut self, root: usize, target: u8, scratch: u16) -> Result<()> {
        self.scalar_bound(root, target, scratch, &[])
    }
    fn scalar_bound(
        &mut self,
        root: usize,
        target: u8,
        scratch: u16,
        bound: &[Option<u8>],
    ) -> Result<()> {
        let source = self.shader;
        let refs = &mut self.refs;
        refs.fill(0);
        // Order a bounded SSA DAG in postorder. Loading all matrix words
        // in declaration order would exhaust scratch before the first dot.
        let mut order = reserve(root + 1).map_err(|_| error(1, "out of memory"))?;
        let mut pending = reserve(3 * root + 4).map_err(|_| error(1, "out of memory"))?;
        pending.push((root, false));
        while let Some((i, visited)) = pending.pop() {
            if visited {
                order.push(i);
                continue;
            }
            refs[i] += 1;
            if refs[i] != 1 {
                continue;
            }
            pending.push((i, true));
            if !matches!(bound.get(i), Some(Some(_))) {
                pending.extend(source.nodes[i].sources().rev().map(|s| (s, false)));
            }
        }
        let mut free = scratch;
        let mut loaded = None;
        let mut pushed: Option<(usize, u8, u8)> = None;
        for i in order {
            let line = source.lines[i];
            let e = source.nodes[i];
            if let Some(&Some(src)) = bound.get(i) {
                self.assigned[i] = src;
                if i == root && target != src {
                    self.emit(Op::Move { dst: target, src })?;
                }
                continue;
            }
            if let Expr::Input(_, slot @ (0..4 | COLOR_INPUT..=65)) = e {
                let src = if slot < 4 {
                    8 + slot as u8
                } else if slot >= POINT_INPUT {
                    12 + (slot - POINT_INPUT) as u8
                } else {
                    12 + (slot - COLOR_INPUT) as u8
                };
                self.assigned[i] = src;
                if i == root {
                    self.emit(Op::Move { dst: target, src })?;
                }
                continue;
            }
            let dst = if i == root {
                target
            } else {
                if free == 0 {
                    return Err(error(line, Self::SCALAR_LIMIT));
                }
                let temp = free.trailing_zeros() as u8;
                free &= !(1 << temp);
                temp
            };
            let r = |node: usize| self.assigned[node];
            let mut op = match e {
                Expr::Input(crate::Type::F32, slot @ 80..=95)
                    if !self.shader.attributes.is_empty() =>
                {
                    let index = (slot - super::ATTRIBUTE_BASE) / 4;
                    if loaded != Some(index) {
                        self.emit(Op::AttributeAt(index as u8))?;
                        loaded = Some(index);
                    }
                    Op::Move {
                        dst,
                        src: 8 + (slot % 4) as u8,
                    }
                }
                Expr::Input(_, super::SIZE_INPUT) => Op::SignedPush {
                    dst,
                    word: self
                        .slots
                        .iter()
                        .position(|p| matches!(p, Push::TexelCount | Push::TexelExtent))
                        .ok_or(error(line, "unbound texel size"))? as u8,
                },
                Expr::Input(_, super::INSTANCE_INPUT) => {
                    let word = self
                        .slots
                        .iter()
                        .position(|s| *s == Push::InstanceId)
                        .ok_or(error(line, "unbound GL instance ordinal"))?
                        as u8;
                    if self.shader.fast_opt
                        && self.shader.stage == Stage::Vertex
                        && self.shader.language != Language::Spirv
                    {
                        let avail = free & !(1 << dst);
                        if avail == 0 {
                            return Err(error(line, Self::SCALAR_LIMIT));
                        }
                        let tmp = avail.trailing_zeros() as u8;
                        self.emit(Op::Move { dst: tmp, src: 62 })?;
                        self.emit(Op::Push { dst, word })?;
                        self.emit(Op::Arithmetic {
                            dst,
                            op: Alu::Add(dst, tmp),
                        })?;
                        Op::Arithmetic {
                            dst,
                            op: Alu::IntegerToFloat {
                                src: dst,
                                signed: true,
                            },
                        }
                    } else {
                        Op::SignedPush { dst, word }
                    }
                }
                Expr::Input(_, super::TABLE_INPUT) => {
                    self.table(i, dst, free & !(1 << dst), line)?
                }
                Expr::Input(_, BLOCK_INPUT) => Op::Push {
                    dst,
                    word: self.block_word(i, line)?,
                },
                Expr::Input(_, slot @ DRAW_INPUT..=69) => Op::SignedPush {
                    dst,
                    word: self.draw_slots[usize::from(slot - DRAW_INPUT)]
                        .ok_or(error(line, "unbound vertex draw parameter"))?,
                },
                Expr::Input(_, PRIMITIVE_INPUT) => Op::Push {
                    dst,
                    word: self
                        .primitive_slot
                        .ok_or(error(line, "unbound gl_PrimitiveID"))?,
                },
                Expr::Input(_, slot @ 4..=59) => Op::Push {
                    dst,
                    word: self.uniform_map[usize::from(slot - 4)],
                },
                Expr::Literal(_, bits) => self.literal(dst, bits, line)?,
                Expr::FNma(a, b, c) => Op::NegativeProduct {
                    dst,
                    inputs: [r(a), r(b), r(c)],
                },
                _ => Op::Arithmetic {
                    dst,
                    op: joint::arithmetic(e, r, line)?,
                },
            };
            // Only consume a fresh, local push if this operation accounts
            // for every remaining use. A bound coordinate or saved texture
            // value is never the result of that push.
            if let Some((id, src, word)) = pushed
                && let Op::Arithmetic { op: alu, .. } = op
                && matches!(
                    alu,
                    Alu::FAdd(..) | Alu::FSub(..) | Alu::FMul(..) | Alu::Fma(..)
                )
                && usize::from(self.refs[id]) == e.sources().filter(|&v| v == id).count()
            {
                self.instructions.pop();
                op = Op::ArithmeticPush {
                    dst,
                    op: alu,
                    src,
                    word,
                };
            }
            pushed = match op {
                Op::Push { dst, word } if !bound.is_empty() => Some((i, dst, word)),
                _ => None,
            };
            self.emit(op)?;
            self.assigned[i] = dst;
            for s in e.sources() {
                self.refs[s] -= 1;
                let reg = self.assigned[s];
                if self.refs[s] == 0 && scratch & (1 << reg) != 0 {
                    free |= 1 << reg;
                }
            }
        }
        Ok(())
    }

    fn pack_vector(&mut self, value: Value) -> Result<()> {
        if self.shader.sampler.is_some()
            || !self.shader.discards.is_empty()
            || self.shader.language == Language::Spirv
        {
            return self.pack_separate(value);
        }
        let start = self.instructions.len();
        let words = self.slots.len();
        if self.shader.fast_opt {
            let joint_ok = self.pack_joint(value.clone()).is_ok();
            let joint_len = self.instructions.len() - start;
            if !joint_ok {
                self.instructions.truncate(start);
                self.slots.truncate(words);
                return self.pack_separate(value);
            }
            // For small outputs (e.g. passthrough VS), pack_separate avoids
            // parallel-copy moves by writing directly into r0..3.
            if joint_len <= 16 {
                let joint_ops = self.instructions.split_off(start);
                let joint_slots = self.slots.split_off(words);
                if self.pack_separate(value).is_ok()
                    && self.instructions.len() - start < joint_ops.len()
                {
                    return Ok(());
                }
                self.instructions.truncate(start);
                self.slots.truncate(words);
                self.instructions.extend_from_slice(&joint_ops);
                self.slots.extend_from_slice(&joint_slots);
            }
            return Ok(());
        }
        match self.pack_separate(value.clone()) {
            Err(err) if matches!(err.reason, Self::SCALAR_LIMIT | Self::CLAUSE_LIMIT) => {
                self.instructions.truncate(start);
                self.slots.truncate(words);
                self.pack_joint(value)
            }
            result => result,
        }
    }

    fn pack_separate(&mut self, value: Value) -> Result<()> {
        for i in 0..4 {
            if i < value.len {
                self.scalar(value.idx[i], i as u8)?;
            } else {
                self.emit(Op::Move {
                    dst: i as u8,
                    src: 0,
                })?;
            }
        }
        Ok(())
    }

    fn value_inputs(&self, value: Value) -> u128 {
        let mut live = [false; super::MAX_NODES];
        for &i in &value.idx[..value.len] {
            live[i] = true;
        }
        dependencies(self.shader, &mut live)
    }

    fn fragment_value(&mut self, value: Value) -> Result<()> {
        // Each BLEND may overwrite every low general-purpose register.
        // Reload only the interpolants and texel needed by this export.
        let inputs = self.value_inputs(value.clone());
        let direct = self.shader.sampler.is_some()
            && value.idx[..4]
                .iter()
                .enumerate()
                .all(|(i, &node)| match self.shader.nodes[node] {
                    Expr::Input(crate::Type::F32, lane) => lane == i as u16,
                    Expr::IntegerToFloat { input, signed } => {
                        self.shader.nodes[input] == Expr::Input(crate::Type::U32, i as u16)
                            && self.shader.buffer_sampler
                                == Some(if signed {
                                    super::TexelClass::Sint
                                } else {
                                    super::TexelClass::Uint
                                })
                    }
                    _ => false,
                });
        self.fragment_inputs(inputs, direct)?;
        if direct {
            Ok(())
        } else {
            self.pack_vector(value)
        }
    }

    fn texel_count(&self) -> Result<u8> {
        self.slots
            .iter()
            .position(|p| *p == Push::TexelCount)
            .map(|i| i as u8)
            .ok_or(error(1, "unbound texel count"))
    }
    fn fragment_inputs(&mut self, inputs: u128, direct: bool) -> Result<()> {
        if (inputs >> POINT_INPUT) & 3 != 0 {
            if (inputs >> COLOR_INPUT) & 15 != 0 {
                return Err(error(
                    1,
                    "point coordinate conflicts with secondary interpolant",
                ));
            }
            self.emit(Op::PointCoord)?;
            for i in 0..2 {
                self.emit(Op::Move {
                    dst: 12 + i,
                    src: 8 + i,
                })?;
            }
        }
        if (inputs >> COLOR_INPUT) & 15 != 0 {
            self.emit(
                if self
                    .shader
                    .color_varying
                    .is_some_and(|d| d.interpolation == Interpolation::Flat)
                {
                    Op::InterpolateFlat(1)
                } else {
                    Op::InterpolateClip(1)
                },
            )?;
            for i in 0..4 {
                self.emit(Op::Move {
                    dst: 12 + i,
                    src: 8 + i,
                })?;
            }
        }
        if inputs & 15 != 0
            && let Some(fetch) = self.shader.fetch
        {
            let index = match fetch {
                super::Fetch::Flat => self.flat_index()?,
                super::Fetch::Literal(bits) => self.literal(8, bits, 1)?,
                super::Fetch::Block(id) => Op::Push {
                    dst: 8,
                    word: self.block_word(id, 1)?,
                },
            };
            self.emit(index)?;
            let limit = self.texel_count()?;
            self.emit(Op::TexelIndex(limit))?;
            self.emit(Op::TexelAddress)?;
            self.emit(Op::TexelLoad)?;
            for lane in 0..4 {
                self.emit(Op::TexelMask { lane, limit })?;
            }
            // Direct integer exports end in a cast of the same lane.
            // Otherwise retain raw texel bits until the corresponding SSA cast.
            for lane in 0..4 {
                if inputs & (1 << lane) == 0 {
                    continue;
                }
                if !direct {
                    self.emit(Op::Move {
                        dst: 8 + lane,
                        src: lane,
                    })?;
                } else if let Some(kind @ (super::TexelClass::Sint | super::TexelClass::Uint)) =
                    self.shader.buffer_sampler
                {
                    self.emit(Op::Arithmetic {
                        dst: lane,
                        op: Alu::IntegerToFloat {
                            src: lane,
                            signed: kind == super::TexelClass::Sint,
                        },
                    })?;
                }
            }
        } else if inputs & 15 != 0 {
            self.emit(if self.shader.sample_point {
                Op::PointCoord
            } else if self
                .shader
                .input
                .is_some_and(|d| d.interpolation == Interpolation::Flat)
            {
                Op::InterpolateFlat(0)
            } else {
                Op::Interpolate
            })?;
            if self.shader.sampler.is_some() {
                self.emit(Op::Sample2D)?;
                if !direct {
                    // Move the returned texel out of the BLEND staging registers.
                    for i in 0..4 {
                        self.emit(Op::Move { dst: 8 + i, src: i })?;
                    }
                }
            }
        }
        Ok(())
    }

    // TEX and BLEND share r0..3. Overwrite a component only if it is
    // consumed in that very lane, with the original operand order.
    fn direct_tint(&mut self, colors: Slots) -> Result<bool> {
        if self.shader.staged_tint
            || !self.shader.discards.is_empty()
            || self.shader.sampler.is_none()
            || self.shader.buffer_sampler.is_some()
            || self.shader.language == Language::Spirv
            || colors.secondary.is_some()
            || colors.mask() != 1
        {
            return Ok(false);
        }
        let Some(value) =
            colors.primary[0].and_then(|i| self.shader.outputs.entries[i].value.clone())
        else {
            return Ok(false);
        };
        if value.len != 4 {
            return Ok(false);
        }
        let nodes = &self.shader.nodes;
        let can_var_tex = self.shader.fast_opt
            && !self.shader.sample_point
            && self.shader.color_varying.is_none()
            && self.shader.alpha_test.is_none()
            && self.instructions.is_empty()
            && !self
                .shader
                .input
                .is_some_and(|d| d.interpolation == Interpolation::Flat);
        let use_fp16 = !self.shader.disable_fp16_blend;
        if can_var_tex
            && (0..4).all(|i| nodes[value.idx[i]] == Expr::Input(crate::Type::F32, i as u16))
        {
            self.preload_override = Some(g31_bifrost::raster::FragmentConfig::var_tex(
                0, 0, use_fp16, true, false,
            ));
            if use_fp16 {
                self.fp16_blend = true;
                self.emit(Op::AlphaTestF16 { src: 1, hi: true })?;
                self.emit(Op::BlendTargetF16(0))?;
            } else {
                self.emit(Op::AlphaTest)?;
                self.emit(Op::BlendTarget(0))?;
            }
            return Ok(true);
        }
        // Fast hardware VAR_TEX path for alpha-folding RGB tint shaders:
        // `vec4(t.rgb * k_rgb + vec3(t.a * k_a), t.a)` (e.g. fbo_feedback_atlas).
        // Uses 3-FMA native v2f16 swizzles when FP16 blend is enabled, or 4-FMA
        // FP32 VAR_TEX preload when a software blend shader requires FP32 ABI.
        if can_var_tex
            && self.shader.frag_depth.is_none()
            && nodes[value.idx[3]] == Expr::Input(crate::Type::F32, 3)
        {
            let uniform_word = |expr_idx: usize| -> Option<u16> {
                let Expr::Input(crate::Type::F32, slot @ 4..=59) = *nodes.get(expr_idx)? else {
                    return None;
                };
                let push_idx = usize::from(self.uniform_map[usize::from(slot - 4)]);
                match self.slots.get(push_idx) {
                    Some(&Push::Uniform(u)) => Some(u),
                    _ => None,
                }
            };
            let match_mul = |expr_idx: usize, lane: u8| -> Option<u16> {
                let Expr::FMul(a, b) = *nodes.get(expr_idx)? else {
                    return None;
                };
                let tex = Expr::Input(crate::Type::F32, u16::from(lane));
                if *nodes.get(a)? == tex {
                    uniform_word(b)
                } else if *nodes.get(b)? == tex {
                    uniform_word(a)
                } else {
                    None
                }
            };
            let match_pair = |a: usize, b: usize, lane: u8| -> Option<u16> {
                let tex = Expr::Input(crate::Type::F32, u16::from(lane));
                if *nodes.get(a)? == tex {
                    uniform_word(b)
                } else if *nodes.get(b)? == tex {
                    uniform_word(a)
                } else {
                    None
                }
            };
            let match_rgb_fold = |expr_idx: usize, lane: u8| -> Option<(u16, u16)> {
                match *nodes.get(expr_idx)? {
                    Expr::FAdd(a, b) => {
                        if let (Some(ks), Some(ka)) = (match_mul(a, lane), match_mul(b, 3)) {
                            Some((ks, ka))
                        } else if let (Some(ka), Some(ks)) = (match_mul(a, 3), match_mul(b, lane)) {
                            Some((ks, ka))
                        } else {
                            None
                        }
                    }
                    Expr::Fma(a, b, c) => {
                        if let (Some(ks), Some(ka)) = (match_pair(a, b, lane), match_mul(c, 3)) {
                            Some((ks, ka))
                        } else if let (Some(ka), Some(ks)) =
                            (match_pair(a, b, 3), match_mul(c, lane))
                        {
                            Some((ks, ka))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            if let (Some((kr, ka0)), Some((kg, ka1)), Some((kb, ka2))) = (
                match_rgb_fold(value.idx[0], 0),
                match_rgb_fold(value.idx[1], 1),
                match_rgb_fold(value.idx[2], 2),
            ) && ka0 == ka1
                && ka1 == ka2
            {
                self.slots.clear();
                if use_fp16 {
                    self.slots.push(Push::UniformF16Pair(kr, kg));
                    self.slots.push(Push::UniformF16ConstHi(kb, 0x3c00));
                    self.slots.push(Push::UniformF16ConstHi(ka0, 0x0000));
                    self.preload_override = Some(g31_bifrost::raster::FragmentConfig::var_tex(
                        0, 0, true, true, false,
                    ));
                    self.fp16_blend = true;
                    // r0 = (t.r, t.g), r1 = (t.b, t.a) from hardware VAR_TEX preload.
                    // 3-FMA native v2f16 swizzle schedule (0 literals, 0 bitwise ops):
                    // r2 = (t.a * ka, 0.0) via FMul.v2f16(r1.h11, u2.h01)
                    self.emit(Op::FMulV2F16PushSwz {
                        dst: 2,
                        src: 1,
                        swz0: 3,
                        word: 2,
                    })?;
                    // r0 = (t.r * kr + t.a * ka, t.g * kg + t.a * ka) via r2.h00
                    self.emit(Op::FmaV2F16Push {
                        dst: 0,
                        src0: 0,
                        word: 0,
                        src2: 2,
                        swz2: 0,
                    })?;
                    // r1 = (t.b * kb + t.a * ka, t.a * 1.0 + 0.0) via r2.h01
                    self.emit(Op::FmaV2F16Push {
                        dst: 1,
                        src0: 1,
                        word: 1,
                        src2: 2,
                        swz2: 2,
                    })?;
                    self.emit(Op::AlphaTestF16 { src: 1, hi: true })?;
                    self.emit(Op::BlendTargetF16(0))?;
                } else {
                    let mut intern = |u: u16| -> u8 {
                        let p = Push::Uniform(u);
                        if let Some(pos) = self.slots.iter().position(|&s| s == p) {
                            pos as u8
                        } else {
                            let pos = self.slots.len() as u8;
                            self.slots.push(p);
                            pos
                        }
                    };
                    let u_ka = intern(ka0);
                    let u_kr = intern(kr);
                    let u_kg = intern(kg);
                    let u_kb = intern(kb);
                    self.preload_override = Some(g31_bifrost::raster::FragmentConfig::var_tex(
                        0, 0, false, true, false,
                    ));
                    // r0..r3 = (t.r, t.g, t.b, t.a) from hardware FP32 VAR_TEX preload.
                    self.emit(Op::Push { dst: 5, word: u_ka })?;
                    self.emit(Op::Arithmetic {
                        dst: 4,
                        op: Alu::FMul(3, 5),
                    })?;
                    for (dst, word) in [(0, u_kr), (1, u_kg), (2, u_kb)] {
                        self.emit(Op::Push { dst: 5, word })?;
                        self.emit(Op::Arithmetic {
                            dst,
                            op: Alu::Fma(dst, 5, 4),
                        })?;
                    }
                    self.emit(Op::AlphaTest)?;
                    self.emit(Op::BlendTarget(0))?;
                }
                return Ok(true);
            }
        }
        // Fast dual hardware preload (`VAR_TEX` FP16 -> r0:r1, `LD_VAR(1)` FP16 -> r4:r5)
        // + `FMUL.v2f16` for vertex-tinted sprites/glows/text:
        // `texel * fragColor` and `texel * colDiffuse * fragColor` (e.g. raylib default FS).
        if self.shader.fast_opt
            && !self.shader.disable_fp16_blend
            && !self.shader.sample_point
            && self.shader.alpha_test.is_none()
            && self.shader.frag_depth.is_none()
            && self.instructions.is_empty()
            && !self
                .shader
                .input
                .is_some_and(|d| d.interpolation == Interpolation::Flat)
            && let Some(cv) = self.shader.color_varying
            && cv.interpolation != Interpolation::Flat
            && cv.width == 4
        {
            let uniform_word = |expr_idx: usize| -> Option<u16> {
                let Expr::Input(crate::Type::F32, slot @ 4..=59) = *nodes.get(expr_idx)? else {
                    return None;
                };
                let push_idx = usize::from(self.uniform_map[usize::from(slot - 4)]);
                match self.slots.get(push_idx) {
                    Some(&Push::Uniform(u)) => Some(u),
                    _ => None,
                }
            };
            // Collect multiplicative leaves (up to 3) of `value.idx[lane]`.
            let match_lane = |root: usize, lane: u8| -> Option<Option<u16>> {
                let tex = Expr::Input(crate::Type::F32, u16::from(lane));
                let col = Expr::Input(crate::Type::F32, COLOR_INPUT + u16::from(lane));
                let mut leaves = [0usize; 3];
                let mut nleaves = 0usize;
                let mut stack = [root, 0, 0];
                let mut sp = 1usize;
                while sp > 0 {
                    sp -= 1;
                    let id = stack[sp];
                    if let Expr::FMul(a, b) = *nodes.get(id)? {
                        if sp + 2 > 3 || nleaves + sp + 2 > 3 {
                            return None;
                        }
                        stack[sp] = a;
                        stack[sp + 1] = b;
                        sp += 2;
                    } else {
                        if nleaves >= 3 {
                            return None;
                        }
                        leaves[nleaves] = id;
                        nleaves += 1;
                    }
                }
                let mut has_tex = false;
                let mut has_col = false;
                let mut uword = None;
                for &id in &leaves[..nleaves] {
                    let e = *nodes.get(id)?;
                    if e == tex && !has_tex {
                        has_tex = true;
                    } else if e == col && !has_col {
                        has_col = true;
                    } else if uword.is_none()
                        && let Some(uw) = uniform_word(id)
                    {
                        uword = Some(uw);
                    } else {
                        return None;
                    }
                }
                (has_tex && has_col).then_some(uword)
            };
            let mut uwords = [None::<u16>; 4];
            let mut matched = true;
            for (i, dst) in uwords.iter_mut().enumerate() {
                if let Some(uw) = match_lane(value.idx[i], i as u8) {
                    *dst = uw;
                } else {
                    matched = false;
                    break;
                }
            }
            if matched {
                let all_none = uwords.iter().all(Option::is_none);
                let all_some = uwords.iter().all(Option::is_some);
                if all_none || all_some {
                    let push_base = if all_some {
                        let [Some(u0), Some(u1), Some(u2), Some(u3)] = uwords else {
                            unreachable!()
                        };
                        self.slots.clear();
                        self.slots.push(Push::UniformF16Pair(u0, u1));
                        self.slots.push(Push::UniformF16Pair(u2, u3));
                        Some(0u8)
                    } else {
                        self.slots.clear();
                        None
                    };
                    self.preload_override = Some(g31_bifrost::raster::FragmentConfig::var_tex(
                        0, 0, true, true, false,
                    ));
                    self.preload_override_2 =
                        Some(g31_bifrost::raster::FragmentConfig::ld_var(1, true, 4));
                    self.fp16_blend = true;
                    if let Some(base) = push_base {
                        self.emit(Op::FMulV2F16Push {
                            dst: 0,
                            src: 0,
                            word: base,
                        })?;
                        self.emit(Op::FMulV2F16Push {
                            dst: 1,
                            src: 1,
                            word: base + 1,
                        })?;
                    }
                    self.emit(Op::FMulV2F16 { dst: 0, a: 0, b: 4 })?;
                    self.emit(Op::FMulV2F16 { dst: 1, a: 1, b: 5 })?;
                    self.emit(Op::AlphaTestF16 { src: 1, hi: true })?;
                    self.emit(Op::BlendTargetF16(0))?;
                    return Ok(true);
                }
            }
        }
        let mut words = [0; 4];
        for (i, word) in words.iter_mut().enumerate() {
            let Expr::FMul(left, right) = nodes[value.idx[i]] else {
                return Ok(false);
            };
            let texel = Expr::Input(crate::Type::F32, i as u16);
            let uniform = if nodes[left] == texel {
                nodes[right]
            } else if self.shader.fast_opt && nodes[right] == texel {
                nodes[left]
            } else {
                return Ok(false);
            };
            let Expr::Input(crate::Type::F32, slot @ 4..=59) = uniform else {
                return Ok(false);
            };
            *word = self.uniform_map[usize::from(slot - 4)];
        }
        if self.shader.fast_opt
            && !self.shader.disable_fp16_blend
            && !self.shader.sample_point
            && self.shader.color_varying.is_none()
            && self.shader.alpha_test.is_none()
            && !self
                .shader
                .input
                .is_some_and(|d| d.interpolation == Interpolation::Flat)
        {
            let mut uwords = [0u16; 4];
            let mut all_uniform = true;
            for (dst, &slot) in uwords.iter_mut().zip(&words) {
                match self.slots.get(usize::from(slot)) {
                    Some(&Push::Uniform(u)) => *dst = u,
                    _ => {
                        all_uniform = false;
                        break;
                    }
                }
            }
            if all_uniform {
                let base = if self.slots.len() == 4 && words == [0, 1, 2, 3] {
                    self.slots.clear();
                    self.slots.push(Push::UniformF16Pair(uwords[0], uwords[1]));
                    self.slots.push(Push::UniformF16Pair(uwords[2], uwords[3]));
                    0u8
                } else if self.slots.len() + (self.slots.len() % 2) + 2 <= 64 {
                    if !self.slots.len().is_multiple_of(2) {
                        self.slots.push(Push::Literal(0));
                    }
                    let b = self.slots.len() as u8;
                    self.slots.push(Push::UniformF16Pair(uwords[0], uwords[1]));
                    self.slots.push(Push::UniformF16Pair(uwords[2], uwords[3]));
                    b
                } else {
                    all_uniform = false;
                    0
                };
                if all_uniform {
                    self.preload_override = Some(g31_bifrost::raster::FragmentConfig::var_tex(
                        0, 0, true, true, false,
                    ));
                    self.fp16_blend = true;
                    self.emit(Op::FMulV2F16Push {
                        dst: 0,
                        src: 0,
                        word: base,
                    })?;
                    self.emit(Op::FMulV2F16Push {
                        dst: 1,
                        src: 1,
                        word: base + 1,
                    })?;
                    self.emit(Op::AlphaTestF16 { src: 1, hi: true })?;
                    self.emit(Op::BlendTargetF16(0))?;
                    return Ok(true);
                }
            }
        }
        self.fragment_inputs(15, true)?;
        for (i, word) in words.into_iter().enumerate() {
            self.emit(Op::Tint {
                lane: i as u8,
                word,
            })?;
        }
        self.emit(Op::AlphaTest)?;
        self.emit(Op::BlendTarget(0))?;
        Ok(true)
    }

    // A single unmodified texture result already occupies r0..3, the
    // BLEND input. Keep it there for leaf comparisons, leaving r3 live
    // for ATEST. Computed operands use the general staging path.
    fn direct_discard(&mut self, colors: Slots) -> Result<bool> {
        let &[super::Predicate { cmp, left, right }] = self.shader.discards.as_slice() else {
            return Ok(false);
        };
        if self.shader.staged_discard
            || self.shader.sampler.is_none()
            || self.shader.buffer_sampler.is_some()
            || colors.mask() != 1
            || colors.secondary.is_some()
        {
            return Ok(false);
        }
        let Some(value) =
            colors.primary[0].and_then(|i| self.shader.outputs.entries[i].value.clone())
        else {
            return Ok(false);
        };
        use crate::Type::F32;
        let nodes = &self.shader.nodes;
        if value.len != 4
            || value.idx[..4]
                .iter()
                .enumerate()
                .any(|(lane, &id)| nodes[id] != Expr::Input(F32, lane as u16))
            || [left, right].iter().any(|&id| {
                !matches!(
                    nodes[id],
                    Expr::Input(F32, 0..=65 | BLOCK_INPUT) | Expr::Literal(F32, _)
                )
            })
        {
            return Ok(false);
        }
        let mut live = [false; super::MAX_NODES];
        live[left] = true;
        live[right] = true;
        self.fragment_inputs(15 | dependencies(self.shader, &mut live), true)?;
        let mut registers = [4, 5];
        for (reg, root) in registers.iter_mut().zip([left, right]) {
            if let Expr::Input(F32, lane @ 0..4) = nodes[root] {
                *reg = lane as u8;
            } else {
                self.scalar_with(root, *reg, 0)?;
            }
        }
        self.emit(Op::Discard(cmp, registers[0], registers[1]))?;
        self.emit(Op::AlphaTest)?;
        self.emit(Op::BlendTarget(0))?;
        Ok(true)
    }

    fn before_export(&mut self, inputs: u128) -> Result<()> {
        if self.shader.discards.is_empty() {
            return self.fragment_inputs(inputs, false);
        }
        // Preserve the first export and all comparisons when TEX overwrites r0..3.
        let mut live = [false; super::MAX_NODES];
        for p in &self.shader.discards {
            live[p.left] = true;
            live[p.right] = true;
        }
        self.fragment_inputs(inputs | dependencies(self.shader, &mut live), false)?;
        for p in &self.shader.discards {
            self.scalar(p.left, 0)?;
            self.scalar(p.right, 1)?;
            self.emit(Op::Discard(p.cmp, 0, 1))?;
        }
        Ok(())
    }

    fn dual(&mut self, primary: Option<Value>, secondary: Value) -> Result<()> {
        // BI_OPCODE_BLEND's second input is implicit. The v7 blend shader
        // ABI reads src0 at r0..3, src1 at r4..7 and coverage at r60.
        // Load shared inputs once; TEX writes r0..3 and may not be issued
        // after any of the eight exported lanes have been staged.
        let mut nodes = [None; 8];
        for (i, value) in [primary, Some(secondary)].into_iter().enumerate() {
            if let Some(v) = value {
                for lane in 0..4 {
                    nodes[i * 4 + lane] = Some(v.idx[lane]);
                }
            }
        }
        let mut inputs = 0;
        let mut preserve = [0u16; 8];
        // Materialize lanes in ABI order, reclaiming consumed interpolant
        // registers. Protect every completed lane from later temporaries.
        for i in (0..8).rev() {
            if let Some(root) = nodes[i] {
                let mut live = [false; super::MAX_NODES];
                live[root] = true;
                inputs |= dependencies(self.shader, &mut live);
            }
            let secondary = ((inputs >> COLOR_INPUT) & 15) | ((inputs >> POINT_INPUT) & 3);
            preserve[i] = ((inputs & 15) as u16) << 8 | (secondary as u16) << 12;
        }
        self.before_export(inputs)?;
        for (i, node) in nodes.into_iter().enumerate() {
            let staged = (1u16 << i) - 1;
            if let Some(root) = node {
                self.scalar_with(root, i as u8, !(staged | preserve[i]))?;
            } else {
                // A missing primary has undefined color. Give ATEST an
                // opaque alpha instead of transmitting stale registers.
                let op = self.literal(i as u8, if i == 3 { 1f32.to_bits() } else { 0 }, 1)?;
                self.emit(op)?;
            }
        }
        self.emit(Op::AlphaTest)?;
        self.emit(Op::BlendTarget(0))
    }

    fn stage(&mut self, varying: Interpolant, clip: u8, colors: Slots) -> Result<()> {
        let write_varying = varying.active;
        match self.shader.stage {
            Stage::Vertex => {
                let reads_position = live_inputs(self.shader, varying.value.as_ref()) & 15 != 0;
                if self.shader.color.is_some() {
                    // The three attributes use distinct XYZ1, UV01 and
                    // RGBA descriptors. Preserve both varying exports
                    // before reusing the input lanes for position math.
                    for index in [1, 2] {
                        self.emit(Op::AttributeAt(index))?;
                        for i in 0..4 {
                            self.emit(Op::Move { dst: i, src: 8 + i })?;
                        }
                        self.emit(Op::VaryingAddress(index))?;
                        self.emit(Op::StoreVarying)?;
                    }
                    if reads_position {
                        self.emit(Op::AttributeAt(0))?;
                    }
                } else if reads_position {
                    self.emit(Op::Attribute)?;
                }
                if write_varying && self.shader.color.is_none() {
                    self.pack_vector(varying.value.ok_or(error(1, "missing vertex varying"))?)?;
                    self.emit(Op::VaryingAddress(1))?;
                    self.emit(Op::StoreVarying)?;
                }
                self.cuts.clip_start = self.instructions.len();
                // Densely pack only enabled distances. A full precision
                // varying stores four distances in ascending plane order.
                let mut slot = 1 + u8::from(write_varying) + u8::from(self.shader.color.is_some());
                let mut group = Value::floats(0, 1);
                for plane in 0..8 {
                    if clip & (1 << plane) == 0 {
                        continue;
                    }
                    group.idx[group.len] =
                        self.shader.clip[plane].ok_or(error(1, "missing clip output"))?;
                    group.len += 1;
                    if group.len == 4 || plane == 7 - clip.leading_zeros() as usize {
                        self.pack_vector(group.clone())?;
                        self.emit(Op::VaryingAddress(slot))?;
                        self.emit(Op::StoreVarying)?;
                        group.len = 0;
                        slot += 1;
                    }
                }
                self.cuts.clip_end = self.instructions.len();
                if let Some(id) = self.shader.point_size {
                    self.scalar(id, 0)?;
                    self.cuts.point_raw = self.instructions.len();
                    // Tiler widths use a separate R16F array. Clamp the
                    // raster export only, leaving raw SSA intact for XFB.
                    clamp_point(&mut self.instructions, &mut self.slots)?;
                    self.emit(Op::VaryingAddress(slot))?;
                    self.emit(Op::StoreVaryingN(1))?;
                }
                self.cuts.point_end = self.instructions.len();
                self.pack_vector(self.shader.main.clone())?;
                self.cuts.position_raw = self.instructions.len();
                let perspective = self.shader.nodes[self.shader.main.idx[3]]
                    != Expr::Literal(crate::Type::F32, 1f32.to_bits());
                project(&mut self.instructions, &mut self.slots, perspective)?;
            }
            Stage::Compute => return Err(error(1, "a compute shader is not for draws")),
            Stage::Fragment => {
                let mut count = clip.count_ones() as u8;
                let mut slot = u8::from(write_varying);
                while count > 0 {
                    self.emit(Op::InterpolateClip(slot))?;
                    for lane in 0..count.min(4) {
                        self.emit(Op::DiscardNegative(lane))?;
                    }
                    count = count.saturating_sub(4);
                    slot += 1;
                }
                self.cuts.fragment_body = self.instructions.len();
                if !self.shader.lookups.is_empty() {
                    return self.sample_sequence(colors);
                }
                if self.direct_discard(colors)? || self.direct_tint(colors)? {
                    return Ok(());
                }
                if let Some(i) = colors.secondary {
                    let secondary = self.shader.outputs.entries[i]
                        .value
                        .clone()
                        .ok_or(error(1, "missing secondary color"))?;
                    let primary = colors.primary[0]
                        .and_then(|i| self.shader.outputs.entries[i].value.clone());
                    return self.dual(primary, secondary);
                }
                if !self.shader.discards.is_empty() {
                    // Even a nonzero-only output emits an opaque ATEST.
                    // Kill coverage once, before this or any BLEND message.
                    let first = colors
                        .iter()
                        .next()
                        .and_then(|(_, i)| self.shader.outputs.entries[i].value.clone())
                        .map_or(0, |v| self.value_inputs(v));
                    self.before_export(first)?;
                }
                // A broadcast gl_FragColor still supplies alpha even when
                // the draw-buffer routing disables the RT0 write.
                let exported_alpha = colors.primary[0].is_some()
                    || self.shader.outputs.builtin == Some(Builtin::Color);
                if !exported_alpha {
                    // Without color zero ATEST uses opaque alpha. A
                    // coverage-only shader terminates here with no BLEND.
                    let alpha = self.literal(3, 1f32.to_bits(), 1)?;
                    self.emit(alpha)?;
                    self.emit(Op::AlphaTest)?;
                }
                for (index, (location, i)) in colors.iter().enumerate() {
                    let value = self.shader.outputs.entries[i]
                        .value
                        .clone()
                        .ok_or(error(1, "missing fragment output"))?;
                    if index == 0 && !self.shader.discards.is_empty() {
                        self.pack_vector(value)?;
                    } else {
                        self.fragment_value(value)?;
                    }
                    if index == 0 && exported_alpha {
                        self.emit(Op::AlphaTest)?;
                    }
                    self.emit(Op::BlendTarget(location))?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Interpolant {
    active: bool,
    flat_integer: Option<super::integer::Expression>,
    // A vertex expression is present only when generated from the scalar
    // graph. The separate attribute path forwards the two inputs directly.
    value: Option<Value>,
}
pub(super) fn live_inputs(shader: &Shader<'_>, varying: Option<&Value>) -> u128 {
    mark_inputs(shader, varying, &mut [false; super::MAX_NODES])
}

fn mark_inputs(shader: &Shader<'_>, varying: Option<&Value>, live: &mut [bool]) -> u128 {
    for &super::Predicate { left, right, .. } in &shader.discards {
        live[left] = true;
        live[right] = true;
    }
    // Plane enables may change between draws. Keep one uniform layout
    // across enabled masks even when a uniform is used by clips only.
    for &root in shader.clip.iter().flatten().chain(shader.point_size.iter()) {
        live[root] = true;
    }
    for root in [Some(&shader.main), varying]
        .into_iter()
        .flatten()
        .chain(shader.outputs.values())
    {
        for &id in &root.idx[..root.len] {
            live[id] = true;
        }
    }
    dependencies(shader, live)
}

fn dependencies(shader: &Shader<'_>, live: &mut [bool]) -> u128 {
    let mut mask = 0u128;
    for (i, &node) in shader.nodes.iter().enumerate().rev() {
        if !live[i] {
            continue;
        }
        if let Expr::Input(_, index) = node {
            mask |= 1 << index;
            if let Some(access) = shader.lookups.iter().find(|t| t.result(i).is_some()) {
                for id in access.uv {
                    live[id] = true;
                }
            }
            if index < 4
                && let Some(super::Fetch::Block(id)) = shader.fetch
            {
                live[id] = true;
            }
            if index == super::TABLE_INPUT
                && let Ok(n) = shader.tables.binary_search_by_key(&i, |t| t.output)
            {
                let table = &shader.tables[n];
                live[table.index] = true;
                for &id in &table.candidates {
                    live[id] = true;
                }
            }
        }
        for dep in node.sources() {
            live[dep] = true;
        }
    }
    mask
}

fn prepare<'a>(
    shader: &'a Shader<'a>,
    uniforms: &mut Vec<Uniform>,
    words: &mut usize,
    live: u128,
    nodes: &[bool],
) -> Result<Emitter<'a>> {
    let oom = |_| error(1, "out of memory");
    let mut slots = reserve(64).map_err(oom)?;
    if shader.stage == Stage::Vertex {
        for axis in 0..2 {
            slots.extend([Push::Viewport(axis); 2]);
        }
        // The depth range can be changed at draw time. Never intern
        // shader literals into these two mutable viewport words.
        slots.extend([Push::Depth; 2]);
    }
    let mut draw_slots = [None; 3];
    if live & (1u128 << super::INSTANCE_INPUT) != 0 {
        if shader.stage != Stage::Vertex || shader.language == Language::Spirv {
            return Err(error(1, "invalid GL instance stage"));
        }
        slots.push(Push::InstanceId);
    }
    for (i, slot) in draw_slots.iter_mut().enumerate() {
        if live & (1u128 << (usize::from(DRAW_INPUT) + i)) != 0 {
            if shader.stage != Stage::Vertex || shader.language != Language::Spirv {
                return Err(error(1, "vertex draw parameters require SPIR-V"));
            }
            *slot = Some(slots.len() as u8);
            slots.push(Push::Draw(i as u8));
        }
    }
    let point_coord = (live >> POINT_INPUT) & 3 != 0;
    let primitive = live & (1 << PRIMITIVE_INPUT) != 0;
    let size = live & (1u128 << super::SIZE_INPUT) != 0;
    // A statically parsed but unreachable fetch does not emit a load.
    // Match the sampled-texel lane mask used by fragment_inputs.
    let fetch = shader.fetch.is_some() && live & 15 != 0;
    let live = live >> 4;
    let mut cursor = 0;
    let mut uniform_map = [0; 56];
    for u in &shader.uniforms {
        let input = cursor;
        cursor += u.width;
        if (live >> input) & ((1 << u.width) - 1) == 0 {
            continue;
        }
        for i in 0..u.width {
            uniform_map[input + i] = (slots.len() + i) as u8;
        }
        let start = if let Some(old) = uniforms.iter().find(|old| old.name == u.name) {
            if usize::from(old.components) != u.width {
                return Err(error(u.line, "uniform type differs between stages"));
            }
            old.word
        } else {
            if *words + u.width > 112 {
                return Err(error(u.line, "linked uniform limit"));
            }
            let word = *words as u16;
            uniforms.push(Uniform {
                name: owned(u.name)?,
                components: u.width as u8,
                columns: if u.width == 16 { 4 } else { 1 },
                array_len: 1,
                array: false,
                around: super::general::Lengths::NONE,
                word,
                scalar: super::blocks::Scalar::Float,
                initial: Vec::new(),
                location: None,
            });
            *words += u.width;
            word
        };
        slots.extend((0..u.width as u16).map(|i| Push::Uniform(start + i)));
    }
    for (slot, &id) in shader.block_nodes.iter().enumerate() {
        if nodes[id] {
            if slots.len() >= 64 {
                return Err(error(shader.lines[id], "uniform block push limit"));
            }
            slots.push(Push::Block(slot));
        }
    }
    if fetch || size {
        if slots.len() >= 64 {
            return Err(error(1, "no texel count push word"));
        }
        slots.push(if fetch {
            Push::TexelCount
        } else {
            Push::TexelExtent
        });
    }
    let primitive_slot = if primitive {
        if shader.stage != Stage::Fragment || slots.len() >= 64 {
            return Err(error(1, "invalid gl_PrimitiveID push location"));
        }
        slots.push(Push::PrimitiveId);
        Some((slots.len() - 1) as u8)
    } else {
        None
    };
    let mut emitter = Emitter {
        shader,
        primitive_slot,
        draw_slots,
        cuts: Default::default(),
        point_coord,
        preload_override: None,
        preload_override_2: None,
        fp16_blend: false,
        slots,
        uniform_map,
        instructions: reserve(4096).map_err(oom)?,
        assigned: reserve(shader.nodes.len()).map_err(oom)?,
        refs: reserve(shader.nodes.len()).map_err(oom)?,
    };
    emitter.assigned.resize(shader.nodes.len(), 0);
    emitter.refs.resize(shader.nodes.len(), 0);

    Ok(emitter)
}

fn clamp_point(ops: &mut Vec<Op>, slots: &mut Vec<Push>) -> Result<()> {
    if ops.len() > 4096 - 4 {
        return Err(error(1, "shader clause limit"));
    }
    for (bound, op) in [
        (1f32, Alu::FMax(0, 4)),
        (g31_bifrost::raster::MAX_POINT_SIZE, Alu::FMin(0, 4)),
    ] {
        let value = Push::Literal(bound.to_bits());
        let word = if let Some(i) = slots.iter().position(|&v| v == value) {
            i
        } else {
            if slots.len() >= 64 {
                return Err(error(1, "point size constants exceed push limit"));
            }
            slots.push(value);
            slots.len() - 1
        };
        ops.extend([
            Op::Push {
                dst: 4,
                word: word as u8,
            },
            Op::Arithmetic { dst: 0, op },
        ]);
    }
    Ok(())
}

/// Mali position records contain (window.xyz, 1/W). Both the direct
/// vertex path and the expanded stream apply the same bounded reciprocal.
fn project(ops: &mut Vec<Op>, slots: &mut Vec<Push>, perspective: bool) -> Result<()> {
    if ops.len() > 4096 - (if perspective { 13 } else { 5 }) {
        return Err(error(1, "shader clause limit"));
    }
    if perspective {
        ops.push(Op::Arithmetic {
            dst: 3,
            op: Alu::Reciprocal(3),
        });
        for (bound, op) in [(-32768f32, Alu::FMax(3, 4)), (32768f32, Alu::FMin(3, 4))] {
            if slots.len() >= 64 {
                return Err(error(1, "perspective constants exceed push limit"));
            }
            let word = slots.len() as u8;
            slots.push(Push::Literal(bound.to_bits()));
            ops.extend([Op::Push { dst: 4, word }, Op::Arithmetic { dst: 3, op }]);
        }
        for axis in 0..3 {
            ops.push(Op::Arithmetic {
                dst: axis,
                op: Alu::FMul(axis, 3),
            });
        }
    }
    for axis in 0..3 {
        ops.push(Op::Viewport(axis));
    }
    ops.extend([Op::VaryingAddress(0), Op::StoreVarying]);
    Ok(())
}

fn encode(emitter: Emitter<'_>, code: &mut Vec<u8>) -> Result<(Vec<Push>, [usize; 8])> {
    Ok((emitter.slots, encode_ops(&emitter.instructions, code)?))
}
fn encode_ops(ops: &[Op], code: &mut Vec<u8>) -> Result<[usize; 8]> {
    let constants = ops.iter().filter(|op| op.is_extended()).count();
    let quads = ops.len() + constants;
    if constants != 0 && quads > 4096 {
        return Err(error(1, "shader clause limit"));
    }
    code.try_reserve_exact(16 * quads + PREFETCH_PADDING)
        .map_err(|_| error(1, "code allocation failed"))?;
    let mut returns = [0; 8];
    for (i, op) in ops.iter().enumerate() {
        let next = ops.get(i + 1).copied();
        if op.is_extended() {
            let bytes = op
                .encode_extended(next)
                .map_err(|_| error(1, "literal encoding failed"))?;
            code.extend_from_slice(&bytes);
        } else {
            let bytes = op
                .encode(next)
                .map_err(|_| error(1, "graphics encoding failed"))?;
            code.extend_from_slice(&bytes);
        }
        if let Op::BlendTarget(slot) = *op
            && i + 1 < ops.len()
        {
            // Return PCs count physical bytes, including constant data.
            returns[usize::from(slot)] = code.len();
        }
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    Ok(returns)
}

struct StageCode {
    ops: Vec<Op>,
    reused_literals: usize,
    saved_sample_words: usize,
    cuts: polygon::Cuts,
    push: Vec<Push>,
    returns: [usize; 8],
    scheduled_tuples: Option<usize>,
    fragment_config: g31_bifrost::raster::FragmentConfig,
    idvs: Option<(Vec<u8>, usize)>,
}

fn build(
    shader: &Shader<'_>,
    uniforms: &mut Vec<Uniform>,
    words: &mut usize,
    varying: Interpolant,
    clip: u8,
    colors: Slots,
    code: &mut Vec<u8>,
) -> Result<StageCode> {
    let mut nodes = [false; super::MAX_NODES];
    let live = mark_inputs(shader, varying.value.as_ref(), &mut nodes);
    let mut emitter = prepare(shader, uniforms, words, live, &nodes)?;
    if shader.stage == Stage::Fragment
        && let Some(op) = varying.flat_integer
    {
        emitter.slots.push(Push::FlatInteger);
        if let super::integer::Expression::PlusInstance(stride) = op {
            emitter.slots.push(Push::FlatInstance(stride));
        }
        if emitter.slots.len() > 64 {
            return Err(error(1, "flat integer push limit"));
        }
    }
    let mesh = varying.value.clone();
    emitter.stage(varying, clip, colors)?;
    if let Some(test) = shader.alpha_test {
        emitter.alpha_test(test, colors)?;
    }
    let mut idvs = None;
    if (shader.mesh_alu || (shader.fast_opt && shader.stage == Stage::Vertex))
        && clip == 0
        && let Some(value) = mesh
    {
        emitter.compact_mesh(value.clone());
        if let Some((pos_ops, var_ops)) = emitter.idvs_split(value) {
            let mut idvs_code = Vec::new();
            let pos_ok =
                g31_bifrost::isa::schedule::general::encode(&pos_ops, false, &mut idvs_code)
                    .ok()
                    .flatten()
                    .is_some();
            let var_rel = idvs_code.len();
            let var_ok = pos_ok
                && g31_bifrost::isa::schedule::general::encode(&var_ops, false, &mut idvs_code)
                    .ok()
                    .flatten()
                    .is_some();
            if var_ok {
                idvs = Some((idvs_code, var_rel));
            }
        }
    }
    if shader.stage == Stage::Vertex
        && !shader.fast_opt
        && emitter.instructions.iter().any(|op| op.is_extended())
    {
        return Err(error(1, "embedded literals require a fragment stage"));
    }
    let reused_literals = if shader.stage == Stage::Fragment
        && !shader.fast_opt
        && shader.fragment_alu.reuse_literals
        && shader.language != Language::Spirv
        && shader.outputs.entries.len() == 1
        && shader.outputs.builtin.is_none()
        && shader.sampler.is_none()
        && clip == 0
        && emitter.cuts.fragment_body == 0
    {
        literals::reuse(&mut emitter.instructions, &mut emitter.slots)
    } else {
        0
    };
    let saved_sample_words = if shader.stage == Stage::Fragment
        && shader.sample_alu != Default::default()
        && shader.lookups.len() > 1
        && shader.language != Language::Spirv
        && shader.alpha_test.is_none()
        && shader.discards.is_empty()
        && clip == 0
    {
        samples::compact(
            &mut emitter.instructions,
            shader.sample_alu,
            emitter.slots.len(),
        )
    } else {
        0
    };
    let mut scheduled_tuples = None;
    let mut fragment_config = g31_bifrost::raster::FragmentConfig {
        message_preload: emitter.preload_override.unwrap_or(0),
        message_preload_2: emitter.preload_override_2.unwrap_or(0),
        wait_6: false,
        wait_7: false,
        fp16_blend: emitter.fp16_blend,
        ..Default::default()
    };
    let returns = if shader.fast_opt
        && shader.language != Language::Spirv
        && let Ok(Some(enc)) = g31_bifrost::isa::schedule::general::encode(
            &emitter.instructions,
            shader.stage == Stage::Fragment,
            code,
        ) {
        scheduled_tuples = Some(enc.tuples);
        if shader.stage == Stage::Fragment {
            fragment_config.wait_6 = enc.wait_6;
            fragment_config.wait_7 = enc.wait_7;
            if fragment_config.message_preload == 0
                && let Some(comps) = enc.ld_var_preload
            {
                fragment_config.message_preload =
                    g31_bifrost::raster::FragmentConfig::ld_var(0, false, comps);
            }
        }
        enc.returns
    } else {
        if shader.stage == Stage::Vertex && emitter.instructions.iter().any(|op| op.is_extended()) {
            return Err(error(1, "embedded literals require a fragment stage"));
        }
        encode_ops(&emitter.instructions, code)?
    };
    Ok(StageCode {
        saved_sample_words,
        reused_literals,
        returns,
        scheduled_tuples,
        fragment_config,
        idvs,
        cuts: emitter.cuts,
        ops: emitter.instructions,
        push: emitter.slots,
    })
}

pub fn link(vertex: &Shader<'_>, fragment: &Shader<'_>) -> Result<Program> {
    link_with_clip_distances(vertex, fragment, 0)
}

/// Build a draw variant. The mask is the GL_CLIP_DISTANCEi enable state,
/// independent of which expressions the vertex shader declares.
pub fn link_with_clip_distances(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
) -> Result<Program> {
    link_with_targets(vertex, fragment, mask, &[])
}

/// Explicit fragment locations take precedence over API bindings. The
/// linker allocates any remaining active outputs in declaration order.
pub fn link_with_targets(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    bindings: &[(&str, u32)],
) -> Result<Program> {
    link_with_broadcast(vertex, fragment, mask, bindings, 1)
}

/// A legacy desktop gl_FragColor draw broadcasts to enabled draw buffers.
/// Keep a single export for a zero color mask; the backend disables writes.
pub fn link_with_broadcast(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    bindings: &[(&str, u32)],
    enabled: u8,
) -> Result<Program> {
    link_bound(vertex, fragment, mask, enabled, |name| {
        bindings
            .iter()
            .rev()
            .find_map(|&(n, loc)| (n == name).then_some((loc, 0)))
    })?
    .bind_blocks(vertex, Some(fragment))
}

/// Bind each user output to a (color number, source index) pair. A named
/// GLSL layout always wins over a matching host-side request.
pub fn link_with_indexed_targets(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    bindings: &[(&str, u32, u32)],
    enabled: u8,
) -> Result<Program> {
    link_indexed(vertex, fragment, mask, bindings, enabled)?.bind_blocks(vertex, Some(fragment))
}

fn link_indexed(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    bindings: &[(&str, u32, u32)],
    enabled: u8,
) -> Result<Program> {
    link_bound(vertex, fragment, mask, enabled, bound(bindings))
}

/// The location and the index of the color `name` in `bindings`.
fn bound(bindings: &[(&str, u32, u32)]) -> impl Fn(&str) -> Option<(u32, u32)> {
    move |name| {
        let mut last = bindings.iter().rev();
        last.find_map(|&(n, loc, index)| (n == name).then_some((loc, index)))
    }
}

fn check_uniforms(vertex: &Shader<'_>, fragment: &Shader<'_>) -> Result<()> {
    for declared in &vertex.uniforms {
        if Some(declared.name) == fragment.sampler || Some(declared.name) == fragment.second_sampler
        {
            return Err(error(declared.line, "sampler type mismatch"));
        }
        if let Some(other) = fragment.uniforms.iter().find(|d| d.name == declared.name)
            && other.width != declared.width
        {
            return Err(error(other.line, "uniform type differs between stages"));
        }
    }
    Ok(())
}

fn link_bound(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
    enabled: u8,
    binding: impl Fn(&str) -> Option<(u32, u32)>,
) -> Result<Program> {
    if (vertex.stage, fragment.stage) != (Stage::Vertex, Stage::Fragment) {
        return Err(error(1, "expected vertex and fragment stages"));
    }
    if vertex.language != fragment.language {
        return Err(error(1, "language version mismatch"));
    }
    if vertex.general || fragment.general {
        return general::link_general(vertex, fragment, mask, enabled, binding, None);
    }
    if mask & !vertex.clip_outputs() != 0 {
        return Err(error(1, "enabled clip distance has no vertex output"));
    }
    check_uniforms(vertex, fragment)?;
    if vertex.main.len != 4 {
        return Err(error(1, "missing raster position"));
    }
    let opt_vs = super::opt::optimize(vertex);
    let vertex = opt_vs.as_ref().unwrap_or(vertex);
    let opt_fs = super::opt::optimize(fragment);
    let fragment = opt_fs.as_ref().unwrap_or(fragment);
    for input in [fragment.input, fragment.color_varying]
        .into_iter()
        .flatten()
    {
        let producer = vertex
            .output
            .into_iter()
            .chain(vertex.extra.iter().map(|&(d, _)| d))
            .chain(vertex.color_varying)
            .find(|d| d.name == input.name);
        if let Some(output) = producer
            && (input.width != output.width
                || !input
                    .interpolation
                    .matches(output.interpolation, vertex.language))
        {
            return Err(error(input.line, "varying type or interpolation mismatch"));
        }
    }
    let fragment_live = live_inputs(fragment, None);
    if vertex.integer.varying != fragment.integer.varying {
        return Err(error(1, "unmatched flat integer coordinates"));
    }
    let mut interpolant = Interpolant {
        flat_integer: vertex.integer.assignment,
        ..Default::default()
    };
    let varying = if let Some(input) = fragment
        .input
        .filter(|_| !fragment.sample_point && fragment_live & super::lookups::ALL != 0)
    {
        let (output, value) = vertex
            .output
            .map(|d| (d, vertex.varying.clone()))
            .into_iter()
            .chain(vertex.extra.iter().cloned())
            .find(|(d, _)| d.name == input.name)
            .ok_or(error(input.line, "fragment input has no producer"))?;
        if input.width != output.width || (value.is_none() && vertex.color.is_none()) {
            return Err(error(input.line, "varying interface mismatch"));
        }
        interpolant = Interpolant {
            active: true,
            value,
            flat_integer: None,
        };
        Some(owned(input.name)?)
    } else {
        None
    };
    if !fragment.extra.is_empty() {
        // Smooth components can share one interpolant. Resolve names
        // across stages, independently of their declaration order.
        let mut packed = Value::floats(0, 1);
        for input in fragment
            .input
            .into_iter()
            .chain(fragment.extra.iter().map(|&(d, _)| d))
        {
            let (d, value) = vertex
                .output
                .map(|d| (d, vertex.varying.clone()))
                .into_iter()
                .chain(vertex.extra.iter().cloned())
                .find(|(d, _)| d.name == input.name)
                .ok_or(error(input.line, "missing packed varying"))?;
            if d.width != input.width
                || !input
                    .interpolation
                    .matches(d.interpolation, vertex.language)
                || d.interpolation == Interpolation::Flat
                || packed.len + input.width > 4
            {
                return Err(error(input.line, "packed varying mismatch"));
            }
            let value = value.ok_or(error(input.line, "unassigned packed varying"))?;
            packed.idx[packed.len..packed.len + input.width]
                .copy_from_slice(&value.idx[..input.width]);
            packed.len += input.width;
        }
        if packed.len != 4 || varying.is_none() {
            return Err(error(1, "incomplete packed varying"));
        }
        interpolant.value = Some(packed);
    }
    let mut attributes = Vec::new();
    if !vertex.attributes.is_empty() {
        if vertex.attributes.len() != 4
            || mask != 0
            || vertex.clip_outputs() != 0
            || vertex.point_size.is_some()
            || vertex.integer.attribute.is_some()
            || fragment.sampler.is_some()
            || fragment.extra.len() != 1
        {
            return Err(error(1, "unsupported four-attribute interface"));
        }
        let live = live_inputs(vertex, interpolant.value.as_ref());
        attributes
            .try_reserve_exact(4)
            .map_err(|_| error(1, "out of memory"))?;
        for (slot, &(d, location)) in vertex.attributes.iter().enumerate() {
            if (live >> (usize::from(super::ATTRIBUTE_BASE) + 4 * slot)) & 0xf == 0 {
                return Err(error(d.line, "inactive attribute in dense input layout"));
            }
            attributes.push((owned(d.name)?, location));
        }
    }
    let color = match (vertex.color_varying, fragment.color_varying) {
        (Some(output), Some(input))
            if input.name == output.name && input.width == output.width && varying.is_some() =>
        {
            Some(owned(
                vertex
                    .color
                    .ok_or(error(output.line, "missing color attribute"))?
                    .name,
            )?)
        }
        (None, None) => None,
        _ => return Err(error(1, "color varying interface mismatch")),
    };
    let broadcast = matches!(fragment.language, Language::Desktop(_))
        && fragment.outputs.builtin == Some(Builtin::Color);
    let mut colors = fragment.outputs.resolve(binding)?;
    if colors.mask() == 0 && fragment.discards.is_empty() {
        return Err(error(1, "missing fragment output"));
    }
    if colors.secondary.is_some() && !matches!(fragment.language, Language::Desktop(_)) {
        return Err(error(1, "secondary outputs require desktop GL"));
    }
    if broadcast && enabled != 0 {
        colors.primary = std::array::from_fn(|i| (enabled & (1 << i) != 0).then_some(0));
    }
    let mut targets = reserve(8).map_err(|_| error(1, "out of memory"))?;
    for (location, i) in colors.iter() {
        if let Some(name) = fragment.outputs.entries[i].full_name() {
            targets.push((location, 0, owned(&name)?));
        }
    }
    if let Some(i) = colors.secondary {
        let name = fragment.outputs.entries[i]
            .full_name()
            .ok_or(error(1, "unnamed secondary output"))?;
        targets.push((0, 1, owned(&name)?));
    }
    let outputs = fragment.colors(&colors)?;
    let mut code = Vec::new();
    let mut words = 0;
    let mut uniforms = reserve(112).map_err(|_| error(1, "out of memory"))?;
    let position_inputs = live_inputs(vertex, interpolant.value.as_ref());
    let vs = build(
        vertex,
        &mut uniforms,
        &mut words,
        interpolant.clone(),
        mask,
        colors,
        &mut code,
    )?;
    let fragment_entry = code.len();
    let fs = build(
        fragment,
        &mut uniforms,
        &mut words,
        Interpolant {
            value: None,
            ..interpolant
        },
        mask,
        colors,
        &mut code,
    )?;
    let position = vertex.input.ok_or(error(1, "missing position"))?;
    let direct_clip_xy = position.width == 2
        && vertex.main.len == 4
        && vertex.attributes.is_empty()
        && mask == 0
        && vertex.main.idx[..4].iter().map(|&i| vertex.nodes[i]).eq([
            Expr::Input(crate::Type::F32, 0),
            Expr::Input(crate::Type::F32, 1),
            Expr::Literal(crate::Type::F32, 0),
            Expr::Literal(crate::Type::F32, 1f32.to_bits()),
        ]);
    let term_of = |idx: usize| match *vertex.nodes.get(idx)? {
        Expr::Literal(crate::Type::F32, bits) => {
            let f = f32::from_bits(bits);
            f.is_finite().then_some(AffineTerm::Const(f))
        }
        Expr::Input(_, slot @ 4..=59) => {
            let target = usize::from(slot - 4);
            let mut cursor = 0usize;
            for u in &vertex.uniforms {
                let start = cursor;
                cursor += u.width;
                if target >= start && target < cursor {
                    let linked = uniforms.iter().find(|old| old.name == u.name)?;
                    let word = linked.word + (target - start) as u16;
                    return Some(AffineTerm::Uniform(word));
                }
            }
            None
        }
        _ => None,
    };
    let affine_pos2d = (mask == 0 && position.width >= 2 && vertex.attributes.is_empty())
        .then(|| {
            detect_affine_pos2d_with(vertex, term_of, |idx| match *vertex.nodes.get(idx)? {
                Expr::Input(crate::Type::F32, lane @ 0..=1) => Some((0, lane as u8)),
                _ => None,
            })
        })
        .flatten();
    let linear_pos3d = (mask == 0 && position.width >= 2 && vertex.attributes.is_empty())
        .then(|| {
            let attr_of = |idx: usize| match *vertex.nodes.get(idx)? {
                // With packed vec2 positions, lanes 2 and 3 contain UV.
                Expr::Input(crate::Type::F32, lane @ 0..=2)
                    if usize::from(lane) < position.width =>
                {
                    Some((0, lane as u8))
                }
                _ => None,
            };
            detect_linear_pos3d_with(vertex, &term_of, &attr_of)
        })
        .flatten();
    let fast_scheduled = vs.scheduled_tuples.is_some() || fs.scheduled_tuples.is_some();
    let mut fragment_schedule = Default::default();
    if fs.scheduled_tuples.is_none()
        && fragment.fragment_alu.port_schedule
        && fragment.alpha_test.is_none()
        && fragment.language != Language::Spirv
        && fragment.discards.is_empty()
        && fragment.sampler.is_none()
        && mask == 0
        && colors.mask() == 1
        && colors.secondary.is_none()
        && fs.cuts.fragment_body == 0
        && fs.returns == [0; 8]
    {
        let end = code.len() - PREFETCH_PADDING;
        fragment_schedule = g31_bifrost::isa::schedule::compact_with_constants(
            code[fragment_entry..end].as_chunks_mut::<16>().0,
            fs.push.len().div_ceil(2) as u32,
            fragment.fragment_alu.port_constants,
        );
        code.truncate(end - 16 * fragment_schedule.saved_words());
        code.resize(code.len() + PREFETCH_PADDING, 0);
    }
    let idvs_entries = if let Some((idvs_bytes, var_rel)) = vs.idvs {
        let pos_entry = code.len();
        let var_entry = pos_entry + var_rel;
        code.extend_from_slice(&idvs_bytes);
        Some((pos_entry, var_entry))
    } else {
        None
    };
    let push_flags = PushFlags::from_pushes(&vs.push, &fs.push, words);
    Ok(Program {
        kernel: None,
        code,
        depth_restore: false,
        user_discard: fragment.alpha_test.is_some() || !fragment.discards.is_empty(),
        quad_helpers: false,
        capture: None,
        polygon: (vertex.language != Language::Spirv && attributes.is_empty())
            .then(|| Box::new(polygon::Recipe::new(vs.ops, vs.cuts, fs.cuts.fragment_body))),
        polygon_input: false,
        fast_scheduled,
        fragment_config: fs.fragment_config,
        idvs_entries,
        idvs_wide: (false, false),
        raster_validated: std::sync::atomic::AtomicBool::new(false),
        uniform_guards: Vec::new(),
        vs_spec_uniform: None,
        fs_spec_uniform: None,
        mrt_preserves_regs: false,
        vertex_samples: false,
        push_flags,
        id: next_program_id(),
        clip_mask: mask,
        point_size: vertex.point_size.is_some(),
        flat_mask: u16::from(
            interpolant.active
                && fragment
                    .input
                    .is_some_and(|d| d.interpolation == Interpolation::Flat),
        ) | (u16::from(
            fragment
                .color_varying
                .is_some_and(|d| d.interpolation == Interpolation::Flat),
        ) << 1),
        point_coord: fragment.sample_point || (fragment_live >> POINT_INPUT) & 3 != 0,
        fragment_entry,
        fragment_tuples: fs
            .scheduled_tuples
            .unwrap_or_else(|| fs.ops.len() - fragment_schedule.saved_tuples),
        fragment_schedule,
        reused_literals: fs.reused_literals,
        saved_sample_words: fs.saved_sample_words,
        uniforms,
        blocks: Default::default(),
        words,
        vertex_push: vs.push,
        captured_inputs: 0,
        fragment_push: fs.push,
        flat_integer: vertex
            .integer
            .attribute
            .map(|(name, location)| owned(name).map(|s| (s, location)))
            .transpose()?,
        attribute: owned(position.name)?,
        attribute_active: !attributes.is_empty()
            || position_inputs & ((1 << position.width) - 1) != 0,
        attributes,
        inputs: Vec::new(),
        outputs,
        general_attributes: Vec::new(),
        integer_inputs: Integers::default(),
        varyings: Vec::new(),
        samplers: Vec::new(),
        sampler_kinds: Vec::new(),
        sampler_places: Vec::new(),
        vertex_samplers: 0,
        fragment_samplers: 0,
        uniform_locations: false,
        ubuf_vertex_uniforms: Vec::new(),
        ubuf_fragment_uniforms: Vec::new(),
        position_width: position.width as u8,
        direct_clip_xy,
        affine_pos2d,
        linear_pos3d,
        tile_position: None,
        positions: None,
        locations: vertex.locations,
        color,
        uv: vertex
            .uv
            .filter(|_| vertex.color.is_some() || position_inputs & 12 != 0)
            .map(|d| owned(d.name))
            .transpose()?,
        targets,
        blend_returns: fs.returns,
        output_mask: colors.mask(),
        colorless: false,
        dual_source: colors.secondary.is_some(),
        broadcast,
        advanced: fragment.outputs.advanced,
        sampler: fragment.sampler.map(owned).transpose()?,
        second_sampler: fragment.second_sampler.map(owned).transpose()?,
        buffer_class: fragment.buffer_sampler,
        sampled_binding: fragment.sampled_binding,
        varying,
    })
}

/// Driver-internal D24S8 restore program. The two sampled views alias
/// a separate immutable snapshot. The RGBA8 view provides the stencil
/// byte through A, the Z24X8 view returns normalized depth directly.
/// This shader exports only depth and stencil. It cannot write color.
pub fn depth_restore() -> Result<Program> {
    depth_restore_inner(false)
}

/// Full D24S8 depth+stencil restore program taking explicit `(position, coords)`
/// vertex attributes so it matches the packed `Inputs::Quad` list path.
pub fn depth_restore_uv() -> Result<Program> {
    depth_restore_inner(true)
}

fn depth_restore_inner(with_uv: bool) -> Result<Program> {
    let mut vs = if with_uv {
        super::compile_uv_vertex(
            "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}",
        )?
    } else {
        super::compile_shader(
            Stage::Vertex,
            include_str!("../../../tests/shaders/sampled.vert"),
        )?
    };
    if with_uv {
        vs.enable_fast_opt();
    }
    let fs = super::compile_sampled_fragment(include_str!("../../../tests/shaders/sampled.frag"))?;
    let mut program = link(&vs, &fs)?;
    program.code.truncate(program.fragment_entry);
    program.idvs_entries = None;
    program.idvs_wide = (false, false);
    let instructions = [
        Op::Interpolate,
        Op::Sample2D,
        Op::SampleDepth,
        Op::Push { dst: 5, word: 0 },
        Op::Arithmetic {
            dst: 6,
            op: Alu::FMul(3, 5),
        },
        Op::StencilInteger,
        Op::AlphaTest,
        Op::EmitDepthStencil,
    ];
    // In the packed UV layout both views use the same smooth coordinates.
    // FP32 VAR_TEX 0 provides stencil in r3 and VAR_TEX 1 depth in r4,
    // exactly the inputs of the explicit program's conversion and export.
    let instructions = if with_uv {
        use g31_bifrost::raster::FragmentConfig;
        let cfg = &mut program.fragment_config;
        cfg.message_preload = FragmentConfig::var_tex(0, 0, false, true, true);
        cfg.message_preload_2 = FragmentConfig::var_tex(0, 1, false, true, true);
        cfg.wait_6 = true;
        cfg.wait_7 = true;
        &instructions[3..]
    } else {
        &instructions[..]
    };
    program
        .code
        .try_reserve_exact(instructions.len() * 16 + PREFETCH_PADDING)
        .map_err(|_| error(1, "out of memory"))?;
    for (i, op) in instructions.iter().enumerate() {
        program.code.extend_from_slice(
            &op.encode(instructions.get(i + 1).copied())
                .map_err(|_| error(1, "invalid depth restore clause"))?,
        );
    }
    program
        .code
        .resize(program.code.len() + PREFETCH_PADDING, 0);
    program.fragment_tuples = instructions.len();
    program
        .fragment_push
        .push(Push::Literal(255.0f32.to_bits()));
    program.refresh_push_flags();
    program.targets.clear();
    program.output_mask = 0;
    program.depth_restore = true;
    program.polygon = None;
    Ok(program)
}

/// Depth-only D24S8 restore program for passes that keep depth without reading
/// stencil or writing depth/stencil back. Skips the RGBA8 stencil sample and
/// float-to-u8 conversion, emitting only `Interpolate`, `SampleDepth`,
/// `AlphaTest`, and `EmitDepthStencil`.
pub fn depth_only_restore() -> Result<Program> {
    depth_only_restore_inner(false)
}

/// Depth-only D24S8 restore program taking explicit `(position, coords)` vertex
/// attributes so it matches the packed `Inputs::Quad` list path.
pub fn depth_only_restore_uv() -> Result<Program> {
    depth_only_restore_inner(true)
}

fn depth_only_restore_inner(with_uv: bool) -> Result<Program> {
    let mut vs = if with_uv {
        super::compile_uv_vertex(
            "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}",
        )?
    } else {
        super::compile_shader(
            Stage::Vertex,
            include_str!("../../../tests/shaders/sampled.vert"),
        )?
    };
    vs.enable_fast_opt();
    let fs = super::compile_sampled_fragment(include_str!("../../../tests/shaders/sampled.frag"))?;
    let mut program = link(&vs, &fs)?;
    program.code.truncate(program.fragment_entry);
    program.idvs_entries = None;
    program.idvs_wide = (false, false);
    let preload_depth = with_uv;
    let instructions_preload = [Op::AlphaTest, Op::EmitDepthOnly];
    let instructions_legacy = [
        Op::Interpolate,
        Op::SampleDepth,
        Op::AlphaTest,
        Op::EmitDepthStencil,
    ];
    let instructions: &[Op] = if preload_depth {
        &instructions_preload
    } else {
        &instructions_legacy
    };
    program
        .code
        .try_reserve_exact(instructions.len() * 16 + PREFETCH_PADDING)
        .map_err(|_| error(1, "out of memory"))?;
    for (i, op) in instructions.iter().enumerate() {
        program.code.extend_from_slice(
            &op.encode(instructions.get(i + 1).copied())
                .map_err(|_| error(1, "invalid depth-only restore clause"))?,
        );
    }
    program
        .code
        .resize(program.code.len() + PREFETCH_PADDING, 0);
    program.fragment_tuples = instructions.len();
    program.targets.clear();
    program.output_mask = 0;
    program.depth_restore = true;
    program.polygon = None;
    if preload_depth {
        program.fragment_config.message_preload =
            g31_bifrost::raster::FragmentConfig::var_tex(0, 0, false, true, true);
        program.fragment_config.wait_6 = true;
    }
    Ok(program)
}

/// Fullscreen linear copy into one draw-buffer slot. The sampler and UV
/// conventions are the same as in the ordinary 2D copy program.
pub fn copy_target(slot: u8) -> Result<Program> {
    let vs = super::compile_shader(
        Stage::Vertex,
        include_str!("../../../tests/shaders/sampled.vert"),
    )?;
    let fs = super::compile_sampled_fragment(
        "#version 300 es\nprecision highp float;in vec2 uv; uniform highp sampler2D source; out vec4 color;void main(){color=texture(source,uv);}",
    )?;
    link_with_targets(&vs, &fs, 0, &[("color", slot.into())])
}

/// A single vec4 push uniform supplies the clear color to this draw buffer.
pub fn clear_target(slot: u8) -> Result<Program> {
    let vs = super::compile_shader(
        Stage::Vertex,
        "#version 300 es\nlayout(location=0) in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}",
    )?;
    let fs = super::compile_shader(
        Stage::Fragment,
        "#version 300 es\nprecision highp float;uniform vec4 fill;out vec4 result;void main(){result=fill;}",
    )?;
    link_with_targets(&vs, &fs, 0, &[("result", slot.into())])
}

#[cfg(test)]
mod embedded_tests {
    use super::*;

    #[test]
    fn linked_returns_follow_constant_data_and_respect_the_stage_limit() {
        let x = Op::Literal {
            dst: 0,
            bits: 0x3f80_0001,
        };
        let y = Op::FmaLiterals {
            dst: 1,
            src: 0,
            mul: 1,
            add: u32::MAX,
        };
        let mut code = vec![0xff; 48];
        let ops = [x, Op::AlphaTest, Op::BlendTarget(0), y, Op::BlendTarget(1)];
        let ret = encode_ops(&ops, &mut code).unwrap();
        assert_eq!(ret, [48 + 64, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(code.len(), 48 + 7 * 16 + PREFETCH_PADDING);
        assert_eq!(Op::decode_extended(&code[48..]).unwrap(), x);
        assert_eq!(Op::decode_extended(&code[ret[0]..]).unwrap(), y);
        assert!(code[48 + 7 * 16..].iter().all(|&v| v == 0));

        let mut near_limit = vec![x; 2047];
        near_limit.extend([Op::AlphaTest, Op::Blend]);
        let mut full = Vec::new();
        encode_ops(&near_limit, &mut full).unwrap();
        assert_eq!(full.len(), 4096 * 16 + PREFETCH_PADDING);
        near_limit[2047] = x;
        assert!(encode_ops(&near_limit, &mut full).is_err());
        assert_eq!(full.len(), 4096 * 16 + PREFETCH_PADDING);
    }

    #[test]
    fn alpha_fold_sampled_shader_uses_var_tex_fp16_fast_path() {
        let mut vs = super::super::compile_uv_vertex(
            "#version 300 es
            in vec2 aPos;
            in vec2 aUv;
            uniform vec4 uShift;
            out vec2 vUv;
            void main() {
                vUv = aUv + uShift.xy;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }",
        )
        .unwrap();
        let mut fs = super::super::compile_sampled_fragment(
            "#version 300 es
            precision highp float;
            in vec2 vUv;
            uniform sampler2D uTex;
            uniform vec4 uK;
            out vec4 o;
            void main() {
                vec4 t = texture(uTex, vUv);
                o = vec4(t.rgb * uK.x + vec3(t.a * uK.y), t.a);
            }",
        )
        .unwrap();
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let prog = super::link(&vs, &fs).unwrap();
        let cfg = prog.fragment_config();
        assert!(cfg.fp16_blend, "expected fp16_blend for alpha-fold shader");
        assert!(cfg.wait_6 && !cfg.wait_7);
        assert!(
            prog.fragment_tuples() <= 5,
            "expected <= 5 tuples for 3-FMA alpha-fold shader, got {}",
            prog.fragment_tuples()
        );
        assert_eq!(
            cfg.message_preload,
            g31_bifrost::raster::FragmentConfig::var_tex(0, 0, true, true, false)
        );
        // FP32 fallback (for software blend shaders like AddConst) must also
        // use hardware FP32 VAR_TEX preload and pack into <= 6 tuples.
        let mut fs32 = crate::graphics::compile_sampled_fragment(
            "#version 300 es\nprecision mediump float;\nin vec2 vUv;\nuniform sampler2D uTex;\nuniform vec4 uK;\nout vec4 fragColor;\nvoid main() {\n    vec4 t = texture(uTex, vUv);\n    fragColor = vec4(t.rgb * uK.x + vec3(t.a * uK.y), t.a);\n}\n",
        )
        .unwrap();
        fs32.enable_fast_opt();
        fs32.disable_fp16_blend = true;
        let prog32 = super::link(&vs, &fs32).unwrap();
        let cfg32 = prog32.fragment_config();
        assert!(!cfg32.fp16_blend);
        assert_eq!(
            cfg32.message_preload,
            g31_bifrost::raster::FragmentConfig::var_tex(0, 0, false, true, false)
        );
        assert!(
            prog32.fragment_tuples() <= 6,
            "expected <= 6 tuples for FP32 VAR_TEX alpha-fold shader, got {}",
            prog32.fragment_tuples()
        );
        assert!(prog.has_fast_push());
        let mut out = [0u32; 64];
        let vals = [0.0f32, 0.0, 0.0, 0.0, 0.5, 0.25, 0.0, 0.0];
        let n = prog
            .push_into(Stage::Fragment, [640, 480], &vals, &mut out)
            .unwrap();
        assert_eq!(n, 4);
        assert_eq!(out[0], pack_v2f16(0.5, 0.5));
        assert_eq!(out[1], pack_v2f16(0.5, 1.0));
        assert_eq!(out[2], pack_v2f16(0.25, 0.0));
    }

    #[test]
    fn fast_push_coalesces_runs_and_rejects_unsupported_slots() {
        let slots = [
            Push::Uniform(2),
            Push::Uniform(3),
            Push::Uniform(4),
            Push::Uniform(1),
            Push::UniformF16Pair(0, 5),
            Push::UniformF16ConstHi(2, 0x3c00),
            Push::UniformBufferLo,
            Push::UniformBufferHi,
            Push::Viewport(0),
            Push::Literal(0x1234_5678),
            Push::FragCoordYScale,
        ];
        let (ops, padded) = compile_fast_push(&slots, 6).expect("expected fast push plan");
        assert_eq!(padded, 12);
        assert!(matches!(
            ops[0],
            FastPushOp::CopyRun {
                dst: 0,
                src: 2,
                len: 3
            }
        ));
        assert!(matches!(
            ops[1],
            FastPushOp::CopyRun {
                dst: 3,
                src: 1,
                len: 1
            }
        ));
        assert!(matches!(
            ops.last(),
            Some(FastPushOp::Literal { dst: 11, bits: 0 })
        ));
        assert!(compile_fast_push(&[Push::Uniform(6)], 6).is_none());
        assert!(compile_fast_push(&[Push::PrimitiveId], 6).is_none());
        assert!(compile_fast_push(&[Push::Viewport(2)], 6).is_none());
    }
}
