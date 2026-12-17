//! General Bifrost v7 1..=8-tuple clause packer and dependency-DAG scheduler.
//!
//! Operates directly on `&[GraphicsOp]` for both vertex and fragment stages,
//! supporting:
//! - All clause lengths 1..=8 (formats 0..=11) with 0..=5 64-bit embedded
//!   constant slots (format 12 quadwords, automatic `m1` modifier avoidance).
//! - Per-block copy coalescing, constant/push folding, and dead-op pruning.
//! - Dependency-DAG list scheduling with FMA+ADD dual-issue, same-cycle `T`
//!   forwarding, cross-tuple `T0`/`T1` forwarding, and dead register-write
//!   elision.
//! - Multi-tuple clauses ending in messages (`LD_VAR`, `TEXS_2D`, `ATEST`,
//!   `LD_ATTR`, `LEA_ATTR`), minimal dynamic scoreboard waits across slots
//!   `0..=5`, and `td` (`terminate_discarded_threads`) on post-LOD fragment
//!   clauses.
use super::super::{ADD_NOP, Alu, Bitwise, FMA_NOP, GraphicsOp, PREFETCH_PADDING};
use crate::Error;

/// Result of scheduling and encoding one shader stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub returns: [usize; 8],
    pub tuples: usize,
    pub clauses: usize,
    pub wait_6: bool,
    pub wait_7: bool,
    /// When `Some(n)`, `blocks[0]`'s initial smooth `Interpolate` was promoted
    /// to RSD `Message Preload 1` (`LD_VAR` varying 0, FP32, `n` components into `r0..r{n}`).
    pub ld_var_preload: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Reg(u8),
    Push(u8),
    Lit(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pipe {
    FmaOnly,
    AddOnly,
    Either,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AluKind {
    Fma,
    FNma,
    FMul,
    FmaV2F16,
    FMulV2F16,
    IMul,
    Bitwise(Bitwise),
    FAdd,
    FSub,
    FAddV2F16,
    Move,
    FMin,
    FMax,
    IAdd,
    ISub,
    Floor,
    RoundEven,
    Reciprocal,
    ReciprocalSqrt,
    SinTable,
    CosTable,
    IntegerToFloat { signed: bool },
}

impl AluKind {
    fn pipe(self) -> Pipe {
        use AluKind::*;
        match self {
            Fma | FNma | FMul | FmaV2F16 | FMulV2F16 | IMul | Bitwise(_) => Pipe::FmaOnly,
            FAdd | FSub | FAddV2F16 | Move => Pipe::Either,
            FMin
            | FMax
            | IAdd
            | ISub
            | Floor
            | RoundEven
            | Reciprocal
            | ReciprocalSqrt
            | SinTable
            | CosTable
            | IntegerToFloat { .. } => Pipe::AddOnly,
        }
    }

    fn can_fma(self) -> bool {
        self.pipe() != Pipe::AddOnly
    }

    fn can_add(self) -> bool {
        self.pipe() != Pipe::FmaOnly
    }

    /// Whether this op on the ADD pipe may read same-cycle `T` (selector 3).
    fn allows_stage_t(self) -> bool {
        use AluKind::*;
        self.can_add() && !matches!(self, Reciprocal | ReciprocalSqrt | SinTable | CosTable)
    }

    fn accepts_fau(self) -> bool {
        use AluKind::*;
        matches!(
            self,
            Fma | FNma | FMul | FmaV2F16 | FMulV2F16 | FAdd | FSub | FAddV2F16 | Move | FMin | FMax
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct AluInst {
    dst: u8,
    kind: AluKind,
    srcs: [Src; 3],
    nsrcs: u8,
}

#[inline]
const fn is_work_reg(r: u8) -> bool {
    r < 16 || (r >= 48 && r <= 60)
}

impl AluInst {
    fn srcs(&self) -> &[Src] {
        &self.srcs[..usize::from(self.nsrcs)]
    }

    fn srcs_mut(&mut self) -> &mut [Src] {
        &mut self.srcs[..usize::from(self.nsrcs)]
    }

    fn reg_mask(&self) -> u64 {
        let mut m = 0u64;
        for &s in self.srcs() {
            if let Src::Reg(r) = s
                && r < 64
            {
                m |= 1u64 << r;
            }
        }
        m
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MsgKind {
    Attribute(u8),
    AttributeInto {
        index: u8,
        dst_base: u8,
    },
    VaryingAddress(u8),
    StoreVarying(u8),
    StoreIdvsPosition,
    Interpolate,
    InterpolateClip(u8),
    InterpolateFlat(u8),
    PointCoord,
    Sample2D(u8),
    Sample2DF16 {
        unit: u8,
        dst_pair: u8,
        uv: [u8; 2],
        skip: bool,
    },
    SampleDepth,
    AlphaTest,
    AlphaTestF16 {
        src: u8,
        hi: bool,
    },
    Blend(u8),
    BlendF16(u8),
}

impl MsgKind {
    fn message_type(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_) | AttributeInto { .. } | VaryingAddress(_) => 2,
            Interpolate | InterpolateClip(_) | InterpolateFlat(_) | PointCoord => 1,
            Sample2D(_) | Sample2DF16 { .. } | SampleDepth => 3,
            StoreVarying(_) | StoreIdvsPosition => 6,
            AlphaTest | AlphaTestF16 { .. } => 13,
            Blend(_) | BlendF16(_) => 9,
        }
    }

    fn staging_register(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_) | Interpolate | InterpolateClip(_) | InterpolateFlat(_) | PointCoord => 8,
            AttributeInto { dst_base, .. } => u64::from(dst_base),
            VaryingAddress(_) | SampleDepth => 4,
            Sample2D(_) | StoreVarying(_) | StoreIdvsPosition | Blend(_) | BlendF16(_) => 0,
            Sample2DF16 { dst_pair, .. } => u64::from(dst_pair),
            AlphaTest | AlphaTestF16 { .. } => 60,
        }
    }

    /// Work registers (`r0..r15`, `r48..r60`) read synchronously or via staging.
    fn read_mask(self) -> u64 {
        use MsgKind::*;
        match self {
            Sample2D(_) | SampleDepth => (1u64 << 8) | (1u64 << 9),
            Sample2DF16 { uv, .. } => (1u64 << uv[0]) | (1u64 << uv[1]),
            StoreVarying(n) => ((1u64 << n) - 1) | (1u64 << 4) | (1u64 << 5) | (1u64 << 6),
            StoreIdvsPosition => 0x000f | (1u64 << 4) | (1u64 << 58) | (1u64 << 59),
            AlphaTest => 1u64 << 3,
            AlphaTestF16 { src, .. } => 1u64 << src,
            Blend(_) => 0x000f,
            BlendF16(_) => 0x0003,
            _ => 0,
        }
    }

    /// Work registers (`r0..r15`, `r48..r60`) written asynchronously via staging.
    fn async_write_mask(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_) | Interpolate | InterpolateClip(_) | InterpolateFlat(_) => 0x0f00,
            AttributeInto { dst_base, .. } => 0xfu64 << dst_base,
            PointCoord => 0x0300,
            VaryingAddress(_) => 0x0070,
            Sample2D(_) => 0x000f,
            Sample2DF16 { dst_pair, .. } => 3u64 << dst_pair,
            SampleDepth => 0x00f0,
            _ => 0,
        }
    }

    /// Work registers (`r0..r15`, `r48..r60`) read asynchronously via staging.
    fn async_read_mask(self) -> u64 {
        use MsgKind::*;
        match self {
            StoreVarying(n) => (1u64 << n) - 1,
            StoreIdvsPosition => 0x000f,
            Blend(_) => 0x000f,
            BlendF16(_) => 0x0003,
            _ => 0,
        }
    }

    /// Regular ADD register write encoded into the clause ring.
    fn reg_write(self) -> Option<u8> {
        match self {
            MsgKind::AlphaTest | MsgKind::AlphaTestF16 { .. } => Some(60),
            MsgKind::Blend(_) | MsgKind::BlendF16(_) => Some(48),
            _ => None,
        }
    }

    /// Must occupy a standalone 1-tuple clause (staging read cannot overlap N-2).
    fn standalone(self) -> bool {
        matches!(
            self,
            MsgKind::StoreVarying(_)
                | MsgKind::StoreIdvsPosition
                | MsgKind::Blend(_)
                | MsgKind::BlendF16(_)
        )
    }

    fn is_implicit_lod_tex(self) -> bool {
        matches!(
            self,
            MsgKind::Sample2D(_) | MsgKind::Sample2DF16 { .. } | MsgKind::SampleDepth
        )
    }
}

enum Lowered {
    Alu(AluInst),
    Msg(MsgKind),
}

fn lower_alu(dst: u8, op: Alu, replace: Option<(u8, Src)>) -> Option<AluInst> {
    if !is_work_reg(dst) {
        return None;
    }
    let map = |r: u8| -> Option<Src> {
        if !is_work_reg(r) {
            return None;
        }
        if let Some((from, to)) = replace
            && r == from
        {
            Some(to)
        } else {
            Some(Src::Reg(r))
        }
    };
    let (kind, srcs, nsrcs) = match op {
        Alu::Fma(a, b, c) => (AluKind::Fma, [map(a)?, map(b)?, map(c)?], 3),
        Alu::FMul(a, b) => (AluKind::FMul, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::FAdd(a, b) => (AluKind::FAdd, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::FSub(a, b) => (AluKind::FSub, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::FMin(a, b) => (AluKind::FMin, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::FMax(a, b) => (AluKind::FMax, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::Add(a, b) => (AluKind::IAdd, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::Sub(a, b) => (AluKind::ISub, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::Mul(a, b) => (AluKind::IMul, [map(a)?, map(b)?, Src::Reg(0)], 2),
        Alu::Bitwise { left, right, op } => (
            AluKind::Bitwise(op),
            [map(left)?, map(right)?, Src::Reg(0)],
            2,
        ),
        Alu::Floor(a) => (AluKind::Floor, [map(a)?, Src::Reg(0), Src::Reg(0)], 1),
        Alu::RoundEven(a) => (AluKind::RoundEven, [map(a)?, Src::Reg(0), Src::Reg(0)], 1),
        Alu::Reciprocal(a) => (AluKind::Reciprocal, [map(a)?, Src::Reg(0), Src::Reg(0)], 1),
        Alu::ReciprocalSqrt(a) => (
            AluKind::ReciprocalSqrt,
            [map(a)?, Src::Reg(0), Src::Reg(0)],
            1,
        ),
        Alu::SinTable(a) => (AluKind::SinTable, [map(a)?, Src::Reg(0), Src::Reg(0)], 1),
        Alu::CosTable(a) => (AluKind::CosTable, [map(a)?, Src::Reg(0), Src::Reg(0)], 1),
        Alu::IntegerToFloat { src, signed } => (
            AluKind::IntegerToFloat { signed },
            [map(src)?, Src::Reg(0), Src::Reg(0)],
            1,
        ),
        Alu::Uniform(_) | Alu::GlobalInvocationX => return None,
    };
    Some(AluInst {
        dst,
        kind,
        srcs,
        nsrcs,
    })
}

fn lower_op(op: GraphicsOp) -> Option<Lowered> {
    use GraphicsOp::*;
    Some(match op {
        Move { dst, src } if is_work_reg(dst) && is_work_reg(src) => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::Move,
            srcs: [Src::Reg(src), Src::Reg(0), Src::Reg(0)],
            nsrcs: 1,
        }),
        Push { dst, word } if is_work_reg(dst) && word < 64 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::Move,
            srcs: [Src::Push(word), Src::Reg(0), Src::Reg(0)],
            nsrcs: 1,
        }),
        Literal { dst, bits } if is_work_reg(dst) => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::Move,
            srcs: [Src::Lit(bits), Src::Reg(0), Src::Reg(0)],
            nsrcs: 1,
        }),
        Tint { lane, word } if lane < 4 && word < 64 => Lowered::Alu(AluInst {
            dst: lane,
            kind: AluKind::FMul,
            srcs: [Src::Reg(lane), Src::Push(word), Src::Reg(0)],
            nsrcs: 2,
        }),
        Viewport(axis) if axis < 3 => Lowered::Alu(AluInst {
            dst: axis,
            kind: AluKind::Fma,
            srcs: [Src::Reg(axis), Src::Push(2 * axis), Src::Push(2 * axis + 1)],
            nsrcs: 3,
        }),
        FmaPair { dst, src, pair } if is_work_reg(dst) && is_work_reg(src) && pair < 32 => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::Fma,
                srcs: [Src::Reg(src), Src::Push(2 * pair), Src::Push(2 * pair + 1)],
                nsrcs: 3,
            })
        }
        FmaLiterals { dst, src, mul, add } if is_work_reg(dst) && is_work_reg(src) => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::Fma,
                srcs: [Src::Reg(src), Src::Lit(mul), Src::Lit(add)],
                nsrcs: 3,
            })
        }
        NegativeProduct { dst, inputs }
            if is_work_reg(dst) && inputs.iter().all(|&r| is_work_reg(r)) =>
        {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::FNma,
                srcs: [
                    Src::Reg(inputs[0]),
                    Src::Reg(inputs[1]),
                    Src::Reg(inputs[2]),
                ],
                nsrcs: 3,
            })
        }
        Arithmetic { dst, op } => Lowered::Alu(lower_alu(dst, op, None)?),
        ArithmeticPush { dst, op, src, word } if word < 64 => {
            Lowered::Alu(lower_alu(dst, op, Some((src, Src::Push(word))))?)
        }
        ArithmeticLiteral { dst, op, src, bits } => {
            Lowered::Alu(lower_alu(dst, op, Some((src, Src::Lit(bits))))?)
        }
        Attribute => Lowered::Msg(MsgKind::Attribute(0)),
        AttributeAt(i) if i < 16 => Lowered::Msg(MsgKind::Attribute(i)),
        AttributeInto { index, dst_base }
            if index < 16 && (dst_base <= 12 || (48..=56).contains(&dst_base)) =>
        {
            Lowered::Msg(MsgKind::AttributeInto { index, dst_base })
        }
        VaryingAddress(i) if i < 16 => Lowered::Msg(MsgKind::VaryingAddress(i)),
        StoreVarying => Lowered::Msg(MsgKind::StoreVarying(4)),
        StoreVaryingN(n) if (1..=4).contains(&n) => Lowered::Msg(MsgKind::StoreVarying(n)),
        StoreIdvsPosition => Lowered::Msg(MsgKind::StoreIdvsPosition),
        Interpolate => Lowered::Msg(MsgKind::Interpolate),
        InterpolateClip(s) if s < 3 => Lowered::Msg(MsgKind::InterpolateClip(s)),
        InterpolateFlat(s) if s < 3 => Lowered::Msg(MsgKind::InterpolateFlat(s)),
        PointCoord => Lowered::Msg(MsgKind::PointCoord),
        Sample2D => Lowered::Msg(MsgKind::Sample2D(0)),
        Sample2DAt(i) if i < 2 => Lowered::Msg(MsgKind::Sample2D(i)),
        Sample2DF16 {
            unit,
            dst_pair,
            uv,
            skip,
        } if unit < 2 && dst_pair <= 14 && uv[0] < 16 && uv[1] < 16 => {
            Lowered::Msg(MsgKind::Sample2DF16 {
                unit,
                dst_pair,
                uv,
                skip,
            })
        }
        FMulV2F16Push { dst, src, word } if dst < 16 && src < 16 && word < 64 => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::FMulV2F16,
                srcs: [Src::Reg(src), Src::Push(word), Src::Reg(0)],
                nsrcs: 2,
            })
        }
        FAddV2F16 { dst, a, b } if dst < 16 && a < 16 && b < 16 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::FAddV2F16,
            srcs: [Src::Reg(a), Src::Reg(b), Src::Reg(0)],
            nsrcs: 2,
        }),
        FmaV2F16Literals { dst, src, mul, add } if dst < 16 && src < 16 => {
            if add == 0x8000_8000 {
                Lowered::Alu(AluInst {
                    dst,
                    kind: AluKind::FMulV2F16,
                    srcs: [Src::Reg(src), Src::Lit(mul), Src::Reg(0)],
                    nsrcs: 2,
                })
            } else {
                Lowered::Alu(AluInst {
                    dst,
                    kind: AluKind::FmaV2F16,
                    srcs: [Src::Reg(src), Src::Lit(mul), Src::Lit(add)],
                    nsrcs: 3,
                })
            }
        }
        SampleDepth => Lowered::Msg(MsgKind::SampleDepth),
        AlphaTest => Lowered::Msg(MsgKind::AlphaTest),
        AlphaTestF16 { src, hi } if src < 16 => Lowered::Msg(MsgKind::AlphaTestF16 { src, hi }),
        Blend => Lowered::Msg(MsgKind::Blend(0)),
        BlendTarget(s) if s < 8 => Lowered::Msg(MsgKind::Blend(s)),
        BlendTargetF16(s) if s < 8 => Lowered::Msg(MsgKind::BlendF16(s)),
        _ => return None,
    })
}

struct Block {
    alu: Vec<AluInst>,
    tail: Option<MsgKind>,
    live_out: u64,
}

fn can_fold_src_into(inst: &AluInst, replacement: Src) -> bool {
    if !inst.kind.accepts_fau() {
        return false;
    }
    // Single FAU source per instruction: check compatibility with any existing Push/Lit.
    let mut existing_push_pair: Option<u8> = None;
    let mut existing_lits = [0u32; 2];
    let mut lit_count = 0usize;
    for &s in inst.srcs() {
        match s {
            Src::Push(w) => {
                let p = w / 2;
                if existing_push_pair.is_some_and(|e| e != p) {
                    return false;
                }
                existing_push_pair = Some(p);
            }
            Src::Lit(b) => {
                if !existing_lits[..lit_count].contains(&b) {
                    if lit_count >= 2 {
                        return false;
                    }
                    existing_lits[lit_count] = b;
                    lit_count += 1;
                }
            }
            Src::Reg(_) => {}
        }
    }
    match replacement {
        Src::Push(w) => lit_count == 0 && existing_push_pair.is_none_or(|p| p == w / 2),
        Src::Lit(b) => {
            existing_push_pair.is_none()
                && (existing_lits[..lit_count].contains(&b) || lit_count < 2)
        }
        Src::Reg(_) => true,
    }
}

/// Peephole-optimize a single basic block of ALU instructions without altering
/// any live-out register values.
fn peephole_block(ops: &mut Vec<AluInst>, live_out: u64) {
    // 1. Remove trivial self-moves.
    ops.retain(|inst| !(inst.kind == AluKind::Move && inst.srcs[0] == Src::Reg(inst.dst)));

    // 2. Fold single-use Push/Lit moves directly into consumer ALU instructions.
    let mut i = 0;
    while i < ops.len() {
        if ops[i].kind == AluKind::Move && !matches!(ops[i].srcs[0], Src::Reg(_)) {
            let reg = ops[i].dst;
            let val = ops[i].srcs[0];
            let mut consumer: Option<usize> = None;
            let mut multiple = false;
            let mut overwritten = false;
            for (j, next) in ops.iter().enumerate().skip(i + 1) {
                if next.reg_mask() & (1 << reg) != 0 {
                    if consumer.is_some() {
                        multiple = true;
                        break;
                    }
                    consumer = Some(j);
                }
                if next.dst == reg {
                    overwritten = true;
                    break;
                }
            }
            if !multiple
                && (overwritten || (live_out & (1 << reg)) == 0)
                && let Some(j) = consumer
                && can_fold_src_into(&ops[j], val)
            {
                for s in ops[j].srcs_mut() {
                    if *s == Src::Reg(reg) {
                        *s = val;
                    }
                }
                ops.remove(i);
                continue;
            }
        }
        i += 1;
    }

    // 3. Dead-move coalescing: if `k` writes `t` and a later `m` is `Move(d <- t)`
    // with no intervening read/write of `d` or `t`, and `t` is dead after `m`,
    // retarget `k` directly to `d` and delete `m`.
    let mut changed = true;
    while changed {
        changed = false;
        let n = ops.len();
        if n == 0 {
            break;
        }
        // Compute live_after[idx] backwards.
        let mut live_after = vec![0u64; n];
        let mut live = live_out;
        for idx in (0..n).rev() {
            live_after[idx] = live;
            live = (live & !(1 << ops[idx].dst)) | ops[idx].reg_mask();
        }
        for m in 1..n {
            if ops[m].kind != AluKind::Move {
                continue;
            }
            let Src::Reg(t) = ops[m].srcs[0] else {
                continue;
            };
            let d = ops[m].dst;
            if t == d || (live_after[m] & (1 << t)) != 0 {
                continue;
            }
            // Find the immediately preceding writer `k` of `t`, ensuring neither
            // `t` nor `d` is read or written strictly between `k` and `m`.
            let mut producer = None;
            let mut ok = true;
            for k in (0..m).rev() {
                if ops[k].dst == t {
                    // `k` itself may read `d` (fine, reads happen before write).
                    producer = Some(k);
                    break;
                }
                if ops[k].dst == d || (ops[k].reg_mask() & ((1 << t) | (1 << d))) != 0 {
                    ok = false;
                    break;
                }
            }
            if ok && let Some(k) = producer {
                ops[k].dst = d;
                ops.remove(m);
                changed = true;
                break;
            }
        }
    }

    // 4. Prune dead ALU instructions.
    let mut live = live_out;
    let mut keep = vec![false; ops.len()];
    for i in (0..ops.len()).rev() {
        if (live & (1 << ops[i].dst)) != 0 {
            keep[i] = true;
            live = (live & !(1 << ops[i].dst)) | ops[i].reg_mask();
        }
    }
    let mut idx = 0;
    ops.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

// ---------------------------------------------------------------------------
// Bifrost v7 Clause-Level Constant & Tuple Representation
// ---------------------------------------------------------------------------

/// Maps embedded constant index `0..6` to its FAU upper nibble (`disassemble.c`).
const CONST_FAU_BASE: [u8; 6] = [0x40, 0x50, 0x60, 0x70, 0x20, 0x30];

/// Max 64-bit embedded constant slots per clause length `1..=8`.
/// Monotonically capped at 5 for `n >= 5` so stopping a clause at any length
/// never exceeds format capacity.
fn max_const_slots(n_tuples: usize) -> usize {
    match n_tuples {
        1 | 2 => 2,
        3 => 3,
        4 => 4,
        5..=8 => 5,
        _ => 0,
    }
}

fn ec0_packed(n_tuples: usize) -> bool {
    matches!(n_tuples, 3 | 5 | 6 | 8)
}

#[derive(Clone, Debug, Default)]
struct ConstPool {
    slots: Vec<(u32, Option<u32>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FauUse {
    None,
    Zero,
    Uniform(u8),      // pair index 0..32 -> FAU 0x80 + pair
    ConstSlot(usize), // slot index in ConstPool
    Special(u8),      // e.g. 0 (LD_VAR), 5 (ATEST), 8+slot (BLEND)
}

impl ConstPool {
    /// Allocate 1 or 2 FP32 literals into a single 64-bit constant slot.
    /// Returns `(slot_index, lane_of_a, lane_of_b)` where lane is `4` (lo) or `5` (hi).
    fn try_alloc(&mut self, a: u32, b: Option<u32>, limit: usize) -> Option<(usize, u32, u32)> {
        if let Some(b) = b {
            if a == b {
                let (slot, lane, _) = self.try_alloc(a, None, limit)?;
                return Some((slot, lane, lane));
            }
            // Existing slot containing both a and b?
            for (i, &(lo, hi)) in self.slots.iter().enumerate() {
                if hi == Some(b) && lo == a {
                    return Some((i, 4, 5));
                }
                if hi == Some(a) && lo == b {
                    return Some((i, 5, 4));
                }
            }
            // Half-full slot containing a or b?
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if slot.1.is_none() {
                    if slot.0 == a {
                        slot.1 = Some(b);
                        return Some((i, 4, 5));
                    }
                    if slot.0 == b {
                        slot.1 = Some(a);
                        return Some((i, 5, 4));
                    }
                }
            }
            if self.slots.len() >= limit {
                return None;
            }
            let idx = self.slots.len();
            self.slots.push((a, Some(b)));
            Some((idx, 4, 5))
        } else {
            for (i, &(lo, hi)) in self.slots.iter().enumerate() {
                if lo == a {
                    return Some((i, 4, 4));
                }
                if hi == Some(a) {
                    return Some((i, 5, 5));
                }
            }
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if slot.1.is_none() {
                    slot.1 = Some(a);
                    return Some((i, 5, 5));
                }
            }
            if self.slots.len() >= limit {
                return None;
            }
            let idx = self.slots.len();
            self.slots.push((a, None));
            Some((idx, 4, 4))
        }
    }

    /// Finalize 64-bit constant words and resolve format-12 `m1` modifiers.
    /// Returns `(words, count, slot_remap)` where `slot_remap[old]` is the
    /// final constant index to encode into `CONST_FAU_BASE[...]`.
    fn finalize(&self, n_tuples: usize) -> ([u64; 6], usize, [usize; 6]) {
        let mut words = [0u64; 6];
        let mut remap = [0, 1, 2, 3, 4, 5];
        let count = self.slots.len();
        for (i, &(lo, hi)) in self.slots.iter().enumerate() {
            words[i] = u64::from(lo) | (u64::from(hi.unwrap_or(0)) << 32);
        }
        let start = usize::from(ec0_packed(n_tuples));
        let mut i = start;
        while i < count {
            let last = i + 1 == count;
            let a1 = words[i] >> 60;
            let b1 = words[i + 1] >> 60;
            let m1 = (16 + a1 - b1) & 0xf;
            if (1..8).contains(&m1) {
                if last {
                    words[i + 1] |= words[i] & 0xf000_0000_0000_0000;
                } else {
                    words.swap(i, i + 1);
                    remap.swap(i, i + 1);
                }
            }
            i += 2;
        }
        // Build inverse mapping: old_slot -> new_slot.
        let mut inv = [0usize; 6];
        for (new_idx, &old_idx) in remap.iter().enumerate() {
            inv[old_idx] = new_idx;
        }
        (words, count, inv)
    }
}

/// Physical source resolved for an FMA or ADD operand before final register-port numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedSrc {
    Reg(u8),
    /// Fixed selector: 3 (`T` or FMA zero), 4 (`FAU.lo`), 5 (`FAU.hi`), 6 (`T0`), 7 (`T1`).
    Sel(u32),
}

#[derive(Clone, Copy, Debug)]
enum SlotOp {
    Alu {
        kind: AluKind,
        srcs: [ResolvedSrc; 3],
        nsrcs: u8,
    },
    Msg(MsgKind, [ResolvedSrc; 3]),
}

#[derive(Clone, Copy, Debug)]
struct ScheduledTuple {
    fma: Option<SlotOp>,
    add: Option<SlotOp>,
    fau: FauUse,
    /// Logical destination registers written by `[FMA, ADD]` (used for `T0`/`T1`).
    logical_wr: [Option<u8>; 2],
    /// Physical register writes committed by `[FMA, ADD]` (may be `None` when elided!).
    phys_wr: [Option<u8>; 2],
    /// Original ALU index in the block (for undo / dead-write elision).
    alu_ids: [Option<usize>; 2],
}

type ResolvedPair = (
    FauUse,
    ConstPool,
    Option<[ResolvedSrc; 3]>,
    Option<[ResolvedSrc; 3]>,
);

/// Resolve FAU/literal sources for `(fma, add)` into a single shared `FauUse`,
/// mutating a cloned `ConstPool` only on success.
fn resolve_fau_and_srcs(
    fma: Option<&AluInst>,
    add: Option<&AluInst>,
    consts: &ConstPool,
    const_limit: usize,
) -> Option<ResolvedPair> {
    let mut push_pair: Option<u8> = None;
    let mut lits = [0u32; 2];
    let mut n_lits = 0usize;

    let mut inspect = |inst: &AluInst| -> Option<()> {
        for &s in inst.srcs() {
            match s {
                Src::Push(w) => {
                    let p = w / 2;
                    if push_pair.is_some_and(|e| e != p) || n_lits != 0 {
                        return None;
                    }
                    push_pair = Some(p);
                }
                Src::Lit(bits) => {
                    if push_pair.is_some() {
                        return None;
                    }
                    if !lits[..n_lits].contains(&bits) {
                        if n_lits >= 2 {
                            return None;
                        }
                        lits[n_lits] = bits;
                        n_lits += 1;
                    }
                }
                Src::Reg(_) => {}
            }
        }
        Some(())
    };

    if let Some(f) = fma {
        inspect(f)?;
    }
    if let Some(a) = add {
        inspect(a)?;
    }

    let mut next_consts = consts.clone();
    let (fau, lit_sels) = if let Some(pair) = push_pair {
        (FauUse::Uniform(pair), [0u32; 2])
    } else if n_lits == 1 && lits[0] == 0 {
        // 0.0 / 0x0000_0000 is free via FAU zero (`0x00`, sel 4).
        (FauUse::Zero, [4, 4])
    } else if n_lits > 0 {
        let b = (n_lits == 2).then_some(lits[1]);
        let (slot, sa, sb) = next_consts.try_alloc(lits[0], b, const_limit)?;
        (FauUse::ConstSlot(slot), [sa, sb])
    } else {
        (FauUse::None, [0u32; 2])
    };

    let map_inst = |inst: &AluInst| -> [ResolvedSrc; 3] {
        let mut out = [ResolvedSrc::Reg(0); 3];
        for (idx, &s) in inst.srcs().iter().enumerate() {
            out[idx] = match s {
                Src::Reg(r) => ResolvedSrc::Reg(r),
                Src::Push(w) => ResolvedSrc::Sel(4 + u32::from(w & 1)),
                Src::Lit(bits) => {
                    if bits == lits[0] {
                        ResolvedSrc::Sel(lit_sels[0])
                    } else {
                        ResolvedSrc::Sel(lit_sels[1])
                    }
                }
            };
        }
        out
    };

    Some((fau, next_consts, fma.map(map_inst), add.map(map_inst)))
}

/// Apply cross-tuple `T0`/`T1` passthrough substitution for registers produced
/// by the immediately preceding tuple in the same clause.
fn apply_prev_passthrough(
    srcs: &mut [ResolvedSrc],
    prev_logical: [Option<u8>; 2],
    forbid_reg: Option<u8>,
) -> bool {
    for s in srcs.iter_mut() {
        if let ResolvedSrc::Reg(r) = *s {
            // Check ADD (T1 = 7) first, then FMA (T0 = 6).
            if prev_logical[1] == Some(r) {
                if forbid_reg == Some(r) {
                    return false;
                }
                *s = ResolvedSrc::Sel(7);
            } else if prev_logical[0] == Some(r) {
                if forbid_reg == Some(r) {
                    return false;
                }
                *s = ResolvedSrc::Sel(6);
            }
        }
    }
    true
}

/// Check and encode the 35-bit register block + 23-bit FMA + 20-bit ADD into a
/// 78-bit Bifrost v7 tuple. Returns `None` if read/write port constraints cannot
/// be satisfied.
fn pack_tuple_bits(
    tuple: &ScheduledTuple,
    prev_phys: [Option<u8>; 2],
    first: bool,
    fau_byte: u8,
) -> Option<u128> {
    // Last-tuple writes (encoded in `first == true`) cannot write both FMA and ADD.
    if first && prev_phys[0].is_some() && prev_phys[1].is_some() {
        return None;
    }

    // Collect distinct register reads, partitioning into:
    // - `must_01`: FMA src0/src1 (hardware mask 0xfb forbids port 2!)
    // - `any_port`: FMA src2 and all ADD sources (may use port 0, 1, or 2)
    let mut must_01 = [0u8; 3];
    let mut n01 = 0usize;
    let mut any_port = [0u8; 5];
    let mut nany = 0usize;

    let mut push_01 = |r: u8| -> Option<()> {
        if !must_01[..n01].contains(&r) {
            if n01 >= 2 {
                return None;
            }
            must_01[n01] = r;
            n01 += 1;
        }
        Some(())
    };
    let mut push_any = |r: u8| {
        if !any_port[..nany].contains(&r) {
            any_port[nany] = r;
            nany += 1;
        }
    };

    if let Some(SlotOp::Alu { srcs, nsrcs, .. }) = tuple.fma {
        for (i, &s) in srcs[..usize::from(nsrcs)].iter().enumerate() {
            if let ResolvedSrc::Reg(r) = s {
                if i < 2 {
                    push_01(r)?;
                } else {
                    push_any(r);
                }
            }
        }
    }
    if let Some(add) = tuple.add {
        let slice = match add {
            SlotOp::Alu {
                ref srcs, nsrcs, ..
            } => &srcs[..usize::from(nsrcs)],
            SlotOp::Msg(msg, ref srcs) => match msg {
                MsgKind::Attribute(_)
                | MsgKind::AttributeInto { .. }
                | MsgKind::VaryingAddress(_) => &srcs[..2],
                MsgKind::StoreVarying(_) | MsgKind::StoreIdvsPosition => &srcs[..3],
                MsgKind::Sample2D(_)
                | MsgKind::Sample2DF16 { .. }
                | MsgKind::SampleDepth
                | MsgKind::AlphaTest
                | MsgKind::AlphaTestF16 { .. } => &srcs[..2],
                MsgKind::Blend(_) | MsgKind::BlendF16(_) => &srcs[..1],
                MsgKind::Interpolate
                | MsgKind::InterpolateClip(_)
                | MsgKind::InterpolateFlat(_)
                | MsgKind::PointCoord => &srcs[..0],
            },
        };
        for &s in slice {
            if let ResolvedSrc::Reg(r) = s {
                push_any(r);
            }
        }
    }

    // Build final `reads[0..nreads]` where `reads[0..min(2)]` hold all `must_01`
    // registers, and `reads[2]` (if present) is strictly from `any_port \ must_01`.
    let mut reads = [0u8; 3];
    let mut nreads = 0usize;
    for &r in &must_01[..n01] {
        reads[nreads] = r;
        nreads += 1;
    }
    for &r in &any_port[..nany] {
        if !reads[..nreads].contains(&r) {
            if nreads >= 3 {
                return None;
            }
            reads[nreads] = r;
            nreads += 1;
        }
    }

    // Cannot use port 2 for reading when prev wrote BOTH FMA and ADD.
    if nreads == 3 && prev_phys[0].is_some() && prev_phys[1].is_some() {
        return None;
    }

    // If `!first`, `nreads == 3`, and `prev_phys` has 1 write `w`, Bifrost forbids
    // `r2 == r3`. If `reads[2] == w`, try swapping `reads[2]` with `reads[0]` or
    // `reads[1]` if the swapped reg isn't in `must_01`.
    if !first && nreads == 3 {
        let single_w = match prev_phys {
            [Some(w), None] | [None, Some(w)] => Some(w),
            _ => None,
        };
        if let Some(w) = single_w
            && reads[2] == w
        {
            if !must_01[..n01].contains(&reads[0]) {
                reads.swap(0, 2);
            } else if !must_01[..n01].contains(&reads[1]) {
                reads.swap(1, 2);
            } else {
                return None;
            }
        }
    }

    // Bifrost requires `slot[0] < slot[1]` when both are enabled (for the 63-x trick).
    if nreads >= 2 && reads[1] < reads[0] {
        reads.swap(0, 1);
    }

    // Compute 4-bit `ctrl`, `r2`, `r3` matching `bi_pack_registers` in Mesa 26.2.8.
    let (ctrl, r2, r3): (u128, u8, u8) = match (first, nreads == 3, prev_phys) {
        (true, false, [None, None]) => (8, 0, 0), // IDLE_1 = 16 -> ctrl=8
        (true, true, [None, None]) => (12, reads[2], reads[2]), // R_I = 20 -> ctrl=12
        (true, false, [Some(f), None]) => (9, f, f), // I_W_FMA = 17 -> ctrl=9
        (true, false, [None, Some(a)]) => (13, a, a), // I_W_ADD = 21 -> ctrl=13
        (true, true, [Some(f), None]) => (3, reads[2], f), // R_W_FMA = 3 -> ctrl=3
        (true, true, [None, Some(a)]) => (6, reads[2], a), // R_W_ADD = 6 -> ctrl=6
        (false, false, [None, None]) => (11, 0, 0), // IDLE = 27 -> ctrl=11
        (false, true, [None, None]) => (4, reads[2], reads[2]), // R_I = 20 -> ctrl=4
        (false, false, [Some(f), None]) => (1, f, f), // I_W_FMA = 17 -> ctrl=1
        (false, false, [None, Some(a)]) => (5, a, a), // I_W_ADD = 21 -> ctrl=5
        (false, true, [Some(f), None]) if reads[2] != f => (3, reads[2], f),
        (false, true, [None, Some(a)]) if reads[2] != a => (6, reads[2], a),
        (false, false, [Some(f), Some(a)]) if f != a => (15, f, a), // W_W_ADD = 15 -> ctrl=15
        _ => return None,
    };

    // Pack ports 0/1 with the 63-x inversion for high registers (`r32..r63`).
    let port01 = if nreads >= 2 {
        let (mut p0, mut p1) = (reads[0], reads[1]);
        if p0 > 31 {
            p0 = 63 - p0;
            p1 = 63 - p1;
        }
        (u128::from(p0) << 20) | (u128::from(p1) << 25) | (ctrl << 31)
    } else if nreads == 1 {
        let p0 = reads[0];
        let r0 = u128::from(p0 & 31);
        let r1 = (ctrl << 2) | u128::from(p0 >> 5);
        (r0 << 20) | (r1 << 25)
    } else {
        let r1 = (ctrl << 2) | 2;
        r1 << 25
    };

    let reg_block = u128::from(fau_byte) | (u128::from(r3) << 8) | (u128::from(r2) << 14) | port01;

    let sel_of = |s: ResolvedSrc| -> u32 {
        match s {
            ResolvedSrc::Sel(v) => v,
            ResolvedSrc::Reg(r) => reads[..nreads]
                .iter()
                .position(|&x| x == r)
                .expect("read register must be assigned a port")
                as u32,
        }
    };

    // Encode 23-bit FMA slot.
    let fma_bits: u32 = match tuple.fma {
        None => FMA_NOP,
        Some(SlotOp::Alu { kind, srcs, nsrcs }) => {
            let s0 = sel_of(srcs[0]);
            let s1 = if nsrcs > 1 { sel_of(srcs[1]) } else { 0 };
            let s2 = if nsrcs > 2 { sel_of(srcs[2]) } else { 0 };
            match kind {
                AluKind::Fma => s0 | (s1 << 3) | (s2 << 6),
                AluKind::FNma => s0 | (s1 << 3) | (s2 << 6) | (1 << 17),
                AluKind::FMul => 0x040000 | (3 << 6) | s0 | (s1 << 3),
                AluKind::FmaV2F16 => {
                    0x400000 | (2 << 9) | (2 << 11) | (2 << 19) | s0 | (s1 << 3) | (s2 << 6)
                }
                AluKind::FMulV2F16 => {
                    0x400000
                        | (2 << 9)
                        | (2 << 11)
                        | (2 << 19)
                        | (1 << 18)
                        | (3 << 6)
                        | s0
                        | (s1 << 3)
                }
                AluKind::FAdd => 0x2c0000 | s0 | (s1 << 3),
                AluKind::FSub => 0x2c0100 | s0 | (s1 << 3),
                AluKind::FAddV2F16 => 0x6c0000 | (2 << 9) | (2 << 11) | s0 | (s1 << 3),
                AluKind::Move => 0x701968 | s0,
                AluKind::IMul => 0x73c0c0 | s0 | (s1 << 3),
                AluKind::Bitwise(bw) => match bw {
                    Bitwise::AShr => 0x335018 | s0 | (s1 << 6),
                    Bitwise::Shl => 0x317000 | s0 | (3 << 3) | (s1 << 6),
                    Bitwise::Shr => 0x307000 | s0 | (3 << 3) | (s1 << 6),
                    Bitwise::And => 0x319000 | s0 | (s1 << 3) | (3 << 6),
                    Bitwise::Or => 0x317000 | s0 | (s1 << 3) | (3 << 6),
                    Bitwise::Xor => 0x325000 | s0 | (s1 << 3) | (3 << 6),
                },
                _ => return None,
            }
        }
        Some(SlotOp::Msg(..)) => return None,
    };

    // Encode 20-bit ADD slot.
    let add_bits: u32 = match tuple.add {
        None => ADD_NOP,
        Some(SlotOp::Alu { kind, srcs, nsrcs }) => {
            let s0 = sel_of(srcs[0]);
            let s1 = if nsrcs > 1 { sel_of(srcs[1]) } else { 0 };
            match kind {
                AluKind::FAdd => 0x20000 | s0 | (s1 << 3),
                AluKind::FSub => 0x20100 | s0 | (s1 << 3),
                AluKind::FAddV2F16 => 0xa0000 | (2 << 9) | (2 << 11) | s0 | (s1 << 3),
                AluKind::Move => 0x3d968 | s0,
                AluKind::FMax => s0 | (s1 << 3),
                AluKind::FMin => 0x10000 | s0 | (s1 << 3),
                AluKind::IAdd => 0xbc600 | s0 | (s1 << 3),
                AluKind::ISub => 0xbd600 | s0 | (s1 << 3),
                AluKind::Floor => 0x3ec28 | s0,
                AluKind::RoundEven => 0x3e828 | s0,
                AluKind::Reciprocal => 0x66000 | s0,
                AluKind::ReciprocalSqrt => 0x66100 | s0,
                AluKind::SinTable => 0x67a80 | s0,
                AluKind::CosTable => 0x67a88 | s0,
                AluKind::IntegerToFloat { signed } => (if signed { 0x3cbc0 } else { 0x3cbc8 }) | s0,
                _ => return None,
            }
        }
        Some(SlotOp::Msg(msg, srcs)) => match msg {
            MsgKind::Attribute(idx) | MsgKind::AttributeInto { index: idx, .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x43800 | s0 | (s1 << 3) | (u32::from(idx) << 6)
            }
            MsgKind::VaryingAddress(idx) => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0xc0800 | s0 | (s1 << 3) | (u32::from(idx) << 6)
            }
            MsgKind::StoreVarying(n) => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let s2 = sel_of(srcs[2]);
                0xc9800 | s0 | (s1 << 3) | (s2 << 6) | (u32::from(n - 1) << 9)
            }
            MsgKind::StoreIdvsPosition => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let s2 = sel_of(srcs[2]);
                0xc9800 | s0 | (s1 << 3) | (s2 << 6) | (3 << 9)
            }
            MsgKind::Interpolate => 0x50304,
            MsgKind::InterpolateClip(slot) => 0x50304 | (u32::from(slot) << 3),
            MsgKind::InterpolateFlat(slot) => 0x53b03 | (u32::from(slot) << 3),
            MsgKind::PointCoord => 0x528a4,
            MsgKind::Sample2D(idx) => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x58000 | s0 | (s1 << 3) | (u32::from(idx) << 6) | (u32::from(idx) << 10)
            }
            MsgKind::Sample2DF16 { unit, skip, .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0xd8000
                    | s0
                    | (s1 << 3)
                    | (u32::from(unit) << 6)
                    | (u32::from(skip) << 9)
                    | (u32::from(unit) << 10)
            }
            MsgKind::SampleDepth => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x5a040 | s0 | (s1 << 3)
            }
            MsgKind::AlphaTest => {
                let s0 = sel_of(srcs[0]); // r60 coverage
                let s1 = sel_of(srcs[1]); // r3 alpha (or T0/T1)
                0xc8f40 | s0 | (s1 << 3)
            }
            MsgKind::AlphaTestF16 { hi, .. } => {
                let s0 = sel_of(srcs[0]); // r60 coverage
                let s1 = sel_of(srcs[1]); // FP16 reg (or T0/T1)
                let widen = if hi { 3u32 } else { 2u32 };
                0xc8f00 | (widen << 6) | s0 | (s1 << 3)
            }
            MsgKind::Blend(_) | MsgKind::BlendF16(_) => {
                let s0 = sel_of(srcs[0]); // r60 coverage
                0xca960 | s0
            }
        },
    };

    Some(reg_block | (u128::from(fma_bits) << 35) | (u128::from(add_bits) << 58))
}

// ---------------------------------------------------------------------------
// Bifrost v7 Exact 1..=8-Tuple Format Packer (`bifrost.h` / `bi_pack.c`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Sub {
    Lit(u8),
    Upper(usize),
    Upper23,
    Upper56,
    Tuple(usize),
    Header,
    Const,
    M,
    Z,
    Res,
}

#[derive(Clone, Copy)]
struct FormatDesc {
    format: u8,
    t1: Sub,
    t2: Sub,
    t3: Sub,
    s0_s3: Sub,
    s4: Sub,
    s5_s6: Sub,
    s7: Sub,
}

const FORMATS: [FormatDesc; 14] = {
    use Sub::*;
    [
        FormatDesc {
            format: 0,
            t1: Lit(0),
            t2: Lit(5),
            t3: Upper(0),
            s0_s3: Tuple(0),
            s4: Tuple(0),
            s5_s6: Header,
            s7: Header,
        },
        FormatDesc {
            format: 0,
            t1: Z,
            t2: Lit(1),
            t3: Upper(0),
            s0_s3: Tuple(0),
            s4: Tuple(0),
            s5_s6: Header,
            s7: Header,
        },
        FormatDesc {
            format: 1,
            t1: Z,
            t2: Lit(0),
            t3: Lit(3),
            s0_s3: Tuple(1),
            s4: Tuple(1),
            s5_s6: Res,
            s7: Upper(1),
        },
        FormatDesc {
            format: 2,
            t1: Lit(0),
            t2: Lit(4),
            t3: Upper(1),
            s0_s3: Tuple(1),
            s4: Tuple(1),
            s5_s6: Tuple(2),
            s7: Tuple(2),
        },
        FormatDesc {
            format: 3,
            t1: Z,
            t2: Lit(0),
            t3: Lit(4),
            s0_s3: Const,
            s4: M,
            s5_s6: Tuple(2),
            s7: Upper(2),
        },
        FormatDesc {
            format: 4,
            t1: Lit(0),
            t2: Lit(0),
            t3: Lit(1),
            s0_s3: Tuple(3),
            s4: Tuple(3),
            s5_s6: Tuple(2),
            s7: Upper23,
        },
        FormatDesc {
            format: 4,
            t1: Z,
            t2: Lit(0),
            t3: Lit(5),
            s0_s3: Tuple(3),
            s4: Tuple(3),
            s5_s6: Tuple(2),
            s7: Upper23,
        },
        FormatDesc {
            format: 5,
            t1: Lit(2),
            t2: Upper(3),
            t3: Upper(2),
            s0_s3: Tuple(3),
            s4: Tuple(3),
            s5_s6: Tuple(2),
            s7: Const,
        },
        FormatDesc {
            format: 6,
            t1: Z,
            t2: Lit(2),
            t3: Upper(4),
            s0_s3: Tuple(4),
            s4: Tuple(4),
            s5_s6: Const,
            s7: Const,
        },
        FormatDesc {
            format: 7,
            t1: Lit(1),
            t2: Lit(4),
            t3: Upper(4),
            s0_s3: Tuple(4),
            s4: Tuple(4),
            s5_s6: Tuple(5),
            s7: Tuple(5),
        },
        FormatDesc {
            format: 8,
            t1: Z,
            t2: Lit(0),
            t3: Lit(6),
            s0_s3: Const,
            s4: M,
            s5_s6: Tuple(5),
            s7: Upper(5),
        },
        FormatDesc {
            format: 9,
            t1: Z,
            t2: Lit(0),
            t3: Lit(7),
            s0_s3: Tuple(6),
            s4: Tuple(6),
            s5_s6: Tuple(5),
            s7: Upper56,
        },
        FormatDesc {
            format: 10,
            t1: Lit(3),
            t2: Upper(6),
            t3: Upper(5),
            s0_s3: Tuple(6),
            s4: Tuple(6),
            s5_s6: Tuple(5),
            s7: Const,
        },
        FormatDesc {
            format: 11,
            t1: Z,
            t2: Lit(3),
            t3: Upper(7),
            s0_s3: Tuple(7),
            s4: Tuple(7),
            s5_s6: Const,
            s7: Const,
        },
    ]
};

const FORMAT_INDICES: [&[usize]; 8] = [
    &[1],
    &[0, 2],
    &[0, 3, 4],
    &[0, 3, 6],
    &[0, 3, 7, 8],
    &[0, 3, 5, 9, 10],
    &[0, 3, 5, 9, 11],
    &[0, 3, 5, 9, 12, 13],
];

const CONST_POS: [[u8; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [3, 0, 0],
    [2, 5, 0],
    [4, 8, 0],
    [7, 11, 14],
    [6, 10, 13],
    [9, 12, 0],
];

fn emit_clause_bytes(
    tuples: &[u128],
    header: u64,
    consts: &[u64; 6],
    const_count: usize,
    out: &mut Vec<u8>,
) {
    let n = tuples.len();
    debug_assert!((1..=8).contains(&n));
    let packed_ec0 = ec0_packed(n);
    let effective_consts = if packed_ec0 {
        const_count.max(1)
    } else {
        const_count
    };
    let extra_consts = effective_consts - usize::from(packed_ec0);
    let const_quads = extra_consts.div_ceil(2);
    let z = const_quads == 0;
    let ec0 = consts[0] >> 4;

    let upper = |idx: usize| -> u128 { (tuples[idx] >> 75) & 7 };
    let tag_lu = |sub: Sub| -> u128 {
        match sub {
            Sub::Lit(v) => u128::from(v),
            Sub::Upper(i) => upper(i),
            _ => unreachable!(),
        }
    };
    let sub15 = |sub: Sub, fmt: u8, tuple_word: u32| -> u128 {
        match sub {
            Sub::Header => u128::from((header >> 30) & 0x7fff),
            Sub::M => 0,
            Sub::Const => {
                if fmt == 5 || fmt == 10 {
                    u128::from(ec0 & 0x7fff)
                } else {
                    u128::from((ec0 >> 45) & 0x7fff)
                }
            }
            Sub::Upper23 => (upper(2) << 12) | (upper(3) << 9),
            Sub::Upper56 => (upper(5) << 12) | (upper(6) << 9),
            Sub::Upper(i) => upper(i) << 12,
            Sub::Tuple(i) => (tuples[i] >> (tuple_word * 15)) & 0x7fff,
            _ => unreachable!(),
        }
    };

    for &fidx in FORMAT_INDICES[n - 1] {
        let f = FORMATS[fidx];
        let t1 = match f.t1 {
            Sub::Z => u128::from(z),
            Sub::Lit(v) => u128::from(v),
            _ => unreachable!(),
        };
        let sync = tag_lu(f.t3) | (tag_lu(f.t2) << 3) | (t1 << 6);
        let s0_s3: u128 = match f.s0_s3 {
            Sub::Const => u128::from(ec0 & ((1u64 << 60) - 1)),
            Sub::Tuple(i) => tuples[i] & ((1u128 << 60) - 1),
            _ => unreachable!(),
        };
        let s4 = sub15(f.s4, f.format, 4);
        let s5_s6: u128 = match f.s5_s6 {
            Sub::Header => u128::from(header & 0x3fff_ffff),
            Sub::Res => 0,
            Sub::Const => u128::from((ec0 >> 15) & 0x3fff_ffff),
            Sub::Tuple(i) => {
                let shift = if f.format == 2 || f.format == 7 {
                    0
                } else {
                    45
                };
                (tuples[i] >> shift) & 0x3fff_ffff
            }
            _ => unreachable!(),
        };
        let s7 = sub15(f.s7, f.format, 2);

        let word = sync | (s0_s3 << 8) | (s4 << 68) | (s5_s6 << 83) | (s7 << 113);
        out.extend_from_slice(&word.to_le_bytes());
    }

    for (q, &cpos) in CONST_POS[n - 1].iter().enumerate().take(const_quads) {
        let base = (q << 1) + usize::from(packed_ec0);
        let more = q + 1 < const_quads;
        let tag: u128 = if more { 0b0011 } else { 0b0111 };
        let pos = u128::from(cpos);
        let imm1 = u128::from(consts[base] >> 4);
        let imm2 = u128::from(consts[base + 1] >> 4);
        let quad = pos | (tag << 4) | (imm1 << 8) | (imm2 << 68);
        out.extend_from_slice(&quad.to_le_bytes());
    }
}

// ---------------------------------------------------------------------------
// Dependency-DAG Block Scheduler
// ---------------------------------------------------------------------------

struct Clause {
    tuples: Vec<ScheduledTuple>,
    consts: ConstPool,
    msg: Option<MsgKind>,
    /// Work registers (`r0..r15`, `r48..r60`) read synchronously by any tuple in this clause.
    sync_reads: u64,
    /// Work registers (`r0..r15`, `r48..r60`) written synchronously by any tuple in this clause.
    sync_writes: u64,
}

impl Clause {
    fn new() -> Self {
        Self {
            tuples: Vec::with_capacity(8),
            consts: ConstPool::default(),
            msg: None,
            sync_reads: 0,
            sync_writes: 0,
        }
    }
}

fn build_msg_tuple(msg: MsgKind, prev_logical: [Option<u8>; 2]) -> Option<ScheduledTuple> {
    let (mut srcs, fau) = match msg {
        MsgKind::Attribute(_) | MsgKind::AttributeInto { .. } | MsgKind::VaryingAddress(_) => (
            [
                ResolvedSrc::Reg(61),
                ResolvedSrc::Reg(62),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        MsgKind::StoreVarying(_) => (
            [
                ResolvedSrc::Reg(4),
                ResolvedSrc::Reg(5),
                ResolvedSrc::Reg(6),
            ],
            FauUse::None,
        ),
        MsgKind::StoreIdvsPosition => (
            [
                ResolvedSrc::Reg(58),
                ResolvedSrc::Reg(59),
                ResolvedSrc::Reg(4),
            ],
            FauUse::None,
        ),
        MsgKind::Interpolate
        | MsgKind::InterpolateClip(_)
        | MsgKind::InterpolateFlat(_)
        | MsgKind::PointCoord => ([ResolvedSrc::Reg(0); 3], FauUse::Special(0)),
        MsgKind::Sample2D(_) | MsgKind::SampleDepth => (
            [
                ResolvedSrc::Reg(8),
                ResolvedSrc::Reg(9),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        MsgKind::Sample2DF16 { uv, .. } => (
            [
                ResolvedSrc::Reg(uv[0]),
                ResolvedSrc::Reg(uv[1]),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        MsgKind::AlphaTest => (
            [
                ResolvedSrc::Reg(60),
                ResolvedSrc::Reg(3),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Special(5),
        ),
        MsgKind::AlphaTestF16 { src, .. } => (
            [
                ResolvedSrc::Reg(60),
                ResolvedSrc::Reg(src),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Special(5),
        ),
        MsgKind::Blend(slot) | MsgKind::BlendF16(slot) => (
            [
                ResolvedSrc::Reg(60),
                ResolvedSrc::Reg(0),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Special(8 + slot),
        ),
    };

    let n = match msg {
        MsgKind::Sample2D(_)
        | MsgKind::Sample2DF16 { .. }
        | MsgKind::SampleDepth
        | MsgKind::AlphaTest
        | MsgKind::AlphaTestF16 { .. } => 2,
        _ => 0,
    };
    if n > 0 && !apply_prev_passthrough(&mut srcs[..n], prev_logical, Some(60)) {
        return None;
    }

    let wr = msg.reg_write();
    Some(ScheduledTuple {
        fma: None,
        add: Some(SlotOp::Msg(msg, srcs)),
        fau,
        logical_wr: [None, wr],
        phys_wr: [None, wr],
        alu_ids: [None, None],
    })
}

fn schedule_block(block: &Block, clauses: &mut Vec<Clause>) -> Result<(), Error> {
    let ops = &block.alu;
    let m = ops.len();
    if m == 0 {
        if let Some(msg) = block.tail {
            let mut c = Clause::new();
            let t = build_msg_tuple(msg, [None, None]).ok_or(Error::InvalidJob)?;
            c.tuples.push(t);
            c.msg = Some(msg);
            c.sync_reads = msg.read_mask();
            clauses.push(c);
        }
        return Ok(());
    }

    // Build exact RAW, WAR, WAW DAG on `ops[0..m]`.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut raw_succs: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut has_waw_succ = vec![false; m];
    let mut in_deg = vec![0u32; m];

    let mut last_write = [None::<usize>; 64];
    let mut readers_since_write: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());

    let mut add_edge = |u: usize, v: usize, is_raw: bool| {
        if is_raw && !raw_succs[u].contains(&v) {
            raw_succs[u].push(v);
        }
        if !succs[u].contains(&v) {
            succs[u].push(v);
            in_deg[v] += 1;
        }
    };

    for (i, inst) in ops.iter().enumerate() {
        let rmask = inst.reg_mask();
        for r in 0..64usize {
            if rmask & (1u64 << r) != 0 {
                if let Some(w) = last_write[r] {
                    add_edge(w, i, true);
                }
                readers_since_write[r].push(i);
            }
        }
        let d = usize::from(inst.dst);
        for &rd in &readers_since_write[d] {
            if rd != i {
                add_edge(rd, i, false);
            }
        }
        if let Some(prev_w) = last_write[d] {
            has_waw_succ[prev_w] = true;
            add_edge(prev_w, i, false);
        }
        last_write[d] = Some(i);
        readers_since_write[d].clear();
    }

    // Backward critical-path heights.
    let mut height = vec![1u32; m];
    for i in (0..m).rev() {
        let mut h = 0;
        for &v in &succs[i] {
            h = h.max(height[v]);
        }
        height[i] = h + 1;
    }

    let mut ready: Vec<usize> = (0..m).filter(|&i| in_deg[i] == 0).collect();
    let mut scheduled = vec![false; m];
    let mut remaining = m;

    let mut cur = Clause::new();
    let mut snap_consts: Option<ConstPool> = None;
    let mut snap_prev_phys: Option<[Option<u8>; 2]> = None;

    // Helper: check if `u`'s register write is dead once only `sole_reader` consumes it.
    let is_dead_beyond = |u: usize, sole_reader: Option<usize>| -> bool {
        let d = ops[u].dst;
        let has_other_raw = raw_succs[u].iter().any(|&v| Some(v) != sole_reader);
        if has_other_raw {
            return false;
        }
        if let Some(sr) = sole_reader
            && ops[sr].dst == d
        {
            return true;
        }
        has_waw_succ[u] || (block.live_out & (1 << d)) == 0
    };

    let try_build_tuple = |fma_id: Option<usize>,
                           add_id: Option<usize>,
                           stage_t: bool,
                           elide_fma: bool,
                           prev_logical: [Option<u8>; 2],
                           prev_phys: [Option<u8>; 2],
                           first: bool,
                           consts: &ConstPool,
                           const_limit: usize|
     -> Option<(ScheduledTuple, ConstPool)> {
        let f_inst = fma_id.map(|i| &ops[i]);
        let a_inst = add_id.map(|i| &ops[i]);
        let (fau, next_consts, f_srcs_opt, a_srcs_opt) =
            resolve_fau_and_srcs(f_inst, a_inst, consts, const_limit)?;

        let f_op = if let (Some(fi), Some(mut fs)) = (f_inst, f_srcs_opt) {
            if !first
                && !apply_prev_passthrough(&mut fs[..usize::from(fi.nsrcs)], prev_logical, None)
            {
                return None;
            }
            Some(SlotOp::Alu {
                kind: fi.kind,
                srcs: fs,
                nsrcs: fi.nsrcs,
            })
        } else {
            None
        };

        let a_op = if let (Some(ai), Some(mut asrcs)) = (a_inst, a_srcs_opt) {
            if stage_t {
                let fdst = f_inst.unwrap().dst;
                let mut t_hits = 0usize;
                for s in &mut asrcs[..usize::from(ai.nsrcs)] {
                    if *s == ResolvedSrc::Reg(fdst) {
                        t_hits += 1;
                        *s = ResolvedSrc::Sel(3);
                    }
                }
                if t_hits != 1 {
                    return None;
                }
            }
            if !first
                && !apply_prev_passthrough(&mut asrcs[..usize::from(ai.nsrcs)], prev_logical, None)
            {
                return None;
            }
            Some(SlotOp::Alu {
                kind: ai.kind,
                srcs: asrcs,
                nsrcs: ai.nsrcs,
            })
        } else {
            None
        };

        let f_dst = f_inst.map(|x| x.dst);
        let a_dst = a_inst.map(|x| x.dst);
        let phys_f = if elide_fma { None } else { f_dst };
        if let (Some(pf), Some(pa)) = (phys_f, a_dst)
            && pf == pa
        {
            return None;
        }

        let tuple = ScheduledTuple {
            fma: f_op,
            add: a_op,
            fau,
            logical_wr: [f_dst, a_dst],
            phys_wr: [phys_f, a_dst],
            alu_ids: [fma_id, add_id],
        };
        // Validate register port / write-slot encodability immediately.
        let dummy_fau = match fau {
            FauUse::None | FauUse::Zero => 0,
            FauUse::Uniform(p) => 0x80 + p,
            FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
            FauUse::Special(v) => v,
        };
        pack_tuple_bits(&tuple, prev_phys, first, dummy_fau)?;
        Some((tuple, next_consts))
    };

    // Undo helper: if closing a clause with 2 physical writes on its last tuple,
    // pop the ADD op back into `ready` so the last tuple writes <= 1 register.
    let undo_last_add = |cur: &mut Clause,
                         snap_consts: &Option<ConstPool>,
                         snap_prev_phys: &Option<[Option<u8>; 2]>,
                         scheduled: &mut [bool],
                         in_deg: &mut [u32],
                         ready: &mut Vec<usize>,
                         remaining: &mut usize| {
        let Some(last) = cur.tuples.last().copied() else {
            return;
        };
        if !(last.phys_wr[0].is_some() && last.phys_wr[1].is_some()) {
            return;
        }
        let add_id = last.alu_ids[1].expect("2-write tuple must have ADD alu id");
        let fma_id = last.alu_ids[0].expect("2-write tuple must have FMA alu id");
        // Re-open add_id.
        scheduled[add_id] = false;
        *remaining += 1;
        for &v in &succs[add_id] {
            if in_deg[v] == 0 {
                ready.retain(|&x| x != v);
            }
            in_deg[v] += 1;
        }
        ready.push(add_id);

        // Restore pre-last constant pool and previous tuple's un-elided physical writes,
        // then re-emit the last tuple with FMA only.
        cur.tuples.pop();
        if let (Some(prev), Some(old_phys)) = (cur.tuples.last_mut(), *snap_prev_phys) {
            prev.phys_wr = old_phys;
        }
        let prev_logical = cur.tuples.last().map_or([None, None], |t| t.logical_wr);
        let prev_phys = cur.tuples.last().map_or([None, None], |t| t.phys_wr);
        let first = cur.tuples.is_empty();
        let base_consts = snap_consts.clone().unwrap_or_default();
        let limit = max_const_slots(cur.tuples.len() + 1);
        let (rebuilt, next_c) = try_build_tuple(
            Some(fma_id),
            None,
            false,
            false,
            prev_logical,
            prev_phys,
            first,
            &base_consts,
            limit,
        )
        .expect("FMA-only fallback of previously accepted tuple must succeed");
        cur.consts = next_c;
        cur.tuples.push(rebuilt);
        // Recompute sync_reads/writes for cur.
        cur.sync_reads = 0;
        cur.sync_writes = 0;
        for t in &cur.tuples {
            for id in t.alu_ids.into_iter().flatten() {
                cur.sync_reads |= ops[id].reg_mask();
                cur.sync_writes |= 1 << ops[id].dst;
            }
        }
    };

    while remaining > 0 {
        let ti = cur.tuples.len();
        if ti == 8 {
            undo_last_add(
                &mut cur,
                &snap_consts,
                &snap_prev_phys,
                &mut scheduled,
                &mut in_deg,
                &mut ready,
                &mut remaining,
            );
            clauses.push(cur);
            cur = Clause::new();
            snap_consts = None;
            snap_prev_phys = None;
            continue;
        }
        let first = ti == 0;
        let prev_logical = cur.tuples.last().map_or([None, None], |t| t.logical_wr);
        let prev_phys = cur.tuples.last().map_or([None, None], |t| t.phys_wr);
        let const_limit = max_const_slots(ti + 1);

        // Score ready candidates: prioritize T0/T1 hits, critical-path height,
        // FMA-only ops, and ops with same-cycle T consumers.
        let score_op = |id: usize| -> (u32, u32, u32) {
            let inst = &ops[id];
            let rmask = inst.reg_mask();
            let prev_hit = u32::from(
                prev_logical[0].is_some_and(|r| rmask & (1 << r) != 0)
                    || prev_logical[1].is_some_and(|r| rmask & (1 << r) != 0),
            );
            let fma_prio = match inst.kind.pipe() {
                Pipe::FmaOnly => 2,
                Pipe::Either => 1,
                Pipe::AddOnly => 0,
            };
            (height[id] * 4 + prev_hit * 3, fma_prio, (m - id) as u32)
        };
        ready.sort_by_key(|&id| std::cmp::Reverse(score_op(id)));

        // Helper: if `prev` wrote a register whose ONLY remaining consumer is this
        // tuple (via T0/T1), we can elide `prev`'s physical write right now!
        let effective_prev_phys =
            |fma_id: Option<usize>, add_id: Option<usize>| -> [Option<u8>; 2] {
                if first {
                    return [None, None];
                }
                let prev = cur.tuples.last().unwrap();
                let mut ep = prev_phys;
                for pipe in 0..2 {
                    if ep[pipe].is_none() {
                        continue;
                    }
                    let Some(prev_alu) = prev.alu_ids[pipe] else {
                        continue;
                    };
                    // Dead if every RAW successor of `prev_alu` is in `{fma_id, add_id}`
                    // and `prev_alu.dst` is overwritten later (or not live-out).
                    let all_consumed_here = raw_succs[prev_alu]
                        .iter()
                        .all(|&v| Some(v) == fma_id || Some(v) == add_id);
                    let overwritten_here = [fma_id, add_id]
                        .into_iter()
                        .flatten()
                        .any(|id| ops[id].dst == ops[prev_alu].dst);
                    if all_consumed_here
                        && (overwritten_here
                            || has_waw_succ[prev_alu]
                            || (block.live_out & (1 << ops[prev_alu].dst)) == 0)
                    {
                        ep[pipe] = None;
                    }
                }
                ep
            };

        // Try building the best valid tuple for slot `ti`.
        let mut chosen: Option<(ScheduledTuple, ConstPool, [Option<u8>; 2])> = None;

        // First try picking an FMA-capable primary from `ready`, then pairing an ADD op.
        for &fma_id in &ready {
            if !ops[fma_id].kind.can_fma() {
                continue;
            }
            let mut best_pair: Option<(ScheduledTuple, ConstPool, [Option<u8>; 2])> = None;

            // 1. Try same-cycle `T` forwarding into an ADD consumer!
            let mut defer_for_stage_t = false;
            for &cand in &raw_succs[fma_id] {
                if scheduled[cand]
                    || in_deg[cand] != 1
                    || !succs[fma_id].contains(&cand)
                    || !ops[cand].kind.allows_stage_t()
                {
                    continue;
                }
                let elide_fma = is_dead_beyond(fma_id, Some(cand));
                let ep = effective_prev_phys(Some(fma_id), Some(cand));
                // On tuple 7 (or when finishing the block without a tail), disallow 2 physical writes.
                let is_last_possible = ti == 7 || (remaining == 2 && block.tail.is_none());
                if is_last_possible && !elide_fma {
                    // Close the clause at 7 tuples if `fma_id + cand` would otherwise
                    // split a same-cycle T pair across a clause boundary!
                    if ti == 7 && cand != fma_id {
                        defer_for_stage_t = true;
                    }
                    continue;
                }
                if let Some((t, nc)) = try_build_tuple(
                    Some(fma_id),
                    Some(cand),
                    true,
                    elide_fma,
                    prev_logical,
                    ep,
                    first,
                    &cur.consts,
                    const_limit,
                ) {
                    best_pair = Some((t, nc, ep));
                    break;
                }
            }
            if defer_for_stage_t && best_pair.is_none() {
                continue;
            }

            // 2. Otherwise try pairing an independent ready ADD op (`AddOnly` preferred).
            if best_pair.is_none() && !(ti == 7 || (remaining == 2 && block.tail.is_none())) {
                let mut add_cands: Vec<usize> = ready
                    .iter()
                    .copied()
                    .filter(|&id| id != fma_id && ops[id].kind.can_add())
                    .collect();
                add_cands.sort_by_key(|&id| {
                    let add_only = u32::from(ops[id].kind.pipe() == Pipe::AddOnly);
                    std::cmp::Reverse((add_only, height[id]))
                });
                for add_id in add_cands {
                    let ep = effective_prev_phys(Some(fma_id), Some(add_id));
                    if let Some((t, nc)) = try_build_tuple(
                        Some(fma_id),
                        Some(add_id),
                        false,
                        false,
                        prev_logical,
                        ep,
                        first,
                        &cur.consts,
                        const_limit,
                    ) {
                        best_pair = Some((t, nc, ep));
                        break;
                    }
                }
            }

            // 3. Fallback: FMA-only tuple.
            if best_pair.is_none() {
                let ep = effective_prev_phys(Some(fma_id), None);
                if let Some((t, nc)) = try_build_tuple(
                    Some(fma_id),
                    None,
                    false,
                    false,
                    prev_logical,
                    ep,
                    first,
                    &cur.consts,
                    const_limit,
                ) {
                    best_pair = Some((t, nc, ep));
                }
            }

            if best_pair.is_some() {
                chosen = best_pair;
                break;
            }
        }

        // If no FMA-capable op fit (or only ADD-only ops are ready), pick an ADD-only op.
        if chosen.is_none() {
            for &add_id in &ready {
                if !ops[add_id].kind.can_add() {
                    continue;
                }
                let ep = effective_prev_phys(None, Some(add_id));
                if let Some((t, nc)) = try_build_tuple(
                    None,
                    Some(add_id),
                    false,
                    false,
                    prev_logical,
                    ep,
                    first,
                    &cur.consts,
                    const_limit,
                ) {
                    chosen = Some((t, nc, ep));
                    break;
                }
            }
        }

        if let Some((tuple, next_consts, ep)) = chosen {
            snap_consts = Some(cur.consts.clone());
            snap_prev_phys = cur.tuples.last().map(|t| t.phys_wr);
            if let Some(prev) = cur.tuples.last_mut() {
                prev.phys_wr = ep;
            }
            for id in tuple.alu_ids.into_iter().flatten() {
                scheduled[id] = true;
                remaining -= 1;
                ready.retain(|&x| x != id);
                cur.sync_reads |= ops[id].reg_mask();
                cur.sync_writes |= 1 << ops[id].dst;
                for &v in &succs[id] {
                    in_deg[v] -= 1;
                    if in_deg[v] == 0 {
                        ready.push(v);
                    }
                }
            }
            cur.consts = next_consts;
            cur.tuples.push(tuple);
        } else {
            // Current clause is full (e.g. constant pool or port constraints); close it.
            if cur.tuples.is_empty() {
                return Err(Error::InvalidJob);
            }
            undo_last_add(
                &mut cur,
                &snap_consts,
                &snap_prev_phys,
                &mut scheduled,
                &mut in_deg,
                &mut ready,
                &mut remaining,
            );
            clauses.push(cur);
            cur = Clause::new();
            snap_consts = None;
            snap_prev_phys = None;
        }
    }

    // All ALU ops in the block are scheduled. Attach or emit the tail message.
    if let Some(msg) = block.tail {
        let mut attached = false;
        // Clause 0 ATEST propagates wait(6) through RSD Renderer Properties (`wait_6`).
        let can_attach = !msg.standalone() && cur.tuples.len() < 8;
        if can_attach {
            let first = cur.tuples.is_empty();
            let prev_logical = cur.tuples.last().map_or([None, None], |t| t.logical_wr);
            let prev_phys = cur.tuples.last().map_or([None, None], |t| t.phys_wr);
            let limit = max_const_slots(cur.tuples.len() + 1);
            if cur.consts.slots.len() <= limit
                && let Some(msg_tuple) = build_msg_tuple(msg, prev_logical)
            {
                let fau_b = match msg_tuple.fau {
                    FauUse::Special(v) => v,
                    _ => 0,
                };
                // Also verify tuple 0 can encode `msg_tuple.phys_wr`!
                let t0_ok = if first {
                    pack_tuple_bits(&msg_tuple, msg_tuple.phys_wr, true, fau_b).is_some()
                } else {
                    let t0 = &cur.tuples[0];
                    let t0_fau = match t0.fau {
                        FauUse::None | FauUse::Zero => 0,
                        FauUse::Uniform(p) => 0x80 + p,
                        FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
                        FauUse::Special(v) => v,
                    };
                    pack_tuple_bits(&msg_tuple, prev_phys, false, fau_b).is_some()
                        && pack_tuple_bits(t0, msg_tuple.phys_wr, true, t0_fau).is_some()
                };
                if t0_ok {
                    cur.tuples.push(msg_tuple);
                    cur.msg = Some(msg);
                    cur.sync_reads |= msg.read_mask();
                    attached = true;
                }
            }
        }
        if !attached {
            if !cur.tuples.is_empty() {
                undo_last_add(
                    &mut cur,
                    &snap_consts,
                    &snap_prev_phys,
                    &mut scheduled,
                    &mut in_deg,
                    &mut ready,
                    &mut remaining,
                );
                clauses.push(cur);
            }
            let mut mc = Clause::new();
            let mt = build_msg_tuple(msg, [None, None]).ok_or(Error::InvalidJob)?;
            mc.tuples.push(mt);
            mc.msg = Some(msg);
            mc.sync_reads = msg.read_mask();
            clauses.push(mc);
            return Ok(());
        }
    }

    if !cur.tuples.is_empty() {
        undo_last_add(
            &mut cur,
            &snap_consts,
            &snap_prev_phys,
            &mut scheduled,
            &mut in_deg,
            &mut ready,
            &mut remaining,
        );
        clauses.push(cur);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

/// Schedule and encode `ops` into Bifrost v7 1..=8-tuple clauses.
///
/// Returns `Ok(None)` when `ops` contains an unsupported rare instruction
/// (e.g. `Discard`, `TexelLoad`, `EmitDepthStencil`, `SelectWord`) so the
/// caller can fall back to the legacy 1-tuple encoder cleanly.
pub fn encode(
    ops: &[GraphicsOp],
    is_fragment: bool,
    code: &mut Vec<u8>,
) -> Result<Option<Encoded>, Error> {
    if ops.is_empty() {
        return Ok(None);
    }

    // 1. Lower every GraphicsOp; bail out cleanly on rare ops.
    let mut blocks: Vec<Block> = Vec::new();
    let mut cur_alu: Vec<AluInst> = Vec::new();
    for &op in ops {
        let Some(lowered) = lower_op(op) else {
            return Ok(None);
        };
        match lowered {
            Lowered::Alu(inst) => cur_alu.push(inst),
            Lowered::Msg(msg) => {
                blocks.push(Block {
                    alu: std::mem::take(&mut cur_alu),
                    tail: Some(msg),
                    live_out: 0,
                });
            }
        }
    }
    if !cur_alu.is_empty() {
        blocks.push(Block {
            alu: cur_alu,
            tail: None,
            live_out: 0,
        });
    }

    // 1b. Promote an entry smooth `Interpolate` (varying 0 -> r8..r11) into
    // RSD `Message Preload 1` (`LD_VAR` varying 0, FP32 -> r0..r{comps}) whenever
    // renaming r8..r{8+comps} -> r0..r{comps} has zero register interference.
    let mut ld_var_preload: Option<u8> = None;
    if is_fragment
        && blocks.len() >= 2
        && blocks[0].alu.is_empty()
        && blocks[0].tail == Some(MsgKind::Interpolate)
        && blocks[1..].iter().all(|b| {
            !matches!(
                b.tail,
                Some(
                    MsgKind::Interpolate
                        | MsgKind::InterpolateClip(_)
                        | MsgKind::InterpolateFlat(_)
                        | MsgKind::PointCoord
                        | MsgKind::Sample2D(_)
                        | MsgKind::Sample2DF16 { .. }
                        | MsgKind::SampleDepth
                )
            )
        })
    {
        let mut used = 0u8;
        let mut written8 = 0u8;
        'scan: for b in &blocks[1..] {
            for inst in &b.alu {
                for &s in inst.srcs() {
                    if let Src::Reg(r @ 8..=11) = s {
                        let bit = 1u8 << (r - 8);
                        if written8 & bit == 0 {
                            used |= bit;
                        }
                    }
                }
                if (8..=11).contains(&inst.dst) {
                    written8 |= 1u8 << (inst.dst - 8);
                }
            }
            if matches!(b.tail, Some(MsgKind::Blend(_) | MsgKind::BlendF16(_))) {
                break 'scan;
            }
        }
        if used != 0 {
            let comps = (8 - used.leading_zeros()) as u8;
            let mut active = (1u8 << comps) - 1;
            let mut clobbered = 0u8;
            let mut ok = true;
            'check: for b in &blocks[1..] {
                for inst in &b.alu {
                    for &s in inst.srcs() {
                        if let Src::Reg(r) = s
                            && r >= 8
                            && r < 8 + comps
                        {
                            let bit = 1u8 << (r - 8);
                            if (active & bit) != 0 && (clobbered & bit) != 0 {
                                ok = false;
                                break 'check;
                            }
                        }
                    }
                    if inst.dst < comps {
                        clobbered |= 1u8 << inst.dst;
                    }
                    if inst.dst >= 8 && inst.dst < 8 + comps {
                        active &= !(1u8 << (inst.dst - 8));
                    }
                }
                if let Some(tail) = b.tail {
                    let tmask = tail.read_mask();
                    for k in 0..comps {
                        let bit = 1u8 << k;
                        if (active & bit) != 0 && (tmask & (1u64 << (8 + k))) != 0 {
                            ok = false;
                            break 'check;
                        }
                    }
                    if matches!(tail, MsgKind::Blend(_) | MsgKind::BlendF16(_)) {
                        active = 0;
                    }
                }
            }
            if ok {
                let mut active = (1u8 << comps) - 1;
                for b in &mut blocks[1..] {
                    for inst in &mut b.alu {
                        for s in inst.srcs_mut() {
                            if let Src::Reg(r) = *s
                                && r >= 8
                                && r < 8 + comps
                            {
                                let k = r - 8;
                                if (active & (1u8 << k)) != 0 {
                                    *s = Src::Reg(k);
                                }
                            }
                        }
                        if inst.dst >= 8 && inst.dst < 8 + comps {
                            active &= !(1u8 << (inst.dst - 8));
                        }
                    }
                    if matches!(b.tail, Some(MsgKind::Blend(_) | MsgKind::BlendF16(_))) {
                        active = 0;
                    }
                }
                blocks.remove(0);
                ld_var_preload = Some(comps);
            }
        }
    }

    // 2. Exact backward inter-block liveness across Bifrost 32-per-thread banks (`r0..15`, `r48..60`).
    let mut live_in_next = 0u64;
    for b in blocks.iter_mut().rev() {
        let mut live = live_in_next;
        if let Some(msg) = b.tail {
            // BLEND clobbers r0..15; anything after BLEND rebuilds from scratch.
            if matches!(msg, MsgKind::Blend(_) | MsgKind::BlendF16(_)) {
                live = 0;
            }
            live &= !msg.async_write_mask();
            live |= msg.read_mask();
        }
        b.live_out = live;
        for inst in b.alu.iter().rev() {
            live = (live & !(1 << inst.dst)) | inst.reg_mask();
        }
        live_in_next = live;
    }

    // 3. Peephole + DAG-schedule every block into clauses.
    let mut clauses: Vec<Clause> = Vec::new();
    for b in &mut blocks {
        peephole_block(b.alu.as_mut(), b.live_out);
        schedule_block(b, &mut clauses)?;
    }
    if clauses.is_empty() {
        return Ok(None);
    }

    // 4. Assign scoreboard slots (0..=5), minimal wait masks, and fragment `td`.
    let n_clauses = clauses.len();
    let last_tex = if is_fragment {
        clauses
            .iter()
            .rposition(|c| c.msg.is_some_and(MsgKind::is_implicit_lod_tex))
    } else {
        None
    };

    let mut slot_of = vec![0u64; n_clauses];
    let mut wait_before = vec![0u8; n_clauses];
    let mut pending_w = [0u64; 6];
    let mut pending_r = [0u64; 6];
    let mut next_slot = 0usize;

    for (ci, c) in clauses.iter().enumerate() {
        let mut wmask = 0u8;
        let reads = c.sync_reads;
        let writes = c.sync_writes | c.msg.map_or(0, MsgKind::async_write_mask);
        for s in 0..6 {
            if (pending_w[s] & (reads | writes)) != 0 || (pending_r[s] & writes) != 0 {
                wmask |= 1 << s;
                pending_w[s] = 0;
                pending_r[s] = 0;
            }
        }
        if let Some(msg) = c.msg {
            match msg {
                MsgKind::AlphaTest | MsgKind::AlphaTestF16 { .. } => {
                    // ATEST requires ZS wait (slot 6) and runs on slot 0.
                    if pending_w[0] != 0 || pending_r[0] != 0 {
                        wmask |= 1 << 0;
                        pending_w[0] = 0;
                        pending_r[0] = 0;
                    }
                    wmask |= 1 << 6;
                    slot_of[ci] = 0;
                    pending_w[0] = u64::MAX; // force BLEND (or next op) to wait on ATEST slot 0
                }
                MsgKind::Blend(_) | MsgKind::BlendF16(_) => {
                    // BLEND waits on all pending slots plus ZS (6) & Color (7).
                    for s in 0..6 {
                        if pending_w[s] != 0 || pending_r[s] != 0 {
                            wmask |= 1 << s;
                            pending_w[s] = 0;
                            pending_r[s] = 0;
                        }
                    }
                    wmask |= (1 << 6) | (1 << 7);
                    slot_of[ci] = 0;
                }
                _ => {
                    // Pick an idle slot in 0..=5 (or recycle `next_slot` with a wait).
                    let slot = (0..6)
                        .find(|&s| pending_w[s] == 0 && pending_r[s] == 0)
                        .unwrap_or_else(|| {
                            let s = next_slot % 6;
                            wmask |= 1 << s;
                            pending_w[s] = 0;
                            pending_r[s] = 0;
                            s
                        });
                    next_slot = (slot + 1) % 6;
                    slot_of[ci] = slot as u64;
                    pending_w[slot] = msg.async_write_mask();
                    pending_r[slot] = msg.async_read_mask();
                }
            }
        }
        wait_before[ci] = wmask;
    }

    // 5. Bit-pack every clause and record MRT blend return offsets.
    let mut returns = [0usize; 8];
    let mut total_tuples = 0usize;

    for (ci, c) in clauses.iter().enumerate() {
        let next = clauses.get(ci + 1);
        let msg_ty = c.msg.map_or(0, MsgKind::message_type);
        let next_msg_ty = next.and_then(|n| n.msg).map_or(0, MsgKind::message_type);
        let stg_reg = c.msg.map_or(0, MsgKind::staging_register);
        let td = is_fragment && last_tex.is_none_or(|lt| ci > lt);

        let mut header: u64 = (msg_ty << 35) | (slot_of[ci] << 32) | (stg_reg << 18);
        if td {
            header |= 1 << 15;
        }
        if next.is_some() {
            let dep_wait = u64::from(wait_before[ci + 1]);
            header |= (3 << 11) | (1 << 16) | (dep_wait << 24) | (next_msg_ty << 40);
            if matches!(
                c.msg,
                Some(
                    MsgKind::StoreVarying(_)
                        | MsgKind::StoreIdvsPosition
                        | MsgKind::Blend(_)
                        | MsgKind::BlendF16(_)
                )
            ) {
                header |= 1 << 17; // staging_barrier
            }
        }

        let n = c.tuples.len();
        let (const_words, const_count, remap) = c.consts.finalize(n);
        let mut packed_tuples = [0u128; 8];
        for i in 0..n {
            let prev = if i == 0 { n - 1 } else { i - 1 };
            let fau_byte = match c.tuples[i].fau {
                FauUse::None | FauUse::Zero => 0,
                FauUse::Uniform(p) => 0x80 + p,
                FauUse::ConstSlot(old_k) => {
                    let k = remap[old_k];
                    CONST_FAU_BASE[k] | ((const_words[k] & 0xf) as u8)
                }
                FauUse::Special(v) => v,
            };
            packed_tuples[i] =
                pack_tuple_bits(&c.tuples[i], c.tuples[prev].phys_wr, i == 0, fau_byte)
                    .ok_or(Error::InvalidJob)?;
        }

        emit_clause_bytes(&packed_tuples[..n], header, &const_words, const_count, code);
        total_tuples += n;

        if let Some(MsgKind::Blend(slot) | MsgKind::BlendF16(slot)) = c.msg
            && next.is_some()
        {
            returns[usize::from(slot)] = code.len();
        }
    }

    code.resize(code.len() + PREFETCH_PADDING, 0);
    Ok(Some(Encoded {
        returns,
        tuples: total_tuples,
        clauses: n_clauses,
        wait_6: (wait_before[0] & (1 << 6)) != 0,
        wait_7: (wait_before[0] & (1 << 7)) != 0,
        ld_var_preload,
    }))
}
