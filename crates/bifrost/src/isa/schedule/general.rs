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
use super::super::{
    ADD_NOP, Alu, Bits, Bitwise, DiscardComparison, FMA_NOP, FloatCmp, GraphicsOp,
    PREFETCH_PADDING, Place,
};
use crate::Error;
pub(crate) mod compute;
#[cfg(any(test, feature = "model"))]
pub mod model;
#[cfg(test)]
mod rules;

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
    /// True when the shader uses cross-lane quad operations (`CLPER_OLD`) and
    /// needs RSD `QUAD_HELPERS` enabled.
    pub has_quad_helpers: bool,
    /// True when the scheduled stage touches `r16..=r47` and requires Bifrost
    /// 64-register-per-thread mode (`0 << 12` in RSD Properties).
    pub wide_regs: bool,
    /// End of the highest scalar TL access, before per-thread rounding.
    pub tls_per_thread: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Reg(u8),
    Push(u8),
    Lit(u32),
}

impl Src {
    /// The register as a bit.
    fn mask(self) -> u64 {
        match self {
            Self::Reg(reg) => 1 << reg,
            Self::Push(_) | Self::Lit(_) => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pipe {
    FmaOnly,
    AddOnly,
    Either,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftBitOp {
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AluKind {
    Fma,
    FNma,
    FMul,
    FmaV2F16 {
        swz2: u8,
    },
    FMulV2F16 {
        swz0: u8,
    },
    IMul,
    Bitwise(Bitwise),
    BitwiseEquiv,
    ShiftBitwise {
        right: bool,
        op: ShiftBitOp,
    },
    FAbs,
    /// With 1.0 as the third source.
    FCompare(FloatCmp),
    /// Two floats. This gives 1.0 or 0.0 by itself.
    FloatCompare(FloatCmp),
    FSelect,
    /// With a condition that is 1.0 or 0.0.
    Pick,
    FCondSelect(FloatCmp),
    ClampIndex,
    USelectLt,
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
    IntegerToFloat {
        signed: bool,
    },
    /// A byte of an integer, by its number.
    U8ToF32(u8),
    /// A half of an integer.
    U16ToF32(u8),
    FloatToInt {
        signed: bool,
        round: u8,
    },
    FloatToIntNearest,
    FExp,
    FrexpeLog,
    FAddLScale,
    FLogD,
    Bits(Bits),
    /// A float times two to the power of an integer.
    Scale,
    LaneId,
    ClperOld,
    /// With the number of the operation.
    AtomicResult(u8),
    /// The halves of these for this pipe. The other one has a `MsgKind`.
    WorkgroupAddress,
    Atomic(u8),
}

impl AluKind {
    fn pipe(self) -> Pipe {
        use AluKind::*;
        match self {
            Fma
            | FNma
            | FMul
            | FmaV2F16 { .. }
            | FMulV2F16 { .. }
            | IMul
            | Bitwise(_)
            | BitwiseEquiv
            | ShiftBitwise { .. }
            | FCompare(_)
            | FSelect
            | FCondSelect(_)
            | ClampIndex
            | USelectLt
            | FAddLScale
            | Bits(_)
            | LaneId
            | AtomicResult(_)
            | WorkgroupAddress
            | Atomic(_) => Pipe::FmaOnly,
            FAdd | FSub | FAddV2F16 | FAbs | FloatCompare(_) | Move | Floor | RoundEven
            | FrexpeLog | IAdd | ISub | Pick => Pipe::Either,
            FMin
            | FMax
            | Reciprocal
            | ReciprocalSqrt
            | SinTable
            | CosTable
            | IntegerToFloat { .. }
            | U8ToF32(_)
            | U16ToF32(_)
            | FloatToInt { .. }
            | FloatToIntNearest
            | FExp
            | FLogD
            | Scale
            | ClperOld => Pipe::AddOnly,
        }
    }

    /// Whether this is `FSelect`, maybe for a condition that is known to be 1.0 or
    /// 0.0.
    fn selects(self) -> bool {
        matches!(self, Self::FSelect | Self::Pick)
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
        self.can_add()
            && !matches!(
                self,
                Reciprocal
                    | ReciprocalSqrt
                    | SinTable
                    | CosTable
                    | FExp
                    | FLogD
                    | ClperOld
                    | U8ToF32(1..)
                    | U16ToF32(1..)
            )
    }

    fn supports_clamp(self) -> bool {
        use AluKind::*;
        matches!(self, Fma | FNma | FMul | FAdd | FSub | FAbs | FMin | FMax)
    }

    fn supports_abs(self) -> bool {
        use AluKind::*;
        matches!(self, Fma | FNma | FMul | FAdd | FSub | FMin | FMax)
    }

    /// Whether this op on the FMA pipe may encode `Src::Lit(0)` as free zero selector `3`.
    fn fma_zero_sel3(self) -> bool {
        use AluKind::*;
        matches!(
            self,
            Fma | FNma
                | FMul
                | FAdd
                | FSub
                | Bitwise(_)
                | BitwiseEquiv
                | ShiftBitwise { .. }
                | FCompare(_)
                | FloatCompare(_)
                | FSelect
                | Pick
                | FCondSelect(_)
                | ClampIndex
                | USelectLt
        )
    }

    fn accepts_fau(self) -> bool {
        use AluKind::*;
        matches!(
            self,
            Fma | FNma
                | FMul
                | FmaV2F16 { .. }
                | FMulV2F16 { .. }
                | FAdd
                | FSub
                | FAddV2F16
                | Move
                | FMin
                | FMax
                | IAdd
                | ISub
                | IMul
                | Bitwise(_)
                | BitwiseEquiv
                | ShiftBitwise { .. }
                | FAbs
                | FCompare(_)
                | FloatCompare(_)
                | FSelect
                | Pick
                | FCondSelect(_)
                | ClampIndex
                | USelectLt
                | FAddLScale
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct AluInst {
    dst: u8,
    kind: AluKind,
    srcs: [Src; 4],
    nsrcs: u8,
    /// Bifrost clamp modifier (`0` = none, `1` = `clamp_0_inf`, `2` = `clamp_m1_1`,
    /// `3` = `clamp_0_1`).
    clamp: u8,
    /// Per-source `abs` modifier bitmask (bit `k` sets `abs` on `srcs[k]`).
    abs: u8,
}

#[inline]
const fn is_work_reg(r: u8) -> bool {
    r <= 63
}

impl AluInst {
    fn srcs(&self) -> &[Src] {
        &self.srcs[..usize::from(self.nsrcs)]
    }

    fn srcs_mut(&mut self) -> &mut [Src] {
        &mut self.srcs[..usize::from(self.nsrcs)]
    }

    /// Leaves a register as it is.
    fn nothing(reg: u8) -> Self {
        Self {
            dst: reg,
            kind: AluKind::Move,
            srcs: [Src::Reg(reg), Src::Reg(0), Src::Reg(0), Src::Reg(0)],
            nsrcs: 1,
            clamp: 0,
            abs: 0,
        }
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
        /// `1` = `f32` (`0x43800`), `2` = `s32` (`0x45800`), `3` = `u32` (`0x47800`).
        reg_fmt: u8,
    },
    /// Its number is in this register.
    AttributeOf {
        reg: u8,
        dst_base: u8,
        reg_fmt: u8,
    },
    /// For floats, or for what the descriptor says.
    VaryingAddress {
        index: u8,
        words: bool,
    },
    /// Its number is in this register.
    VaryingAddressOf {
        reg: u8,
        words: bool,
    },
    StoreVarying(u8),
    StoreIdvsPosition,
    Interpolate,
    InterpolateClip(u8),
    InterpolateFlat(u8),
    InterpolateInto {
        slot: u8,
        dst_base: u8,
        lanes: u8,
        flat: bool,
    },
    PointCoord,
    FragCoordInto {
        dst: u8,
        w: bool,
    },
    Sample2D(u8),
    Sample2DInto {
        unit: u8,
        dst_base: u8,
        uv: [u8; 2],
        skip: bool,
    },
    Texc {
        dst_base: u8,
        uv: [Src; 2],
        desc: Src,
        sr_count: u8,
        implicit_lod: bool,
    },
    Sample2DF16 {
        unit: u8,
        dst_pair: u8,
        uv: [u8; 2],
        skip: bool,
    },
    ThreadLocal {
        reg: u8,
        offset: u16,
        store: bool,
    },
    Memory {
        store: bool,
        words: u8,
        reg: u8,
        address: u8,
        place: Place,
        /// Wait for everything that came before.
        fenced: bool,
    },
    /// No message, but it needs both pipes as well.
    WorkgroupAddress {
        dst: u8,
        src: u8,
    },
    Atomic {
        /// The number of the operation.
        op: u8,
        reg: u8,
        address: u8,
        place: Place,
        fenced: bool,
    },
    Exchange {
        compare: bool,
        reg: u8,
        address: u8,
        place: Place,
        fenced: bool,
    },
    Barrier,
    End,
    LoadUniform {
        quad: bool,
        dst_base: u8,
        addr_lo: u8,
        hi_word: u8,
    },
    LoadTile {
        dst_base: u8,
        pixel: u8,
        cov: u8,
    },
    SampleDepth,
    /// Not a message, but a clause cannot have one beside it.
    Discard {
        cmp: DiscardComparison,
        left: Src,
        right: Src,
    },
    AlphaTest,
    AlphaTestF16 {
        src: u8,
        hi: bool,
    },
    EmitDepth(u8),
    Blend(u8),
    BlendDual(u8),
    BlendF16(u8),
    BranchZ {
        cond: u8,
        test: Test,
        target: u16,
    },
    Jump {
        target: u16,
    },
}

/// So many registers, one bit for each.
fn span(first: u8, count: u8) -> u64 {
    ((1 << count) - 1) << first
}

/// Two bits for each `Place`, and one for an access that waits for every other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Access(u8);
impl Access {
    const READS: Self = Self(1);
    const WRITES: Self = Self(2);

    fn fenced(self, fenced: bool) -> Self {
        Self(self.0 | u8::from(fenced) << 6)
    }
    /// Whether it cannot start before an `earlier` one has ended.
    fn follows(self, earlier: Self) -> bool {
        let reads = 0b01_01_01;
        // Only two reads can change places.
        let writes = |a: Self| a.0 >> 1 & reads;
        let any = |a: Self| (a.0 | a.0 >> 1) & reads;
        writes(self) & any(earlier) != 0
            || any(self) & writes(earlier) != 0
            || self.0 >> 6 != 0 && any(earlier) != 0
    }
}

/// When a branch is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Test {
    Zero,
    NotZero,
    /// Not zero in any lane of the quad.
    AllNotZero,
}

impl MsgKind {
    fn message_type(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_)
            | AttributeInto { .. }
            | AttributeOf { .. }
            | VaryingAddress { .. }
            | VaryingAddressOf { .. } => 2,
            Interpolate
            | InterpolateClip(_)
            | InterpolateFlat(_)
            | InterpolateInto { .. }
            | FragCoordInto { w: true, .. }
            | PointCoord => 1,
            // The depth comes from another unit than the varyings, although
            // the instruction is the same. The wrong one never answers.
            FragCoordInto { w: false, .. } => 12,
            Sample2D(_) | Sample2DInto { .. } | Sample2DF16 { .. } | Texc { .. } | SampleDepth => 3,
            ThreadLocal { store: false, .. } | Memory { store: false, .. } | LoadUniform { .. } => {
                5
            }
            ThreadLocal { store: true, .. } | Memory { store: true, .. } => 6,
            Atomic { .. } | Exchange { .. } => 7,
            Barrier => 8,
            LoadTile { .. } => 10,
            StoreVarying(_) | StoreIdvsPosition => 6,
            AlphaTest | AlphaTestF16 { .. } => 13,
            EmitDepth(_) => 12,
            Blend(_) | BlendDual(_) | BlendF16(_) => 9,
            Discard { .. } | BranchZ { .. } | Jump { .. } | WorkgroupAddress { .. } | End => 0,
        }
    }

    fn staging_register(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_) | Interpolate | InterpolateClip(_) | InterpolateFlat(_) | PointCoord => 8,
            AttributeInto { dst_base, .. }
            | AttributeOf { dst_base, .. }
            | InterpolateInto { dst_base, .. }
            | Sample2DInto { dst_base, .. }
            | Texc { dst_base, .. }
            | LoadUniform { dst_base, .. }
            | LoadTile { dst_base, .. } => u64::from(dst_base),
            ThreadLocal { reg, .. }
            | Memory { reg, .. }
            | Atomic { reg, .. }
            | Exchange { reg, .. } => u64::from(reg),
            FragCoordInto { dst, .. } => u64::from(dst),
            VaryingAddress { .. } | VaryingAddressOf { .. } | SampleDepth => 4,
            Sample2D(_)
            | StoreVarying(_)
            | StoreIdvsPosition
            | Discard { .. }
            | Blend(_)
            | BlendDual(_)
            | BlendF16(_)
            | BranchZ { .. }
            | Jump { .. }
            | WorkgroupAddress { .. }
            | Barrier
            | End => 0,
            Sample2DF16 { dst_pair, .. } => u64::from(dst_pair),
            AlphaTest | AlphaTestF16 { .. } | EmitDepth(_) => 60,
        }
    }

    /// Work registers (`r0..r15`, `r48..r60`) read synchronously or via staging.
    fn read_mask(self) -> u64 {
        use MsgKind::*;
        match self {
            Sample2D(_) | SampleDepth => (1u64 << 8) | (1u64 << 9),
            Sample2DInto { uv, .. } | Sample2DF16 { uv, .. } => (1u64 << uv[0]) | (1u64 << uv[1]),
            Texc { uv, desc, .. } => {
                uv[0].mask() | uv[1].mask() | desc.mask() | self.async_read_mask()
            }
            ThreadLocal {
                store: true, reg, ..
            } => 1u64 << reg,
            Memory { address, .. } | Atomic { address, .. } | Exchange { address, .. } => {
                self.async_read_mask() | 1u64 << address
            }
            WorkgroupAddress { src, .. } => 1u64 << src,
            LoadUniform { addr_lo, .. } => 1u64 << addr_lo,
            VaryingAddressOf { reg, .. } | AttributeOf { reg, .. } => 1u64 << reg,
            LoadTile { pixel, cov, .. } => (1u64 << pixel) | (1u64 << cov),
            StoreVarying(n) => ((1u64 << n) - 1) | (1u64 << 4) | (1u64 << 5) | (1u64 << 6),
            StoreIdvsPosition => 0x000f | (1u64 << 4) | (1u64 << 58) | (1u64 << 59),
            Discard { left, right, .. } => left.mask() | right.mask(),
            BranchZ { cond, .. } => 1u64 << cond,
            Jump { .. } => 0,
            AlphaTest => 1u64 << 3 | 1u64 << 60,
            AlphaTestF16 { src, .. } => 1u64 << src | 1u64 << 60,
            EmitDepth(z) => 1u64 << z,
            Blend(_) => 0x000f,
            BlendDual(_) => 0x00ff,
            BlendF16(_) => 0x0003,
            _ => 0,
        }
    }

    /// Work registers (`r0..r15`, `r48..r60`) written asynchronously via staging.
    fn async_write_mask(self) -> u64 {
        use MsgKind::*;
        match self {
            Attribute(_) | Interpolate | InterpolateClip(_) | InterpolateFlat(_) => 0x0f00,
            AttributeInto { dst_base, .. }
            | AttributeOf { dst_base, .. }
            | InterpolateInto { dst_base, .. }
            | Sample2DInto { dst_base, .. }
            | Texc { dst_base, .. }
            | LoadTile { dst_base, .. } => 0xfu64 << dst_base,
            ThreadLocal {
                store: false, reg, ..
            } => 1u64 << reg,
            Memory {
                store: false,
                words,
                reg,
                ..
            } => span(reg, words),
            Atomic { reg, .. } => span(reg, 2),
            Exchange { compare, reg, .. } => span(reg, 1 + u8::from(compare)),
            LoadUniform { quad, dst_base, .. } => {
                if quad {
                    0xfu64 << dst_base
                } else {
                    1u64 << dst_base
                }
            }
            PointCoord => 0x0300,
            FragCoordInto { dst, .. } => 1u64 << dst,
            VaryingAddress { .. } | VaryingAddressOf { .. } => 0x0070,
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
            ThreadLocal {
                store: true, reg, ..
            } => 1u64 << reg,
            Memory {
                store: true,
                words,
                reg,
                ..
            } => span(reg, words),
            Atomic { reg, .. } => span(reg, 1),
            Exchange { compare, reg, .. } => span(reg, 1 + u8::from(compare)),
            StoreVarying(n) => (1u64 << n) - 1,
            StoreIdvsPosition => 0x000f,
            Blend(_) => 0x000f,
            BlendDual(_) => 0x00ff,
            BlendF16(_) => 0x0003,
            Texc {
                dst_base, sr_count, ..
            } => span(dst_base, sr_count),
            _ => 0,
        }
    }

    /// Registers that it can read before they are written: the other instruction of
    /// the same tuple hands over its result. Descriptors and what a message takes
    /// from the registers later cannot come that way.
    fn stage_t_mask(self) -> u64 {
        use MsgKind::*;
        let both = |uv: [u8; 2]| 1u64 << uv[0] | 1 << uv[1];
        let (operands, others) = match self {
            Sample2D(_) | SampleDepth => (both([8, 9]), 0),
            Sample2DInto { uv, .. } | Sample2DF16 { uv, .. } => (both(uv), 0),
            Texc { uv, desc, .. } => (uv[0].mask() | uv[1].mask(), desc.mask()),
            Memory {
                store: false,
                address,
                ..
            } => (1 << address, 0),
            LoadUniform { addr_lo, .. } => (1 << addr_lo, 0),
            Discard { left, right, .. } => (left.mask() | right.mask(), 0),
            _ => (0, 0),
        };
        operands & !(others | self.async_read_mask())
    }

    /// Regular register write encoded into the clause ring.
    fn reg_write(self) -> Option<u8> {
        match self {
            MsgKind::WorkgroupAddress { dst, .. } => Some(dst),
            MsgKind::AlphaTest | MsgKind::AlphaTestF16 { .. } => Some(60),
            MsgKind::Blend(_) | MsgKind::BlendDual(_) | MsgKind::BlendF16(_) => Some(48),
            _ => None,
        }
    }

    /// Must occupy a standalone 1-tuple clause (staging read cannot overlap N-2).
    fn standalone(self) -> bool {
        matches!(
            self,
            MsgKind::StoreVarying(_)
                | MsgKind::StoreIdvsPosition
                | MsgKind::ThreadLocal { .. }
                | MsgKind::Memory { store: true, .. }
                | MsgKind::WorkgroupAddress { .. }
                | MsgKind::Atomic { .. }
                | MsgKind::Exchange { .. }
                | MsgKind::Barrier
                | MsgKind::End
                | MsgKind::LoadTile { .. }
                | MsgKind::EmitDepth(_)
                | MsgKind::Blend(_)
                | MsgKind::BlendDual(_)
                | MsgKind::BlendF16(_)
                | MsgKind::BranchZ { .. }
                | MsgKind::Jump { .. }
        )
    }

    /// What this does to memory that other threads see, too.
    fn access(self) -> Access {
        let of = |place, writes| {
            let access = match writes {
                true => Access::WRITES,
                false => Access::READS,
            };
            match place {
                Place::Global => access,
                Place::Workgroup => Access(access.0 << 2),
                Place::Private => Access(access.0 << 4),
            }
        };
        match self {
            Self::Memory {
                store,
                place,
                fenced,
                ..
            } => of(place, store).fenced(fenced),
            Self::Atomic { place, fenced, .. } | Self::Exchange { place, fenced, .. } => {
                of(place, true).fenced(fenced)
            }
            _ => Access::default(),
        }
    }

    /// Whether the varying unit answers. It keeps the position within the
    /// triangle for each quad. A second load that comes before the first one
    /// has ended can disturb it: a few pixels in a thousand then get the value
    /// of a neighbor.
    fn interpolates(self) -> bool {
        matches!(
            self,
            MsgKind::Interpolate
                | MsgKind::InterpolateClip(_)
                | MsgKind::InterpolateFlat(_)
                | MsgKind::InterpolateInto { .. }
                | MsgKind::PointCoord
                | MsgKind::FragCoordInto { .. }
        )
    }

    fn is_implicit_lod_tex(self) -> bool {
        matches!(
            self,
            MsgKind::Sample2D(_)
                | MsgKind::Sample2DInto { .. }
                | MsgKind::Sample2DF16 { .. }
                | MsgKind::Texc {
                    implicit_lod: true,
                    ..
                }
        )
    }
}

enum Lowered {
    Alu(AluInst),
    Msg(MsgKind),
    Label(u16),
    Fence,
    Private(u32),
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
    let z = Src::Reg(0);
    let (kind, srcs, nsrcs) = match op {
        Alu::Fma(a, b, c) => (AluKind::Fma, [map(a)?, map(b)?, map(c)?, z], 3),
        Alu::FMul(a, b) => (AluKind::FMul, [map(a)?, map(b)?, z, z], 2),
        Alu::FAdd(a, b) => (AluKind::FAdd, [map(a)?, map(b)?, z, z], 2),
        Alu::FSub(a, b) => (AluKind::FSub, [map(a)?, map(b)?, z, z], 2),
        Alu::FMin(a, b) => (AluKind::FMin, [map(a)?, map(b)?, z, z], 2),
        Alu::FMax(a, b) => (AluKind::FMax, [map(a)?, map(b)?, z, z], 2),
        Alu::Add(a, b) => (AluKind::IAdd, [map(a)?, map(b)?, z, z], 2),
        Alu::Sub(a, b) => (AluKind::ISub, [map(a)?, map(b)?, z, z], 2),
        Alu::Mul(a, b) => (AluKind::IMul, [map(a)?, map(b)?, z, z], 2),
        Alu::Bitwise { left, right, op } => {
            (AluKind::Bitwise(op), [map(left)?, map(right)?, z, z], 2)
        }
        Alu::Floor(a) => (AluKind::Floor, [map(a)?, z, z, z], 1),
        Alu::RoundEven(a) => (AluKind::RoundEven, [map(a)?, z, z, z], 1),
        Alu::Reciprocal(a) => (AluKind::Reciprocal, [map(a)?, z, z, z], 1),
        Alu::ReciprocalSqrt(a) => (AluKind::ReciprocalSqrt, [map(a)?, z, z, z], 1),
        Alu::SinTable(a) => (AluKind::SinTable, [map(a)?, z, z, z], 1),
        Alu::CosTable(a) => (AluKind::CosTable, [map(a)?, z, z, z], 1),
        Alu::IntegerToFloat { src, signed } => {
            (AluKind::IntegerToFloat { signed }, [map(src)?, z, z, z], 1)
        }
        Alu::FloatToInt { src, signed } => (
            AluKind::FloatToInt { signed, round: 3 },
            [map(src)?, z, z, z],
            1,
        ),
        Alu::FloatToIntNearest(a) => (AluKind::FloatToIntNearest, [map(a)?, z, z, z], 1),
        Alu::FExp { fixed, scaled } => (AluKind::FExp, [map(fixed)?, map(scaled)?, z, z], 2),
        Alu::FrexpeLog(a) => (AluKind::FrexpeLog, [map(a)?, z, z, z], 1),
        Alu::FAddLScale(a, b) => (AluKind::FAddLScale, [map(a)?, map(b)?, z, z], 2),
        Alu::FLogD(a) => (AluKind::FLogD, [map(a)?, z, z, z], 1),
        Alu::FAbs(a) => (AluKind::FAbs, [map(a)?, z, z, z], 1),
        Alu::Bits(bits, a) => (AluKind::Bits(bits), [map(a)?, z, z, z], 1),
        Alu::Scale { src, exponent } => (AluKind::Scale, [map(src)?, map(exponent)?, z, z], 2),
        Alu::FCompare(cmp, a, b) => {
            if matches!(replace, Some((_, Src::Push(_)))) {
                return None;
            }
            (
                AluKind::FCompare(cmp),
                [map(a)?, map(b)?, Src::Lit(1.0f32.to_bits()), z],
                3,
            )
        }
        Alu::FSelect { cond, yes, no } => {
            (AluKind::FSelect, [map(cond)?, map(yes)?, map(no)?, z], 3)
        }
        Alu::Pick { cond, yes, no } => (AluKind::Pick, [map(cond)?, map(yes)?, map(no)?, z], 3),
        Alu::ClampIndex { src, limit } => {
            if matches!(replace, Some((_, Src::Push(_)))) {
                return None;
            }
            (AluKind::ClampIndex, [map(src)?, Src::Lit(limit), z, z], 2)
        }
        Alu::LaneId => (AluKind::LaneId, [z; 4], 0),
        Alu::ClperOld { data, lane } => (AluKind::ClperOld, [map(data)?, map(lane)?, z, z], 2),
        Alu::AtomicResult(op, a, b) => {
            let number = op.computational()? as u8;
            (AluKind::AtomicResult(number), [map(a)?, map(b)?, z, z], 2)
        }
        Alu::Uniform(_) | Alu::GlobalInvocationX => return None,
    };
    Some(AluInst {
        dst,
        kind,
        srcs,
        nsrcs,
        clamp: 0,
        abs: 0,
    })
}

fn lower_op(op: GraphicsOp) -> Option<Lowered> {
    use GraphicsOp::*;
    let z = Src::Reg(0);
    Some(match op {
        Move { dst, src } if is_work_reg(dst) && (is_work_reg(src) || matches!(src, 61 | 62)) => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::Move,
                srcs: [Src::Reg(src), z, z, z],
                nsrcs: 1,
                clamp: 0,
                abs: 0,
            })
        }
        Push { dst, word } if is_work_reg(dst) && word < 64 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::Move,
            srcs: [Src::Push(word), z, z, z],
            nsrcs: 1,
            clamp: 0,
            abs: 0,
        }),
        Literal { dst, bits } if is_work_reg(dst) => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::Move,
            srcs: [Src::Lit(bits), z, z, z],
            nsrcs: 1,
            clamp: 0,
            abs: 0,
        }),
        Tint { lane, word } if lane < 4 && word < 64 => Lowered::Alu(AluInst {
            dst: lane,
            kind: AluKind::FMul,
            srcs: [Src::Reg(lane), Src::Push(word), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        }),
        Viewport(axis) if axis < 3 => Lowered::Alu(AluInst {
            dst: axis,
            kind: AluKind::Fma,
            srcs: [
                Src::Reg(axis),
                Src::Push(2 * axis),
                Src::Push(2 * axis + 1),
                z,
            ],
            nsrcs: 3,
            clamp: 0,
            abs: 0,
        }),
        FmaPair { dst, src, pair } if is_work_reg(dst) && is_work_reg(src) && pair < 32 => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::Fma,
                srcs: [
                    Src::Reg(src),
                    Src::Push(2 * pair),
                    Src::Push(2 * pair + 1),
                    z,
                ],
                nsrcs: 3,
                clamp: 0,
                abs: 0,
            })
        }
        FmaLiterals { dst, src, mul, add } if is_work_reg(dst) && is_work_reg(src) => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::Fma,
                srcs: [Src::Reg(src), Src::Lit(mul), Src::Lit(add), z],
                nsrcs: 3,
                clamp: 0,
                abs: 0,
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
                    z,
                ],
                nsrcs: 3,
                clamp: 0,
                abs: 0,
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
        AttributeInto { index, dst_base } if index < 16 && dst_base <= 56 => {
            Lowered::Msg(MsgKind::AttributeInto {
                index,
                dst_base,
                reg_fmt: 1,
            })
        }
        AttributeIntoTyped {
            index,
            dst_base,
            signed,
        } if index < 16 && dst_base <= 56 => Lowered::Msg(MsgKind::AttributeInto {
            index,
            dst_base,
            reg_fmt: if signed { 2 } else { 3 },
        }),
        AttributeOf {
            reg,
            dst_base,
            signed,
        } if is_work_reg(reg) && dst_base <= 56 => Lowered::Msg(MsgKind::AttributeOf {
            reg,
            dst_base,
            reg_fmt: signed.map_or(1, |signed| if signed { 2 } else { 3 }),
        }),
        VaryingAddress(index) | WordsAddress(index) if index < 16 => {
            let words = matches!(op, WordsAddress(_));
            Lowered::Msg(MsgKind::VaryingAddress { index, words })
        }
        VaryingAddressOf(reg) | WordsAddressOf(reg) if is_work_reg(reg) => {
            let words = matches!(op, WordsAddressOf(_));
            Lowered::Msg(MsgKind::VaryingAddressOf { reg, words })
        }
        StoreVarying => Lowered::Msg(MsgKind::StoreVarying(4)),
        StoreVaryingN(n) if (1..=4).contains(&n) => Lowered::Msg(MsgKind::StoreVarying(n)),
        StoreIdvsPosition => Lowered::Msg(MsgKind::StoreIdvsPosition),
        Interpolate => Lowered::Msg(MsgKind::Interpolate),
        InterpolateClip(s) if s < super::super::MAX_VARYINGS => {
            Lowered::Msg(MsgKind::InterpolateClip(s))
        }
        InterpolateFlat(s) if s < super::super::MAX_VARYINGS => {
            Lowered::Msg(MsgKind::InterpolateFlat(s))
        }
        InterpolateInto {
            slot,
            dst_base,
            lanes: lanes @ 1..=4,
            flat,
        } if slot < super::super::MAX_VARYINGS && dst_base <= 56 => {
            Lowered::Msg(MsgKind::InterpolateInto {
                slot,
                dst_base,
                lanes,
                flat,
            })
        }
        PointCoord => Lowered::Msg(MsgKind::PointCoord),
        FragCoordInto { dst, w } if is_work_reg(dst) => {
            Lowered::Msg(MsgKind::FragCoordInto { dst, w })
        }
        Sample2D => Lowered::Msg(MsgKind::Sample2D(0)),
        Sample2DAt(i) if i < 8 => Lowered::Msg(MsgKind::Sample2D(i)),
        Sample2DInto {
            unit,
            dst_base,
            uv,
            skip,
        } if unit < 8 && dst_base <= 56 && is_work_reg(uv[0]) && is_work_reg(uv[1]) => {
            Lowered::Msg(MsgKind::Sample2DInto {
                unit,
                dst_base,
                uv,
                skip,
            })
        }
        Texc {
            dst_base,
            uv,
            desc_reg,
            sr_count,
            implicit_lod,
        } if dst_base <= 56
            && is_work_reg(uv[0])
            && is_work_reg(uv[1])
            && is_work_reg(desc_reg)
            && sr_count <= 4 =>
        {
            Lowered::Msg(MsgKind::Texc {
                dst_base,
                uv: uv.map(Src::Reg),
                desc: Src::Reg(desc_reg),
                sr_count,
                implicit_lod,
            })
        }
        Sample2DF16 {
            unit,
            dst_pair,
            uv,
            skip,
        } if unit < 8 && dst_pair <= 14 && uv[0] < 16 && uv[1] < 16 => {
            Lowered::Msg(MsgKind::Sample2DF16 {
                unit,
                dst_pair,
                uv,
                skip,
            })
        }
        ThreadLocal { reg, offset, store } if reg < 64 && reg != 60 && offset.is_multiple_of(4) => {
            Lowered::Msg(MsgKind::ThreadLocal { reg, offset, store })
        }
        Memory {
            store,
            words,
            reg,
            address,
            place,
        } if (1..=4).contains(&words)
            && (reg + words <= 60 || reg > 60 && reg + words <= 64)
            && is_work_reg(address) =>
        {
            Lowered::Msg(MsgKind::Memory {
                store,
                words,
                reg,
                address,
                place,
                fenced: false,
            })
        }
        Atomic {
            op,
            reg,
            address,
            place,
        } if reg < 59 && is_work_reg(address) => Lowered::Msg(MsgKind::Atomic {
            op: op.computational()? as u8,
            reg,
            address,
            place,
            fenced: false,
        }),
        Exchange {
            compare,
            reg,
            address,
            place,
        } if reg + u8::from(compare) < 60 && is_work_reg(address) => {
            Lowered::Msg(MsgKind::Exchange {
                compare,
                reg,
                address,
                place,
                fenced: false,
            })
        }
        WorkgroupAddress { dst, src } if dst < 60 && is_work_reg(src) => {
            Lowered::Msg(MsgKind::WorkgroupAddress { dst, src })
        }
        Fence => Lowered::Fence,
        PrivateMemory { bytes } => Lowered::Private(bytes),
        Barrier => Lowered::Msg(MsgKind::Barrier),
        End => Lowered::Msg(MsgKind::End),
        LoadUniform {
            quad,
            dst_base,
            addr_lo,
            hi_word,
        } if is_work_reg(addr_lo)
            && hi_word < 64
            && if quad {
                dst_base <= 56
            } else {
                is_work_reg(dst_base) && dst_base != 60
            } =>
        {
            Lowered::Msg(MsgKind::LoadUniform {
                quad,
                dst_base,
                addr_lo,
                hi_word,
            })
        }
        LoadTile {
            dst_base,
            pixel,
            cov,
        } if dst_base <= 56 && is_work_reg(pixel) && is_work_reg(cov) => {
            Lowered::Msg(MsgKind::LoadTile {
                dst_base,
                pixel,
                cov,
            })
        }
        FMulV2F16Push { dst, src, word } if dst < 16 && src < 16 && word < 64 => {
            Lowered::Alu(AluInst {
                dst,
                kind: AluKind::FMulV2F16 { swz0: 2 },
                srcs: [Src::Reg(src), Src::Push(word), z, z],
                nsrcs: 2,
                clamp: 0,
                abs: 0,
            })
        }
        FMulV2F16PushSwz {
            dst,
            src,
            swz0,
            word,
        } if dst < 16 && src < 16 && swz0 < 4 && word < 64 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::FMulV2F16 { swz0 },
            srcs: [Src::Reg(src), Src::Push(word), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        }),
        FmaV2F16Push {
            dst,
            src0,
            word,
            src2,
            swz2,
        } if dst < 16 && src0 < 16 && src2 < 16 && swz2 < 4 && word < 64 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::FmaV2F16 { swz2 },
            srcs: [Src::Reg(src0), Src::Push(word), Src::Reg(src2), z],
            nsrcs: 3,
            clamp: 0,
            abs: 0,
        }),
        FMulV2F16 { dst, a, b } if dst < 16 && a < 16 && b < 16 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::FMulV2F16 { swz0: 2 },
            srcs: [Src::Reg(a), Src::Reg(b), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        }),
        FAddV2F16 { dst, a, b } if dst < 16 && a < 16 && b < 16 => Lowered::Alu(AluInst {
            dst,
            kind: AluKind::FAddV2F16,
            srcs: [Src::Reg(a), Src::Reg(b), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        }),
        FmaV2F16Literals { dst, src, mul, add } if dst < 16 && src < 16 => {
            if add == 0x8000_8000 {
                Lowered::Alu(AluInst {
                    dst,
                    kind: AluKind::FMulV2F16 { swz0: 2 },
                    srcs: [Src::Reg(src), Src::Lit(mul), z, z],
                    nsrcs: 2,
                    clamp: 0,
                    abs: 0,
                })
            } else {
                Lowered::Alu(AluInst {
                    dst,
                    kind: AluKind::FmaV2F16 { swz2: 2 },
                    srcs: [Src::Reg(src), Src::Lit(mul), Src::Lit(add), z],
                    nsrcs: 3,
                    clamp: 0,
                    abs: 0,
                })
            }
        }
        SampleDepth => Lowered::Msg(MsgKind::SampleDepth),
        Discard(cmp, left, right) if is_work_reg(left) && is_work_reg(right) => {
            let [left, right] = [left, right].map(Src::Reg);
            Lowered::Msg(MsgKind::Discard { cmp, left, right })
        }
        AlphaTest => Lowered::Msg(MsgKind::AlphaTest),
        AlphaTestF16 { src, hi } if src < 16 => Lowered::Msg(MsgKind::AlphaTestF16 { src, hi }),
        EmitDepth(z) if z < 64 && z != 60 => Lowered::Msg(MsgKind::EmitDepth(z)),
        Blend => Lowered::Msg(MsgKind::Blend(0)),
        BlendTarget(s) if s < 8 => Lowered::Msg(MsgKind::Blend(s)),
        BlendTargetDual(s) if s < 8 => Lowered::Msg(MsgKind::BlendDual(s)),
        BlendTargetF16(s) if s < 8 => Lowered::Msg(MsgKind::BlendF16(s)),
        Label(id) => Lowered::Label(id),
        BranchIfZero {
            cond,
            invert,
            target,
        } if is_work_reg(cond) => Lowered::Msg(MsgKind::BranchZ {
            cond,
            test: if invert { Test::NotZero } else { Test::Zero },
            target,
        }),
        BranchIfAll { cond, target } if is_work_reg(cond) => Lowered::Msg(MsgKind::BranchZ {
            cond,
            test: Test::AllNotZero,
            target,
        }),
        Jump { target } => Lowered::Msg(MsgKind::Jump { target }),
        _ => return None,
    })
}

struct Block {
    labels: Vec<u16>,
    alu: Vec<AluInst>,
    tail: Option<MsgKind>,
    /// What somebody reads behind `alu`, with what `tail` reads.
    live_out: u64,
    /// What somebody reads behind `tail` and comes from before it.
    live_behind: u64,
}

fn can_fold_src_into(inst: &AluInst, replacement: Src) -> bool {
    if !inst.kind.accepts_fau() {
        return false;
    }
    let free_zero = inst.kind.pipe() == Pipe::FmaOnly && inst.kind.fma_zero_sel3();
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
            Src::Lit(0) if free_zero => {}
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
        Src::Lit(0) if free_zero => true,
        Src::Lit(b) => {
            existing_push_pair.is_none()
                && (existing_lits[..lit_count].contains(&b) || lit_count < 2)
        }
        Src::Reg(_) => true,
    }
}

fn can_fuse_cond_select(srcs: [Src; 4]) -> bool {
    // At most 3 distinct registers across `[a, b, yes, no]` (and `a, b` are <= 2).
    let mut regs = [0u8; 3];
    let mut nregs = 0usize;
    let mut push_pair: Option<u8> = None;
    let mut lits = [0u32; 2];
    let mut nlits = 0usize;
    for s in srcs {
        match s {
            Src::Reg(r) => {
                if !regs[..nregs].contains(&r) {
                    if nregs >= 3 {
                        return false;
                    }
                    regs[nregs] = r;
                    nregs += 1;
                }
            }
            Src::Push(w) => {
                let p = w / 2;
                if nlits != 0 || push_pair.is_some_and(|e| e != p) {
                    return false;
                }
                push_pair = Some(p);
            }
            Src::Lit(0) => {} // Free zero selector 3 on FMA CSEL.
            Src::Lit(b) => {
                if push_pair.is_some() {
                    return false;
                }
                if !lits[..nlits].contains(&b) {
                    if nlits >= 2 {
                        return false;
                    }
                    lits[nlits] = b;
                    nlits += 1;
                }
            }
        }
    }
    true
}

// Two nonzero immediates share one 64-bit FAU constant pair. Folding the
// uniform first would leave two literal MOVs, versus one uniform MOV.
fn has_literal_pair(ops: &[AluInst], i: usize) -> bool {
    let fma = &ops[i];
    matches!(fma.kind, AluKind::Fma | AluKind::FNma)
        && fma
            .srcs()
            .iter()
            .filter(|&&s| {
                let Src::Reg(r) = s else {
                    return false;
                };
                ops[..i]
                    .iter()
                    .rev()
                    .take(3)
                    .find(|def| def.dst == r)
                    .is_some_and(|def| {
                        def.kind == AluKind::Move
                            && matches!(def.srcs[0], Src::Lit(bits) if bits != 0)
                    })
            })
            .count()
            == 2
}

/// Fold moves whose consumers can all encode the FAU source. Report whether
/// any uniform was deferred for a second pass.
fn fold_fau_moves(ops: &mut Vec<AluInst>, live_out: u64, defer_shared: bool) -> bool {
    let mut deferred = false;
    let mut i = 0;
    while i < ops.len() {
        if ops[i].kind == AluKind::Move && !matches!(ops[i].srcs[0], Src::Reg(_)) {
            let reg = ops[i].dst;
            let val = ops[i].srcs[0];
            let mut consumers = Vec::new();
            let mut all_ok = true;
            let mut overwritten = false;
            for (j, next) in ops.iter().enumerate().skip(i + 1) {
                if next.reg_mask() & (1 << reg) != 0 {
                    if !can_fold_src_into(next, val) {
                        all_ok = false;
                        break;
                    }
                    consumers.push(j);
                }
                if next.dst == reg {
                    overwritten = true;
                    break;
                }
            }
            if all_ok && !consumers.is_empty() && (overwritten || (live_out & (1 << reg)) == 0) {
                if defer_shared
                    && matches!(val, Src::Push(_))
                    && (consumers.len() > 1 || has_literal_pair(ops, consumers[0]))
                {
                    deferred = true;
                    i += 1;
                    continue;
                }
                for j in consumers {
                    for s in ops[j].srcs_mut() {
                        if *s == Src::Reg(reg) {
                            *s = val;
                        }
                    }
                }
                ops.remove(i);
                continue;
            }
        }
        i += 1;
    }
    deferred
}

/// Whether somebody behind `ops[i]` reads what the register `r` has there. That can
/// be the one that writes to it next.
fn read_behind(ops: &[AluInst], i: usize, r: u8, live_out: u64) -> bool {
    let touches = |op: &&AluInst| op.reg_mask() >> r & 1 != 0 || op.dst == r;
    match ops[i + 1..].iter().find(touches) {
        Some(op) => op.reg_mask() >> r & 1 != 0,
        None => live_out >> r & 1 != 0,
    }
}

/// The operation that reads the result of `ops[i]`, if there is only one and nothing
/// behind the block needs the result.
fn only_use(ops: &[AluInst], i: usize, live_out: u64) -> Option<usize> {
    let r = 1 << ops[i].dst;
    let mut found = None;
    for (j, next) in ops.iter().enumerate().skip(i + 1) {
        if next.reg_mask() & r != 0 && found.replace(j).is_some() {
            return None;
        }
        if 1 << next.dst == r {
            return found;
        }
    }
    found.filter(|_| live_out & r == 0)
}

/// A selection on two comparisons that are joined with "or" or "and" becomes two
/// selections, each on one of them. Then every comparison and its selection are
/// one instruction, and nothing has to join the results.
fn split_selects(ops: &mut [AluInst], live_out: u64) {
    let mut i = 0;
    while i < ops.len() {
        i += 1;
        let joined = ops[i - 1];
        let either = match joined.kind {
            AluKind::FMax => true,
            AluKind::FMin => false,
            _ => continue,
        };
        let [Src::Reg(a), Src::Reg(b)] = [joined.srcs[0], joined.srcs[1]] else {
            continue;
        };
        // The first selection writes to the register of the joined result, so the
        // second one cannot find its comparison there.
        let (a, b) = if a == joined.dst { (b, a) } else { (a, b) };
        let Some(j) = only_use(ops, i - 1, live_out) else {
            continue;
        };
        let select = ops[j];
        let [cond, yes, no, _] = select.srcs;
        if joined.clamp != 0
            || joined.abs != 0
            || !select.kind.selects()
            || cond != Src::Reg(joined.dst)
            || [yes, no].contains(&cond)
        {
            continue;
        }
        // The comparisons, with what they compare. Nobody else reads them.
        let compared = |r: u8| {
            let at = ops[..i - 1].iter().rposition(|op| op.dst == r)?;
            let free = only_use(ops, at, live_out) == Some(i - 1);
            let is_comparison = matches!(ops[at].kind, AluKind::FCompare(_));
            (free && is_comparison).then_some((at, [ops[at].srcs[0], ops[at].srcs[1]]))
        };
        let (Some((_, first)), Some((_, second))) = (compared(a), compared(b)) else {
            continue;
        };
        let between = if either { [yes, cond] } else { [cond, no] };
        // What the selections read must still be there in front of the last one.
        let read = [a, b]
            .map(|r| 1u64 << r)
            .into_iter()
            .fold(0, |all, r| all | r)
            | select.reg_mask() & !(1 << joined.dst);
        let changed = ops[i..j].iter().fold(0u64, |all, op| all | 1 << op.dst);
        if changed & read != 0
            || !can_fuse_cond_select([first[0], first[1], between[0], between[1]])
            || !can_fuse_cond_select([second[0], second[1], yes, no])
        {
            continue;
        }
        let inner = AluInst {
            dst: joined.dst,
            kind: AluKind::Pick,
            srcs: [Src::Reg(b), yes, no, Src::Reg(0)],
            nsrcs: 3,
            clamp: 0,
            abs: 0,
        };
        ops[j].srcs = [Src::Reg(a), between[0], between[1], Src::Reg(0)];
        // It goes right in front of the other one.
        ops[i - 1..j].rotate_left(1);
        ops[j - 1] = inner;
        i -= 1;
    }
}

/// Some messages read constants without a register in between.
fn fold_into_message(b: &mut Block) {
    let Some(mut tail) = b.tail else {
        return;
    };
    let alu = &b.alu;
    let constant = |operand: Src| {
        let inst = alu.iter().rfind(|i| Src::Reg(i.dst) == operand)?;
        let plain = inst.kind == AluKind::Move && inst.clamp == 0 && inst.abs == 0;
        Some(inst.srcs[0]).filter(|src| plain && src.mask() == 0)
    };
    match &mut tail {
        // One tuple has room for two literals or for a pair of constants of the draw.
        MsgKind::Discard { left, right, .. } => {
            let [a, b] = [*left, *right].map(|operand| constant(operand).unwrap_or(operand));
            (*left, *right) = match (a, b) {
                (Src::Push(_), Src::Lit(_)) | (Src::Lit(_), Src::Push(_)) => (*left, b),
                (Src::Push(p), Src::Push(q)) if p / 2 != q / 2 => (*left, b),
                both => both,
            };
        }
        MsgKind::Texc { uv, desc, .. } => {
            let literal = |operand| constant(operand).filter(|src| matches!(src, Src::Lit(_)));
            if let Some(word) = literal(*desc) {
                *desc = word;
                let mut others = uv.iter_mut();
                if let Some((at, number)) = others.find_map(|at| literal(*at).map(|n| (at, n))) {
                    *at = number;
                }
            }
        }
        _ => return,
    }
    b.tail = Some(tail);
    b.live_out = b.live_behind | tail.read_mask();
}

/// Peephole-optimize a single basic block of ALU instructions without altering
/// any live-out register values.
fn peephole_block(ops: &mut Vec<AluInst>, live_out: u64) {
    // 1. Remove trivial self-moves.
    ops.retain(|inst| !(inst.kind == AluKind::Move && inst.srcs[0] == Src::Reg(inst.dst)));

    // 2. A tuple can read either a uniform pair or embedded constants. Folding
    // a hoisted uniform first can force a separate literal move at every use.
    // Give private moves priority, then fold shared uniforms that still fit.
    if fold_fau_moves(ops, live_out, true) {
        fold_fau_moves(ops, live_out, false);
    }

    // 2a. Forward copy-propagate `Move(d <- s)` so `FCompare -> FSelect` fusion
    // sees the true compare/value sources instead of intermediate copy temps.
    for i in 0..ops.len() {
        if ops[i].kind != AluKind::Move {
            continue;
        }
        let Src::Reg(s) = ops[i].srcs[0] else {
            continue;
        };
        let d = ops[i].dst;
        if !is_work_reg(s) || s == d {
            continue;
        }
        for next in ops.iter_mut().skip(i + 1) {
            for src in next.srcs_mut() {
                if *src == Src::Reg(d) {
                    *src = Src::Reg(s);
                }
            }
            if next.dst == d || next.dst == s {
                break;
            }
        }
    }

    split_selects(ops, live_out);

    // 2b. Fuse `FCompare(cmp, a, b)` -> `FSelect(c, yes, no)` into single-op
    // `FCondSelect(cmp, a, b, yes, no)` and `FCompare(cmp, a, b)` -> `FMul(c, k)`
    // (for finite literal `k`) into `FCondSelect(cmp, a, b, k, 0.0)`.
    for i in 0..ops.len() {
        let AluKind::FCompare(cmp) = ops[i].kind else {
            continue;
        };
        let c = ops[i].dst;
        let a = ops[i].srcs[0];
        let b = ops[i].srcs[1];
        let ab_mask = match a {
            Src::Reg(r) => 1u64 << r,
            _ => 0,
        } | match b {
            Src::Reg(r) => 1u64 << r,
            _ => 0,
        };
        let mut consumers: Vec<(usize, Src, Src)> = Vec::new();
        let mut ok = true;
        let mut overwritten = false;
        for (j, next) in ops.iter().enumerate().skip(i + 1) {
            if next.reg_mask() & (1 << c) != 0 {
                if next.kind.selects()
                    && next.srcs[0] == Src::Reg(c)
                    && next.srcs[1] != Src::Reg(c)
                    && next.srcs[2] != Src::Reg(c)
                    && can_fuse_cond_select([a, b, next.srcs[1], next.srcs[2]])
                {
                    consumers.push((j, next.srcs[1], next.srcs[2]));
                } else if next.kind == AluKind::FMul
                    && next.clamp == 0
                    && next.abs == 0
                    && ((next.srcs[0] == Src::Reg(c)
                        && matches!(next.srcs[1], Src::Lit(bits) if f32::from_bits(bits).is_finite()))
                        || (next.srcs[1] == Src::Reg(c)
                            && matches!(next.srcs[0], Src::Lit(bits) if f32::from_bits(bits).is_finite())))
                {
                    let k = if next.srcs[0] == Src::Reg(c) {
                        next.srcs[1]
                    } else {
                        next.srcs[0]
                    };
                    if can_fuse_cond_select([a, b, k, Src::Lit(0)]) {
                        consumers.push((j, k, Src::Lit(0)));
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if next.dst == c {
                overwritten = true;
                break;
            }
            if (ab_mask & (1u64 << next.dst)) != 0 {
                if read_behind(ops, j, c, live_out) {
                    ok = false;
                } else {
                    overwritten = true;
                }
                break;
            }
        }
        // One comparison for several selections fits into both pipes, and so do
        // they.
        let apart = consumers.len() > 1
            && matches!(cmp, FloatCmp::Eq | FloatCmp::Gt | FloatCmp::Ge)
            && consumers.iter().all(|&(j, ..)| ops[j].kind.selects());
        if apart {
            for (j, ..) in consumers {
                ops[j].kind = AluKind::Pick;
            }
        } else if ok && !consumers.is_empty() && (overwritten || (live_out & (1 << c)) == 0) {
            for (j, yes, no) in consumers {
                ops[j].kind = AluKind::FCondSelect(cmp);
                ops[j].srcs = [a, b, yes, no];
                ops[j].nsrcs = 4;
            }
            // Nobody needs the result any more. It must not take the place of what
            // has been compared.
            ops[i] = AluInst::nothing(c);
        }
    }

    // The rest can do without the constant 1.0 if it compares floats.
    for inst in ops.iter_mut() {
        if let AluKind::FCompare(cmp @ (FloatCmp::Eq | FloatCmp::Gt | FloatCmp::Ge)) = inst.kind {
            inst.kind = AluKind::FloatCompare(cmp);
            inst.nsrcs = 2;
        }
    }

    // 2b2. Fuse `Bitwise(Shl | Shr, val, shift)` -> sole consumer
    // `Bitwise(And | Or | Xor, shifted, other)` into a single 3-source
    // `ShiftBitwise { right, op }`.
    for i in 0..ops.len() {
        let right = match ops[i].kind {
            AluKind::Bitwise(Bitwise::Shl) => false,
            AluKind::Bitwise(Bitwise::Shr) => true,
            _ => continue,
        };
        let r = ops[i].dst;
        let val = ops[i].srcs[0];
        let shift = ops[i].srcs[1];
        let vs_mask = match val {
            Src::Reg(x) => 1u64 << x,
            _ => 0,
        } | match shift {
            Src::Reg(x) => 1u64 << x,
            _ => 0,
        };
        let mut single: Option<usize> = None;
        let mut ok = true;
        let mut overwritten = false;
        for (j, next) in ops.iter().enumerate().skip(i + 1) {
            if next.reg_mask() & (1 << r) != 0 {
                if single.is_some() {
                    ok = false;
                    break;
                }
                single = Some(j);
            }
            if next.dst == r {
                overwritten = true;
                break;
            }
            if single.is_none() && (vs_mask & (1u64 << next.dst)) != 0 {
                ok = false;
                break;
            }
        }
        if ok
            && (overwritten || (live_out & (1 << r)) == 0)
            && let Some(j) = single
            && let AluKind::Bitwise(bw) = ops[j].kind
            && let Some(op) = match bw {
                Bitwise::And => Some(ShiftBitOp::And),
                Bitwise::Or => Some(ShiftBitOp::Or),
                Bitwise::Xor => Some(ShiftBitOp::Xor),
                _ => None,
            }
            && (ops[j].srcs[0] == Src::Reg(r) || ops[j].srcs[1] == Src::Reg(r))
            && ops[j].srcs[0] != ops[j].srcs[1]
        {
            let other = if ops[j].srcs[0] == Src::Reg(r) {
                ops[j].srcs[1]
            } else {
                ops[j].srcs[0]
            };
            if can_fuse_cond_select([val, other, shift, Src::Lit(0)]) {
                ops[j].kind = AluKind::ShiftBitwise { right, op };
                ops[j].srcs = [val, other, shift, Src::Reg(0)];
                ops[j].nsrcs = 3;
                // The value to shift must still be there.
                ops[i] = AluInst::nothing(r);
            }
        }
    }

    // 2b2a. Fuse `Bitwise(Xor, x, u32::MAX)` -> consumer `Bitwise(Xor, a, r)`
    // into `BitwiseEquiv(a, x)` (`LSHIFT_XOR.i32.not`, `0x327000`).
    for i in 0..ops.len() {
        if ops[i].kind != AluKind::Bitwise(Bitwise::Xor) {
            continue;
        }
        let x = if ops[i].srcs[1] == Src::Lit(u32::MAX) {
            ops[i].srcs[0]
        } else if ops[i].srcs[0] == Src::Lit(u32::MAX) {
            ops[i].srcs[1]
        } else {
            continue;
        };
        let Src::Reg(xr) = x else {
            continue;
        };
        let r = ops[i].dst;
        if r == xr {
            continue;
        }
        for next in ops.iter_mut().skip(i + 1) {
            if next.reg_mask() & (1 << r) != 0
                && next.kind == AluKind::Bitwise(Bitwise::Xor)
                && (next.srcs[0] == Src::Reg(r) || next.srcs[1] == Src::Reg(r))
            {
                let other = if next.srcs[0] == Src::Reg(r) {
                    next.srcs[1]
                } else {
                    next.srcs[0]
                };
                if matches!(other, Src::Reg(o) if o != r) {
                    next.kind = AluKind::BitwiseEquiv;
                    next.srcs[0] = other;
                    next.srcs[1] = x;
                }
            }
            if next.dst == r || next.dst == xr {
                break;
            }
        }
    }

    // 2b2b. An unsigned conversion can pick a byte or a half by itself. None of
    // them has a sign bit, so a signed conversion gives the same.
    for i in 0..ops.len() {
        let AluInst {
            kind,
            srcs: [a, b, shift, _],
            dst: r,
            ..
        } = ops[i];
        let ends = |mask: Src| match mask {
            Src::Lit(0xff) => Some(AluKind::U8ToF32(0)),
            Src::Lit(0xffff) => Some(AluKind::U16ToF32(0)),
            _ => None,
        };
        let (x, part) = match kind {
            AluKind::Bitwise(Bitwise::And) => match (ends(a), ends(b)) {
                (_, Some(part)) => (a, part),
                (Some(part), _) => (b, part),
                _ => continue,
            },
            AluKind::Bitwise(Bitwise::Shr) => match b {
                Src::Lit(16) => (a, AluKind::U16ToF32(1)),
                Src::Lit(24) => (a, AluKind::U8ToF32(3)),
                _ => continue,
            },
            AluKind::ShiftBitwise {
                right: true,
                op: ShiftBitOp::And,
            } => match (b, shift) {
                (Src::Lit(0xff), Src::Lit(s @ (8 | 16 | 24))) => (a, AluKind::U8ToF32(s as u8 / 8)),
                (Src::Lit(0xffff), Src::Lit(16)) => (a, AluKind::U16ToF32(1)),
                _ => continue,
            },
            _ => continue,
        };
        // The conversion would find what is left of it in the register of `x`.
        let Src::Reg(xr) = x else {
            continue;
        };
        if r == xr {
            continue;
        }
        for next in ops.iter_mut().skip(i + 1) {
            if matches!(next.kind, AluKind::IntegerToFloat { .. }) && next.srcs[0] == Src::Reg(r) {
                next.kind = part;
                next.srcs[0] = x;
            }
            if next.dst == r || next.dst == xr {
                break;
            }
        }
    }

    // 2b3. Fold `FAbs(x)` (no clamp) into consumer source `.abs` modifiers
    // when all consumers support `.abs` and `x` is not overwritten in between.
    for i in 0..ops.len() {
        if ops[i].kind != AluKind::FAbs || ops[i].clamp != 0 {
            continue;
        }
        let r = ops[i].dst;
        let x = ops[i].srcs[0];
        let Src::Reg(xr) = x else {
            continue;
        };
        let mut consumers: Vec<usize> = Vec::new();
        let mut ok = true;
        let mut overwritten = false;
        for (j, next) in ops.iter().enumerate().skip(i + 1) {
            if next.reg_mask() & (1 << r) != 0 {
                if !next.kind.supports_abs() {
                    ok = false;
                    break;
                }
                consumers.push(j);
            }
            if next.dst == r {
                overwritten = true;
                break;
            }
            if next.dst == xr {
                if read_behind(ops, j, r, live_out) {
                    ok = false;
                } else {
                    overwritten = true;
                }
                break;
            }
        }
        if ok && !consumers.is_empty() && (overwritten || (live_out & (1 << r)) == 0) {
            for j in consumers {
                let n = usize::from(ops[j].nsrcs);
                for k in 0..n {
                    if ops[j].srcs[k] == Src::Reg(r) {
                        ops[j].srcs[k] = x;
                        ops[j].abs |= 1 << k;
                    }
                }
            }
        }
    }

    // 2b4. Fuse `RoundEven(x)` / `Floor(x)` -> `FloatToInt { signed, round: 3 }`
    // into hardware rounding mode `0` (`rte`) or `2` (`rtn`).
    for i in 0..ops.len() {
        let new_round = match ops[i].kind {
            AluKind::RoundEven => 0u8,
            AluKind::Floor => 2u8,
            _ => continue,
        };
        let r = ops[i].dst;
        let Src::Reg(xr) = ops[i].srcs[0] else {
            continue;
        };
        let mut consumers: Vec<usize> = Vec::new();
        let mut ok = true;
        let mut overwritten = false;
        for (j, next) in ops.iter().enumerate().skip(i + 1) {
            if next.reg_mask() & (1 << r) != 0 {
                if matches!(next.kind, AluKind::FloatToInt { round: 3, .. })
                    && next.srcs[0] == Src::Reg(r)
                {
                    consumers.push(j);
                } else {
                    ok = false;
                    break;
                }
            }
            if next.dst == r {
                overwritten = true;
                break;
            }
            if next.dst == xr {
                if read_behind(ops, j, r, live_out) {
                    ok = false;
                } else {
                    overwritten = true;
                }
                break;
            }
        }
        if ok && !consumers.is_empty() && (overwritten || (live_out & (1 << r)) == 0) {
            for j in consumers {
                if let AluKind::FloatToInt { signed, .. } = ops[j].kind {
                    ops[j].kind = AluKind::FloatToInt {
                        signed,
                        round: new_round,
                    };
                    ops[j].srcs[0] = Src::Reg(xr);
                }
            }
        }
    }

    // 2b4. Fold `FMin(FMax(x, -1.0), 1.0)` -> `.clamp_m1_1` onto the producer of `x`.
    for i in 0..ops.len() {
        if !ops[i].kind.supports_clamp() || ops[i].clamp != 0 {
            continue;
        }
        let limits = |op: &AluInst, kind: AluKind, r: u8, limit: f32| {
            let pair = [Src::Reg(r), Src::Lit(limit.to_bits())];
            let srcs = [op.srcs[0], op.srcs[1]];
            op.kind == kind
                && op.clamp == 0
                && op.abs == 0
                && (srcs == pair || srcs == [pair[1], pair[0]])
        };
        if let Some(j) = only_use(ops, i, live_out)
            && limits(&ops[j], AluKind::FMax, ops[i].dst, -1.0)
            && let Some(k) = only_use(ops, j, live_out)
            && limits(&ops[k], AluKind::FMin, ops[j].dst, 1.0)
        {
            ops[i].clamp = 2;
            for (at, from) in [(j, ops[i].dst), (k, ops[j].dst)] {
                let zero = Src::Reg(0);
                ops[at] = AluInst {
                    dst: ops[at].dst,
                    kind: AluKind::Move,
                    srcs: [Src::Reg(from), zero, zero, zero],
                    nsrcs: 1,
                    clamp: 0,
                    abs: 0,
                };
            }
        }
    }

    // 2c. Fold `FMax(x, 0.0)` -> `.clamp_0_inf` and `FMin(clamp_0_inf(x), 1.0)`
    // -> `.clamp_0_1` directly onto `Fma`/`FNma`/`FMul`/`FAdd`/`FSub`/`FMin`/`FMax` producers.
    for pass in 0..2 {
        // Forward copy-propagate `Move(d <- s)` so clamp folding sees the true producer.
        for i in 0..ops.len() {
            if ops[i].kind != AluKind::Move {
                continue;
            }
            let Src::Reg(s) = ops[i].srcs[0] else {
                continue;
            };
            let d = ops[i].dst;
            if !is_work_reg(s) || s == d {
                continue;
            }
            for next in ops.iter_mut().skip(i + 1) {
                for src in next.srcs_mut() {
                    if *src == Src::Reg(d) {
                        *src = Src::Reg(s);
                    }
                }
                if next.dst == d || next.dst == s {
                    break;
                }
            }
        }
        let mut live = live_out;
        let mut keep = vec![false; ops.len()];
        for i in (0..ops.len()).rev() {
            if (live & (1 << ops[i].dst)) != 0 {
                keep[i] = true;
                live = (live & !(1 << ops[i].dst)) | ops[i].reg_mask();
            }
        }
        let mut ki = 0usize;
        ops.retain(|_| {
            let k = keep[ki];
            ki += 1;
            k
        });
        let want_clamp = if pass == 0 { 0u8 } else { 1u8 };
        let next_clamp = if pass == 0 { 1u8 } else { 3u8 };
        let want_kind = if pass == 0 {
            AluKind::FMax
        } else {
            AluKind::FMin
        };
        let want_lit = if pass == 0 {
            0.0f32.to_bits()
        } else {
            1.0f32.to_bits()
        };
        for i in 0..ops.len() {
            if !ops[i].kind.supports_clamp() || ops[i].clamp != want_clamp {
                continue;
            }
            let r = ops[i].dst;
            let mut single: Option<usize> = None;
            let mut multiple = false;
            let mut overwritten = false;
            for (j, next) in ops.iter().enumerate().skip(i + 1) {
                if next.reg_mask() & (1 << r) != 0 {
                    if single.is_some() {
                        multiple = true;
                        break;
                    }
                    single = Some(j);
                }
                if next.dst == r {
                    overwritten = true;
                    break;
                }
            }
            if !multiple
                && (overwritten || (live_out & (1 << r)) == 0)
                && let Some(j) = single
                && ops[j].kind == want_kind
                && ops[j].abs == 0
                && ((ops[j].srcs[0] == Src::Reg(r) && ops[j].srcs[1] == Src::Lit(want_lit))
                    || (ops[j].srcs[1] == Src::Reg(r) && ops[j].srcs[0] == Src::Lit(want_lit)))
            {
                ops[i].clamp = next_clamp;
                ops[j].kind = AluKind::Move;
                ops[j].srcs = [Src::Reg(r), Src::Reg(0), Src::Reg(0), Src::Reg(0)];
                ops[j].nsrcs = 1;
                ops[j].clamp = 0;
                ops[j].abs = 0;
            }
        }
        // Coalesce standalone `FMax(x, 0.0)` + `FMin(r, 1.0)` (or reversed) when `x`
        // came from outside the block (or a non-ALU message like `TEXS_2D`) into a
        // single `FAdd.clamp_0_1(x, -0.0)` on `Pipe::Either` instead of 2 `AddOnly` ops.
        if pass == 1 {
            let zero = 0.0f32.to_bits();
            let one = 1.0f32.to_bits();
            let neg_zero = (-0.0f32).to_bits();
            let match_const = |op: &AluInst, kind: AluKind, lit: u32| -> Option<u8> {
                if op.kind != kind || op.clamp != 0 || op.abs != 0 {
                    return None;
                }
                match (op.srcs[0], op.srcs[1]) {
                    (Src::Reg(r), Src::Lit(l)) | (Src::Lit(l), Src::Reg(r)) if l == lit => Some(r),
                    _ => None,
                }
            };
            for i in 0..ops.len() {
                let (x, second_kind, second_lit) =
                    if let Some(x) = match_const(&ops[i], AluKind::FMax, zero) {
                        (x, AluKind::FMin, one)
                    } else if let Some(x) = match_const(&ops[i], AluKind::FMin, one) {
                        (x, AluKind::FMax, zero)
                    } else {
                        continue;
                    };
                let r = ops[i].dst;
                let mut single: Option<usize> = None;
                let mut multiple = false;
                let mut overwritten = false;
                for (j, next) in ops.iter().enumerate().skip(i + 1) {
                    if next.reg_mask() & (1 << r) != 0 {
                        if single.is_some() {
                            multiple = true;
                            break;
                        }
                        single = Some(j);
                    }
                    if next.dst == r {
                        overwritten = true;
                        break;
                    }
                }
                if !multiple
                    && (overwritten || (live_out & (1 << r)) == 0)
                    && let Some(j) = single
                    && match_const(&ops[j], second_kind, second_lit) == Some(r)
                {
                    ops[i].kind = AluKind::FAdd;
                    ops[i].srcs = [Src::Reg(x), Src::Lit(neg_zero), Src::Reg(0), Src::Reg(0)];
                    ops[i].nsrcs = 2;
                    ops[i].clamp = 3;
                    ops[i].abs = 0;
                    ops[j].kind = AluKind::Move;
                    ops[j].srcs = [Src::Reg(r), Src::Reg(0), Src::Reg(0), Src::Reg(0)];
                    ops[j].nsrcs = 1;
                    ops[j].clamp = 0;
                    ops[j].abs = 0;
                }
            }
        }
        // Coalesce `Move(d <- r)` produced by pass 0 so pass 1 sees the updated producer.
        ops.retain(|inst| !(inst.kind == AluKind::Move && inst.srcs[0] == Src::Reg(inst.dst)));
        let n = ops.len();
        if n > 1 {
            let mut live_after = vec![0u64; n];
            let mut live = live_out;
            for idx in (0..n).rev() {
                live_after[idx] = live;
                live = (live & !(1 << ops[idx].dst)) | ops[idx].reg_mask();
            }
            let mut m = 1;
            while m < ops.len() {
                if ops[m].kind == AluKind::Move
                    && let Src::Reg(t) = ops[m].srcs[0]
                    && t != ops[m].dst
                    && (live_after[m] & (1 << t)) == 0
                {
                    let d = ops[m].dst;
                    let mut producer = None;
                    let mut ok = true;
                    for k in (0..m).rev() {
                        if ops[k].dst == t {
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
                        live_after.remove(m);
                        continue;
                    }
                }
                m += 1;
            }
        }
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
            // Find the immediately preceding writer `k` of `t`. If `d` is written or
            // `t` is read strictly between `k` and `m`, we cannot coalesce directly.
            // If only `d` is *read* between `k` and `m`, we can still sink `k` right
            // before `m` (when `k`'s source registers are not overwritten in `k..m`)
            // and retarget it directly to `d`, eliminating back-edge loop moves.
            let mut producer = None;
            let mut d_read_between = false;
            let mut written_between = 0u64;
            let mut ok = true;
            for k in (0..m).rev() {
                if ops[k].dst == t {
                    // `k` itself may read `d` (fine, reads happen before write).
                    if !d_read_between || (ops[k].reg_mask() & written_between) == 0 {
                        producer = Some(k);
                    }
                    break;
                }
                if ops[k].dst == d || (ops[k].reg_mask() & (1 << t)) != 0 {
                    ok = false;
                    break;
                }
                if (ops[k].reg_mask() & (1 << d)) != 0 {
                    d_read_between = true;
                }
                written_between |= 1u64 << ops[k].dst;
            }
            if ok && let Some(k) = producer {
                if d_read_between {
                    let mut inst = ops.remove(k);
                    inst.dst = d;
                    ops[m - 1] = inst;
                } else {
                    ops[k].dst = d;
                    ops.remove(m);
                }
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

/// Constants of a clause, two words each. They need no memory of their own, because
/// the scheduler copies them for every trial.
#[derive(Clone, Copy, Debug, Default)]
struct Constants {
    words: [(u32, Option<u32>); 8],
    len: usize,
}

impl Constants {
    fn push(&mut self, pair: (u32, Option<u32>)) {
        self.insert(self.len, pair);
    }

    fn insert(&mut self, at: usize, pair: (u32, Option<u32>)) {
        self.words.copy_within(at..self.len, at + 1);
        self.words[at] = pair;
        self.len += 1;
    }

    fn remove(&mut self, at: usize) -> (u32, Option<u32>) {
        let pair = self[at];
        self.words.copy_within(at + 1..self.len, at);
        self.len -= 1;
        pair
    }
}

impl std::ops::Deref for Constants {
    type Target = [(u32, Option<u32>)];
    fn deref(&self) -> &Self::Target {
        &self.words[..self.len]
    }
}

impl std::ops::DerefMut for Constants {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.words[..self.len]
    }
}

#[derive(Clone, Debug, Default)]
struct ConstPool {
    slots: Constants,
    /// The word whose upper half is the distance of the branch.
    branch: Option<usize>,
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
    /// The constant of a clause that has nothing but a branch.
    fn of_branch() -> Self {
        let mut slots = Constants::default();
        slots.push((0, Some(0)));
        Self {
            slots,
            branch: Some(0),
        }
    }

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
        for i in (start..count)
            .step_by(2)
            .filter(|&i| Some(i) != self.branch)
        {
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
        srcs: [ResolvedSrc; 4],
        nsrcs: u8,
        clamp: u8,
        abs: u8,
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
    Option<[ResolvedSrc; 4]>,
    Option<[ResolvedSrc; 4]>,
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

    let mut inspect = |inst: &AluInst, is_fma: bool| -> Option<()> {
        let free_zero = is_fma && inst.kind.fma_zero_sel3();
        for &s in inst.srcs() {
            match s {
                Src::Push(w) => {
                    let p = w / 2;
                    if push_pair.is_some_and(|e| e != p) || n_lits != 0 {
                        return None;
                    }
                    push_pair = Some(p);
                }
                Src::Lit(0) if free_zero => {}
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
        inspect(f, true)?;
    }
    if let Some(a) = add {
        inspect(a, false)?;
    }

    let wants_lane_id = fma.is_some_and(|f| f.kind == AluKind::LaneId);
    if wants_lane_id && (push_pair.is_some() || n_lits != 0) {
        return None;
    }

    let mut next_consts = consts.clone();
    let (fau, lit_sels) = if wants_lane_id {
        (FauUse::Special(1), [0u32; 2])
    } else if let Some(pair) = push_pair {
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

    let map_inst = |inst: &AluInst, is_fma: bool| -> [ResolvedSrc; 4] {
        let free_zero = is_fma && inst.kind.fma_zero_sel3();
        let mut out = [ResolvedSrc::Reg(0); 4];
        for (idx, &s) in inst.srcs().iter().enumerate() {
            out[idx] = match s {
                Src::Reg(r) => ResolvedSrc::Reg(r),
                Src::Push(w) => ResolvedSrc::Sel(4 + u32::from(w & 1)),
                Src::Lit(0) if free_zero => ResolvedSrc::Sel(3),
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

    Some((
        fau,
        next_consts,
        fma.map(|f| map_inst(f, true)),
        add.map(|a| map_inst(a, false)),
    ))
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
                | MsgKind::VaryingAddress { .. } => &srcs[..2],
                MsgKind::VaryingAddressOf { .. }
                | MsgKind::AttributeOf { .. }
                | MsgKind::StoreVarying(_)
                | MsgKind::StoreIdvsPosition
                | MsgKind::Texc { .. }
                | MsgKind::EmitDepth(_) => &srcs[..3],
                MsgKind::Sample2D(_)
                | MsgKind::Sample2DInto { .. }
                | MsgKind::Sample2DF16 { .. }
                | MsgKind::LoadUniform { .. }
                | MsgKind::ThreadLocal { .. }
                | MsgKind::LoadTile { .. }
                | MsgKind::SampleDepth
                | MsgKind::Discard { .. }
                | MsgKind::AlphaTest
                | MsgKind::AlphaTestF16 { .. } => &srcs[..2],
                MsgKind::Blend(_) | MsgKind::BlendDual(_) | MsgKind::BlendF16(_) => &srcs[..1],
                MsgKind::BranchZ { .. } | MsgKind::WorkgroupAddress { .. } => &srcs[..1],
                MsgKind::Atomic { .. } => &srcs[..3],
                MsgKind::Memory { .. } | MsgKind::Exchange { .. } => &srcs[..2],
                MsgKind::Jump { .. } | MsgKind::Barrier | MsgKind::End => &srcs[..0],
                MsgKind::Interpolate
                | MsgKind::InterpolateClip(_)
                | MsgKind::InterpolateFlat(_)
                | MsgKind::InterpolateInto { .. }
                | MsgKind::FragCoordInto { .. }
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
        Some(SlotOp::Alu {
            kind,
            srcs,
            nsrcs,
            clamp,
            abs,
        }) => {
            let s0 = if nsrcs > 0 { sel_of(srcs[0]) } else { 0 };
            let s1 = if nsrcs > 1 { sel_of(srcs[1]) } else { 0 };
            let s2 = if nsrcs > 2 { sel_of(srcs[2]) } else { 0 };
            let s3 = if nsrcs > 3 { sel_of(srcs[3]) } else { 0 };
            let cbits = u32::from(clamp) << 15;
            let abs0 = u32::from(abs & 1);
            let abs1 = u32::from((abs >> 1) & 1);
            let abs2 = u32::from((abs >> 2) & 1);
            match kind {
                AluKind::Fma => {
                    cbits | (abs0 << 12) | (abs1 << 19) | (abs2 << 20) | s0 | (s1 << 3) | (s2 << 6)
                }
                AluKind::FNma => {
                    cbits
                        | (abs0 << 12)
                        | (abs1 << 19)
                        | (abs2 << 20)
                        | s0
                        | (s1 << 3)
                        | (s2 << 6)
                        | (1 << 17)
                }
                AluKind::FMul => {
                    cbits | (abs0 << 12) | (abs1 << 19) | 0x040000 | (3 << 6) | s0 | (s1 << 3)
                }
                AluKind::FmaV2F16 { swz2 } => {
                    0x400000
                        | (2 << 9)
                        | (2 << 11)
                        | (u32::from(swz2 & 3) << 19)
                        | s0
                        | (s1 << 3)
                        | (s2 << 6)
                }
                AluKind::FMulV2F16 { swz0 } => {
                    0x400000
                        | (u32::from(swz0 & 3) << 9)
                        | (2 << 11)
                        | (2 << 19)
                        | (1 << 18)
                        | (3 << 6)
                        | s0
                        | (s1 << 3)
                }
                AluKind::FAdd => cbits | (abs0 << 12) | (abs1 << 6) | 0x2c0000 | s0 | (s1 << 3),
                AluKind::FSub => cbits | (abs0 << 12) | (abs1 << 6) | 0x2c0100 | s0 | (s1 << 3),
                AluKind::FAddV2F16 => 0x6c0000 | (2 << 9) | (2 << 11) | s0 | (s1 << 3),
                AluKind::Move => 0x701968 | s0,
                AluKind::Floor => 0x70c428 | s0,
                AluKind::RoundEven => 0x70c028 | s0,
                AluKind::FrexpeLog => 0x701e28 | s0,
                AluKind::FAddLScale => 0x70f400 | s0 | (s1 << 3),
                AluKind::Bits(Bits::Reversed) => 0x701fc0 | s0,
                AluKind::Bits(Bits::Ones) => 0x73c6d8 | s0,
                AluKind::Bits(Bits::LeadingZeros) => 0x701fd0 | s0,
                // Bifrost v7 IADDC.i32 with a zero carry-in (FMA selector 3)
                // is the wrapping 32-bit sum on either signedness.
                AluKind::IAdd => 0x27fc00 | s0 | (s1 << 3) | (3 << 6),
                AluKind::ISub => 0x27fe00 | s0 | (s1 << 3) | (3 << 6),
                AluKind::IMul => 0x73c0c0 | s0 | (s1 << 3),
                AluKind::Bitwise(bw) => match bw {
                    Bitwise::AShr => 0x335018 | s0 | (s1 << 6),
                    Bitwise::Shl => 0x317000 | s0 | (3 << 3) | (s1 << 6),
                    Bitwise::Shr => 0x307000 | s0 | (3 << 3) | (s1 << 6),
                    Bitwise::And => 0x319000 | s0 | (s1 << 3) | (3 << 6),
                    Bitwise::Or => 0x317000 | s0 | (s1 << 3) | (3 << 6),
                    Bitwise::Xor => 0x325000 | s0 | (s1 << 3) | (3 << 6),
                },
                AluKind::BitwiseEquiv => 0x327000 | s0 | (s1 << 3) | (3 << 6),
                AluKind::ShiftBitwise { right, op } => {
                    let base = match (right, op) {
                        (false, ShiftBitOp::And) => 0x319000,
                        (false, ShiftBitOp::Or) => 0x317000,
                        (false, ShiftBitOp::Xor) => 0x325000,
                        (true, ShiftBitOp::And) => 0x309000,
                        (true, ShiftBitOp::Or) => 0x307000,
                        (true, ShiftBitOp::Xor) => 0x321000,
                    };
                    base | s0 | (s1 << 3) | (s2 << 6)
                }
                AluKind::FAbs => cbits | 0x2c0000 | s0 | (3 << 3) | (1 << 8) | (1 << 12),
                AluKind::FCompare(cmp) => {
                    0x2e0000 | ((cmp as u32) << 12) | s0 | (s1 << 3) | (s2 << 6) | (3 << 9)
                }
                // FCMP.f32 with 1.0 for true.
                AluKind::FloatCompare(cmp) => 0x250000 | ((cmp as u32) << 13) | s0 | (s1 << 3),
                AluKind::FSelect | AluKind::Pick => {
                    0x2e1000 | s0 | (3 << 3) | (s1 << 6) | (s2 << 9)
                }
                AluKind::FCondSelect(cmp) => {
                    0x2e0000 | ((cmp as u32) << 12) | s0 | (s1 << 3) | (s2 << 6) | (s3 << 9)
                }
                AluKind::ClampIndex => 0x2e7000 | s0 | (s1 << 3) | (3 << 6) | (s0 << 9),
                AluKind::USelectLt => 0x2e7000 | s0 | (s1 << 3) | (s2 << 6) | (s0 << 9),
                AluKind::LaneId => 0x70196c,
                AluKind::AtomicResult(op) => 0x6ee400 | u32::from(op) << 6 | s0 | (s1 << 3),
                AluKind::WorkgroupAddress => 0x701500 | (2 << 3) | s0,
                // ATOM_C_RETURN.i32
                AluKind::Atomic(op) => 0x2f6000 | u32::from(op) << 9 | s0 | (s1 << 3) | (s2 << 6),
                _ => return None,
            }
        }
        Some(SlotOp::Msg(..)) => return None,
    };

    // Encode 20-bit ADD slot.
    let add_bits: u32 = match tuple.add {
        None => ADD_NOP,
        Some(SlotOp::Alu {
            kind,
            srcs,
            nsrcs,
            clamp,
            abs,
        }) => {
            let s0 = if nsrcs > 0 { sel_of(srcs[0]) } else { 0 };
            let s1 = if nsrcs > 1 { sel_of(srcs[1]) } else { 0 };
            let s2 = if nsrcs > 2 { sel_of(srcs[2]) } else { 0 };
            let cbits = u32::from(clamp) << 11;
            let abs0 = u32::from(abs & 1);
            let abs1 = u32::from((abs >> 1) & 1);
            match kind {
                AluKind::FAdd => cbits | (abs0 << 15) | (abs1 << 6) | 0x20000 | s0 | (s1 << 3),
                AluKind::FSub => cbits | (abs0 << 15) | (abs1 << 6) | 0x20100 | s0 | (s1 << 3),
                AluKind::FAddV2F16 => 0xa0000 | (2 << 9) | (2 << 11) | s0 | (s1 << 3),
                AluKind::FAbs => cbits | 0x10000 | s0 | (s0 << 3) | (1 << 6) | (1 << 15),
                AluKind::Move => 0x3d968 | s0,
                AluKind::FloatCompare(cmp) => 0x34000 | ((cmp as u32) << 6) | s0 | (s1 << 3),
                AluKind::FMax => cbits | (abs0 << 15) | (abs1 << 6) | s0 | (s1 << 3),
                AluKind::FMin => cbits | (abs0 << 15) | (abs1 << 6) | 0x10000 | s0 | (s1 << 3),
                AluKind::IAdd => 0xbc600 | s0 | (s1 << 3),
                AluKind::ISub => 0xbd600 | s0 | (s1 << 3),
                AluKind::Floor => 0x3ec28 | s0,
                AluKind::RoundEven => 0x3e828 | s0,
                AluKind::Reciprocal => 0x66000 | s0,
                AluKind::ReciprocalSqrt => 0x66100 | s0,
                AluKind::SinTable => 0x67a80 | s0,
                AluKind::CosTable => 0x67a88 | s0,
                AluKind::IntegerToFloat { signed } => (if signed { 0x3cbc0 } else { 0x3cbc8 }) | s0,
                AluKind::U8ToF32(lane) => 0x3cb88 | u32::from(lane) << 4 | s0,
                AluKind::U16ToF32(lane) => 0x3cce8 | u32::from(lane) << 4 | s0,
                AluKind::FloatToInt { signed, round } => {
                    (if signed { 0x3c980 } else { 0x3c988 }) | (u32::from(round) << 4) | s0
                }
                AluKind::FloatToIntNearest => 0x3c980 | s0,
                AluKind::FExp => 0x66ac0 | s0 | (s1 << 3),
                AluKind::FrexpeLog => 0x3de28 | s0,
                AluKind::FLogD => 0x66340 | s0,
                AluKind::Scale => 0x74c00 | s0 | (s1 << 3),
                // Any other bit would count, too.
                AluKind::Pick => 0x74200 | s2 | (s1 << 3) | (s0 << 6),
                AluKind::ClperOld => 0x3f0c0 | s0 | (s1 << 3),
                _ => return None,
            }
        }
        Some(SlotOp::Msg(msg, srcs)) => match msg {
            MsgKind::Attribute(idx) => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x43800 | s0 | (s1 << 3) | (u32::from(idx) << 6)
            }
            MsgKind::AttributeInto {
                index: idx,
                reg_fmt,
                ..
            } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x41800 | (u32::from(reg_fmt) << 13) | s0 | (s1 << 3) | (u32::from(idx) << 6)
            }
            // LD_ATTR
            MsgKind::AttributeOf { reg_fmt, .. } => {
                let [s0, s1, s2] = [0, 1, 2].map(|i| sel_of(srcs[i]));
                0x41c00 | (u32::from(reg_fmt) << 13) | s0 | (s1 << 3) | (s2 << 6)
            }
            // LEA_ATTR_IMM and LEA_ATTR. The registers have f32, or whatever the
            // descriptor has.
            MsgKind::VaryingAddress { index, words } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let base = if words { 0xc8000 } else { 0xc0800 };
                base | s0 | (s1 << 3) | (u32::from(index) << 6)
            }
            MsgKind::VaryingAddressOf { words, .. } => {
                let [s0, s1, s2] = [0, 1, 2].map(|i| sel_of(srcs[i]));
                (if words { 0xc8400 } else { 0xc0c00 }) | s0 | (s1 << 3) | (s2 << 6)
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
            // LD_VAR_FLAT_IMM.auto or LD_VAR_IMM.f32.
            MsgKind::InterpolateInto {
                slot, lanes, flat, ..
            } => {
                let base = if flat { 0xcf803 } else { 0x50004 };
                base | (u32::from(slot) << 3) | (u32::from(lanes - 1) << 8)
            }
            MsgKind::PointCoord => 0x528a4,
            MsgKind::FragCoordInto { w, .. } => 0x528a4 | (if w { 2 } else { 3 }) << 3,
            MsgKind::Sample2D(idx) => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x58000 | s0 | (s1 << 3) | (u32::from(idx) << 6) | (u32::from(idx) << 10)
            }
            MsgKind::Sample2DInto {
                unit: idx, skip, ..
            } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                0x58000
                    | s0
                    | (s1 << 3)
                    | (u32::from(idx) << 6)
                    | (u32::from(skip) << 9)
                    | (u32::from(idx) << 10)
            }
            MsgKind::Texc { .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let s2 = sel_of(srcs[2]);
                0xd7000 | s0 | (s1 << 3) | (s2 << 6)
            }
            MsgKind::ThreadLocal { store, .. } => {
                // v7 ISA.xml LOAD.i32 / STORE.i32, seg=TL (7). EC0 is the
                // complete 64-bit byte offset, as in polygon::emit::memory.
                let opcode = if store { 0x62c00 } else { 0x60c00 };
                opcode | (7 << 6) | sel_of(srcs[0]) | (sel_of(srcs[1]) << 3)
            }
            MsgKind::LoadUniform { quad, .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                (if quad { 0x61040 } else { 0x60c40 }) | s0 | (s1 << 3)
            }
            // LOAD.i32, .i64, .i96 and .i128, and STORE with the same sizes.
            MsgKind::Memory {
                store,
                words,
                place,
                ..
            } => {
                let sizes = if store {
                    [0x62c00, 0x62e00, 0x65c00, 0x61200]
                } else {
                    [0x60c00, 0x60e00, 0x65400, 0x61000]
                };
                let segment = match place {
                    Place::Global => 1 << 6,
                    Place::Workgroup => 2 << 6,
                    Place::Private => 7 << 6,
                };
                sizes[usize::from(words) - 1] | segment | sel_of(srcs[0]) | (sel_of(srcs[1]) << 3)
            }
            // ATOM_CX
            MsgKind::Atomic { .. } => {
                let [s0, s1, s2] = [0, 1, 2].map(|i| sel_of(srcs[i]));
                0xd7400 | s0 | (s1 << 3) | (s2 << 6)
            }
            MsgKind::Exchange { compare, place, .. } => {
                let base = if compare { 0x644c0 } else { 0x640c0 };
                let segment = u32::from(place == Place::Workgroup) << 9;
                base | segment | sel_of(srcs[0]) | (sel_of(srcs[1]) << 3)
            }
            MsgKind::WorkgroupAddress { .. } => 0x3d500 | (2 << 3) | sel_of(srcs[0]),
            MsgKind::Barrier => 0xd7874,
            MsgKind::End => ADD_NOP,
            MsgKind::LoadTile { .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let s2 = sel_of(srcs[2]);
                0xcb000 | (3 << 9) | s0 | (s1 << 3) | (s2 << 6)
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
            MsgKind::Discard { cmp, .. } => {
                let s0 = sel_of(srcs[0]);
                let s1 = sel_of(srcs[1]);
                let compare = match cmp {
                    DiscardComparison::Equal => 0,
                    DiscardComparison::NotEqual => 1,
                    DiscardComparison::Less => 2,
                    DiscardComparison::LessEqual => 3,
                };
                0xc8c00 | (compare << 6) | s0 | (s1 << 3)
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
            MsgKind::EmitDepth(_) => {
                let s0 = sel_of(srcs[0]); // depth (f32)
                let s1 = sel_of(srcs[1]); // unused stencil slot (z-only)
                let s2 = sel_of(srcs[2]); // r60 coverage
                0xd7c00 | s0 | (s1 << 3) | (s2 << 6)
            }
            MsgKind::Blend(_) | MsgKind::BlendDual(_) | MsgKind::BlendF16(_) => {
                let s0 = sel_of(srcs[0]); // r60 coverage
                0xca960 | s0
            }
            MsgKind::BranchZ { test, .. } => {
                let s0 = sel_of(srcs[0]);
                let operation = match test {
                    Test::Zero => 0x6f808,
                    Test::NotZero => 0x6f800,
                    Test::AllNotZero => 0x6f638,
                };
                operation | s0 | (5 << 6)
            }
            MsgKind::Jump { .. } => 0x6fe34 | (5 << 6),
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
    labels: Vec<u16>,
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
            labels: Vec::new(),
            tuples: Vec::with_capacity(8),
            consts: ConstPool::default(),
            msg: None,
            sync_reads: 0,
            sync_writes: 0,
        }
    }

    /// The tuples and constants of this clause with one more constant, the
    /// distance of a branch, if there is room for it in a clause of `n` tuples.
    /// The distance is the upper half of a word. The word `beside` has a lower
    /// half only, which joins it. Of the two words of a pair the first one alone
    /// can be relative to the program counter, so another constant may have to go
    /// to the second one.
    fn with_distance(
        &self,
        n: usize,
        beside: Option<usize>,
    ) -> Option<(Vec<ScheduledTuple>, ConstPool)> {
        let start = usize::from(ec0_packed(n));
        let mut slots = self.consts.slots;
        let low = beside.map_or(0, |k| slots.remove(k).0);
        if slots.len() < start {
            slots.push((0, Some(0)));
        }
        let branch = slots.len() - (slots.len() - start) % 2;
        slots.insert(branch, (low, Some(0)));
        if slots.len() > max_const_slots(n) {
            return None;
        }
        let place = |k: usize| match beside {
            Some(joined) if joined == k => branch,
            _ => {
                let k = k - usize::from(beside.is_some_and(|joined| joined < k));
                k + usize::from(k >= branch)
            }
        };
        let mut tuples = self.tuples.clone();
        for tuple in &mut tuples {
            if let FauUse::ConstSlot(k) = &mut tuple.fau {
                *k = place(*k);
            }
        }
        let branch = Some(branch);
        Some((tuples, ConstPool { slots, branch }))
    }
}

// TL fills always occupy a standalone clause. Start a fill before independent
// arithmetic, preserving all message order and all accesses to its register.
// A bounded scan keeps the pass linear even for very long shaders.
fn hoist_private_loads(clauses: &mut [Clause]) {
    for i in 1..clauses.len() {
        let Some(MsgKind::ThreadLocal {
            reg, store: false, ..
        }) = clauses[i].msg
        else {
            continue;
        };
        if !clauses[i].labels.is_empty() {
            continue;
        }
        let mut start = i;
        while start > i.saturating_sub(4) {
            let prev = &clauses[start - 1];
            // Another path can come in at a label.
            if !prev.labels.is_empty()
                || prev.msg.is_some()
                || (prev.sync_reads | prev.sync_writes) & (1 << reg) != 0
            {
                break;
            }
            start -= 1;
        }
        clauses[start..=i].rotate_right(1);
    }
}

/// Standalone TL clause: `(reg, offset, store)`. A host with a single tuple has an
/// instruction beside the message.
fn standalone_private(c: &Clause) -> Option<(u8, u16, bool)> {
    match c.msg {
        Some(MsgKind::ThreadLocal { reg, offset, store })
            if c.tuples.len() == 1 && c.tuples[0].fma.is_none() && c.labels.is_empty() =>
        {
            Some((reg, offset, store))
        }
        _ => None,
    }
}

/// Registers the last two tuples of `c` commit to the register file. Their
/// writes may still be in flight when a message at the clause end issues.
fn tail_writes(c: &Clause) -> u64 {
    c.tuples
        .iter()
        .rev()
        .take(2)
        .flat_map(|t| t.phys_wr)
        .flatten()
        .fold(0, |m, r| m | (1u64 << r))
}

/// Fold standalone TL clauses into neighbouring ALU clauses as the message
/// tuple at their end (or in the free ADD slot of their last tuple). A host
/// issues no message of its own and never commits the TL register in its last
/// two tuples, so the message sees settled registers.
///
/// A fill moves to the end of an earlier host when every clause it passes
/// leaves its register alone and issues at most TL messages to other words
/// through other registers. A store attaches to the clause that precedes it,
/// else to the clause that follows it when that clause does not write the
/// stored register (the store then issues one clause later, before any other
/// message).
fn attach_private_messages(clauses: &mut Vec<Clause>) {
    let mut out: Vec<Clause> = Vec::with_capacity(clauses.len());
    for c in clauses.drain(..) {
        if let Some((reg, offset, store)) = standalone_private(&c) {
            let msg = c.msg.unwrap();
            let bit = 1u64 << reg;
            let mut lo = out.len();
            if !store {
                // Earliest host whose successors the fill may pass.
                while lo > 0 && out.len() - lo < 4 {
                    let x = &out[lo - 1];
                    let passable = x.labels.is_empty()
                        && (x.sync_reads | x.sync_writes) & bit == 0
                        && match x.msg {
                            None => true,
                            Some(MsgKind::ThreadLocal {
                                reg: r, offset: o, ..
                            }) => r != reg && o != offset,
                            Some(_) => false,
                        };
                    if !passable {
                        break;
                    }
                    lo -= 1;
                }
                lo = lo.saturating_sub(1);
            } else {
                lo = lo.saturating_sub(1);
            }
            let attached = (lo..out.len()).any(|h| {
                let host = &mut out[h];
                host.msg.is_none()
                    && !host.tuples.is_empty()
                    && tail_writes(host) & bit == 0
                    && attach_private_message(host, msg, reg, offset)
            });
            if attached {
                continue;
            }
        }
        out.push(c);
    }
    // A store left alone may still ride at the end of the following clause.
    let mut i = 0;
    while i + 1 < out.len() {
        if let Some((reg, offset, true)) = standalone_private(&out[i])
            && let next = &out[i + 1]
            && next.labels.is_empty()
            && next.msg.is_none()
            && !next.tuples.is_empty()
            && (next.sync_writes | tail_writes(next)) & (1u64 << reg) == 0
        {
            let msg = out[i].msg.unwrap();
            if attach_private_message(&mut out[i + 1], msg, reg, offset) {
                out.remove(i);
                continue;
            }
        }
        i += 1;
    }
    *clauses = out;
}

fn attach_private_message(host: &mut Clause, msg: MsgKind, reg: u8, offset: u16) -> bool {
    let fau_of = |f: FauUse| match f {
        FauUse::None | FauUse::Zero => 0,
        FauUse::Uniform(p) => 0x80 + p,
        FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
        FauUse::Special(v) => v,
    };
    let n = host.tuples.len();
    let last = host.tuples[n - 1];
    // Merge into the last tuple's idle ADD slot, else append a message tuple.
    let merge = last.add.is_none()
        && last.phys_wr[0] != Some(reg)
        && last.logical_wr[0] != Some(reg)
        && matches!(last.fau, FauUse::None | FauUse::ConstSlot(_));
    for merge in [merge, false] {
        let len = if merge { n } else { n + 1 };
        if len > 8 {
            continue;
        }
        let mut consts = host.consts.clone();
        let want = (u32::from(offset), Some(0));
        let k = if let Some(k) = consts.slots.iter().position(|&s| s == want) {
            k
        } else if consts.slots.len() < max_const_slots(len) {
            consts.slots.push(want);
            consts.slots.len() - 1
        } else {
            continue;
        };
        if merge && last.fau != FauUse::None && last.fau != FauUse::ConstSlot(k) {
            continue;
        }
        let Some(mut mt) = build_msg_tuple(msg, last.logical_wr) else {
            return false;
        };
        mt.fau = FauUse::ConstSlot(k);
        let fau_b = CONST_FAU_BASE[k];
        let t0_fau = fau_of(host.tuples[0].fau);
        let tuple = if merge {
            ScheduledTuple {
                fma: last.fma,
                add: mt.add,
                fau: mt.fau,
                logical_wr: [last.logical_wr[0], None],
                phys_wr: [last.phys_wr[0], None],
                alu_ids: [last.alu_ids[0], None],
            }
        } else {
            mt
        };
        let ok = if merge && n == 1 {
            pack_tuple_bits(&tuple, tuple.phys_wr, true, fau_b).is_some()
        } else {
            let prev = if merge {
                host.tuples[n - 2].phys_wr
            } else {
                last.phys_wr
            };
            let t0 = &host.tuples[0];
            pack_tuple_bits(&tuple, prev, false, fau_b).is_some()
                && pack_tuple_bits(t0, tuple.phys_wr, true, t0_fau).is_some()
        };
        if !ok {
            continue;
        }
        if merge {
            host.tuples[n - 1] = tuple;
        } else {
            host.tuples.push(tuple);
        }
        host.consts = consts;
        host.msg = Some(msg);
        host.sync_reads |= msg.read_mask();
        return true;
    }
    false
}

fn clause_quadwords(n_tuples: usize, const_count: usize) -> usize {
    let instr_quads = n_tuples
        - if n_tuples >= 7 {
            2
        } else if n_tuples >= 4 {
            1
        } else {
            0
        };
    let packed_ec0 = ec0_packed(n_tuples);
    let eff = if packed_ec0 {
        const_count.max(1)
    } else {
        const_count
    };
    let const_quads = (eff - usize::from(packed_ec0)).div_ceil(2);
    instr_quads + const_quads
}

fn build_msg_tuple(msg: MsgKind, prev_logical: [Option<u8>; 2]) -> Option<ScheduledTuple> {
    let (mut srcs, fau) = match msg {
        MsgKind::Attribute(_) | MsgKind::AttributeInto { .. } | MsgKind::VaryingAddress { .. } => (
            [
                ResolvedSrc::Reg(61),
                ResolvedSrc::Reg(62),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        MsgKind::VaryingAddressOf { reg, .. } | MsgKind::AttributeOf { reg, .. } => (
            [
                ResolvedSrc::Reg(61),
                ResolvedSrc::Reg(62),
                ResolvedSrc::Reg(reg),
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
        | MsgKind::InterpolateInto { .. }
        | MsgKind::FragCoordInto { .. }
        | MsgKind::PointCoord => ([ResolvedSrc::Reg(0); 3], FauUse::Special(0)),
        MsgKind::Sample2D(_) | MsgKind::SampleDepth => (
            [
                ResolvedSrc::Reg(8),
                ResolvedSrc::Reg(9),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        // Their operands can be constants, which need a place in the clause.
        MsgKind::Discard { .. } | MsgKind::Texc { .. } => return None,
        MsgKind::Sample2DInto { uv, .. } | MsgKind::Sample2DF16 { uv, .. } => (
            [
                ResolvedSrc::Reg(uv[0]),
                ResolvedSrc::Reg(uv[1]),
                ResolvedSrc::Reg(0),
            ],
            FauUse::None,
        ),
        MsgKind::ThreadLocal { .. } => (
            [
                ResolvedSrc::Sel(4),
                ResolvedSrc::Sel(5),
                ResolvedSrc::Reg(0),
            ],
            FauUse::ConstSlot(0),
        ),
        // The upper half of the address is zero.
        MsgKind::Memory { address, .. } | MsgKind::Exchange { address, .. } => (
            [
                ResolvedSrc::Reg(address),
                ResolvedSrc::Sel(4),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Zero,
        ),
        MsgKind::Atomic { reg, address, .. } => (
            [
                ResolvedSrc::Reg(address),
                ResolvedSrc::Sel(4),
                ResolvedSrc::Reg(reg),
            ],
            FauUse::Zero,
        ),
        // The other half would make the upper half of the address from this,
        // which nobody needs.
        MsgKind::WorkgroupAddress { src, .. } => ([ResolvedSrc::Reg(src); 3], FauUse::None),
        MsgKind::Barrier | MsgKind::End => ([ResolvedSrc::Reg(0); 3], FauUse::None),
        MsgKind::LoadUniform {
            addr_lo, hi_word, ..
        } => (
            [
                ResolvedSrc::Reg(addr_lo),
                ResolvedSrc::Sel(4 + u32::from(hi_word & 1)),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Uniform(hi_word / 2),
        ),
        MsgKind::LoadTile { pixel, cov, .. } => (
            [
                ResolvedSrc::Reg(pixel),
                ResolvedSrc::Reg(cov),
                ResolvedSrc::Sel(4),
            ],
            FauUse::ConstSlot(0),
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
        MsgKind::EmitDepth(z) => (
            [
                ResolvedSrc::Reg(z),
                ResolvedSrc::Reg(z),
                ResolvedSrc::Reg(60),
            ],
            FauUse::None,
        ),
        MsgKind::Blend(slot) | MsgKind::BlendDual(slot) | MsgKind::BlendF16(slot) => (
            [
                ResolvedSrc::Reg(60),
                ResolvedSrc::Reg(0),
                ResolvedSrc::Reg(0),
            ],
            FauUse::Special(8 + slot),
        ),
        MsgKind::BranchZ { cond, .. } => (
            [
                ResolvedSrc::Reg(cond),
                ResolvedSrc::Sel(5),
                ResolvedSrc::Reg(0),
            ],
            FauUse::ConstSlot(0),
        ),
        MsgKind::Jump { .. } => (
            [
                ResolvedSrc::Sel(5),
                ResolvedSrc::Reg(0),
                ResolvedSrc::Reg(0),
            ],
            FauUse::ConstSlot(0),
        ),
    };

    let n = match msg {
        MsgKind::Sample2D(_)
        | MsgKind::Sample2DInto { .. }
        | MsgKind::Sample2DF16 { .. }
        | MsgKind::SampleDepth
        | MsgKind::AlphaTest
        | MsgKind::AlphaTestF16 { .. } => 2,
        MsgKind::LoadUniform { .. }
        | MsgKind::Memory { store: false, .. }
        | MsgKind::BranchZ { .. } => 1,
        MsgKind::AttributeOf { .. } | MsgKind::VaryingAddressOf { .. } => 3,
        _ => 0,
    };
    if n > 0 && !apply_prev_passthrough(&mut srcs[..n], prev_logical, Some(60)) {
        return None;
    }

    let wr = msg.reg_write();
    // These take both pipes, with the same sources.
    let half = |kind, nsrcs| SlotOp::Alu {
        kind,
        srcs: [srcs[0], srcs[1], srcs[2], ResolvedSrc::Reg(0)],
        nsrcs,
        clamp: 0,
        abs: 0,
    };
    let (fma, wr) = match msg {
        MsgKind::Atomic { op, .. } => (Some(half(AluKind::Atomic(op), 3)), [None; 2]),
        MsgKind::WorkgroupAddress { .. } => (Some(half(AluKind::WorkgroupAddress, 1)), [wr, None]),
        _ => (None, [None, wr]),
    };
    Some(ScheduledTuple {
        fma,
        add: Some(SlotOp::Msg(msg, srcs)),
        fau,
        logical_wr: wr,
        phys_wr: wr,
        alu_ids: [None, None],
    })
}

/// A message that can read constants, in a tuple of its own behind those of the
/// clause, or beside the last instruction, whose result it can take. In this case the
/// constants are those in front of that tuple, and `written` says whether somebody else
/// needs the result.
fn message_tuple(
    msg: MsgKind,
    beside: Option<(&AluInst, usize, bool)>,
    before: Option<&ScheduledTuple>,
    consts: &ConstPool,
    limit: usize,
) -> Option<(ScheduledTuple, ConstPool)> {
    let (operands, nsrcs) = match msg {
        MsgKind::Discard { left, right, .. } => ([left, right, Src::Reg(0)], 2),
        MsgKind::Texc { uv, desc, .. } => ([uv[0], uv[1], desc], 3),
        _ => return None,
    };
    let inst = beside.map(|(inst, ..)| inst);
    let result = inst.map(|inst| inst.dst);
    let written = beside.is_some_and(|(.., written)| written);
    if let Some(result) = result {
        // What the message reads from the registers must be there before this tuple,
        // and its answer must not meet the result.
        let handed = msg.stage_t_mask() >> result & 1 != 0;
        if !handed && msg.read_mask() >> result & 1 != 0
            || written && msg.async_write_mask() >> result & 1 != 0
        {
            return None;
        }
    }
    // The operands have the same choice as those of any addition.
    let reads = AluInst {
        dst: 0,
        kind: AluKind::FAdd,
        srcs: [operands[0], operands[1], operands[2], Src::Reg(0)],
        nsrcs,
        clamp: 0,
        abs: 0,
    };
    let (fau, consts, fma, srcs) = resolve_fau_and_srcs(inst, Some(&reads), consts, limit)?;
    let logical = before.map_or([None; 2], |t| t.logical_wr);
    let mut srcs = srcs?;
    let own = &mut srcs[..usize::from(nsrcs)];
    for src in own.iter_mut() {
        if result.is_some_and(|result| *src == ResolvedSrc::Reg(result)) {
            *src = ResolvedSrc::Sel(3);
        }
    }
    apply_prev_passthrough(own, logical, None);
    let fma = match (inst, fma) {
        (Some(inst), Some(mut srcs)) => {
            apply_prev_passthrough(&mut srcs[..usize::from(inst.nsrcs)], logical, None);
            Some(SlotOp::Alu {
                kind: inst.kind,
                srcs,
                nsrcs: inst.nsrcs,
                clamp: inst.clamp,
                abs: inst.abs,
            })
        }
        _ => None,
    };
    let tuple = ScheduledTuple {
        fma,
        add: Some(SlotOp::Msg(msg, [srcs[0], srcs[1], srcs[2]])),
        fau,
        logical_wr: [result, None],
        phys_wr: [result.filter(|_| written), None],
        alu_ids: [beside.map(|(_, id, _)| id), None],
    };
    Some((tuple, consts))
}

/// Whether the last tuple fits behind the others, which then have its writes in
/// the first one.
fn fits_behind(tuples: &[ScheduledTuple], last: &ScheduledTuple) -> bool {
    let byte = |fau: FauUse| match fau {
        FauUse::None | FauUse::Zero => 0,
        FauUse::Uniform(p) => 0x80 + p,
        FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
        FauUse::Special(v) => v,
    };
    let written = tuples.last().unwrap_or(last).phys_wr;
    pack_tuple_bits(last, written, tuples.is_empty(), byte(last.fau)).is_some()
        && tuples
            .first()
            .is_none_or(|t| pack_tuple_bits(t, last.phys_wr, true, byte(t.fau)).is_some())
}

/// The tuples and constants of a clause that has a branch in the free ADD slot of
/// its last tuple. The distance is the upper half of a constant whose lower half
/// can serve the instruction in the FMA slot. The branch can read what that one
/// computes.
fn branch_beside(
    clause: &Clause,
    ops: &[AluInst],
    msg: MsgKind,
    is_dead_beyond: &impl Fn(usize, Option<usize>) -> bool,
) -> Option<(Vec<ScheduledTuple>, ConstPool)> {
    let n = clause.tuples.len();
    let last = clause.tuples.last()?;
    let id = last.alu_ids[0].filter(|_| last.add.is_none())?;
    let beside = match last.fau {
        FauUse::None => None,
        FauUse::ConstSlot(k) if clause.consts.slots[k].1.is_none() => Some(k),
        _ => return None,
    };
    let (mut tuples, consts) = clause.with_distance(n, beside)?;
    let slot = consts.branch?;
    let mut tuple = tuples.pop()?;

    let before = (n >= 2).then(|| &tuples[n - 2]);
    let logical = before.map_or([None; 2], |t| t.logical_wr);
    let branch = build_msg_tuple(msg, logical)?;
    let Some(SlotOp::Msg(_, mut srcs)) = branch.add else {
        return None;
    };
    if let MsgKind::BranchZ { cond, .. } = msg
        && ops[id].dst == cond
    {
        // The result of the same tuple.
        srcs[0] = ResolvedSrc::Sel(3);
        if is_dead_beyond(id, None) {
            tuple.phys_wr[0] = None;
        }
    }
    tuple.add = Some(SlotOp::Msg(msg, srcs));
    tuple.fau = FauUse::ConstSlot(slot);
    let byte = |fau: FauUse| match fau {
        FauUse::None | FauUse::Zero => 0,
        FauUse::Uniform(p) => 0x80 + p,
        FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
        FauUse::Special(v) => v,
    };
    let written = before.map_or(tuple.phys_wr, |t| t.phys_wr);
    pack_tuple_bits(&tuple, written, n == 1, byte(tuple.fau))?;
    if n > 1 {
        let first = &tuples[0];
        pack_tuple_bits(first, tuple.phys_wr, true, byte(first.fau))?;
    }
    tuples.push(tuple);
    Some((tuples, consts))
}

/// The order that the instructions of a block have to keep.
struct Order {
    /// Words of a row, which has a bit for each instruction.
    width: usize,
    /// For each instruction a row with those that have to come later. Behind all of
    /// these there are as many rows with those that read its result.
    rows: Vec<u64>,
    /// Whether another instruction writes to the same register later.
    overwritten: Vec<bool>,
}

impl Order {
    /// The order with the number of instructions that have to come before each.
    fn new(ops: &[AluInst]) -> (Self, Vec<u32>) {
        let (m, width) = (ops.len(), ops.len().div_ceil(64));
        let mut order = Self {
            width,
            rows: vec![0; 2 * m * width],
            overwritten: vec![false; m],
        };
        let mut waits = vec![0; m];
        // Who has read each register since somebody wrote to it, and who that was.
        let mut readers = vec![0u64; 64 * width];
        let mut writer = [None::<usize>; 64];
        for (i, inst) in ops.iter().enumerate() {
            let (word, bit) = (i / 64, 1u64 << (i % 64));
            let mut after = |before: usize, reads: bool| {
                if reads {
                    order.rows[(m + before) * width + word] |= bit;
                }
                let row = &mut order.rows[before * width + word];
                waits[i] += u32::from(*row & bit == 0);
                *row |= bit;
            };
            let mut reads = inst.reg_mask();
            while reads != 0 {
                let r = reads.trailing_zeros() as usize;
                reads &= reads - 1;
                if let Some(before) = writer[r] {
                    after(before, true);
                }
                readers[r * width + word] |= bit;
            }
            let d = usize::from(inst.dst);
            let row = &mut readers[d * width..][..width];
            ones(row).filter(|&r| r != i).for_each(|r| after(r, false));
            row.fill(0);
            if let Some(before) = writer[d].replace(i) {
                after(before, false);
                order.overwritten[before] = true;
            }
        }
        (order, waits)
    }

    /// Those that have to come after `i`.
    fn after(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        ones(&self.rows[i * self.width..][..self.width])
    }

    /// Those that read the result of `i`.
    fn readers(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        ones(&self.rows[(self.overwritten.len() + i) * self.width..][..self.width])
    }
}

/// The numbers of the bits that are set, from the lowest.
fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(k, &word)| {
        let mut left = word;
        std::iter::from_fn(move || {
            let bit = (left != 0).then(|| left.trailing_zeros() as usize)?;
            left &= left - 1;
            Some(64 * k + bit)
        })
    })
}

fn schedule_block(block: &Block, clauses: &mut Vec<Clause>) -> Result<(), Error> {
    let ops = &block.alu;
    let m = ops.len();
    if m == 0 {
        if let Some(msg) = block.tail {
            let mut c = Clause::new();
            let own = message_tuple(msg, None, None, &c.consts, max_const_slots(1));
            let t = match own {
                Some((tuple, consts)) => {
                    c.consts = consts;
                    tuple
                }
                None => build_msg_tuple(msg, [None, None]).ok_or(Error::InvalidJob)?,
            };
            if matches!(msg, MsgKind::BranchZ { .. } | MsgKind::Jump { .. }) {
                c.consts = ConstPool::of_branch();
            } else if matches!(msg, MsgKind::LoadTile { .. }) {
                c.consts.slots.push((0x010e_d000, None));
            } else if let MsgKind::ThreadLocal { offset, .. } = msg {
                c.consts.slots.push((u32::from(offset), Some(0)));
            }
            c.tuples.push(t);
            c.msg = Some(msg);
            c.sync_reads = msg.read_mask();
            clauses.push(c);
        }
        return Ok(());
    }

    let (order, mut in_deg) = Order::new(ops);

    // Backward critical-path heights (boost chains feeding `block.tail` so address
    // computations become ready early enough to dual-issue with independent ALU ops).
    let tail_reads = block.tail.map_or(0, MsgKind::read_mask);
    let branches = matches!(block.tail, Some(MsgKind::BranchZ { .. }));
    // The message can share the tuple of one of its operands.
    let handed = block.tail.map_or(0, MsgKind::stage_t_mask);
    let last = {
        let can = |i: &usize| {
            let kind = ops[*i].kind;
            handed >> ops[*i].dst & 1 != 0 && kind.can_fma() && order.after(*i).next().is_none()
        };
        let all = || (0..m).rev().filter(can);
        let only = all().find(|&i| ops[i].kind.pipe() == Pipe::FmaOnly);
        only.or_else(|| all().next())
    };
    let mut height = vec![1u32; m];
    for i in (0..m).rev() {
        let mut h = if tail_reads & (1u64 << ops[i].dst) != 0 && !order.overwritten[i] {
            let free = || ops[i].kind.can_fma() && order.after(i).next().is_none();
            if Some(i) == last || branches && free() {
                // A branch can share the tuple of what it tests.
                height[i] = 0;
                continue;
            }
            2
        } else {
            0
        };
        for v in order.after(i) {
            h = h.max(height[v]);
        }
        height[i] = h + 1;
    }

    let mut ready: Vec<usize> = (0..m).filter(|&i| in_deg[i] == 0).collect();
    // Those of them that the second pipe can do, the best ones first.
    let mut adds: Vec<usize> = Vec::new();
    let mut scheduled = vec![false; m];
    let mut remaining = m;

    let mut cur = Clause::new();
    let mut snaps: Vec<(ConstPool, Option<[Option<u8>; 2]>)> = Vec::with_capacity(8);

    // Helper: check if `u`'s register write is dead once only `sole_reader` consumes it.
    let is_dead_beyond = |u: usize, sole_reader: Option<usize>| -> bool {
        let d = ops[u].dst;
        let has_other_raw = order.readers(u).any(|v| Some(v) != sole_reader);
        if has_other_raw {
            return false;
        }
        if let Some(sr) = sole_reader
            && ops[sr].dst == d
        {
            return true;
        }
        order.overwritten[u] || (block.live_out & (1 << d)) == 0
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
                clamp: fi.clamp,
                abs: fi.abs,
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
            // CLPER_OLD reads the data of another lane from its registers. It
            // cannot see a value that has not been written to one yet.
            if ai.kind == AluKind::ClperOld && !matches!(asrcs[0], ResolvedSrc::Reg(_)) {
                return None;
            }
            Some(SlotOp::Alu {
                kind: ai.kind,
                srcs: asrcs,
                nsrcs: ai.nsrcs,
                clamp: ai.clamp,
                abs: ai.abs,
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
    // pop the ADD op (and if needed the FMA op too, when `add_id` was required to
    // elide `prev`'s 2nd write) back into `ready` so the last tuple writes <= 1 reg.
    let undo_last_add = |cur: &mut Clause,
                         snaps: &mut Vec<(ConstPool, Option<[Option<u8>; 2]>)>,
                         scheduled: &mut [bool],
                         in_deg: &mut [u32],
                         ready: &mut Vec<usize>,
                         remaining: &mut usize| {
        let reopen = |id: usize,
                      scheduled: &mut [bool],
                      in_deg: &mut [u32],
                      ready: &mut Vec<usize>,
                      remaining: &mut usize| {
            scheduled[id] = false;
            *remaining += 1;
            for v in order.after(id) {
                if in_deg[v] == 0 {
                    ready.retain(|&x| x != v);
                }
                in_deg[v] += 1;
            }
            ready.push(id);
        };
        while let Some(last) = cur.tuples.last().copied() {
            if !(last.phys_wr[0].is_some() && last.phys_wr[1].is_some()) {
                break;
            }
            let add_id = last.alu_ids[1].expect("2-write tuple must have ADD alu id");
            let fma_id = last.alu_ids[0].expect("2-write tuple must have FMA alu id");
            reopen(add_id, scheduled, in_deg, ready, remaining);

            cur.tuples.pop();
            let (base_consts, old_prev_phys) = snaps.pop().unwrap_or_default();
            if let (Some(prev), Some(old_phys)) = (cur.tuples.last_mut(), old_prev_phys) {
                prev.phys_wr = old_phys;
            }
            let prev_logical = cur.tuples.last().map_or([None, None], |t| t.logical_wr);
            let mut ep = cur.tuples.last().map_or([None, None], |t| t.phys_wr);
            if let Some(prev) = cur.tuples.last() {
                for pipe in 0..2 {
                    if ep[pipe].is_none() {
                        continue;
                    }
                    let Some(prev_alu) = prev.alu_ids[pipe] else {
                        continue;
                    };
                    let all_consumed_here =
                        order.readers(prev_alu).all(|v| scheduled[v] || v == fma_id);
                    let overwritten_here = ops[fma_id].dst == ops[prev_alu].dst;
                    if all_consumed_here
                        && (overwritten_here
                            || order.overwritten[prev_alu]
                            || (block.live_out & (1 << ops[prev_alu].dst)) == 0)
                    {
                        ep[pipe] = None;
                    }
                }
            }
            let first = cur.tuples.is_empty();
            let limit = max_const_slots(cur.tuples.len() + 1);
            if let Some((rebuilt, next_c)) = try_build_tuple(
                Some(fma_id),
                None,
                false,
                false,
                prev_logical,
                ep,
                first,
                &base_consts,
                limit,
            ) {
                if let Some(prev) = cur.tuples.last_mut() {
                    prev.phys_wr = ep;
                }
                cur.consts = next_c;
                cur.tuples.push(rebuilt);
                snaps.push((base_consts, old_prev_phys));
                break;
            }
            // Re-open `fma_id` too and unwind one tuple (with exact restored `base_consts`).
            reopen(fma_id, scheduled, in_deg, ready, remaining);
            cur.consts = base_consts;
        }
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

    let tail_standalone = block.tail.is_none_or(MsgKind::standalone);
    'outer: loop {
        while remaining > 0 {
            let ti = cur.tuples.len();
            if ti == 8 {
                undo_last_add(
                    &mut cur,
                    &mut snaps,
                    &mut scheduled,
                    &mut in_deg,
                    &mut ready,
                    &mut remaining,
                );
                clauses.push(cur);
                cur = Clause::new();
                snaps.clear();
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
                        // or has taken it in the same tuple, and `prev_alu.dst` is
                        // overwritten later (or not live-out).
                        let all_consumed_here = order
                            .readers(prev_alu)
                            .all(|v| scheduled[v] || Some(v) == fma_id || Some(v) == add_id);
                        let overwritten_here = [fma_id, add_id]
                            .into_iter()
                            .flatten()
                            .any(|id| ops[id].dst == ops[prev_alu].dst);
                        if all_consumed_here
                            && (overwritten_here
                                || order.overwritten[prev_alu]
                                || (block.live_out & (1 << ops[prev_alu].dst)) == 0)
                        {
                            ep[pipe] = None;
                        }
                    }
                    ep
                };

            // Try building the best valid tuple for slot `ti`.
            let mut chosen: Option<(ScheduledTuple, ConstPool, [Option<u8>; 2])> = None;
            let mut chosen_height: u32 = 0;
            adds.clear();

            // First try picking an FMA-capable primary from `ready`, then pairing an ADD op.
            for &fma_id in &ready {
                if !ops[fma_id].kind.can_fma() {
                    continue;
                }
                let mut best_pair: Option<(ScheduledTuple, ConstPool, [Option<u8>; 2])> = None;

                // 1. Try same-cycle `T` forwarding into an ADD consumer!
                let mut defer_for_stage_t = false;
                for cand in order.readers(fma_id) {
                    if scheduled[cand] || in_deg[cand] != 1 || !ops[cand].kind.allows_stage_t() {
                        continue;
                    }
                    let elide_fma = is_dead_beyond(fma_id, Some(cand));
                    let ep = effective_prev_phys(Some(fma_id), Some(cand));
                    // On tuple 7 (or when finishing the block without a tail), disallow 2 physical writes.
                    let is_last_possible = ti == 7 || (remaining == 2 && tail_standalone);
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
                if best_pair.is_none() && !(ti == 7 || (remaining == 2 && tail_standalone)) {
                    if adds.is_empty() {
                        adds.extend(ready.iter().filter(|&&id| ops[id].kind.can_add()));
                        adds.sort_by_key(|&id| {
                            let add_only = u32::from(ops[id].kind.pipe() == Pipe::AddOnly);
                            std::cmp::Reverse((add_only, height[id]))
                        });
                    }
                    for &add_id in adds.iter().filter(|&&id| id != fma_id) {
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

                if let Some(bp) = best_pair {
                    if bp.0.add.is_some() {
                        chosen = Some(bp);
                        break;
                    }
                    if chosen.is_none() {
                        chosen_height = height[fma_id];
                        chosen = Some(bp);
                        if ti == 7 || (remaining == 2 && tail_standalone) {
                            break;
                        }
                    }
                }
                if chosen.is_some() && height[fma_id] + 2 < chosen_height {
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
                snaps.push((cur.consts.clone(), cur.tuples.last().map(|t| t.phys_wr)));
                if let Some(prev) = cur.tuples.last_mut() {
                    prev.phys_wr = ep;
                }
                for id in tuple.alu_ids.into_iter().flatten() {
                    scheduled[id] = true;
                    remaining -= 1;
                    ready.retain(|&x| x != id);
                    cur.sync_reads |= ops[id].reg_mask();
                    cur.sync_writes |= 1 << ops[id].dst;
                }
                for id in tuple.alu_ids.into_iter().flatten() {
                    for v in order.after(id) {
                        in_deg[v] -= 1;
                        if !scheduled[v] && in_deg[v] == 0 {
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
                    &mut snaps,
                    &mut scheduled,
                    &mut in_deg,
                    &mut ready,
                    &mut remaining,
                );
                clauses.push(cur);
                cur = Clause::new();
                snaps.clear();
            }
        }

        // All ALU ops in the block are scheduled. Attach or emit the tail message.
        if let Some(msg) = block.tail {
            let mut attached = false;
            let is_branch = matches!(msg, MsgKind::BranchZ { .. } | MsgKind::Jump { .. });
            if let MsgKind::Discard { .. } | MsgKind::Texc { .. } = msg {
                let n = cur.tuples.len();
                let free = cur.tuples.last().filter(|t| t.add.is_none());
                let beside = free.and_then(|t| t.alu_ids[0]).and_then(|id| {
                    let (consts, _) = snaps.last()?;
                    let needed = !is_dead_beyond(id, None) && {
                        // Nobody else may want it behind the message.
                        let handed = msg.stage_t_mask() >> ops[id].dst & 1 != 0;
                        !handed || block.live_behind >> ops[id].dst & 1 != 0
                    };
                    let (front, limit) = (&cur.tuples[..n - 1], max_const_slots(n));
                    let inst = Some((&ops[id], id, needed));
                    let (last, consts) = message_tuple(msg, inst, front.last(), consts, limit)?;
                    fits_behind(front, &last).then_some((n - 1, last, consts))
                });
                let (tuples, limit) = (&cur.tuples[..], max_const_slots(n + 1));
                let alone = || {
                    let consts = &cur.consts;
                    let (last, consts) =
                        message_tuple(msg, None, tuples.last(), consts, limit).filter(|_| n < 8)?;
                    fits_behind(tuples, &last).then_some((n, last, consts))
                };
                if let Some((at, last, consts)) = beside.or_else(alone) {
                    cur.tuples.truncate(at);
                    cur.tuples.push(last);
                    cur.consts = consts;
                    cur.msg = Some(msg);
                    cur.sync_reads |= msg.read_mask();
                    attached = true;
                }
            }
            // Try co-issuing `msg` in the ADD slot of a trailing FMA-only tuple
            // when `msg` has no synchronous register write or hazard with it.
            if !msg.standalone()
                && !is_branch
                && msg.reg_write().is_none()
                && let Some(&last) = cur.tuples.last()
                && last.fma.is_some()
                && last.add.is_none()
                && last.alu_ids[1].is_none()
                && let Some(fid) = last.alu_ids[0]
            {
                let f_dst = 1u64 << ops[fid].dst;
                // The message can take the result before it gets to its register,
                // and then often nobody needs it there.
                let handed = msg.stage_t_mask() & f_dst != 0;
                let written = !handed || block.live_behind & f_dst != 0;
                let hazards = match handed {
                    true => 0,
                    false => msg.read_mask() | msg.async_read_mask(),
                };
                // The answer comes when the tuple has read its operands.
                if f_dst & hazards == 0 && !(written && msg.async_write_mask() & f_dst != 0) {
                    let n = cur.tuples.len();
                    let first_if_popped = n == 1;
                    let pp_logical = if n >= 2 {
                        // An older value of what this tuple computes is of no use.
                        let old = handed.then_some(ops[fid].dst);
                        cur.tuples[n - 2].logical_wr.map(|r| r.filter(|_| r != old))
                    } else {
                        [None, None]
                    };
                    let pp_phys = if n >= 2 {
                        cur.tuples[n - 2].phys_wr
                    } else {
                        [None, None]
                    };
                    if let Some(mt) = build_msg_tuple(msg, pp_logical) {
                        let merged_fau = if last.fau == FauUse::None || last.fau == mt.fau {
                            Some(mt.fau)
                        } else if mt.fau == FauUse::None {
                            Some(last.fau)
                        } else {
                            None
                        };
                        if let Some(fau) = merged_fau {
                            let own = ResolvedSrc::Reg(ops[fid].dst);
                            let add = match mt.add {
                                Some(SlotOp::Msg(msg, srcs)) if handed => {
                                    let stage = |src| match src {
                                        src if src == own => ResolvedSrc::Sel(3),
                                        src => src,
                                    };
                                    Some(SlotOp::Msg(msg, srcs.map(stage)))
                                }
                                add => add,
                            };
                            let merged = ScheduledTuple {
                                fma: last.fma,
                                add,
                                fau,
                                logical_wr: [last.logical_wr[0], None],
                                phys_wr: [last.phys_wr[0].filter(|_| written), None],
                                alu_ids: [Some(fid), None],
                            };
                            let fau_of = |f: FauUse| match f {
                                FauUse::None | FauUse::Zero => 0,
                                FauUse::Uniform(p) => 0x80 + p,
                                FauUse::ConstSlot(k) => CONST_FAU_BASE[k],
                                FauUse::Special(v) => v,
                            };
                            let fau_b = fau_of(fau);
                            let ok = if first_if_popped {
                                pack_tuple_bits(&merged, merged.phys_wr, true, fau_b).is_some()
                            } else {
                                let t0 = &cur.tuples[0];
                                pack_tuple_bits(&merged, pp_phys, false, fau_b).is_some()
                                    && pack_tuple_bits(t0, merged.phys_wr, true, fau_of(t0.fau))
                                        .is_some()
                            };
                            if ok {
                                cur.tuples[n - 1] = merged;
                                cur.msg = Some(msg);
                                cur.sync_reads |= msg.read_mask();
                                attached = true;
                            }
                        }
                    }
                }
            }
            if is_branch
                && let Some((tuples, consts)) = branch_beside(&cur, ops, msg, &is_dead_beyond)
            {
                cur.tuples = tuples;
                cur.consts = consts;
                cur.msg = Some(msg);
                cur.sync_reads |= msg.read_mask();
                attached = true;
            }
            // Clause 0 ATEST propagates wait(6) through RSD Renderer Properties (`wait_6`).
            let can_attach = !attached
                && (!msg.standalone() || (is_branch && !cur.tuples.is_empty()))
                && cur.tuples.len() < 8;
            if can_attach {
                let first = cur.tuples.is_empty();
                let next_n = cur.tuples.len() + 1;
                let prev_logical = cur.tuples.last().map_or([None, None], |t| t.logical_wr);
                let prev_phys = cur.tuples.last().map_or([None, None], |t| t.phys_wr);
                let fits = cur.consts.slots.len() <= max_const_slots(next_n);
                let room = if is_branch {
                    cur.with_distance(next_n, None)
                } else {
                    fits.then(|| (cur.tuples.clone(), cur.consts.clone()))
                };
                if let Some((tuples, consts)) = room
                    && let Some(msg_tuple) = build_msg_tuple(msg, prev_logical)
                {
                    let fau_b = if let Some(bs) = consts.branch {
                        CONST_FAU_BASE[bs]
                    } else {
                        match msg_tuple.fau {
                            FauUse::Special(v) => v,
                            FauUse::Uniform(p) => 0x80 + p,
                            _ => 0,
                        }
                    };
                    // Also verify tuple 0 can encode `msg_tuple.phys_wr`!
                    let t0_ok = if first {
                        pack_tuple_bits(&msg_tuple, msg_tuple.phys_wr, true, fau_b).is_some()
                    } else {
                        let t0 = &tuples[0];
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
                        cur.tuples = tuples;
                        cur.consts = consts;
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
                        &mut snaps,
                        &mut scheduled,
                        &mut in_deg,
                        &mut ready,
                        &mut remaining,
                    );
                    clauses.push(cur);
                    cur = Clause::new();
                    snaps.clear();
                    if remaining > 0 {
                        continue 'outer;
                    }
                }
                let mut mc = Clause::new();
                let own = message_tuple(msg, None, None, &mc.consts, max_const_slots(1));
                let mt = match own {
                    Some((tuple, consts)) => {
                        mc.consts = consts;
                        tuple
                    }
                    None => build_msg_tuple(msg, [None, None]).ok_or(Error::InvalidJob)?,
                };
                if matches!(msg, MsgKind::BranchZ { .. } | MsgKind::Jump { .. }) {
                    mc.consts = ConstPool::of_branch();
                } else if matches!(msg, MsgKind::LoadTile { .. }) {
                    mc.consts.slots.push((0x010e_d000, None));
                } else if let MsgKind::ThreadLocal { offset, .. } = msg {
                    mc.consts.slots.push((u32::from(offset), Some(0)));
                }
                mc.tuples.push(mt);
                mc.msg = Some(msg);
                mc.sync_reads = msg.read_mask();
                clauses.push(mc);
                break 'outer;
            }
        }

        if !cur.tuples.is_empty() {
            if block.tail.is_none() {
                undo_last_add(
                    &mut cur,
                    &mut snaps,
                    &mut scheduled,
                    &mut in_deg,
                    &mut ready,
                    &mut remaining,
                );
            }
            clauses.push(cur);
            cur = Clause::new();
            snaps.clear();
            if remaining > 0 {
                continue 'outer;
            }
        }
        break 'outer;
    }
    debug_assert_eq!(remaining, 0);
    Ok(())
}

/// Registers that lose their value with every color but the last. `BLEND` writes
/// its return address to r48, and a blend shader (`isa::blend`) works with r0 to r3
/// and r8 to r15. Those for colors with two sources or for advanced equations also
/// change r4 to r7, but no other color follows them.
pub const LOST_WITH_BLEND: u64 = 0xff0f | 1 << 48;

/// The registers that have another value behind a message.
fn lost_with(tail: MsgKind) -> u64 {
    let blend = match tail {
        MsgKind::Blend(_) | MsgKind::BlendF16(_) => LOST_WITH_BLEND,
        _ => 0,
    };
    blend | tail.async_write_mask() | tail.reg_write().map_or(0, |r| 1u64 << r)
}

fn compute_liveness(blocks: &mut [Block], has_cfg: bool) -> Result<(), Error> {
    if !has_cfg {
        let mut live_in_next = 0u64;
        for b in blocks.iter_mut().rev() {
            let mut live = live_in_next;
            if let Some(msg) = b.tail {
                if matches!(msg, MsgKind::Blend(_) | MsgKind::BlendF16(_)) {
                    live &= !LOST_WITH_BLEND;
                }
                live &= !msg.async_write_mask();
            }
            b.live_behind = live;
            live |= b.tail.map_or(0, MsgKind::read_mask);
            b.live_out = live;
            for inst in b.alu.iter().rev() {
                live = (live & !(1 << inst.dst)) | inst.reg_mask();
            }
            live_in_next = live;
        }
    } else {
        let mut label_to_block = std::collections::HashMap::<u16, usize>::new();
        for (bi, b) in blocks.iter().enumerate() {
            for &lbl in &b.labels {
                label_to_block.insert(lbl, bi);
            }
        }
        let nb = blocks.len();
        let mut live_in = vec![0u64; nb];
        let mut live_out = vec![0u64; nb];
        let mut live_behind = vec![0u64; nb];
        loop {
            let mut changed = false;
            for bi in (0..nb).rev() {
                let mut out_mask = 0u64;
                match blocks[bi].tail {
                    Some(MsgKind::Jump { target }) => {
                        let &t = label_to_block.get(&target).ok_or(Error::InvalidJob)?;
                        out_mask |= live_in[t];
                    }
                    Some(MsgKind::BranchZ { target, .. }) => {
                        if bi + 1 < nb {
                            out_mask |= live_in[bi + 1];
                        }
                        let &t = label_to_block.get(&target).ok_or(Error::InvalidJob)?;
                        out_mask |= live_in[t];
                    }
                    Some(MsgKind::Blend(_) | MsgKind::BlendF16(_)) => {
                        if bi + 1 < nb {
                            out_mask |= live_in[bi + 1] & !LOST_WITH_BLEND;
                        }
                    }
                    _ => {
                        if bi + 1 < nb {
                            out_mask |= live_in[bi + 1];
                        }
                    }
                }
                let mut live = out_mask;
                if let Some(msg) = blocks[bi].tail {
                    live &= !msg.async_write_mask();
                    live_behind[bi] = live;
                    live |= msg.read_mask();
                }
                if live_out[bi] != live {
                    live_out[bi] = live;
                    changed = true;
                }
                for inst in blocks[bi].alu.iter().rev() {
                    live = (live & !(1 << inst.dst)) | inst.reg_mask();
                }
                if live_in[bi] != live {
                    live_in[bi] = live;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (bi, b) in blocks.iter_mut().enumerate() {
            b.live_out = live_out[bi];
            b.live_behind = live_behind[bi];
        }
    }
    Ok(())
}

/// Rename strictly block-local dead temporary definitions that suffer from WAR/WAW
/// anti-dependencies against earlier instructions in the same block, choosing an
/// idle narrow register (`r0..15`, `r48..59`) outside `pending_async_w` with an
/// earlier last-touch index so the list scheduler can dual-issue independent chains.
fn break_anti_deps_in_block(b: &mut Block, pending_async_w: u64) {
    let m = b.alu.len();
    if m < 2 {
        return;
    }
    let narrow_pool: u64 = ((1u64 << 16) - 1) | (((1u64 << 12) - 1) << 48);
    let tail_reads = b.tail.map_or(0, MsgKind::read_mask);
    let tail_async_w = b.tail.map_or(0, MsgKind::async_write_mask);
    let forbidden_global = pending_async_w | tail_async_w;

    // What somebody needs behind each instruction, the last one that reads its
    // result, and whether another one writes to the same register later.
    let mut live_after = vec![0u64; m];
    let mut uses = vec![(None, false); m];
    let mut live = b.live_out;
    let mut reader = [None; 64];
    let mut later = 0u64;
    for (j, inst) in b.alu.iter().enumerate().rev() {
        live_after[j] = live;
        let (to, from) = (1u64 << inst.dst, inst.reg_mask());
        uses[j] = (reader[usize::from(inst.dst)].take(), later & to != 0);
        later |= to;
        live = live & !to | from;
        let mut left = from;
        while left != 0 {
            reader[left.trailing_zeros() as usize].get_or_insert(j);
            left &= left - 1;
        }
    }

    // The last instruction before `i` that reads or writes each register.
    let mut touched = [None; 64];
    for i in 0..m {
        if i != 0 {
            let before = &b.alu[i - 1];
            let mut mask = before.reg_mask() | 1u64 << before.dst;
            while mask != 0 {
                touched[mask.trailing_zeros() as usize] = Some(i - 1);
                mask &= mask - 1;
            }
        }
        let d = b.alu[i].dst;
        let d_bit = 1u64 << d;
        let (last_use, redefined) = uses[i];
        if !redefined && ((b.live_out | tail_reads) & d_bit) != 0 {
            continue;
        }
        // Only rename if there is a WAR/WAW barrier before `i`, or `d` collides with
        // `tail_async_w` (which prevents `i`'s consumer from co-issuing with `tail`).
        let cur_barrier = touched[usize::from(d)];
        let hits_tail_w = (tail_async_w & d_bit) != 0;
        if cur_barrier.is_none() && !hits_tail_w {
            continue;
        }
        let Some(last_use) = last_use else {
            continue;
        };
        // Registers busy anywhere in `[i..=last_use]` or live across `i..=last_use`.
        let mut busy = forbidden_global | live_after[i] | live_after[last_use] | d_bit;
        for inst in &b.alu[i..=last_use] {
            busy |= inst.reg_mask() | (1u64 << inst.dst);
        }
        // Keep FP16 instructions' registers in `0..16`; FP32/INT32 ops can use
        // the full 28-register narrow pool (`r0..15 | r48..59`).
        let is_f16 = |k: AluKind| {
            matches!(
                k,
                AluKind::FmaV2F16 { .. } | AluKind::FMulV2F16 { .. } | AluKind::FAddV2F16
            )
        };
        let needs_low = is_f16(b.alu[i].kind)
            || b.alu[(i + 1)..=last_use]
                .iter()
                .any(|u| (u.reg_mask() & d_bit) != 0 && is_f16(u.kind));
        let pool = if needs_low { 0xffffu64 } else { narrow_pool };
        let mut cands = pool & !busy;
        let mut best: Option<(u8, Option<usize>)> = None;
        while cands != 0 {
            let r = cands.trailing_zeros() as u8;
            cands &= cands - 1;
            let cand_barrier = touched[usize::from(r)];
            let improves = if hits_tail_w {
                cand_barrier <= cur_barrier
            } else {
                cand_barrier < cur_barrier
            };
            if improves && best.is_none_or(|(_, b_bar)| cand_barrier < b_bar) {
                best = Some((r, cand_barrier));
                if cand_barrier.is_none() {
                    break;
                }
            }
        }
        if let Some((new_r, _)) = best {
            b.alu[i].dst = new_r;
            for inst in &mut b.alu[(i + 1)..=last_use] {
                for s in inst.srcs_mut() {
                    if *s == Src::Reg(d) {
                        *s = Src::Reg(new_r);
                    }
                }
            }
            for live in &mut live_after[i..last_use] {
                *live = *live & !d_bit | 1u64 << new_r;
            }
        }
    }
}

/// Do that in all blocks that `chosen` tells.
fn rename_anti_deps_across_blocks(
    blocks: &mut [Block],
    has_cfg: bool,
    chosen: impl Fn(usize) -> bool,
) {
    let mut pending_w = [0u64; 6];
    let mut next_slot = 0usize;
    for (k, b) in blocks.iter_mut().enumerate() {
        if has_cfg && !b.labels.is_empty() {
            pending_w = [0; 6];
        }
        let mut rw = b.tail.map_or(0, |t| {
            t.read_mask() | t.async_write_mask() | t.reg_write().map_or(0, |r| 1u64 << r)
        });
        for inst in &b.alu {
            rw |= inst.reg_mask() | (1u64 << inst.dst);
        }
        for slot in &mut pending_w {
            if (*slot & rw) != 0 {
                *slot = 0;
            }
        }
        let mut pending_mask = 0u64;
        for &slot in &pending_w {
            pending_mask |= slot;
        }
        if chosen(k) {
            break_anti_deps_in_block(b, pending_mask);
        }
        if let Some(msg) = b.tail {
            match msg {
                MsgKind::Blend(_)
                | MsgKind::BlendF16(_)
                | MsgKind::BranchZ { .. }
                | MsgKind::Jump { .. } => {
                    pending_w = [0; 6];
                }
                MsgKind::AlphaTest | MsgKind::AlphaTestF16 { .. } | MsgKind::EmitDepth(_) => {
                    pending_w[0] = 0;
                }
                _ => {
                    let aw = msg.async_write_mask();
                    if aw != 0 {
                        let s = (0..6).find(|&s| pending_w[s] == 0).unwrap_or(next_slot % 6);
                        next_slot = (s + 1) % 6;
                        pending_w[s] = aw;
                    }
                }
            }
        }
    }
}

fn is_pure_async_load(m: MsgKind) -> bool {
    matches!(
        m,
        MsgKind::LoadUniform { .. }
            | MsgKind::AttributeInto { .. }
            | MsgKind::AttributeOf { .. }
            | MsgKind::InterpolateInto { .. }
            | MsgKind::Sample2DInto { .. }
            | MsgKind::Texc { .. }
    )
}

fn block_add_and_fma_counts(b: &Block) -> (usize, usize) {
    let add_only = b
        .alu
        .iter()
        .filter(|a| a.kind.pipe() == Pipe::AddOnly)
        .count();
    let tail_add = usize::from(b.tail.is_some_and(|m| {
        !m.standalone()
            && !matches!(m, MsgKind::BranchZ { .. } | MsgKind::Jump { .. })
            && m.reg_write().is_none()
    }));
    let fma_cap = b.alu.iter().filter(|a| a.kind.can_fma()).count();
    (add_only + tail_add, fma_cap)
}

/// Sink independent register-only FMA-capable instructions across pure async loads
/// into subsequent load blocks that have empty FMA slots (e.g. `IAdd + LoadUniform`).
/// Starts memory loads earlier and folds ALU ops into otherwise-idle FMA pipes.
fn sink_fma_into_load_blocks(blocks: &mut [Block]) -> bool {
    let nb = blocks.len();
    if nb < 2 {
        return false;
    }
    let mut any_moved = false;
    for _pass in 0..3 {
        let mut moved_this_pass = false;
        for k in 0..(nb - 1) {
            if !blocks[k + 1].labels.is_empty() {
                continue;
            }
            let Some(tail) = blocks[k].tail else {
                continue;
            };
            if !is_pure_async_load(tail) || blocks[k].alu.is_empty() {
                continue;
            }
            let (cur_add, cur_fma) = block_add_and_fma_counts(&blocks[k]);
            let cur_surplus = cur_fma.saturating_sub(cur_add);
            if cur_surplus == 0 {
                continue;
            }
            // Count spare FMA slots across the consecutive straight-line load chain starting at `k + 1`.
            let mut chain_spare = 0usize;
            for blk in &blocks[(k + 1)..nb] {
                if !blk.labels.is_empty() {
                    break;
                }
                let (na, nf) = block_add_and_fma_counts(blk);
                chain_spare += na.saturating_sub(nf);
                if !blk.tail.is_some_and(is_pure_async_load) {
                    break;
                }
            }
            let budget = cur_surplus.min(chain_spare);
            if budget == 0 {
                continue;
            }

            let mut blocked_r = tail.read_mask() | tail.async_read_mask();
            let mut blocked_w = tail.async_write_mask() | tail.reg_write().map_or(0, |r| 1u64 << r);
            let mut cand_indices: Vec<usize> = Vec::with_capacity(budget + 4);
            for i in (0..blocks[k].alu.len()).rev() {
                let inst = blocks[k].alu[i];
                let dmask = 1u64 << inst.dst;
                let rmask = inst.reg_mask();
                let reg_only_fma =
                    inst.kind.can_fma() && inst.srcs().iter().all(|s| matches!(s, Src::Reg(_)));
                if reg_only_fma
                    && (dmask & (blocked_r | blocked_w)) == 0
                    && (rmask & blocked_w) == 0
                {
                    cand_indices.push(i);
                } else {
                    blocked_r |= rmask;
                    blocked_w |= dmask;
                }
            }
            if cand_indices.is_empty() {
                continue;
            }
            // Restore original order and keep only ops that can actually dual-issue
            // with a 1-reg ADD op (`<= 2` reg reads, or a 3-reg op whose input comes
            // via `Sel(6)` from a producer also being sunk), without violating hazards
            // against any rejected candidate that remains in `blocks[k]`.
            cand_indices.reverse();
            let mut chosen = vec![false; cand_indices.len()];
            let mut n_chosen = 0usize;
            // First select all `<= 2`-reg ops and `(producer -> 3-reg consumer)` chains.
            for idx in 0..cand_indices.len() {
                if n_chosen >= budget {
                    break;
                }
                let inst = blocks[k].alu[cand_indices[idx]];
                if inst.reg_mask().count_ones() <= 2 {
                    chosen[idx] = true;
                    n_chosen += 1;
                    // Also greedily pull its immediate 3-reg consumer if it fits in `budget`.
                    let d_bit = 1u64 << inst.dst;
                    for cidx in (idx + 1)..cand_indices.len() {
                        if n_chosen >= budget {
                            break;
                        }
                        if chosen[cidx] {
                            continue;
                        }
                        let cinst = blocks[k].alu[cand_indices[cidx]];
                        if (cinst.reg_mask() & d_bit) != 0 {
                            chosen[cidx] = true;
                            n_chosen += 1;
                            break;
                        }
                        if cinst.dst == inst.dst {
                            break;
                        }
                    }
                }
            }
            // Second pass: pick 2-op 3-reg chains `(p -> c)` (saves 1 tuple via `Sel(6)` + `IAdd`).
            if n_chosen + 2 <= budget {
                for idx in 0..cand_indices.len() {
                    if n_chosen + 2 > budget {
                        break;
                    }
                    if chosen[idx] {
                        continue;
                    }
                    let inst = blocks[k].alu[cand_indices[idx]];
                    let d_bit = 1u64 << inst.dst;
                    for cidx in (idx + 1)..cand_indices.len() {
                        if chosen[cidx] {
                            continue;
                        }
                        let cinst = blocks[k].alu[cand_indices[cidx]];
                        if (cinst.reg_mask() & d_bit) != 0 {
                            chosen[idx] = true;
                            chosen[cidx] = true;
                            n_chosen += 2;
                            break;
                        }
                        if cinst.dst == inst.dst {
                            break;
                        }
                    }
                }
            }
            // Re-verify exact hazard closure backwards: any unchosen candidate stays
            // in `blocks[k]` and blocks earlier chosen candidates that conflict with it.
            let mut br = tail.read_mask() | tail.async_read_mask();
            let mut bw = tail.async_write_mask() | tail.reg_write().map_or(0, |r| 1u64 << r);
            let mut ci_pos = cand_indices.len();
            let mut sink_indices: Vec<usize> = Vec::with_capacity(n_chosen);
            for i in (0..blocks[k].alu.len()).rev() {
                let inst = blocks[k].alu[i];
                let dmask = 1u64 << inst.dst;
                let rmask = inst.reg_mask();
                let is_cand = ci_pos > 0 && cand_indices[ci_pos - 1] == i;
                if is_cand {
                    ci_pos -= 1;
                }
                if is_cand && chosen[ci_pos] && (dmask & (br | bw)) == 0 && (rmask & bw) == 0 {
                    sink_indices.push(i);
                } else {
                    br |= rmask;
                    bw |= dmask;
                }
            }
            if sink_indices.is_empty() {
                continue;
            }
            sink_indices.reverse(); // restore exact original relative order
            let mut sunk = Vec::with_capacity(sink_indices.len());
            let mut keep = Vec::with_capacity(blocks[k].alu.len() - sink_indices.len());
            let mut si = 0usize;
            for (i, inst) in blocks[k].alu.drain(..).enumerate() {
                if si < sink_indices.len() && i == sink_indices[si] {
                    sunk.push(inst);
                    si += 1;
                } else {
                    keep.push(inst);
                }
            }
            blocks[k].alu = keep;
            sunk.append(&mut blocks[k + 1].alu);
            blocks[k + 1].alu = sunk;
            moved_this_pass = true;
            any_moved = true;
        }
        if !moved_this_pass {
            break;
        }
    }
    any_moved
}

/// Hoist independent FMA-capable instructions from ALU-heavy blocks up into
/// preceding straight-line pure async load blocks that have spare FMA slots
/// (e.g. `ClampIndex` / `IMul` into earlier `IAdd + LoadUniform` clauses).
fn hoist_fma_into_prev_load_blocks(blocks: &mut [Block]) -> bool {
    let nb = blocks.len();
    if nb < 2 {
        return false;
    }
    let mut any_moved = false;
    for _pass in 0..3 {
        let mut moved_this_pass = false;
        for k in 1..nb {
            if !blocks[k].labels.is_empty() || blocks[k].alu.is_empty() {
                continue;
            }
            let Some(prev_tail) = blocks[k - 1].tail else {
                continue;
            };
            if !is_pure_async_load(prev_tail) || blocks[k - 1].alu.len() >= 5 {
                continue;
            }
            let (cur_add, cur_fma) = block_add_and_fma_counts(&blocks[k]);
            let cur_surplus = cur_fma.saturating_sub(cur_add);
            if cur_surplus == 0 {
                continue;
            }
            let (prev_add, prev_fma) = block_add_and_fma_counts(&blocks[k - 1]);
            let prev_spare = prev_add.saturating_sub(prev_fma);
            let max_room = 6usize.saturating_sub(blocks[k - 1].alu.len());
            let budget = cur_surplus.min(prev_spare).min(max_room);
            if budget == 0 {
                continue;
            }
            // Count ADD slots in `blocks[k - 1]` that do not already consume a
            // non-Const FAU bank (e.g. `IAdd(reg, Const)` shares `ConstSlot` with
            // another 32-bit Const, whereas `LoadUniform` uses `Uniform` FAU).
            let mut prev_const_slots = blocks[k - 1]
                .alu
                .iter()
                .filter(|a| {
                    a.kind.pipe() == Pipe::AddOnly
                        && a.srcs()
                            .iter()
                            .all(|s| matches!(s, Src::Reg(_) | Src::Lit(_)))
                })
                .count();
            // Subtract Lit-using FMA ops already sitting in `blocks[k - 1]`.
            let existing_const_fma = blocks[k - 1]
                .alu
                .iter()
                .filter(|a| a.kind.can_fma() && a.srcs().iter().any(|s| matches!(s, Src::Lit(_))))
                .count();
            prev_const_slots = prev_const_slots.saturating_sub(existing_const_fma);

            // Track registers still pending from earlier consecutive async load blocks
            // preceding `blocks[k - 1]` so hoisting an ALU consumer into `blocks[k - 1]`
            // never forces `blocks[k - 1]` to stall before issuing its own async load.
            let mut prior_pending_w = 0u64;
            let mut p = k - 1;
            while p > 0 {
                if !blocks[p].labels.is_empty() {
                    break;
                }
                let Some(pt) = blocks[p - 1].tail else {
                    break;
                };
                if !is_pure_async_load(pt) {
                    break;
                }
                prior_pending_w |= pt.async_write_mask();
                p -= 1;
            }
            for inst in &blocks[k - 1].alu {
                // Any prior async load already waited on by `blocks[k - 1].alu` is done.
                if (inst.reg_mask() & prior_pending_w) != 0 {
                    prior_pending_w = 0;
                    break;
                }
            }

            let tail_r = prev_tail.read_mask() | prev_tail.async_read_mask();
            let tail_w =
                prev_tail.async_write_mask() | prev_tail.reg_write().map_or(0, |r| 1u64 << r);

            let mut blocked_r = 0u64;
            let mut blocked_w = 0u64;
            let mut hoisted_w = 0u64;
            let mut hoist_indices: Vec<usize> = Vec::with_capacity(budget);
            for (i, &inst) in blocks[k].alu.iter().enumerate() {
                let dmask = 1u64 << inst.dst;
                let rmask = inst.reg_mask();
                let uses_const = inst.srcs().iter().any(|s| matches!(s, Src::Lit(_)));
                let simple_srcs = inst
                    .srcs()
                    .iter()
                    .all(|s| matches!(s, Src::Reg(_) | Src::Lit(_)))
                    && rmask.count_ones() <= 2;
                let const_ok = !uses_const || prev_const_slots > 0;
                // Moving `inst` to the end of `blocks[k - 1].alu` (before `prev_tail`
                // and before all unhoisted instructions `0..i` in `blocks[k]`):
                // - must not hazard with `prev_tail` (RAW/WAR/WAW)
                // - must not hazard with unhoisted prefix `0..i` (RAW/WAR/WAW)
                // - must not stall on earlier in-flight async loads (`prior_pending_w`)
                // - if `inst` depends on a previously hoisted op (`hoisted_w`), that op
                //   already precedes it in `blocks[k - 1].alu`!
                let can_hoist = hoist_indices.len() < budget
                    && inst.kind.can_fma()
                    && simple_srcs
                    && const_ok
                    && (rmask & (tail_w | blocked_w | prior_pending_w)) == 0
                    && (dmask & (tail_r | tail_w | blocked_r | blocked_w | prior_pending_w)) == 0;
                // Avoid overwriting a register just produced by an earlier hoisted op
                // if that register is still needed after `inst`? No: `hoisted` preserves
                // exact relative order of all hoisted ops, and any unhoisted reader
                // before `i` is already in `blocked_r`!
                let _ = hoisted_w;
                if can_hoist {
                    hoist_indices.push(i);
                    hoisted_w |= dmask;
                    if uses_const {
                        prev_const_slots -= 1;
                    }
                } else {
                    blocked_r |= rmask;
                    blocked_w |= dmask;
                }
            }
            if hoist_indices.is_empty() {
                continue;
            }
            let mut hoisted = Vec::with_capacity(hoist_indices.len());
            let mut keep = Vec::with_capacity(blocks[k].alu.len() - hoist_indices.len());
            let mut hi = 0usize;
            for (i, inst) in blocks[k].alu.drain(..).enumerate() {
                if hi < hoist_indices.len() && i == hoist_indices[hi] {
                    hoisted.push(inst);
                    hi += 1;
                } else {
                    keep.push(inst);
                }
            }
            blocks[k].alu = keep;
            blocks[k - 1].alu.extend(hoisted);
            moved_this_pass = true;
            any_moved = true;
        }
        if !moved_this_pass {
            break;
        }
    }
    any_moved
}

/// What a block needs from before it, if `live_out` is right.
fn live_before(block: &Block) -> u64 {
    block.alu.iter().rev().fold(block.live_out, |live, inst| {
        live & !(1 << inst.dst) | inst.reg_mask()
    })
}

/// The clauses of a block.
fn clauses_of(block: &Block) -> Result<Vec<Clause>, Error> {
    let mut clauses = Vec::new();
    schedule_block(block, &mut clauses)?;
    Ok(clauses)
}

/// Tuples and clauses, in this order of importance.
type Cost = (usize, usize);

fn cost(clauses: &[Clause]) -> Cost {
    (clauses.iter().map(|c| c.tuples.len()).sum(), clauses.len())
}

/// How many instructions of a block need each of the pipes.
#[derive(Clone, Copy)]
struct Load {
    fma_only: usize,
    add_only: usize,
    either: usize,
    /// Tuples that nothing else fits into.
    alone: usize,
}

impl Load {
    fn of(block: &Block) -> Self {
        let mut load = Self {
            fma_only: 0,
            add_only: 0,
            either: 0,
            alone: 0,
        };
        for inst in &block.alu {
            *load.count(inst.kind) += 1;
        }
        match block.tail {
            // A branch has a place beside another instruction.
            Some(MsgKind::BranchZ { .. } | MsgKind::Jump { .. }) => load.add_only += 1,
            Some(tail) if tail.standalone() => load.alone = 1,
            Some(_) => load.add_only += 1,
            None => {}
        }
        load
    }

    fn count(&mut self, kind: AluKind) -> &mut usize {
        match kind.pipe() {
            Pipe::FmaOnly => &mut self.fma_only,
            Pipe::AddOnly => &mut self.add_only,
            Pipe::Either => &mut self.either,
        }
    }

    /// No order of the instructions can do with less.
    fn least(self) -> Cost {
        let all = self.fma_only + self.add_only + self.either;
        let pairs = self.fma_only.max(self.add_only).max(all.div_ceil(2));
        let clauses = pairs.div_ceil(8).max(1 - self.alone) + self.alone;
        (pairs + self.alone, clauses)
    }
}

/// The two blocks with the instructions `moved` on the other side of the message
/// between them.
fn moved_across([first, second]: [&Block; 2], moved: &[usize], up: bool) -> [Block; 2] {
    let [stay, leave] = [false, true].map(|leaves| {
        let from = if up { second } else { first };
        let all = from.alu.iter().enumerate();
        all.filter(|(i, _)| moved.contains(i) == leaves)
            .map(|(_, inst)| *inst)
            .collect::<Vec<_>>()
    });
    let (front, back) = match up {
        true => ([first.alu.as_slice(), &leave].concat(), stay),
        false => (stay, [leave.as_slice(), &second.alu].concat()),
    };
    let second = Block {
        labels: Vec::new(),
        alu: back,
        ..*second
    };
    let tail = first.tail.map_or([0; 2], |m| [m.read_mask(), lost_with(m)]);
    let live_behind = live_before(&second) & !tail[1];
    let first = Block {
        labels: first.labels.clone(),
        alu: front,
        live_out: live_behind | tail[0],
        live_behind,
        ..*first
    };
    [first, second]
}

/// The instructions that can go to the other side of the message between two
/// blocks, in the order in which they have to go there. Those that come `up` must
/// not need one of the registers in `late`, which would hold up the message.
fn movable([first, second]: [&Block; 2], up: bool, late: u64) -> Vec<usize> {
    let tail = first.tail.map_or([0; 2], |m| [m.read_mask(), lost_with(m)]);
    // What stays has read and written so far.
    let [mut read, mut written] = tail;
    let ops = if up { &second.alu } else { &first.alu };
    let order = (0..ops.len()).map(|i| if up { i } else { ops.len() - 1 - i });
    let free = order.filter(|&i| {
        let (from, to) = (ops[i].reg_mask(), 1 << ops[i].dst);
        let goes = from & written == 0 && to & (read | written) == 0 && !(up && from & late != 0);
        if !goes {
            read |= from;
            written |= to;
        }
        goes
    });
    free.collect()
}

/// Move instructions across the messages between blocks where that makes both
/// shorter together. The tuple of a message often has room for one more, and a
/// block may end with a tuple for a single one. The result has the clauses of all
/// blocks, and whether a block has changed.
fn balance(blocks: &mut [Block]) -> Result<Vec<(Vec<Clause>, bool)>, Error> {
    /// Trials with more instructions take much longer than what they save is worth.
    const LARGEST: usize = 48;
    /// So many instructions are put in order for trials, at most.
    const EFFORT: usize = 12_000;
    /// More at once have never been of use.
    const MOST: usize = 4;
    let mut effort = 0;
    // Answers that are on their way when a block starts.
    let mut late = 0;
    let mut all: Vec<(Vec<Clause>, bool)> = Vec::with_capacity(blocks.len());
    for k in 0..blocks.len() {
        let mut own = (clauses_of(&blocks[k])?, false);
        let Some(before) = all.last_mut() else {
            all.push(own);
            continue;
        };
        let pair = [&blocks[k - 1], &blocks[k]];
        let [first, second] = pair;
        let Some(tail) = first.tail else {
            late = 0;
            all.push(own);
            continue;
        };
        if first.alu.iter().any(|inst| inst.reg_mask() & late != 0) || tail.read_mask() & late != 0
        {
            late = 0;
        }
        let jumps = matches!(tail, MsgKind::BranchZ { .. } | MsgKind::Jump { .. });
        let arrives = tail.async_write_mask();
        if jumps || !second.labels.is_empty() {
            late = 0;
            all.push(own);
            continue;
        }
        let size = first.alu.len() + second.alu.len();
        if size > LARGEST || effort > EFFORT {
            all.push(own);
            late |= arrives;
            continue;
        }
        let sum = |a: Cost, b: Cost| (a.0 + b.0, a.1 + b.1);
        let mut best = sum(cost(&before.0), cost(&own.0));
        let loads = pair.map(Load::of);
        let mut chosen = None;
        for up in [true, false] {
            // Most often no trial can win, because one of the pipes is full.
            let (mut from, mut to) = if up {
                (loads[1], loads[0])
            } else {
                (loads[0], loads[1])
            };
            let ops = if up { &second.alu } else { &first.alu };
            let moves = movable(pair, up, late);
            for n in 1..=moves.len().min(MOST) {
                let kind = ops[moves[n - 1]].kind;
                *from.count(kind) -= 1;
                *to.count(kind) += 1;
                if sum(from.least(), to.least()) >= best {
                    continue;
                }
                effort += size;
                let trial = moved_across(pair, &moves[..n], up);
                let (Ok(a), Ok(b)) = (clauses_of(&trial[0]), clauses_of(&trial[1])) else {
                    continue;
                };
                let sum = sum(cost(&a), cost(&b));
                if sum < best {
                    best = sum;
                    chosen = Some((trial, [a, b]));
                }
            }
        }
        if let Some(([first, second], [a, b])) = chosen {
            (blocks[k - 1], blocks[k]) = (first, second);
            (*before, own) = ((a, true), (b, true));
        }
        all.push(own);
        late |= arrives;
    }
    Ok(all)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

/// Schedule and encode `ops` into Bifrost v7 1..=8-tuple clauses.
///
/// Returns `Ok(None)` when `ops` contains an unsupported rare instruction
/// (e.g. `TexelLoad`, `EmitDepthStencil`, `SelectWord`) so the caller can fall
/// back to the legacy 1-tuple encoder cleanly.
pub fn encode(
    ops: &[GraphicsOp],
    is_fragment: bool,
    code: &mut Vec<u8>,
) -> Result<Option<Encoded>, Error> {
    match plan(ops, is_fragment)? {
        Some(plan) => plan.write(is_fragment, code).map(Some),
        None => Ok(None),
    }
}

/// All clauses of a stage in their order, and what each has to wait for.
struct Plan {
    clauses: Vec<Clause>,
    /// The clause behind each label.
    places: std::collections::HashMap<u16, usize>,
    /// The scoreboard slot of each message.
    slot_of: Vec<u64>,
    wait_before: Vec<u8>,
    drain_after: Vec<u8>,
    /// The last clause that needs all pixels of a quad.
    last_tex: Option<usize>,
    ld_var_preload: Option<u8>,
    has_quad_helpers: bool,
    wide_regs: bool,
    tls_per_thread: u32,
}

fn plan(ops: &[GraphicsOp], is_fragment: bool) -> Result<Option<Plan>, Error> {
    if ops.is_empty() {
        return Ok(None);
    }
    // 1. Lower every GraphicsOp; bail out cleanly on rare ops.
    let mut blocks: Vec<Block> = Vec::new();
    let mut cur_labels: Vec<u16> = Vec::new();
    let mut cur_alu: Vec<AluInst> = Vec::new();
    let mut has_cfg = false;
    let mut initialized = Vec::new();
    let mut fence = false;
    for &op in ops {
        let Some(lowered) = lower_op(op) else {
            return Ok(None);
        };
        match lowered {
            Lowered::Label(id) => {
                has_cfg = true;
                if !cur_alu.is_empty() {
                    blocks.push(Block {
                        labels: std::mem::take(&mut cur_labels),
                        alu: std::mem::take(&mut cur_alu),
                        tail: None,
                        live_out: 0,
                        live_behind: 0,
                    });
                }
                cur_labels.push(id);
            }
            Lowered::Fence => fence = true,
            Lowered::Private(bytes) => {
                let words = bytes.div_ceil(4) as usize;
                if words > initialized.len() {
                    initialized.resize(words, false);
                }
            }
            Lowered::Alu(inst) => {
                // Vertex shaders reserve r61..r63 for hardware inputs (vertex/instance ID).
                if !is_fragment && inst.dst > 60 {
                    return Ok(None);
                }
                cur_alu.push(inst);
            }
            Lowered::Msg(mut msg) => {
                if let MsgKind::Memory { fenced, .. }
                | MsgKind::Atomic { fenced, .. }
                | MsgKind::Exchange { fenced, .. } = &mut msg
                {
                    *fenced = std::mem::take(&mut fence);
                }
                if let MsgKind::ThreadLocal { offset, store, .. } = msg {
                    let slot = usize::from(offset / 4);
                    if store {
                        if slot >= initialized.len() {
                            initialized.resize(slot + 1, false);
                        }
                        initialized[slot] = true;
                    } else if initialized.get(slot) != Some(&true) {
                        return Err(Error::InvalidScratch);
                    }
                }
                if matches!(msg, MsgKind::BranchZ { .. } | MsgKind::Jump { .. }) {
                    has_cfg = true;
                }
                // Literal moves right before a TL access feed the instruction
                // after it. Defer them past the access so the next block can
                // fold them into its constants instead of committing registers.
                let mut deferred = Vec::new();
                if let MsgKind::ThreadLocal { reg, .. } = msg {
                    while let Some(&last) = cur_alu.last()
                        && last.kind == AluKind::Move
                        && last.nsrcs == 1
                        && matches!(last.srcs[0], Src::Lit(_))
                        && last.clamp == 0
                        && last.abs == 0
                        && last.dst != reg
                    {
                        deferred.push(last);
                        cur_alu.pop();
                    }
                    deferred.reverse();
                }
                blocks.push(Block {
                    labels: std::mem::take(&mut cur_labels),
                    alu: std::mem::take(&mut cur_alu),
                    tail: Some(msg),
                    live_out: 0,
                    live_behind: 0,
                });
                cur_alu = deferred;
            }
        }
    }
    if !cur_alu.is_empty() || !cur_labels.is_empty() {
        blocks.push(Block {
            labels: cur_labels,
            alu: cur_alu,
            tail: None,
            live_out: 0,
            live_behind: 0,
        });
    }

    // Every fill has a store in front of it. Whether all paths take one is up to
    // the register allocation: after a jump over a block, a fill of what the
    // block has computed may find anything.
    let tls_per_thread = initialized.len() as u32 * 4;

    // 1b. Promote an entry smooth `Interpolate` (varying 0 -> r8..r11) or
    // `InterpolateInto { slot: 0, flat: false }` (varying 0 -> dst_base..+4) into
    // RSD `Message Preload 1` (`LD_VAR` varying 0, FP32 -> r0..r{comps}) whenever
    // renaming base..{base+comps} -> r0..r{comps} has zero register interference.
    let mut ld_var_preload: Option<u8> = None;
    let entry_var_base = if is_fragment
        && blocks.len() >= 2
        && blocks[0].alu.is_empty()
        && blocks[0].labels.is_empty()
    {
        match blocks[0].tail {
            Some(MsgKind::Interpolate) if !has_cfg => Some(8u8),
            Some(MsgKind::InterpolateInto {
                slot: 0,
                dst_base,
                flat: false,
                ..
            }) if !has_cfg || dst_base == 0 => Some(dst_base),
            _ => None,
        }
    } else {
        None
    };
    if let Some(var_base) = entry_var_base {
        let mut used = 0u8;
        let mut written = 0u8;
        // A register that one path writes can hold the varying in another one,
        // so that only writes in front of all branches count.
        let mut straight = true;
        for b in &blocks[1..] {
            straight &= b.labels.is_empty();
            for inst in &b.alu {
                for &s in inst.srcs() {
                    if let Src::Reg(r) = s
                        && r >= var_base
                        && r < var_base + 4
                    {
                        let bit = 1u8 << (r - var_base);
                        if written & bit == 0 {
                            used |= bit;
                        }
                    }
                }
                if straight && inst.dst >= var_base && inst.dst < var_base + 4 {
                    written |= 1u8 << (inst.dst - var_base);
                }
            }
            if let Some(tail) = b.tail {
                let rmask = tail.read_mask();
                for k in 0..4u8 {
                    let bit = 1u8 << k;
                    if written & bit == 0 && (rmask & (1u64 << (var_base + k))) != 0 {
                        used |= bit;
                    }
                }
                let wmask = lost_with(tail);
                for k in 0..4u8 {
                    if straight && (wmask & (1u64 << (var_base + k))) != 0 {
                        written |= 1u8 << k;
                    }
                }
                straight &= !matches!(tail, MsgKind::BranchZ { .. } | MsgKind::Jump { .. });
            }
        }
        let comps = if used != 0 {
            (8 - used.leading_zeros()) as u8
        } else {
            0
        };
        if comps > 0 && (var_base == 0 || var_base >= comps) {
            if var_base == 0 {
                blocks.remove(0);
                ld_var_preload = Some(comps);
            } else {
                let mut active = (1u8 << comps) - 1;
                let mut clobbered = 0u8;
                let mut ok = true;
                'check: for b in &blocks[1..] {
                    for inst in &b.alu {
                        for &s in inst.srcs() {
                            if let Src::Reg(r) = s
                                && r >= var_base
                                && r < var_base + comps
                            {
                                let bit = 1u8 << (r - var_base);
                                if (active & bit) != 0 && (clobbered & bit) != 0 {
                                    ok = false;
                                    break 'check;
                                }
                            }
                        }
                        if inst.dst < comps {
                            clobbered |= 1u8 << inst.dst;
                        }
                        if inst.dst >= var_base && inst.dst < var_base + comps {
                            active &= !(1u8 << (inst.dst - var_base));
                        }
                    }
                    if let Some(tail) = b.tail {
                        let tmask = tail.read_mask();
                        for k in 0..comps {
                            let bit = 1u8 << k;
                            if (active & bit) != 0 && (tmask & (1u64 << (var_base + k))) != 0 {
                                ok = false;
                                break 'check;
                            }
                        }
                        let wmask = lost_with(tail);
                        for k in 0..comps {
                            if (wmask & (1u64 << k)) != 0 {
                                clobbered |= 1u8 << k;
                            }
                            if (wmask & (1u64 << (var_base + k))) != 0 {
                                active &= !(1u8 << k);
                            }
                        }
                    }
                }
                if ok {
                    let mut active = (1u8 << comps) - 1;
                    for b in &mut blocks[1..] {
                        for inst in &mut b.alu {
                            for s in inst.srcs_mut() {
                                if let Src::Reg(r) = *s
                                    && r >= var_base
                                    && r < var_base + comps
                                {
                                    let k = r - var_base;
                                    if (active & (1u8 << k)) != 0 {
                                        *s = Src::Reg(k);
                                    }
                                }
                            }
                            if inst.dst >= var_base && inst.dst < var_base + comps {
                                active &= !(1u8 << (inst.dst - var_base));
                            }
                        }
                        if let Some(tail) = b.tail {
                            let wmask = lost_with(tail);
                            for k in 0..comps {
                                if (wmask & (1u64 << (var_base + k))) != 0 {
                                    active &= !(1u8 << k);
                                }
                            }
                        }
                    }
                    blocks.remove(0);
                    ld_var_preload = Some(comps);
                }
            }
        }
    }

    // 2. Exact backward inter-block liveness across Bifrost work registers (`r0..60`).
    let mut reg_used_mask = 0u64;
    for b in &blocks {
        for inst in &b.alu {
            reg_used_mask |= inst.reg_mask() | (1u64 << inst.dst);
        }
        if let Some(tail) = b.tail {
            reg_used_mask |= tail.read_mask()
                | tail.async_write_mask()
                | tail.reg_write().map_or(0, |r| 1u64 << r);
        }
    }
    let wide_regs = (reg_used_mask & 0x0000_ffff_ffff_0000) != 0;
    compute_liveness(&mut blocks, has_cfg)?;

    // 2b. Intra-block peephole optimizations, anti-dependency (WAR) temp renaming,
    // and cross-block sinking of reg-only FMA ops into subsequent load blocks' empty FMA slots.
    for b in &mut blocks {
        fold_into_message(b);
        peephole_block(b.alu.as_mut(), b.live_out);
    }
    rename_anti_deps_across_blocks(&mut blocks, has_cfg, |_| true);
    if sink_fma_into_load_blocks(&mut blocks) {
        compute_liveness(&mut blocks, has_cfg)?;
        rename_anti_deps_across_blocks(&mut blocks, has_cfg, |_| true);
    }
    if hoist_fma_into_prev_load_blocks(&mut blocks) {
        compute_liveness(&mut blocks, has_cfg)?;
        rename_anti_deps_across_blocks(&mut blocks, has_cfg, |_| true);
    }
    // 3. DAG-schedule every block into clauses.
    let mut made = balance(&mut blocks)?;
    if made.iter().any(|(_, changed)| *changed) {
        let lives = |b: &Block| (b.live_out, b.live_behind);
        let before: Vec<_> = blocks.iter().map(lives).collect();
        compute_liveness(&mut blocks, has_cfg)?;
        rename_anti_deps_across_blocks(&mut blocks, has_cfg, |k| made[k].1);
        for (k, (own, changed)) in made.iter_mut().enumerate() {
            if *changed || lives(&blocks[k]) != before[k] {
                *own = clauses_of(&blocks[k])?;
            }
        }
    }
    let mut clauses: Vec<Clause> = Vec::new();
    let mut pending_labels: Vec<u16> = Vec::new();
    for (b, (own, _)) in blocks.iter().zip(made) {
        pending_labels.extend_from_slice(&b.labels);
        let start_ci = clauses.len();
        clauses.extend(own);
        if clauses.len() > start_ci && !pending_labels.is_empty() {
            clauses[start_ci].labels.append(&mut pending_labels);
        }
    }
    if clauses.is_empty() || !pending_labels.is_empty() {
        return Ok(None);
    }

    if tls_per_thread != 0 {
        hoist_private_loads(&mut clauses);
        attach_private_messages(&mut clauses);
    }

    let mut label_to_clause = std::collections::HashMap::<u16, usize>::new();
    for (ci, c) in clauses.iter().enumerate() {
        for &lbl in &c.labels {
            label_to_clause.insert(lbl, ci);
        }
    }

    // 4. Assign scoreboard slots (0..=5), minimal wait masks, and fragment `td`.
    let n_clauses = clauses.len();
    let has_clper = |c: &Clause| -> bool {
        c.tuples.iter().any(|t| {
            matches!(
                t.add,
                Some(SlotOp::Alu {
                    kind: AluKind::ClperOld,
                    ..
                })
            )
        })
    };
    let has_quad_helpers = is_fragment && clauses.iter().any(has_clper);
    let mut last_tex = if is_fragment {
        clauses
            .iter()
            .rposition(|c| c.msg.is_some_and(MsgKind::is_implicit_lod_tex) || has_clper(c))
    } else {
        None
    };
    if has_cfg && let Some(mut lt) = last_tex {
        // Keep helper lanes alive past any backward branch or branch whose target
        // can reach an implicit-LOD texture or derivative op.
        loop {
            let mut next_lt = lt;
            for (ci, c) in clauses.iter().enumerate() {
                if let Some(MsgKind::BranchZ { target, .. } | MsgKind::Jump { target }) = c.msg
                    && let Some(&tci) = label_to_clause.get(&target)
                    && tci <= lt
                    && ci > next_lt
                {
                    next_lt = ci;
                }
            }
            if next_lt == lt {
                break;
            }
            lt = next_lt;
        }
        last_tex = Some(lt);
    }

    let mut slot_of = vec![0u64; n_clauses];
    let mut wait_before = vec![0u8; n_clauses];
    let mut drain_after = vec![0u8; n_clauses];
    let mut pending_w = [0u64; 6];
    let mut pending_r = [0u64; 6];
    let mut pending_tl = [None; 6];
    let mut pending_access = [Access::default(); 6];
    let mut last_varying = None;
    let mut next_slot = 0usize;

    for (ci, c) in clauses.iter().enumerate() {
        let mut wmask = 0u8;
        let reads = c.sync_reads;
        let mut writes = c.sync_writes | c.msg.map_or(0, MsgKind::async_write_mask);
        if let Some(MsgKind::WorkgroupAddress { dst, .. }) = c.msg {
            writes |= 1 << dst;
        }
        for s in 0..6 {
            // A standalone TL store always carries a staging barrier on the
            // edge to its successor, so its payload register may be reused.
            // Keep the memory operation outstanding until another access to
            // that aligned word, slot reuse or a non-TL message. TL fills
            // also participate in the ordinary register RAW/WAW checks.
            let hazard = if let Some(offset) = pending_tl[s] {
                match c.msg {
                    None => false,
                    Some(MsgKind::ThreadLocal { offset: next, .. }) => offset == next,
                    Some(_) => true,
                }
            } else if pending_access[s] != Access::default() {
                // The same holds for the registers of a store.
                c.msg.is_some_and(|m| m.access().follows(pending_access[s]))
            } else {
                pending_r[s] & writes != 0
            };
            let varying = last_varying == Some(s)
                && pending_w[s] != 0
                && c.msg.is_some_and(MsgKind::interpolates);
            if (pending_w[s] & (reads | writes)) != 0 || hazard || varying {
                wmask |= 1 << s;
                pending_w[s] = 0;
                pending_r[s] = 0;
                pending_tl[s] = None;
                pending_access[s] = Access::default();
            }
        }
        if let Some(msg) = c.msg {
            match msg {
                MsgKind::Discard { .. }
                | MsgKind::BranchZ { .. }
                | MsgKind::Jump { .. }
                | MsgKind::WorkgroupAddress { .. } => {
                    slot_of[ci] = 0;
                }
                MsgKind::Barrier | MsgKind::End => {
                    // Nothing may be on its way. The barrier has the slot 7
                    // for itself.
                    for s in 0..6 {
                        if pending_w[s] != 0 || pending_r[s] != 0 {
                            wmask |= 1 << s;
                            pending_w[s] = 0;
                            pending_r[s] = 0;
                            pending_tl[s] = None;
                            pending_access[s] = Access::default();
                        }
                    }
                    if msg == MsgKind::Barrier {
                        slot_of[ci] = 7;
                        drain_after[ci] = 1 << 7;
                    }
                }
                MsgKind::AlphaTest | MsgKind::AlphaTestF16 { .. } | MsgKind::EmitDepth(_) => {
                    // ATEST and ZS_EMIT require ZS wait (slot 6) and run on slot 0.
                    if pending_w[0] != 0 || pending_r[0] != 0 {
                        wmask |= 1 << 0;
                        pending_w[0] = 0;
                        pending_r[0] = 0;
                    }
                    wmask |= 1 << 6;
                    slot_of[ci] = 0;
                    pending_w[0] = u64::MAX; // force BLEND (or next op) to wait on ATEST slot 0
                }
                MsgKind::Blend(_) | MsgKind::BlendDual(_) | MsgKind::BlendF16(_) => {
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
                MsgKind::LoadTile { .. } => {
                    // LD_TILE waits on Color (7) for draw-order tilebuffer coherence,
                    // then stages 4 f32 lanes asynchronously on an idle slot in 0..=5.
                    wmask |= 1 << 7;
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
                    pending_r[slot] = 0;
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
                    if let MsgKind::ThreadLocal { offset, .. } = msg {
                        pending_tl[slot] = Some(offset);
                    }
                    pending_access[slot] = msg.access();
                    pending_r[slot] = msg.async_read_mask();
                    if msg.interpolates() {
                        last_varying = Some(slot);
                    } else if last_varying == Some(slot) {
                        last_varying = None;
                    }
                }
            }
        }
        wait_before[ci] = wmask;

        // Across any CFG branch or before falling into a labeled merge/loop header,
        // drain all pending async scoreboard slots so every branch target starts clean.
        if has_cfg
            && (matches!(c.msg, Some(MsgKind::BranchZ { .. } | MsgKind::Jump { .. }))
                || clauses.get(ci + 1).is_some_and(|n| !n.labels.is_empty()))
        {
            let mut dmask = 0u8;
            for s in 0..6 {
                if pending_w[s] != 0 || pending_r[s] != 0 {
                    dmask |= 1 << s;
                    pending_w[s] = 0;
                    pending_r[s] = 0;
                    pending_tl[s] = None;
                    pending_access[s] = Access::default();
                }
            }
            drain_after[ci] |= dmask;
        }
    }

    Ok(Some(Plan {
        clauses,
        places: label_to_clause,
        slot_of,
        wait_before,
        drain_after,
        last_tex,
        ld_var_preload,
        has_quad_helpers,
        wide_regs,
        tls_per_thread,
    }))
}

impl Plan {
    fn write(&self, is_fragment: bool, code: &mut Vec<u8>) -> Result<Encoded, Error> {
        let Self {
            clauses,
            places: label_to_clause,
            slot_of,
            wait_before,
            drain_after,
            last_tex,
            ..
        } = self;
        let n_clauses = clauses.len();
        // 5. Precompute exact clause byte offsets and CFG predecessor counts.
        let base_code_len = code.len();
        let mut clause_byte_off = Vec::with_capacity(n_clauses + 1);
        let mut cursor_bytes = 0usize;
        for c in clauses {
            clause_byte_off.push(cursor_bytes);
            let q = clause_quadwords(c.tuples.len(), c.consts.slots.len());
            cursor_bytes += q * 16;
        }
        clause_byte_off.push(cursor_bytes);

        let mut pred_count = vec![0usize; n_clauses];
        for (ci, c) in clauses.iter().enumerate() {
            match c.msg {
                Some(MsgKind::Jump { target }) => {
                    let &t = label_to_clause.get(&target).ok_or(Error::InvalidJob)?;
                    pred_count[t] += 1;
                }
                Some(MsgKind::BranchZ { target, .. }) => {
                    if ci + 1 < n_clauses {
                        pred_count[ci + 1] += 1;
                    }
                    let &t = label_to_clause.get(&target).ok_or(Error::InvalidJob)?;
                    pred_count[t] += 1;
                }
                _ => {
                    if ci + 1 < n_clauses {
                        pred_count[ci + 1] += 1;
                    }
                }
            }
        }

        // 6. Bit-pack every clause and record MRT blend return offsets.
        let mut returns = [0usize; 8];
        let mut total_tuples = 0usize;

        for (ci, c) in clauses.iter().enumerate() {
            let (succ1, succ2, is_branch, is_jump, branch_target) = match c.msg {
                Some(MsgKind::Jump { target }) => {
                    let t = label_to_clause[&target];
                    (Some(t), None, true, true, Some(t))
                }
                Some(MsgKind::BranchZ { target, .. }) => {
                    let t = label_to_clause[&target];
                    (
                        (ci + 1 < n_clauses).then_some(ci + 1),
                        Some(t),
                        true,
                        false,
                        Some(t),
                    )
                }
                _ => (
                    (ci + 1 < n_clauses).then_some(ci + 1),
                    None,
                    false,
                    false,
                    None,
                ),
            };
            let msg_ty = c.msg.map_or(0, MsgKind::message_type);
            let next_msg_ty = succ1
                .and_then(|s| clauses[s].msg)
                .map_or(0, MsgKind::message_type);
            let stg_reg = c.msg.map_or(0, MsgKind::staging_register);
            let td = is_fragment && last_tex.is_none_or(|lt| ci > lt);

            let mut header: u64 = (msg_ty << 35) | (slot_of[ci] << 32) | (stg_reg << 18);
            if td {
                header |= 1 << 15;
            }
            if succ1.is_some() || succ2.is_some() {
                let reconverge = is_branch || succ1.is_some_and(|s| pred_count[s] > 1);
                let flow: u64 = if reconverge { 2 } else { 3 };
                let prefetch: u64 = u64::from(!is_jump && succ1.is_some());
                let mut dep_wait = drain_after[ci];
                if let Some(s) = succ1 {
                    dep_wait |= wait_before[s];
                }
                if let Some(s) = succ2 {
                    dep_wait |= wait_before[s];
                }
                header |= (flow << 11)
                    | (prefetch << 16)
                    | (u64::from(dep_wait) << 24)
                    | (next_msg_ty << 40);
                let next_needs_sb =
                    |s: usize| matches!(clauses[s].msg, Some(MsgKind::Texc { sr_count: 1.., .. }));
                if matches!(
                    c.msg,
                    Some(
                        MsgKind::StoreVarying(_)
                            | MsgKind::ThreadLocal { store: true, .. }
                            | MsgKind::Memory { store: true, .. }
                            | MsgKind::Atomic { .. }
                            | MsgKind::Exchange { .. }
                            | MsgKind::StoreIdvsPosition
                            | MsgKind::Blend(_)
                            | MsgKind::BlendDual(_)
                            | MsgKind::BlendF16(_)
                    )
                ) || succ1.is_some_and(next_needs_sb)
                    || succ2.is_some_and(next_needs_sb)
                {
                    header |= 1 << 17; // staging_barrier
                }
            }

            let n = c.tuples.len();
            let (mut const_words, const_count, remap) = c.consts.finalize(n);
            let branch_slot = c.consts.branch;
            debug_assert_eq!(branch_slot.is_some(), branch_target.is_some());
            if let (Some(target_ci), Some(bs)) = (branch_target, branch_slot) {
                debug_assert!(bs < 5 && (bs - usize::from(ec0_packed(n))).is_multiple_of(2));
                let bytes = (clause_byte_off[target_ci] as i32) - (clause_byte_off[ci] as i32);
                let raw = (bytes as u32) & !0xF000_0000;
                // Format 12 constant pair with M1 = 4, which is the difference of the
                // upper four bits of both: E0.hi is PC-relative. E0.lo and E1 are
                // constants like any other.
                let m1 = ((const_words[bs + 1] >> 60) + 4) & 15;
                const_words[bs] =
                    (u64::from(raw) << 32) | (m1 << 60) | u64::from(c.consts.slots[bs].0);
            }
            let mut packed_tuples = [0u128; 8];
            for i in 0..n {
                let prev = if i == 0 { n - 1 } else { i - 1 };
                let fau_byte = if i + 1 == n
                    && let Some(bs) = branch_slot
                {
                    CONST_FAU_BASE[bs] | ((const_words[bs] & 0xf) as u8)
                } else {
                    match c.tuples[i].fau {
                        FauUse::None | FauUse::Zero => 0,
                        FauUse::Uniform(p) => 0x80 + p,
                        FauUse::ConstSlot(old_k) => {
                            let k = remap[old_k];
                            CONST_FAU_BASE[k] | ((const_words[k] & 0xf) as u8)
                        }
                        FauUse::Special(v) => v,
                    }
                };
                packed_tuples[i] =
                    pack_tuple_bits(&c.tuples[i], c.tuples[prev].phys_wr, i == 0, fau_byte)
                        .ok_or(Error::InvalidJob)?;
            }

            emit_clause_bytes(&packed_tuples[..n], header, &const_words, const_count, code);
            debug_assert_eq!(code.len() - base_code_len, clause_byte_off[ci + 1]);
            total_tuples += n;

            if let Some(MsgKind::Blend(slot) | MsgKind::BlendDual(slot) | MsgKind::BlendF16(slot)) =
                c.msg
                && succ1.is_some()
            {
                returns[usize::from(slot)] = code.len();
            }
        }

        code.resize(code.len() + PREFETCH_PADDING, 0);
        Ok(Encoded {
            returns,
            tuples: total_tuples,
            clauses: n_clauses,
            wait_6: (wait_before[0] & (1 << 6)) != 0,
            wait_7: (wait_before[0] & (1 << 7)) != 0,
            ld_var_preload: self.ld_var_preload,
            has_quad_helpers: self.has_quad_helpers,
            wide_regs: self.wide_regs,
            tls_per_thread: self.tls_per_thread,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::Operation;

    fn alu(op: GraphicsOp) -> AluInst {
        let Some(Lowered::Alu(inst)) = lower_op(op) else {
            panic!("expected an ALU instruction");
        };
        inst
    }

    #[test]
    fn signed_conversion_of_a_masked_byte_uses_the_unsigned_byte_lane() {
        for mask in [255, 511] {
            let mut ops = vec![
                lower_alu(
                    5,
                    Alu::Bitwise {
                        left: 4,
                        right: 8,
                        op: Bitwise::And,
                    },
                    Some((8, Src::Lit(mask))),
                )
                .unwrap(),
                lower_alu(
                    0,
                    Alu::IntegerToFloat {
                        src: 5,
                        signed: true,
                    },
                    None,
                )
                .unwrap(),
            ];
            peephole_block(&mut ops, 1);
            if mask == 255 {
                assert_eq!(ops.len(), 1);
                assert_eq!(ops[0].kind, AluKind::U8ToF32(0));
                assert_eq!(ops[0].srcs(), &[Src::Reg(4)]);
            } else {
                assert_eq!(ops.len(), 2);
                assert_eq!(ops[1].kind, AluKind::IntegerToFloat { signed: true });
            }
        }
    }

    #[test]
    fn a_branch_shares_the_tuple_of_its_comparison() {
        use GraphicsOp::*;
        let block = [
            BranchIfZero {
                cond: 1,
                invert: false,
                target: 0,
            },
            Move { dst: 0, src: 2 },
            Label(0),
            AlphaTest,
            Blend,
        ];
        let compare = |op| ArithmeticLiteral {
            dst: 1,
            op,
            src: 60,
            bits: 0x3e99_999a,
        };
        let encoded = |first: &[GraphicsOp]| {
            let ops: Vec<_> = first.iter().chain(&block).copied().collect();
            let mut code = Vec::new();
            let found = encode(&ops, true, &mut code).unwrap().unwrap();
            (found.tuples, found.clauses, code)
        };
        let alone = encoded(&[]);
        let float = encoded(&[compare(Alu::FCompare(FloatCmp::Gt, 0, 60))]);
        assert_eq!((float.0, float.1), (alone.0, alone.1));
        // One 64-bit constant has the number to compare with, without its last
        // four bits, and the distance.
        let word =
            |code: &[u8], at: usize| u128::from_le_bytes(code[at..][..16].try_into().unwrap());
        let constant = word(&float.2, 16) >> 8 & ((1 << 60) - 1);
        assert_eq!(constant as u32 & 0x0fff_ffff, 0x3e99_999a >> 4);
        assert_eq!(constant >> 56, 4, "relative to the clause");
        // An integer comparison needs a constant for 1.0 in its place.
        let whole = encoded(&[compare(Alu::FCompare(FloatCmp::SGt, 0, 60))]);
        assert_eq!(whole.0, alone.0 + 1);
    }

    #[test]
    fn scalar_spills_match_v7_private_memory_clauses() {
        use GraphicsOp::*;
        let scratch = |reg, store| ThreadLocal {
            reg,
            offset: 0x1234,
            store,
        };
        let ops = [scratch(53, true), scratch(0, false), AlphaTest, Blend];
        let mut code = Vec::new();
        let enc = encode(&ops, true, &mut code).unwrap().unwrap();
        assert_eq!(enc.tls_per_thread, 0x1238);
        for (i, reg, msg, next, opcode) in [
            (0usize, 53u128, 6u128, 5u128, 0x62dec),
            (32, 0, 5, 13, 0x60dec),
        ] {
            let bits = u128::from_le_bytes(code[i..i + 16].try_into().unwrap());
            let header = bits >> 83;
            assert_eq!(header >> 18 & 63, reg);
            assert_eq!(header >> 35 & 31, msg);
            assert_eq!(header >> 40, next);
            assert_eq!(header >> 32 & 7, 0);
            assert_ne!(header & (1 << 24), 0);
            assert_eq!((header >> 17) & 1, u128::from(msg == 6));
            let expected = crate::isa::extended(34 << 25, FMA_NOP, opcode, header, 0x1234);
            assert_eq!(code[i..i + 32], expected);
        }
    }

    #[test]
    fn private_messages_wait_for_word_and_staging_hazards() {
        use GraphicsOp::*;
        let st = |reg, offset| ThreadLocal {
            reg,
            offset,
            store: true,
        };
        let ld = |reg, offset| ThreadLocal {
            reg,
            offset,
            store: false,
        };
        let ops = [
            st(3, 0),
            st(4, 4),
            ld(7, 0),
            ld(8, 4),
            st(7, 8),
            st(9, 8),
            ld(10, 8),
            ld(10, 0),
            AlphaTest,
            Blend,
        ];
        let mut code = Vec::new();
        let enc = encode(&ops, true, &mut code).unwrap().unwrap();
        assert_eq!(enc.tls_per_thread, 12);
        let header = |i: usize| {
            let bytes = &code[32 * i..32 * i + 16];
            u128::from_le_bytes(bytes.try_into().unwrap()) >> 83
        };
        let slot = |i| (header(i) >> 32) & 7;
        let wait = |i| (header(i) >> 24) & 63;
        // Independent stores can overlap. Each following fill must wait
        // for its own address even when its register differs from the store.
        assert_eq!(wait(0), 0);
        assert_ne!(slot(0), slot(1));
        assert_eq!(wait(1), 1 << slot(0));
        assert_eq!(wait(2), 1 << slot(1));
        assert_eq!(wait(3), 1 << slot(2)); // store consumes the first fill
        assert_eq!(wait(4), 1 << slot(4)); // two stores to the same word
        assert_eq!(wait(5), 1 << slot(5)); // fill reads the latest store
        assert_eq!(wait(6), 1 << slot(6)); // both fills target r10
        assert_eq!(wait(7), (1 << slot(3)) | (1 << slot(7))); // drain at ATEST
    }

    /// The words of all clauses for the second unit, without the operands.
    fn adds(ops: &[GraphicsOp], fragment: bool) -> Vec<u32> {
        let mut code = Vec::new();
        encode(ops, fragment, &mut code).unwrap().unwrap();
        let words = code.as_chunks::<16>().0.iter();
        words
            .map(|&w| u128::from_le_bytes(w))
            .map(|w| (w >> 66 & 0x1ffff) as u32 | ((w & 7) as u32) << 17)
            .map(|add| add & !0x1ff)
            .collect()
    }

    #[test]
    fn messages_take_a_number_from_the_instruction_in_front() {
        use GraphicsOp::*;
        let output = [
            Literal { dst: 4, bits: 17 },
            VaryingAddressOf(4),
            StoreVarying,
        ];
        let input = [
            Literal { dst: 9, bits: 16 },
            AttributeOf {
                reg: 9,
                dst_base: 48,
                signed: None,
            },
            End,
        ];
        for (ops, operand) in [(output, "r62, r4"), (input, "r62, r9")] {
            let model = model::Model::new(&ops, false).unwrap().to_string();
            assert!(!model.contains(operand), "{model}");
        }
    }

    #[test]
    fn the_number_of_an_attribute_can_come_from_a_register() {
        use GraphicsOp::*;
        for (signed, expected) in [
            (None, 0x43c00),
            (Some(true), 0x45c00),
            (Some(false), 0x47c00),
        ] {
            let load = AttributeOf {
                reg: 9,
                dst_base: 48,
                signed,
            };
            let ops = [load, VaryingAddress(0), StoreVarying];
            let adds = adds(&ops, false);
            assert!(adds.contains(&expected), "{signed:?}: {adds:x?}");
        }
    }

    #[test]
    fn words_between_the_stages_are_not_converted() {
        use GraphicsOp::*;
        let load = |flat, lanes| InterpolateInto {
            slot: 1,
            dst_base: 8,
            lanes,
            flat,
        };
        for (fragment, ops, expected) in [
            (false, vec![VaryingAddress(1), StoreVarying], 0xc0800),
            (false, vec![WordsAddress(1), StoreVarying], 0xc8000),
            (false, vec![VaryingAddressOf(9), StoreVarying], 0xc0c00),
            (false, vec![WordsAddressOf(9), StoreVarying], 0xc8400),
            (true, vec![load(false, 4), AlphaTest, Blend], 0x50200),
            (true, vec![load(false, 2), AlphaTest, Blend], 0x50000),
            (true, vec![load(true, 4), AlphaTest, Blend], 0xcfa00),
        ] {
            // The clause with the message has nothing else.
            let adds = adds(&ops, fragment);
            assert!(adds.contains(&expected), "{ops:?}: {adds:x?}");
        }
    }

    #[test]
    fn each_varying_waits_for_the_one_before() {
        use GraphicsOp::*;
        let load = |slot: u8| InterpolateInto {
            slot,
            dst_base: 44 + 4 * slot,
            lanes: 4,
            flat: slot == 3,
        };
        let sample = |dst_base, u| Sample2DInto {
            unit: 0,
            dst_base,
            uv: [u, u + 1],
            skip: false,
        };
        let ops = [
            load(1),
            load(2),
            load(3),
            sample(4, 48),
            sample(0, 52),
            AlphaTest,
            Blend,
        ];
        let mut code = Vec::new();
        encode(&ops, true, &mut code).unwrap().unwrap();
        let header = |i: usize| {
            let bytes = &code[16 * i..16 * i + 16];
            u128::from_le_bytes(bytes.try_into().unwrap()) >> 83
        };
        let slot = |i| (header(i) >> 32) & 7;
        let kind = |i| (header(i) >> 35) & 31;
        // A clause has the slots that the next one waits for.
        let wait = |i| (header(i) >> 24) & 63;
        assert_eq!([0, 1, 2, 3, 4].map(kind), [1, 1, 1, 3, 3]);
        assert_eq!(wait(0), 1 << slot(0));
        assert_eq!(wait(1), 1 << slot(1));
        // The lookups take what is there by now, and do not wait.
        assert_eq!([wait(2), wait(3)], [0, 0]);
        assert_ne!(slot(3), slot(2));
        assert_ne!(wait(4) & 1 << slot(4), 0);
    }

    /// Clauses that have nothing but a message each.
    fn messages(ops: &[GraphicsOp]) -> Vec<u128> {
        let mut code = Vec::new();
        encode(ops, false, &mut code).unwrap().unwrap();
        let clauses = code.as_chunks::<16>().0.iter();
        clauses.map(|&c| u128::from_le_bytes(c)).collect()
    }

    #[test]
    fn accesses_to_memory_keep_the_order_that_somebody_can_see() {
        use GraphicsOp::*;
        let access = |store, reg, place| Memory {
            store,
            words: 1,
            reg,
            address: 20,
            place,
        };
        let (global, shared) = (Place::Global, Place::Workgroup);
        let add = |reg, address| Atomic {
            op: Operation::Add,
            reg,
            address,
            place: global,
        };
        // Each access with those that it has to wait for.
        let ops: [(GraphicsOp, &[usize]); 11] = [
            (access(false, 0, global), &[]),
            (access(false, 1, global), &[]),
            (access(true, 2, shared), &[]),
            (access(true, 3, global), &[0, 1]),
            (access(false, 4, shared), &[2]),
            // This one gets the register that the store has read.
            (access(false, 3, shared), &[]),
            // Behind the fence.
            (access(false, 5, shared), &[3, 4, 5]),
            (Barrier, &[6]),
            (access(false, 6, global), &[7]),
            (add(8, 21), &[8]),
            (add(10, 21), &[9]),
        ];
        let mut list: Vec<_> = ops.iter().map(|&(op, _)| op).collect();
        list.insert(6, Fence);
        list.push(End);
        let clauses = messages(&list);
        let header = |i: usize| clauses[i] >> 83;
        let slot = |i| header(i) >> 32 & 7;
        assert_eq!(slot(7), 7, "the slot of all barriers");
        for (i, (op, after)) in ops.iter().enumerate() {
            let kind = header(i) >> 35 & 31;
            assert_eq!(kind, op.message(), "{i}");
            // The next clause starts when the registers have been read.
            let reads = matches!(op, Memory { store: true, .. } | Atomic { .. });
            assert_eq!(header(i) >> 17 & 1, u128::from(reads), "{i}");
            // A clause has the slots that the next one waits for.
            if let Some(before) = i.checked_sub(1) {
                let wait = header(before) >> 24 & 0xff;
                let slots = after.iter().fold(0, |all, &j| all | 1 << slot(j));
                assert_eq!(wait, slots, "{i}: {op:?}");
            }
        }
        // Nothing is on its way when the shader ends.
        assert_eq!(header(10) >> 24 & 0xff, 1 << slot(10));
    }

    #[test]
    fn computed_addresses_of_private_memory_have_an_order_of_their_own() {
        use GraphicsOp::*;
        let access = |store, reg, place| Memory {
            store,
            words: 1,
            reg,
            address: 20,
            place,
        };
        let (global, own) = (Place::Global, Place::Private);
        let ops = [
            access(true, 0, own),
            access(false, 1, global),
            access(false, 2, own),
            access(false, 3, own),
            access(true, 4, own),
            End,
        ];
        let clauses = messages(&ops);
        let header = |i: usize| clauses[i] >> 83;
        let slot = |i| header(i) >> 32 & 7;
        // A clause has the slots that the next one waits for.
        let waits = |i: usize| header(i - 1) >> 24 & 0xff;
        assert_eq!([1, 3].map(waits), [0, 0]);
        assert_eq!(waits(2), 1 << slot(0));
        assert_eq!(waits(4), 1 << slot(2) | 1 << slot(3));
        let mut code = Vec::new();
        let space = PrivateMemory { bytes: 100 };
        let encoded = encode(&[ops[0], ops[5], space], false, &mut code);
        assert_eq!(encoded.unwrap().unwrap().tls_per_thread, 100);
    }

    #[test]
    fn a_store_that_moves_on_leaves_its_neighbor_behind() {
        use GraphicsOp::*;
        let private = |reg, offset, store| ThreadLocal { reg, offset, store };
        // The store of r54 is beside the product first, and then behind the literal.
        let ops = [
            private(6, 12, true),
            Arithmetic {
                dst: 52,
                op: Alu::FMul(2, 3),
            },
            private(54, 12, false),
            private(54, 0, true),
            Literal { dst: 53, bits: 0 },
            private(53, 4, true),
            private(52, 8, true),
            End,
        ];
        let model = model::Model::new(&ops, false).unwrap().to_string();
        assert!(model.contains("r52 = FMul(r2, r3)"), "{model}");
    }

    #[test]
    fn what_a_shader_leaves_of_the_coverage_reaches_the_alpha_test() {
        use GraphicsOp::*;
        let and = Alu::Bitwise {
            op: Bitwise::And,
            left: 60,
            right: 5,
        };
        let ops = [Arithmetic { dst: 60, op: and }, AlphaTest, BlendTarget(0)];
        let mut code = Vec::new();
        encode(&ops, true, &mut code).unwrap().unwrap();
        let whole = code.len();
        let mut code = Vec::new();
        encode(&ops[1..], true, &mut code).unwrap().unwrap();
        // The instruction is there, in front of the test and not beside it.
        assert!(whole >= code.len() + 16, "{whole} {}", code.len());
    }

    #[test]
    fn atomics_are_those_of_the_programs_that_have_nothing_else() {
        use GraphicsOp::*;
        for op in [
            Operation::Add,
            Operation::SignedMin,
            Operation::SignedMax,
            Operation::Min,
            Operation::Max,
            Operation::And,
            Operation::Or,
            Operation::Xor,
            Operation::Exchange,
            Operation::CompSwap,
        ] {
            let known = crate::atomic::Program {
                op,
                step: 1,
                compare: u32::from(op == Operation::CompSwap),
                return_values: true,
            };
            let known = known.code();
            let known = known.as_chunks::<16>().0.iter();
            let known: Vec<_> = known.map(|&c| u128::from_le_bytes(c)).collect();
            let (reg, address, place) = (2, 0, Place::Global);
            let compare = op == Operation::CompSwap;
            let message = match op.computational() {
                Some(_) => Atomic {
                    op,
                    reg,
                    address,
                    place,
                },
                None => Exchange {
                    compare,
                    reg,
                    address,
                    place,
                },
            };
            let mut ops = vec![message];
            if op.computational().is_some() {
                ops.push(Arithmetic {
                    dst: 4,
                    op: Alu::AtomicResult(op, 2, 3),
                });
            }
            ops.push(End);
            let made = messages(&ops);
            // Both instructions, without where the zero in the upper half of
            // the address comes from.
            let zero = 7 << 3;
            let fma = |c: u128| c >> 43 & ((1 << 23) - 1) & !zero;
            let add = |c: u128| (c >> 66 & 0x1ffff | (c & 7) << 17) & !zero;
            let kind = |c: u128| c >> 118 & 31;
            let is_atomic = |c: &u128| kind(*c) == 7;
            let theirs = *known.iter().find(|c| is_atomic(c)).unwrap();
            let ours = *made.iter().find(|c| is_atomic(c)).unwrap();
            assert_eq!(fma(ours), fma(theirs), "{op:?}");
            assert_eq!(add(ours), add(theirs), "{op:?}");
        }
    }

    #[test]
    fn early_fill_preserves_all_register_and_message_order() {
        let mut load = Clause::new();
        load.msg = Some(MsgKind::ThreadLocal {
            reg: 7,
            offset: 0,
            store: false,
        });
        let mut independent = Clause::new();
        independent.sync_writes = 1 << 8;
        let mut stop = Clause::new();
        stop.sync_reads = 1 << 7;
        let mut clauses = [stop, independent, load];
        hoist_private_loads(&mut clauses);
        assert_eq!(clauses[0].sync_reads, 1 << 7);
        assert!(matches!(clauses[1].msg, Some(MsgKind::ThreadLocal { .. })));
        assert_eq!(clauses[2].sync_writes, 1 << 8);
        clauses[0].sync_reads = 0;
        clauses[0].sync_writes = 1 << 7;
        hoist_private_loads(&mut clauses);
        assert_eq!(clauses[0].sync_writes, 1 << 7);
        clauses[0].sync_writes = 0;
        clauses[0].msg = Some(MsgKind::ThreadLocal {
            reg: 5,
            offset: 0,
            store: true,
        });
        hoist_private_loads(&mut clauses);
        assert!(matches!(
            clauses[0].msg,
            Some(MsgKind::ThreadLocal { store: true, .. })
        ));
    }

    #[test]
    fn a_fill_stays_behind_a_label() {
        let clause = |label: Option<u16>, writes: u64, load: bool| {
            let mut c = Clause::new();
            c.labels.extend(label);
            c.sync_writes = writes;
            c.msg = load.then_some(MsgKind::ThreadLocal {
                reg: 7,
                offset: 0,
                store: false,
            });
            c
        };
        let place = |mut clauses: [Clause; 3]| {
            hoist_private_loads(&mut clauses);
            clauses.iter().position(|c| c.msg.is_some())
        };
        let other = |label| clause(label, 1 << 8, false);
        // Another path comes in at the label, and would miss the fill.
        assert_eq!(
            place([other(None), other(None), clause(None, 0, true)]),
            Some(0)
        );
        assert_eq!(
            place([other(None), other(Some(1)), clause(None, 0, true)]),
            Some(2)
        );
        assert_eq!(
            place([other(None), other(None), clause(Some(1), 0, true)]),
            Some(2)
        );

        // Both stages can have branches and private memory together.
        use GraphicsOp::*;
        let private = |reg, store| ThreadLocal {
            reg,
            offset: 4,
            store,
        };
        let double = |dst: u8, src: u8| Arithmetic {
            dst,
            op: Alu::FAdd(src, src),
        };
        let mut ops = vec![
            Literal { dst: 5, bits: 0 },
            private(5, true),
            BranchIfZero {
                cond: 5,
                invert: false,
                target: 1,
            },
            double(5, 5),
            Label(1),
            private(6, false),
            double(0, 6),
            double(1, 6),
            double(2, 6),
            double(3, 6),
        ];
        for (fragment, end) in [
            (true, vec![AlphaTest, Blend]),
            (false, vec![VaryingAddress(0), StoreVarying]),
        ] {
            let count = ops.len();
            ops.extend(end);
            let encoded = encode(&ops, fragment, &mut Vec::new()).unwrap().unwrap();
            assert_eq!(encoded.tls_per_thread, 8);
            ops.truncate(count);
        }
    }

    #[test]
    fn the_depth_of_a_pixel_comes_from_the_depth_unit() {
        let kind = |w| MsgKind::FragCoordInto { dst: 2, w }.message_type();
        assert_eq!(kind(true), MsgKind::PointCoord.message_type());
        assert_eq!(kind(false), MsgKind::EmitDepth(0).message_type());
    }

    #[test]
    fn components_that_any_path_reads_are_loaded_early() {
        use GraphicsOp::*;
        let load = InterpolateInto {
            slot: 0,
            dst_base: 0,
            lanes: 4,
            flat: false,
        };
        let sample = |uv: [u8; 2]| Sample2DInto {
            unit: 0,
            dst_base: 0,
            uv,
            skip: false,
        };
        let color = |ops: &mut Vec<GraphicsOp>| {
            ops.extend((0..4).map(|dst| Literal { dst, bits: 0 }));
        };
        let end = [AlphaTest, BlendTarget(0)];
        let components = |ops: &[GraphicsOp]| {
            let code = encode(ops, true, &mut Vec::new());
            code.unwrap().unwrap().ld_var_preload
        };
        // One path fills the registers, and the other one reads them.
        let mut ops = vec![
            load,
            Arithmetic {
                dst: 58,
                op: Alu::FAdd(0, 1),
            },
            BranchIfZero {
                cond: 58,
                invert: false,
                target: 1,
            },
        ];
        color(&mut ops);
        ops.extend([Jump { target: 0 }, Label(1), sample([2, 3]), Label(0)]);
        ops.extend(end);
        assert_eq!(components(&ops), Some(4));
        // Without a branch the values are gone.
        let mut ops = vec![load, sample([0, 1]), sample([2, 3])];
        ops.extend(end);
        assert_eq!(components(&ops), Some(2));
    }

    #[test]
    fn values_can_stay_in_registers_that_no_blend_shader_uses() {
        use GraphicsOp::*;
        let color = |from: u8| {
            (0..4).map(move |dst| Move {
                dst,
                src: from + dst,
            })
        };
        let code = |keep: u8, saved: bool| {
            let mut ops = vec![InterpolateInto {
                slot: 0,
                dst_base: 0,
                lanes: 4,
                flat: false,
            }];
            if saved {
                ops.extend((0..4).map(|lane| Move {
                    dst: keep + lane,
                    src: lane,
                }));
            }
            ops.extend((0..4).map(|dst| Literal { dst, bits: 0 }));
            ops.extend([AlphaTest, BlendTarget(0)]);
            ops.extend(color(keep));
            ops.push(BlendTarget(1));
            let mut code = Vec::new();
            let encoded = encode(&ops, true, &mut code).unwrap().unwrap();
            (encoded.ld_var_preload, code)
        };
        for keep in [4, 52, 56] {
            let (varying, saved) = code(keep, true);
            assert_eq!(varying, Some(4), "r{keep}");
            assert_ne!(saved, code(keep, false).1, "r{keep}");
        }
    }

    #[test]
    fn reject_uninitialized_and_invalid_tls_accesses() {
        use GraphicsOp::*;
        let store = ThreadLocal {
            reg: 5,
            offset: 4,
            store: true,
        };
        let load = ThreadLocal {
            reg: 6,
            offset: 4,
            store: false,
        };
        let mut code = Vec::new();
        for ops in [
            vec![load, store],
            vec![
                store,
                ThreadLocal {
                    reg: 6,
                    offset: 0,
                    store: false,
                },
            ],
        ] {
            assert!(matches!(
                encode(&ops, true, &mut code),
                Err(Error::InvalidScratch)
            ));
        }
        assert!(
            lower_op(ThreadLocal {
                reg: 60,
                offset: 0,
                store: true
            })
            .is_none()
        );
        // Fragment shaders may use r61..r63 for both ALU and TL spills;
        // vertex shaders reserve r61..r63 for hardware inputs and reject writes.
        let mut frag_code = Vec::new();
        let frag_ops = [
            Literal {
                dst: 61,
                bits: 1.0f32.to_bits(),
            },
            ArithmeticLiteral {
                dst: 62,
                op: Alu::FMul(61, 60),
                src: 60,
                bits: 2.0f32.to_bits(),
            },
            ThreadLocal {
                reg: 62,
                offset: 0,
                store: true,
            },
            ThreadLocal {
                reg: 63,
                offset: 0,
                store: false,
            },
            Arithmetic {
                dst: 0,
                op: Alu::FAdd(63, 61),
            },
            AlphaTest,
            Blend,
        ];
        let enc = encode(&frag_ops, true, &mut frag_code).unwrap().unwrap();
        assert_eq!(enc.tls_per_thread, 4);
        let mut vert_code = Vec::new();
        assert!(
            encode(
                &[Literal {
                    dst: 61,
                    bits: 1.0f32.to_bits()
                }],
                false,
                &mut vert_code
            )
            .unwrap()
            .is_none()
        );
        assert!(
            lower_op(ThreadLocal {
                reg: 5,
                offset: 2,
                store: false
            })
            .is_none()
        );
        assert!(code.is_empty());
    }

    #[test]
    fn another_lane_reads_its_data_from_a_register() {
        let op = |dst, op| lower_alu(dst, op, None).unwrap();
        // The difference between two lanes, of a value that the instruction
        // right before may have computed.
        for before in 0..6 {
            let mut alu: Vec<_> = (0..before)
                .map(|i| op(20 + i, Alu::FMul(4 + i, 5)))
                .collect();
            alu.extend([
                op(8, Alu::LaneId),
                op(9, Alu::FloatToIntNearest(4)),
                op(1, Alu::Fma(4, 5, 6)),
                op(2, Alu::ClperOld { data: 1, lane: 8 }),
                op(3, Alu::ClperOld { data: 1, lane: 9 }),
                op(0, Alu::FSub(2, 3)),
            ]);
            let mut clauses = Vec::new();
            let block = Block {
                labels: Vec::new(),
                alu,
                tail: None,
                live_out: 1 | 0x3f << 20,
                live_behind: 1 | 0x3f << 20,
            };
            schedule_block(&block, &mut clauses).unwrap();
            let data = |tuple: &ScheduledTuple| match &tuple.add {
                Some(SlotOp::Alu {
                    kind: AluKind::ClperOld,
                    srcs,
                    ..
                }) => Some(srcs[0]),
                _ => None,
            };
            let found: Vec<_> = clauses
                .iter()
                .flat_map(|c| &c.tuples)
                .filter_map(data)
                .collect();
            assert_eq!(found, [ResolvedSrc::Reg(1); 2], "{before}");
        }
    }

    #[test]
    fn limits_around_zero_cost_nothing_behind_a_product() {
        let literal = |dst, v: f32| {
            alu(GraphicsOp::Literal {
                dst,
                bits: v.to_bits(),
            })
        };
        let limited = |low: f32, high: f32, live_out: u64| {
            let mut ops = vec![
                lower_alu(0, Alu::Fma(4, 5, 6), None).unwrap(),
                literal(8, low),
                lower_alu(1, Alu::FMax(0, 8), None).unwrap(),
                literal(9, high),
                lower_alu(2, Alu::FMin(9, 1), None).unwrap(),
            ];
            peephole_block(&mut ops, live_out);
            let found = ops.iter().map(|op| (op.kind, op.clamp));
            found.collect::<Vec<_>>()
        };
        assert_eq!(limited(-1., 1., 1 << 2), [(AluKind::Fma, 2)]);
        assert_eq!(limited(0., 1., 1 << 2), [(AluKind::Fma, 3)]);
        // Other limits, or a use of what comes before them, keep all three.
        assert_eq!(limited(-1., 2., 1 << 2).len(), 3);
        assert_eq!(limited(-2., 1., 1 << 2).len(), 3);
        assert_eq!(limited(-1., 1., 1 << 2 | 1).len(), 3);
        assert_eq!(limited(-1., 1., 1 << 2 | 1 << 1).len(), 3);
    }

    fn bits(dst: u8, left: u8, right: u8, op: Bitwise) -> AluInst {
        lower_alu(dst, Alu::Bitwise { left, right, op }, None).unwrap()
    }

    #[test]
    fn joined_instructions_find_what_the_first_one_has_read() {
        let select = Alu::FSelect {
            cond: 0,
            yes: 1,
            no: 3,
        };
        let pairs = [
            [
                lower_alu(0, Alu::FCompare(FloatCmp::Gt, 0, 1), None).unwrap(),
                lower_alu(2, select, None).unwrap(),
            ],
            [bits(0, 0, 1, Bitwise::Shl), bits(2, 0, 3, Bitwise::And)],
        ];
        for pair in pairs {
            let mut ops = pair.to_vec();
            peephole_block(&mut ops, 1 << 2);
            // The second one reads register 0 again, so nothing may write to it.
            let last = ops.pop().unwrap();
            assert_ne!(last.kind, pair[1].kind);
            assert!(last.srcs().contains(&Src::Reg(0)));
            assert!(ops.iter().all(|op| op.srcs() == [Src::Reg(op.dst)]));
        }
        // The first selection takes the place of what has been compared. The second
        // one still needs the result, whose place it takes.
        let select =
            |dst, yes, no| lower_alu(dst, Alu::FSelect { cond: 4, yes, no }, None).unwrap();
        let mut ops = vec![
            lower_alu(4, Alu::FCompare(FloatCmp::SGt, 0, 1), None).unwrap(),
            select(0, 2, 3),
            select(4, 5, 6),
        ];
        peephole_block(&mut ops, 1 | 1 << 4);
        assert!(ops.len() == 3 && matches!(ops[0].kind, AluKind::FCompare(_)));
        // An exclusive or with all ones would need the value from before it.
        let ones = alu(GraphicsOp::Literal {
            dst: 8,
            bits: u32::MAX,
        });
        let mut ops = vec![
            ones,
            bits(0, 0, 8, Bitwise::Xor),
            bits(2, 3, 0, Bitwise::Xor),
        ];
        peephole_block(&mut ops, 1 << 2);
        let kinds: Vec<_> = ops.iter().map(|op| op.kind).collect();
        assert_eq!(kinds, [AluKind::Bitwise(Bitwise::Xor); 2]);
    }

    #[test]
    fn a_single_push_yields_to_two_constants_in_one_fma() {
        let mut ops = vec![
            alu(GraphicsOp::Push { dst: 8, word: 3 }),
            alu(GraphicsOp::Literal {
                dst: 9,
                bits: 2.75f32.to_bits(),
            }),
            alu(GraphicsOp::Literal {
                dst: 10,
                bits: (-1.5f32).to_bits(),
            }),
            lower_alu(0, Alu::Fma(8, 9, 10), None).unwrap(),
        ];
        peephole_block(&mut ops, 1);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].srcs(), &[Src::Push(3)]);
        assert_eq!(
            ops[1].srcs(),
            &[
                Src::Reg(8),
                Src::Lit(2.75f32.to_bits()),
                Src::Lit((-1.5f32).to_bits())
            ]
        );
    }

    #[test]
    fn shared_uniform_leaves_fau_available_for_private_literals() {
        let mut ops = vec![alu(GraphicsOp::Push { dst: 8, word: 3 })];
        let factors = [0.25f32, -0.5, 1.25].map(f32::to_bits);
        for (i, bits) in factors.into_iter().enumerate() {
            ops.push(alu(GraphicsOp::Literal { dst: 9, bits }));
            ops.push(lower_alu(i as u8, Alu::FMul(8, 9), None).unwrap());
        }
        peephole_block(&mut ops, 0b111);
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0].srcs(), &[Src::Push(3)]);
        for (inst, bits) in ops[1..].iter().zip(factors) {
            assert_eq!(inst.kind, AluKind::FMul);
            assert_eq!(inst.srcs(), &[Src::Reg(8), Src::Lit(bits)]);
        }
    }

    #[test]
    fn shared_uniform_still_folds_when_all_consumers_can_read_it() {
        let mut ops = vec![
            alu(GraphicsOp::Push { dst: 8, word: 3 }),
            lower_alu(0, Alu::FMul(8, 4), None).unwrap(),
            lower_alu(1, Alu::FSub(5, 8), None).unwrap(),
        ];
        peephole_block(&mut ops, 0b11);
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].srcs(), &[Src::Push(3), Src::Reg(4)]);
        assert_eq!(ops[1].srcs(), &[Src::Reg(5), Src::Push(3)]);
    }
}
