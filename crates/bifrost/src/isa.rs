//! Scalar Bifrost v7 compute instructions. Each clause is a single 16-byte
//! format-0 tuple. This keeps dependencies explicit and leaves staging and
//! scoreboard slot zero available to the final storage write.
//!
//! Reference fields: Bifrost ISA.xml and bifrost.h in Mesa 26.2.8. No
//! compiler or generated packer is linked or called here.
use crate::{Error, atomic::Operation};
pub mod blend;
mod forward;
mod literal;
pub mod schedule;
pub use forward::Forward;
mod blit;
pub(crate) use blit::blit_program;
pub(crate) mod record;

/// Internal scalar compute convention: u0 holds the output VA, with
/// incoming 32-bit words starting at the low half of u1.
pub const MAX_INPUT_WORDS: u8 = 62;
pub const PREFETCH_PADDING: usize = 112;

/// Two-register 32-bit integer operations. Shift counts occupy byte zero
/// of the right register. Callers supply values in 0..32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bitwise {
    Shl,
    /// Logical right shift. No arithmetic sign extension.
    Shr,
    /// Arithmetic right shift, replicating the sign of the left word.
    AShr,
    And,
    Or,
    Xor,
}

/// What one instruction finds in the bits of a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bits {
    /// All of them in the opposite order.
    Reversed,
    /// The number of ones.
    Ones,
    /// The number of zeros above the highest one.
    LeadingZeros,
}
impl Bits {
    pub fn of(self, word: u32) -> u32 {
        match self {
            Self::Reversed => word.reverse_bits(),
            Self::Ones => word.count_ones(),
            Self::LeadingZeros => word.leading_zeros(),
        }
    }
}

/// Floating-point and integer comparison mode for Bifrost `CSEL.<type>.<cmp>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FloatCmp {
    Eq = 0,
    Gt = 1,
    Ge = 2,
    IEq = 3,
    SGt = 4,
    SGe = 5,
    UGt = 6,
    UGe = 7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alu {
    Bitwise {
        left: u8,
        right: u8,
        op: Bitwise,
    },
    /// Convert an integer texel lane numerically after the bounds mask.
    IntegerToFloat {
        src: u8,
        signed: bool,
    },
    /// Truncate an f32 register toward zero into signed or unsigned i32 (`general::encode`).
    FloatToInt {
        src: u8,
        signed: bool,
    },
    /// Round an f32 register to nearest-even signed i32 (`+F32_TO_S32`, `general::encode`).
    FloatToIntNearest(u8),
    /// Bifrost hardware `2^(scaled / 2^24)` (`+FEXP.f32 fixed, scaled`).
    FExp {
        fixed: u8,
        scaled: u8,
    },
    /// Bifrost hardware `FREXPE.f32.log` exponent extraction for `log2(x)`.
    FrexpeLog(u8),
    /// Bifrost hardware `*FADD_LSCALE.f32(a, x)` (`-1.0 + mantissa` for `log2(x)`).
    FAddLScale(u8, u8),
    /// Bifrost hardware `+FLOGD.f32(x)` (`log2(m) / (m - 1.0)`).
    FLogD(u8),
    /// Bifrost hardware `*FADD.f32 dst, src.abs, #0.neg` (`general::encode`).
    FAbs(u8),
    /// `BITREV.i32`, `POPCOUNT.i32` or `CLZ.u32` (`general::encode`).
    Bits(Bits, u8),
    /// A float times a power of two, `+LDEXP.f32` (`general::encode`).
    Scale {
        src: u8,
        exponent: u8,
    },
    /// `CSEL.f32.<cmp>(a, b, 1.0, 0.0)` (`general::encode`).
    FCompare(FloatCmp, u8, u8),
    /// `CSEL.f32.gt(cond, 0.0, yes, no)` (`general::encode`).
    FSelect {
        cond: u8,
        yes: u8,
        no: u8,
    },
    /// The same for a condition that is 1.0 or 0.0. This one fits into both pipes
    /// (`general::encode`).
    Pick {
        cond: u8,
        yes: u8,
        no: u8,
    },
    /// Unsigned clamp `CSEL.u32.ge(src, limit, 0, src)` (`general::encode`).
    ClampIndex {
        src: u8,
        limit: u32,
    },
    /// Warp/quad lane index `0..=3` from FAU `lane_id.x` (`general::encode`).
    LaneId,
    /// Cross-lane permute `CLPER_OLD.i32(data, lane)` (`general::encode`).
    ClperOld {
        data: u8,
        lane: u8,
    },
    /// `ATOM_POST.i32`: the value that a word in memory had before the
    /// `GraphicsOp::Atomic` whose results are in these registers
    /// (`general::encode`).
    AtomicResult(Operation, u8, u8),

    Uniform(u8),
    GlobalInvocationX,
    Add(u8, u8),
    Sub(u8, u8),
    Mul(u8, u8),
    FAdd(u8, u8),
    FSub(u8, u8),
    FMul(u8, u8),
    Fma(u8, u8, u8),
    Reciprocal(u8),
    ReciprocalSqrt(u8),
    Floor(u8),
    RoundEven(u8),
    /// Low six bits of an encoded phase, in units of pi/32.
    SinTable(u8),
    CosTable(u8),
    FMin(u8, u8),
    FMax(u8, u8),
}

pub(crate) const FMA_NOP: u32 = 0x701963;
pub(crate) const ADD_NOP: u32 = 0x3d964;
const STORE: u128 = 6;

// ADD-side FP32 arithmetic shared by the scalar and feedback validators.
// The caller checks FMA_NOP, register liveness and a full re-encoding.
pub(crate) fn decode_float_add(
    add: u32,
    read: impl Fn(u32) -> Result<u8, Error>,
) -> Result<Alu, Error> {
    use Alu::*;
    Ok(match add & !7 {
        0x66000 => Reciprocal(read(add)?),
        0x66100 => ReciprocalSqrt(read(add)?),
        0x3ec28 => Floor(read(add)?),
        0x3e828 => RoundEven(read(add)?),
        0x67a80 => SinTable(read(add)?),
        0x67a88 => CosTable(read(add)?),
        _ if add & !63 == 0 => FMax(read(add)?, read(add >> 3)?),
        _ if add & !63 == 0x10000 => FMin(read(add)?, read(add >> 3)?),
        _ => return Err(Error::InvalidJob),
    })
}

// Bits 75..77 of the tuple live in the sync byte. The header occupies the
// high 45 bits of this format. Use no embedded constants or passthrough.
pub(crate) fn clause(ports: u128, fma: u32, add: u32, header: u128) -> [u8; 16] {
    let add = u128::from(add);
    let sync = 0x48 | add >> 17;
    let tuple = ports | u128::from(fma) << 35 | (add & 0x1ffff) << 58;
    (sync | tuple << 8 | header << 83).to_le_bytes()
}

// EC0's bottom nibble travels in FAU selector 4. Format 12 supplies
// the upper 60 bits and a second unused constant whose top nibble
// makes M1 zero (no PC modifier).
pub(crate) fn extended(regs: u128, fma: u32, add: u32, header: u128, pair: u64) -> [u8; 32] {
    let mut tuple = clause(regs | 0x40 | u128::from(pair & 15), fma, add, header);
    tuple[0] &= !0x40;
    let quad = 0x70 | (u128::from(pair >> 4) << 8) | (u128::from(pair >> 60) << 124);
    let mut out = [0; 32];
    out[..16].copy_from_slice(&tuple);
    out[16..].copy_from_slice(&quad.to_le_bytes());
    out
}

/// Use the low 16 work registers in the 32-register split file. For two
/// distinct reads, port 0 must be the smaller. An absent port 1 holds the
/// control mode instead. Port 2 mirrors the destination except for FMA's
/// third operand. In one-tuple clauses the write ports wrap to this tuple.
fn ports(dst: u8, src: &[u8], add: bool) -> Result<(u128, u32), Error> {
    if dst >= 16 || src.iter().any(|&s| s >= 16) {
        return Err(Error::InvalidRegister);
    }
    full_ports(dst, src, add)
}

/// Full register file for compute kernels explicitly using 64 registers.
pub(crate) fn full_ports(dst: u8, src: &[u8], add: bool) -> Result<(u128, u32), Error> {
    if dst >= 64 || src.len() > 3 || src.iter().any(|r| *r >= 64) {
        return Err(Error::InvalidRegister);
    }
    let mut read = [0; 3];
    let mut n = 0;
    for &r in src {
        if !read[..n].contains(&r) {
            read[n] = r;
            n += 1;
        }
    }
    if n >= 2 && read[1] < read[0] {
        read.swap(0, 1);
    }
    let mut selectors = 0;
    for (i, &r) in src.iter().enumerate() {
        let port = read[..n]
            .iter()
            .position(|&x| x == r)
            .ok_or(Error::InvalidRegister)?;
        selectors |= (port as u32) << (3 * i);
    }
    let mut bits = u128::from(dst) << 8;
    let mode = match (n, add) {
        (3, false) => 3, // read r2, write FMA via r3
        (3, true) => return Err(Error::InvalidRegister),
        (_, true) => 13, // write ADD via r3
        (_, false) => 9, // write FMA via r3
    };
    bits |= u128::from(if n == 3 { read[2] } else { dst }) << 14;
    if n < 2 {
        bits |= u128::from(read[0] & 31) << 20;
        bits |= (mode << 2 | if n == 0 { 2 } else { u128::from(read[0] >> 5) }) << 25;
    } else {
        if read[0] > 31 {
            read[0] = 63 - read[0];
            read[1] = 63 - read[1];
        }
        bits |= u128::from(read[0]) << 20;
        bits |= u128::from(read[1]) << 25 | mode << 31;
    }
    Ok((bits, selectors))
}

// Replace every use of one rematerialized register by a single FAU
// selector. Allocate ports for the remaining sources in original order.
// Mesa ISA.xml FMA.f32 and FADD.f32 allow selectors 4 and 5 in all
// source positions. FMUL keeps its implicit selector 3 (negative zero).
fn arithmetic_push(dst: u8, op: Alu, src: u8, word: u8) -> Result<[u8; 16], Error> {
    if word >= 64
        || !matches!(
            op,
            Alu::FAdd(..) | Alu::FSub(..) | Alu::FMul(..) | Alu::Fma(..)
        )
    {
        return Err(Error::InvalidUniform);
    }
    encode_alu(dst, op, false, |dst, sources, add| {
        if src >= 16 || !sources.contains(&src) {
            return Err(Error::InvalidRegister);
        }
        let mut physical = [0; 3];
        let mut n = 0;
        for &r in sources {
            if r != src {
                physical[n] = r;
                n += 1;
            }
        }
        let (registers, mut available) = ports(dst, &physical[..n], add)?;
        let mut selectors = 0;
        for (i, &r) in sources.iter().enumerate() {
            let select = if r == src {
                4 + u32::from(word & 1)
            } else {
                let port = available & 7;
                available >>= 3;
                port
            };
            selectors |= select << (i * 3);
        }
        Ok((registers | u128::from(0x80 + word / 2), selectors))
    })
}

/// Emit one arithmetic clause. Set before_store for the last computation,
/// which announces a STORE in the successor and waits on memory slot zero.
pub fn alu(dst: u8, op: Alu, before_store: bool) -> Result<[u8; 16], Error> {
    encode_alu(dst, op, before_store, ports)
}

pub(crate) fn full_alu(dst: u8, op: Alu) -> Result<[u8; 16], Error> {
    encode_alu(dst, op, false, full_ports)
}

fn encode_alu(
    dst: u8,
    op: Alu,
    before_store: bool,
    ports: impl Fn(u8, &[u8], bool) -> Result<(u128, u32), Error>,
) -> Result<[u8; 16], Error> {
    use Alu::*;
    let (regs, fma, add) = match op {
        GlobalInvocationX => {
            if dst >= 16 {
                return Err(Error::InvalidRegister);
            }
            (global_x_ports(dst), 0x701968, ADD_NOP)
        }
        Bitwise { left, right, op } => {
            use crate::isa::Bitwise::{AShr, And, Or, Shl, Shr, Xor};
            let (regs, s) = ports(dst, &[left, right], false)?;
            // Mesa v7 ISA.xml: (src0 << or >> src2.b0) OP src1.
            // Use FMA selector 3 (zero) for the unused operand. OR
            // encodes a non-inverted src1 at bit 14, AND encodes
            // a non-inverted result at bit 15.
            let fma = match op {
                // Bifrost v7 has a dedicated ARSHIFT.i32. The middle
                // source is fixed to selector 3 and src2 selects byte 0.
                AShr => 0x335018 | (s & 7) | ((s >> 3) << 6),
                Shl | Shr => {
                    let base = if op == Shl { 0x317000 } else { 0x307000 };
                    base | (s & 7) | (3 << 3) | (s >> 3) << 6
                }
                And => 0x319000 | s | (3 << 6),
                Or => 0x317000 | s | (3 << 6),
                Xor => 0x325000 | s | (3 << 6),
            };
            (regs, fma, ADD_NOP)
        }
        IntegerToFloat { src, signed } => {
            let (regs, port) = ports(dst, &[src], true)?;
            // v7 ADD.S32_TO_F32 and ADD.U32_TO_F32 read a register.
            let op = if signed { 0x3cbc0 } else { 0x3cbc8 };
            (regs, FMA_NOP, op | port)
        }
        Reciprocal(x) | ReciprocalSqrt(x) | Floor(x) | RoundEven(x) | SinTable(x) | CosTable(x) => {
            let (regs, src) = ports(dst, &[x], true)?;
            // V7 supports the FP32 forms directly. FROUND.rtn keeps
            // the original width and rounds toward negative infinity.
            let base = match op {
                Reciprocal(_) => 0x66000,
                ReciprocalSqrt(_) => 0x66100,
                Floor(_) => 0x3ec28,
                RoundEven(_) => 0x3e828,
                SinTable(_) => 0x67a80,
                CosTable(_) => 0x67a88,
                _ => unreachable!(),
            };
            (regs, FMA_NOP, base | src)
        }
        FMin(x, y) | FMax(x, y) => {
            let (regs, src) = ports(dst, &[x, y], true)?;
            (
                regs,
                FMA_NOP,
                src | if matches!(op, FMin(..)) { 0x10000 } else { 0 },
            )
        }
        Uniform(word) => {
            if word >= MAX_INPUT_WORDS {
                return Err(Error::InvalidUniform);
            }
            let (regs, _) = ports(dst, &[], false)?;
            let fau = 0x81 + (word >> 1);
            (
                regs | u128::from(fau),
                0x701968 | 4 | u32::from(word & 1),
                ADD_NOP,
            )
        }
        Add(x, y) | Sub(x, y) => {
            let (regs, src) = ports(dst, &[x, y], true)?;
            (
                regs,
                FMA_NOP,
                src | if matches!(op, Add(..)) {
                    0xbc600
                } else {
                    0xbd600
                },
            )
        }
        Mul(x, y) | FAdd(x, y) | FSub(x, y) | FMul(x, y) => {
            let (regs, src) = ports(dst, &[x, y], false)?;
            let base = match op {
                Mul(..) => 0x73c0c0,
                FAdd(..) => 0x2c0000,
                FSub(..) => 0x2c0100,
                // FMA(x, y, -0.0). FMA selector 3 supplies zero, bit 18
                // negates it, preserving the sign of zero products.
                FMul(..) => 0x040000 | (3 << 6),
                _ => unreachable!(),
            };
            (regs, base | src, ADD_NOP)
        }
        Fma(x, y, z) => {
            let (regs, src) = ports(dst, &[x, y, z], false)?;
            (regs, src, ADD_NOP)
        }
        FloatToInt { .. }
        | FloatToIntNearest(_)
        | FExp { .. }
        | FrexpeLog(_)
        | FAddLScale(..)
        | FLogD(_)
        | FAbs(_)
        | Bits(..)
        | Scale { .. }
        | FCompare(..)
        | FSelect { .. }
        | Pick { .. }
        | ClampIndex { .. }
        | LaneId
        | ClperOld { .. }
        | AtomicResult(..) => {
            return Err(Error::InvalidJob);
        }
    };
    // NBTB with no reconvergence and prefetch of the linear successor.
    let mut header = 3 << 11 | 1 << 16;
    if before_store {
        header |= 1 << 24 | STORE << 40;
    }
    Ok(clause(regs, fma, add, header))
}

/// Last clause of a one-invocation kernel. The value is the staging
/// register; STORE.i32 uses FAU low/high at u0 as a 64-bit global address.
pub fn store_and_end(value: u8) -> Result<[u8; 16], Error> {
    if value >= 16 {
        return Err(Error::InvalidRegister);
    }
    let ports = 0x80 | ((8 << 2 | 2) << 25); // IDLE first tuple, both reads disabled
    let store = 0x62c00 | (1 << 6) | 4 | (5 << 3);
    let header = u128::from(value) << 18 | STORE << 35;
    Ok(clause(ports, FMA_NOP, store, header))
}

// Single read port r60, high bit in the disabled second read port.
fn global_x_ports(dst: u8) -> u128 {
    let d = u128::from(dst);
    (d << 8) | (d << 14) | (28 << 20) | (37 << 25)
}

/// Finish a per-invocation expression by writing its low 32 bits at
/// u0 + 4 * global_x. The descriptor validates the full write span below
/// 2^32, so the low address addition cannot carry. No extra uniforms.
pub fn indexed_store_and_end(value: u8) -> Result<[[u8; 16]; 5], Error> {
    if value >= 16 {
        return Err(Error::InvalidRegister);
    }
    // Every temporary except the result is dead. Reuse one low register.
    let address = u8::from(value == 0);
    let twice = alu(address, Alu::Add(address, address), false)?;
    let (regs, _) = ports(address, &[address], true)?;
    let add_base = clause(
        regs | 0x80,
        FMA_NOP,
        0xbc620,
        (3 << 11) | (1 << 16) | (1 << 24) | (STORE << 40),
    );
    let store = clause(
        0x80 | (u128::from(address) << 20) | (32 << 25),
        FMA_NOP,
        0x62c68,
        (u128::from(value) << 18) | STORE << 35,
    );
    Ok([
        alu(address, Alu::GlobalInvocationX, false)?,
        twice,
        twice,
        add_base,
        store,
    ])
}

/// Two executable entry points for a flat, opaque, single-triangle draw.
/// Each starts on a 256-byte boundary and has its own zero prefetch tail.
pub const GRAPHICS_CODE_BYTES: usize = 512;
pub const FRAGMENT_ENTRY: usize = 256;

/// One F32 attribute in slot zero contains (NDC x, NDC y, z, 1).
/// u0 and u1 are (scale,bias) for the viewport X and Y components.
/// The FS uses two independent uniform pairs containing linear RGBA.
pub fn flat_shaders() -> [u8; GRAPHICS_CODE_BYTES] {
    const NBTB: u128 = (3 << 11) | (1 << 16);
    const ATTR: u128 = 2;
    const ATEST: u128 = 13;
    const BLEND: u128 = 9;
    let mut b = [0; GRAPHICS_CODE_BYTES];
    let mut at = 0;
    let mut emit = |ports, fma, add, header| {
        b[at..at + 16].copy_from_slice(&clause(ports, fma, add, header));
        at += 16;
    };
    // VS: preload r61 and r62 (vertex and instance). High-register reads
    // encode 63-r with the ordering reversed, here 2 and 1 respectively.
    let ids = (2 << 20) | (1 << 25) | (8 << 31);
    // LD_ATTR_IMM.v4.f32 r0..3, r61, r62, #0; wait slot 0 before use.
    emit(ids, FMA_NOP, 0x43808, NBTB | (1 << 24) | (ATTR << 35));
    for lane in 0u128..2 {
        let ports = (0x80 + lane) | (lane << 8) | (lane << 14) | (lane << 20) | (36 << 25);
        // FMA rN, rN, uN.lo, uN.hi. The position output uses pre-divided
        // NDC and W=1, so no implicit perspective or depth conversion.
        let header = NBTB | if lane == 1 { ATTR << 40 } else { 0 };
        emit(ports, 4 << 3 | 5 << 6, ADD_NOP, header);
    }
    // LEA_ATTR_IMM.f32 r4..6, r61, r62, #0, using the varying table.
    // Wait before consuming address and conversion in ST_CVT.
    emit(
        ids,
        FMA_NOP,
        0xc0808,
        NBTB | (4 << 18) | (1 << 24) | (ATTR << 35) | (STORE << 40),
    );
    // ST_CVT.v4 r0..3, r4, r5, r6. Port 2 is a third read.
    let cvt = (6 << 8) | (6 << 14) | (4 << 20) | (5 << 25) | (12 << 31);
    emit(cvt, FMA_NOP, 0xc9e88, STORE << 35);

    let mut at = FRAGMENT_ENTRY;
    let mut emit = |ports, fma, add, header| {
        b[at..at + 16].copy_from_slice(&clause(ports, fma, add, header));
        at += 16;
    };
    // FS: BLEND consumes the first four registers. Last move waits on
    // the oldest outstanding depth operation before issuing ATEST.
    for channel in 0u128..4 {
        let ports = (0x80 + channel / 2) | (channel << 8) | (channel << 14) | (38 << 25);
        let header = NBTB
            | if channel == 3 {
                (1 << 30) | (ATEST << 40)
            } else {
                0
            };
        emit(ports, 0x70196c | (channel as u32 & 1), ADD_NOP, header);
    }
    // ATEST r60, r60, r3. The alpha-test parameter is FAU 5. Both
    // staging and register write ports target cumulative coverage.
    let atest = 5 | (60 << 8) | (60 << 14) | (3 << 20) | (60 << 25) | (13 << 31);
    emit(
        atest,
        FMA_NOP,
        0xc8f41,
        NBTB | (60 << 18) | (0xc1 << 24) | (ATEST << 35) | (BLEND << 40),
    );
    // BLEND r48, coverage=r60, descriptor=FAU 8. Slot 7 and slot 6 have
    // both been waited upon, and slot 0 contains the ATEST completion.
    let blend = 8 | (48 << 8) | (48 << 14) | (28 << 20) | (53 << 25);
    emit(blend, FMA_NOP, 0xca960, BLEND << 35);
    b
}

/// Native FP32 comparisons supported by the v7 DISCARD instruction.
/// Reverse greater-than and greater-or-equal operands in the frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscardComparison {
    Equal,
    NotEqual,
    Less,
    LessEqual,
}

/// Scalar graphics clauses. r8..11 hold the attribute or interpolated
/// varying. r0..3 are the staging vector for both ST_CVT and BLEND.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsOp {
    Attribute,
    /// Fetch four f32 lanes from a vertex attribute into r8..11.
    AttributeAt(u8),
    /// Fetch four f32 lanes from a vertex attribute into `r{dst_base}..r{dst_base+3}`
    /// (`dst_base <= 12` or `48..=56`, staying inside Bifrost 32-per-thread banks).
    AttributeInto {
        index: u8,
        dst_base: u8,
    },
    /// Fetch four integer lanes (`s32` when `signed`, `u32` otherwise) from a
    /// vertex attribute into `r{dst_base}..r{dst_base+3}` via `LD_ATTR_IMM.v4.{s32,u32}`.
    AttributeIntoTyped {
        index: u8,
        dst_base: u8,
        signed: bool,
    },
    /// Fetch four lanes of the attribute whose number is in a register, for those from 16
    /// on. They are integers if `signed` says which. Only encoded by `general::encode`.
    AttributeOf {
        reg: u8,
        dst_base: u8,
        signed: Option<bool>,
    },
    Interpolate,
    /// LD_VAR_SPECIAL.point produces the two point coordinates in r8..9.
    PointCoord,
    /// LD_VAR_SPECIAL.frag_z or .frag_w: depth or 1/w of the pixel center.
    /// Only encoded by `general::encode`.
    FragCoordInto {
        dst: u8,
        w: bool,
    },
    /// An indexed smooth vec4, including color or user clip distances.
    InterpolateClip(u8),
    /// Load a four-lane f32 varying from the primitive's provoking vertex.
    InterpolateFlat(u8),
    /// Load the first `lanes` of a smooth varying `slot` into the registers from
    /// `dst_base` on, or of a flat one as its descriptor says, which has words or
    /// floats. The registers up to `dst_base + 3` belong to it in any case. Only
    /// encoded by `general::encode`.
    InterpolateInto {
        slot: u8,
        dst_base: u8,
        lanes: u8,
        flat: bool,
    },
    DiscardNegative(u8),
    /// Remove coverage without writing either source.
    Discard(DiscardComparison, u8, u8),
    /// Sample unit zero using normalized coordinates r8,r9. Write r0..r3.
    Sample2D,
    /// A linked ordinary sampler slot (0..4), independent of the API
    /// unit number. Consume normalized r8,r9 and stage RGBA in r0..3.
    Sample2DAt(u8),
    /// Sample unit `0..8` into `r[dst_base..dst_base+4]` using normalized FP32
    /// coordinates from `uv`. Only encoded by `general::encode`.
    Sample2DInto {
        unit: u8,
        dst_base: u8,
        uv: [u8; 2],
        skip: bool,
    },
    /// General `TEXC` message (`0xd7000 | s0 | s1<<3 | s2<<6`): reads `(uv[0], uv[1], desc_reg)`
    /// plus `sr_count` (`0..=4`) staging regs at `dst_base..dst_base+sr_count` and writes 4 regs
    /// at `dst_base..dst_base+4`. Only encoded by `general::encode`.
    Texc {
        dst_base: u8,
        uv: [u8; 2],
        desc_reg: u8,
        sr_count: u8,
        implicit_lod: bool,
    },
    /// Global uniform buffer load (`LOAD.i32` or `LOAD.i128`) from `(r[addr_lo], FAU[hi_word])`
    /// into `r[dst_base]` (or `r[dst_base..dst_base+4]` when `quad`). Only encoded by `general::encode`.
    LoadUniform {
        quad: bool,
        dst_base: u8,
        addr_lo: u8,
        hi_word: u8,
    },
    /// Load or store one to four words, in the registers from `reg` on. The
    /// address is in a register. Only encoded by `general::encode`.
    Memory {
        store: bool,
        words: u8,
        reg: u8,
        address: u8,
        place: Place,
    },
    /// `SEG_ADD.wls`: the lower half of the global address that belongs to the
    /// offset `src` in the memory of the workgroup. Only encoded by
    /// `general::encode`.
    WorkgroupAddress {
        dst: u8,
        src: u8,
    },
    /// `ATOM_C.i32`: change a word in memory by the one in `reg`. That register
    /// and the next one get what `Alu::AtomicResult` needs. The address is a
    /// global one also in the memory of a workgroup. Only encoded by
    /// `general::encode`.
    Atomic {
        op: Operation,
        reg: u8,
        address: u8,
        place: Place,
    },
    /// `AXCHG.i32`: exchange a word in memory with the one in `reg`. With
    /// `compare` it is `ACMPXCHG.i32`: do so only if memory has the word that
    /// the next register has. The old word comes back in `reg`. Only encoded by
    /// `general::encode`.
    Exchange {
        compare: bool,
        reg: u8,
        address: u8,
        place: Place,
    },
    /// What accesses memory after this waits for all that did so before. Only
    /// encoded by `general::encode`.
    Fence,
    /// All threads of a workgroup have to get here before one goes on. Only
    /// encoded by `general::encode`.
    Barrier,
    /// Nothing but the end of a shader whose last instruction may be skipped.
    /// Only encoded by `general::encode`.
    End,
    /// The shader has so many bytes of private memory, from the offset zero on,
    /// for accesses with computed addresses. Only encoded by `general::encode`.
    PrivateMemory {
        bytes: u32,
    },
    /// A scalar spill or fill at an aligned byte offset in the current
    /// invocation's TL segment. Only encoded by `schedule::general`.
    ThreadLocal {
        reg: u8,
        offset: u16,
        store: bool,
    },
    /// Load RGBA8 tilebuffer color (`LD_TILE.v4.f32`) for the current pixel into
    /// `r[dst_base..dst_base+4]` using packed pixel word `pixel` and coverage `cov`.
    /// Waits on slot 7 (`BIFROST_SLOT_ELDEST_COLOUR`). Only encoded by `general::encode`.
    LoadTile {
        dst_base: u8,
        pixel: u8,
        cov: u8,
    },
    /// Multiply a sampled component in r0..3 by one FP32 push word.
    Tint {
        lane: u8,
        word: u8,
    },
    /// r8 is the original signed index. Use an unsigned comparison to
    /// redirect negative and oversized coordinates to texel zero in r9.
    TexelIndex(u8),
    /// FS attribute zero, instance zero. The conversion descriptor and
    /// address in r4..6 feed the next LD_CVT directly.
    TexelAddress,
    TexelLoad,
    /// Mask out a texel redirected by TexelIndex. Preserve in-range bits.
    TexelMask {
        lane: u8,
        limit: u8,
    },
    /// Read the second view of the same D24S8 surface into r4..7.
    SampleDepth,
    /// Round the rescaled 8-bit stencil value in r6 into r5.
    StencilInteger,
    /// Export depth r4 and stencil r5 using r60 coverage.
    EmitDepthStencil,
    EmitDepthOnly,
    EmitDepth(u8),
    Move {
        dst: u8,
        src: u8,
    },
    Push {
        dst: u8,
        word: u8,
    },
    /// One OpConvertSToF from a 32-bit signed draw system value.
    SignedPush {
        dst: u8,
        word: u8,
    },
    /// CSEL.i32.eq comparing the residual index with zero. Select an
    /// unmodified FAU word or preserve the accumulated result.
    SelectWord {
        dst: u8,
        index: u8,
        word: u8,
        first: bool,
    },
    Arithmetic {
        dst: u8,
        op: Alu,
    },
    /// Same operation with every read of src supplied by one push word.
    ArithmeticPush {
        dst: u8,
        op: Alu,
        src: u8,
        word: u8,
    },
    /// MOV.i32 of EC0.lo. The payload is a raw, unmodified FP32 word.
    Literal {
        dst: u8,
        bits: u32,
    },
    /// Same source substitution as ArithmeticPush, using EC0.lo.
    ArithmeticLiteral {
        dst: u8,
        op: Alu,
        src: u8,
        bits: u32,
    },
    /// FMA.f32(src, EC0.lo, EC0.hi), with no uniform slot.
    FmaLiterals {
        dst: u8,
        src: u8,
        mul: u32,
        add: u32,
    },
    /// FP32 FMA-to-ADD passthrough with one ADD write.
    Forward(Forward),
    /// FMA.f32 with the product sign flipped before the fused addition.
    NegativeProduct {
        dst: u8,
        inputs: [u8; 3],
    },
    /// One rounded register × EC0.lo product, forwarded to a register ADD.
    ForwardLiteral {
        pair: Forward,
        bits: u32,
    },
    Viewport(u8),
    /// FMA.f32(src, FAU[pair].lo, FAU[pair].hi).
    FmaPair {
        dst: u8,
        src: u8,
        pair: u8,
    },
    VaryingAddress(u8),
    /// The same for the output whose number is in a register, for those from
    /// 16 on. Only encoded by `general::encode`.
    VaryingAddressOf(u8),
    /// The address of an output with words of 32 bits, which its descriptor
    /// says. `VaryingAddress` is for floats, and storing them would change
    /// integers that look like a number that is none. Only encoded by
    /// `general::encode`.
    WordsAddress(u8),
    /// The same for the output whose number is in a register.
    WordsAddressOf(u8),
    StoreVarying,
    /// ST_CVT of one to four f32 components from r0 onwards. The
    /// paired LEA_ATTR_IMM returns its address and conversion in r4..6.
    StoreVaryingN(u8),
    /// IDVS Position VS store: ST_CVT.v4 r0..3 to preloaded position address
    /// (r58, r59) with SNAP4 conversion descriptor in r4 (`0x0105_e000`).
    /// Only encoded by `general::encode`.
    StoreIdvsPosition,
    AlphaTest,
    /// Stage RGBA in r0..3 for attachment 0..7. Preserve coverage in
    /// r60, but assume r0..15 and the blend link register r48 are dead
    /// after the message. Rebuild each subsequent output independently.
    BlendTarget(u8),
    /// Dual-source `BLEND` staging primary color in `r0..3` and secondary color in `r4..7`.
    /// Only encoded by `general::encode`.
    BlendTargetDual(u8),
    /// Sample unit 0 or 1 into a 2-register FP16 pair `r[dst_pair..dst_pair+2]`
    /// using normalized FP32 coordinates from `uv`. Only encoded by `general::encode`.
    Sample2DF16 {
        unit: u8,
        dst_pair: u8,
        uv: [u8; 2],
        skip: bool,
    },
    /// Packed `FMA.v2f16(src, FAU[word], -0.0)`.
    FMulV2F16Push {
        dst: u8,
        src: u8,
        word: u8,
    },
    /// Packed `FMA.v2f16(src.<swz0>, FAU[word].h01, -0.0)` where `swz0` in `0..=3`
    /// selects `(h00, h10, h01, h11)`.
    FMulV2F16PushSwz {
        dst: u8,
        src: u8,
        swz0: u8,
        word: u8,
    },
    /// Packed `FMA.v2f16(src0.h01, FAU[word].h01, src2.<swz2>)` where `swz2` in `0..=3`
    /// selects `(h00, h10, h01, h11)`.
    FmaV2F16Push {
        dst: u8,
        src0: u8,
        word: u8,
        src2: u8,
        swz2: u8,
    },
    /// Packed `FMA.v2f16(a, b, -0.0)` register multiply.
    FMulV2F16 {
        dst: u8,
        a: u8,
        b: u8,
    },
    /// Packed `FADD.v2f16(a, b)`.
    FAddV2F16 {
        dst: u8,
        a: u8,
        b: u8,
    },
    /// Packed `FMA.v2f16(src, mul_v2f16, add_v2f16)`. If `add == 0x8000_8000`, uses `#0.neg`.
    FmaV2F16Literals {
        dst: u8,
        src: u8,
        mul: u32,
        add: u32,
    },
    /// `ATEST` reading an FP16 alpha lane (`h0` or `h1`) from `src`.
    AlphaTestF16 {
        src: u8,
        hi: bool,
    },
    /// `BLEND` reading packed FP16 RGBA from `r0:r1` for attachment 0..7.
    BlendTargetF16(u8),
    /// Branch target label for `general::encode`.
    Label(u16),
    /// Conditional branch (`+BRANCHZ.i32.eq` when `!invert`, `+BRANCHZ.i32.ne` when `invert`).
    /// Only encoded by `general::encode`.
    BranchIfZero {
        cond: u8,
        invert: bool,
        target: u16,
    },
    /// Branch if `cond` is not zero in any of the four lanes that run together
    /// (`+BRANCHC.i32.all`). Only encoded by `general::encode`.
    BranchIfAll {
        cond: u8,
        target: u16,
    },
    /// Unconditional branch (`+JUMP`) to `Label(target)`. Only encoded by `general::encode`.
    Jump {
        target: u16,
    },
    Blend,
}

/// Vectors that a fragment shader can name in its instructions.
pub const MAX_VARYINGS: u8 = 32;

/// Where an address leads to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Place {
    /// It is the lower half of an address of the GPU. The upper one is zero.
    Global,
    /// It is an offset in the memory that the threads of a workgroup share.
    Workgroup,
    /// It is an offset in the memory that a thread has for itself.
    Private,
}

impl GraphicsOp {
    fn message(self) -> u128 {
        match self {
            Self::Attribute
            | Self::AttributeAt(_)
            | Self::AttributeInto { .. }
            | Self::AttributeIntoTyped { .. }
            | Self::AttributeOf { .. }
            | Self::VaryingAddress(_)
            | Self::VaryingAddressOf(_)
            | Self::WordsAddress(_)
            | Self::WordsAddressOf(_) => 2,
            Self::TexelAddress => 2,
            Self::TexelLoad | Self::LoadUniform { .. } | Self::Memory { store: false, .. } => 5,
            Self::LoadTile { .. } => 10,
            Self::Interpolate
            | Self::InterpolateClip(_)
            | Self::InterpolateFlat(_)
            | Self::InterpolateInto { .. }
            | Self::FragCoordInto { .. }
            | Self::PointCoord => 1,
            Self::Sample2D
            | Self::Sample2DAt(_)
            | Self::Sample2DInto { .. }
            | Self::Texc { .. }
            | Self::SampleDepth => 3,
            Self::EmitDepthStencil | Self::EmitDepthOnly | Self::EmitDepth(_) => 12,
            Self::StoreVarying
            | Self::StoreVaryingN(_)
            | Self::StoreIdvsPosition
            | Self::Memory { store: true, .. } => 6,
            Self::Atomic { .. } | Self::Exchange { .. } => 7,
            Self::Barrier => 8,
            Self::AlphaTest => 13,
            Self::Blend | Self::BlendTarget(_) | Self::BlendTargetDual(_) => 9,
            _ => 0,
        }
    }

    /// A linear one-tuple clause. Every message executes on scoreboard
    /// slot 0. Conservatively serialize all messages and include the
    /// dedicated depth and color waits before coverage and output.
    pub fn encode(self, next: Option<Self>) -> Result<[u8; 16], Error> {
        use GraphicsOp::*;
        if matches!(self, Sample2DAt(2..)) || matches!(next, Some(Sample2DAt(2..))) {
            return Err(Error::InvalidSampler);
        }
        if matches!(self, BlendTarget(8..)) || matches!(next, Some(BlendTarget(8..))) {
            return Err(Error::InvalidTarget);
        }
        if matches!(self, StoreVaryingN(0 | 5..)) || matches!(next, Some(StoreVaryingN(0 | 5..))) {
            return Err(Error::InvalidTarget);
        }
        // Between independent outputs only value-producing fragment
        // operations are legal. Coverage and clip tests run once.
        let restart = matches!(
            next,
            Some(
                Push { .. }
                    | SignedPush { .. }
                    | SelectWord { .. }
                    | Move { .. }
                    | Arithmetic { .. }
                    | Forward(_)
                    | NegativeProduct { .. }
                    | ForwardLiteral { .. }
                    | ArithmeticPush { .. }
                    | FmaPair { .. }
                    | Literal { .. }
                    | ArithmeticLiteral { .. }
                    | FmaLiterals { .. }
                    | Interpolate
                    | PointCoord
                    | InterpolateClip(_)
                    | InterpolateFlat(_)
                    | Sample2D
                    | Sample2DAt(_)
            )
        );
        let mut header = self.message() << 35;
        if let Some(n) = next {
            header |= (3 << 11) | (1 << 16) | (n.message() << 40);
            if self.message() != 0 {
                header |= 1 << 24;
            }
            if matches!(
                self,
                StoreVarying | StoreVaryingN(_) | StoreIdvsPosition | BlendTarget(_)
            ) {
                header |= 1 << 17;
            }
            match n {
                AlphaTest => header |= 1 << 30,
                Blend | BlendTarget(_) => header |= 3 << 30,
                _ => {}
            }
        } else if !matches!(
            self,
            StoreVarying
                | StoreVaryingN(_)
                | StoreIdvsPosition
                | Blend
                | BlendTarget(_)
                | AlphaTest
                | EmitDepthStencil
                | EmitDepthOnly
                | EmitDepth(_)
        ) {
            return Err(Error::InvalidJob);
        }
        let ids = (2 << 20) | (1 << 25) | (8 << 31);
        Ok(match self {
            Literal { .. }
            | ArithmeticLiteral { .. }
            | FmaLiterals { .. }
            | ForwardLiteral { .. }
            | AttributeInto { .. }
            | AttributeIntoTyped { .. }
            | AttributeOf { .. }
            | InterpolateInto { .. }
            | FragCoordInto { .. }
            | Sample2DInto { .. }
            | Texc { .. }
            | LoadUniform { .. }
            | Memory { .. }
            | WorkgroupAddress { .. }
            | Atomic { .. }
            | Exchange { .. }
            | Fence
            | Barrier
            | End
            | ThreadLocal { .. }
            | PrivateMemory { .. }
            | LoadTile { .. }
            | Sample2DF16 { .. }
            | FMulV2F16Push { .. }
            | FMulV2F16 { .. }
            | FAddV2F16 { .. }
            | FmaV2F16Literals { .. }
            | AlphaTestF16 { .. }
            | BlendTargetF16(_)
            | BlendTargetDual(_)
            | Label(_)
            | BranchIfZero { .. }
            | BranchIfAll { .. }
            | VaryingAddressOf(_)
            | WordsAddress(_)
            | WordsAddressOf(_)
            | Jump { .. } => {
                return Err(Error::InvalidJob);
            }
            Attribute => clause(ids, FMA_NOP, 0x43808, header | (8 << 18)),
            AttributeAt(index) => {
                if index >= 16 {
                    return Err(Error::InvalidTarget);
                }
                // LD_ATTR_IMM.v4.f32: vertex and instance IDs on ports
                // 0 and 1, four-bit attribute index at ADD bits 6..9.
                clause(
                    ids,
                    FMA_NOP,
                    0x43808 | u32::from(index) << 6,
                    header | (8 << 18),
                )
            }
            // Center-sampled, vec4 f32, LD_VAR_IMM index 0. The offset
            // operand is unused for center mode. Supply FAU zero.
            Interpolate => clause(34 << 25, FMA_NOP, 0x50304, header | (8 << 18)),
            // Special varying zero, f32 vec2, center with clobber update.
            PointCoord => clause(34 << 25, FMA_NOP, 0x528a4, header | (8 << 18)),
            InterpolateFlat(slot) => {
                if slot >= MAX_VARYINGS {
                    return Err(Error::InvalidTarget);
                }
                // LD_VAR_FLAT_IMM has no offset operand. Function NONE
                // is encoded as three in the low bits of the opcode.
                clause(
                    34 << 25,
                    FMA_NOP,
                    0x53b03 | u32::from(slot) << 3,
                    header | (8 << 18),
                )
            }
            InterpolateClip(slot) => {
                if slot >= MAX_VARYINGS {
                    return Err(Error::InvalidTarget);
                }
                clause(
                    34 << 25,
                    FMA_NOP,
                    0x50304 | u32::from(slot) << 3,
                    header | (8 << 18),
                )
            }
            DiscardNegative(lane) => {
                if lane >= 4 {
                    return Err(Error::InvalidRegister);
                }
                // DISCARD.f32 LT, no widening, src0 = r8+lane, src1 = FAU zero.
                // This tuple has no logical message but must be isolated.
                clause(
                    (32 << 25) | (u128::from(8 + lane) << 20),
                    FMA_NOP,
                    0xc8ca0,
                    header,
                )
            }
            Discard(cmp, left, right) => {
                if left >= 16 || right >= 16 {
                    return Err(Error::InvalidRegister);
                }
                // The DISCARD tuple has no register write and no logical
                // message. Port 0 is the lower register, even for GT.
                let low = left.min(right);
                let high = left.max(right);
                let (mode, selectors) = if low == high {
                    (32 << 25, 0)
                } else {
                    let mode = (8 << 31) | (u128::from(high) << 25);
                    (mode, if low == left { 1 << 3 } else { 1 })
                };
                let compare = match cmp {
                    DiscardComparison::Equal => 0,
                    DiscardComparison::NotEqual => 1,
                    DiscardComparison::Less => 2,
                    DiscardComparison::LessEqual => 3,
                };
                clause(
                    mode | (u128::from(low) << 20),
                    FMA_NOP,
                    0xc8c00 | compare << 6 | selectors,
                    header,
                )
            }
            Tint { lane, word } => {
                if lane >= 4 {
                    return Err(Error::InvalidRegister);
                }
                if word >= 64 {
                    return Err(Error::InvalidUniform);
                }
                // Use the same FMA(x, y, -0.0) as Alu::FMul, reading y
                // directly from the selected low/high half of the FAU pair.
                let (regs, s) = ports(lane, &[lane], false)?;
                let y = 4 + u32::from(word & 1);
                clause(
                    regs | u128::from(0x80 + word / 2),
                    0x040000 | (3 << 6) | (y << 3) | s,
                    ADD_NOP,
                    header,
                )
            }
            TexelIndex(limit) | TexelMask { limit, .. } => {
                if limit >= 64 {
                    return Err(Error::InvalidUniform);
                }
                let dst = match self {
                    TexelMask { lane, .. } if lane < 4 => lane,
                    TexelIndex(_) => 9,
                    _ => return Err(Error::InvalidRegister),
                };
                let keep = if dst == 9 { 8 } else { dst };
                let (regs, s) = ports(dst, &[8, keep], false)?;
                let op =
                    0x2e7000 | (s & 7) | (4 + u32::from(limit & 1)) << 3 | 3 << 6 | (s >> 3) << 9;
                clause(regs | u128::from(0x80 + limit / 2), op, ADD_NOP, header)
            }
            TexelAddress => {
                if next != Some(TexelLoad) {
                    return Err(Error::InvalidJob);
                }
                // Fragment buffer textures live in the primary attribute
                // table. DTSEL_IMM.attribute_1 reads the bounded index
                // from r9 and forwards it via T to LEA_ATTR_IMM.auto.
                // Attribute and instance are both zero.
                clause(
                    (9 << 20) | (32 << 25),
                    0x70f3e0,
                    0xc8023,
                    header | (4 << 18),
                )
            }
            TexelLoad => {
                let regs = (6 << 8) | (6 << 14) | (4 << 20) | (5 << 25) | (12 << 31);
                clause(regs, FMA_NOP, 0xc9688, header)
            }
            Sample2D | Sample2DAt(_) => {
                // TEXS_2D.f32 pairs the texture at bits 6..8 with the
                // sampler at bits 10..12. Keep bit 13 clear for implicit LOD.
                let index = match self {
                    Sample2DAt(i) => u32::from(i),
                    _ => 0,
                };
                clause(
                    (8 << 20) | (9 << 25) | (8 << 31),
                    FMA_NOP,
                    0x58008 | (index << 6) | (index << 10),
                    header,
                )
            }
            SampleDepth => clause(
                (8 << 20) | (9 << 25) | (8 << 31),
                FMA_NOP,
                0x5a048,
                header | (4 << 18),
            ),
            StencilInteger => {
                let (regs, src) = ports(5, &[6], true)?;
                clause(regs, FMA_NOP, 0x3c988 | src, header)
            }
            Move { dst, src } => {
                let (regs, sel) = ports(dst, &[src], false)?;
                clause(regs, 0x701968 | sel, ADD_NOP, header)
            }
            SelectWord {
                dst,
                index,
                word,
                first,
            } => {
                if word >= 64 {
                    return Err(Error::InvalidUniform);
                }
                if dst == index {
                    return Err(Error::InvalidRegister);
                }
                let src = [index, dst];
                let (regs, s) = ports(dst, &src[..if first { 1 } else { 2 }], false)?;
                // The integer comparison sources cannot use port 2.
                // Selector 3 is hardwired zero, 4/5 address a FAU pair.
                let fallback = if first { 3 } else { s >> 3 };
                let candidate = 4 + u32::from(word & 1);
                let fma = 0x2e3000 | (s & 7) | 3 << 3 | candidate << 6 | fallback << 9;
                clause(regs | u128::from(0x80 + word / 2), fma, ADD_NOP, header)
            }
            SignedPush { dst, word } => {
                if word >= 64 {
                    return Err(Error::InvalidUniform);
                }
                // v7 ADD.S32_TO_F32 (round=none). FAU selectors 4/5
                // read a low/high word of one u-register pair directly.
                let (regs, _) = ports(dst, &[], true)?;
                clause(
                    regs | u128::from(0x80 + word / 2),
                    FMA_NOP,
                    0x3cbc4 | u32::from(word & 1),
                    header,
                )
            }
            Push { dst, word } => {
                if word >= 64 {
                    return Err(Error::InvalidUniform);
                }
                let (regs, _) = ports(dst, &[], false)?;
                clause(
                    regs | u128::from(0x80 + word / 2),
                    0x70196c | u32::from(word & 1),
                    ADD_NOP,
                    header,
                )
            }
            Arithmetic { dst, op } | ArithmeticPush { dst, op, .. } => {
                if matches!(op, Alu::Uniform(_) | Alu::GlobalInvocationX) {
                    return Err(Error::InvalidUniform);
                }
                let bytes = if let ArithmeticPush { src, word, .. } = self {
                    arithmetic_push(dst, op, src, word)?
                } else {
                    alu(dst, op, false)?
                };
                let bits = u128::from_le_bytes(bytes);
                ((bits & ((1 << 83) - 1)) | (header << 83)).to_le_bytes()
            }
            Forward(pair) => pair.encode(header)?,
            NegativeProduct { dst, inputs } => {
                let (regs, selectors) = ports(dst, &inputs, false)?;
                // v7 FMA.f32 derived neg0 XOR neg1, no widening or clamp.
                clause(regs, selectors | (1 << 17), ADD_NOP, header)
            }
            Viewport(axis) => {
                if axis >= 3 {
                    return Err(Error::InvalidRegister);
                }
                let (regs, _) = ports(axis, &[axis], false)?;
                clause(regs | u128::from(0x80 + axis), 0x160, ADD_NOP, header)
            }
            FmaPair { dst, src, pair } => {
                if pair >= 32 {
                    return Err(Error::InvalidUniform);
                }
                let (regs, _) = ports(dst, &[src], false)?;
                // As for Viewport, select port 0 and both halves of one FAU.
                clause(regs | u128::from(0x80 + pair), 0x160, ADD_NOP, header)
            }
            VaryingAddress(index) => {
                if index >= 16 || !matches!(next, Some(StoreVarying | StoreVaryingN(_))) {
                    return Err(Error::InvalidJob);
                }
                clause(
                    ids,
                    FMA_NOP,
                    0xc0808 | (u32::from(index) << 6),
                    header | (4 << 18),
                )
            }
            StoreVarying | StoreVaryingN(_) => {
                let components = if let StoreVaryingN(n) = self { n } else { 4 };
                clause(
                    (6 << 8) | (6 << 14) | (4 << 20) | (5 << 25) | (12 << 31),
                    FMA_NOP,
                    0xc9888 | (u32::from(components - 1) << 9),
                    header,
                )
            }
            AlphaTest => {
                if !restart
                    && !matches!(
                        next,
                        None | Some(Blend | BlendTarget(_) | EmitDepthStencil | EmitDepthOnly)
                    )
                {
                    return Err(Error::InvalidJob);
                }
                clause(
                    5 | (60 << 8) | (60 << 14) | (3 << 20) | (60 << 25) | (13 << 31),
                    FMA_NOP,
                    0xc8f41,
                    header | (60 << 18),
                )
            }
            Blend | BlendTarget(_) => {
                if next.is_some() && (self == Blend || !restart) {
                    return Err(Error::InvalidJob);
                }
                let target = if let BlendTarget(slot) = self {
                    slot
                } else {
                    0
                };
                // Descriptor pair FAU 8 + target, regular r48 link
                // destination, read port 0 = r60 cumulative coverage.
                clause(
                    u128::from(8 + target) | (48 << 8) | (48 << 14) | (28 << 20) | (53 << 25),
                    FMA_NOP,
                    0xca960,
                    header,
                )
            }
            EmitDepthStencil | EmitDepthOnly => {
                if next.is_some() {
                    return Err(Error::InvalidJob);
                }
                let (r0, r1) = if self == EmitDepthOnly {
                    (0, 1)
                } else {
                    (4, 5)
                };
                // Slot 2 is a third read, the result coverage uses the
                // staging port. Both depth and stencil output bits are set.
                clause(
                    (60 << 8) | (60 << 14) | (r0 << 20) | (r1 << 25) | (12 << 31),
                    FMA_NOP,
                    0xd7e88,
                    header | (60 << 18),
                )
            }
            EmitDepth(_) | StoreIdvsPosition | FMulV2F16PushSwz { .. } | FmaV2F16Push { .. } => {
                return Err(Error::InvalidJob);
            }
        })
    }
}
