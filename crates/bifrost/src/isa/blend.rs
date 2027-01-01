//! V7 blend shader ABI. The tile holds normalized colors or those of a raw
//! target.
//! r0..3 = source, r4..7 = secondary source, r8..11 = previous color.
//! r12..15 are scratch. The outer fragment owns r48 (link), r60 (coverage)
//! and r61 (sample ID). Never write these or consume fragment uniforms.
mod advanced;

use super::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, extended, ports};
use crate::{
    Error, MAX_COLORS,
    blend::{Arithmetic, Channel, Equation, Factor, LogicOp},
    raster::{BlendMode, ColorState, Range, TargetFormat},
};

const NEXT: u128 = (3 << 11) | (1 << 16);
const TILE: u128 = 10;
const BLEND: u128 = 9;
const WAIT: u128 = 1 << 24;
/// Limit a result to numbers from zero to one, or from −1 to 1.
const SAT: u32 = 3 << 15;
const SIGNED: u32 = 2 << 15;
const ONE: u32 = 1.0_f32.to_bits();
const MOV: u32 = 0x701968;
const ADD: u32 = 0x2c0000;
const MUL: u32 = 0x040000 | (3 << 6); // FMA(x, y, -0)
const AND: u32 = 0x319000;
const OR: u32 = 0x317000;
const XOR: u32 = 0x325000;

/// Includes the required zero prefetch tail. The caller can concatenate
/// multiple returned programs directly at 16-byte aligned addresses.
pub const MAX_BYTES: usize = 2048;

/// A single v7 tile message with four f32 lanes.
/// r12/r13 carry the packed pixel and coverage inputs. The surrounding
/// program must have waited for color access and follow with a non-message
/// clause. A regular FS BLEND has already done the color wait on entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOp {
    /// LD_TILE into r8..11.
    Load,
    /// ST_TILE from r0..3 to the explicitly addressed sample.
    Store,
}

impl TileOp {
    pub fn encode(self, format: TargetFormat) -> [u8; 32] {
        let (op, staging) = match self {
            Self::Load => (0xcb000, 8 << 18),
            Self::Store => (0xcb800, 1 << 17), // r0 and a staging barrier
        };
        extended(
            (12 << 20) | (13 << 25) | (8 << 31),
            FMA_NOP,
            op | (3 << 9) | (1 << 3) | (4 << 6),
            NEXT | WAIT | staging | (TILE << 35),
            u64::from(format.tile_conversion()),
        )
    }
}

#[derive(Default)]
struct Shader {
    format: TargetFormat,
    bytes: Vec<u8>,
    previous: Option<usize>,
}

impl Shader {
    // One tuple per clause. Announce each message in its predecessor.
    fn push(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let at = self.bytes.len();
        if at + bytes.len() + PREFETCH_PADDING > MAX_BYTES {
            return Err(Error::InvalidJob);
        }
        if let Some(prev) = self.previous {
            let message = u16::from_le_bytes([bytes[14], bytes[15]]) >> 6;
            self.bytes[prev + 15] |= (message as u8) << 3;
        }
        self.previous = Some(at);
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn emit(
        &mut self,
        regs: u128,
        fma: u32,
        add: u32,
        header: u128,
        ec: Option<u64>,
    ) -> Result<(), Error> {
        if let Some(pair) = ec {
            self.push(&extended(regs, fma, add, header, pair))
        } else {
            self.push(&clause(regs, fma, add, header))
        }
    }

    fn fma(&mut self, dst: u8, src: &[u8], op: u32, literal: Option<u32>) -> Result<(), Error> {
        let (regs, select) = ports(dst, src, false)?;
        self.emit(regs, op | select, ADD_NOP, NEXT, literal.map(u64::from))
    }
    fn add(&mut self, dst: u8, src: &[u8], op: u32) -> Result<(), Error> {
        let (regs, select) = ports(dst, src, true)?;
        self.emit(regs, FMA_NOP, op | select, NEXT, None)
    }
    fn literal(&mut self, dst: u8, bits: u32) -> Result<(), Error> {
        self.fma(dst, &[], MOV | 4, (bits != 0).then_some(bits))
    }
    fn mov(&mut self, dst: u8, src: u8) -> Result<(), Error> {
        self.fma(dst, &[src], MOV, None)
    }
    fn complement(&mut self, dst: u8, src: u8) -> Result<(), Error> {
        // -src + FAU.lo
        self.fma(dst, &[src], ADD | (1 << 7) | (4 << 3), Some(ONE))
    }
    fn limit(&mut self, reg: u8, limits: u32) -> Result<(), Error> {
        self.fma(reg, &[reg], ADD | limits | (3 << 3), None)
    }
    fn normalized(&mut self, reg: u8) -> Result<(), Error> {
        self.limit(reg, SAT)
    }
    /// The limits of the colors in the target. Floats have none. Factors get
    /// none of their own: one minus a color of −1 is two.
    fn limits(&self) -> u32 {
        match self.format.raw() {
            None => SAT,
            Some(raw) => match raw.range {
                Range::All => 0,
                Range::Unsigned => SAT,
                Range::Signed => SIGNED,
            },
        }
    }

    /// RSHIFT_AND from one high preloaded register. Port 1 is disabled and
    /// carries the upper bit of port 0 along with the FMA write control.
    fn field(&mut self, dst: u8, src: u8, shift: u8) -> Result<(), Error> {
        let dst = u128::from(dst);
        let regs = (dst << 8) | (dst << 14) | (u128::from(src & 31) << 20) | (37 << 25);
        self.emit(
            regs,
            0x309000 | (4 << 3) | (5 << 6),
            ADD_NOP,
            NEXT,
            Some((u64::from(shift) << 32) | 31),
        )
    }

    fn load(&mut self, rt: u8, msaa: bool) -> Result<(), Error> {
        // Current pixel sentinel, RT in byte 1, sample ID in byte 0.
        let pixel = 0xff00_0000 | (u32::from(rt) << 8);
        if msaa {
            self.field(12, 61, 16)?;
            self.fma(12, &[12], OR | (4 << 3) | (3 << 6), Some(pixel))?;
        } else {
            self.literal(12, pixel)?;
        }
        self.field(13, 60, 0)?;
        self.push(&TileOp::Load.encode(self.format))
    }

    fn finish(mut self, rt: u8) -> Result<Vec<u8>, Error> {
        // V7 normalized tile stores use an immediate opaque BLEND.
        // Loading the outer FAU descriptor would call this shader again.
        // Its unused link goes to r15, leaving the caller's r48 intact.
        let conversion = u64::from(self.format.tile_conversion());
        let descriptor = conversion << 32 | u64::from(rt) << 16 | 0x19;
        self.emit(
            (15 << 8) | (15 << 14) | (28 << 20) | (53 << 25),
            FMA_NOP,
            0xca960,
            NEXT | WAIT | (1 << 17) | (BLEND << 35),
            Some(descriptor),
        )?;
        // JUMP r48 terminates when the final BLEND supplies a null link.
        self.emit((16 << 20) | (33 << 25), FMA_NOP, 0x6fe34, 0, None)?;
        self.bytes.resize(self.bytes.len() + PREFETCH_PADDING, 0);
        Ok(self.bytes)
    }

    fn quantize(&mut self, dst: u8, src: u8, most: f32) -> Result<(), Error> {
        self.fma(dst, &[src], MUL | (4 << 3), Some(most.to_bits()))?;
        self.add(dst, &[dst], 0x3c988) // F32_TO_U32, nearest even
    }

    fn logic(&mut self, lane: u8, op: LogicOp) -> Result<(), Error> {
        use LogicOp::*;
        // The largest number that the channel can have in the tile.
        let most: u16 = match self.format {
            TargetFormat::Rgb10A2 if lane == 3 => 3,
            TargetFormat::Rgb10A2 => 1023,
            _ => 255,
        };
        self.quantize(12, lane, most.into())?;
        self.quantize(13, 8 + lane, most.into())?;
        // Shift by zero. The hardware inversion flags have different
        // polarities for AND, OR and XOR.
        let (a, b, operation) = match op {
            Clear => (12, 12, XOR),
            And => (12, 13, AND),
            AndReverse => (12, 13, AND ^ (1 << 14)),
            Copy => (12, 12, OR),
            AndInverted => (13, 12, AND ^ (1 << 14)),
            Noop => (13, 13, OR),
            Xor => (12, 13, XOR),
            Or => (12, 13, OR),
            Nor => (12, 13, OR ^ (1 << 15)),
            Equiv => (12, 13, XOR ^ (1 << 13)),
            Invert => (13, 13, OR ^ (1 << 15)),
            OrReverse => (12, 13, OR ^ (1 << 14)),
            CopyInverted => (12, 12, OR ^ (1 << 15)),
            OrInverted => (13, 12, OR ^ (1 << 14)),
            Nand => (12, 13, AND ^ (1 << 15)),
            Set => (12, 12, XOR ^ (1 << 13)),
        };
        self.fma(12, &[a, b], operation | (3 << 6), None)?;
        // Inversions leave ones above the bits of the channel.
        if most == 255 {
            self.add(12, &[12], 0x3cb88)?; // U8_TO_F32
        } else {
            let bits = Some(most.into());
            self.fma(12, &[12], AND | (4 << 3) | (3 << 6), bits)?;
            self.add(12, &[12], 0x3cbc8)?; // U32_TO_F32
        }
        let one = 1. / f32::from(most);
        self.fma(lane, &[12], MUL | (4 << 3), Some(one.to_bits()))
    }

    fn term(
        &mut self,
        lane: u8,
        source: u8,
        dst: u8,
        factor: Factor,
        constant: [u32; 4],
    ) -> Result<u8, Error> {
        use Factor::*;
        // Keep the two products and the final add separately
        // rounded. Inputs remain live until the final write to this lane.
        let reg = match factor {
            Zero => {
                self.literal(dst, 0)?;
                return Ok(dst);
            }
            One => return Ok(source),
            SrcColor => lane,
            DstColor => 8 + lane,
            SrcAlpha => 3,
            DstAlpha => 11,
            Src1Color => 4 + lane,
            Src1Alpha => 7,
            SrcAlphaSaturate if lane == 3 => return Ok(source),
            SrcAlphaSaturate => {
                self.complement(dst, 11)?;
                self.add(dst, &[3, dst], 0x10000)?;
                dst
            }
            ConstantColor | OneMinusConstantColor | ConstantAlpha | OneMinusConstantAlpha => {
                let i = if matches!(factor, ConstantAlpha | OneMinusConstantAlpha) {
                    3
                } else {
                    lane as usize
                };
                // The shader cache key contains the exact f32 constant.
                // Feed it to MUL directly through EC0.lo.
                let mut bits = constant[i];
                if matches!(factor, OneMinusConstantAlpha | OneMinusConstantColor) {
                    bits = (1.0_f32 - f32::from_bits(bits)).to_bits();
                }
                self.fma(dst, &[source], MUL | (4 << 3), Some(bits))?;
                return Ok(dst);
            }
            inverse => {
                let input = match inverse {
                    OneMinusSrcColor => lane,
                    OneMinusDstColor => 8 + lane,
                    OneMinusSrcAlpha => 3,
                    OneMinusDstAlpha => 11,
                    OneMinusSrc1Color => 4 + lane,
                    OneMinusSrc1Alpha => 7,
                    _ => unreachable!(),
                };
                self.complement(dst, input)?;
                dst
            }
        };
        self.fma(dst, &[source, reg], MUL, None)?;
        Ok(dst)
    }

    fn fma_const(&mut self, dst: u8, mul_src: u8, add_src: u8, bits: u32) -> Result<(), Error> {
        let (regs, select) = ports(dst, &[mul_src, add_src], false)?;
        let s0 = select & 7;
        let s2 = (select >> 3) & 7;
        self.emit(
            regs,
            self.limits() | s0 | (4 << 3) | (s2 << 6),
            ADD_NOP,
            NEXT,
            Some(u64::from(bits)),
        )
    }

    fn arithmetic(&mut self, lane: u8, a: Arithmetic) -> Result<(), Error> {
        use Equation::*;
        let Channel { src, dst, equation } = if lane == 3 { a.alpha } else { a.rgb };
        let prev = 8 + lane;
        if matches!(equation, Min | Max) {
            return self.add(
                lane,
                &[lane, prev],
                if equation == Min { 0x10000 } else { 0 },
            );
        }
        // The source and the tile already have the range of the target.
        if equation == Add {
            let const_bits = |f: Factor| -> Option<u32> {
                use Factor::*;
                let i = match f {
                    ConstantAlpha | OneMinusConstantAlpha => 3,
                    ConstantColor | OneMinusConstantColor => lane as usize,
                    _ => return None,
                };
                let mut bits = a.constant[i];
                if matches!(f, OneMinusConstantAlpha | OneMinusConstantColor) {
                    bits = (1.0_f32 - f32::from_bits(bits)).to_bits();
                }
                Some(bits)
            };
            match (src, dst) {
                (Factor::One, Factor::Zero) => return Ok(()),
                (Factor::Zero, Factor::One) => return self.mov(lane, prev),
                (Factor::One, d) if let Some(bits) = const_bits(d) => {
                    return self.fma_const(lane, prev, lane, bits);
                }
                (s, Factor::One) if let Some(bits) = const_bits(s) => {
                    return self.fma_const(lane, lane, prev, bits);
                }
                _ => (),
            }
        }
        let x = self.term(lane, lane, 12, src, a.constant)?;
        let y = self.term(lane, prev, 13, dst, a.constant)?;
        let sign = match equation {
            Add => 0,
            Subtract => 1 << 8,
            ReverseSubtract => 1 << 7,
            _ => unreachable!(),
        };
        self.fma(lane, &[x, y], ADD | self.limits() | sign, None)
    }
}

fn used_source_mask(state: ColorState) -> u8 {
    let BlendMode::Arithmetic(a) = state.blend else {
        return 0xff;
    };
    let mut used = 0u8;
    let mark_factor = |lane: u8, f: Factor, used: &mut u8| {
        use Factor::*;
        match f {
            SrcColor | OneMinusSrcColor => *used |= 1 << lane,
            SrcAlpha | OneMinusSrcAlpha | SrcAlphaSaturate => *used |= 1 << 3,
            Src1Color | OneMinusSrc1Color => *used |= 1 << (4 + lane),
            Src1Alpha | OneMinusSrc1Alpha => *used |= 1 << 7,
            _ => (),
        }
    };
    for lane in 0..4u8 {
        if state.mask & (1 << lane) == 0 {
            continue;
        }
        let ch = if lane == 3 { a.alpha } else { a.rgb };
        if matches!(ch.equation, Equation::Min | Equation::Max) {
            used |= 1 << lane;
            continue;
        }
        if ch.src != Factor::Zero {
            used |= 1 << lane;
        }
        mark_factor(lane, ch.src, &mut used);
        mark_factor(lane, ch.dst, &mut used);
    }
    used
}

/// Emit a complete, position-independent blend shader for one color slot.
/// The fragment shader stages f32 RGBA and has already performed ATEST.
/// For 4x use sample-frequency evaluation and preload the sample ID in r61.
pub fn compile(
    target: u8,
    state: ColorState,
    format: TargetFormat,
    alpha_to_one: bool,
    multisample: bool,
) -> Result<Vec<u8>, Error> {
    if usize::from(target) >= MAX_COLORS || !(1..=15).contains(&state.mask) || !state.needs_shader()
    {
        return Err(Error::InvalidTarget);
    }
    if let BlendMode::Arithmetic(a) = state.blend {
        a.validate(format.raw().is_some())?;
        if a.uses_src1() && target != 0 {
            return Err(Error::InvalidTarget);
        }
    }
    if matches!(state.blend, BlendMode::Advanced(_)) && target != 0 {
        return Err(Error::InvalidTarget);
    }
    let mut shader = Shader {
        // Logic operations work with the bits in the tile.
        format: match (state.blend, format) {
            (BlendMode::Logic(_), TargetFormat::Srgb8Alpha8) => TargetFormat::Rgba8,
            _ => format,
        },
        ..Shader::default()
    };
    shader
        .bytes
        .try_reserve_exact(MAX_BYTES)
        .map_err(|_| Error::InvalidJob)?;
    shader.load(target, multisample)?;
    if format.raw().is_some_and(|raw| raw.channels < 4) && state.blend.reads_dst_alpha() {
        shader.literal(11, ONE)?;
    }
    let inputs = if state.blend.uses_src1() { 8 } else { 4 };
    let used = used_source_mask(state);
    let limits = match state.blend {
        // These equations only have a meaning for colors up to one.
        BlendMode::Advanced(_) => SAT,
        _ => shader.limits(),
    };
    for reg in 0..inputs {
        if used & (1 << reg) == 0 {
            continue;
        }
        if alpha_to_one && multisample && reg % 4 == 3 {
            shader.literal(reg, ONE)?;
        } else if limits != 0 {
            shader.limit(reg, limits)?;
        }
    }
    if let BlendMode::Advanced(equation) = state.blend {
        shader.advanced(equation, state.mask)?;
        return shader.finish(target);
    }
    // Commit channels in order. RGB computations can see both original
    // alpha values until the last channel is processed.
    for lane in 0..4 {
        if state.mask & (1 << lane) == 0 {
            shader.mov(lane, 8 + lane)?;
        } else {
            match state.blend {
                BlendMode::Logic(op) => shader.logic(lane, op)?,
                BlendMode::Arithmetic(a) => shader.arithmetic(lane, a)?,
                _ => return Err(Error::InvalidTarget),
            }
        }
    }
    shader.finish(target)
}
