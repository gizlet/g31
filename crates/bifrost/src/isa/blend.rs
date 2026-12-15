//! V7 blend shader ABI for normalized RGBA8 tilebuffer storage.
//! r0..3 = source, r4..7 = secondary source, r8..11 = previous color.
//! r12..15 are scratch. The outer fragment owns r48 (link), r60 (coverage)
//! and r61 (sample ID). Never write these or consume fragment uniforms.
mod advanced;

use super::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, ports};
use crate::{
    Error, MAX_COLORS,
    blend::{Arithmetic, Channel, Equation, Factor, LogicOp},
    raster::{BlendMode, ColorState},
};

const RGBA8_F32: u32 = 0x010e_d000;
const NEXT: u128 = (3 << 11) | (1 << 16);
const TILE: u128 = 10;
const BLEND: u128 = 9;
const WAIT: u128 = 1 << 24;
const SAT: u32 = 3 << 15;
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

// EC0's bottom nibble travels in FAU selector 4. Format 12 supplies
// the upper 60 bits and a second unused constant whose top nibble
// makes M1 zero (no PC modifier).
fn extended(regs: u128, fma: u32, add: u32, header: u128, pair: u64) -> [u8; 32] {
    let mut tuple = clause(regs | 0x40 | u128::from(pair & 15), fma, add, header);
    tuple[0] &= !0x40;
    let quad = 0x70 | (u128::from(pair >> 4) << 8) | (u128::from(pair >> 60) << 124);
    let mut out = [0; 32];
    out[..16].copy_from_slice(&tuple);
    out[16..].copy_from_slice(&quad.to_le_bytes());
    out
}

/// A single v7 tile message with four f32 lanes and RGBA8_TB conversion.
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
    pub fn encode(self) -> [u8; 32] {
        let (op, staging) = match self {
            Self::Load => (0xcb000, 8 << 18),
            Self::Store => (0xcb800, 1 << 17), // r0 and a staging barrier
        };
        extended(
            (12 << 20) | (13 << 25) | (8 << 31),
            FMA_NOP,
            op | (3 << 9) | (1 << 3) | (4 << 6),
            NEXT | WAIT | staging | (TILE << 35),
            u64::from(RGBA8_F32),
        )
    }
}

#[derive(Default)]
struct Shader {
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
    fn normalized(&mut self, reg: u8) -> Result<(), Error> {
        self.fma(reg, &[reg], ADD | SAT | (3 << 3), None)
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
        self.push(&TileOp::Load.encode())
    }

    fn finish(mut self, rt: u8) -> Result<Vec<u8>, Error> {
        // V7 normalized tile stores use an immediate opaque BLEND.
        // Loading the outer FAU descriptor would call this shader again.
        // Its unused link goes to r15, leaving the caller's r48 intact.
        let descriptor = (u64::from(RGBA8_F32) << 32) | (u64::from(rt) << 16) | 0x19;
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

    fn quantize(&mut self, dst: u8, src: u8) -> Result<(), Error> {
        self.fma(dst, &[src], MUL | (4 << 3), Some(255.0_f32.to_bits()))?;
        self.add(dst, &[dst], 0x3c988) // F32_TO_U32, nearest even
    }

    fn logic(&mut self, lane: u8, op: LogicOp) -> Result<(), Error> {
        use LogicOp::*;
        self.quantize(12, lane)?;
        self.quantize(13, 8 + lane)?;
        // Shift by zero. The hardware inversion flags have different
        // polarities for AND, OR and XOR. U8_TO_F32 drops all high bits.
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
        self.add(12, &[12], 0x3cb88)?;
        self.fma(
            lane,
            &[12],
            MUL | (4 << 3),
            Some((1.0_f32 / 255.).to_bits()),
        )
    }

    fn term(
        &mut self,
        lane: u8,
        source: u8,
        dst: u8,
        factor: Factor,
        constant: [u32; 4],
    ) -> Result<(), Error> {
        use Factor::*;
        match factor {
            Zero => return self.literal(dst, 0),
            One => return self.mov(dst, source),
            SrcColor => self.mov(dst, lane)?,
            OneMinusSrcColor => self.complement(dst, lane)?,
            DstColor => self.mov(dst, 8 + lane)?,
            OneMinusDstColor => self.complement(dst, 8 + lane)?,
            SrcAlpha => self.mov(dst, 3)?,
            OneMinusSrcAlpha => self.complement(dst, 3)?,
            DstAlpha => self.mov(dst, 11)?,
            OneMinusDstAlpha => self.complement(dst, 11)?,
            SrcAlphaSaturate if lane == 3 => return self.mov(dst, source),
            SrcAlphaSaturate => {
                self.complement(dst, 11)?;
                self.add(dst, &[3, dst], 0x10000)?;
            }
            Src1Color => self.mov(dst, 4 + lane)?,
            OneMinusSrc1Color => self.complement(dst, 4 + lane)?,
            Src1Alpha => self.mov(dst, 7)?,
            OneMinusSrc1Alpha => self.complement(dst, 7)?,
            ConstantColor | OneMinusConstantColor | ConstantAlpha | OneMinusConstantAlpha => {
                let i = if matches!(factor, ConstantAlpha | OneMinusConstantAlpha) {
                    3
                } else {
                    lane as usize
                };
                self.literal(dst, constant[i])?;
                if matches!(factor, OneMinusConstantAlpha | OneMinusConstantColor) {
                    self.complement(dst, dst)?;
                }
            }
        }
        self.fma(dst, &[source, dst], MUL, None)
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
        self.term(lane, lane, 12, src, a.constant)?;
        self.term(lane, prev, 13, dst, a.constant)?;
        let sign = match equation {
            Add => 0,
            Subtract => 1 << 8,
            ReverseSubtract => 1 << 7,
            _ => unreachable!(),
        };
        self.fma(lane, &[12, 13], ADD | SAT | sign, None)
    }
}

/// Emit a complete, position-independent blend shader for one color slot.
/// The fragment shader stages f32 RGBA and has already performed ATEST.
/// For 4x use sample-frequency evaluation and preload the sample ID in r61.
pub fn compile(
    target: u8,
    state: ColorState,
    alpha_to_one: bool,
    multisample: bool,
) -> Result<Vec<u8>, Error> {
    if usize::from(target) >= MAX_COLORS || !(1..=15).contains(&state.mask) || !state.needs_shader()
    {
        return Err(Error::InvalidTarget);
    }
    if let BlendMode::Arithmetic(a) = state.blend {
        a.validate()?;
        if a.uses_src1() && target != 0 {
            return Err(Error::InvalidTarget);
        }
    }
    if matches!(state.blend, BlendMode::Advanced(_)) && target != 0 {
        return Err(Error::InvalidTarget);
    }
    let mut shader = Shader::default();
    shader
        .bytes
        .try_reserve_exact(MAX_BYTES)
        .map_err(|_| Error::InvalidJob)?;
    shader.load(target, multisample)?;
    let inputs = if state.blend.uses_src1() { 8 } else { 4 };
    for reg in 0..inputs {
        if alpha_to_one && multisample && reg % 4 == 3 {
            shader.literal(reg, ONE)?;
        } else {
            shader.normalized(reg)?;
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
