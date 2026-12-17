//! Format 0 followed by a terminal format 12 constant quadword.
//! See Mesa 26.2.8 bi_pack_constants and bi_apply_constant_modifiers.
use super::{ADD_NOP, Alu, GraphicsOp, extended};
use crate::Error;

impl GraphicsOp {
    pub fn is_extended(self) -> bool {
        matches!(
            self,
            Self::Literal { .. }
                | Self::ArithmeticLiteral { .. }
                | Self::FmaLiterals { .. }
                | Self::ForwardLiteral { .. }
        )
    }

    /// A single tuple using EC0 instead of a pushed register pair.
    /// Reuse the ordinary ports and header, including the next message's
    /// coverage waits. Only the FAU field and clause formats change.
    pub fn encode_extended(self, next: Option<Self>) -> Result<[u8; 32], Error> {
        use GraphicsOp::*;
        let (op, pair) = match self {
            Literal { dst, bits } => (Push { dst, word: 0 }, u64::from(bits)),
            ForwardLiteral { pair, bits } if pair.literal_product() => {
                (Forward(pair), u64::from(bits))
            }
            ArithmeticLiteral { dst, op, src, bits } => (
                ArithmeticPush {
                    dst,
                    op,
                    src,
                    word: 0,
                },
                u64::from(bits),
            ),
            FmaLiterals { dst, src, mul, add } => (
                FmaPair { dst, src, pair: 0 },
                u64::from(mul) | (u64::from(add) << 32),
            ),
            _ => return Err(Error::InvalidJob),
        };
        let x = u128::from_le_bytes(op.encode(next)?);
        let regs = (x >> 8) & 0x7_ffff_ff00;
        let fma = ((x >> 43) & 0x7f_ffff) as u32;
        let add = (((x >> 66) & 0x1ffff) | ((x & 7) << 17)) as u32;
        Ok(extended(regs, fma, add, x >> 83, pair))
    }

    /// Decode the first two quadwords and check the successor message
    /// against the next header. A virtual source number is not encoded,
    /// so choose a fresh number distinct from both physical operands.
    pub fn decode_extended(stream: &[u8]) -> Result<Self, Error> {
        use GraphicsOp::*;
        let [first, constant, next, ..] = stream.as_chunks::<16>().0 else {
            return Err(Error::Truncated);
        };
        if !matches!(next[0] & 0xf8, 0x08 | 0x48) {
            return Err(Error::InvalidJob);
        }
        // These are the message types valid in a fragment shader.
        let following = match (u128::from_le_bytes(*next) >> 118) & 31 {
            0 => Move { dst: 0, src: 0 },
            1 => Interpolate,
            2 => TexelAddress,
            3 => Sample2D,
            5 => TexelLoad,
            9 => Blend,
            12 => EmitDepthStencil,
            13 => AlphaTest,
            _ => return Err(Error::InvalidJob),
        };
        let x = u128::from_le_bytes(*first);
        let dst = ((x >> 16) & 63) as u8;
        let regs = [((x >> 28) & 31) as u8, ((x >> 33) & 63) as u8];
        let fma = ((x >> 43) & 0x7f_ffff) as u32;
        let pair = ((u128::from_le_bytes(*constant) >> 8) as u64) << 4 | u64::from(first[1] & 15);
        let bits = pair as u32;
        let op = match fma {
            0x70196c => Literal { dst, bits },
            0x160 => FmaLiterals {
                dst,
                src: regs[0],
                mul: bits,
                add: (pair >> 32) as u32,
            },
            _ => {
                let src = (0..3)
                    .find(|n| !regs.contains(n))
                    .ok_or(Error::InvalidRegister)?;
                let read = |s: u32| match s & 7 {
                    0 => Ok(regs[0]),
                    1 => Ok(regs[1]),
                    4 => Ok(src),
                    _ => Err(Error::InvalidRegister),
                };
                let (a, b) = (read(fma)?, read(fma >> 3)?);
                let op = match fma & !63 {
                    0x2c0000 => Alu::FAdd(a, b),
                    0x2c0100 => Alu::FSub(a, b),
                    0x0400c0 => Alu::FMul(a, b),
                    _ if fma < 512 => Alu::Fma(a, b, read(fma >> 6)?),
                    _ => return Err(Error::InvalidJob),
                };
                ArithmeticLiteral { dst, op, src, bits }
            }
        };
        let add = (((x >> 66) & 0x1ffff) | ((x & 7) << 17)) as u32;
        let op = if add == ADD_NOP {
            op
        } else {
            let ArithmeticLiteral { op, src, .. } = op else {
                return Err(Error::InvalidJob);
            };
            // The temporary has no physical register write. Give it the
            // same free virtual ID as the dead EC0 input for reconstruction.
            let read = |s: u32| match s & 7 {
                n @ 0..=1 => Ok(regs[n as usize]),
                3 => Ok(src),
                _ => Err(Error::InvalidRegister),
            };
            let consumer = Arithmetic {
                dst,
                op: Alu::FAdd(read(add)?, read(add >> 3)?),
            };
            ArithmeticLiteral {
                dst: src,
                op,
                src,
                bits,
            }
            .forward_literal_to(consumer)
            .ok_or(Error::InvalidJob)?
        };
        // Covers every port mode and selector, both tags, the unused EC1
        // bits, M1=0, the exact ADD opcode and the full dependency header.
        if op.encode_extended(Some(following))? != stream[..32] {
            return Err(Error::InvalidJob);
        }
        Ok(op)
    }
}
