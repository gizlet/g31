use super::{Error, Job, MAX_VARYINGS, PREFETCH_PADDING};
use crate::isa::{self, Alu, GraphicsOp};

// Decode only the straight-line VS instruction subset used by the feedback
// compiler. Re-encoding each clause below verifies all control and port
// bits, including the stage range, FAU selector, next message and waits.
fn decode(tuple: &[u8; 16]) -> Result<GraphicsOp, Error> {
    use GraphicsOp::*;
    let v = u128::from_le_bytes(*tuple);
    let add = ((v >> 66) & 0x1ffff) | ((v & 7) << 17);
    let index = ((add >> 6) & 15) as u8;
    match (v >> 118) & 31 {
        2 if add & !0x3c0 == 0x43808 => return Ok(AttributeAt(index)),
        2 if add & !0x3c0 == 0xc0808 => return Ok(VaryingAddress(index)),
        6 => return Ok(StoreVaryingN(((add >> 9) & 3) as u8 + 1)),
        0 => (),
        _ => return Err(Error::InvalidJob),
    }
    let dst = ((v >> 16) & 63) as u8;
    let fma = ((v >> 43) & 0x7f_ffff) as u32;
    let port = |selector: u32| match selector & 7 {
        0 => Ok(((v >> 28) & 31) as u8),
        1 => Ok(((v >> 33) & 63) as u8),
        2 => Ok(((v >> 22) & 63) as u8),
        _ => Err(Error::InvalidRegister),
    };
    let src = |n: u32| port(fma >> (3 * n));
    if fma & !1 == 0x70196c {
        let pair = ((v >> 8) as u8)
            .checked_sub(0x80)
            .filter(|&p| p < 32)
            .ok_or(Error::InvalidUniform)?;
        return Ok(Push {
            dst,
            word: 2 * pair + (fma & 1) as u8,
        });
    }
    let op = match fma & !63 {
        _ if fma == isa::FMA_NOP => isa::decode_float_add(add as u32, port)?,
        0x701940 if fma & !7 == 0x701968 => return Ok(Move { dst, src: src(0)? }),
        0x2c0000 => Alu::FAdd(src(0)?, src(1)?),
        0x2c0100 => Alu::FSub(src(0)?, src(1)?),
        0x0400c0 => Alu::FMul(src(0)?, src(1)?),
        _ if fma & !511 == 0 => Alu::Fma(src(0)?, src(1)?, src(2)?),
        _ => return Err(Error::InvalidJob),
    };
    Ok(Arithmetic { dst, op })
}

impl Job<'_> {
    /// Verify the executable before publication. Only bound attribute
    /// slots can be read, and every destination must have one complete
    /// LEA_ATTR_IMM + ST_CVT pair at its declared component width.
    pub fn validate_shader(&self, code: &[u8]) -> Result<(), Error> {
        use GraphicsOp::*;
        if code.len() as u64 != self.code_bytes
            || code.len() < 32 + PREFETCH_PADDING
            || !code.len().is_multiple_of(16)
        {
            return Err(Error::InvalidJob);
        }
        let (body, tail) = code.split_at(code.len() - PREFETCH_PADDING);
        if tail.iter().any(|&b| b != 0)
            || !(1..=MAX_VARYINGS).contains(&self.varyings.len())
            || !(1..=3).contains(&self.attributes)
        {
            return Err(Error::InvalidJob);
        }
        let mut written = 0u32;
        let mut live = 0u16;
        let mut prev = None;
        let tuples = body.as_chunks::<16>().0;
        let mut current = decode(&tuples[0])?;
        for (i, tuple) in tuples.iter().enumerate() {
            let next = tuples.get(i + 1).map(decode).transpose()?;
            if current.encode(next)? != *tuple {
                return Err(Error::InvalidJob);
            }
            let read = |reg| {
                if live & (1u16 << reg) != 0u16 {
                    Ok(())
                } else {
                    Err(Error::InvalidRegister)
                }
            };
            match current {
                AttributeAt(index) if index < self.attributes => live |= 0xf00,
                Push { dst, word } => {
                    if usize::from(word) >= self.push.len() {
                        return Err(Error::InvalidUniform);
                    }
                    live |= 1 << dst;
                }
                Move { dst, src } => {
                    read(src)?;
                    live |= 1 << dst;
                }
                Arithmetic { dst, op } => {
                    match op {
                        Alu::Floor(a)
                        | Alu::RoundEven(a)
                        | Alu::SinTable(a)
                        | Alu::CosTable(a)
                        | Alu::Reciprocal(a)
                        | Alu::ReciprocalSqrt(a) => read(a)?,
                        Alu::FAdd(a, b)
                        | Alu::FSub(a, b)
                        | Alu::FMul(a, b)
                        | Alu::FMin(a, b)
                        | Alu::FMax(a, b) => {
                            read(a)?;
                            read(b)?;
                        }
                        Alu::Fma(a, b, c) => {
                            read(a)?;
                            read(b)?;
                            read(c)?;
                        }
                        _ => return Err(Error::InvalidJob),
                    }
                    live |= 1 << dst;
                }
                VaryingAddress(slot) => {
                    let v = self
                        .varyings
                        .get(usize::from(slot))
                        .ok_or(Error::InvalidTarget)?;
                    if written & (1 << slot) != 0 || next != Some(StoreVaryingN(v.components)) {
                        return Err(Error::InvalidTarget);
                    }
                    live &= !0x70; // r4..6 now hold the address and conversion
                }
                StoreVaryingN(n) => {
                    let Some(VaryingAddress(slot)) = prev else {
                        return Err(Error::InvalidJob);
                    };
                    for reg in 0..n {
                        read(reg)?;
                    }
                    written |= 1 << slot;
                }
                _ => return Err(Error::InvalidJob),
            }
            prev = Some(current);
            if let Some(op) = next {
                current = op;
            }
        }
        if written != (1 << self.varyings.len()) - 1 {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }
}
