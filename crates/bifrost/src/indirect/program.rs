//! Validate the direct consumer before arming the indirect pair. No
//! other program gets the right to interpret this patch's output.
use super::*;
use crate::{ballot, dot, subgroup, visibility};

#[derive(Clone, Copy, Debug)]
pub enum Record<'a> {
    Workgroup {
        bias: u32,
        wls: u64,
        storage: crate::workgroup::Storage,
    },
    Subgroup,
    Visibility(visibility::Step, [u32; 3]),
    Dot(dot::Shape, &'a [u32]),
    Ballot(ballot::Operation, [u32; 2]),
}

impl Record<'_> {
    pub(super) fn template(
        self,
        plan: Plan,
        a: Addresses,
        code: &[u8],
        guard: Option<robust::Plan>,
    ) -> Result<Job, Error> {
        let (job, shader, base) = (a.consumer, a.consumer_code, a.output);
        let grid = plan.grid;
        let (stride, expected, record) = match (self, guard) {
            (Self::Workgroup { bias, wls, storage }, g) => {
                let p = crate::workgroup::Program::new(grid.dimensions().1)?;
                match g {
                    Some(g) => (
                        crate::workgroup::STRIDE,
                        p.robust_code(g)?,
                        p.robust_job(job, shader, base, g, bias, wls, storage),
                    ),
                    None => (
                        crate::workgroup::STRIDE,
                        p.code(),
                        p.job(job, shader, base, grid, bias, wls, storage),
                    ),
                }
            }
            (Self::Subgroup, None) => (
                subgroup::STRIDE,
                subgroup::code(grid),
                subgroup::job(job, shader, grid, base),
            ),
            (Self::Subgroup, Some(g)) => (
                subgroup::STRIDE,
                subgroup::robust_code(g)?,
                subgroup::robust_job(job, shader, base, g),
            ),
            (Self::Visibility(s, p), None) => (16, s.code(), s.job(job, shader, grid, base, p)),
            (Self::Visibility(s, p), Some(g)) => {
                (16, s.robust_code(g)?, s.robust_job(job, shader, base, g, p))
            }
            (Self::Dot(s, p), None) => (dot::STRIDE, s.code(), s.job(job, shader, grid, base, p)),
            (Self::Dot(s, p), Some(g)) => (
                dot::STRIDE,
                s.robust_code(g)?,
                s.robust_job(job, shader, base, g, p),
            ),
            (Self::Ballot(s, p), None) => (s.stride(), s.code(), s.job(job, shader, grid, base, p)),
            (Self::Ballot(s, p), Some(g)) => (
                s.stride(),
                s.robust_code(g)?,
                s.robust_job(job, shader, base, g, p),
            ),
        };
        if stride != plan.stride || expected != code {
            return Err(Error::InvalidJob);
        }
        record
    }
}

// Match the compiler's straight-line scalar ALU clauses by decoding the
// register selectors and requiring a canonical re-encoding. This excludes
// hidden memory, control flow and address operations before the suffix.
fn prefix(words: &[[u8; 16]], uniforms: usize, result: u8, plan: Plan) -> Result<(), Error> {
    use isa::Alu::*;
    let mut live = 0u16;
    for (i, clause) in words.iter().enumerate() {
        let value = u128::from_le_bytes(*clause);
        let field = |start: u32, bits: u32| ((value >> start) & ((1 << bits) - 1)) as u32;
        let dst = field(16, 6) as u8;
        let args = [field(28, 5), field(33, 6), field(22, 6)];
        let read = |s: u32| {
            let reg = *args.get((s & 7) as usize).ok_or(Error::InvalidRegister)?;
            if reg >= 16 || live & (1 << reg) == 0 {
                return Err(Error::InvalidRegister);
            }
            Ok(reg as u8)
        };
        let fma = field(43, 23);
        let add = field(66, 17) | (field(0, 3) << 17);
        let op = match fma {
            0x701968 if plan.kind != Kind::Scalar => GlobalInvocationX,
            0x70196c | 0x70196d => {
                let fau = field(8, 8).checked_sub(0x81).ok_or(Error::InvalidUniform)?;
                let slot = (fau * 2 + (fma & 1)) as usize;
                if slot >= uniforms {
                    return Err(Error::InvalidUniform);
                }
                Uniform(slot as u8)
            }
            isa::FMA_NOP => {
                let (a, b) = (read(add)?, read(add >> 3)?);
                match add & !63 {
                    0xbc600 => Add(a, b),
                    0xbd600 => Sub(a, b),
                    _ => return Err(Error::InvalidJob),
                }
            }
            _ => {
                let (a, b) = (read(fma)?, read(fma >> 3)?);
                match fma & !63 {
                    0x73c0c0 => Mul(a, b),
                    0x2c0000 => FAdd(a, b),
                    0x2c0100 => FSub(a, b),
                    0x0400c0 => FMul(a, b),
                    _ if fma < 512 => Fma(a, b, read(fma >> 6)?),
                    _ => return Err(Error::InvalidJob),
                }
            }
        };
        let final_scalar = plan.kind == Kind::Scalar && i + 1 == words.len();
        let mut expected = isa::alu(dst, op, final_scalar)?;
        if final_scalar && plan.guarded {
            // ScalarKernel::guarded_suffix suppresses the announcement
            // of the original immediate STORE before address arithmetic.
            expected[15] &= 7;
        }
        if expected != *clause {
            return Err(Error::InvalidJob);
        }
        live |= 1 << dst;
    }
    // The compiler drops dead expressions. The very last ALU result
    // must supply STORE, even if another valid register is still live.
    if words.last().is_none_or(|last| last[2] & 63 != result) {
        return Err(Error::InvalidRegister);
    }
    Ok(())
}

pub(super) fn scalar_or_indexed(
    plan: Plan,
    a: Addresses,
    direct: &Job,
    code: &[u8],
    guard: Option<robust::Plan>,
) -> Result<Job, Error> {
    if plan.stride != 4 {
        return Err(Error::InvalidStride);
    }
    let pairs = field(direct, 240) >> 15;
    if !(1..=32).contains(&pairs) {
        return Err(Error::InvalidUniform);
    }
    let mut words = [0; isa::MAX_INPUT_WORDS as usize];
    let inputs = &mut words[..(pairs - 1) as usize * 2];
    for (i, v) in inputs.iter_mut().enumerate() {
        *v = field(direct, 328 + 4 * i);
    }
    let body = code
        .strip_suffix(&[0; isa::PREFETCH_PADDING])
        .ok_or(Error::Truncated)?;
    let (tuples, tail) = body.as_chunks::<16>();
    let bytes = if plan.kind == Kind::Scalar && guard.is_none() {
        16
    } else {
        80 + usize::from(guard.is_some()) * robust::GUARD_BYTES
    };
    if !tail.is_empty() || body.len() <= bytes {
        return Err(Error::InvalidJob);
    }
    let result = ((u128::from_le_bytes(*tuples.last().unwrap()) >> 101) & 63) as u8;
    prefix(
        &tuples[..tuples.len() - bytes / 16],
        inputs.len(),
        result,
        plan,
    )?;
    let suffix = &body[body.len() - bytes..];
    match guard {
        Some(g) if suffix == g.scalar_suffix(result)? => {
            g.scalar_job(a.consumer, a.consumer_code, a.output, code.len(), inputs)
        }
        None if plan.kind == Kind::Scalar && suffix == isa::store_and_end(result)? => {
            crate::encode_scalar_compute(
                a.consumer,
                a.consumer_code,
                code.len() as u64,
                a.output,
                inputs,
            )
        }
        None if plan.kind == Kind::Storage
            && suffix == isa::indexed_store_and_end(result)?.as_flattened() =>
        {
            plan.grid.encode(
                a.consumer,
                a.consumer_code,
                code.len() as u64,
                a.output,
                inputs,
            )
        }
        _ => Err(Error::InvalidJob),
    }
}
