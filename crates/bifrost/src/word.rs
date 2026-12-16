//! One fixed R32UI image texel and a separate dense uint result stream.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error, atomic,
    compute::checked_dispatch,
    end,
    isa::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, full_ports},
};

const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u128 = 5;
const STORE: u128 = 6;
pub const OUTPUT_OFFSET: usize = 320;
pub const IMAGE_OFFSET: usize = 328;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    Atomic(atomic::Program),
    Load,
}
impl Program {
    pub fn return_values(self) -> bool {
        match self {
            Self::Atomic(p) => p.return_values,
            Self::Load => true,
        }
    }
    pub fn output_bytes(self, grid: Dispatch1D) -> u64 {
        if self.return_values() {
            grid.output_bytes()
        } else {
            0
        }
    }
    pub(crate) fn validate(self) -> Result<(), Error> {
        if let Self::Atomic(p) = self
            && p.op != atomic::Operation::CompSwap
            && p.compare != 0
        {
            return Err(Error::InvalidUniform);
        }
        Ok(())
    }
    fn size(self, bound: bool) -> usize {
        let quads = match (bound, self) {
            (false, p) if !p.return_values() => 2,
            (false, _) => 4,
            (true, Self::Load) => 5,
            (true, Self::Atomic(p)) => 1 + 2 * usize::from(p.return_values) + p.body_quads(),
        };
        quads * 16 + PREFETCH_PADDING
    }
    pub fn code(self, bound: bool) -> Vec<u8> {
        if !bound && !self.return_values() {
            return quiet();
        }
        let mut code = Vec::with_capacity(self.size(bound));
        if self.return_values() {
            // r1 = result base + 4 * global X. The image address never
            // participates in this calculation.
            let (r, s) = full_ports(1, &[60], false).unwrap();
            code.extend(clause(
                r | 0x83,
                0x317000 | s | 3 << 3 | 4 << 6,
                ADD_NOP,
                NEXT,
            ));
            let (r, s) = full_ports(1, &[1], true).unwrap();
            code.extend(clause(r | 0x80, FMA_NOP, 0xbc620 | s, NEXT));
        }
        if bound {
            let (r, _) = full_ports(0, &[], false).unwrap();
            let header = if self == Self::Load {
                NEXT | LOAD << 40
            } else {
                NEXT
            };
            code.extend(clause(r | 0x81, 0x70196c, ADD_NOP, header));
        }
        if let (true, Self::Atomic(p)) = (bound, self) {
            p.append(&mut code, 1, 2);
        } else {
            if bound {
                // LOAD.i32 @r2, [r0,u1.w1]. Wait on slot zero before
                // handing the same raw staging word to the final STORE.
                code.extend(clause(
                    (32 << 25) | 0x81,
                    FMA_NOP,
                    0x60c68,
                    NEXT | 1 << 24 | 2 << 18 | LOAD << 35 | STORE << 40,
                ));
            } else {
                // No image transaction. Invalid unsigned reads return 0.
                let (r, _) = full_ports(2, &[], false).unwrap();
                code.extend(clause(r, 0x70196b, ADD_NOP, NEXT | STORE << 40));
            }
            code.extend(clause(
                (32 << 25) | (1 << 20) | 0x80,
                FMA_NOP,
                0x62c68,
                STORE << 35 | 2 << 18,
            ));
        }
        code.extend([0; PREFETCH_PADDING]);
        debug_assert_eq!(code.len(), self.size(bound));
        code
    }
    pub fn job(
        self,
        job: u64,
        code: u64,
        grid: Dispatch1D,
        output: u64,
        image: Option<u64>,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.template(job, code, grid, output, image, false)
    }
    pub(crate) fn template(
        self,
        job: u64,
        code: u64,
        grid: Dispatch1D,
        output: u64,
        image: Option<u64>,
        empty: bool,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.validate()?;
        if empty && image.is_some() {
            return Err(Error::InvalidAddress);
        }
        let bytes = if empty { 0 } else { self.output_bytes(grid) };
        if bytes == 0 && output != 0 {
            return Err(Error::InvalidAddress);
        }
        let (step, compare) = match self {
            Self::Load => (0, 0),
            Self::Atomic(p) => (p.step, p.compare),
        };
        let inputs = [image.unwrap_or(0) as u32, 0, step, compare, 2, 0];
        let length = if empty {
            32 + PREFETCH_PADDING
        } else {
            self.size(image.is_some())
        } as u64;
        let mut j = checked_dispatch(
            job,
            code,
            length,
            &inputs,
            (bytes != 0).then_some((output, bytes)),
        )?;
        if let Some(va) = image {
            let limit = end(va, 4, 4)?;
            for (base, size) in [(job, COMPUTE_BYTES as u64), (code, length), (output, bytes)] {
                if base < limit && va < base + size {
                    return Err(Error::Overlap);
                }
            }
        }
        grid.apply(&mut j);
        Ok(j)
    }
}

/// Keep an explicit end-of-shader without any memory operation for
/// discarded invalid accesses and NULL-only indirect consumers.
pub(crate) fn quiet() -> Vec<u8> {
    let mut code = Vec::with_capacity(32 + PREFETCH_PADDING);
    for (dst, header) in [(0, NEXT), (1, 0)] {
        let (r, _) = full_ports(dst, &[], false).unwrap();
        code.extend(clause(r, 0x70196b, ADD_NOP, header));
    }
    code.extend([0; PREFETCH_PADDING]);
    code
}
