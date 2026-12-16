//! An indexed old-value store may run out of space before the last
//! invocation. Every lane must still contribute to the same counter.
use super::*;
use crate::end;

pub(super) const EXTRA: usize = 4 * 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guarded {
    grid: Dispatch1D,
    capacity: u32,
}

impl Guarded {
    /// Use the ordinary program if all stores fit, and its discard-only
    /// form when no old-value word fits. A partial counter is never valid.
    pub fn new(grid: Dispatch1D, range: u64) -> Result<Self, Error> {
        if !(8..4 + grid.output_bytes()).contains(&range) {
            return Err(Error::InvalidExtent);
        }
        Ok(Self {
            grid,
            capacity: (range / 4 - 1) as u32,
        })
    }

    pub fn output_bytes(self) -> u64 {
        4 + 4 * u64::from(self.capacity)
    }

    /// Private STORE-only memory. Unlike a trimmed indexed grid, all
    /// remaining groups may run, so scratch rows cannot use X modulo 64.
    pub fn sink_bytes(self) -> u64 {
        self.grid.output_bytes() - 4 * u64::from(self.capacity)
    }

    fn check(program: Program) -> Result<(), Error> {
        if !program.return_values || (program.op != Operation::CompSwap && program.compare != 0) {
            return Err(Error::InvalidUniform);
        }
        Ok(())
    }

    pub fn code(self, program: Program) -> Result<Vec<u8>, Error> {
        Self::check(program)?;
        Ok(program.encode(true))
    }

    pub fn job(
        self,
        program: Program,
        job: u64,
        code: u64,
        base: u64,
        sink: u64,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        Self::check(program)?;
        let bytes = (program.size() + EXTRA) as u64;
        let mut image = checked_record(
            job,
            code,
            bytes,
            base,
            &[
                program.step,
                program.compare,
                4,
                2,
                sink as u32,
                0,
                self.capacity,
                0,
            ],
            self.output_bytes(),
        )?;
        let last = end(sink, self.sink_bytes(), 4)?;
        for (at, size) in [
            (job, COMPUTE_BYTES as u64),
            (code, bytes),
            (base, self.output_bytes()),
        ] {
            if at < last && sink < at + size {
                return Err(Error::Overlap);
            }
        }
        self.grid.apply(&mut image);
        Ok(image)
    }
}

// r1 holds the real destination, r12 the private destination for this
// invocation. The unused candidate can wrap modulo 2^32. Always select
// using unsigned global X before issuing any memory operation.
pub(super) fn select(code: &mut Vec<u8>) {
    // r12 = (r60 - capacity) << 2
    let (r, s) = full_ports(12, &[60], true).unwrap();
    code.extend(clause(r | 0x84, FMA_NOP, 0xbd620 | s, NEXT));
    let (r, s) = full_ports(12, &[12], false).unwrap();
    code.extend(clause(
        r | 0x82,
        0x317000 | s | 3 << 3 | 5 << 6,
        ADD_NOP,
        NEXT,
    ));
    // r12 += sink
    let (r, s) = full_ports(12, &[12], true).unwrap();
    code.extend(clause(r | 0x83, FMA_NOP, 0xbc620 | s, NEXT));
    // CSEL.u32.ge r1, r60, capacity, r12, r1
    let (r, s) = full_ports(1, &[60, 12, 1], false).unwrap();
    code.extend(clause(
        r | 0x84,
        0x2e7000 | (s & 7) | 4 << 3 | (s & !7) << 3,
        ADD_NOP,
        NEXT,
    ));
}
