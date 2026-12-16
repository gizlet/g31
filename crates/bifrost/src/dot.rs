//! Integer dot products with 32-bit results. G31 uses ordinary v7
//! arithmetic. Explicit 4x8 vectors and packed inputs share a program.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{self, record::Record},
    robust::Plan,
};

/// Six written uints in SDot, UDot, SUDot, SDotAccSat, UDotAccSat,
/// SUDotAccSat order, followed by two untouched guard words.
pub const STRIDE: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    width: u32,
    components: u32,
}

impl Shape {
    pub fn new(width: u32, components: u32) -> Result<Self, Error> {
        if !matches!(width, 8 | 16 | 32) || !(2..=4).contains(&components) {
            return Err(Error::InvalidExtent);
        }
        Ok(Self { width, components })
    }
    pub fn width(self) -> u32 {
        self.width
    }
    pub fn components(self) -> u32 {
        self.components
    }

    /// A and B each start on a word boundary. Components are packed low
    /// first. The final word holds the accumulator for all three operations.
    pub fn push_words(self) -> usize {
        2 * (self.width * self.components).div_ceil(32) as usize + 1
    }

    fn code_bytes(self) -> usize {
        // Six setup quads, two per vector word, three products per lane
        // with three adds after lane zero, four extensions per narrow
        // lane, and fourteen quads for saturation, stores and increments.
        let per_lane = if self.width == 32 { 6 } else { 10 };
        let quads = 16 + self.push_words() + self.components as usize * per_lane;
        16 * quads + isa::PREFETCH_PADDING
    }

    /// The range includes every complete row. Adding even the last
    /// lane's byte offset cannot carry into the high half of u0.
    pub fn job(
        self,
        job_gpu: u64,
        code_gpu: u64,
        grid: Dispatch1D,
        base: u64,
        params: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if params.len() != self.push_words() {
            return Err(Error::InvalidUniform);
        }
        let mut job = checked_record(
            job_gpu,
            code_gpu,
            self.code_bytes() as u64,
            base,
            params,
            grid.output_bytes() / 4 * STRIDE,
        )?;
        grid.apply(&mut job);
        Ok(job)
    }

    /// All operands come from the job. The program depends only on the
    /// shape and includes the entire instruction prefetch tail.
    pub fn code(self) -> Vec<u8> {
        self.emit(None)
    }
    pub fn robust_code(self, plan: Plan) -> Result<Vec<u8>, Error> {
        plan.require(STRIDE)?;
        Ok(self.emit(Some(plan)))
    }
    pub fn robust_job(
        self,
        job: u64,
        code: u64,
        base: u64,
        plan: Plan,
        params: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        plan.require(STRIDE)?;
        if params.len() != self.push_words() {
            return Err(Error::InvalidUniform);
        }
        plan.job(
            job,
            code,
            base,
            plan.record_bytes(self.code_bytes(), 6),
            params,
        )
    }
    fn emit(self, plan: Option<Plan>) -> Vec<u8> {
        let mut b = Record::new(STRIDE, self.code_bytes(), plan, 14);
        let width = self.width;
        let n = self.components;
        let m = (n * width).div_ceil(32);
        b.parameter(3, 2 * m); // accumulator
        for i in 0..n {
            let w = i * width / 32;
            let lane = i % (32 / width);
            if lane == 0 {
                if w == 0 {
                    // First input word XOR global X. u1.lo is the payload.
                    b.fma(1, &[60], 0x325000 | 4 << 3 | 3 << 6, 0x81);
                } else {
                    b.parameter(1, w);
                }
                b.parameter(2, m + w);
            }
            let products = if width < 32 {
                let op = if width == 8 { 0x700b40 } else { 0x700cc0 };
                for (out, src, sign) in [(7, 1, true), (8, 1, false), (9, 2, true), (10, 2, false)]
                {
                    // S8/U8 or S16/U16 to full 32-bit register.
                    b.fma(out, &[src], op | lane << 4 | u32::from(!sign) << 3, 0);
                }
                [(7, 9), (8, 10), (7, 10)]
            } else {
                // Signedness does not affect the low bits of a modular product.
                [(1, 2); 3]
            };
            for (sum, (x, y)) in (4..=6).zip(products) {
                b.fma(if i == 0 { sum } else { 11 }, &[x, y], 0x73c0c0, 0);
                if i != 0 {
                    b.add(sum, &[sum, 11], 0xbc600, 0);
                }
            }
        }
        for sum in 4..=6 {
            b.store(sum, false);
        }
        // Only final accumulation saturates. SUDotAccSat uses signed addition.
        // Prior overflow is poison for the accumulating forms.
        for (sum, op) in [(4, 0xbc700), (5, 0xbc780), (6, 0xbc700)] {
            b.add(11, &[sum, 3], op, 0);
            b.store(11, sum == 6);
        }
        b.finish()
    }
}
