//! Four-lane broadcast and ballot on Mali-G31. All cross-lane transfers
//! use the limited CLPER_OLD form of the v7 ADD instruction.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{self, ADD_NOP, FMA_NOP, clause, extended, full_ports},
    subgroup::SIZE,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// Broadcast global X XOR the shader literal, capture a four-word
    /// ballot and its derived queries, then write the five lane masks.
    Ballot { xor: u32 },
    /// Broadcast packed 4x8, 2x16, 2xFP16 and both halves of a 64-bit
    /// value. Each word has its own literal. No numeric conversions.
    Packed { xor: [u32; 5] },
}

impl Operation {
    /// Includes the unwritten tail of the final SSBO array element.
    pub fn stride(self) -> u64 {
        match self {
            Self::Ballot { .. } => 128,
            Self::Packed { .. } => 64,
        }
    }

    fn code_bytes(self) -> usize {
        let quads = match self {
            Self::Ballot { .. } => 84,
            Self::Packed { .. } => 51,
        };
        quads * 16 + isa::PREFETCH_PADDING
    }

    /// Uniform u0 is the output VA. The two halves of u1 hold the resolved
    /// source lane and a predicate bitset. The latter is zero for Packed.
    /// A valid lane may be inactive in a short subgroup. Only that broadcast
    /// result is undefined, so the other fields must still be written.
    pub fn job(
        self,
        job_gpu: u64,
        code_gpu: u64,
        grid: Dispatch1D,
        base: u64,
        params: [u32; 2],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if params[0] >= SIZE || matches!(self, Self::Packed { .. }) && params[1] != 0 {
            return Err(Error::InvalidUniform);
        }
        let mut job = checked_record(
            job_gpu,
            code_gpu,
            self.code_bytes() as u64,
            base,
            &params,
            grid.output_bytes() / 4 * self.stride(),
        )?;
        grid.apply(&mut job);
        Ok(job)
    }

    /// The same shader runs on every legal X dimension, including short
    /// workgroups. Only the launch descriptor supplies the two uniforms.
    pub fn code(self) -> Vec<u8> {
        let mut b = Binary {
            bytes: Vec::with_capacity(self.code_bytes()),
            header: 0,
        };
        // r0 advances through this invocation's row. Job validation rules
        // out any carry from the byte offset into u0.w1.
        b.immediate(0, &[60], 0x317000 | 3 << 3 | 4 << 6, self.stride().ilog2());
        b.add(0, &[0], 0xbc620, 0x80);
        b.literal(14, 4);
        b.fma(15, &[], 0x70196b, 0); // zero
        b.fma(1, &[], 0x70196c, 1); // lane_id.x
        b.fma(2, &[], 0x70196c, 0x81); // u1.w0
        // The first active lane is independent of both the requested lane
        // and the ballot predicate. Ballot a true predicate and find its LSB.
        b.add(10, &[1, 1], 0x7b700, 0);
        b.add(10, &[10], 0x3d710, 0);
        b.ctz(10, 10);
        match self {
            Self::Ballot { xor } => b.ballot(xor),
            Self::Packed { xor } => {
                for (i, &word) in xor.iter().chain(&xor[..3]).enumerate() {
                    b.payload(word);
                    b.broadcast(if i < 5 { 2 } else { 10 }, i == 7);
                }
            }
        }
        b.bytes.extend([0; isa::PREFETCH_PADDING]);
        debug_assert_eq!(b.bytes.len(), self.code_bytes());
        b.bytes
    }
}

const NEXT: u128 = 3 << 11 | 1 << 16;
struct Binary {
    bytes: Vec<u8>,
    header: usize,
}

impl Binary {
    fn emit<const N: usize>(&mut self, bytes: [u8; N]) {
        self.header = self.bytes.len();
        self.bytes.extend(bytes);
    }
    fn fma(&mut self, dst: u8, src: &[u8], op: u32, fau: u8) {
        let (p, s) = full_ports(dst, src, false).unwrap();
        self.emit(clause(p | u128::from(fau), op | s, ADD_NOP, NEXT));
    }
    fn add(&mut self, dst: u8, src: &[u8], op: u32, fau: u8) {
        let (p, s) = full_ports(dst, src, true).unwrap();
        self.emit(clause(p | u128::from(fau), FMA_NOP, op | s, NEXT));
    }
    fn immediate(&mut self, dst: u8, src: &[u8], op: u32, value: u32) {
        let (p, s) = full_ports(dst, src, false).unwrap();
        self.emit(extended(p, op | s, ADD_NOP, NEXT, value.into()));
    }
    fn literal(&mut self, dst: u8, value: u32) {
        self.immediate(dst, &[], 0x70196c, value);
    }
    fn payload(&mut self, xor: u32) {
        // LSHIFT_XOR.i32 r4, r60, literal, #0.
        self.immediate(4, &[60], 0x325000 | 4 << 3 | 3 << 6, xor);
    }
    fn broadcast(&mut self, source: u8, last: bool) {
        // G31 CLPER_OLD.i32 takes a physical register on source 0.
        // Port selectors may swap when the index register sorts first.
        self.add(5, &[4, source], 0x3f0c0, 0);
        self.store(5, last);
    }
    fn shift(&mut self, dst: u8, x: u8, n: u8, op: u32, immediate: u32) {
        let (p, s) = full_ports(dst, &[x, n], false).unwrap();
        // Shift x by the low byte of n. The second operand is EC0.lo.
        let instr = op | (s & 7) | 4 << 3 | (s >> 3) << 6;
        self.emit(extended(p, instr, ADD_NOP, NEXT, immediate.into()));
    }
    fn ctz(&mut self, dst: u8, x: u8) {
        self.fma(dst, &[x], 0x701fc0, 0); // BITREV.i32
        self.fma(dst, &[dst], 0x701fd0, 0); // CLZ.u32
    }
    fn store(&mut self, stage: u8, last: bool) {
        // Announce STORE in the preceding header, skipping its EC0 if any.
        self.bytes[self.header + 15] |= 6 << 3;
        let mut header = (6 << 35) | (u128::from(stage) << 18);
        if !last {
            // Wait on slot zero and protect staged data before reuse.
            header |= NEXT | 1 << 17 | 1 << 24;
        }
        self.emit(clause(32 << 25 | 0x80, FMA_NOP, 0x62c68, header));
        if !last {
            self.add(0, &[0, 14], 0xbc600, 0);
        }
    }
    fn ballot(&mut self, xor: u32) {
        // r3 = WMASK.subgroup4(((u1.w1 >> lane) & 1) != 0), fill 0.
        self.fma(3, &[], 0x70196d, 0x81);
        self.shift(3, 3, 1, 0x309000, 1);
        self.add(3, &[3, 15], 0x7b740, 0);
        self.add(3, &[3], 0x3d710, 0);
        self.payload(xor);
        self.store(1, false);
        self.broadcast(2, false);
        self.broadcast(10, false);
        // SPIR-V ballot returns a uvec4. Only word zero has lane bits.
        for stage in [3, 15, 15, 15] {
            self.store(stage, false);
        }
        for id in [1, 2] {
            // InverseBallot uses the local lane. BitExtract uses u1.w0.
            self.shift(5, 3, id, 0x309000, 1);
            self.store(5, false);
        }
        self.literal(13, 1);
        self.literal(9, (1 << SIZE) - 1);
        self.shift(6, 13, 1, 0x317000, 0); // EqMask
        self.add(7, &[6, 13], 0xbd600, 0); // LtMask
        self.add(8, &[7, 6], 0xbc600, 0); // LeMask
        // Reduce, inclusive scan and exclusive scan.
        for limit in [9, 8, 7] {
            self.fma(5, &[3, limit], 0x319000 | 3 << 6, 0);
            self.fma(5, &[5], 0x73c6d8, 0); // POPCOUNT.i32
            self.store(5, false);
        }
        // For an empty ballot both searches yield unspecified words.
        // Their values never feed an address, predicate or lane selector.
        self.ctz(5, 3);
        self.store(5, false);
        self.literal(11, 31);
        self.fma(5, &[3], 0x701fd0, 0);
        self.add(5, &[11, 5], 0xbd600, 0); // 31 - CLZ(mask)
        self.store(5, false);
        for stage in [6, 7, 8] {
            self.store(stage, false);
        }
        self.add(5, &[9, 7], 0xbd600, 0); // GeMask
        self.store(5, false);
        self.add(5, &[9, 8], 0xbd600, 0); // GtMask
        self.store(5, true);
    }
}
