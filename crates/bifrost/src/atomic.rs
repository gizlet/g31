//! Global 32-bit integer atomic reduction on a shared SSBO word.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, full_ports},
};

mod guarded;
pub use guarded::Guarded;

const NEXT: u128 = 3 << 11 | 1 << 16;
const STORE: u128 = 6;
const ATOMIC: u128 = 7;
const WAIT: u128 = 1 << 24;
const STAGING_BARRIER: u128 = 1 << 17;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operation {
    Add,
    /// Unsigned comparison.
    Min,
    /// Unsigned comparison.
    Max,
    And,
    Or,
    Xor,
    Exchange,
    CompSwap,
    SignedMin,
    SignedMax,
}

impl Operation {
    /// What this leaves in memory, given the old word and the operand.
    /// `CompSwap` has a second operand and is not among these.
    pub fn of(self, old: u32, operand: u32) -> u32 {
        let signed = |f: fn(i32, i32) -> i32| f(old as i32, operand as i32) as u32;
        match self {
            Self::Add => old.wrapping_add(operand),
            Self::Min => old.min(operand),
            Self::Max => old.max(operand),
            Self::And => old & operand,
            Self::Or => old | operand,
            Self::Xor => old ^ operand,
            Self::Exchange | Self::CompSwap => operand,
            Self::SignedMin => signed(i32::min),
            Self::SignedMax => signed(i32::max),
        }
    }
    // Mesa v7 ISA.xml. Computational atomics and their matching
    // ATOM_POST.i32 share this four-bit opcode. Unsigned min/max are
    // distinct from ASMIN/ASMAX. Exchanges have dedicated ADD messages.
    pub(crate) fn computational(self) -> Option<u32> {
        Some(match self {
            Self::Add => 2,
            Self::SignedMin => 8,
            Self::SignedMax => 9,
            Self::Min => 10,
            Self::Max => 11,
            Self::And => 12,
            Self::Or => 13,
            Self::Xor => 14,
            Self::Exchange | Self::CompSwap => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Program {
    pub op: Operation,
    /// Raw operand bits, or the replacement word for CompSwap.
    pub step: u32,
    /// Only CompSwap accepts a nonzero comparison word.
    pub compare: u32,
    /// Store the original value at value[1 + gl_GlobalInvocationID.x].
    pub return_values: bool,
}

impl Program {
    pub fn output_bytes(self, grid: Dispatch1D) -> u64 {
        4 + if self.return_values {
            grid.output_bytes()
        } else {
            0
        }
    }
    pub(crate) fn body_quads(self) -> usize {
        let mut quads = 2 + usize::from(self.op == Operation::CompSwap);
        if self.return_values {
            quads += 1 + usize::from(self.op.computational().is_some());
        }
        quads
    }
    fn size(self) -> usize {
        let prefix = if self.return_values { 4 } else { 1 };
        (prefix + self.body_quads()) * 16 + PREFETCH_PADDING
    }

    pub fn job(
        self,
        job_gpu: u64,
        code_gpu: u64,
        grid: Dispatch1D,
        base: u64,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.template(job_gpu, code_gpu, Some(grid), base)
    }

    /// None is reserved for an indirect plan whose only valid selection
    /// is NULL. Its counter is real but no old-value stores can execute.
    pub(crate) fn template(
        self,
        job: u64,
        code: u64,
        grid: Option<Dispatch1D>,
        base: u64,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if self.op != Operation::CompSwap && self.compare != 0 {
            return Err(Error::InvalidUniform);
        }
        let bytes = grid.map_or(4, |g| self.output_bytes(g));
        let mut j = checked_record(
            job,
            code,
            self.size() as u64,
            base,
            &[self.step, self.compare, 4, 2],
            bytes,
        )?;
        if let Some(g) = grid {
            g.apply(&mut j);
        }
        Ok(j)
    }

    pub fn code(self) -> Vec<u8> {
        self.encode(false)
    }

    fn encode(self, guarded: bool) -> Vec<u8> {
        let bytes = self.size() + if guarded { guarded::EXTRA } else { 0 };
        let mut code = Vec::with_capacity(bytes);
        // r0 is the shared word address u0.w0, never indexed. All live
        // addresses are verified to fit the low 32 bits by checked_record.
        let (r, _) = full_ports(0, &[], false).unwrap();
        code.extend(clause(r | 0x80, 0x70196c, ADD_NOP, NEXT));
        if self.return_values {
            // r1 = base + (global_x << 2) + 4. Keep it independent of
            // r2:r3, the atomic staging pair.
            let (r, s) = full_ports(1, &[60], false).unwrap();
            code.extend(clause(
                r | 0x82,
                0x317000 | s | 3 << 3 | 5 << 6,
                ADD_NOP,
                NEXT,
            ));
            let (r, s) = full_ports(1, &[1, 0], true).unwrap();
            code.extend(clause(r, FMA_NOP, 0xbc600 | s, NEXT));
            let (r, s) = full_ports(1, &[1], true).unwrap();
            code.extend(clause(r | 0x82, FMA_NOP, 0xbc620 | s, NEXT));
        }
        if guarded {
            guarded::select(&mut code);
        }
        self.append(&mut code, 0, 1);
        code.extend([0; PREFETCH_PADDING]);
        debug_assert_eq!(code.len(), bytes);
        code
    }

    /// The caller supplies r0 = atomic address, r1 = optional old-value
    /// destination, and u0.w1 = the zero high half of that destination.
    /// Only the address and operand FAU pairs differ between an SSBO and
    /// a fixed image texel.
    pub(crate) fn append(self, code: &mut Vec<u8>, address_pair: u8, operand_pair: u8) {
        let address = u128::from(0x80 + address_pair);
        let operands = u128::from(0x80 + operand_pair);
        // ACMPXCHG stages replacement then comparison (the opposite
        // order to GLSL). Every other operation only consumes r2.
        let pair = self.op == Operation::CompSwap;
        let (r, _) = full_ports(2, &[], false).unwrap();
        code.extend(clause(
            r | operands,
            0x70196c,
            ADD_NOP,
            if pair { NEXT } else { NEXT | ATOMIC << 40 },
        ));
        if pair {
            let (r, _) = full_ports(3, &[], false).unwrap();
            code.extend(clause(r | operands, 0x70196d, ADD_NOP, NEXT | ATOMIC << 40));
        }
        let mut header = ATOMIC << 35 | 2 << 18;
        if self.return_values {
            header |= NEXT | WAIT | STAGING_BARRIER;
        }
        let old = if let Some(op) = self.op.computational() {
            // Both pipes read r0, the VA high half and r2. Wait on
            // slot zero before folding the coalesced result in r2:r3.
            let ports = (8 << 31) | (2 << 25) | address;
            let selectors = 5 << 3 | 1 << 6;
            let form = if self.return_values {
                0x2f6000
            } else {
                0x2f4000
            };
            code.extend(clause(
                ports,
                form | op << 9 | selectors,
                0xd7400 | selectors,
                header,
            ));
            if self.return_values {
                let (r, s) = full_ports(4, &[2, 3], false).unwrap();
                code.extend(clause(
                    r,
                    0x6ee400 | op << 6 | s,
                    ADD_NOP,
                    NEXT | STORE << 40,
                ));
            }
            4
        } else {
            // Unlike ATOM_C_RETURN, AXCHG and ACMPXCHG already return
            // the old value in the first staging word.
            if self.return_values {
                header |= STORE << 40;
            }
            let op = if pair { 0x644c0 } else { 0x640c0 };
            code.extend(clause((32 << 25) | address, FMA_NOP, op | 5 << 3, header));
            2
        };
        if self.return_values {
            code.extend(clause(
                (32 << 25) | (1 << 20) | 0x80,
                FMA_NOP,
                0x62c68,
                STORE << 35 | old << 18,
            ));
        }
    }
}
