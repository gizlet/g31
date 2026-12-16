//! Four v7 compute steps over independent 16-byte records.
//! The submitter orders the two jobs on each side of the visibility
//! dependency. Atomic messages operate only on the second word.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{self, ADD_NOP, FMA_NOP, clause, extended, full_ports},
    robust::{GUARD_BYTES, Plan},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Step {
    /// data[x] = x * factor + bias, with wrapping u32 arithmetic.
    Payload = 1,
    /// atomicAdd(flag[x], ticket), discarding the old value.
    Release = 2,
    /// seen[x] = atomicAdd(flag[x], 0).
    Acquire = 3,
    /// observed[x] = data[x].
    Observe = 4,
}

const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u128 = 5;
const STORE: u128 = 6;
const ATOMIC: u128 = 7;
const WAIT: u128 = 1 << 24;
const STAGING_BARRIER: u128 = 1 << 17;

// A global one-word transfer with the low address in r0/r1 and the
// high half in u0.w1. Job construction validates the complete extent.
fn memory(low: u8, stage: u8, store: bool, next: u128) -> [u8; 16] {
    let ports = (32 << 25) | (u128::from(low) << 20) | 0x80;
    let frame = u128::from(stage) << 18;
    if store {
        clause(ports, FMA_NOP, 0x62c68, frame | (STORE << 35))
    } else {
        clause(
            ports,
            FMA_NOP,
            0x60c68,
            frame | NEXT | WAIT | (LOAD << 35) | (next << 40),
        )
    }
}

fn field(dst: u8, offset: u64, next: u128) -> [u8; 32] {
    let (r, s) = full_ports(dst, &[0], true).unwrap();
    extended(r, FMA_NOP, 0xbc620 | s, NEXT | (next << 40), offset)
}

impl Step {
    fn size(self) -> usize {
        let quads = match self {
            Self::Payload => 6,
            Self::Release | Self::Observe => 7,
            Self::Acquire => 11,
        };
        quads * 16 + isa::PREFETCH_PADDING
    }

    /// JS1 command with u0 = record base, u1 = factor and bias,
    /// u2.w0 = ticket. All steps retain the same argument layout.
    pub fn job(
        self,
        job_gpu: u64,
        code_gpu: u64,
        grid: Dispatch1D,
        base: u64,
        params: [u32; 3],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        let mut job = checked_record(
            job_gpu,
            code_gpu,
            self.size() as u64,
            base,
            &params,
            grid.output_bytes() * 4,
        )?;
        grid.apply(&mut job);
        Ok(job)
    }

    pub fn code(self) -> Vec<u8> {
        self.emit(None)
    }
    fn robust_size(self) -> usize {
        self.size()
            + GUARD_BYTES
                * if matches!(self, Self::Observe | Self::Acquire) {
                    2
                } else {
                    1
                }
    }
    pub fn robust_job(
        self,
        job: u64,
        code: u64,
        base: u64,
        plan: Plan,
        params: [u32; 3],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        plan.require(16)?;
        plan.job(job, code, base, self.robust_size(), &params)
    }
    pub fn robust_code(self, plan: Plan) -> Result<Vec<u8>, Error> {
        plan.require(16)?;
        Ok(self.emit(Some(plan)))
    }
    fn emit(self, plan: Option<Plan>) -> Vec<u8> {
        let size = if plan.is_some() {
            self.robust_size()
        } else {
            self.size()
        };
        let mut code = Vec::with_capacity(size);
        // A guard occupies the slot before a message. Each independently
        // computed address must be protected, including the atomic target.
        let next = |msg| if plan.is_some() { 0 } else { msg };
        let guard = |bytes: &mut Vec<u8>, addr, k, msg: u128| {
            if let Some(p) = plan {
                p.guard(bytes, addr, 12, k, msg as u8);
            }
        };
        // r0 = u0.w0 + (r60 << 4) selects the current invocation's row.
        let (r, s) = full_ports(0, &[60], false).unwrap();
        code.extend(extended(
            r,
            0x317000 | s | (3 << 3) | (4 << 6),
            ADD_NOP,
            NEXT,
            4,
        ));
        let (r, s) = full_ports(0, &[0], true).unwrap();
        code.extend(clause(r | 0x80, FMA_NOP, 0xbc620 | s, NEXT));
        match self {
            Self::Payload => {
                let (r, s) = full_ports(1, &[60], false).unwrap();
                code.extend(clause(r | 0x81, 0x73c0c0 | s | (4 << 3), ADD_NOP, NEXT));
                let (r, s) = full_ports(1, &[1], true).unwrap();
                code.extend(clause(
                    r | 0x81,
                    FMA_NOP,
                    0xbc600 | s | (5 << 3),
                    NEXT | (next(STORE) << 40),
                ));
                guard(&mut code, 0, 0, STORE);
                code.extend(memory(0, 1, true, 0));
            }
            Self::Release | Self::Acquire => {
                let ret = self == Self::Acquire;
                if ret {
                    code.extend(field(1, 12, 0));
                }
                code.extend(field(0, 4, 0));
                // r2 supplies either the original ticket or literal zero.
                let (r, _) = full_ports(2, &[], false).unwrap();
                let (pair, mov) = if ret { (0, 0x70196b) } else { (0x82, 0x70196c) };
                code.extend(clause(r | pair, mov, ADD_NOP, NEXT | (next(ATOMIC) << 40)));
                guard(&mut code, 0, 4, ATOMIC);
                // v7 computational atomics issue on both pipes of a
                // single tuple. Match the operands of ATOM_C[RETURN]
                // and ATOM_CX: r0, u0.w1 and r2 (also the staging base).
                let ports = (8 << 31) | (2 << 25) | 0x80;
                let selectors = (5 << 3) | (1 << 6);
                let op = if ret { 0x2f6400 } else { 0x2f4400 };
                let mut header = (ATOMIC << 35) | (2 << 18);
                if ret {
                    header |= NEXT | WAIT | STAGING_BARRIER;
                }
                code.extend(clause(ports, op | selectors, 0xd7400 | selectors, header));
                if ret {
                    // A 32-bit returning atomic writes a coalesced pair.
                    // Wait on slot zero before ATOM_POST.i32.aadd folds
                    // both words to obtain this lane's old value in r4.
                    let (r, s) = full_ports(4, &[2, 3], false).unwrap();
                    code.extend(clause(r, 0x6ee480 | s, ADD_NOP, NEXT | (next(STORE) << 40)));
                    guard(&mut code, 1, 12, STORE);
                    code.extend(memory(1, 4, true, 0));
                }
            }
            Self::Observe => {
                code.extend(field(1, 8, next(LOAD)));
                guard(&mut code, 0, 0, LOAD);
                code.extend(memory(0, 2, false, next(STORE)));
                guard(&mut code, 1, 8, STORE);
                code.extend(memory(1, 2, true, 0));
            }
        }
        debug_assert_eq!(code.len() + isa::PREFETCH_PADDING, size);
        code.extend([0; isa::PREFETCH_PADDING]);
        code
    }
}
