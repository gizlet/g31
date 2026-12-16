//! One-tuple compute clauses for sequential SSBO writes on v7. Callers
//! use fixed register assignments, reserve r0 and an increment register,
//! and preload global X in r60. u0 holds the output VA.
use super::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, extended, full_ports};
use crate::robust::{GUARD_BYTES, Plan};

const NEXT: u128 = 3 << 11 | 1 << 16;
pub(crate) struct Record {
    bytes: Vec<u8>,
    header: usize,
    code_bytes: usize,
    plan: Option<Plan>,
    field: u64,
    increment: u8,
}

impl Record {
    pub(crate) fn new(stride: u64, code_bytes: usize, plan: Option<Plan>, increment: u8) -> Self {
        debug_assert!(stride.is_power_of_two());
        let mut b = Self {
            bytes: Vec::with_capacity(code_bytes + usize::from(plan.is_some()) * 2 * GUARD_BYTES),
            header: 0,
            code_bytes,
            plan,
            field: 0,
            increment,
        };
        // r0 advances through the row at u0 + global X * stride. The
        // guarded path selects scratch before dereferencing a wrapped VA.
        b.immediate(0, &[60], 0x317000 | 3 << 3 | 4 << 6, stride.ilog2());
        b.add(0, &[0], 0xbc620, 0x80);
        b.literal(increment, 4);
        b
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.bytes.extend([0; PREFETCH_PADDING]);
        debug_assert_eq!(self.bytes.len(), self.code_bytes);
        self.bytes
    }

    fn emit<const N: usize>(&mut self, bytes: [u8; N]) {
        self.header = self.bytes.len();
        self.bytes.extend(bytes);
    }
    pub(crate) fn fma(&mut self, dst: u8, src: &[u8], op: u32, fau: u8) {
        let (p, s) = full_ports(dst, src, false).unwrap();
        self.emit(clause(p | u128::from(fau), op | s, ADD_NOP, NEXT));
    }
    pub(crate) fn add(&mut self, dst: u8, src: &[u8], op: u32, fau: u8) {
        let (p, s) = full_ports(dst, src, true).unwrap();
        self.emit(clause(p | u128::from(fau), FMA_NOP, op | s, NEXT));
    }
    pub(crate) fn immediate(&mut self, dst: u8, src: &[u8], op: u32, value: u32) {
        self.immediate_pair(dst, src, op, value.into())
    }
    pub(crate) fn immediate_pair(&mut self, dst: u8, src: &[u8], op: u32, value: u64) {
        let (p, s) = full_ports(dst, src, false).unwrap();
        self.emit(extended(p, op | s, ADD_NOP, NEXT, value));
    }
    pub(crate) fn literal(&mut self, dst: u8, value: u32) {
        self.immediate(dst, &[], 0x70196c, value);
    }
    pub(crate) fn parameter(&mut self, dst: u8, index: u32) {
        self.fma(dst, &[], 0x70196c | (index & 1), 0x81 + (index / 2) as u8);
    }
    pub(crate) fn shift(&mut self, dst: u8, x: u8, n: u8, op: u32, immediate: u32) {
        let (p, s) = full_ports(dst, &[x, n], false).unwrap();
        // Shift x by the low byte of n. The second operand is EC0.lo.
        let instr = op | (s & 7) | 4 << 3 | (s >> 3) << 6;
        self.emit(extended(p, instr, ADD_NOP, NEXT, immediate.into()));
    }
    pub(crate) fn store(&mut self, stage: u8, last: bool) {
        // Announce STORE in the preceding header, skipping its EC0 if any.
        if let Some(plan) = self.plan
            && plan.select(self.field)
        {
            plan.guard(&mut self.bytes, 0, 12, self.field, 6);
            self.code_bytes += GUARD_BYTES;
        } else {
            self.bytes[self.header + 15] |= 6 << 3;
        }
        self.field += 4;
        let mut header = (6 << 35) | (u128::from(stage) << 18);
        if !last {
            // Wait on slot zero and protect staged data before reuse.
            header |= NEXT | 1 << 17 | 1 << 24;
        }
        self.emit(clause(32 << 25 | 0x80, FMA_NOP, 0x62c68, header));
        if !last {
            self.add(0, &[0, self.increment], 0xbc600, 0);
        }
    }
}
