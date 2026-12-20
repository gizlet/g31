//! Pure ALU runs use the common v7 tuple scheduler. Memory and barrier
//! clauses stand alone. r0..3 are temporaries, r4..7 are the staging
//! vector. Values live in r8..54. Never allocate into a preload register.
use super::{Error, Op, RESERVED, Space};
use crate::isa::{
    ADD_NOP, Alu, Bitwise, FMA_NOP, PREFETCH_PADDING, clause, extended, full_alu, full_ports,
};
use crate::isa::{GraphicsOp, schedule::general::compute::Window};

const NEXT: u128 = 3 << 11 | 1 << 16;
const WAIT: u128 = 1 << 24;
const STAGING: u128 = 1 << 17;
const LOAD: u128 = 5;
const STORE: u128 = 6;
const BARRIER: u128 = 8;
const MAX_BYTES: usize = 256 * 1024;

#[derive(Default)]
struct Binary {
    bytes: Vec<u8>,
    last: Option<usize>,
    cached: Option<(Space, usize)>,
    window: Window,
    start: usize,
}
impl Binary {
    fn flush(&mut self) {
        if self.window.len() >= 3 {
            if let Some(last) = self.window.pack(&mut self.bytes, self.start) {
                self.last = Some(last);
            }
        } else {
            self.window.clear();
        }
    }
    fn append<const N: usize>(&mut self, op: GraphicsOp, bytes: [u8; N]) -> Result<(), Error> {
        if self.window.len() == 0 {
            self.start = self.bytes.len();
        }
        if !self.window.try_append(op) {
            self.flush();
        }
        self.write(bytes)
    }
    fn push<const N: usize>(&mut self, bytes: [u8; N]) -> Result<(), Error> {
        self.flush();
        self.write(bytes)
    }
    fn write<const N: usize>(&mut self, bytes: [u8; N]) -> Result<(), Error> {
        if self.bytes.len() + N + PREFETCH_PADDING > MAX_BYTES {
            return Err(Error::InvalidJob);
        }
        let msg = (u16::from_le_bytes([bytes[14], bytes[15]]) >> 6) & 31;
        if let Some(i) = self.last {
            // The previous header advertises the next message, even when
            // the previous clause includes an extended constant quadword.
            let mut h = u128::from_le_bytes(self.bytes[i..i + 16].try_into().unwrap());
            h |= u128::from(msg) << 123;
            if msg == BARRIER as u16 {
                h |= 0x3f << 107;
            }
            self.bytes[i..i + 16].copy_from_slice(&h.to_le_bytes());
        }
        self.last = Some(self.bytes.len());
        self.bytes
            .try_reserve(N + PREFETCH_PADDING)
            .map_err(|_| Error::InvalidJob)?;
        self.bytes.extend_from_slice(&bytes);
        Ok(())
    }
    fn finish(mut self) -> Result<Vec<u8>, Error> {
        let last = self.last.ok_or(Error::InvalidJob)?;
        let h = &mut self.bytes[last..];
        let mut bits = u128::from_le_bytes(h[..].try_into().map_err(|_| Error::InvalidJob)?);
        if bits >> 118 != STORE {
            return Err(Error::InvalidJob);
        }
        bits &= !((NEXT | STAGING | WAIT) << 83);
        h.copy_from_slice(&bits.to_le_bytes());
        self.bytes.resize(self.bytes.len() + PREFETCH_PADDING, 0);
        Ok(self.bytes)
    }
    fn alu(&mut self, d: u8, op: Alu) -> Result<(), Error> {
        let inst = match op {
            Alu::Uniform(slot) => GraphicsOp::Push {
                dst: d,
                word: slot + 2,
            },
            _ => GraphicsOp::Arithmetic { dst: d, op },
        };
        self.append(inst, full_alu(d, op)?)
    }
    fn literal(&mut self, d: u8, value: u32) -> Result<(), Error> {
        let (r, _) = full_ports(d, &[], false)?;
        self.append(
            GraphicsOp::Literal {
                dst: d,
                bits: value,
            },
            extended(r, 0x70196c, ADD_NOP, NEXT, value.into()),
        )
    }
    fn mov(&mut self, d: u8, src: u8) -> Result<(), Error> {
        let (r, s) = full_ports(d, &[src], false)?;
        self.append(
            GraphicsOp::Move { dst: d, src },
            clause(r, 0x701968 | s, ADD_NOP, NEXT),
        )
    }
    fn local(&mut self, d: u8, y: bool) -> Result<(), Error> {
        let (r, s) = full_ports(d, &[55], false)?;
        let (op, n) = if y { (0x307118, 16) } else { (0x3190e0, 65535) };
        self.push(extended(r, op | s, ADD_NOP, NEXT, n))
    }
    fn add_base(&mut self, slot: u128) -> Result<(), Error> {
        let (r, s) = full_ports(0, &[0], true)?;
        self.push(clause(r | slot, FMA_NOP, 0xbc620 | s, NEXT))
    }
    // Binary long division by a constant. Compare the original unsigned
    // numerator before selecting a potentially wrapped subtraction. No
    // FP32 reciprocal or rounding dependency, including for u32::MAX.
    fn rem(&mut self, d: u8, x: u8, divisor: u32, max: u32) -> Result<(), Error> {
        if max < divisor {
            return self.mov(d, x);
        }
        if divisor.is_power_of_two() {
            let (r, s) = full_ports(d, &[x], false)?;
            return self.push(extended(
                r,
                0x3190e0 | s,
                ADD_NOP,
                NEXT,
                (divisor - 1).into(),
            ));
        }
        let mut src = x;
        for shift in (0..=(max / divisor).ilog2()).rev() {
            let n = u64::from(divisor << shift);
            let (r, s) = full_ports(1, &[src], true)?;
            self.push(extended(r, FMA_NOP, 0xbd620 | s, NEXT, n))?;
            let (r, s) = full_ports(d, &[src, 1, src], false)?;
            let op = 0x2e7000 | (s & 7) | 4 << 3 | (s & !7) << 3;
            self.push(extended(r, op, ADD_NOP, NEXT, n))?;
            src = d;
        }
        Ok(())
    }
    fn barrier(&mut self) -> Result<(), Error> {
        self.cached = None;
        // Drain slots 0..5 in the preceding header. BARRIER is issued in
        // slot 7, and the next clause must wait on that slot.
        self.push(clause(
            34 << 25,
            FMA_NOP,
            0xd7874,
            NEXT | 0x80 << 24 | 7 << 32 | BARRIER << 35,
        ))
    }
    fn vector(&mut self, space: Space, index: u8, store: bool) -> Result<(), Error> {
        let (r, s) = full_ports(0, &[index], false)?;
        self.push(extended(r, 0x317118 | s, ADD_NOP, NEXT, 4))?;
        let (ports, segment) = match space {
            Space::Storage => {
                self.add_base(0x80)?;
                (0x80, 0x68)
            }
            Space::Shared => (0, 0xa0),
        };
        let (op, dep) = if store {
            (0x61200, STAGING | STORE << 35)
        } else {
            (0x61000, LOAD << 35)
        };
        self.push(clause(
            ports | 32 << 25,
            FMA_NOP,
            op | segment,
            NEXT | 4 << 18 | WAIT | dep,
        ))
    }
    fn clear(&mut self, local: [u32; 2], shared: u32) -> Result<(), Error> {
        self.local(2, true)?;
        self.literal(1, local[0])?;
        self.alu(2, Alu::Mul(2, 1))?;
        self.local(1, false)?;
        self.alu(2, Alu::Add(2, 1))?;
        for i in 4..8 {
            self.literal(i, 0)?;
        }
        let lanes = local[0] * local[1];
        for stripe in 0..shared.div_ceil(lanes) {
            if stripe != 0 {
                self.literal(1, lanes)?;
                self.alu(2, Alu::Add(2, 1))?;
            }
            self.vector(Space::Shared, 2, true)?;
        }
        self.barrier()
    }
    fn image(&mut self, lanes: [u8; 4]) -> Result<(), Error> {
        self.literal(4, 0)?;
        self.literal(1, 1f32.to_bits())?;
        self.literal(2, 255f32.to_bits())?;
        self.literal(3, 0)?;
        for lane in lanes.into_iter().rev() {
            self.alu(0, Alu::FMax(lane, 3))?;
            self.alu(0, Alu::FMin(0, 1))?;
            self.alu(0, Alu::FMul(0, 2))?;
            let (r, s) = full_ports(0, &[0], true)?;
            self.push(clause(r, FMA_NOP, 0x3c988 | s, NEXT))?; // F32_TO_U32.rte
            let (r, s) = full_ports(4, &[4, 0], false)?;
            self.push(extended(r, 0x317000 | s | 4 << 6, ADD_NOP, NEXT, 8))?;
        }
        self.alu(0, Alu::Uniform(2))?;
        self.alu(0, Alu::Mul(0, 61))?;
        let (r, s) = full_ports(1, &[60], false)?;
        self.push(extended(r, 0x317118 | s, ADD_NOP, NEXT, 2))?;
        self.alu(0, Alu::Add(0, 1))?;
        self.add_base(0x81)?;
        self.push(clause(
            0x81 | 32 << 25,
            FMA_NOP,
            0x62c68,
            4 << 18 | STORE << 35,
        ))
    }
}

pub(super) fn compile(
    local: [u32; 2],
    shared: u32,
    ops: &[Op],
    last: &[usize],
    short: bool,
) -> Result<Vec<u8>, Error> {
    use Op::*;
    let mut b = Binary::default();
    if shared != 0 {
        b.clear(local, shared)?;
    }
    let mut regs = vec![0; ops.len()];
    let mut free = (1u64 << 55) - 256;
    let mut bounds = Vec::with_capacity(ops.len());
    let mut memory = false;
    for (i, &op) in ops.iter().enumerate() {
        bounds.push(op.bound(&bounds, local.map(|n| n * 65535), local));
        if !op.effect() && last[i] == 0 {
            continue;
        }
        // A compiler-generated barrier on entry cannot observe any user
        // memory effects yet. The cooperative clear already has its own.
        if op == Barrier && !memory {
            continue;
        }
        memory |= matches!(op, Load(..) | Store(..));
        if matches!(op, X | Y) {
            regs[i] = if op == X { 60 } else { 61 };
            continue;
        }
        let dst = if op.effect() {
            0
        } else {
            if free == 0 {
                return Err(Error::InvalidRegister);
            }
            let reg = free.trailing_zeros() as u8;
            free &= !(1u64 << reg);
            regs[i] = reg;
            reg
        };
        let r = |x: usize| regs[x];
        match op {
            X | Y => unreachable!(),
            LocalX | LocalY => b.local(dst, op == LocalY)?,
            Literal(n) => b.literal(dst, n)?,
            Input(slot) => b.alu(dst, Alu::Uniform(RESERVED as u8 + slot))?,
            Add(x, y) => b.alu(dst, Alu::Add(r(x), r(y)))?,
            Sub(x, y) => b.alu(dst, Alu::Sub(r(x), r(y)))?,
            Mul(x, y) => b.alu(dst, Alu::Mul(r(x), r(y)))?,
            Xor(x, y) | And(x, y) | Or(x, y) => {
                let kind = match op {
                    Xor(..) => Bitwise::Xor,
                    And(..) => Bitwise::And,
                    _ => Bitwise::Or,
                };
                b.alu(
                    dst,
                    Alu::Bitwise {
                        left: r(x),
                        right: r(y),
                        op: kind,
                    },
                )?;
            }
            Rem(x, d) => {
                let upper = if short && !d.is_power_of_two() {
                    bounds[x].min(d.saturating_add(d - 1))
                } else {
                    bounds[x]
                };
                b.rem(dst, r(x), d, upper)?;
            }
            ToFloat(x) => b.alu(
                dst,
                Alu::IntegerToFloat {
                    src: r(x),
                    signed: false,
                },
            )?,
            FAdd(x, y) => b.alu(dst, Alu::FAdd(r(x), r(y)))?,
            FSub(x, y) => b.alu(dst, Alu::FSub(r(x), r(y)))?,
            FMul(x, y) => b.alu(dst, Alu::FMul(r(x), r(y)))?,
            Fma(x, y, z) => b.alu(dst, Alu::Fma(r(x), r(y), r(z)))?,
            FMin(x, y) => b.alu(dst, Alu::FMin(r(x), r(y)))?,
            FMax(x, y) => b.alu(dst, Alu::FMax(r(x), r(y)))?,
            Load(space, index, lane) => {
                if b.cached != Some((space, index)) {
                    b.vector(space, r(index), false)?;
                    b.cached = Some((space, index));
                }
                b.mov(dst, 4 + lane)?;
            }
            Store(space, index, v) => {
                // A just-loaded vector may already occupy all four staging
                // registers in the right order. Swizzles still copy lanes.
                let pass = b.cached.is_some_and(|(src, idx)| {
                    v.iter()
                        .enumerate()
                        .all(|(i, &id)| ops[id] == Load(src, idx, i as u8))
                });
                b.cached = None;
                if !pass {
                    for (i, lane) in v.into_iter().enumerate() {
                        b.mov(4 + i as u8, r(lane))?;
                    }
                }
                b.vector(space, r(index), true)?;
            }
            Image(v) => b.image(v.map(r))?,
            Barrier => b.barrier()?,
        }
        for id in op.inputs() {
            if last[id] == i && regs[id] < 55 {
                free |= 1u64 << regs[id];
            }
        }
    }
    b.finish()
}
