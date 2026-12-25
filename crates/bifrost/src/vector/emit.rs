//! Pure ALU runs use the common v7 tuple scheduler. Memory and barrier
//! clauses stand alone. r0..3 are temporaries, r4..7 are a fallback
//! staging vector (or a 5th narrow async quad when no later memory op can
//! touch r4..7 during its live range). Allocator prefers the 32-register
//! split file (r8..15, r48..54, r56..59, r62..63) before spilling into
//! r16..47, keeping preloaded IDs (r55, r60..61) intact.
use super::{Error, Op, Program, RESERVED, Space};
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

// Bifrost v7 32-register split file (r0..15 | r48..63), excluding r0..7
// scratch/staging and preloaded IDs (r55 local XY, r60..61 global XY).
const NARROW_SCALAR_MASK: u64 = (0x7u64 << 52) | (0x3u64 << 62);
const NARROW_QUADS: [u8; 4] = [56, 48, 12, 8];
const NARROW_WORK_MASK: u64 =
    0x0000_0000_0000_ff00 | 0x007f_0000_0000_0000 | 0x0f00_0000_0000_0000 | 0xc000_0000_0000_0000;
const WIDE_WORK_MASK: u64 = 0x0000_ffff_ffff_0000;
const ALL_WORK_MASK: u64 = NARROW_WORK_MASK | WIDE_WORK_MASK;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VectorMode {
    Store,
    SyncLoad,
    AsyncLoad,
}

#[derive(Default)]
struct Binary {
    bytes: Vec<u8>,
    last: Option<usize>,
    cached: Option<(Space, usize)>,
    // Each scoreboard slot tracks all four async destination registers,
    // including unused lanes which a later instruction may overwrite.
    pending: [u64; 6],
    window: Window,
    start: usize,
    window_clauses: usize,
    live: u64,
}
impl Binary {
    fn flush(&mut self) {
        if self.window.len() >= 2 {
            if let Some(last) =
                self.window
                    .pack(&mut self.bytes, self.start, self.live, self.window_clauses)
            {
                self.last = Some(last);
            }
        } else {
            self.window.clear();
        }
        self.window_clauses = 0;
    }
    fn append_with<const N: usize>(
        &mut self,
        bytes: [u8; N],
        f: impl FnOnce(&mut Window) -> bool,
    ) -> Result<(), Error> {
        if self.window.len() == 0 {
            self.start = self.bytes.len();
            self.window_clauses = 0;
        }
        if f(&mut self.window) {
            self.window_clauses += 1;
        } else {
            self.flush();
        }
        self.write(bytes)
    }
    fn append<const N: usize>(&mut self, op: GraphicsOp, bytes: [u8; N]) -> Result<(), Error> {
        self.append_with(bytes, |w| w.try_append(op))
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
    fn bitwise_imm(&mut self, d: u8, src: u8, op: Bitwise, imm: u32) -> Result<(), Error> {
        let (r, s) = full_ports(d, &[src], false)?;
        let raw = match op {
            Bitwise::Shl => 0x317118,
            Bitwise::Shr => 0x307118,
            Bitwise::And => 0x3190e0,
            _ => return Err(Error::InvalidJob),
        };
        self.append_with(extended(r, raw | s, ADD_NOP, NEXT, imm.into()), |w| {
            w.try_append_bitwise_imm(d, src, op, imm)
        })
    }
    fn local(&mut self, d: u8, y: bool) -> Result<(), Error> {
        if y {
            self.bitwise_imm(d, 55, Bitwise::Shr, 16)
        } else {
            self.bitwise_imm(d, 55, Bitwise::And, 65535)
        }
    }
    fn add_base(&mut self, slot: u128) -> Result<(), Error> {
        let (r, s) = full_ports(0, &[0], true)?;
        let word = ((slot - 0x80) * 2) as u8;
        self.append_with(clause(r | slot, FMA_NOP, 0xbc620 | s, NEXT), |w| {
            w.try_append_add_push(0, 0, word)
        })
    }
    // Binary long division by a constant. Compare the original unsigned
    // numerator before selecting a potentially wrapped subtraction. No
    // FP32 reciprocal or rounding dependency, including for u32::MAX.
    fn rem(&mut self, d: u8, x: u8, divisor: u32, max: u32) -> Result<(), Error> {
        if max < divisor {
            return self.mov(d, x);
        }
        if divisor.is_power_of_two() {
            return self.bitwise_imm(d, x, Bitwise::And, divisor - 1);
        }
        let mut src = x;
        for shift in (0..=(max / divisor).ilog2()).rev() {
            let n = divisor << shift;
            let n64 = u64::from(n);
            let (r_sub, s_sub) = full_ports(1, &[src], true)?;
            let isub = extended(r_sub, FMA_NOP, 0xbd620 | s_sub, NEXT, n64);
            let (r_sel, s_sel) = full_ports(d, &[src, 1, src], false)?;
            let op = 0x2e7000 | (s_sel & 7) | 4 << 3 | (s_sel & !7) << 3;
            let csel = extended(r_sel, op, ADD_NOP, NEXT, n64);
            if self.window.len() == 0 {
                self.start = self.bytes.len();
                self.window_clauses = 0;
            }
            let mut added = self.window.try_append_rem_step(d, src, n);
            if !added {
                self.flush();
                self.start = self.bytes.len();
                self.window_clauses = 0;
                added = self.window.try_append_rem_step(d, src, n);
            }
            if added {
                self.window_clauses += 2;
            }
            self.write(isub)?;
            self.write(csel)?;
            src = d;
        }
        Ok(())
    }
    fn wait_for(&mut self, mask: u64) -> Result<(), Error> {
        let mut wait = 0u8;
        for (slot, writes) in self.pending.iter_mut().enumerate() {
            if *writes & mask != 0 {
                *writes = 0;
                wait |= 1 << slot;
            }
        }
        if wait != 0 {
            // The preceding header carries the wait. Seal the ALU run so
            // the scheduler cannot hoist a dependent use past this edge.
            self.flush();
            let at = self.last.ok_or(Error::InvalidJob)?;
            let mut bits = u128::from_le_bytes(self.bytes[at..at + 16].try_into().unwrap());
            bits |= u128::from(wait) << 107;
            self.bytes[at..at + 16].copy_from_slice(&bits.to_le_bytes());
        }
        Ok(())
    }
    fn barrier(&mut self) -> Result<(), Error> {
        self.cached = None;
        self.pending = [0; 6];
        // Drain slots 0..5 in the preceding header. BARRIER is issued in
        // slot 7, and the next clause must wait on that slot.
        self.push(clause(
            34 << 25,
            FMA_NOP,
            0xd7874,
            NEXT | 0x80 << 24 | 7 << 32 | BARRIER << 35,
        ))
    }
    fn vector(
        &mut self,
        space: Space,
        index: u8,
        mode: VectorMode,
        stage: u8,
        index_dies: bool,
    ) -> Result<(), Error> {
        if mode != VectorMode::AsyncLoad || !self.pending.contains(&0) {
            // Preserve memory ordering at every store, even if the value
            // and address are independent of an earlier load. A fallback
            // load uses slot zero and consumes its staging words at once.
            self.wait_for(u64::MAX)?;
        } else {
            self.wait_for((15u64 << stage) | (1u64 << index))?;
        }
        let prev_live = self.live;
        self.live |= (1u64 << 0)
            | if mode == VectorMode::Store {
                15u64 << stage
            } else {
                0
            };
        self.bitwise_imm(0, index, Bitwise::Shl, 4)?;
        let (ports, segment) = match space {
            Space::Storage => {
                self.add_base(0x80)?;
                (0x80, 0x68)
            }
            Space::Shared => (0, 0xa0),
        };
        if index_dies {
            self.live &= !(1u64 << index);
            if mode == VectorMode::Store {
                self.live |= 15u64 << stage;
            }
        }
        let (op, dep) = match mode {
            VectorMode::Store => (0x61200, STAGING | WAIT | STORE << 35),
            VectorMode::SyncLoad => (0x61000, WAIT | LOAD << 35),
            VectorMode::AsyncLoad => {
                let slot = self
                    .pending
                    .iter()
                    .position(|&m| m == 0)
                    .ok_or(Error::InvalidJob)?;
                self.pending[slot] = 15u64 << stage;
                (0x61000, (slot as u128) << 32 | LOAD << 35)
            }
        };
        let res = self.push(clause(
            ports | 32 << 25,
            FMA_NOP,
            op | segment,
            NEXT | u128::from(stage) << 18 | dep,
        ));
        self.live = prev_live;
        res
    }
    fn clear(&mut self, local: [u32; 2], shared: u32) -> Result<(), Error> {
        self.live = 0xff;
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
            self.vector(Space::Shared, 2, VectorMode::Store, 4, false)?;
        }
        let res = self.barrier();
        self.live = 0;
        res
    }
    fn image(&mut self, lanes: [u8; 4], clamped: [bool; 4]) -> Result<(), Error> {
        self.live = lanes.into_iter().fold(0u64, |m, r| m | (1u64 << r));
        self.flush();
        let start = self.bytes.len();
        self.live = 0xff | lanes.into_iter().fold(0u64, |m, r| m | (1u64 << r));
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
        // Keep the complete scalar packing sequence if a register or
        // constant-port constraint prevents packing all four components.
        if let Some(last) = Window::rgba8(lanes, clamped).pack(&mut self.bytes, start, 1 << 4, 24) {
            self.last = Some(last);
        }
        self.live = (1 << 0) | (1 << 4);
        self.alu(0, Alu::Uniform(2))?;
        self.alu(0, Alu::Mul(0, 61))?;
        self.bitwise_imm(1, 60, Bitwise::Shl, 2)?;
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

// UNORM conversion already clamps to [0,1]. Only remove this second
// clamp for finite in-range literals or the exact same ordered clamp.
fn unit_interval(ops: &[Op], id: usize) -> bool {
    match ops[id] {
        Op::Literal(x) => (0.0..=1.0).contains(&f32::from_bits(x)),
        Op::FMin(x, hi) if ops[hi] == Op::Literal(1f32.to_bits()) => {
            matches!(ops[x],Op::FMax(_,lo) if ops[lo]==Op::Literal(0))
        }
        _ => false,
    }
}

fn alloc_scalar(free: u64, pending: u64) -> Option<u8> {
    // Avoid in-flight async load destinations (including unused lanes of
    // pending quads) whenever any non-pending register is available, so scalar
    // temps never force premature scoreboard waits.
    let quiet = free & !pending;
    let non_quad = quiet & NARROW_SCALAR_MASK;
    if non_quad != 0 {
        return Some(non_quad.trailing_zeros() as u8);
    }
    for base in NARROW_QUADS {
        let all_lanes = (free >> base) & 15;
        let quiet_lanes = (quiet >> base) & 15;
        if quiet_lanes != 0 && all_lanes != 15 {
            return Some(base + quiet_lanes.trailing_zeros() as u8);
        }
    }
    let narrow_quiet = quiet & NARROW_WORK_MASK;
    if narrow_quiet != 0 {
        return Some(narrow_quiet.trailing_zeros() as u8);
    }
    let wide_quiet = quiet & WIDE_WORK_MASK;
    if wide_quiet != 0 {
        return Some(wide_quiet.trailing_zeros() as u8);
    }
    let narrow = free & NARROW_WORK_MASK;
    if narrow != 0 {
        return Some(narrow.trailing_zeros() as u8);
    }
    let wide = free & WIDE_WORK_MASK;
    (wide != 0).then(|| wide.trailing_zeros() as u8)
}

fn alloc_quad(free: u64, stage4_busy: u8, ops: &[Op], i: usize, end: usize) -> Option<u8> {
    if let Some(&base) = NARROW_QUADS.iter().find(|&&r| (free >> r) & 15 == 15) {
        return Some(base);
    }
    if stage4_busy == 0
        && end >= i + 4
        && ops[i + 4..=end]
            .iter()
            .all(|o| !matches!(o, Op::Load(..) | Op::Store(..) | Op::Image(..)))
    {
        return Some(4);
    }
    (16u8..=44)
        .rev()
        .step_by(4)
        .find(|&r| (free >> r) & 15 == 15)
}

fn live_user(free: u64, stage4_busy: u8) -> u64 {
    (ALL_WORK_MASK & !free) | (u64::from(stage4_busy) << 4)
}

fn release_reg(reg: u8, free: &mut u64, stage4_busy: &mut u8) {
    let bit = 1u64 << reg;
    if (bit & ALL_WORK_MASK) != 0 {
        *free |= bit;
    } else if (4..8).contains(&reg) {
        *stage4_busy &= !(1 << (reg - 4));
    }
}

pub(super) fn compile(
    local: [u32; 2],
    shared: u32,
    ops: &[Op],
    last: &[usize],
    short: bool,
) -> Result<Program, Error> {
    use Op::*;
    let mut b = Binary::default();
    if shared != 0 {
        b.clear(local, shared)?;
    }
    let mut regs = vec![0; ops.len()];
    let mut free = ALL_WORK_MASK;
    let mut stage4_busy = 0u8;
    let mut used_wide = false;
    let mut bounds = Vec::with_capacity(ops.len());
    let mut memory = false;
    for (i, &op) in ops.iter().enumerate() {
        bounds.push(op.bound(&bounds, local.map(|n| n * 65535), local));
        b.live = live_user(free, stage4_busy);
        // Consecutive lanes of one vector load can go straight to a free
        // aligned quad. Prefer narrow quads (r56..59, r48..51, r12..15, r8..11,
        // and r4..7 when no later memory op touches it) before spilling into
        // r16..47 so 32-register full-occupancy mode is preserved.
        if let Load(space, index, 0) = op
            && let Some(lanes) = ops.get(i..i + 4)
            && lanes
                .iter()
                .enumerate()
                .all(|(n, &o)| o == Load(space, index, n as u8))
            && let end = last[i..i + 4].iter().copied().max().unwrap_or(0)
            && end != 0
            && let Some(stage) = alloc_quad(free, stage4_busy, ops, i, end)
        {
            let index_dies = last[index] <= i + 3 && ((1u64 << regs[index]) & ALL_WORK_MASK) != 0;
            b.vector(space, regs[index], VectorMode::AsyncLoad, stage, index_dies)?;
            b.cached = None;
            memory = true;
            used_wide |= ((15u64 << stage) & WIDE_WORK_MASK) != 0;
            for n in 0..4 {
                regs[i + n] = stage + n as u8;
                if last[i + n] != 0 {
                    if stage == 4 {
                        stage4_busy |= 1 << n;
                    } else {
                        free &= !(1u64 << regs[i + n]);
                    }
                }
            }
        }
        if regs[i] != 0 {
            if let Load(_, index, _) = op
                && last[index] == i
            {
                release_reg(regs[index], &mut free, &mut stage4_busy);
            }
            continue;
        }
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
            let pending = b.pending.iter().fold(0u64, |m, &p| m | p);
            let reg = alloc_scalar(free, pending).ok_or(Error::InvalidRegister)?;
            free &= !(1u64 << reg);
            used_wide |= ((1u64 << reg) & WIDE_WORK_MASK) != 0;
            regs[i] = reg;
            reg
        };
        b.live = live_user(free, stage4_busy);
        let r = |x: usize| regs[x];
        // The explicit slot-seven barrier itself drains all normal slots.
        if matches!(op, Store(..) | Image(..)) {
            b.wait_for(u64::MAX)?;
        } else if op != Barrier {
            let touched = op
                .inputs()
                .fold(1u64 << dst, |mask, id| mask | 1u64 << regs[id]);
            b.wait_for(touched)?;
        }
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
                    let index_dies =
                        last[index] == i && ((1u64 << regs[index]) & ALL_WORK_MASK) != 0;
                    b.vector(space, r(index), VectorMode::SyncLoad, 4, index_dies)?;
                    b.cached = Some((space, index));
                }
                b.mov(dst, 4 + lane)?;
            }
            Store(space, index, v) => {
                // Forward a complete, live register quad. Matching a load
                // expression alone would be ambiguous across shared writes.
                let lanes = v.map(r);
                let mut stage = lanes[0];
                b.cached = None;
                if !stage.is_multiple_of(4) || lanes != [stage, stage + 1, stage + 2, stage + 3] {
                    stage = 4;
                    b.live |= 0xf << 4;
                    for (k, lane) in lanes.into_iter().enumerate() {
                        b.mov(4 + k as u8, lane)?;
                    }
                }
                // Terminal SSBO store ends the shader: only the store's address
                // and staging quad need to survive past the flush.
                if space == Space::Storage {
                    b.live = (1u64 << r(index)) | (15u64 << stage);
                }
                let index_dies = last[index] == i && ((1u64 << regs[index]) & ALL_WORK_MASK) != 0;
                b.vector(space, r(index), VectorMode::Store, stage, index_dies)?;
            }
            Image(v) => b.image(v.map(r), v.map(|id| unit_interval(ops, id)))?,
            Barrier => b.barrier()?,
        }
        for id in op.inputs() {
            if last[id] == i {
                release_reg(regs[id], &mut free, &mut stage4_busy);
            }
        }
    }
    Ok(Program {
        bytes: b.finish()?,
        narrow: !used_wide,
    })
}

#[cfg(test)]
mod tests {
    use super::{Op::*, unit_interval};
    #[test]
    fn only_an_equivalent_clamp_or_a_finite_unit_literal_skips_normalization() {
        let ops = [
            Literal(0),
            Literal(1f32.to_bits()),
            Input(0),
            FMax(2, 0),
            FMin(3, 1),
            FMin(2, 1),
            Literal(f32::NAN.to_bits()),
            Literal(1.5f32.to_bits()),
            FMin(3, 7),
        ];
        for i in 0..ops.len() {
            assert_eq!(unit_interval(&ops, i), matches!(i, 0 | 1 | 4));
        }
    }
}
