//! Runs clauses with the timing of the hardware, for tests. A tuple finds the
//! registers as they were before the tuple in front of it has written to them,
//! and has its results only as `T0` and `T1`. What a message brings is there when
//! a clause has waited for it. Whoever reads a register too early gets an error
//! here, not an old value.
use super::*;
use crate::atomic::Operation;

/// What lies outside of the registers.
pub trait Around {
    /// A word of the constants that come with a draw.
    fn constant(&self, word: u8) -> u32;
    /// Carry out a message. It finds its operands in the registers, and puts its
    /// results there.
    fn message(&mut self, op: GraphicsOp, regs: &mut [u32; 64]);
    /// Whether all pixels of the quad are there for a jump of the quad.
    fn together(&mut self) -> bool;
}

/// The clauses of a stage.
pub struct Model(Plan);

/// An atomic operation answers with two words that only belong together.
pub const HALF: u32 = 0x5a3c_96e1;

const ATOMICS: [Operation; 8] = [
    Operation::Add,
    Operation::Min,
    Operation::Max,
    Operation::And,
    Operation::Or,
    Operation::Xor,
    Operation::SignedMin,
    Operation::SignedMax,
];

/// What the instructions of a tuple have left: a register to write, if any, and
/// the value.
type Results = [Option<(Option<u8>, u32)>; 2];

struct State {
    regs: [u32; 64],
    /// Registers that wait for a message.
    unknown: u64,
    /// The results on their way, for each slot.
    late: [Vec<(u8, u32)>; 8],
}

impl State {
    fn settle(&mut self, slots: u8) {
        for (slot, late) in self.late.iter_mut().enumerate() {
            if slots >> slot & 1 != 0 {
                for (reg, value) in late.drain(..) {
                    self.regs[usize::from(reg)] = value;
                    self.unknown &= !(1 << reg);
                }
            }
        }
    }

    fn read(&self, reg: u8) -> u32 {
        assert!(self.unknown >> reg & 1 == 0, "r{reg} is read too early");
        self.regs[usize::from(reg)]
    }

    fn write(&mut self, results: Results) {
        for (reg, value) in results.into_iter().flatten() {
            if let Some(reg) = reg {
                assert!(self.unknown >> reg & 1 == 0, "r{reg} is written too early");
                self.regs[usize::from(reg)] = value;
            }
        }
    }

    /// `stage` is the result of the other instruction of the same tuple.
    fn source(&self, src: ResolvedSrc, fau: [u32; 2], before: &Results, stage: u32) -> u32 {
        let passed = |k: usize| before[k].expect("a tuple in front with a result").1;
        match src {
            ResolvedSrc::Reg(reg) => {
                // The hardware refuses such a tuple. The result is there as `passed`.
                let written = before.iter().flatten().any(|&(to, _)| to == Some(reg));
                assert!(!written, "r{reg} is written while a tuple reads it");
                self.read(reg)
            }
            ResolvedSrc::Sel(3) => stage,
            ResolvedSrc::Sel(4) => fau[0],
            ResolvedSrc::Sel(5) => fau[1],
            ResolvedSrc::Sel(6) => passed(0),
            ResolvedSrc::Sel(7) => passed(1),
            ResolvedSrc::Sel(other) => panic!("selector {other}"),
        }
    }
}

impl Model {
    /// None if there are operations that only the older encoder knows, or half
    /// floats, which nothing here can compute.
    pub fn new(ops: &[GraphicsOp], is_fragment: bool) -> Option<Self> {
        let plan = plan(ops, is_fragment).ok()??;
        let halves = |op: &Option<SlotOp>| {
            matches!(
                op,
                Some(SlotOp::Alu {
                    kind: AluKind::FmaV2F16 { .. } | AluKind::FMulV2F16 { .. } | AluKind::FAddV2F16,
                    ..
                })
            )
        };
        let mut tuples = plan.clauses.iter().flat_map(|c| &c.tuples);
        let known = !tuples.any(|t| halves(&t.fma) || halves(&t.add));
        known.then_some(Self(plan))
    }

    /// So many components of the first varying are in r0 and the following
    /// registers when the shader starts, and the operation for that is gone.
    pub fn preload(&self) -> Option<u8> {
        self.0.ld_var_preload
    }

    pub fn tuples(&self) -> usize {
        self.0.clauses.iter().map(|c| c.tuples.len()).sum()
    }

    pub fn run(&self, regs: [u32; 64], around: &mut dyn Around) {
        let plan = &self.0;
        let mut state = State {
            regs,
            unknown: 0,
            late: Default::default(),
        };
        let mut at = 0;
        for steps in 0.. {
            assert!(steps < 1_000_000, "a loop does not end");
            let Some(clause) = plan.clauses.get(at) else {
                break;
            };
            state.settle(plan.wait_before[at]);
            let mut next = at + 1;
            let mut before = [None; 2];
            for tuple in &clause.tuples {
                let fau = match tuple.fau {
                    FauUse::None | FauUse::Zero | FauUse::Special(_) => [0; 2],
                    FauUse::Uniform(pair) => [0, 1].map(|k| around.constant(2 * pair + k)),
                    FauUse::ConstSlot(k) => {
                        let (lo, hi) = clause.consts.slots[k];
                        [lo, hi.unwrap_or(0xdead_beef)]
                    }
                };
                let mut now: Results = [None; 2];
                let mut stage = 0;
                let mut results = 0;
                if let Some(SlotOp::Alu {
                    kind,
                    srcs,
                    nsrcs,
                    clamp,
                    abs,
                }) = tuple.fma
                    && !matches!(kind, AluKind::WorkgroupAddress | AluKind::Atomic(_))
                {
                    let values = read_all(&state, &srcs[..nsrcs.into()], fau, &before, 0);
                    stage = value(kind, values, clamp, abs);
                    now[0] = Some((tuple.phys_wr[0], stage));
                }
                match tuple.add {
                    Some(SlotOp::Alu {
                        kind,
                        srcs,
                        nsrcs,
                        clamp,
                        abs,
                    }) => {
                        assert!(kind.allows_stage_t() || !srcs[..nsrcs.into()].contains(&T));
                        let values = read_all(&state, &srcs[..nsrcs.into()], fau, &before, stage);
                        now[1] = Some((tuple.phys_wr[1], value(kind, values, clamp, abs)));
                    }
                    Some(SlotOp::Msg(msg, srcs)) => {
                        let staging = msg.async_read_mask();
                        let own = now[0].and_then(|(reg, _)| reg);
                        if let Some(reg) = own.filter(|reg| staging >> reg & 1 != 0) {
                            panic!("r{reg} is not written yet");
                        }
                        // The message looks for its operands in registers, also if
                        // they come from somewhere else.
                        let mut view = state.regs;
                        for (name, src) in msg.operands().into_iter().zip(srcs) {
                            if let Some(name) = name {
                                let operand = state.source(src, fau, &before, stage);
                                view[usize::from(name)] = operand;
                            }
                        }
                        // These it takes later, when the tuple in front has written.
                        for reg in (0..64).filter(|reg| staging >> reg & 1 != 0) {
                            let fresh = before.iter().flatten().find(|(to, _)| *to == Some(reg));
                            view[usize::from(reg)] =
                                fresh.map_or_else(|| state.read(reg), |&(_, value)| value);
                        }
                        let taken = match msg {
                            MsgKind::BranchZ { cond, test, .. } => match test {
                                Test::Zero => view[usize::from(cond)] == 0,
                                Test::NotZero => view[usize::from(cond)] != 0,
                                Test::AllNotZero => {
                                    view[usize::from(cond)] != 0 && around.together()
                                }
                            },
                            MsgKind::Jump { .. } => true,
                            _ => false,
                        };
                        match msg {
                            MsgKind::BranchZ { target, .. } | MsgKind::Jump { target } => {
                                if taken {
                                    next = plan.places[&target];
                                }
                            }
                            MsgKind::End => return,
                            _ => around.message(msg.operation(), &mut view),
                        }
                        if let Some(reg) = msg.reg_write() {
                            let pipe = usize::from(tuple.phys_wr[1].is_some());
                            now[pipe] = Some((Some(reg), view[usize::from(reg)]));
                        }
                        results = msg.async_write_mask();
                        assert!(state.unknown & results == 0, "two messages write at once");
                        let results = (0..64).filter(|reg| results >> reg & 1 != 0);
                        let slot = &mut state.late[plan.slot_of[at] as usize];
                        slot.extend(results.map(|reg| (reg, view[usize::from(reg)])));
                    }
                    None => {}
                }
                // The tuple has read everything. Now the one in front of it writes.
                state.write(std::mem::replace(&mut before, now));
                state.unknown |= results;
            }
            state.write(before);
            state.settle(plan.drain_after[at]);
            at = next;
        }
    }
}

/// The result of the other pipe in the same tuple.
const T: ResolvedSrc = ResolvedSrc::Sel(3);

/// A list of the clauses for people. `lo` and `hi` are the two words that a tuple
/// gets from constants, `T` comes from the same tuple, `T0` and `T1` from the one
/// in front of it.
impl std::fmt::Display for Model {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = |src: ResolvedSrc| match src {
            ResolvedSrc::Reg(reg) => format!("r{reg}"),
            ResolvedSrc::Sel(3) => "T".into(),
            ResolvedSrc::Sel(4) => "lo".into(),
            ResolvedSrc::Sel(5) => "hi".into(),
            ResolvedSrc::Sel(other) => format!("T{}", other - 6),
        };
        let slot = |op: &Option<SlotOp>, to: Option<u8>| {
            let to = to.map_or(String::new(), |reg| format!("r{reg} = "));
            match op {
                None => "-".into(),
                Some(SlotOp::Alu {
                    kind,
                    srcs,
                    nsrcs,
                    clamp,
                    abs,
                }) => {
                    let srcs = &srcs[..usize::from(*nsrcs)];
                    let srcs: Vec<_> = srcs.iter().map(|&src| source(src)).collect();
                    let clamp = ["", " above 0", " -1 to 1", " 0 to 1"][usize::from(*clamp)];
                    let abs = match abs {
                        0 => String::new(),
                        bits => format!(" abs {bits:b}"),
                    };
                    format!("{to}{kind:?}({}){clamp}{abs}", srcs.join(", "))
                }
                Some(SlotOp::Msg(msg, srcs)) => {
                    format!("{to}{msg:?} of {}", srcs.map(source).join(", "))
                }
            }
        };
        let plan = &self.0;
        for (i, clause) in plan.clauses.iter().enumerate() {
            writeln!(
                out,
                "{i}: slot {}, waits {:08b}, then {:08b}, labels {:?}",
                plan.slot_of[i], plan.wait_before[i], plan.drain_after[i], clause.labels
            )?;
            for tuple in &clause.tuples {
                let fau = match tuple.fau {
                    FauUse::None | FauUse::Zero => String::new(),
                    FauUse::Uniform(pair) => format!("constants {} {}", 2 * pair, 2 * pair + 1),
                    FauUse::ConstSlot(k) => {
                        let (lo, hi) = clause.consts.slots[k];
                        let number = |word: u32| match f32::from_bits(word) {
                            v if (1e-6..1e9).contains(&v.abs()) => format!("{v}"),
                            _ => format!("{word:#x}"),
                        };
                        format!("{} {}", number(lo), hi.map_or(String::new(), number))
                    }
                    FauUse::Special(n) => format!("special {n}"),
                };
                let [fma, add] = tuple.phys_wr;
                let (fma, add) = (slot(&tuple.fma, fma), slot(&tuple.add, add));
                writeln!(out, "    {fma} | {add} | {fau}")?;
            }
        }
        Ok(())
    }
}

fn read_all(
    state: &State,
    srcs: &[ResolvedSrc],
    fau: [u32; 2],
    before: &Results,
    stage: u32,
) -> [u32; 4] {
    let mut values = [0; 4];
    for (value, &src) in values.iter_mut().zip(srcs) {
        *value = state.source(src, fau, before, stage);
    }
    values
}

impl MsgKind {
    /// Registers for operands that can be constants, apart from those behind `base`.
    fn stand_ins(base: u8) -> [u8; 3] {
        let first = if base < 8 { 12 } else { 0 };
        [first, first + 1, first + 2]
    }

    /// The registers that stand for the operands which a tuple reads.
    fn operands(self) -> [Option<u8>; 3] {
        use MsgKind::*;
        match self {
            Sample2DInto { uv, .. } | Sample2DF16 { uv, .. } => [Some(uv[0]), Some(uv[1]), None],
            // No other registers matter to these, and the operands may be constants.
            Texc { dst_base, .. } => Self::stand_ins(dst_base).map(Some),
            Discard { .. } => [Some(0), Some(1), None],
            Memory { address, .. } | Atomic { address, .. } | Exchange { address, .. } => {
                [Some(address), None, None]
            }
            WorkgroupAddress { src, .. } => [Some(src), None, None],
            LoadUniform { addr_lo, .. } => [Some(addr_lo), None, None],
            VaryingAddressOf { reg, .. } | AttributeOf { reg, .. } => [None, None, Some(reg)],
            BranchZ { cond, .. } => [Some(cond), None, None],
            AlphaTest => [None, Some(3), None],
            AlphaTestF16 { src, .. } => [None, Some(src), None],
            EmitDepth(z) => [Some(z), None, None],
            StoreVarying(_) => [Some(4), Some(5), Some(6)],
            StoreIdvsPosition => [Some(58), Some(59), Some(4)],
            _ => [None; 3],
        }
    }

    /// What `lower_op` has made this from.
    fn operation(self) -> GraphicsOp {
        use GraphicsOp as Op;
        match self {
            Self::AttributeInto {
                index,
                dst_base,
                reg_fmt: 1,
            } => Op::AttributeInto { index, dst_base },
            Self::AttributeInto {
                index,
                dst_base,
                reg_fmt,
            } => Op::AttributeIntoTyped {
                index,
                dst_base,
                signed: reg_fmt == 2,
            },
            Self::AttributeOf {
                reg,
                dst_base,
                reg_fmt,
            } => Op::AttributeOf {
                reg,
                dst_base,
                signed: (reg_fmt != 1).then_some(reg_fmt == 2),
            },
            Self::VaryingAddress {
                index,
                words: false,
            } => Op::VaryingAddress(index),
            Self::VaryingAddress { index, words: true } => Op::WordsAddress(index),
            Self::VaryingAddressOf { reg, words: false } => Op::VaryingAddressOf(reg),
            Self::VaryingAddressOf { reg, words: true } => Op::WordsAddressOf(reg),
            Self::StoreVarying(4) => Op::StoreVarying,
            Self::StoreVarying(n) => Op::StoreVaryingN(n),
            Self::StoreIdvsPosition => Op::StoreIdvsPosition,
            Self::InterpolateInto {
                slot,
                dst_base,
                lanes,
                flat,
            } => Op::InterpolateInto {
                slot,
                dst_base,
                lanes,
                flat,
            },
            Self::FragCoordInto { dst, w } => Op::FragCoordInto { dst, w },
            Self::Sample2DInto {
                unit,
                dst_base,
                uv,
                skip,
            } => Op::Sample2DInto {
                unit,
                dst_base,
                uv,
                skip,
            },
            Self::Texc {
                dst_base,
                sr_count,
                implicit_lod,
                ..
            } => {
                let [u, v, desc_reg] = Self::stand_ins(dst_base);
                Op::Texc {
                    dst_base,
                    uv: [u, v],
                    desc_reg,
                    sr_count,
                    implicit_lod,
                }
            }
            Self::ThreadLocal { reg, offset, store } => Op::ThreadLocal { reg, offset, store },
            Self::Memory {
                store,
                words,
                reg,
                address,
                place,
                ..
            } => Op::Memory {
                store,
                words,
                reg,
                address,
                place,
            },
            Self::Atomic {
                op,
                reg,
                address,
                place,
                ..
            } => Op::Atomic {
                op: ATOMICS
                    .into_iter()
                    .find(|o| o.computational() == Some(op.into()))
                    .expect("an operation"),
                reg,
                address,
                place,
            },
            Self::Exchange {
                compare,
                reg,
                address,
                place,
                ..
            } => Op::Exchange {
                compare,
                reg,
                address,
                place,
            },
            Self::WorkgroupAddress { dst, src } => Op::WorkgroupAddress { dst, src },
            Self::Barrier => Op::Barrier,
            Self::End => Op::End,
            Self::LoadUniform {
                quad,
                dst_base,
                addr_lo,
                hi_word,
            } => Op::LoadUniform {
                quad,
                dst_base,
                addr_lo,
                hi_word,
            },
            Self::Discard { cmp, .. } => Op::Discard(cmp, 0, 1),
            Self::AlphaTest => Op::AlphaTest,
            Self::EmitDepth(z) => Op::EmitDepth(z),
            Self::Blend(slot) => Op::BlendTarget(slot),
            other => panic!("{other:?} is not modelled"),
        }
    }
}

fn holds(cmp: FloatCmp, [a, b]: [u32; 2]) -> bool {
    let [x, y] = [a, b].map(f32::from_bits);
    match cmp {
        FloatCmp::Eq => x == y,
        FloatCmp::Gt => x > y,
        FloatCmp::Ge => x >= y,
        FloatCmp::IEq => a == b,
        FloatCmp::SGt => a as i32 > b as i32,
        FloatCmp::SGe => a as i32 >= b as i32,
        FloatCmp::UGt => a > b,
        FloatCmp::UGe => a >= b,
    }
}

/// A float as its fraction from 0.75 to 1.5 and its exponent.
fn split(number: f32) -> (f32, i32) {
    if number == 0.0 {
        // Then the logarithm is inf * (0 - 1) + 0.
        return (0.0, 0);
    }
    let e = (number / 0.75).log2().floor() as i32;
    (number / (e as f32).exp2(), e)
}

pub(super) fn value(kind: AluKind, s: [u32; 4], clamp: u8, abs: u8) -> u32 {
    let f = |k: usize| {
        let v = f32::from_bits(s[k]);
        if abs >> k & 1 != 0 { v.abs() } else { v }
    };
    // What is no number gets to the lower limit.
    #[allow(clippy::manual_clamp)]
    let limited = |v: f32| {
        let v = match clamp {
            0 => v,
            1 => v.max(0.),
            2 => v.max(-1.).min(1.),
            _ => v.max(0.).min(1.),
        };
        v.to_bits()
    };
    let truth = |t: bool| f32::from(u8::from(t)).to_bits();
    let pair = [s[0], s[1]];
    let turn = |index: u32| (index & 63) as f32 * std::f32::consts::PI / 32.;
    match kind {
        AluKind::Fma => limited(f(0).mul_add(f(1), f(2))),
        AluKind::FNma => limited((-f(0)).mul_add(f(1), f(2))),
        AluKind::FMul => limited(f(0) * f(1)),
        AluKind::IMul => s[0].wrapping_mul(s[1]),
        AluKind::Bitwise(op) => match op {
            Bitwise::And => s[0] & s[1],
            Bitwise::Or => s[0] | s[1],
            Bitwise::Xor => s[0] ^ s[1],
            Bitwise::Shl => s[0] << (s[1] & 31),
            Bitwise::Shr => s[0] >> (s[1] & 31),
            Bitwise::AShr => ((s[0] as i32) >> (s[1] & 31)) as u32,
        },
        AluKind::BitwiseEquiv => !(s[0] ^ s[1]),
        AluKind::ShiftBitwise { right, op } => {
            let shifted = match right {
                true => s[0] >> (s[2] & 31),
                false => s[0] << (s[2] & 31),
            };
            match op {
                ShiftBitOp::And => shifted & s[1],
                ShiftBitOp::Or => shifted | s[1],
                ShiftBitOp::Xor => shifted ^ s[1],
            }
        }
        AluKind::FAbs => limited(f(0).abs()),
        AluKind::FCompare(cmp) => {
            if holds(cmp, pair) {
                s[2]
            } else {
                0
            }
        }
        AluKind::FloatCompare(cmp) => truth(holds(cmp, pair)),
        AluKind::FSelect => s[if f(0) > 0. { 1 } else { 2 }],
        AluKind::Pick => match s[0] {
            0 => s[2],
            0x3f80_0000 => s[1],
            // A path that leaves the condition out gets one of both, nobody knows which.
            _ if s[1] == s[2] => s[1],
            other => other ^ HALF,
        },
        AluKind::FCondSelect(cmp) => s[if holds(cmp, pair) { 2 } else { 3 }],
        AluKind::ClampIndex => {
            if s[0] < s[1] {
                s[0]
            } else {
                0
            }
        }
        AluKind::USelectLt => {
            if s[0] < s[1] {
                s[0]
            } else {
                s[2]
            }
        }
        AluKind::FAdd => limited(f(0) + f(1)),
        AluKind::FSub => limited(f(0) - f(1)),
        AluKind::Move => s[0],
        AluKind::FMin => limited(f(0).min(f(1))),
        AluKind::FMax => limited(f(0).max(f(1))),
        AluKind::IAdd => s[0].wrapping_add(s[1]),
        AluKind::ISub => s[0].wrapping_sub(s[1]),
        AluKind::Floor => f(0).floor().to_bits(),
        AluKind::RoundEven => f(0).round_ties_even().to_bits(),
        AluKind::Reciprocal => f(0).recip().to_bits(),
        AluKind::ReciprocalSqrt => f(0).sqrt().recip().to_bits(),
        AluKind::SinTable => turn(s[0]).sin().to_bits(),
        AluKind::CosTable => turn(s[0]).cos().to_bits(),
        AluKind::IntegerToFloat { signed: true } => (s[0] as i32 as f32).to_bits(),
        AluKind::IntegerToFloat { signed: false } => (s[0] as f32).to_bits(),
        AluKind::U8ToF32(lane) => ((s[0] >> (8 * lane) & 0xff) as f32).to_bits(),
        AluKind::U16ToF32(lane) => ((s[0] >> (16 * lane) & 0xffff) as f32).to_bits(),
        AluKind::FloatToInt { signed, round } => {
            let v = match round {
                0 => f(0).round_ties_even(),
                1 => f(0).ceil(),
                2 => f(0).floor(),
                _ => f(0).trunc(),
            };
            if signed { v as i32 as u32 } else { v as u32 }
        }
        AluKind::FloatToIntNearest => f(0).round_ties_even() as i32 as u32,
        AluKind::FExp => {
            let fixed = s[0] as i32;
            ((f64::from(fixed) / f64::from(1 << 24)).exp2() as f32).to_bits()
        }
        AluKind::FrexpeLog => split(f(0)).1 as u32,
        AluKind::FAddLScale => (f(0) + split(f(1)).0).to_bits(),
        AluKind::FLogD => match split(f(0)).0 {
            1. => std::f32::consts::LOG2_E.to_bits(),
            m => (m.log2() / (m - 1.)).to_bits(),
        },
        AluKind::Bits(bits) => bits.of(s[0]),
        AluKind::Scale => {
            let exponent = (s[1] as i32).clamp(-300, 300);
            ((f64::from(f(0)) * f64::from(exponent).exp2()) as f32).to_bits()
        }
        // All pixels of a quad are the same here.
        AluKind::LaneId => 0,
        AluKind::ClperOld => s[0],
        AluKind::AtomicResult(_) => match s[1] == s[0] ^ HALF {
            true => s[0],
            // A thread that has not taken part must not use the result.
            false => !HALF,
        },
        AluKind::FmaV2F16 { .. }
        | AluKind::FMulV2F16 { .. }
        | AluKind::FAddV2F16
        | AluKind::WorkgroupAddress
        | AluKind::Atomic(_) => panic!("{kind:?} is not modelled"),
    }
}
