//! Runs the instructions of a linked shader for one vertex or pixel. This
//! covers register allocation, branches and loops. Scheduling and encoding
//! come after it.
use super::interp::{TEXELS, numbers, scaled, split, table, texel};
use super::team::{SHARED, Thread};
use crate::glsl::graphics::{TexelClass, emit::Push, general::Deed};
use g31_bifrost::atomic::Operation;
use g31_bifrost::isa::schedule::general::LOST_WITH_BLEND;
use g31_bifrost::isa::{Alu, Bitwise, DiscardComparison, FloatCmp, GraphicsOp as Op, Place};
use g31_bifrost::triangle::list::Integers;
use std::collections::HashMap;

/// Without the number format and the unit.
const DESCRIPTOR: u32 = !0x0f00_00ff;
const FETCH: u32 = 0xf018_6800;
/// Where the uniforms are, as far as a shader knows.
const BUFFER: [u32; 2] = [0x7654_3210, 0x1234_5678];
/// Position stores need their address, which the hardware puts there.
const ADDRESS: [(usize, u32); 2] = [(58, 0xadd4_e550), (59, 0xadd4_e551)];
/// An atomic operation answers with two words that only belong together.
const HALF: u32 = 0x5a3c_96e1;

/// What an invocation finds when it starts.
#[derive(Default)]
pub(super) struct Start<'a> {
    pub pixel: [u32; 2],
    pub attributes: Vec<[f32; 4]>,
    /// Those that the descriptors have integers for.
    pub integers: Integers,
    /// What a vertex shader stores behind the position.
    pub varyings: Vec<[f32; 4]>,
    pub uniforms: Vec<u32>,
    /// Whether the pixel belongs to the back of a triangle, for shaders that
    /// want to know.
    pub back: Option<bool>,
    /// The varying, or the texel at a varying, that is in r4 to r7 already.
    pub message: u16,
    /// Fills registers that the shader has to set before it reads them.
    pub noise: u32,
    /// Jumps over blocks, and the registers that keep their value then.
    pub jumps: Vec<(usize, u64)>,
    /// Which blocks other pixels of the quad need: none, those with a bit, or
    /// all.
    pub company: u32,
    /// Only for compute shaders, with the registers from r55 on that the
    /// hardware fills, one bit for each.
    pub thread: Option<(&'a Thread, u8)>,
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Outcome {
    /// None for a vertex, or after `discard`.
    pub color: Option<[f32; 4]>,
    /// The colors of the targets behind the first one.
    pub others: Vec<[f32; 4]>,
    /// Stored vectors by slot, the position in slot 0.
    pub stored: HashMap<u8, [f32; 4]>,
    /// Texture lookups that were made on the way.
    pub lookups: usize,
}

struct Machine<'a> {
    regs: [u32; 64],
    push: &'a [u32],
    /// A register that reads as this word during one instruction.
    replaced: Option<(u8, u32)>,
    memory: HashMap<u16, u32>,
}

fn f(word: u32) -> f32 {
    f32::from_bits(word)
}

/// Push constants for a target that is not flipped.
pub(super) fn constants(slots: &[Push], uniforms: &[u32]) -> Vec<u32> {
    let word = |(i, slot): (usize, &Push)| match slot {
        Push::Literal(bits) => *bits,
        Push::FragCoordYScale => 1f32.to_bits(),
        Push::FragCoordYBias => 0.5f32.to_bits(),
        // Pairs of a scale and an offset.
        Push::Viewport(_) | Push::Depth => [1f32, 0.0][i % 2].to_bits(),
        Push::Uniform(word) => uniforms[usize::from(*word)],
        Push::UniformBufferLo => BUFFER[0],
        Push::UniformBufferHi => BUFFER[1],
        Push::InstanceId => 0,
        slot => panic!("{slot:?} is not modelled"),
    };
    slots.iter().enumerate().map(word).collect()
}

impl Machine<'_> {
    fn get(&self, reg: u8) -> u32 {
        match self.replaced {
            Some((r, word)) if r == reg => word,
            _ => self.regs[usize::from(reg)],
        }
    }

    fn set(&mut self, reg: u8, word: u32) {
        assert!(reg != 60 && reg < 64, "r{reg} is not a work register");
        self.regs[usize::from(reg)] = word;
    }

    fn alu(&self, op: Alu) -> u32 {
        let i = |r: u8| self.get(r);
        let v = |r: u8| f(self.get(r));
        let truth = |t: bool| f32::from(u8::from(t)).to_bits();
        match op {
            Alu::Bitwise { left, right, op } => {
                let (a, b) = (i(left), i(right));
                match op {
                    Bitwise::And => a & b,
                    Bitwise::Or => a | b,
                    Bitwise::Xor => a ^ b,
                    Bitwise::Shl => a << (b & 31),
                    Bitwise::Shr => a >> (b & 31),
                    Bitwise::AShr => ((a as i32) >> (b & 31)) as u32,
                }
            }
            Alu::IntegerToFloat { src, signed: true } => (i(src) as i32 as f32).to_bits(),
            Alu::IntegerToFloat { src, .. } => (i(src) as f32).to_bits(),
            Alu::FloatToInt { src, signed: true } => v(src) as i32 as u32,
            Alu::FloatToInt { src, .. } => v(src) as u32,
            Alu::FloatToIntNearest(a) => v(a).round_ties_even() as i32 as u32,
            Alu::FAbs(a) => v(a).abs().to_bits(),
            Alu::Bits(bits, a) => bits.of(i(a)),
            Alu::Scale { src, exponent } => scaled(v(src), i(exponent) as i32).to_bits(),
            Alu::FCompare(cmp, a, b) => truth(match cmp {
                FloatCmp::Eq => v(a) == v(b),
                FloatCmp::Gt => v(a) > v(b),
                FloatCmp::Ge => v(a) >= v(b),
                FloatCmp::IEq => i(a) == i(b),
                FloatCmp::SGt => i(a) as i32 > i(b) as i32,
                FloatCmp::SGe => i(a) as i32 >= i(b) as i32,
                FloatCmp::UGt => i(a) > i(b),
                FloatCmp::UGe => i(a) >= i(b),
            }),
            Alu::FSelect { cond, yes, no } => i(if v(cond) > 0.0 { yes } else { no }),
            Alu::ClampIndex { src, limit } => Some(i(src)).filter(|v| *v < limit).unwrap_or(0),
            Alu::Uniform(word) => self.push[usize::from(word)],
            Alu::Add(a, b) => i(a).wrapping_add(i(b)),
            Alu::Sub(a, b) => i(a).wrapping_sub(i(b)),
            Alu::Mul(a, b) => i(a).wrapping_mul(i(b)),
            Alu::FAdd(a, b) => (v(a) + v(b)).to_bits(),
            Alu::FSub(a, b) => (v(a) - v(b)).to_bits(),
            Alu::FMul(a, b) => (v(a) * v(b)).to_bits(),
            Alu::Fma(a, b, c) => v(a).mul_add(v(b), v(c)).to_bits(),
            Alu::Reciprocal(a) => v(a).recip().to_bits(),
            Alu::ReciprocalSqrt(a) => v(a).sqrt().recip().to_bits(),
            Alu::SinTable(a) => table(i(a)).sin().to_bits(),
            Alu::CosTable(a) => table(i(a)).cos().to_bits(),
            Alu::FExp { fixed, .. } => {
                let fixed = i(fixed) as i32;
                ((f64::from(fixed) / f64::from(1 << 24)).exp2() as f32).to_bits()
            }
            Alu::FrexpeLog(a) => split(v(a)).1 as u32,
            Alu::FAddLScale(a, x) => (v(a) + split(v(x)).0).to_bits(),
            Alu::FLogD(a) => {
                let m = split(v(a)).0;
                if m == 1.0 {
                    std::f32::consts::LOG2_E.to_bits()
                } else {
                    (m.log2() / (m - 1.0)).to_bits()
                }
            }
            // All pixels of a quad are the same here.
            Alu::LaneId => 0,
            Alu::ClperOld { data, .. } => i(data),
            Alu::Floor(a) => v(a).floor().to_bits(),
            Alu::RoundEven(a) => v(a).round_ties_even().to_bits(),
            Alu::FMin(a, b) => v(a).min(v(b)).to_bits(),
            Alu::FMax(a, b) => v(a).max(v(b)).to_bits(),
            // A thread that has not taken part must not use the result.
            Alu::AtomicResult(_, a, b) if i(b) == i(a) ^ HALF => i(a),
            Alu::AtomicResult(..) => !HALF,
            op => panic!("{op:?} is not modelled"),
        }
    }

    fn sample(&mut self, dst: u8, texels: TexelClass, at: [i32; 2]) {
        for (lane, word) in (0..).zip(numbers(texels, texel(at[0], at[1]))) {
            self.set(dst + lane, word);
        }
    }

    fn vector(&self) -> [f32; 4] {
        std::array::from_fn(|lane| f(self.regs[lane]))
    }
}

/// The registers that an instruction of a block writes.
fn written(op: Op) -> std::ops::Range<u8> {
    match op {
        Op::Literal { dst, .. }
        | Op::Move { dst, .. }
        | Op::Push { dst, .. }
        | Op::Arithmetic { dst, .. }
        | Op::ArithmeticLiteral { dst, .. }
        | Op::ArithmeticPush { dst, .. }
        | Op::FmaLiterals { dst, .. }
        | Op::FmaPair { dst, .. }
        | Op::NegativeProduct { dst, .. }
        | Op::FragCoordInto { dst, .. } => dst..dst + 1,
        Op::AttributeInto { dst_base, .. }
        | Op::AttributeIntoTyped { dst_base, .. }
        | Op::InterpolateInto { dst_base, .. }
        | Op::Texc { dst_base, .. }
        | Op::Sample2DInto { dst_base, .. } => dst_base..dst_base + 4,
        Op::LoadUniform { quad, dst_base, .. } => dst_base..dst_base + if quad { 4 } else { 1 },
        Op::ThreadLocal {
            reg, store: false, ..
        } => reg..reg + 1,
        Op::Memory {
            store, words, reg, ..
        } => reg..reg + if store { 0 } else { words },
        Op::WorkgroupAddress { dst, .. } => dst..dst + 1,
        Op::Atomic { reg, .. } => reg..reg + 2,
        Op::Exchange { compare, reg, .. } => reg..reg + 1 + u8::from(compare),
        Op::ThreadLocal { store: true, .. } => 0..0,
        Op::Label(_) | Op::BranchIfZero { .. } | Op::BranchIfAll { .. } | Op::Jump { .. } => 0..0,
        op => panic!("{op:?} in a block"),
    }
}

pub(super) fn run(ops: &[Op], push: &[u32], start: &Start<'_>) -> Outcome {
    let noise = |r: usize| start.noise.wrapping_mul(2 * r as u32 + 1);
    let mut m = Machine {
        regs: std::array::from_fn(noise),
        push,
        replaced: None,
        memory: HashMap::new(),
    };
    let vertex = !start.attributes.is_empty();
    if let Some((thread, words)) = start.thread {
        for (k, &word) in thread.words.iter().enumerate() {
            if words >> k & 1 != 0 {
                m.regs[55 + k] = word;
            }
        }
    } else if vertex {
        for (r, word) in ADDRESS {
            m.regs[r] = word;
        }
    } else {
        if let Some(back) = start.back {
            m.regs[58] = u32::from(back) << 9;
        }
        m.regs[59] = start.pixel[0] | start.pixel[1] << 16;
        if start.message != 0 {
            let vector = start.varyings[usize::from(start.message >> 4 & 7)];
            if start.message & 15 == 1 {
                for (reg, value) in (4..).zip(vector) {
                    m.set(reg, value.to_bits());
                }
            } else {
                let texel = |v: f32| (v * TEXELS as f32).floor() as i32;
                let at = [texel(vector[0]), texel(vector[1])];
                m.sample(4, TexelClass::Float, at);
            }
        }
    }
    let labels: HashMap<u16, usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(at, op)| match op {
            Op::Label(id) => Some((*id, at)),
            _ => None,
        })
        .collect();
    let mut out = Outcome::default();
    let mut killed = false;
    let mut slot = 0;
    let mut at = 0;
    for steps in 0.. {
        assert!(steps < 1_000_000, "a loop does not end");
        let Some(&op) = ops.get(at) else {
            break;
        };
        at += 1;
        m.replaced = None;
        let mut next = None;
        match op {
            Op::Label(_) | Op::AlphaTest => {}
            Op::Literal { dst, bits } => m.set(dst, bits),
            Op::Move { dst, src } => m.set(dst, m.get(src)),
            Op::Push { dst, word } => m.set(dst, push[usize::from(word)]),
            Op::Arithmetic { dst, op } => m.set(dst, m.alu(op)),
            Op::ArithmeticLiteral { dst, op, src, bits } => {
                m.replaced = Some((src, bits));
                m.set(dst, m.alu(op));
            }
            Op::ArithmeticPush { dst, op, src, word } => {
                m.replaced = Some((src, push[usize::from(word)]));
                m.set(dst, m.alu(op));
            }
            Op::FmaLiterals { dst, src, mul, add } => {
                m.set(dst, f(m.get(src)).mul_add(f(mul), f(add)).to_bits());
            }
            Op::FmaPair { dst, src, pair } => {
                let [mul, add] = [0, 1].map(|k| f(push[2 * usize::from(pair) + k]));
                m.set(dst, f(m.get(src)).mul_add(mul, add).to_bits());
            }
            Op::NegativeProduct { dst, inputs } => {
                let [a, b, c] = inputs.map(|r| f(m.get(r)));
                m.set(dst, (-a).mul_add(b, c).to_bits());
            }
            Op::AttributeInto { index, dst_base }
            | Op::AttributeIntoTyped {
                index, dst_base, ..
            } => {
                // Anything else would be converted.
                let Integers { signed, unsigned } = start.integers;
                let bits = [signed, unsigned].map(|mask| mask >> index & 1 != 0);
                let wanted = match op {
                    Op::AttributeIntoTyped { signed, .. } => [signed, !signed],
                    _ => [false; 2],
                };
                assert_eq!(bits, wanted, "format of attribute {index}");
                for (lane, value) in (0..).zip(start.attributes[usize::from(index)]) {
                    m.set(dst_base + lane, value.to_bits());
                }
            }
            Op::InterpolateInto {
                slot,
                dst_base,
                lanes,
                ..
            } => {
                for (lane, value) in (0..).zip(start.varyings[usize::from(slot)]) {
                    let reg = dst_base + lane;
                    let word = match lane < lanes {
                        true => value.to_bits(),
                        false => noise(reg.into()),
                    };
                    m.set(reg, word);
                }
            }
            Op::LoadUniform {
                quad,
                dst_base,
                addr_lo,
                hi_word,
            } => {
                assert_eq!(push[usize::from(hi_word)], BUFFER[1], "address of uniforms");
                let bytes = m.get(addr_lo).wrapping_sub(BUFFER[0]) as usize;
                let lanes = if quad { 4 } else { 1 };
                assert!(bytes.is_multiple_of(4 * lanes), "address of uniforms");
                let words = &start.uniforms[bytes / 4..][..lanes];
                for (lane, &word) in (0..).zip(words) {
                    m.set(dst_base + lane, word);
                }
            }
            Op::Viewport(axis) => {
                let [scale, offset] = [0, 1].map(|k| f(push[2 * usize::from(axis) + k]));
                m.set(axis, f(m.get(axis)).mul_add(scale, offset).to_bits());
            }
            Op::VaryingAddress(_)
            | Op::VaryingAddressOf(_)
            | Op::WordsAddress(_)
            | Op::WordsAddressOf(_) => {
                slot = match op {
                    Op::VaryingAddress(to) | Op::WordsAddress(to) => to,
                    Op::VaryingAddressOf(r) | Op::WordsAddressOf(r) => m.get(r) as u8,
                    _ => unreachable!(),
                };
                for (r, word) in m.regs.iter_mut().enumerate().take(7).skip(4) {
                    *word = noise(r);
                }
            }
            Op::StoreVarying => {
                out.stored.insert(slot, m.vector());
            }
            Op::StoreVaryingN(lanes @ 1..=4) => {
                // The others are not in memory.
                let mut vector = m.vector();
                vector[usize::from(lanes)..].fill(f32::NAN);
                out.stored.insert(slot, vector);
            }
            Op::StoreIdvsPosition => {
                for (r, word) in ADDRESS {
                    assert_eq!(m.regs[r], word, "r{r} is the address");
                }
                out.stored.insert(0, m.vector());
            }
            Op::Texc {
                dst_base,
                uv,
                desc_reg,
                sr_count,
                ..
            } => {
                let texels = match m.get(desc_reg) >> 24 & 15 {
                    4 => TexelClass::Float,
                    14 => TexelClass::Uint,
                    15 => TexelClass::Sint,
                    other => panic!("number format {other}"),
                };
                let texel = if m.get(desc_reg) & DESCRIPTOR == FETCH {
                    assert_eq!((sr_count, m.get(dst_base)), (1, 0), "level");
                    uv.map(|r| m.get(r) as i32)
                } else {
                    assert_eq!(m.get(desc_reg) >> 18 & 3, 2, "a flat texture");
                    uv.map(|r| (f(m.get(r)) * TEXELS as f32).floor() as i32)
                };
                m.sample(dst_base, texels, texel);
                out.lookups += 1;
            }
            Op::Sample2DInto { dst_base, uv, .. } => {
                let texel = uv.map(|r| (f(m.get(r)) * TEXELS as f32).floor() as i32);
                m.sample(dst_base, TexelClass::Float, texel);
                out.lookups += 1;
            }
            Op::ThreadLocal { reg, offset, store } => {
                if store {
                    m.memory.insert(offset, m.get(reg));
                } else {
                    m.set(reg, m.memory[&offset]);
                }
            }
            Op::BranchIfZero {
                cond,
                invert,
                target,
            } => {
                if (m.get(cond) == 0) != invert {
                    next = Some(target);
                }
            }
            Op::BranchIfAll { cond, target } => {
                if m.get(cond) != 0 && start.company >> (at % 32) & 1 == 0 {
                    next = Some(target);
                }
            }
            Op::Jump { target } => next = Some(target),
            Op::Discard(cmp, a, b) => {
                let (a, b) = (f(m.get(a)), f(m.get(b)));
                killed |= match cmp {
                    DiscardComparison::Equal => a == b,
                    DiscardComparison::NotEqual => a != b,
                    DiscardComparison::Less => a < b,
                    DiscardComparison::LessEqual => a <= b,
                };
            }
            Op::Memory {
                store,
                words,
                reg,
                address,
                place,
            } => {
                let deed = if store {
                    Deed::Store(words)
                } else {
                    Deed::Load(words)
                };
                let data = (reg..reg + words).map(|r| m.get(r)).collect();
                let (thread, _) = start.thread.unwrap();
                let found = thread.act(deed, place, m.get(address), data);
                if !store {
                    for (r, &word) in (reg..reg + words).zip(&found) {
                        m.set(r, word);
                    }
                }
            }
            Op::WorkgroupAddress { dst, src } => {
                let address = SHARED + m.get(src);
                m.set(dst, address);
            }
            Op::Atomic {
                op,
                reg,
                address,
                place,
            } => {
                let (thread, _) = start.thread.unwrap();
                let base = if place == Place::Workgroup { SHARED } else { 0 };
                let address = m.get(address).wrapping_sub(base);
                let data = vec![m.get(reg)];
                let old = thread.act(Deed::Change(op), place, address, data)[0];
                m.set(reg, old);
                m.set(reg + 1, old ^ HALF);
            }
            Op::Exchange {
                compare,
                reg,
                address,
                place,
            } => {
                let op = if compare {
                    Operation::CompSwap
                } else {
                    Operation::Exchange
                };
                let (thread, _) = start.thread.unwrap();
                let data = vec![m.get(reg), m.get(reg + 1)];
                let old = thread.act(Deed::Change(op), place, m.get(address), data)[0];
                m.set(reg, old);
            }
            Op::Fence => {}
            Op::Barrier => start.thread.unwrap().0.wait(),
            Op::End => break,
            Op::BlendTarget(target) => {
                if killed {
                    break;
                }
                if target == 0 {
                    out.color = Some(m.vector());
                } else {
                    out.others.push(m.vector());
                }
                // A blend shader works with some of the registers.
                for r in (0..64).filter(|r| LOST_WITH_BLEND >> r & 1 != 0) {
                    m.regs[r] = noise(r) ^ 0x2545_f491;
                }
            }
            op => panic!("{op:?} is not modelled"),
        }
        if let Some(target) = next {
            let from = std::mem::replace(&mut at, labels[&target]);
            if let Some((_, kept)) = start.jumps.iter().find(|jump| jump.0 == from - 1) {
                // Nobody may rely on what the block would have written.
                for &op in &ops[from..at] {
                    if let Op::ThreadLocal {
                        offset,
                        store: true,
                        ..
                    } = op
                    {
                        let word = noise(64 + usize::from(offset));
                        m.memory.insert(offset, word);
                    }
                    for r in written(op) {
                        if kept >> r & 1 == 0 {
                            m.regs[usize::from(r)] = noise(usize::from(r)) ^ 0x5bd1_e995;
                        }
                    }
                }
            }
        }
    }
    out
}
