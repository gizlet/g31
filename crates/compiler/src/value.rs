//! What operations make of the words of their operands, for the CPU.
use crate::Expr;
use g31_bifrost::isa::{Bitwise, FloatCmp};

fn f(word: u32) -> f32 {
    f32::from_bits(word)
}

/// A number from 0.75 to 1.5 and an exponent of two.
pub(crate) fn split(number: f32) -> (f32, i32) {
    if number == 0.0 {
        // Then the logarithm is inf * (0 - 1) + 0.
        return (0.0, 0);
    }
    let e = (number / 0.75).log2().floor() as i32;
    (number / (e as f32).exp2(), e)
}

pub(crate) fn scaled(number: f32, exponent: i32) -> f32 {
    (f64::from(number) * f64::from(exponent.clamp(-300, 300)).exp2()) as f32
}

/// The tables hold a full turn in 64 steps.
pub(crate) fn turn(index: u32) -> f32 {
    (index & 63) as f32 * std::f32::consts::PI / 32.0
}

impl Expr {
    /// What an operation makes of the words that `of` gives for its operands. Roots, turns
    /// and logarithms can differ from those of the hardware in the last bits, and for
    /// fragments all pixels of a quad are the same. None for what comes from outside.
    pub(crate) fn value(self, of: &mut impl FnMut(usize) -> u32) -> Option<u32> {
        Some(match self {
            Self::GlobalInvocationX | Self::Input(..) | Self::UniformLoad { .. } => return None,
            Self::Literal(_, word) => word,
            Self::IAdd(a, b) | Self::SAdd(a, b) => of(a).wrapping_add(of(b)),
            Self::ISub(a, b) | Self::SSub(a, b) => of(a).wrapping_sub(of(b)),
            Self::IMul(a, b) | Self::SMul(a, b) => of(a).wrapping_mul(of(b)),
            Self::ToSigned(a) | Self::ToUnsigned(a) | Self::Exact(a) => of(a),
            Self::Bitwise(op, a, b) => {
                let (a, b) = (of(a), of(b));
                match op {
                    Bitwise::And => a & b,
                    Bitwise::Or => a | b,
                    Bitwise::Xor => a ^ b,
                    Bitwise::Shl => a << (b & 31),
                    Bitwise::Shr => a >> (b & 31),
                    Bitwise::AShr => ((a as i32) >> (b & 31)) as u32,
                }
            }
            Self::IntegerToFloat { input, signed } => {
                let v = of(input);
                if signed { v as i32 as f32 } else { v as f32 }.to_bits()
            }
            Self::FloatToInt { input, signed } => {
                let v = f(of(input));
                if signed { v as i32 as u32 } else { v as u32 }
            }
            Self::FloatToIntNearest(a) => f(of(a)).round_ties_even() as i32 as u32,
            Self::FAdd(a, b) => (f(of(a)) + f(of(b))).to_bits(),
            Self::FSub(a, b) => (f(of(a)) - f(of(b))).to_bits(),
            Self::FMul(a, b) => (f(of(a)) * f(of(b))).to_bits(),
            Self::FMin(a, b) => f(of(a)).min(f(of(b))).to_bits(),
            Self::FMax(a, b) => f(of(a)).max(f(of(b))).to_bits(),
            Self::Fma(a, b, c) => f(of(a)).mul_add(f(of(b)), f(of(c))).to_bits(),
            Self::FNma(a, b, c) => (-f(of(a))).mul_add(f(of(b)), f(of(c))).to_bits(),
            Self::FAbs(a) => f(of(a)).abs().to_bits(),
            Self::Floor(a) => f(of(a)).floor().to_bits(),
            Self::RoundEven(a) => f(of(a)).round_ties_even().to_bits(),
            Self::Reciprocal(a) => f(of(a)).recip().to_bits(),
            Self::ReciprocalSqrt(a) => f(of(a)).sqrt().recip().to_bits(),
            Self::SinTable(a) => turn(of(a)).sin().to_bits(),
            Self::CosTable(a) => turn(of(a)).cos().to_bits(),
            Self::Bits(bits, a) => bits.of(of(a)),
            Self::Scale(a, exponent) => scaled(f(of(a)), of(exponent) as i32).to_bits(),
            Self::ClampIndex { input, limit } => {
                Some(of(input)).filter(|v| *v < limit).unwrap_or(0)
            }
            Self::FCompare(cmp, a, b) => {
                let (a, b) = (of(a), of(b));
                let holds = match cmp {
                    FloatCmp::Eq => f(a) == f(b),
                    FloatCmp::Gt => f(a) > f(b),
                    FloatCmp::Ge => f(a) >= f(b),
                    FloatCmp::IEq => a == b,
                    FloatCmp::SGt => a as i32 > b as i32,
                    FloatCmp::SGe => a as i32 >= b as i32,
                    FloatCmp::UGt => a > b,
                    FloatCmp::UGe => a >= b,
                };
                f32::from(u8::from(holds)).to_bits()
            }
            Self::FSelect { cond, yes, no } => {
                let taken = f(of(cond)) > 0.0;
                of(if taken { yes } else { no })
            }
            Self::FExp { fixed, .. } => {
                let fixed = of(fixed) as i32;
                (f64::from(fixed) / f64::from(1 << 24)).exp2() as f32
            }
            .to_bits(),
            // Together these make log2(m) + e for a number m * 2^e, with m
            // from 0.75 to 1.5.
            Self::FrexpeLog(a) => split(f(of(a))).1 as u32,
            Self::FAddLScale(a, x) => (f(of(a)) + split(f(of(x))).0).to_bits(),
            Self::FLogD(a) => {
                let m = split(f(of(a))).0;
                if m == 1.0 {
                    std::f32::consts::LOG2_E
                } else {
                    m.log2() / (m - 1.0)
                }
            }
            .to_bits(),
            Self::LaneId => 0,
            Self::ClperOld(a, _) => of(a),
        })
    }
}
