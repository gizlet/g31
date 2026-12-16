//! Use the original binary32 operation, including its signed-zero operand.
//! Skip exceptional values and hosts without normal nearest-even arithmetic.

pub(super) fn supported() -> bool {
    use std::hint::black_box as operand;
    let half = operand(f32::EPSILON * 0.5);
    operand(1.) + half == 1.
        && operand(1. + f32::EPSILON) + half == 1. + 2. * f32::EPSILON
        && (operand(f32::MIN_POSITIVE) * 0.5).to_bits() == 0x0040_0000
}

fn normal(x: f32) -> Option<f32> {
    (x.is_normal() || x.to_bits() & 0x7fff_ffff == 0).then_some(x)
}

pub(super) fn integer(word: u32, signed: bool) -> Option<u32> {
    let n = if signed {
        i64::from(word as i32)
    } else {
        i64::from(word)
    };
    (n.unsigned_abs() <= 1 << 24).then(|| (n as f32).to_bits())
}

pub(super) fn even(bits: u32) -> Option<u32> {
    Some(normal(f32::from_bits(bits))?.round_ties_even().to_bits())
}

pub(super) fn fma(x: u32, y: u32, z: u32) -> Option<u32> {
    let a = normal(f32::from_bits(x))?;
    let b = normal(f32::from_bits(y))?;
    let c = normal(f32::from_bits(z))?;
    Some(normal(a.mul_add(b, c))?.to_bits())
}
