//! Convert sRGB components to linear light before area averaging. Each
//! contribution has 24 fractional bits, keeping a 16384² source below 2^53.
//! Thresholds are halfway between adjacent *encoded* values, decoded once.
//! Alpha never uses a transfer curve.
use std::sync::LazyLock;

const ONE: f64 = (1u32 << 24) as f64;

fn linear(code: f64) -> u32 {
    let x = code / 255.;
    let y = if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    };
    (y * ONE).round() as u32
}
pub(super) static DECODE: LazyLock<[u32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| linear(i as f64)));
static CUTS: LazyLock<[u32; 255]> =
    LazyLock::new(|| std::array::from_fn(|i| linear(i as f64 + 0.5)));

pub(super) fn encode(sum: u64, weight: u64) -> u8 {
    CUTS.partition_point(|&cut| u64::from(cut) * weight <= sum) as u8
}

/// The averages of each 2x2 texels of two rows. `linear` is `DECODE`.
pub(super) fn halve(linear: &[u32; 256], above: &[u8], below: &[u8], out: &mut [[u8; 4]]) {
    let above = above.as_chunks::<4>().0.as_chunks::<2>().0;
    let below = below.as_chunks::<4>().0.as_chunks::<2>().0;
    for ((to, [a, b]), [c, d]) in out.iter_mut().zip(above).zip(below) {
        let four = [a, b, c, d];
        for (channel, to) in to[..3].iter_mut().enumerate() {
            let light = four.map(|texel| u64::from(linear[usize::from(texel[channel])]));
            *to = encode(light.iter().sum(), 4);
        }
        let alpha: u32 = four.iter().map(|texel| u32::from(texel[3])).sum();
        to[3] = ((alpha + 2) >> 2) as u8;
    }
}

#[test]
fn all_bytes_round_trip_and_linear_light_is_not_encoded_midgray() {
    for byte in 0..=255u8 {
        for weight in [1, 7 * 13, 16384 * 16384] {
            assert_eq!(
                encode(u64::from(DECODE[byte as usize]) * weight, weight),
                byte
            );
        }
    }
    assert_eq!(encode(u64::from(DECODE[255]), 2), 188);
}
