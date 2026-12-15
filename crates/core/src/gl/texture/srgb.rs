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
