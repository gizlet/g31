//! V7 formats 0, 2, 4, 7, 10, 11. The first and second halves each
//! split their third tuple between two words. The low nibble of EC0
//! lives in each referencing tuple's FAU selector. No PC modifier.
use super::{HEADER, LOW75, Word};
const LOW45: u128 = (1 << 45) - 1;
const LOW30: u128 = (1 << 30) - 1;

pub(super) fn encode([a, b, c, d, e, f, g, h]: [u128; 8], literal: u64) -> [Word; 6] {
    let ec = u128::from(literal >> 4);
    [
        (HEADER << 83 | (a & LOW75) << 8 | 0x28 | (a >> 75)).to_le_bytes(),
        ((c & LOW45) << 83 | (b & LOW75) << 8 | 0x20 | (b >> 75)).to_le_bytes(),
        ((c >> 75) << 125 | (d >> 75) << 122 | ((c >> 45) & LOW30) << 83 | (d & LOW75) << 8 | 1)
            .to_le_bytes(),
        ((f & LOW45) << 83 | (e & LOW75) << 8 | 0x60 | (e >> 75)).to_le_bytes(),
        ((ec & 0x7fff) << 113
            | ((f >> 45) & LOW30) << 83
            | (g & LOW75) << 8
            | 0xc0
            | (g >> 75) << 3
            | (f >> 75))
            .to_le_bytes(),
        ((ec >> 15) << 83 | (h & LOW75) << 8 | 0x58 | (h >> 75)).to_le_bytes(),
    ]
}
pub(super) fn decode(raw: &[Word; 6], literal: u64) -> Option<[u128; 8]> {
    let [a, b, d, e, g, h] = raw.map(u128::from_le_bytes);
    let ordinary = |w: u128| w >> 8 & LOW75 | (w & 7) << 75;
    let t = [
        ordinary(a),
        ordinary(b),
        b >> 83 | (d >> 83 & LOW30) << 45 | (d >> 125) << 75,
        d >> 8 & LOW75 | (d >> 122 & 7) << 75,
        ordinary(e),
        e >> 83 | (g >> 83 & LOW30) << 45 | (g & 7) << 75,
        g >> 8 & LOW75 | (g >> 3 & 7) << 75,
        ordinary(h),
    ];
    (encode(t, literal) == *raw).then_some(t)
}
