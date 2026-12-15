//! Bounded integer sequences. Packed trits and quints are interleaved
//! with the low binary digits and zero-extended in a partial final group.
#[derive(Clone, Copy)]
pub(super) struct Range {
    bits: u32,
    radix: u32,
}

impl Range {
    pub(super) fn for_levels(levels: u32) -> Self {
        let bits = levels.trailing_zeros();
        Self {
            bits,
            radix: levels >> bits,
        }
    }
    pub(super) fn size(self, count: u32) -> u32 {
        self.bits * count
            + match self.radix {
                3 => (8 * count).div_ceil(5),
                5 => (7 * count).div_ceil(3),
                _ => 0,
            }
    }
    pub(super) fn unpack(self, mut stream: u128, dst: &mut [u8], weights: bool) {
        let splits: &[u32] = match self.radix {
            3 => &[2, 2, 1, 2, 1],
            5 => &[3, 2, 2],
            _ => &[0],
        };
        let mut take = |n: u32| {
            let v = (stream & ((1u128 << n) - 1)) as u32;
            stream >>= n;
            v
        };
        for chunk in dst.chunks_mut(splits.len()) {
            let mut high = 0;
            let mut shift = 0;
            for (v, &n) in chunk.iter_mut().zip(splits) {
                *v = take(self.bits) as u8;
                high |= take(n) << shift;
                shift += n;
            }
            let digits = match self.radix {
                3 => trits(high),
                5 => quints(high),
                _ => [0; 5],
            };
            for (value, digit) in chunk.iter_mut().zip(digits) {
                let low = u32::from(*value);
                *value = if weights {
                    let w = self.weight(low, digit);
                    (w + u32::from(w > 32)) as u8
                } else {
                    self.color(low, digit) as u8
                };
            }
        }
    }
    fn repeat(self, low: u32, width: u32) -> u32 {
        let mut out = low;
        let mut size = self.bits;
        while size < width {
            out = (out << self.bits) | low;
            size += self.bits;
        }
        out >> (size - width)
    }
    fn weight(self, low: u32, digit: u32) -> u32 {
        let h = low >> 1;
        let (factor, bias) = match (self.radix, self.bits) {
            (1, _) => return self.repeat(low, 6),
            (3, 0) => return [0, 32, 63][digit as usize],
            (5, 0) => return [0, 16, 32, 47, 63][digit as usize],
            (3, 1) => (50, 0),
            (5, 1) => (28, 0),
            (3, 2) => (23, h * 69),
            (5, 2) => (13, h * 66),
            (3, 3) => (11, h * 33),
            _ => unreachable!(),
        };
        let invert = (low & 1) * 127;
        ((digit * factor + bias) ^ invert) >> 2 | (invert & 32)
    }
    fn color(self, low: u32, digit: u32) -> u32 {
        if self.radix == 1 {
            return self.repeat(low, 8);
        }
        let h = low >> 1;
        let (factor, bias) = match (self.radix, self.bits) {
            (3, 1) => (204, 0),
            (5, 1) => (113, 0),
            (3, 2) => (93, h * 278),
            (5, 2) => (54, h * 268),
            (3, 3) => (44, h * 133),
            (5, 3) => (26, h * 130 + (h >> 1)),
            (3, 4) => (22, h * 65),
            (5, 4) => (13, (h << 6) + (h >> 1)),
            (3, 5) => (11, (h << 5) + (h >> 2)),
            (5, 5) => (6, (h << 5) + (h >> 3)),
            (3, 6) => (5, (h << 4) + (h >> 4)),
            _ => unreachable!(),
        };
        let invert = (low & 1) * 511;
        ((digit * factor + bias) ^ invert) >> 2 | (invert & 128)
    }
}

fn trits(v: u32) -> [u32; 5] {
    let (c, d, e) = if v & 28 == 28 {
        ((v & 3) | ((v >> 3) & 28), 2, 2)
    } else {
        let d = (v >> 5) & 3;
        if d == 3 {
            (v & 31, v >> 7, 2)
        } else {
            (v & 31, d, v >> 7)
        }
    };
    let lo = c & 3;
    let mid = (c >> 2) & 3;
    let [a, b, c] = if lo == 3 {
        [mid.min(2), c >> 4, 2]
    } else if mid == 3 {
        [lo, 2, 2]
    } else {
        [lo, mid, c >> 4]
    };
    [a, b, c, d, e]
}
fn quints(v: u32) -> [u32; 5] {
    if v & 6 == 6 && v < 32 {
        return [4, 4, if v & 1 == 1 { 4 } else { v >> 3 }, 0, 0];
    }
    let (c, z) = if v & 6 == 6 {
        ((v & 25) | ((!v >> 4) & 6), 4)
    } else {
        (v & 31, v >> 5)
    };
    let [x, y] = if c & 7 == 5 {
        [c >> 3, 4]
    } else {
        [c & 7, c >> 3]
    };
    [x, y, z, 0, 0]
}

#[test]
fn all_packed_digits_are_legal_and_cover_the_full_product() {
    use std::collections::BTreeSet;
    let t = (0..256).map(trits).collect::<BTreeSet<_>>();
    let q = (0..128).map(quints).collect::<BTreeSet<_>>();
    assert_eq!(t.len(), 243);
    assert_eq!(q.len(), 125);
    assert!(t.iter().flatten().all(|&v| v < 3));
    assert!(q.iter().flatten().all(|&v| v < 5));
}
