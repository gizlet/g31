use super::sequence::Range;

pub(super) struct Grid {
    w: u32,
    h: u32,
    dual: bool,
    pub plane: Option<usize>,
    pub partition_count: usize,
    pub seed: u32,
    pub modes: [u32; 4],
    pub colors: [u8; 18],
    pub weights: [u8; 64],
}

fn part_bits(x: u128, offset: u32, width: u32) -> u32 {
    ((x >> offset) & ((1 << width) - 1)) as u32
}

impl Grid {
    pub(super) fn parse(bits: u128, [width, height]: [u32; 2]) -> Option<Self> {
        let m = bits as u32;
        let mut dual = m & 1024 != 0;
        let mut high = m & 512 != 0;
        let a = (m >> 5) & 3;
        let b = (m >> 7) & 3;
        let (w, h, precision) = if m & 3 != 0 {
            let (w, h) = match (m >> 2) & 3 {
                0 => (4 + b, 2 + a),
                1 => (8 + b, 2 + a),
                2 => (2 + a, 8 + b),
                _ if b < 2 => (2 + a, 6 + b),
                _ => (b, 2 + a),
            };
            (w, h, m & 3)
        } else {
            let (w, h) = match b {
                0 => (12, 2 + a),
                1 => (2 + a, 12),
                2 => {
                    high = false;
                    dual = false;
                    (6 + a, 6 + ((m >> 9) & 3))
                }
                _ if a == 0 => (6, 10),
                _ if a == 1 => (10, 6),
                _ => return None,
            };
            (w, h, (m >> 2) & 3)
        };
        let count = w * h * (1 + u32::from(dual));
        if precision == 0 || w > width || h > height || count > 64 {
            return None;
        }
        let index = (precision - 1) * 2 + ((m >> 4) & 1) + 6 * u32::from(high);
        let levels = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32][index as usize];
        let range = Range::for_levels(levels);
        let weight_bits = range.size(count);
        if !(24..=96).contains(&weight_bits) {
            return None;
        }
        let n = ((m >> 11) & 3) + 1;
        if n == 4 && dual {
            return None;
        }
        let mut top = 128 - weight_bits;
        let mut modes = [0; 4];
        let start = if n == 1 {
            modes[0] = (m >> 13) & 15;
            17
        } else {
            let low = (m >> 23) & 63;
            if low & 3 == 0 {
                modes.fill(low >> 2);
            } else {
                let extra = 3 * n - 4;
                top -= extra;
                let packed = (low >> 2) | (part_bits(bits, top, extra) << 4);
                let base = (low & 3) - 1;
                for i in 0..n {
                    let class = base + ((packed >> i) & 1);
                    modes[i as usize] = 4 * class + ((packed >> (n + 2 * i)) & 3);
                }
            }
            29
        };
        let plane = if dual {
            top -= 2;
            Some(part_bits(bits, top, 2) as usize)
        } else {
            None
        };
        let partition_count = n as usize;
        let values = modes[..partition_count]
            .iter()
            .map(|&m| (m / 4 + 1) * 2)
            .sum::<u32>();
        if values > 18 || top <= start {
            return None;
        }
        let limits = [
            256, 192, 160, 128, 96, 80, 64, 48, 40, 32, 24, 20, 16, 12, 10, 8, 6,
        ];
        let colors_range = limits
            .into_iter()
            .map(Range::for_levels)
            .find(|r| r.size(values) <= top - start)?;
        let mut colors = [0; 18];
        colors_range.unpack(bits >> start, &mut colors[..values as usize], false);
        let mut weights = [0; 64];
        range.unpack(bits.reverse_bits(), &mut weights[..count as usize], true);
        Some(Self {
            w,
            h,
            dual,
            plane,
            partition_count,
            seed: (m >> 13) & 1023,
            modes,
            colors,
            weights,
        })
    }
    pub(super) fn weight(&self, pos: [u32; 2], dims: [u32; 2], plane: usize) -> u32 {
        let scaled = |axis: usize, m: u32| {
            let n = dims[axis];
            let t = ((1024 + n / 2) / (n - 1)) * pos[axis];
            (t * (m - 1) + 32) >> 6
        };
        let x = scaled(0, self.w);
        let y = scaled(1, self.h);
        let (s, t) = (x & 15, y & 15);
        let corner = (s * t + 8) >> 4;
        let coefs = [16 + corner - s - t, s - corner, t - corner, corner];
        let mut sum = 8;
        for (offset, weight) in coefs.into_iter().enumerate() {
            if weight == 0 {
                continue;
            }
            let col = ((x >> 4) + (offset as u32 & 1)).min(self.w - 1);
            let row = ((y >> 4) + (offset as u32 >> 1)).min(self.h - 1);
            let idx = ((row * self.w + col) as usize) * (1 + usize::from(self.dual)) + plane;
            sum += weight * u32::from(self.weights[idx]);
        }
        sum >> 4
    }
}

/// Procedural 2D partition coefficients. The hash uses wrapping u32
/// arithmetic. Ties are resolved in favor of the first partition.
pub(super) struct Pattern {
    coeff: [[u32; 3]; 4],
    count: usize,
}
impl Pattern {
    pub(super) fn new(grid: &Grid, small: bool) -> Self {
        let count = grid.partition_count;
        let seed = grid.seed + 1024 * (count as u32 - 1);
        let mut h = seed ^ (seed >> 15);
        h = h
            .wrapping_mul(1u32.wrapping_sub(1 << 17))
            .wrapping_mul(129 * 17);
        h ^= h >> 5;
        h = h.wrapping_mul(65537);
        h ^= h >> 7;
        h ^= h >> 3;
        h ^= h << 6;
        h ^= h >> 17;
        let mut shift = [
            if seed & 2 == 0 { 5 } else { 4 },
            if count == 3 { 6 } else { 5 },
        ];
        if seed & 1 == 0 {
            shift.swap(0, 1);
        }
        let coeff = std::array::from_fn(|i| {
            let k = |axis: usize| {
                let v = (h >> (8 * i + 4 * axis)) & 15;
                ((v * v) >> shift[axis]) << u32::from(small)
            };
            [k(0), k(1), (h >> (14 - i * 4)) & 63]
        });
        Self { coeff, count }
    }
    pub(super) fn at(&self, [x, y]: [u32; 2]) -> usize {
        let mut best = 0;
        let mut peak = 0;
        for (i, [u, v, bias]) in self.coeff[..self.count].iter().enumerate() {
            let f = (x * u + y * v + bias) & 63;
            if f > peak {
                peak = f;
                best = i;
            }
        }
        best
    }
}
