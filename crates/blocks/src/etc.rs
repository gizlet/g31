//! ETC2 selector bits and EAC indices run down columns. Colors in the
//! output buffer are always row-major and retain their transfer encoding.
use g31_bifrost::texture::BlockFormat;

// Positive modifiers. The negative half is their one's complement.
const MOD: [[i32; 4]; 16] = [
    [2, 5, 8, 14],
    [2, 6, 9, 12],
    [1, 4, 7, 12],
    [1, 3, 5, 12],
    [2, 5, 7, 11],
    [2, 6, 8, 10],
    [3, 6, 7, 10],
    [2, 4, 7, 10],
    [1, 5, 7, 9],
    [1, 4, 7, 9],
    [1, 3, 7, 9],
    [1, 4, 6, 9],
    [2, 3, 6, 9],
    [0, 1, 2, 9],
    [3, 5, 7, 8],
    [2, 4, 6, 8],
];

fn column(i: usize) -> usize {
    4 * (i % 4) + i / 4
}
fn modifier(bits: u64, i: usize) -> i32 {
    let index = (bits >> (45 - 3 * column(i))) as usize & 7;
    let m = MOD[(bits >> 48) as usize & 15][index % 4];
    if index < 4 { !m } else { m }
}

pub(super) fn eac(src: &[u8], signed: bool, dst: &mut [u8]) {
    let stride = src.len() / 4;
    for (c, block) in src.as_chunks::<8>().0.iter().enumerate() {
        let bits = u64::from_be_bytes(*block);
        let scale = (i32::from(block[1] >> 4) * 8).max(1);
        let base = if signed {
            i32::from(block[0] as i8).max(-127) * 8
        } else {
            i32::from(block[0]) * 8 + 4
        };
        for (i, p) in dst.chunks_exact_mut(stride).enumerate() {
            let v = base + modifier(bits, i) * scale;
            let expanded = if signed {
                let v = v.clamp(-1023, 1023);
                let m = v.abs();
                v.signum() * ((m << 5) | (m >> 5))
            } else {
                let v = v.clamp(0, 2047);
                (v << 5) | (v >> 6)
            };
            p[c * 2..c * 2 + 2].copy_from_slice(&(expanded as u16).to_le_bytes());
        }
    }
}
const INTENSITY: [[i32; 2]; 8] = [
    [2, 8],
    [5, 17],
    [9, 29],
    [13, 42],
    [18, 60],
    [24, 80],
    [33, 106],
    [47, 183],
];
const DISTANCES: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];
type Rgb = [i32; 3];
enum Paint {
    Split {
        colors: [Rgb; 2],
        tables: [usize; 2],
        vertical: bool,
    },
    Palette([Rgb; 4]),
    Plane {
        origin: Rgb,
        right: Rgb,
        down: Rgb,
    },
}
fn rgb(bits: u64, punch: bool) -> Paint {
    let get = |s: u32, n: u32| ((bits >> s) & ((1 << n) - 1)) as i32;
    let a = [get(59, 5), get(51, 5), get(43, 5)];
    let mut b = a;
    for (k, low) in [56, 48, 40].into_iter().enumerate() {
        b[k] += (get(low, 3) ^ 4) - 4;
    }
    let adjust = |c: Rgb, d: i32| c.map(|v| v + d);
    let nibble = |v: Rgb| v.map(|x| x * 17);
    let valid = |x| (0..32).contains(&x);
    let colors = if !punch && get(33, 1) == 0 {
        [
            nibble([get(60, 4), get(52, 4), get(44, 4)]),
            nibble([get(56, 4), get(48, 4), get(40, 4)]),
        ]
    } else if !valid(b[0]) {
        let a = nibble([get(59, 2) * 4 + get(56, 2), get(52, 4), get(48, 4)]);
        let b = nibble([get(44, 4), get(40, 4), get(36, 4)]);
        let distance = DISTANCES[(get(34, 2) * 2 + get(32, 1)) as usize];
        return Paint::Palette([a, adjust(b, distance), b, adjust(b, -distance)]);
    } else if !valid(b[1]) {
        let a = nibble([
            get(59, 4),
            get(56, 3) * 2 + get(52, 1),
            get(51, 1) * 8 + get(47, 3),
        ]);
        let b = nibble([get(43, 4), get(39, 4), get(35, 4)]);
        let distance = DISTANCES[(get(34, 1) * 4 + get(32, 1) * 2 + i32::from(a >= b)) as usize];
        return Paint::Palette([
            adjust(a, distance),
            adjust(a, -distance),
            adjust(b, distance),
            adjust(b, -distance),
        ]);
    } else if !valid(b[2]) {
        let expand = |r: i32, g: i32, b: i32| {
            [
                (r << 2) | (r >> 4),
                (g << 1) | (g >> 6),
                (b << 2) | (b >> 4),
            ]
        };
        return Paint::Plane {
            origin: expand(
                get(57, 6),
                get(56, 1) * 64 + get(49, 6),
                get(48, 1) * 32 + get(43, 2) * 8 + get(39, 3),
            ),
            right: expand(get(34, 5) * 2 + get(32, 1), get(25, 7), get(19, 6)),
            down: expand(get(13, 6), get(6, 7), get(0, 6)),
        };
    } else {
        [a, b].map(|v| v.map(|x| (x << 3) | (x >> 2)))
    };
    Paint::Split {
        colors,
        tables: [get(37, 3) as usize, get(34, 3) as usize],
        vertical: get(32, 1) == 0,
    }
}

pub(super) fn decode(format: BlockFormat, src: &[u8], dst: &mut [u8]) {
    let bits = u64::from_be_bytes(src.last_chunk().copied().unwrap());
    let punch = format == BlockFormat::Etc2Rgb8A1;
    let paint = rgb(bits, punch);
    let transparent = punch && bits & (1u64 << 33) == 0 && !matches!(paint, Paint::Plane { .. });
    let alpha = if src.len() == 16 {
        Some(u64::from_be_bytes(src.first_chunk().copied().unwrap()))
    } else {
        None
    };
    for (i, texel) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let s = (bits >> column(i)) as usize;
        let index = (s & 1) | ((s >> 15) & 2);
        if transparent && index == 2 {
            *texel = [0; 4];
            continue;
        }
        let (x, y) = ((i % 4) as i32, (i / 4) as i32);
        let color = match &paint {
            Paint::Palette(p) => p[index],
            Paint::Plane {
                origin: o,
                right: h,
                down: v,
            } => std::array::from_fn(|j| o[j] + ((x * (h[j] - o[j]) + y * (v[j] - o[j]) + 2) >> 2)),
            Paint::Split {
                colors,
                tables,
                vertical,
            } => {
                let half = usize::from(if *vertical { x >= 2 } else { y >= 2 });
                let m = if transparent && index == 0 {
                    0
                } else {
                    INTENSITY[tables[half]][index & 1]
                };
                colors[half].map(|v| if index >= 2 { v - m } else { v + m })
            }
        };
        let a = alpha.map_or(255, |bits| {
            i32::from(src[0]) + i32::from(src[1] >> 4) * modifier(bits, i)
        });
        *texel = [color[0], color[1], color[2], a].map(|v| v.clamp(0, 255) as u8);
    }
}
