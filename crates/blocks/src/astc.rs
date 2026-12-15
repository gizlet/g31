//! ASTC 2D LDR, including void extents, multiple partitions and dual
//! weight planes. See Khronos Data Format Specification, ASTC chapter.
mod endpoints;
mod grid;
mod sequence;
use grid::{Grid, Pattern};
const ERROR: [u16; 4] = [65535, 0, 65535, 65535];

/// LDR linear decode uses UNORM16 / 65536 truncated toward zero, with
/// the maximum promoted to exactly 1.0. Account for half subnormals.
fn half(x: u16) -> u16 {
    match x {
        65535 => 0x3c00,
        0..=3 => x << 8,
        _ => {
            let power = x.ilog2();
            let sig = if power >= 10 {
                x >> (power - 10)
            } else {
                x << (10 - power)
            };
            (((power - 1) as u16) << 10) | (sig & 1023)
        }
    }
}
fn constant(bits: u128) -> [u16; 4] {
    let valid = (bits >> 10) & 3 == 3 && bits & (1 << 9) == 0;
    let extent = (bits as u64) >> 12;
    let [a, b, c, d] = std::array::from_fn(|i| (extent >> (13 * i)) & 8191);
    if valid && (extent == (1 << 52) - 1 || a < b && c < d) {
        std::array::from_fn(|i| (bits >> (64 + 16 * i)) as u16)
    } else {
        ERROR
    }
}

fn store(texel: &mut [u8], color: [u16; 4], srgb: bool) {
    if srgb {
        texel.copy_from_slice(&color.map(|c| (c >> 8) as u8));
    } else {
        for (component, value) in texel.as_chunks_mut::<2>().0.iter_mut().zip(color) {
            *component = half(value).to_le_bytes();
        }
    }
}

pub(super) fn decode(src: &[u8], dims: [u32; 2], srgb: bool, out: &mut [u8]) {
    let bits = u128::from_le_bytes(src.try_into().unwrap());
    let bytes = if srgb { 4 } else { 8 };
    let void = bits & 511 == 508;
    let Some(grid) = (!void).then(|| Grid::parse(bits, dims)).flatten() else {
        let rgba = if void { constant(bits) } else { ERROR };
        for texel in out.chunks_exact_mut(bytes) {
            store(texel, rgba, srgb);
        }
        return;
    };
    let pattern = Pattern::new(&grid, dims[0] * dims[1] < 31);
    let mut at = 0;
    let mut colors = [None; 4];
    for (dst, mode) in colors[..grid.partition_count].iter_mut().zip(grid.modes) {
        *dst = endpoints::endpoints(mode, &grid.colors[at..]);
        at += (2 * (mode / 4 + 1)) as usize;
    }
    for (i, dst) in out.chunks_exact_mut(bytes).enumerate() {
        let pos = [i as u32 % dims[0], i as u32 / dims[0]];
        let Some([a, b]) = colors[pattern.at(pos)] else {
            store(dst, ERROR, srgb);
            continue;
        };
        let primary = grid.weight(pos, dims, 0);
        let secondary = grid.plane.map_or(primary, |_| grid.weight(pos, dims, 1));
        let expand = |v: u8| u32::from(v) * 256 + if srgb { 128 } else { u32::from(v) };
        let value = std::array::from_fn(|lane| {
            let t = if Some(lane) == grid.plane {
                secondary
            } else {
                primary
            };
            ((expand(a[lane]) * (64 - t) + expand(b[lane]) * t + 32) >> 6) as u16
        });
        store(dst, value, srgb);
    }
}
