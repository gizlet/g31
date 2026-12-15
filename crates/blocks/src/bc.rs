//! BC4 and BC5 (RGTC) store independent red and green endpoint tables.
//! BC1 through BC3 have separate capability bits and color semantics.
use super::BlockFormat;
fn endpoint(b: u8, signed: bool) -> i32 {
    if signed {
        i32::from(b as i8).max(-127)
    } else {
        i32::from(b)
    }
}
/// Interpolate before conversion to the destination precision.
fn interpolate(block: &[u8; 8], signed: bool, scale: i32) -> [u16; 16] {
    let a = endpoint(block[0], signed);
    let b = endpoint(block[1], signed);
    let high = if signed { 127 } else { 255 };
    let selectors = u64::from_le_bytes(*block) >> 16;
    std::array::from_fn(|i| {
        let index = ((selectors >> (3 * i)) & 7) as i32;
        let (value, denom) = match index {
            0 => (a, 1),
            1 => (b, 1),
            6 if a <= b => (if signed { -127 } else { 0 }, 1),
            7 if a <= b => (high, 1),
            _ => {
                let d = if a > b { 7 } else { 5 };
                let j = index - 1;
                (a * (d - j) + b * j, d)
            }
        };
        let d = denom * high;
        (value.signum() * ((value.abs() * scale + d / 2) / d)) as u16
    })
}
pub(super) fn rgtc(src: &[u8], signed: bool, dst: &mut [u8]) {
    let stride = src.len() / 4;
    for (c, block) in src.as_chunks::<8>().0.iter().enumerate() {
        let values = interpolate(block, signed, if signed { 32767 } else { 65535 });
        for (p, v) in dst.chunks_exact_mut(stride).zip(values) {
            p[2 * c..2 * c + 2].copy_from_slice(&v.to_le_bytes())
        }
    }
}
fn rgb565(code: u16) -> [u32; 3] {
    let [r, g, b] = [code >> 11, (code >> 5) & 63, code & 31].map(u32::from);
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
    ]
}
pub(super) fn s3tc(src: &[u8], format: BlockFormat, dst: &mut [u8]) {
    let color = src.last_chunk::<8>().unwrap();
    let a = u16::from_le_bytes([color[0], color[1]]);
    let b = u16::from_le_bytes([color[2], color[3]]);
    let three = src.len() == 8 && a <= b;
    let (x, y) = (rgb565(a), rgb565(b));
    let blend =
        |i: u32, n: u32| -> [u32; 3] { std::array::from_fn(|j| (x[j] * (n - i) + y[j] * i) / n) };
    let choices = if three {
        [x, y, blend(1, 2), [0; 3]]
    } else {
        [x, y, blend(1, 3), blend(2, 3)]
    };
    let alpha = match format {
        BlockFormat::Bc2Rgba => {
            std::array::from_fn(|i| u16::from((src[i / 2] >> (4 * (i % 2))) & 15) * 17)
        }
        BlockFormat::Bc3Rgba => interpolate(src.first_chunk().unwrap(), false, 255),
        _ => [255; 16],
    };
    for (i, p) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let index = ((color[4 + i / 4] >> (2 * (i % 4))) & 3) as usize;
        p[..3].copy_from_slice(&choices[index].map(|x| x as u8));
        p[3] = if three && index == 3 && format == BlockFormat::Bc1Rgba {
            0
        } else {
            alpha[i] as u8
        };
    }
}
