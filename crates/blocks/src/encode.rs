use super::{BlockFormat, Error, Format};

// A descending endpoint pair selects the eight-value RGTC palette. Use
// exact integer distances before rounding to the nearest of seven steps.
// The largest error is half one step and both endpoints remain exact.
fn channel(values: [i32; 16]) -> [u8; 8] {
    let high = *values.iter().max().unwrap();
    let low = *values.iter().min().unwrap();
    let mut packed = u64::from(high as u8) | (u64::from(low as u8) << 8);
    let span = high - low;
    if span != 0 {
        for (i, v) in values.into_iter().enumerate() {
            let step = ((high - v) * 7 + span / 2) / span;
            let selector = match step {
                0 => 0,
                7 => 1,
                _ => step + 1,
            };
            packed |= (selector as u64) << (16 + 3 * i);
        }
    }
    packed.to_le_bytes()
}

/// Encode one tightly packed RGBA8 level into BC4 (red) or BC5 (red
/// then green). Signed formats take SNORM8 bit patterns and canonicalize
/// -128 to -127. Partial blocks replicate the nearest edge texel.
pub fn encode_rgtc(
    format: BlockFormat,
    size: [u32; 2],
    rgba: &[u8],
    output: &mut [u8],
) -> Result<(), Error> {
    use BlockFormat::*;
    let signed = match format {
        Bc4 | Bc5 => false,
        Bc4Snorm | Bc5Snorm => true,
        _ => return Err(Error::InvalidTarget),
    };
    if rgba.len() != Format::Rgba8.level_bytes(size)? || output.len() != format.level_bytes(size)? {
        return Err(Error::InvalidExtent);
    }
    let [width, height] = size.map(|n| n as usize);
    let columns = width.div_ceil(4);
    for (i, block) in output
        .chunks_exact_mut(format.block_bytes() as usize)
        .enumerate()
    {
        let x0 = 4 * (i % columns);
        let y0 = 4 * (i / columns);
        for (c, dst) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *dst = channel(std::array::from_fn(|j| {
                let x = (x0 + j % 4).min(width - 1);
                let y = (y0 + j / 4).min(height - 1);
                let byte = rgba[(y * width + x) * 4 + c];
                if signed {
                    i32::from(byte as i8).max(-127)
                } else {
                    i32::from(byte)
                }
            }));
        }
    }
    Ok(())
}
