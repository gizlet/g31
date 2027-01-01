//! Host-side materialization of block-compressed LDR textures when an
//! individual renderer lacks a matching native sampling format.
#![forbid(unsafe_code)]
mod astc;
mod bc;
mod encode;
mod etc;
pub use encode::encode_rgtc;
use g31_bifrost::Error;
use g31_bifrost::texture::{BlockFormat, Format};

/// Translate VkFormat values from the pinned Vulkan registry to storage and sRGB state.
/// BC6H and BC7 have no fallback here.
pub fn vulkan_format(token: u32) -> Option<(Format, bool)> {
    use BlockFormat::*;
    let block = match token {
        37 | 43 => return Some((Format::Rgba8, token == 43)),
        44 | 50 => return Some((Format::Bgra8, token == 50)),
        131 | 132 => Bc1Rgb,
        133 | 134 => Bc1Rgba,
        135 | 136 => Bc2Rgba,
        137 | 138 => Bc3Rgba,
        139 => Bc4,
        140 => Bc4Snorm,
        141 => Bc5,
        142 => Bc5Snorm,
        143 => Bc6hUfloat,
        144 => Bc6hSfloat,
        145 | 146 => Bc7,
        147 | 148 => Etc2Rgb8,
        149 | 150 => Etc2Rgb8A1,
        151 | 152 => Etc2Rgba8,
        153 => EacR11,
        154 => EacR11Snorm,
        155 => EacRg11,
        156 => EacRg11Snorm,
        157..=184 => {
            let (width, height) = [
                (4, 4),
                (5, 4),
                (5, 5),
                (6, 5),
                (6, 6),
                (8, 5),
                (8, 6),
                (8, 8),
                (10, 5),
                (10, 6),
                (10, 8),
                (10, 10),
                (12, 10),
                (12, 12),
            ][((token - 157) / 2) as usize];
            Astc { width, height }
        }
        _ => return None,
    };
    let srgb = matches!(token, 131..=138 | 145..=152 | 157..=184) && token.is_multiple_of(2);
    Some((Format::Block(block), srgb))
}

/// Return the native uncompressed storage used for the fallback. The sRGB
/// transfer is performed once by the sampler, after unpacking block colors.
pub fn decoded_format(format: BlockFormat, srgb: bool) -> Option<Format> {
    use BlockFormat::*;
    if !format.valid(srgb) {
        return None;
    }
    Some(match format {
        Astc { .. } if !srgb => Format::Rgba16Float,
        Bc4 | EacR11 => Format::R16Unorm,
        Bc4Snorm | EacR11Snorm => Format::R16Snorm,
        Bc5 | EacRg11 => Format::Rg16Unorm,
        Bc5Snorm | EacRg11Snorm => Format::Rg16Snorm,
        Bc6hUfloat | Bc6hSfloat | Bc7 => return None,
        _ => Format::Rgba8,
    })
}

/// Decode an entire, tightly packed two-dimensional level. Validate both
/// spans before modifying the destination, even for a one-texel last mip.
/// The caller accounts for the output in its own allocation budget.
pub fn decode(
    format: BlockFormat,
    srgb: bool,
    size: [u32; 2],
    input: &[u8],
    output: &mut [u8],
) -> Result<Format, Error> {
    use BlockFormat::*;
    let target = decoded_format(format, srgb).ok_or(Error::InvalidTarget)?;
    if input.len() != format.level_bytes(size)? || output.len() != target.level_bytes(size)? {
        return Err(Error::InvalidExtent);
    }
    let [w, h] = size.map(|x| x as usize);
    let dims = format.dimensions();
    let [bw, bh] = dims.map(|x| x as usize);
    let cpp = target.block_bytes() as usize;
    let columns = w.div_ceil(bw);
    let mut block = [0u8; 12 * 12 * 8];
    let tile = &mut block[..bw * bh * cpp];
    for (i, data) in input
        .chunks_exact(format.block_bytes() as usize)
        .enumerate()
    {
        match format {
            Astc { .. } => astc::decode(data, dims, srgb, tile),
            Etc2Rgb8 | Etc2Rgb8A1 | Etc2Rgba8 => etc::decode(format, data, tile),
            EacR11 | EacRg11 | EacR11Snorm | EacRg11Snorm => {
                etc::eac(data, matches!(format, EacR11Snorm | EacRg11Snorm), tile)
            }
            Bc4 | Bc4Snorm | Bc5 | Bc5Snorm => {
                bc::rgtc(data, matches!(format, Bc4Snorm | Bc5Snorm), tile)
            }
            Bc1Rgb | Bc1Rgba | Bc2Rgba | Bc3Rgba => bc::s3tc(data, format, tile),
            Bc6hUfloat | Bc6hSfloat | Bc7 => return Err(Error::InvalidTarget),
        }
        let x = (i % columns) * bw;
        let y = (i / columns) * bh;
        let len = (w - x).min(bw) * cpp;
        for row in 0..(h - y).min(bh) {
            let start = ((y + row) * w + x) * cpp;
            let source = row * bw * cpp;
            output[start..start + len].copy_from_slice(&tile[source..source + len]);
        }
    }
    Ok(target)
}
