//! Two ordinary fragment samplers. The texture and sampler arrays are
//! distinct; each immutable mip array stays at its original VA.
use super::{MAX_LAYERS, MAX_SLICES, TEXTURE_BYTES};
use crate::{
    Error, double, end,
    triangle::{CLIP_BUFFERS, EXTENDED_VERTICES, GEOMETRY_BYTES, VARYING_BUFFERS},
    word,
};
pub const TEXTURES: usize = CLIP_BUFFERS;
pub const SAMPLERS: usize = TEXTURES + 64;
const _: () = assert!(TEXTURES.is_multiple_of(64) && SAMPLERS + 64 == EXTENDED_VERTICES);
type Record = [u8; GEOMETRY_BYTES];
type Images = [[u8; TEXTURE_BYTES]; 2];

fn ptr(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn surface_table(input: &[u8; TEXTURE_BYTES]) -> Result<(u64, u64), Error> {
    let levels = 1 + ((ptr(input, 8) >> 16) & 31);
    let layers = 1 + (ptr(input, 24) & 0xffff);
    let depth = 1 + ((ptr(input, 24) >> 32) & 0xffff);
    let address = ptr(input, 16);
    let images = match ptr(input, 0) & 0x3ff {
        0x02 if layers == 1 && depth == 1 => 6,
        0x22 if layers <= MAX_LAYERS.into() && depth == 1 => layers,
        0x32 if layers == 1 && depth <= MAX_SLICES.into() => 1,
        _ => return Err(Error::InvalidSampler),
    };
    if address == 0 {
        return Err(Error::InvalidSampler);
    }
    Ok((address, levels * images))
}
fn check(g: &Record, base: u64, inputs: &Images) -> Result<(), Error> {
    let limit = end(base, GEOMETRY_BYTES as u64, 64)?;
    // The clip / point-size layouts also need CLIP_BUFFERS.
    let streams = ptr(g, 520) >> 48;
    if streams > 2
        || ptr(g, 456) >> 48 != streams + 1
        || ptr(g, 144)
            != base
                + if streams == 0 {
                    800
                } else {
                    VARYING_BUFFERS as u64
                }
        || ptr(g, 400) != if streams == 0 { 0 } else { ptr(g, 144) }
    {
        return Err(Error::InvalidTarget);
    }
    for input in inputs {
        let (address, surfaces) = surface_table(input)?;
        let stop = end(address, 16 * surfaces, 16)?;
        if address < limit && base < stop {
            return Err(Error::Overlap);
        }
    }
    Ok(())
}

pub fn bind(g: &mut Record, base: u64, inputs: &Images) -> Result<(), Error> {
    check(g, base, inputs)?;
    if ptr(g, 352) != 0
        || ptr(g, 360) != 0
        || g[520..524] != [0; 4]
        || g[TEXTURES..SAMPLERS + 64] != [0; 128]
    {
        return Err(Error::Overlap);
    }
    for (i, input) in inputs.iter().enumerate() {
        let h = TEXTURES + 32 * i;
        let s = SAMPLERS + 32 * i;
        g[h..h + 32].copy_from_slice(&input[..32]);
        g[s..s + 32].copy_from_slice(&input[32..64]);
    }
    double(g, 352, base + TEXTURES as u64);
    double(g, 360, base + SAMPLERS as u64);
    word(g, 520, 0x20002);
    Ok(())
}

pub fn validate(g: &Record, base: u64, inputs: &Images) -> Result<(), Error> {
    check(g, base, inputs)?;
    if ptr(g, 352) != base + TEXTURES as u64
        || ptr(g, 360) != base + SAMPLERS as u64
        || g[520..524] != 0x20002u32.to_le_bytes()
    {
        return Err(Error::InvalidSampler);
    }
    for (i, input) in inputs.iter().enumerate() {
        let h = TEXTURES + 32 * i;
        let s = SAMPLERS + 32 * i;
        if g[h..h + 32] != input[..32] || g[s..s + 32] != input[32..64] {
            return Err(Error::InvalidSampler);
        }
    }
    Ok(())
}

/// Images that one draw can sample.
pub const MAX_MULTI_SAMPLERS: usize = 16;
/// Size of an external descriptor table with room for as many texture headers
/// and then as many samplers, of 32 bytes each.
pub const MULTI_TABLE_BYTES: usize = 2 * MULTI_SAMPLERS;
const MULTI_SAMPLERS: usize = 32 * MAX_MULTI_SAMPLERS;

/// Pack immutable texture/sampler descriptor records into an external
/// descriptor table. Each mip surface array stays at its original VA.
pub fn encode_multi_table(
    inputs: &[[u8; TEXTURE_BYTES]],
) -> Result<[u8; MULTI_TABLE_BYTES], Error> {
    if inputs.is_empty() || inputs.len() > MAX_MULTI_SAMPLERS {
        return Err(Error::InvalidSampler);
    }
    let mut table = [0u8; MULTI_TABLE_BYTES];
    for (i, input) in inputs.iter().enumerate() {
        surface_table(input)?;
        let h = 32 * i;
        let s = MULTI_SAMPLERS + 32 * i;
        table[h..h + 32].copy_from_slice(&input[..32]);
        table[s..s + 32].copy_from_slice(&input[32..64]);
    }
    Ok(table)
}

/// Bind an external table of textures and samplers without touching
/// `CLIP_BUFFERS`, which allows more than 2 varyings.
pub fn bind_multi_table(g: &mut Record, table_gpu: u64, count: usize) -> Result<(), Error> {
    if count == 0 || count > MAX_MULTI_SAMPLERS {
        return Err(Error::InvalidSampler);
    }
    end(table_gpu, MULTI_TABLE_BYTES as u64, 64)?;
    double(g, 352, table_gpu);
    double(g, 360, table_gpu + MULTI_SAMPLERS as u64);
    let c = count as u32;
    word(g, 520, (c << 16) | c);
    Ok(())
}
