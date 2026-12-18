//! Two ordinary fragment samplers. The texture and sampler arrays are
//! distinct; each immutable mip array stays at its original VA.
use super::{MAX_MIPS, TEXTURE_BYTES};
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
        let levels = 1 + ((ptr(input, 8) >> 16) & 31);
        let layers = 1 + (ptr(input, 24) & 0xffff);
        let surfaces = levels.saturating_mul(layers);
        let address = ptr(input, 16);
        if ptr(input, 0) & 0x3ff != 0x22 || surfaces > MAX_MIPS as u64 || address == 0 {
            return Err(Error::InvalidSampler);
        }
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

/// Size of an external multi-sampler descriptor table holding up to 8
/// 32-byte texture headers (`0..256`) and 8 32-byte samplers (`256..512`).
pub const MULTI_TABLE_BYTES: usize = 512;
pub const MAX_MULTI_SAMPLERS: usize = 8;

/// Pack `1..=8` immutable texture/sampler descriptor records into an external
/// 512-byte descriptor table. Each mip surface array stays at its original VA.
pub fn encode_multi_table(
    inputs: &[[u8; TEXTURE_BYTES]],
) -> Result<[u8; MULTI_TABLE_BYTES], Error> {
    if inputs.is_empty() || inputs.len() > MAX_MULTI_SAMPLERS {
        return Err(Error::InvalidSampler);
    }
    let mut table = [0u8; MULTI_TABLE_BYTES];
    for (i, input) in inputs.iter().enumerate() {
        let levels = 1 + ((ptr(input, 8) >> 16) & 31);
        let layers = 1 + (ptr(input, 24) & 0xffff);
        let surfaces = levels.saturating_mul(layers);
        let address = ptr(input, 16);
        if ptr(input, 0) & 0x3ff != 0x22 || surfaces > MAX_MIPS as u64 || address == 0 {
            return Err(Error::InvalidSampler);
        }
        let h = 32 * i;
        let s = 256 + 32 * i;
        table[h..h + 32].copy_from_slice(&input[..32]);
        table[s..s + 32].copy_from_slice(&input[32..64]);
    }
    Ok(table)
}

/// Bind an external 512-byte multi-sampler table (`1..=8` textures + samplers)
/// without touching `CLIP_BUFFERS`, allowing 3 varyings and up to 8 samplers.
pub fn bind_multi_table(g: &mut Record, table_gpu: u64, count: usize) -> Result<(), Error> {
    if count == 0 || count > MAX_MULTI_SAMPLERS {
        return Err(Error::InvalidSampler);
    }
    end(table_gpu, MULTI_TABLE_BYTES as u64, 64)?;
    double(g, 352, table_gpu);
    double(g, 360, table_gpu + 256);
    let c = count as u32;
    word(g, 520, (c << 16) | c);
    Ok(())
}
