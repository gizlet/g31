//! Typed immutable uploads. A compressed row contains whole blocks, even
//! at the right and bottom edges or a 1x1 mip. Every level starts at a
//! cache-line-aligned address in the same allocation as the base image.
use super::*;
use crate::{BlockFormat, DeviceInfo, require_g31, unsupported};
#[cfg(test)]
mod tests;

/// Native compression capabilities of this render node. A software
/// conversion does not confer support on the original hardware format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockSupport {
    pub sampled: bool,
    pub filterable: bool,
    pub renderable: bool,
    pub storage: bool,
}

impl DeviceInfo {
    /// On v7 the format index selects the bit in TEXTURE_FEATURES_0.
    /// Mesa pan_props.c and pan_format.c give these only sampler-view use.
    pub fn block_support(&self, format: BlockFormat, srgb: bool) -> BlockSupport {
        let native = require_g31(u64::from(self.gpu_id), self.js_present, self.shader_present)
            .is_ok()
            && format.valid(srgb)
            && format.supported(self.texture_features);
        BlockSupport {
            sampled: native,
            filterable: native,
            renderable: false,
            storage: false,
        }
    }
}

pub(super) fn available(
    device: &DeviceInfo,
    format: Format,
    srgb: bool,
    sampler: Sampler,
) -> io::Result<()> {
    if !format.valid(srgb) {
        return Err(invalid("unsupported encoding for this texture format"));
    }
    if let Format::Block(block) = format {
        let caps = device.block_support(block, srgb);
        let linear = sampler.min == Filter::Linear
            || sampler.mag == Filter::Linear
            || sampler.mip == Some(Filter::Linear);
        if !caps.sampled || linear && !caps.filterable {
            return Err(unsupported(
                "compressed sampling unavailable on this render file",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Level {
    pub row: u32,
    pub rows: u32,
    pub pitch: u32,
    pub bytes: u32,
}
pub(super) fn layout([w, h]: [u32; 2], mip: usize, format: Format) -> io::Result<Level> {
    if mip >= MAX_MIPS
        || !(1..=16384).contains(&w)
        || !(1..=16384).contains(&h)
        || !format.valid(false)
    {
        return Err(invalid("invalid texture format, extent or mip"));
    }
    let [bw, bh] = format.dimensions();
    let width = (w >> mip).max(1);
    let height = (h >> mip).max(1);
    let row = width.div_ceil(bw) * format.block_bytes();
    let rows = height.div_ceil(bh);
    let pitch = row.next_multiple_of(64);
    let bytes = pitch
        .checked_mul(rows)
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or(invalid("v7 texture layer exceeds signed stride range"))?;
    Ok(Level {
        row,
        rows,
        pitch,
        bytes,
    })
}

/// Byte span of a contiguous mip chain with the paired texture/sampler
/// descriptors. Round the result up to the device page size for GEM.
pub fn texture_bytes(size: [u32; 2], levels: usize, format: Format) -> io::Result<u32> {
    if size.contains(&0)
        || size.iter().any(|&d| d > 16384)
        || levels == 0
        || levels > size[0].max(size[1]).ilog2() as usize + 1
    {
        return Err(invalid("invalid texture extent or mip count"));
    }
    (0..levels).try_fold(sampled::PIXELS as u32, |bytes, i| {
        bytes
            .checked_add(layout(size, i, format)?.bytes)
            .ok_or(invalid("mip storage overflow"))
    })
}

pub(super) fn chain_size(
    size: [u32; 2],
    count: usize,
    sampler: Sampler,
    clamped: bool,
    format: Format,
) -> io::Result<u32> {
    let total = texture_bytes(size, count, format)?;
    if !clamped && sampler.mip.is_some() && count != size[0].max(size[1]).ilog2() as usize + 1 {
        return Err(invalid("incomplete mip chain"));
    }
    Ok(total)
}

pub(super) fn tight<'a>(
    size: [u32; 2],
    levels: &[&'a [u8]],
    format: Format,
) -> io::Result<[(&'a [u8], usize); MAX_MIPS]> {
    texture_bytes(size, levels.len(), format)?;
    let mut pitched = [(&[][..], 0usize); MAX_MIPS];
    for (i, src) in levels.iter().enumerate() {
        let Level { row, rows, .. } = layout(size, i, format)?;
        if src.len() != row as usize * rows as usize {
            return Err(invalid("expected tight mip data"));
        }
        pitched[i] = (*src, row as usize);
    }
    Ok(pitched)
}

pub(super) struct Upload<'a> {
    levels: &'a [(&'a [u8], usize)],
    layouts: [Level; MAX_MIPS],
    pub bytes: u32,
}
impl<'a> Upload<'a> {
    pub fn new(
        size: [u32; 2],
        levels: &'a [(&'a [u8], usize)],
        format: Format,
        sampler: Sampler,
        clamped: bool,
    ) -> io::Result<Self> {
        let bytes = chain_size(size, levels.len(), sampler, clamped, format)?;
        let mut layouts = [Level::default(); MAX_MIPS];
        for (i, &(data, source_pitch)) in levels.iter().enumerate() {
            let level = layout(size, i, format)?;
            let width = level.row as usize;
            let end = source_pitch
                .checked_mul(level.rows as usize - 1)
                .and_then(|offset| offset.checked_add(width))
                .ok_or(invalid("source mip pitch overflow"))?;
            if source_pitch < width || data.len() < end {
                return Err(invalid("source mip overrun"));
            }
            layouts[i] = level;
        }
        Ok(Self {
            levels,
            layouts,
            bytes,
        })
    }

    pub fn write(&self, dst: &mut [u8], descriptor: &[u8; TEXTURE_BYTES]) {
        let (headers, mut pixels) = dst.split_at_mut(sampled::PIXELS);
        headers[..TEXTURE_BYTES].copy_from_slice(descriptor);
        headers[TEXTURE_BYTES..].fill(0);
        for (&(src, source_pitch), level) in self.levels.iter().zip(&self.layouts) {
            let (mip, tail) = pixels.split_at_mut(level.bytes as usize);
            pixels = tail;
            for (y, row) in mip.chunks_exact_mut(level.pitch as usize).enumerate() {
                let (data, padding) = row.split_at_mut(level.row as usize);
                let off = y * source_pitch;
                data.copy_from_slice(&src[off..off + data.len()]);
                padding.fill(0);
            }
        }
    }
}

impl Device {
    /// Upload the entire client-selected mip range without modifying
    /// compressed blocks, normalized 16-bit channels or half-float lanes.
    /// Multi-byte components are little-endian. No conversion is implicit.
    pub fn upload_levels_with_format(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: Format,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        self.upload_tight(size, levels, sampler, params, true, (format, srgb))
    }

    pub fn upload_blocks(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: BlockFormat,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        self.upload_levels_with_format(size, levels, sampler, params, Format::Block(format), srgb)
    }
}
