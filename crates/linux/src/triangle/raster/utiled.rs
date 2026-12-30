//! Private RGBA8 mip snapshots for v7. The allocation contains the same
//! descriptor prefix as linear uploads. A rebound view retains this BO.
use super::*;
use crate::TextureCharge;
use std::sync::Arc;

/// Logical row pitch, including whole 16-texel blocks. A descriptor row
/// spans sixteen logical rows, even on the 1x1 level.
pub(super) fn level(size: [u32; 2], mip: usize) -> io::Result<upload::Level> {
    let mut l = upload::layout(size, mip, Format::Rgba8)?;
    l.bytes = l
        .pitch
        .checked_mul(l.rows.next_multiple_of(16))
        .filter(|&b| b <= i32::MAX as u32)
        .ok_or_else(|| invalid("U-tiled surface stride overflow"))?;
    Ok(l)
}
/// Full private AFBC Tiled (YTR) RGBA8 mip chain size, starting at `UTILED_PIXELS`.
pub fn afbc_texture_bytes(size: [u32; 2], count: usize) -> io::Result<u32> {
    if size.contains(&0) || size.iter().any(|&v| v > 16384) {
        return Err(invalid("expected a complete RGBA8 mip chain"));
    }
    let single = count == 1 && size[0] >= 16 && size[1] >= 16;
    let complete_chain = count >= 2 && count == size[0].max(size[1]).ilog2() as usize + 1;
    if !single && !complete_chain {
        return Err(invalid("expected a complete RGBA8 mip chain"));
    }
    (0..count).try_fold(sampled::AFBC_PIXELS as u32, |bytes, i| {
        let lay = g31_bifrost::afbc_tiled_layout([(size[0] >> i).max(1), (size[1] >> i).max(1)], 4)
            .map_err(io::Error::other)?;
        bytes
            .checked_add(lay.total_bytes)
            .ok_or_else(|| invalid("AFBC mip overflow"))
    })
}

/// Full private snapshot size, including headers and edge padding.
/// Supports both complete mip pyramids and single-level textures >= 16x16.
pub fn utiled_texture_bytes(size: [u32; 2], count: usize) -> io::Result<u32> {
    if size.contains(&0) || size.iter().any(|&v| v > 16384) {
        return Err(invalid("expected a complete RGBA8 mip chain"));
    }
    let single = count == 1 && size[0] >= 16 && size[1] >= 16;
    let complete_chain = count >= 2 && count == size[0].max(size[1]).ilog2() as usize + 1;
    if !single && !complete_chain {
        return Err(invalid("expected a complete RGBA8 mip chain"));
    }
    (0..count).try_fold(sampled::UTILED_PIXELS as u32, |bytes, i| {
        bytes
            .checked_add(level(size, i)?.bytes)
            .ok_or_else(|| invalid("U-tiled mip overflow"))
    })
}

fn pack(
    size: [u32; 2],
    levels: &[&[u8]],
    dst: &mut [u8],
    header: &[u8; TEXTURE_BYTES],
) -> io::Result<()> {
    if dst.len() != utiled_texture_bytes(size, levels.len())? as usize {
        return Err(invalid("U-tiled upload size mismatch"));
    }
    let (prefix, mut tail) = dst.split_at_mut(sampled::UTILED_PIXELS);
    prefix.fill(0);
    prefix[..TEXTURE_BYTES].copy_from_slice(header);
    for (i, &src) in levels.iter().enumerate() {
        let l = level(size, i)?;
        if src.len() != l.row as usize * l.rows as usize {
            return Err(invalid("expected tightly packed RGBA8 mip"));
        }
        let (pixels, next) = tail.split_at_mut(l.bytes as usize);
        tail = next;
        // Four adjacent physical texels form a 2x2 square, ordered
        // top left, top right, bottom right, bottom left. Derive each
        // square's location from the v7 layout once per mip.
        let layout = Layout::UTiled { pitch: 64 };
        let row = l.row as usize;
        let cols = l.pitch as usize / 64;
        let mut squares = [0; 64];
        for y in (0..16).step_by(2) {
            for x in (0..16).step_by(2) {
                let at = layout
                    .offset([16, 16], 4, [x, y])
                    .map_err(io::Error::other)?;
                squares[at as usize / 16] = y as usize * row + x as usize * 4;
            }
        }
        // Write one complete destination tile in increasing address
        // order. Read only visible source bytes in a partial edge tile.
        for (j, tile) in pixels.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
            let x = j % cols * 64;
            let y = j / cols * 16;
            let base = y * row + x;
            if x + 64 <= row && y + 16 <= l.rows as usize {
                for (dst, &start) in tile.as_chunks_mut::<16>().0.iter_mut().zip(&squares) {
                    let p = base + start;
                    dst[..8].copy_from_slice(&src[p..p + 8]);
                    let q = p + row;
                    dst[8..12].copy_from_slice(&src[q + 4..q + 8]);
                    dst[12..].copy_from_slice(&src[q..q + 4]);
                }
            } else {
                tile.fill(0);
                for dy in 0..(l.rows as usize - y).min(16) {
                    for dx in 0..((row - x) / 4).min(16) {
                        let p = base + dy * row + 4 * dx;
                        let at = layout
                            .offset([16, 16], 4, [dx as u32, dy as u32])
                            .map_err(io::Error::other)? as usize;
                        tile[at..at + 4].copy_from_slice(&src[p..p + 4]);
                    }
                }
            }
        }
    }
    Ok(())
}

impl Device {
    /// New, immutable sampling storage only. Never retile a framebuffer,
    /// an external memory plane or an application-accessible allocation.
    pub fn upload_utiled_rgba8(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        self.upload_utiled_rgba8_srgb(size, levels, sampler, params, false, charge)
    }

    pub fn upload_utiled_rgba8_srgb(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        srgb: bool,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        upload::available(self.info(), Format::Rgba8, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        upload::tight(size, levels, Format::Rgba8)?;
        let bytes = utiled_texture_bytes(size, levels.len())?;
        // Nobody reads what lies between the levels or beyond their edges.
        let mut buffer = self.allocate_unzeroed(bytes)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels.len() as u8,
            clamped: false,
            srgb,
            sampler,
            params,
            source: TextureSource::UTiled(None),
        };
        let header = info.descriptor_with_features(self.info().texture_features)?;
        let mut written = Err(invalid("missing U-tiled upload"));
        buffer.initialize_data(bytes, |out| written = pack(size, levels, out, &header))?;
        written?;
        SampledImage {
            buffer,
            info,
            second: None,
            source: None,
            attachment_load: false,
        }
        .with_texture_charge(charge)
    }

    pub fn upload_afbc_rgba8(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        if !self.info().has_afbc() {
            return Err(crate::unsupported("GPU does not support AFBC"));
        }
        upload::available(self.info(), Format::Rgba8, false, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        upload::tight(size, levels, Format::Rgba8)?;
        let bytes = afbc_texture_bytes(size, levels.len())?;
        let mut buffer = self.allocate(bytes, MemoryKind::Data)?;
        buffer.set_storage_layout(crate::StorageLayout::AfbcColor);
        buffer.charge_texture(charge, None)?;
        let program = super::super::pass::copy_uv_shader()?;
        const TRI_PTS: [[[f32; 2]; 3]; 2] = [
            [[-1., -1.], [1., -1.], [-1., 1.]],
            [[1., -1.], [1., 1.], [-1., 1.]],
        ];
        const TRI_UVS: [[[f32; 2]; 3]; 2] = [
            [[0., 0.], [1., 0.], [0., 1.]],
            [[1., 0.], [1., 1.], [0., 1.]],
        ];
        let linear = self.linear_device();
        let mut offset = sampled::AFBC_PIXELS as u32;
        for (i, &src) in levels.iter().enumerate() {
            let mip_size = [(size[0] >> i).max(1), (size[1] >> i).max(1)];
            let lay = g31_bifrost::afbc_tiled_layout(mip_size, 4).map_err(io::Error::other)?;
            let stride = mip_size[0]
                .checked_mul(4)
                .and_then(|v| v.checked_next_multiple_of(64))
                .ok_or_else(|| invalid("AFBC staging stride overflow"))?;
            let view = linear.upload_levels_with_format(
                mip_size,
                &[src],
                Sampler::NEAREST,
                SamplerParams::default(),
                Format::Rgba8,
                false,
            )?;
            let ops = [0, 1].map(|t| {
                crate::RenderOp::Draw(RasterDraw {
                    extra: None,
                    occlusion: None,
                    draw: crate::BatchDraw {
                        program,
                        uniforms: &[],
                        triangle: crate::Triangle {
                            size: mip_size,
                            stride,
                            clear: [0; 4],
                            points: TRI_PTS[t],
                            color: [0; 4],
                        },
                    },
                    state: RasterState {
                        uv: Some(TRI_UVS[t]),
                        ..Default::default()
                    },
                    texture: Some(&view),
                })
            });
            let dst = crate::ColorAttachment {
                buffer: &buffer,
                size: mip_size,
                stride,
                bgra: false,
            };
            let fence = linear.render_pass_at(
                dst,
                offset,
                crate::ColorLoad::Clear([0; 4]),
                &ops,
                None,
                &[],
            )?;
            fence.wait(std::time::Duration::from_secs(5))?;
            offset += lay.total_bytes;
        }
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels.len() as u8,
            clamped: false,
            srgb: false,
            sampler,
            params,
            source: TextureSource::Afbc(None),
        };
        let header = info.descriptor_with_features(self.info().texture_features)?;
        buffer.write(0, &header)?;
        Ok(SampledImage {
            buffer,
            info,
            second: None,
            source: None,
            attachment_load: false,
        })
    }
}

#[cfg(test)]
mod tests;
