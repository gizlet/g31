//! Private mip snapshots for v7 of RGBA8 texels. The allocation contains the
//! same descriptor prefix as linear uploads. A rebound view retains this BO.
use super::*;
use crate::TextureCharge;
use std::sync::Arc;

/// How a tiled texture stores its colors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    pub(in crate::triangle) format: Format,
    /// What red, green, blue and alpha are, with the numbers that
    /// `SamplerParams` has for it.
    swizzle: [u8; 4],
}

impl Packing {
    pub const RGBA8: Self = Self::new(Format::Rgba8, [0, 1, 2, 3]);
    const RED: Self = Self::new(Format::R8Unorm, [0, 4, 4, 5]);
    const GRAY: Self = Self::new(Format::R8Unorm, [0, 0, 0, 5]);
    const BLACK: Self = Self::new(Format::R8Unorm, [4, 4, 4, 0]);
    const WHITE: Self = Self::new(Format::R8Unorm, [5, 5, 5, 0]);
    const RED_GREEN: Self = Self::new(Format::Rg8Unorm, [0, 1, 4, 5]);
    const GRAY_ALPHA: Self = Self::new(Format::Rg8Unorm, [0, 0, 0, 1]);
    const RGB565: Self = Self::new(Format::Rgb565, [0, 1, 2, 5]);
    const RGBA4: Self = Self::new(Format::Rgba4444, [0, 1, 2, 3]);
    const RGB5A1: Self = Self::new(Format::Rgb5A1, [0, 1, 2, 3]);

    const fn new(format: Format, swizzle: [u8; 4]) -> Self {
        Self { format, swizzle }
    }

    /// The smallest one that has room for all colors of these RGBA8 texels.
    /// The GPU then reads half as much or less for the same picture. Many
    /// textures have such colors: those of older games, fonts, and shapes in
    /// white with an alpha value.
    pub fn smallest(levels: &[&[u8]]) -> Self {
        // Whether all texels are the same afterwards. `lost` returns the
        // bits of a texel that are not.
        fn keeps(levels: &[&[u8]], lost: impl Fn(u32) -> u32) -> bool {
            let mut parts = levels.iter().flat_map(|level| level.chunks(1024));
            parts.all(|part| {
                let texels = part.as_chunks::<4>().0.iter();
                texels.fold(0, |sum, v| sum | lost(u32::from_le_bytes(*v))) == 0
            })
        }
        const COLOR: u32 = 0x00ff_ffff;
        const ALPHA: u32 = 0xff00_0000;
        // Red is green, and green is blue.
        let gray = |v: u32| (v ^ v >> 8) & 0xffff;
        // A color with fewer bits is repeated in the lower ones, so they have
        // to be the same as the upper ones.
        let five = |v: u32| v ^ v >> 5;
        if keeps(levels, |v| !v & COLOR) {
            Self::WHITE
        } else if keeps(levels, |v| gray(v) | !v & ALPHA) {
            Self::GRAY
        } else if keeps(levels, |v| v & COLOR) {
            Self::BLACK
        } else if keeps(levels, |v| v & 0x00ff_ff00 | !v & ALPHA) {
            Self::RED
        } else if keeps(levels, gray) {
            Self::GRAY_ALPHA
        } else if keeps(levels, |v| (v ^ v >> 4) & 0x0f0f_0f0f) {
            Self::RGBA4
        } else if keeps(levels, |v| {
            five(v) & 0x0007_0007 | (v ^ v >> 6) & 0x0300 | !v & ALPHA
        }) {
            Self::RGB565
        } else if keeps(levels, |v| {
            five(v) & 0x0007_0707 | (v ^ v >> 1) & 0x7f00_0000
        }) {
            Self::RGB5A1
        } else if keeps(levels, |v| v & 0x00ff_0000 | !v & ALPHA) {
            Self::RED_GREEN
        } else {
            Self::RGBA8
        }
    }

    /// Whether a texture that is stored this way looks right through the
    /// sampler. A border can have a color that only RGBA8 has room for.
    pub(super) fn serves(self, sampler: Sampler) -> bool {
        self == Self::RGBA8 || !sampler.wrap.contains(&crate::Wrap::Border)
    }

    /// The same look at the texture, by what is stored.
    pub(super) fn view(self, mut params: SamplerParams) -> SamplerParams {
        let stored = |c: u8| self.swizzle.get(usize::from(c)).copied().unwrap_or(c);
        params.swizzle = params.swizzle.map(stored);
        params
    }
}

/// Logical row pitch, including whole 16-texel blocks. A descriptor row
/// spans sixteen logical rows, even on the 1x1 level.
pub(super) fn level(size: [u32; 2], mip: usize, packing: Packing) -> io::Result<upload::Level> {
    let mut l = upload::layout(size, mip, packing.format)?;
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
pub fn utiled_texture_bytes(size: [u32; 2], count: usize, packing: Packing) -> io::Result<u32> {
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
            .checked_add(level(size, i, packing)?.bytes)
            .ok_or_else(|| invalid("U-tiled mip overflow"))
    })
}

fn pack(
    size: [u32; 2],
    levels: &[&[u8]],
    packing: Packing,
    dst: &mut [u8],
    header: &[u8; TEXTURE_BYTES],
) -> io::Result<()> {
    if dst.len() != utiled_texture_bytes(size, levels.len(), packing)? as usize {
        return Err(invalid("U-tiled upload size mismatch"));
    }
    let (prefix, mut tail) = dst.split_at_mut(sampled::UTILED_PIXELS);
    prefix.fill(0);
    prefix[..TEXTURE_BYTES].copy_from_slice(header);
    for (i, &src) in levels.iter().enumerate() {
        let l = level(size, i, packing)?;
        let width = (size[0] >> i).max(1) as usize;
        if src.len() != 4 * width * l.rows as usize {
            return Err(invalid("expected tightly packed RGBA8 mip"));
        }
        let (pixels, next) = tail.split_at_mut(l.bytes as usize);
        tail = next;
        let word = |v: u32| (v as u16).to_le_bytes();
        match packing {
            Packing::RGBA8 => {}
            Packing::RED | Packing::GRAY => pack_narrow(&l, src, width, pixels, |v| [v as u8])?,
            Packing::BLACK | Packing::WHITE => {
                pack_narrow(&l, src, width, pixels, |v| [(v >> 24) as u8])?;
            }
            Packing::RED_GREEN => pack_narrow(&l, src, width, pixels, word)?,
            Packing::GRAY_ALPHA => pack_narrow(&l, src, width, pixels, |v| {
                word(v & 0x00ff | v >> 16 & 0xff00)
            })?,
            Packing::RGB565 => pack_narrow(&l, src, width, pixels, |v| {
                word(v << 8 & 0xf800 | v >> 5 & 0x07e0 | v >> 19 & 0x001f)
            })?,
            Packing::RGBA4 => pack_narrow(&l, src, width, pixels, |v| {
                word(v << 8 & 0xf000 | v >> 4 & 0x0f00 | v >> 16 & 0x00f0 | v >> 28)
            })?,
            Packing::RGB5A1 => pack_narrow(&l, src, width, pixels, |v| {
                word(v >> 3 & 0x001f | v >> 6 & 0x03e0 | v >> 9 & 0x7c00 | v >> 16 & 0x8000)
            })?,
            _ => return Err(invalid("no conversion to these texels")),
        }
        if packing != Packing::RGBA8 {
            continue;
        }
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

/// One level with `N` bytes for each texel, from RGBA8 texels as numbers.
fn pack_narrow<const N: usize>(
    l: &upload::Level,
    src: &[u8],
    width: usize,
    pixels: &mut [u8],
    texel: impl Fn(u32) -> [u8; N],
) -> io::Result<()> {
    let height = l.rows as usize;
    let cols = l.pitch as usize / (16 * N);
    // The first texel of each 2x2 square of a tile, in the order of their
    // places in memory.
    let layout = Layout::UTiled { pitch: 64 };
    let mut squares = [(0, 0); 64];
    for y in (0..16).step_by(2) {
        for x in (0..16).step_by(2) {
            let at = layout
                .offset([16, 16], 4, [x, y])
                .map_err(io::Error::other)?;
            squares[at as usize / 16] = (x as usize, y as usize);
        }
    }
    let src = src.as_chunks::<4>().0;
    let load = |at: usize| texel(u32::from_le_bytes(src[at]));
    for (j, tile) in pixels.chunks_exact_mut(256 * N).enumerate() {
        let (left, top) = (j % cols * 16, j / cols * 16);
        let whole = left + 16 <= width && top + 16 <= height;
        let texels = tile.as_chunks_mut::<N>().0.as_chunks_mut::<4>().0;
        for (square, &(x, y)) in texels.iter_mut().zip(&squares) {
            let (x, y) = (left + x, top + y);
            if whole {
                let at = y * width + x;
                let below = at + width;
                *square = [load(at), load(at + 1), load(below + 1), load(below)];
                continue;
            }
            // The edge of the level can go through the tile.
            let corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)];
            *square = corners.map(|(x, y)| {
                if x < width && y < height {
                    load(y * width + x)
                } else {
                    [0; N]
                }
            });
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
        let packing = Packing::RGBA8;
        self.upload_utiled(size, levels, packing, sampler, params, false, charge)
    }

    /// Texels that are RGBA8 here, and that the GPU can get in another form.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_utiled(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        packing: Packing,
        sampler: Sampler,
        params: SamplerParams,
        srgb: bool,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        upload::available(self.info(), packing.format, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        upload::tight(size, levels, Format::Rgba8)?;
        let bytes = utiled_texture_bytes(size, levels.len(), packing)?;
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
            source: TextureSource::UTiled(None, packing),
        };
        let header = info.descriptor_with_features(self.info().texture_features)?;
        let mut written = Err(invalid("missing U-tiled upload"));
        buffer.initialize_data(bytes, |out| {
            written = pack(size, levels, packing, out, &header);
        })?;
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
