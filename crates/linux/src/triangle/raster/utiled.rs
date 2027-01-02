//! Private mip snapshots for v7 of RGBA8 texels. The allocation contains the
//! same descriptor prefix as linear uploads. A rebound view retains this BO.
use super::*;
use crate::StorageLayout;
use crate::TextureCharge;
use crate::triangle::batch::levels::Level as Place;
use std::{ops::Range, sync::Arc};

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
    pub const RED: Self = Self::new(Format::R8Unorm, [0, 4, 4, 5]);
    pub const GRAY: Self = Self::new(Format::R8Unorm, [0, 0, 0, 5]);
    pub const BLACK: Self = Self::new(Format::R8Unorm, [4, 4, 4, 0]);
    const WHITE: Self = Self::new(Format::R8Unorm, [5, 5, 5, 0]);
    pub const RED_GREEN: Self = Self::new(Format::Rg8Unorm, [0, 1, 4, 5]);
    const GRAY_ALPHA: Self = Self::new(Format::Rg8Unorm, [0, 0, 0, 1]);
    pub const RGB565: Self = Self::new(Format::Rgb565, [0, 1, 2, 5]);
    const RGBA4: Self = Self::new(Format::Rgba4444, [0, 1, 2, 3]);
    pub const RGB5A1: Self = Self::new(Format::Rgb5A1, [0, 1, 2, 3]);

    const fn new(format: Format, swizzle: [u8; 4]) -> Self {
        Self { format, swizzle }
    }

    /// From the smallest to the largest.
    const SMALL: [Self; 9] = [
        Self::WHITE,
        Self::GRAY,
        Self::BLACK,
        Self::RED,
        Self::GRAY_ALPHA,
        Self::RGBA4,
        Self::RGB565,
        Self::RGB5A1,
        Self::RED_GREEN,
    ];

    /// Whether it has room for all colors of these RGBA8 texels.
    pub fn fits(self, level: &[u8]) -> bool {
        self.holds(std::iter::once(level))
    }

    /// The same for texels of which the GPU makes the averages. Colors with fewer bits have no
    /// room for these.
    pub fn smallest_with_levels(level: &[u8]) -> Self {
        let whole = |packing: &Self| {
            let few = [Self::RGBA4, Self::RGB565, Self::RGB5A1];
            !few.contains(packing) && packing.fits(level)
        };
        Self::SMALL.into_iter().find(whole).unwrap_or(Self::RGBA8)
    }

    /// The format that passes write such texels with, whatever their channels stand for.
    fn target(self, srgb: bool) -> Option<crate::TargetFormat> {
        use crate::TargetFormat as Target;
        Some(match self.format {
            Format::Rgba8 if srgb => Target::Srgb8Alpha8,
            Format::Rgba8 => Target::Rgba8,
            Format::R8Unorm => Target::R8,
            Format::Rg8Unorm => Target::Rg8,
            Format::Rgb565 => Target::Rgb565,
            // Both have five bits for each color, and one at the top.
            Format::Rgb5A1 => Target::Bgr5A1,
            _ => return None,
        })
    }

    /// The smallest one that has room for all colors of these RGBA8 texels.
    /// The GPU then reads half as much or less for the same picture. Many
    /// textures have such colors: those of older games, fonts, and shapes in
    /// white with an alpha value.
    pub fn smallest(levels: &[&[u8]]) -> Self {
        let fits = |packing: &Self| packing.holds(levels.iter().copied());
        Self::SMALL.into_iter().find(fits).unwrap_or(Self::RGBA8)
    }

    /// Whether it has room for all colors of these RGBA8 texels.
    fn holds<'a>(self, texels: impl Iterator<Item = &'a [u8]>) -> bool {
        // Whether all texels are the same afterwards. `lost` returns the
        // bits of a texel that are not.
        fn keeps<'a>(texels: impl Iterator<Item = &'a [u8]>, lost: impl Fn(u32) -> u32) -> bool {
            let mut parts = texels.flat_map(|part| part.chunks(1024));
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
        match self {
            Self::WHITE => keeps(texels, |v| !v & COLOR),
            Self::GRAY => keeps(texels, |v| gray(v) | !v & ALPHA),
            Self::BLACK => keeps(texels, |v| v & COLOR),
            Self::RED => keeps(texels, |v| v & 0x00ff_ff00 | !v & ALPHA),
            Self::GRAY_ALPHA => keeps(texels, gray),
            Self::RGBA4 => keeps(texels, |v| (v ^ v >> 4) & 0x0f0f_0f0f),
            Self::RGB565 => keeps(texels, |v| {
                five(v) & 0x0007_0007 | (v ^ v >> 6) & 0x0300 | !v & ALPHA
            }),
            Self::RGB5A1 => keeps(texels, |v| {
                five(v) & 0x0007_0707 | (v ^ v >> 1) & 0x7f00_0000
            }),
            Self::RED_GREEN => keeps(texels, |v| v & 0x00ff_0000 | !v & ALPHA),
            _ => self == Self::RGBA8,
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

/// Write the first ones of `count` levels.
fn pack(
    size: [u32; 2],
    (levels, count): (&[&[u8]], usize),
    packing: Packing,
    dst: &mut [u8],
    header: &[u8; TEXTURE_BYTES],
) -> io::Result<()> {
    if dst.len() != utiled_texture_bytes(size, count, packing)? as usize {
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
        pack_tiles(&l, src, width, all_tiles(&l, packing), pixels, packing)?;
    }
    Ok(())
}

/// The columns and rows of tiles that a level has memory for.
pub(super) fn all_tiles(l: &upload::Level, packing: Packing) -> [Range<usize>; 2] {
    let columns = l.pitch / (16 * packing.format.block_bytes());
    [columns, l.rows.div_ceil(16)].map(|n| 0..n as usize)
}

/// Some columns and rows of the tiles of one level, whose texels are all in
/// `src`. `pixels` is where the level is stored.
pub(super) fn pack_tiles(
    l: &upload::Level,
    src: &[u8],
    width: usize,
    tiles: [Range<usize>; 2],
    pixels: &mut [u8],
    packing: Packing,
) -> io::Result<()> {
    let word = |v: u32| (v as u16).to_le_bytes();
    match packing {
        Packing::RGBA8 => pack_level(l, src, width, tiles, pixels, u32::to_le_bytes),
        Packing::RED | Packing::GRAY => pack_level(l, src, width, tiles, pixels, |v| [v as u8]),
        Packing::BLACK | Packing::WHITE => {
            pack_level(l, src, width, tiles, pixels, |v| [(v >> 24) as u8])
        }
        Packing::RED_GREEN => pack_level(l, src, width, tiles, pixels, word),
        Packing::GRAY_ALPHA => pack_level(l, src, width, tiles, pixels, |v| {
            word(v & 0x00ff | v >> 16 & 0xff00)
        }),
        Packing::RGB565 => pack_level(l, src, width, tiles, pixels, |v| {
            word(v << 8 & 0xf800 | v >> 5 & 0x07e0 | v >> 19 & 0x001f)
        }),
        Packing::RGBA4 => pack_level(l, src, width, tiles, pixels, |v| {
            word(v << 8 & 0xf000 | v >> 4 & 0x0f00 | v >> 16 & 0x00f0 | v >> 28)
        }),
        Packing::RGB5A1 => pack_level(l, src, width, tiles, pixels, |v| {
            word(v >> 3 & 0x001f | v >> 6 & 0x03e0 | v >> 9 & 0x7c00 | v >> 16 & 0x8000)
        }),
        _ => Err(invalid("no conversion to these texels")),
    }
}

/// `N` bytes for each texel, from RGBA8 texels as numbers.
///
/// It takes the source row by row and writes sixteen of them at once, both in
/// the order of the addresses. A tile at a time would look for each row of it
/// in another place, which takes the CPU four times as long.
fn pack_level<const N: usize>(
    l: &upload::Level,
    src: &[u8],
    width: usize,
    [cols, rows]: [Range<usize>; 2],
    pixels: &mut [u8],
    texel: impl Fn(u32) -> [u8; N],
) -> io::Result<()> {
    // Four texels that follow each other in memory are a square: top left, top
    // right, bottom right, bottom left. This is where the squares of each two
    // rows of a tile go.
    let layout = Layout::UTiled { pitch: 64 };
    let mut places = [[0; 8]; 8];
    for (y, places) in (0..).step_by(2).zip(&mut places) {
        for (x, place) in (0..).step_by(2).zip(places) {
            let at = layout.offset([16, 16], 4, [x, y]);
            *place = at.map_err(io::Error::other)? as usize / 16;
        }
    }
    let part = 64 * cols.start..(64 * cols.end).min(4 * width);
    let tile = 256 * N;
    // What lies behind the edges of the level is zero.
    let mut line = vec![[0; N]; 2 * 16 * cols.len()];
    let (above, below) = line.split_at_mut(16 * cols.len());
    let mut tiles = vec![[[[0; N]; 4]; 64]; cols.len()];
    let mut lines = src.chunks_exact(4 * width).skip(16 * rows.start);
    let stored = pixels.chunks_exact_mut(16 * l.pitch as usize);
    for out in stored.skip(rows.start).take(rows.len()) {
        for places in &places {
            for row in [&mut *above, &mut *below] {
                let Some(line) = lines.next() else {
                    row.fill([0; N]);
                    continue;
                };
                for (to, v) in row.iter_mut().zip(line[part.clone()].as_chunks::<4>().0) {
                    *to = texel(u32::from_le_bytes(*v));
                }
            }
            let rows = above.as_chunks::<16>().0.iter();
            let rows = rows.zip(below.as_chunks::<16>().0);
            for ((above, below), tile) in rows.zip(&mut tiles) {
                let pairs = above.as_chunks::<2>().0.iter();
                let pairs = pairs.zip(below.as_chunks::<2>().0);
                for ((&[a, b], &[d, c]), &place) in pairs.zip(places) {
                    tile[place & 63] = [a, b, c, d];
                }
            }
        }
        let out = &mut out[tile * cols.start..tile * cols.end];
        out.copy_from_slice(tiles.as_flattened().as_flattened().as_flattened());
    }
    Ok(())
}

impl SampledImage {
    /// Whether nobody but `views`, which look at the same memory, can still
    /// read it. That includes the GPU.
    pub fn is_free(views: &[&Self]) -> bool {
        let texels = views.first().map(|view| view.texels());
        !views.iter().any(|view| view.is_shared())
            && texels.is_some_and(|texels| texels.is_free(views.len()))
    }

    fn texels(&self) -> &Buffer {
        self.source.as_ref().unwrap_or(&self.buffer)
    }

    /// Write a part of the only level of a texture again, which has the RGBA8
    /// texels `level` by now. `views` are all that look at its memory. False if
    /// that is not possible: somebody else can still read it, or it is stored
    /// in a form that has no room for the new colors.
    pub fn change_utiled(
        views: &[&Self],
        level: &[u8],
        at: [u32; 2],
        size: [u32; 2],
    ) -> io::Result<bool> {
        let Some(&first) = views.first() else {
            return Ok(false);
        };
        let texels = first.texels();
        let full = first.info.size;
        let width = full[0] as usize;
        let inside = |i: usize| at[i].checked_add(size[i]).is_some_and(|end| end <= full[i]);
        if !inside(0) || !inside(1) || level.len() != 4 * width * full[1] as usize {
            return Err(invalid("not a part of the texture"));
        }
        let TextureSource::UTiled(_, packing) = first.info.source else {
            return Ok(false);
        };
        let same = |view: &&Self| {
            view.second.is_none() && view.texels().generation() == texels.generation()
        };
        if first.info.levels != 1 || !views.iter().all(same) || !Self::is_free(views) {
            return Ok(false);
        }
        let rows = level.chunks_exact(4 * width).skip(at[1] as usize);
        let part = 4 * at[0] as usize..4 * (at[0] + size[0]) as usize;
        let changed = rows.take(size[1] as usize).map(|row| &row[part.clone()]);
        if !packing.holds(changed) {
            return Ok(false);
        }
        let stored = self::level(full, 0, packing)?;
        let tiles = [0, 1].map(|i| {
            let [from, to] = [at[i], at[i] + size[i]].map(|n| n as usize);
            from / 16..to.div_ceil(16)
        });
        let mut written = Ok(());
        texels.change(sampled::UTILED_PIXELS as u64, stored.bytes, |pixels| {
            written = pack_tiles(&stored, level, width, tiles, pixels, packing);
        })?;
        written.map(|()| true)
    }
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
        let all = levels.len();
        self.upload_tiles(size, (levels, all), packing, sampler, params, srgb, charge)
    }

    /// The same for a texture with all its levels, of which the GPU makes the others from the
    /// first one: `packing` is one with that it can. Every size is half of the one before.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_utiled_base(
        &self,
        size: [u32; 2],
        base: &[u8],
        packing: Packing,
        sampler: Sampler,
        params: SamplerParams,
        srgb: bool,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        let target = packing.target(srgb);
        let target = target.ok_or_else(|| invalid("levels in a format without passes"))?;
        let count = 1 + size[0].max(size[1]).ilog2() as usize;
        let levels = (&[base][..], count);
        let image = self.upload_tiles(size, levels, packing, sampler, params, srgb, charge)?;
        let mut offset = sampled::UTILED_PIXELS as u32;
        let places = (0..count).map(|i| {
            let own = level(size, i, packing)?;
            let place = Place {
                size: size.map(|n| (n >> i).max(1)),
                offset,
                stride: own.pitch,
            };
            offset += own.bytes;
            Ok(place)
        });
        let places = places.collect::<io::Result<Vec<_>>>()?;
        image.buffer.set_storage_layout(StorageLayout::UTiled);
        self.make_levels(&image.buffer, target, &places)?;
        Ok(image)
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_tiles(
        &self,
        size: [u32; 2],
        (levels, count): (&[&[u8]], usize),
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
        let bytes = utiled_texture_bytes(size, count, packing)?;
        // Nobody reads what lies between the levels or beyond their edges.
        let mut buffer = self.allocate_unzeroed(bytes)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: count as u8,
            clamped: false,
            srgb,
            sampler,
            params,
            source: TextureSource::UTiled(None, packing),
        };
        let header = info.descriptor_with_features(self.info().texture_features)?;
        let mut written = Err(invalid("missing U-tiled upload"));
        buffer.initialize_data(bytes, |out| {
            written = pack(size, (levels, count), packing, out, &header);
        })?;
        written?;
        SampledImage::new(ImageView {
            buffer,
            info,
            second: None,
            source: None,
            attachment_load: false,
        })
        .with_texture_charge(charge)
    }
}

#[cfg(test)]
mod tests;
