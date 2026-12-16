//! Bifrost texture + sampler descriptors for normalized 2D sampling.
//! The surface array follows the two 32-byte descriptors, with one
//! 16-byte pointer/stride entry for each mip. Keep each mip BO resident.
mod format;
pub mod pair;
use crate::{Error, Layout, Surface, double, end, word};
pub use format::{BlockFormat, Format};

pub const MAX_MIPS: usize = 15;
pub const TEXTURE_BYTES: usize = 64 + MAX_MIPS * 16;
/// Supported sampler bias, applied in both directions before LOD selection.
pub const MAX_LOD_BIAS: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Wrap {
    Repeat = 8,
    Clamp = 9,
    Border = 11,
    Mirrored = 12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    pub min: Filter,
    pub mag: Filter,
    pub mip: Option<Filter>,
    pub wrap: [Wrap; 2],
}

/// Extra state of a normalized sampler. LOD zero refers to the first
/// visible level. Border values are in the logical RGBA coordinate order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub min_lod: f32,
    pub max_lod: f32,
    pub bias: f32,
    pub border: [f32; 4],
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            min_lod: -1000.0,
            max_lod: 1000.0,
            bias: 0.0,
            border: [0.0; 4],
        }
    }
}

impl SamplerParams {
    pub fn validate(self) -> Result<(), Error> {
        if self.min_lod > self.max_lod
            || !self.min_lod.is_finite()
            || !self.max_lod.is_finite()
            || !self.bias.is_finite()
            || !self.border.into_iter().all(f32::is_finite)
        {
            return Err(Error::InvalidSampler);
        }
        Ok(())
    }
}

impl Sampler {
    pub const NEAREST: Self = Self {
        min: Filter::Nearest,
        mag: Filter::Nearest,
        mip: None,
        wrap: [Wrap::Clamp; 2],
    };
    fn first_word(self, params: SamplerParams) -> u32 {
        // ES 3.2 §8.14.1 requires a zero magnification cutoff. GL 3.3
        // §3.8.12 also allows that choice for all filter combinations.
        // A one-sided clamp fixes the image filter even on a single-level
        // view, where both hardware LOD bounds collapse to zero. Decide
        // before 5.8 rounding and leave bit 29 clear for crossing ranges.
        let (min, mag) = if params.max_lod <= 0.0 {
            (self.mag, self.mag)
        } else if params.min_lod > 0.0 {
            (self.min, self.min)
        } else {
            (self.min, self.mag)
        };
        let min_nearest = min == Filter::Nearest;
        let mag_nearest = mag == Filter::Nearest;
        let mip_mode = match self.mip {
            None => 1,
            Some(Filter::Nearest) => 0,
            Some(Filter::Linear) => 3,
        };
        // For NEAREST disable round-to-even, giving floor(s*extent).
        1 | (9 << 8)
            | ((self.wrap[1] as u32) << 12)
            | ((self.wrap[0] as u32) << 16)
            | (u32::from(!min_nearest || !mag_nearest) << 21)
            | (1 << 25)
            | (1 << 26)
            | (u32::from(min_nearest) << 27)
            | (u32::from(mag_nearest) << 28)
            | (mip_mode << 30)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Texture2D<'a> {
    pub size: [u32; 2],
    pub format: Format,
    pub srgb: bool,
    pub mips: &'a [Surface],
}

impl Texture2D<'_> {
    /// Recheck the full immutable record against a particular device and
    /// image. This also verifies ASTC pointer tags and inactive mip slots.
    pub fn validate_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        image: &[u8],
    ) -> Result<(), Error> {
        if image.len() < TEXTURE_BYTES {
            return Err(Error::Truncated);
        }
        if image != self.encode_with_features(gpu, sampler, params, features)? {
            return Err(Error::InvalidSampler);
        }
        Ok(())
    }

    /// gpu points to the texture header. Bind gpu+32 as the sampler table.
    /// The hardware interprets each level independently at its own pitch.
    pub fn encode(&self, gpu: u64, sampler: Sampler) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_with_params(gpu, sampler, SamplerParams::default())
    }

    pub fn encode_with_params(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_with_features(gpu, sampler, params, [0; 4])
    }

    /// Compressed sampling requires the actual render device's texture
    /// feature registers. Uncompressed views use the same layout as before.
    pub fn encode_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        params.validate()?;
        let last = end(gpu, TEXTURE_BYTES as u64, 32)?;
        let [w, h] = self.size;
        if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
            return Err(Error::InvalidExtent);
        }
        if self.mips.is_empty() || self.mips.len() > w.max(h).ilog2() as usize + 1 {
            return Err(Error::InvalidTarget);
        }
        let mut image = [0; TEXTURE_BYTES];
        let format = self.format.pixel_format(self.srgb, features)?;
        let [bw, bh] = self.format.dimensions();
        let tag = self.format.surface_tag();
        word(&mut image, 0, 2 | (2 << 4) | (format << 10));
        word(&mut image, 4, (w - 1) | ((h - 1) << 16));
        let max_level = self.mips.len() as u32 - 1;
        let mut layout = 0;
        for (i, level) in self.mips.iter().enumerate() {
            // Minify in texels, then round up to complete compression blocks.
            // Layout::UTiled represents 16x16 texel tiles. Native compressed
            // U-tiling uses 4x4 blocks, so only linear uploads are accepted.
            if matches!(self.format, Format::Block(_))
                && !matches!(level.layout, Layout::Linear { .. })
            {
                return Err(Error::InvalidTarget);
            }
            let (block, row, step) = level.layout.checked(
                (w >> i).max(1).div_ceil(bw),
                (h >> i).max(1).div_ceil(bh),
                self.format.block_bytes(),
            )?;
            if i > 0 && block != layout {
                return Err(Error::InvalidTarget);
            }
            layout = block;
            // Surface strides are signed on v7. No negative pitch in this
            // profile. A U-tile row is 16 logical pixel rows.
            if row > i32::MAX as u32 || step > i32::MAX as u32 {
                return Err(Error::InvalidStride);
            }
            if u64::from(step) > level.bytes {
                return Err(Error::InvalidAddress);
            }
            let stop = end(level.gpu, u64::from(step), 64)?;
            if level.gpu < last && gpu < stop {
                return Err(Error::Overlap);
            }
            let at = 64 + 16 * i;
            double(&mut image, at, level.gpu | tag);
            word(&mut image, at + 8, row);
            word(&mut image, at + 12, step);
        }
        word(&mut image, 8, 0x688 | (layout << 12) | (max_level << 16));
        word(&mut image, 12, max_level << 24);
        double(&mut image, 16, gpu + 64);
        word(&mut image, 32, sampler.first_word(params));
        // V7 Sampler: two unsigned 5.8 values, separated by the compare
        // function, followed by signed 8.8 bias. Round ties away from zero.
        if sampler.mip.is_some() {
            let lod = |v: f32| (v.clamp(0.0, max_level as f32) * 256.0).round() as u32;
            word(
                &mut image,
                36,
                lod(params.min_lod) | lod(params.max_lod) << 16,
            );
        }
        let bias = (params.bias.clamp(-MAX_LOD_BIAS, MAX_LOD_BIAS) * 256.0).round() as i16;
        word(&mut image, 40, u32::from(bias as u16));
        if sampler.wrap.contains(&Wrap::Border) {
            // Linear and U-tiled textures use the hardware component order
            // in the format and an identity post-swizzle. The sampler takes
            // logical channels, even when the pixel bytes are stored BGRA.
            for (i, channel) in params.border.into_iter().enumerate() {
                word(
                    &mut image,
                    48 + 4 * i,
                    self.format.border(channel).to_bits(),
                );
            }
        }
        Ok(image)
    }
}

/// Two 2D texture headers, one sampler and a single shared surface entry.
/// The shader reads stencil as RGBA8.a and depth as Z24X8.r. These paired
/// descriptors must point to a different allocation than the ZS target.
pub fn depth_stencil_views(
    gpu: u64,
    size: [u32; 2],
    snapshot: Surface,
) -> Result<[u8; TEXTURE_BYTES], Error> {
    let mut out = Texture2D {
        size,
        format: Format::Rgba8,
        srgb: false,
        mips: &[snapshot],
    }
    .encode(gpu, Sampler::NEAREST)?;
    out.copy_within(32..80, 64);
    double(&mut out, 16, gpu + 96);
    out.copy_within(0..32, 32);
    // Z24X8_UNORM, default channel order, 2D. Only R is consumed.
    word(&mut out, 32, 0x22 | (77 << 22));
    Ok(out)
}
