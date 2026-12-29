//! Bifrost texture + sampler descriptors for normalized 2D and 3D sampling.
//! The surface array follows the two 32-byte descriptors, with one
//! 16-byte pointer/stride entry for each mip. Keep each mip BO resident.
mod format;
pub mod pair;
use crate::{Error, Layout, Surface, double, end, raster::Compare, word};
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
    /// Post-sample RGBA channel swizzle (`0=R, 1=G, 2=B, 3=A, 4=0.0, 5=1.0`).
    pub swizzle: [u8; 4],
    /// Maximum hardware anisotropic filtering ratio (`1..=16`; `0` and `1` = isotropic).
    pub max_anisotropy: u8,
    /// Wrap the continuous Z coordinate of a 3D lookup.
    pub wrap_r: Wrap,
    /// API comparison, with the shader reference on the left.
    pub compare: Option<Compare>,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            min_lod: -1000.0,
            max_lod: 1000.0,
            bias: 0.0,
            border: [0.0; 4],
            swizzle: [0, 1, 2, 3],
            max_anisotropy: 1,
            wrap_r: Wrap::Clamp,
            compare: None,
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
            || !self.swizzle.into_iter().all(|c| c <= 5)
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
        1 | ((params.wrap_r as u32) << 8)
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

#[derive(Clone, Copy)]
enum Shape {
    Array(u16),
    Volume(u16),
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
        self.encode_swizzled_with_features(gpu, sampler, params, features, params.swizzle)
    }

    /// Encode with an explicit 4-channel post-swizzle `[R, G, B, A]` where
    /// each lane is `0=R, 1=G, 2=B, 3=A, 4=ZERO, 5=ONE`.
    pub fn encode_swizzled_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        swizzle: [u8; 4],
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_array_swizzled_with_features(gpu, sampler, params, features, swizzle, 1)
    }

    /// Encode a 2D or 2D-array texture (`array_size` in `1..=MAX_MIPS`).
    /// `self.mips` holds `array_size * levels` surfaces in layer-major order.
    pub fn encode_array_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        array_size: u16,
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_array_swizzled_with_features(
            gpu,
            sampler,
            params,
            features,
            params.swizzle,
            array_size,
        )
    }

    pub fn encode_array_swizzled_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        swizzle: [u8; 4],
        array_size: u16,
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_shape(
            gpu,
            sampler,
            params,
            features,
            swizzle,
            Shape::Array(array_size),
        )
    }

    /// A v7 volume uses one linear surface per mip, including every Z slice.
    /// Surface stride is the padded byte size of a single slice.
    pub fn encode_volume_with_features(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        depth: u16,
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        self.encode_shape(
            gpu,
            sampler,
            params,
            features,
            params.swizzle,
            Shape::Volume(depth),
        )
    }

    fn encode_shape(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        swizzle: [u8; 4],
        shape: Shape,
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        let (dim, array_size, depth) = match shape {
            Shape::Array(n) => (2, n, 1),
            Shape::Volume(d) => {
                if !(1..=2048).contains(&d) {
                    return Err(Error::InvalidExtent);
                }
                if matches!(self.format, Format::Block(_) | Format::Z16 | Format::Z24X8)
                    || self
                        .mips
                        .iter()
                        .any(|s| !matches!(s.layout, Layout::Linear { .. }))
                {
                    return Err(Error::InvalidTarget);
                }
                (3, 1, u32::from(d))
            }
        };
        if swizzle.iter().any(|&c| c > 5) {
            return Err(Error::InvalidSampler);
        }
        params.validate()?;
        if params.compare.is_some() && !matches!(self.format, Format::Z16 | Format::Z24X8) {
            return Err(Error::InvalidSampler);
        }
        let last = end(gpu, TEXTURE_BYTES as u64, 32)?;
        let [w, h] = self.size;
        if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
            return Err(Error::InvalidExtent);
        }
        let layers = usize::from(array_size);
        if layers == 0
            || self.mips.is_empty()
            || self.mips.len() > MAX_MIPS
            || !self.mips.len().is_multiple_of(layers)
        {
            return Err(Error::InvalidTarget);
        }
        let level_count = self.mips.len() / layers;
        if level_count > w.max(h).max(depth).ilog2() as usize + 1 {
            return Err(Error::InvalidTarget);
        }
        let mut image = [0; TEXTURE_BYTES];
        // V7 reads compressed images in the orders RGBA and RGB1 only. The
        // swizzle can swap red and blue, and it applies to the border too
        // (Mesa pan_texture_afbc_reswizzle).
        let compressed = matches!(self.mips[0].layout, Layout::AfbcTiled { .. });
        let (texel, swapped) = match self.format {
            Format::Bgra8 if compressed => (Format::Rgba8, true),
            Format::Bgrx8 if compressed => (Format::Rgbx8, true),
            format => (format, false),
        };
        let format = texel.pixel_format(self.srgb, features)?;
        let [bw, bh] = self.format.dimensions();
        let tag = self.format.surface_tag();
        word(&mut image, 0, 2 | (dim << 4) | (format << 10));
        word(&mut image, 4, (w - 1) | ((h - 1) << 16));
        let max_level = level_count as u32 - 1;
        let mut layout = 0;
        for (i, level) in self.mips.iter().enumerate() {
            let mip = i % level_count;
            if let Layout::AfbcTiled { ytr } = level.layout {
                if layers != 1
                    || matches!(self.format, Format::Block(_))
                    || self.format.block_bytes() != 4
                    || (i > 0 && layout != 12)
                {
                    return Err(Error::InvalidTarget);
                }
                let afbc = crate::afbc_tiled_layout([(w >> mip).max(1), (h >> mip).max(1)], 4)?;
                if u64::from(afbc.total_bytes) > level.bytes {
                    return Err(Error::InvalidAddress);
                }
                let stop = end(level.gpu, u64::from(afbc.total_bytes), 4096)?;
                if level.gpu < last && gpu < stop {
                    return Err(Error::Overlap);
                }
                layout = 12;
                let afbc_tag = u64::from(ytr) | 8 | 16 | 32;
                let at = 64 + 16 * i;
                double(&mut image, at, level.gpu | afbc_tag);
                word(&mut image, at + 8, afbc.tex_row_stride);
                word(&mut image, at + 12, afbc.total_bytes);
                continue;
            }
            // Minify in texels, then round up to complete compression blocks.
            // Layout::UTiled represents 16x16 texel tiles. Native compressed
            // U-tiling uses 4x4 blocks, so only linear uploads are accepted.
            if matches!(self.format, Format::Block(_))
                && !matches!(level.layout, Layout::Linear { .. })
            {
                return Err(Error::InvalidTarget);
            }
            let (block, row, step) = level.layout.checked(
                (w >> mip).max(1).div_ceil(bw),
                (h >> mip).max(1).div_ceil(bh),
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
            let span = u64::from(step) * u64::from((depth >> mip).max(1));
            if span > level.bytes {
                return Err(Error::InvalidAddress);
            }
            let stop = end(level.gpu, span, 64)?;
            if level.gpu < last && gpu < stop {
                return Err(Error::Overlap);
            }
            let at = 64 + 16 * i;
            double(&mut image, at, level.gpu | tag);
            word(&mut image, at + 8, row);
            word(&mut image, at + 12, step);
        }
        let [r, g, b, a] = swizzle.map(|channel| match channel {
            0 | 2 if swapped => 2 - u32::from(channel),
            channel => u32::from(channel),
        });
        let swiz_word = r | (g << 3) | (b << 6) | (a << 9);
        word(
            &mut image,
            8,
            swiz_word | (layout << 12) | (max_level << 16),
        );
        word(&mut image, 12, max_level << 24);
        double(&mut image, 16, gpu + 64);
        word(&mut image, 24, u32::from(array_size - 1));
        word(&mut image, 28, depth - 1);
        word(&mut image, 32, sampler.first_word(params));
        // V7 Sampler: two unsigned 5.8 values, separated by the compare
        // function, followed by signed 8.8 bias. Round ties away from zero.
        // The texture unit tests depth against the reference. Both GL and
        // Vulkan specify the reverse operand order (Mesa pan_flip_compare_func).
        let compare = match params.compare.unwrap_or(Compare::Never) {
            Compare::Less => Compare::Greater,
            Compare::Greater => Compare::Less,
            Compare::LessEqual => Compare::GreaterEqual,
            Compare::GreaterEqual => Compare::LessEqual,
            other => other,
        };
        let mut lod_word = (compare as u32) << 13;
        if sampler.mip.is_some() {
            let lod = |v: f32| (v.clamp(0.0, max_level as f32) * 256.0).round() as u32;
            lod_word |= lod(params.min_lod) | lod(params.max_lod) << 16;
        }
        word(&mut image, 36, lod_word);
        let bias = (params.bias.clamp(-MAX_LOD_BIAS, MAX_LOD_BIAS) * 256.0).round() as i16;
        let aniso = params.max_anisotropy.clamp(1, 16);
        let aniso_bits = if aniso > 1 {
            (u32::from(aniso - 1) << 16) | (3 << 24)
        } else {
            0
        };
        word(&mut image, 40, u32::from(bias as u16) | aniso_bits);
        if sampler.wrap.contains(&Wrap::Border) || params.wrap_r == Wrap::Border {
            // Linear and U-tiled textures use the hardware component order
            // in the format and an identity post-swizzle. The sampler takes
            // logical channels, even when the pixel bytes are stored BGRA.
            let mut border = params.border;
            if swapped {
                border.swap(0, 2);
            }
            for (i, channel) in border.into_iter().enumerate() {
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

/// Offset of the shared surface after two texture and two sampler descriptors.
pub const ZS_SURFACE: usize = 128;

/// Each VAR_TEX preload indexes texture and sampler together. The explicit
/// sample path can still use sampler zero for both texture headers.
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
    out.copy_within(64..80, ZS_SURFACE);
    out.copy_within(32..64, 64);
    out.copy_within(32..64, 96);
    double(&mut out, 16, gpu + ZS_SURFACE as u64);
    out.copy_within(0..32, 32);
    // Z24X8_UNORM, default channel order, 2D. Only R is consumed.
    word(&mut out, 32, 0x22 | (77 << 22));
    Ok(out)
}
