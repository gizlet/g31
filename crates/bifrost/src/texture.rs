//! Bifrost texture + sampler descriptors for normalized 2D and 3D sampling.
//! The surface array follows the two 32-byte descriptors, with one
//! 16-byte pointer/stride entry for each mip. Keep each mip BO resident.
mod format;
mod layers;
pub mod pair;
use crate::{Error, Layout, Surface, double, end, raster::Compare, word};
pub use format::{BlockFormat, Format};
pub use layers::{Layered, Layers, MAX_LAYERS, MAX_SLICES};

pub const MAX_MIPS: usize = 15;
/// The descriptors of a texture and its sampler.
pub const HEAD_BYTES: usize = 64;
/// The entry of one surface in the table that the descriptor names.
pub const SURFACE_BYTES: usize = 16;
pub const TEXTURE_BYTES: usize = HEAD_BYTES + MAX_MIPS * SURFACE_BYTES;
/// Supported sampler bias, applied in both directions before LOD selection.
pub const MAX_LOD_BIAS: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Wrap {
    Repeat = 8,
    Clamp = 9,
    Border = 11,
    Mirrored = 12,
    /// The image and its mirror image, and then the last texel.
    MirroredOnce = 13,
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

/// What a lookup finds beside an image: red, green, blue and alpha. Formats with
/// integers take floats as the integers in front of them, and the other way round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Border {
    Float([f32; 4]),
    /// Of a format with a sign, too.
    Integer([u32; 4]),
}

impl Default for Border {
    fn default() -> Self {
        Self::Float([0.0; 4])
    }
}

/// Extra state of a sampler. LOD zero refers to the first visible level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub min_lod: f32,
    pub max_lod: f32,
    pub bias: f32,
    pub border: Border,
    /// Lookups in an sRGB format find what memory has, and do not make it linear.
    pub encoded: bool,
    /// The coordinates count texels. The image has one level then.
    pub in_texels: bool,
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
            border: Border::default(),
            encoded: false,
            in_texels: false,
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
            | (u32::from(!params.in_texels) << 25)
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
        self.encode_shape(gpu, sampler, params, features, swizzle)
    }

    fn encode_shape(
        &self,
        gpu: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        swizzle: [u8; 4],
    ) -> Result<[u8; TEXTURE_BYTES], Error> {
        let last = end(gpu, TEXTURE_BYTES as u64, 32)?;
        let [w, h] = self.size;
        if self.mips.is_empty() || self.mips.len() > MAX_MIPS {
            return Err(Error::InvalidTarget);
        }
        let layout = match self.mips[0].layout {
            Layout::UTiled { .. } => 1,
            Layout::Linear { .. } => 2,
            Layout::AfbcTiled { .. } => 12,
        };
        let head = Head {
            size: self.size,
            format: self.format,
            srgb: self.srgb,
            compressed: layout == 12,
            dimension: 2,
            array: 1,
            depth: 1,
            levels: self.mips.len() as u32,
            layout,
            table: gpu + HEAD_BYTES as u64,
        };
        let mut image = [0; TEXTURE_BYTES];
        image[..HEAD_BYTES].copy_from_slice(&head.encode(sampler, params, features, swizzle)?);
        for (mip, level) in self.mips.iter().enumerate() {
            let at = HEAD_BYTES + SURFACE_BYTES * mip;
            if let Layout::AfbcTiled { ytr } = level.layout {
                let bytes = self.format.block_bytes();
                if layout != 12
                    || matches!(self.format, Format::Block(_))
                    || bytes != 4 && self.format != Format::Z16
                {
                    return Err(Error::InvalidTarget);
                }
                let size = [(w >> mip).max(1), (h >> mip).max(1)];
                let afbc = crate::afbc_tiled_layout(size, bytes)?;
                if u64::from(afbc.total_bytes) > level.bytes {
                    return Err(Error::InvalidAddress);
                }
                let stop = end(level.gpu, u64::from(afbc.total_bytes), 4096)?;
                if level.gpu < last && gpu < stop {
                    return Err(Error::Overlap);
                }
                let afbc_tag = u64::from(ytr) | 8 | 16 | 32;
                double(&mut image, at, level.gpu | afbc_tag);
                word(&mut image, at + 8, afbc.tex_row_stride);
                word(&mut image, at + 12, afbc.total_bytes);
                continue;
            }
            let (entry, block, span) = surface(self.size, self.format, mip, 1, level)?;
            if block != layout {
                return Err(Error::InvalidTarget);
            }
            if level.gpu < last && gpu < level.gpu + span {
                return Err(Error::Overlap);
            }
            image[at..at + SURFACE_BYTES].copy_from_slice(&entry);
        }
        Ok(image)
    }
}

/// The entry of one level in the table of surfaces, the number of its layout,
/// and how many bytes it has with so many slices.
fn surface(
    size: [u32; 2],
    format: Format,
    mip: usize,
    slices: u32,
    level: &Surface,
) -> Result<([u8; SURFACE_BYTES], u32, u64), Error> {
    // Minify in texels, then round up to complete compression blocks.
    // Layout::UTiled represents 16x16 texel tiles. Native compressed
    // U-tiling uses 4x4 blocks, so only linear uploads are accepted.
    if matches!(format, Format::Block(_)) && !matches!(level.layout, Layout::Linear { .. }) {
        return Err(Error::InvalidTarget);
    }
    let [bw, bh] = format.dimensions();
    let [w, h] = size.map(|n| (n >> mip).max(1));
    let (block, row, step) =
        level
            .layout
            .checked(w.div_ceil(bw), h.div_ceil(bh), format.block_bytes())?;
    // Surface strides are signed on v7. No negative pitch in this
    // profile. A U-tile row is 16 logical pixel rows.
    if row > i32::MAX as u32 || step > i32::MAX as u32 {
        return Err(Error::InvalidStride);
    }
    let span = u64::from(step) * u64::from(slices);
    if span > level.bytes {
        return Err(Error::InvalidAddress);
    }
    end(level.gpu, span, 64)?;
    let mut entry = [0; SURFACE_BYTES];
    double(&mut entry, 0, level.gpu | format.surface_tag());
    word(&mut entry, 8, row);
    word(&mut entry, 12, step);
    Ok((entry, block, span))
}

/// What the descriptors of a texture and its sampler say besides the state of
/// the sampler.
struct Head {
    size: [u32; 2],
    format: Format,
    srgb: bool,
    /// Whether the surfaces are AFBC.
    compressed: bool,
    /// 0 for a cube, 2 for pictures and 3 for a volume.
    dimension: u32,
    array: u32,
    depth: u32,
    levels: u32,
    layout: u32,
    /// Where the entries of the surfaces are.
    table: u64,
}

impl Head {
    fn encode(
        &self,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
        swizzle: [u8; 4],
    ) -> Result<[u8; HEAD_BYTES], Error> {
        if swizzle.iter().any(|&c| c > 5) {
            return Err(Error::InvalidSampler);
        }
        params.validate()?;
        // A comparison with texels of `Rg32Float` is a fault for the GPU. The
        // kernel resets it then, which also ends jobs of other programs.
        if params.compare.is_some() && !self.format.is_depth() {
            return Err(Error::InvalidSampler);
        }
        let [w, h] = self.size;
        if !self.format.fits(self.size) {
            return Err(Error::InvalidExtent);
        }
        if self.levels == 0 || self.levels > w.max(h).max(self.depth).ilog2() + 1 {
            return Err(Error::InvalidTarget);
        }
        let mut image = [0; HEAD_BYTES];
        // V7 reads compressed images in the orders RGBA and RGB1 only. The
        // swizzle can swap red and blue, and it applies to the border too
        // (Mesa pan_texture_afbc_reswizzle).
        let (texel, swapped) = match self.format {
            Format::Bgra8 if self.compressed => (Format::Rgba8, true),
            Format::Bgrx8 if self.compressed => (Format::Rgbx8, true),
            format => (format, false),
        };
        let format = texel.pixel_format(self.srgb && !params.encoded, features)?;
        word(&mut image, 0, 2 | (self.dimension << 4) | (format << 10));
        word(&mut image, 4, (w - 1) | ((h - 1) << 16));
        let max_level = self.levels - 1;
        let [r, g, b, a] = swizzle.map(|channel| match channel {
            0 | 2 if swapped => 2 - u32::from(channel),
            channel => u32::from(channel),
        });
        let swiz_word = r | (g << 3) | (b << 6) | (a << 9);
        word(
            &mut image,
            8,
            swiz_word | (self.layout << 12) | (max_level << 16),
        );
        word(&mut image, 12, max_level << 24);
        double(&mut image, 16, self.table);
        word(&mut image, 24, self.array - 1);
        word(&mut image, 28, self.depth - 1);
        // Filters reach across the edges of a cube.
        let seamless = u32::from(self.dimension == 0) << 23;
        // There is nothing to choose between with one level.
        let sampler = Sampler {
            mip: sampler.mip.filter(|_| max_level != 0),
            ..sampler
        };
        word(&mut image, 32, sampler.first_word(params) | seamless);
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
        // The unit chooses between the filters by what these limits leave of the
        // level of detail. They end at the last level, behind which a filter
        // would take the time for two, but one step above zero at least. Else a
        // texture with one level would always be magnified.
        const STEP: f32 = 1.0 / 256.0;
        let last = (max_level as f32).max(STEP);
        let lod = |v: f32| (v.clamp(0.0, last) / STEP).round() as u32;
        let limits = lod(params.min_lod) | lod(params.max_lod) << 16;
        word(&mut image, 36, limits | (compare as u32) << 13);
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
            let mut border = self.format.border(params.border);
            if swapped {
                border.swap(0, 2);
            }
            for (i, channel) in border.into_iter().enumerate() {
                word(&mut image, 48 + 4 * i, channel);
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
