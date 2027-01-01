//! V7 sampling formats. Hardware format numbers double as the bit index
//! in TEXTURE_FEATURES_0 for compressed textures. Later architectures
//! use a different plane encoding.
use super::Border;
use crate::{Error, texel::Class};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockFormat {
    Etc2Rgb8,
    Etc2Rgb8A1,
    Etc2Rgba8,
    EacR11,
    EacR11Snorm,
    EacRg11,
    EacRg11Snorm,
    Astc {
        width: u8,
        height: u8,
    },
    Bc1Rgb,
    Bc1Rgba,
    Bc2Rgba,
    Bc3Rgba,
    Bc4,
    Bc4Snorm,
    Bc5,
    Bc5Snorm,
    /// Half floats without a sign.
    Bc6hUfloat,
    Bc6hSfloat,
    Bc7,
}

impl BlockFormat {
    pub const fn dimensions(self) -> [u32; 2] {
        match self {
            Self::Astc { width, height } => [width as u32, height as u32],
            _ => [4, 4],
        }
    }

    pub const fn block_bytes(self) -> u32 {
        use BlockFormat::*;
        match self {
            Etc2Rgb8 | Etc2Rgb8A1 | EacR11 | EacR11Snorm | Bc1Rgb | Bc1Rgba | Bc4 | Bc4Snorm => 8,
            Etc2Rgba8
            | EacRg11
            | EacRg11Snorm
            | Astc { .. }
            | Bc2Rgba
            | Bc3Rgba
            | Bc5
            | Bc5Snorm
            | Bc6hUfloat
            | Bc6hSfloat
            | Bc7 => 16,
        }
    }

    /// Tight application payload. GPU row padding is separate.
    pub fn level_bytes(self, size: [u32; 2]) -> Result<usize, Error> {
        Format::Block(self).level_bytes(size)
    }

    pub const fn feature_bit(self) -> u8 {
        use BlockFormat::*;
        match self {
            Etc2Rgb8 => 1,
            EacR11 => 2,
            Etc2Rgba8 => 3,
            EacRg11 => 4,
            Bc1Rgb | Bc1Rgba => 7,
            Bc2Rgba => 8,
            Bc3Rgba => 9,
            Bc4 => 10,
            Bc4Snorm => 11,
            Bc5 => 12,
            Bc5Snorm => 13,
            Bc6hUfloat => 14,
            Bc6hSfloat => 15,
            Bc7 => 16,
            EacR11Snorm => 17,
            EacRg11Snorm => 18,
            Etc2Rgb8A1 => 19,
            Astc { .. } => 22,
        }
    }

    /// The DRM query widens four 32-bit registers to u64. Only register
    /// zero advertises the compression formats supported by this encoder.
    pub const fn supported(self, features: [u64; 4]) -> bool {
        self.valid(false) && features[0] & (1 << self.feature_bit()) != 0
    }

    pub const fn valid(self, srgb: bool) -> bool {
        use BlockFormat::*;
        match self {
            Astc { width, height } => matches!(
                (width, height),
                (4, 4)
                    | (5, 4 | 5)
                    | (6, 5 | 6)
                    | (8, 5 | 6 | 8)
                    | (10, 5 | 6 | 8 | 10)
                    | (12, 10 | 12)
            ),
            EacR11 | EacR11Snorm | EacRg11 | EacRg11Snorm | Bc4 | Bc4Snorm | Bc5 | Bc5Snorm
            | Bc6hUfloat | Bc6hSfloat => !srgb,
            _ => true,
        }
    }

    /// ASTC dimensions occupy the six free bits of each aligned mip VA.
    /// A tag is meaningful only for a validated footprint.
    pub const fn surface_tag(self) -> u64 {
        const fn dim(d: u8) -> u64 {
            match d {
                4 => 0,
                5 => 1,
                6 => 2,
                8 => 4,
                10 => 6,
                12 => 7,
                _ => 0,
            }
        }
        match self {
            Self::Astc { width, height } => dim(width) | dim(height) << 3,
            _ => 0,
        }
    }

    const fn order(self) -> u32 {
        use BlockFormat::*;
        match self {
            Etc2Rgb8A1 | Etc2Rgba8 | Astc { .. } | Bc1Rgba | Bc2Rgba | Bc3Rgba | Bc7 => 0,
            // On v7 R001 and RG01 use RGB1. Unstored channels read zero.
            _ => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    Rg8Unorm,
    R8Snorm,
    Rg8Snorm,
    Rgba8Snorm,
    Rgb565,
    /// Alpha in the lowest four bits, then blue, green and red.
    Rgba4444,
    /// Alpha in the lowest four bits, then red, green and blue.
    Bgra4444,
    /// Red in the lowest five bits, alpha in the highest one.
    Rgb5A1,
    /// Blue in the lowest five bits, alpha in the highest one.
    Bgr5A1,
    Rgba8,
    Bgra8,
    Rgbx8,
    Bgrx8,
    Rgb10A2Unorm,
    Rgb10A2Uint,
    R11fG11fB10f,
    /// Three times nine bits with one exponent.
    Rgb9E5Float,
    R16Unorm,
    Rg16Unorm,
    /// A number for each channel, and with three of them one in front of the next texel.
    Rgba16Unorm,
    Rgbx16Unorm,
    R16Snorm,
    Rg16Snorm,
    Rgba16Snorm,
    Rgbx16Snorm,
    R16Float,
    Rg16Float,
    Rgba16Float,
    /// As much memory as with alpha, which reads as one.
    Rgbx16Float,
    R32Float,
    Rg32Float,
    Rgb32Float,
    Rgba32Float,
    Z16,
    Z24X8,
    /// A depth in a float.
    Z32,
    /// The same with a word behind it, which has the stencil.
    Z32X32,
    Block(BlockFormat),
    /// Integers, and other texels that buffers have.
    Texel(crate::texel::Format),
}

impl Format {
    pub const fn dimensions(self) -> [u32; 2] {
        match self {
            Self::Block(b) => b.dimensions(),
            _ => [1, 1],
        }
    }
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::Block(b) => b.block_bytes(),
            Self::R8Unorm | Self::R8Snorm => 1,
            Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rgb565
            | Self::Rgba4444
            | Self::Bgra4444
            | Self::Rgb5A1
            | Self::Bgr5A1
            | Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Float
            | Self::Z16 => 2,
            Self::Rgba16Unorm
            | Self::Rgbx16Unorm
            | Self::Rgba16Snorm
            | Self::Rgbx16Snorm
            | Self::Rgba16Float
            | Self::Rgbx16Float
            | Self::Rg32Float
            | Self::Z32X32 => 8,
            Self::Rgb32Float => 12,
            Self::Rgba32Float => 16,
            Self::Texel(format) => format.stride(),
            _ => 4,
        }
    }
    pub const fn valid(self, srgb: bool) -> bool {
        match self {
            Self::Block(b) => b.valid(srgb),
            Self::R8Unorm | Self::Rg8Unorm => true,
            Self::Rgba8 | Self::Bgra8 | Self::Rgbx8 | Self::Bgrx8 => true,
            _ => !srgb,
        }
    }
    /// Whether the texture unit can compare the texels.
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Z16 | Self::Z24X8 | Self::Z32 | Self::Z32X32)
    }
    pub const fn surface_tag(self) -> u64 {
        match self {
            Self::Block(b) => b.surface_tag(),
            _ => 0,
        }
    }
    /// Whether a texture can have this size. A single row of texels, which is
    /// how a buffer looks like, can be longer than the side of a picture.
    pub fn fits(self, [w, h]: [u32; 2]) -> bool {
        let side = 1..=16384;
        let row = 1..=crate::texel::MAX_TEXELS;
        side.contains(&w) && side.contains(&h)
            || h == 1 && row.contains(&w) && self.dimensions() == [1, 1]
    }
    /// Whether a lookup can read a row of blocks behind the last one. The texture
    /// unit takes four rows of texels at once, and with blocks of five, six or ten
    /// rows the last four can go beyond the image. The GPU reports a page fault if
    /// there is no memory.
    pub const fn reads_behind(self) -> bool {
        match self {
            Self::Block(b) => !b.dimensions()[1].is_multiple_of(4),
            _ => false,
        }
    }
    /// Tight payload before any alignment or hardware-specific tiling.
    pub fn level_bytes(self, size: [u32; 2]) -> Result<usize, Error> {
        if !self.valid(false) {
            return Err(Error::InvalidTarget);
        }
        if !self.fits(size) {
            return Err(Error::InvalidExtent);
        }
        let [w, h] = self.dimensions();
        let blocks = u64::from(size[0].div_ceil(w)) * u64::from(size[1].div_ceil(h));
        usize::try_from(blocks * u64::from(self.block_bytes())).map_err(|_| Error::InvalidExtent)
    }
    /// The number of a format with whole texels.
    pub(crate) const fn number(self) -> u32 {
        self.plain().0
    }
    pub(super) fn pixel_format(self, srgb: bool, features: [u64; 4]) -> Result<u32, Error> {
        if !self.valid(srgb) {
            return Err(Error::InvalidTarget);
        }
        let (index, order) = match self {
            Self::Block(b) if b.supported(features) => (u32::from(b.feature_bit()), b.order()),
            Self::Block(_) => return Err(Error::InvalidTarget),
            _ => self.plain(),
        };
        Ok(order | (index << 12) | (u32::from(srgb) << 20))
    }
    /// The number of a format and the order of its channels.
    const fn plain(self) -> (u32, u32) {
        match self {
            Self::R8Unorm => (163, 16),
            Self::Rg8Unorm => (171, 16),
            Self::R8Snorm => (99, 16),
            Self::Rg8Snorm => (107, 16),
            Self::Rgba8Snorm => (123, 0),
            Self::Rgb565 => (64, 20),
            Self::Rgba4444 => (186, 12),
            Self::Bgra4444 => (186, 8),
            Self::Rgb5A1 => (65, 0),
            Self::Bgr5A1 => (65, 4),
            Self::Rgba8 => (187, 0),
            Self::Bgra8 => (187, 4),
            Self::Rgbx8 => (187, 16),
            Self::Bgrx8 => (187, 20),
            Self::Rgb10A2Unorm => (67, 0),
            Self::Rgb10A2Uint => (71, 0),
            Self::R11fG11fB10f => (89, 16),
            Self::Rgb9E5Float => (91, 16),
            Self::R16Unorm => (164, 16),
            Self::Rg16Unorm => (172, 16),
            Self::Rgba16Unorm => (188, 0),
            Self::Rgbx16Unorm => (188, 16),
            Self::R16Snorm => (100, 16),
            Self::Rg16Snorm => (108, 16),
            Self::Rgba16Snorm => (124, 0),
            Self::Rgbx16Snorm => (124, 16),
            Self::R16Float => (199, 16),
            Self::Rg16Float => (207, 16),
            Self::Rgba16Float => (223, 0),
            Self::Rgbx16Float => (223, 16),
            Self::R32Float => (167, 16),
            Self::Rg32Float => (175, 16),
            Self::Rgb32Float => (183, 16),
            Self::Rgba32Float => (191, 0),
            Self::Z16 => (75, 16),
            Self::Z24X8 => (77, 16),
            Self::Z32 => (76, 16),
            Self::Z32X32 => (87, 16),
            Self::Texel(format) => format.pixel(),
            // These depend on what the GPU has.
            Self::Block(_) => (0, 0),
        }
    }
    /// The words that stand for a border in the descriptor of a sampler.
    pub(super) fn border(self, border: Border) -> [u32; 4] {
        use BlockFormat::*;
        let integers = match self {
            Self::Texel(texels) => texels.class() != Class::Float,
            _ => self == Self::Rgb10A2Uint,
        };
        let channels = match border {
            Border::Integer(channels) if integers => return channels,
            Border::Float(channels) if integers => return channels.map(|v| v as i64 as u32),
            Border::Integer(channels) => channels.map(|v| v as i32 as f32),
            Border::Float(channels) => channels,
        };
        let limited = |channel: f32| match self {
            Self::R8Snorm
            | Self::Rg8Snorm
            | Self::Rgba8Snorm
            | Self::R16Snorm
            | Self::Rg16Snorm
            | Self::Rgba16Snorm
            | Self::Rgbx16Snorm
            | Self::Block(EacR11Snorm | EacRg11Snorm | Bc4Snorm | Bc5Snorm) => {
                channel.clamp(-1., 1.)
            }
            Self::R11fG11fB10f
            | Self::Rgb9E5Float
            | Self::R16Float
            | Self::Rg16Float
            | Self::Rgba16Float
            | Self::Rgbx16Float
            | Self::R32Float
            | Self::Rg32Float
            | Self::Rgb32Float
            | Self::Rgba32Float
            | Self::Z32
            | Self::Z32X32
            | Self::Block(Bc6hUfloat | Bc6hSfloat) => channel,
            _ => channel.clamp(0., 1.),
        };
        channels.map(|channel| match channel.is_nan() {
            true => 0,
            false => limited(channel).to_bits(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_and_compact_v7_xml_texture_encodings() {
        let cases = [
            (Format::R8Unorm, 1, 163, 16),
            (Format::Rg8Unorm, 2, 171, 16),
            (Format::R8Snorm, 1, 99, 16),
            (Format::Rg8Snorm, 2, 107, 16),
            (Format::Rgba8Snorm, 4, 123, 0),
            (Format::Rgb10A2Unorm, 4, 67, 0),
            (Format::R11fG11fB10f, 4, 89, 16),
            (Format::Rgb9E5Float, 4, 91, 16),
            (Format::R16Float, 2, 199, 16),
            (Format::Rg16Float, 4, 207, 16),
            (Format::Rgba16Float, 8, 223, 0),
            (Format::Rgbx16Float, 8, 223, 16),
            (Format::R32Float, 4, 167, 16),
            (Format::Rg32Float, 8, 175, 16),
            (Format::Rgb32Float, 12, 183, 16),
            (Format::Rgba32Float, 16, 191, 0),
            (Format::Z16, 2, 75, 16),
            (Format::Z24X8, 4, 77, 16),
            (Format::Z32, 4, 76, 16),
            (Format::Z32X32, 8, 87, 16),
            (Format::Rgba16Unorm, 8, 188, 0),
            (Format::Rgbx16Unorm, 8, 188, 16),
            (Format::Rgba16Snorm, 8, 124, 0),
        ];
        for (fmt, bpp, index, order) in cases {
            assert_eq!(fmt.block_bytes(), bpp);
            let encoded = fmt.pixel_format(false, [0; 4]).unwrap();
            assert_eq!(encoded, order | (index << 12));
            let srgb = matches!(fmt, Format::R8Unorm | Format::Rg8Unorm);
            assert_eq!(fmt.valid(true), srgb);
        }
        // The same numbers as in the table of the attributes.
        use crate::texel::Format as Texel;
        for (texel, format) in [
            (Texel::R8Unorm, Format::R8Unorm),
            (Texel::Rgba8Unorm, Format::Rgba8),
            (Texel::Rg32Float, Format::Rg32Float),
            (Texel::Rgba32Float, Format::Rgba32Float),
        ] {
            let same = Format::Texel(texel);
            assert_eq!(same.block_bytes(), format.block_bytes());
            assert_eq!(
                same.pixel_format(false, [0; 4]).unwrap(),
                format.pixel_format(false, [0; 4]).unwrap()
            );
        }
        let integers = Format::Texel(Texel::Rgba32Uint);
        assert_eq!(integers.pixel_format(false, [0; 4]).unwrap(), 157 << 12);
        assert_eq!(
            Format::Rgba8.pixel_format(true, [0; 4]).unwrap(),
            (187 << 12) | (1 << 20)
        );
    }
}
