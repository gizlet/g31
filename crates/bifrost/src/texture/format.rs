//! V7 sampling formats. Hardware format numbers double as the bit index
//! in TEXTURE_FEATURES_0 for compressed textures. Later architectures
//! use a different plane encoding.
use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockFormat {
    Etc2Rgb8,
    Etc2Rgb8A1,
    Etc2Rgba8,
    EacR11,
    EacR11Snorm,
    EacRg11,
    EacRg11Snorm,
    Astc { width: u8, height: u8 },
    Bc1Rgb,
    Bc1Rgba,
    Bc2Rgba,
    Bc3Rgba,
    Bc4,
    Bc4Snorm,
    Bc5,
    Bc5Snorm,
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
            | Bc5Snorm => 16,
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
            EacR11 | EacR11Snorm | EacRg11 | EacRg11Snorm | Bc4 | Bc4Snorm | Bc5 | Bc5Snorm => {
                !srgb
            }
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
            Etc2Rgb8A1 | Etc2Rgba8 | Astc { .. } | Bc1Rgba | Bc2Rgba | Bc3Rgba => 0,
            // On v7 R001 and RG01 use RGB1. Unstored channels read zero.
            _ => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Rgba8,
    Bgra8,
    Rgbx8,
    Bgrx8,
    R16Unorm,
    Rg16Unorm,
    R16Snorm,
    Rg16Snorm,
    Rg16Float,
    Rgba16Float,
    Z16,
    Z24X8,
    Block(BlockFormat),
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
            Self::R16Unorm | Self::R16Snorm | Self::Z16 => 2,
            Self::Rgba16Float => 8,
            _ => 4,
        }
    }
    pub const fn valid(self, srgb: bool) -> bool {
        match self {
            Self::Block(b) => b.valid(srgb),
            Self::Rgba8 | Self::Bgra8 | Self::Rgbx8 | Self::Bgrx8 => true,
            _ => !srgb,
        }
    }
    pub const fn surface_tag(self) -> u64 {
        match self {
            Self::Block(b) => b.surface_tag(),
            _ => 0,
        }
    }
    /// Tight payload before any alignment or hardware-specific tiling.
    pub fn level_bytes(self, size: [u32; 2]) -> Result<usize, Error> {
        if !self.valid(false) {
            return Err(Error::InvalidTarget);
        }
        if size.iter().any(|x| !(1..=16384).contains(x)) {
            return Err(Error::InvalidExtent);
        }
        let [w, h] = self.dimensions();
        let blocks = u64::from(size[0].div_ceil(w)) * u64::from(size[1].div_ceil(h));
        usize::try_from(blocks * u64::from(self.block_bytes())).map_err(|_| Error::InvalidExtent)
    }
    pub(super) fn pixel_format(self, srgb: bool, features: [u64; 4]) -> Result<u32, Error> {
        if !self.valid(srgb) {
            return Err(Error::InvalidTarget);
        }
        let (index, order) = match self {
            Self::Rgba8 => (187, 0),
            Self::Bgra8 => (187, 4),
            Self::Rgbx8 => (187, 16),
            Self::Bgrx8 => (187, 20),
            Self::R16Unorm => (164, 16),
            Self::Rg16Unorm => (172, 16),
            Self::R16Snorm => (100, 16),
            Self::Rg16Snorm => (108, 16),
            Self::Rg16Float => (207, 16),
            Self::Rgba16Float => (223, 0),
            Self::Z16 => (75, 0),
            Self::Z24X8 => (77, 16),
            Self::Block(b) if b.supported(features) => (u32::from(b.feature_bit()), b.order()),
            Self::Block(_) => return Err(Error::InvalidTarget),
        };
        Ok(order | (index << 12) | (u32::from(srgb) << 20))
    }
    pub(super) fn border(self, channel: f32) -> f32 {
        use BlockFormat::*;
        match self {
            Self::R16Snorm
            | Self::Rg16Snorm
            | Self::Block(EacR11Snorm | EacRg11Snorm | Bc4Snorm | Bc5Snorm) => {
                channel.clamp(-1., 1.)
            }
            Self::Rg16Float | Self::Rgba16Float => channel,
            _ => channel.clamp(0., 1.),
        }
    }
}
