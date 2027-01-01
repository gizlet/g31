//! Vulkan format and block metadata, shared by format queries, allocation
//! and copy validation. The ABI consumes the same VkFormat values.
use super::*;
use vk::FormatFeatureFlags as Feature;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device) struct Block {
    pub(in crate::device) width: u32,
    pub(in crate::device) height: u32,
    pub(in crate::device) bytes: u64,
}

impl Block {
    pub(in crate::device) fn of_vk(format: F) -> Result<Self> {
        match texel(format) {
            Some((bytes, _)) => Ok(Self {
                width: 1,
                height: 1,
                bytes,
            }),
            None => Self::of(format),
        }
    }

    pub(in crate::device) fn of(format: F) -> Result<Self> {
        let (width, height, bytes) = match format {
            F::R8G8B8A8_UNORM
            | F::B8G8R8A8_UNORM
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT => (1, 1, 4),
            F::BC1_RGB_UNORM_BLOCK
            | F::BC1_RGB_SRGB_BLOCK
            | F::BC1_RGBA_UNORM_BLOCK
            | F::BC1_RGBA_SRGB_BLOCK
            | F::BC4_UNORM_BLOCK
            | F::BC4_SNORM_BLOCK
            | F::ETC2_R8G8B8_UNORM_BLOCK
            | F::ETC2_R8G8B8_SRGB_BLOCK
            | F::ETC2_R8G8B8A1_UNORM_BLOCK
            | F::ETC2_R8G8B8A1_SRGB_BLOCK
            | F::EAC_R11_UNORM_BLOCK
            | F::EAC_R11_SNORM_BLOCK => (4, 4, 8),
            F::BC2_UNORM_BLOCK
            | F::BC2_SRGB_BLOCK
            | F::BC3_UNORM_BLOCK
            | F::BC3_SRGB_BLOCK
            | F::BC5_UNORM_BLOCK
            | F::BC5_SNORM_BLOCK
            | F::ETC2_R8G8B8A8_UNORM_BLOCK
            | F::ETC2_R8G8B8A8_SRGB_BLOCK
            | F::EAC_R11G11_UNORM_BLOCK
            | F::EAC_R11G11_SNORM_BLOCK
            | F::ASTC_4X4_UNORM_BLOCK
            | F::ASTC_4X4_SRGB_BLOCK => (4, 4, 16),
            F::ASTC_5X4_UNORM_BLOCK | F::ASTC_5X4_SRGB_BLOCK => (5, 4, 16),
            F::ASTC_5X5_UNORM_BLOCK | F::ASTC_5X5_SRGB_BLOCK => (5, 5, 16),
            F::ASTC_6X5_UNORM_BLOCK | F::ASTC_6X5_SRGB_BLOCK => (6, 5, 16),
            F::ASTC_6X6_UNORM_BLOCK | F::ASTC_6X6_SRGB_BLOCK => (6, 6, 16),
            F::ASTC_8X5_UNORM_BLOCK | F::ASTC_8X5_SRGB_BLOCK => (8, 5, 16),
            F::ASTC_8X6_UNORM_BLOCK | F::ASTC_8X6_SRGB_BLOCK => (8, 6, 16),
            F::ASTC_8X8_UNORM_BLOCK | F::ASTC_8X8_SRGB_BLOCK => (8, 8, 16),
            F::ASTC_10X5_UNORM_BLOCK | F::ASTC_10X5_SRGB_BLOCK => (10, 5, 16),
            F::ASTC_10X6_UNORM_BLOCK | F::ASTC_10X6_SRGB_BLOCK => (10, 6, 16),
            F::ASTC_10X8_UNORM_BLOCK | F::ASTC_10X8_SRGB_BLOCK => (10, 8, 16),
            F::ASTC_10X10_UNORM_BLOCK | F::ASTC_10X10_SRGB_BLOCK => (10, 10, 16),
            F::ASTC_12X10_UNORM_BLOCK | F::ASTC_12X10_SRGB_BLOCK => (12, 10, 16),
            F::ASTC_12X12_UNORM_BLOCK | F::ASTC_12X12_SRGB_BLOCK => (12, 12, 16),
            _ => return Err(BAD_FORMAT),
        };
        Ok(Self {
            width,
            height,
            bytes,
        })
    }

    pub(in crate::device) fn row_bytes(self, pixels: u32) -> u64 {
        u64::from(pixels.div_ceil(self.width)) * self.bytes
    }

    /// How many blocks in both directions have these texels.
    pub(in crate::device) fn cover(self, extent: vk::Extent3D) -> [u32; 2] {
        [
            extent.width.div_ceil(self.width),
            extent.height.div_ceil(self.height),
        ]
    }
}

pub(crate) fn sampled(format: F) -> bool {
    !matches!(format, F::R8G8B8A8_UINT | F::R8G8B8A8_SINT) && Block::of(format).is_ok()
}

/// What images can be used for because of their format, beside copies.
type Use = u8;
/// Shaders and blits read them.
const READ: Use = 1;
/// The same with a mean of several texels.
const FILTER: Use = 2;
/// Passes and blits write to them.
const DRAW: Use = 4;
const BLEND: Use = 8;
const DEPTH: Use = 16;
/// Compute shaders load and store single ones.
const STORE: Use = 32;

/// The bytes of a texel, and what images of such texels can be used for.
fn texel(format: F) -> Option<(u64, Use)> {
    let (bytes, uses) = plain_texel(format)?;
    let stored = if stored(format) { STORE } else { 0 };
    Some((bytes, uses | stored))
}

fn plain_texel(format: F) -> Option<(u64, Use)> {
    const SMOOTH: Use = READ | FILTER;
    const TARGET: Use = SMOOTH | DRAW | BLEND;
    /// Whole numbers, which have no mean.
    const WHOLE: Use = READ | DRAW;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM => (1, TARGET),
        F::R8_UINT | F::R8_SINT => (1, WHOLE),
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_SFLOAT => (2, TARGET),
        F::R4G4B4A4_UNORM_PACK16 | F::B4G4R4A4_UNORM_PACK16 => (2, SMOOTH),
        F::R8G8_UINT | F::R8G8_SINT | F::R16_UINT | F::R16_SINT => (2, WHOLE),
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SRGB_PACK32
        | F::R8G8B8A8_SNORM
        | F::A8B8G8R8_SNORM_PACK32
        | F::A2B10G10R10_UNORM_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_SFLOAT
        | F::R32_SFLOAT
        | F::B10G11R11_UFLOAT_PACK32 => (4, TARGET),
        F::E5B9G9R9_UFLOAT_PACK32 => (4, SMOOTH),
        F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::A8B8G8R8_UINT_PACK32
        | F::A8B8G8R8_SINT_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R32_UINT
        | F::R32_SINT => (4, WHOLE),
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT => (8, TARGET),
        F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R32G32_UINT | F::R32G32_SINT => (8, WHOLE),
        F::R32G32B32A32_SFLOAT => (16, TARGET),
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => (16, WHOLE),
        F::D16_UNORM => (2, SMOOTH | DEPTH),
        F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => (4, SMOOTH | DEPTH),
        F::D32_SFLOAT => (4, SMOOTH | DEPTH),
        _ => return None,
    })
}

/// Whether compute shaders can load and store single texels of an image or of a buffer.
pub(crate) fn stored(format: F) -> bool {
    matches!(
        format,
        F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::A8B8G8R8_UNORM_PACK32
            | F::A8B8G8R8_SNORM_PACK32
            | F::A8B8G8R8_UINT_PACK32
            | F::A8B8G8R8_SINT_PACK32
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R16G16B16A16_SFLOAT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32_SFLOAT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32_SFLOAT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32A32_SFLOAT
    )
}

/// Whether the texels are depths, perhaps with a stencil.
pub(crate) fn is_depth(format: F) -> bool {
    matches!(format, F::D16_UNORM | F::D32_SFLOAT) || packs_depth(format)
}

/// Whether each texel has a depth in the first three of its four bytes. The last one is
/// the stencil or nothing.
pub(in crate::device) fn packs_depth(format: F) -> bool {
    matches!(format, F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32)
}

/// What the core calls a format of depths that passes have.
pub(in crate::device) fn depth_code(format: F) -> Option<u8> {
    use g31_abi::vk::{DEPTH_D16, DEPTH_D24S8, DEPTH_D32F};
    match format {
        F::D16_UNORM => Some(DEPTH_D16),
        F::D32_SFLOAT => Some(DEPTH_D32F),
        _ => packs_depth(format).then_some(DEPTH_D24S8),
    }
}

/// The aspects that images of this format have.
pub(in crate::device) fn aspects(format: F) -> vk::ImageAspectFlags {
    use vk::ImageAspectFlags as Aspect;
    match format {
        F::D24_UNORM_S8_UINT => Aspect::DEPTH | Aspect::STENCIL,
        _ if is_depth(format) => Aspect::DEPTH,
        _ => Aspect::COLOR,
    }
}

/// Whether views of an image can have another format: that of texels with as many bytes, or
/// of blocks that are as large. Depths have no other one.
pub(in crate::device) fn is_compatible(format: F, other: F) -> bool {
    let (Ok(a), Ok(b)) = (Block::of_vk(format), Block::of_vk(other)) else {
        return false;
    };
    let same = (a.width, a.height, a.bytes) == (b.width, b.height, b.bytes);
    format == other || same && !is_depth(format) && !is_depth(other)
}

/// Whether passes and blits write to images of this format.
pub(crate) fn drawn_vk(format: F) -> bool {
    texel(format).is_some_and(|(_, uses)| uses & DRAW != 0)
}

pub(crate) fn sampled_vk(format: F) -> bool {
    texel(format).is_some_and(|(_, uses)| uses & READ != 0) || sampled(format)
}

/// Whether vertex shaders can get their inputs in this format. The numbers are
/// in groups: normalized, scaled and whole ones with one to four components of
/// 8, 16 and 32 bits.
fn feeds_vertices(format: F) -> bool {
    matches!(
        format,
        F::B8G8R8A8_UNORM
            | F::A8B8G8R8_UNORM_PACK32
            | F::A8B8G8R8_SNORM_PACK32
            | F::A8B8G8R8_UINT_PACK32
            | F::A8B8G8R8_SINT_PACK32
    ) || matches!(format.as_raw(), 9..=14 | 16..=21 | 23..=28 | 37..=42 | 64..=109)
}

pub(crate) fn formats_vk(format: F, caps: ImageCaps) -> vk::FormatProperties {
    let ImageCaps {
        volume,
        d16,
        kernels,
        ..
    } = caps;
    let transfer = Feature::TRANSFER_SRC | Feature::TRANSFER_DST;
    let mut result = vk::FormatProperties::default();
    // Without the interface for volumes nobody can read depths either.
    let uses = match texel(format) {
        Some((_, uses)) if is_depth(format) => match format {
            _ if !volume => packs_depth(format).then_some(uses & DEPTH),
            F::D16_UNORM if !d16 => Some(uses & !DEPTH),
            F::D32_SFLOAT if !kernels => Some(uses & !DEPTH),
            _ => Some(uses),
        },
        Some((_, uses)) => Some(uses),
        None => sampled(format).then_some(READ | FILTER),
    };
    if let Some(uses) = uses {
        let mut features = transfer;
        for (bit, feature) in [
            (READ, Feature::SAMPLED_IMAGE | Feature::BLIT_SRC),
            (FILTER, Feature::SAMPLED_IMAGE_FILTER_LINEAR),
            (DRAW, Feature::COLOR_ATTACHMENT | Feature::BLIT_DST),
            (BLEND, Feature::COLOR_ATTACHMENT_BLEND),
            (DEPTH, Feature::DEPTH_STENCIL_ATTACHMENT),
        ] {
            if uses & bit != 0 {
                features |= feature;
            }
        }
        let atomic = matches!(format, F::R32_UINT | F::R32_SINT);
        if kernels && uses & STORE != 0 {
            features |= Feature::STORAGE_IMAGE;
            result.buffer_features |= Feature::STORAGE_TEXEL_BUFFER;
            if atomic {
                features |= Feature::STORAGE_IMAGE_ATOMIC;
                result.buffer_features |= Feature::STORAGE_TEXEL_BUFFER_ATOMIC;
            }
        }
        result.optimal_tiling_features = features;
        // Images with colors are always rows of texels, unless they are compressed.
        let plain = Block::of_vk(format).is_ok_and(|block| block.width == 1);
        if plain && !is_depth(format) {
            let stores = Feature::STORAGE_IMAGE | Feature::STORAGE_IMAGE_ATOMIC;
            result.linear_tiling_features = features & !stores;
        }
    }
    if feeds_vertices(format) {
        result.buffer_features |= Feature::VERTEX_BUFFER;
    }
    if super::texels::bytes(format).is_some() {
        result.buffer_features |= Feature::UNIFORM_TEXEL_BUFFER;
    }
    result
}

pub(crate) fn formats(format: F) -> vk::FormatProperties {
    let mut result = vk::FormatProperties::default();
    let transfer = Feature::TRANSFER_SRC | Feature::TRANSFER_DST;
    if FORMATS.contains(&format) {
        result.linear_tiling_features = transfer;
    }
    if sampled(format) {
        result.optimal_tiling_features = transfer
            | Feature::SAMPLED_IMAGE
            | Feature::SAMPLED_IMAGE_FILTER_LINEAR
            | Feature::BLIT_SRC;
    }
    if matches!(format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM) {
        result.linear_tiling_features |= Feature::COLOR_ATTACHMENT
            | Feature::BLIT_SRC
            | Feature::BLIT_DST
            | Feature::SAMPLED_IMAGE
            | Feature::SAMPLED_IMAGE_FILTER_LINEAR;
        result.optimal_tiling_features |= Feature::COLOR_ATTACHMENT | Feature::BLIT_DST;
    }
    if format == F::R32G32_SFLOAT {
        result.buffer_features = Feature::VERTEX_BUFFER;
    }
    result
}

#[derive(Default, Clone, Copy)]
pub(crate) struct ImageCaps {
    pub volume: bool,
    pub d16: bool,
    pub vector: bool,
    pub msaa: bool,
    /// Compute shaders load and store texels of any shape of images.
    pub kernels: bool,
}

pub(crate) fn properties_vk(
    format: F,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: Usage,
    flags: vk::ImageCreateFlags,
    max_bytes: u64,
    caps: ImageCaps,
) -> Result<vk::ImageFormatProperties> {
    let ImageCaps {
        volume,
        vector,
        msaa,
        kernels,
        ..
    } = caps;
    let block = Block::of_vk(format)?;
    if usage.contains(Usage::STORAGE) && !kernels {
        let allowed = Usage::STORAGE | Usage::SAMPLED | Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
        if !vector
            || format != F::R8G8B8A8_UNORM
            || ty != vk::ImageType::TYPE_2D
            || tiling != vk::ImageTiling::OPTIMAL
            || !flags.is_empty()
            || !allowed.contains(usage)
            || max_bytes < ALIGNMENT
        {
            return Err(BAD_FORMAT);
        }
        let max_size = max_bytes.min(u64::from(u32::MAX)) & !(ALIGNMENT - 1);
        return Ok(vk::ImageFormatProperties {
            max_extent: vk::Extent3D {
                width: (max_size / 4).min(4096) as u32,
                height: (max_size / ALIGNMENT).min(4096) as u32,
                depth: 1,
            },
            max_mip_levels: 1,
            max_array_layers: 1,
            sample_counts: vk::SampleCountFlags::TYPE_1,
            max_resource_size: max_size,
        });
    }
    let optimal = tiling == vk::ImageTiling::OPTIMAL;
    let features = match tiling {
        vk::ImageTiling::OPTIMAL => formats_vk(format, caps).optimal_tiling_features,
        vk::ImageTiling::LINEAR => formats_vk(format, caps).linear_tiling_features,
        _ => return Err(BAD_FORMAT),
    };
    let flat = ty == vk::ImageType::TYPE_2D;
    let line = ty == vk::ImageType::TYPE_1D;
    let volumes = ty == vk::ImageType::TYPE_3D;
    let color = !volumes && features.contains(Feature::COLOR_ATTACHMENT);
    let depth = !volumes && features.contains(Feature::DEPTH_STENCIL_ATTACHMENT);
    let mut supported = Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
    if features.contains(Feature::SAMPLED_IMAGE) {
        supported |= Usage::SAMPLED;
    }
    if features.contains(Feature::STORAGE_IMAGE) {
        supported |= Usage::STORAGE;
    }
    if color {
        supported |= Usage::COLOR_ATTACHMENT;
    }
    if depth {
        supported |= Usage::DEPTH_STENCIL_ATTACHMENT;
    }
    if color || depth {
        supported |= Usage::INPUT_ATTACHMENT;
        if optimal {
            supported |= Usage::TRANSIENT_ATTACHMENT;
        }
    }
    let attached =
        Usage::COLOR_ATTACHMENT | Usage::DEPTH_STENCIL_ATTACHMENT | Usage::INPUT_ATTACHMENT;
    let mut allowed_flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
    if optimal && flat {
        allowed_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if features.is_empty()
        || !(flat || line || volumes && volume)
        || !flat && !(optimal && block.width == 1)
        || volumes && is_depth(format)
        || usage.contains(Usage::TRANSIENT_ATTACHMENT)
            && (!(Usage::TRANSIENT_ATTACHMENT | attached).contains(usage)
                || !usage.intersects(attached))
        || !allowed_flags.contains(flags)
        || usage.is_empty()
        || !supported.contains(usage)
        || max_bytes < ALIGNMENT
    {
        return Err(BAD_FORMAT);
    }
    let max_size = max_bytes.min(u32::MAX as u64) & !(ALIGNMENT - 1);
    let dimension = if volumes { MAX_DEPTH } else { MAX_DIMENSION };
    let width = (max_size / block.bytes * u64::from(block.width)).min(dimension.into()) as u32;
    let height = (max_size / ALIGNMENT * u64::from(block.height)).min(dimension.into()) as u32;
    let mut samples = vk::SampleCountFlags::TYPE_1;
    // Older cores resolve eight bits for each channel, and have depths for passes only.
    let layered = match kernels {
        true => color || depth,
        false if color => matches!(format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM),
        false => {
            msaa && packs_depth(format)
                && usage.contains(Usage::DEPTH_STENCIL_ATTACHMENT)
                && (Usage::DEPTH_STENCIL_ATTACHMENT | Usage::TRANSIENT_ATTACHMENT).contains(usage)
        }
    };
    if optimal
        && flat
        && layered
        && !usage.contains(Usage::STORAGE)
        && vk::ImageCreateFlags::MUTABLE_FORMAT.contains(flags)
        && max_size >= 4 * ALIGNMENT
    {
        samples |= vk::SampleCountFlags::TYPE_4;
    }
    Ok(vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width,
            height: if line { 1 } else { height },
            depth: if volumes { height } else { 1 },
        },
        max_mip_levels: if optimal {
            width.max(height).ilog2() + 1
        } else {
            1
        },
        max_array_layers: if optimal && !volumes { MAX_LAYERS } else { 1 },
        sample_counts: samples,
        max_resource_size: max_size,
    })
}

pub(crate) fn properties(
    format: F,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: Usage,
    flags: vk::ImageCreateFlags,
    max_bytes: u64,
) -> Result<vk::ImageFormatProperties> {
    let block = Block::of(format)?;
    let optimal = tiling == vk::ImageTiling::OPTIMAL;
    let features = match tiling {
        vk::ImageTiling::OPTIMAL => formats(format).optimal_tiling_features,
        vk::ImageTiling::LINEAR => formats(format).linear_tiling_features,
        _ => return Err(BAD_FORMAT),
    };
    let color = features.contains(Feature::COLOR_ATTACHMENT);
    let mut supported = Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
    if features.contains(Feature::SAMPLED_IMAGE) {
        supported |= Usage::SAMPLED;
    }
    if color {
        supported |= Usage::COLOR_ATTACHMENT;
        if optimal {
            supported |= Usage::TRANSIENT_ATTACHMENT;
        }
    }
    if features.is_empty()
        || ty != vk::ImageType::TYPE_2D
        || usage.contains(Usage::TRANSIENT_ATTACHMENT)
            && usage != (Usage::TRANSIENT_ATTACHMENT | Usage::COLOR_ATTACHMENT)
        || !flags.is_empty()
        || usage.is_empty()
        || !supported.contains(usage)
        || max_bytes < ALIGNMENT
    {
        return Err(BAD_FORMAT);
    }

    let max_size = max_bytes.min(u32::MAX as u64) & !(ALIGNMENT - 1);
    // A TRANSFER_SRC can also be sampled by blit even without SAMPLED.
    // Reserve room for the worst missing native format, ASTC 4x4 UNORM
    // decoded to RGBA16F. A complete 2048-square chain, including the
    // input scratch and both CPU and GPU copies on 64 KiB pages, costs
    // 93,716,480 bytes out of the core's 96 MiB fallback budget.
    let dimension = if block.width > 1 && usage.intersects(Usage::SAMPLED | Usage::TRANSFER_SRC) {
        2048
    } else {
        MAX_DIMENSION
    };
    let width = (max_size / block.bytes * u64::from(block.width)).min(dimension.into()) as u32;
    let height = (max_size / ALIGNMENT * u64::from(block.height)).min(dimension.into()) as u32;
    let mut samples = vk::SampleCountFlags::TYPE_1;
    if optimal && color && !usage.contains(Usage::SAMPLED) && max_size >= 4 * ALIGNMENT {
        samples |= vk::SampleCountFlags::TYPE_4;
    }
    Ok(vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        max_mip_levels: if optimal {
            width.max(height).ilog2() + 1
        } else {
            1
        },
        max_array_layers: 1,
        sample_counts: samples,
        max_resource_size: max_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{ImageCreateFlags as Flags, ImageTiling as Tiling, ImageType as Ty};

    #[test]
    fn msaa4_depth_queries_require_the_new_core_and_attachment_only_usage() {
        let usage = Usage::DEPTH_STENCIL_ATTACHMENT;
        let transient = usage | Usage::TRANSIENT_ATTACHMENT;
        let query = |format, usage, msaa| {
            properties_vk(
                format,
                Ty::TYPE_2D,
                Tiling::OPTIMAL,
                usage,
                Flags::empty(),
                1 << 20,
                ImageCaps {
                    volume: true,
                    msaa,
                    ..Default::default()
                },
            )
        };
        let four = vk::SampleCountFlags::TYPE_4;
        let z = F::D24_UNORM_S8_UINT;
        for usage in [usage, transient] {
            assert!(!query(z, usage, false).unwrap().sample_counts.contains(four));
        }
        assert!(
            query(z, transient, true)
                .unwrap()
                .sample_counts
                .contains(four)
        );
        assert!(query(z, usage, true).unwrap().sample_counts.contains(four));
        for extra in [Usage::TRANSFER_SRC, Usage::TRANSFER_DST, Usage::SAMPLED] {
            assert!(
                !query(z, usage | extra, true)
                    .unwrap()
                    .sample_counts
                    .contains(four)
            );
            assert!(query(z, transient | extra, true).is_err());
        }
        assert!(query(F::D16_UNORM, transient, true).is_err());
        assert!(query(z, Usage::TRANSIENT_ATTACHMENT, true).is_err());
        let p = Level::new([17, 3], 1, 0, Block::of_vk(z).unwrap(), four);
        assert_eq!((p.stride, p.bytes), (128, 4 * 3 * 128));
        let color = Usage::COLOR_ATTACHMENT | Usage::TRANSIENT_ATTACHMENT;
        for fmt in [F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM] {
            assert!(
                query(fmt, color, false)
                    .unwrap()
                    .sample_counts
                    .contains(four)
            );
            assert!(
                formats_vk(fmt, ImageCaps::default())
                    .optimal_tiling_features
                    .contains(Feature::COLOR_ATTACHMENT_BLEND)
            );
        }
        assert!(
            !query(F::R16G16_SFLOAT, color, true)
                .unwrap()
                .sample_counts
                .contains(four)
        );
    }

    #[test]
    fn images_with_one_dimension_are_targets_and_views_can_have_other_formats() {
        let caps = ImageCaps {
            volume: true,
            d16: true,
            ..Default::default()
        };
        let query = |format, ty, usage, flags| {
            properties_vk(format, ty, Tiling::OPTIMAL, usage, flags, 1 << 24, caps)
        };
        let (color, depth) = (Usage::COLOR_ATTACHMENT, Usage::DEPTH_STENCIL_ATTACHMENT);
        for extra in [Usage::SAMPLED, Usage::INPUT_ATTACHMENT] {
            for (format, usage) in [
                (F::R8G8B8A8_UNORM, color),
                (F::R32G32B32A32_UINT, color),
                (F::D16_UNORM, depth),
                (F::D24_UNORM_S8_UINT, depth),
            ] {
                let usage = usage | extra;
                let line = query(format, Ty::TYPE_1D, usage, Flags::empty()).unwrap();
                let one = vk::SampleCountFlags::TYPE_1;
                assert!(line.max_extent.height == 1 && line.sample_counts == one);
                assert!(query(format, Ty::TYPE_3D, usage, Flags::empty()).is_err());
                for ty in [Ty::TYPE_1D, Ty::TYPE_2D] {
                    assert!(query(format, ty, usage, Flags::MUTABLE_FORMAT).is_ok());
                }
            }
        }
        for (a, b, fits) in [
            (F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, true),
            (F::R8G8B8A8_UNORM, F::R32_SFLOAT, true),
            (F::R8G8B8A8_UNORM, F::R16_SFLOAT, false),
            (F::R32_SFLOAT, F::D32_SFLOAT, false),
            (F::D16_UNORM, F::D16_UNORM, true),
            (F::ASTC_4X4_UNORM_BLOCK, F::ASTC_4X4_SRGB_BLOCK, true),
            (F::ASTC_4X4_UNORM_BLOCK, F::ASTC_8X8_UNORM_BLOCK, false),
            (F::ASTC_4X4_UNORM_BLOCK, F::R32G32B32A32_UINT, false),
        ] {
            assert_eq!(is_compatible(a, b), fits);
        }
    }

    #[test]
    fn volumes_need_the_interface_of_the_core_and_have_all_levels() {
        let query = |ty, usage, flags, volume| {
            properties_vk(
                F::R8G8B8A8_UNORM,
                ty,
                Tiling::OPTIMAL,
                usage,
                flags,
                1 << 24,
                ImageCaps {
                    volume,
                    ..Default::default()
                },
            )
        };
        let usage = Usage::TRANSFER_DST | Usage::SAMPLED;
        let flags = Flags::empty();
        assert!(query(Ty::TYPE_3D, usage, flags, false).is_err());
        assert!(query(Ty::TYPE_3D, usage | Usage::COLOR_ATTACHMENT, flags, true).is_err());
        assert!(query(Ty::TYPE_3D, usage, Flags::CUBE_COMPATIBLE, true).is_err());
        let v = query(Ty::TYPE_3D, usage, flags, true).unwrap();
        assert_eq!(
            (v.max_extent.depth, v.max_mip_levels, v.max_array_layers),
            (2048, 12, 1)
        );
        assert!(v.sample_counts == vk::SampleCountFlags::TYPE_1);
        let a = query(Ty::TYPE_2D, usage, flags, true).unwrap();
        assert_eq!((a.max_extent.depth, a.max_array_layers), (1, 256));
        let line = query(Ty::TYPE_1D, usage, flags, true).unwrap();
        assert_eq!((line.max_extent.height, line.max_extent.depth), (1, 1));
        assert_eq!((line.max_mip_levels, line.max_array_layers), (15, 256));
        assert!(query(Ty::TYPE_1D, usage, Flags::CUBE_COMPATIBLE, true).is_err());
        assert!(
            properties(
                F::R8G8B8A8_UNORM,
                Ty::TYPE_3D,
                Tiling::OPTIMAL,
                usage,
                flags,
                1 << 24
            )
            .is_err()
        );
    }

    #[test]
    fn d16_advertises_single_sample_depth_only_after_negotiation() {
        let fmt = F::D16_UNORM;
        let depth = Usage::DEPTH_STENCIL_ATTACHMENT;
        let query = |usage, ty, tiling, flags, volume, d16| {
            properties_vk(
                fmt,
                ty,
                tiling,
                usage,
                flags,
                1 << 24,
                ImageCaps {
                    volume,
                    d16,
                    msaa: true,
                    ..Default::default()
                },
            )
        };
        let optimal = Tiling::OPTIMAL;
        let ty = Ty::TYPE_2D;
        let flags = Flags::empty();
        for (volume, d16) in [(false, false), (false, true), (true, false), (true, true)] {
            let caps = ImageCaps {
                volume,
                d16,
                ..Default::default()
            };
            let f = formats_vk(fmt, caps);
            assert_eq!(
                f.optimal_tiling_features
                    .contains(Feature::DEPTH_STENCIL_ATTACHMENT),
                volume && d16
            );
            assert_eq!(
                f.optimal_tiling_features
                    .contains(Feature::SAMPLED_IMAGE | Feature::SAMPLED_IMAGE_FILTER_LINEAR),
                volume
            );
            assert!(f.linear_tiling_features.is_empty());
            for usage in [
                depth,
                depth | Usage::SAMPLED,
                depth | Usage::TRANSFER_SRC | Usage::TRANSFER_DST,
            ] {
                let q = query(usage, ty, optimal, flags, volume, d16);
                assert_eq!(q.is_ok(), volume && d16);
                if let Ok(limits) = q {
                    assert!(limits.sample_counts == vk::SampleCountFlags::TYPE_1);
                    assert_eq!(
                        (
                            limits.max_mip_levels,
                            limits.max_array_layers,
                            limits.max_extent.depth
                        ),
                        (15, 256, 1)
                    );
                }
            }
        }
        for (extra, fits) in [
            (Usage::TRANSIENT_ATTACHMENT, true),
            (Usage::COLOR_ATTACHMENT, false),
            (Usage::STORAGE, false),
            (Usage::INPUT_ATTACHMENT, true),
        ] {
            let q = query(depth | extra, ty, optimal, flags, true, true);
            assert_eq!(q.is_ok(), fits);
        }
        assert!(query(depth, Ty::TYPE_3D, optimal, flags, true, true).is_err());
        assert!(query(depth, ty, Tiling::LINEAR, flags, true, true).is_err());
        assert!(query(depth, ty, optimal, Flags::CUBE_COMPATIBLE, true, true).is_ok());
    }

    /// What the tables "Mandatory format support" of Vulkan 1.0 ask of images that
    /// shaders sample.
    #[test]
    fn all_formats_that_every_driver_samples_are_there() {
        let smooth = Feature::SAMPLED_IMAGE_FILTER_LINEAR;
        for (format, filters) in [
            (F::B4G4R4A4_UNORM_PACK16, true),
            (F::R5G6B5_UNORM_PACK16, true),
            (F::A1R5G5B5_UNORM_PACK16, true),
            (F::R8_UNORM, true),
            (F::R8_SNORM, true),
            (F::R8_UINT, false),
            (F::R8_SINT, false),
            (F::R8G8_UNORM, true),
            (F::R8G8_SNORM, true),
            (F::R8G8_UINT, false),
            (F::R8G8_SINT, false),
            (F::R8G8B8A8_UNORM, true),
            (F::R8G8B8A8_SNORM, true),
            (F::R8G8B8A8_UINT, false),
            (F::R8G8B8A8_SINT, false),
            (F::R8G8B8A8_SRGB, true),
            (F::B8G8R8A8_UNORM, true),
            (F::B8G8R8A8_SRGB, true),
            (F::A8B8G8R8_UNORM_PACK32, true),
            (F::A8B8G8R8_SNORM_PACK32, true),
            (F::A8B8G8R8_UINT_PACK32, false),
            (F::A8B8G8R8_SINT_PACK32, false),
            (F::A8B8G8R8_SRGB_PACK32, true),
            (F::A2B10G10R10_UNORM_PACK32, true),
            (F::A2B10G10R10_UINT_PACK32, false),
            (F::R16_UINT, false),
            (F::R16_SINT, false),
            (F::R16_SFLOAT, true),
            (F::R16G16_UINT, false),
            (F::R16G16_SINT, false),
            (F::R16G16_SFLOAT, true),
            (F::R16G16B16A16_UINT, false),
            (F::R16G16B16A16_SINT, false),
            (F::R16G16B16A16_SFLOAT, true),
            (F::R32_UINT, false),
            (F::R32_SINT, false),
            (F::R32_SFLOAT, true),
            (F::R32G32_UINT, false),
            (F::R32G32_SINT, false),
            (F::R32G32_SFLOAT, true),
            (F::R32G32B32A32_UINT, false),
            (F::R32G32B32A32_SINT, false),
            (F::R32G32B32A32_SFLOAT, true),
            (F::B10G11R11_UFLOAT_PACK32, true),
            (F::E5B9G9R9_UFLOAT_PACK32, true),
            (F::D16_UNORM, true),
            (F::D32_SFLOAT, true),
        ] {
            let caps = ImageCaps {
                volume: true,
                d16: true,
                ..Default::default()
            };
            let features = formats_vk(format, caps).optimal_tiling_features;
            let name = format.as_raw();
            assert!(features.contains(Feature::SAMPLED_IMAGE), "{name}");
            assert_eq!(features.contains(smooth), filters, "{name}");
            assert!(sampled_vk(format));
            // Buffers and images have texels of the same size.
            let bytes = Block::of_vk(format).unwrap().bytes;
            let row = crate::device::texels::bytes(format);
            assert!(row.is_none_or(|row| u64::from(row) == bytes), "{name}");
        }
        assert!(!sampled_vk(F::R8G8B8_UNORM));
    }

    /// The same tables for images that passes and blits write to.
    #[test]
    fn all_formats_that_every_driver_draws_to_are_there() {
        let target = Feature::COLOR_ATTACHMENT | Feature::BLIT_DST | Feature::BLIT_SRC;
        let blended = [
            F::R5G6B5_UNORM_PACK16,
            F::A1R5G5B5_UNORM_PACK16,
            F::R8_UNORM,
            F::R8G8_UNORM,
            F::R8G8B8A8_UNORM,
            F::R8G8B8A8_SRGB,
            F::B8G8R8A8_UNORM,
            F::B8G8R8A8_SRGB,
            F::A8B8G8R8_UNORM_PACK32,
            F::A8B8G8R8_SRGB_PACK32,
            F::A2B10G10R10_UNORM_PACK32,
            F::R16_SFLOAT,
            F::R16G16_SFLOAT,
            F::R16G16B16A16_SFLOAT,
        ];
        let others = [
            F::R8_UINT,
            F::R8_SINT,
            F::R8G8_UINT,
            F::R8G8_SINT,
            F::R8G8B8A8_UINT,
            F::R8G8B8A8_SINT,
            F::A8B8G8R8_UINT_PACK32,
            F::A8B8G8R8_SINT_PACK32,
            F::A2B10G10R10_UINT_PACK32,
            F::R16_UINT,
            F::R16_SINT,
            F::R16G16_UINT,
            F::R16G16_SINT,
            F::R16G16B16A16_UINT,
            F::R16G16B16A16_SINT,
            F::R32_UINT,
            F::R32_SINT,
            F::R32_SFLOAT,
            F::R32G32_UINT,
            F::R32G32_SINT,
            F::R32G32_SFLOAT,
            F::R32G32B32A32_UINT,
            F::R32G32B32A32_SINT,
            F::R32G32B32A32_SFLOAT,
        ];
        for (i, format) in blended.into_iter().chain(others).enumerate() {
            let features = formats_vk(format, ImageCaps::default()).optimal_tiling_features;
            let name = format.as_raw();
            assert!(features.contains(target), "{name}");
            let blends = features.contains(Feature::COLOR_ATTACHMENT_BLEND);
            assert!(blends || i >= blended.len(), "{name}");
        }
    }

    #[test]
    fn depth_sampling_requires_capability_and_preserves_native_element_sizes() {
        let usage = Usage::SAMPLED | Usage::DEPTH_STENCIL_ATTACHMENT;
        for (fmt, bytes) in [(F::D16_UNORM, 2), (F::D24_UNORM_S8_UINT, 4)] {
            let query = |usage, volume| {
                properties_vk(
                    fmt,
                    Ty::TYPE_2D,
                    Tiling::OPTIMAL,
                    usage,
                    Flags::empty(),
                    1 << 24,
                    ImageCaps {
                        volume,
                        ..Default::default()
                    },
                )
            };
            assert!(query(Usage::SAMPLED, false).is_err());
            assert!(query(Usage::SAMPLED, true).is_ok());
            assert_eq!(query(usage, true).is_ok(), fmt == F::D24_UNORM_S8_UINT);
            assert!(
                formats_vk(
                    fmt,
                    ImageCaps {
                        volume: true,
                        ..Default::default()
                    },
                )
                .optimal_tiling_features
                .contains(Feature::SAMPLED_IMAGE_FILTER_LINEAR)
            );
            let block = Block::of_vk(fmt).unwrap();
            assert_eq!(block.bytes, bytes);
            let one = vk::SampleCountFlags::TYPE_1;
            let surface = Level::new([128, 128], 1, 0, block, one);
            assert_eq!(surface.bytes, 128 * 128 * bytes);
        }
    }
}
