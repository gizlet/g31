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
        let (width, height, bytes) = match format {
            F::R8_UNORM => (1, 1, 1),
            F::R8G8_UNORM | F::R5G6B5_UNORM_PACK16 | F::R4G4B4A4_UNORM_PACK16 | F::D16_UNORM => {
                (1, 1, 2)
            }
            F::A8B8G8R8_UNORM_PACK32 | F::R16G16_SFLOAT | F::D24_UNORM_S8_UINT => (1, 1, 4),
            F::R16G16B16A16_SFLOAT => (1, 1, 8),
            _ => return Self::of(format),
        };
        Ok(Self {
            width,
            height,
            bytes,
        })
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
}

pub(crate) fn sampled(format: F) -> bool {
    !matches!(format, F::R8G8B8A8_UINT | F::R8G8B8A8_SINT) && Block::of(format).is_ok()
}

pub(crate) fn sampled_vk(format: F) -> bool {
    sampled(format)
        || matches!(
            format,
            F::R8_UNORM
                | F::R8G8_UNORM
                | F::R5G6B5_UNORM_PACK16
                | F::R4G4B4A4_UNORM_PACK16
                | F::A8B8G8R8_UNORM_PACK32
                | F::R16G16_SFLOAT
                | F::R16G16B16A16_SFLOAT
                | F::D16_UNORM
                | F::D24_UNORM_S8_UINT
        )
}

pub(crate) fn formats_vk(format: F, volume: bool, d16: bool) -> vk::FormatProperties {
    let mut result = formats(format);
    let transfer = Feature::TRANSFER_SRC | Feature::TRANSFER_DST;
    let sample = transfer
        | Feature::SAMPLED_IMAGE
        | Feature::SAMPLED_IMAGE_FILTER_LINEAR
        | Feature::BLIT_SRC;
    match format {
        F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM => {
            result.optimal_tiling_features |= Feature::COLOR_ATTACHMENT_BLEND;
        }
        F::R8G8B8A8_SRGB => {
            result.optimal_tiling_features |=
                Feature::COLOR_ATTACHMENT | Feature::COLOR_ATTACHMENT_BLEND | Feature::BLIT_DST;
        }
        F::A8B8G8R8_UNORM_PACK32 => {
            result.linear_tiling_features |= sample | Feature::COLOR_ATTACHMENT | Feature::BLIT_DST;
            result.optimal_tiling_features |= sample
                | Feature::COLOR_ATTACHMENT
                | Feature::COLOR_ATTACHMENT_BLEND
                | Feature::BLIT_DST;
        }
        F::R8_UNORM | F::R8G8_UNORM | F::R5G6B5_UNORM_PACK16 => {
            result.optimal_tiling_features |= sample
                | Feature::COLOR_ATTACHMENT
                | Feature::COLOR_ATTACHMENT_BLEND
                | Feature::BLIT_DST;
        }
        F::R4G4B4A4_UNORM_PACK16 => {
            result.optimal_tiling_features |= sample;
        }
        F::R16G16B16A16_SFLOAT => {
            result.optimal_tiling_features |= sample;
        }
        F::R16G16_SFLOAT => {
            result.optimal_tiling_features |=
                sample | Feature::COLOR_ATTACHMENT | Feature::BLIT_DST;
        }
        F::D16_UNORM if volume => {
            result.optimal_tiling_features |=
                transfer | Feature::SAMPLED_IMAGE | Feature::SAMPLED_IMAGE_FILTER_LINEAR;
            if d16 {
                result.optimal_tiling_features |= Feature::DEPTH_STENCIL_ATTACHMENT;
            }
        }
        F::D24_UNORM_S8_UINT => {
            result.optimal_tiling_features |= transfer | Feature::DEPTH_STENCIL_ATTACHMENT;
            if volume {
                result.optimal_tiling_features |=
                    Feature::SAMPLED_IMAGE | Feature::SAMPLED_IMAGE_FILTER_LINEAR;
            }
        }
        _ => {}
    }
    if matches!(
        format,
        F::R8_UNORM
            | F::R8_SNORM
            | F::R8G8_UNORM
            | F::R8G8_SNORM
            | F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R16_UNORM
            | F::R16_SNORM
            | F::R16_SFLOAT
            | F::R16G16_UNORM
            | F::R16G16_SNORM
            | F::R16G16_SFLOAT
            | F::R16G16B16A16_UNORM
            | F::R16G16B16A16_SNORM
            | F::R16G16B16A16_SFLOAT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32_SFLOAT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32_SFLOAT
            | F::R32G32B32_SFLOAT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32A32_SFLOAT
    ) {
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
}

pub(crate) fn properties_vk(
    format: F,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: Usage,
    flags: vk::ImageCreateFlags,
    max_bytes: u64,
    ImageCaps {
        volume,
        d16,
        vector,
        msaa,
    }: ImageCaps,
) -> Result<vk::ImageFormatProperties> {
    let block = Block::of_vk(format)?;
    if usage.contains(Usage::STORAGE) {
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
        vk::ImageTiling::OPTIMAL => formats_vk(format, volume, d16).optimal_tiling_features,
        vk::ImageTiling::LINEAR => formats_vk(format, volume, d16).linear_tiling_features,
        _ => return Err(BAD_FORMAT),
    };
    if ty == vk::ImageType::TYPE_3D {
        // A single linear volume, repacked into private padded storage on
        // first use. The public image still uses OPTIMAL tiling.
        if !volume
            || !optimal
            || !flags.is_empty()
            || usage.is_empty()
            || !(Usage::TRANSFER_SRC | Usage::TRANSFER_DST | Usage::SAMPLED).contains(usage)
            || !matches!(
                format,
                F::R8G8B8A8_UNORM
                    | F::R8G8B8A8_SRGB
                    | F::B8G8R8A8_UNORM
                    | F::A8B8G8R8_UNORM_PACK32
                    | F::R8_UNORM
                    | F::R8G8_UNORM
                    | F::R16G16_SFLOAT
                    | F::R16G16B16A16_SFLOAT
            )
            || max_bytes < ALIGNMENT
        {
            return Err(BAD_FORMAT);
        }
        let max_resource_size = max_bytes.min(u32::MAX as u64) & !(ALIGNMENT - 1);
        let rows = (max_resource_size / ALIGNMENT).min(2048) as u32;
        return Ok(vk::ImageFormatProperties {
            max_extent: vk::Extent3D {
                width: (max_resource_size / block.bytes).min(2048) as u32,
                height: rows,
                depth: rows,
            },
            max_mip_levels: 1,
            max_array_layers: 1,
            sample_counts: vk::SampleCountFlags::TYPE_1,
            max_resource_size,
        });
    }
    let color = features.contains(Feature::COLOR_ATTACHMENT);
    let depth = matches!(format, F::D16_UNORM | F::D24_UNORM_S8_UINT);
    let mut supported = Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
    if features.contains(Feature::SAMPLED_IMAGE) {
        supported |= Usage::SAMPLED;
    }
    if color {
        supported |= Usage::COLOR_ATTACHMENT | Usage::INPUT_ATTACHMENT;
        if optimal {
            supported |= Usage::TRANSIENT_ATTACHMENT;
        }
    }
    if features.contains(Feature::DEPTH_STENCIL_ATTACHMENT) {
        supported |= Usage::DEPTH_STENCIL_ATTACHMENT;
        if optimal && msaa && format == F::D24_UNORM_S8_UINT {
            supported |= Usage::TRANSIENT_ATTACHMENT;
        }
    }
    let input = usage.contains(Usage::INPUT_ATTACHMENT);
    let allowed_flags = if optimal && !depth && !input {
        vk::ImageCreateFlags::CUBE_COMPATIBLE
    } else {
        vk::ImageCreateFlags::empty()
    };
    if features.is_empty()
        || ty != vk::ImageType::TYPE_2D
        || usage.contains(Usage::TRANSIENT_ATTACHMENT)
            && usage != (Usage::TRANSIENT_ATTACHMENT | Usage::DEPTH_STENCIL_ATTACHMENT)
            && (!(Usage::TRANSIENT_ATTACHMENT | Usage::COLOR_ATTACHMENT | Usage::INPUT_ATTACHMENT)
                .contains(usage)
                || !usage.intersects(Usage::COLOR_ATTACHMENT | Usage::INPUT_ATTACHMENT))
        || !allowed_flags.contains(flags)
        || usage.is_empty()
        || !supported.contains(usage)
        || max_bytes < ALIGNMENT
    {
        return Err(BAD_FORMAT);
    }
    let max_size = max_bytes.min(u32::MAX as u64) & !(ALIGNMENT - 1);
    let dimension = if block.width > 1 && usage.intersects(Usage::SAMPLED | Usage::TRANSFER_SRC) {
        2048
    } else {
        MAX_DIMENSION
    };
    let width = (max_size / block.bytes * u64::from(block.width)).min(dimension.into()) as u32;
    let height = (max_size / ALIGNMENT * u64::from(block.height)).min(dimension.into()) as u32;
    let mut samples = vk::SampleCountFlags::TYPE_1;
    let layered_color = color && matches!(format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM);
    // D24S8 multisampling is attachment-only. No depth resolve, sampled
    // multisample or multisample depth transfers are exposed.
    let layered_depth = msaa
        && format == F::D24_UNORM_S8_UINT
        && usage.contains(Usage::DEPTH_STENCIL_ATTACHMENT)
        && (Usage::DEPTH_STENCIL_ATTACHMENT | Usage::TRANSIENT_ATTACHMENT).contains(usage);
    if optimal
        && (layered_color || layered_depth)
        && !input
        && !usage.contains(Usage::SAMPLED)
        && flags.is_empty()
        && max_size >= 4 * ALIGNMENT
    {
        samples |= vk::SampleCountFlags::TYPE_4;
    }
    Ok(vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        max_mip_levels: if optimal && !depth && !input {
            width.max(height).ilog2() + 1
        } else {
            1
        },
        max_array_layers: if optimal && !depth && !input { 15 } else { 1 },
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
        assert!(!query(z, usage, false).unwrap().sample_counts.contains(four));
        assert!(query(z, transient, false).is_err());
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
        let p = Level::new([17, 3], 0, Block::of_vk(z).unwrap(), four);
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
                formats_vk(fmt, false, false)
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
    fn volume_queries_require_negotiated_single_level_linear_storage() {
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
            (2048, 1, 1)
        );
        assert!(v.sample_counts == vk::SampleCountFlags::TYPE_1);
        let a = query(Ty::TYPE_2D, usage, flags, true).unwrap();
        assert_eq!((a.max_extent.depth, a.max_array_layers), (1, 15));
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
            let f = formats_vk(fmt, volume, d16);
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
                        (1, 1, 1)
                    );
                }
            }
        }
        for extra in [
            Usage::TRANSIENT_ATTACHMENT,
            Usage::COLOR_ATTACHMENT,
            Usage::STORAGE,
            Usage::INPUT_ATTACHMENT,
        ] {
            assert!(query(depth | extra, ty, optimal, flags, true, true).is_err());
        }
        assert!(query(depth, Ty::TYPE_3D, optimal, flags, true, true).is_err());
        assert!(query(depth, ty, Tiling::LINEAR, flags, true, true).is_err());
        assert!(query(depth, ty, optimal, Flags::CUBE_COMPATIBLE, true, true).is_err());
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
                formats_vk(fmt, true, false)
                    .optimal_tiling_features
                    .contains(Feature::SAMPLED_IMAGE_FILTER_LINEAR)
            );
            let block = Block::of_vk(fmt).unwrap();
            assert_eq!(block.bytes, bytes);
            let surface = Level::new([128, 128], 0, block, vk::SampleCountFlags::TYPE_1);
            assert_eq!(surface.bytes, 128 * 128 * bytes);
        }
    }
}
