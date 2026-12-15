use super::*;
use vk::FormatFeatureFlags as Feature;

fn sampled_info(format: F) -> vk::ImageCreateInfo<'static> {
    info()
        .tiling(vk::ImageTiling::OPTIMAL)
        .format(format)
        .extent(vk::Extent3D {
            width: 47,
            height: 19,
            depth: 1,
        })
        .usage(Usage::SAMPLED | Usage::TRANSFER_SRC | Usage::TRANSFER_DST)
        .mip_levels(6)
}

#[test]
fn format_features_and_memory_requirements_cover_every_declared_block_shape() {
    let api = device(65536);
    let astc = [
        [4, 4],
        [5, 4],
        [5, 5],
        [6, 5],
        [6, 6],
        [8, 5],
        [8, 6],
        [8, 8],
        [10, 5],
        [10, 6],
        [10, 8],
        [10, 10],
        [12, 10],
        [12, 12],
    ];
    let mut count = 0;
    // SAFETY: the test device uses ordinary image allocation metadata only.
    unsafe {
        for raw in 0..=185 {
            let format = F::from_raw(raw);
            let ([bw, bh], bytes) = match raw {
                37 | 43 | 44 | 50 => ([1, 1], 4u64),
                131..=134 | 139 | 140 | 147..=150 | 153 | 154 => ([4, 4], 8),
                135..=138 | 141 | 142 | 151 | 152 | 155 | 156 => ([4, 4], 16),
                157..=184 => (astc[(raw as usize - 157) / 2], 16),
                _ => {
                    assert!(!sampled(format));
                    assert!(formats(format).optimal_tiling_features.is_empty());
                    continue;
                }
            };
            count += 1;
            assert!(sampled(format));
            let mut expected = Feature::TRANSFER_SRC
                | Feature::TRANSFER_DST
                | Feature::SAMPLED_IMAGE
                | Feature::SAMPLED_IMAGE_FILTER_LINEAR
                | Feature::BLIT_SRC;
            if matches!(raw, 37 | 44) {
                expected |= Feature::COLOR_ATTACHMENT | Feature::BLIT_DST;
            } else {
                assert!(formats(format).linear_tiling_features.is_empty());
            }
            assert!(
                formats(format).optimal_tiling_features == expected,
                "format {raw}"
            );
            let desc = sampled_info(format);
            let limits = properties(
                format,
                desc.image_type,
                desc.tiling,
                desc.usage,
                desc.flags,
                u32::MAX.into(),
            )
            .unwrap();
            assert_eq!(limits.max_mip_levels, if raw >= 131 { 12 } else { 15 });
            assert!(limits.sample_counts == vk::SampleCountFlags::TYPE_1);
            let image = api.create_image(&desc, None).unwrap();
            let memory = memory::fixture(65536);
            api.bind_image_memory(image, memory, 128).unwrap();
            let binding = image
                .get()
                .unwrap()
                .binding(api.handle(), desc.usage)
                .unwrap();
            assert_eq!(binding.levels(), 6);
            let mut cursor = 0;
            for (index, size) in [[47u32, 19], [23, 9], [11, 4], [5, 2], [2, 1], [1, 1]]
                .into_iter()
                .enumerate()
            {
                let level = binding.level(index as u32).unwrap();
                let pitch = (u64::from(size[0].div_ceil(bw)) * bytes).next_multiple_of(64);
                let length = pitch * u64::from(size[1].div_ceil(bh));
                assert_eq!(
                    level,
                    Level {
                        size,
                        offset: cursor,
                        stride: pitch,
                        bytes: length
                    },
                    "format {raw}"
                );
                assert!(
                    *binding.layout_at(index as u32).unwrap().lock().unwrap() == Layout::UNDEFINED
                );
                cursor += length;
            }
            assert!(binding.level(u32::MAX).is_err());
            assert!(binding.layout_at(6).is_none());
            assert_eq!(binding.range(), 128..128 + cursor);
            assert_eq!(api.get_image_memory_requirements(image).size, cursor);
            api.destroy_image(image, None);
            api.free_memory(memory, None);
        }
        api.destroy_device(None);
    }
    assert_eq!(count, 54);
}

#[test]
fn compressed_formats_are_single_sample_optimal_only_and_honor_enabled_features() {
    let etc = sampled_info(F::ETC2_R8G8B8A1_SRGB_BLOCK);
    let astc = sampled_info(F::ASTC_5X4_UNORM_BLOCK);
    let bc = sampled_info(F::BC4_SNORM_BLOCK);
    let rgb = sampled_info(F::B8G8R8A8_UNORM);
    let transfer = Usage::TRANSFER_DST;
    // SAFETY: successful probe images are immediately destroyed.
    unsafe {
        for (support, etc2, astc_ldr) in [
            (false, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let api = features(65536, support, etc2, astc_ldr);
            for (desc, ok) in [
                (etc, etc2),
                (astc, astc_ldr),
                (bc, support),
                (rgb, support),
                (rgb.usage(transfer), support),
                (rgb.usage(transfer).mip_levels(1), true),
                (
                    rgb.usage(transfer).mip_levels(1).format(F::B8G8R8A8_SRGB),
                    support,
                ),
            ] {
                let image = api.create_image(&desc, None);
                assert_eq!(image.is_ok(), ok, "format {}", desc.format.as_raw());
                if let Ok(image) = image {
                    api.destroy_image(image, None);
                }
            }
            api.destroy_device(None);
        }
        let api = device(1600);
        let image = api.create_image(&astc, None).unwrap();
        assert_eq!(api.get_image_memory_requirements(image).size, 1600);
        let short = memory::fixture(1663);
        assert!(api.bind_image_memory(image, short, 64).is_err());
        api.free_memory(short, None);
        api.destroy_image(image, None);
        for bad in [
            astc.mip_levels(0),
            astc.mip_levels(7),
            astc.mip_levels(u32::MAX),
            astc.mip_levels(1).tiling(vk::ImageTiling::LINEAR),
            astc.mip_levels(1).samples(vk::SampleCountFlags::TYPE_4),
            astc.usage(Usage::COLOR_ATTACHMENT),
            astc.usage(Usage::STORAGE),
            astc.usage(Usage::SAMPLED | Usage::TRANSIENT_ATTACHMENT),
            astc.format(F::BC6H_UFLOAT_BLOCK),
            astc.format(F::BC7_SRGB_BLOCK),
            astc.format(F::ASTC_5X4_SFLOAT_BLOCK),
            astc.format(F::from_raw(-1)),
            rgb.mip_levels(1).samples(vk::SampleCountFlags::TYPE_4),
        ] {
            assert!(api.create_image(&bad, None).is_err());
        }
        api.destroy_device(None);
        let small = device(1599);
        assert!(small.create_image(&astc, None).is_err());
        small.destroy_device(None);
    }
}
