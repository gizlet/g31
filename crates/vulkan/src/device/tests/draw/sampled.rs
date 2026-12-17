//! One sampled-image command stream for the Vulkan loader recorder,
//! the CPU reference and an explicitly selected G31 diagnostic device.
#![cfg(target_os = "linux")]
use super::*;
use vk::{Format as F, ImageUsageFlags as Usage};
mod pattern;
mod pipeline;
mod workload;

#[derive(PartialEq, Eq)]
enum Operation {
    Draw,
    Blit,
    UpdateAfterBind,
    Partial,
}

pub(in crate::device::tests) fn formats() -> Vec<F> {
    pattern::formats()
}

fn layer(level: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(level)
        .layer_count(1)
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    dynamic: bool,
    format: F,
    readback: bool,
    coherent: u32,
) {
    workload::submit(
        d,
        dynamic,
        &pattern::Source::direct(format),
        Operation::Draw,
        readback,
        coherent,
    )
}
/// Replay a scissored indexed draw after changing only the host index data.
pub(in crate::device::tests) fn partial(
    d: &ash::Device,
    dynamic: bool,
    format: F,
    readback: bool,
    coherent: u32,
) {
    workload::submit(
        d,
        dynamic,
        &pattern::Source::direct(format),
        Operation::Partial,
        readback,
        coherent,
    )
}
pub(in crate::device::tests) fn blit(
    d: &ash::Device,
    dynamic: bool,
    format: F,
    readback: bool,
    coherent: u32,
) {
    workload::submit(
        d,
        dynamic,
        &pattern::Source::direct(format),
        Operation::Blit,
        readback,
        coherent,
    )
}

/// Record with swapped views and samplers, then restore the desired pair
/// after recording. The recorder checks what reached the core on submit.
///
/// # Safety
/// The device must have sampled-image update-after-bind enabled and the
/// coherent memory type mask must come from the same physical device.
pub(crate) unsafe fn late(d: &ash::Device, dynamic: bool, coherent: u32) {
    workload::submit(
        d,
        dynamic,
        &pattern::Source::direct(F::R8G8B8A8_UNORM),
        Operation::UpdateAfterBind,
        false,
        coherent,
    );
}

const TEST: &str = "device::tests::draw::sampled::software_sampled_reference";

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer. No board access"]
fn software_sampled_reference() {
    use vk::FormatFeatureFlags as Caps;
    reference::reference(TEST, &[], |_, instance, p, name| {
        // SAFETY: The helper owns the CPU loader and validated instance
        // for the duration of this closure. Finish each queue before teardown.
        unsafe {
            let heaps = instance.get_physical_device_memory_properties(p);
            let flags =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let coherent = heaps.memory_types[..heaps.memory_type_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, ty)| ty.property_flags.contains(flags))
                .fold(0u32, |mask, (i, _)| mask | 1 << i);
            assert_ne!(coherent, 0);
            let supported = instance.get_physical_device_features(p);
            let features = vk::PhysicalDeviceFeatures::default()
                .texture_compression_bc(supported.texture_compression_bc != 0)
                .texture_compression_etc2(supported.texture_compression_etc2 != 0)
                .texture_compression_astc_ldr(supported.texture_compression_astc_ldr != 0);
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            let need = Caps::TRANSFER_SRC
                | Caps::TRANSFER_DST
                | Caps::SAMPLED_IMAGE
                | Caps::SAMPLED_IMAGE_FILTER_LINEAR;
            let output = instance
                .get_physical_device_format_properties(p, F::R8G8B8A8_UNORM)
                .optimal_tiling_features;
            assert!(output.contains(
                Caps::COLOR_ATTACHMENT | Caps::BLIT_DST | Caps::TRANSFER_DST | Caps::TRANSFER_SRC
            ));
            let capabilities = |format| {
                let caps = instance
                    .get_physical_device_format_properties(p, format)
                    .optimal_tiling_features;
                let props = instance.get_physical_device_image_format_properties(
                    p,
                    format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    Usage::SAMPLED | Usage::TRANSFER_SRC | Usage::TRANSFER_DST,
                    vk::ImageCreateFlags::empty(),
                );
                if props.is_ok_and(|v| {
                    v.max_mip_levels >= 2 && v.max_extent.width >= 9 && v.max_extent.height >= 5
                }) {
                    caps
                } else {
                    Caps::empty()
                }
            };
            for dynamic in [false, true] {
                let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                    .dynamic_rendering(dynamic)
                    .synchronization2(true);
                let mut parameters = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
                    .shader_draw_parameters(true);
                let info = vk::DeviceCreateInfo::default()
                    .push_next(&mut parameters)
                    .queue_create_infos(&queues)
                    .enabled_features(&features)
                    .push_next(&mut flags);
                let d = instance.create_device(p, &info, None).unwrap();
                let mut draws = 0;
                let mut blits = 0;
                let mut unsupported = [0; 3];
                for format in formats() {
                    let label = pattern::label(format);
                    let caps = capabilities(format);
                    if !caps.contains(need) {
                        match format.as_raw() {
                            147..=152 => unsupported[0] += 1,
                            153..=156 => unsupported[1] += 1,
                            157..=184 => unsupported[2] += 1,
                            _ => (),
                        }
                        eprintln!(
                            "software reference {name}, dynamic={dynamic}, format={label}, skipped unsupported image"
                        );
                        continue;
                    }
                    exercise(&d, dynamic, format, true, coherent);
                    draws += 1;
                    eprintln!(
                        "software reference {name}, dynamic={dynamic}, format={label}, sampler and raw block checks passed"
                    );
                    if caps.contains(Caps::BLIT_SRC) {
                        blit(&d, dynamic, format, true, coherent);
                        blits += 1;
                        eprintln!(
                            "software reference {name}, dynamic={dynamic}, format={label}, flipped scaled blit and guards verified"
                        );
                    } else {
                        eprintln!(
                            "software reference {name}, dynamic={dynamic}, format={label}, skipped unsupported BLIT_SRC"
                        );
                    }
                }
                assert!(draws >= 2 && blits > 0);
                let [etc, eac, astc] = unsupported;
                eprintln!(
                    "software reference {name}, dynamic={dynamic}, unsupported sampled formats skipped ETC2={etc}/6 EAC={eac}/4 ASTC={astc}/28"
                );
                eprintln!(
                    "software reference {name}, dynamic={dynamic}, sampled_formats={draws}, blit_formats={blits}"
                );
                // Keep this separate from the direct checks above. Every
                // compressed input is materialized in its fallback precision,
                // including formats the software ICD can also sample directly.
                let mut decoded = 0;
                let mut decoded_blits = 0;
                for original in formats()
                    .into_iter()
                    .filter(|f| f.as_raw() >= F::BC1_RGB_UNORM_BLOCK.as_raw())
                {
                    let source = pattern::Source::decoded(original);
                    assert!(
                        capabilities(source.format).contains(need | Caps::BLIT_SRC),
                        "missing decoded texture capabilities for VkFormat({})",
                        source.format.as_raw()
                    );
                    workload::submit(&d, dynamic, &source, Operation::Draw, true, coherent);
                    decoded += 1;
                    workload::submit(&d, dynamic, &source, Operation::Blit, true, coherent);
                    decoded_blits += 1;
                }
                for format in [F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM] {
                    partial(&d, dynamic, format, true, coherent);
                    eprintln!(
                        "software reference {name}, partial indexed sampler dynamic={dynamic}, format={}, A/B/A pixels and guards verified",
                        pattern::label(format)
                    );
                }
                d.destroy_device(None);
                assert_eq!((decoded, decoded_blits), (50, 50));
                eprintln!(
                    "software reference {name}, dynamic={dynamic}, decoded_formats={decoded}, decoded_blits={decoded_blits}"
                );
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires G31_DIAGNOSTIC=1 and G31_RENDER_NODE, submits real sampling work"]
fn hardware_sampled_readback() {
    hardware_with_sampling(true, |d, dynamic| {
        for format in formats() {
            exercise(d, dynamic, format, true, 1);
            blit(d, dynamic, format, true, 1);
        }
    });
}
