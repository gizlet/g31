//! Core query forms and their promoted property blocks. The same heap and
//! single hardware queue back both legacy and structured entry points.
use super::*;
use crate::device::subgroup::{MAX_GROUPS, SIZE};
use std::ffi::c_void;

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkGetPhysicalDeviceProperties2" => {
            entry!(properties2, vk::PFN_vkGetPhysicalDeviceProperties2)
        }
        b"vkGetPhysicalDeviceFormatProperties2" => {
            entry!(format2, vk::PFN_vkGetPhysicalDeviceFormatProperties2)
        }
        b"vkGetPhysicalDeviceImageFormatProperties2" => {
            entry!(image2, vk::PFN_vkGetPhysicalDeviceImageFormatProperties2)
        }
        b"vkGetPhysicalDeviceMemoryProperties2" => {
            entry!(memory2, vk::PFN_vkGetPhysicalDeviceMemoryProperties2)
        }
        b"vkGetPhysicalDeviceQueueFamilyProperties2" => {
            entry!(queues2, vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties2)
        }
        b"vkGetPhysicalDeviceSparseImageFormatProperties2" => entry!(
            sparse2,
            vk::PFN_vkGetPhysicalDeviceSparseImageFormatProperties2
        ),
        _ => None,
    }
}

/// The caller initializes only sType and pNext. Leave unknown output
/// records unchanged and never walk through a rewritten structure.
unsafe fn visit(
    mut p: *mut c_void,
    mut write: impl FnMut(vk::StructureType, *mut c_void, *mut c_void),
) {
    for _ in 0..256 {
        let header = p.cast::<vk::BaseOutStructure>();
        if p.is_null() || !header.is_aligned() {
            break;
        }
        let (tag, next) = unsafe { ((*header).s_type, (*header).p_next.cast()) };
        write(tag, p, next);
        p = next;
    }
}

unsafe extern "system" fn properties2(
    device: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    let Some(dev) = (unsafe { get(device) }) else {
        return;
    };
    if out.is_null() {
        return;
    }
    let limit = dev.buffer_limit();
    // SAFETY: every recognized output is declared by its own tag.
    unsafe {
        properties(device, ptr::addr_of_mut!((*out).properties));
        visit((*out).p_next, |tag, p, next| {
            macro_rules! set {
                ($ty:ident $(,$field:ident=$v:expr)* $(,)?) => {
                    p.cast::<vk::$ty>().write(vk::$ty{p_next:next,$($field:$v,)*..Default::default()})
                }
            }
            match tag {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => set!(
                    PhysicalDeviceVulkan11Properties,
                    subgroup_size = SIZE,
                    subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE,
                    subgroup_supported_operations =
                        vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT,
                    max_per_set_descriptors = 25,
                    max_memory_allocation_size = limit
                ),
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => set!(
                    PhysicalDeviceMaintenance3Properties,
                    max_per_set_descriptors = 25,
                    max_memory_allocation_size = limit
                ),
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => set!(
                    PhysicalDeviceVulkan12Properties,
                    max_timeline_semaphore_value_difference = u64::MAX,
                    robust_buffer_access_update_after_bind = vk::TRUE,
                    max_update_after_bind_descriptors_in_all_pools = 500000,
                    max_per_stage_descriptor_update_after_bind_uniform_buffers = 12,
                    max_descriptor_set_update_after_bind_uniform_buffers = 12,
                    max_descriptor_set_update_after_bind_uniform_buffers_dynamic = 8,
                    max_per_stage_descriptor_update_after_bind_storage_buffers = 1,
                    max_per_stage_descriptor_update_after_bind_sampled_images =
                        u32::from(dev.graphics()),
                    max_per_stage_descriptor_update_after_bind_samplers = u32::from(dev.graphics()),
                    max_descriptor_set_update_after_bind_samplers = u32::from(dev.graphics()),
                    max_descriptor_set_update_after_bind_sampled_images = u32::from(dev.graphics()),
                    max_per_stage_update_after_bind_resources = 17,
                    max_descriptor_set_update_after_bind_storage_buffers = 1
                ),
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => set!(
                    PhysicalDeviceDescriptorIndexingProperties,
                    robust_buffer_access_update_after_bind = vk::TRUE,
                    max_update_after_bind_descriptors_in_all_pools = 500000,
                    max_per_stage_descriptor_update_after_bind_uniform_buffers = 12,
                    max_descriptor_set_update_after_bind_uniform_buffers = 12,
                    max_descriptor_set_update_after_bind_uniform_buffers_dynamic = 8,
                    max_per_stage_descriptor_update_after_bind_storage_buffers = 1,
                    max_per_stage_descriptor_update_after_bind_sampled_images =
                        u32::from(dev.graphics()),
                    max_per_stage_descriptor_update_after_bind_samplers = u32::from(dev.graphics()),
                    max_descriptor_set_update_after_bind_samplers = u32::from(dev.graphics()),
                    max_descriptor_set_update_after_bind_sampled_images = u32::from(dev.graphics()),
                    max_per_stage_update_after_bind_resources = 17,
                    max_descriptor_set_update_after_bind_storage_buffers = 1
                ),
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => set!(
                    PhysicalDeviceTimelineSemaphoreProperties,
                    max_timeline_semaphore_value_difference = u64::MAX
                ),
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                    set!(
                        PhysicalDeviceVulkan13Properties,
                        min_subgroup_size = SIZE,
                        max_subgroup_size = SIZE,
                        max_compute_workgroup_subgroups = MAX_GROUPS,
                        required_subgroup_size_stages = vk::ShaderStageFlags::COMPUTE,
                        max_buffer_size = limit,
                        max_inline_uniform_total_size = 1024,
                        max_inline_uniform_block_size = 256,
                        max_per_stage_descriptor_inline_uniform_blocks = 4,
                        max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 4,
                        max_descriptor_set_inline_uniform_blocks = 4,
                        max_descriptor_set_update_after_bind_inline_uniform_blocks = 4
                    )
                }
                // v7 uses scalar expansion. Clear all acceleration flags,
                // even if the caller left nonzero values in the structure.
                vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES => {
                    set!(PhysicalDeviceShaderIntegerDotProductProperties)
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => set!(
                    PhysicalDeviceMaintenance4Properties,
                    max_buffer_size = limit
                ),
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                    set!(
                        PhysicalDeviceSubgroupProperties,
                        subgroup_size = SIZE,
                        supported_stages = vk::ShaderStageFlags::COMPUTE,
                        supported_operations =
                            vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT
                    )
                }
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                    set!(
                        PhysicalDeviceSubgroupSizeControlProperties,
                        min_subgroup_size = SIZE,
                        max_subgroup_size = SIZE,
                        max_compute_workgroup_subgroups = MAX_GROUPS,
                        required_subgroup_size_stages = vk::ShaderStageFlags::COMPUTE
                    )
                }
                vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES => {
                    set!(
                        PhysicalDeviceInlineUniformBlockProperties,
                        max_inline_uniform_block_size = 256,
                        max_per_stage_descriptor_inline_uniform_blocks = 4,
                        max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 4,
                        max_descriptor_set_inline_uniform_blocks = 4,
                        max_descriptor_set_update_after_bind_inline_uniform_blocks = 4
                    )
                }
                _ => (),
            }
        });
    }
}

unsafe extern "system" fn format2(
    d: vk::PhysicalDevice,
    fmt: vk::Format,
    out: *mut vk::FormatProperties2<'_>,
) {
    if out.is_null() {
        return;
    }
    unsafe {
        format_properties(d, fmt, ptr::addr_of_mut!((*out).format_properties));
        visit((*out).p_next, |tag, p, next| {
            if tag == vk::StructureType::FORMAT_PROPERTIES_3 {
                let v = (*out).format_properties;
                let flags = |f: vk::FormatFeatureFlags| {
                    let mut bits = vk::FormatFeatureFlags2::from_raw(u64::from(f.as_raw()));
                    if matches!(fmt, vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT)
                        && f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    {
                        bits |= vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON;
                    }
                    bits
                };
                p.cast::<vk::FormatProperties3>()
                    .write(vk::FormatProperties3 {
                        p_next: next,
                        linear_tiling_features: flags(v.linear_tiling_features),
                        optimal_tiling_features: flags(v.optimal_tiling_features),
                        buffer_features: flags(v.buffer_features),
                        ..Default::default()
                    });
            }
        });
    }
}
unsafe extern "system" fn memory2(
    d: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    if !out.is_null() {
        unsafe { memory_properties(d, ptr::addr_of_mut!((*out).memory_properties)) }
    }
}
unsafe extern "system" fn image2(
    d: vk::PhysicalDevice,
    info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    out: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    if out.is_null() || info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe {
        let i = &*info;
        let value = ptr::addr_of_mut!((*out).image_format_properties);
        value.write(vk::ImageFormatProperties::default());
        if crate::device::image::view_format(i.format, i.p_next).is_err() {
            return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
        }
        image_properties(d, i.format, i.ty, i.tiling, i.usage, i.flags, value)
    }
}
unsafe extern "system" fn queues2(
    d: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties2<'_>,
) {
    let props = if out.is_null() {
        ptr::null_mut()
    } else {
        unsafe { ptr::addr_of_mut!((*out).queue_family_properties) }
    };
    unsafe { queue_properties(d, count, props) }
}
unsafe extern "system" fn sparse2(
    _: vk::PhysicalDevice,
    _: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    count: *mut u32,
    _: *mut vk::SparseImageFormatProperties2<'_>,
) {
    unsafe { clear(count) }
}
