//! Vulkan 1.3 pre-creation memory queries. Use the same resource description
//! as actual creation without allocating a handle or binding storage. These
//! commands have no VkResult. For an unsupported creation description return
//! zero requirements, never a plausible allocation for a different resource.
use super::*;

unsafe extern "system" fn buffer(
    device: vk::Device,
    info: *const vk::DeviceBufferMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    // SAFETY: the application holds the device and create structures for
    // the call. Only the common output writer touches the caller's chain.
    unsafe {
        if !info.is_aligned()
            || info.is_null()
            || (*info).s_type != vk::StructureType::DEVICE_BUFFER_MEMORY_REQUIREMENTS
            || !(*info).p_next.is_null()
        {
            return;
        }
        let requirements = items((*info).p_create_info, 1)
            .and_then(|desc| memory::Buffer::describe(device, &desc[0]))
            .map(|buffer| buffer.requirements())
            .unwrap_or_default();
        memory::write_requirements(out, requirements);
    }
}

unsafe extern "system" fn image(
    device: vk::Device,
    info: *const vk::DeviceImageMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    // SAFETY: only the sType, pNext and create pointer are read here.
    // planeAspect is ignored for the supported non-disjoint single plane.
    unsafe {
        if !info.is_aligned()
            || info.is_null()
            || (*info).s_type != vk::StructureType::DEVICE_IMAGE_MEMORY_REQUIREMENTS
            || !(*info).p_next.is_null()
        {
            return;
        }
        let (requirements, dedicated) = items((*info).p_create_info, 1)
            .and_then(|desc| image::Image::describe(device, &desc[0]))
            .map(|image| (image.requirements(), image.prefers_dedicated()))
            .unwrap_or_default();
        memory::write_requirements_dedicated(out, requirements, dedicated);
    }
}

// There are no sparse-capable images. Even a non-null output array receives
// zero entries. With a null array the count is output-only.
unsafe fn none(count: *mut u32) {
    if !count.is_null() && count.is_aligned() {
        // SAFETY: the application provides one writable count.
        unsafe { count.write(0) };
    }
}

unsafe extern "system" fn sparse(
    _: vk::Device,
    _: *const vk::DeviceImageMemoryRequirements<'_>,
    count: *mut u32,
    _: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    unsafe { none(count) }
}

unsafe extern "system" fn sparse_image(
    _: vk::Device,
    _: vk::Image,
    count: *mut u32,
    _: *mut vk::SparseImageMemoryRequirements,
) {
    unsafe { none(count) }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkGetDeviceBufferMemoryRequirements" => {
            entry!(buffer, vk::PFN_vkGetDeviceBufferMemoryRequirements)
        }
        b"vkGetDeviceImageMemoryRequirements" => {
            entry!(image, vk::PFN_vkGetDeviceImageMemoryRequirements)
        }
        b"vkGetDeviceImageSparseMemoryRequirements" => {
            entry!(sparse, vk::PFN_vkGetDeviceImageSparseMemoryRequirements)
        }
        b"vkGetImageSparseMemoryRequirements" => {
            entry!(sparse_image, vk::PFN_vkGetImageSparseMemoryRequirements)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
