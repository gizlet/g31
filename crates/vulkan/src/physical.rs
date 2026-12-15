//! Mandatory physical-device dispatch slots in the loader's ICD table.
//! With no published physical devices these paths expose no capabilities.

use super::{entry, enumerate_extensions};
use ash::vk;
use std::{ffi::c_char, ptr};

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkGetPhysicalDeviceFeatures" => entry!(features, vk::PFN_vkGetPhysicalDeviceFeatures),
        b"vkGetPhysicalDeviceProperties" => {
            entry!(properties, vk::PFN_vkGetPhysicalDeviceProperties)
        }
        b"vkGetPhysicalDeviceFormatProperties" => entry!(
            format_properties,
            vk::PFN_vkGetPhysicalDeviceFormatProperties
        ),
        b"vkGetPhysicalDeviceImageFormatProperties" => entry!(
            image_properties,
            vk::PFN_vkGetPhysicalDeviceImageFormatProperties
        ),
        b"vkGetPhysicalDeviceQueueFamilyProperties" => entry!(
            queue_properties,
            vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties
        ),
        b"vkGetPhysicalDeviceMemoryProperties" => entry!(
            memory_properties,
            vk::PFN_vkGetPhysicalDeviceMemoryProperties
        ),
        b"vkGetPhysicalDeviceSparseImageFormatProperties" => entry!(
            sparse_properties,
            vk::PFN_vkGetPhysicalDeviceSparseImageFormatProperties
        ),
        b"vkCreateDevice" => entry!(create_device, vk::PFN_vkCreateDevice),
        b"vkEnumerateDeviceExtensionProperties" => {
            entry!(extensions, vk::PFN_vkEnumerateDeviceExtensionProperties)
        }
        _ => None,
    }
}

unsafe fn clear<T: Default>(out: *mut T) {
    if !out.is_null() {
        // SAFETY: each caller forwards one writable Vulkan output parameter.
        unsafe { out.write(T::default()) }
    }
}

unsafe extern "system" fn features(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
    unsafe { clear(out) }
}

unsafe extern "system" fn properties(
    _: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceProperties,
) {
    unsafe { clear(out) }
}

unsafe extern "system" fn format_properties(
    _: vk::PhysicalDevice,
    _: vk::Format,
    out: *mut vk::FormatProperties,
) {
    unsafe { clear(out) }
}

unsafe extern "system" fn memory_properties(
    _: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties,
) {
    unsafe { clear(out) }
}

unsafe extern "system" fn image_properties(
    _: vk::PhysicalDevice,
    _: vk::Format,
    _: vk::ImageType,
    _: vk::ImageTiling,
    _: vk::ImageUsageFlags,
    _: vk::ImageCreateFlags,
    _: *mut vk::ImageFormatProperties,
) -> vk::Result {
    vk::Result::ERROR_FORMAT_NOT_SUPPORTED
}

unsafe extern "system" fn queue_properties(
    _: vk::PhysicalDevice,
    count: *mut u32,
    _: *mut vk::QueueFamilyProperties,
) {
    unsafe { clear(count) }
}

unsafe extern "system" fn sparse_properties(
    _: vk::PhysicalDevice,
    _: vk::Format,
    _: vk::ImageType,
    _: vk::SampleCountFlags,
    _: vk::ImageUsageFlags,
    _: vk::ImageTiling,
    count: *mut u32,
    _: *mut vk::SparseImageFormatProperties,
) {
    unsafe { clear(count) }
}

unsafe extern "system" fn extensions(
    _: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    unsafe { enumerate_extensions(layer, count, out) }
}

unsafe extern "system" fn create_device(
    _: vk::PhysicalDevice,
    _: *const vk::DeviceCreateInfo<'_>,
    _: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    if !out.is_null() {
        // SAFETY: Vulkan requires an exclusive output pointer.
        unsafe { ptr::write(out, vk::Device::null()) };
    }
    vk::Result::ERROR_INITIALIZATION_FAILED
}
