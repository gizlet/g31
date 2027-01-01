//! Mandatory physical-device dispatch slots in the loader's ICD table.
//! The experimental route uses one shared queue and makes no version claim.
mod extended;

use super::entry;
use super::{
    Instance, LOADER_MAGIC,
    device::{image, open as create_device},
    queue::Render,
};
use ash::vk::{self, Handle};
use std::sync::Arc;
use std::{
    ffi::{CStr, c_char},
    ptr,
};

#[repr(C)]
pub(super) struct Physical {
    dispatch: std::cell::UnsafeCell<usize>,
    pub render: Arc<Render>,
    pub(super) gpu_id: u32,
    pub(super) revision: u32,
    pub(super) application: [u8; 32],
    heap_size: u64,
    pub(crate) wsi: bool,
    pub(crate) displays: crate::wsi::display::Displays,
}
impl Physical {
    pub(super) fn clock(&self) -> Option<g31_abi::TimestampInfo> {
        let mut info = g31_abi::TimestampInfo::default();
        // SAFETY: Render pins this device and its full negotiated table.
        let ok = unsafe {
            let ops = self.render.api.compute_timestamp()?;
            (ops.timestamp_info)(self.render.device, &mut info)
        };
        (ok && info.reserved == 0 && info.frequency_hz != 0 && (36..=64).contains(&info.valid_bits))
            .then_some(info)
    }
    pub(super) fn indirect_count(&self) -> bool {
        // SAFETY: the live render object pins the full negotiated table.
        unsafe { self.render.api.graphics_count().is_some() }
    }
    pub(super) fn indirect_draw(&self) -> bool {
        // SAFETY: the live render object pins the negotiated table.
        unsafe { self.render.api.graphics_indirect().is_some() }
    }
    pub(super) fn draw_parameters(&self) -> bool {
        // SAFETY: the render file pins the core's complete negotiated table.
        unsafe { self.render.api.graphics_parameters().is_some() }
    }
    fn vector(&self) -> bool {
        // Require the complete negotiated compute tail, single-sample view
        // support and enough registers for a full 64-lane barrier group.
        self.vk_fast()
            && self.transfers()
            && unsafe {
                self.render
                    .api
                    .compute_vector()
                    .is_some_and(|ops| (ops.vector_limit)(self.render.device) >= 64)
            }
    }
    pub(super) fn workgroup(&self) -> bool {
        // SAFETY: the optional table and open device share the lifetime of Render.
        unsafe {
            self.render.api.compute_workgroup().is_some_and(|ops| {
                (ops.workgroup_limit)(self.render.device) >= crate::device::subgroup::MAX_LOCAL
            })
        }
    }
    fn graphics(&self) -> bool {
        crate::device::graphics::table(&self.render).is_some()
    }
    pub(super) fn vk_fast(&self) -> bool {
        crate::device::graphics::vk_table(&self.render).is_some()
    }
    /// General compute shaders.
    fn kernels(&self) -> bool {
        crate::device::graphics::kernels(&self.render).is_some()
    }
    fn image_caps(&self) -> super::device::image::ImageCaps {
        use crate::device::graphics;
        super::device::image::ImageCaps {
            volume: graphics::volume_support(&self.render),
            d16: graphics::d16_support(&self.render),
            vector: self.vector(),
            msaa: graphics::msaa_support(&self.render),
            kernels: self.kernels(),
        }
    }
    pub(super) fn dual_src_blend(&self) -> bool {
        self.graphics() && self.transfers() && self.vk_fast()
    }
    pub(super) fn counts_samples(&self) -> bool {
        self.vk_fast() && crate::device::graphics::counts_samples(&self.render)
    }
    fn transfers(&self) -> bool {
        self.render.api.header.supports(
            g31_abi::MAJOR,
            g31_abi::MINOR,
            g31_abi::API_BYTES,
            g31_abi::BUFFER_TRANSFER,
        )
    }
    pub(super) fn buffer_limit(&self) -> u64 {
        self.heap_size.min(u64::from(u32::MAX))
    }
}

pub(super) fn valid_node(path: &str) -> bool {
    path.strip_prefix("/dev/dri/renderD")
        .and_then(|n| n.parse::<u16>().ok())
        .is_some_and(|n| (128..=191).contains(&n) && path == format!("/dev/dri/renderD{n}"))
}

pub(super) fn discover() -> Option<Physical> {
    #[cfg(test)]
    if let Some(render) = crate::wsi::fixture::render() {
        return Some(Physical {
            dispatch: std::cell::UnsafeCell::new(LOADER_MAGIC),
            render,
            gpu_id: 0,
            revision: 0,
            application: [0; 32],
            heap_size: 1 << 20,
            wsi: false,
            displays: Default::default(),
        });
    }
    #[cfg(all(test, target_os = "linux"))]
    if let Some(render) = crate::device::fixture() {
        return Some(Physical {
            wsi: false,
            displays: Default::default(),
            dispatch: std::cell::UnsafeCell::new(LOADER_MAGIC),
            render,
            gpu_id: 0,
            revision: 0,
            application: [0; 32],
            // Space for strided vertices spanning multiple JS1 batches.
            heap_size: 1 << 20,
        });
    }
    if cfg!(test) {
        return None;
    }
    diagnostic()
}

// The ignored, explicitly opted-in board test calls this exact discovery
// path directly. Ordinary tests always return from discover() above.
pub(super) fn diagnostic() -> Option<Physical> {
    use std::{fs, os::fd::AsFd, os::unix::fs::FileTypeExt};
    if !cfg!(all(target_os = "linux", target_arch = "aarch64"))
        || std::env::var_os("G31_DIAGNOSTIC").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return None;
    }
    let path = std::env::var("G31_RENDER_NODE").ok()?;
    if !valid_node(&path)
        || !fs::symlink_metadata(&path)
            .ok()?
            .file_type()
            .is_char_device()
    {
        return None;
    }
    let file = fs::File::options().read(true).write(true).open(path).ok()?;
    // The core validates the DRM file type, kernel interface, GPU, job slots
    // and shader cores before exposing a device. Do not use sysfs names alone.
    let render = Render::open(file.as_fd()).ok()?;
    let gpu_id = unsafe { (render.compute().gpu_id)(render.device) };
    if gpu_id > 0xffff || gpu_id & 0xf00f != 0x7003 {
        return None;
    }
    let mem = fs::read_to_string("/proc/meminfo").ok()?;
    let kb = mem
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let heap_size = kb.checked_mul(1024)?.min((1u64 << 32) - (32 << 20));
    if heap_size == 0 {
        return None;
    }
    let revision =
        unsafe { (crate::device::graphics::table(&render)?.gpu_revision)(render.device) };
    Some(Physical {
        revision,
        application: [0; 32],
        wsi: false,
        displays: Default::default(),
        dispatch: std::cell::UnsafeCell::new(LOADER_MAGIC),
        render,
        gpu_id,
        heap_size,
    })
}

pub(super) unsafe fn for_instance<'a>(handle: vk::Instance) -> Option<&'a Physical> {
    let ptr = ptr::with_exposed_provenance::<Instance>(handle.as_raw() as usize);
    // SAFETY: the opaque instance is live until the caller destroys it.
    unsafe { ptr.as_ref() }?.physical.as_ref()
}

pub(super) unsafe fn get<'a>(handle: vk::PhysicalDevice) -> Option<&'a Physical> {
    let ptr = ptr::with_exposed_provenance::<Physical>(handle.as_raw() as usize);
    unsafe { ptr.as_ref() }
}

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    // The queries of `VK_KHR_get_physical_device_properties2` are those of
    // Vulkan 1.1.
    let command = match command.strip_suffix(b"KHR") {
        Some(name) if name.ends_with(b"2") => name,
        _ => command,
    };
    match command {
        b"vkGetPhysicalDeviceFeatures2" => entry!(features2, vk::PFN_vkGetPhysicalDeviceFeatures2),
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
        _ => extended::lookup(command),
    }
}

unsafe fn clear<T: Default>(out: *mut T) {
    if !out.is_null() {
        // SAFETY: each caller forwards one writable Vulkan output parameter.
        unsafe { out.write(T::default()) }
    }
}

pub(super) fn base_features(physical: Option<&Physical>) -> vk::PhysicalDeviceFeatures {
    let sampled = physical.is_some_and(|p| p.graphics() && p.transfers());
    let indirect = physical.is_some_and(Physical::indirect_draw);
    // Only some shaders of a special form can have such integers.
    let other_integers = physical.is_some_and(|p| !p.kernels());
    vk::PhysicalDeviceFeatures::default()
        .robust_buffer_access(physical.is_some())
        .dual_src_blend(physical.is_some_and(Physical::dual_src_blend))
        .occlusion_query_precise(physical.is_some_and(Physical::counts_samples))
        .sampler_anisotropy(sampled && physical.is_some_and(Physical::vk_fast))
        .image_cube_array(physical.is_some_and(Physical::kernels))
        .independent_blend(sampled && physical.is_some_and(Physical::vk_fast))
        .large_points(physical.is_some_and(Physical::vk_fast))
        .wide_lines(physical.is_some_and(Physical::vk_fast))
        .depth_bias_clamp(physical.is_some_and(Physical::vk_fast))
        .multi_draw_indirect(indirect)
        .draw_indirect_first_instance(indirect)
        .shader_int16(other_integers)
        .shader_int64(other_integers)
        .texture_compression_etc2(sampled)
        .texture_compression_astc_ldr(sampled)
}
unsafe extern "system" fn features(
    device: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceFeatures,
) {
    if !out.is_null() {
        unsafe { out.write(base_features(get(device))) }
    }
}

unsafe extern "system" fn features2(
    device: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    let physical = unsafe { get(device) };
    out.features = base_features(physical);
    let has = physical.map(|p| super::device::features::Has {
        graphics: p.graphics(),
        pipelines: p.vk_fast(),
        workgroup: p.workgroup(),
        draw_parameters: p.draw_parameters(),
        draw_count: p.indirect_count(),
    });
    unsafe { super::device::features::report(out.p_next, has) };
}

unsafe extern "system" fn properties(
    device: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceProperties,
) {
    unsafe { clear(out) };
    let (Some(device), Some(out)) = (unsafe { get(device) }, unsafe { out.as_mut() }) else {
        return;
    };
    out.api_version = if cfg!(test) {
        0
    } else {
        vk::make_api_version(0, 1, 0, 0)
    };
    out.vendor_id = 0x13b5;
    out.device_id = device.gpu_id;
    out.pipeline_cache_uuid = super::device::cache::uuid(device.gpu_id, device.revision);
    out.device_type = vk::PhysicalDeviceType::INTEGRATED_GPU;
    let name: &[u8] = if cfg!(test) {
        b"Mali-G31 (Gizlet diagnostic compute)"
    } else {
        b"Mali-G31 (Gizlet G31)"
    };
    for (slot, b) in out.device_name.iter_mut().zip(name) {
        *slot = *b as c_char;
    }
    #[cfg(all(test, target_os = "linux"))]
    if device.gpu_id == 0 {
        out.device_name.fill(0);
        for (slot, byte) in out.device_name.iter_mut().zip(b"Host dispatch recorder") {
            *slot = *byte as c_char;
        }
        out.vendor_id = 0;
        out.device_type = vk::PhysicalDeviceType::CPU;
    }
    let l = &mut out.limits;
    // Vulkan features-multiDrawIndirect fixes the limit at one when
    // feature support is absent, including a core with only the prefix.
    l.max_draw_indirect_count = 1;
    l.max_memory_allocation_count = super::device::address::LIMIT;
    if let Some(clock) = device.clock() {
        l.timestamp_compute_and_graphics = vk::TRUE;
        l.timestamp_period = (1_000_000_000_f64 / clock.frequency_hz as f64) as f32;
    }
    // The original one-dimensional program has one shared u32 per lane.
    if device.workgroup() {
        l.max_compute_shared_memory_size = crate::device::subgroup::MAX_LOCAL * 4;
    }
    l.max_compute_work_group_count = [65535, 1, 1];
    l.max_compute_work_group_size = [crate::device::subgroup::MAX_LOCAL, 1, 1];
    l.max_compute_work_group_invocations = crate::device::subgroup::MAX_LOCAL;
    l.max_bound_descriptor_sets = 8;
    l.max_per_stage_descriptor_uniform_buffers = 12;
    l.max_descriptor_set_uniform_buffers = 12;
    l.max_descriptor_set_uniform_buffers_dynamic = 8;
    l.max_uniform_buffer_range = 16384;
    l.min_uniform_buffer_offset_alignment = 4;
    l.max_per_stage_resources = 17;
    if device.vector() {
        // V7 packs six dimensions into one word. Reserve up to seven
        // local bits and sixteen X group bits, leaving nine for group Y.
        l.max_compute_work_group_count = [65535, 512, 1];
        l.max_compute_work_group_size = [64, 64, 1];
        l.max_compute_shared_memory_size = 1024;
        l.max_per_stage_descriptor_storage_images = 1;
        l.max_descriptor_set_storage_images = 1;
        l.storage_image_sample_counts = vk::SampleCountFlags::TYPE_1;
    }
    l.max_per_stage_descriptor_storage_buffers = 1;
    l.max_descriptor_set_storage_buffers = 1;
    l.max_descriptor_set_storage_buffers_dynamic = 1;
    l.max_storage_buffer_range = device.buffer_limit() as u32;
    l.max_image_dimension2_d = image::MAX_DIMENSION.min((device.buffer_limit() / 4) as u32);
    l.max_image_array_layers = 1;
    l.buffer_image_granularity = 64;
    if device.graphics() {
        l.max_per_stage_descriptor_samplers = 1;
        l.max_per_stage_descriptor_sampled_images = 1;
        l.max_descriptor_set_samplers = 1;
        l.max_descriptor_set_sampled_images = 1;
        l.max_sampler_allocation_count = 4000;
        l.max_sampler_lod_bias = 16.;
        l.max_sampler_anisotropy = if device.vk_fast() { 16. } else { 1. };
        l.sampled_image_color_sample_counts = vk::SampleCountFlags::TYPE_1;
        // SAFETY: Physical owns the same core table throughout this call.
        if unsafe { device.render.api.graphics_indexed() }.is_some() {
            // Keep fullDrawIndexUint32 disabled. Advertise the core floor.
            l.max_draw_indexed_index_value = 0x00ff_ffff;
        }
        l.max_vertex_input_attributes = 1;
        if device.indirect_draw() {
            l.max_draw_indirect_count = u16::MAX.into();
        }
        l.max_vertex_input_bindings = 1;
        l.max_vertex_input_attribute_offset = 2047;
        l.max_vertex_input_binding_stride = 2048;
        l.max_vertex_output_components = 4;
        l.max_fragment_input_components = 4;
        l.max_fragment_dual_src_attachments = u32::from(device.dual_src_blend());
        l.max_fragment_output_attachments = 1;
        l.max_color_attachments = 1;
        l.max_framebuffer_width = l.max_image_dimension2_d;
        l.max_framebuffer_height = l.max_image_dimension2_d;
        l.max_framebuffer_layers = match device.vk_fast() {
            true => super::device::rendering::MAX_LAYERS,
            false => 1,
        };
        l.max_viewports = 1;
        l.max_viewport_dimensions = [l.max_image_dimension2_d; 2];
        raster_limits(l, device.vk_fast());
        l.framebuffer_color_sample_counts =
            vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
        l.standard_sample_locations = vk::TRUE;
        l.max_sample_mask_words = 1;
        if device.vk_fast() {
            if crate::device::graphics::input_attachments(&device.render) {
                l.max_per_stage_descriptor_input_attachments = g31_abi::vk::MAX_INPUT_ATTACHMENTS;
                l.max_descriptor_set_input_attachments = g31_abi::vk::MAX_INPUT_ATTACHMENTS;
            }
            l.max_texel_buffer_elements = crate::device::texels::MAX_TEXELS;
            l.min_texel_offset = -8;
            l.max_texel_offset = 7;
            l.max_per_stage_descriptor_samplers = 16;
            l.max_per_stage_descriptor_sampled_images = 16;
            l.max_descriptor_set_samplers = 16;
            l.max_descriptor_set_sampled_images = 16;
            if device.vector() {
                l.max_per_stage_descriptor_storage_images = 4;
                l.max_descriptor_set_storage_images = 4;
            }
            l.max_per_stage_descriptor_storage_buffers = 4;
            l.max_descriptor_set_storage_buffers = 4;
            l.max_per_stage_resources = 48;
            l.sampled_image_color_sample_counts =
                vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
            l.max_image_array_layers = image::MAX_LAYERS;
            l.max_image_dimension1_d = l.max_image_dimension2_d;
            l.max_image_dimension_cube = l.max_image_dimension2_d;
            if crate::device::graphics::volume_support(&device.render) {
                l.max_image_dimension3_d = image::MAX_DEPTH;
                l.sampled_image_depth_sample_counts = vk::SampleCountFlags::TYPE_1;
            }
            l.max_vertex_input_attributes = g31_abi::vk::MAX_VERTEX_INPUTS as u32;
            l.max_vertex_input_bindings = g31_abi::vk::MAX_VERTEX_INPUTS as u32;
            l.max_vertex_output_components = 64;
            l.max_fragment_input_components = 64;
            l.max_fragment_output_attachments = 8;
            l.max_color_attachments = 8;
            let zs_samples = if crate::device::graphics::msaa_support(&device.render) {
                vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            l.framebuffer_depth_sample_counts = zs_samples;
            l.framebuffer_stencil_sample_counts = zs_samples;
            l.max_fragment_combined_output_resources = l.max_fragment_output_attachments
                + l.max_per_stage_descriptor_storage_buffers
                + l.max_per_stage_descriptor_storage_images;
        }
    }
    l.max_push_constants_size = 248;
    l.min_storage_buffer_offset_alignment = 4;
    if device.kernels() {
        general_limits(l);
    }
    l.min_memory_map_alignment = 4096;
    l.non_coherent_atom_size = 64;
}

/// What compute shaders of the general compiler can have, and the sets that
/// come with them.
fn general_limits(l: &mut vk::PhysicalDeviceLimits) {
    use g31_abi::vk as abi;
    let most = crate::device::binding::GENERAL;
    l.max_compute_shared_memory_size = abi::MAX_KERNEL_SHARED;
    l.max_compute_work_group_count = [abi::MAX_KERNEL_GROUPS; 3];
    l.max_compute_work_group_invocations = abi::MAX_KERNEL_THREADS;
    l.max_compute_work_group_size = abi::MAX_KERNEL_LOCAL;
    l.max_per_stage_descriptor_uniform_buffers = most.uniform.stage;
    l.max_descriptor_set_uniform_buffers = most.uniform.all;
    l.max_descriptor_set_uniform_buffers_dynamic = most.uniform_dynamic.all;
    l.max_per_stage_descriptor_storage_buffers = most.storage.stage;
    l.max_descriptor_set_storage_buffers = most.storage.all;
    l.max_descriptor_set_storage_buffers_dynamic = most.storage_dynamic.all;
    l.max_per_stage_descriptor_samplers = most.samplers.stage;
    l.max_descriptor_set_samplers = most.samplers.all;
    l.max_per_stage_descriptor_sampled_images = most.sampled.stage;
    l.max_descriptor_set_sampled_images = most.sampled.all;
    l.max_per_stage_descriptor_storage_images = most.storage_images.stage;
    l.max_descriptor_set_storage_images = most.storage_images.all;
    l.max_per_stage_resources = l.max_color_attachments
        + l.max_per_stage_descriptor_uniform_buffers
        + l.max_per_stage_descriptor_storage_buffers
        + l.max_per_stage_descriptor_sampled_images
        + l.max_per_stage_descriptor_storage_images
        + l.max_per_stage_descriptor_input_attachments;
    l.max_fragment_combined_output_resources = l.max_fragment_output_attachments
        + l.max_per_stage_descriptor_storage_buffers
        + l.max_per_stage_descriptor_storage_images;
    let samples = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
    l.framebuffer_no_attachments_sample_counts = samples;
    l.sampled_image_integer_sample_counts = samples;
    l.sampled_image_depth_sample_counts = samples;
    l.sampled_image_stencil_sample_counts = samples;
    l.min_uniform_buffer_offset_alignment = abi::KERNEL_ALIGNMENT;
    l.min_storage_buffer_offset_alignment = abi::KERNEL_ALIGNMENT;
}

/// Limits that follow from the hardware. Applications align to some of them
/// and divide by others, so none may stay zero.
fn raster_limits(l: &mut vk::PhysicalDeviceLimits, sizes: bool) {
    // The GPU rounds positions to 1/256 pixel, and has as many steps between
    // two texels and two mip levels.
    l.sub_pixel_precision_bits = 8;
    l.sub_texel_precision_bits = 8;
    l.mipmap_precision_bits = 8;
    // A viewport may start outside of the framebuffer.
    let size = l.max_image_dimension2_d as f32;
    l.viewport_bounds_range = [-2. * size, 2. * size - 1.];
    // Without the features largePoints and wideLines.
    l.point_size_range = [1.; 2];
    l.line_width_range = [1.; 2];
    if sizes {
        l.point_size_range[1] = g31_abi::vk::MAX_POINT_SIZE;
        l.line_width_range[1] = g31_abi::vk::MAX_LINE_WIDTH;
        l.point_size_granularity = 1. / 16.;
        l.line_width_granularity = 1. / 16.;
    }
    l.strict_lines = vk::TRUE;
    l.discrete_queue_priorities = 2;
    // A cache line.
    l.min_texel_buffer_offset_alignment = crate::device::texels::ALIGNMENT;
    l.optimal_buffer_copy_offset_alignment = 64;
    l.optimal_buffer_copy_row_pitch_alignment = 64;
}

unsafe extern "system" fn format_properties(
    device: vk::PhysicalDevice,
    format: vk::Format,
    out: *mut vk::FormatProperties,
) {
    if !out.is_null() {
        let props = if let Some(dev) = unsafe { get(device) }.filter(|d| d.transfers()) {
            let mut v = if dev.vk_fast() {
                super::device::image::formats_vk(format, dev.image_caps())
            } else {
                super::device::image::formats(format)
            };
            if format == vk::Format::R8G8B8A8_UNORM && dev.vector() && !dev.kernels() {
                v.optimal_tiling_features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
            }
            if !dev.graphics() {
                v.linear_tiling_features &=
                    vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
                v.optimal_tiling_features = vk::FormatFeatureFlags::empty();
                v.buffer_features = vk::FormatFeatureFlags::empty();
            }
            v
        } else {
            vk::FormatProperties::default()
        };
        unsafe { out.write(props) }
    }
}

unsafe extern "system" fn memory_properties(
    device: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties,
) {
    unsafe { clear(out) };
    let (Some(device), Some(out)) = (unsafe { get(device) }, unsafe { out.as_mut() }) else {
        return;
    };
    out.memory_type_count = 1;
    out.memory_heap_count = 1;
    out.memory_heaps[0].size = device.heap_size;
    out.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    let all = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    out.memory_types[0].property_flags = all | vk::MemoryPropertyFlags::HOST_COHERENT;
    if crate::device::graphics::cached_memory(&device.render).is_some() {
        out.memory_type_count = 2;
        out.memory_types[1].property_flags = all | vk::MemoryPropertyFlags::HOST_CACHED;
    }
}

unsafe extern "system" fn image_properties(
    device: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    out: *mut vk::ImageFormatProperties,
) -> vk::Result {
    if out.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe { clear(out) };
    let Some(device) = (unsafe { get(device) }).filter(|d| d.transfers()) else {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    };
    if (tiling == vk::ImageTiling::OPTIMAL
        || usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED,
        ))
        && !device.graphics()
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    if usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
        && !crate::device::graphics::input_attachments(&device.render)
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    let res = if device.vk_fast() {
        super::device::image::properties_vk(
            format,
            ty,
            tiling,
            usage,
            flags,
            device.buffer_limit(),
            device.image_caps(),
        )
    } else {
        super::device::image::properties(format, ty, tiling, usage, flags, device.buffer_limit())
    };
    match res {
        Ok(properties) => {
            unsafe { out.write(properties) };
            vk::Result::SUCCESS
        }
        Err(e) => e,
    }
}

unsafe extern "system" fn queue_properties(
    device: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties,
) {
    let Some(count) = (unsafe { count.as_mut() }) else {
        return;
    };
    let Some(physical) = (unsafe { get(device) }) else {
        *count = 0;
        return;
    };
    if !out.is_null() {
        if *count == 0 {
            return;
        }
        let mut flags = vk::QueueFlags::COMPUTE;
        if physical.graphics() {
            flags |= vk::QueueFlags::GRAPHICS
        }
        if physical.transfers() {
            flags |= vk::QueueFlags::TRANSFER;
        }
        unsafe {
            out.write(vk::QueueFamilyProperties {
                queue_flags: flags,
                queue_count: 1,
                timestamp_valid_bits: physical.clock().map_or(0, |c| c.valid_bits),
                min_image_transfer_granularity: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            })
        };
    }
    *count = 1;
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
    d: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !layer.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    let Some(p) = (unsafe { get(d) }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let list: Vec<_> = EXTENSIONS
        .iter()
        .filter(|e| (e.fits)(p))
        .map(|e| crate::wsi::properties(e.name, e.version))
        .collect();
    unsafe { crate::wsi::enumerate(count, out, list.into_iter()) }
}

struct Extension {
    name: &'static CStr,
    version: u32,
    fits: fn(&Physical) -> bool,
}

/// What a device can have beyond Vulkan 1.0.
const EXTENSIONS: [Extension; 5] = [
    Extension {
        name: vk::KHR_SWAPCHAIN_NAME,
        version: vk::KHR_SWAPCHAIN_SPEC_VERSION,
        fits: |p| p.wsi,
    },
    Extension {
        name: vk::KHR_GET_MEMORY_REQUIREMENTS2_NAME,
        version: vk::KHR_GET_MEMORY_REQUIREMENTS2_SPEC_VERSION,
        fits: |_| true,
    },
    Extension {
        name: vk::KHR_DEDICATED_ALLOCATION_NAME,
        version: vk::KHR_DEDICATED_ALLOCATION_SPEC_VERSION,
        fits: |_| true,
    },
    Extension {
        name: vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME,
        version: vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_SPEC_VERSION,
        fits: Physical::vk_fast,
    },
    Extension {
        name: vk::KHR_SHADER_TERMINATE_INVOCATION_NAME,
        version: vk::KHR_SHADER_TERMINATE_INVOCATION_SPEC_VERSION,
        fits: Physical::vk_fast,
    },
];

/// Whether `physical` has the extension of this name.
pub(super) fn has_extension(physical: &Physical, name: &CStr) -> bool {
    let known = EXTENSIONS.iter().find(|e| e.name == name);
    known.is_some_and(|e| (e.fits)(physical))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_only_core_keeps_single_draw_limit_without_exposing_indirect_features() {
        crate::wsi::fixture::install(Some(Arc::default()));
        let physical = discover().unwrap();
        crate::wsi::fixture::install(None);
        assert!(!physical.indirect_draw());
        let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
        let mut out = vk::PhysicalDeviceProperties::default();
        let mut f = vk::PhysicalDeviceFeatures::default();
        // SAFETY: the in-process test physical device outlives both queries.
        unsafe {
            properties(p, &mut out);
            features(p, &mut f);
        }
        assert_eq!(out.limits.max_draw_indirect_count, 1);
        assert_eq!(out.limits.max_fragment_dual_src_attachments, 0);
        assert_eq!(f.dual_src_blend, vk::FALSE);
        assert_eq!(f.multi_draw_indirect, 0);
        assert_eq!(f.draw_indirect_first_instance, 0);
        assert_eq!(out.api_version, 0);
    }

    #[test]
    fn alignments_and_ranges_meet_the_required_limits() {
        let mut l = vk::PhysicalDeviceLimits {
            max_image_dimension2_d: 4096,
            ..Default::default()
        };
        raster_limits(&mut l, false);
        for bits in [
            l.sub_pixel_precision_bits,
            l.sub_texel_precision_bits,
            l.mipmap_precision_bits,
        ] {
            assert!(bits >= 4);
        }
        assert!(l.viewport_bounds_range[0] <= -8192. && l.viewport_bounds_range[1] >= 8191.);
        assert_eq!((l.point_size_range, l.line_width_range), ([1.; 2], [1.; 2]));
        assert!(l.discrete_queue_priorities >= 2);
        for alignment in [
            l.min_texel_buffer_offset_alignment,
            l.optimal_buffer_copy_offset_alignment,
            l.optimal_buffer_copy_row_pitch_alignment,
        ] {
            assert!(alignment.is_power_of_two() && alignment <= 256);
        }
        // With larger points and lines.
        raster_limits(&mut l, true);
        let points = (l.point_size_range, l.point_size_granularity, 64.);
        let lines = (l.line_width_range, l.line_width_granularity, 8.);
        for ([least, most], step, needed) in [points, lines] {
            assert!(least == 1. && most >= needed - step && step <= 1.);
        }
    }

    #[test]
    fn diagnostic_discovery_never_runs_in_host_tests() {
        assert!(discover().is_none());
        assert!(valid_node("/dev/dri/renderD128"));
        for bad in [
            "/dev/dri/renderD127",
            "/dev/dri/renderD192",
            "/dev/dri/renderD0128",
            "/dev/dri/card0",
            "/dev/dri/renderD128/../card0",
        ] {
            assert!(!valid_node(bad));
        }
    }
}
