//! One inventory for the diagnostic device's feature queries and enables.
//! The registry generator verifies every field offset against the C SDK.
use super::*;

struct Block {
    kind: vk::StructureType,
    generation: u8,
    aggregate: bool,
    fields: &'static [&'static str],
}

macro_rules! feature_blocks {
    ($($kind:ident => ($generation:literal, $aggregate:literal, [$($field:literal,)*]),)*) => {
        const BLOCKS:&[Block] = &[$(Block {
            kind: vk::StructureType::$kind,
            generation:$generation,
            aggregate:$aggregate,
            fields:&[$($field,)*],
        },)*];
    }
}
include!("../../../../registry/vulkan-features.inc");

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Enabled {
    pub(super) robust: bool,
    pub(super) standard_layout: bool,
    pub(super) dot_product: bool,
    pub(super) dynamic_id: bool,
    pub(super) extended_types: bool,
    pub(super) int8: bool,
    pub(super) int16: bool,
    pub(super) int64: bool,
    pub(super) float16: bool,
    pub(super) size_control: bool,
    pub(super) full_subgroups: bool,
    pub(super) memory_model: bool,
    pub(super) device_scope: bool,
    pub(super) address: bool,
    pub(super) inline: bool,
    pub(super) inline_update: bool,
    pub(super) uniform_update: bool,
    pub(super) private_data: bool,
    pub(super) maintenance4: bool,
    pub(super) cache_control: bool,
    pub(super) timeline: bool,
    pub(super) update: bool,
    pub(super) sampled_update: bool,
    pub(super) etc2: bool,
    pub(super) astc: bool,
    pub(super) dual_src_blend: bool,
    pub(super) anisotropy: bool,
    pub(super) precise_queries: bool,
    pub(super) synchronization2: bool,
    pub(super) dynamic_rendering: bool,
    pub(super) imageless: bool,
    pub(super) draw_parameters: bool,
    pub(super) draw_indirect_count: bool,
    pub(super) multi_draw_indirect: bool,
    pub(super) draw_indirect_first_instance: bool,
    pub(super) zero_workgroup: bool,
    pub(super) host_query_reset: bool,
}

impl Enabled {
    fn bit(&mut self, name: &str) -> Option<&mut bool> {
        match name {
            "uniformBufferStandardLayout" => Some(&mut self.standard_layout),
            "shaderIntegerDotProduct" => Some(&mut self.dot_product),
            "subgroupBroadcastDynamicId" => Some(&mut self.dynamic_id),
            "shaderSubgroupExtendedTypes" => Some(&mut self.extended_types),
            "shaderInt8" => Some(&mut self.int8),
            "shaderFloat16" => Some(&mut self.float16),
            "subgroupSizeControl" => Some(&mut self.size_control),
            "computeFullSubgroups" => Some(&mut self.full_subgroups),
            "vulkanMemoryModel" => Some(&mut self.memory_model),
            "vulkanMemoryModelDeviceScope" => Some(&mut self.device_scope),
            "bufferDeviceAddress" => Some(&mut self.address),
            "inlineUniformBlock" => Some(&mut self.inline),
            "descriptorBindingInlineUniformBlockUpdateAfterBind" => Some(&mut self.inline_update),
            "descriptorBindingUniformBufferUpdateAfterBind" => Some(&mut self.uniform_update),
            "privateData" => Some(&mut self.private_data),
            "maintenance4" => Some(&mut self.maintenance4),
            "pipelineCreationCacheControl" => Some(&mut self.cache_control),
            "timelineSemaphore" => Some(&mut self.timeline),
            "descriptorBindingSampledImageUpdateAfterBind" => Some(&mut self.sampled_update),
            "descriptorBindingStorageBufferUpdateAfterBind" => Some(&mut self.update),
            "synchronization2" => Some(&mut self.synchronization2),
            "hostQueryReset" => Some(&mut self.host_query_reset),
            "shaderZeroInitializeWorkgroupMemory" => Some(&mut self.zero_workgroup),
            "drawIndirectCount" => Some(&mut self.draw_indirect_count),
            "shaderDrawParameters" => Some(&mut self.draw_parameters),
            "imagelessFramebuffer" => Some(&mut self.imageless),
            "dynamicRendering" => Some(&mut self.dynamic_rendering),
            _ => None,
        }
    }
}

// A chain node starts with sType and pNext. Every subsequent member in
// these particular records is VkBool32. The field count excludes tail
// padding. Never inspect unknown structures beyond their common header.
unsafe fn fields<T>(p: *const T) -> *const u32 {
    unsafe { p.cast::<u8>().add(size_of::<vk::BaseOutStructure>()).cast() }
}

/// SAFETY: the queried chain must contain writable records of the type
/// specified in each header. The boolean output slots may be uninitialized.
pub(crate) unsafe fn report(
    mut p: *mut c_void,
    supported: bool,
    graphics: bool,
    workgroup: bool,
    draw_parameters: bool,
    draw_count: bool,
) {
    let mut available = Enabled::default();
    for _ in 0..256 {
        let header = p.cast::<vk::BaseOutStructure>();
        if header.is_null() || !header.is_aligned() {
            break;
        }
        let (kind, next) = unsafe { ((*header).s_type, (*header).p_next.cast()) };
        if let Some(block) = BLOCKS.iter().find(|b| b.kind == kind) {
            let start = unsafe { fields(p) }.cast_mut();
            for (i, name) in block.fields.iter().enumerate() {
                let present = supported
                    && available.bit(name).is_some()
                    && (*name != "drawIndirectCount" || graphics && draw_count)
                    && (*name != "shaderDrawParameters" || graphics && draw_parameters)
                    && (*name != "shaderZeroInitializeWorkgroupMemory" || workgroup)
                    && (!matches!(
                        *name,
                        "dynamicRendering"
                            | "imagelessFramebuffer"
                            | "descriptorBindingSampledImageUpdateAfterBind"
                    ) || graphics);
                unsafe { start.add(i).write(present.into()) };
            }
        }
        p = next;
    }
}

/// SAFETY: VkDeviceCreateInfo, the legacy feature pointer and each pNext
/// record are readable only for this call. The result owns only booleans.
pub(super) unsafe fn requested(info: &vk::DeviceCreateInfo<'_>) -> Result<Enabled> {
    let mut enabled = Enabled::default();
    let mut base = info.p_enabled_features;
    let mut seen = 0u64;
    let mut aggregates = 0u8;
    let mut singles = 0u8;
    unsafe {
        chain(info.p_next, |kind, p| {
            if kind == vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 {
                if !base.is_null() {
                    return Err(INVALID);
                }
                base = ptr::addr_of!((*p.cast::<vk::PhysicalDeviceFeatures2>()).features);
                return Ok(());
            }
            let Some((i, block)) = BLOCKS.iter().enumerate().find(|(_, b)| b.kind == kind) else {
                return Ok(());
            };
            let bit = 1u64 << i;
            if seen & bit != 0 {
                return Err(INVALID);
            }
            seen |= bit;
            if block.aggregate {
                aggregates |= 1 << block.generation
            } else {
                singles |= 1 << block.generation
            }
            if aggregates & singles != 0 {
                return Err(INVALID);
            }
            let start = fields(p);
            for (j, name) in block.fields.iter().enumerate() {
                match start.add(j).read() {
                    vk::FALSE => (),
                    vk::TRUE => *enabled.bit(name).ok_or(UNSUPPORTED)? = true,
                    _ => return Err(INVALID),
                }
            }
            Ok(())
        })?
    };
    if !base.is_null() {
        // Decode exactly the requested legacy bits, in either feature form.
        // Support for individual BC formats does not enable the full family.
        let flags = unsafe {
            std::slice::from_raw_parts(
                base.cast::<u32>(),
                size_of::<vk::PhysicalDeviceFeatures>() / 4,
            )
        };
        for (i, &value) in flags.iter().enumerate() {
            if value == vk::FALSE {
                continue;
            }
            if value != vk::TRUE {
                return Err(INVALID);
            }
            match i * 4 {
                n if n
                    == std::mem::offset_of!(vk::PhysicalDeviceFeatures, robust_buffer_access) =>
                {
                    enabled.robust = true
                }
                n if n == std::mem::offset_of!(vk::PhysicalDeviceFeatures, multi_draw_indirect) => {
                    enabled.multi_draw_indirect = true
                }
                n if n
                    == std::mem::offset_of!(
                        vk::PhysicalDeviceFeatures,
                        draw_indirect_first_instance
                    ) =>
                {
                    enabled.draw_indirect_first_instance = true
                }
                n if n == std::mem::offset_of!(vk::PhysicalDeviceFeatures, shader_int16) => {
                    enabled.int16 = true
                }
                n if n == std::mem::offset_of!(vk::PhysicalDeviceFeatures, shader_int64) => {
                    enabled.int64 = true
                }
                n if n
                    == std::mem::offset_of!(
                        vk::PhysicalDeviceFeatures,
                        texture_compression_etc2
                    ) =>
                {
                    enabled.etc2 = true
                }
                n if n
                    == std::mem::offset_of!(
                        vk::PhysicalDeviceFeatures,
                        texture_compression_astc_ldr
                    ) =>
                {
                    enabled.astc = true
                }
                n if n == std::mem::offset_of!(vk::PhysicalDeviceFeatures, dual_src_blend) => {
                    enabled.dual_src_blend = true
                }
                n if n == std::mem::offset_of!(vk::PhysicalDeviceFeatures, sampler_anisotropy) => {
                    enabled.anisotropy = true
                }
                n if n
                    == std::mem::offset_of!(
                        vk::PhysicalDeviceFeatures,
                        occlusion_query_precise
                    ) =>
                {
                    enabled.precise_queries = true
                }
                _ => return Err(UNSUPPORTED),
            }
        }
    }
    Ok(enabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Oversized writable payload with sentinel words following every real
    // VkBool32 array. The generated C assertions verify each exact offset.
    #[repr(C)]
    struct Data {
        header: vk::BaseOutStructure<'static>,
        payload: [u32; 64],
    }

    #[test]
    fn query_enable_and_reject_each_promoted_member_without_touching_padding() {
        let mut total = 0;
        for block in BLOCKS {
            let mut data = Data {
                header: vk::BaseOutStructure::default(),
                payload: [0xcacacaca; 64],
            };
            data.header.s_type = block.kind;
            let mut unknown = vk::BaseOutStructure {
                s_type: vk::StructureType::from_raw(1_999_999_991),
                ..Default::default()
            };
            let raw = ptr::from_mut(&mut data).cast();
            let info = vk::DeviceCreateInfo {
                p_next: raw,
                ..Default::default()
            };
            data.header.p_next = ptr::from_mut(&mut unknown);
            // SAFETY: both records are live throughout every query. The
            // feature storage is large enough for every generated block.
            unsafe {
                report(raw, true, true, true, true, true);
                let n = block.fields.len();
                assert!(data.header.s_type == block.kind);
                assert_eq!(data.header.p_next, ptr::from_mut(&mut unknown));
                assert_eq!(unknown.s_type.as_raw(), 1_999_999_991);
                assert!(data.payload[n..].iter().all(|v| *v == 0xcacacaca));
                let answers = data.payload;
                report(raw, false, false, false, false, false);
                assert!(data.payload[..n].iter().all(|v| *v == 0));
                assert_eq!(requested(&info).unwrap(), Enabled::default());
                for (i, field) in block.fields.iter().enumerate() {
                    data.payload[i] = vk::TRUE;
                    let mut expected = Enabled::default();
                    match *field {
                        "uniformBufferStandardLayout" => expected.standard_layout = true,
                        "shaderIntegerDotProduct" => expected.dot_product = true,
                        "subgroupBroadcastDynamicId" => expected.dynamic_id = true,
                        "shaderSubgroupExtendedTypes" => expected.extended_types = true,
                        "shaderInt8" => expected.int8 = true,
                        "shaderFloat16" => expected.float16 = true,
                        "subgroupSizeControl" => expected.size_control = true,
                        "computeFullSubgroups" => expected.full_subgroups = true,
                        "vulkanMemoryModel" => expected.memory_model = true,
                        "vulkanMemoryModelDeviceScope" => expected.device_scope = true,
                        "bufferDeviceAddress" => expected.address = true,
                        "inlineUniformBlock" => expected.inline = true,
                        "descriptorBindingInlineUniformBlockUpdateAfterBind" => {
                            expected.inline_update = true
                        }
                        "descriptorBindingUniformBufferUpdateAfterBind" => {
                            expected.uniform_update = true
                        }
                        "privateData" => expected.private_data = true,
                        "maintenance4" => expected.maintenance4 = true,
                        "pipelineCreationCacheControl" => expected.cache_control = true,
                        "synchronization2" => expected.synchronization2 = true,
                        "hostQueryReset" => expected.host_query_reset = true,
                        "shaderZeroInitializeWorkgroupMemory" => expected.zero_workgroup = true,
                        "drawIndirectCount" => expected.draw_indirect_count = true,
                        "shaderDrawParameters" => expected.draw_parameters = true,
                        "imagelessFramebuffer" => expected.imageless = true,
                        "dynamicRendering" => expected.dynamic_rendering = true,
                        "timelineSemaphore" => expected.timeline = true,
                        "descriptorBindingStorageBufferUpdateAfterBind" => expected.update = true,
                        "descriptorBindingSampledImageUpdateAfterBind" => {
                            expected.sampled_update = true
                        }
                        _ => (),
                    }
                    if expected == Enabled::default() {
                        assert_eq!(answers[i], 0, "{field}");
                        assert_eq!(requested(&info), Err(UNSUPPORTED), "{field}");
                    } else {
                        assert_eq!(answers[i], 1, "{field}");
                        assert_eq!(requested(&info).unwrap(), expected, "{field}");
                    }
                    data.payload[i] = 0;
                    total += 1;
                }
            }
        }
        assert_eq!((BLOCKS.len(), total), (35, 141));
    }

    #[test]
    fn workgroup_query_depends_on_hardware_support_even_for_compute_only_devices() {
        for (supported, wls) in [(false, true), (true, false), (true, true)] {
            let mut a = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
            let mut b = vk::PhysicalDeviceVulkan13Features::default();
            let info = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut a)
                .push_next(&mut b);
            unsafe { report(info.p_next, supported, false, wls, false, false) };
            let expected = u32::from(supported && wls);
            assert_eq!(a.shader_zero_initialize_workgroup_memory, expected);
            assert_eq!(b.shader_zero_initialize_workgroup_memory, expected);
            assert_eq!(b.dynamic_rendering, 0);
        }
    }

    #[test]
    fn count_requires_graphics_and_the_count_tail_not_multi_draw_enable() {
        for supported in [false, true] {
            for graphics in [false, true] {
                for tail in [false, true] {
                    let mut v12 =
                        vk::PhysicalDeviceVulkan12Features::default().draw_indirect_count(true);
                    let out = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
                    unsafe { report(out.p_next, supported, graphics, false, true, tail) };
                    assert_eq!(
                        v12.draw_indirect_count,
                        u32::from(supported && graphics && tail)
                    );
                }
            }
        }
    }

    #[test]
    fn draw_parameters_require_the_new_table_in_both_vulkan_11_forms() {
        for (graphics, draw) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut a = vk::PhysicalDeviceVulkan11Features::default();
            let mut b = vk::PhysicalDeviceShaderDrawParametersFeatures::default();
            let out = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut a)
                .push_next(&mut b);
            unsafe {
                report(out.p_next, true, graphics, false, draw, false);
            }
            let bit = u32::from(graphics && draw);
            assert_eq!(
                (a.shader_draw_parameters, b.shader_draw_parameters),
                (bit, bit)
            );
        }
        let mut a = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut b =
            vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
        unsafe {
            for info in [
                vk::DeviceCreateInfo::default().push_next(&mut a),
                vk::DeviceCreateInfo::default().push_next(&mut b),
            ] {
                assert!(requested(&info).unwrap().draw_parameters);
            }
            assert_eq!(
                requested(
                    &vk::DeviceCreateInfo::default()
                        .push_next(&mut a)
                        .push_next(&mut b)
                ),
                Err(INVALID)
            );
        }
    }

    #[test]
    fn imageless_needs_graphics_and_exactly_one_feature_form() {
        for (supported, graphics) in [(true, true), (true, false), (false, true)] {
            let mut standalone = vk::PhysicalDeviceImagelessFramebufferFeatures::default();
            let mut promoted = vk::PhysicalDeviceVulkan12Features::default();
            let list = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut standalone)
                .push_next(&mut promoted);
            unsafe { report(list.p_next, supported, graphics, false, false, false) };
            let expected = u32::from(supported && graphics);
            assert_eq!(standalone.imageless_framebuffer, expected);
            assert_eq!(promoted.imageless_framebuffer, expected);
        }
        unsafe {
            let mut a = vk::PhysicalDeviceImagelessFramebufferFeatures::default()
                .imageless_framebuffer(true);
            let mut b = vk::PhysicalDeviceVulkan12Features::default();
            assert!(
                requested(&vk::DeviceCreateInfo::default().push_next(&mut a))
                    .unwrap()
                    .imageless
            );
            assert!(
                !requested(&vk::DeviceCreateInfo::default().push_next(&mut b))
                    .unwrap()
                    .imageless
            );
            assert_eq!(
                requested(
                    &vk::DeviceCreateInfo::default()
                        .push_next(&mut a)
                        .push_next(&mut b)
                ),
                Err(INVALID)
            );
            a.imageless_framebuffer = 2;
            assert_eq!(
                requested(&vk::DeviceCreateInfo::default().push_next(&mut a)),
                Err(INVALID)
            );
        }
    }

    #[test]
    fn dual_source_blend_is_opt_in_in_both_base_feature_forms() {
        let read = |info: &vk::DeviceCreateInfo| unsafe { requested(info) };
        let flags = vk::PhysicalDeviceFeatures::default().dual_src_blend(true);
        let mut extended = vk::PhysicalDeviceFeatures2::default().features(flags);
        let enabled = Enabled {
            dual_src_blend: true,
            ..Enabled::default()
        };
        assert_eq!(
            read(&vk::DeviceCreateInfo::default()),
            Ok(Enabled::default())
        );
        assert_eq!(
            read(&vk::DeviceCreateInfo::default().enabled_features(&flags)),
            Ok(enabled)
        );
        assert_eq!(
            read(&vk::DeviceCreateInfo::default().push_next(&mut extended)),
            Ok(enabled)
        );
        let invalid = vk::PhysicalDeviceFeatures {
            dual_src_blend: 2,
            ..flags
        };
        assert_eq!(
            read(&vk::DeviceCreateInfo::default().enabled_features(&invalid)),
            Err(INVALID)
        );
    }

    #[test]
    fn feature_forms_agree_and_bad_chains_cannot_enable_a_partial_configuration() {
        let mut a = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .descriptor_binding_storage_buffer_update_after_bind(true);
        let mut b = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let mut timeline =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .descriptor_binding_storage_buffer_update_after_bind(true);
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let read = |info: &vk::DeviceCreateInfo| unsafe { requested(info) };
        let expected = Enabled {
            timeline: true,
            update: true,
            synchronization2: true,
            dynamic_rendering: false,
            ..Enabled::default()
        };
        assert_eq!(
            read(
                &vk::DeviceCreateInfo::default()
                    .push_next(&mut a)
                    .push_next(&mut b)
            ),
            Ok(expected)
        );
        assert_eq!(
            read(
                &vk::DeviceCreateInfo::default()
                    .push_next(&mut timeline)
                    .push_next(&mut indexing)
                    .push_next(&mut sync)
            ),
            Ok(expected)
        );
        b.p_next = ptr::null_mut();
        sync.p_next = ptr::null_mut();
        assert_eq!(
            read(
                &vk::DeviceCreateInfo::default()
                    .push_next(&mut b)
                    .push_next(&mut sync)
            ),
            Err(INVALID)
        );
        let mut second = vk::PhysicalDeviceVulkan12Features::default();
        assert_eq!(
            read(
                &vk::DeviceCreateInfo::default()
                    .push_next(&mut a)
                    .push_next(&mut second)
            ),
            Err(INVALID)
        );
        let mut base = vk::PhysicalDeviceFeatures2::default();
        assert_eq!(
            read(
                &vk::DeviceCreateInfo::default()
                    .enabled_features(&vk::PhysicalDeviceFeatures::default())
                    .push_next(&mut base)
            ),
            Err(INVALID)
        );
        let mut private = vk::BaseInStructure::default();
        private.p_next = ptr::from_ref(&private);
        let info = vk::DeviceCreateInfo {
            p_next: ptr::from_ref(&private).cast(),
            ..Default::default()
        };
        assert_eq!(read(&info), Err(INVALID));
    }
}
