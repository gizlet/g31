//! CPU-only Vulkan PFNs with real core compilation. The render token
//! is never submitted and close accepts null.
use super::*;

pub(in crate::device) fn host(enabled: bool, maintenance4: bool) -> ash::Device {
    fixture(enabled, maintenance4, |_, _| {})
}
pub(in crate::device) fn configured(
    enabled: bool,
    maintenance4: bool,
    size_control: bool,
    full_subgroups: bool,
) -> ash::Device {
    fixture(enabled, maintenance4, |logical, api| {
        logical.size_control = size_control;
        logical.full_subgroups = full_subgroups;
        // SAFETY: the real compiler's root table remains loaded for the test.
        logical.memory_model = Some(unsafe { api.compute_visibility().unwrap() });
        logical.device_scope = true;
        logical.addresses =
            Some(address::Space::new(logical.queue.backend.render.as_ref().unwrap()).unwrap());
    })
}
pub(in crate::device) fn arithmetic_host(
    standard_layout: bool,
    dot: bool,
    int8: bool,
    int16: bool,
    maintenance4: bool,
) -> ash::Device {
    fixture(true, maintenance4, |d, _| {
        d.arithmetic = arithmetic::Enabled {
            standard_layout,
            dot,
            int8,
            int16,
        };
        d.inline = true;
        d.size_control = true;
        d.full_subgroups = true;
    })
}
pub(in crate::device) fn ballot_host(mask: u32) -> ash::Device {
    fixture(true, mask & g31_abi::BALLOT_MAINTENANCE4 != 0, |d, _| {
        d.ballot_mask = mask;
        d.size_control = true;
        d.full_subgroups = true;
    })
}
pub(in crate::device) fn fixture(
    enabled: bool,
    maintenance4: bool,
    configure: impl FnOnce(&mut Logical, &'static g31_abi::Api),
) -> ash::Device {
    // SAFETY: the static core table remains loaded for the whole test.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::GRAPHICS_TABLE_FEATURES | g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let render = Arc::new(queue::Render {
            api,
            device: ptr::null_mut(),
        });
        let mut logical = Logical::new(
            queue::Queue::from_render(render, 4).unwrap(),
            &*(api.compute)(),
            false,
            true,
        );
        logical.dynamic_rendering = true;
        logical.cache_control = enabled;
        logical.maintenance4 = maintenance4;
        configure(&mut logical, api);
        let device = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            device,
        )
    }
}
pub(in crate::device) unsafe fn shader(d: &ash::Device, bytes: &[u8]) -> vk::ShaderModule {
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    unsafe {
        d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .unwrap()
    }
}
pub(in crate::device) unsafe fn layout(
    d: &ash::Device,
    sampled: bool,
    push: u32,
) -> vk::PipelineLayout {
    let ty = if sampled {
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
    } else {
        vk::DescriptorType::STORAGE_BUFFER
    };
    let stage = if sampled {
        vk::ShaderStageFlags::FRAGMENT
    } else {
        vk::ShaderStageFlags::COMPUTE
    };
    let binding = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(stage)];
    unsafe {
        let set = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
            .unwrap();
        let sets = [set];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(stage)
            .size(push)];
        if push != 0 {
            info = info.push_constant_ranges(&ranges);
        }
        let layout = d.create_pipeline_layout(&info, None).unwrap();
        d.destroy_descriptor_set_layout(set, None);
        layout
    }
}

const SHADER: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/mad.spv");
fn info(
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
) -> vk::ComputePipelineCreateInfo<'static> {
    vk::ComputePipelineCreateInfo::default()
        .layout(layout)
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main"),
        )
}
unsafe fn kernel<'a>(p: vk::Pipeline) -> &'a Kernel {
    let Pipeline::Compute(k) = (unsafe { p.get() }).unwrap() else {
        panic!("expected compute pipeline")
    };
    k
}
fn poison() -> Feedback {
    Feedback::default()
        .flags(Report::VALID | Report::APPLICATION_PIPELINE_CACHE_HIT)
        .duration(u64::MAX)
}

#[test]
fn misses_can_continue_or_stop_the_batch_and_every_feedback_is_defined() {
    // SAFETY: each pNext refers to distinct live arrays. No command work.
    unsafe {
        let d = host(true, false);
        let cache = d
            .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            .unwrap();
        let module = shader(&d, SHADER);
        let enough = layout(&d, false, 12);
        let expanded = layout(&d, false, 24);
        let short = layout(&d, false, 8);
        let base = info(module, enough);
        let fail = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let (handles, result) = d
            .create_compute_pipelines(cache, &[base.flags(fail)], None)
            .unwrap_err();
        assert_eq!(result, vk::Result::PIPELINE_COMPILE_REQUIRED);
        assert_eq!(handles, [vk::Pipeline::null()]);
        let mut first = poison();
        let mut stage = [poison()];
        let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut first)
            .pipeline_stage_creation_feedbacks(&mut stage);
        let original = d
            .create_compute_pipelines(cache, &[base.push_next(&mut feedback)], None)
            .unwrap()[0];
        assert_eq!(first.flags.as_raw(), Report::VALID.as_raw());
        assert_ne!(first.duration, u64::MAX);
        assert!(stage[0].flags.is_empty());
        let stored = Arc::downgrade(&kernel(original).program);
        let data = 9u32.to_ne_bytes();
        let map = [vk::SpecializationMapEntry::default().constant_id(3).size(4)];
        let spec = vk::SpecializationInfo::default()
            .data(&data)
            .map_entries(&map);
        let miss = base.stage(base.stage.specialization_info(&spec));
        for early in [false, true] {
            let mut main = [poison(); 3];
            let mut per_stage = [poison(); 3];
            let mut links = [vk::PipelineCreationFeedbackCreateInfo::default(); 3];
            for ((link, m), s) in links.iter_mut().zip(&mut main).zip(&mut per_stage) {
                *link = (*link)
                    .pipeline_creation_feedback(m)
                    .pipeline_stage_creation_feedbacks(std::slice::from_mut(s));
            }
            let [a, b, c] = &mut links;
            let second = if early {
                fail | Flags::EARLY_RETURN_ON_FAILURE
            } else {
                fail
            };
            let batch = [
                base.layout(expanded).flags(fail).push_next(a),
                miss.flags(second).push_next(b),
                base.flags(fail).push_next(c),
            ];
            let (created, result) = d.create_compute_pipelines(cache, &batch, None).unwrap_err();
            assert_eq!(result, vk::Result::PIPELINE_COMPILE_REQUIRED);
            assert_ne!(created[0], original);
            assert_eq!(created[1], vk::Pipeline::null());
            assert_eq!(created[2].is_null(), early);
            assert_eq!(kernel(created[0]).layout.push, 24);
            assert!(Arc::ptr_eq(
                &kernel(original).program,
                &kernel(created[0]).program
            ));
            for (i, handle) in created.into_iter().enumerate() {
                let expected = if handle.is_null() {
                    Report::empty()
                } else {
                    Report::VALID | Report::APPLICATION_PIPELINE_CACHE_HIT
                };
                assert_eq!(main[i].flags.as_raw(), expected.as_raw());
                assert_ne!(main[i].duration, u64::MAX);
                assert!(per_stage[i].flags.is_empty());
                d.destroy_pipeline(handle, None);
            }
        }
        let (_, error) = d
            .create_compute_pipelines(cache, &[base.layout(short).flags(fail)], None)
            .unwrap_err();
        assert_eq!(error, INVALID);
        let changed = d.create_compute_pipelines(cache, &[miss], None).unwrap()[0];
        assert!(!Arc::ptr_eq(
            &kernel(original).program,
            &kernel(changed).program
        ));
        d.destroy_pipeline(changed, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_cache(cache, None);
        assert!(stored.upgrade().is_some());
        d.destroy_pipeline(original, None);
        assert!(stored.upgrade().is_none());
        for l in [short, expanded, enough] {
            d.destroy_pipeline_layout(l, None);
        }
        d.destroy_device(None);
    }
}

#[test]
fn controls_require_a_feature_and_internal_reuse_is_not_an_application_hit() {
    unsafe {
        let d = host(false, false);
        let foreign = host(true, false);
        let other = foreign
            .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            .unwrap();
        let module = shader(&d, SHADER);
        let layout = layout(&d, false, 12);
        let base = info(module, layout);
        let cache = vk::PipelineCache::null();
        for flag in [
            Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            Flags::EARLY_RETURN_ON_FAILURE,
        ] {
            let (handles, e) = d
                .create_compute_pipelines(cache, &[base.flags(flag)], None)
                .unwrap_err();
            assert_eq!(handles, [vk::Pipeline::null()]);
            assert_eq!(e, UNSUPPORTED);
        }
        let (p, e) = d
            .create_compute_pipelines(other, &[base], None)
            .unwrap_err();
        assert_eq!(p, [vk::Pipeline::null()]);
        assert_eq!(e, INVALID);
        let mut main = poison();
        let mut link =
            vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut main);
        let p = d
            .create_compute_pipelines(cache, &[base, base.push_next(&mut link)], None)
            .unwrap();
        assert!(Arc::ptr_eq(&kernel(p[0]).program, &kernel(p[1]).program));
        assert_eq!(main.flags.as_raw(), Report::VALID.as_raw());
        for h in p {
            d.destroy_pipeline(h, None);
        }
        foreign.destroy_pipeline_cache(other, None);
        foreign.destroy_device(None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(module, None);
        d.destroy_device(None);
    }
}

#[test]
fn large_graphics_modules_obey_the_selected_frontend_limit() {
    // Module construction copies the words. Compilation and opcode validation
    // take place later, when the caller supplies a pipeline stage.
    let mut words = vec![0x0001_0000u32; 65537];
    words[..5].copy_from_slice(&[0x0723_0203, 0x0001_0000, 0, 1, 0]);
    for (fast, limit) in [(false, 32768), (true, 65536)] {
        let d = fixture(false, false, |logical, _| logical.vk_fast = fast);
        // SAFETY: the data and host device live through creation and cleanup.
        unsafe {
            let make = |n| {
                d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words[..n]),
                    None,
                )
            };
            let module = make(limit).unwrap();
            assert!(make(limit + 1).is_err());
            d.destroy_shader_module(module, None);
            d.destroy_device(None);
        }
    }
}
