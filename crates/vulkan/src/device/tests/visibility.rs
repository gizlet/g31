//! A memory-model dependency on each record's atomic flag. Use the same
//! command sequence with the G31 recorder and an independent software ICD.
use super::*;
use vk::{AccessFlags as Access, BufferUsageFlags as Usage, PipelineStageFlags as Stage};
mod barrier;
mod storage;
use storage::Storage;

pub(super) const LOCAL: u32 = 7;
pub(super) const PARAMS: [u32; 3] = [0xffff_fffb, 0x1234_5678, 0xffff_ffc7];
#[derive(Clone, Copy)]
pub(super) enum Variant {
    Optimized,
    Unoptimized,
    ExplicitBarrier,
}
use Variant::*;
pub(super) const CASES: [(u32, Variant); 3] =
    [(1, Optimized), (19, Unoptimized), (29, ExplicitBarrier)];
pub(super) const GUARD: u32 = 0xc36a_9425;
const TEST: &str = "device::tests::visibility::software_visibility_reference";

fn module(producer: bool, device_scope: bool, variant: Variant) -> &'static [u8] {
    macro_rules! source {
        ($name:literal) => {
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/visibility-",
                $name,
                ".spv"
            ))
        };
    }
    match (producer, device_scope, variant) {
        (true, true, Optimized) => source!("producer"),
        (false, true, Optimized) => source!("consumer"),
        (true, false, Optimized) => source!("producer-family"),
        (false, false, Optimized) => source!("consumer-family"),
        (true, true, Unoptimized) => source!("producer-raw"),
        (false, true, Unoptimized) => source!("consumer-raw"),
        (true, false, Unoptimized) => source!("producer-family-raw"),
        (false, false, Unoptimized) => source!("consumer-family-raw"),
        (true, true, ExplicitBarrier) => source!("producer-barrier"),
        (false, true, ExplicitBarrier) => source!("consumer-barrier"),
        (true, false, ExplicitBarrier) => source!("producer-family-barrier"),
        (false, false, ExplicitBarrier) => source!("consumer-family-barrier"),
    }
}

fn pipeline(d: &ash::Device, layout: vk::PipelineLayout, source: &[u8]) -> vk::Pipeline {
    let code: Vec<_> = source
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    unsafe {
        let s = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .module(s)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(stage);
        let p = d
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .unwrap()[0];
        d.destroy_shader_module(s, None);
        p
    }
}

pub(super) fn exercise(
    d: &ash::Device,
    coherent: u32,
    alignment: u64,
    device_scope: bool,
    sync2: bool,
    recorder: bool,
) {
    for (groups, variant) in CASES {
        let size = u64::from(groups * LOCAL) * 16;
        let offset = 64u64.next_multiple_of(alignment);
        let out = 96;
        let storage = Storage::new(
            d,
            coherent,
            offset,
            size,
            Usage::STORAGE_BUFFER | Usage::TRANSFER_SRC,
        );
        let readback = Storage::new(d, coherent, out, size, Usage::TRANSFER_DST);
        let mut initial = vec![[GUARD; 4]; (groups * LOCAL) as usize];
        for (x, record) in initial.iter_mut().enumerate() {
            record[1] = (x as u32).wrapping_mul(0x1f37_0003).wrapping_add(71);
        }
        storage.initialize(&initial);
        readback.initialize(&[]);
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let point = vk::PipelineBindPoint::COMPUTE;
        // SAFETY: every resource survives the fence wait and verification.
        unsafe {
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(compute)];
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                    None,
                )
                .unwrap();
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(compute)
                .size(12)];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[schema])
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap();
            let [produce, consume] =
                [true, false].map(|p| pipeline(d, layout, module(p, device_scope, variant)));
            let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&sizes)
                        .max_sets(1),
                    None,
                )
                .unwrap();
            let sets = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[schema]),
                )
                .unwrap();
            let descriptor = [vk::DescriptorBufferInfo::default()
                .buffer(storage.buffer)
                .offset(offset)
                .range(size)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .descriptor_type(ty)
                    .buffer_info(&descriptor)],
                &[],
            );
            let commands = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(commands)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[]);
            d.cmd_bind_pipeline(cmd, point, produce);
            let mut payload = PARAMS.map(u32::to_ne_bytes);
            d.cmd_push_constants(cmd, layout, compute, 0, payload.as_flattened());
            payload.fill([0xcc; 4]);
            std::hint::black_box(payload);
            d.cmd_dispatch(cmd, groups, 1, 1);
            barrier::flags(d, cmd, &storage, sync2);
            d.cmd_bind_pipeline(cmd, point, consume);
            d.cmd_dispatch(cmd, groups, 1, 1);
            barrier::readback(d, cmd, &storage, &readback, sync2);
            d.end_command_buffer(cmd).unwrap();
            let fence = d.create_fence(&Default::default(), None).unwrap();
            let queue = d.get_device_queue(0, 0);
            if sync2 {
                let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(
                    queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&info)],
                    fence,
                )
                .unwrap();
            } else {
                d.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    fence,
                )
                .unwrap();
            }
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            if !recorder {
                for (x, row) in initial.iter_mut().enumerate() {
                    let value = (x as u32).wrapping_mul(PARAMS[0]).wrapping_add(PARAMS[1]);
                    let ticket = row[1].wrapping_add(PARAMS[2]);
                    *row = [value, ticket, value, ticket];
                }
                storage.verify(&initial);
                readback.verify(&initial);
            }
            d.destroy_fence(fence, None);
            d.destroy_command_pool(commands, None);
            d.destroy_descriptor_pool(pool, None);
            for p in [produce, consume] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(schema, None);
        }
    }
}

fn with_modes(mut test: impl FnMut(bool, bool, &vk::DeviceCreateInfo<'_>)) {
    let q = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    for scope in [false, true] {
        for sync2 in [false, true] {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(sync2 && !scope)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(scope);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(sync2);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .push_next(&mut f12)
                .push_next(&mut f13);
            test(scope, sync2, &info);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "submits real release and acquire dispatches on an explicitly selected G31"]
fn hardware_visibility_reference() {
    let p = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    with_modes(|scope, sync2, info| unsafe {
        let mut device = vk::Device::null();
        assert_eq!(
            open(handle, info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        exercise(&d, 1, 4, scope, sync2, false);
        if sync2 && !scope {
            address::vulkan(&d, 1, false);
        }
        d.destroy_device(None);
        eprintln!(
            "hardware device_scope={scope} sync2={sync2} data, atomic return and transfer guards verified"
        );
    });
}

#[test]
#[ignore = "requires Lavapipe with the Khronos validation layer"]
fn software_visibility_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut features = vk::PhysicalDeviceVulkan12Features::default();
        instance.get_physical_device_features2(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut features),
        );
        assert_eq!(
            (
                features.vulkan_memory_model,
                features.vulkan_memory_model_device_scope
            ),
            (1, 1)
        );
        let props = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = props.memory_types[..props.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        let alignment = instance
            .get_physical_device_properties(p)
            .limits
            .min_storage_buffer_offset_alignment;
        with_modes(|scope, sync2, info| {
            let d = instance.create_device(p, info, None).unwrap();
            exercise(&d, coherent, alignment, scope, sync2, false);
            if sync2 && !scope {
                address::vulkan(&d, coherent, false);
                eprintln!("software Vulkan memory model and physical pointers verified");
            }
            d.destroy_device(None);
            eprintln!(
                "software {name}, device_scope={scope} sync2={sync2} data, atomic return and transfer guards verified"
            );
        });
    })
}
