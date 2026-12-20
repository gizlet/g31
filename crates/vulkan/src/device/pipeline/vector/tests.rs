//! Exercise the ICD's real parser, pipeline, descriptor, grid and command
//! paths with recorder allocations only. Nothing submits to a render node.
use super::*;
use vk::{DescriptorType as D, ImageLayout as L, ImageUsageFlags as U, PipelineStageFlags as S};
const ROWS: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vector/rows.spv");
const EXCHANGE: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vector/exchange.spv");
fn entry(binding: u32, ty: D) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}
#[test]
fn replay_retains_two_axes_dynamic_uniform_and_general_image() {
    let d = creation::tests::fixture(true, true, |l, _| l.vk_fast = true);
    // SAFETY: fixture-owned handles and complete borrowed arrays. All
    // replay snapshots are released before the device is destroyed.
    unsafe {
        let schemas = [
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&[entry(5, D::STORAGE_IMAGE), entry(3, D::STORAGE_BUFFER)]),
                None,
            )
            .unwrap(),
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&[entry(2, D::UNIFORM_BUFFER_DYNAMIC)]),
                None,
            )
            .unwrap(),
        ];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&schemas),
                None,
            )
            .unwrap();
        let sizes = [
            D::STORAGE_BUFFER,
            D::STORAGE_IMAGE,
            D::UNIFORM_BUFFER_DYNAMIC,
        ]
        .map(|ty| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1));
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(2),
                None,
            )
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&schemas),
            )
            .unwrap();
        let pipelines = [ROWS, EXCHANGE].map(|bytes| {
            let shader = creation::tests::shader(&d, bytes);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .module(shader)
                .name(c"main")
                .stage(vk::ShaderStageFlags::COMPUTE);
            let p = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(stage)],
                    None,
                )
                .unwrap()[0];
            d.destroy_shader_module(shader, None);
            p
        });
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default().size(2048).usage(
                    vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                ),
                None,
            )
            .unwrap();
        let memory = memory::fixture(4096);
        d.bind_buffer_memory(buffer, memory, 0).unwrap();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 12,
                height: 6,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(U::STORAGE | U::SAMPLED);
        for bad in [
            info.format(vk::Format::B8G8R8A8_UNORM),
            info.samples(vk::SampleCountFlags::TYPE_4),
            info.tiling(vk::ImageTiling::LINEAR),
            info.mip_levels(2),
            info.usage(U::STORAGE | U::COLOR_ATTACHMENT),
        ] {
            assert!(d.create_image(&bad, None).is_err());
        }
        let image = d.create_image(&info, None).unwrap();
        let backing = memory::fixture(4096);
        d.bind_image_memory(image, backing, 64).unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(info.format)
                    .subresource_range(range),
                None,
            )
            .unwrap();
        let update = |bytes, layout| {
            let ssbo = [vk::DescriptorBufferInfo {
                buffer,
                offset: 256,
                range: bytes,
            }];
            let ubo = [vk::DescriptorBufferInfo {
                buffer,
                offset: 32,
                range: 16,
            }];
            let dst = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout)];
            d.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[0])
                        .dst_binding(3)
                        .descriptor_type(D::STORAGE_BUFFER)
                        .buffer_info(&ssbo),
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[0])
                        .dst_binding(5)
                        .descriptor_type(D::STORAGE_IMAGE)
                        .image_info(&dst),
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[1])
                        .dst_binding(2)
                        .descriptor_type(D::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(&ubo),
                ],
                &[],
            );
        };
        let commands = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let record = |groups_y, transition| {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            if transition {
                let barrier = vk::ImageMemoryBarrier::default()
                    .old_layout(L::UNDEFINED)
                    .new_layout(L::GENERAL)
                    .image(image)
                    .subresource_range(range)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                d.cmd_pipeline_barrier(
                    cmd,
                    S::TOP_OF_PIPE,
                    S::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &sets,
                &[64],
            );
            for pipe in pipelines {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_dispatch(cmd, 3, groups_y, 1);
            }
            d.end_command_buffer(cmd)
        };
        let inspect = || queue::inspect_dispatches(&cmd.get().unwrap().stream);
        update(1152, L::GENERAL);
        record(3, true).unwrap();
        let pair = inspect().unwrap();
        assert_eq!(pair.len(), 2);
        assert_eq!(
            pair[0]
                .reads
                .iter()
                .map(|(_, v)| v.offset)
                .collect::<Vec<_>>(),
            [96, 100, 104, 108]
        );
        assert!(pair[0].storage_image.is_none());
        assert!(pair[1].reads.is_empty());
        let output = pair[1].storage_image.as_ref().unwrap();
        assert_eq!((output.backing.offset, output.stride), (64, 64));
        assert!(output.sample_in_place());
        // Static sampled uploads still use the texture cache. A storage
        // image keeps its own BO and pitched rows across generations.
        let static_image = d.create_image(&info.usage(U::SAMPLED), None).unwrap();
        let static_mem = memory::fixture(4096);
        d.bind_image_memory(static_image, static_mem, 128).unwrap();
        assert!(
            !static_image
                .get()
                .unwrap()
                .binding(d.handle(), U::SAMPLED)
                .unwrap()
                .sample_in_place()
        );
        d.destroy_image(static_image, None);
        d.free_memory(static_mem, None);
        for call in &pair {
            assert_eq!((call.groups_x, call.groups_y, call.offset()), (3, 3, 256));
        }
        update(1151, L::GENERAL);
        assert!(inspect().is_err());
        assert!(record(3, true).is_err());
        update(1152, L::SHADER_READ_ONLY_OPTIMAL);
        assert!(record(3, true).is_err());
        update(1152, L::GENERAL);
        record(3, false).unwrap();
        assert!(inspect().is_err());
        assert!(record(513, true).is_err());
        record(3, true).unwrap();
        d.destroy_image_view(view, None);
        assert!(inspect().is_err());
        drop(pair);
        d.destroy_command_pool(commands, None);
        for p in pipelines {
            d.destroy_pipeline(p, None);
        }
        d.destroy_image(image, None);
        d.free_memory(backing, None);
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        for schema in schemas {
            d.destroy_descriptor_set_layout(schema, None);
        }
        d.destroy_device(None);
    }
}
