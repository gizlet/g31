use super::*;

#[test]
fn immutable_sampler_after_uniform_buffer_and_late_inline_remain_independent() {
    let mut h = Host::new(true, true);
    let ty = Ty::COMBINED_IMAGE_SAMPLER;
    let stage = Stage::FRAGMENT;
    // SAFETY: the sampler and image remain alive while the set is used.
    // The sampler field of the application write is deliberately left
    // unspecified because this binding has an immutable sampler.
    unsafe {
        let sampler = h
            .api
            .create_sampler(
                &vk::SamplerCreateInfo::default().min_filter(vk::Filter::LINEAR),
                None,
            )
            .unwrap();
        let immutable = [sampler];
        let slots = [
            Binding::default()
                .binding(12)
                .descriptor_type(ty)
                .stage_flags(stage)
                .immutable_samplers(&immutable),
            bind(9, BLOCK, 4).stage_flags(stage),
            bind(2, UBO, 1).stage_flags(stage),
        ];
        let schema = h.layout(&slots, &[FIXED, LATE, FIXED]).unwrap();
        let pipeline = h.pipeline(&[schema]).unwrap();
        let pool = h
            .pool(&[(ty, 1), (UBO, 1), (BLOCK, 4)], Some(1), true)
            .unwrap();
        let set = h.sets(pool, &[schema]).unwrap()[0];

        let format = vk::Format::R8G8B8A8_UNORM;
        let image = h
            .api
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(vk::ImageUsageFlags::SAMPLED),
                None,
            )
            .unwrap();
        let memory = memory::fixture(64);
        h.api.bind_image_memory(image, memory, 0).unwrap();
        let view = h
            .api
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .image(image)
                    .format(format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .unwrap();
        let mut source = std::mem::MaybeUninit::<vk::DescriptorImageInfo>::uninit();
        ptr::addr_of_mut!((*source.as_mut_ptr()).image_view).write(view);
        ptr::addr_of_mut!((*source.as_mut_ptr()).image_layout)
            .write(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let mut write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(12)
            .descriptor_type(ty)
            .descriptor_count(1);
        write.p_image_info = source.as_ptr();
        h.api.update_descriptor_sets(&[write], &[]);
        let recorded = capture(set, &pipeline, 0, &[]).unwrap();
        assert!(recorded.live(&pipeline, 0));
        h.inline(set, 9, 0, &[33; 4]);
        assert_eq!(bytes(&recorded, 9, 0, 4).unwrap(), [33; 4]);
        let resolved = recorded.sampled(&pipeline, 0).unwrap();
        assert!(resolved.settings.min == vk::Filter::LINEAR);
        assert!(recorded.uniform(&pipeline, 0, 2, 0, true).is_err());
        drop(resolved);
        h.api.destroy_descriptor_pool(h.pools.pop().unwrap(), None);
        assert!(recorded.sampled(&pipeline, 0).is_err());
        h.api
            .destroy_pipeline_layout(h.pipelines.pop().unwrap(), None);
        h.api
            .destroy_descriptor_set_layout(h.schemas.pop().unwrap(), None);
        h.api.destroy_image_view(view, None);
        h.api.destroy_image(image, None);
        h.api.free_memory(memory, None);
        h.api.destroy_sampler(sampler, None);
    }
}
