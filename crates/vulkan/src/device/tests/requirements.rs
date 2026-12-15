//! Shared by the system-loader recorder and the Vulkan 1.3 software
//! reference. Compare each implementation with its own post-create values.
use ash::vk;

fn requirements(call: impl FnOnce(&mut vk::MemoryRequirements2<'_>)) -> (u64, u64, u32, u32, u32) {
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut out = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    call(&mut out);
    let m = out.memory_requirements;
    assert!(m.size > 0 && m.alignment.is_power_of_two() && m.memory_type_bits != 0);
    (
        m.size,
        m.alignment,
        m.memory_type_bits,
        dedicated.prefers_dedicated_allocation,
        dedicated.requires_dedicated_allocation,
    )
}

pub(super) fn exercise(d: &ash::Device) {
    let create = vk::BufferCreateInfo::default()
        .size(257)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
    // SAFETY: both fixtures provide a live device and Vulkan 1.3 PFNs.
    // No resources are bound or submitted and no input survives this call.
    unsafe {
        let query = vk::DeviceBufferMemoryRequirements::default().create_info(&create);
        let before = requirements(|out| d.get_device_buffer_memory_requirements(&query, out));
        assert!((create.size..=create.size.next_multiple_of(before.1)).contains(&before.0));
        let buffer = d.create_buffer(&create, None).unwrap();
        let info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        let after = requirements(|out| d.get_buffer_memory_requirements2(&info, out));
        d.destroy_buffer(buffer, None);
        assert_eq!(before, after);
        for (samples, mips) in [
            (vk::SampleCountFlags::TYPE_1, 4),
            (vk::SampleCountFlags::TYPE_4, 1),
        ] {
            let create = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: 8,
                    height: 8,
                    depth: 1,
                })
                .mip_levels(mips)
                .array_layers(1)
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let query = vk::DeviceImageMemoryRequirements::default().create_info(&create);
            let before = requirements(|out| d.get_device_image_memory_requirements(&query, out));
            assert_eq!(d.get_device_image_sparse_memory_requirements_len(&query), 0);
            let image = d.create_image(&create, None).unwrap();
            let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
            let after = requirements(|out| d.get_image_memory_requirements2(&info, out));
            d.destroy_image(image, None);
            assert_eq!(before, after);
        }
    }
}
