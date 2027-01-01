//! Compare the maintenance4 PFNs with pre-bind and post-bind queries.
//! No VkDeviceMemory allocation request reaches a native driver.
use super::*;
use std::mem::MaybeUninit;
use vk::{BufferUsageFlags as B, Format as F, ImageUsageFlags as U, SampleCountFlags as S};

fn fixture(limit: u64, maintenance: bool, sampling: bool) -> ash::Device {
    // SAFETY: this test logical device has no render file or physical device.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), false, false);
        logical.maintenance4 = maintenance;
        logical.sampled = sampling;
        logical.etc2 = sampling;
        logical.astc = sampling;
        logical.max_buffer_size = limit;
        let d = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |n| proc_addr(d, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            d,
        )
    }
}
fn image_info(f: F, w: u32, h: u32) -> vk::ImageCreateInfo<'static> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .samples(S::TYPE_1)
        .format(f)
        .usage(U::TRANSFER_DST | U::TRANSFER_SRC)
}
fn tuple(r: vk::MemoryRequirements) -> (u64, u64, u32) {
    (r.size, r.alignment, r.memory_type_bits)
}
fn query(call: impl FnOnce(&mut vk::MemoryRequirements2<'_>)) -> (u64, u64, u32) {
    let mut dedicated = vk::MemoryDedicatedRequirements::default()
        .prefers_dedicated_allocation(true)
        .requires_dedicated_allocation(true);
    let mut out = vk::MemoryRequirements2::default()
        .memory_requirements(
            vk::MemoryRequirements::default()
                .size(u64::MAX)
                .alignment(1)
                .memory_type_bits(u32::MAX),
        )
        .push_next(&mut dedicated);
    let link = out.p_next;
    call(&mut out);
    assert_eq!(link, out.p_next);
    assert!(out.s_type == vk::StructureType::MEMORY_REQUIREMENTS_2);
    let got = tuple(out.memory_requirements);
    assert!(
        dedicated.s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS
            && dedicated.p_next.is_null()
    );
    assert_eq!(
        (
            dedicated.prefers_dedicated_allocation,
            dedicated.requires_dedicated_allocation
        ),
        (0, 0)
    );
    got
}

#[test]
fn buffer_queries_match_creation_at_the_byte_limit_and_nonzero_binding_offset() {
    for enabled in [false, true] {
        let api = fixture(65, enabled, false);
        let base = vk::BufferCreateInfo::default().usage(B::STORAGE_BUFFER | B::TRANSFER_SRC);
        unsafe {
            for n in [1, 2, 3, 4, 5, 63, 64, 65] {
                let create = base.size(n);
                let ask = vk::DeviceBufferMemoryRequirements::default().create_info(&create);
                let expected = query(|r| api.get_device_buffer_memory_requirements(&ask, r));
                assert_eq!(expected, (n, 4, 1));
                let b = api.create_buffer(&create, None).unwrap();
                let object = vk::BufferMemoryRequirementsInfo2::default().buffer(b);
                assert_eq!(
                    expected,
                    query(|r| api.get_buffer_memory_requirements2(&object, r))
                );
                let mem = memory::fixture(n + 4);
                assert!(api.bind_buffer_memory(b, mem, 1).is_err());
                api.bind_buffer_memory(b, mem, 4).unwrap();
                assert!(api.bind_buffer_memory(b, mem, 0).is_err());
                assert_eq!(expected, tuple(api.get_buffer_memory_requirements(b)));
                api.destroy_buffer(b, None);
                api.free_memory(mem, None);
            }
            for bad in [
                base,
                base.size(66),
                base.size(u64::MAX),
                base.size(8).usage(B::empty()),
                base.size(8).flags(vk::BufferCreateFlags::SPARSE_BINDING),
                base.size(8).sharing_mode(vk::SharingMode::CONCURRENT),
            ] {
                let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bad);
                assert_eq!(
                    query(|r| api.get_device_buffer_memory_requirements(&info, r)),
                    (0, 0, 0)
                );
                assert!(api.create_buffer(&bad, None).is_err());
            }
            api.destroy_device(None);
        }
    }
}

#[test]
fn image_format_list_is_copied_at_creation_and_checked_before_query_or_bind() {
    let api = fixture(65536, true, true);
    let color = F::R8G8B8A8_UNORM;
    let base = image_info(color, 17, 3).usage(U::COLOR_ATTACHMENT);
    unsafe {
        for count in [0, 1] {
            let mut formats = [color];
            let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats[..count]);
            let create = base.push_next(&mut list);
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&create);
            assert_eq!(
                query(|r| api.get_device_image_memory_requirements(&info, r)),
                (384, 64, 1)
            );
            let img = api.create_image(&create, None).unwrap();
            // No pointer to the VkImageCreateInfo chain may survive creation.
            formats.fill(F::UNDEFINED);
            let mem = memory::fixture(448);
            api.bind_image_memory(img, mem, 64).unwrap();
            let binding = img
                .get()
                .unwrap()
                .binding(api.handle(), U::COLOR_ATTACHMENT)
                .unwrap();
            assert!(binding.view_format == (count == 1).then_some(color));
            api.destroy_image(img, None);
            api.free_memory(mem, None);
        }
        let mut wrong = vk::ImageFormatListCreateInfo::default().view_formats(&[F::B8G8R8A8_UNORM]);
        let mut many = vk::ImageFormatListCreateInfo::default()
            .view_formats(&[F::R8G8B8A8_UNORM, F::R8G8B8A8_UNORM]);
        let mut null = vk::ImageFormatListCreateInfo {
            view_format_count: 1,
            ..Default::default()
        };
        let mut empty = vk::ImageFormatListCreateInfo::default();
        let mut duplicate = vk::ImageFormatListCreateInfo::default();
        let mut cycle = vk::ImageFormatListCreateInfo::default();
        cycle.p_next = ptr::from_ref(&cycle).cast();
        for bad in [
            base.push_next(&mut wrong),
            base.push_next(&mut many),
            base.push_next(&mut null),
            base.push_next(&mut empty).push_next(&mut duplicate),
            vk::ImageCreateInfo {
                p_next: ptr::from_ref(&cycle).cast(),
                ..base
            },
        ] {
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&bad);
            assert_eq!(
                query(|r| api.get_device_image_memory_requirements(&info, r)),
                (0, 0, 0)
            );
            assert!(api.create_image(&bad, None).is_err());
        }
        api.destroy_device(None);
    }
}

#[test]
fn image_sizes_follow_each_padded_row_and_sample_including_the_smallest_block_mips() {
    let api = fixture(65536, true, true);
    let rgba = F::R8G8B8A8_UNORM;
    let color = image_info(rgba, 17, 3).usage(U::COLOR_ATTACHMENT);
    let astc = image_info(F::ASTC_5X4_UNORM_BLOCK, 47, 19)
        .usage(U::SAMPLED)
        .mip_levels(6);
    unsafe {
        for (create, bytes) in [
            (image_info(rgba, 16, 3), 192),
            (image_info(rgba, 17, 3), 384),
            (image_info(rgba, 17, 4), 512),
            (color.tiling(vk::ImageTiling::LINEAR), 384),
            (color.samples(S::TYPE_4), 1536),
            (image_info(F::B8G8R8A8_SRGB, 17, 3).mip_levels(5), 640),
            (image_info(F::EAC_R11_SNORM_BLOCK, 33, 5).mip_levels(6), 576),
            (astc, 1600),
        ] {
            for aspect in [vk::ImageAspectFlags::empty(), vk::ImageAspectFlags::COLOR] {
                let info = vk::DeviceImageMemoryRequirements::default()
                    .create_info(&create)
                    .plane_aspect(aspect);
                let expected = query(|r| api.get_device_image_memory_requirements(&info, r));
                assert_eq!(
                    expected,
                    (bytes, 64, 1),
                    "format {}",
                    create.format.as_raw()
                );
                let image = api.create_image(&create, None).unwrap();
                let object = vk::ImageMemoryRequirementsInfo2::default().image(image);
                assert_eq!(
                    expected,
                    query(|r| api.get_image_memory_requirements2(&object, r))
                );
                let mem = memory::fixture(bytes + 64);
                assert!(api.bind_image_memory(image, mem, 128).is_err());
                api.bind_image_memory(image, mem, 64).unwrap();
                assert_eq!(expected, tuple(api.get_image_memory_requirements(image)));
                api.destroy_image(image, None);
                api.free_memory(mem, None);
            }
        }
        for bad in [
            color.mip_levels(0),
            color.mip_levels(6),
            color.samples(S::TYPE_4).mip_levels(2),
            color.samples(S::TYPE_2),
            color.flags(vk::ImageCreateFlags::DISJOINT),
            image_info(rgba, 0, 2),
            image_info(rgba, u32::MAX, 2),
            image_info(rgba, 128, 129),
            astc.usage(U::COLOR_ATTACHMENT),
        ] {
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&bad);
            assert_eq!(
                query(|r| api.get_device_image_memory_requirements(&info, r)),
                (0, 0, 0)
            );
            assert!(api.create_image(&bad, None).is_err());
        }
        api.destroy_device(None);
        let disabled = fixture(65536, true, false);
        let ask = vk::DeviceImageMemoryRequirements::default().create_info(&astc);
        assert_eq!(
            query(|r| disabled.get_device_image_memory_requirements(&ask, r)),
            (0, 0, 0)
        );
        assert!(disabled.create_image(&astc, None).is_err());
        disabled.destroy_device(None);
    }
}

#[test]
fn pfn_writes_uninitialized_payloads_through_unknown_output_nodes_and_bounds_bad_chains() {
    let api = fixture(4096, true, false);
    let create = vk::BufferCreateInfo::default()
        .usage(B::TRANSFER_SRC)
        .size(17);
    let info = vk::DeviceBufferMemoryRequirements::default().create_info(&create);
    let f = api.fp_v1_3().get_device_buffer_memory_requirements;
    // SAFETY: model a C caller initializing just the two header fields.
    // All payloads inspected below must have been written by the PFN.
    unsafe {
        let mut output = MaybeUninit::<vk::MemoryRequirements2>::uninit();
        let out = output.as_mut_ptr();
        let mut dedicated = MaybeUninit::<vk::MemoryDedicatedRequirements>::uninit();
        let extension = dedicated.as_mut_ptr();
        ptr::addr_of_mut!((*extension).s_type)
            .write(vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS);
        ptr::addr_of_mut!((*extension).p_next).write(ptr::null_mut());
        let mut unknown = vk::BaseOutStructure {
            s_type: vk::StructureType::from_raw(i32::MAX - 1),
            p_next: extension.cast(),
            ..Default::default()
        };
        ptr::addr_of_mut!((*out).s_type).write(vk::StructureType::MEMORY_REQUIREMENTS_2);
        ptr::addr_of_mut!((*out).p_next).write(ptr::from_mut(&mut unknown).cast());
        f(api.handle(), &info, out);
        let mut out = output.assume_init();
        let dedicated = dedicated.assume_init();
        assert_eq!(tuple(out.memory_requirements), (17, 4, 1));
        assert_eq!(out.p_next, ptr::from_mut(&mut unknown).cast());
        assert_eq!(unknown.p_next, extension.cast());
        assert_eq!(dedicated.prefers_dedicated_allocation, 0);
        assert_eq!(dedicated.requires_dedicated_allocation, 0);
        // A malformed circular list must remain bounded, not recurse.
        unknown.p_next = ptr::from_mut(&mut unknown);
        out.p_next = ptr::from_mut(&mut unknown).cast();
        f(api.handle(), &info, &mut out);
        assert_eq!(tuple(out.memory_requirements), (17, 4, 1));
        out.p_next = ptr::null_mut();
        out.memory_requirements.size = 1234;
        let wrong = vk::DeviceBufferMemoryRequirements {
            s_type: vk::StructureType::BUFFER_CREATE_INFO,
            ..info
        };
        let linked = vk::DeviceBufferMemoryRequirements {
            p_next: ptr::from_ref(&unknown).cast(),
            ..info
        };
        for p in [ptr::null(), ptr::from_ref(&wrong)] {
            f(api.handle(), p, &mut out);
            assert_eq!(out.memory_requirements.size, 1234);
        }
        // Structures that the driver does not know change nothing.
        f(api.handle(), &linked, &mut out);
        assert_eq!(out.memory_requirements.size, 17);
        out.memory_requirements.size = 1234;
        out.s_type = vk::StructureType::DEVICE_BUFFER_MEMORY_REQUIREMENTS;
        f(api.handle(), &info, &mut out);
        assert_eq!(out.memory_requirements.size, 1234);
        f(api.handle(), &info, ptr::null_mut());
        let missing = vk::DeviceImageMemoryRequirements::default();
        assert_eq!(
            query(|r| api.get_device_image_memory_requirements(&missing, r)),
            (0, 0, 0)
        );
        api.destroy_device(None);
    }
}

#[test]
fn sparse_queries_return_zero_without_reading_count_or_writing_any_array_element() {
    let api = fixture(4096, true, true);
    let input = image_info(F::B8G8R8A8_UNORM, 16, 8);
    let ask = vk::DeviceImageMemoryRequirements::default().create_info(&input);
    unsafe {
        assert_eq!(api.get_device_image_sparse_memory_requirements_len(&ask), 0);
        let f = api.fp_v1_3().get_device_image_sparse_memory_requirements;
        let mut one = vk::SparseImageMemoryRequirements2::default();
        one.memory_requirements.image_mip_tail_size = u64::MAX;
        let mut count = 1;
        f(api.handle(), &ask, &mut count, &mut one);
        assert_eq!(count, 0);
        assert_eq!(one.memory_requirements.image_mip_tail_size, u64::MAX);
        f(api.handle(), &ask, ptr::null_mut(), ptr::null_mut());
        let f = api.fp_v1_0().get_image_sparse_memory_requirements;
        count = 1;
        let mut one = one.memory_requirements;
        f(api.handle(), vk::Image::null(), &mut count, &mut one);
        assert_eq!((count, one.image_mip_tail_size), (0, u64::MAX));
        assert!(
            proc_addr(
                api.handle(),
                c"vkGetDeviceBufferMemoryRequirementsKHR".as_ptr()
            )
            .is_none()
        );
        api.destroy_device(None);
    }
}

#[test]
fn every_command_of_the_first_version_is_there() {
    let api = fixture(4096, false, true);
    let mut missing = Vec::new();
    let _ = ash::DeviceFnV1_0::load(|name| {
        // SAFETY: a live device and a name that ends.
        let command = unsafe { proc_addr(api.handle(), name.as_ptr()) };
        if command.is_none() {
            missing.push(name.to_owned());
        }
        command.map_or(ptr::null(), |p| p as *const c_void)
    });
    assert!(missing.is_empty(), "{missing:?}");
    // SAFETY: nothing else belongs to the device.
    unsafe {
        let memory = memory::fixture(12_345);
        assert_eq!(api.get_device_memory_commitment(memory), 12_345);
        api.free_memory(memory, None);
        api.destroy_device(None);
    }
}

/// Layers and applications can chain structures of extensions that this driver does not
/// know. Vulkan asks to skip them.
#[test]
fn objects_skip_chained_structures_of_others() {
    let api = fixture(1 << 20, false, true);
    let other = vk::BaseInStructure {
        s_type: vk::StructureType::from_raw(i32::MAX - 1),
        ..Default::default()
    };
    let p_next = ptr::from_ref(&other).cast();
    // SAFETY: every object is destroyed once, and the chain outlives the calls.
    unsafe {
        let info = vk::BufferCreateInfo {
            p_next,
            ..vk::BufferCreateInfo::default()
                .size(16)
                .usage(B::TRANSFER_SRC)
        };
        let buffer = api.create_buffer(&info, None).unwrap();
        api.destroy_buffer(buffer, None);
        let info = vk::ImageCreateInfo {
            p_next,
            ..image_info(F::R8G8B8A8_UNORM, 8, 8).usage(U::SAMPLED)
        };
        let image = api.create_image(&info, None).unwrap();
        api.destroy_image(image, None);
        let info = vk::SamplerCreateInfo {
            p_next,
            ..Default::default()
        };
        let sampler = api.create_sampler(&info, None).unwrap();
        api.destroy_sampler(sampler, None);
        let info = vk::FenceCreateInfo {
            p_next,
            ..Default::default()
        };
        let fence = api.create_fence(&info, None).unwrap();
        api.destroy_fence(fence, None);
        let info = vk::SemaphoreCreateInfo {
            p_next,
            ..Default::default()
        };
        let semaphore = api.create_semaphore(&info, None).unwrap();
        api.destroy_semaphore(semaphore, None);
        let info = vk::EventCreateInfo {
            p_next,
            ..Default::default()
        };
        let event = api.create_event(&info, None).unwrap();
        api.destroy_event(event, None);
        let info = vk::PipelineLayoutCreateInfo {
            p_next,
            ..Default::default()
        };
        let layout = api.create_pipeline_layout(&info, None).unwrap();
        api.destroy_pipeline_layout(layout, None);
        let info = vk::CommandPoolCreateInfo {
            p_next,
            ..Default::default()
        };
        let pool = api.create_command_pool(&info, None).unwrap();
        api.destroy_command_pool(pool, None);
        api.destroy_device(None);
    }
}
