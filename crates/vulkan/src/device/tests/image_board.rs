//! Two small, padded linear images. No host image writes or host substitute
//! buffers in the board test. Only the input and expected bytes are built
//! on the CPU. Both complete buffer allocations are compared after the fence.
const W: usize = 19;
const H: usize = 9;
const A: [u8; 4] = [51, 102, 204, 255];
const B: [u8; 4] = [187, 17, 85, 136];
const SRC_BASE: usize = 64;
const DST_BASE: usize = 128;
const SRC_BYTES: usize = 640;
const DST_BYTES: usize = 2560;
const GUARD: u8 = 0x6d;
const UPLOAD: (usize, usize) = (20, 13); // bytes from binding, texels per row
const READS: [(usize, usize); 2] = [(20, 23), (1152, 25)];

fn pixel(x: usize, y: usize) -> [u8; 4] {
    let (x, y) = (x as u8, y as u8);
    [
        11 + 13 * x,
        17 + 37 * y,
        233 - 11 * x - 2 * y,
        90 + 7 * x + 3 * y,
    ]
}

fn upload() -> [u8; SRC_BYTES] {
    let mut bytes = [0xd7; SRC_BYTES];
    for y in 0..4 {
        for x in 0..9 {
            let at = SRC_BASE + UPLOAD.0 + (y * UPLOAD.1 + x) * 4;
            bytes[at..at + 4].copy_from_slice(&pixel(x, y));
        }
    }
    bytes
}

fn reference() -> [u8; DST_BYTES] {
    // A receives the patterned 9x4 upload at (4,2). B receives a larger
    // rectangle from A, from (2,1) to (5,2), including a border of A.
    // Classify each destination pixel directly in its own coordinates.
    let mut out = [GUARD; DST_BYTES];
    for (image, (offset, row)) in READS.into_iter().enumerate() {
        for y in 0..H {
            for x in 0..W {
                let rgba = match (image, x, y) {
                    (0, 4..=12, 2..=5) => pixel(x - 4, y - 2),
                    (0, _, _) => A,
                    (1, 7..=15, 3..=6) => pixel(x - 7, y - 3),
                    (1, 5..=17, 2..=7) => A,
                    _ => B,
                };
                let at = DST_BASE + offset + 4 * (row * y + x);
                out[at..at + 4].copy_from_slice(&rgba);
            }
        }
    }
    out
}

#[test]
fn image_reference_checks_translation_row_padding_and_guards() {
    let src = upload();
    let dst = reference();
    // Independent absolute byte offsets. These include the nonzero memory
    // binding, bufferOffset and bufferRowLength of the target subresource.
    assert_eq!(&src[84..88], &[11, 17, 233, 90]);
    assert_eq!(&src[272..276], &[115, 128, 139, 155]);
    for (i, &byte) in src.iter().enumerate() {
        if !(0..4).any(|r| (84 + r * 52..120 + r * 52).contains(&i)) {
            assert_eq!(byte, 0xd7, "upload padding {i}");
        }
    }
    assert_eq!(&dst[348..352], &src[84..88]);
    assert_eq!(&dst[656..660], &src[272..276]);
    assert_eq!(&dst[1608..1612], &src[84..88]);
    assert_eq!(&dst[1940..1944], &src[272..276]);
    let mut areas = [[0; 3]; 2];
    for (i, (base, pitch)) in [(148, 92), (1280, 100)].into_iter().enumerate() {
        for y in 0..9 {
            let row = base + pitch * y;
            for p in dst[row..row + 76].as_chunks::<4>().0 {
                let kind = if *p == A {
                    0
                } else if *p == B {
                    1
                } else {
                    2
                };
                areas[i][kind] += 1;
            }
        }
    }
    assert_eq!(areas, [[135, 0, 36], [42, 93, 36]]);
    for (i, &byte) in dst.iter().enumerate() {
        if !(0..9).any(|r| {
            (148 + r * 92..224 + r * 92).contains(&i)
                || (1280 + r * 100..1356 + r * 100).contains(&i)
        }) {
            assert_eq!(byte, GUARD, "readback padding {i}");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "real GPU transfers require G31_DIAGNOSTIC=1 and G31_RENDER_NODE"]
fn hardware_linear_image_transfer_readback() {
    use ash::vk::{
        self, AccessFlags as Access, Handle, ImageLayout as Layout, PipelineStageFlags as Stage,
    };
    use std::{ffi::OsStr, ptr};
    assert_eq!(
        std::env::var_os("G31_DIAGNOSTIC").as_deref(),
        Some(OsStr::new("1"))
    );
    assert!(std::env::var_os("G31_RENDER_NODE").is_some_and(|path| !path.is_empty()));
    let physical = crate::physical::diagnostic().expect("explicit, core-validated Mali-G31 node");
    assert_ne!(
        physical.render.api.header.features & g31_abi::BUFFER_TRANSFER,
        0
    );
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&[1.0])];
    let mut sync = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut sync);
    let mut device = vk::Device::null();
    let input = upload();
    // SAFETY: all handles belong to this real physical device. Both images
    // and both buffers stay bound until the final fence has signalled.
    let (unchanged, actual) = unsafe {
        let create: vk::PFN_vkCreateDevice = super::super::open;
        let resolve: vk::PFN_vkGetDeviceProcAddr = super::super::proc_addr;
        assert_eq!(
            create(handle, &info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        for name in [
            c"vkCreateImage",
            c"vkGetImageMemoryRequirements",
            c"vkBindImageMemory",
            c"vkGetImageSubresourceLayout",
            c"vkCmdClearColorImage",
            c"vkCmdCopyBufferToImage",
            c"vkCmdCopyImage",
            c"vkCmdCopyImageToBuffer",
            c"vkCmdPipelineBarrier2",
            c"vkDestroyImage",
        ] {
            assert!(resolve(device, name.as_ptr()).is_some(), "missing {name:?}");
        }
        let d = ash::Device::load_with(
            |name| resolve(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const _),
            device,
        );
        let q = d.get_device_queue(0, 0);
        assert_ne!(q, vk::Queue::null());
        let allocate = |size| {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size)
                    .memory_type_index(0),
                None,
            )
            .unwrap()
        };
        let map = |mem| {
            d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>()
        };
        let buffer = |usage, base: usize, data: &[u8]| {
            let size = (data.len() - base - 64) as u64;
            let b = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .unwrap();
            let req = d.get_buffer_memory_requirements(b);
            assert_ne!(req.memory_type_bits & 1, 0);
            assert!(
                (base as u64).is_multiple_of(req.alignment)
                    && req.size + base as u64 <= data.len() as u64
            );
            let storage = allocate(data.len() as u64);
            d.bind_buffer_memory(b, storage, base as u64).unwrap();
            ptr::copy_nonoverlapping(data.as_ptr(), map(storage), data.len());
            d.unmap_memory(storage);
            (b, storage)
        };
        let (src, src_storage) = buffer(vk::BufferUsageFlags::TRANSFER_SRC, SRC_BASE, &input);
        let (dst, dst_storage) = buffer(
            vk::BufferUsageFlags::TRANSFER_DST,
            DST_BASE,
            &[GUARD; DST_BYTES],
        );
        let color = vk::ImageAspectFlags::COLOR;
        let extent = |width, height| vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let xy = |x, y| vk::Offset3D { x, y, z: 0 };
        let whole = extent(W as u32, H as u32);
        let image = |multiple| {
            let create = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(whole)
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::LINEAR)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(Layout::UNDEFINED);
            let img = d.create_image(&create, None).unwrap();
            let req = d.get_image_memory_requirements(img);
            assert!(req.alignment.is_power_of_two() && req.memory_type_bits & 1 != 0);
            let base = req.alignment.max(64) * multiple;
            let storage = allocate(base + req.size + 64);
            // A missing image binding offset could otherwise cancel out
            // if the same bug also affected readback. Only touch unbound
            // guard bytes here, never the bytes owned by the image.
            let end = (base + req.size) as usize;
            let raw = map(storage);
            raw.write_bytes(0xbe, base as usize);
            raw.add(end).write_bytes(0xef, 64);
            d.unmap_memory(storage);
            d.bind_image_memory(img, storage, base).unwrap();
            let sub = vk::ImageSubresource::default().aspect_mask(color);
            let view = d.get_image_subresource_layout(img, sub);
            assert_eq!((view.offset, view.row_pitch), (0, 128));
            assert!((8 * 128 + 76..=req.size).contains(&view.size));
            (img, (storage, base as usize, end))
        };
        let (a, ma) = image(1u64);
        let (b, mb) = image(2u64);
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(0),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(color)
            .level_count(1)
            .layer_count(1);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(color)
            .layer_count(1);
        let write = Layout::TRANSFER_DST_OPTIMAL;
        let read = Layout::TRANSFER_SRC_OPTIMAL;
        let transition = |img, old, new, from, to| {
            vk::ImageMemoryBarrier::default()
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(img)
                .subresource_range(range)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(from)
                .dst_access_mask(to)
        };
        let writes = Access::TRANSFER_WRITE;
        let t = Stage::TRANSFER;
        let no_flags = vk::DependencyFlags::empty();
        let memory = |from, to| {
            vk::MemoryBarrier::default()
                .src_access_mask(from)
                .dst_access_mask(to)
        };
        d.cmd_pipeline_barrier(
            cmd,
            Stage::HOST,
            t,
            no_flags,
            &[memory(Access::HOST_WRITE, Access::TRANSFER_READ | writes)],
            &[],
            &[],
        );
        d.cmd_pipeline_barrier(
            cmd,
            Stage::TOP_OF_PIPE,
            t,
            no_flags,
            &[],
            &[],
            &[a, b].map(|img| transition(img, Layout::UNDEFINED, write, Access::empty(), writes)),
        );
        for (img, bytes) in [(a, A), (b, B)] {
            let clear = vk::ClearColorValue {
                float32: bytes.map(|v| f32::from(v) / 255.),
            };
            d.cmd_clear_color_image(cmd, img, write, &clear, &[range]);
        }
        d.cmd_pipeline_barrier(cmd, t, t, no_flags, &[memory(writes, writes)], &[], &[]);
        let region = |(offset, row): (usize, usize), at, size: vk::Extent3D| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset as u64)
                .buffer_row_length(row as u32)
                .buffer_image_height(size.height + 2)
                .image_subresource(layers)
                .image_offset(at)
                .image_extent(size)
        };
        d.cmd_copy_buffer_to_image(
            cmd,
            src,
            a,
            write,
            &[region(UPLOAD, xy(4, 2), extent(9, 4))],
        );
        let readable = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(a)
            .subresource_range(range)
            .old_layout(write)
            .new_layout(read);
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&[readable]),
        );
        let rect = vk::ImageCopy::default()
            .src_subresource(layers)
            .src_offset(xy(2, 1))
            .dst_subresource(layers)
            .dst_offset(xy(5, 2))
            .extent(extent(13, 6));
        d.cmd_copy_image(cmd, a, read, b, write, &[rect]);
        d.cmd_pipeline_barrier(
            cmd,
            t,
            t,
            no_flags,
            &[],
            &[],
            &[transition(b, write, read, writes, Access::TRANSFER_READ)],
        );
        for (image, layout) in [(a, READS[0]), (b, READS[1])] {
            d.cmd_copy_image_to_buffer(cmd, image, read, dst, &[region(layout, xy(0, 0), whole)]);
        }
        d.cmd_pipeline_barrier(
            cmd,
            t,
            Stage::HOST,
            no_flags,
            &[memory(writes, Access::HOST_READ)],
            &[],
            &[],
        );
        d.end_command_buffer(cmd).unwrap();
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        d.queue_submit(
            q,
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        assert!(d.get_fence_status(fence).unwrap());
        let unchanged = map(src_storage).cast::<[u8; SRC_BYTES]>().read();
        d.unmap_memory(src_storage);
        let actual = map(dst_storage).cast::<[u8; DST_BYTES]>().read();
        d.unmap_memory(dst_storage);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        for (img, (mem, start, end)) in [(a, ma), (b, mb)] {
            let raw = map(mem);
            let prefix = std::slice::from_raw_parts(raw, start)
                .iter()
                .all(|&v| v == 0xbe);
            let suffix = raw.add(end).cast::<[u8; 64]>().read();
            d.unmap_memory(mem);
            d.destroy_image(img, None);
            d.free_memory(mem, None);
            assert!(prefix, "overwrote memory before image binding {start}");
            assert_eq!(suffix, [0xef; 64], "overwrote memory after image end {end}");
        }
        for (buf, mem) in [(src, src_storage), (dst, dst_storage)] {
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
        d.destroy_device(None);
        (unchanged, actual)
    };
    assert_eq!(
        unchanged, input,
        "GPU modified upload bytes or source padding"
    );
    for (i, (&byte, expected)) in actual.iter().zip(reference()).enumerate() {
        assert_eq!(byte, expected, "image readback byte {i}");
    }
}
