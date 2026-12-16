//! VK-QUEUE and VK-ASYNC through the Linux loader. Capture at the core
//! boundary. Only the shared-secondary fixture models private BO writes.
use super::*;
use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Fill(u64, u64, u32),
    Update(u64, Vec<u8>),
    Copy(u64, u64, u64, bool),
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn capture(
    _: Token,
    src: Token,
    start: u64,
    dst: Token,
    offset: u64,
    bytes: u64,
    pattern: u32,
    data: *const u8,
) -> Token {
    // SAFETY: the loader fixture's transfer callback owns only pinned
    // Vec allocations from create_bo. Use the exact allocation bounds.
    let fits = |token: Token, at: u64| {
        !token.is_null()
            && at
                .checked_add(bytes)
                .is_some_and(|end| end <= unsafe { (&*token.cast::<Vec<u8>>()).len() } as u64)
    };
    if bytes == 0 || !fits(dst, offset) {
        return ptr::null_mut();
    }
    if jm::active() {
        if !data.is_null()
            || !matches!(pattern, 0 | 3)
            || !src.is_null() && (!fits(src, start) || pattern != 0)
        {
            return ptr::null_mut();
        }
        return unsafe { jm::transfer(src, start, dst, offset, bytes, pattern) };
    }
    if let Some(fence) =
        unsafe { super::graphics::direct::capture(src, start, dst, offset, bytes, pattern, data) }
    {
        return fence;
    }
    if let Some(fence) = unsafe { super::timestamp::capture(src, dst, offset, bytes, data) } {
        return fence;
    }
    let call = if !src.is_null() {
        if !data.is_null() || !fits(src, start) {
            return ptr::null_mut();
        }
        super::ordering::copied(src, dst, start, offset, bytes);
        Call::Copy(start, offset, bytes, src == dst)
    } else if !data.is_null() {
        // SAFETY: submission owns this bounded inline block for this call.
        unsafe {
            super::uniforms::observe(dst, offset, data, bytes as usize);
            super::pointers::update(dst, offset, data, bytes as usize)
        };
        Call::Update(
            offset,
            unsafe { std::slice::from_raw_parts(data, bytes as usize) }.to_vec(),
        )
    } else {
        Call::Fill(offset, bytes, pattern)
    };
    unsafe { super::graphics::robust::observe(src, start, dst, offset, bytes, pattern, data) };
    CALLS.lock().unwrap().push(call);
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

pub(super) fn discard_checked() {
    CALLS.lock().unwrap().clear();
}
pub(super) fn take_copies() -> Vec<(u64, u64, u64)> {
    std::mem::take(&mut *CALLS.lock().unwrap())
        .into_iter()
        .map(|call| match call {
            Call::Copy(src, dst, bytes, false) => (src, dst, bytes),
            _ => panic!("unexpected image transfer {call:?}"),
        })
        .collect()
}

pub(super) unsafe fn exercise(device: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr) {
    // SAFETY: all symbols are resolved from the system loader. The one
    // command pool, its buffers and sync objects survive fence completion.
    unsafe {
        for command in [
            c"vkGetDeviceQueue2",
            c"vkCmdCopyBuffer2",
            c"vkCmdPipelineBarrier2",
            c"vkCmdCopyImageToBuffer2",
            c"vkCreateImage",
            c"vkCmdClearColorImage",
            c"vkCmdSetEvent",
            c"vkCmdWaitEvents",
            c"vkSetEvent",
            c"vkCmdSetEvent2",
            c"vkCmdWaitEvents2",
            c"vkQueueSubmit2",
        ] {
            assert!(
                gpa(device, command.as_ptr()).is_some(),
                "missing {command:?}"
            );
        }
        let api = ash::Device::load_with(
            |name| gpa(device, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            device,
        );
        let q = api.get_device_queue2(&vk::DeviceQueueInfo2::default());
        assert_eq!(api.get_device_queue(0, 0), q);
        let b = api
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(128)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let mut req = vk::MemoryRequirements2::default();
        api.get_buffer_memory_requirements2(
            &vk::BufferMemoryRequirementsInfo2::default().buffer(b),
            &mut req,
        );
        assert_eq!(req.memory_requirements.size, 128);
        assert_eq!(req.memory_requirements.memory_type_bits, 1);
        let memory = api
            .allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(256),
                None,
            )
            .unwrap();
        api.bind_buffer_memory2(&[vk::BindBufferMemoryInfo::default()
            .buffer(b)
            .memory(memory)
            .memory_offset(32)])
            .unwrap();
        let pool = api
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmd = api
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        api.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        api.cmd_fill_buffer(cmd, b, 0, 16, 0xaabbccdd);
        let mut bytes = [0x44u8, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55];
        api.cmd_update_buffer(cmd, b, 16, &bytes);
        bytes.fill(0xee);
        let mut dep = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::ALL_TRANSFER)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ)];
        api.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&dep));
        dep.fill(vk::MemoryBarrier2::default());
        let mut region = [vk::BufferCopy2::default()
            .src_offset(17)
            .dst_offset(67)
            .size(5)];
        api.cmd_copy_buffer2(
            cmd,
            &vk::CopyBufferInfo2::default()
                .src_buffer(b)
                .dst_buffer(b)
                .regions(&region),
        );
        region.fill(vk::BufferCopy2::default());
        // A nonzero binding base and 52 bytes of padding per image row.
        // Only the three RGBA texels of each row may be cleared or copied.
        let extent = vk::Extent3D {
            width: 3,
            height: 2,
            depth: 1,
        };
        let image = api
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(extent)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::LINEAR)
                    .mip_levels(1)
                    .array_layers(1)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let mut need = vk::MemoryRequirements2::default();
        api.get_image_memory_requirements2(
            &vk::ImageMemoryRequirementsInfo2::default().image(image),
            &mut need,
        );
        assert_eq!(
            (
                need.memory_requirements.size,
                need.memory_requirements.alignment
            ),
            (128, 64)
        );
        let storage = api
            .allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(256),
                None,
            )
            .unwrap();
        api.bind_image_memory2(&[vk::BindImageMemoryInfo::default()
            .image(image)
            .memory(storage)
            .memory_offset(64)])
            .unwrap();
        let whole = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1)
            .level_count(1);
        let src = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let event = api
            .create_event(&vk::EventCreateInfo::default(), None)
            .unwrap();
        let mut change = [vk::ImageMemoryBarrier2::default()
            .image(image)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(whole)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_stage_mask(Stage::TOP_OF_PIPE)
            .dst_stage_mask(Stage::CLEAR)
            .dst_access_mask(Access::TRANSFER_WRITE)];
        api.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&change),
        );
        let host = api
            .create_event(&vk::EventCreateInfo::default(), None)
            .unwrap();
        let legacy = api
            .create_event(&vk::EventCreateInfo::default(), None)
            .unwrap();
        let transfer = vk::PipelineStageFlags::TRANSFER;
        api.cmd_set_event(cmd, legacy, transfer);
        let mut wait_for = [host, legacy];
        let mut destination = [vk::ImageMemoryBarrier::default()
            .image(image)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(whole)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(dst)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
        api.cmd_wait_events(
            cmd,
            &wait_for,
            transfer | vk::PipelineStageFlags::HOST,
            transfer,
            &[],
            &[],
            &destination,
        );
        wait_for.fill(vk::Event::null());
        destination.fill(vk::ImageMemoryBarrier::default());
        api.cmd_clear_color_image(
            cmd,
            image,
            dst,
            &vk::ClearColorValue {
                float32: [1., 0., 0.5, 1.],
            },
            &[whole],
        );
        change[0] = change[0]
            .old_layout(dst)
            .new_layout(src)
            .src_stage_mask(Stage::CLEAR)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ);
        let mut acquired = change;
        api.cmd_set_event2(
            cmd,
            event,
            &vk::DependencyInfo::default().image_memory_barriers(&change),
        );
        change.fill(vk::ImageMemoryBarrier2::default());
        api.cmd_wait_events2(
            cmd,
            &[event],
            &[vk::DependencyInfo::default().image_memory_barriers(&acquired)],
        );
        acquired.fill(vk::ImageMemoryBarrier2::default());
        let mut rect = [vk::BufferImageCopy2::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(extent)
            .buffer_offset(80)
            .buffer_row_length(4)];
        api.cmd_copy_image_to_buffer2(
            cmd,
            &vk::CopyImageToBufferInfo2::default()
                .src_image(image)
                .src_image_layout(src)
                .dst_buffer(b)
                .regions(&rect),
        );
        rect.fill(vk::BufferImageCopy2::default());
        api.end_command_buffer(cmd).unwrap();
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = api
            .create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
            .unwrap();
        let done = api
            .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            .unwrap();
        let fence = api
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        let target = (1u64 << 33) + 11;
        let mut waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(gate)
            .stage_mask(Stage::ALL_COMMANDS)
            .value(target)];
        let mut signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(done)
            .stage_mask(Stage::ALL_COMMANDS)];
        let mut buffers = [vk::CommandBufferSubmitInfo::default()
            .command_buffer(cmd)
            .device_mask(1)];
        let mut batch = [
            vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&buffers)
                .signal_semaphore_infos(&signal),
            vk::SubmitInfo2::default().wait_semaphore_infos(&signal),
        ];
        api.set_event(host).unwrap();
        api.queue_submit2(q, &batch, fence).unwrap();
        batch.fill(vk::SubmitInfo2::default());
        waits.fill(vk::SemaphoreSubmitInfo::default());
        signal.fill(vk::SemaphoreSubmitInfo::default());
        buffers.fill(vk::CommandBufferSubmitInfo::default());
        assert!(!api.get_fence_status(fence).unwrap());
        assert!(!api.get_event_status(event).unwrap());
        assert!(!api.get_event_status(legacy).unwrap());
        assert!(api.get_event_status(host).unwrap());
        assert!(CALLS.lock().unwrap().is_empty());
        api.signal_semaphore(
            &vk::SemaphoreSignalInfo::default()
                .semaphore(gate)
                .value(target),
        )
        .unwrap();
        api.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        assert_eq!(api.get_semaphore_counter_value(gate).unwrap(), target);
        assert!(api.get_event_status(event).unwrap());
        assert!(api.get_event_status(legacy).unwrap());
        assert_eq!(
            *CALLS.lock().unwrap(),
            [
                Call::Fill(32, 16, 0xaabbccdd),
                Call::Update(48, vec![0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55]),
                Call::Copy(49, 99, 5, true),
                Call::Fill(64, 12, 0xff8000ff),
                Call::Fill(128, 12, 0xff8000ff),
                Call::Copy(64, 112, 12, false),
                Call::Copy(128, 128, 12, false)
            ]
        );
        eprintln!("loader sync2 image event clear, wait and two copy rows verified");
        api.destroy_command_pool(pool, None);
        eprintln!("loader legacy image events host+transfer, clear and two copy rows verified");
        api.destroy_event(legacy, None);
        api.destroy_event(host, None);
        api.destroy_event(event, None);
        api.destroy_image(image, None);
        api.free_memory(storage, None);
        api.destroy_buffer(b, None);
        api.free_memory(memory, None);
        api.destroy_semaphore(gate, None);
        api.destroy_semaphore(done, None);
        api.destroy_fence(fence, None);
        api.destroy_device(None);
    }
}
