//! VK-QUEUE and VK-ASYNC through the Linux loader. Capture at the core
//! boundary. Nothing here executes a transfer or emulates GPU progress.
use super::*;
use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Fill(u64, u64, u32),
    Update(u64, Vec<u8>),
    Copy(u64, u64, u64),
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
    if dst.is_null() || bytes == 0 || bytes > 256 || offset > 256 - bytes {
        return ptr::null_mut();
    }
    let call = if !src.is_null() {
        if src != dst || !data.is_null() || start > 256 - bytes {
            return ptr::null_mut();
        }
        Call::Copy(start, offset, bytes)
    } else if !data.is_null() {
        // SAFETY: submission owns this bounded inline block for this call.
        Call::Update(
            offset,
            unsafe { std::slice::from_raw_parts(data, bytes as usize) }.to_vec(),
        )
    } else {
        Call::Fill(offset, bytes, pattern)
    };
    CALLS.lock().unwrap().push(call);
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

pub(super) unsafe fn exercise(device: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr) {
    // SAFETY: all symbols are resolved from the system loader. The one
    // command pool, its buffers and sync objects survive fence completion.
    unsafe {
        for command in [
            c"vkGetDeviceQueue2",
            c"vkCmdCopyBuffer2",
            c"vkCmdPipelineBarrier2",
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
        api.queue_submit2(q, &batch, fence).unwrap();
        batch.fill(vk::SubmitInfo2::default());
        waits.fill(vk::SemaphoreSubmitInfo::default());
        signal.fill(vk::SemaphoreSubmitInfo::default());
        buffers.fill(vk::CommandBufferSubmitInfo::default());
        assert!(!api.get_fence_status(fence).unwrap());
        assert!(CALLS.lock().unwrap().is_empty());
        api.signal_semaphore(
            &vk::SemaphoreSignalInfo::default()
                .semaphore(gate)
                .value(target),
        )
        .unwrap();
        api.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        assert_eq!(api.get_semaphore_counter_value(gate).unwrap(), target);
        assert_eq!(
            *CALLS.lock().unwrap(),
            [
                Call::Fill(32, 16, 0xaabbccdd),
                Call::Update(48, vec![0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55]),
                Call::Copy(49, 99, 5)
            ]
        );
        api.destroy_command_pool(pool, None);
        api.destroy_buffer(b, None);
        api.free_memory(memory, None);
        api.destroy_semaphore(gate, None);
        api.destroy_semaphore(done, None);
        api.destroy_fence(fence, None);
        api.destroy_device(None);
    }
}
