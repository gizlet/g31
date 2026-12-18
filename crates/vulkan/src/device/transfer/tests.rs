//! Call the normal PFN table from ash. The CPU fixture only logs the core
//! transfer requests and reports fence progress. It never copies or fills
//! buffer memory and does not expose a physical device to the loader.
mod images;
use super::*;
use g31_abi::{Api, Handle as Token};
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Event {
    src: usize,
    start: u64,
    dst: usize,
    offset: u64,
    bytes: u64,
    word: u32,
    inline: Vec<u8>,
}

#[derive(Clone, Default)]
struct Trace {
    blits: Vec<images::blit::Call>,
    events: Vec<Event>,
    bos: usize,
    fences: usize,
    stall: bool,
    active: bool,
    overlap: bool,
    reject: bool,
}

type Log = Arc<Mutex<Trace>>;
fn token(log: Log) -> Token {
    Box::into_raw(Box::new(log)).cast()
}
unsafe extern "C" fn close(p: Token) {
    unsafe { drop(Box::from_raw(p.cast::<Log>())) }
}
unsafe extern "C" fn create_bo(device: Token, _: u32) -> Token {
    let log = unsafe { &*device.cast::<Log>() };
    log.lock().unwrap().bos += 1;
    token(log.clone())
}
unsafe extern "C" fn destroy_bo(p: Token) {
    let log = unsafe { Box::from_raw(p.cast::<Log>()) };
    log.lock().unwrap().bos -= 1;
}
unsafe extern "C" fn submit(
    device: Token,
    src: Token,
    start: u64,
    dst: Token,
    offset: u64,
    bytes: u64,
    word: u32,
    data: *const u8,
) -> Token {
    let log = unsafe { &*device.cast::<Log>() };
    let mut trace = log.lock().unwrap();
    if trace.reject {
        return ptr::null_mut();
    }
    let inline = if data.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, bytes as usize) }.to_vec()
    };
    trace.events.push(Event {
        src: src.addr(),
        start,
        dst: dst.addr(),
        offset,
        bytes,
        word,
        inline,
    });
    trace.overlap |= std::mem::replace(&mut trace.active, true);
    trace.fences += 1;
    token(log.clone())
}
unsafe extern "C" fn poll(fence: Token) -> i32 {
    let log = unsafe { &*fence.cast::<Log>() };
    let mut trace = log.lock().unwrap();
    if trace.stall {
        return 0;
    }
    trace.active = false;
    1
}
unsafe extern "C" fn destroy_fence(fence: Token) {
    let log = unsafe { Box::from_raw(fence.cast::<Log>()) };
    log.lock().unwrap().fences -= 1;
}

fn callbacks(enabled: bool) -> &'static Api {
    static TABLES: [OnceLock<Api>; 2] = [const { OnceLock::new() }; 2];
    TABLES[usize::from(enabled)].get_or_init(|| {
        // SAFETY: the resident ABI table contains a header and function
        // pointers. All callbacks reached with fixture tokens are replaced.
        let original = unsafe {
            let api = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            ptr::read(api)
        };
        let mut header = original.header;
        header.features &= !(g31_abi::GRAPHICS_PARAMETERS
            | g31_abi::GRAPHICS_INDEXED
            | g31_abi::GRAPHICS_INDIRECT
            | g31_abi::GRAPHICS_COUNT
            | g31_abi::GRAPHICS_CLEAR
            | g31_abi::GRAPHICS_SCISSOR
            | g31_abi::GRAPHICS_VK);
        if !enabled {
            header.features &= !g31_abi::BUFFER_TRANSFER;
        }
        Api {
            header,
            close,
            create: create_bo,
            destroy: destroy_bo,
            transfer_buffer: submit,
            graphics: images::blit::table,
            fence_status: poll,
            fence_destroy: destroy_fence,
            ..original
        }
    })
}

struct Client {
    api: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buffers: Vec<vk::Buffer>,
    images: Vec<vk::Image>,
    memory: Vec<vk::DeviceMemory>,
    log: Log,
}

const LIMIT: u64 = 128 * 1024;
const SRC: Usage = Usage::TRANSFER_SRC;
const DST: Usage = Usage::TRANSFER_DST;

impl Client {
    fn new(enabled: bool) -> Self {
        Self::features(enabled, false)
    }
    fn features(enabled: bool, synchronization2: bool) -> Self {
        let log = Log::default();
        let api = callbacks(enabled);
        let render = Arc::new(queue::Render {
            api,
            device: token(log.clone()),
        });
        let backend = queue::Queue::from_render(render, 8).unwrap();
        // SAFETY: this fixture owns its loader-style handles until Drop.
        unsafe {
            let mut logical = Logical::new(backend, &*(api.compute)(), false, false);
            logical.max_buffer_size = LIMIT;
            logical.synchronization2 = synchronization2;
            logical.queue.synchronization2 = synchronization2;
            let d = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let api = ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                d,
            );
            let queue = api.get_device_queue(0, 0);
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = api.create_command_pool(&info, None).unwrap();
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let cmd = api.allocate_command_buffers(&info).unwrap()[0];
            Self {
                api,
                queue,
                pool,
                cmd,
                buffers: Vec::new(),
                images: Vec::new(),
                memory: Vec::new(),
                log,
            }
        }
    }
    fn allocate(&mut self, size: u64) -> vk::DeviceMemory {
        let info = vk::MemoryAllocateInfo::default().allocation_size(size);
        let memory = unsafe { self.api.allocate_memory(&info, None) }.unwrap();
        self.memory.push(memory);
        memory
    }
    fn buffer(&mut self, size: u64, usage: Usage) -> vk::Buffer {
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let buffer = unsafe { self.api.create_buffer(&info, None) }.unwrap();
        self.buffers.push(buffer);
        buffer
    }
    fn bound(&mut self, size: u64, usage: Usage, offset: u64) -> vk::Buffer {
        let mem = self.allocate(offset + size);
        let buffer = self.buffer(size, usage);
        unsafe { self.api.bind_buffer_memory(buffer, mem, offset) }.unwrap();
        buffer
    }
    fn begin(&self) {
        unsafe {
            self.api
                .begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())
        }
        .unwrap()
    }
    fn trace(&self) -> Trace {
        self.log.lock().unwrap().clone()
    }
    fn reject(&self, encode: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        self.begin();
        encode(&self.api, self.cmd);
        assert!(unsafe { self.api.end_command_buffer(self.cmd) }.is_err());
    }
    fn submit(&self) -> Result {
        let info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
        unsafe {
            self.api
                .queue_submit(self.queue, &[info], vk::Fence::null())
        }
    }
    fn run(&self) {
        self.submit().unwrap();
        unsafe { self.api.queue_wait_idle(self.queue) }.unwrap();
    }
    fn release(&mut self) {
        unsafe {
            for image in self.images.drain(..) {
                self.api.destroy_image(image, None);
            }
            for b in self.buffers.drain(..) {
                self.api.destroy_buffer(b, None);
            }
            for m in self.memory.drain(..) {
                self.api.free_memory(m, None);
            }
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.log.lock().unwrap().stall = false;
        unsafe {
            let _ = self.api.device_wait_idle();
            self.api.destroy_command_pool(self.pool, None);
            self.release();
            self.api.destroy_device(None);
        }
    }
}

fn barrier(
    api: &ash::Device,
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    offset: u64,
    size: u64,
    from: vk::PipelineStageFlags,
) {
    let scope = vk::BufferMemoryBarrier::default()
        .buffer(b)
        .offset(offset)
        .size(size)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
    unsafe {
        api.cmd_pipeline_barrier(
            cmd,
            from,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[scope],
            &[],
        )
    };
}

#[test]
fn cumulative_inline_budget_rejects_recording_before_submission_and_resets() {
    let mut c = Client::new(true);
    let buffer = c.bound(65536, DST, 0);
    let bytes = vec![7u8; 65536];
    c.begin();
    unsafe {
        // Legal individual updates can exceed an entire command buffer's
        // retained storage when repeatedly recorded against the same BO.
        for _ in 0..=queue::INLINE_LIMIT / bytes.len() {
            c.api.cmd_update_buffer(c.cmd, buffer, 0, &bytes);
        }
        assert_eq!(c.api.end_command_buffer(c.cmd), Err(OOM));
        assert!(c.trace().events.is_empty());
        c.begin();
        c.api.cmd_update_buffer(c.cmd, buffer, 0, &bytes[..4]);
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.run();
    assert_eq!(c.trace().events.len(), 1);
}
#[test]
fn owned_inline_data_order_and_byte_ranges_survive_replay() {
    let mut c = Client::new(true);
    let a = c.bound(63, SRC | DST, 12);
    let b = c.bound(64, SRC | DST, 16);
    let mut words = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut regions = [
        vk::BufferCopy::default()
            .src_offset(1)
            .dst_offset(3)
            .size(3),
        vk::BufferCopy::default()
            .src_offset(25)
            .dst_offset(9)
            .size(5),
    ];
    let mut two = [vk::BufferCopy2::default()
        .src_offset(3)
        .dst_offset(32)
        .size(1)];
    c.begin();
    unsafe {
        c.api
            .cmd_fill_buffer(c.cmd, a, 32, vk::WHOLE_SIZE, 0xaabbccdd);
        c.api.cmd_update_buffer(c.cmd, a, 0, &words);
        barrier(
            &c.api,
            c.cmd,
            a,
            1,
            vk::WHOLE_SIZE,
            vk::PipelineStageFlags::TRANSFER,
        );
        c.api.cmd_copy_buffer(c.cmd, a, b, &regions);
        barrier(&c.api, c.cmd, b, 3, 3, vk::PipelineStageFlags::TRANSFER);
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(b)
            .dst_buffer(b)
            .regions(&two);
        c.api.cmd_copy_buffer2(c.cmd, &copy);
        words.fill(0);
        regions.fill(vk::BufferCopy::default());
        two.fill(vk::BufferCopy2::default());
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    assert!(c.log.lock().unwrap().events.is_empty());
    c.run();
    c.run();
    let trace = c.trace();
    assert!(!trace.overlap);
    let events = &trace.events;
    assert_eq!(events.len(), 10);
    assert_eq!(events[..5], events[5..]);
    let (x, y) = (events[0].dst, events[2].dst);
    assert_ne!(x, 0);
    assert_ne!(y, 0);
    assert_ne!(x, y);
    let observed: Vec<_> = events[..5]
        .iter()
        .map(|e| (e.src, e.start, e.dst, e.offset, e.bytes, e.word))
        .collect();
    assert_eq!(
        observed,
        [
            (0, 0, x, 44, 28, 0xaabbccdd),
            (0, 0, x, 12, 8, 0),
            (x, 13, y, 19, 3, 0),
            (x, 37, y, 25, 5, 0),
            (y, 19, y, 48, 1, 0)
        ]
    );
    assert_eq!(events[1].inline, [1, 2, 3, 4, 5, 6, 7, 8]);
    assert!([0, 2, 3, 4].iter().all(|&i| events[i].inline.is_empty()));
}

#[test]
fn bind_many_preflights_the_whole_array_and_requirements_preserve_output_chains() {
    let mut c = Client::new(true);
    let mut foreign = Client::new(true);
    let a = c.buffer(64, SRC | DST);
    let b = c.buffer(64, SRC | DST);
    let mem = c.allocate(128);
    let other = foreign.allocate(128);
    let info = vk::BufferMemoryRequirementsInfo2::default().buffer(a);
    let mut dedicated = vk::MemoryDedicatedRequirements::default()
        .prefers_dedicated_allocation(true)
        .requires_dedicated_allocation(true);
    let mut out = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    let head = out.p_next;
    unsafe {
        c.api.get_buffer_memory_requirements2(&info, &mut out);
        assert_eq!(out.p_next, head);
        let old = c.api.get_buffer_memory_requirements(a);
        let req = out.memory_requirements;
        assert_eq!((req.size, req.alignment, req.memory_type_bits), (64, 4, 1));
        assert_eq!((old.size, old.alignment, old.memory_type_bits), (64, 4, 1));
        assert_eq!(
            (
                dedicated.prefers_dedicated_allocation,
                dedicated.requires_dedicated_allocation
            ),
            (0, 0)
        );
        let first = vk::BindBufferMemoryInfo::default().buffer(a).memory(mem);
        let second = first.buffer(b).memory_offset(64);
        for bad in [
            first,
            second.memory(other),
            second.memory_offset(2),
            second.memory_offset(68),
            second.memory_offset(u64::MAX - 3),
            second.buffer(vk::Buffer::null()),
        ] {
            assert!(c.api.bind_buffer_memory2(&[first, bad]).is_err());
        }
        assert!(c.api.bind_buffer_memory2(&[]).is_err());
        c.api.bind_buffer_memory2(&[first, second]).unwrap();
        assert!(c.api.bind_buffer_memory(b, mem, 0).is_err());
    }
    c.begin();
    unsafe {
        c.api
            .cmd_copy_buffer(c.cmd, a, b, &[vk::BufferCopy::default().size(64)]);
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.run();
    let trace = c.trace();
    assert_eq!(trace.events.len(), 1);
    let e = &trace.events[0];
    assert_eq!(e.src, e.dst);
    assert_eq!((e.start, e.offset, e.bytes), (0, 64, 64));
}

#[test]
fn copy_rejects_union_overlap_wrong_usage_foreign_devices_and_unbound_views() {
    let mut c = Client::new(true);
    let mut foreign = Client::new(true);
    let a = c.buffer(128, SRC | DST);
    let b = c.buffer(128, SRC | DST);
    let m = c.allocate(144);
    let wrong = foreign.bound(128, SRC | DST, 0);
    let storage = c.bound(128, Usage::STORAGE_BUFFER, 0);
    let unbound = c.buffer(128, SRC | DST);
    let region = |src_offset, dst_offset, size| vk::BufferCopy {
        src_offset,
        dst_offset,
        size,
    };
    unsafe {
        c.api.bind_buffer_memory(a, m, 0).unwrap();
        c.api.bind_buffer_memory(b, m, 16).unwrap();
        for (src, dst) in [
            (a, wrong),
            (wrong, b),
            (storage, a),
            (a, storage),
            (unbound, b),
            (a, unbound),
        ] {
            c.reject(|api, cmd| api.cmd_copy_buffer(cmd, src, dst, &[region(0, 64, 1)]));
        }
        for bad in [
            vec![],
            vec![region(0, 32, 0)],
            vec![region(u64::MAX, 0, 2)],
            vec![region(0, u64::MAX, 2)],
            vec![region(0, 127, 2)],
            vec![region(127, 32, 2)],
            // Absolute source 16 and destination 16 share the same bytes.
            vec![region(16, 0, 4)],
            // The first destination aliases only the second source.
            vec![region(0, 0, 8), region(19, 56, 2)],
            // A short source inside a longer one must not mask the overlap.
            vec![region(0, 16, 48), region(8, 64, 1)],
        ] {
            c.reject(|api, cmd| api.cmd_copy_buffer(cmd, a, b, &bad));
        }
        c.reject(|api, cmd| (api.fp_v1_0().cmd_copy_buffer)(cmd, a, b, 1, ptr::null()));
        c.reject(|api, cmd| (api.fp_v1_3().cmd_copy_buffer2)(cmd, ptr::null()));
        let mut bad = vk::BufferCopy2::default().size(4);
        bad.s_type = vk::StructureType::BUFFER_CREATE_INFO;
        let regions = [bad];
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(a)
            .dst_buffer(b)
            .regions(&regions);
        c.reject(|api, cmd| api.cmd_copy_buffer2(cmd, &copy));
        let untyped = vk::DescriptorBufferInfo::default().buffer(a).range(4);
        assert!(memory::View::from_descriptor(&untyped).is_err());
    }
    assert!(c.trace().events.is_empty());
}

#[test]
fn word_alignment_size_limits_and_barrier_scopes_fail_at_end_recording() {
    let mut c = Client::new(true);
    let a = c.bound(65539, DST, 0);
    let b = c.bound(64, SRC, 0);
    unsafe {
        for (at, size) in [
            (0, 0),
            (1, 4),
            (4, 3),
            (65536, 4),
            (65540, vk::WHOLE_SIZE),
            (u64::MAX - 3, 8),
        ] {
            c.reject(|api, cmd| api.cmd_fill_buffer(cmd, a, at, size, 1));
        }
        c.reject(|api, cmd| api.cmd_fill_buffer(cmd, b, 0, 4, 0));
        c.reject(|api, cmd| api.cmd_update_buffer(cmd, a, 1, &[0; 4]));
        c.reject(|api, cmd| api.cmd_update_buffer(cmd, a, 0, &[0; 3]));
        c.reject(|api, cmd| api.cmd_update_buffer(cmd, a, 0, &[]));
        c.reject(|api, cmd| api.cmd_update_buffer(cmd, a, 0, &vec![0; 65540]));
        c.reject(|api, cmd| (api.fp_v1_0().cmd_update_buffer)(cmd, a, 0, 4, ptr::null()));
        c.reject(|api, cmd| barrier(api, cmd, a, 0, 4, vk::PipelineStageFlags::HOST));
        for (at, size) in [
            (0, 0),
            (65539, vk::WHOLE_SIZE),
            (65538, 2),
            (1, u64::MAX - 1),
        ] {
            c.reject(|api, cmd| barrier(api, cmd, a, at, size, vk::PipelineStageFlags::TRANSFER));
        }
        c.begin();
        c.api.cmd_fill_buffer(c.cmd, a, 65536, vk::WHOLE_SIZE, 7);
        c.api.cmd_update_buffer(c.cmd, a, 0, &vec![0x8e; 65536]);
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.run();
    let trace = c.trace();
    assert_eq!(trace.events.len(), 1);
    assert_eq!(trace.events[0].inline, vec![0x8e; 65536]);
}

#[test]
fn unsupported_features_and_device_limits_remain_local_to_each_device() {
    let mut c = Client::new(false);
    let a = c.bound(64, SRC | DST, 0);
    unsafe {
        c.reject(|api, cmd| api.cmd_fill_buffer(cmd, a, 0, 8, 0));
        for name in [
            c"vkCmdCopyBuffer2KHR",
            c"vkGetBufferMemoryRequirements2KHR",
            c"vkBindBufferMemory2KHR",
        ] {
            assert!(proc_addr(c.api.handle(), name.as_ptr()).is_none());
        }
        let large = vk::BufferCreateInfo::default().usage(DST).size(LIMIT + 1);
        assert!(c.api.create_buffer(&large, None).is_err());
        let large = vk::MemoryAllocateInfo::default().allocation_size(LIMIT + 1);
        assert!(c.api.allocate_memory(&large, None).is_err());
        let legacy = vk::BufferCreateInfo::default().size(16);
        assert!(c.api.create_buffer(&legacy, None).is_err());
        c.begin();
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.run();
    assert!(c.trace().events.is_empty());
}

#[test]
fn admission_pins_both_allocations_until_fenced_but_not_for_a_later_replay() {
    let mut c = Client::new(true);
    let a = c.bound(16, SRC, 0);
    let b = c.bound(16, DST, 0);
    c.begin();
    unsafe {
        c.api
            .cmd_copy_buffer(c.cmd, a, b, &[vk::BufferCopy::default().size(16)]);
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.log.lock().unwrap().stall = true;
    c.submit().unwrap();
    // Exercise defensive lifetime handling under premature release. These
    // fake handles have no kernel mappings. No stale Vulkan handle is used.
    c.release();
    assert_eq!(c.trace().bos, 2);
    c.log.lock().unwrap().stall = false;
    unsafe { c.api.queue_wait_idle(c.queue) }.unwrap();
    let trace = c.trace();
    assert_eq!((trace.bos, trace.fences, trace.events.len()), (0, 0, 1));
    assert!(c.submit().is_err());
    assert_eq!(c.trace().events.len(), 1);
}

#[test]
fn freed_memory_invalidates_an_unsubmitted_recording_and_null_fence_loses_device() {
    let mut c = Client::new(true);
    let a = c.bound(64, DST, 0);
    c.begin();
    unsafe {
        c.api.cmd_fill_buffer(c.cmd, a, 0, 16, 42);
        c.api.end_command_buffer(c.cmd).unwrap();
        c.api.free_memory(c.memory.pop().unwrap(), None);
    }
    assert!(c.submit().is_err());
    assert!(c.trace().events.is_empty());
    let b = c.bound(64, DST, 0);
    c.begin();
    unsafe {
        c.api.cmd_fill_buffer(c.cmd, b, 0, 16, 42);
        c.api.end_command_buffer(c.cmd).unwrap();
    }
    c.log.lock().unwrap().reject = true;
    let result = c
        .submit()
        .and_then(|_| unsafe { c.api.queue_wait_idle(c.queue) });
    assert_eq!(result, Err(LOST));
    assert_eq!(c.trace().fences, 0);
}
