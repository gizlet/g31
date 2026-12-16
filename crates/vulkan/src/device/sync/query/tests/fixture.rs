//! Use real entry points and the queue worker. Only the device clock,
//! marker token and fence operations are provided by this fixture.
use super::*;
use crate::queue::{Queue, Render};
use g31_abi::{self as abi, Api, Compute, ComputeTimestamp, Handle as Token, TimestampInfo};
use std::{
    ptr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    None,
    Write,
    MissingMarker,
    MissingFence,
    Negative,
    Unknown,
    Read,
}

pub(super) struct Clock {
    bits: u32,
    fault: Fault,
    pub(super) ticks: AtomicU64,
    pub(super) stalled: AtomicBool,
    pub(super) hold_read: AtomicBool,
    pub(super) polls: AtomicUsize,
    pub(super) writes: AtomicUsize,
    pub(super) reads: AtomicUsize,
    pub(super) early: AtomicBool,
    markers: AtomicUsize,
    fences: AtomicUsize,
}

impl Clock {
    pub(super) fn check_retired(&self, writes: usize, reads: usize) {
        assert_eq!(self.writes.load(SeqCst), writes);
        assert_eq!(self.reads.load(SeqCst), reads);
        assert!(!self.early.load(SeqCst));
        assert_eq!(self.markers.load(SeqCst), 0);
        assert_eq!(self.fences.load(SeqCst), 0);
    }
}

struct Marker {
    clock: Arc<Clock>,
    tick: u64,
    ready: AtomicBool,
}

unsafe extern "C" fn close(device: Token) {
    unsafe { drop(Box::from_raw(device.cast::<Arc<Clock>>())) }
}

unsafe extern "C" fn info(device: Token, out: *mut TimestampInfo) -> bool {
    let clock = unsafe { &*device.cast::<Arc<Clock>>() };
    unsafe {
        out.write(TimestampInfo {
            frequency_hz: 24_000_000,
            valid_bits: clock.bits,
            reserved: 0,
        });
    }
    clock.bits != 0
}

unsafe extern "C" fn write(device: Token, out: *mut Token) -> Token {
    let clock = unsafe { &*device.cast::<Arc<Clock>>() };
    clock.writes.fetch_add(1, SeqCst);
    if clock.fault == Fault::Write {
        unsafe { out.write(ptr::null_mut()) };
        return ptr::null_mut();
    }
    let marker = Arc::new(Marker {
        clock: clock.clone(),
        tick: clock.ticks.fetch_add(1, SeqCst),
        ready: AtomicBool::new(false),
    });
    // One independent token for each object, with a shared signaled bit.
    if clock.fault == Fault::MissingMarker {
        unsafe { out.write(ptr::null_mut()) };
    } else {
        clock.markers.fetch_add(1, SeqCst);
        unsafe { out.write(Arc::into_raw(marker.clone()).cast_mut().cast()) };
    }
    if clock.fault == Fault::MissingFence {
        return ptr::null_mut();
    }
    clock.fences.fetch_add(1, SeqCst);
    Box::into_raw(Box::new(marker)).cast()
}

unsafe extern "C" fn status(fence: Token) -> i32 {
    let marker = unsafe { &*fence.cast::<Arc<Marker>>() };
    marker.clock.polls.fetch_add(1, SeqCst);
    if marker.clock.stalled.load(SeqCst) {
        return 0;
    }
    match marker.clock.fault {
        Fault::Negative => -5,
        Fault::Unknown => i32::MIN,
        _ => {
            marker.ready.store(true, SeqCst);
            1
        }
    }
}

unsafe extern "C" fn read(token: Token, out: *mut u64) -> bool {
    let marker = unsafe { &*token.cast::<Marker>() };
    marker.clock.reads.fetch_add(1, SeqCst);
    while marker.clock.hold_read.load(SeqCst) {
        std::thread::yield_now();
    }
    if !marker.ready.load(SeqCst) {
        marker.clock.early.store(true, SeqCst);
        return false;
    }
    if marker.clock.fault == Fault::Read {
        return false;
    }
    unsafe { out.write(marker.tick) };
    true
}

unsafe extern "C" fn release_marker(token: Token) {
    if !token.is_null() {
        let marker = unsafe { Arc::from_raw(token.cast::<Marker>()) };
        marker.clock.markers.fetch_sub(1, SeqCst);
    }
}

unsafe extern "C" fn release_fence(fence: Token) {
    if !fence.is_null() {
        let marker = unsafe { Box::from_raw(fence.cast::<Arc<Marker>>()) };
        marker.clock.fences.fetch_sub(1, SeqCst);
    }
}

fn real() -> &'static Api {
    unsafe { abi::resolve(g31_core::g31_get_api_v1, abi::WORKGROUP_FEATURES).unwrap() }
}

extern "C" fn timestamp_table() -> *const Compute {
    static TABLE: OnceLock<ComputeTimestamp> = OnceLock::new();
    ptr::from_ref(TABLE.get_or_init(|| ComputeTimestamp {
        // SAFETY: this immutable prefix only holds function pointers.
        base: unsafe { ptr::read(real().compute_workgroup().unwrap()) },
        timestamp_info: info,
        write_timestamp: write,
        read_timestamp: read,
        destroy_timestamp: release_marker,
    }))
    .cast()
}

extern "C" fn short_table() -> *const Compute {
    static SHORT: OnceLock<abi::ComputeWorkgroup> = OnceLock::new();
    ptr::from_ref(SHORT.get_or_init(|| unsafe { ptr::read(real().compute_workgroup().unwrap()) }))
        .cast()
}

fn callbacks(short: bool) -> &'static Api {
    static OLD: OnceLock<Api> = OnceLock::new();
    static CURRENT: OnceLock<Api> = OnceLock::new();
    let entry = if short { &OLD } else { &CURRENT };
    entry.get_or_init(|| {
        let supported = if short {
            abi::WORKGROUP_FEATURES
        } else {
            abi::TIMESTAMP_FEATURES
        };
        Api {
            header: abi::Header::new(supported),
            compute: if short { short_table } else { timestamp_table },
            fence_status: status,
            fence_destroy: release_fence,
            close,
            ..unsafe { ptr::read(real()) }
        }
    })
}

pub(super) struct Client {
    pub(super) d: ash::Device,
    pub(super) clock: Arc<Clock>,
    pub(super) q: vk::Queue,
    pub(super) pool: vk::QueryPool,
    commands: vk::CommandPool,
}

impl Client {
    pub(super) fn new(bits: u32) -> Self {
        Self::configured(Some(bits), true, true, Fault::None)
    }

    // None selects a provider whose compute table ends before the timestamp tail.
    pub(super) fn configured(bits: Option<u32>, host: bool, sync2: bool, fault: Fault) -> Self {
        let api = callbacks(bits.is_none());
        let clock = Arc::new(Clock {
            bits: bits.unwrap_or(0),
            fault,
            ticks: AtomicU64::new(42),
            stalled: AtomicBool::new(false),
            hold_read: AtomicBool::new(false),
            polls: AtomicUsize::new(0),
            writes: AtomicUsize::new(0),
            reads: AtomicUsize::new(0),
            early: AtomicBool::new(false),
            markers: AtomicUsize::new(0),
            fences: AtomicUsize::new(0),
        });
        let render = Arc::new(Render {
            api,
            device: Box::into_raw(Box::new(clock.clone())).cast(),
        });
        // SAFETY: only this fixture's callbacks receive the fake device.
        unsafe {
            let mut info = TimestampInfo::default();
            let available = api
                .compute_timestamp()
                .is_some_and(|ops| (ops.timestamp_info)(render.device, &mut info));
            assert_eq!(available, clock.bits != 0);
            let mut logical = Logical::new(
                Queue::from_render(render, 8).unwrap(),
                &*(api.compute)(),
                false,
                true,
            );
            logical.host_query_reset = host;
            logical.synchronization2 = sync2;
            logical.queue.synchronization2 = sync2;
            logical.timestamp_bits = info.valid_bits;
            let handle = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let d = ash::Device::load_with(
                |n| proc_addr(handle, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                handle,
            );
            let q = d.get_device_queue(0, 0);
            let commands = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let pool = d.create_query_pool(&pool_info(), None).unwrap();
            Self {
                d,
                clock,
                q,
                commands,
                pool,
            }
        }
    }
    pub(super) fn encode(
        &self,
        secondary: bool,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<vk::CommandBuffer> {
        let level = if secondary {
            vk::CommandBufferLevel::SECONDARY
        } else {
            vk::CommandBufferLevel::PRIMARY
        };
        unsafe {
            let cmd = self.d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.commands)
                    .level(level)
                    .command_buffer_count(1),
            )?[0];
            let inheritance = vk::CommandBufferInheritanceInfo::default();
            let mut begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
            if secondary {
                begin = begin.inheritance_info(&inheritance);
            }
            self.d.begin_command_buffer(cmd, &begin)?;
            record(cmd);
            self.d.end_command_buffer(cmd)?;
            Ok(cmd)
        }
    }
    pub(super) fn record(&self, record: impl FnOnce(vk::CommandBuffer)) -> vk::CommandBuffer {
        self.encode(false, record).unwrap()
    }
    pub(super) fn submit(&self, cmd: vk::CommandBuffer) -> Result {
        unsafe {
            self.d.queue_submit(
                self.q,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                vk::Fence::null(),
            )
        }
    }
    pub(super) fn wait(&self) -> Result {
        unsafe { self.d.queue_wait_idle(self.q) }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.clock.stalled.store(false, SeqCst);
        self.clock.hold_read.store(false, SeqCst);
        unsafe {
            self.d.destroy_command_pool(self.commands, None);
            self.d.destroy_query_pool(self.pool, None);
            self.d.destroy_device(None);
        }
    }
}
