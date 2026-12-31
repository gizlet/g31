use super::*;
use vk::{AccessFlags2 as A, PipelineStageFlags2 as S, Result as R};

const OK: R = R::SUCCESS;
const TIME: u64 = 3_000_000_000;

macro_rules! resolve {
    ($device:expr, $name:literal, $ty:ident) => {
        std::mem::transmute::<unsafe extern "system" fn(), vk::$ty>(
            proc_addr($device, $name.as_ptr()).unwrap(),
        )
    };
}

mod events;

struct Session {
    d: vk::Device,
    q: vk::Queue,
    pool: vk::CommandPool,
    fences: Vec<vk::Fence>,
    semaphores: Vec<vk::Semaphore>,
}

impl Session {
    fn new(enabled: bool) -> Self {
        Self::configured(enabled, false)
    }
    fn configured(enabled: bool, images: bool) -> Self {
        // SAFETY: use the private CPU-only queue, resolving the same PFN
        // table as the ICD. No device nodes or GPU operation are involved.
        unsafe {
            let api = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut device = Logical::new(queue::host_fixture(), &*(api.compute)(), true, true);
            device.sampled = images;
            device.dynamic_rendering = images;
            device.synchronization2 = enabled;
            device.queue.synchronization2 = enabled;
            let d = vk::Device::new_handle(
                device,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let mut q = vk::Queue::null();
            get_queue(d, 0, 0, &mut q);
            let mut pool = vk::CommandPool::null();
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            assert_eq!(
                resolve!(d, c"vkCreateCommandPool", PFN_vkCreateCommandPool)(
                    d,
                    &info,
                    ptr::null(),
                    &mut pool
                ),
                OK
            );
            Self {
                d,
                q,
                pool,
                fences: Vec::new(),
                semaphores: Vec::new(),
            }
        }
    }
    fn sem(&mut self, start: Option<u64>) -> vk::Semaphore {
        let mut typ = vk::SemaphoreTypeCreateInfo::default();
        let mut info = vk::SemaphoreCreateInfo::default();
        if let Some(value) = start {
            typ = typ
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(value);
            info = info.push_next(&mut typ);
        }
        let mut sem = vk::Semaphore::null();
        assert_eq!(
            unsafe { semaphore(self.d, &info, ptr::null(), &mut sem) },
            OK
        );
        self.semaphores.push(sem);
        sem
    }
    fn fence(&mut self, signaled: bool) -> vk::Fence {
        let mut info = vk::FenceCreateInfo::default();
        if signaled {
            info.flags = vk::FenceCreateFlags::SIGNALED
        }
        let mut f = vk::Fence::null();
        assert_eq!(unsafe { fence(self.d, &info, ptr::null(), &mut f) }, OK);
        self.fences.push(f);
        f
    }
    fn record(&self, dep: &vk::DependencyInfo<'_>, expected: R) -> vk::CommandBuffer {
        self.record_with(expected, |cmd| unsafe {
            resolve!(self.d, c"vkCmdPipelineBarrier2", PFN_vkCmdPipelineBarrier2)(cmd, dep)
        })
    }
    fn record_with(
        &self,
        expected: R,
        encode: impl FnOnce(vk::CommandBuffer),
    ) -> vk::CommandBuffer {
        unsafe {
            let mut cmd = vk::CommandBuffer::null();
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            let d = self.d;
            assert_eq!(
                resolve!(d, c"vkAllocateCommandBuffers", PFN_vkAllocateCommandBuffers)(
                    d, &info, &mut cmd
                ),
                OK
            );
            assert_eq!(
                resolve!(d, c"vkBeginCommandBuffer", PFN_vkBeginCommandBuffer)(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                ),
                OK
            );
            encode(cmd);
            assert_eq!(
                resolve!(d, c"vkEndCommandBuffer", PFN_vkEndCommandBuffer)(cmd),
                expected
            );
            cmd
        }
    }

    fn send(&self, batch: &[vk::SubmitInfo2<'_>], f: vk::Fence) -> R {
        unsafe {
            resolve!(self.d, c"vkQueueSubmit2", PFN_vkQueueSubmit2)(
                self.q,
                batch.len() as u32,
                batch.as_ptr(),
                f,
            )
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: all handles in the session were created once by this device.
        unsafe {
            for f in &self.fences {
                f.release()
            }
            for s in &self.semaphores {
                s.release()
            }
            self.pool.release();
            close(self.d, ptr::null());
        }
    }
}

fn point(sem: vk::Semaphore, value: u64, stage: S) -> vk::SemaphoreSubmitInfo<'static> {
    vk::SemaphoreSubmitInfo::default()
        .semaphore(sem)
        .value(value)
        .stage_mask(stage)
}

#[test]
fn asynchronous_copies_survive_input_overwrite_and_a_zero_count_fence() {
    let mut s = Session::new(true);
    let d = s.d;
    let gate = s.sem(Some(3));
    let binary = s.sem(None);
    let end = s.sem(Some(0));
    let fence = s.fence(false);
    let threshold = 1u64 << 42;
    let cmd = s.record(&vk::DependencyInfo::default(), OK);
    let mut waits = [point(gate, threshold, S::COMPUTE_SHADER)];
    let mut commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
    let mut signals = [point(binary, u64::MAX, S::ALL_COMMANDS)];
    let mut infos = [vk::SubmitInfo2::default()
        .wait_semaphore_infos(&waits)
        .command_buffer_infos(&commands)
        .signal_semaphore_infos(&signals)];
    assert_eq!(s.send(&infos, vk::Fence::null()), OK);
    infos.fill(vk::SubmitInfo2::default());
    std::hint::black_box(&infos);
    waits.fill(vk::SemaphoreSubmitInfo::default());
    commands.fill(vk::CommandBufferSubmitInfo::default());
    signals.fill(vk::SemaphoreSubmitInfo::default());
    assert_eq!(
        unsafe { cmd.get().unwrap().stream.state() },
        queue::State::Pending
    );

    // Wait the binary payload from the old API, then reuse the same binary
    // with the new API. Every remaining batch is command-free.
    let mut sems = [binary];
    let mut next = [end];
    let mut values = [threshold + 1];
    let mut times = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
    let mut old = vk::SubmitInfo::default()
        .wait_semaphores(&sems)
        .wait_dst_stage_mask(&[vk::PipelineStageFlags::TRANSFER])
        .signal_semaphores(&next)
        .push_next(&mut times);
    assert_eq!(
        unsafe { submit::legacy(s.q, 1, &old, vk::Fence::null()) },
        OK
    );
    old = vk::SubmitInfo::default();
    let _ = std::hint::black_box(old);
    times = vk::TimelineSemaphoreSubmitInfo::default();
    let _ = std::hint::black_box(times);
    sems.fill(vk::Semaphore::null());
    next.fill(vk::Semaphore::null());
    values.fill(0);
    let signal_binary = [point(binary, 0, S::COPY)];
    let wait_binary = [point(binary, 17, S::NONE)];
    let done = [point(end, threshold + 2, S::ALL_COMMANDS)];
    assert_eq!(
        s.send(
            &[
                vk::SubmitInfo2::default().signal_semaphore_infos(&signal_binary),
                vk::SubmitInfo2::default()
                    .wait_semaphore_infos(&wait_binary)
                    .signal_semaphore_infos(&done),
            ],
            vk::Fence::null()
        ),
        OK
    );
    assert_eq!(unsafe { submit::modern(s.q, 0, ptr::null(), fence) }, OK);
    let other = s.fence(true);
    let fences = [other, fence];
    // All Vulkan handles and their owners remain alive on both threads.
    unsafe {
        assert_eq!(wait(d, 2, fences.as_ptr(), 0, 0), OK);
        assert_eq!(wait(d, 2, fences.as_ptr(), 1, 0), R::TIMEOUT);
        assert_eq!(reset(d, 2, fences.as_ptr()), INVALID);
        assert_eq!(get_status(d, other), OK);
        let mut v = u64::MAX;
        assert_eq!(value(d, end, &mut v), OK);
        assert_eq!(v, 0);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(move || wait(d, 1, &fence, 1, TIME));
            let observer = scope.spawn(move || {
                let points = [gate, end];
                let targets = [u64::MAX, threshold + 2];
                let info = vk::SemaphoreWaitInfo::default()
                    .flags(vk::SemaphoreWaitFlags::ANY)
                    .semaphores(&points)
                    .values(&targets);
                wait_points(d, &info, TIME)
            });
            let host = vk::SemaphoreSignalInfo::default()
                .semaphore(gate)
                .value(threshold);
            assert_eq!(signal(d, &host), OK);
            assert_eq!(waiter.join().unwrap(), OK);
            assert_eq!(observer.join().unwrap(), OK);
        });
        assert_eq!(cmd.get().unwrap().stream.state(), queue::State::Executable);
        assert_eq!(value(d, end, &mut v), OK);
        assert_eq!(v, threshold + 2);
        assert_eq!(reset(d, 2, fences.as_ptr()), OK);
        assert_eq!(get_status(d, fence), R::NOT_READY);
    }
}

#[test]
fn disabled_sync2_and_invalid_descriptions_never_publish_a_prefix() {
    let mut off = Session::new(false);
    let foreign = off.fence(false);
    assert_eq!(off.send(&[], foreign), UNSUPPORTED);
    off.record(&vk::DependencyInfo::default(), UNSUPPORTED);
    let mut s = Session::new(true);
    let fence = s.fence(false);
    let sem = s.sem(Some(0));
    let binary = s.sem(None);
    let good = [point(sem, 1, S::ALL_COMMANDS)];
    let first = vk::SubmitInfo2::default().signal_semaphore_infos(&good);
    let cmd = s.record(&vk::DependencyInfo::default(), OK);
    let mask = [vk::CommandBufferSubmitInfo::default()
        .command_buffer(cmd)
        .device_mask(2)];
    let unsupported = [point(sem, 2, S::GEOMETRY_SHADER)];
    let bad_index = [point(binary, 0, S::COPY).device_index(1)];
    let missing = vk::SubmitInfo2 {
        wait_semaphore_info_count: 1,
        ..Default::default()
    };
    for (bad, expected) in [
        (
            vk::SubmitInfo2::default().command_buffer_infos(&mask),
            INVALID,
        ),
        (
            vk::SubmitInfo2::default().signal_semaphore_infos(&unsupported),
            UNSUPPORTED,
        ),
        (
            vk::SubmitInfo2::default().wait_semaphore_infos(&bad_index),
            INVALID,
        ),
        (
            vk::SubmitInfo2::default().flags(vk::SubmitFlags::PROTECTED),
            UNSUPPORTED,
        ),
        (missing, INVALID),
    ] {
        assert_eq!(s.send(&[first, bad], fence), expected);
    }
    assert_eq!(s.send(&[first], foreign), INVALID);
    let other = [point(off.sem(Some(0)), 1, S::ALL_COMMANDS)];
    assert_eq!(
        s.send(
            &[
                first,
                vk::SubmitInfo2::default().signal_semaphore_infos(&other)
            ],
            fence
        ),
        INVALID
    );
    assert_eq!(unsafe { get_status(s.d, fence) }, R::NOT_READY);
    let missing_binary = [point(binary, 0, S::COMPUTE_SHADER)];
    assert_eq!(
        s.send(
            &[vk::SubmitInfo2::default().wait_semaphore_infos(&missing_binary)],
            fence
        ),
        INVALID
    );
    assert_eq!(s.send(&[first], fence), OK);
    assert_eq!(unsafe { wait(s.d, 1, &fence, 1, TIME) }, OK);
    assert_eq!(s.send(&[], fence), INVALID);
    assert_eq!(unsafe { reset(s.d, 1, &fence) }, OK);
    assert_eq!(s.send(&[first], fence), INVALID);
    assert_eq!(unsafe { get_status(s.d, fence) }, R::NOT_READY);
}

#[test]
fn partial_sync2_admission_reports_loss_to_all_waiters() {
    let mut s = Session::new(true);
    let d = s.d;
    let f = s.fence(false);
    let gate = s.sem(Some(0));
    let pending = [point(gate, 1, S::ALL_COMMANDS)];
    let batch = vk::SubmitInfo2::default().wait_semaphore_infos(&pending);
    std::thread::scope(|scope| {
        let observer = scope.spawn(move || unsafe { wait(d, 1, &f, 1, TIME) });
        assert_eq!(s.send(&[batch; 9], f), LOST);
        assert_eq!(observer.join().unwrap(), LOST);
    });
    assert_eq!(unsafe { get_status(d, f) }, LOST);
    assert_eq!(unsafe { reset(d, 1, &f) }, LOST);
    assert_eq!(s.send(&[], f), LOST);
}

#[test]
fn callbacks_are_confined_to_the_object_api_calls_on_the_application_thread() {
    use std::{
        alloc::{Layout, alloc, dealloc},
        collections::BTreeMap,
        thread::{self, ThreadId},
    };
    #[derive(Default)]
    struct Trace {
        events: Vec<(ThreadId, Instant, Option<vk::SystemAllocationScope>)>,
        live: BTreeMap<usize, Layout>,
    }
    unsafe extern "system" fn allocate(
        user: *mut c_void,
        size: usize,
        alignment: usize,
        scope: vk::SystemAllocationScope,
    ) -> *mut c_void {
        let Ok(layout) = Layout::from_size_align(size, alignment) else {
            return ptr::null_mut();
        };
        // SAFETY: the application owns trace until after device destruction.
        let mut trace = unsafe { &*user.cast::<Mutex<Trace>>() }.lock().unwrap();
        trace
            .events
            .push((thread::current().id(), Instant::now(), Some(scope)));
        let p = unsafe { alloc(layout) };
        if !p.is_null() {
            trace.live.insert(p.addr(), layout);
        }
        p.cast()
    }
    unsafe extern "system" fn free(user: *mut c_void, p: *mut c_void) {
        let mut trace = unsafe { &*user.cast::<Mutex<Trace>>() }.lock().unwrap();
        trace
            .events
            .push((thread::current().id(), Instant::now(), None));
        if let Some(layout) = trace.live.remove(&p.addr()) {
            unsafe { dealloc(p.cast(), layout) };
        }
    }
    let trace = Mutex::new(Trace::default());
    let mut session = Session::new(true);
    let gate = session.sem(Some(0));
    let d = session.d;
    let callbacks = vk::AllocationCallbacks::default()
        .user_data(ptr::from_ref(&trace).cast_mut().cast())
        .pfn_allocation(Some(allocate))
        .pfn_reallocation(Some(crate::tests::reallocate))
        .pfn_free(Some(free));
    let mut f = vk::Fence::null();
    let mut done = vk::Semaphore::null();
    // SAFETY: callback storage and user data outlive all sync objects.
    let windows = unsafe {
        let a = Instant::now();
        assert_eq!(
            fence(d, &vk::FenceCreateInfo::default(), &callbacks, &mut f),
            OK
        );
        let b = Instant::now();
        assert_eq!(
            semaphore(
                d,
                &vk::SemaphoreCreateInfo::default(),
                &callbacks,
                &mut done
            ),
            OK
        );
        let c = Instant::now();
        let wait_for = [point(gate, 2, S::COMPUTE_SHADER)];
        let finish = [point(done, 0, S::ALL_COMMANDS)];
        let info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_for)
            .signal_semaphore_infos(&finish);
        assert_eq!(session.send(&[info], f), OK);
        assert_eq!(get_status(d, f), R::NOT_READY);
        assert_eq!(
            signal(
                d,
                &vk::SemaphoreSignalInfo::default().semaphore(gate).value(2)
            ),
            OK
        );
        assert_eq!(wait(d, 1, &f, 1, TIME), OK);
        let e = Instant::now();
        destroy(d, done, &callbacks);
        let g = Instant::now();
        destroy(d, f, &callbacks);
        [a..=b, b..=c, e..=g, g..=Instant::now()]
    };
    drop(session);
    let trace = trace.into_inner().unwrap();
    assert!(trace.live.is_empty());
    assert_eq!(trace.events.len(), windows.len());
    for (i, (owner, at, scope)) in trace.events.iter().enumerate() {
        assert_eq!(*owner, thread::current().id());
        assert!(windows[i].contains(at));
        assert!(*scope == (i < 2).then_some(vk::SystemAllocationScope::OBJECT));
    }
}

#[test]
fn legacy_rejects_malformed_timeline_chains_and_preserves_fence_state() {
    let mut s = Session::new(true);
    let f = s.fence(false);
    let sems = [s.sem(Some(0))];
    let mut wrong = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&[1, 2]);
    let mut times = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&[1]);
    let valid = vk::SubmitInfo::default()
        .signal_semaphores(&sems)
        .push_next(&mut times);
    let bad = vk::SubmitInfo::default()
        .signal_semaphores(&sems)
        .push_next(&mut wrong);
    unsafe {
        assert_eq!(submit::legacy(s.q, 2, [valid, bad].as_ptr(), f), INVALID);
        assert_eq!(
            submit::legacy(
                s.q,
                1,
                &vk::SubmitInfo::default().signal_semaphores(&sems),
                f
            ),
            INVALID
        );
        assert_eq!(get_status(s.d, f), R::NOT_READY);
        assert_eq!(submit::legacy(s.q, 1, &valid, f), OK);
        assert_eq!(wait(s.d, 1, &f, 1, TIME), OK);
    }
}

#[test]
fn dependencies_validate_both_scopes_and_bound_buffer_ranges() {
    let s = Session::new(true);
    let d = s.d;
    let mut buffer = vk::Buffer::null();
    let memory = memory::fixture(64);
    unsafe {
        let info = vk::BufferCreateInfo::default()
            .size(64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        assert_eq!(
            resolve!(d, c"vkCreateBuffer", PFN_vkCreateBuffer)(d, &info, ptr::null(), &mut buffer),
            OK
        );
        assert_eq!(
            resolve!(d, c"vkBindBufferMemory", PFN_vkBindBufferMemory)(d, buffer, memory, 0),
            OK
        );
    }
    let host = vk::MemoryBarrier2::default()
        .src_stage_mask(S::HOST)
        .src_access_mask(A::HOST_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_STORAGE_READ);
    let valid = vk::BufferMemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_STORAGE_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(63)
        .size(vk::WHOLE_SIZE);
    let a = [host];
    let b = [valid];
    let cmd = s.record(
        &vk::DependencyInfo::default()
            .memory_barriers(&a)
            .buffer_memory_barriers(&b),
        OK,
    );
    assert_eq!(
        unsafe { cmd.get().unwrap().stream.state() },
        queue::State::Executable
    );
    for (barrier, error) in [
        (valid.size(2), INVALID),
        (valid.size(0), INVALID),
        (valid.offset(u64::MAX), INVALID),
        (valid.src_queue_family_index(0), UNSUPPORTED),
        (valid.dst_access_mask(A::HOST_READ), UNSUPPORTED),
        (valid.src_stage_mask(S::NONE), UNSUPPORTED),
    ] {
        s.record(
            &vk::DependencyInfo::default().buffer_memory_barriers(&[barrier]),
            error,
        );
    }
    s.record(
        &vk::DependencyInfo::default().image_memory_barriers(&[vk::ImageMemoryBarrier2::default()]),
        INVALID,
    );
    unsafe {
        buffer.release();
        memory.release();
    }
}

#[test]
fn binds_of_nothing_take_their_turn() {
    let mut s = Session::new(true);
    let (gate, end) = (s.sem(Some(0)), s.sem(None));
    let [bound, done] = [(); 2].map(|()| s.fence(false));
    let (waits, signals) = ([gate], [end]);
    // SAFETY: all handles live until the device is idle.
    unsafe {
        let bind = resolve!(s.d, c"vkQueueBindSparse", PFN_vkQueueBindSparse);
        let mut times = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[5]);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&waits)
            .signal_semaphores(&signals)
            .push_next(&mut times);
        assert_eq!(bind(s.q, 1, &info, bound), OK);
        let next = vk::SubmitInfo::default()
            .wait_semaphores(&signals)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::TRANSFER]);
        assert_eq!(submit::legacy(s.q, 1, &next, done), OK);
        assert_eq!(wait(s.d, 1, &done, 1, 0), R::TIMEOUT);
        let host = vk::SemaphoreSignalInfo::default().semaphore(gate).value(5);
        assert_eq!(signal(s.d, &host), OK);
        assert_eq!(wait(s.d, 2, [bound, done].as_ptr(), 1, TIME), OK);
        let buffers = [vk::SparseBufferMemoryBindInfo::default()];
        let info = vk::BindSparseInfo::default().buffer_binds(&buffers);
        assert_eq!(bind(s.q, 1, &info, vk::Fence::null()), UNSUPPORTED);
    }
}
