use super::*;
use vk::PipelineStageFlags as Old;

struct Event(vk::Device, vk::Event);
impl Event {
    fn new(d: vk::Device, only: bool) -> Self {
        let mut handle = vk::Event::null();
        let mut info = vk::EventCreateInfo::default();
        if only {
            info.flags = vk::EventCreateFlags::DEVICE_ONLY
        }
        unsafe {
            assert_eq!(
                resolve!(d, c"vkCreateEvent", PFN_vkCreateEvent)(
                    d,
                    &info,
                    ptr::null(),
                    &mut handle
                ),
                OK
            );
        }
        Self(d, handle)
    }
    fn get(&self) -> R {
        unsafe { resolve!(self.0, c"vkGetEventStatus", PFN_vkGetEventStatus)(self.0, self.1) }
    }
    fn set(&self) -> R {
        unsafe { resolve!(self.0, c"vkSetEvent", PFN_vkSetEvent)(self.0, self.1) }
    }
    fn reset(&self) -> R {
        unsafe { resolve!(self.0, c"vkResetEvent", PFN_vkResetEvent)(self.0, self.1) }
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            resolve!(self.0, c"vkDestroyEvent", PFN_vkDestroyEvent)(self.0, self.1, ptr::null());
        }
    }
}

fn run(s: &Session, commands: &[vk::CommandBuffer]) -> R {
    let info = vk::SubmitInfo::default().command_buffers(commands);
    unsafe { submit::legacy(s.q, 1, &info, vk::Fence::null()) }
}

fn consume(d: vk::Device, cmd: vk::CommandBuffer, events: &[vk::Event], stage: Old) {
    unsafe {
        resolve!(d, c"vkCmdWaitEvents", PFN_vkCmdWaitEvents)(
            cmd,
            events.len() as u32,
            events.as_ptr(),
            stage,
            Old::COMPUTE_SHADER,
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
        );
    }
}

#[test]
fn host_signal_is_tested_at_submit_and_cannot_be_supplied_after_admission() {
    let mut s = Session::new(true);
    let d = s.d;
    let host = Event::new(d, false);
    let wait_cmd = s.record_with(OK, |cmd| consume(d, cmd, &[host.1], Old::HOST));
    assert_eq!(host.get(), R::EVENT_RESET);
    assert_eq!(run(&s, &[wait_cmd]), INVALID);
    // Pre-signal after recording but before submitting the same executable.
    assert_eq!(host.set(), OK);
    assert_eq!(host.set(), OK);
    assert_eq!(host.get(), R::EVENT_SET);
    let modern = |src: S| {
        s.record_with(OK, |cmd| unsafe {
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(src)
                .src_access_mask(A::HOST_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_STORAGE_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&barriers);
            resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(cmd, 1, &host.1, &dep);
        })
    };
    let bad = modern(S::HOST | S::COMPUTE_SHADER);
    let valid = modern(S::HOST);
    assert_eq!(run(&s, &[wait_cmd, bad]), INVALID);
    // The rejected second command must not leave a host wait reservation.
    assert_eq!(host.reset(), OK);
    assert_eq!(host.set(), OK);
    let gate = s.sem(Some(0));
    let f = s.fence(false);
    let waits = [point(gate, 4, S::ALL_COMMANDS)];
    let commands =
        [wait_cmd, valid].map(|cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd));
    let batch = vk::SubmitInfo2::default()
        .wait_semaphore_infos(&waits)
        .command_buffer_infos(&commands);
    assert_eq!(s.send(&[batch], f), OK);
    assert_eq!(host.reset(), INVALID);
    assert_eq!(host.set(), INVALID);
    assert_eq!(host.get(), R::EVENT_SET);
    unsafe {
        assert_eq!(get_status(d, f), R::NOT_READY);
        assert_eq!(
            signal(
                d,
                &vk::SemaphoreSignalInfo::default().semaphore(gate).value(4)
            ),
            OK
        );
        assert_eq!(wait(d, 1, &f, 1, TIME), OK);
    }
    assert_eq!(host.reset(), OK);
    assert_eq!(run(&s, &[valid]), INVALID);
}

#[test]
fn deferred_set_wait_reset_and_replay_use_distinct_generations() {
    let mut s = Session::new(true);
    let d = s.d;
    let e = Event::new(d, false);
    let gate = s.sem(Some(0));
    let f = s.fence(false);
    let mut scope = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COPY)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_READ)];
    let setter = s.record_with(OK, |cmd| unsafe {
        let dep = vk::DependencyInfo::default().memory_barriers(&scope);
        resolve!(d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(cmd, e.1, &dep);
    });
    let consumer = |scope: &[vk::MemoryBarrier2<'_>]| {
        s.record_with(OK, |cmd| unsafe {
            let dep = vk::DependencyInfo::default().memory_barriers(scope);
            resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(cmd, 1, &e.1, &dep);
        })
    };
    let valid = consumer(&scope);
    scope[0].dst_access_mask = A::SHADER_STORAGE_WRITE;
    let mismatch = consumer(&scope);
    scope.fill(vk::MemoryBarrier2::default());
    let old = s.record_with(OK, |cmd| consume(d, cmd, &[e.1], Old::TRANSFER));
    let reset2 = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdResetEvent2", PFN_vkCmdResetEvent2)(cmd, e.1, S::ALL_COMMANDS);
    });
    assert_eq!(run(&s, &[setter, mismatch]), INVALID);
    assert_eq!(run(&s, &[setter, old]), INVALID);
    assert_eq!(run(&s, &[setter, reset2, valid]), INVALID);
    assert_eq!(e.get(), R::EVENT_RESET);
    let waits = [point(gate, 1, S::COMPUTE_SHADER)];
    let sets = [vk::CommandBufferSubmitInfo::default().command_buffer(setter)];
    assert_eq!(
        s.send(
            &[vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .command_buffer_infos(&sets)],
            f
        ),
        OK
    );
    // The matching wait is legal across submissions before the set actually executes.
    assert_eq!(run(&s, &[valid]), OK);
    assert_eq!(e.get(), R::EVENT_RESET);
    unsafe {
        assert_eq!(get_status(d, f), R::NOT_READY);
        assert_eq!(
            signal(
                d,
                &vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)
            ),
            OK
        );
        assert_eq!(queue_idle(s.q), OK);
    }
    assert_eq!(e.get(), R::EVENT_SET);
    for _ in 0..2 {
        assert_eq!(run(&s, &[reset2]), OK);
        assert_eq!(run(&s, &[valid]), INVALID);
        assert_eq!(run(&s, &[setter, valid]), OK);
        assert_eq!(unsafe { queue_idle(s.q) }, OK);
        assert_eq!(e.get(), R::EVENT_SET);
    }
}

#[test]
fn legacy_union_device_only_and_stale_recordings_are_checked() {
    let s = Session::new(true);
    let d = s.d;
    let host = Event::new(d, false);
    let device = Event::new(d, true);
    assert_eq!(device.get(), INVALID);
    assert_eq!(device.set(), INVALID);
    assert_eq!(device.reset(), INVALID);
    assert_eq!(host.set(), OK);
    let set = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdSetEvent", PFN_vkCmdSetEvent)(cmd, device.1, Old::COMPUTE_SHADER);
    });
    let missing = s.record_with(OK, |cmd| {
        consume(d, cmd, &[device.1, host.1], Old::COMPUTE_SHADER)
    });
    let both = s.record_with(OK, |cmd| {
        consume(d, cmd, &[device.1, host.1], Old::COMPUTE_SHADER | Old::HOST)
    });
    let wrong = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(
            cmd,
            1,
            &device.1,
            &vk::DependencyInfo::default(),
        );
    });
    let reset = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdResetEvent", PFN_vkCmdResetEvent)(cmd, device.1, Old::TRANSFER);
    });
    assert_eq!(run(&s, &[set, missing]), INVALID);
    assert_eq!(run(&s, &[set, wrong]), INVALID);
    assert_eq!(run(&s, &[set, both, reset]), OK);
    assert_eq!(unsafe { queue_idle(s.q) }, OK);
    assert_eq!(run(&s, &[both]), INVALID);
    drop(device);
    assert_eq!(run(&s, &[set]), INVALID);
}

#[test]
fn invalid_stages_zero_wait_and_disabled_sync2_invalidate_the_recording() {
    let s = Session::new(false);
    let d = s.d;
    let e = Event::new(d, false);
    unsafe {
        s.record_with(UNSUPPORTED, |cmd| {
            resolve!(d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(
                cmd,
                e.1,
                &vk::DependencyInfo::default(),
            )
        });
        s.record_with(UNSUPPORTED, |cmd| {
            resolve!(d, c"vkCmdResetEvent2", PFN_vkCmdResetEvent2)(cmd, e.1, S::COMPUTE_SHADER)
        });
        s.record_with(UNSUPPORTED, |cmd| {
            resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(
                cmd,
                1,
                &e.1,
                &vk::DependencyInfo::default(),
            )
        });
        s.record_with(UNSUPPORTED, |cmd| {
            resolve!(d, c"vkCmdSetEvent", PFN_vkCmdSetEvent)(cmd, e.1, Old::HOST)
        });
        s.record_with(INVALID, |cmd| {
            resolve!(d, c"vkCmdResetEvent", PFN_vkCmdResetEvent)(cmd, e.1, Old::empty())
        });
        s.record_with(INVALID, |cmd| consume(d, cmd, &[], Old::HOST));
        let enabled = Session::new(true);
        let d = enabled.d;
        let event = Event::new(d, false);
        // Pipeline image transitions are distinct from split event
        // dependencies. The latter must fail before touching an image.
        enabled.record_with(UNSUPPORTED, |cmd| {
            let images = [vk::ImageMemoryBarrier2::default()];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&images);
            resolve!(d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(cmd, event.1, &dep);
        });
        enabled.record_with(INVALID, |cmd| {
            resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(cmd, 0, ptr::null(), ptr::null())
        });
        enabled.record_with(INVALID, |cmd| {
            let scope = [vk::MemoryBarrier2::default().src_stage_mask(S::HOST)];
            let dep = vk::DependencyInfo::default().memory_barriers(&scope);
            resolve!(d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(cmd, event.1, &dep);
        });
    }
}

#[test]
fn rejected_queue_admission_rolls_back_a_planned_signal() {
    let mut s = Session::new(true);
    let d = s.d;
    let gate = s.sem(Some(0));
    let e = Event::new(d, false);
    let blocked = [point(gate, 1, S::ALL_COMMANDS)];
    let batch = vk::SubmitInfo2::default().wait_semaphore_infos(&blocked);
    assert_eq!(s.send(&[batch; 8], vk::Fence::null()), OK);
    let set = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdSetEvent", PFN_vkCmdSetEvent)(cmd, e.1, Old::COMPUTE_SHADER);
    });
    assert_eq!(run(&s, &[set]), OOM);
    assert_eq!(e.get(), R::EVENT_RESET);
    assert_eq!(e.set(), OK);
    assert_eq!(e.reset(), OK);
    unsafe {
        assert_eq!(
            signal(
                d,
                &vk::SemaphoreSignalInfo::default().semaphore(gate).value(1)
            ),
            OK
        );
        assert_eq!(queue_idle(s.q), OK);
    }
    assert_eq!(e.get(), R::EVENT_RESET);
}

#[test]
fn buffer_scopes_match_exactly_and_stale_bindings_invalidate_replay() {
    let s = Session::new(true);
    let d = s.d;
    let e = Event::new(d, false);
    let mut buffer = vk::Buffer::null();
    let memory = memory::fixture(64);
    // SAFETY: recorder-only memory is used to check identities and ranges.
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
    let record = |setter: bool, offset: u64| {
        s.record_with(OK, |cmd| unsafe {
            let scopes = [vk::BufferMemoryBarrier2::default()
                .buffer(buffer)
                .offset(offset)
                .size(4)
                .src_stage_mask(S::COMPUTE_SHADER)
                .src_access_mask(A::SHADER_STORAGE_WRITE)
                .dst_stage_mask(S::COPY)
                .dst_access_mask(A::TRANSFER_READ)];
            let info = vk::DependencyInfo::default().buffer_memory_barriers(&scopes);
            if setter {
                resolve!(d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(cmd, e.1, &info);
            } else {
                resolve!(d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(cmd, 1, &e.1, &info);
            }
        })
    };
    let setter = record(true, 0);
    let different = record(false, 4);
    let matching = record(false, 0);
    assert_eq!(run(&s, &[setter, different]), INVALID);
    assert_eq!(run(&s, &[setter, matching]), OK);
    assert_eq!(unsafe { queue_idle(s.q) }, OK);
    assert_eq!(e.get(), R::EVENT_SET);
    unsafe {
        buffer.release();
        memory.release();
    }
    assert_eq!(run(&s, &[matching]), INVALID);
}

#[test]
fn lost_queue_cannot_publish_a_deferred_set() {
    let mut s = Session::new(true);
    let d = s.d;
    let gate = s.sem(Some(0));
    let e = Event::new(d, false);
    let setter = s.record_with(OK, |cmd| unsafe {
        resolve!(d, c"vkCmdSetEvent", PFN_vkCmdSetEvent)(cmd, e.1, Old::COMPUTE_SHADER);
    });
    let waits = [point(gate, 1, S::COMPUTE_SHADER)];
    let operations = [vk::CommandBufferSubmitInfo::default().command_buffer(setter)];
    let blocked = vk::SubmitInfo2::default().wait_semaphore_infos(&waits);
    let mut batches = [blocked; 9];
    batches[0] = blocked.command_buffer_infos(&operations);
    assert_eq!(s.send(&batches, vk::Fence::null()), LOST);
    assert_eq!(e.get(), LOST);
    assert_eq!(e.set(), LOST);
    assert_eq!(e.reset(), LOST);
}
