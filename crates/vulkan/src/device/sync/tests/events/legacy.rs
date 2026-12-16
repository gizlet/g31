//! Legacy waits own one shared dependency for the entire event array.
//! Exercise the ICD's public PFNs without any execution backend.
use super::*;
use vk::{
    AccessFlags as Access, ImageLayout as L, ImageMemoryBarrier as Barrier, ImageUsageFlags as U,
};

const DST: L = L::TRANSFER_DST_OPTIMAL;
const SRC: L = L::TRANSFER_SRC_OPTIMAL;

struct Target {
    d: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    binding: Arc<image::Binding>,
}
impl Target {
    fn new(s: &Session) -> Self {
        // SAFETY: the enclosing session outlives the recorder-only image.
        unsafe {
            let d = ash::Device::load_with(
                |n| proc_addr(s.d, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                s.d,
            );
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .extent(vk::Extent3D {
                            width: 8,
                            height: 4,
                            depth: 1,
                        })
                        .mip_levels(2)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED),
                    None,
                )
                .unwrap();
            let memory = memory::fixture(4096);
            d.bind_image_memory(image, memory, 64).unwrap();
            let binding = image
                .get()
                .unwrap()
                .binding(s.d, U::empty())
                .unwrap()
                .clone();
            Self {
                d,
                image,
                memory,
                binding,
            }
        }
    }
    fn barrier(&self, old: L, new: L) -> Barrier<'static> {
        Barrier::default()
            .image(self.image)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(old)
            .new_layout(new)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(1)
                    .level_count(1)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS),
            )
            .dst_access_mask(Access::TRANSFER_WRITE)
    }
    fn check(&self, second: L) {
        for (mip, expected) in [L::UNDEFINED, second].into_iter().enumerate() {
            let layout = *self.binding.layout_at(mip as u32).unwrap().lock().unwrap();
            assert_eq!(layout.as_raw(), expected.as_raw());
        }
    }
}
impl Drop for Target {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_image(self.image, None);
            self.d.free_memory(self.memory, None);
        }
    }
}

fn set(s: &Session, event: &Event) -> vk::CommandBuffer {
    s.record_with(OK, |c| unsafe {
        resolve!(s.d, c"vkCmdSetEvent", PFN_vkCmdSetEvent)(c, event.1, Old::TRANSFER);
    })
}

fn wait_for(
    s: &Session,
    events: &[vk::Event],
    source: Old,
    barriers: &[Barrier<'_>],
    expected: R,
) -> vk::CommandBuffer {
    s.record_with(expected, |cmd| unsafe {
        resolve!(s.d, c"vkCmdWaitEvents", PFN_vkCmdWaitEvents)(
            cmd,
            events.len() as u32,
            events.as_ptr(),
            source,
            Old::TRANSFER,
            0,
            ptr::null(),
            0,
            ptr::null(),
            barriers.len() as u32,
            barriers.as_ptr(),
        );
    })
}

#[test]
fn mixed_signal_union_and_shared_layout_are_rechecked_on_each_replay() {
    for sync2 in [false, true] {
        let s = Session::configured(sync2, true);
        let a = Target::new(&s);
        let host = Event::new(s.d, false);
        let event = Event::new(s.d, false);
        let set = set(&s, &event);
        let mut handles = [event.1, host.1];
        let mut images = [a.barrier(L::UNDEFINED, DST)];
        let both = Old::TRANSFER | Old::HOST;
        let valid = wait_for(&s, &handles, both, &images, OK);
        let wrong = [Old::TRANSFER, Old::HOST, both | Old::COMPUTE_SHADER]
            .map(|mask| wait_for(&s, &handles, mask, &images, OK));
        handles.fill(vk::Event::null());
        images.fill(Barrier::default());
        assert_eq!(run(&s, &[set, valid]), INVALID);
        assert_eq!(host.set(), OK);
        for wait in wrong {
            assert_eq!(run(&s, &[set, wait]), INVALID);
            assert_eq!(event.get(), R::EVENT_RESET);
            a.check(L::UNDEFINED);
        }
        assert_eq!(run(&s, &[set]), OK);
        assert_eq!(unsafe { queue_idle(s.q) }, OK);
        a.check(L::UNDEFINED);
        assert_eq!(run(&s, &[valid]), OK);
        assert_eq!(unsafe { queue_idle(s.q) }, OK);
        a.check(DST);
        assert_eq!(event.reset(), OK);
        assert_eq!(run(&s, &[valid]), INVALID);
        assert_eq!(run(&s, &[set, valid]), OK);
        assert_eq!(unsafe { queue_idle(s.q) }, OK);
        a.check(DST);
    }
}

#[test]
fn old_layout_and_alias_rules_follow_the_enabled_synchronization_model() {
    for sync2 in [false, true] {
        let s = Session::configured(sync2, true);
        let a = Target::new(&s);
        let host = Event::new(s.d, false);
        assert_eq!(host.set(), OK);
        let encode = |b, expected| wait_for(&s, &[host.1], Old::HOST, &[b], expected);
        let same = encode(a.barrier(SRC, SRC), OK);
        assert_eq!(run(&s, &[same]), if sync2 { OK } else { INVALID });
        if sync2 {
            assert_eq!(unsafe { queue_idle(s.q) }, OK);
        }
        let unspecified = encode(
            a.barrier(L::UNDEFINED, L::UNDEFINED),
            if sync2 { OK } else { UNSUPPORTED },
        );
        let generic = encode(
            a.barrier(L::UNDEFINED, L::READ_ONLY_OPTIMAL),
            if sync2 { OK } else { UNSUPPORTED },
        );
        if sync2 {
            assert_eq!(run(&s, &[unspecified, generic]), OK);
            assert_eq!(unsafe { queue_idle(s.q) }, OK);
            a.check(L::READ_ONLY_OPTIMAL);
        } else {
            a.check(L::UNDEFINED);
        }
    }
}

#[test]
fn conflicting_layout_malformed_range_and_wrong_signal_api_cannot_publish() {
    let s = Session::configured(true, true);
    let a = Target::new(&s);
    let other = Session::configured(true, true);
    let foreign = Target::new(&other);
    let e = Event::new(s.d, false);
    let b = a.barrier(L::UNDEFINED, DST);
    let check = |images: &[Barrier<'_>], r| wait_for(&s, &[e.1], Old::TRANSFER, images, r);
    check(&[b, b.new_layout(SRC)], INVALID);
    check(&[b.image(foreign.image)], INVALID);
    check(
        &[b.subresource_range(b.subresource_range.base_mip_level(2))],
        INVALID,
    );
    check(&[b.src_queue_family_index(0)], UNSUPPORTED);
    check(&[b.dst_access_mask(Access::HOST_READ)], UNSUPPORTED);
    check(&[b.src_access_mask(Access::SHADER_WRITE)], UNSUPPORTED);
    let modern = s.record_with(OK, |c| unsafe {
        a.d.cmd_set_event2(c, e.1, &Default::default())
    });
    let legacy = check(&[b], OK);
    assert_eq!(run(&s, &[modern, legacy]), INVALID);
    assert_eq!(e.get(), R::EVENT_RESET);
    a.check(L::UNDEFINED);
    let wrong = check(&[b.old_layout(SRC)], OK);
    assert_eq!(run(&s, &[set(&s, &e), wrong]), INVALID);
    a.check(L::UNDEFINED);
    assert_eq!(e.get(), R::EVENT_RESET);
}

#[test]
fn stale_image_storage_or_buffer_generation_cannot_reuse_a_legacy_dependency() {
    for dead in 0..3 {
        let s = Session::configured(false, true);
        let mut a = Target::new(&s);
        let e = Event::new(s.d, false);
        let setter = set(&s, &e);
        // SAFETY: stale handles occur only in the sealed command. Its
        // references are weak even if the fixture pins the allocation.
        unsafe {
            let d = &a.d;
            let memory = memory::fixture(128);
            let mut buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(64)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buffer, memory, 0).unwrap();
            let wait = s.record_with(OK, |c| {
                let src = Old::TRANSFER;
                d.cmd_wait_events(
                    c,
                    &[e.1],
                    src,
                    src,
                    &[vk::MemoryBarrier::default().src_access_mask(Access::TRANSFER_WRITE)],
                    &[vk::BufferMemoryBarrier::default()
                        .buffer(buffer)
                        .offset(60)
                        .size(vk::WHOLE_SIZE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_access_mask(Access::TRANSFER_READ)],
                    &[a.barrier(L::UNDEFINED, DST)],
                );
            });
            assert_eq!(run(&s, &[setter, wait]), OK);
            assert_eq!(queue_idle(s.q), OK);
            assert_eq!(e.reset(), OK);
            match dead {
                0 => d.destroy_image(std::mem::take(&mut a.image), None),
                1 => d.free_memory(std::mem::take(&mut a.memory), None),
                _ => d.destroy_buffer(std::mem::take(&mut buffer), None),
            }
            assert_eq!(run(&s, &[setter, wait]), INVALID);
            assert_eq!(e.get(), R::EVENT_RESET);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
        }
    }
}

#[test]
fn legacy_secondary_held_by_timeline_does_not_commit_after_cancellation() {
    let mut s = Session::configured(true, true);
    let gate = s.sem(Some(0));
    let a = Target::new(&s);
    let e = Event::new(s.d, false);
    unsafe {
        let d = &a.d;
        let child = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(s.pool)
                    .level(vk::CommandBufferLevel::SECONDARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(
            child,
            &vk::CommandBufferBeginInfo::default().inheritance_info(&Default::default()),
        )
        .unwrap();
        d.cmd_wait_events(
            child,
            &[e.1],
            Old::TRANSFER,
            Old::TRANSFER,
            &[],
            &[],
            &[a.barrier(L::UNDEFINED, DST)],
        );
        d.end_command_buffer(child).unwrap();
        let primary = s.record_with(OK, |c| {
            d.cmd_set_event(c, e.1, Old::TRANSFER);
            d.cmd_execute_commands(c, &[child]);
        });
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(primary)];
        let waits = [point(gate, 1, S::ALL_COMMANDS)];
        assert_eq!(
            s.send(
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&commands)
                    .wait_semaphore_infos(&waits)],
                vk::Fence::null()
            ),
            OK
        );
        a.check(L::UNDEFINED);
        assert_eq!(e.get(), R::EVENT_RESET);
        s.d.get().unwrap().queue.backend.sync().lose();
        a.check(L::UNDEFINED);
    }
}

#[test]
fn expanded_mips_still_cost_budget_even_for_repeated_identical_barriers() {
    let s = Session::configured(false, true);
    let a = Target::new(&s);
    let e = Event::new(s.d, false);
    let b = a.barrier(L::UNDEFINED, DST);
    let full = b.subresource_range(b.subresource_range.base_mip_level(0).level_count(2));
    let scopes = vec![full; queue::MAX_OPS / 2];
    wait_for(&s, &[e.1], Old::TRANSFER, &scopes, OOM);
    assert_eq!(e.get(), R::EVENT_RESET);
    a.check(L::UNDEFINED);
}
