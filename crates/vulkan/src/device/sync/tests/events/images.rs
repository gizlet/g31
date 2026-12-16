//! No render node. Exercise the public commands, queue and ordered event
//! reservations with the same weak image generations as real submissions.
use super::*;
mod retirement;
use vk::{ImageLayout as L, ImageMemoryBarrier2 as Barrier, ImageUsageFlags as U};

const READ: L = L::TRANSFER_SRC_OPTIMAL;
const WRITE: L = L::TRANSFER_DST_OPTIMAL;

struct Image {
    d: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    pin: Arc<image::Binding>,
}

impl Image {
    fn new(s: &Session) -> Self {
        // SAFETY: Session owns the device. The mock allocation cannot start a job.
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
                        .array_layers(1)
                        .mip_levels(3)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(
                            U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED | U::COLOR_ATTACHMENT,
                        ),
                    None,
                )
                .unwrap();
            let memory = memory::fixture(8192);
            d.bind_image_memory(image, memory, 64).unwrap();
            let pin = image
                .get()
                .unwrap()
                .binding(s.d, U::empty())
                .unwrap()
                .clone();
            Self {
                d,
                image,
                memory,
                pin,
            }
        }
    }
    fn barrier(&self, old: L, new: L) -> Barrier<'static> {
        Barrier::default()
            .image(self.image)
            .old_layout(old)
            .new_layout(new)
            .src_stage_mask(S::COPY)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(1)
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .layer_count(1),
            )
    }
    fn check(&self, committed: L, tail: L) {
        for n in 0..3 {
            let actual = *self.pin.layout_at(n).unwrap().lock().unwrap();
            let projected = self.pin.projected.read(&self.pin, n).unwrap().0;
            let expected = if n == 0 {
                (L::UNDEFINED, L::UNDEFINED)
            } else {
                (committed, tail)
            };
            assert_eq!(
                (actual.as_raw(), projected.as_raw()),
                (expected.0.as_raw(), expected.1.as_raw())
            );
        }
    }
    fn idle(&self, s: &Session) {
        unsafe {
            self.d.queue_wait_idle(s.q).unwrap();
        }
    }
}
impl Drop for Image {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_image(self.image, None);
            self.d.free_memory(self.memory, None);
        }
    }
}

fn split(s: &Session, e: &Event, b: Barrier<'_>, set: bool) -> vk::CommandBuffer {
    s.record_with(OK, |cmd| unsafe {
        let barriers = [b];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        if set {
            resolve!(s.d, c"vkCmdSetEvent2", PFN_vkCmdSetEvent2)(cmd, e.1, &dep);
        } else {
            resolve!(s.d, c"vkCmdWaitEvents2", PFN_vkCmdWaitEvents2)(cmd, 1, &e.1, &dep);
        }
    })
}
fn layout(s: &Session, b: Barrier<'_>) -> vk::CommandBuffer {
    s.record(
        &vk::DependencyInfo::default().image_memory_barriers(&[b]),
        OK,
    )
}

#[test]
fn setter_preserves_layout_and_wait_compares_identity_and_exact_public_fields() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let other = Image::new(&s);
    let event = Event::new(s.d, false);
    let init = layout(&s, a.barrier(L::UNDEFINED, WRITE));
    let b = a.barrier(WRITE, READ);
    let set = split(&s, &event, b, true);
    assert_eq!(run(&s, &[init, set]), OK);
    a.idle(&s);
    assert_eq!(event.get(), R::EVENT_SET);
    a.check(WRITE, WRITE);
    for wrong in [
        b.image(other.image),
        b.old_layout(L::UNDEFINED),
        b.new_layout(L::GENERAL),
        b.src_stage_mask(S::ALL_TRANSFER),
        b.dst_stage_mask(S::ALL_TRANSFER),
        b.src_access_mask(A::empty()),
        b.dst_access_mask(A::empty()),
        b.src_queue_family_index(0).dst_queue_family_index(0),
        b.subresource_range(b.subresource_range.level_count(2)),
        b.subresource_range(b.subresource_range.layer_count(vk::REMAINING_ARRAY_LAYERS)),
    ] {
        assert_eq!(run(&s, &[split(&s, &event, wrong, false)]), INVALID);
        a.check(WRITE, WRITE);
    }
    let wait = split(&s, &event, b, false);
    let conflict = layout(&s, a.barrier(WRITE, L::GENERAL));
    assert_eq!(run(&s, &[wait, conflict]), INVALID);
    a.check(WRITE, WRITE);
    assert_eq!(run(&s, &[wait]), OK);
    a.idle(&s);
    a.check(READ, READ);
    assert_eq!(run(&s, &[wait]), INVALID);
    assert_eq!(event.reset(), OK);
}

#[test]
fn host_wait_needs_a_prior_host_signal_and_no_device_source() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let event = Event::new(s.d, false);
    let host = a
        .barrier(L::GENERAL, READ)
        .src_stage_mask(S::HOST)
        .src_access_mask(A::HOST_WRITE);
    let wait = split(&s, &event, host, false);
    assert_eq!(
        run(&s, &[layout(&s, a.barrier(L::UNDEFINED, L::GENERAL))]),
        OK
    );
    assert_eq!(run(&s, &[wait]), INVALID);
    assert_eq!(event.set(), OK);
    for wrong in [
        host.src_stage_mask(S::HOST | S::COPY),
        host.src_stage_mask(S::COPY)
            .src_access_mask(A::TRANSFER_WRITE),
    ] {
        assert_eq!(run(&s, &[split(&s, &event, wrong, false)]), INVALID);
    }
    assert_eq!(run(&s, &[wait]), OK);
    a.idle(&s);
    a.check(READ, READ);
    for wrong in [
        host,
        a.barrier(READ, WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ),
    ] {
        s.record_with(INVALID, |cmd| unsafe {
            a.d.cmd_set_event2(
                cmd,
                event.1,
                &vk::DependencyInfo::default().image_memory_barriers(&[wrong]),
            );
        });
    }
}

#[test]
fn ordered_layout_projections_survive_only_successful_wait_retirement() {
    for cancel in [false, true] {
        let mut s = Session::configured(true, true);
        let gate = s.sem(Some(0));
        let fence = s.fence(false);
        let a = Image::new(&s);
        let event = Event::new(s.d, false);
        let b = a.barrier(L::UNDEFINED, READ);
        let commands = [split(&s, &event, b, true), split(&s, &event, b, false)]
            .map(|cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd));
        let waits = [point(gate, 1, S::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&commands)
            .wait_semaphore_infos(&waits);
        assert_eq!(s.send(&[submit], fence), OK);
        a.check(L::UNDEFINED, READ);
        assert_eq!(event.get(), R::EVENT_RESET);
        assert_eq!(
            run(&s, &[layout(&s, a.barrier(WRITE, L::GENERAL))]),
            INVALID
        );
        assert_eq!(run(&s, &[layout(&s, a.barrier(READ, L::GENERAL))]), OK);
        a.check(L::UNDEFINED, L::GENERAL);
        unsafe {
            if cancel {
                s.d.get().unwrap().queue.backend.sync().lose();
                a.check(L::UNDEFINED, L::UNDEFINED);
            } else {
                a.d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
                    .unwrap();
                a.idle(&s);
                a.check(L::GENERAL, L::GENERAL);
                assert_eq!(event.get(), R::EVENT_SET);
            }
        }
    }
}

#[test]
fn shared_secondary_snapshots_each_dependency_and_replay_uses_fresh_reservations() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let e = Event::new(s.d, false);
    let d = &a.d;
    // SAFETY: the session retains both secondary generations through each replay.
    unsafe {
        let child = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(s.pool)
                    .level(vk::CommandBufferLevel::SECONDARY)
                    .command_buffer_count(2),
            )
            .unwrap();
        let inheritance = vk::CommandBufferInheritanceInfo::default();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
            .inheritance_info(&inheritance);
        for (i, &c) in child.iter().enumerate() {
            d.begin_command_buffer(c, &begin).unwrap();
            let mut images = [a.barrier(L::GENERAL, READ)];
            let info = vk::DependencyInfo::default().image_memory_barriers(&images);
            if i == 0 {
                d.cmd_set_event2(c, e.1, &info);
            } else {
                d.cmd_wait_events2(c, &[e.1], &[info]);
                d.cmd_reset_event2(c, e.1, S::ALL_COMMANDS);
            }
            images.fill(Barrier::default());
            d.end_command_buffer(c).unwrap();
        }
        let primaries = [0, 1].map(|_| {
            s.record_with(OK, |c| {
                d.cmd_pipeline_barrier2(
                    c,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(&[a.barrier(L::UNDEFINED, L::GENERAL)]),
                );
                d.cmd_execute_commands(c, &child);
            })
        });
        for _ in 0..3 {
            assert_eq!(run(&s, &primaries), OK);
            a.idle(&s);
            assert_eq!(e.get(), R::EVENT_RESET);
            a.check(READ, READ);
        }
        d.reset_command_buffer(child[1], vk::CommandBufferResetFlags::empty())
            .unwrap();
        assert_eq!(run(&s, &primaries), INVALID);
        a.check(READ, READ);
    }
}

#[test]
fn one_wait_cannot_chain_conflicting_transitions_or_accept_a_partial_event_list() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let x = Event::new(s.d, false);
    let y = Event::new(s.d, false);
    let b = a.barrier(WRITE, READ);
    let set_x = split(&s, &x, b, true);
    let set_y = split(&s, &y, b, true);
    let other = b.new_layout(L::GENERAL);
    let different = split(&s, &y, other, true);
    let wait = |other| {
        s.record_with(OK, |cmd| unsafe {
            let first = [b];
            let second = [other];
            let deps = [
                vk::DependencyInfo::default().image_memory_barriers(&first),
                vk::DependencyInfo::default().image_memory_barriers(&second),
            ];
            a.d.cmd_wait_events2(cmd, &[x.1, y.1], &deps);
        })
    };
    let init = layout(&s, a.barrier(L::UNDEFINED, WRITE));
    let both = wait(b);
    assert_eq!(run(&s, &[init, set_x, both]), INVALID);
    assert_eq!(run(&s, &[init, set_x, different, wait(other)]), INVALID);
    assert_eq!(run(&s, &[init, set_x, different, both]), INVALID);
    a.check(L::UNDEFINED, L::UNDEFINED);
    assert_eq!(x.get(), R::EVENT_RESET);
    assert_eq!(y.get(), R::EVENT_RESET);
    let duplicate = vk::DependencyInfo::default();
    s.record_with(INVALID, |cmd| unsafe {
        a.d.cmd_set_event2(cmd, x.1, &duplicate.image_memory_barriers(&[b, other]));
    });
    assert_eq!(run(&s, &[init, set_x, set_y, both]), OK);
    a.idle(&s);
    a.check(READ, READ);
}

#[test]
fn stale_image_or_allocation_refuses_an_old_command_even_with_storage_pinned() {
    for free in [false, true] {
        let s = Session::configured(true, true);
        let mut a = Image::new(&s);
        let e = Event::new(s.d, false);
        let b = a.barrier(L::UNDEFINED, READ);
        let commands = [split(&s, &e, b, true), split(&s, &e, b, false)];
        assert_eq!(run(&s, &commands), OK);
        a.idle(&s);
        assert_eq!(e.reset(), OK);
        unsafe {
            if free {
                a.d.free_memory(std::mem::take(&mut a.memory), None);
            } else {
                a.d.destroy_image(std::mem::take(&mut a.image), None);
            }
        }
        assert!(!a.pin.live());
        let replacement = Image::new(&s);
        assert_eq!(run(&s, &commands), INVALID);
        replacement.check(L::UNDEFINED, L::UNDEFINED);
        assert_eq!(e.get(), R::EVENT_RESET);
    }
}

#[test]
fn wait_and_render_consumer_reject_replaced_view_before_publishing_any_event() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let e = Event::new(s.d, false);
    let d = &a.d;
    let single = a.barrier(L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL);
    let b = single.subresource_range(single.subresource_range.base_mip_level(0).level_count(1));
    let format = vk::Format::R8G8B8A8_UNORM;
    let view = vk::ImageViewCreateInfo::default()
        .image(a.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(b.subresource_range.level_count(1));
    // SAFETY: the view is valid while recording. This isolated fixture
    // invalidates it before replay and must never reach a render job.
    unsafe {
        let target = d.create_image_view(&view, None).unwrap();
        let commands = [
            split(&s, &e, b, true),
            split(&s, &e, b, false),
            s.record_with(OK, |cmd| {
                let attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(target)
                    .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let area = vk::Rect2D::default().extent(vk::Extent2D {
                    width: 8,
                    height: 4,
                });
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&attachments),
                );
                d.cmd_end_rendering(cmd);
            }),
        ];
        d.destroy_image_view(target, None);
        let replacement = d.create_image_view(&view, None).unwrap();
        assert_eq!(run(&s, &commands), INVALID);
        assert_eq!(e.get(), R::EVENT_RESET);
        a.check(L::UNDEFINED, L::UNDEFINED);
        d.destroy_image_view(replacement, None);
    }
}

#[test]
fn equal_layout_is_memory_only_and_invalid_shapes_fail_at_record_time() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let e = Event::new(s.d, false);
    let same = a.barrier(L::UNDEFINED, L::UNDEFINED);
    let b = a.barrier(L::UNDEFINED, WRITE);
    let commands = [
        layout(&s, b),
        split(&s, &e, same, true),
        split(&s, &e, same, false),
    ];
    assert_eq!(run(&s, &commands), OK);
    a.idle(&s);
    a.check(WRITE, WRITE);
    for invalid in [
        b.subresource_range(b.subresource_range.base_mip_level(3)),
        b.subresource_range(b.subresource_range.level_count(u32::MAX - 1)),
        b.subresource_range(b.subresource_range.layer_count(2)),
        b.subresource_range(b.subresource_range.aspect_mask(vk::ImageAspectFlags::DEPTH)),
    ] {
        s.record_with(INVALID, |cmd| unsafe {
            a.d.cmd_set_event2(
                cmd,
                e.1,
                &vk::DependencyInfo::default().image_memory_barriers(&[invalid]),
            );
        });
    }
    for unsupported in [b.dst_access_mask(A::HOST_READ), b.dst_queue_family_index(1)] {
        s.record_with(UNSUPPORTED, |cmd| unsafe {
            a.d.cmd_wait_events2(
                cmd,
                &[e.1],
                &[vk::DependencyInfo::default().image_memory_barriers(&[unsupported])],
            );
        });
    }
}

#[test]
fn full_queue_discards_image_and_signal_reservations_then_replay_can_succeed() {
    let mut s = Session::configured(true, true);
    let gate = s.sem(Some(0));
    let a = Image::new(&s);
    let e = Event::new(s.d, false);
    let b = a.barrier(L::UNDEFINED, READ);
    let commands = [split(&s, &e, b, true), split(&s, &e, b, false)];
    let blocked = [point(gate, 1, S::ALL_COMMANDS)];
    let wait = vk::SubmitInfo2::default().wait_semaphore_infos(&blocked);
    assert_eq!(s.send(&[wait; 8], vk::Fence::null()), OK);
    assert_eq!(run(&s, &commands), OOM);
    a.check(L::UNDEFINED, L::UNDEFINED);
    assert_eq!(e.get(), R::EVENT_RESET);
    assert_eq!(e.reset(), OK);
    unsafe {
        a.d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
            .unwrap();
    }
    a.idle(&s);
    assert_eq!(run(&s, &commands), OK);
    a.idle(&s);
    a.check(READ, READ);
}

#[test]
fn per_level_reservations_count_towards_the_expanded_command_budget() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let e = Event::new(s.d, false);
    let images = vec![a.barrier(L::UNDEFINED, READ); queue::MAX_OPS / 2];
    s.record_with(OOM, |cmd| unsafe {
        a.d.cmd_set_event2(
            cmd,
            e.1,
            &vk::DependencyInfo::default().image_memory_barriers(&images),
        );
    });
    a.check(L::UNDEFINED, L::UNDEFINED);
}
