use super::*;
use g31_abi::{FRAME_DECLINED, OCCLUSION_RETRY};
const FBO: u32 = 0x8d40;

fn extension() -> &'static g31_abi::FrameHandoff {
    // SAFETY: the static table has process lifetime and its full backing.
    unsafe { crate::TABLE.frame_handoff().unwrap() }
}

fn attach() -> impl FnOnce(bool) + Send + 'static {
    let (token, notify) = running::Running::mock();
    current(|c| {
        assert!(!pending(c));
        c.inputs.detached.push(Pass {
            token,
            outputs: None,
            extra_outputs: SmallIds::new(),
            fence: None,
            write_slot: None,
            held_slot: None,
            worker: None,
            extra_held: SmallIds::new(),
            reads: SmallIds::new(),
            leases_transferred: false,
            deferred_write: false,
            held_deferred_steal: false,
            superseded: false,
            job: false,
        });
        Ok(())
    });
    notify
}

fn existing() -> u32 {
    let api = &extension().base.base.base;
    // SAFETY: the core owns this matching command and the one-element output.
    unsafe {
        let gl = &*super::super::super::dispatch::table();
        let generate: unsafe extern "C" fn(i32, *mut u32) =
            std::mem::transmute((gl.get_proc)(c"glGenFramebuffers".as_ptr()));
        let mut name = 0;
        generate(1, &mut name);
        assert_ne!(name, 0);
        (api.bind)(FBO, name);
        assert!((api.bound)(false));
        (api.bind)(FBO, 0);
        assert!(!(api.bound)(false));
        name
    }
}

#[test]
fn the_frame_tail_requires_every_parent_feature() {
    let ext = extension();
    // SAFETY: both frame callbacks refer to the resident core object.
    assert!(std::ptr::eq(&ext.base, unsafe {
        crate::TABLE.frame_replay().unwrap()
    }));
    for bit in [
        g31_abi::GL_FRAME_HANDOFF,
        g31_abi::GL_COMPUTE,
        g31_abi::FRAMEBUFFER,
        g31_abi::GL_PIXEL_TRANSFER,
        g31_abi::GL_FRAME_BLIT,
        g31_abi::GL_COPY_TEX,
        g31_abi::GL_COPY_LIST,
        g31_abi::GL_OCCLUSION,
        g31_abi::LEGACY_STATE,
    ] {
        let api = g31_abi::Api {
            header: g31_abi::Header::new(crate::TABLE.header.features & !bit),
            ..crate::TABLE
        };
        // SAFETY: removing a feature cannot enlarge the backing allocation.
        assert!(unsafe { api.frame_handoff() }.is_none());
    }
}

#[test]
fn only_an_existing_fbo_can_start_during_an_unfinished_pass() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let ext = extension();
    let fb = &ext.base.base.base;
    let name = existing();
    current(|c| {
        c.fbo_handoff = Mode::Off;
        Ok(())
    });
    let done = attach();
    assert!(super::super::pending());
    assert_eq!((ext.try_bind)(FBO, name), FRAME_DECLINED);
    current(|c| {
        c.fbo_handoff = Mode::Single;
        Ok(())
    });
    assert_eq!((ext.try_bind)(FBO, name + 1), FRAME_DECLINED);
    assert_eq!((ext.try_bind)(0x8ca8, name), FRAME_DECLINED);
    assert_eq!((ext.try_bind)(0x8ca9, name), FRAME_DECLINED);
    assert_eq!((ext.try_bind)(FBO, 0), FRAME_DECLINED);
    assert!(!(fb.bound)(true));
    assert_eq!((ext.try_bind)(FBO, name), 0);
    assert!((fb.bound)(true) && (fb.bound)(false));
    assert!(super::super::pending());
    assert_eq!(stream::before_flush(false), Some(OCCLUSION_RETRY));
    assert_eq!((ext.try_bind)(FBO, 0), FRAME_DECLINED);
    done(true);
    assert_eq!(storage::finish(), 0);
    assert!(!super::super::pending());
    assert_eq!(error(), 0);
}

#[test]
fn nobody_waits_for_a_pass_to_change_what_is_attached() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let name = existing();
    let gl = super::super::super::dispatch::table();
    // SAFETY: the core owns the commands of these names, and their arguments
    // are numbers or point to one name.
    unsafe {
        let proc = |name: &std::ffi::CStr| ((*gl).get_proc)(name.as_ptr());
        let create = [c"glGenTextures", c"glGenRenderbuffers"]
            .map(|name| std::mem::transmute::<_, unsafe extern "C" fn(i32, *mut u32)>(proc(name)));
        let delete = [c"glDeleteFramebuffers", c"glDeleteRenderbuffers"].map(|name| {
            std::mem::transmute::<_, unsafe extern "C" fn(i32, *const u32)>(proc(name))
        });
        let bind = [c"glBindTexture", c"glBindRenderbuffer"]
            .map(|name| std::mem::transmute::<_, extern "C" fn(u32, u32)>(proc(name)));
        let storage: extern "C" fn(u32, u32, i32, i32) =
            std::mem::transmute(proc(c"glRenderbufferStorage"));
        let attach_texture: extern "C" fn(u32, u32, u32, u32, i32) =
            std::mem::transmute(proc(c"glFramebufferTexture2D"));
        let attach_buffer: extern "C" fn(u32, u32, u32, u32) =
            std::mem::transmute(proc(c"glFramebufferRenderbuffer"));

        let mut made = [0; 2];
        for (make, name) in create.iter().zip(&mut made) {
            make(1, name);
        }
        let [texture, buffer] = made;
        bind[0](0x0de1, texture);
        bind[1](0x8d41, buffer);
        (extension().base.base.base.bind)(FBO, name);
        // This pass ends only when the test says so.
        let done = attach();
        storage(0x8d41, 0x88f0, 16, 16);
        for id in [texture, 0, texture] {
            attach_texture(FBO, 0x8ce0, 0x0de1, id, 0);
        }
        attach_buffer(FBO, 0x821a, 0x8d41, buffer);
        delete[1](1, &buffer);
        delete[0](1, &name);
        assert_eq!(error(), 0);
        assert!(!(extension().base.base.base.bound)(false));
        assert!(super::super::pending());
        done(true);
    }
    assert_eq!(crate::gl::vertex::storage::finish(), 0);
    assert_eq!(error(), 0);
}

#[test]
fn the_window_loses_its_depth_when_it_is_shown() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let ext = extension();
    let discards = || current(|c| Ok(c.inputs.discard_zs));
    let end = || assert_eq!((ext.try_bind)(g31_abi::FRAME_END, 0), FRAME_DECLINED);
    // SAFETY: the vertex array uses only default generic attributes.
    let draw = || unsafe { arrays(TRIANGLES, 0, 6) };
    let name = existing();
    (ext.base.base.base.bind)(FBO, name);
    end();
    assert!(!discards(), "a texture keeps its depth");
    (ext.base.base.base.bind)(FBO, 0);
    begin(0xff0033aa);
    end();
    assert!(!discards(), "nothing has been drawn");
    draw();
    assert!(!discards());
    end();
    assert!(discards());
    draw();
    assert!(!discards(), "something draws again");
    assert_eq!(error(), 0);
}

#[test]
fn detached_completion_never_claims_a_default_surface_or_discards_new_packets() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let name = existing();
    current(|c| {
        c.fbo_handoff = Mode::Single;
        Ok(())
    });
    let done = attach();
    // SAFETY: query poll must retry before touching any surface argument.
    let code = unsafe {
        poll_occlusion(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            0,
            0,
            0,
            std::ptr::null_mut(),
            false,
        )
    };
    assert_eq!(code, OCCLUSION_RETRY);
    begin(0xff0033aa);
    // SAFETY: the vertex array uses only default generic attributes.
    unsafe {
        arrays(TRIANGLES, 0, 6);
    }
    assert_eq!(error(), 0);
    assert_eq!((extension().try_bind)(FBO, name), FRAME_DECLINED);
    assert!(current(|c| Ok(pending(c)
        && has_work(c)
        && c.inputs.pending.len() == 1)));
    // Sampling this host-owned texture and recording the next pass did not
    // wait on the completion that only this thread can publish.
    done(true);
    assert_eq!(storage::finish(), 0);
    assert!(current(|c| Ok(!pending(c)
        && has_work(c)
        && c.inputs.pending.len() == 1)));
    assert_eq!(stream::before_flush(true), None);
}

#[test]
fn a_failed_fence_never_rebinds_the_target_or_signals_a_marker() {
    let (_ctx, _) = capture::open([0, 1, 3]);
    let name = existing();
    current(|c| {
        c.fbo_handoff = Mode::Single;
        Ok(())
    });
    let done = attach();
    done(false);
    assert_eq!((extension().try_bind)(FBO, name), -1);
    assert!(!(extension().base.base.base.bound)(false));
    assert_eq!(storage::finish(), 0x507);
    assert_eq!(stream::before_flush(true), Some(-1));
    assert_eq!(stream::before_flush(false), Some(-1));
    assert!(super::super::pending());
}

#[test]
fn finish_waits_for_publication_even_with_no_current_surface() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let done = attach();
    let published = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker = published.clone();
    let task = std::thread::spawn(move || {
        worker.store(true, Ordering::Release);
        done(true);
    });
    assert_eq!(storage::finish(), 0);
    assert!(published.load(Ordering::Acquire));
    assert!(!super::super::pending());
    task.join().unwrap();
    assert_eq!(error(), 0);
}

const A: Outputs = Outputs {
    file: 42,
    color: 11,
    depth: Some(12),
};
const B: Outputs = Outputs {
    file: 42,
    color: 13,
    depth: Some(14),
};

fn in_flight(outputs: Option<Outputs>) -> (Pass, impl FnOnce(bool)) {
    let (token, done) = running::Running::mock();
    (
        Pass {
            token,
            outputs,
            extra_outputs: SmallIds::new(),
            fence: None,
            write_slot: None,
            held_slot: None,
            worker: None,
            extra_held: SmallIds::new(),
            reads: SmallIds::new(),
            leases_transferred: false,
            deferred_write: false,
            held_deferred_steal: false,
            superseded: false,
            job: false,
        },
        done,
    )
}

#[test]
fn deferred_texture_reads_retain_companion_outputs_and_the_producer_fence() {
    let mut queue = Queue::default();
    let (mut producer, complete) = in_flight(Some(A));
    let owner = new_write_slot(None);
    let worker = WorkerSlot::new();
    producer.write_slot = Some(owner.clone());
    producer.worker = Some(worker.clone());
    producer.deferred_write = true;
    queue.push(producer);
    let ReadChain::Chained(set) =
        queue.steal_read_chain_inner(&[A.color], DeferRead::DeferredWriteOnly)
    else {
        panic!("missing deferred producer");
    };
    assert!(matches!(&set.waits[..], [WaitSource::Pending(w)] if Arc::ptr_eq(w, &worker)));
    assert_eq!(set.deferred.len(), 1);
    assert!(Arc::ptr_eq(&owner, &set.deferred[0].0));
    assert_eq!(set.deferred[0].1, [A.color, A.depth.unwrap()]);
    assert!(set.leases.is_empty());
    assert!(queue.0[0].leases_transferred && queue.0[0].superseded);
    assert!(matches!(
        queue.steal_read_chain(&[A.color]),
        ReadChain::AllRetired
    ));
    complete(false);
    assert!(queue.advance(0).is_err());
}

#[test]
fn missing_wait_source_declines_before_any_transfer() {
    let mut queue = Queue::default();
    let (mut a, done_a) = in_flight(Some(A));
    let (b, done_b) = in_flight(Some(B));
    a.worker = Some(WorkerSlot::new());
    a.write_slot = Some(new_write_slot(None));
    a.deferred_write = true;
    queue.push(a);
    queue.push(b);
    assert!(matches!(
        queue.steal_read_chain_inner(&[A.color, B.color], DeferRead::DeferredWriteOnly),
        ReadChain::Cannot
    ));
    assert!(
        queue
            .0
            .iter()
            .all(|p| !p.leases_transferred && !p.superseded)
    );
    done_a(true);
    done_b(true);
    queue.advance(0).unwrap();
    assert!(queue.is_empty());
}

#[test]
fn two_pass_mode_requires_an_explicit_diagnostic_choice() {
    for (value, mode) in [
        ("1", Mode::Single),
        ("2", Mode::Pair),
        ("batch", Mode::Batch),
        ("3", Mode::Off),
        ("", Mode::Off),
    ] {
        let value = Some(std::ffi::OsStr::new(value));
        assert_eq!(Mode::select(true, value), mode);
        assert_eq!(Mode::select(false, value), Mode::Off);
    }
    assert_eq!(Mode::select(true, None), Mode::Off);
}

#[test]
fn color_depth_and_cross_plane_aliases_require_completion() {
    let (a, done) = in_flight(Some(A));
    let mut q = Queue::default();
    q.push(a);
    for conflict in [
        None,
        Some(A),
        Some(Outputs { file: 43, ..B }),
        Some(Outputs {
            color: A.color,
            ..B
        }),
        Some(Outputs {
            depth: A.depth,
            ..B
        }),
        Some(Outputs {
            color: A.depth.unwrap(),
            ..B
        }),
        Some(Outputs {
            depth: Some(A.color),
            ..B
        }),
    ] {
        assert_eq!(q.prefix(conflict), 1);
    }
    assert_eq!(q.prefix(Some(B)), 0);
    assert!(Outputs { depth: None, ..A }.independent(Outputs { depth: None, ..B }));
    q.0[0].outputs = None;
    assert_eq!(q.prefix(Some(B)), 1);
    done(true);
    q.advance(1).unwrap();
}

#[test]
fn two_independent_submissions_wait_only_at_the_reuse_boundary() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let (a, done_a) = in_flight(Some(A));
    let (b, done_b) = in_flight(Some(B));
    current(|c| {
        c.fbo_handoff = Mode::Pair;
        c.inputs.detached = Queue::default();
        c.inputs.detached.push(a);
        prior(c)?;
        assert!(pending(c));
        let n = c.inputs.detached.prefix(Some(B));
        assert_eq!(n, 0);
        advance(c, n)?;
        c.inputs.detached.push(b);
        assert!(!ready(c, false)?);
        assert_eq!(c.inputs.detached.prefix(Some(A)), 1);
        assert_eq!(c.inputs.detached.prefix(Some(B)), 2);
        assert_eq!(c.inputs.detached.prefix(None), 2);
        assert_eq!(
            c.inputs.detached.prefix(Some(Outputs {
                file: 42,
                color: 15,
                depth: None
            })),
            1
        );
        Ok(())
    });
    assert_eq!(stream::before_flush(false), Some(OCCLUSION_RETRY));
    done_a(true);
    current(|c| {
        advance(c, 1)?;
        assert!(pending(c));
        assert_eq!(c.inputs.detached.prefix(Some(A)), 0);
        assert_eq!(c.inputs.detached.prefix(Some(B)), 1);
        Ok(())
    });
    assert_eq!(stream::before_flush(false), Some(OCCLUSION_RETRY));
    done_b(true);
    assert_eq!(storage::finish(), 0);
    assert!(!super::super::pending());
    assert_eq!(error(), 0);
}

#[test]
fn early_second_completion_never_hides_a_failed_predecessor() {
    let (_ctx, _) = capture::open([0, 1, 3]);
    let (a, done_a) = in_flight(Some(A));
    let (b, done_b) = in_flight(Some(B));
    current(|c| {
        c.inputs.detached = Queue::default();
        c.inputs.detached.push(a);
        c.inputs.detached.push(b);
        Ok(())
    });
    done_b(true);
    assert_eq!(stream::before_flush(false), Some(OCCLUSION_RETRY));
    done_a(false);
    assert_eq!(storage::finish(), 0x507);
    assert_eq!(stream::before_flush(false), Some(-1));
    assert!(super::super::pending());
}

#[test]
fn a_failed_successor_is_detected_while_the_first_return_is_pending() {
    let (_ctx, _) = capture::open([0, 1, 3]);
    let (a, done_a) = in_flight(Some(A));
    let (b, done_b) = in_flight(Some(B));
    current(|c| {
        c.inputs.detached = Queue::default();
        c.inputs.detached.push(a);
        c.inputs.detached.push(b);
        Ok(())
    });
    done_b(false);
    assert_eq!(stream::before_flush(false), Some(-1));
    done_a(true);
    assert_eq!(storage::finish(), 0x507);
    assert_eq!(stream::before_flush(true), Some(-1));
}

#[test]
fn a_pass_with_a_local_depth_texture_and_no_color_may_be_detached() {
    for packed in [false, true] {
        let (_ctx, error) = capture::open_program(
            0x30a0,
            [0, 0, 0],
            include_str!("../../../../../compiler/tests/shaders/position3.vert"),
            include_str!("../../../../../compiler/tests/shaders/position3.frag"),
            false,
        );
        let fb = existing();
        let api = &extension().base.base.base;
        (api.bind)(FBO, fb);
        // SAFETY: command names and their exact GL signatures use the resident
        // dispatch table. No client data is read for the disabled vertex arrays.
        unsafe {
            let gl = &*super::super::super::dispatch::table();
            macro_rules! entry {
                ($name:literal,$ty:ty) => {{
                    let addr = (gl.get_proc)($name.as_ptr());
                    assert!(!addr.is_null());
                    std::mem::transmute::<*const c_void, $ty>(addr)
                }};
            }
            let mut tex = 0;
            entry!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32))(1, &mut tex);
            entry!(c"glBindTexture", extern "C" fn(u32, u32))(0xde1, tex);
            entry!(c"glTexStorage2D", extern "C" fn(u32, i32, u32, i32, i32))(
                0xde1,
                1,
                if packed { 0x88f0 } else { 0x81a5 },
                128,
                128,
            );
            entry!(
                c"glFramebufferTexture2D",
                extern "C" fn(u32, u32, u32, u32, i32)
            )(FBO, 0x8d00, 0xde1, tex, 0);
            entry!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32))(1, &0);
            entry!(c"glReadBuffer", extern "C" fn(u32))(0);
            assert_eq!(
                entry!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32)(FBO),
                0x8cd5
            );
            entry!(c"glEnable", extern "C" fn(u32))(0x0b71);
            assert_eq!(clear_mask(0x100, 0), 0);
            arrays(TRIANGLES, 0, 3);
        }
        assert_eq!(error(), 0);
        current(|c| {
            c.fbo_handoff = Mode::Pair;
            assert_eq!(written_slots(c), 0);
            // The stencil beside the depths has to stay.
            assert_eq!(only_depths(c), !packed);
            assert_eq!(c.frames.full_zs_view(), !packed);
            c.inputs.discard_zs = true;
            assert!(!only_depths(c));
            c.inputs.discard_zs = false;
            c.fbo_handoff = Mode::Single;
            assert!(!only_depths(c));
            c.fbo_handoff = Mode::Batch;
            // It does not matter whether the pass clears them.
            c.inputs.clears.clear();
            assert_eq!(only_depths(c), !packed);
            Ok(())
        });
    }
}

#[test]
fn detached_shadow_reads_track_both_private_output_and_depth_reservations() {
    let mut q = Queue::default();
    let (mut producer, complete) = in_flight(Some(A));
    let worker = WorkerSlot::new();
    producer.write_slot = Some(new_write_slot(None));
    producer.worker = Some(worker.clone());
    producer.deferred_write = true;
    q.push(producer);
    let ReadChain::Chained(set) = q.steal_read_chain_inner(&[A.depth.unwrap()], DeferRead::All)
    else {
        panic!("missing shadow producer");
    };
    assert!(matches!(&set.waits[..], [WaitSource::Pending(w)] if Arc::ptr_eq(w, &worker)));
    assert_eq!(set.deferred[0].1, [A.color, A.depth.unwrap()]);
    assert!(q.0[0].leases_transferred);
    complete(false);
    assert!(q.advance(0).is_err());
}

#[test]
fn copy_preloads_require_all_opaque_internal_packets_and_pass_capacity() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    begin(0xff0033aa);
    // SAFETY: these calls use default generic attributes.
    unsafe {
        arrays(TRIANGLES, 0, 6);
        arrays(TRIANGLES, 0, 6);
    }
    assert_eq!(error(), 0);
    current(|c| {
        let packets = &mut c.inputs.pending;
        assert_eq!(packets.len(), 2);
        let plan = |ps: &[Packet], ops| copy_preload([64, 32], Some([0, 0, 1, 1]), ops, ps);
        assert!(plan(&[], 0).is_none());
        assert!(plan(packets, 4).is_none());
        packets[0].copy_rect = Some([0, 0, 16, 32]);
        assert!(plan(packets, 4).is_none());
        packets[1].copy_rect = Some([16, 0, 32, 32]);
        assert!(plan(packets, 4).unwrap().points.is_empty());
        packets[1].copy_rect = Some([16, 0, 31, 32]);
        let limit = g31_linux::MAX_PACKED_PASS_TRIANGLES - g31_linux::MAX_PACKED_TRIANGLES;
        let edge = plan(packets, limit).unwrap();
        assert_eq!(edge.points.len(), 2);
        assert!(
            edge.uv
                .iter()
                .flatten()
                .all(|xy| (0.25..=0.5).contains(&xy[0]))
        );
        assert!(plan(packets, limit + 1).is_none());
        Ok(())
    });
}

#[test]
fn continuation_rejects_color_depth_and_reader_aliases() {
    let (mut p, done) = in_flight(Some(Outputs {
        file: 1,
        color: 10,
        depth: Some(11),
    }));
    p.reads.push(12);
    p.extra_held.push(13);
    let color = |v| Outputs {
        file: 1,
        color: v,
        depth: None,
    };
    for id in 10..=13 {
        assert!(!continuation::disjoint(&p, color(id)));
    }
    assert!(continuation::disjoint(&p, color(14)));
    assert!(!continuation::disjoint(
        &p,
        Outputs {
            file: 2,
            ..color(14)
        }
    ));
    assert!(!continuation::disjoint(
        &p,
        Outputs {
            depth: Some(15),
            ..color(14)
        }
    ));
    p.leases_transferred = true;
    assert!(!continuation::disjoint(&p, color(14)));
    done(true);
}

#[test]
fn continuation_bounds_combined_packets_and_preserves_both_preload_slots() {
    use continuation::fits;
    let d = g31_linux::MAX_PACKED_DRAWS - 4;
    let n = g31_linux::MAX_MESH_PASS_TRIANGLES - 4;
    assert!(fits(d, d, n, 8 << 20, 4 << 20));
    assert!(!fits(d + 1, d, n, 0, 0));
    assert!(!fits(2, d + 1, n, 0, 0));
    assert!(!fits(2, 2, n + 1, 0, 0));
    assert!(!fits(2, 2, n, (8 << 20) + 1, 0));
    assert!(!fits(2, 2, n, 0, (4 << 20) + 1));
}

#[test]
fn unpublished_pass_never_creates_a_wait_on_its_build_queue() {
    let (mut pass, finish) = in_flight(None);
    let worker = WorkerSlot::new();
    pass.worker = Some(worker.clone());
    worker.finish(WorkerState::Parked);
    assert!(!pass.has_wait_source());
    assert!(pass.wait_source().is_none());
    assert!(worker.wait_submitted().is_none());
    worker.finish(WorkerState::Building);
    assert!(pass.has_wait_source());
    assert!(pass.wait_source().is_some());
    worker.finish(WorkerState::Failed);
    finish(false);
}

#[test]
fn interrupted_color_and_depth_keep_separate_ownership_until_dispatch() {
    let color = Outputs { depth: None, ..B };
    let mut queue = Queue::default();
    let (mut main, complete_main) = in_flight(Some(A));
    let (mut side, complete_side) = in_flight(Some(color));
    for pass in [&mut main, &mut side] {
        let worker = WorkerSlot::new();
        worker.finish(WorkerState::Parked);
        pass.worker = Some(worker);
        pass.write_slot = Some(new_write_slot(None));
        pass.deferred_write = true;
    }
    queue.push(main);
    queue.push(side);
    assert_eq!(queue.active_len(), 2);
    for out in [A, color] {
        assert!(!queue.can_chain_same_fbo(out, &[]));
        assert!(queue.defer_same_fbo_chain(out, &[]).is_none());
        assert!(matches!(
            queue.steal_read_chain_inner(&[out.color], DeferRead::All),
            ReadChain::Cannot
        ));
    }
    assert!(
        queue
            .0
            .iter()
            .all(|p| !p.leases_transferred && !p.superseded)
    );
    let worker = queue.0[0].worker.as_ref().unwrap();
    worker.finish(WorkerState::Building);
    // Starting just the main pass must not allow a combined read to steal
    // either image before the independent color pass has a wait source.
    assert!(matches!(
        queue.steal_read_chain_inner(&[A.color, color.color], DeferRead::All),
        ReadChain::Cannot
    ));
    assert_eq!(queue.active_len(), 2);
    queue.0[1]
        .worker
        .as_ref()
        .unwrap()
        .finish(WorkerState::Building);
    let ReadChain::Chained(set) =
        queue.steal_read_chain_inner(&[A.color, color.color], DeferRead::All)
    else {
        panic!("both workers should now accept dependencies");
    };
    assert_eq!(set.waits.len(), 2);
    assert_eq!(set.deferred.len(), 2);
    assert_eq!(set.deferred[0].1, [A.color, A.depth.unwrap()]);
    assert_eq!(set.deferred[1].1, [color.color]);
    complete_main(true);
    complete_side(false);
    assert!(queue.advance(0).is_err());
}

#[test]
fn a_full_image_store_waits_only_for_unknown_passes_never_for_readers() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    // A detached consumer holds (or produced) the level's current plane.
    let (mut reader, done_reader) = in_flight(Some(B));
    reader.extra_held.push(A.color);
    let (producer, done_producer) = in_flight(Some(A));
    current(|c| {
        c.inputs.detached.push(producer);
        c.inputs.detached.push(reader);
        // A full overwrite targets another plane: no CPU wait on either,
        // also when the current level has no GPU plane identity.
        join_writers(c, Some(A.color), true)?;
        join_unknown(c)?;
        assert_eq!(c.inputs.detached.len(), 2);
        Ok(())
    });
    // A partial store seeds from the current plane: it must wait (WAR/RAW).
    let task = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        done_producer(true);
        done_reader(true);
    });
    current(|c| {
        join_writers(c, Some(A.color), false)?;
        assert!(c.inputs.detached.is_empty());
        Ok(())
    });
    task.join().unwrap();
    // A pass without tracked outputs is always joined, even for a full store.
    let (unknown, done_unknown) = in_flight(None);
    current(|c| {
        c.inputs.detached.push(unknown);
        Ok(())
    });
    let task = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        done_unknown(true);
    });
    current(|c| {
        join_writers(c, Some(A.color), true)?;
        assert!(c.inputs.detached.is_empty());
        Ok(())
    });
    task.join().unwrap();
    assert_eq!(error(), 0);
}

#[test]
fn dispatches_are_paced_at_two_cycles_leaving_newest_in_flight() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let (p0, d0) = in_flight(Some(A));
    let (p1, d1) = in_flight(Some(B));
    let (p2, d2) = in_flight(Some(A));
    let (p3, d3) = in_flight(Some(B));
    current(|c| {
        c.inputs.detached.push(p0);
        c.inputs.detached.push(p1);
        c.inputs.detached.push(p2);
        // Under 4 detached passes: no CPU wait at all.
        queue_before_dispatch(c)?;
        pace_dispatches(c)?;
        assert_eq!(c.inputs.detached.len(), 3);
        c.inputs.detached.push(p3);
        Ok(())
    });
    // At 4 detached passes: retires only the oldest 2, leaving 2 in flight.
    let task = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        d0(true);
        d1(true);
    });
    current(|c| {
        queue_before_dispatch(c)?;
        assert_eq!(c.inputs.detached.len(), 4);
        pace_dispatches(c)?;
        assert_eq!(c.inputs.detached.len(), 2);
        Ok(())
    });
    task.join().unwrap();
    d2(true);
    d3(true);
    current(|c| ready(c, false).map(|_| ()));
    assert_eq!(error(), 0);
}

#[test]
fn ordered_queue_reorders_out_of_order_seq_and_handles_skip() {
    let mut q: OrderedQueue<u32> = OrderedQueue::new();
    // Out-of-order arrivals from parallel encoders: seq 2, then seq 0, then seq 1.
    q.push(2, 20);
    assert_eq!(q.pop_next(|_| true, false), None);
    q.push(0, 0);
    assert_eq!(q.pop_next(|_| true, false), Some(0));
    assert_eq!(q.pop_next(|_| true, false), None);
    q.push(1, 10);
    assert_eq!(q.pop_next(|_| true, false), Some(10));
    assert_eq!(q.pop_next(|_| true, false), Some(20));
    assert_eq!(q.pop_next(|_| true, false), None);
    assert_eq!(q.next_seq, 3);
}

#[test]
fn ordered_queue_unblocks_cross_context_blocked_head() {
    let mut q: OrderedQueue<(u32, bool)> = OrderedQueue::new();
    // Simulate a cross-context race: seq 0 depends on seq 1 (not ready yet),
    // while seq 1 is already ready.
    q.push(0, (0, false));
    q.push(1, (1, true));
    let mut seq1_done = false;
    let first = q.pop_next(|&(id, ready)| ready || (id == 0 && seq1_done), false);
    assert_eq!(first, Some((1, true)));
    seq1_done = true;
    // Now seq 0 becomes ready and drains cleanly; next_seq then advances past
    // completed seq 1 to 2.
    let second = q.pop_next(|&(id, ready)| ready || (id == 0 && seq1_done), false);
    assert_eq!(second, Some((0, false)));
    assert_eq!(q.pop_next(|_| true, false), None);
    assert_eq!(q.next_seq, 2);
}

#[test]
fn seq_skip_guard_emits_skip_on_drop_when_unsent() {
    let (tx, rx) = std::sync::mpsc::channel::<IoctlMsg>();
    {
        let _guard = SeqSkipGuard {
            tx: &tx,
            seq: 7,
            sent: false,
        };
    }
    match rx.try_recv() {
        Ok(IoctlMsg::Skip { seq: 7 }) => {}
        _ => panic!("expected IoctlMsg::Skip for seq 7"),
    }
    {
        let mut guard = SeqSkipGuard {
            tx: &tx,
            seq: 8,
            sent: false,
        };
        guard.sent = true;
    }
    assert!(rx.try_recv().is_err());
}

#[test]
fn non_irq_cpus_excludes_cpu0_only_when_four_or_more_allowed() {
    assert_eq!(non_irq_cpus(&[0, 1, 2, 3]), vec![1, 2, 3]);
    assert_eq!(non_irq_cpus(&[0, 1, 2, 3, 4, 5]), vec![1, 2, 3, 4, 5]);
    // Respect narrower taskset masks or masks already excluding CPU 0.
    assert_eq!(non_irq_cpus(&[1, 2, 3]), vec![1, 2, 3]);
    assert_eq!(non_irq_cpus(&[1, 2, 3, 4]), vec![1, 2, 3, 4]);
    assert_eq!(non_irq_cpus(&[0, 1, 2]), vec![0, 1, 2]);
    assert_eq!(non_irq_cpus(&[0]), vec![0]);
    assert!(non_irq_cpus(&[]).is_empty());
}

#[test]
fn recv_ioctl_msg_delivers_with_spin_and_handles_timeout_and_disconnect() {
    let (tx, rx) = std::sync::mpsc::channel::<u32>();
    // Immediate delivery when already queued.
    tx.send(11).unwrap();
    assert_eq!(recv_ioctl_msg(&rx, true, true, None), Ok(11));

    // Delivery during adaptive spin window.
    let tx_bg = tx.clone();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_micros(50));
        tx_bg.send(22).unwrap();
    });
    assert_eq!(
        recv_ioctl_msg(&rx, true, true, Some(Duration::from_millis(50))),
        Ok(22)
    );
    handle.join().unwrap();

    // Clean timeout when idle and no message arrives.
    assert_eq!(
        recv_ioctl_msg(&rx, true, true, Some(Duration::from_micros(100))),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    );

    // Clean disconnect when sender drops.
    drop(tx);
    assert_eq!(
        recv_ioctl_msg(&rx, true, true, None),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    );
}

#[test]
fn ordered_queue_handles_fast_fallback_fast_and_parallel_fallbacks() {
    // Pattern 1: Fast(0) -> Fallback(1) on w1 -> Fast(2) depending on Fallback(1).
    let mut q: OrderedQueue<(u64, &'static str)> = OrderedQueue::new();
    let mut fallback1_done = false;
    q.push(0, (0, "fast0"));
    q.push(2, (2, "fast2"));
    // Fast(0) runs immediately.
    assert_eq!(
        q.pop_next(|&(id, _)| id != 2 || fallback1_done, false),
        Some((0, "fast0"))
    );
    // While Fallback(1) is executing on w1, Fast(2) is NOT ready and must wait
    // even on timeout (allow_blocked_head = true).
    assert!(q.has_pending());
    assert_eq!(q.pop_next(|&(id, _)| id != 2 || fallback1_done, true), None);
    // Fallback(1) finishes complete_fbo_work() then SeqSkipGuard emits Skip(1).
    fallback1_done = true;
    q.push(1, (1, "skip1"));
    assert_eq!(
        q.pop_next(|&(id, _)| id != 2 || fallback1_done, false),
        Some((1, "skip1"))
    );
    assert_eq!(
        q.pop_next(|&(id, _)| id != 2 || fallback1_done, false),
        Some((2, "fast2"))
    );
    assert!(!q.has_pending());
    assert_eq!(q.next_seq, 3);

    // Pattern 2: Fallback(0) -> Fallback(1) arriving out-of-order as Skip(1), Skip(0).
    let mut q2: OrderedQueue<&'static str> = OrderedQueue::new();
    q2.push(1, "skip1");
    assert_eq!(q2.pop_next(|_| true, false), None);
    q2.push(0, "skip0");
    assert_eq!(q2.pop_next(|_| true, false), Some("skip0"));
    assert_eq!(q2.pop_next(|_| true, false), Some("skip1"));
    assert!(!q2.has_pending());
    assert_eq!(q2.next_seq, 2);

    // Pattern 3: Cross-context Fallback(0) waiting on ready Fast(1) unblocks on timeout.
    let mut q3: OrderedQueue<&'static str> = OrderedQueue::new();
    q3.push(1, "fast1");
    assert_eq!(q3.pop_next(|_| true, false), None);
    assert_eq!(q3.pop_next(|_| true, true), Some("fast1"));
    q3.push(0, "skip0");
    assert_eq!(q3.pop_next(|_| true, false), Some("skip0"));
    assert!(!q3.has_pending());
    assert_eq!(q3.next_seq, 2);
}

#[test]
fn fast_streak_activates_after_sustained_hits_and_resets_immediately() {
    reset_fast_streak();
    assert!(!fast_streak_active());
    record_fast_streak_hit();
    assert!(!fast_streak_active());
    record_fast_streak_hit();
    assert!(fast_streak_active());
    for _ in 0..8 {
        record_fast_streak_hit();
    }
    assert!(fast_streak_active());
    assert_eq!(FAST_STREAK.load(std::sync::atomic::Ordering::Relaxed), 4);
    reset_fast_streak();
    assert!(!fast_streak_active());
}

#[test]
fn a_busy_application_stays_busy_until_it_does_much_less() {
    const SECOND: u64 = 1_000_000_000;
    assert!(!is_heavy(false, SECOND / 100 * 34, SECOND));
    assert!(is_heavy(false, SECOND / 100 * 35, SECOND));
    assert!(is_heavy(true, SECOND / 100 * 18, SECOND));
    assert!(!is_heavy(true, SECOND / 100 * 17, SECOND));
    assert!(!is_heavy(true, 0, SECOND));
}

#[test]
fn small_ids_contains_covers_all_inline_lengths_and_heap_spill() {
    let mut ids = SmallIds::new();
    assert!(!ids.contains(&10));
    for (idx, val) in [10u64, 20, 30, 40, 50, 60].into_iter().enumerate() {
        ids.push(val);
        for check in [10u64, 20, 30, 40, 50, 60, 99] {
            let expected = check != 99 && check <= val;
            assert_eq!(ids.contains(&check), expected, "len={}", idx + 1);
        }
    }
    assert!(matches!(ids, SmallIds::Heap(_)));
    let deferred = continuation::Deferred::default();
    assert!(!deferred.is_active());
}
