use super::*;
use g31_abi::{FRAME_DECLINED, OCCLUSION_RETRY};
const FBO: u32 = 0x8d40;

fn extension() -> &'static g31_abi::FrameHandoff {
    // SAFETY: the static table has process lifetime and its full backing.
    unsafe { crate::TABLE.frame_handoff().unwrap() }
}

fn attach() -> impl FnOnce(bool) + Send + 'static {
    let (token, notify) = gpu_draw::Running::mock();
    current(|c| {
        assert!(c.inputs.detached.is_none());
        c.inputs.detached = Some(token);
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
        c.fbo_handoff = false;
        Ok(())
    });
    let done = attach();
    assert!(super::super::pending());
    assert_eq!((ext.try_bind)(FBO, name), FRAME_DECLINED);
    current(|c| {
        c.fbo_handoff = true;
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
fn detached_completion_never_claims_a_default_surface_or_discards_new_packets() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let name = existing();
    current(|c| {
        c.fbo_handoff = true;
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
        c.fbo_handoff = true;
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
