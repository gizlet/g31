//! Direct GL PFNs, captured clear packets and error ordering. Contexts
//! remain device-less. No buffer memory is allocated in a DRM file.
use super::*;
use crate::gl::table;
use std::ptr::null_mut;

const CLIENTS: [u32; 2] = [0x30a0, 0x30a2];
const COLOR: u32 = 0x1800;
const DEPTH: u32 = 0x1801;
const STENCIL: u32 = 0x1802;
const BOTH: u32 = 0x84f9;
const FBO: u32 = 0x8d40;
const RBO: u32 = 0x8d41;

macro_rules! pf {
    ($name:literal,$ty:ty) => {{
        // SAFETY: each supplied function pointer type is the command's C ABI.
        unsafe {
            let ptr = ((*table()).get_proc)($name.as_ptr());
            assert!(!ptr.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(ptr)
        }
    }};
}
type Vector<T> = unsafe extern "C" fn(u32, i32, *const T);
type Cap = extern "C" fn(u32);
type Bind = extern "C" fn(u32, u32);
type NamesFn = unsafe extern "C" fn(i32, *mut u32);
type Pair = extern "C" fn(u32, i32, f32, i32);

struct Commands {
    token: Handle,
    fv: Vector<f32>,
    iv: Vector<i32>,
    uiv: Vector<u32>,
    fi: Pair,
}
impl Commands {
    fn open(client: u32, zs: bool) -> Self {
        // SAFETY: retain one unshared context in this thread until drop.
        let token = unsafe {
            let api = &*table();
            let token = (api.create)(client, null_mut());
            assert!(!token.is_null() && (api.bind)(token));
            (api.configure)(16, 16, zs);
            token
        };
        Self {
            token,
            fv: pf!(c"glClearBufferfv", Vector<f32>),
            iv: pf!(c"glClearBufferiv", Vector<i32>),
            uiv: pf!(c"glClearBufferuiv", Vector<u32>),
            fi: pf!(c"glClearBufferfi", Pair),
        }
    }
}
impl Drop for Commands {
    fn drop(&mut self) {
        // SAFETY: the context's owning reference remains live until destroy.
        unsafe {
            ((*table()).unbind)(self.token);
            ((*table()).destroy)(self.token);
        }
    }
}
#[track_caller]
fn error(code: u32) {
    assert_eq!(pf!(c"glGetError", extern "C" fn() -> u32)(), code);
}
fn patches() -> Vec<g31_linux::RectClear> {
    let patches = current(|c| {
        let ds = c.frames.aspects() != (false, false);
        c.inputs
            .clears
            .iter()
            .map(|(_, state, mask, rgba)| state.rect_clear(16, false, ds, *mask, *rgba))
            .collect::<Result<Vec<_>>>()
    });
    error(0);
    patches
}
fn new_frame() {
    let names = pf!(c"glGenFramebuffers", NamesFn);
    let mut id = 0;
    // SAFETY: the output has room for a single generated name.
    unsafe { names(1, &mut id) };
    pf!(c"glBindFramebuffer", Bind)(FBO, id);
    error(0);
}

#[test]
fn four_sample_clears_snapshot_values_and_masks_without_changing_gl_clear_state() {
    for client in CLIENTS {
        let gl = Commands::open(client, false);
        new_frame();
        let names = pf!(c"glGenRenderbuffers", NamesFn);
        let mut rb = [0; 2];
        // SAFETY: the two writable names are distinct.
        unsafe { names(2, rb.as_mut_ptr()) };
        for (id, point, format) in [(rb[0], 0x8ce0, 0x8058), (rb[1], 0x821a, 0x88f0)] {
            pf!(c"glBindRenderbuffer", Bind)(RBO, id);
            pf!(
                c"glRenderbufferStorageMultisample",
                extern "C" fn(u32, i32, u32, i32, i32)
            )(RBO, 4, format, 16, 16);
            pf!(
                c"glFramebufferRenderbuffer",
                extern "C" fn(u32, u32, u32, u32)
            )(FBO, point, RBO, id);
        }
        assert_eq!(current(|c| c.frames.samples()), 4);
        pf!(c"glClearDepthf", extern "C" fn(f32))(0.75);
        pf!(c"glClearStencil", extern "C" fn(i32))(29);
        let enable = pf!(c"glEnable", Cap);
        enable(0x0c11);
        pf!(c"glScissor", extern "C" fn(i32, i32, i32, i32))(3, 4, 5, 6);
        enable(0x8e51);
        pf!(c"glSampleMaski", Bind)(0, 0);
        pf!(c"glColorMask", extern "C" fn(u8, u8, u8, u8))(1, 0, 1, 0);
        pf!(c"glStencilMask", Cap)(0x3c);
        let mut channels = [-1., 0.5, 1.5, 0.25];
        // SAFETY: supply exactly four color values and one Z or S scalar.
        unsafe {
            (gl.fv)(COLOR, 0, channels.as_ptr());
            (gl.fv)(DEPTH, 0, &-1.);
            (gl.iv)(STENCIL, 0, &0x12ab);
        }
        channels.fill(1.);
        (gl.fi)(BOTH, 0, 2., -2);
        assert_eq!(clear_mask(0x500, 0), 0);
        pf!(c"glDisable", Cap)(0x0c11);
        pf!(c"glStencilMask", Cap)(0xff);
        let recorded = patches();
        assert_eq!(recorded.len(), 5);
        assert!(recorded.iter().all(|p| p.scissor == Some([3, 4, 5, 6])));
        assert_eq!(recorded[0].color.to_floats(), [-1., 0.5, 1.5, 0.25]);
        assert_eq!(recorded[0].color_mask, 5);
        assert!(recorded[1..].iter().all(|p| p.color_mask == 0));
        assert_eq!((recorded[1].depth, recorded[1].stencil), (Some(0.), None));
        assert_eq!(
            (recorded[2].depth, recorded[2].stencil),
            (None, Some((0xab, 0x3c)))
        );
        assert_eq!(
            (recorded[3].depth, recorded[3].stencil),
            (Some(1.), Some((0xfe, 0x3c)))
        );
        assert_eq!(
            (recorded[4].depth, recorded[4].stencil),
            (Some(0.75), Some((29, 0x3c)))
        );
        assert_eq!(current(|c| Ok(c.raster.ds_clear())), (0.75, 29));
    }
}

#[test]
fn color_none_and_disabled_writes_do_not_discard_previous_commands() {
    for client in CLIENTS {
        let gl = Commands::open(client, true);
        let draw = pf!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32));
        // SAFETY: one selector each. Desktop DrawBuffers requires BACK_LEFT.
        unsafe { draw(1, &0) };
        assert_eq!(clear_mask(0x4500, 0xff00_00ff), 0);
        // SAFETY: each input points to the four required components.
        unsafe {
            (gl.fv)(COLOR, 0, [1.; 4].as_ptr());
            (gl.iv)(COLOR, 0, [0; 4].as_ptr());
            (gl.uiv)(COLOR, 0, [0; 4].as_ptr());
            let back = if client == 0x30a0 { 0x405 } else { 0x402 };
            draw(1, &back);
        }
        pf!(c"glDepthMask", extern "C" fn(u8))(0);
        pf!(c"glStencilMask", Cap)(0);
        (gl.fi)(BOTH, 0, 0.5, 4);
        let masks = pf!(c"glColorMask", extern "C" fn(u8, u8, u8, u8));
        masks(0, 0, 0, 0);
        assert_eq!(clear_mask(0x4500, 1), 0);
        masks(1, 1, 1, 1);
        let one = patches();
        assert_eq!(one.len(), 1);
        assert_eq!(
            (one[0].color_mask, one[0].depth, one[0].stencil),
            (0, Some(1.), Some((0, 255)))
        );
        // Signed/unsigned arguments on an RGBA8 target are legal, with
        // unspecified channel conversion. They still obey ordering and masks.
        unsafe {
            (gl.iv)(COLOR, 0, [-1, 1, 0, 2].as_ptr());
            (gl.uiv)(COLOR, 0, [0, 2, 1, 0].as_ptr());
        }
        let all = patches();
        assert_eq!(all.len(), 3);
        assert_eq!(all[1].color, [0, 255, 0, 255].into());
        assert_eq!(all[2].color, [0, 255, 255, 0].into());
        assert!(
            all.iter()
                .skip(1)
                .all(|p| p.color_mask == 15 && p.depth.is_none() && p.stencil.is_none())
        );
    }
}

#[test]
fn invalid_form_index_and_incomplete_draw_target_do_not_read_values_or_queue_work() {
    for client in CLIENTS {
        let gl = Commands::open(client, false);
        // SAFETY: invalid selectors and indices are rejected before reads.
        unsafe {
            (gl.fv)(STENCIL, 0, null());
            error(INVALID_ENUM);
            (gl.iv)(DEPTH, 0, null());
            error(INVALID_ENUM);
            (gl.uiv)(DEPTH, 0, null());
            error(INVALID_ENUM);
            (gl.fi)(COLOR, 0, 0., 0);
            error(INVALID_ENUM);
            (gl.fi)(BOTH, -1, 0., 0);
            error(INVALID_VALUE);
            (gl.fv)(COLOR, 8, null());
            error(INVALID_VALUE);
            (gl.iv)(COLOR, -1, null());
            error(INVALID_VALUE);
            (gl.uiv)(COLOR, 0, null());
            error(INVALID_VALUE);
            (gl.fv)(DEPTH, 0, &0.);
            (gl.iv)(STENCIL, 0, &7);
        }
        (gl.fi)(BOTH, 0, 1., 2);
        error(0);
        assert!(!pending());
        new_frame();
        // SAFETY: incomplete framebuffer state blocks the client read.
        unsafe { (gl.fv)(COLOR, 0, null()) };
        error(0x506);
        assert_eq!(clear_mask(0x4000, 0), 0x506);
        error(0);
        assert!(!pending());
    }
}
