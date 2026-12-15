//! Real desktop GL command signatures with no device attached. List
//! arguments belong to the share group, framebuffer and raster state to
//! the context executing the list.
use super::*;
use crate::gl::table;
use std::{ffi::c_void, ptr::null_mut};

const FRAME: u32 = 0x8d40;
const RB: u32 = 0x8d41;
const COLOR: u32 = 0x8ce0;
const BACK: u32 = 0x405;
const BLEND: u32 = 0xbe2;
const READ: u32 = 0xc02;
const DRAW: u32 = 0x8825;

macro_rules! gl {
    ($name:literal,$ty:ty) => {{
        // SAFETY: use the process-lifetime PFN for the named C signature.
        unsafe {
            let f = ((*table()).get_proc)($name.as_ptr());
            assert!(!f.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(f)
        }
    }};
}
type Set = extern "C" fn(u32);
type Pair = extern "C" fn(u32, u32);
type Generate = unsafe extern "C" fn(i32, *mut u32);
type ColorMask = extern "C" fn(u8, u8, u8, u8);
type IndexedMask = extern "C" fn(u32, u8, u8, u8, u8);

struct Context(g31_abi::Handle);
impl Context {
    fn open(share: Option<&Self>) -> Self {
        // SAFETY: the optional share token remains owned by this thread.
        unsafe {
            let token = ((*table()).create)(
                g31_abi::DESKTOP_COMPAT,
                share.map_or(null_mut(), |ctx| ctx.0),
            );
            assert!(!token.is_null());
            let ctx = Self(token);
            ctx.resume();
            ctx
        }
    }
    fn resume(&self) {
        // SAFETY: self owns the external context token.
        assert!(unsafe { ((*table()).bind)(self.0) });
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: unbind checks the current token before releasing TLS.
        unsafe {
            ((*table()).unbind)(self.0);
            ((*table()).destroy)(self.0);
        }
    }
}

#[track_caller]
fn error(code: u32) {
    assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), code);
}
fn integer(p: u32) -> u32 {
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut out = -1;
    // SAFETY: each selected scalar returns a single GLint.
    unsafe { get(p, &mut out) };
    error(0);
    out as u32
}
fn mask(slot: u32) -> [u8; 4] {
    let get = gl!(c"glGetBooleani_v", unsafe extern "C" fn(u32, u32, *mut u8));
    let mut out = [2; 4];
    // SAFETY: COLOR_WRITEMASK writes four booleans.
    unsafe { get(0xc23, slot, out.as_mut_ptr()) };
    error(0);
    out
}
fn blending(slot: u32) -> bool {
    gl!(c"glIsEnabledi", extern "C" fn(u32, u32) -> u8)(BLEND, slot) != 0
}
fn multiple(list: &[u32]) {
    let draw = gl!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32));
    // SAFETY: list is live until this synchronous command returns.
    unsafe { draw(list.len() as i32, list.as_ptr()) }
}

fn framebuffer() -> u32 {
    let gen_fb = gl!(c"glGenFramebuffers", Generate);
    let gen_rb = gl!(c"glGenRenderbuffers", Generate);
    let mut f = 0;
    let mut colors = [0; 2];
    // SAFETY: one framebuffer and two renderbuffer output names.
    unsafe {
        gen_fb(1, &mut f);
        gen_rb(2, colors.as_mut_ptr())
    }
    gl!(c"glBindFramebuffer", Pair)(FRAME, f);
    for (i, rb) in colors.into_iter().enumerate() {
        gl!(c"glBindRenderbuffer", Pair)(RB, rb);
        gl!(c"glRenderbufferStorage", extern "C" fn(u32, u32, i32, i32))(RB, 0x8058, 16, 16);
        gl!(
            c"glFramebufferRenderbuffer",
            extern "C" fn(u32, u32, u32, u32)
        )(FRAME, COLOR + i as u32, RB, rb);
    }
    assert_eq!(
        gl!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32)(FRAME),
        0x8cd5
    );
    error(0);
    f
}

#[test]
fn compiled_draw_buffers_copy_selectors_and_resolve_the_callers_framebuffer() {
    let first = Context::open(None);
    // The COLOR_ATTACHMENT selectors are invalid on the compiling default
    // framebuffer, but valid on the executing context's user framebuffer.
    gl!(c"glNewList", Pair)(1, COMPILE);
    let mut modes = [COLOR + 1, 0, COLOR];
    multiple(&modes);
    modes.fill(BACK);
    gl!(c"glReadBuffer", Set)(COLOR + 1);
    gl!(c"glEnable", Set)(BLEND);
    gl!(c"glDisablei", Pair)(BLEND, 2);
    gl!(c"glBlendFuncSeparate", extern "C" fn(u32, u32, u32, u32))(0x302, 0x303, 1, 0x303);
    gl!(c"glColorMask", ColorMask)(0, 1, 0, 1);
    gl!(c"glColorMaski", IndexedMask)(2, 1, 0, 1, 0);
    assert_eq!((integer(DRAW), integer(READ)), (BACK, BACK));
    assert!(!blending(0));
    assert_eq!(mask(2), [1; 4]);
    gl!(c"glEndList", extern "C" fn())();
    error(0);

    let second = Context::open(Some(&first));
    let original = framebuffer();
    let current = framebuffer();
    gl!(c"glCallList", Set)(1);
    error(0);
    assert_eq!(
        [integer(DRAW), integer(DRAW + 1), integer(DRAW + 2)],
        [COLOR + 1, 0, COLOR]
    );
    assert_eq!(integer(READ), COLOR + 1);
    assert_eq!(integer(0x80c9), 0x302);
    assert_eq!(integer(0x80cb), 1);
    assert!(blending(0) && !blending(2));
    assert_eq!(mask(0), [0, 1, 0, 1]);
    assert_eq!(mask(2), [1, 0, 1, 0]);
    gl!(c"glBindFramebuffer", Pair)(FRAME, original);
    assert_eq!((integer(DRAW), integer(READ)), (COLOR, COLOR));
    gl!(c"glBindFramebuffer", Pair)(FRAME, current);
    assert_eq!(integer(READ), COLOR + 1);
    first.resume();
    assert_eq!((integer(DRAW), integer(READ)), (BACK, BACK));
    assert_eq!(mask(2), [1; 4]);
    assert!(!blending(0));
    second.resume();
    assert_eq!(mask(2), [1, 0, 1, 0]);
}

#[test]
fn compile_execute_preserves_nested_calls_and_global_overrides() {
    let _ctx = Context::open(None);
    framebuffer();
    let compile = gl!(c"glNewList", Pair);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", Set);
    let read = gl!(c"glReadBuffer", Set);
    let draw = gl!(c"glDrawBuffer", Set);
    compile(1, COMPILE);
    read(COLOR + 1);
    gl!(c"glColorMaski", IndexedMask)(0, 0, 0, 0, 0);
    finish();
    compile(2, COMPILE_AND_EXECUTE);
    call(1);
    draw(COLOR + 1);
    gl!(c"glDisable", Set)(BLEND);
    gl!(c"glEnablei", Pair)(BLEND, 1);
    gl!(c"glBlendFunc", Pair)(1, 1);
    gl!(c"glBlendEquation", Set)(0x8006);
    gl!(c"glColorMask", ColorMask)(1, 0, 0, 1);
    finish();
    assert_eq!((integer(DRAW), integer(READ)), (COLOR + 1, COLOR + 1));
    assert_eq!(mask(0), [1, 0, 0, 1]);
    assert!(!blending(0) && blending(1));
    assert_eq!(integer(0x80c8), 1);
    draw(COLOR);
    gl!(c"glEnable", Set)(BLEND);
    gl!(c"glBlendFunc", Pair)(1, 0);
    gl!(c"glColorMask", ColorMask)(1, 1, 1, 1);
    compile(1, COMPILE);
    read(COLOR);
    finish();
    assert_eq!((integer(DRAW), integer(READ)), (COLOR, COLOR + 1));
    call(2);
    assert_eq!((integer(DRAW), integer(READ)), (COLOR + 1, COLOR));
    assert!(!blending(0) && blending(1));
    assert_eq!(integer(0x80c8), 1);
    assert_eq!(mask(7), [1, 0, 0, 1]);
}

#[test]
fn bad_selectors_are_deferred_and_never_mutate_a_pending_route() {
    let _ctx = Context::open(None);
    let compile = gl!(c"glNewList", Pair);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", Set);
    compile(1, COMPILE);
    multiple(&[BACK]);
    finish();
    error(0);
    call(1);
    error(INVALID_ENUM);
    assert_eq!(integer(DRAW), BACK);
    framebuffer();
    compile(2, COMPILE);
    multiple(&[COLOR, COLOR]);
    gl!(c"glColorMaski", IndexedMask)(1, 0, 1, 0, 1);
    finish();
    error(0);
    call(2);
    error(INVALID_OPERATION);
    assert_eq!(integer(DRAW), COLOR);
    assert_eq!(mask(1), [0, 1, 0, 1]);

    compile(3, COMPILE);
    gl!(c"glDrawBuffer", Set)(COLOR + 1);
    gl!(c"glEnable", Set)(BLEND);
    finish();
    gl!(c"glBegin", Set)(4);
    call(3);
    gl!(c"glEnd", extern "C" fn())();
    error(INVALID_OPERATION);
    assert!(!blending(0));
    // SAFETY: a live context without a DRM file. The older clear cannot
    // submit, so a reordering must fail and retain the old route and work.
    let api = unsafe { &*table() };
    assert_eq!((api.clear_mask)(0x4000, 0), 0);
    call(3);
    error(INVALID_OPERATION);
    assert_eq!(integer(DRAW), COLOR);
    assert!((api.pending)() && blending(0));
    (api.begin)(0);
}
