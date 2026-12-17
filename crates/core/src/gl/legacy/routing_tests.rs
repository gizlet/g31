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
fn legacy_color_uses_its_own_alpha_when_draw_buffer_zero_is_disabled() {
    let _ctx = Context::open(None);
    framebuffer();
    super::arrays_test::install_ftransform();
    gl!(c"glEnable", Set)(alpha::TEST);
    gl!(c"glAlphaFunc", extern "C" fn(u32, f32))(0x204, 0.75);
    for slot in [1, 7] {
        let mut modes = [0; 8];
        modes[slot] = COLOR + 1;
        multiple(&modes[..=slot]);
        assert!(current(|c| {
            let captured = c.record()?;
            assert_eq!(captured.program.output_mask(), 1 << slot);
            assert!(captured.program.may_discard());
            assert_eq!(captured.values.last(), Some(&0.75));
            Ok(true)
        }));
        error(0);
    }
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

const GENERATED: u32 = 0x8c87;
const WRITTEN: u32 = 0x8c88;

fn primitive(mode: u32, n: usize) {
    gl!(c"glBegin", Set)(mode);
    let vertex = gl!(c"glVertex2f", extern "C" fn(f32, f32));
    for i in 0..n {
        vertex((i & 1) as f32, ((i >> 1) & 1) as f32)
    }
    gl!(c"glEnd", extern "C" fn())();
}
fn queries() -> [u32; 2] {
    let generate = gl!(c"glGenQueries", Generate);
    let mut ids = [0; 2];
    // SAFETY: space for two names in the current context.
    unsafe { generate(2, ids.as_mut_ptr()) }
    error(0);
    ids
}
fn result(id: u32) -> u32 {
    let get = gl!(
        c"glGetQueryObjectuiv",
        unsafe extern "C" fn(u32, u32, *mut u32)
    );
    let mut value = u32::MAX;
    // SAFETY: read a single scalar query after EndQuery.
    unsafe { get(id, 0x8866, &mut value) }
    error(0);
    value
}

#[test]
fn fixed_primitives_count_before_discard_and_only_after_successful_assembly() {
    let _ctx = Context::open(None);
    // SAFETY: the static table tracks only this thread's host context.
    let api = unsafe { &*table() };
    let [generated, written] = queries();
    let begin = gl!(c"glBeginQuery", Pair);
    let end = gl!(c"glEndQuery", Set);
    begin(GENERATED, generated);
    begin(WRITTEN, written);
    gl!(c"glEnable", Set)(RASTERIZER_DISCARD);
    primitive(0, 3); // Three points.
    primitive(1, 5); // Two lines and one trailing vertex.
    primitive(2, 3); // Three segments, including the closing line.
    primitive(3, 4); // Three line strip segments.
    primitive(4, 2); // Incomplete triangle.
    primitive(5, 5); // Three strip triangles.
    primitive(6, 4); // Two fan triangles.
    primitive(7, 5); // Two triangles, plus an incomplete quad.
    error(0);
    assert!(!(api.pending)());
    gl!(c"glDisable", Set)(RASTERIZER_DISCARD);
    primitive(4, 3);
    error(0);
    assert!((api.pending)());
    // A rejected primitive must not advance either counter.
    gl!(c"glEnable", Set)(0x3000);
    primitive(4, 3);
    error(INVALID_OPERATION);
    end(GENERATED);
    end(WRITTEN);
    assert_eq!((result(generated), result(written)), (19, 0));
    assert!((api.pending)());
}

#[test]
fn discard_and_query_commands_replay_in_order_in_the_callers_context() {
    let first = Context::open(None);
    // SAFETY: pending() observes the calling context, with no device attached.
    let api = unsafe { &*table() };
    let [generated, _] = queries();
    let compile = gl!(c"glNewList", Pair);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", Set);
    let enabled = gl!(c"glIsEnabled", extern "C" fn(u32) -> u8);
    let is_query = gl!(c"glIsQuery", extern "C" fn(u32) -> u8);
    compile(1, COMPILE);
    gl!(c"glEnable", Set)(RASTERIZER_DISCARD);
    finish();
    compile(2, COMPILE);
    gl!(c"glBeginQuery", Pair)(GENERATED, generated);
    call(1);
    primitive(4, 3);
    gl!(c"glEndQuery", Set)(GENERATED);
    finish();
    error(0);
    assert_eq!(enabled(RASTERIZER_DISCARD), 0);
    assert_eq!(is_query(generated), 0);
    assert!(!(api.pending)());
    let second = Context::open(Some(&first));
    // Display lists share names, query objects are local to a context.
    call(2);
    error(INVALID_OPERATION);
    assert_eq!(enabled(RASTERIZER_DISCARD), 1);
    assert!(!(api.pending)());
    let [local, _] = queries();
    assert_eq!(local, generated);
    call(2);
    assert_eq!(result(local), 1);
    assert!(!(api.pending)());
    compile(3, COMPILE_AND_EXECUTE);
    gl!(c"glDisable", Set)(RASTERIZER_DISCARD);
    finish();
    assert_eq!(integer(RASTERIZER_DISCARD), 0);
    assert!(!(api.pending)());
    first.resume();
    assert_eq!(is_query(generated), 0);
    assert_eq!(enabled(RASTERIZER_DISCARD), 0);
    call(2);
    assert_eq!(result(generated), 1);
    assert_eq!(integer(RASTERIZER_DISCARD), 1);
    gl!(c"glBegin", Set)(4);
    call(3);
    gl!(c"glEnd", extern "C" fn())();
    error(INVALID_OPERATION);
    assert_eq!(enabled(RASTERIZER_DISCARD), 1);
    call(3);
    primitive(4, 3);
    error(0);
    assert!((api.pending)());
    second.resume();
    assert!(!(api.pending)());
    assert_eq!(enabled(RASTERIZER_DISCARD), 0);
}

#[test]
fn discard_in_a_client_array_list_counts_the_copied_stream_at_replay_only() {
    let _ctx = Context::open(None);
    // SAFETY: no device or command retirement is needed for this query.
    let api = unsafe { &*table() };
    let [generated, _] = queries();
    let data = [[0f32, 0.], [1., 0.], [0., 1.], [1., 1.]];
    let pointer = gl!(
        c"glVertexPointer",
        unsafe extern "C" fn(i32, u32, i32, *const c_void)
    );
    let draw = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    // SAFETY: four XY pairs remain live until the draw command returns.
    unsafe { pointer(2, 0x1406, 0, data.as_ptr().cast()) }
    gl!(c"glEnableClientState", Set)(0x8074);
    let begin = gl!(c"glBeginQuery", Pair);
    let end = gl!(c"glEndQuery", Set);
    begin(GENERATED, generated);
    gl!(c"glNewList", Pair)(1, COMPILE);
    gl!(c"glEnable", Set)(RASTERIZER_DISCARD);
    // SAFETY: the enabled vertex array has four elements.
    unsafe { draw(5, 0, 4) }
    gl!(c"glEndList", extern "C" fn())();
    gl!(c"glDisableClientState", Set)(0x8074);
    end(GENERATED);
    assert_eq!(result(generated), 0);
    begin(GENERATED, generated);
    gl!(c"glCallList", Set)(1);
    gl!(c"glCallList", Set)(1);
    end(GENERATED);
    assert_eq!(result(generated), 4);
    assert!(!(api.pending)());
}

#[test]
fn legacy_points_lines_and_bias_replay_only_in_the_callers_context() {
    let first = Context::open(None);
    gl!(c"glNewList", Pair)(4, COMPILE);
    gl!(c"glPointSize", extern "C" fn(f32))(5.);
    gl!(c"glLineWidth", extern "C" fn(f32))(3.);
    gl!(c"glPolygonOffset", extern "C" fn(f32, f32))(2., -3.);
    gl!(c"glEnable", Set)(0x8037);
    let mut origin = 0x8ca1;
    let set = gl!(c"glPointParameteriv", unsafe extern "C" fn(u32, *const i32));
    // SAFETY: one readable value. Replay must use its original contents.
    unsafe { set(0x8ca0, &origin) }
    origin = 0x8ca2;
    primitive(0, 3);
    primitive(2, 4);
    primitive(3, 4);
    primitive(1, 3);
    gl!(c"glEndList", extern "C" fn())();
    error(0);
    assert_eq!(
        (integer(0xb11), integer(0xb21), integer(0x8ca0)),
        (1, 1, origin as u32)
    );
    // SAFETY: the currently bound test session is live.
    let api = unsafe { &*table() };
    assert!(!(api.pending)());
    let _other = Context::open(Some(&first));
    let [q, _] = queries();
    gl!(c"glBeginQuery", Pair)(GENERATED, q);
    gl!(c"glCallList", Set)(4);
    gl!(c"glEndQuery", Set)(GENERATED);
    error(0);
    assert_eq!(result(q), 11);
    assert!((api.pending)());
    assert_eq!(
        (integer(0xb11), integer(0xb21), integer(0x8ca0)),
        (5, 3, 0x8ca1)
    );
    assert_eq!((integer(0x8038), integer(0x2a00) as i32), (2, -3));
    assert_eq!(integer(0x8037), 1);
}

#[test]
fn dither_lists_apply_in_the_callers_context_and_reject_begin_end_updates() {
    const DITHER: u32 = 0x0bd0;
    let owner = Context::open(None);
    let disable = gl!(c"glDisable", Set);
    gl!(c"glNewList", Pair)(41, COMPILE);
    disable(DITHER);
    gl!(c"glEndList", extern "C" fn())();
    error(0);
    assert_eq!(integer(DITHER), 1);
    let _caller = Context::open(Some(&owner));
    gl!(c"glCallList", Set)(41);
    assert_eq!(integer(DITHER), 0);
    gl!(c"glBegin", Set)(4);
    gl!(c"glEnable", Set)(DITHER);
    gl!(c"glEnd", extern "C" fn())();
    error(INVALID_OPERATION);
    assert_eq!(integer(DITHER), 0);
    owner.resume();
    assert_eq!(integer(DITHER), 1);
}
