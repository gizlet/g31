//! Client-array conformance at the public C entry points. The only
//! device-side boundary observed here is whether a frame has queued work.
use super::super::dispatch;
use g31_abi::{DESKTOP_COMPAT, GlApi, Handle};
use std::{
    ffi::{c_char, c_void},
    ptr,
};

const INVALID_ENUM: u32 = 0x0500;
const INVALID_VALUE: u32 = 0x0501;
const INVALID_OPERATION: u32 = 0x0502;
const VERTEX: u32 = 0x8074;
const NORMAL: u32 = 0x8075;
const COLOR: u32 = 0x8076;
const COORD: u32 = 0x8078;
const ARRAY: u32 = 0x8892;
const ELEMENT: u32 = 0x8893;
const FLOAT: u32 = 0x1406;
const UBYTE: u32 = 0x1401;
const USHORT: u32 = 0x1403;
const TEXTURE0: u32 = 0x84c0;
const TRIANGLES: u32 = 4;
const QUADS: u32 = 7;
static POINTS: [[f32; 4]; 4] = [
    [-1., -1., 0., 1.],
    [1., -1., 0.25, 2.],
    [1., 1., 0., 1.],
    [-1., 1., -0.25, 2.],
];

fn api() -> &'static GlApi {
    // SAFETY: table() returns a static table owned by this library.
    unsafe { &*dispatch::table() }
}

macro_rules! gl {
    ($name:literal, $ty:ty) => {{
        // SAFETY: a static NUL-terminated name and its exact C signature.
        unsafe {
            let p = (api().get_proc)($name.as_ptr());
            assert!(!p.is_null(), "unresolved {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(p)
        }
    }};
}

type State = extern "C" fn(u32);
type Pointer = unsafe extern "C" fn(i32, u32, i32, *const c_void);
type Draw = unsafe extern "C" fn(u32, i32, i32);
type Elements = unsafe extern "C" fn(u32, i32, u32, *const c_void);
type Bind = extern "C" fn(u32, u32);
type Data = unsafe extern "C" fn(u32, isize, *const c_void, u32);

struct Context(Handle);
impl Context {
    fn new(client: u32) -> Self {
        // SAFETY: use an unshared context and hold its handle until Drop.
        unsafe {
            let ctx = (api().create)(client, ptr::null_mut());
            assert!(!ctx.is_null() && (api().bind)(ctx));
            (api().configure)(32, 32, false);
            assert!(!(api().pending)());
            expect_error(0);
            Self(ctx)
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the single external owner.
        unsafe {
            (api().unbind)(self.0);
            (api().destroy)(self.0);
        }
    }
}

#[track_caller]
fn expect_error(expected: u32) {
    let error = gl!(c"glGetError", extern "C" fn() -> u32);
    assert_eq!(error(), expected);
    assert_eq!(error(), 0);
}

#[track_caller]
fn integer(name: u32) -> i32 {
    let query = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut value = -1;
    // SAFETY: this helper only queries scalar parameters.
    unsafe { query(name, &mut value) };
    expect_error(0);
    value
}

fn enabled(array: u32) -> bool {
    let is = gl!(c"glIsEnabled", extern "C" fn(u32) -> u8);
    let result = is(array);
    expect_error(0);
    result != 0
}

fn current(name: u32) -> [f32; 4] {
    let get = gl!(c"glGetFloatv", unsafe extern "C" fn(u32, *mut f32));
    let mut value = [0.; 4];
    // SAFETY: current color, normal and UV return at most four floats.
    unsafe { get(name, value.as_mut_ptr()) };
    expect_error(0);
    value
}

#[test]
fn core_and_es_reject_compatibility_arrays() {
    let vertex = gl!(c"glVertexPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let active = gl!(c"glClientActiveTexture", State);
    let element = gl!(c"glArrayElement", unsafe extern "C" fn(i32));
    for client in [0x30a0, 0x30a2] {
        let _ctx = Context::new(client);
        // SAFETY: even a rejected pointer is backed by valid storage.
        unsafe { vertex(4, FLOAT, 0, POINTS.as_ptr().cast()) };
        expect_error(INVALID_OPERATION);
        enable(VERTEX);
        expect_error(INVALID_OPERATION);
        disable(COLOR);
        expect_error(INVALID_OPERATION);
        active(TEXTURE0);
        expect_error(INVALID_OPERATION);
        unsafe { element(0) };
        expect_error(INVALID_OPERATION);
        assert!(!(api().pending)());
    }
}

#[test]
fn array_element_updates_attributes_before_vertex_and_keeps_units_independent() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let color = gl!(c"glColorPointer", Pointer);
    let normal = gl!(
        c"glNormalPointer",
        unsafe extern "C" fn(u32, i32, *const c_void)
    );
    let coord = gl!(c"glTexCoordPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let active = gl!(c"glActiveTexture", State);
    let client = gl!(c"glClientActiveTexture", State);
    let begin = gl!(c"glBegin", State);
    let end = gl!(c"glEnd", extern "C" fn());
    let element = gl!(c"glArrayElement", unsafe extern "C" fn(i32));
    let colors = [[255u8, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]];
    let normals = [[1.0f32, 0., 0.], [0., -1., 0.], [0., 0., 1.]];
    let tex = [[0.0f32, 0.], [0.25, 0.75], [1., 1.]];
    // SAFETY: all four arrays outlive the final element fetch.
    unsafe {
        vertex(3, FLOAT, 16, POINTS.as_ptr().cast());
        color(4, UBYTE, 0, colors.as_ptr().cast());
        normal(FLOAT, 0, normals.as_ptr().cast());
    }
    for array in [VERTEX, COLOR, NORMAL] {
        assert!(!enabled(array));
        enable(array);
        assert!(enabled(array));
    }
    client(TEXTURE0 + 2);
    unsafe { coord(2, FLOAT, 0, tex.as_ptr().cast()) };
    enable(COORD);
    expect_error(0);
    for (name, expected) in [
        (0x84e0, TEXTURE0),
        (0x84e1, TEXTURE0 + 2),
        (0x807a, 3),
        (0x807b, FLOAT),
        (0x807c, 16),
        (0x807e, FLOAT),
        (0x807f, 0),
        (0x8081, 4),
        (0x8082, UBYTE),
        (0x8083, 0),
        (0x8088, 2),
        (0x8089, FLOAT),
        (0x808a, 0),
    ] {
        assert_eq!(integer(name), expected as i32, "pname {name:x}");
    }
    client(TEXTURE0);
    assert!(!enabled(COORD));
    active(TEXTURE0 + 2);
    assert!(!enabled(COORD));
    begin(TRIANGLES);
    for index in [2, 0, 1] {
        unsafe { element(index) };
    }
    end();
    expect_error(0);
    assert!((api().pending)());
    assert_eq!(current(0x0b00), [0., 1., 0., 128. / 255.]);
    assert_eq!(&current(0x0b02)[..3], &normals[1]);
    assert_eq!(current(0x0b03), [0.25, 0.75, 0., 1.]);
    active(TEXTURE0);
    assert_eq!(current(0x0b03), [0., 0., 0., 1.]);
    client(TEXTURE0 + 2);
    assert!(enabled(COORD));
    disable(COORD);
    assert!(!enabled(COORD));
}

#[test]
fn invalid_formats_and_begin_guards_do_not_replace_live_client_pointers() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let color = gl!(c"glColorPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let client = gl!(c"glClientActiveTexture", State);
    let draw = gl!(c"glDrawArrays", Draw);
    let begin = gl!(c"glBegin", State);
    let end = gl!(c"glEnd", extern "C" fn());
    let data = POINTS.as_ptr().cast();
    // SAFETY: test invalid declarations on a live client buffer.
    unsafe {
        vertex(4, FLOAT, 0, data);
        enable(VERTEX);
        expect_error(0);
        vertex(1, FLOAT, 0, data);
        expect_error(INVALID_VALUE);
        vertex(3, UBYTE, 0, data);
        expect_error(INVALID_ENUM);
        color(2, FLOAT, 0, data);
        expect_error(INVALID_VALUE);
        vertex(3, FLOAT, -1, data);
        expect_error(INVALID_VALUE);
        client(TEXTURE0 + 32);
        expect_error(INVALID_ENUM);
        enable(0x0de1);
        expect_error(INVALID_ENUM);
        begin(TRIANGLES);
        disable(VERTEX);
        end();
        expect_error(INVALID_OPERATION);
        assert!(enabled(VERTEX));
        assert_eq!(integer(0x807a), 4);
        assert_eq!(integer(0x84e1), TEXTURE0 as i32);
        draw(TRIANGLES, 0, 2);
        expect_error(0);
        assert!(!(api().pending)());
        draw(TRIANGLES, 1, 3);
        expect_error(0);
        assert!((api().pending)());
    }
}

#[test]
fn vbo_quad_list_survives_store_replacement_and_name_deletion() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let generate = gl!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind = gl!(c"glBindBuffer", Bind);
    let data = gl!(c"glBufferData", Data);
    let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    let vertex = gl!(c"glVertexPointer", Pointer);
    let color = gl!(c"glColorPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let draw = gl!(c"glDrawElements", Elements);
    let create = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let get = gl!(
        c"glGetPointerv",
        unsafe extern "C" fn(u32, *mut *const c_void)
    );
    let mut name = 0;
    let mut bytes = Vec::from([3u8, 0, 2, 0, 1, 0, 0, 0]);
    for p in POINTS {
        for lane in p {
            bytes.extend(lane.to_ne_bytes());
        }
        bytes.extend([255, 0, 128, 255]);
    }
    // SAFETY: a single bound store holds four u16 indices followed by
    // interleaved XYZW and RGBA. Every pointer below denotes a VBO offset.
    unsafe {
        generate(1, &mut name);
        bind(ARRAY, name);
        bind(ELEMENT, name);
        data(ARRAY, bytes.len() as isize, bytes.as_ptr().cast(), 0x88e4);
        vertex(4, FLOAT, 20, ptr::without_provenance(8));
        color(4, UBYTE, 20, ptr::without_provenance(24));
        enable(VERTEX);
        enable(COLOR);
        bind(ARRAY, 0);
        expect_error(0);
        assert_eq!(integer(0x8894), 0);
        for pname in [0x8895, 0x8896, 0x8898] {
            assert_eq!(integer(pname), name as i32);
        }
        let mut offset = ptr::null();
        get(0x808e, &mut offset);
        assert_eq!(offset.addr(), 8);
        get(0x8090, &mut offset);
        assert_eq!(offset.addr(), 24);
        draw(QUADS, 4, USHORT, ptr::without_provenance(bytes.len() - 4));
        expect_error(INVALID_OPERATION);
        assert!(!(api().pending)());
        create(23, 0x1300);
        draw(QUADS, 4, USHORT, ptr::null());
        finish();
        expect_error(0);
        assert!(!(api().pending)());
        disable(COLOR);
        disable(VERTEX);
        data(ELEMENT, 0, ptr::null(), 0x88e4);
        delete(1, &name);
    }
    assert_eq!(integer(0x8895), 0);
    assert_eq!(integer(0x8896), 0);
    assert_eq!(integer(0x8898), 0);
    call(23);
    expect_error(0);
    assert!((api().pending)());
    assert!(!enabled(VERTEX) && !enabled(COLOR));
}

#[test]
fn deleted_buffer_offset_never_becomes_a_client_pointer() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let bind = gl!(c"glBindBuffer", Bind);
    let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    let vertex = gl!(c"glVertexPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let draw = gl!(c"glDrawArrays", Draw);
    // Give the offset the numeric value of a *valid* pointer. A mistaken
    // fallback would queue a triangle instead of faulting the test process.
    let readable = POINTS.as_ptr().cast();
    bind(ARRAY, 17);
    unsafe { vertex(4, FLOAT, 0, readable) };
    enable(VERTEX);
    assert_eq!(integer(0x8896), 17);
    unsafe { delete(1, &17) };
    assert_eq!(integer(0x8896), 0);
    assert_eq!(integer(0x8894), 0);
    assert!(enabled(VERTEX));
    unsafe { draw(TRIANGLES, 0, 3) };
    expect_error(INVALID_OPERATION);
    assert!(!(api().pending)());
    // Only a new descriptor supplied while unbound authorizes client reads.
    unsafe {
        vertex(4, FLOAT, 0, readable);
        draw(TRIANGLES, 0, 3);
    }
    expect_error(0);
    assert!((api().pending)());
}

#[test]
fn compiled_elements_copy_client_attributes_but_pointer_state_is_immediate() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let color = gl!(c"glColorPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let begin = gl!(c"glBegin", State);
    let end = gl!(c"glEnd", extern "C" fn());
    let element = gl!(c"glArrayElement", unsafe extern "C" fn(i32));
    let create = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let mut rgb = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]];
    create(8, 0x1300);
    // SAFETY: all elements exist when compiled and remain mapped through replay.
    unsafe {
        vertex(4, FLOAT, 0, POINTS.as_ptr().cast());
        color(3, UBYTE, 0, rgb.as_ptr().cast());
    }
    enable(VERTEX);
    enable(COLOR);
    assert!(enabled(VERTEX) && enabled(COLOR));
    begin(TRIANGLES);
    for i in [1, 2, 0] {
        unsafe { element(i) };
    }
    end();
    finish();
    expect_error(0);
    assert!(!(api().pending)());
    assert_eq!(current(0x0b00), [1.; 4]);
    rgb.fill([0, 0, 0]);
    disable(COLOR);
    disable(VERTEX);
    call(8);
    expect_error(0);
    assert!((api().pending)());
    assert_eq!(current(0x0b00), [1., 0., 0., 1.]);
    assert!(!enabled(VERTEX) && !enabled(COLOR));
}

pub(super) fn install_ftransform() {
    let create = gl!(c"glCreateProgram", extern "C" fn() -> u32);
    let shader = gl!(c"glCreateShader", extern "C" fn(u32) -> u32);
    let source = gl!(
        c"glShaderSource",
        unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32)
    );
    let compile = gl!(c"glCompileShader", State);
    let attach = gl!(c"glAttachShader", Bind);
    let link = gl!(c"glLinkProgram", State);
    let use_program = gl!(c"glUseProgram", State);
    let query = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
    let uniform = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let tint = gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32));
    let p = create();
    for (kind, text) in [
        (
            0x8b31,
            include_str!("../../../../compiler/tests/shaders/compat.vert"),
        ),
        (
            0x8b30,
            include_str!("../../../../compiler/tests/shaders/compat.frag"),
        ),
    ] {
        let s = shader(kind);
        // SAFETY: each string is static and has an explicit byte count.
        unsafe { source(s, 1, &text.as_ptr().cast(), &(text.len() as i32)) };
        compile(s);
        attach(p, s);
    }
    link(p);
    let mut linked = 0;
    unsafe { query(p, 0x8b82, &mut linked) };
    assert_eq!(linked, 1);
    use_program(p);
    let slot = unsafe { uniform(p, c"tint".as_ptr()) };
    assert!(slot >= 0);
    tint(slot, 1., 0., 1., 1.);
    expect_error(0);
}

#[test]
fn conventional_gl_vertex_program_validates_the_bound_store_and_reads_client_xyzw() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    install_ftransform();
    let bind = gl!(c"glBindBuffer", Bind);
    let data = gl!(c"glBufferData", Data);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let enable = gl!(c"glEnableClientState", State);
    let draw = gl!(c"glDrawArrays", Draw);
    let indexed = gl!(c"glDrawElements", Elements);
    // SAFETY: one float short in *buffer storage* must fail the fetch of
    // the last W. A generic current attribute would incorrectly pass.
    unsafe {
        bind(ARRAY, 11);
        data(ARRAY, 44, POINTS.as_ptr().cast(), 0x88e4);
        vertex(4, FLOAT, 0, ptr::null());
        enable(VERTEX);
        draw(TRIANGLES, 0, 3);
        expect_error(INVALID_OPERATION);
        assert!(!(api().pending)());
        bind(ARRAY, 0);
        vertex(4, FLOAT, 0, POINTS.as_ptr().cast());
        let order = [3u8, 1, 2];
        indexed(TRIANGLES, 3, UBYTE, order.as_ptr().cast());
        expect_error(0);
        assert!((api().pending)());
        draw(TRIANGLES, 1, 3);
        expect_error(0);
    }
}

#[test]
fn indexed_textured_list_copies_the_selected_client_stream_before_replay() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let coord = gl!(c"glTexCoordPointer", Pointer);
    let client = gl!(c"glClientActiveTextureARB", State);
    let enable = gl!(c"glEnableClientState", State);
    let active = gl!(c"glActiveTexture", State);
    let bind = gl!(c"glBindTexture", Bind);
    let image = gl!(
        c"glTexImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    let texture = gl!(c"glEnable", State);
    let draw = gl!(c"glDrawElements", Elements);
    let create = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let coords = [
        [0f32, 0., 0., 1.],
        [1., 0., 0., 1.],
        [1., 1., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 0., 0.],
    ];
    let mut uv = coords;
    let mut order = [0u16, 1, 2, 3];
    // Only server unit 3 is enabled. Both selectors point back at unit
    // zero by draw time. All five indices below address valid storage.
    let mut points = [[0f32; 4]; 5];
    points[..4].copy_from_slice(&POINTS);
    points[4] = POINTS[0];
    active(TEXTURE0 + 3);
    bind(0x0de1, 21);
    // SAFETY: one complete RGBA pixel and five complete vertex/UV records.
    unsafe {
        image(
            0x0de1,
            0,
            0x1908,
            1,
            1,
            0,
            0x1908,
            UBYTE,
            [255u8; 4].as_ptr().cast(),
        );
        texture(0x0de1);
        active(TEXTURE0);
        vertex(4, FLOAT, 0, points.as_ptr().cast());
        enable(VERTEX);
        client(TEXTURE0 + 3);
        coord(4, FLOAT, 0, uv.as_ptr().cast());
        enable(COORD);
        client(TEXTURE0);
        create(9, 0x1300);
        draw(QUADS, 4, USHORT, order.as_ptr().cast());
        finish();
        expect_error(0);
        assert!(!(api().pending)());
        // Projective Q is unsupported in the fixed texture program. These
        // direct draws prove capture observed unit 3 and the caller's indices.
        uv[1][3] = 0.;
        draw(QUADS, 4, USHORT, order.as_ptr().cast());
        expect_error(INVALID_OPERATION);
        uv[1][3] = 1.;
        order[0] = 4;
        draw(QUADS, 4, USHORT, order.as_ptr().cast());
        expect_error(INVALID_OPERATION);
        assert!(!(api().pending)());
        uv.fill([0.; 4]);
        call(9);
        expect_error(0);
        assert!((api().pending)());
    }
}

const EDGE_FLAG: u32 = 0x0b43;
const EDGE: u32 = 0x8079;
const EDGE_STRIDE: u32 = 0x808c;
const EDGE_POINTER: u32 = 0x8093;
const EDGE_BUFFER: u32 = 0x889b;
type EdgePointer = unsafe extern "C" fn(i32, *const c_void);
type Generate = unsafe extern "C" fn(i32, *mut u32);

fn edge_pointer() -> *const c_void {
    let get = gl!(
        c"glGetPointerv",
        unsafe extern "C" fn(u32, *mut *const c_void)
    );
    let mut out = ptr::null();
    // SAFETY: output is one pointer-sized value.
    unsafe { get(EDGE_POINTER, &mut out) }
    expect_error(0);
    out
}
fn flag() -> bool {
    let get = gl!(c"glGetBooleanv", unsafe extern "C" fn(u32, *mut u8));
    let mut out = [3u8; 3];
    // SAFETY: one GLboolean output between sentinel bytes.
    unsafe { get(EDGE_FLAG, out.as_mut_ptr().add(1)) }
    expect_error(0);
    assert_eq!((out[0], out[2]), (3, 3));
    out[1] != 0
}
fn wire() {
    gl!(c"glPolygonMode", Bind)(0x408, 0x1b01);
    let vertex = gl!(c"glVertexPointer", Pointer);
    // SAFETY: these four static XYZW positions live beyond the draw.
    unsafe { vertex(4, FLOAT, 0, POINTS.as_ptr().cast()) }
    gl!(c"glEnableClientState", State)(VERTEX);
    expect_error(0);
}
fn edges() -> Vec<u8> {
    dispatch::current(|c| Ok(c.inputs.pending_edges()))
}

#[test]
fn edge_flags_use_byte_stride_apply_before_array_vertices_and_reject_other_profiles() {
    let edge = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let data = [0u8, 4, 0, 9, 1, 0, 2, 0];
    for client in [0x30a0, 0x30a2] {
        let _ctx = Context::new(client);
        // SAFETY: even the unsupported entry point receives valid bytes.
        unsafe { edge(2, data.as_ptr().cast()) }
        expect_error(INVALID_OPERATION);
        enable(EDGE);
        expect_error(INVALID_OPERATION);
    }
    let _ctx = Context::new(DESKTOP_COMPAT);
    wire();
    assert!(flag() && !enabled(EDGE));
    assert_eq!((integer(EDGE_STRIDE), integer(EDGE_BUFFER)), (0, 0));
    assert!(edge_pointer().is_null());
    let begin = gl!(c"glBegin", State);
    let end = gl!(c"glEnd", extern "C" fn());
    let element = gl!(c"glArrayElement", unsafe extern "C" fn(i32));
    let set = gl!(c"glEdgeFlag", extern "C" fn(u8));
    let vector = gl!(c"glEdgeFlagv", unsafe extern "C" fn(*const u8));
    let draw = gl!(c"glDrawArrays", Draw);
    // SAFETY: nonzero stride selects bytes 0,2,4,6. The remaining bytes
    // guard against accidentally treating edge data as tightly packed.
    unsafe {
        edge(2, data.as_ptr().cast());
        enable(EDGE);
        assert!(enabled(EDGE));
        assert_eq!(integer(EDGE_STRIDE), 2);
        assert_eq!(integer(EDGE), 1);
        edge(-1, ptr::null());
        expect_error(INVALID_VALUE);
        begin(TRIANGLES);
        edge(1, ptr::null());
        element(0);
        element(3);
        element(2);
        end();
        expect_error(INVALID_OPERATION);
        assert_eq!(edge_pointer(), data.as_ptr().cast());
        assert_eq!(edges(), [0b110]);
        disable(VERTEX);
        element(1);
        assert!(!flag());
        element(3);
        assert!(flag());
        disable(EDGE);
        element(0);
        assert!(flag());
        enable(VERTEX);
        set(0);
        draw(TRIANGLES, 0, 3);
        vector(&7);
        draw(TRIANGLES, 0, 3);
        assert_eq!(edges(), [0b110, 0, 7]);
        expect_error(0);
    }
}

#[test]
fn mapped_edge_vbo_is_rejected_and_compiled_quad_keeps_copied_flags_after_deletion() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    wire();
    let generate = gl!(c"glGenBuffers", Generate);
    let bind = gl!(c"glBindBuffer", Bind);
    let data = gl!(c"glBufferData", Data);
    let edge = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let unmap = gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let map = gl!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    let compile = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let draw = gl!(c"glDrawArrays", Draw);
    let mut name = 0;
    let bytes = [9u8, 9, 9, 9, 1, 0, 1, 0];
    let offset = ptr::without_provenance(4);
    // SAFETY: VBO offset remains a byte offset. After deletion the call
    // must reject this stale binding without dereferencing an address.
    unsafe {
        generate(1, &mut name);
        bind(ARRAY, name);
        data(ARRAY, 8, bytes.as_ptr().cast(), 0x88e4);
        compile(52, 0x1300);
        edge(0, offset);
        enable(EDGE);
        assert!(enabled(EDGE));
        assert_eq!(edge_pointer(), offset);
        assert_eq!(integer(EDGE_BUFFER), name as i32);
        draw(QUADS, 0, 4);
        finish();
        assert!(edges().is_empty());
        assert!(!map(ARRAY, 0, 8, 1).is_null());
        draw(QUADS, 0, 4);
        expect_error(INVALID_OPERATION);
        assert!(edges().is_empty());
        assert_eq!(unmap(ARRAY), 1);
        data(ARRAY, 7, bytes.as_ptr().cast(), 0x88e4);
        draw(QUADS, 0, 4);
        expect_error(INVALID_OPERATION);
        assert!(edges().is_empty());
        delete(1, &name);
        assert_eq!(integer(EDGE_BUFFER), 0);
        draw(QUADS, 0, 4);
        expect_error(INVALID_OPERATION);
        call(52);
        expect_error(0);
        assert_eq!(edges(), [0b001, 0b010]);
        // Client state commands inside a list changed the compiling
        // context immediately. Replaying the list cannot restore pointers.
        assert_eq!(integer(EDGE_BUFFER), 0);
        assert!(enabled(EDGE));
    }
}

#[test]
fn range_elements_captures_compatibility_lists_but_base_requires_a_newer_profile() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    wire();
    let draw = gl!(
        c"glDrawRangeElements",
        unsafe extern "C" fn(u32, u32, u32, i32, u32, *const c_void)
    );
    let base = gl!(
        c"glDrawRangeElementsBaseVertex",
        unsafe extern "C" fn(u32, u32, u32, i32, u32, *const c_void, i32)
    );
    let edge = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let open = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let mut flags = [1u8, 0, 1, 0];
    let mut indices = [0u16, 1, 2, 3];
    // SAFETY: four live client indices, flags and positions at compile time.
    unsafe {
        edge(0, flags.as_ptr().cast());
        enable(EDGE);
        base(TRIANGLES, 0, 3, 3, USHORT, indices.as_ptr().cast(), 0);
        expect_error(INVALID_OPERATION);
        open(8, 0x1300);
        draw(QUADS, 0, 3, 4, USHORT, indices.as_ptr().cast());
        finish();
    }
    expect_error(0);
    flags.fill(0);
    indices.fill(0);
    assert!(edges().is_empty());
    call(8);
    expect_error(0);
    // Quad (0,1,2,3) keeps edges 0→1 and 2→3. Both diagonals stay hidden.
    assert_eq!(edges(), [0b001, 0b010]);
}

#[test]
fn multi_draw_compatibility_lists_copy_client_streams_and_reject_base_vertex() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    wire();
    let arrays = gl!(
        c"glMultiDrawArrays",
        unsafe extern "C" fn(u32, *const i32, *const i32, i32)
    );
    let elements = gl!(
        c"glMultiDrawElements",
        unsafe extern "C" fn(u32, *const i32, u32, *const *const c_void, i32)
    );
    let base = gl!(
        c"glMultiDrawElementsBaseVertex",
        unsafe extern "C" fn(u32, *const i32, u32, *const *const c_void, i32, *const i32)
    );
    let edge = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let open = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let mut flags = [1u8, 0, 1, 0];
    let mut indices = [[0u16, 1, 2, 3], [1, 2, 3, 0]];
    let mut offsets = [
        indices[0].as_ptr().cast(),
        ptr::null(),
        indices[1].as_ptr().cast(),
    ];
    let mut counts = [4, 0, 4];
    let first = [0, 0, 0];
    // SAFETY: two four-index client streams and four edge flags remain
    // live until the list has captured both parameter tables.
    unsafe {
        edge(0, flags.as_ptr().cast());
        enable(EDGE);
        base(
            QUADS,
            counts.as_ptr(),
            USHORT,
            offsets.as_ptr(),
            3,
            first.as_ptr(),
        );
        expect_error(INVALID_OPERATION);
        open(11, 0x1300);
        arrays(QUADS, first.as_ptr(), counts.as_ptr(), 3);
        elements(QUADS, counts.as_ptr(), USHORT, offsets.as_ptr(), 3);
        finish();
    }
    expect_error(0);
    indices.fill([0; 4]);
    flags.fill(0);
    offsets.fill(ptr::null());
    counts.fill(0);
    assert!(edges().is_empty());
    call(11);
    expect_error(0);
    assert_eq!(edges(), [1, 2, 1, 2, 1, 2, 4, 1]);
}

#[test]
fn restart_and_instances_preserve_polygon_boundaries_and_list_values() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    wire();
    let edge = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let draw = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let elements = gl!(c"glDrawElements", Elements);
    let open = gl!(c"glNewList", Bind);
    let finish = gl!(c"glEndList", extern "C" fn());
    let call = gl!(c"glCallList", State);
    let disable = gl!(c"glDisable", State);
    let mut flags = [1u8, 0, 1, 0];
    let mut indices = [7u8, 0, 1, 2, 3, 7, 7, 1, 2, 3, 0, 7, 0, 1, 7];
    gl!(c"glPrimitiveRestartIndex", State)(7);
    gl!(c"glEnable", State)(0x8f9d);
    // SAFETY: the restart marker is not a vertex index. The two complete
    // segments and the incomplete tail only reference the four live lanes.
    unsafe {
        edge(0, flags.as_ptr().cast());
        enable(EDGE);
        draw(
            QUADS,
            indices.len() as i32,
            UBYTE,
            indices.as_ptr().cast(),
            2,
        );
        expect_error(0);
        let masks = [1, 2, 4, 1];
        assert_eq!(edges(), masks.repeat(2));
        (api().begin)(0);
        open(6, 0x1300);
        elements(QUADS, indices.len() as i32, UBYTE, indices.as_ptr().cast());
        finish();
        flags.fill(0);
        indices.fill(0);
        disable(0x8f9d);
        assert!(edges().is_empty());
        call(6);
        expect_error(0);
        assert_eq!(edges(), masks);
        (api().begin)(0);
        let order = [0u8, 1, 2, 3];
        draw(8, 4, UBYTE, order.as_ptr().cast(), 3);
        expect_error(0);
        // A quad strip has an implicit boundary even for false edge flags.
        assert_eq!(edges(), [0b011, 0b101].repeat(3));
    }
}

#[test]
fn linked_gl_vertex_uses_the_same_edge_bytes_and_restart_boundaries_as_fixed_draws() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    install_ftransform();
    wire();
    let draw = gl!(c"glDrawArrays", Draw);
    let indexed = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let flags = gl!(c"glEdgeFlagPointer", EdgePointer);
    let enable = gl!(c"glEnableClientState", State);
    let disable = gl!(c"glDisableClientState", State);
    let set = gl!(c"glEdgeFlag", extern "C" fn(u8));
    let restart = gl!(c"glPrimitiveRestartIndex", State);
    let on = gl!(c"glEnable", State);
    let data = [1u8, 0, 1, 0];
    let indices = [0u8, 1, 2, 3, 99, 1, 2, 3, 0];
    // SAFETY: the input stream has four entries. The marker 99 is
    // stripped during assembly before any client edge lookup.
    unsafe {
        draw(TRIANGLES, 0, 3);
        set(0);
        draw(TRIANGLES, 0, 3);
        assert_eq!(edges(), [7, 0]);
        flags(0, data.as_ptr().cast());
        enable(EDGE);
        draw(TRIANGLES, 0, 3);
        assert_eq!(edges(), [7, 0, 5]);
        (api().begin)(0);
        restart(99);
        on(0x8f9d);
        indexed(QUADS, 9, UBYTE, indices.as_ptr().cast(), 2);
        expect_error(0);
        assert_eq!(edges(), [1, 2, 4, 1].repeat(2));
        (api().begin)(0);
        draw(9, 0, 4); // Polygon fan: the diagonal is not a boundary.
        assert_eq!(edges(), [1, 2]);
        disable(EDGE);
        draw(QUADS, 0, 4);
        assert_eq!(edges(), [1, 2, 0, 0]);
        draw(8, 0, 4); // Quad strip is unaffected by glEdgeFlag(false).
        assert_eq!(edges(), [1, 2, 0, 0, 3, 5]);
    }
    expect_error(0);
}

#[test]
fn named_vaos_own_edge_binding_and_reject_reinterpreted_offsets() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    install_ftransform();
    wire();
    let flags = gl!(c"glEdgeFlagPointer", EdgePointer);
    let vertex = gl!(c"glVertexPointer", Pointer);
    let create = gl!(c"glGenVertexArrays", Generate);
    let vao = gl!(c"glBindVertexArray", State);
    let bind = gl!(c"glBindBuffer", Bind);
    let data = gl!(c"glBufferData", Data);
    let remove = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    let enable = gl!(c"glEnableClientState", State);
    let draw = gl!(c"glDrawArrays", Draw);
    let mut name = 0;
    let bytes = [0u8, 0, 1, 0, 1, 1];
    // SAFETY: host addresses refer to complete live arrays. With a VBO
    // bound both pointers are byte offsets into the allocated stores.
    unsafe {
        create(1, &mut name);
        vao(name);
        flags(0, bytes.as_ptr().cast());
        expect_error(INVALID_OPERATION);
        bind(ARRAY, 30);
        data(ARRAY, 64, POINTS.as_ptr().cast(), 0x88e4);
        vertex(4, FLOAT, 0, ptr::null());
        enable(VERTEX);
        bind(ARRAY, 40);
        data(ARRAY, 6, bytes.as_ptr().cast(), 0x88e4);
        flags(0, ptr::without_provenance(2));
        enable(EDGE);
        assert_eq!(integer(EDGE_BUFFER), 40);
        vao(0);
        assert_eq!(integer(EDGE_BUFFER), 0);
        assert!(!enabled(EDGE));
        assert!(edge_pointer().is_null());
        vao(name);
        assert!(enabled(EDGE));
        assert_eq!(integer(EDGE_BUFFER), 40);
        assert_eq!(edge_pointer() as usize, 2);
        draw(QUADS, 0, 4);
        expect_error(0);
        assert_eq!(edges(), [5, 2]);
        remove(1, &40);
        assert_eq!(integer(EDGE_BUFFER), 0);
        draw(TRIANGLES, 0, 3);
        expect_error(INVALID_OPERATION);
        assert_eq!(edges(), [5, 2]);
    }
}
mod alpha;
mod attrib;
