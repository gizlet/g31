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

fn install_ftransform() {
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
