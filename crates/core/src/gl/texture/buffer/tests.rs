use super::*;
use std::ptr::null_mut;
const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;
const COMPAT: u32 = g31_abi::DESKTOP_COMPAT;
const TEX: u32 = 0x8c2c;
const DATA: u32 = 0x8c2d;
const WIDTH: u32 = 0x1000;
const IFMT: u32 = 0x1003;
const SIZE: u32 = 0x919e;
const OFFSET: u32 = 0x919d;
fn api() -> &'static g31_abi::GlApi {
    // SAFETY: resident function table.
    unsafe { &*crate::gl::table() }
}
macro_rules! gl {
    ($name:literal,$t:ty) => {{
        // SAFETY: the function signature matches this GL entry point.
        unsafe {
            let ptr = (api().get_proc)($name.as_ptr());
            assert!(!ptr.is_null());
            std::mem::transmute::<*const c_void, $t>(ptr)
        }
    }};
}
fn expect(err: u32) {
    assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), err);
}
fn context(profile: u32, body: impl FnOnce(g31_abi::Handle)) {
    let gl = api();
    // SAFETY: each test owns its contexts until unbind.
    unsafe {
        let ctx = (gl.create)(profile, null_mut());
        assert!(!ctx.is_null() && (gl.bind)(ctx));
        body(ctx);
        expect(0);
        assert!((gl.unbind)(ctx));
        (gl.destroy)(ctx);
    }
}
fn value(p: u32) -> i32 {
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut out = -1;
    // SAFETY: every pname under test is scalar.
    unsafe { get(p, &mut out) }
    out
}
fn query(key: u32) -> i32 {
    let get = gl!(
        c"glGetTexLevelParameteriv",
        unsafe extern "C" fn(u32, i32, u32, *mut i32)
    );
    let mut out = -1;
    // SAFETY: every pname under test is scalar.
    unsafe { get(TARGET, 0, key, &mut out) }
    out
}
type Bind = extern "C" fn(u32, u32);
type Names = unsafe extern "C" fn(i32, *mut u32);
fn name(generate: Names) -> u32 {
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) };
    assert_ne!(id, 0);
    id
}
fn resize(size: isize) {
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    // SAFETY: null requests uninitialized storage without a client read.
    unsafe { data(TARGET, size, null(), 0x88e8) }
}
fn storage(size: isize) -> u32 {
    let id = name(gl!(c"glGenBuffers", Names));
    gl!(c"glBindBuffer", Bind)(TARGET, id);
    resize(size);
    id
}
fn texture() -> u32 {
    let id = name(gl!(c"glGenTextures", Names));
    gl!(c"glBindTexture", Bind)(TARGET, id);
    id
}

#[test]
fn texture_and_buffer_targets_are_independent_and_texture_types_persist() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let set = gl!(c"glTexBuffer", extern "C" fn(u32, u32, u32));
            let tex = gl!(c"glBindTexture", Bind);
            assert_eq!(
                [value(TARGET), value(TEX), query(DATA), query(WIDTH)],
                [0; 4]
            );
            assert_eq!(
                query(IFMT),
                if profile == COMPAT { 0x8040 } else { R8 as i32 }
            );
            let a = storage(31);
            set(TARGET, RGBA8, a);
            let t = texture();
            assert_eq!(query(DATA), 0);
            let b = storage(61);
            set(TARGET, RG8, a);
            let image = name(gl!(c"glGenTextures", Names));
            tex(super::super::TARGET, image);
            assert_eq!(
                [
                    value(TARGET),
                    value(TEX),
                    value(0x8069),
                    query(DATA),
                    query(WIDTH)
                ],
                [b as i32, t as i32, image as i32, a as i32, 15]
            );
            tex(TARGET, image);
            expect(INVALID_OPERATION);
            tex(super::super::TARGET, t);
            expect(INVALID_OPERATION);
            assert_eq!([value(TEX), value(0x8069)], [t as i32, image as i32]);
            active(UNIT0 + 3);
            assert_eq!([value(TEX), query(WIDTH), value(TARGET)], [0, 7, b as i32]);
            tex(TARGET, t);
            set(TARGET, 0x8236, 0);
            assert_eq!(
                [
                    query(DATA),
                    query(WIDTH),
                    query(0x1001),
                    query(0x8071),
                    query(IFMT)
                ],
                [0, 0, 0, 0, 0x8236]
            );
            tex(super::super::TARGET, t);
            expect(INVALID_OPERATION);
            active(UNIT0);
            assert_eq!(query(DATA), 0);
            set(TARGET, RGBA8, a);
            let del = gl!(c"glDeleteTextures", unsafe extern "C" fn(i32, *const u32));
            // SAFETY: t is one live texture name.
            unsafe { del(1, &t) }
            assert_eq!(
                [value(TEX), query(WIDTH), value(0x8069)],
                [0, 7, image as i32]
            );
            active(UNIT0 + 3);
            assert_eq!(value(TEX), 0);
            if profile != CORE {
                tex(super::super::TARGET, t);
                assert_eq!(value(0x8069), t as i32);
            }
        })
    }
}

#[test]
fn deleted_names_keep_their_store_until_detach_even_in_a_shared_unit() {
    let gl = api();
    for profile in [CORE, COMPAT, ES] {
        context(profile, |ctx| {
            let set = gl!(c"glTexBuffer", extern "C" fn(u32, u32, u32));
            let select = gl!(c"glBindTexture", Bind);
            let del = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
            let a = storage(31);
            let t = texture();
            set(TARGET, RGBA8, a);
            // SAFETY: the peer shares only the test's live context.
            let peer = unsafe { (gl.create)(profile, ctx) };
            // SAFETY: both handles remain live until teardown.
            unsafe {
                assert!(!peer.is_null() && (gl.bind)(peer));
                select(TARGET, t);
                assert_eq!(query(WIDTH), 7);
                assert!((gl.bind)(ctx));
                resize(19);
                assert_eq!(query(WIDTH), 4);
                del(1, &a);
                assert_eq!([value(TARGET), query(DATA), query(WIDTH)], [0, a as i32, 4]);
                let other = storage(61);
                assert_eq!(a, other);
                assert!((gl.bind)(peer));
                assert_eq!([query(DATA), query(WIDTH)], [a as i32, 4]);
                set(TARGET, RGBA8, other);
                assert_eq!(query(WIDTH), 15);
                assert!((gl.bind)(ctx));
                assert_eq!(query(WIDTH), 15);
                resize(0);
                assert_eq!(
                    [query(DATA), query(WIDTH), query(0x1001), query(0x8071)],
                    [a as i32, 0, 1, 1]
                );
                (gl.destroy)(peer);
            }
        })
    }
}

#[test]
fn explicit_ranges_preserve_declared_lengths_and_reject_updates_atomically() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let set = gl!(
                c"glTexBufferRange",
                extern "C" fn(u32, u32, u32, isize, isize)
            );
            let a = storage(160);
            texture();
            set(TARGET, RGBA8, a, 64, 23);
            if profile != ES {
                expect(INVALID_OPERATION);
                assert_eq!(value(0x919f), -1);
                expect(INVALID_ENUM);
                assert_eq!(query(SIZE), -1);
                expect(INVALID_ENUM);
                assert_eq!(query(DATA), 0);
                return;
            }
            expect(0);
            assert_eq!(value(0x919f), 64);
            for (off, n) in [
                (-64, 4),
                (16, 4),
                (64, 0),
                (0, -1),
                (128, 33),
                (64, isize::MAX),
            ] {
                set(TARGET, RG8, a, off, n);
                expect(INVALID_VALUE);
                assert_eq!(
                    [query(OFFSET), query(SIZE), query(WIDTH), query(IFMT)],
                    [64, 23, 5, RGBA8 as i32]
                );
            }
            for len in [67, 64, 63, 0, 160] {
                resize(len);
                assert_eq!([query(OFFSET), query(SIZE), query(WIDTH)], [64, 23, 5]);
            }
            set(TARGET, RGBA8, a, 64, 3);
            assert_eq!(query(WIDTH), 0);
            set(TARGET, RG8, 0, -3, -1);
            assert_eq!(
                [query(DATA), query(OFFSET), query(SIZE), query(WIDTH)],
                [0; 4]
            );
            assert_eq!(query(IFMT), RG8 as i32);
            attach(TARGET, RGBA8, a);
            resize(19);
            assert_eq!([query(OFFSET), query(SIZE), query(WIDTH)], [0, 19, 4]);
        })
    }
}

mod formats;

mod capture;
