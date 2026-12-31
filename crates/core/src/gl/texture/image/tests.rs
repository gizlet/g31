use super::*;
use std::ptr::null_mut;
const ES: u32 = 0x30a0;
const UNIT: u32 = 2;
const NAME: u32 = 0x8f3a;
const QUERIES: [u32; 6] = [NAME, 0x8f3b, 0x8f3c, 0x8f3d, 0x8f3e, 0x906e];
const INITIAL: [i32; 6] = [0, 0, 0, 0, READ_ONLY as i32, R32UI as i32];
type Bind = extern "C" fn(u32, u32, i32, u8, i32, u32, u32);
fn api() -> &'static g31_abi::GlApi {
    // SAFETY: static driver table.
    unsafe { &*crate::gl::table() }
}
macro_rules! gl {
    ($name:literal,$ty:ty) => {{
        // SAFETY: each signature is the exact ABI of this resident GL entry.
        unsafe {
            let ptr = (api().get_proc)($name.as_ptr());
            assert!(!ptr.is_null(), "{:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(ptr)
        }
    }};
}
fn expect(code: u32) {
    assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), code)
}
fn session(profile: u32, f: impl FnOnce(g31_abi::Handle)) {
    let gl = api();
    // SAFETY: all tests keep their CPU-only context alive while bound.
    unsafe {
        let ctx = (gl.create)(profile, null_mut());
        assert!(!ctx.is_null() && (gl.bind)(ctx));
        f(ctx);
        expect(0);
        assert!((gl.unbind)(ctx));
        (gl.destroy)(ctx);
    }
}
fn generate_name() -> u32 {
    let mut name = 0;
    let names = gl!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32));
    // SAFETY: one writable GLuint.
    unsafe { names(1, &mut name) }
    assert_ne!(name, 0);
    name
}
fn immutable(name: u32, internal: u32, width: i32) {
    gl!(c"glBindTexture", extern "C" fn(u32, u32))(TARGET, name);
    gl!(c"glTexStorage2D", extern "C" fn(u32, i32, u32, i32, i32))(TARGET, 3, internal, width, 7);
    expect(0);
}
fn rgba() -> u32 {
    let name = generate_name();
    immutable(name, RGBA8, 13);
    name
}
fn image(unit: u32, name: u32, level: i32) {
    gl!(c"glBindImageTexture", Bind)(unit, name, level, 0, 0, WRITE_ONLY, RGBA8);
    expect(0);
}
fn integer(key: u32) -> i32 {
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut out = [-77; 2];
    // SAFETY: one queried value followed by a canary.
    unsafe { get(key, out.as_mut_ptr()) }
    assert_eq!(out[1], -77);
    out[0]
}
fn state(unit: u32) -> [i32; 6] {
    let get = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
    QUERIES.map(|key| {
        let mut out = [-77; 2];
        // SAFETY: single-value indexed state.
        unsafe { get(key, unit, out.as_mut_ptr()) }
        assert_eq!(out[1], -77);
        expect(0);
        out[0]
    })
}

#[test]
fn unit_limits_and_all_query_types_remain_independent_of_active_texture() {
    session(ES, |_| {
        for (key, n) in [
            (0x8f38, 8),
            (0x8f39, 32),
            (0x90ca, 0),
            (0x90cb, 0),
            (0x90cc, 0),
            (0x90cd, 0),
            (0x90ce, 0),
            (0x90cf, 8),
            (0x91bd, 8),
        ] {
            assert_eq!(integer(key), n);
        }
        for unit in 0..LIMIT {
            assert_eq!(state(unit), INITIAL);
        }
        let name = 0xff00_1234;
        immutable(name, RGBA8, 13);
        let get = gl!(
            c"glGetTexParameteriv",
            unsafe extern "C" fn(u32, u32, *mut i32)
        );
        let mut criterion = 0;
        // SAFETY: one writable parameter.
        unsafe { get(TARGET, 0x90c7, &mut criterion) }
        assert_eq!(criterion, 0x90c8);
        image(UNIT, name, 1);
        gl!(c"glActiveTexture", extern "C" fn(u32))(UNIT0 + UNIT);
        assert_eq!(integer(0x8069), 0);
        assert_eq!(
            state(UNIT),
            [name as i32, 1, 0, 0, WRITE_ONLY as i32, RGBA8 as i32]
        );
        let i = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
        let wide = gl!(
            c"glGetInteger64i_v",
            unsafe extern "C" fn(u32, u32, *mut i64)
        );
        let boolean = gl!(c"glGetBooleani_v", unsafe extern "C" fn(u32, u32, *mut u8));
        for (key, want) in QUERIES.into_iter().zip([name, 1, 0, 0, WRITE_ONLY, RGBA8]) {
            assert_eq!(integer(key), -77);
            expect(INVALID_ENUM);
            let (mut values, mut flags, mut bad) = ([-1i64; 2], [42u8; 2], -77);
            // SAFETY: all three outputs are scalar and checked for overruns.
            unsafe {
                wide(key, UNIT, values.as_mut_ptr());
                boolean(key, UNIT, flags.as_mut_ptr());
                expect(0);
                i(key, LIMIT, &mut bad);
                expect(INVALID_VALUE);
                wide(key, LIMIT, values.as_mut_ptr());
                expect(INVALID_VALUE);
                boolean(key, LIMIT, flags.as_mut_ptr());
                expect(INVALID_VALUE);
            }
            assert_eq!(bad, -77);
            assert_eq!(values, [i64::from(want), -1]);
            assert_eq!(flags, [u8::from(want != 0), 42]);
        }
    });
}

#[test]
fn arguments_are_checked_before_replacing_an_immutable_binding() {
    session(ES, |_| {
        let a = rgba();
        let mutable = generate_name();
        let unused = generate_name();
        super::super::bind(TARGET, mutable);
        let b = gl!(c"glBindImageTexture", Bind);
        image(UNIT, a, 1);
        let previous = state(UNIT);
        for (unit, name, level, layer, access, format, error) in [
            (LIMIT, a, 0, 0, WRITE_ONLY, RGBA8, INVALID_VALUE),
            (UNIT, 0x7fff0000, 0, 0, WRITE_ONLY, RGBA8, INVALID_VALUE),
            (UNIT, unused, 0, 0, WRITE_ONLY, RGBA8, INVALID_VALUE),
            (UNIT, mutable, 0, 0, WRITE_ONLY, RGBA8, INVALID_OPERATION),
            (UNIT, a, -1, 0, WRITE_ONLY, RGBA8, INVALID_VALUE),
            (UNIT, a, 0, -1, WRITE_ONLY, RGBA8, INVALID_VALUE),
            (UNIT, a, 0, 0, 0, RGBA8, INVALID_ENUM),
            (UNIT, a, 0, 0, WRITE_ONLY, RGB8, INVALID_VALUE),
            (UNIT, 0, -1, 0, WRITE_ONLY, RGBA8, INVALID_VALUE),
        ] {
            b(unit, name, level, 1, layer, access, format);
            expect(error);
            assert_eq!(state(UNIT), previous);
        }
        for format in [
            0x8814, 0x881a, 0x822e, 0x8d70, 0x8d76, 0x8d7c, 0x8236, 0x8d82, 0x8d88, 0x8d8e, 0x8235,
            RGBA8, 0x8f97,
        ] {
            b(UNIT, a, 2, 1, 4, READ_ONLY, format);
            assert_eq!(
                state(UNIT),
                [a as i32, 2, 0, 0, READ_ONLY as i32, format as i32]
            );
        }
        b(UNIT, a, i32::MAX, 0, 4, READ_WRITE, RGBA8);
        assert_eq!(
            state(UNIT),
            [a as i32, i32::MAX, 0, 0, READ_WRITE as i32, RGBA8 as i32]
        );
        b(UNIT, 0, 2, 1, 5, WRITE_ONLY, 0x8814);
        assert_eq!(state(UNIT), [0, 2, 0, 0, WRITE_ONLY as i32, 0x8814]);
    });
}

#[test]
fn desktop_contexts_keep_image_commands_and_queries_disabled() {
    for profile in [0x30a2, g31_abi::DESKTOP_COMPAT] {
        session(profile, |_| {
            gl!(c"glBindImageTexture", Bind)(0, 0, 0, 0, 0, READ_ONLY, R32UI);
            expect(INVALID_OPERATION);
            assert_eq!(integer(0x8f38), -77);
            expect(INVALID_ENUM);
            let mut out = -11;
            let get = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
            // SAFETY: one writable GLint.
            unsafe { get(NAME, 0, &mut out) };
            expect(INVALID_ENUM);
            assert_eq!(out, -11);
        });
    }
}

mod plan;

mod load;

mod word;
