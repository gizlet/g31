//! Exercise the real C application's shader strings and dispatch signatures.
//! This context owns no device. Verify FBO recording and image lifetimes only.
use super::*;
use std::ffi::{CString, c_char};

const APP: &str = include_str!("../../../../../egl/tests/sampler.c");
const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;
const FBO: u32 = 0x8d40;
const RBO: u32 = 0x8d41;
const ARRAY: u32 = 0x8892;
const UNIT: u32 = 2;

// Parse just the application's adjacent C literals. Fail if its assembly
// changes instead of silently substituting a different shader for this test.
fn strings(es: bool, vertex: bool) -> [CString; 2] {
    let parts = APP.split_once("const char *parts[] = {").unwrap().1;
    let (prefix, body) = parts.trim_start().split_once(',').unwrap();
    let (gles, core) = prefix
        .strip_prefix("es ? ")
        .unwrap()
        .split_once(" : ")
        .unwrap();
    assert!(
        body.trim_start()
            .starts_with("stage == GL_VERTEX_SHADER ? vertex : fragment")
    );
    let literal = |s: &str| {
        let value = s
            .trim()
            .strip_prefix('"')
            .unwrap()
            .strip_suffix('"')
            .unwrap();
        let decoded = value.replace(r"\n", "\n");
        assert!(!decoded.contains(['"', '\\']));
        decoded
    };
    let key = if vertex {
        "const char *vertex ="
    } else {
        "const char *fragment ="
    };
    let text = APP.split_once(key).unwrap().1.split_once("\";").unwrap().0;
    let body: String = format!("{text}\"").trim().lines().map(literal).collect();
    [
        CString::new(literal(if es { gles } else { core })).unwrap(),
        CString::new(body).unwrap(),
    ]
}

macro_rules! pfn {
    ($name:literal, $ty:ty) => {{
        let addr = ((*table()).get_proc)($name.as_ptr());
        assert!(!addr.is_null(), "missing {:?}", $name);
        std::mem::transmute::<*const c_void, $ty>(addr)
    }};
}

fn link(es: bool) {
    // SAFETY: resolve GL signatures from the resident table. Every source
    // string is NUL-terminated and remains live until glShaderSource returns.
    unsafe {
        let program = pfn!(c"glCreateProgram", extern "C" fn() -> u32)();
        assert_ne!(program, 0);
        for stage in [0x8b31, 0x8b30] {
            let shader = pfn!(c"glCreateShader", extern "C" fn(u32) -> u32)(stage);
            assert_ne!(shader, 0);
            let parts = strings(es, stage == 0x8b31);
            let pointers = parts.each_ref().map(|s| s.as_ptr());
            pfn!(
                c"glShaderSource",
                unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32)
            )(shader, 2, pointers.as_ptr(), null());
            pfn!(c"glCompileShader", extern "C" fn(u32))(shader);
            let mut ok = 0;
            pfn!(c"glGetShaderiv", unsafe extern "C" fn(u32, u32, *mut i32))(
                shader, 0x8b81, &mut ok,
            );
            assert_eq!(ok, 1, "stage {stage:#x} {parts:?}");
            pfn!(c"glAttachShader", extern "C" fn(u32, u32))(program, shader);
            pfn!(c"glDeleteShader", extern "C" fn(u32))(shader);
        }
        pfn!(c"glLinkProgram", extern "C" fn(u32))(program);
        let mut ok = 0;
        pfn!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32))(program, 0x8b82, &mut ok);
        assert_eq!(ok, 1);
        let attrib = pfn!(
            c"glGetAttribLocation",
            unsafe extern "C" fn(u32, *const c_char) -> i32
        );
        assert_eq!(attrib(program, c"position".as_ptr()), 0);
        assert_eq!(attrib(program, c"coords".as_ptr()), 1);
        let location = pfn!(
            c"glGetUniformLocation",
            unsafe extern "C" fn(u32, *const c_char) -> i32
        )(program, c"source".as_ptr());
        assert!(location >= 0);
        pfn!(c"glUseProgram", extern "C" fn(u32))(program);
        pfn!(c"glUniform1i", extern "C" fn(i32, i32))(location, UNIT as i32);
    }
}

fn setup() {
    // SAFETY: all generation outputs below have one slot. Both vertex
    // offsets address an interleaved buffer, never caller memory.
    unsafe {
        let (mut fb, mut color, mut vao, mut vbo, mut tex) = (0, 0, 0, 0, 0);
        pfn!(c"glGenFramebuffers", unsafe extern "C" fn(i32, *mut u32))(1, &mut fb);
        pfn!(c"glGenRenderbuffers", unsafe extern "C" fn(i32, *mut u32))(1, &mut color);
        pfn!(c"glBindRenderbuffer", extern "C" fn(u32, u32))(RBO, color);
        pfn!(c"glRenderbufferStorage", extern "C" fn(u32, u32, i32, i32))(RBO, RGBA8, 16, 16);
        pfn!(c"glBindFramebuffer", extern "C" fn(u32, u32))(FBO, fb);
        pfn!(
            c"glFramebufferRenderbuffer",
            extern "C" fn(u32, u32, u32, u32)
        )(FBO, 0x8ce0, RBO, color);
        assert_eq!(
            pfn!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32)(FBO),
            0x8cd5
        );
        pfn!(c"glViewport", extern "C" fn(i32, i32, i32, i32))(0, 0, 16, 16);
        pfn!(c"glGenVertexArrays", unsafe extern "C" fn(i32, *mut u32))(1, &mut vao);
        pfn!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32))(1, &mut vbo);
        pfn!(c"glBindVertexArray", extern "C" fn(u32))(vao);
        pfn!(c"glBindBuffer", extern "C" fn(u32, u32))(ARRAY, vbo);
        let pointer = pfn!(
            c"glVertexAttribPointer",
            unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
        );
        let enable = pfn!(c"glEnableVertexAttribArray", extern "C" fn(u32));
        pointer(0, 2, 0x1406, 0, 16, null());
        pointer(1, 2, 0x1406, 0, 16, 8usize as *const c_void);
        enable(0);
        enable(1);
        pfn!(c"glActiveTexture", extern "C" fn(u32))(UNIT0 + UNIT);
        pfn!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32))(1, &mut tex);
        assert!([fb, color, vao, vbo, tex].iter().all(|id| *id != 0));
        pfn!(c"glBindTexture", extern "C" fn(u32, u32))(TARGET, tex);
        let upload = pfn!(
            c"glTexImage2D",
            unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
        );
        let base: [[u8; 4]; 16] =
            std::array::from_fn(|i| [16 + 64 * (i % 4) as u8, 32 + 64 * (i / 4) as u8, 48, 255]);
        let half = [[11u8, 99, 213, 255]; 4];
        let last = [211u8, 29, 125, 255];
        for (level, side, data) in [
            (0, 4, base.as_ptr().cast()),
            (1, 2, half.as_ptr().cast()),
            (2, 1, last.as_ptr().cast()),
        ] {
            upload(TARGET, level, RGBA8 as i32, side, side, 0, RGBA, U8, data);
        }
        let parameter = pfn!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        for (key, value) in [
            (MAX_LEVEL, 2),
            (MIN_FILTER, NEAREST),
            (MAG_FILTER, NEAREST),
            (WRAP_S, CLAMP),
            (WRAP_T, CLAMP),
        ] {
            parameter(TARGET, key, value);
        }
    }
}

fn capture(u: f32, v: f32, span: f32) -> Sample {
    let vertices = [
        [-1., -1., u, v],
        [1., -1., u + span, v],
        [-1., 1., u, v + span],
        [-1., 1., u, v + span],
        [1., -1., u + span, v],
        [1., 1., u + span, v + span],
    ];
    // SAFETY: the whole interleaved VBO is copied from this stack before
    // the draw dereferences the offsets installed in setup.
    unsafe {
        let api = &*table();
        let error = pfn!(c"glGetError", extern "C" fn() -> u32);
        assert_eq!(error(), 0);
        pfn!(
            c"glBufferData",
            unsafe extern "C" fn(u32, isize, *const c_void, u32)
        )(
            ARRAY,
            size_of_val(&vertices) as isize,
            vertices.as_ptr().cast(),
            0x88e8,
        );
        assert_eq!((api.clear_mask)(0x4000, 0x00ff00ff), 0);
        let record = current(|c| c.record().map(Some)).expect("active linked program");
        assert_eq!(record.program.active_attribute(), Some("position"));
        assert_eq!(record.program.uv_attribute(), Some("coords"));
        assert_eq!(record.program.sampler(), Some("source"));
        assert_eq!(record.locations[..2], [0, 1]);
        let image = record.texture.clone().unwrap();
        let before = Arc::strong_count(&image.0);
        pfn!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32))(4, 0, 6);
        assert_eq!(error(), 0);
        assert!((api.pending)());
        // A full clear alone is pending. Distinguish a recorded draw by
        // checking that it pinned the unit's exact image generation.
        assert_eq!(Arc::strong_count(&image.0), before + 1);
        image
    }
}

fn exercise(client: u32) {
    // SAFETY: Session owns our sole external handle. The framebuffer never
    // obtains a render device. All parameter pointers below are live scalars.
    unsafe {
        let api = &*table();
        let ctx = (api.create)(client, null_mut());
        assert!(!ctx.is_null());
        let _session = Session(ctx);
        assert!((api.bind)(ctx));
        (api.configure)(16, 16, false);
        let error = pfn!(c"glGetError", extern "C" fn() -> u32);
        link(client == ES);
        assert_eq!(error(), 0);
        setup();
        assert_eq!(error(), 0);
        let frames = &*(api.framebuffer)();
        assert!((frames.bound)(false) && (frames.bound)(true));
        assert!(!(api.pending)());
        let mut names = [0; 3];
        pfn!(c"glGenSamplers", unsafe extern "C" fn(i32, *mut u32))(3, names.as_mut_ptr());
        let [point, smooth, mip] = names;
        let bind = pfn!(c"glBindSampler", extern "C" fn(u32, u32));
        let set_i = pfn!(c"glSamplerParameteri", extern "C" fn(u32, u32, i32));
        let set_f = pfn!(c"glSamplerParameterf", extern "C" fn(u32, u32, f32));
        let texture = pfn!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        let pixel = pfn!(c"glPixelStorei", extern "C" fn(u32, i32));
        let integer = pfn!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        let mut got = -1;
        for (key, want) in [(0x0d02, 7), (0x0d03, 1), (0x0d04, 2), (0x0d05, 8)] {
            pixel(key, want);
            integer(key, &mut got);
            assert_eq!(got, want);
        }
        for (name, min, mag, wrap) in [
            (point, NEAREST, NEAREST, REPEAT),
            (smooth, LINEAR, LINEAR, CLAMP),
            (mip, 0x2700, NEAREST, CLAMP),
        ] {
            assert_ne!(pfn!(c"glIsSampler", extern "C" fn(u32) -> u8)(name), 0);
            set_i(name, MIN_FILTER, min);
            set_f(name, MAG_FILTER, mag as f32);
            pfn!(
                c"glSamplerParameteriv",
                unsafe extern "C" fn(u32, u32, *const c_void)
            )(name, WRAP_S, (&raw const wrap).cast());
            let t = wrap as f32;
            pfn!(
                c"glSamplerParameterfv",
                unsafe extern "C" fn(u32, u32, *const c_void)
            )(name, WRAP_T, (&raw const t).cast());
        }
        bind(UNIT, point);
        let repeat = capture(1.125, -0.125, 0.);
        assert_eq!(repeat.sampler.wrap, [Wrap::Repeat; 2]);
        assert_eq!(repeat.sampler.mag, Filter::Nearest);
        assert_eq!(rgba(&repeat)[..4], [16, 32, 48, 255]);
        let refs = Arc::strong_count(&repeat.level);
        bind(UNIT, smooth);
        pfn!(c"glDeleteSamplers", unsafe extern "C" fn(i32, *const u32))(1, &point);
        assert_eq!(Arc::strong_count(&repeat.level), refs);
        let linear = capture(0.1875, 0.3125, 0.);
        assert!(Arc::ptr_eq(&linear.level, &repeat.level));
        assert_eq!(linear.sampler.mag, Filter::Linear);
        assert_eq!(linear.sampler.wrap, [Wrap::Clamp; 2]);
        pfn!(c"glDeleteSamplers", unsafe extern "C" fn(i32, *const u32))(1, &smooth);
        integer(0x8919, &mut got);
        assert_eq!(got, 0);
        let fallback = capture(0., 0., 1.);
        assert_eq!(fallback.sampler.mag, Filter::Nearest);
        assert_eq!(fallback.sampler.wrap, [Wrap::Clamp; 2]);

        bind(UNIT, mip);
        let pyramid = capture(0., 0., 16.);
        assert_eq!(pyramid.sampler.mip, Some(Filter::Nearest));
        assert_eq!(pyramid.chain.as_ref().unwrap().levels.len(), 3);
        set_f(mip, parameter::MAX_LOD, 0.);
        assert_eq!(capture(0., 0., 16.).params.max_lod, 0.);
        set_f(mip, parameter::MAX_LOD, 1000.);
        set_f(mip, parameter::MIN_LOD, 1.);
        assert_eq!(capture(0., 0., 0.).params.min_lod, 1.);
        set_f(mip, parameter::MIN_LOD, -1000.);
        texture(TARGET, MAX_LEVEL, 1);
        assert_eq!(capture(0., 0., 16.).chain.as_ref().unwrap().levels.len(), 2);
        texture(TARGET, MAX_LEVEL, 2);
        texture(TARGET, BASE_LEVEL, 1);
        let half = capture(0., 0., 0.);
        assert_eq!(half.level.size, [2, 2]);
        assert_eq!(rgba(&half)[..4], [11, 99, 213, 255]);
        texture(TARGET, BASE_LEVEL, 2);
        let last = capture(0., 0., 0.);
        assert_eq!(rgba(&last), [211, 29, 125, 255]);
        assert!(last.chain.is_none());
        let refs = Arc::strong_count(&last.0);
        // No DRM device exists. Drop the last packet without submitting it.
        (api.begin)(0);
        assert!(!(api.pending)());
        assert_eq!(Arc::strong_count(&last.0), refs - 1);

        texture(TARGET, BASE_LEVEL, 0);
        let generated = [17u8, 113, 201, 255];
        let pixels = [generated; 16];
        pfn!(
            c"glTexImage2D",
            unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
        )(
            TARGET,
            0,
            RGBA8 as i32,
            4,
            4,
            0,
            RGBA,
            U8,
            pixels.as_ptr().cast(),
        );
        pfn!(c"glGenerateMipmap", extern "C" fn(u32))(TARGET);
        let new = capture(0., 0., 16.).chain.clone().unwrap();
        assert_eq!(new.levels.len(), 3);
        for (level, previous) in new
            .levels
            .iter()
            .zip(&pyramid.chain.as_ref().unwrap().levels)
        {
            assert!(!Arc::ptr_eq(level, previous));
            let Source::Owned(data) = &level.source else {
                panic!("expected host mip")
            };
            let (pixels, remainder) = data.bytes.as_chunks::<4>();
            assert!(remainder.is_empty());
            assert_eq!(pixels.len(), (level.size[0] * level.size[1]) as usize);
            assert!(pixels.iter().all(|pixel| *pixel == generated));
        }
        assert_eq!(rgba(&last), [211, 29, 125, 255]);
        (api.begin)(0);
        assert_eq!(error(), 0);
    }
}

#[test]
fn desktop_core_sampler_application() {
    exercise(CORE);
}
#[test]
fn es_sampler_application() {
    exercise(ES);
}
