//! Nonzero framebuffer attachments use absolute texture levels. The
//! public table records and reads real GL state without a DRM device.
use super::*;

type Attach = extern "C" fn(u32, u32, u32, u32, i32);
type Parameter = extern "C" fn(u32, u32, i32);
type Storage = extern "C" fn(u32, i32, u32, i32, i32);
type Delete = unsafe extern "C" fn(i32, *const u32);
const BASE: u32 = 0x813c;
const MAX: u32 = 0x813d;
const BYTE: u32 = 0x1401;

macro_rules! entry {
    ($name:literal,$ty:ty) => {{
        // SAFETY: the static, NUL-terminated name and the exact GL ABI.
        unsafe {
            let p = ((*table()).get_proc)($name.as_ptr());
            assert!(!p.is_null());
            std::mem::transmute::<*const c_void, $ty>(p)
        }
    }};
}

fn texture(gl: &Gl) -> u32 {
    let mut name = 0;
    // SAFETY: one writable GLuint.
    unsafe {
        (gl.gen_texture)(1, &mut name);
    }
    (gl.bind_texture)(TEXTURE_2D, name);
    assert_ne!(name, 0);
    name
}

fn allocate(gl: &Gl, level: i32, dim: i32, internal: u32) {
    let format = if internal == RGB8 { 0x1907 } else { RGBA };
    // SAFETY: no unpack PBO. Null creates uninitialized storage.
    unsafe {
        (gl.image)(
            TEXTURE_2D,
            level,
            internal as i32,
            dim,
            dim,
            0,
            format,
            BYTE,
            null(),
        );
    }
}

#[test]
fn mutable_red_mips_require_the_same_component_type() {
    const RED: u32 = 0x1903;
    const R8: u32 = 0x8229;
    const RED_INTEGER: u32 = 0x8d94;
    let gl = Gl::open(ES, None);
    let t = texture(&gl);
    let [f] = names::<true, 1>();
    bind(FBO, f);
    attach_texture(FBO, COLOR0, TEXTURE_2D, t, 1);
    let define = |level: i32, internal: u32| {
        let (format, ty) = match internal {
            texture::R32I => (RED_INTEGER, 0x1404),
            texture::R32UI => (RED_INTEGER, 0x1405),
            _ => (RED, BYTE),
        };
        let side = 2 >> level;
        // SAFETY: the texture is mutable, with no unpack PBO or input pixels.
        unsafe {
            (gl.image)(
                TEXTURE_2D,
                level,
                internal as i32,
                side,
                side,
                0,
                format,
                ty,
                null(),
            );
        }
        assert_eq!((gl.error)(), 0);
    };
    for higher in [texture::R32I, texture::R32UI] {
        define(1, higher);
        for base in [R8, texture::R32I, texture::R32UI] {
            define(0, base);
            assert_eq!(
                check(FBO),
                if base == higher { COMPLETE } else { INCOMPLETE }
            );
        }
    }
    // Populate the normalized sampling cache. A replacement integer mip
    // must invalidate it even when the size and channel count match.
    define(0, R8);
    for higher in [R8, texture::R32I, RED, texture::R32UI, R8] {
        define(1, higher);
        let complete = crate::gl::dispatch::current(|c| Ok(c.textures.selected(0)?.is_some()));
        assert_eq!((gl.error)(), 0);
        assert_eq!(complete, matches!(higher, RED | R8));
    }
}

#[test]
fn absolute_mip_selects_the_right_rows_and_preserves_the_other_levels() {
    let attach = entry!(c"glFramebufferTexture2D", Attach);
    let storage = entry!(c"glTexStorage2D", Storage);
    let parameter = entry!(c"glTexParameteri", Parameter);
    let sub = entry!(
        c"glTexSubImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    let delete = entry!(c"glDeleteTextures", Delete);
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let t = texture(&gl);
        storage(TEXTURE_2D, 3, RGBA8, 4, 4);
        let first = [[11u8, 12, 13, 14]; 16];
        let second = [
            [21u8, 22, 23, 24],
            [31, 32, 33, 34],
            [41, 42, 43, 44],
            [51, 52, 53, 54],
        ];
        // SAFETY: each source contains exactly the requested RGBA8 rows.
        unsafe {
            sub(TEXTURE_2D, 0, 0, 0, 4, 4, RGBA, BYTE, first.as_ptr().cast());
            sub(
                TEXTURE_2D,
                1,
                0,
                0,
                2,
                2,
                RGBA,
                BYTE,
                second.as_ptr().cast(),
            );
        }
        let [a, b] = names::<true, 2>();
        bind(FBO, a);
        attach(FBO, COLOR0, TEXTURE_2D, t, 1);
        bind(DRAW, b);
        attach(DRAW, COLOR0, TEXTURE_2D, t, 0);
        parameter(TEXTURE_2D, BASE, 2);
        parameter(TEXTURE_2D, MAX, 2);
        assert_eq!(gl.fb(READ, COLOR0, TEXTURE_LEVEL), Ok(1));
        assert_eq!(gl.fb(DRAW, COLOR0, TEXTURE_LEVEL), Ok(0));
        assert_eq!(check(READ), COMPLETE);
        assert_eq!(check(DRAW), COMPLETE);
        let mut out = [[0xa5u8; 4]; 6];
        // SAFETY: the clipped left column is reserved in both rows.
        let read = unsafe { (*((*table()).framebuffer)()).read };
        unsafe {
            read(-1, 0, 3, 2, RGBA, BYTE, out.as_mut_ptr().cast());
        }
        assert_eq!((gl.error)(), 0);
        assert_eq!(
            out,
            [
                [0xa5; 4], second[0], second[1], [0xa5; 4], second[2], second[3]
            ]
        );
        bind(READ, b);
        unsafe {
            read(0, 0, 1, 1, RGBA, BYTE, out.as_mut_ptr().cast());
        }
        assert_eq!((gl.error)(), 0);
        assert_eq!(out[0], first[0]);
        bind(READ, a);
        // SAFETY: deleting the texture detaches all levels from both
        // bindings, without modifying the immutable storage beforehand.
        unsafe {
            delete(1, &t);
        }
        assert_eq!(gl.fb(READ, COLOR0, OBJECT_TYPE), Ok(0));
        assert_eq!(gl.fb(DRAW, COLOR0, OBJECT_TYPE), Ok(0));
    }
}

#[test]
fn mutable_es_mip_completeness_respects_the_base_window_independently_of_filtering() {
    let parameter = entry!(c"glTexParameteri", Parameter);
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let t = texture(&gl);
        let [f] = names::<true, 1>();
        bind(FBO, f);
        attach_texture(FBO, COLOR0, TEXTURE_2D, t, 1);
        assert_eq!(gl.fb(FBO, COLOR0, TEXTURE_LEVEL), Ok(1));
        assert_eq!(gl.sizes(COLOR0), [0; 6]);
        assert_eq!(check(FBO), INCOMPLETE);
        let sparse = if client == ES { INCOMPLETE } else { COMPLETE };
        parameter(TEXTURE_2D, 0x2801, 0x2600);
        allocate(&gl, 1, 2, RGBA8);
        assert_eq!(check(FBO), sparse);
        parameter(TEXTURE_2D, BASE, 1);
        assert_eq!(check(FBO), COMPLETE);
        parameter(TEXTURE_2D, BASE, 0);
        allocate(&gl, 0, 4, RGBA);
        assert_eq!(check(FBO), sparse);
        allocate(&gl, 2, 1, RGB8);
        assert_eq!(check(FBO), sparse);
        allocate(&gl, 2, 1, RGBA8);
        assert_eq!(check(FBO), COMPLETE);
        allocate(&gl, 2, 2, RGBA8);
        assert_eq!(check(FBO), sparse);
        parameter(TEXTURE_2D, MAX, 1);
        assert_eq!(check(FBO), COMPLETE);
        parameter(TEXTURE_2D, MAX, 0);
        assert_eq!(check(FBO), sparse);
        assert_eq!(gl.sizes(COLOR0), [8, 8, 8, 8, 0, 0]);
        allocate(&gl, 1, 2, SRGB8_ALPHA8);
        assert_eq!(check(FBO), INCOMPLETE);
        assert_eq!(gl.fb(FBO, COLOR0, ENCODING), Ok(SRGB));
        allocate(&gl, 1, 2, RGB8);
        assert_eq!(check(FBO), INCOMPLETE);
        assert_eq!(gl.sizes(COLOR0), [8, 8, 8, 0, 0, 0]);
        assert_eq!((gl.error)(), 0);
    }
}

#[test]
fn invalid_mip_selection_preserves_the_old_attachment_and_detach_ignores_level() {
    let storage = entry!(c"glTexStorage2D", Storage);
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let t = texture(&gl);
        let [f] = names::<true, 1>();
        bind(FBO, f);
        attach_texture(FBO, COLOR0, TEXTURE_2D, t, 14);
        assert_eq!(gl.fb(FBO, COLOR0, TEXTURE_LEVEL), Ok(14));
        assert_eq!(check(FBO), INCOMPLETE);
        storage(TEXTURE_2D, 3, RGBA8, 4, 4);
        attach_texture(FBO, COLOR0, TEXTURE_2D, t, 2);
        for level in [-1, 15, i32::MAX] {
            attach_texture(FBO, COLOR0, TEXTURE_2D, t, level);
            assert_eq!((gl.error)(), INVALID_VALUE);
            assert_eq!(gl.fb(FBO, COLOR0, TEXTURE_LEVEL), Ok(2));
        }
        if client == ES {
            attach_texture(FBO, COLOR0, TEXTURE_2D, t, 3);
            assert_eq!((gl.error)(), INVALID_VALUE);
            assert_eq!(gl.fb(FBO, COLOR0, TEXTURE_LEVEL), Ok(2));
        }
        assert_eq!(check(FBO), COMPLETE);
        attach_texture(FBO, COLOR0, 0, 0, -1);
        assert_eq!((gl.error)(), 0);
        assert_eq!(check(FBO), MISSING);
    }
}

#[test]
fn copy_probe_reads_the_base_one_attachment_and_preserves_both_level_zero_images() {
    type Define = extern "C" fn(u32, i32, u32, i32, i32, i32, i32, i32);
    type Patch = extern "C" fn(u32, i32, i32, i32, i32, i32, i32, i32);
    let copy = entry!(c"glCopyTexImage2D", Define);
    let patch = entry!(c"glCopyTexSubImage2D", Patch);
    let attach = entry!(c"glFramebufferTexture2D", Attach);
    let set = entry!(c"glTexParameteri", Parameter);
    let select = |level| {
        set(TEXTURE_2D, MAX, level);
        set(TEXTURE_2D, BASE, level);
    };
    // Match the dimensions and per-component pattern in EGL tests/copy.c.
    let pixel = |x: u8, y: u8| [7 + 23 * x, 19 + 27 * y, 3 + 5 * x + 7 * y, 73 + x + 8 * y];
    let pattern: [[u8; 4]; 64] = std::array::from_fn(|i| pixel((i % 8) as u8, (i / 8) as u8));
    let guard = [[29u8, 31, 37, 41]; 256];
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let [read_name, draw_name] = names::<true, 2>();
        let upload = |level, n, rows: &[[u8; 4]]| {
            assert_eq!(rows.len(), (n * n) as usize);
            // SAFETY: tightly packed n-by-n RGBA8 data.
            unsafe {
                (gl.image)(
                    TEXTURE_2D,
                    level,
                    RGBA8 as i32,
                    n,
                    n,
                    0,
                    RGBA,
                    BYTE,
                    rows.as_ptr().cast(),
                );
            }
        };
        let src = texture(&gl);
        upload(0, 16, &guard);
        upload(1, 8, &pattern);
        select(1);
        bind(FBO, read_name);
        attach(FBO, COLOR0, TEXTURE_2D, src, 1);
        assert_eq!(check(FBO), COMPLETE);
        routing::read(COLOR0);
        bind(DRAW, draw_name);
        // Deliberately leave DRAW incomplete to detect a read-route mixup.
        let dst = texture(&gl);
        upload(0, 16, &guard);
        copy(TEXTURE_2D, 1, RGBA8, 0, 0, 8, 8, 0);
        patch(TEXTURE_2D, 1, 1, 3, 4, 0, 3, 4);
        assert_eq!((gl.error)(), 0);
        let mut updated = pattern;
        for y in 3..7 {
            for x in 1..4 {
                updated[y * 8 + x] = pixel((x + 3) as u8, (y - 3) as u8);
            }
        }
        for (name, level, n, expected) in [
            (dst, 1, 8, updated.as_slice()),
            (dst, 0, 16, guard.as_slice()),
            (src, 1, 8, pattern.as_slice()),
            (src, 0, 16, guard.as_slice()),
        ] {
            (gl.bind_texture)(TEXTURE_2D, name);
            select(level);
            attach(READ, COLOR0, TEXTURE_2D, name, level);
            assert_eq!(check(READ), COMPLETE);
            let mut out = vec![[0u8; 4]; expected.len()];
            // SAFETY: output has n-by-n complete RGBA8 slots.
            unsafe {
                ((*((*table()).framebuffer)()).read)(
                    0,
                    0,
                    n,
                    n,
                    RGBA,
                    BYTE,
                    out.as_mut_ptr().cast(),
                );
            }
            assert_eq!((gl.error)(), 0);
            assert_eq!(out, expected);
        }
    }
}

#[test]
fn same_texture_levels_are_independent_until_they_name_the_same_image() {
    let gl = Gl::open(CORE, None);
    let t = texture(&gl);
    let [f] = names::<true, 1>();
    bind(FBO, f);
    for i in 0..2 {
        allocate(&gl, i, 2, RGBA8);
        attach_texture(FBO, COLOR0 + i as u32, TEXTURE_2D, t, i);
    }
    let route = entry!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32));
    unsafe {
        route(2, [COLOR0, COLOR0 + 1].as_ptr());
    }
    assert_eq!((gl.error)(), 0);
    assert_eq!(check(FBO), COMPLETE);
    attach_texture(FBO, COLOR0 + 1, TEXTURE_2D, t, 0);
    assert_eq!(check(FBO), UNSUPPORTED);
    attach_texture(FBO, COLOR0 + 1, TEXTURE_2D, t, 1);
    assert_eq!(check(FBO), COMPLETE);
}

#[test]
fn only_the_attached_mip_or_a_whole_store_change_needs_the_pending_pass() {
    let storage = entry!(c"glTexStorage2D", Storage);
    let mip = entry!(c"glGenerateMipmap", extern "C" fn(u32));
    let gl = Gl::open(CORE, None);
    let t = texture(&gl);
    allocate(&gl, 0, 4, RGBA8);
    allocate(&gl, 1, 2, RGBA8);
    let [f] = names::<true, 1>();
    bind(FBO, f);
    attach_texture(FBO, COLOR0, TEXTURE_2D, t, 1);
    // No device is associated. A forced flush must fail before changing
    // storage, giving a direct observation of the pass boundary.
    let api = unsafe { &*table() };
    assert_eq!((api.clear_mask)(0x4000, 0xff00ff00), 0);
    assert!((api.pending)());
    allocate(&gl, 0, 8, RGBA8);
    assert_eq!((gl.error)(), 0);
    assert!((api.pending)());
    allocate(&gl, 1, 1, RGB8);
    assert_eq!((gl.error)(), INVALID_OPERATION);
    assert_eq!(gl.sizes(COLOR0), [8, 8, 8, 8, 0, 0]);
    storage(TEXTURE_2D, 2, RGBA8, 4, 4);
    assert_eq!((gl.error)(), INVALID_OPERATION);
    mip(TEXTURE_2D);
    assert_eq!((gl.error)(), INVALID_OPERATION);
    assert!((api.pending)());
    assert_eq!(check(FBO), COMPLETE);
}
