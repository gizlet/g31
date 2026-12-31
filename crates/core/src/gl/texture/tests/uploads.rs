//! The host can exercise both ends of the transfer while no GL device is
//! attached. Out-of-bounds pixel offsets must never become host pointers.
use super::*;
use std::ptr::{without_provenance, without_provenance_mut};

const PACK: u32 = 0x88eb;
const UNPACK: u32 = 0x88ec;
const PACK_BINDING: u32 = 0x88ed;
const UNPACK_BINDING: u32 = 0x88ef;

fn core() -> Session {
    // SAFETY: one newly allocated desktop context owned by this fixture.
    unsafe {
        let api = &*table();
        let c = (api.create)(0x30a2, null_mut());
        assert!(!c.is_null() && (api.bind)(c));
        Session(c)
    }
}

macro_rules! entry {
    ($name:literal,$ty:ty) => {{
        // SAFETY: the supplied PFN is the signature of the named GL command.
        unsafe {
            let p = ((*table()).get_proc)($name.as_ptr());
            assert!(!p.is_null());
            std::mem::transmute::<*const c_void, $ty>(p)
        }
    }};
}
#[path = "compressed.rs"]
mod compressed;
#[path = "legacy_channels.rs"]
mod legacy_channels;
fn expect(code: u32) {
    assert_eq!(entry!(c"glGetError", extern "C" fn() -> u32)(), code);
}
fn upload(level: i32, w: i32, h: i32, format: u32, rgba: &[u8]) {
    assert_eq!(rgba.len(), (w * h * 4) as usize);
    // SAFETY: tightly packed pixels, UNPACK buffer unbound.
    unsafe {
        image(
            TARGET,
            level,
            format as i32,
            w,
            h,
            0,
            RGBA,
            U8,
            rgba.as_ptr().cast(),
        )
    }
    expect(0);
}
fn query(index: i32, key: u32) -> i32 {
    let get = entry!(
        c"glGetTexLevelParameteriv",
        unsafe extern "C" fn(u32, i32, u32, *mut i32)
    );
    let mut values = [-1, 0x5273];
    // SAFETY: the second word is a guard.
    unsafe { get(TARGET, index, key, values.as_mut_ptr()) };
    assert_eq!(values[1], 0x5273);
    values[0]
}
fn read(index: i32, width: usize, height: usize) -> Vec<u8> {
    assert_eq!(query(index, 0x1000), width as i32);
    assert_eq!(query(index, 0x1001), height as i32);
    let mut data = vec![0; 4 * width * height];
    // SAFETY: default pack state, no buffer, verified dimensions.
    unsafe {
        readback::get_image(TARGET, index, RGBA, U8, data.as_mut_ptr().cast());
    }
    expect(0);
    data
}

#[test]
fn nonzero_base_preserves_absolute_levels_and_chain_identity() {
    let _ctx = core();
    for (level, w) in [(0, 8), (1, 4), (2, 2), (3, 1)] {
        upload(
            level,
            w,
            w,
            RGBA8,
            &vec![level as u8 + 10; (w * w * 4) as usize],
        );
    }
    param(TARGET, MAX_LEVEL, 1);
    let a = checked_capture();
    param(TARGET, BASE_LEVEL, 1);
    param(TARGET, MAX_LEVEL, 2);
    let b = checked_capture();
    let first = &a.chain.as_ref().unwrap().levels;
    let second = &b.chain.as_ref().unwrap().levels;
    assert_eq!((first.len(), second.len()), (2, 2));
    assert!(Arc::ptr_eq(&first[1], &second[0]));
    assert_eq!(second[1].size, [2, 2]);
    generate_mipmap(TARGET);
    assert_eq!(read(0, 8, 8), vec![10; 256]);
    assert_eq!(read(1, 4, 4), vec![11; 64]);
    assert_eq!(read(2, 2, 2), vec![11; 16]);
    assert_eq!(read(3, 1, 1), vec![13; 4]);
    let Source::Owned(old) = &second[1].source else {
        unreachable!()
    };
    assert_eq!(old.bytes, [12; 16]);
    param(TARGET, MAX_LEVEL, 0);
    assert_eq!(rgba(&checked_capture()), [0, 0, 0, 255]);
    param(TARGET, MIN_FILTER, NEAREST);
    assert_eq!(rgba(&checked_capture()), [11; 64]);
    param(TARGET, BASE_LEVEL, i32::MAX);
    assert_eq!(rgba(&checked_capture()), [0, 0, 0, 255]);
    assert_eq!(query(15, 0x1000), -1);
    expect(INVALID_VALUE);
}
#[test]
fn immutable_window_clamps_without_rewriting_queried_state() {
    let _ctx = Session::open();
    let mut name = 0;
    // SAFETY: one output for one generated name.
    unsafe {
        generate(1, &mut name);
    }
    bind(TARGET, name);
    storage(TARGET, 3, RG8, 8, 4);
    param(TARGET, BASE_LEVEL, 2000);
    param(TARGET, MAX_LEVEL, 0);
    let get = entry!(
        c"glGetTexParameteriv",
        unsafe extern "C" fn(u32, u32, *mut i32)
    );
    for (key, want) in [(BASE_LEVEL, 2000), (MAX_LEVEL, 0), (0x82df, 3), (0x912f, 1)] {
        let mut value = -1;
        // SAFETY: each query returns one GLint.
        unsafe { get(TARGET, key, &mut value) };
        assert_eq!(value, want);
    }
    let sample = checked_capture();
    assert_eq!(sample.level.size, [2, 1]);
    assert!(sample.chain.is_none());
    assert_eq!(rgba(&sample), [0, 0, 0, 255, 0, 0, 0, 255]);
    assert_eq!(query(2, 0x1003), RG8 as i32);
    assert_eq!(query(2, 0x805d), 8);
    assert_eq!(query(2, 0x805e), 0);
    assert_eq!(query(2, 0x8c10), 0x8c17);
    assert_eq!(query(2, 0x8c13), 0);
    assert_eq!(query(3, 0x1000), 0);
    assert_eq!(current(|c| super::super::integer(c, 0x8069)), name as i32);
    expect(0);
    let mut untouched = [91; 8];
    // SAFETY: desktop-only entry must reject the ES context before writing.
    unsafe {
        readback::get_image(TARGET, 2, RGBA, U8, untouched.as_mut_ptr().cast());
    }
    expect(INVALID_OPERATION);
    assert_eq!(untouched, [91; 8]);
}

#[test]
fn encoded_rgb_uses_linear_light_for_mipmaps_and_linear_alpha() {
    let _ctx = core();
    let data = [0, 0, 255, 0, 255, 255, 0, 255];
    upload(0, 2, 1, SRGB8_ALPHA8, &data);
    upload(1, 1, 1, RGBA8, &[1, 2, 3, 4]);
    assert_eq!(rgba(&checked_capture()), [0, 0, 0, 255]);
    generate_mipmap(TARGET);
    assert!(checked_capture().level.srgb());
    assert_eq!(read(0, 2, 1), data);
    assert_eq!(read(1, 1, 1), [188, 188, 188, 128]);
    assert_eq!(query(1, 0x1003), SRGB8_ALPHA8 as i32);
    upload(0, 2, 1, RGBA8, &data);
    generate_mipmap(TARGET);
    assert_eq!(read(1, 1, 1), [128; 4]);
    named_texture();
    storage(TARGET, 1, R8, 2, 1);
    // SAFETY: two input pixels, default unpack alignment.
    unsafe {
        sub(TARGET, 0, 0, 0, 2, 1, RGBA, U8, data.as_ptr().cast());
    }
    assert_eq!(read(0, 2, 1), [0, 0, 0, 255, 255, 0, 0, 255]);
}

#[test]
fn immutable_storage_rejects_texture_zero_and_preserves_its_existing_image() {
    for client in [0x30a0, 0x30a2] {
        let _ctx = if client == 0x30a0 {
            Session::open()
        } else {
            core()
        };
        upload(0, 1, 1, RGBA8, &[90, 80, 70, 60]);
        storage(TARGET, 1, RGBA8, 8, 8);
        expect(INVALID_OPERATION);
        assert_eq!(rgba(&checked_capture()), [90, 80, 70, 60]);
        named_texture();
        storage(TARGET, 1, RGBA8, 2, 2);
        expect(0);
        assert_eq!(checked_capture().level.size, [2, 2]);
    }
}

#[test]
fn pbo_offsets_last_active_byte_mapping_and_sentinels() {
    let _ctx = core();
    let generate_buffers = entry!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind = entry!(c"glBindBuffer", extern "C" fn(u32, u32));
    let data = entry!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let map = entry!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let delete = entry!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    let get = entry!(
        c"glGetTexImage",
        unsafe extern "C" fn(u32, i32, u32, u32, *mut c_void)
    );
    let mut buffers = [0; 2];
    // SAFETY: input and output buffers live until deletion. The intentionally
    // invalid arguments below are PBO byte offsets, never application addresses.
    unsafe {
        generate_buffers(2, buffers.as_mut_ptr());
        bind(UNPACK, buffers[0]);
        for (p, v) in [(0x0cf2, 3), (0x0cf3, 1), (0x0cf4, 1), (0x0cf5, 8)] {
            pixel_store(p, v);
        }
        let mut src = [0x61u8; 47]; // offset 3 + stride 16 + skip 4 + stride 16 + 8
        src[23..31].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        src[39..].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        data(UNPACK, 47, src.as_ptr().cast(), 0x88e4);
        image(
            TARGET,
            0,
            RGBA8 as i32,
            2,
            2,
            0,
            RGBA,
            U8,
            without_provenance(3),
        );
        param(TARGET, MIN_FILTER, NEAREST);
        expect(0);
        let old = checked_capture();
        assert_eq!(rgba(&old), (1u8..=16).collect::<Vec<_>>());
        for bad in [4, usize::MAX] {
            sub(TARGET, 0, 0, 0, 2, 2, RGBA, U8, without_provenance(bad));
            expect(INVALID_OPERATION);
            assert!(Arc::ptr_eq(&checked_capture().level, &old.level));
        }
        assert!(!map(UNPACK, 0, 47, 1).is_null());
        image(
            TARGET,
            0,
            RGBA8 as i32,
            2,
            2,
            0,
            RGBA,
            U8,
            without_provenance(3),
        );
        expect(INVALID_OPERATION);
        assert_eq!(unmap(UNPACK), 1);
        for p in 0x0cf2..=0x0cf4 {
            pixel_store(p, 0);
        }
        sub(TARGET, 0, 1, 0, 1, 1, RGBA, U8, null());
        expect(0);
        assert_eq!(&rgba(&checked_capture())[4..8], &[0x61; 4]);
        assert_eq!(&rgba(&old)[4..8], &[5, 6, 7, 8]);
        bind(PACK, buffers[1]);
        for (p, v) in [(0x0d02, 3), (0x0d03, 1), (0x0d04, 1), (0x0d05, 8)] {
            pixel_store(p, v);
        }
        let mut expected = [0xbdu8; 47];
        data(PACK, 47, expected.as_ptr().cast(), 0x88e4);
        get(TARGET, 0, BGRA, U8, without_provenance_mut(4));
        expect(INVALID_OPERATION);
        let ptr = map(PACK, 0, 47, 1).cast::<u8>();
        assert!(!ptr.is_null());
        assert_eq!(std::slice::from_raw_parts(ptr, 47), expected);
        get(TARGET, 0, BGRA, U8, without_provenance_mut(3));
        expect(INVALID_OPERATION);
        assert_eq!(unmap(PACK), 1);
        get(TARGET, 0, BGRA, U8, without_provenance_mut(3));
        expect(0);
        expected[23..31].copy_from_slice(&[3, 2, 1, 4, 0x61, 0x61, 0x61, 0x61]);
        expected[39..].copy_from_slice(&[11, 10, 9, 12, 15, 14, 13, 16]);
        let ptr = map(PACK, 0, 47, 1).cast::<u8>();
        assert!(!ptr.is_null());
        assert_eq!(std::slice::from_raw_parts(ptr, 47), expected);
        assert_eq!(unmap(PACK), 1);
        delete(2, buffers.as_ptr());
        for p in [PACK_BINDING, UNPACK_BINDING] {
            assert_eq!(current(|c| crate::gl::vertex::integer(c, p)), 0);
        }
        expect(0);
    }
}

#[test]
fn reading_texture_attached_to_fbo_does_not_demote_it_to_single_level_storage() {
    let _ctx = Session::open();
    let frames = entry!(c"glGenFramebuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind_frame = entry!(c"glBindFramebuffer", extern "C" fn(u32, u32));
    let attach = entry!(
        c"glFramebufferTexture2D",
        extern "C" fn(u32, u32, u32, u32, i32)
    );
    let mut texture = 0;
    let mut frame = 0;
    // SAFETY: each generator gets one writable name.
    unsafe {
        generate(1, &mut texture);
        frames(1, &mut frame);
    }
    bind(TARGET, texture);
    storage(TARGET, 3, RGBA8, 4, 4);
    let pixels: [u8; 64] = std::array::from_fn(|i| i as u8);
    // SAFETY: the selected mip has sixteen tightly packed RGBA8 pixels.
    unsafe {
        sub(TARGET, 0, 0, 0, 4, 4, RGBA, U8, pixels.as_ptr().cast());
    }
    generate_mipmap(TARGET);
    let before = checked_capture();
    bind_frame(0x8d40, frame);
    attach(0x8d40, 0x8ce0, TARGET, texture, 0);
    let mut out = [0xffu8; 28];
    // SAFETY: two rows of three requested pixels, first column clipped
    // away. Both padding bytes and skipped texels must remain untouched.
    unsafe {
        let fbo = &*((*table()).framebuffer)();
        (fbo.read)(-1, 1, 3, 2, RGBA, U8, out.as_mut_ptr().cast());
    }
    expect(0);
    assert_eq!(out[..4], [0xff; 4]);
    assert_eq!(out[4..12], pixels[16..24]);
    assert_eq!(out[12..16], [0xff; 4]);
    assert_eq!(out[16..24], pixels[32..40]);
    assert_eq!(out[24..], [0xff; 4]);
    bind_frame(0x8d40, 0);
    let after = checked_capture();
    assert!(Arc::ptr_eq(&before.level, &after.level));
    assert!(Arc::ptr_eq(
        before.chain.as_ref().unwrap(),
        after.chain.as_ref().unwrap()
    ));
    generate_mipmap(TARGET);
    assert_eq!(checked_capture().chain.as_ref().unwrap().levels.len(), 3);
    expect(0);
}

fn host_level(index: usize) -> Arc<Level> {
    current(|c| Ok(lock(c.textures.active(TARGET)?).at(index).cloned())).unwrap()
}
fn host_texels(level: &Level) -> &[u8] {
    let Source::Owned(pixels) = &level.source else {
        panic!("expected a host level");
    };
    &pixels.bytes
}
/// A zeroed 4x4 level after `data` replaced the 2x2 texels at (1, 2).
fn patched(bpp: usize, data: &[u8]) -> Vec<u8> {
    let mut level = vec![0; 16 * bpp];
    for (y, row) in data.chunks(2 * bpp).enumerate() {
        level[((2 + y) * 4 + 1) * bpp..][..2 * bpp].copy_from_slice(row);
    }
    level
}
/// Update a level that a draw still holds, and check every byte of both
/// generations.
fn update_inside(internal: u32, format: u32, ty: u32, bpp: usize) {
    bind(TARGET, named_texture());
    storage(TARGET, 1, internal, 4, 4);
    pixel_store(0x0cf5, 1);
    expect(0);
    let held = host_level(0);
    let data: Vec<u8> = (1..=4 * bpp as u8).collect();
    // SAFETY: 2x2 texels, tightly packed, no unpack buffer.
    unsafe { sub(TARGET, 0, 1, 2, 2, 2, format, ty, data.as_ptr().cast()) };
    expect(0);
    assert_eq!(
        host_texels(&host_level(0)),
        patched(bpp, &data),
        "{internal:#x}"
    );
    assert_eq!(host_texels(&held), vec![0; 16 * bpp], "{internal:#x}");
}

#[test]
fn half_float_updates_keep_the_stored_texel_size() {
    let _ctx = Session::open();
    for (internal, format, bpp) in [(RGBA16F, RGBA, 8), (RG16F, RG, 4), (R16F, RED, 2)] {
        update_inside(internal, format, HALF_FLOAT, bpp);
    }
}

#[test]
fn display_lists_record_half_floats_at_full_size() {
    // SAFETY: one newly allocated compatibility context owned by this test.
    let _ctx = unsafe {
        let api = &*table();
        let c = (api.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!c.is_null() && (api.bind)(c));
        Session(c)
    };
    let new_list = entry!(c"glNewList", extern "C" fn(u32, u32));
    let end_list = entry!(c"glEndList", extern "C" fn());
    let call_list = entry!(c"glCallList", extern "C" fn(u32));
    for (internal, format, bpp) in [(RGBA16F, RGBA, 8), (RG16F, RG, 4), (R16F, RED, 2)] {
        bind(TARGET, named_texture());
        storage(TARGET, 1, internal, 4, 4);
        pixel_store(0x0cf5, 1);
        let data: Vec<u8> = (1..=4 * bpp as u8).collect();
        new_list(1, 0x1300);
        // SAFETY: 2x2 texels, tightly packed, no unpack buffer.
        unsafe {
            sub(
                TARGET,
                0,
                1,
                2,
                2,
                2,
                format,
                HALF_FLOAT,
                data.as_ptr().cast(),
            )
        };
        end_list();
        expect(0);
        assert_eq!(host_texels(&host_level(0)), vec![0; 16 * bpp]);
        call_list(1);
        expect(0);
        assert_eq!(
            host_texels(&host_level(0)),
            patched(bpp, &data),
            "{internal:#x}"
        );
    }
}

#[test]
fn levels_stored_as_uploaded_accept_updates() {
    let _ctx = Session::open();
    for (internal, format, ty, bpp) in [
        (R32F, RED, FLOAT, 4),
        (RG32F, RG, FLOAT, 8),
        (RGB32F, RGB, FLOAT, 12),
        (RGBA32F, RGBA, FLOAT, 16),
        (RGB10_A2, RGBA, UNSIGNED_INT_2_10_10_10_REV, 4),
        (R11F_G11F_B10F, RGB, UNSIGNED_INT_10F_11F_11F_REV, 4),
        (R8_SNORM, RED, BYTE, 1),
        (RG8_SNORM, RG, BYTE, 2),
        (RGBA8_SNORM, RGBA, BYTE, 4),
    ] {
        update_inside(internal, format, ty, bpp);
    }
}

#[test]
fn updates_of_another_type_are_refused() {
    let _ctx = Session::open();
    for (internal, format, ty) in [
        (R8_SNORM, RED, U8),
        (RG8_SNORM, RG, U8),
        (RGBA8_SNORM, RGBA, U8),
        (RGBA32F, RGBA, U8),
        (RGB10_A2, RGBA, U8),
        (R32F, RED, HALF_FLOAT),
        (RGBA16F, RGBA, U8),
        (RGBA8, RGBA, HALF_FLOAT),
        (DEPTH24, RGBA, U8),
    ] {
        bind(TARGET, named_texture());
        storage(TARGET, 1, internal, 4, 4);
        expect(0);
        let before = host_texels(&host_level(0)).to_vec();
        let data = [0x5au8; 4 * 4 * 8];
        // SAFETY: 4x4 texels of at most eight bytes, no unpack buffer.
        unsafe { sub(TARGET, 0, 0, 0, 4, 4, format, ty, data.as_ptr().cast()) };
        expect(INVALID_OPERATION);
        assert_eq!(host_texels(&host_level(0)), before, "{internal:#x}");
    }
}

#[test]
fn depths_come_from_a_pixel_buffer_as_from_memory() {
    let _ctx = Session::open();
    let generate_buffers = entry!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind_buffer = entry!(c"glBindBuffer", extern "C" fn(u32, u32));
    let data = entry!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let mut buffer = 0;
    // SAFETY: room for one name.
    unsafe { generate_buffers(1, &mut buffer) };
    // The second of two images, whose rows have room for five texels.
    for (p, v) in [(0x0cf2, 5), (0x0cf3, 1), (0x0cf4, 2), (0x0cf5, 1)] {
        pixel_store(p, v);
    }
    for (internal, format, ty, bytes) in [
        (DEPTH16, DEPTH_COMPONENT, U16, 2),
        (DEPTH24, DEPTH_COMPONENT, UINT, 4),
        (DEPTH32F, DEPTH_COMPONENT, FLOAT, 4),
        (D24S8, DEPTH_STENCIL, UNSIGNED_INT_24_8, 4),
        (D32FS8, DEPTH_STENCIL, FLOAT_32_UNSIGNED_INT_24_8_REV, 8),
    ] {
        let texels: Vec<u8> = (0..=255u8).cycle().take(8 + 5 * 5 * bytes).collect();
        let define = |from| {
            bind(TARGET, named_texture());
            // SAFETY: the rows are in `texels`, or in the buffer that has its bytes.
            unsafe { image(TARGET, 0, internal as i32, 4, 3, 0, format, ty, from) };
        };
        define(texels[8..].as_ptr().cast());
        expect(0);
        let want = host_texels(&host_level(0)).to_vec();
        assert!(want.iter().any(|&byte| byte != 0), "{internal:#x}");
        bind_buffer(UNPACK, buffer);
        // SAFETY: all of `texels`.
        unsafe {
            data(
                UNPACK,
                texels.len() as isize,
                texels.as_ptr().cast(),
                0x88e4,
            )
        };
        define(without_provenance(8));
        expect(0);
        assert_eq!(host_texels(&host_level(0)), want, "{internal:#x}");
        define(without_provenance(8 + bytes));
        expect(0);
        assert_ne!(host_texels(&host_level(0)), want, "{internal:#x}");
        // The buffer has 25 texels, and the last of these is the 21st.
        define(without_provenance(8 + 4 * bytes));
        expect(0);
        define(without_provenance(8 + 5 * bytes));
        expect(INVALID_OPERATION);
        bind_buffer(UNPACK, 0);
    }
}

#[test]
fn unknown_texels_are_told_from_those_that_do_not_fit() {
    let _ctx = Session::open();
    const BGR: u32 = 0x80e0;
    const U16: u32 = 0x1403;
    for (format, ty, error) in [
        (0x1234, U8, INVALID_ENUM),
        (RGBA, 0x1234, INVALID_ENUM),
        (BGR, U8, INVALID_ENUM),
        (0x8d99, U8, INVALID_OPERATION),
        (RG, U8, INVALID_OPERATION),
        (RGBA, U16, INVALID_OPERATION),
        (DEPTH_COMPONENT, U8, INVALID_OPERATION),
    ] {
        bind(TARGET, named_texture());
        // SAFETY: no unpack buffer. A null pointer asks for texels of any value.
        unsafe { image(TARGET, 0, RGBA8 as i32, 4, 4, 0, format, ty, null()) };
        assert_eq!(gl_error(), error, "{format:#x}, {ty:#x}");
        upload(0, 4, 4, RGBA8, &[7; 64]);
        let data = [0x5au8; 4 * 4 * 8];
        // SAFETY: 4x4 texels of at most eight bytes, no unpack buffer.
        unsafe { sub(TARGET, 0, 0, 0, 4, 4, format, ty, data.as_ptr().cast()) };
        assert_eq!(gl_error(), error, "{format:#x}, {ty:#x}");
        assert_eq!(host_texels(&host_level(0)), [7; 64]);
    }
}

#[test]
fn floats_become_half_and_packed_floats() {
    let _ctx = Session::open();
    pixel_store(0x0cf5, 1);
    let floats = [0.5f32, -2.0, 1.0 / 3.0, 1e6, 2.0, 1.0, 0.25, 0.0];
    let half = [0x3800u16, 0xc000, 0x3555, 0x7c00, 0x4000, 0x3c00, 0x3400, 0];
    let bytes = |n: usize| {
        half[..n]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    // Two texels of each format. The packed one has no sign and no infinity.
    let packed: Vec<u8> = [0x380 | 0x1aa << 22, 0x7bf | 0x400 << 11 | 0x1e0 << 22]
        .iter()
        .flat_map(|v: &u32| v.to_le_bytes())
        .collect();
    for (internal, format, stored) in [
        (R16F, RED, bytes(2)),
        (RG16F, RG, bytes(4)),
        (RGBA16F, RGBA, bytes(8)),
        (R11F_G11F_B10F, RGB, packed),
    ] {
        bind(TARGET, named_texture());
        // SAFETY: two tightly packed texels, no unpack buffer.
        unsafe {
            image(
                TARGET,
                0,
                internal as i32,
                2,
                1,
                0,
                format,
                FLOAT,
                floats.as_ptr().cast(),
            );
        }
        expect(0);
        assert_eq!(host_texels(&host_level(0)), stored, "{internal:#x}");
        let one = &floats[..stored.len() / 2 / 2];
        let texel = stored.len() / 2;
        // SAFETY: as above, one texel.
        unsafe { sub(TARGET, 0, 1, 0, 1, 1, format, FLOAT, one.as_ptr().cast()) };
        expect(0);
        let level = host_level(0);
        assert_eq!(host_texels(&level)[..texel], stored[..texel]);
        assert_eq!(host_texels(&level)[texel..], stored[..texel]);
    }
    for (internal, format) in [(RGBA8, RGBA), (RGB10_A2, RGBA), (R8_SNORM, RED)] {
        bind(TARGET, named_texture());
        // SAFETY: refused before the pointer is read.
        unsafe {
            image(
                TARGET,
                0,
                internal as i32,
                1,
                1,
                0,
                format,
                FLOAT,
                floats.as_ptr().cast(),
            );
        }
        expect(INVALID_OPERATION);
    }
}

#[test]
fn half_floats_round_to_the_nearest_value() {
    for (value, half) in [
        (1.0f32, 0x3c00u16),
        (0.1, 0x2e66),
        (1.0 + 1.0 / 2048.0, 0x3c00),
        (1.0 + 3.0 / 2048.0, 0x3c02),
        (65504.0, 0x7bff),
        (65519.0, 0x7bff),
        (65520.0, 0x7c00),
        (f32::NEG_INFINITY, 0xfc00),
        (5.960_464_5e-8, 0x0001),
        (2.0e-8, 0),
        (6.103_515_6e-5, 0x0400),
        (-6.1e-5, 0x83ff),
    ] {
        assert_eq!(f32_to_f16(value), half, "{value}");
    }
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}
