//! ES base formats that are sampled through an expanded RGBA8 image.
//! These tests exercise the exact captured bytes without a GPU or display.
use super::*;

#[test]
fn two_byte_glyph_atlas_preserves_transparent_white_and_prior_draws() {
    let _ctx = Session::open();
    let mut src = vec![255u8; 128 * 128 * 2];
    for (i, pair) in src.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        pair[1] = if i % 3 == 0 { 255 } else { 0 };
    }
    let set = entry!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
    let id = named_texture();
    pixel_store(0x0cf5, 1);
    // SAFETY: one tightly packed 128x128 image with two bytes per texel.
    unsafe {
        image(
            TARGET,
            0,
            LUMINANCE_ALPHA as i32,
            128,
            128,
            0,
            LUMINANCE_ALPHA,
            U8,
            src.as_ptr().cast(),
        )
    };
    for (key, value) in [
        (0x2802, 0x2901),
        (0x2803, 0x2901),
        (MIN_FILTER, NEAREST),
        (MAG_FILTER, NEAREST),
    ] {
        set(TARGET, key, value);
    }
    bind(TARGET, 0);
    expect(0);
    src.fill(0);
    bind(TARGET, id);
    let old = checked_capture();
    assert_eq!(old.level.size, [128, 128]);
    assert!(!old.level.color_attachment());
    for (i, pixel) in rgba(&old).as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(*pixel, [255, 255, 255, if i % 3 == 0 { 255 } else { 0 }]);
    }
    let last = [37u8, 211];
    // SAFETY: the final pixel consumes exactly two bytes.
    unsafe {
        sub(
            TARGET,
            0,
            127,
            127,
            1,
            1,
            LUMINANCE_ALPHA,
            U8,
            last.as_ptr().cast(),
        )
    };
    expect(0);
    let now = checked_capture();
    let end = 128 * 128 * 4 - 4;
    assert_eq!(&rgba(&now)[..end], &rgba(&old)[..end]);
    assert_eq!(&rgba(&now)[end..], &[37, 37, 37, 211]);
    assert_eq!(&rgba(&old)[end..], &[255; 4]);
}

#[test]
fn legacy_format_sizes_types_and_invalid_conversions_are_exact() {
    let _ctx = Session::open();
    let _id = named_texture();
    pixel_store(0x0cf5, 1);
    param(TARGET, MIN_FILTER, NEAREST);
    let data = [17u8, 233, 77, 91];
    for (fmt, want) in [
        (ALPHA, [0, 0, 0, 17]),
        (LUMINANCE, [17, 17, 17, 255]),
        (LUMINANCE_ALPHA, [17, 17, 17, 233]),
    ] {
        // SAFETY: the four initialized bytes cover every selected 1x1 source.
        unsafe {
            image(
                TARGET,
                0,
                fmt as i32,
                1,
                1,
                0,
                fmt,
                U8,
                data.as_ptr().cast(),
            )
        }
        expect(0);
        assert_eq!(query(0, 0x1003), fmt as i32);
        for ch in 0..4 {
            let alpha = ch == 3 && fmt != LUMINANCE;
            assert_eq!(query(0, 0x805c + ch), if alpha { 8 } else { 0 });
            assert_eq!(query(0, 0x8c10 + ch), if alpha { 0x8c17 } else { 0 });
        }
        let prior = checked_capture();
        assert_eq!(rgba(&prior), want);
        for other in [RED, RG, RGBA, ALPHA, LUMINANCE, LUMINANCE_ALPHA] {
            if other == fmt {
                continue;
            }
            // SAFETY: invalid format pairs are rejected before consuming data.
            unsafe {
                image(
                    TARGET,
                    0,
                    fmt as i32,
                    1,
                    1,
                    0,
                    other,
                    U8,
                    data.as_ptr().cast(),
                );
                expect(INVALID_OPERATION);
                sub(TARGET, 0, 0, 0, 1, 1, other, U8, data.as_ptr().cast());
                expect(INVALID_OPERATION);
            }
            assert!(Arc::ptr_eq(&prior.level, &checked_capture().level));
        }
    }
    drop(_ctx);
    let _desktop = core();
    // SAFETY: the desktop core does not enable the ES upload path.
    unsafe {
        image(
            TARGET,
            0,
            LUMINANCE_ALPHA as i32,
            1,
            1,
            0,
            LUMINANCE_ALPHA,
            U8,
            data.as_ptr().cast(),
        )
    }
    expect(INVALID_OPERATION);
}

#[test]
fn unpack_buffer_uses_two_bytes_per_texel_and_checks_the_last_active_byte() {
    let _ctx = Session::open();
    named_texture();
    let generate = entry!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind_buffer = entry!(c"glBindBuffer", extern "C" fn(u32, u32));
    let data = entry!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let map = entry!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let mut name = 0;
    let mut bytes = [0xa5u8; 25]; // offset 3 + pitch 8 + skip 2 + pitch 8 + 4
    bytes[13..17].copy_from_slice(&[1, 2, 3, 4]);
    bytes[21..].copy_from_slice(&[5, 6, 7, 8]);
    for (p, v) in [(0x0cf2, 3), (0x0cf3, 1), (0x0cf4, 1), (0x0cf5, 8)] {
        pixel_store(p, v);
    }
    // SAFETY: all addresses after buffer upload are checked PBO offsets.
    unsafe {
        generate(1, &mut name);
        bind_buffer(UNPACK, name);
        data(UNPACK, 25, bytes.as_ptr().cast(), 0x88e4);
        image(
            TARGET,
            0,
            LUMINANCE_ALPHA as i32,
            2,
            2,
            0,
            LUMINANCE_ALPHA,
            U8,
            without_provenance(3),
        );
        param(TARGET, MIN_FILTER, NEAREST);
        expect(0);
        let old = checked_capture();
        assert_eq!(rgba(&old), [1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7, 7, 8]);
        for off in [4, usize::MAX] {
            sub(
                TARGET,
                0,
                0,
                0,
                2,
                2,
                LUMINANCE_ALPHA,
                U8,
                without_provenance(off),
            );
            expect(INVALID_OPERATION);
        }
        assert!(!map(UNPACK, 0, 25, 1).is_null());
        sub(
            TARGET,
            0,
            0,
            0,
            2,
            2,
            LUMINANCE_ALPHA,
            U8,
            without_provenance(3),
        );
        expect(INVALID_OPERATION);
        assert_eq!(unmap(UNPACK), 1);
        assert!(Arc::ptr_eq(&old.level, &checked_capture().level));
    }
    generate_mipmap(TARGET);
    expect(0);
    param(TARGET, MIN_FILTER, 0x2700);
    let mip = checked_capture();
    let last = &mip.chain.as_ref().unwrap().levels[1];
    let Source::Owned(image) = &last.source else {
        panic!()
    };
    assert_eq!(image.bytes, [4, 4, 4, 5]);
}

#[test]
fn luminance_mips_cannot_silently_become_red_green_levels() {
    let _ctx = Session::open();
    named_texture();
    let bytes = [7u8, 19, 11, 23, 13, 29, 17, 31];
    pixel_store(0x0cf5, 1);
    // SAFETY: the longest upload consumes eight bytes; a level-1 upload
    // consumes only the first pair.
    unsafe {
        image(
            TARGET,
            0,
            LUMINANCE_ALPHA as i32,
            2,
            2,
            0,
            LUMINANCE_ALPHA,
            U8,
            bytes.as_ptr().cast(),
        );
        image(
            TARGET,
            1,
            RG8 as i32,
            1,
            1,
            0,
            RG,
            U8,
            bytes.as_ptr().cast(),
        );
        expect(0);
        assert_eq!(rgba(&checked_capture()), [0, 0, 0, 255]);
        image(
            TARGET,
            1,
            LUMINANCE_ALPHA as i32,
            1,
            1,
            0,
            LUMINANCE_ALPHA,
            U8,
            bytes.as_ptr().cast(),
        );
        expect(0);
        let valid = checked_capture();
        assert_eq!(valid.chain.as_ref().unwrap().levels.len(), 2);
        assert_eq!(&rgba(&valid)[..4], [7, 7, 7, 19]);
    }
}

#[test]
fn a_change_after_the_draws_are_done_copies_no_texels() {
    let _ctx = Session::open();
    let _id = named_texture();
    pixel_store(0x0cf5, 1);
    param(TARGET, MIN_FILTER, NEAREST);
    let texels = vec![200u8; 2 * 256 * 256];
    let change = |value: u8| {
        let part = [value; 2 * 8 * 8];
        let data = part.as_ptr().cast();
        // SAFETY: `part` has eight rows of eight texels.
        unsafe { sub(TARGET, 0, 100, 40, 8, 8, LUMINANCE_ALPHA, U8, data) };
        expect(0);
    };
    // SAFETY: `texels` has all rows of the texture.
    unsafe {
        let data = texels.as_ptr().cast();
        let format = LUMINANCE_ALPHA;
        image(TARGET, 0, format as i32, 256, 256, 0, format, U8, data);
    }
    expect(0);
    let texel = |sample: &Sample| {
        let at = 4 * (44 * 256 + 104);
        let all = rgba(sample);
        (all.as_ptr() as usize, all[at..at + 4].to_vec())
    };
    let first = checked_capture();
    let (old, color) = texel(&first);
    assert_eq!(color, [200; 4]);
    // This draw still needs the texels that it has seen.
    change(90);
    let second = checked_capture();
    let (new, color) = texel(&second);
    assert_ne!(old, new);
    assert_eq!(color, [90; 4]);
    assert_eq!(texel(&first).1, [200; 4]);
    drop((first, second));
    // The caches of the context alone do not count.
    change(30);
    assert_eq!(texel(&checked_capture()), (new, vec![30; 4]));
}
