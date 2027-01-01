//! Exercise the public API, including caller bytes, exact PBO spans and
//! copy-on-write captures. The GPU selection tests cover materialization.
use super::*;
type Image = unsafe extern "C" fn(u32, i32, u32, i32, i32, i32, i32, *const c_void);
type Patch = unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, i32, *const c_void);
type Get = unsafe extern "C" fn(u32, i32, *mut c_void);

fn bytes(l: &Level) -> &[u8] {
    let Source::Blocks(p) = &l.source else {
        panic!("expected original blocks")
    };
    &p.bytes
}

#[test]
fn signed_readback_preserves_negative_endpoints_all_rows_and_pack_gaps() {
    let _s = core();
    named_texture();
    let raw = [129u8, 127, 0, 0, 0, 0, 0, 0, 127, 129, 0, 0, 0, 0, 0, 0].repeat(2);
    upload_blocks(0, 0x8dbe, [3, 5], &raw);
    let get = entry!(
        c"glGetTexImage",
        unsafe extern "C" fn(u32, i32, u32, u32, *mut c_void)
    );
    pixel_store(0x0d05, 8);
    pixel_store(0x0d02, 5);
    pixel_store(0x0d03, 1);
    pixel_store(0x0d04, 1);
    let mut floats = [7.0f32; 64];
    let mut signed = [77i8; 96];
    // SAFETY: 5 rows of three active RG pairs, starting at row 1
    // column 1, inside arrays with 40 and 16 bytes of row pitch.
    unsafe {
        get(TARGET, 0, RG, 0x1406, floats.as_mut_ptr().cast());
        get(TARGET, 0, RG, 0x1400, signed.as_mut_ptr().cast());
    }
    expect(0);
    let mut float_expected = [7.0f32; 64];
    let mut byte_expected = [77i8; 96];
    for row in 1..=5 {
        float_expected[row * 10 + 2..row * 10 + 8].copy_from_slice(&[-1., 1., -1., 1., -1., 1.]);
        byte_expected[row * 16 + 2..row * 16 + 8]
            .copy_from_slice(&[-127, 127, -127, 127, -127, 127]);
    }
    assert_eq!(floats, float_expected);
    assert_eq!(signed, byte_expected);
    assert_eq!(originals(0, 32), raw);

    let create = entry!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind = entry!(c"glBindBuffer", extern "C" fn(u32, u32));
    let alloc = entry!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let map = entry!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let mut name = 0;
    // SAFETY: bound PBO offsets are rejected before touching the guard
    // array, then a valid four-byte offset reaches the final active byte.
    unsafe {
        create(1, &mut name);
        bind(PACK, name);
        let init = [7.0f32; 59];
        alloc(PACK, 236, init.as_ptr().cast(), 0x88e4);
        get(TARGET, 0, RG, 0x1406, without_provenance_mut(3));
        expect(INVALID_OPERATION);
        get(TARGET, 0, RG, 0x1406, without_provenance_mut(8));
        expect(INVALID_OPERATION);
        let old = map(PACK, 0, 236, 1);
        assert!(!old.is_null());
        assert_eq!(
            std::slice::from_raw_parts(old.cast::<u8>(), 236),
            init.map(f32::to_ne_bytes).as_flattened()
        );
        assert_eq!(unmap(PACK), 1);
        get(TARGET, 0, RG, 0x1406, without_provenance_mut(4));
        expect(0);
        let output = map(PACK, 0, 236, 1);
        assert!(!output.is_null());
        let dest = std::slice::from_raw_parts(output.cast::<u8>(), 236);
        assert_eq!(dest[..4], 7.0f32.to_ne_bytes());
        assert_eq!(
            &dest[4..],
            &float_expected.map(f32::to_ne_bytes).as_flattened()[..232]
        );
        assert_eq!(unmap(PACK), 1);
    }
}
#[test]
fn raw_display_list_owns_its_blocks_and_resolves_the_replay_texture() {
    // SAFETY: this fixture owns the newly bound compatibility context.
    let _s = unsafe {
        let api = &*table();
        let c = (api.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!c.is_null() && (api.bind)(c));
        Session(c)
    };
    let list = entry!(c"glNewList", extern "C" fn(u32, u32));
    let end = entry!(c"glEndList", extern "C" fn());
    let call = entry!(c"glCallList", extern "C" fn(u32));
    let patch = entry!(c"glCompressedTexSubImage2D", Patch);
    let first = named_texture();
    let original = [44u8; 16];
    upload_blocks(0, 0x8dbb, [7, 4], &original);
    list(11, 0x1300);
    upload_blocks(0, 0x8dbb, [7, 4], &[82u8; 16]);
    let mut tail = [17u8; 8];
    // SAFETY: one live right-edge block, copied during compilation.
    unsafe { patch(TARGET, 0, 4, 0, 3, 4, 0x8dbb, 8, tail.as_ptr().cast()) };
    end();
    expect(0);
    tail.fill(0);
    assert_eq!(originals(0, 16), original);
    named_texture();
    call(11);
    expect(0);
    let want = [[82u8; 8], [17u8; 8]].concat();
    assert_eq!(originals(0, 16), want);
    bind(TARGET, first);
    assert_eq!(originals(0, 16), original);
    call(11);
    expect(0);
    assert_eq!(originals(0, 16), want);
}

#[test]
fn desktop_ordinary_uploads_generate_rgtc_mips_without_changing_original_blocks() {
    let _s = core();
    pixel_store(0x0cf5, 1);
    for token in 0x8dbb..=0x8dbe {
        let spec = blocks::spec(token).unwrap();
        let channels = spec.channels() as usize;
        let signed = spec.signed();
        let ty = if signed { 0x1400 } else { U8 };
        let format = if channels == 2 { RG } else { RED };
        let value = if signed { (-71i8) as u8 } else { 167 };
        let source = vec![value; 7 * 5 * channels];
        let n = spec.format.block_bytes() as usize;
        named_texture();
        // SAFETY: tight rows spanning all 7x5 texels.
        unsafe {
            image(
                TARGET,
                0,
                token as i32,
                7,
                5,
                0,
                format,
                ty,
                source.as_ptr().cast(),
            )
        }
        expect(0);
        let initial = originals(0, n * 4);
        for channel in initial.as_chunks::<8>().0 {
            assert_eq!(channel[..2], [value; 2]);
        }
        generate_mipmap(TARGET);
        expect(0);
        for i in [1, 2] {
            assert_eq!(query(i, 0x1003), token as i32);
            let mip = originals(i, n);
            assert_eq!(mip, initial[..n]);
        }
        let old = checked_capture();
        let replacement = vec![90u8; 3 * channels];
        // SAFETY: upload the final partial block and keep the first three.
        unsafe {
            sub(
                TARGET,
                0,
                4,
                4,
                3,
                1,
                format,
                ty,
                replacement.as_ptr().cast(),
            )
        }
        expect(0);
        let edited = originals(0, n * 4);
        assert_eq!(edited[..n * 3], initial[..n * 3]);
        assert_eq!(edited[n * 3..n * 3 + 2], [90, 90]);
        assert_eq!(bytes(&old.level), initial);
        // SAFETY: the origin update is just one pixel inside block zero.
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                1,
                1,
                format,
                ty,
                replacement.as_ptr().cast(),
            )
        }
        expect(0);
        let changed = originals(0, n * 4);
        assert_eq!(changed[n..], edited[n..]);
        assert_eq!(changed[..2], if signed { [90, value] } else { [value, 90] });
    }
}
fn originals(index: i32, n: usize) -> Vec<u8> {
    let get = entry!(c"glGetCompressedTexImage", Get);
    let mut guarded = vec![0xa5; n + 8];
    // SAFETY: the size query and the fixture agree on the raw image size.
    assert_eq!(query(index, 0x86a0) as usize, n);
    unsafe { get(TARGET, index, guarded.as_mut_ptr().add(4).cast()) }
    expect(0);
    assert_eq!(&guarded[..4], &[0xa5; 4]);
    assert_eq!(&guarded[n + 4..], &[0xa5; 4]);
    guarded[4..4 + n].to_vec()
}
fn upload_blocks(level: i32, token: u32, size: [u32; 2], data: &[u8]) {
    let image = entry!(c"glCompressedTexImage2D", Image);
    assert_eq!(
        data.len(),
        blocks::spec(token).unwrap().bytes(size).unwrap()
    );
    // SAFETY: exactly the required block span is live for the call.
    unsafe {
        image(
            TARGET,
            level,
            token,
            size[0] as i32,
            size[1] as i32,
            0,
            data.len() as i32,
            data.as_ptr().cast(),
        );
    }
    expect(0);
}

#[test]
fn format_lists_and_capture_keep_partial_edges_and_previous_draw_bytes() {
    for es in [true, false] {
        let _s = if es { Session::open() } else { core() };
        named_texture();
        let n = if es { 51 } else { 4 };
        let get = entry!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        let mut values = [-1; 56];
        // SAFETY: room for all supported tokens and sentinel words.
        unsafe {
            get(0x86a2, values.as_mut_ptr());
            get(0x86a3, values.as_mut_ptr().add(2));
        }
        assert_eq!(values[0] as usize, n);
        assert_eq!([values[1], values[n + 2]], [-1; 2]);
        let expected: Vec<_> = if es {
            (0x83f0..=0x83f3)
                .chain(0x8c4c..=0x8c4f)
                .chain(0x8dbb..=0x8dbe)
                .chain(std::iter::once(0x8d64))
                .chain(0x9270..=0x9279)
                .chain(0x93b0..=0x93bd)
                .chain(0x93d0..=0x93dd)
                .collect()
        } else {
            (0x8dbb..=0x8dbe).collect()
        };
        assert_eq!(&values[2..n + 2], &expected);
        let patch = entry!(c"glCompressedTexSubImage2D", Patch);
        param(TARGET, MIN_FILTER, NEAREST);
        for token in expected {
            let fmt = blocks::spec(token as u32).unwrap();
            let [w, h] = fmt.format.dimensions();
            let shape = [2 * w + 1, h + 2];
            let block = fmt.format.block_bytes() as usize;
            let mut raw = (0..6 * block).map(|v| v as u8).collect::<Vec<_>>();
            upload_blocks(0, token as u32, shape, &raw);
            let prior = checked_capture();
            assert_eq!(query(0, 0x86a1), 1);
            assert_eq!(query(0, 0x1003), token);
            assert_eq!(query(0, 0x1000), shape[0] as i32);
            assert_eq!(query(0, 0x1001), shape[1] as i32);
            assert_eq!(prior.level.srgb(), fmt.srgb);
            assert!(!prior.level.renderable());
            let mut region = vec![0x57u8; 4 * block];
            // SAFETY: the rejected call is misaligned, the legal one
            // contains the last two columns of both block rows.
            unsafe {
                patch(
                    TARGET,
                    0,
                    1,
                    0,
                    w as i32,
                    h as i32,
                    token as u32,
                    block as i32,
                    region.as_ptr().cast(),
                )
            }
            expect(INVALID_OPERATION);
            assert!(Arc::ptr_eq(&prior.level, &checked_capture().level));
            unsafe {
                patch(
                    TARGET,
                    0,
                    w as i32,
                    0,
                    w as i32 + 1,
                    h as i32 + 2,
                    token as u32,
                    region.len() as i32,
                    region.as_ptr().cast(),
                )
            }
            expect(0);
            region.fill(0);
            assert_eq!(bytes(&prior.level), &raw);
            for row in [0, 3] {
                raw[(row + 1) * block..(row + 3) * block].fill(0x57);
            }
            assert_eq!(bytes(&checked_capture().level), &raw);
            if !es {
                assert_eq!(originals(0, raw.len()), raw);
            }
            upload_blocks(1, token as u32, [1, 1], &raw[..block]);
            if !es {
                assert_eq!(originals(1, block), raw[..block]);
            }
        }
    }
}

#[test]
fn rgtc_get_tex_image_and_raw_bytes_have_independent_packing() {
    let _s = core();
    named_texture();
    let raw = [255, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0];
    upload_blocks(0, 0x8dbd, [3, 2], &raw);
    assert_eq!(read(0, 3, 2), [255, 128, 0, 255].repeat(6));
    pixel_store(0x0d02, 19);
    pixel_store(0x0d03, 2);
    pixel_store(0x0d04, 1);
    assert_eq!(originals(0, 16), raw);
    pixel_store(0x0d02, 0);
    pixel_store(0x0d03, 0);
    pixel_store(0x0d04, 0);
    upload_blocks(0, 0x8dbe, [3, 2], &raw);
    assert_eq!(read(0, 3, 2), [0, 0, 0, 255].repeat(6));
    assert_eq!(originals(0, 16), raw);
    let normal = [64, 32, 16, 0];
    upload(0, 1, 1, RGBA8, &normal);
    let mut out = [0xfau8; 32];
    let get = entry!(c"glGetCompressedTexImage", Get);
    // SAFETY: the call rejects an uncompressed image before writing.
    unsafe { get(TARGET, 0, out.as_mut_ptr().cast()) };
    expect(INVALID_OPERATION);
    assert_eq!(out, [0xfa; 32]);
}

#[test]
fn immutable_pyramid_uses_whole_blocks_and_format_identity() {
    let _s = Session::open();
    named_texture();
    storage(TARGET, 4, 0x93b4, 9, 7);
    expect(0);
    let snapshot = checked_capture().chain.clone().unwrap();
    assert_eq!(
        snapshot
            .levels
            .iter()
            .map(|l| bytes(l).len())
            .collect::<Vec<_>>(),
        [64, 16, 16, 16]
    );
    let data = [74u8; 16];
    let patch = entry!(c"glCompressedTexSubImage2D", Patch);
    let get = entry!(c"glGetCompressedTexImage", Get);
    let image = entry!(c"glCompressedTexImage2D", Image);
    // SAFETY: one complete block for the final level. Desktop readback
    // is forbidden on ES and must leave every byte untouched.
    let mut dst = [73u8; 16];
    unsafe { get(TARGET, 3, dst.as_mut_ptr().cast()) }
    expect(INVALID_OPERATION);
    assert_eq!(dst, [73; 16]);
    unsafe { patch(TARGET, 3, 0, 0, 1, 1, 0x93b4, 16, data.as_ptr().cast()) }
    expect(0);
    unsafe { image(TARGET, 3, 0x93b4, 1, 1, 0, 16, data.as_ptr().cast()) }
    expect(INVALID_OPERATION);
    assert_eq!(bytes(&snapshot.levels[3]), [0; 16]);
    assert_eq!(
        bytes(&checked_capture().chain.as_ref().unwrap().levels[3]),
        data
    );
    named_texture();
    param(TARGET, MAX_LEVEL, 1);
    upload_blocks(0, 0x93b4, [4, 4], &data);
    upload_blocks(1, 0x93b3, [2, 2], &data);
    current(|c| {
        assert!(c.textures.selected(0)?.is_none());
        Ok(())
    });
    expect(0);
    upload_blocks(1, 0x93b4, [2, 2], &data);
    assert_eq!(checked_capture().chain.as_ref().unwrap().levels.len(), 2);
}

#[test]
fn failed_compressed_definitions_do_not_consume_storage_or_replace_valid_bytes() {
    let _s = core();
    named_texture();
    let data = [27u8; 8];
    upload_blocks(0, 0x8dbb, [4, 4], &data);
    let image = entry!(c"glCompressedTexImage2D", Image);
    let get = entry!(c"glGetCompressedTexImage", Get);
    let live = || current(|c| Ok(lock(&c.objects).textures.budget.load(Ordering::Acquire)));
    let before = live();
    // SAFETY: all invalid requests fail their range checks without a
    // client dereference. A null definition requests uninitialized data.
    unsafe {
        for offset in [16, usize::MAX] {
            image(TARGET, 0, 0x8dbb, 4, 4, 0, 8, without_provenance(offset));
            expect(INVALID_OPERATION);
            get(TARGET, 0, without_provenance_mut(offset));
            expect(INVALID_OPERATION);
        }
        image(TARGET, 0, 0x8dbd, 16384, 16384, 0, 256 << 20, null());
        expect(OUT_OF_MEMORY);
        image(TARGET, 0, 0x9274, 4, 4, 0, 8, data.as_ptr().cast());
        expect(INVALID_ENUM);
        image(TARGET, 0, 0x83f0, 4, 4, 0, 8, data.as_ptr().cast());
        expect(INVALID_ENUM);
    }
    assert_eq!(live(), before);
    assert_eq!(originals(0, 8), data);
}

#[test]
fn compressed_pack_unpack_offsets_are_checked_before_publication() {
    let _s = core();
    named_texture();
    let create = entry!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
    let bind = entry!(c"glBindBuffer", extern "C" fn(u32, u32));
    let alloc = entry!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let map = entry!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let get = entry!(c"glGetCompressedTexImage", Get);
    let image = entry!(c"glCompressedTexImage2D", Image);
    let patch = entry!(c"glCompressedTexSubImage2D", Patch);
    let mut names = [0; 2];
    let raw = [0x32u8; 16];
    let mut source = [0xa5u8; 29];
    source[13..].copy_from_slice(&raw);
    // SAFETY: use offsets only while their PBO is bound. Provider checks
    // every range, including overflow, before any client byte access.
    unsafe {
        create(2, names.as_mut_ptr());
        bind(UNPACK, names[0]);
        alloc(UNPACK, 29, source.as_ptr().cast(), 0x88e4);
        pixel_store(0x0cf2, 63);
        pixel_store(0x0cf3, 5);
        image(TARGET, 0, 0x8dbd, 3, 3, 0, 16, without_provenance(13));
        expect(0);
        for offset in [14, usize::MAX] {
            patch(
                TARGET,
                0,
                0,
                0,
                3,
                3,
                0x8dbd,
                16,
                without_provenance(offset),
            );
            expect(INVALID_OPERATION);
        }
        bind(PACK, names[1]);
        let guard = [0xfau8; 29];
        alloc(PACK, 29, guard.as_ptr().cast(), 0x88e4);
        get(TARGET, 0, without_provenance_mut(14));
        expect(INVALID_OPERATION);
        let ptr = map(PACK, 0, 29, 1);
        assert!(!ptr.is_null());
        get(TARGET, 0, without_provenance_mut(13));
        expect(INVALID_OPERATION);
        assert_eq!(std::slice::from_raw_parts(ptr.cast::<u8>(), 29), guard);
        assert_eq!(unmap(PACK), 1);
        get(TARGET, 0, without_provenance_mut(13));
        expect(0);
        let ptr = map(PACK, 0, 29, 1);
        assert!(!ptr.is_null());
        let got = std::slice::from_raw_parts(ptr.cast::<u8>(), 29);
        assert_eq!(got[..13], [0xfa; 13]);
        assert_eq!(got[13..], raw);
        assert_eq!(unmap(PACK), 1);
    }
    expect(0);
}

#[test]
fn etc1_s3tc_and_packed_16bit_uploads_and_mip_mru_invalidation() {
    let _s = Session::open();
    // ETC1 (0x8d64) and S3TC BC1/BC2/BC3 (0x83f0..=0x83f3) compressed uploads.
    for (fmt, block_bytes) in [
        (0x8d64u32, 8usize),
        (0x83f0, 8),
        (0x83f1, 8),
        (0x83f2, 16),
        (0x83f3, 16),
    ] {
        named_texture();
        param(TARGET, MAX_LEVEL, 0);
        let data = vec![0x5au8; block_bytes];
        upload_blocks(0, fmt, [4, 4], &data);
        let snap = checked_capture();
        assert_eq!(snap.level.size, [4, 4]);
    }
    // 16-bit packed RGB565 (0x8363), RGBA4 (0x8033), RGB5_A1 (0x8034) + mipmapped MRU hit & invalidation.
    let tex_image = entry!(
        c"glTexImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    let gen_mip = entry!(c"glGenerateMipmap", extern "C" fn(u32));
    for (fmt, ty) in [
        (0x1907u32, 0x8363u32),
        (0x1908u32, 0x8033u32),
        (0x1908u32, 0x8034u32),
    ] {
        named_texture();
        let pixels = [0xffffu16; 16];
        // SAFETY: 4x4 packed 16-bit texture has 16 u16 texels.
        unsafe {
            tex_image(
                TARGET,
                0,
                fmt as i32,
                4,
                4,
                0,
                fmt,
                ty,
                pixels.as_ptr().cast(),
            );
        }
        expect(0);
        gen_mip(TARGET);
        expect(0);
        let a = current(|c| c.textures.capture_tex2d_or_sync(0, TexelClass::Float, true)).unwrap();
        let b = current(|c| c.textures.capture_tex2d_or_sync(0, TexelClass::Float, true)).unwrap();
        assert!(a.same_single_key(&b));
        assert!(Arc::ptr_eq(&a.0, &b.0));
        // Updating level 0 and regenerating mipmaps must invalidate sample_mru.
        let zeros = [0u16; 16];
        // SAFETY: 4x4 packed 16-bit texture has 16 u16 texels.
        unsafe {
            tex_image(
                TARGET,
                0,
                fmt as i32,
                4,
                4,
                0,
                fmt,
                ty,
                zeros.as_ptr().cast(),
            );
        }
        gen_mip(TARGET);
        expect(0);
        let c_snap =
            current(|c| c.textures.capture_tex2d_or_sync(0, TexelClass::Float, true)).unwrap();
        assert!(!Arc::ptr_eq(&a.0, &c_snap.0));
    }
}
