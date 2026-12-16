use super::*;

fn filters(min: i32, mag: i32) {
    let set = gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
    set(TARGET, MIN_FILTER, min);
    set(TARGET, MAG_FILTER, mag);
    expect(0);
}

fn access(xy: [i32; 2], write: bool) -> Result<Option<WordPlan>> {
    current(|c| Ok(Some(WordPlan::capture(c, UNIT, xy, write)))).unwrap()
}

fn writer() -> StorePlan {
    let Some(WordPlan::Modify(p)) = access([2, 1], true).unwrap() else {
        panic!()
    };
    p
}
fn update(value: u32, raw: bool) {
    let sub = gl!(
        c"glTexSubImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    let (format, ty) = if raw { (RED_INTEGER, UINT) } else { (RGBA, U8) };
    // SAFETY: the indicated format and type both consume one uint of memory.
    unsafe {
        sub(
            TARGET,
            1,
            2,
            1,
            1,
            1,
            format,
            ty,
            (&value as *const u32).cast(),
        )
    }
}
fn texel(level: &Level) -> u32 {
    let Source::Owned(data) = &level.source else {
        panic!()
    };
    u32::from_ne_bytes(data.bytes[32..36].try_into().unwrap())
}

#[test]
fn captured_word_keeps_its_bits_and_storage_class_through_cow_and_publication() {
    for format in [R32UI, RGBA8] {
        session(ES, |_| {
            let id = generate_name();
            immutable(id, format, 13);
            if format == R32UI {
                filters(NEAREST, NEAREST);
            }
            let bind = gl!(c"glBindImageTexture", Bind);
            bind(UNIT, id, 1, 0, 0, READ_WRITE, R32UI);
            expect(0);
            assert_eq!(writer().size(), [6, 3]);
            assert_eq!(texel(&writer().previous), 0);
            let raw = format == R32UI;
            update(0x7fc1_2239, raw);
            expect(0);
            let old = writer();
            assert_eq!(old.previous.internal, format);
            let read = access([2, 1], false).unwrap().unwrap();
            assert!(read.depends_on(&old));
            update(0x8000_0001, raw);
            expect(0);
            assert_eq!(texel(&old.previous), 0x7fc1_2239);
            let fresh = writer();
            assert_eq!(texel(&fresh.previous), 0x8000_0001);
            assert_eq!(
                old.replace(Source::Owned(
                    Pixels::new(&fresh.budget, fresh.size()).unwrap()
                )),
                Err(INVALID_OPERATION)
            );
            let mut data = Pixels::new(&fresh.budget, fresh.size()).unwrap();
            data.bytes[32..36].copy_from_slice(&0x0100_0001u32.to_ne_bytes());
            fresh.replace(Source::Owned(data)).unwrap();
            assert_eq!(writer().previous.internal, format);
            assert_eq!(texel(&writer().previous), 0x0100_0001);
            update(0x8888_8888, !raw);
            expect(INVALID_OPERATION);
            assert_eq!(texel(&writer().previous), 0x0100_0001);
            bind(UNIT, id, 0, 0, 0, READ_WRITE, R32UI);
            assert!(!read.depends_on(&writer()));
        })
    }
}

#[test]
fn invalid_image_addresses_have_no_effect_and_permissions_are_checked() {
    session(ES, |_| {
        let id = generate_name();
        immutable(id, R32UI, 13);
        filters(NEAREST, NEAREST);
        let bind = gl!(c"glBindImageTexture", Bind);
        for write in [false, true] {
            assert!(access([0, 0], write).unwrap().is_none());
            for level in [3, i32::MAX] {
                bind(UNIT, id, level, 0, 0, READ_WRITE, R32UI);
                assert!(access([0, 0], write).unwrap().is_none());
            }
            bind(UNIT, id, 1, 0, 0, READ_WRITE, R32UI);
            for xy in [[-1, 0], [0, -1], [6, 0], [0, 3], [i32::MAX, i32::MIN]] {
                assert!(access(xy, write).unwrap().is_none());
            }
            assert!(access([5, 2], write).unwrap().is_some());
            bind(UNIT, id, 1, 0, 0, WRITE_ONLY, R32UI);
            assert_eq!(access([0, 0], write).err(), Some(INVALID_OPERATION));
            bind(UNIT, id, 1, 0, 0, READ_WRITE, RGBA8);
            assert_eq!(access([0, 0], write).err(), Some(INVALID_OPERATION));
            bind(UNIT, 0, 0, 0, 0, READ_ONLY, R32UI);
        }
        bind(UNIT, id, 1, 0, 0, READ_ONLY, R32UI);
        assert!(access([2, 1], false).unwrap().is_some());
        assert_eq!(access([2, 1], true).err(), Some(INVALID_OPERATION));
    });
}

#[test]
fn integer_attachment_exposes_one_red_word_and_expands_without_normalization() {
    const FBO: u32 = 0x8d40;
    const COLOR: u32 = 0x8ce0;
    session(ES, |_| {
        let t = generate_name();
        immutable(t, R32UI, 13);
        update(u32::MAX, true);
        expect(0);
        let mut f = 0;
        let generate = gl!(c"glGenFramebuffers", unsafe extern "C" fn(i32, *mut u32));
        // SAFETY: one output name.
        unsafe { generate(1, &mut f) }
        gl!(c"glBindFramebuffer", extern "C" fn(u32, u32))(FBO, f);
        gl!(
            c"glFramebufferTexture2D",
            extern "C" fn(u32, u32, u32, u32, i32)
        )(FBO, COLOR, TARGET, t, 1);
        assert_eq!(
            gl!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32)(FBO),
            0x8cd5
        );
        assert_eq!(integer(0x8b9a), UINT as i32);
        assert_eq!(integer(0x8b9b), RED_INTEGER as i32);
        let query = gl!(
            c"glGetFramebufferAttachmentParameteriv",
            unsafe extern "C" fn(u32, u32, u32, *mut i32)
        );
        let level = gl!(
            c"glGetTexLevelParameteriv",
            unsafe extern "C" fn(u32, i32, u32, *mut i32)
        );
        // SAFETY: each query returns one integer. The readback requests one pixel.
        unsafe {
            for (key, want) in [
                (0x8211, UINT as i32),
                (0x8212, 32),
                (0x8213, 0),
                (0x8215, 0),
            ] {
                let mut got = -1;
                query(FBO, COLOR, key, &mut got);
                expect(0);
                assert_eq!(got, want);
            }
            for (key, want) in [
                (0x1003, R32UI as i32),
                (0x805c, 32),
                (0x805d, 0),
                (0x8c10, UINT as i32),
                (0x8c11, 0),
            ] {
                let mut got = -1;
                level(TARGET, 1, key, &mut got);
                expect(0);
                assert_eq!(got, want);
            }
            let mut out = [9u32; 6];
            let read = (&*(api().framebuffer)()).read;
            read(2, 1, 1, 1, 0x8d99, UINT, out.as_mut_ptr().add(1).cast());
            expect(0);
            assert_eq!(out, [9, u32::MAX, 0, 0, 1, 9]);
            read(2, 1, 1, 1, RGBA, U8, out.as_mut_ptr().add(1).cast());
            expect(INVALID_OPERATION);
            assert_eq!(out, [9, u32::MAX, 0, 0, 1, 9]);
        }
        gl!(c"glGenerateMipmap", extern "C" fn(u32))(TARGET);
        expect(INVALID_OPERATION);
    });
}
#[test]
fn image_units_check_integer_filters_on_the_storage_and_leave_normalized_views_alone() {
    for internal in [R32UI, RGBA8] {
        session(ES, |_| {
            let id = generate_name();
            immutable(id, internal, 13);
            let bind = gl!(c"glBindImageTexture", Bind);
            bind(UNIT, id, 1, 0, 0, READ_WRITE, R32UI);
            assert_eq!(access([1, 1], true).unwrap().is_some(), internal == RGBA8);
            for min in [NEAREST, LINEAR, 0x2700, 0x2701, 0x2702, 0x2703] {
                for mag in [NEAREST, LINEAR] {
                    filters(min, mag);
                    let ok =
                        internal == RGBA8 || (mag == NEAREST && (min == NEAREST || min == 0x2700));
                    for write in [true, false] {
                        assert_eq!(
                            access([1, 1], write).unwrap().is_some(),
                            ok,
                            "{internal:#x} min {min:#x}, mag {mag:#x}"
                        );
                    }
                }
            }
        })
    }
}
