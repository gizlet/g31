use super::*;
use g31_linux::{TexelClass, TexelFormat};

fn capture(unit: i32) -> Result<Sample> {
    current(|c| Ok(Some(capture_texels(c, unit, TexelClass::Float)))).unwrap()
}
fn bytes(sample: &Sample) -> &[u8] {
    let Source::Owned(p) = &sample.level.source else {
        panic!("expected owned snapshot")
    };
    &p.bytes
}
fn write(offset: isize, data: &[u8]) {
    let sub = gl!(
        c"glBufferSubData",
        unsafe extern "C" fn(u32, isize, isize, *const c_void)
    );
    // SAFETY: exact bytes remain readable for this synchronous upload.
    unsafe { sub(TARGET, offset, data.len() as isize, data.as_ptr().cast()) }
}

#[test]
fn capture_freezes_one_typed_range_and_reuses_only_identical_live_data() {
    context(ES, |_| {
        let a = storage(256);
        let t = texture();
        range(TARGET, RGBA8, a, 64, 19);
        let original = std::array::from_fn::<_, 16, _>(|i| i as u8);
        write(64, &original);
        let first = capture(0).unwrap();
        assert!(matches!(first.texels, Some(TexelFormat::Rgba8Unorm)));
        assert_eq!(bytes(&first), original);
        assert_eq!(first.level.size, [4, 1]);
        active(UNIT0 + 2);
        assert_ne!(texture(), t);
        range(TARGET, RGBA8, a, 64, 19);
        write(80, &[99, 99, 99]);
        assert!(Arc::ptr_eq(&first.level, &capture(2).unwrap().level));
        write(67, &[31]);
        let second = capture(2).unwrap();
        assert!(!Arc::ptr_eq(&first.level, &second.level));
        assert_eq!(bytes(&second)[3], 31);
        range(TARGET, 0x8814, a, 64, 19);
        let fp = capture(2).unwrap();
        assert!(matches!(fp.texels, Some(TexelFormat::Rgba32Float)));
        assert_eq!(fp.level.size, [1, 1]);
        assert!(!Arc::ptr_eq(&second.level, &fp.level));
        assert_eq!(bytes(&second), bytes(&fp));
        resize(82);
        assert_eq!(capture(2).err(), Some(INVALID_OPERATION));
        attach(TARGET, R8, a);
        let r = capture(2).unwrap();
        assert!(matches!(r.texels, Some(TexelFormat::R8Unorm)));
        assert_eq!(r.level.size, [82, 1]);
        attach(TARGET, R8, 0);
        assert_eq!(capture(2).err(), Some(INVALID_OPERATION));
        assert_eq!(bytes(&first), original);
        assert_eq!(bytes(&second)[3], 31);
    });
}

#[test]
fn mapped_empty_detached_and_unsupported_views_cannot_publish_a_sample() {
    context(CORE, |_| {
        assert_eq!(capture(0).err(), Some(INVALID_OPERATION));
        assert_eq!(capture(-1).err(), Some(INVALID_OPERATION));
        assert_eq!(capture(UNITS as i32).err(), Some(INVALID_OPERATION));
        let a = storage(3);
        texture();
        attach(TARGET, RGBA8, a);
        assert_eq!(capture(0).err(), Some(INVALID_OPERATION));
        resize(4);
        let old = capture(0).unwrap();
        let map = gl!(
            c"glMapBufferRange",
            extern "C" fn(u32, isize, isize, u32) -> *mut c_void
        );
        assert!(!map(TARGET, 0, 4, 2).is_null());
        assert_eq!(capture(0).err(), Some(INVALID_OPERATION));
        assert_eq!(gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8)(TARGET), 1);
        attach(TARGET, 0x8236, a);
        assert_eq!(capture(0).err(), Some(INVALID_OPERATION));
        assert_eq!(bytes(&old), [0; 4]);
    });
}

#[test]
fn a_large_store_is_clamped_once_and_weak_cache_returns_the_entire_budget() {
    context(CORE, |_| {
        let budget = current(|c| Ok(Some(lock(&c.objects).textures.budget.clone()))).unwrap();
        let a = storage((TEXELS * 32) as isize);
        texture();
        attach(TARGET, 0x8814, a);
        let first = capture(0).unwrap();
        let charge = TEXELS * 16;
        assert_eq!(bytes(&first).len(), charge);
        for _ in 0..8 {
            assert!(Arc::ptr_eq(&capture(0).unwrap().level, &first.level));
            assert_eq!(budget.load(Ordering::Acquire), charge);
        }
        let held = MAX_STORAGE - charge;
        budget.fetch_add(held, Ordering::AcqRel);
        write(1, &[2]);
        assert_eq!(capture(0).err(), Some(OUT_OF_MEMORY));
        assert_eq!(budget.fetch_sub(held, Ordering::AcqRel), MAX_STORAGE);
        assert_eq!(bytes(&first)[1], 0);
        drop(first);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(bytes(&capture(0).unwrap())[1], 2);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    });
}

#[test]
fn float_sampler_freezes_exactly_the_visible_texels_for_each_profile() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let a = storage(79);
            texture();
            let input = std::array::from_fn::<_, 79, _>(|i| (3 * i) as u8);
            write(0, &input);
            for (format, stride) in [
                (R8, 1),
                (RG8, 2),
                (RGBA8, 4),
                (0x822a, 2),
                (0x822c, 4),
                (0x805b, 8),
                (0x822d, 2),
                (0x822f, 4),
                (0x881a, 8),
                (0x822e, 4),
                (0x8230, 8),
                (0x8815, 12),
                (0x8814, 16),
            ] {
                attach(TARGET, format, a);
                if profile == ES && matches!(format, 0x822a | 0x822c | 0x805b)
                    || profile != ES && format == 0x8815
                {
                    expect(INVALID_ENUM);
                    continue;
                }
                expect(0);
                let sample = capture(0).unwrap();
                let width = input.len() / stride;
                assert_eq!(query(WIDTH) as usize, width);
                assert_eq!(sample.level.internal, format);
                assert_eq!(sample.texels.unwrap().stride() as usize, stride);
                assert_eq!(bytes(&sample), &input[..width * stride]);
            }
        });
    }
}

#[test]
fn extent_has_no_pixel_budget_and_rechecks_type_mapping_and_live_capacity() {
    context(ES, |_| {
        let size = || current(|c| Ok(Some(texel_extent(c, 0, TexelClass::Float)))).unwrap();
        let budget = current(|c| Ok(Some(lock(&c.objects).textures.budget.clone()))).unwrap();
        let a = storage(256);
        texture();
        assert_eq!(size(), Err(INVALID_OPERATION));
        range(TARGET, RGBA8, a, 64, 19);
        assert_eq!(budget.swap(MAX_STORAGE, Ordering::AcqRel), 0);
        assert_eq!(size(), Ok(4));
        assert_eq!(capture(0).err(), Some(OUT_OF_MEMORY));
        assert_eq!(budget.swap(0, Ordering::AcqRel), MAX_STORAGE);
        let map = gl!(
            c"glMapBufferRange",
            extern "C" fn(u32, isize, isize, u32) -> *mut c_void
        );
        assert!(!map(TARGET, 0, 4, 2).is_null());
        assert_eq!(size(), Err(INVALID_OPERATION));
        assert_eq!(gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8)(TARGET), 1);
        resize(82);
        assert_eq!(query(WIDTH), 4);
        assert_eq!(size(), Err(INVALID_OPERATION));
        resize(83);
        assert_eq!(size(), Ok(4));
        attach(TARGET, 0x8236, a);
        assert_eq!(size(), Err(INVALID_OPERATION));
        attach(TARGET, RGBA8, a);
        for n in [0, 1, 3] {
            resize(n);
            assert_eq!(size(), Err(INVALID_OPERATION));
        }
        resize(4);
        assert_eq!(size(), Ok(1));
        assert_eq!(budget.load(Ordering::Acquire), 0);
    });
}

mod integers;
