//! GL recording and ownership. No render device is opened.
use super::*;

#[test]
fn utiled_policy_is_frozen_per_draw_and_scoped_to_complete_private_mips() {
    let _s = Session::open();
    let select = |on| {
        assert!(current(|c| {
            c.textures.utiled = on;
            Ok(true)
        }))
    };
    select(true);
    for format in [RGBA16F, RG16F] {
        named_texture();
        storage(TARGET, 5, format, 17, 9);
        let other = checked_capture();
        assert!(other.chain.is_some() && !other.utiled);
    }
    for format in [R8, RG8, RGB8, SRGB8_ALPHA8] {
        named_texture();
        storage(TARGET, 5, format, 17, 9);
        let tiled = checked_capture();
        assert!(tiled.chain.is_some() && tiled.utiled);
    }
    for internal in [RGBA8, RGBA] {
        named_texture();
        let bytes = [0x56u8; 4 * 17 * 9];
        // SAFETY: tight host RGBA inputs. Names remain valid until teardown.
        unsafe {
            image(
                TARGET,
                0,
                internal as i32,
                17,
                9,
                0,
                RGBA,
                U8,
                bytes.as_ptr().cast(),
            )
        };
        generate_mipmap(TARGET);
        select(false);
        let old = checked_capture();
        assert!(!old.utiled);
        select(true);
        let retained = checked_capture();
        assert!(retained.utiled);
        assert!(retained.chain.is_some());
        assert!(Arc::ptr_eq(&old.level, &retained.level));

        let patch = [10u8, 11, 12, 13];
        unsafe { sub(TARGET, 0, 16, 8, 1, 1, RGBA, U8, patch.as_ptr().cast()) };
        let new = checked_capture();
        assert!(new.utiled);
        assert_eq!(rgba(&old), &bytes);
        assert_eq!(&rgba(&new)[bytes.len() - 4..], &patch);
        assert!(!Arc::ptr_eq(&old.level, &new.level));
        // A detached copy with matching size and format is not the
        // texture's current physical generation.
        assert!(current(|c| {
            let locked = lock(c.textures.unit(0));
            assert!(!old.owned_pyramid(&locked));
            assert!(new.owned_pyramid(&locked));
            Ok(true)
        }));
        param(TARGET, MAX_LEVEL, 2);
        assert!(!checked_capture().utiled);
        param(TARGET, MAX_LEVEL, 4);
        param(TARGET, BASE_LEVEL, 1);
        assert!(!checked_capture().utiled);
        param(TARGET, BASE_LEVEL, 0);
        param(TARGET, MIN_FILTER, LINEAR);
        assert!(!checked_capture().utiled);
        assert!(retained.utiled);
    }
}

#[test]
fn utiled_selection_and_sampler_lifetimes_charge_distinct_pages() {
    use g31_linux::{Packing, TextureCharge, utiled_texture_bytes};
    use std::cell::Cell;
    let bytes = utiled_texture_bytes([1024, 1024], 11, Packing::RGBA8).unwrap();
    for page in [4096, 16384, 65536] {
        let root = bytes.next_multiple_of(page) as usize;
        let budget = Arc::new(AtomicUsize::new(0));
        let mut cache = Cache::<u32>::default();
        let uploads = Cell::new(0);
        let views = Cell::new(0);
        let select = |cache: &mut Cache<u32>, device, tiled, bias| {
            cache.resolve(
                (device, None, tiled),
                page,
                Sampler::NEAREST,
                SamplerParams {
                    bias,
                    ..Default::default()
                },
                || {
                    let charge = if tiled {
                        Some(TextureCharge::reserve(&budget, MAX_STORAGE, bytes, page)?)
                    } else {
                        None
                    };
                    uploads.set(uploads.get() + 1);
                    Ok(blocks::gpu::View {
                        image: uploads.get(),
                        charge,
                    })
                },
                |n, charge| {
                    assert_eq!(charge.is_some(), tiled);
                    views.set(views.get() + 1);
                    Ok(*n)
                },
            )
        };
        let held = select(&mut cache, 7, true, 0.).unwrap();
        let second = select(&mut cache, 7, true, 1.).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), root + page as usize);
        assert_eq!(held.image, second.image);
        assert_eq!(select(&mut cache, 7, true, 0.).unwrap().image, held.image);
        assert_eq!((uploads.get(), views.get()), (1, 1));
        assert_ne!(select(&mut cache, 7, false, 1.).unwrap().image, held.image);
        drop(held);
        assert_eq!(budget.load(Ordering::Acquire), root + page as usize);
        drop(second);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        let fresh = select(&mut cache, 7, true, 0.).unwrap();
        let other = select(&mut cache, 8, true, 0.).unwrap();
        assert_ne!(fresh.image, other.image);
        assert_eq!(budget.load(Ordering::Acquire), 2 * root);
        drop((cache, fresh, other));
        assert_eq!(budget.load(Ordering::Acquire), 0);
        let full = TextureCharge::reserve(
            &budget,
            MAX_STORAGE,
            (MAX_STORAGE - root + page as usize) as u32,
            page,
        )
        .unwrap();
        let mut cache = Cache::<u32>::default();
        assert!(select(&mut cache, 7, true, 0.).is_err());
        assert!(cache.views.iter().all(Option::is_none));
        drop(full);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }
}

#[test]
fn utiled_activation_matches_the_two_explicit_context_flags() {
    let _s = Session::open();
    let enabled = |key| std::env::var_os(key).is_some_and(|x| x == "1");
    let expected = enabled("G31_DIAGNOSTIC") && enabled("G31_GL_UTILED");
    named_texture();
    let src = vec![0x4au8; 1024 * 1024 * 4];
    // SAFETY: one normalized RGBA8 image with exactly 1024 tight rows.
    unsafe {
        image(
            TARGET,
            0,
            RGBA as i32,
            1024,
            1024,
            0,
            RGBA,
            U8,
            src.as_ptr().cast(),
        )
    }
    generate_mipmap(TARGET);
    param(TARGET, MIN_FILTER, 0x2703);
    param(TARGET, MAG_FILTER, LINEAR);
    let frozen = checked_capture();
    assert_eq!(frozen.utiled, expected);
    let chain = frozen.chain.clone().unwrap();
    assert_eq!(chain.levels.len(), 11);
    for (i, mip) in chain.levels.iter().enumerate() {
        assert_eq!(mip.size, [1024 >> i; 2]);
        let Source::Owned(p) = &mip.source else {
            panic!("expected immutable host storage")
        };
        assert!(p.bytes.iter().all(|&x| x == 0x4a));
    }
}
