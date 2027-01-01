use super::*;
mod integer;

fn image(size: [u32; 2], internal: u32, seed: u8) -> Arc<Level> {
    let mut p = blank(&Arc::default(), size, internal).unwrap();
    for (i, pixel) in p.bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (ch, v) in pixel
            .iter_mut()
            .take(components(internal) as usize)
            .enumerate()
        {
            *v = seed.wrapping_add((i * 4 + ch) as u8);
        }
    }
    Arc::new(Level::new(size, internal, Source::Owned(p)))
}

fn request() -> Request {
    Request {
        target: TARGET,
        level: 1,
        internal: RGBA8,
        border: 0,
        rect: [0, 0, 4, 3],
        dst: [0; 2],
        sub: false,
        layer: 0,
    }
}
fn read() -> Read {
    Read::new(image([4, 3], RGBA8, 1), false)
}
fn bytes(level: &Arc<Level>) -> &[u8] {
    let Source::Owned(data) = &level.source else {
        panic!("expected host generation")
    };
    &data.bytes
}
fn run(plan: Plan) -> Result<()> {
    plan.execute(None, |_, _| panic!("unexpected device access"))
}

#[test]
fn normalized_copies_cannot_read_or_overwrite_integer_attachments() {
    let c = Binding::new(Client::Es, Group::default());
    let slot = c.textures.active(TARGET).unwrap().clone();
    for internal in [R32I, R32UI] {
        let mut data = Pixels::new(&Arc::default(), [4, 3]).unwrap();
        for p in data.bytes.as_chunks_mut::<4>().0 {
            *p = 0x8123_4567u32.to_ne_bytes();
        }
        let old = Arc::new(Level::new([4, 3], internal, Source::Owned(data)));
        *lock(&slot).at_mut(1).unwrap() = Some(old.clone());
        for rect in [[0, 0, 4, 3], [0, 0, 1, 1], [-1, 0, 2, 1]] {
            let req = Request {
                sub: true,
                internal: 0,
                rect,
                ..request()
            };
            let result = Plan::new(&c, req, read()).and_then(run);
            assert_eq!(result, Err(INVALID_OPERATION));
            assert!(Arc::ptr_eq(&old, lock(&slot).at(1).unwrap()));
            assert_eq!(bytes(&old)[..4], 0x8123_4567u32.to_ne_bytes());
        }
        let integer = Read::texture(&slot, 1, [4, 3]).unwrap();
        assert!(matches!(
            Plan::new(&c, request(), integer),
            Err(INVALID_OPERATION)
        ));
        assert!(matches!(Read::texture(&slot, 1, [5, 3]), Err(0x506)));
        assert!(matches!(
            Plan::new(
                &c,
                Request {
                    internal,
                    ..request()
                },
                read()
            ),
            Err(INVALID_OPERATION)
        ));
    }
}

#[test]
fn a_copy_into_a_layer_leaves_the_others() {
    let c = Binding::new(Client::Es, Group::default());
    for target in [TEXTURE_2D_ARRAY, TEXTURE_3D] {
        let slot = c.textures.sampling_target(target).unwrap().clone();
        let images = lock(&slot).layers_up_to(3);
        let to = |layer| Request::part_of_layer(target, 1, [1, 0, layer], [0, 0, 2, 2]);
        let try_layer = |layer| Plan::new(&c, to(layer), read()).and_then(run);
        assert_eq!(try_layer(0), Err(INVALID_OPERATION));
        lock(&slot).depths[1] = 3;
        let old: [_; 3] = std::array::from_fn(|i| image([4, 3], RGBA8, 100 + 50 * i as u8));
        for (image, level) in images.iter().zip(&old) {
            *lock(image).at_mut(1).unwrap() = Some(level.clone());
        }
        let changes = || {
            lock(&slot)
                .changes
                .as_ref()
                .unwrap()
                .load(Ordering::Relaxed)
        };
        let before = changes();
        assert_eq!(try_layer(1), Ok(()));
        assert_eq!(changes(), before + 1);
        let new: Vec<_> = images
            .iter()
            .map(|i| lock(i).at(1).unwrap().clone())
            .collect();
        assert_eq!(
            [0, 1, 2].map(|i| Arc::ptr_eq(&old[i], &new[i])),
            [true, false, true]
        );
        let mut expected = bytes(&old[1]).to_vec();
        for row in 0..2 {
            let [to, from] = [16 * row + 4, 16 * row];
            expected[to..to + 8].copy_from_slice(&bytes(&read().image)[from..from + 8]);
        }
        assert_eq!(bytes(&new[1]), expected);
        for layer in [-1, 3, i32::MAX] {
            assert_eq!(try_layer(layer), Err(INVALID_VALUE));
        }
        let none = Request { level: 0, ..to(0) };
        assert!(matches!(
            Plan::new(&c, none, read()),
            Err(INVALID_OPERATION)
        ));
    }
}

#[test]
fn clipping_preserves_destination_stride_and_prior_sampler_generations() {
    let mut c = Binding::new(Client::Es, Group::default());
    let slot = c.textures.active(TARGET).unwrap().clone();
    c.pack.skip_rows = i32::MAX;
    c.textures.unpack.skip_pixels = i32::MAX as usize;
    let old = image([8, 8], RGBA8, 135);
    *lock(&slot).at_mut(1).unwrap() = Some(old.clone());
    let original = bytes(&old).to_vec();
    let mut expected = original.clone();
    let mut changes = 0;
    for x in [i32::MIN, -5, -2, 0, 1, 3, 4, i32::MAX] {
        for y in [i32::MIN, -4, -1, 0, 1, 2, 3, i32::MAX] {
            let r = Request {
                rect: [x, y, 5, 4],
                dst: [2, 3],
                internal: 0,
                sub: true,
                ..request()
            };
            let from = read();
            let mut any = false;
            for dy in 0..4 {
                for dx in 0..5 {
                    let (u, v) = (i64::from(x) + dx, i64::from(y) + dy);
                    if (0..4).contains(&u) && (0..3).contains(&v) {
                        let a = ((dy + 3) * 8 + dx + 2) as usize * 4;
                        let b = (4 * v + u) as usize * 4;
                        expected[a..a + 4].copy_from_slice(&bytes(&from.image)[b..b + 4]);
                        any = true;
                    }
                }
            }
            let before = lock(&slot).at(1).unwrap().clone();
            let plan = Plan::new(&c, r, from).unwrap();
            assert_ne!(plan.empty(), any);
            run(plan).unwrap();
            let after = lock(&slot).at(1).unwrap().clone();
            assert_eq!(bytes(&after), expected, "{x} {y}");
            assert_ne!(Arc::ptr_eq(&before, &after), any);
            changes += usize::from(any);
        }
    }
    assert_eq!(changes, 16);
    assert_eq!(bytes(&old), original);
}

#[test]
fn absent_channels_encoding_and_immutable_subimages_follow_the_selected_api() {
    for client in [Client::Es, Client::Desktop] {
        let c = Binding::new(client, Group::default());
        let slot = c.textures.active(TARGET).unwrap().clone();
        for internal in [R8, RG8, RGB8, RGBA8, SRGB8, SRGB8_ALPHA8] {
            let req = Request {
                internal,
                ..request()
            };
            let result = Plan::new(&c, req, read());
            if client == Client::Es && matches!(internal, SRGB8 | SRGB8_ALPHA8) {
                assert!(matches!(result, Err(INVALID_OPERATION)));
                *lock(&slot).at_mut(1).unwrap() = Some(image([4, 3], internal, 0));
            } else {
                run(result.unwrap()).unwrap();
            }
            lock(&slot).immutable = true;
            assert!(matches!(Plan::new(&c, req, read()), Err(INVALID_OPERATION)));
            run(Plan::new(
                &c,
                Request {
                    sub: true,
                    internal: 0,
                    ..req
                },
                read(),
            )
            .unwrap())
            .unwrap();
            let got = lock(&slot).at(1).unwrap().clone();
            assert_eq!(got.internal, internal);
            assert_eq!(bytes(&got), bytes(&image([4, 3], internal, 1)));
            lock(&slot).immutable = false;
        }
        let rgb = Read::new(image([4, 3], RGB8, 4), false);
        let result = Plan::new(&c, request(), rgb);
        if client == Client::Es {
            assert!(matches!(result, Err(INVALID_OPERATION)));
        } else {
            run(result.unwrap()).unwrap();
            assert_eq!(&bytes(lock(&slot).at(1).unwrap())[..4], &[4, 5, 6, 255]);
        }
    }
}

#[test]
fn failed_allocation_stale_generation_and_invalid_regions_never_replace_the_target() {
    let c = Binding::new(Client::Es, Group::default());
    let slot = c.textures.active(TARGET).unwrap().clone();
    let budget = lock(&c.objects).textures.budget.clone();
    let planned = Plan::new(&c, request(), read()).unwrap();
    let old = image([4, 3], RGBA8, 19);
    *lock(&slot).at_mut(1).unwrap() = Some(old.clone());
    assert_eq!(run(planned), Err(INVALID_OPERATION));
    let planned = Plan::new(&c, request(), read()).unwrap();
    let new = image([4, 3], RGBA8, 9);
    *lock(&slot).at_mut(1).unwrap() = Some(new.clone());
    assert_eq!(run(planned), Err(INVALID_OPERATION));
    assert_eq!(budget.load(Ordering::Acquire), 0);
    let req = Request {
        sub: true,
        internal: 0,
        ..request()
    };
    assert!(matches!(
        Plan::new(&c, Request { dst: [0, 1], ..req }, read()),
        Err(INVALID_VALUE)
    ));
    budget.store(MAX_STORAGE, Ordering::Release);
    assert_eq!(run(Plan::new(&c, req, read()).unwrap()), Err(OUT_OF_MEMORY));
    assert_eq!(budget.swap(0, Ordering::AcqRel), MAX_STORAGE);
    assert!(Arc::ptr_eq(lock(&slot).at(1).unwrap(), &new));
}

fn stored(size: [u32; 2], internal: u32, bytes: &[u8]) -> Arc<Level> {
    let mut p = blank(&Arc::default(), size, internal).unwrap();
    p.bytes.copy_from_slice(bytes);
    Arc::new(Level::new(size, internal, Source::Owned(p)))
}

/// Copy the lower-left texel of `from` over the last texel of a 2x2 level.
fn copy_one(internal: u32, old: &[u8], from: Arc<Level>) -> Result<Vec<u8>> {
    let c = Binding::new(Client::Es, Group::default());
    let slot = c.textures.active(TARGET).unwrap().clone();
    let before = stored([2, 2], internal, old);
    *lock(&slot).at_mut(1).unwrap() = Some(before.clone());
    let req = Request {
        rect: [0, 0, 1, 1],
        dst: [1, 1],
        internal: 0,
        sub: true,
        ..request()
    };
    let source = Read::new(from, false);
    let result = Plan::new(&c, req, source).and_then(run);
    let after = lock(&slot).at(1).unwrap().clone();
    assert_eq!(bytes(&before), old);
    result.map(|()| bytes(&after).to_vec())
}

#[test]
fn copies_convert_between_normalized_and_half_float_levels() {
    let half = |v: [f32; 4]| v.map(|v| f32_to_f16(v).to_le_bytes());
    let normalized = || stored([1, 1], RGBA8, &[255, 0, 51, 255]);
    let float = || stored([1, 1], RGBA16F, half([0.5, 4.0, -1.0, 1.0]).as_flattened());

    let got = copy_one(RGBA16F, &[7; 32], normalized()).unwrap();
    assert_eq!(got[..24], [7; 24]);
    assert_eq!(got[24..28], *half([1.0, 0.0, 0.0, 0.0])[..2].as_flattened());
    let blue = f16_to_f32(u16::from_le_bytes([got[28], got[29]]));
    assert!((blue - 0.2).abs() < 0.001, "{blue}");
    assert_eq!(got[30..], half([1.0; 4])[0]);

    let got = copy_one(RG16F, &[7; 16], normalized()).unwrap();
    assert_eq!(got[..12], [7; 12]);
    assert_eq!(got[12..], *half([1.0, 0.0, 0.0, 0.0])[..2].as_flattened());

    // Values outside [0, 1] survive only in a half-float destination.
    let got = copy_one(RGBA16F, &[7; 32], float()).unwrap();
    assert_eq!(got[..24], [7; 24]);
    assert_eq!(got[24..], *half([0.5, 4.0, -1.0, 1.0]).as_flattened());
    let got = copy_one(RGBA8, &[7; 16], float()).unwrap();
    assert_eq!(got[..12], [7; 12]);
    assert_eq!(got[12..], [128, 255, 0, 255]);
    let got = copy_one(R8, &[7; 16], float()).unwrap();
    assert_eq!(got[..12], [7; 12]);
    assert_eq!(got[12..], [128, 7, 7, 7]);
}

#[test]
fn copies_convert_to_and_from_all_floats() {
    let formats = [R16F, RGB16F, R32F, RG32F, RGB32F, RGBA32F, R11F_G11F_B10F];
    let signed = [R8_SNORM, RG8_SNORM, RGB8_SNORM, RGBA8_SNORM];
    for internal in formats.into_iter().chain(signed) {
        let floats = Floats::of(internal).unwrap();
        let bytes = floats.bytes();
        let color = [1.0, 0.0, 1.0, 0.0];
        let from = stored([1, 1], RGBA8, &[255, 0, 255, 0]);
        let got = copy_one(internal, &vec![7; 4 * bytes], from).unwrap();
        assert_eq!(got[..3 * bytes], vec![7; 3 * bytes], "{internal:#x}");
        let mut want = vec![0; bytes];
        floats.store(color, &mut want);
        assert_eq!(got[3 * bytes..], want, "{internal:#x}");
        if raw_target(internal).is_none() {
            continue; // no framebuffer to read from
        }
        // The other way round, as far as a level of bytes can have the colors.
        floats.store([0.2, 9.0, -1.0, 1.0], &mut want);
        let red = if floats.is_normalized() { 50 } else { 51 };
        let got = copy_one(R8, &[7; 16], stored([1, 1], internal, &want)).unwrap();
        assert_eq!(got[12..], [red, 7, 7, 7], "{internal:#x}");
    }
}

#[test]
fn a_new_level_keeps_the_sizes_of_the_components() {
    let allowed = |internal, from| {
        let c = Binding::new(Client::Es, Group::default());
        let req = Request {
            internal,
            ..request()
        };
        let source = Read::new(image([4, 3], from, 1), false);
        match Plan::new(&c, req, source) {
            Ok(_) => true,
            Err(error) => {
                assert_eq!(error, INVALID_OPERATION, "{internal:#x} {from:#x}");
                false
            }
        }
    };
    for (internal, from) in [
        (RGB8, RGBA8),
        (RGB565, RGB565),
        (RG16F, RGBA16F),
        (R32F, RGBA32F),
        (RGB, RGB565),
        (RGB10_A2, RGB10_A2),
        (R8_SNORM, RGBA8_SNORM),
        (RGB8_SNORM, RGBA8_SNORM),
    ] {
        assert!(allowed(internal, from), "{internal:#x} {from:#x}");
    }
    for (internal, from) in [
        (RGB565, RGBA8),
        (RGBA4, RGBA8),
        (RGBA16F, RGBA8),
        (R16F, R32F),
        (RGBA8, RGB10_A2),
        (RGBA, RGB10_A2),
        (RGB9_E5, RGBA16F),
        (RGBA8, RGB8),
        (RGBA, RGBA16F),
        (RGBA, RGBA8_SNORM),
        (RGBA8, RGBA8_SNORM),
        (RG8_SNORM, RGBA8),
        (RG8_SNORM, R8_SNORM),
    ] {
        assert!(!allowed(internal, from), "{internal:#x} {from:#x}");
    }
}

#[test]
fn copies_convert_to_and_from_ten_bits() {
    let word = |parts: [u32; 4]| ten::join(parts).to_le_bytes();
    let color = || stored([1, 1], RGB10_A2, &word([1023, 2, 341, 2]));
    // Between levels of the same format every bit stays.
    let got = copy_one(RGB10_A2, &[7; 16], color()).unwrap();
    assert_eq!(got[..12], [7; 12]);
    assert_eq!(got[12..], word([1023, 2, 341, 2]));
    let normalized = stored([1, 1], RGBA8, &[255, 1, 85, 170]);
    let got = copy_one(RGB10_A2, &[7; 16], normalized).unwrap();
    assert_eq!(got[12..], word([1023, 4, 341, 2]));
    let got = copy_one(RGBA8, &[7; 16], color()).unwrap();
    assert_eq!(got[12..], [255, 0, 85, 170]);
    let got = copy_one(R8, &[7; 16], color()).unwrap();
    assert_eq!(got[12..], [255, 7, 7, 7]);
}

#[test]
fn copies_fill_the_old_formats_as_shaders_see_them() {
    let color = || stored([1, 1], RGBA8, &[10, 20, 30, 40]);
    for (internal, want) in [
        (ALPHA, [0, 0, 0, 40]),
        (LUMINANCE, [10, 10, 10, 255]),
        (LUMINANCE_ALPHA, [10, 10, 10, 40]),
    ] {
        let got = copy_one(internal, &[7; 16], color()).unwrap();
        assert_eq!(got[..12], [7; 12], "{internal:#x}");
        assert_eq!(got[12..], want, "{internal:#x}");

        let req = Request {
            rect: [0, 0, 1, 1],
            internal,
            ..request()
        };
        let source = || Read::new(color(), false);
        let c = Binding::new(Client::Es, Group::default());
        run(Plan::new(&c, req, source()).unwrap()).unwrap();
        let slot = c.textures.active(TARGET).unwrap();
        let made = lock(slot).at(1).unwrap().clone();
        assert_eq!((made.internal, bytes(&made)), (internal, &want[..]));
        // They are not part of desktop OpenGL without its old functions.
        let c = Binding::new(Client::Desktop, Group::default());
        assert!(matches!(Plan::new(&c, req, source()), Err(INVALID_ENUM)));
    }
}

#[test]
fn copies_refuse_levels_that_cannot_store_framebuffer_colors() {
    for (internal, texel) in [(RGB9_E5, 4), (DEPTH16, 4), (DEPTH24, 4), (D24S8, 4)] {
        let result = std::panic::catch_unwind(|| {
            copy_one(internal, &vec![7; 4 * texel], image([4, 3], RGBA8, 1))
        });
        match result {
            Ok(result) => assert_eq!(result, Err(INVALID_OPERATION), "{internal:#x}"),
            Err(_) => panic!("{internal:#x} wrote outside its level"),
        }
    }
}
