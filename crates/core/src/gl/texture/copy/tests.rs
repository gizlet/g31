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
    }
}
fn read() -> Read {
    Read {
        image: image([4, 3], RGBA8, 1),
        top_down: false,
    }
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
        let rgb = Read {
            image: image([4, 3], RGB8, 4),
            top_down: false,
        };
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
