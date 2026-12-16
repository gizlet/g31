use super::*;
mod public;

const VALUES: [u32; 12] = [
    0x8000_0000,
    0xffff_ffff,
    0x7fff_ffff,
    0x7fc1_2345,
    1,
    0x0100_0001,
    0,
    0x8765_4321,
    0x1020_3040,
    0x8000_0001,
    0xa55a_6996,
    0x0000_0080,
];

fn level(format: u32, values: [u32; 12]) -> Arc<Level> {
    let mut pixels = Pixels::new(&Arc::default(), [4, 3]).unwrap();
    for (dst, v) in pixels.bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *dst = v.to_ne_bytes();
    }
    Arc::new(Level::new([4, 3], format, Source::Owned(pixels)))
}

fn source(format: u32) -> Read {
    Read {
        image: level(format, VALUES),
        top_down: false,
    }
}

#[test]
fn integer_definitions_require_matching_types_and_subimages_saturate() {
    for src in [R32I, R32UI, RGBA8] {
        for dst in [R32I, R32UI, RGBA8] {
            for sub in [true, false] {
                let c = Binding::new(Client::Es, Group::default());
                let slot = c.textures.active(TARGET).unwrap().clone();
                let other = if dst == R32I { R32UI } else { R32I };
                let old = level(if sub { dst } else { other }, [0xbad0_0009; 12]);
                *lock(&slot).at_mut(1).unwrap() = Some(old.clone());
                let req = Request {
                    sub,
                    internal: if sub { 0 } else { dst },
                    ..request()
                };
                let result = Plan::new(&c, req, source(src)).and_then(run);
                let after = lock(&slot).at(1).unwrap().clone();
                if src == dst {
                    result.unwrap();
                    assert_eq!(after.internal, dst);
                    assert_eq!(bytes(&after), bytes(&level(dst, VALUES)));
                } else if sub && src != RGBA8 && dst != RGBA8 {
                    result.unwrap();
                    let high = if dst == R32I { 0x7fff_ffff } else { 0 };
                    let expected = VALUES.map(|v| if v >> 31 == 1 { high } else { v });
                    assert_eq!(after.internal, dst);
                    assert_eq!(bytes(&after), bytes(&level(dst, expected)));
                    assert_eq!(bytes(&old), bytes(&level(dst, [0xbad0_0009; 12])));
                } else {
                    assert_eq!(result, Err(INVALID_OPERATION));
                    assert!(Arc::ptr_eq(&after, &old));
                }
            }
        }
    }
}

#[test]
fn same_level_overlap_uses_the_original_words_and_crop_coordinates() {
    for format in [R32I, R32UI] {
        let c = Binding::new(Client::Es, Group::default());
        let slot = c.textures.active(TARGET).unwrap().clone();
        let old = level(format, VALUES);
        for x in [i32::MIN, -3, -1, 0, 1, 2, 4, i32::MAX] {
            for y in [-2, -1, 0, 1, 3] {
                *lock(&slot).at_mut(1).unwrap() = Some(old.clone());
                let req = Request {
                    sub: true,
                    internal: 0,
                    rect: [x, y, 3, 2],
                    dst: [1, 1],
                    ..request()
                };
                let read = Read::texture(&slot, 1, [4, 3]).unwrap();
                run(Plan::new(&c, req, read).unwrap()).unwrap();
                let mut want = VALUES;
                for i in 0..2 {
                    for j in 0..3 {
                        let (u, v) = (i64::from(x) + j, i64::from(y) + i);
                        if (0..4).contains(&u) && (0..3).contains(&v) {
                            want[(4 * (i + 1) + j + 1) as usize] = VALUES[(v * 4 + u) as usize];
                        }
                    }
                }
                let got = lock(&slot).at(1).unwrap().clone();
                assert_eq!(bytes(&got), bytes(&level(format, want)));
                assert_eq!(bytes(&old), bytes(&level(format, VALUES)));
            }
        }
        let stale = Plan::new(
            &c,
            Request {
                internal: format,
                ..request()
            },
            source(format),
        )
        .unwrap();
        *lock(&slot).at_mut(1).unwrap() = Some(level(format, [5; 12]));
        assert_eq!(run(stale), Err(INVALID_OPERATION));
        assert_eq!(
            bytes(lock(&slot).at(1).unwrap()),
            bytes(&level(format, [5; 12]))
        );
    }
}

#[test]
fn integer_definitions_zero_uncovered_pixels_and_rollback_under_budget_pressure() {
    for format in [R32I, R32UI] {
        let c = Binding::new(Client::Es, Group::default());
        let slot = c.textures.active(TARGET).unwrap().clone();
        let req = Request {
            internal: format,
            rect: [-1, -1, 4, 3],
            ..request()
        };
        run(Plan::new(&c, req, source(format)).unwrap()).unwrap();
        let old = lock(&slot).at(1).unwrap().clone();
        let mut want = [0; 12];
        want[5..8].copy_from_slice(&VALUES[..3]);
        want[9..12].copy_from_slice(&VALUES[4..7]);
        assert_eq!(bytes(&old), bytes(&level(format, want)));
        let budget = lock(&c.objects).textures.budget.clone();
        let previous = budget.swap(MAX_STORAGE, Ordering::AcqRel);
        let failed = Plan::new(&c, req, source(format)).and_then(run);
        assert_eq!(budget.swap(previous, Ordering::AcqRel), MAX_STORAGE);
        assert_eq!(failed, Err(OUT_OF_MEMORY));
        assert!(Arc::ptr_eq(lock(&slot).at(1).unwrap(), &old));
        lock(&slot).immutable = true;
        assert!(matches!(
            Plan::new(&c, req, source(format)),
            Err(INVALID_OPERATION)
        ));
        assert!(matches!(
            Plan::new(
                &c,
                Request {
                    sub: true,
                    internal: 0,
                    dst: [1, 0],
                    ..req
                },
                source(format)
            ),
            Err(INVALID_VALUE)
        ));
    }
}
