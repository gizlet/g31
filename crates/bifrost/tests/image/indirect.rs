use super::*;
use g31_bifrost::image::indirect::{self, Completion, Plan, Prepared, kernel};

const A: indirect::Addresses = indirect::Addresses {
    helper: 0x0301_0000,
    helper_code: 0x0302_0000,
    arguments: 0xffff_fff4,
    consumer: JOB,
};
fn template(plan: Plan, size: [u32; 2]) -> Prepared {
    let g = plan.grid();
    let mut a = addresses(g, size);
    a.scratch = a.scratch.map(|_| 0x1000_0000);
    let d = gradient().prepare(g, target(size), a, &[]).unwrap();
    plan.prepare(A, &d).unwrap()
}
fn run(p: &Prepared, args: [u32; 3]) -> ([u8; 576], [u8; 576]) {
    let mut helper = *p.helper();
    let mut consumer = *p.consumer();
    patch::execute(&helper, kernel().unwrap(), args, &mut consumer);
    helper[0] = 1;
    consumer[0] = 1;
    (helper, consumer)
}

#[test]
fn exact_26_bit_patch() {
    let size = [4096; 2];
    let local = [3, 5];
    let plan = Plan::new(local, size).unwrap();
    let p = template(plan, size);
    let (h, c) = run(&p, [65535, 65535, 1]);
    assert_eq!(dimensions(&c), ([1366, 820], local));
    assert_eq!(word(&c, 32), 0x0333_aab2);
    assert_eq!(word(&c, 36), 0x5690_14a2);
    assert_ne!(word(&c, 32) as f32 as u32, word(&c, 32));
    assert_eq!(p.completed(&h, &c), Ok(Completion::Executed(plan.grid())));
}

#[test]
fn every_local_shape_packs_both_axes_exactly_at_bit_boundaries() {
    let size = [4096; 2];
    for lx in 1..=64 {
        for ly in 1..=64 / lx {
            let local = [lx, ly];
            let plan = Plan::new(local, size).unwrap();
            let p = template(plan, size);
            let [mx, my] = [4096u32.div_ceil(lx), 4096u32.div_ceil(ly)];
            for width in 0..=12 {
                let powers = [1u32 << width, 1u32 << (12 - width)];
                for [x, y] in [
                    powers,
                    [powers[0] + 1, powers[1] + 1],
                    [powers[0].saturating_sub(1).max(1), my],
                    [mx, powers[1].saturating_sub(1).max(1)],
                ] {
                    let (h, c) = run(&p, [x, y, 1]);
                    let groups = [x.min(mx), y.min(my)];
                    assert_eq!(dimensions(&c), (groups, local));
                    assert_eq!(
                        p.completed(&h, &c),
                        Ok(Completion::Executed(Grid::new(groups, local).unwrap()))
                    );
                }
            }
        }
    }
}

#[test]
fn zero_axes_are_empty_and_invalid_commands_cannot_become_valid_by_clipping() {
    let p = template(Plan::new([1, 1], [1, 1]).unwrap(), [1, 1]);
    let values = [0, 1, 2, 65535, 65536, 0x8000_0000, u32::MAX];
    for x in values {
        for y in values {
            for z in values {
                let (h, c) = run(&p, [x, y, z]);
                let (kind, marker, result) = if x > 65535 || y > 65535 || z > 1 {
                    (0x20103, 1 << 31, Err(Error::InvalidExtent))
                } else if [x, y, z].contains(&0) {
                    (0x20103, 0, Ok(Completion::Zero))
                } else {
                    (
                        0x20109,
                        0,
                        Ok(Completion::Executed(Grid::new([1, 1], [1, 1]).unwrap())),
                    )
                };
                assert_eq!(
                    (word(&c, 16), word(&c, 32), word(&c, 36)),
                    (kind, marker, 0)
                );
                assert_eq!(p.completed(&h, &c), result);
            }
        }
    }
}

#[test]
fn native_helper_and_consumer_preserve_the_uncovered_image_and_share_no_sink_word() {
    let size = [13, 7];
    let plan = Plan::new([4, 2], size).unwrap();
    let upper = plan.grid();
    let src = Target {
        gpu: 0x0e00_0004,
        size: [6, 3],
        stride: 32,
        bytes: 88,
    };
    let k = Kernel::new(
        &[Load(2), Load(1), Load(0), Literal(1f32.to_bits())],
        [0, 1, 2, 3],
    )
    .unwrap();
    for input in [Some(src), None] {
        let d = k
            .prepare_with_source(upper, input, target(size), addresses(upper, size), &[])
            .unwrap();
        let p = plan.prepare(A, &d).unwrap();
        let scratch = d.refs().scratch.unwrap();
        assert_eq!((scratch.va, scratch.bytes), (SINK, 148));
        let mut frame = [[0xa5; 4]; 13 * 7];
        for [gx, gy] in [
            [1, 3],
            [4, 1],
            [0, 4],
            [3, 4],
            [4, 4],
            [65535, 65535],
            [1, 1],
        ] {
            let before = frame;
            let (h, c) = run(&p, [gx, gy, 1]);
            assert_eq!(c[40..], d.job()[40..]);
            if word(&c, 16) == 0x20103 {
                assert_eq!(gx, 0);
                assert_eq!(p.completed(&h, &c), Ok(Completion::Zero));
                assert_eq!(frame, before);
                continue;
            }
            let (groups, local) = dimensions(&c);
            assert_eq!(groups, [gx.min(4), gy.min(4)]);
            assert_eq!(
                p.completed(&h, &c),
                Ok(Completion::Executed(Grid::new(groups, local).unwrap()))
            );
            let mut touched = BTreeSet::new();
            for y in 0..groups[1] * local[1] {
                for x in 0..groups[0] * local[0] {
                    let mut reads = 0;
                    let (va, color) = decode::with_source(
                        &c,
                        d.code(),
                        x,
                        y,
                        |address| {
                            reads += 1;
                            let offset = if x < 6 && y < 3 { y * 32 + x * 4 } else { 0 };
                            assert_eq!(address, src.gpu + u64::from(offset));
                            u32::from_le_bytes([81, 125, 210, 0])
                        },
                        |_, _| {},
                    );
                    assert_eq!(reads, usize::from(input.is_some()));
                    assert!(touched.insert(va));
                    if x < 13 && y < 7 {
                        assert_eq!(va, PIXELS + u64::from(y * 64 + x * 4));
                        frame[(13 * y + x) as usize] = color;
                    } else {
                        assert!((SINK..SINK + 148).contains(&va) && va.is_multiple_of(4));
                    }
                }
            }
            for (i, rgba) in frame.iter().enumerate() {
                let (x, y) = ((i % 13) as u32, (i / 13) as u32);
                let want = if x >= gx * 4 || y >= gy * 2 {
                    before[i]
                } else if input.is_some() && x < 6 && y < 3 {
                    [210, 125, 81, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(*rgba, want);
            }
        }
    }
}

#[test]
fn helper_controls_and_typed_template_must_match() {
    for (local, size) in [
        ([0, 1], [1; 2]),
        ([9, 8], [2; 2]),
        ([1, 1], [0, 1]),
        ([1, 1], [1, 4097]),
    ] {
        assert!(Plan::new(local, size).is_err());
    }
    let size = [13, 7];
    let plan = Plan::new([4, 2], size).unwrap();
    let g = plan.grid();
    let k = Kernel::new(&[Load(3)], [0; 4]).unwrap();
    let src = Target {
        gpu: 0x0e00_0000,
        ..target(size)
    };
    let d = k
        .prepare_with_source(g, Some(src), target(size), addresses(g, size), &[])
        .unwrap();
    assert!(Plan::new([4, 2], [14, 7]).unwrap().prepare(A, &d).is_err());
    assert!(Plan::new([4, 1], size).unwrap().prepare(A, &d).is_err());
    // The command and image source may share read-only bytes.
    assert!(
        plan.prepare(
            indirect::Addresses {
                arguments: src.gpu,
                ..A
            },
            &d
        )
        .is_ok()
    );
    for bad in [
        indirect::Addresses {
            consumer: JOB + 64,
            ..A
        },
        indirect::Addresses {
            consumer: u64::MAX,
            ..A
        },
        indirect::Addresses { arguments: 0, ..A },
        indirect::Addresses {
            arguments: 0xffff_fff8,
            ..A
        },
        indirect::Addresses {
            arguments: A.arguments - 1,
            ..A
        },
        indirect::Addresses {
            helper: A.helper + 1,
            ..A
        },
        indirect::Addresses {
            helper: src.gpu,
            ..A
        },
        indirect::Addresses {
            helper_code: src.gpu,
            ..A
        },
        indirect::Addresses {
            helper_code: A.helper,
            ..A
        },
        indirect::Addresses {
            helper_code: 0x04ff_fff0,
            ..A
        },
        indirect::Addresses {
            arguments: A.helper - 8,
            ..A
        },
        indirect::Addresses {
            arguments: A.helper_code,
            ..A
        },
    ] {
        assert!(plan.prepare(bad, &d).is_err(), "{bad:?}");
    }
    for va in [JOB, CODE, PIXELS - 64, SINK] {
        for bad in [
            indirect::Addresses { helper: va, ..A },
            indirect::Addresses {
                helper_code: va,
                ..A
            },
            indirect::Addresses {
                arguments: if va == PIXELS - 64 { PIXELS } else { va },
                ..A
            },
        ] {
            assert!(plan.prepare(bad, &d).is_err(), "{bad:?}");
        }
    }
}

#[test]
fn reject_mutated_templates_and_uncertain_retirement_even_for_null() {
    let size = [13, 7];
    let p = template(Plan::new([4, 2], size).unwrap(), size);
    let (helper, consumer) = (*p.helper(), *p.consumer());
    assert_eq!((word(&helper, 16), ptr(&helper, 24)), (0x10909, JOB));
    assert_eq!(
        (
            word(&consumer, 16),
            word(&consumer, 20),
            ptr(&consumer, 24),
            ptr(&consumer, 32)
        ),
        (0x20101, 1, 0, 0)
    );
    assert_eq!(
        (ptr(&helper, 320), ptr(&helper, 328)),
        (JOB + 16, A.arguments)
    );
    let mut code = kernel().unwrap().to_vec();
    assert_eq!(p.validate(&helper, &consumer, &code), Ok(&A));
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(p.validate(&helper, &consumer, &code).is_err());
        code[i] ^= 1;
    }
    let (h, zero) = run(&p, [0, 4, 1]);
    let (_, active) = run(&p, [4, 3, 1]);
    for i in 0..576 {
        let change = |mut j: [u8; 576]| {
            j[i] ^= 1;
            j
        };
        assert!(p.validate(&change(helper), &consumer, &code).is_err());
        assert!(p.validate(&helper, &change(consumer), &code).is_err());
        assert!(p.completed(&change(h), &zero).is_err());
        assert!(p.completed(&h, &change(zero)).is_err());
        if !(32..36).contains(&i) {
            assert!(p.completed(&h, &change(active)).is_err());
        }
    }
    for i in [32, 36] {
        for v in [0u32, 0x8000_0000, 0xffff_ffff] {
            let mut bad = active;
            bad[i..i + 4].copy_from_slice(&v.to_le_bytes());
            assert!(p.completed(&h, &bad).is_err());
        }
    }
    assert!(p.completed(&helper, &zero).is_err());
    assert!(p.completed(&h, &consumer).is_err());
    assert!(p.completed(&h[..575], &zero).is_err());
    assert!(p.completed(&h, &active[..575]).is_err());
}
