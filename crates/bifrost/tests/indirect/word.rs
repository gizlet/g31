use super::*;
use g31_bifrost::{
    atomic::{Operation::*, Program as Atomic},
    word::Program,
};

const IMAGE: u64 = 0x0900_0068;
fn add(save: bool) -> Program {
    Program::Atomic(Atomic {
        op: Add,
        step: 13,
        compare: 0,
        return_values: save,
    })
}
fn span(p: &Prepared) -> u64 {
    let refs = p
        .validate(p.helper(), p.consumer(), kernel().unwrap().code())
        .unwrap();
    assert_eq!(refs.sink_bytes, 0);
    assert!(refs.sink_refs.is_empty() && refs.wls.is_none());
    refs.output_bytes
}
fn reject(p: &Prepared, cmd: [u32; 3], empty: bool) {
    let (h, c) = execute(p, cmd);
    assert_eq!(word(&c, 16), 0x20103);
    assert_eq!(word(&c, 32), if empty { 0 } else { 1 << 23 });
    assert_eq!(word(&c, 36), 0);
    assert_eq!(
        p.completed(&h, &c),
        if empty {
            Ok(Completion::Zero)
        } else {
            Err(Error::InvalidExtent)
        }
    );
}

#[test]
fn signed_extrema_respect_coverage_and_reject_unsigned_replacements() {
    let grid = Dispatch1D::new(65535, 64).unwrap();
    for (op, alternate, value, step) in [
        (SignedMin, Min, 17, i32::MIN),
        (SignedMax, Max, -17, i32::MAX),
    ] {
        for save in [false, true] {
            let atomic = Atomic {
                op,
                step: step as u32,
                compare: 0,
                return_values: save,
            };
            let signed = Program::Atomic(atomic);
            let unsigned = Program::Atomic(Atomic {
                op: alternate,
                ..atomic
            });
            let bytes = signed.output_bytes(grid);
            let a = Addresses {
                output: if save { (1 << 32) - bytes } else { 0 },
                ..A
            };
            let plan = Plan::word(64, bytes, save).unwrap();
            for image in [Some(IMAGE), None] {
                let code = plan.word_code(signed, image.is_some()).unwrap();
                let p = plan.prepare_word(a, signed, image, &code).unwrap();
                assert_eq!(p.word_program(), Some((signed, image)));
                assert_eq!(span(&p), bytes);
                reject(&p, [0, 65535, 1], true);
                reject(&p, [65536, 1, 1], false);
                let (h, c) = execute(&p, [65535, 1, 1]);
                assert_eq!(p.completed(&h, &c), Ok(Completion::Executed(grid)));
                let mut texel = value as u32;
                for x in [65535 * 64 - 1, 0] {
                    let before = texel;
                    let write = consumer::word(&c, &code, x, image.map(|va| (va, &mut texel)));
                    assert_eq!(
                        write,
                        save.then_some((
                            a.output + 4 * u64::from(x),
                            if image.is_some() { before } else { 0 }
                        ))
                    );
                    assert_eq!(texel as i32, if image.is_some() { step } else { value });
                }
                if image.is_some() {
                    let other = unsigned.code(true);
                    assert!(plan.prepare_word(a, unsigned, image, &code).is_err());
                    // Swapping only ATOM_POST must fail as well.
                    for (i, (&x, &y)) in code.iter().zip(&other).enumerate() {
                        if x != y {
                            let mut broken = code.clone();
                            broken[i] = y;
                            assert!(plan.prepare_word(a, signed, image, &broken).is_err());
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn every_positive_group_is_executed_or_rejected_without_partial_side_effects() {
    for program in [add(false), add(true), Program::Load] {
        for image in [None, Some(IMAGE)] {
            let save = program.return_values();
            let a = Addresses {
                output: if save { A.output } else { 0 },
                ..A
            };
            let plan = Plan::word(7, if save { 63 * 4 + 3 } else { 0 }, save).unwrap();
            let code = plan.word_code(program, image.is_some()).unwrap();
            let p = plan.prepare_word(a, program, image, &code).unwrap();
            assert_eq!(span(&p), if save { 63 * 4 } else { 0 });
            assert_eq!(p.word_program(), Some((program, image)));
            assert_eq!(p.atomic_program(), None);
            assert_eq!(addr(p.consumer(), 320), a.output);
            assert_eq!(addr(p.consumer(), 328), image.unwrap_or(0));
            let mut texel = u32::MAX;
            let mut reference = texel;
            let mut stream = [0xaabb_ccdd; 63];
            for groups in [1, 9, 0, 3, 10, 0, 2] {
                let before = stream;
                let (h, c) = execute(&p, [groups, 1, 1]);
                assert_eq!(&c[40..], &p.consumer()[40..]);
                match p.completed(&h, &c) {
                    Ok(Completion::Zero) => assert_eq!(groups, 0),
                    Err(Error::InvalidExtent) => assert!(save && groups > 9),
                    Ok(Completion::Executed(grid)) => {
                        assert_eq!(grid.dimensions(), (groups, 7));
                        assert_eq!(consumer::dimensions(&c), (groups, 7));
                        assert!(!save || groups <= 9);
                        let mut normalized = c;
                        normalized[0] = 0;
                        normalized[18] = 1;
                        normalized[20] = 0;
                        assert_eq!(
                            normalized,
                            program
                                .job(a.consumer, a.consumer_code, grid, a.output, image)
                                .unwrap()
                        );
                        for x in (0..groups * 7).rev() {
                            let result =
                                consumer::word(&c, &code, x, image.map(|va| (va, &mut texel)));
                            if save {
                                let (va, old) = result.unwrap();
                                assert_eq!(va, a.output + 4 * u64::from(x));
                                assert_eq!(old, if image.is_some() { reference } else { 0 });
                                stream[x as usize] = old;
                            } else {
                                assert!(result.is_none());
                            }
                            if image.is_some() && program != Program::Load {
                                reference = reference.wrapping_add(13);
                            }
                            assert_eq!(texel, reference);
                        }
                    }
                    other => panic!("{other:?}"),
                }
                let touched = if save && groups <= 9 {
                    groups as usize * 7
                } else {
                    0
                };
                assert_eq!(stream[touched..], before[touched..]);
            }
            for bad in [[65536, 0, 1], [3, 2, 1], [0, 65536, 0], [0, 1, 2]] {
                reject(&p, bad, false);
            }
            for empty in [[65535, 0, 1], [0, 2, 1], [4, 65535, 0]] {
                reject(&p, empty, true);
            }
        }
    }
}
#[test]
fn zero_capacity_binds_neither_stream_nor_texel_and_only_accepts_null() {
    for program in [add(true), Program::Load] {
        for local in 1..=64 {
            for range in [0, 1, 4 * u64::from(local) - 1] {
                let plan = Plan::word(local, range, true).unwrap();
                let a = Addresses { output: 0, ..A };
                let code = plan.word_code(program, false).unwrap();
                let p = plan.prepare_word(a, program, None, &code).unwrap();
                assert_eq!(span(&p), 0);
                assert_eq!(addr(p.consumer(), 320), 0);
                assert_eq!(addr(p.consumer(), 328), 0);
                assert!(
                    code.as_chunks::<16>()
                        .0
                        .iter()
                        .all(|c| c[14] >> 6 == 0 && c[15] & 7 == 0)
                );
                reject(&p, [0, 2, 1], true);
                reject(&p, [4, 65535, 0], true);
                reject(&p, [1, 1, 1], false);
                reject(&p, [65535, 1, 1], false);
                assert!(plan.word_code(program, true).is_err());
                assert!(plan.prepare_word(A, program, None, &code).is_err());
                assert!(plan.prepare_word(a, program, Some(IMAGE), &code).is_err());
                assert!(
                    plan.prepare_word(a, program, None, &program.code(false))
                        .is_err()
                );
            }
        }
    }
}
#[test]
fn templates_cannot_alias_control_words_or_change_program_or_result_mode() {
    let p = add(true);
    let code = p.code(true);
    let plan = Plan::word(3, 50, true).unwrap();
    let ready = plan.prepare_word(A, p, Some(IMAGE), &code).unwrap();
    assert_eq!(span(&ready), 48);
    for bad in [
        A.arguments,
        A.arguments + 8,
        A.helper,
        A.helper_code,
        A.consumer,
        A.consumer_code,
        A.output,
        A.output + 48,
        IMAGE + 2,
        u64::MAX,
    ] {
        assert!(
            plan.prepare_word(A, p, Some(bad), &code).is_err(),
            "{bad:#x}"
        );
    }
    assert!(
        plan.prepare_word(Addresses { sink: SINK, ..A }, p, Some(IMAGE), &code)
            .is_err()
    );
    assert!(plan.prepare_word(A, p, None, &code).is_err());
    assert!(
        plan.prepare_word(A, Program::Load, Some(IMAGE), &code)
            .is_err()
    );
    assert!(plan.word_code(add(false), true).is_err());
    assert!(plan.prepare(A, ready.consumer(), &code).is_err());
    assert!(
        Plan::atomic(3, 50, true)
            .unwrap()
            .prepare_word(A, p, Some(IMAGE), &code)
            .is_err()
    );
    assert!(Plan::word(3, 4, false).is_err());
    assert!(Plan::word(0, 4, true).is_err());
    assert!(Plan::word(65, 4, true).is_err());
    assert!(Plan::word(3, 1 << 32, true).is_err());
    let mut forged = code.clone();
    for i in 0..code.len() {
        forged[i] ^= 1;
        assert!(plan.prepare_word(A, p, Some(IMAGE), &forged).is_err());
        forged[i] ^= 1;
    }
    let (h, c) = execute(&ready, [4, 1, 1]);
    for i in [0, 1, 4, 12, 16, 20, 24, 40, 240, 320, 328, 336, 340, 344] {
        let mut changed = c;
        changed[i] ^= 1;
        assert!(ready.completed(&h, &changed).is_err());
    }
    let drop = add(false);
    let a = Addresses { output: 0, ..A };
    let unlimited = Plan::word(64, 0, false).unwrap();
    let job = unlimited
        .prepare_word(a, drop, Some(IMAGE), &drop.code(true))
        .unwrap();
    let (h, c) = execute(&job, [65535, 1, 1]);
    assert_eq!(
        job.completed(&h, &c),
        Ok(Completion::Executed(Dispatch1D::new(65535, 64).unwrap()))
    );
}
