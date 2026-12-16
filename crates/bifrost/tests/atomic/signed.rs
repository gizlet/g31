use super::*;
use g31_bifrost::word::Program as Word;

// Decode the exact four-bit fields independently of the operation table.
fn check_opcodes(code: &[u8], opc: u32, keep: bool) {
    let mut count = (0, 0);
    for raw in code.strip_suffix(&[0; 112]).unwrap().as_chunks::<16>().0 {
        let tuple = u128::from_le_bytes(*raw);
        let fma = ((tuple >> 43) & 0x7f_ffff) as u32;
        let add = (((tuple >> 66) & 0x1ffff) | ((tuple & 7) << 17)) as u32;
        if (tuple >> 118) & 31 == 7 {
            assert_eq!(fma & 0x7fe000, if keep { 0x2f6000 } else { 0x2f4000 });
            assert_eq!((fma >> 9) & 15, opc);
            assert_eq!(add, 0xd7400 | fma & 511);
            assert_eq!((tuple >> 101) & 63, 2);
            assert_eq!((tuple >> 107) & 255, u128::from(keep));
            count.0 += 1;
        }
        if fma & 0x7ffc00 == 0x6ee400 {
            assert_eq!((fma >> 6) & 15, opc);
            count.1 += 1;
        }
    }
    assert_eq!(count, (1, usize::from(keep)));
}

#[test]
fn signed_and_unsigned_comparisons_have_distinct_issue_and_post_fields() {
    let grid = Dispatch1D::new(5, 13).unwrap();
    for (op, opc, want) in [
        (SignedMin, 8, -7),
        (SignedMax, 9, 3),
        (Min, 10, 3),
        (Max, 11, -7),
    ] {
        for keep in [true, false] {
            let p = Program {
                op,
                step: 3,
                compare: 0,
                return_values: keep,
            };
            let word = Word::Atomic(p);
            let ssbo = p.code();
            let image = word.code(true);
            check_opcodes(&ssbo, opc, keep);
            check_opcodes(&image, opc, keep);
            let direct = p.job(JOB, CODE, grid, BASE).unwrap();
            let stream = word
                .job(
                    JOB,
                    CODE,
                    grid,
                    if keep { BASE } else { 0 },
                    Some(0xffff_fffc),
                )
                .unwrap();
            let mut a = (-7i32) as u32;
            let mut b = a;
            // The old value is the previous shared word even if the
            // comparison leaves it unchanged. A second lane observes it.
            for x in [64, 0] {
                let before = a;
                let old_a = decode::invoke(&direct, &ssbo, x, &mut a);
                let old_b = decode::word(&stream, &image, x, Some((0xffff_fffc, &mut b)));
                let offset = 4 * u64::from(x);
                assert_eq!(old_a, keep.then_some((BASE + 4 + offset, before)));
                assert_eq!(old_b, keep.then_some((BASE + offset, before)));
                assert_eq!((a as i32, b as i32), (want, want));
            }
        }
    }
}

#[test]
fn extreme_and_non_float_exact_raw_operands_preserve_every_old_value() {
    let grid = Dispatch1D::new(3, 7).unwrap();
    let values = [
        i32::MIN,
        i32::MIN + 1,
        -16_777_217,
        -1,
        0,
        1,
        16_777_217,
        i32::MAX,
    ];
    for op in [SignedMin, SignedMax, Add, And, Or, Xor, Exchange, CompSwap] {
        for start in values {
            for step in values {
                let p = Program {
                    op,
                    step: step as u32,
                    compare: if op == CompSwap { start as u32 } else { 0 },
                    return_values: true,
                };
                let code = p.code();
                let direct = p.job(JOB, CODE, grid, BASE).unwrap();
                let word = Word::Atomic(p);
                let image = word.job(JOB, CODE, grid, BASE, Some(0xffff_fffc)).unwrap();
                let kernel = word.code(true);
                let mut a = start as u32;
                let mut b = a;
                for lane in [20, 1, 11] {
                    let old = a;
                    let want = match op {
                        SignedMin => (old as i32).min(step),
                        SignedMax => (old as i32).max(step),
                        Add => (old as i32).wrapping_add(step),
                        And => old as i32 & step,
                        Or => old as i32 | step,
                        Xor => old as i32 ^ step,
                        Exchange => step,
                        CompSwap if old as i32 == start => step,
                        CompSwap => old as i32,
                        Min | Max => unreachable!(),
                    };
                    assert_eq!(decode::invoke(&direct, &code, lane, &mut a).unwrap().1, old);
                    assert_eq!(
                        decode::word(&image, &kernel, lane, Some((0xffff_fffc, &mut b)))
                            .unwrap()
                            .1,
                        old
                    );
                    assert_eq!((a as i32, b as i32), (want, want));
                }
            }
        }
    }
}
