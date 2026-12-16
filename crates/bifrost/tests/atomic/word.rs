use super::*;
use g31_bifrost::word::{IMAGE_OFFSET, OUTPUT_OFFSET, Program as Word};

const IMAGE: u64 = 0x0600_0000 + 64 + 32 + 2 * 4;
const STREAM: u64 = 0x0700_0040;

fn pointer(job: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(job[at..at + 8].try_into().unwrap())
}
fn messages(code: &[u8]) -> Vec<u8> {
    code.strip_suffix(&[0; 112])
        .unwrap()
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| c[14] >> 6 | (c[15] & 7) << 2)
        .filter(|&msg| msg != 0)
        .collect()
}

#[test]
fn image_atomic_updates_one_texel_and_writes_old_values_from_ssbo_index_zero() {
    let grid = Dispatch1D::new(9, 7).unwrap();
    for op in OPS {
        for save in [false, true] {
            let p = operation(op, save);
            let word = Word::Atomic(p);
            let output = if save { STREAM } else { 0 };
            for bound in [false, true] {
                let image = bound.then_some(IMAGE);
                let j = word.job(JOB, CODE, grid, output, image).unwrap();
                let code = word.code(bound);
                let shape: &[u8] = match (bound, save) {
                    (true, true) => &[7, 6],
                    (true, false) => &[7],
                    (false, true) => &[6],
                    (false, false) => &[],
                };
                assert_eq!(messages(&code), shape);
                assert_eq!(pointer(&j, OUTPUT_OFFSET), output);
                assert_eq!(pointer(&j, IMAGE_OFFSET), image.unwrap_or(0));
                assert_eq!(word.output_bytes(grid), if save { 63 * 4 } else { 0 });
                // Select (2,1) of a 6x3 mip with a 32-byte row pitch.
                let mut plane = [0xdead_beefu32; 64];
                let cell = 26;
                let mut values = [0xa55a_a55a; 16 + 63 + 17];
                for initial in [0x7fff_fffa, 0x1234_5678, u32::MAX] {
                    plane[cell] = initial;
                    let mut reference = initial;
                    for i in 0..63 {
                        let lane = i * 17 % 63;
                        let result =
                            decode::word(&j, &code, lane, image.map(|v| (v, &mut plane[cell])));
                        if save {
                            let (addr, old) = result.unwrap();
                            assert_eq!(addr, STREAM + 4 * u64::from(lane));
                            assert_eq!(old, if bound { reference } else { 0 });
                            values[((addr - (STREAM - 64)) / 4) as usize] = old;
                        } else {
                            assert!(result.is_none());
                        }
                        if bound {
                            reference = expected(p, reference);
                        }
                        assert_eq!(plane[cell], reference);
                    }
                    assert!(
                        plane
                            .iter()
                            .enumerate()
                            .all(|(n, v)| n == cell || *v == 0xdead_beef)
                    );
                    assert_eq!(values[..16], [0xa55a_a55a; 16]);
                    assert_eq!(values[16 + 63..], [0xa55a_a55a; 17]);
                }
            }
        }
    }
}

#[test]
fn readonly_load_is_a_real_nonmutating_read_and_add_zero_remains_an_atomic() {
    let grid = Dispatch1D::new(11, 5).unwrap();
    let atomic = Word::Atomic(Program {
        step: 0,
        ..operation(Add, true)
    });
    assert_eq!(messages(&atomic.code(true)), [7, 6]);
    assert_eq!(messages(&Word::Load.code(true)), [5, 6]);
    for p in [Word::Load, atomic] {
        for input in [None, Some(IMAGE)] {
            let j = p.job(JOB, CODE, grid, STREAM, input).unwrap();
            let code = p.code(input.is_some());
            for pattern in [0, 1, u32::MAX, 0x7f80_0001, 0x8000_1234] {
                let mut word = pattern;
                for x in 0..55 {
                    let result = decode::word(&j, &code, x, input.map(|va| (va, &mut word)));
                    assert_eq!(
                        result,
                        Some((
                            STREAM + 4 * u64::from(x),
                            if input.is_some() { pattern } else { 0 }
                        ))
                    );
                    assert_eq!(word, pattern);
                }
            }
        }
    }
}

#[test]
fn explicit_addresses_cover_only_the_source_word_and_active_stream() {
    let grid = Dispatch1D::new(65535, 64).unwrap();
    let output = (1u64 << 32) - grid.output_bytes();
    for p in [Word::Load, Word::Atomic(operation(CompSwap, true))] {
        let j = p.job(JOB, CODE, grid, output, Some(output - 4)).unwrap();
        let mut v = 19;
        assert_eq!(
            decode::word(
                &j,
                &p.code(true),
                65535 * 64 - 1,
                Some((output - 4, &mut v))
            ),
            Some((0xffff_fffc, 19))
        );
        for invalid in [
            0,
            IMAGE + 1,
            JOB,
            CODE,
            output,
            0xffff_fffc,
            1 << 32,
            u64::MAX,
        ] {
            assert!(
                p.job(JOB, CODE, grid, output, Some(invalid)).is_err(),
                "{invalid:#x}"
            );
        }
        for invalid in [0, output + 4, STREAM + 2, JOB, CODE] {
            assert!(p.job(JOB, CODE, grid, invalid, None).is_err());
        }
    }
    let drop = Word::Atomic(operation(Xor, false));
    assert!(drop.job(JOB, CODE, grid, STREAM, Some(IMAGE)).is_err());
    assert!(drop.job(JOB, CODE, grid, 0, Some(0xffff_fffc)).is_ok());
    for invalid in [0, JOB, CODE, IMAGE + 1] {
        assert!(drop.job(JOB, CODE, grid, 0, Some(invalid)).is_err());
    }
    let bad = Word::Atomic(Program {
        compare: 1,
        ..operation(Min, false)
    });
    assert_eq!(
        bad.job(JOB, CODE, grid, 0, None),
        Err(Error::InvalidUniform)
    );
}
