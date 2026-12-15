use super::*;
use g31_bifrost::ballot::Operation::{Ballot, Packed};

const FULL: [Option<u32>; 4] = [Some(2), Some(0), Some(3), Some(1)];

#[test]
fn ballot_queries_cover_every_active_set_and_predicate() {
    for active in 1u32..16 {
        // Reverse the logical IDs in a short subgroup of the third group.
        // The first subgroup and every preceding group must stay untouched.
        let size = 4 + active.count_ones();
        let grid = Dispatch1D::new(3, size).unwrap();
        let mut ids = (4..size).rev();
        let local = std::array::from_fn(|i| (active & (1 << i) != 0).then(|| ids.next().unwrap()));
        let global = |i: usize| 2 * size + local[i].unwrap();
        let first = local.iter().position(Option::is_some).unwrap();
        for source in 0u32..4 {
            for predicate in 0u32..16 {
                let votes = active & predicate;
                let xor = (predicate | active << 4 | source << 8).wrapping_mul(0x97bd_0027);
                let op = Ballot { xor };
                let params = [source, predicate | 0xface_1230];
                let record = op.job(JOB, CODE, grid, DATA, params).unwrap();
                let mut mem = vec![GUARD; 2 + 32 * 3 * size as usize];
                execute_row(&op.code(), &record, 2, local, DATA - 4, &mut mem, (128, 19));
                let skip = 1 + 32 * (2 * size + 4) as usize;
                assert!(mem[..skip].iter().all(|&v| v == GUARD));
                assert_eq!(mem.last(), Some(&GUARD));
                for i in 0..4 {
                    if local[i].is_none() {
                        continue;
                    }
                    let at = 1 + 32 * global(i) as usize;
                    let r = &mem[at..at + 32];
                    assert_eq!(r[0], i as u32);
                    // Selecting an inactive source makes only the selected
                    // broadcast undefined. The first active lane still exists.
                    if local[source as usize].is_some() {
                        assert_eq!(r[1], global(source as usize) ^ xor);
                    }
                    assert_eq!(r[2], global(first) ^ xor);
                    assert_eq!(r[3..7], [votes, 0, 0, 0]);
                    assert_eq!(r[7..9], [votes >> i & 1, votes >> source & 1]);
                    let pop = |n| (0..n).filter(|j| votes & (1 << j) != 0).count() as u32;
                    assert_eq!(r[9..12], [pop(4), pop(i + 1), pop(i)]);
                    // An empty vote leaves both search results unspecified.
                    // The address, subsequent masks and all guards still count.
                    if votes != 0 {
                        assert_eq!(r[12], (0..4).find(|n| votes & (1 << n) != 0).unwrap());
                        assert_eq!(r[13], (0..4).rfind(|n| votes & (1 << n) != 0).unwrap());
                    }
                    let eq = 1u32 << i;
                    assert_eq!(r[14..19], [eq, eq - 1, 2 * eq - 1, 16 - eq, 16 - 2 * eq]);
                    assert_eq!(r[19..], [GUARD; 13]);
                }
            }
        }
    }
}

#[test]
fn packed_words_preserve_all_bits_across_lanes_and_workgroups() {
    for size in 1u32..=64 {
        let grid = Dispatch1D::new(65535, size).unwrap();
        let first = (size - 1) & !3;
        let mut ids = (first..size).rev();
        let mut local = [None; 4];
        for i in [2, 1, 3, 0] {
            local[i] = ids.next();
        }
        let group = 65534;
        let global = |i: usize| group * size + local[i].unwrap();
        let low = global(local.iter().position(Option::is_some).unwrap());
        let start = DATA + 64 * u64::from(group * size + first);
        for xor in [
            [0; 5],
            [u32::MAX; 5],
            // Preserve packed signed zero, NaN payloads and independent
            // low/high halves of a 64-bit value without FP conversion.
            [
                0xff00_807f,
                0x9876_ffff,
                0x8000_7e01,
                0x8000_0000,
                0x6000_0007,
            ]
            .map(|v| v ^ low),
            std::array::from_fn(|i| size.wrapping_mul(0x7fc0_00cd).rotate_left(7 * i as u32)),
        ] {
            let op = Packed { xor };
            let program = op.code();
            for source in 0..4 {
                let record = op.job(JOB, CODE, grid, DATA, [source, 0]).unwrap();
                let mut mem = vec![GUARD; 2 + (size - first) as usize * 16];
                execute_row(
                    &program,
                    &record,
                    group,
                    local,
                    start - 4,
                    &mut mem,
                    (64, 8),
                );
                for r in mem[1..].as_chunks::<16>().0 {
                    if local[source as usize].is_some() {
                        assert_eq!(r[..5], xor.map(|v| v ^ global(source as usize)));
                    }
                    assert_eq!(r[5..8], xor.map(|v| v ^ low)[..3]);
                    assert_eq!(r[8..], [GUARD; 8]);
                }
                assert_eq!(mem[0], GUARD);
                assert_eq!(mem.last(), Some(&GUARD));
            }
        }
    }
}

#[test]
fn operands_and_job_bytes_match_the_g31_register_contract() {
    let op = Ballot { xor: 0xabcd_0000 };
    let program = op.code();
    // Mesa 26.2.8. WMASK.subgroup4 fill zero and two CLPER_OLD.i32
    // encodings with different physical port orders for r2 and r10.
    for (quad, expected) in [
        (16, 0x00000008c0075c4380cb186830c30049_u128),
        (21, 0x30000008c007c30780cb1e8821450049),
        (24, 0x30000008c007c32380cb1e9441450049),
    ] {
        assert_eq!(program[16 * quad..16 * quad + 16], expected.to_le_bytes());
    }
    let grid = Dispatch1D::new(3, 7).unwrap();
    let r = op.job(JOB, CODE, grid, DATA, [2, u32::MAX]).unwrap();
    assert_eq!(word(&r, 32), 22);
    assert_eq!(word(&r, 36), 0x31450c63);
    assert_eq!(word(&r, 40), 5 << 26);
    assert_eq!(word(&r, 208), 0x2000);
    assert_eq!(word(&r, 240), 0x11000);
    assert_eq!(pair(&r, 320), DATA);
    assert_eq!(pair(&r, 328), 0xffff_ffff_0000_0002);
    assert!(r[336..].iter().all(|&v| v == 0));
}

#[test]
fn jobs_check_parameters_full_ssbo_span_and_prefetch_segment() {
    let one = Dispatch1D::new(1, 1).unwrap();
    let max = Dispatch1D::new(65535, 64).unwrap();
    let packed = Packed { xor: [0; 5] };
    assert_eq!(
        packed.job(JOB, CODE, one, DATA, [2, 1]),
        Err(Error::InvalidUniform)
    );
    for (op, bytes, stride, writes) in [(Ballot { xor: 0 }, 1456, 128, 19), (packed, 928, 64, 8)] {
        let program = op.code();
        assert_eq!(program.len() as u64, bytes);
        assert_eq!(op.stride(), stride);
        let base = (1u64 << 32) - 65535 * 64 * stride;
        let record = op.job(JOB, CODE, max, base, [2, 0]).unwrap();
        let mut mem = vec![GUARD; stride as usize];
        execute_row(
            &program,
            &record,
            65534,
            FULL.map(|x| x.map(|v| v + 60)),
            (1u64 << 32) - 4 * stride,
            &mut mem,
            (stride, writes),
        );
        for row in mem.chunks_exact(stride as usize / 4) {
            assert!(row[writes as usize..].iter().all(|&v| v == GUARD));
        }
        for lane in [4, 255, u32::MAX] {
            assert_eq!(
                op.job(JOB, CODE, one, DATA, [lane, 0]),
                Err(Error::InvalidUniform)
            );
        }
        assert_eq!(
            op.job(JOB, CODE, max, base + 4, [0; 2]),
            Err(Error::InvalidAddress)
        );
        assert_eq!(
            op.job(JOB, CODE, one, DATA + 2, [0; 2]),
            Err(Error::Misaligned)
        );
        assert!(op.job(JOB, CODE - bytes, one, DATA, [0; 2]).is_ok());
        assert_eq!(
            op.job(JOB, CODE - bytes + 16, one, DATA, [0; 2]),
            Err(Error::InvalidAddress)
        );
        for overlap in [
            JOB - stride + 4,
            JOB + 572,
            CODE - stride + 4,
            CODE + bytes - 4,
        ] {
            assert_eq!(op.job(JOB, CODE, one, overlap, [0; 2]), Err(Error::Overlap));
        }
    }
}

fn corrupt(edit: impl FnOnce(&mut [u8], &mut [u8])) {
    let op = Ballot { xor: 1 };
    let mut program = op.code();
    let mut record = op
        .job(JOB, CODE, Dispatch1D::new(1, 4).unwrap(), DATA, [2, 5])
        .unwrap();
    edit(&mut program, &mut record);
    execute_row(
        &program,
        &record,
        0,
        FULL,
        DATA,
        &mut [GUARD; 128],
        (128, 19),
    );
}

#[test]
#[should_panic(expected = "bad CLPER lane")]
fn model_catches_a_corrupted_uniform_source() {
    corrupt(|_, job| job[328] = 4);
}

#[test]
#[should_panic(expected = "expected a CLPER data register")]
fn model_catches_an_illegal_fau_broadcast_payload() {
    corrupt(|code, _| code[21 * 16 + 8] ^= 5 << 2);
}

#[test]
#[should_panic(expected = "unexpected flow or memory dependency")]
fn model_catches_a_missing_store_wait() {
    corrupt(|code, _| code[19 * 16 + 13] ^= 8);
}
