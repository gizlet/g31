//! Four-lane model for the subgroup compute program. Decode the actual
//! clauses and FAU operands. Physical lanes and local X are independent
//! inputs, so inactive lanes and regrouping mistakes are observable.
use g31_bifrost::{
    Dispatch1D, Error,
    subgroup::{SIZE, STRIDE, code, job},
};

#[path = "subgroup/ballot.rs"]
mod ballot;

const JOB: u64 = 0x0300_0000;
const CODE: u64 = 0x0400_0000;
const DATA: u64 = 0x0500_0004;
const GUARD: u32 = 0xa5a5_a5a5;

fn word(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
}
fn pair(b: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(b[offset..offset + 8].try_into().unwrap())
}

fn execute(
    program: &[u8],
    job: &[u8],
    group: u32,
    local: [Option<u32>; 4],
    start: u64,
    memory: &mut [u32],
) {
    execute_row(program, job, group, local, start, memory, (32, 5));
}

fn execute_row(
    program: &[u8],
    job: &[u8],
    group: u32,
    local: [Option<u32>; 4],
    start: u64,
    memory: &mut [u32],
    (stride, fields): (u64, u64),
) {
    let (body, padding) = program.split_at(program.len() - 112);
    assert_eq!(padding, [0; 112]);
    let preload = word(job, 240);
    assert_eq!(preload, if stride == 32 { 0x9080 } else { 0x11000 });
    let shift = word(job, 36) >> 10 & 63;
    assert_eq!(word(job, 36) >> 28, shift);
    let size = 1 + (word(job, 32) & ((1 << shift) - 1));
    assert!(group <= word(job, 32) >> shift);
    assert!(local.iter().flatten().all(|&x| x < size));
    let mut registers = [[None; 4]; 64];
    // Poison the unrelated high half of the XY preload.
    if preload & 128 != 0 {
        registers[55] = local.map(|v| v.map(|x| x | 0xbabe_0000));
    }
    registers[60] = local.map(|v| v.map(|x| group * size + x));
    let mut pos = 0;
    let mut next = 0;
    let mut stores = 0;
    while pos < body.len() {
        let [a, b, c, d] = std::array::from_fn(|i| word(body, pos + 4 * i));
        pos += 16;
        assert_eq!(a & 0xb8, 8);
        let fma = (b >> 11) | (c & 3) << 21;
        let add = (c >> 2) & 0x1ffff | (a & 7) << 17;
        let msg = d >> 22 & 31;
        assert_eq!(msg, next);
        next = d >> 27;
        let stage = ((d >> 5) & 63) as usize;
        let dst = ((a >> 16) & 63) as usize;
        assert_eq!(dst as u32, a >> 22 & 63);
        let (mut x, mut y, mut mode) = ((a >> 28) | (b & 1) << 4, b >> 1 & 63, b >> 7 & 15);
        if mode == 0 {
            mode = y >> 2;
            x = if y & 2 != 0 { 64 } else { x | (y & 1) << 5 };
            y = 64;
        }
        let fau = (a >> 8) & 255;
        let constant = if a & 0x40 == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[pos], 0x70);
            let ec0 = (pair(body, pos) >> 4) & !15 | u64::from(fau & 15);
            pos += 16;
            ec0
        } else {
            match fau {
                0 | 1 => 0,
                128 | 129 if fau - 128 < preload >> 15 => pair(job, 320 + (fau as usize - 128) * 8),
                _ => panic!("unexpected FAU {fau}"),
            }
        };
        let last = pos == body.len();
        // Flow, prefetch, staging barrier and scoreboard. The slot-zero
        // STORE must retire before the next field reuses a staged value.
        let h = u64::from(c >> 19) | u64::from(d & 0x3f_ffff) << 13;
        let expected = match (msg, last) {
            (0, false) => 0x11800,
            (6, false) => 0x103_1800 | (stage as u64) << 18,
            (6, true) => (stage as u64) << 18,
            _ => panic!("invalid message or end"),
        };
        assert_eq!(h, expected, "unexpected flow or memory dependency");
        let read = |lane: usize, s: u32| match s & 7 {
            0 => registers[x as usize][lane].unwrap(),
            1 => registers[y as usize][lane].unwrap(),
            3 => 0,
            4 if fau == 1 => lane as u32,
            4 => constant as u32,
            5 => (constant >> 32) as u32,
            _ => panic!("invalid source"),
        };
        if msg == 6 {
            assert_eq!((mode, fma, add & !63), (8, 0x701963, 0x62c40));
            for (lane, id) in registers[60].iter().enumerate() {
                if let Some(id) = id {
                    let va = u64::from(read(lane, add)) | u64::from(read(lane, add >> 3)) << 32;
                    assert_eq!(va, pair(job, 320) + u64::from(*id) * stride + stores * 4);
                    memory[((va - start) / 4) as usize] = registers[stage][lane].unwrap();
                }
            }
            stores += 1;
            continue;
        }
        let result = std::array::from_fn(|lane| {
            local[lane]?;
            let src = |sel| read(lane, sel);
            Some(match mode {
                9 if add == 0x3d964 => match fma {
                    0x70196b..=0x70196d => src(fma),
                    0x701fc0 => src(fma).reverse_bits(),
                    0x701fd0 => src(fma).leading_zeros(),
                    0x73c6d8 => src(fma).count_ones(),
                    op if op & !511 == 0x317000 => (src(op) << src(op >> 6)) | src(op >> 3),
                    op if op & !511 == 0x309000 => (src(op) >> src(op >> 6)) & src(op >> 3),
                    op if op & !511 == 0x319000 => (src(op) << src(op >> 6)) & src(op >> 3),
                    op if op & !511 == 0x325000 => (src(op) << src(op >> 6)) ^ src(op >> 3),
                    _ => panic!("unexpected FMA {fma:#x}"),
                },
                13 if fma == 0x701963 => match add & !63 {
                    0xbc600 => src(add).wrapping_add(src(add >> 3)),
                    0xbd600 => src(add).wrapping_sub(src(add >> 3)),
                    0x7b700 => 0u32.wrapping_sub(u32::from(src(add) == src(add >> 3))),
                    0x7b740 => 0u32.wrapping_sub(u32::from(src(add) != src(add >> 3))),
                    0x7b300 => u32::from(src(add) == src(add >> 3)),
                    0x3d700 if add & 56 == 16 => (0..4).fold(0, |bits, i| {
                        let set = local[i].is_some() && read(i, add) != 0;
                        bits | u32::from(set) << i
                    }),
                    0x3f0c0 => {
                        // Read the source lane from the same register-file
                        // snapshot for every destination. CLPER_OLD on G31
                        // cannot permute a constant or a passthrough source.
                        assert!(add & 7 < 2, "expected a CLPER data register");
                        let from = src(add >> 3) as usize;
                        assert!(from < 4, "bad CLPER lane");
                        if local[from].is_some() {
                            read(from, add)
                        } else {
                            0
                        }
                    }
                    _ => panic!("unexpected ADD {add:#x}"),
                },
                _ => panic!("bad register control"),
            })
        });
        registers[dst] = result;
    }
    assert_eq!((stores, next), (fields, 0));
}

#[test]
fn every_active_mask_elects_its_lowest_lane() {
    for mask in 1u32..16 {
        let count = mask.count_ones();
        let grid = Dispatch1D::new(1, count).unwrap();
        let record = job(JOB, CODE, grid, DATA).unwrap();
        let mut rows = vec![GUARD; 8 * count as usize];
        // Assign logical X in descending order so electing x==0 or using
        // x%4 as the physical lane would give observably wrong results.
        let mut next = (0..count).rev();
        let local = std::array::from_fn(|i| (mask & (1 << i) != 0).then(|| next.next().unwrap()));
        execute(&code(grid), &record, 0, local, DATA, &mut rows);
        for (i, x) in local.into_iter().enumerate() {
            if let Some(x) = x {
                let i = i as u32;
                let at = x as usize * 8;
                let vote = u32::from(i == mask.trailing_zeros());
                assert_eq!(rows[at..at + 5], [4, 1, 0, i, vote]);
                assert_eq!(rows[at + 5..at + 8], [GUARD; 3]);
            }
        }
    }
}

#[test]
fn each_workgroup_restarts_numbering_and_preserves_guard_words() {
    assert_eq!((SIZE, STRIDE), (4, 32));
    for size in 1u32..=64 {
        let grid = Dispatch1D::new(3, size).unwrap();
        let program = code(grid);
        assert_eq!(program, code(Dispatch1D::new(65535, size).unwrap()));
        let record = job(JOB, CODE, grid, DATA).unwrap();
        let mut rows = vec![GUARD; (3 * size * 8 + 2) as usize];
        let mut expected = rows.clone();
        for group in (0..3).rev() {
            for first in (0..size).step_by(4) {
                let lanes = std::array::from_fn(|i| {
                    let x = first + i as u32;
                    (x < size).then_some(x)
                });
                execute(&program, &record, group, lanes, DATA - 4, &mut rows);
            }
            for x in 0..size {
                let at = 1 + 8 * (group * size + x) as usize;
                expected[at..at + 5].copy_from_slice(&[
                    4,
                    size.div_ceil(4),
                    x / 4,
                    x % 4,
                    u32::from(x % 4 == 0),
                ]);
            }
        }
        assert_eq!(rows, expected, "local X = {size}");
    }
}

#[test]
fn vectors_match_v7_disassembly_and_corresponding_job() {
    let grid = Dispatch1D::new(3, 7).unwrap();
    let program = code(grid);
    assert_eq!(program.len(), 496);
    // Mesa 26.2.8 disassembly. r55 extraction with EC0, then lane_id.x,
    // WMASK.subgroup4 fill:0, BITREV, CLZ and ICMP.i32.eq.
    for (quad, expected) in [
        (11, 0x30000008c0076591848b004b70824f09_u128),
        (15, 0x30000008c007659380cb604c00820149),
        (19, 0x00000008c0075c4380cb186830c30049),
        (20, 0x00000008c007659380fe004830c30049),
        (21, 0x00000008c007659380fe804830c30049),
        (22, 0x30000008c006cc2380cb1e8620c3004b),
    ] {
        assert_eq!(program[16 * quad..16 * quad + 16], expected.to_le_bytes());
    }
    let record = job(JOB, CODE, grid, DATA).unwrap();
    assert_eq!(word(&record, 16), 0x10109);
    assert_eq!(word(&record, 32), 22);
    assert_eq!(word(&record, 36), 0x31450c63);
    assert_eq!(word(&record, 40), 5 << 26);
    assert_eq!(pair(&record, 112), JOB + 320);
    assert_eq!(pair(&record, 120), JOB + 192);
    assert_eq!(pair(&record, 176), JOB + 256);
    assert_eq!(pair(&record, 192), CODE);
    assert_eq!(word(&record, 208), 0x2000);
    assert_eq!(word(&record, 240), 0x9080);
    assert_eq!(pair(&record, 320), DATA);
    assert!(record[328..].iter().all(|&x| x == 0));
}

#[test]
fn full_record_span_and_code_segment_are_checked() {
    let grid = Dispatch1D::new(65535, 64).unwrap();
    let end = 1u64 << 32;
    let base = end - 65535 * 64 * 32;
    let record = job(JOB, CODE, grid, base).unwrap();
    let mut rows = [GUARD; 32];
    execute(
        &code(grid),
        &record,
        65534,
        [Some(60), Some(61), Some(62), Some(63)],
        end - 128,
        &mut rows,
    );
    assert_eq!(rows[24..], [4, 16, 15, 3, 0, GUARD, GUARD, GUARD]);
    assert_eq!(job(JOB, CODE, grid, base + 4), Err(Error::InvalidAddress));
    let one = Dispatch1D::new(1, 1).unwrap();
    assert_eq!(job(JOB, CODE, one, DATA + 2), Err(Error::Misaligned));
    for bad in [0, end, u64::MAX - 3] {
        assert!(job(JOB, CODE, one, bad).is_err());
    }
    for bad in [JOB - 28, JOB + 572, CODE - 28, CODE + 492] {
        assert_eq!(job(JOB, CODE, one, bad), Err(Error::Overlap));
    }
    assert_eq!(job(JOB, JOB + 560, one, DATA), Err(Error::Overlap));
    assert_eq!(job(JOB, CODE - 480, one, DATA), Err(Error::InvalidAddress));
    assert!(job(JOB, CODE - 496, one, DATA).is_ok());
}
