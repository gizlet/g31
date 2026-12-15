//! Independent decode of v7 single-tuple compute clauses. This checks
//! addresses, operands, scoreboard ordering and post-processing, not
//! the device-wide cache maintenance between separate JS1 submissions.
use g31_bifrost::{
    COMPUTE_BYTES, Dispatch1D, Error,
    visibility::Step::{self, *},
};

const JOB: u64 = 0x0300_0000;
const CODE: u64 = 0x0400_0000;
const DATA: u64 = 0x0500_0004;
const STEPS: [Step; 4] = [Payload, Release, Acquire, Observe];

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn pair(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Debug, PartialEq, Eq)]
enum Message {
    Load(u64),
    Store(u64, u32),
    Atomic(u64, u32, bool),
    Post,
}

fn execute(code: &[u8], job: &[u8], id: u32, base: u64, mem: &mut [u32]) -> Vec<Message> {
    let (body, tail) = code.split_at(code.len() - 112);
    assert_eq!(tail, [0; 112]);
    let mut r = [None; 64];
    r[60] = Some(id);
    let mut at = 0;
    let mut trace = Vec::new();
    let mut next = 0;
    let mut pending_post = false;
    while at < body.len() {
        let [a, b, c, d] = std::array::from_fn(|i| word(body, at + 4 * i));
        at += 16;
        let fma = (b >> 11) | (c & 3) << 21;
        let add = (c >> 2) & 0x1ffff | (a & 7) << 17;
        let msg = (d >> 22) & 31;
        assert_eq!(next, msg);
        next = d >> 27;
        let stage = ((d >> 5) & 63) as usize;
        let dst = ((a >> 16) & 63) as usize;
        let (mut x, mut y, mut mode) = ((a >> 28) | (b & 1) << 4, (b >> 1) & 63, (b >> 7) & 15);
        if mode == 0 {
            mode = y >> 2;
            x = if y & 2 != 0 { 64 } else { x | (y & 1) << 5 };
            y = 64;
        }
        assert_eq!(dst as u32, (a >> 22) & 63);
        let fau = (a >> 8) & 255;
        let u = if a & 64 == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[at], 0x70);
            let value = (pair(body, at) >> 4) & !15 | u64::from(fau & 15);
            at += 16;
            value
        } else if fau >= 128 {
            assert!(fau - 128 < word(job, 240) >> 15);
            pair(job, 320 + 8 * (fau - 128) as usize)
        } else {
            assert_eq!(fau, 0);
            0
        };
        let src = |selector: u32| match selector & 7 {
            0 => r[x as usize].expect("empty port 0"),
            1 => r[y as usize].expect("empty port 1"),
            3 => 0,
            4 => u as u32,
            5 => (u >> 32) as u32,
            _ => panic!("unexpected selector"),
        };
        let end = at == body.len();
        assert_eq!((c >> 30) & 3 | ((d & 1) << 2), if end { 0 } else { 3 });
        assert_eq!((d >> 3) & 1, u32::from(!end));
        assert_eq!((d >> 19) & 7, 0);
        assert_eq!((d >> 11) & 255, u32::from(msg != 0 && !end));
        assert_eq!((d >> 4) & 1, u32::from(msg == 7 && !end));
        let post = fma & !63 == 0x6ee480;
        assert_eq!(post, pending_post);
        pending_post = false;
        if msg != 0 {
            assert_eq!(mode, 8);
            let va = u64::from(src(add)) | u64::from(src(add >> 3)) << 32;
            let delta = va.checked_sub(base).unwrap();
            assert_eq!(delta % 4, 0);
            let cell = &mut mem[(delta / 4) as usize];
            match (msg, add & !63) {
                (5, 0x60c40) => {
                    assert_eq!(fma, 0x701963);
                    r[stage] = Some(*cell);
                    trace.push(Message::Load(va));
                }
                (6, 0x62c40) => {
                    assert_eq!(fma, 0x701963);
                    *cell = r[stage].unwrap();
                    trace.push(Message::Store(va, *cell));
                }
                (7, _) => {
                    assert_eq!(add & !511, 0xd7400);
                    assert!(matches!(fma & !511, 0x2f4400 | 0x2f6400));
                    assert_eq!(fma & 511, add & 511);
                    assert_eq!((add >> 6) & 7, 1);
                    assert_eq!(stage, y as usize);
                    let returns = fma & !511 == 0x2f6400;
                    assert_eq!(end, !returns);
                    let increment = src(add >> 6);
                    let old = *cell;
                    *cell = old.wrapping_add(increment);
                    trace.push(Message::Atomic(va, increment, returns));
                    if returns {
                        // Model an additive coalesced pair using a nonzero
                        // partial so reading either register alone fails.
                        let partial = 0x8b12_cfa3;
                        r[stage] = Some(old.wrapping_sub(partial));
                        r[stage + 1] = Some(partial);
                        pending_post = true;
                    }
                }
                _ => panic!("bad message {msg} opcode {add:#x}"),
            }
            continue;
        }
        assert!(dst < 16);
        r[dst] = Some(if fma == 0x701963 {
            assert_eq!((mode, add & !63), (13, 0xbc600));
            src(add).wrapping_add(src(add >> 3))
        } else {
            assert_eq!((mode, add), (9, 0x3d964));
            match fma {
                _ if fma & !511 == 0x317000 => (src(fma) << (src(fma >> 6) & 31)) | src(fma >> 3),
                _ if fma & !63 == 0x73c0c0 => src(fma).wrapping_mul(src(fma >> 3)),
                _ if fma & !7 == 0x701968 => src(fma),
                _ if post => {
                    assert_eq!((x, y, fma & 63), (2, 3, 8));
                    trace.push(Message::Post);
                    src(fma).wrapping_add(src(fma >> 3))
                }
                _ => panic!("unknown FMA {fma:#x}"),
            }
        });
    }
    assert_eq!(next, 0);
    assert!(!pending_post);
    trace
}

#[test]
fn paired_atomic_encoding_and_post_have_distinct_register_effects() {
    // Mesa 26.2.8 v7 ATOM_C.i32.aadd and ATOM_C_RETURN.i32.aadd
    // share ATOM_CX but only the returning form feeds ATOM_POST.
    let release = Release.code();
    let acquire = Acquire.code();
    assert_eq!(
        &release[96..112],
        &0x01c000400005d1a17a2344040000804eu128.to_le_bytes()
    );
    assert_eq!(
        &acquire[128..144],
        &0x01c00858c005d1a17b2344040000804eu128.to_le_bytes()
    );
    assert_eq!(
        &acquire[144..160],
        &0x30000008c00765937724448621040049u128.to_le_bytes()
    );
    for (step, length) in [
        (Payload, 208),
        (Release, 224),
        (Acquire, 288),
        (Observe, 224),
    ] {
        let grid = Dispatch1D::new(19, 7).unwrap();
        let p = step.job(JOB, CODE, grid, DATA, [3, 17, u32::MAX]).unwrap();
        assert_eq!(step.code().len(), length);
        assert_eq!(word(&p, 16), 0x10109);
        assert_eq!(word(&p, 32), 6 | (18 << 3));
        assert_eq!(
            word(&p, 36),
            3 | 3 << 5 | 3 << 10 | 8 << 16 | 8 << 22 | 3 << 28
        );
        assert_eq!(word(&p, 40), 5 << 26);
        assert_eq!(pair(&p, 112), JOB + 320);
        assert_eq!(pair(&p, 120), JOB + 192);
        assert_eq!(pair(&p, 176), JOB + 256);
        assert_eq!(pair(&p, 192), CODE);
        assert_eq!(word(&p, 208), 2 << 12);
        assert_eq!(word(&p, 240), 0x19000);
        assert_eq!(pair(&p, 320), DATA);
        assert_eq!(
            (word(&p, 328), word(&p, 332), word(&p, 336)),
            (3, 17, u32::MAX)
        );
        assert!(p[340..].iter().all(|&v| v == 0));
    }
}

#[test]
fn payload_release_acquire_and_observe_touch_only_their_own_words() {
    use Message::*;
    for (groups, local, ticket) in [
        (1, 1, 0),
        (19, 7, 1),
        (13, 31, 0x8000_0003),
        (23, 64, u32::MAX),
    ] {
        let params = [0xffff_ffd7, 0x823f_7a61, ticket];
        let n = groups * local;
        let grid = Dispatch1D::new(groups, local).unwrap();
        let mut mem = vec![0xa5a5_a5a5; (4 * n + 2) as usize];
        for i in 0..n {
            mem[2 + 4 * i as usize] = u32::MAX.wrapping_sub(i * 13);
        }
        for step in STEPS {
            let job = step.job(JOB, CODE, grid, DATA, params).unwrap();
            let code = step.code();
            for x in (0..n).rev() {
                let row = DATA + u64::from(x) * 16;
                let data = x.wrapping_mul(params[0]).wrapping_add(params[1]);
                let flag = u32::MAX.wrapping_sub(13 * x).wrapping_add(ticket);
                let trace = execute(&code, &job, x, DATA - 4, &mut mem);
                let expected = match step {
                    Payload => vec![Store(row, data)],
                    Release => vec![Atomic(row + 4, ticket, false)],
                    Acquire => vec![Atomic(row + 4, 0, true), Post, Store(row + 12, flag)],
                    Observe => vec![Load(row), Store(row + 8, data)],
                };
                assert_eq!(trace, expected);
                if step == Observe {
                    assert_eq!(
                        mem[1 + 4 * x as usize..5 + 4 * x as usize],
                        [data, flag, data, flag]
                    );
                }
            }
        }
        assert_eq!(mem[0], 0xa5a5_a5a5);
        assert_eq!(mem.last(), Some(&0xa5a5_a5a5));
    }
}

#[test]
fn full_record_bounds_cover_the_last_lane_and_both_control_objects() {
    let grid = Dispatch1D::new(65535, 64).unwrap();
    let len = 65535u64 * 64 * 16;
    let base = (1u64 << 32) - len;
    let tail = (1u64 << 32) - 16;
    let mut row = [0, 17, 0, 0];
    for step in STEPS {
        let job = step.job(JOB, CODE, grid, base, [0, 71, 55]).unwrap();
        execute(&step.code(), &job, 65535 * 64 - 1, tail, &mut row);
        assert_eq!(
            step.job(JOB, CODE, grid, base + 4, [0; 3]),
            Err(Error::InvalidAddress)
        );
        assert_eq!(
            step.job(JOB, CODE, grid, base + 2, [0; 3]),
            Err(Error::Misaligned)
        );
        for bad in [0, 1u64 << 32, u64::MAX - 3] {
            assert!(step.job(JOB, CODE, grid, bad, [0; 3]).is_err());
        }
        let small = Dispatch1D::new(1, 1).unwrap();
        for addr in [
            JOB - 4,
            JOB + COMPUTE_BYTES as u64 - 4,
            CODE - 4,
            CODE + step.code().len() as u64 - 4,
        ] {
            assert_eq!(
                step.job(JOB, CODE, small, addr, [0; 3]),
                Err(Error::Overlap)
            );
        }
        assert!(step.job(JOB, CODE - 16, small, DATA, [0; 3]).is_err());
        assert!(step.job(JOB + 32, CODE, small, DATA, [0; 3]).is_err());
        assert!(step.job(JOB, JOB + 64, small, DATA, [0; 3]).is_err());
    }
    assert_eq!(row, [71, 72, 71, 72]);
}
