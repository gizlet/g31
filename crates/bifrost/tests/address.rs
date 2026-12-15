//! Decode raw v7 format-0 clauses independently of the assembler. The
//! simulated address space is test-only and records every memory message.
use g31_bifrost::{
    COMPUTE_BYTES, Dispatch1D, Error,
    address::Operation::{self, *},
};
use std::collections::BTreeMap;

const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const TABLE: u64 = 0x0400_0008;
const SRC: u64 = 0x0800_0004;
const DST: u64 = 0x1000_000c;
const FACTOR: u32 = 0xffff_fffd;
const BIAS: u32 = 0x8000_0019;

fn push(op: Operation, table: u64, src: u64, dst: u64) -> Vec<u8> {
    let args: &[u64] = match op {
        Publish => &[table, src, dst],
        Direct => &[src, dst],
        Indirect => &[table],
    };
    let mut out: Vec<_> = args.iter().flat_map(|a| a.to_le_bytes()).collect();
    if op != Publish {
        out.extend(FACTOR.to_le_bytes());
        out.extend(BIAS.to_le_bytes());
    }
    out
}
fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn address(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn grid(op: Operation) -> Dispatch1D {
    Dispatch1D::new(1, if op == Publish { 1 } else { 7 }).unwrap()
}

#[derive(Debug, PartialEq, Eq)]
enum Access {
    Read(u64, usize),
    Write(u64, usize),
}
use Access::*;

fn execute(code: &[u8], job: &[u8], x: u32, mem: &mut BTreeMap<u64, u32>) -> Vec<Access> {
    let (body, tail) = code.split_at(code.len() - 112);
    assert_eq!(tail, [0; 112]);
    assert_eq!(body.len() % 16, 0);
    let mut regs = [None; 64];
    regs[60] = Some(x);
    let mut messages = Vec::new();
    let mut next = 0;
    let mut pos = 0;
    while pos < body.len() {
        let bits = u128::from_le_bytes(body[pos..pos + 16].try_into().unwrap());
        pos += 16;
        let read = |i: u32, n: u32| ((bits >> i) & ((1u128 << n) - 1)) as u32;
        assert_eq!(read(3, 3), 1);
        let fau = read(8, 8);
        let constant = if read(6, 1) == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[pos], 0x70);
            let high = address(body, pos) >> 4;
            pos += 16;
            (high & !15) | u64::from(fau & 15)
        } else if fau == 0 {
            0
        } else {
            let pair = fau.checked_sub(128).unwrap();
            assert!(pair < word(job, 240) >> 15);
            address(job, 320 + pair as usize * 8)
        };
        let (mut a, mut b, mut mode) = (read(28, 5), read(33, 6), read(39, 4));
        if mode == 0 {
            mode = b >> 2;
            a = if b & 2 != 0 { 64 } else { a | (b & 1) << 5 };
            b = 64;
        }
        assert_eq!(read(16, 6), read(22, 6));
        let src = |selector: u32| match selector & 7 {
            0 => regs[a as usize].expect("uninitialized port 0"),
            1 => regs[b as usize].expect("uninitialized port 1"),
            3 => 0,
            4 => constant as u32,
            5 => (constant >> 32) as u32,
            _ => panic!("unsupported selector"),
        };
        let fma = read(43, 23);
        let add = read(66, 17) | (read(0, 3) << 17);
        let kind = read(118, 5);
        assert_eq!(kind, next);
        next = read(123, 5);
        let last = pos == body.len();
        assert_eq!(read(94, 3), if last { 0 } else { 3 });
        assert_eq!(read(99, 1), u32::from(!last));
        assert_eq!(read(100, 1), u32::from(kind == 6 && !last));
        assert_eq!(read(107, 8), u32::from(kind != 0 && !last));
        assert_eq!(read(115, 3), 0);
        if kind != 0 {
            assert_eq!((mode, fma), (8, 0x701963));
            let (message, count) = match add & !63 {
                0x60c40 => (5, 1),
                0x60e40 => (5, 2),
                0x62c40 => (6, 1),
                0x62e40 => (6, 2),
                _ => panic!("unknown global access {add:#x}"),
            };
            assert_eq!(kind, message);
            let stage = read(101, 6) as usize;
            let va = u64::from(src(add)) | u64::from(src(add >> 3)) << 32;
            let bytes = count * 4;
            assert_eq!(va % bytes as u64, 0);
            messages.push(if kind == 5 {
                Read(va, bytes)
            } else {
                Write(va, bytes)
            });
            for i in 0..count {
                let p = va + 4 * i as u64;
                if kind == 5 {
                    regs[stage + i] = Some(mem[&p])
                } else {
                    mem.insert(p, regs[stage + i].expect("uninitialized store"));
                }
            }
            continue;
        }
        let value = if fma == 0x701963 {
            assert_eq!(mode, 13);
            let left = src(add);
            let right = src(add >> 3);
            match add & !63 {
                0xbc600 => left.wrapping_add(right),
                0x7b280 => u32::from(left > right),
                _ => panic!("unknown ADD {add:#x}"),
            }
        } else {
            assert_eq!((mode, add), (9, 0x3d964));
            match fma {
                _ if fma & !7 == 0x701968 => src(fma),
                _ if fma & !63 == 0x73c0c0 => src(fma).wrapping_mul(src(fma >> 3)),
                _ if fma & !511 == 0x317000 => (src(fma) << (src(fma >> 6) & 31)) | src(fma >> 3),
                _ => panic!("unknown FMA {fma:#x}"),
            }
        };
        let dst = read(16, 6) as usize;
        assert!(dst < 16);
        regs[dst] = Some(value);
    }
    assert_eq!(next, 0);
    assert!(matches!(messages.last(), Some(Write(..))));
    messages
}

#[test]
fn jm_push_pairs_and_message_vectors_match_v7_layout() {
    for (op, bytes, preload, len) in [
        (Publish, 24, 0x19000, 256),
        (Direct, 24, 0x19000, 240),
        (Indirect, 16, 0x11000, 384),
    ] {
        let args = push(op, TABLE, SRC, DST);
        let b = op.job(JOB, CODE, grid(op), &args).unwrap();
        assert_eq!(op.push_bytes(), bytes);
        assert_eq!(op.code().len(), len);
        assert_eq!(word(&b, 16), 0x10109);
        assert_eq!(address(&b, 24), 0);
        assert_eq!(word(&b, 208), 0x2000);
        assert_eq!(word(&b, 240), preload);
        assert_eq!(address(&b, 112), JOB + 320);
        assert_eq!(address(&b, 120), JOB + 192);
        assert_eq!(address(&b, 176), JOB + 256);
        assert_eq!(address(&b, 192), CODE);
        assert_eq!(&b[320..320 + bytes], args);
        assert!(b[320 + bytes..].iter().all(|v| *v == 0));
        let local = if op == Publish { 1u32 } else { 7 };
        let shift = local.next_power_of_two().ilog2();
        assert_eq!(word(&b, 32), local - 1);
        assert_eq!(
            word(&b, 36),
            shift | shift << 5 | shift << 10 | shift << 16 | shift << 22 | shift << 28
        );
    }
    // Two naturally aligned stores (not a 16-byte-aligned vector store).
    let b = Publish.code();
    assert_eq!(
        &b[112..128],
        &0x31800818c000b9b380cb18440000804bu128.to_le_bytes()
    );
    assert_eq!(
        &b[128..144],
        &0x018000400000b9a380cb18404000804bu128.to_le_bytes()
    );
}

#[test]
fn publishing_self_references_never_reads_the_stored_pointers() {
    for (src, dst) in [
        (TABLE, DST),
        (SRC, TABLE + 4),
        (TABLE, TABLE),
        (TABLE + 12, TABLE + 8),
    ] {
        let job = Publish
            .job(JOB, CODE, grid(Publish), &push(Publish, TABLE, src, dst))
            .unwrap();
        let mut mem = BTreeMap::new();
        assert_eq!(
            execute(&Publish.code(), &job, 0, &mut mem),
            [Write(TABLE, 8), Write(TABLE + 8, 8)]
        );
        assert_eq!(
            mem,
            BTreeMap::from([
                (TABLE, src as u32),
                (TABLE + 4, 0),
                (TABLE + 8, dst as u32),
                (TABLE + 12, 0)
            ])
        );
    }
    for bad in [TABLE + 2, CODE, JOB + 64, 1 << 32] {
        assert!(
            Publish
                .job(JOB, CODE, grid(Publish), &push(Publish, TABLE, TABLE, bad))
                .is_err()
        );
    }
}

#[test]
fn publication_and_indirect_lanes_use_gpu_table_values() {
    let publication = Publish
        .job(JOB, CODE, grid(Publish), &push(Publish, TABLE, SRC, DST))
        .unwrap();
    let mut mem = BTreeMap::from([(TABLE - 4, 123), (TABLE + 16, 456)]);
    let writes = execute(&Publish.code(), &publication, 0, &mut mem);
    assert_eq!(writes, [Write(TABLE, 8), Write(TABLE + 8, 8)]);
    assert_eq!(
        (
            mem[&TABLE],
            mem[&(TABLE + 4)],
            mem[&(TABLE + 8)],
            mem[&(TABLE + 12)]
        ),
        (SRC as u32, 0, DST as u32, 0)
    );
    assert_eq!((mem[&(TABLE - 4)], mem[&(TABLE + 16)]), (123, 456));
    for local in [1, 2, 7, 17, 64] {
        let groups = 19;
        let n = groups * local;
        let grid = Dispatch1D::new(groups, local).unwrap();
        for op in [Direct, Indirect] {
            let b = op.job(JOB, CODE, grid, &push(op, TABLE, SRC, DST)).unwrap();
            let code = op.code();
            let shift = local.next_power_of_two().ilog2();
            assert_eq!(word(&b, 32), (local - 1) | ((groups - 1) << shift));
            for i in 0..n {
                mem.insert(SRC + u64::from(i) * 4, u32::MAX.wrapping_sub(537 * i));
            }
            mem.insert(DST - 4, 0x12345678);
            mem.insert(DST + 4 * u64::from(n), 0x90abcdef);
            for i in (0..n).rev() {
                let off = 4 * u64::from(i);
                let trace = execute(&code, &b, i, &mut mem);
                let mut expected = Vec::new();
                if op == Indirect {
                    expected.extend([Read(TABLE, 8), Read(TABLE + 8, 8)])
                }
                expected.extend([Read(SRC + off, 4), Write(DST + off, 4)]);
                assert_eq!(trace, expected);
                assert_eq!(
                    mem[&(DST + off)],
                    mem[&(SRC + off)].wrapping_mul(FACTOR).wrapping_add(BIAS)
                );
            }
            assert_eq!(
                (mem[&(DST - 4)], mem[&(DST + 4 * u64::from(n))]),
                (0x12345678, 0x90abcdef)
            );
        }
    }
}

#[test]
fn indirect_addition_preserves_high_words_and_carries_without_cpu_table_reads() {
    let b = Indirect
        .job(JOB, CODE, grid(Indirect), &push(Indirect, TABLE, 0, 0))
        .unwrap();
    // Addresses above 4 GiB are model-only probes of the effective address.
    // They cannot be supplied to a G31 dispatch as valid memory.
    for (src, dst) in [
        (0x1_ffff_fffc_u64, 0x2_ffff_fff8_u64),
        (SRC, SRC),
        (DST, SRC),
    ] {
        let mut mem = BTreeMap::from([
            (TABLE, src as u32),
            (TABLE + 4, (src >> 32) as u32),
            (TABLE + 8, dst as u32),
            (TABLE + 12, (dst >> 32) as u32),
            (src + 16, 0xfedc_ba98),
        ]);
        assert_eq!(
            execute(&Indirect.code(), &b, 4, &mut mem),
            [
                Read(TABLE, 8),
                Read(TABLE + 8, 8),
                Read(src + 16, 4),
                Write(dst + 16, 4)
            ]
        );
        assert_eq!(
            mem[&(dst + 16)],
            0xfedc_ba98u32.wrapping_mul(FACTOR).wrapping_add(BIAS)
        );
    }
}

#[test]
fn all_explicit_ranges_alignment_and_launch_constraints_fail_closed() {
    let end = 1u64 << 32;
    for op in [Direct, Publish, Indirect] {
        let grid = grid(op);
        let args = push(op, TABLE, SRC, DST);
        for n in 0..args.len() {
            assert_eq!(
                op.job(JOB, CODE, grid, &args[..n]),
                Err(Error::InvalidUniform)
            );
        }
        let mut long = args.clone();
        long.push(0);
        assert_eq!(op.job(JOB, CODE, grid, &long), Err(Error::InvalidUniform));
        for (job, code) in [
            (JOB + 32, CODE),
            (JOB, CODE + 8),
            (end - 64, CODE),
            (JOB, end - 16),
            (JOB, 0x03ff_fff0),
            (JOB, JOB + 64),
        ] {
            assert!(op.job(job, code, grid, &args).is_err());
        }
        let len = op.code().len() as u64;
        op.job(end - COMPUTE_BYTES as u64, CODE - len, grid, &args)
            .unwrap();
        let ranges: &[(usize, u64, u64)] = match op {
            Publish => &[(0, 16, 8), (8, 4, 4), (16, 4, 4)],
            Direct => &[(0, 28, 4), (8, 28, 4)],
            Indirect => &[(0, 16, 8)],
        };
        for &(off, size, align) in ranges {
            let mut data = args.clone();
            data[off..off + 8].copy_from_slice(&(end - size).to_le_bytes());
            op.job(JOB, CODE, grid, &data).unwrap();
            for bad in [
                0,
                JOB - 8,
                JOB + 64,
                CODE + 16,
                SRC + 1,
                end + SRC,
                end - size + align,
                u64::MAX - (align - 1),
            ] {
                data[off..off + 8].copy_from_slice(&bad.to_le_bytes());
                assert!(op.job(JOB, CODE, grid, &data).is_err(), "{op:?} {bad:#x}");
            }
        }
    }
    for (groups, local) in [(1, 2), (2, 1), (65535, 64)] {
        assert_eq!(
            Publish.job(
                JOB,
                CODE,
                Dispatch1D::new(groups, local).unwrap(),
                &push(Publish, TABLE, SRC, DST)
            ),
            Err(Error::InvalidExtent)
        );
    }
    let d = grid(Direct);
    for other in [SRC - 4, SRC + 24] {
        assert_eq!(
            Direct.job(JOB, CODE, d, &push(Direct, TABLE, SRC, other)),
            Err(Error::Overlap)
        );
    }
    let max = Dispatch1D::new(65535, 64).unwrap();
    let base = end - max.output_bytes();
    let job = Direct
        .job(JOB, CODE, max, &push(Direct, TABLE, base, base))
        .unwrap();
    let mut mem = BTreeMap::from([(end - 4, 9)]);
    assert_eq!(
        execute(&Direct.code(), &job, 65535 * 64 - 1, &mut mem),
        [Read(end - 4, 4), Write(end - 4, 4)]
    );
    assert_eq!(
        mem[&(end - 4)],
        9u32.wrapping_mul(FACTOR).wrapping_add(BIAS)
    );
}
