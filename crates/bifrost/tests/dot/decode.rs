//! ISA model for the v7 scalar dot programs. Read addresses and all
//! operands from the emitted job. Each STORE must reach the next field
//! of this invocation, in order, after its predecessor has retired.
use super::SENTINEL;

#[derive(Debug)]
enum Src {
    Reg(usize),
    Imm(u32),
    Uniform(usize),
}
#[derive(Debug)]
enum Op {
    Mov(Src),
    Xor(Src, Src),
    Shift(Src, Src),
    Extend(Src, u32, u32, bool),
    Mul(Src, Src),
    Add(Src, Src),
    SignedSat(Src, Src),
    UnsignedSat(Src, Src),
    Store(Src, Src, usize),
}
pub(super) struct Program(Vec<(usize, Op)>);
pub(super) fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
pub(super) fn pair(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
// Decode register ports, actual fields and dependencies independently.
pub(super) fn decode(body: &[u8], job: &[u8]) -> Program {
    let end = body.len() - 112;
    assert_eq!(body[end..], [0; 112]);
    let preload = word(job, 240);
    assert_eq!(preload & 0x7fff, 0x1000);
    let mut pos = 0;
    let mut next = 0;
    let mut program = Vec::new();
    while pos < end {
        let [a, b, c, d] = std::array::from_fn(|i| word(body, pos + 4 * i));
        pos += 16;
        assert_eq!(a & 0xb8, 8);
        let fma = b >> 11 | (c & 3) << 21;
        let add = (c >> 2) & 0x1ffff | (a & 7) << 17;
        let msg = d >> 22 & 31;
        assert_eq!(msg, next);
        next = d >> 27;
        let stage = (d >> 5 & 63) as usize;
        let dst = (a >> 16 & 63) as usize;
        assert_eq!(dst as u32, a >> 22 & 63);
        let (mut x, mut y, mut mode) = ((a >> 28) | (b & 1) << 4, b >> 1 & 63, b >> 7 & 15);
        if mode == 0 {
            mode = y >> 2;
            x = if y & 2 != 0 { 64 } else { x | (y & 1) << 5 };
            y = 64;
        }
        let fau = a >> 8 & 255;
        let ec = if a & 64 == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[pos], 0x70);
            let value = pair(body, pos) >> 4 & !15 | u64::from(fau & 15);
            pos += 16;
            Some(value)
        } else {
            None
        };
        let header = u64::from(c >> 19) | u64::from(d & 0x3fffff) << 13;
        assert_eq!(
            header,
            match (msg, pos == end) {
                (0, false) => 0x11800,
                (6, false) => 0x1031800 | (stage as u64) << 18,
                (6, true) => (stage as u64) << 18,
                _ => panic!(),
            }
        );
        let src = |selector: u32| match selector & 7 {
            0 => Src::Reg(x as usize),
            1 => Src::Reg(y as usize),
            3 => Src::Imm(0),
            4 | 5 => {
                let half = selector & 1;
                if let Some(v) = ec {
                    Src::Imm((v >> (32 * half)) as u32)
                } else {
                    assert!(fau >= 128 && fau - 128 < preload >> 15);
                    Src::Uniform((2 * (fau - 128) + half) as usize)
                }
            }
            _ => panic!(),
        };
        let op = match (mode, msg) {
            (8, 6) => {
                assert_eq!((fma, add & !63), (0x701963, 0x62c40));
                Op::Store(src(add), src(add >> 3), stage)
            }
            (9, 0) if add == 0x3d964 => match fma {
                0x70196c | 0x70196d => Op::Mov(src(fma)),
                op if op & !63 == 0x73c0c0 => Op::Mul(src(op), src(op >> 3)),
                op if op & !511 == 0x325000 => {
                    assert_eq!((op >> 6) & 7, 3);
                    Op::Xor(src(op), src(op >> 3))
                }
                op if op & !511 == 0x317000 => {
                    assert_eq!((op >> 3) & 7, 3);
                    Op::Shift(src(op), src(op >> 6))
                }
                op if op & !63 == 0x700b40 => Op::Extend(src(op), 8, op >> 4 & 3, op & 8 == 0),
                op if op & !31 == 0x700cc0 => Op::Extend(src(op), 16, op >> 4 & 1, op & 8 == 0),
                _ => panic!("bad FMA {fma:x}"),
            },
            (13, 0) if fma == 0x701963 => match add & !63 {
                0xbc600 => Op::Add(src(add), src(add >> 3)),
                0xbc700 => Op::SignedSat(src(add), src(add >> 3)),
                0xbc780 => Op::UnsignedSat(src(add), src(add >> 3)),
                _ => panic!("bad ADD {add:x}"),
            },
            _ => panic!(),
        };
        program.push((dst, op))
    }
    assert_eq!(next, 0);
    Program(program)
}
pub(super) fn run(program: &Program, job: &[u8], x: u32) -> [u32; 8] {
    let mut regs = [None; 64];
    regs[60] = Some(x);
    let mut result = [SENTINEL; 8];
    let mut count = 0;
    for (dst, op) in &program.0 {
        let read = |s: &Src| match *s {
            Src::Reg(r) => regs[r].unwrap(),
            Src::Imm(v) => v,
            Src::Uniform(w) => word(job, 320 + 4 * w),
        };
        use Op::*;
        regs[*dst] = Some(match op {
            Mov(s) => read(s),
            Xor(a, b) => read(a) ^ read(b),
            Shift(a, b) => read(a) << read(b),
            Extend(src, width, index, signed) => {
                let n = 32 - width;
                let top = read(src) << (n - index * width);
                if *signed {
                    ((top as i32) >> n) as u32
                } else {
                    top >> n
                }
            }
            Mul(a, b) => read(a).wrapping_mul(read(b)),
            Add(a, b) => read(a).wrapping_add(read(b)),
            SignedSat(a, b) => (read(a) as i32).saturating_add(read(b) as i32) as u32,
            UnsignedSat(a, b) => read(a).saturating_add(read(b)),
            Store(lo, hi, stage) => {
                let va = u64::from(read(lo)) | u64::from(read(hi)) << 32;
                assert_eq!(va, pair(job, 320) + 32 * u64::from(x) + 4 * count as u64);
                result[count] = regs[*stage].unwrap();
                count += 1;
                continue;
            }
        });
    }
    assert_eq!(count, 6);
    result
}
