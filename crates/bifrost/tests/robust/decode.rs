//! Independent decoder for guarded one-tuple programs. All addresses,
//! message dependencies, atomic operands and the scalar test arithmetic
//! come from the actual code and FAU words. Other payload arithmetic is
//! left unknown, never used to infer whether a store has been redirected.
use std::collections::BTreeMap;
pub fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn pair(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

pub fn run(
    bin: &[u8],
    job: &[u8],
    x: u32,
    mut memory: Option<&mut BTreeMap<u64, u32>>,
) -> Vec<(u32, u64)> {
    assert_eq!(word(job, 240) & 4096, 4096);
    let (body, pad) = bin.split_at(bin.len() - 112);
    assert_eq!(pad, [0; 112]);
    let mut at = 0;
    let mut next = 0;
    let mut regs = [None; 64];
    regs[60] = Some(x);
    let mut trace = Vec::new();
    let mut pending = false;
    while at < body.len() {
        let [a, b, c, d] = std::array::from_fn(|i| word(body, at + 4 * i));
        at += 16;
        let fma = b >> 11 | (c & 3) << 21;
        let add = c >> 2 & 0x1ffff | (a & 7) << 17;
        let msg = d >> 22 & 31;
        assert_eq!(msg, next);
        next = d >> 27;
        let dst = (a >> 16 & 63) as usize;
        let z = (a >> 22 & 63) as usize;
        let (mut p, mut q, mut mode) = ((a >> 28) | (b & 1) << 4, b >> 1 & 63, b >> 7 & 15);
        if mode == 0 {
            mode = q >> 2;
            p = if q & 2 != 0 { 64 } else { p | (q & 1) << 5 };
            q = 64;
        }
        let fau = a >> 8 & 255;
        let u = if a & 64 == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[at], 0x70);
            let ec = pair(body, at) >> 4 & !15 | u64::from(fau & 15);
            at += 16;
            ec
        } else if fau >= 128 {
            assert!(fau - 128 < word(job, 240) >> 15);
            pair(job, 320 + 8 * (fau - 128) as usize)
        } else {
            0
        };
        let read = |s: u32| match s & 7 {
            0 => regs[p as usize],
            1 => regs[q as usize],
            2 => {
                assert_eq!(mode, 3);
                regs[z]
            }
            3 => Some(0),
            4 | 5 if fau == 1 => None,
            4 => Some(u as u32),
            5 => Some((u >> 32) as u32),
            _ => panic!(),
        };
        let end = at == body.len();
        assert_eq!(d >> 19 & 7, 0);
        if msg != 0 {
            assert_eq!(mode, 8);
            let va = u64::from(read(add).unwrap()) | u64::from(read(add >> 3).unwrap()) << 32;
            trace.push((msg, va));
            assert_eq!(d >> 11 & 255, u32::from(!end));
            let stage = (d >> 5 & 63) as usize;
            match msg {
                5 => {
                    assert_eq!(add & !63, 0x60c40);
                    regs[stage] = memory.as_ref().map(|m| m.get(&va).copied().unwrap_or(0));
                }
                6 => {
                    assert_eq!(add & !63, 0x62c40);
                    if let Some(m) = memory.as_mut() {
                        m.insert(va, regs[stage].unwrap());
                    }
                }
                7 => {
                    assert_eq!(add & !511, 0xd7400);
                    assert_eq!(fma & 511, add & 511);
                    pending = !end;
                    assert_eq!(fma & !511, if pending { 0x2f6400 } else { 0x2f4400 });
                    let inc = read(add >> 6).unwrap();
                    assert_eq!(inc, if pending { 0 } else { word(job, 336) });
                    if let Some(m) = memory.as_mut() {
                        let cell = m.entry(va).or_default();
                        if pending {
                            regs[stage] = Some(*cell);
                            regs[stage + 1] = Some(0);
                        }
                        *cell = cell.wrapping_add(inc);
                    }
                }
                _ => panic!(),
            }
            continue;
        }
        if pending {
            assert_eq!(fma & !63, 0x6ee480);
            pending = false;
        }
        let binop = |op| read(op).zip(read(op >> 3));
        regs[dst] = match mode {
            3 if fma & 0x7fe000 == 0x2e6000 => {
                let (a, b) = binop(fma).unwrap();
                let test = if fma & 4096 == 0 { a > b } else { a >= b };
                if test { read(fma >> 6) } else { read(fma >> 9) }
            }
            9 if fma & !511 == 0x319000 => binop(fma)
                .zip(read(fma >> 6))
                .map(|((v, m), n)| (v << n) & m),
            9 if fma & !511 == 0x317000 => binop(fma)
                .zip(read(fma >> 6))
                .map(|((v, m), n)| (v << n) | m),
            9 if fma & !7 == 0x701968 => read(fma),
            9 if fma & !63 == 0x73c0c0 => binop(fma).map(|(a, b)| a.wrapping_mul(b)),
            9 if fma & !63 == 0x6ee480 => binop(fma).map(|(a, b)| a.wrapping_add(b)),
            13 if add & !63 == 0xbc600 => binop(add).map(|(a, b)| a.wrapping_add(b)),
            13 if add & !63 == 0xbd600 => binop(add).map(|(a, b)| a.wrapping_sub(b)),
            _ => None,
        };
    }
    assert!(!pending);
    assert_eq!(next, 0);
    trace
}
