//! Single-lane v7 transfer interpreter. Its only inputs are the raw JM
//! job and executable bytes, global invocation X and the fetched word.
fn ptr(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
pub(super) fn invoke(job: &[u8], code: &[u8], lane: u32, input: u32) -> (u64, u64, u32) {
    assert_eq!(code.len(), 256);
    assert_eq!(u32_at(job, 240), 0x19000);
    let mut regs = [None; 64];
    regs[60] = Some(lane);
    let mut source = None;
    let mut select = false;
    let mut next = 0;
    let mut at = 0;
    loop {
        let raw = u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
        at += 16;
        let bits = |start: u32, n: u32| ((raw >> start) & ((1 << n) - 1)) as u32;
        assert_eq!(bits(3, 3), 1);
        let add = bits(66, 17) | (bits(0, 3) << 17);
        let fma = bits(43, 23);
        let dst = bits(16, 6) as usize;
        assert_eq!(dst, bits(22, 6) as usize);
        let (mut p0, mut p1, mut mode) = (bits(28, 5), bits(33, 6), bits(39, 4));
        if mode == 0 {
            mode = p1 >> 2;
            p0 = if p1 & 2 == 0 { p0 | (p1 & 1) << 5 } else { 64 };
            p1 = 64;
        } else {
            assert!(p0 < p1);
        }
        let fau = bits(8, 8);
        let pair = if bits(6, 1) == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(code[at], 0x70);
            let ext = u128::from_le_bytes(code[at..at + 16].try_into().unwrap());
            let value = ((ext >> 4) as u64) & !15 | u64::from(fau & 15);
            at += 16;
            Some(value)
        } else if fau != 0 {
            assert!((128..131).contains(&fau));
            Some(ptr(job, 320 + 8 * (fau - 128) as usize))
        } else {
            None
        };
        let read = |s: u32| match s & 7 {
            0 => regs[p0 as usize].unwrap(),
            1 => regs[p1 as usize].unwrap(),
            4 => pair.unwrap() as u32,
            5 => (pair.unwrap() >> 32) as u32,
            _ => panic!("invalid copy operand"),
        };
        let msg = bits(118, 5);
        assert_eq!(msg, next);
        next = bits(123, 5);
        let stage = bits(101, 6) as usize;
        let mut header = u128::from(msg) << 35 | u128::from(next) << 40 | (stage as u128) << 18;
        if msg != 6 {
            header |= 0x11800;
        }
        if msg == 5 || next == 5 || next == 6 {
            header |= 1 << 24;
        }
        assert_eq!(raw >> 83, header);
        if msg != 0 {
            assert_eq!((mode, stage, fma), (8, 3, 0x701963));
            let va = u64::from(read(add)) | (u64::from(read(add >> 3)) << 32);
            assert!(va <= 0xffff_fffc && va % 4 == 0);
            match (msg, add & !63) {
                (5, 0x60c40) => {
                    assert!(source.replace(va).is_none());
                    regs[stage] = Some(input);
                }
                (6, 0x62c40) => {
                    assert_eq!(next, 0);
                    assert_eq!(at, if select { 144 } else { 112 });
                    assert!(code[at..].iter().all(|&v| v == 0));
                    return (source.unwrap(), va, regs[stage].unwrap());
                }
                _ => panic!("unexpected copy message"),
            }
            continue;
        }
        assert_eq!(stage, 0);
        let result = if fma == 0x701963 {
            assert_eq!((mode, add & !63), (13, 0xbc600));
            read(add).wrapping_add(read(add >> 3))
        } else {
            assert_eq!((mode, add), (9, 0x3d964));
            match fma {
                n if n & !7 == 0x701968 => read(n),
                n if n & !63 == 0x73c0c0 => read(n).wrapping_mul(read(n >> 3)),
                n if n & !4095 == 0x2e7000 => {
                    assert!(!select && source.is_some());
                    assert_eq!((dst, next), (3, 6));
                    select = true;
                    read(n >> if read(n) >= read(n >> 3) { 6 } else { 9 })
                }
                _ => panic!("unexpected transfer FMA {fma:#x}"),
            }
        };
        regs[dst] = Some(result);
    }
}
