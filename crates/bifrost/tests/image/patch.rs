//! Raw little-endian v7 decoder for the indirect patcher. Reads only
//! the encoded helper, its executable and three command words. Only the
//! decoded STORE messages can change the consumer. The caller models JM
//! retirement separately.
fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn ptr(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

pub(super) fn execute(helper: &[u8], code: &[u8], args: [u32; 3], consumer: &mut [u8]) {
    assert_eq!(helper.len(), 576);
    assert_eq!(consumer.len(), 576);
    assert_eq!(word(helper, 16), 0x10909);
    assert_eq!(ptr(helper, 32), 0);
    assert_eq!(word(helper, 40), 3 << 26);
    assert_eq!(word(helper, 208), 2 << 12);
    let pairs = word(helper, 240) >> 15;
    assert_eq!(word(helper, 240), 9 << 15);
    let target = ptr(helper, 24);
    let input = ptr(helper, 328);
    assert_eq!(target + 16, ptr(helper, 320));
    assert_eq!(input % 4, 0);
    assert!(input + 12 <= 1 << 32);
    let mut regs = [None; 16];
    let mut loads = 0;
    let mut stores = 0;
    let mut next = 0;
    let (ops, tail) = code.strip_suffix(&[0; 112]).unwrap().as_chunks::<16>();
    assert!(tail.is_empty());
    for (i, op) in ops.iter().enumerate() {
        let [a, b, c, d] = std::array::from_fn(|j| word(op, j * 4));
        let fma = (b >> 11) | ((c & 3) << 21);
        let add = ((c >> 2) & 0x1ffff) | ((a & 7) << 17);
        assert_eq!(a & 0xf8, 0x48);
        let dst = (a >> 16) & 63;
        let mut p0 = a >> 28 | (b & 1) << 4;
        let mut p1 = (b >> 1) & 63;
        let mut p2 = (a >> 22) & 63;
        let mut mode = (b >> 7) & 15;
        if mode == 0 {
            mode = p1 >> 2;
            p0 = if p1 & 2 != 0 { 64 } else { p0 | (p1 & 1) << 5 };
            p1 = 64;
        } else {
            assert!(p0 < p1);
        }
        if mode != 3 {
            assert_eq!(p2, dst);
            p2 = 64;
        }
        let slot = (a >> 8) & 255;
        let read = |s: u32| match s & 7 {
            k @ 0..=2 => regs[[p0, p1, p2][k as usize] as usize].expect("uninitialized register"),
            3 => {
                assert_ne!(fma, 0x701963);
                0
            }
            k @ (4 | 5) => {
                assert!((128..128 + pairs).contains(&slot));
                word(
                    helper,
                    320 + 8 * (slot as usize - 128) + 4 * (k as usize & 1),
                )
            }
            _ => panic!("unexpected passthrough"),
        };
        let msg = (d >> 22) & 31;
        let stage = (d >> 5) & 63;
        let last = i + 1 == ops.len();
        assert_eq!(msg, next);
        next = d >> 27;
        let mut header = if last { 0u64 } else { 0x11800 };
        header |= (u64::from(msg) << 35) | (u64::from(next) << 40) | (u64::from(stage) << 18);
        if msg != 0 && !last {
            header |= 1 << 24 | u64::from(msg == 6) << 17;
        }
        assert_eq!(u64::from(c >> 19) | (u64::from(d) << 13), header);
        if msg != 0 {
            assert_eq!((mode, fma), (8, 0x701963));
            let va = u64::from(read(add)) | (u64::from(read(add >> 3)) << 32);
            let start = stage as usize;
            match (msg, add & !63) {
                (5, 0x60c40) => {
                    assert!(stores == 0 && loads < 3 && !last);
                    assert_eq!(va, input + loads as u64 * 4);
                    regs[start] = Some(args[loads]);
                    loads += 1;
                }
                (6, 0x62e40 | 0x62c40) => {
                    assert_eq!(loads, 3);
                    let words = if add & !63 == 0x62e40 { 2 } else { 1 };
                    assert_eq!(
                        (stores, words, last),
                        if last { (1, 1, true) } else { (0, 2, false) }
                    );
                    assert_eq!(va, target + if last { 16 } else { 32 });
                    assert_eq!(va % (words as u64 * 4), 0);
                    for n in 0..words {
                        let at = (va - target) as usize + n * 4;
                        consumer[at..at + 4]
                            .copy_from_slice(&regs[start + n].unwrap().to_le_bytes());
                    }
                    stores += 1;
                }
                _ => panic!("unexpected memory message {msg}/{add:#x}"),
            }
            continue;
        }
        assert_eq!(stage, 0);
        assert!(!last);
        let value = if fma == 0x701963 {
            assert_eq!(mode, 13);
            match add & !63 {
                0xbc600 => read(add).wrapping_add(read(add >> 3)),
                0xbd600 => read(add).wrapping_sub(read(add >> 3)),
                _ => panic!("unexpected ADD {add:#x}"),
            }
        } else {
            assert_eq!(add, 0x3d964);
            assert!(mode == 3 || mode == 9);
            assert_ne!(fma & 7, 2);
            if fma & !7 != 0x701fd0 && fma & !7 != 0x701968 {
                assert_ne!((fma >> 3) & 7, 2);
            }
            match fma {
                op if op & !7 == 0x701968 => read(op),
                op if op & !7 == 0x701fd0 => read(op).leading_zeros(),
                op if op & !4095 == 0x2e6000 => {
                    read(op >> if read(op) > read(op >> 3) { 6 } else { 9 })
                }
                op if op & !511 == 0x317000 => {
                    let count = read(op >> 6) & 255;
                    assert!(count < 32);
                    (read(op) << count) | read(op >> 3)
                }
                _ => panic!("unexpected FMA {fma:#x}"),
            }
        };
        regs[dst as usize] = Some(value);
    }
    assert_eq!((loads, stores, next), (3, 2, 0));
}
