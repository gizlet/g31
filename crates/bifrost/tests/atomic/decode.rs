//! Independent single-tuple v7 interpreter. Each invocation is one
//! possible linearization point. Its shared word is supplied by the
//! caller, and only a decoded STORE can return an old-value write.
fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

pub(super) fn dimensions(job: &[u8]) -> (u32, u32) {
    assert_eq!(job.len(), 576);
    assert_eq!(u32_at(job, 16) & 0xff, 9);
    assert_eq!(u32_at(job, 208), 2 << 12);
    assert!(matches!(u32_at(job, 240) >> 15, 3..=5));
    assert_eq!(u32_at(job, 240) & 0x7fff, 1 << 12);
    let packed = u32_at(job, 32);
    let fields = u32_at(job, 36);
    let shift = fields & 31;
    let local = (packed & ((1 << shift) - 1)) + 1;
    let groups = (packed >> shift) + 1;
    assert!((1..=64).contains(&local) && (1..=65535).contains(&groups));
    assert_eq!(shift, local.next_power_of_two().ilog2());
    let end = shift + groups.next_power_of_two().ilog2();
    assert_eq!(
        fields,
        shift | shift << 5 | shift << 10 | end << 16 | end << 22 | shift << 28
    );
    assert_eq!(u32_at(job, 40), (local.ilog2() + 3) << 26);
    (groups, local)
}

fn fold(op: u32, a: u32, b: u32) -> u32 {
    match op {
        2 => a.wrapping_add(b),
        8 => (a as i32).min(b as i32) as u32,
        9 => (a as i32).max(b as i32) as u32,
        10 => a.min(b),
        11 => a.max(b),
        12 => a & b,
        13 => a | b,
        14 => a ^ b,
        _ => panic!("unsupported computational atomic {op}"),
    }
}

// Exercise the reduction semantics of both returned registers. A
// nontrivial partial prevents a missing POST from silently succeeding.
fn split(op: u32, old: u32) -> [u32; 2] {
    let partial = 0xa55a_3c81;
    match op {
        2 => [old.wrapping_sub(partial), partial],
        8 => [i32::MAX as u32, old],
        9 => [i32::MIN as u32, old],
        10 => [u32::MAX, old],
        11 => [0, old],
        12 => [old | partial, old | !partial],
        13 => [old & partial, old & !partial],
        14 => [old ^ partial, partial],
        _ => panic!("unsupported coalesced result"),
    }
}

pub(super) fn invoke(job: &[u8], code: &[u8], x: u32, word: &mut u32) -> Option<(u64, u32)> {
    assert!(matches!(u32_at(job, 240) >> 15, 3 | 5));
    let va = u64::from_le_bytes(job[320..328].try_into().unwrap());
    execute(job, code, x, Some((va, word)))
}

// Shared with the compiler and indirect tests. Supplying None forbids
// all image operations, even reads from an apparently safe address.
#[allow(dead_code, reason = "The SSBO-only test crates use invoke")]
pub(super) fn word(
    job: &[u8],
    code: &[u8],
    x: u32,
    image: Option<(u64, &mut u32)>,
) -> Option<(u64, u32)> {
    assert_eq!(u32_at(job, 240) >> 15, 4);
    execute(job, code, x, image)
}

fn execute(
    job: &[u8],
    code: &[u8],
    x: u32,
    mut image: Option<(u64, &mut u32)>,
) -> Option<(u64, u32)> {
    let (groups, local) = dimensions(job);
    assert!(x < groups * local);
    let base = u64::from_le_bytes(job[320..328].try_into().unwrap());
    assert_eq!(base % 4, 0);
    let pairs = u32_at(job, 240) >> 15;
    let at = if pairs == 4 { 328 } else { 320 };
    let address = u64::from_le_bytes(job[at..at + 8].try_into().unwrap());
    assert_eq!(address, image.as_ref().map_or(0, |s| s.0));
    let (body, tail) = code.strip_suffix(&[0; 112]).unwrap().as_chunks::<16>();
    assert!(tail.is_empty());
    let mut r = [None; 64];
    r[60] = Some(x);
    let mut access = None;
    let mut pending = None;
    let mut next = 0;
    let mut stored = None;
    for (i, bytes) in body.iter().enumerate() {
        let raw = u128::from_le_bytes(*bytes);
        let bits = |at: u32, n: u32| ((raw >> at) & ((1 << n) - 1)) as u32;
        assert_eq!(bits(3, 5), 9);
        let fma = bits(43, 23);
        let add = bits(66, 17) | (bits(0, 3) << 17);
        let dst = bits(16, 6) as usize;
        assert_eq!(bits(22, 6) as usize, dst);
        let (mut p0, mut p1, mut mode) = (bits(28, 5), bits(33, 6), bits(39, 4));
        if mode == 0 {
            mode = p1 >> 2;
            p0 = if p1 & 2 != 0 { 64 } else { p0 | (p1 & 1) << 5 };
            p1 = 64;
        } else {
            assert!(p0 < p1);
        }
        let read = |s: u32| match s & 7 {
            0 => r[p0 as usize].expect("uninitialized first operand"),
            1 => r[p1 as usize].expect("uninitialized second operand"),
            2 if mode == 3 => r[bits(22, 6) as usize].expect("uninitialized third operand"),
            3 => {
                assert_ne!(fma, 0x701963);
                0
            }
            k @ (4 | 5) => {
                let slot = bits(8, 8);
                assert!((128..128 + pairs).contains(&slot));
                u32_at(job, 320 + 8 * (slot as usize - 128) + 4 * (k as usize & 1))
            }
            _ => panic!("invalid selector"),
        };
        let last = i + 1 == body.len();
        let msg = bits(118, 5);
        assert_eq!(next, msg);
        next = bits(123, 5);
        let stage = bits(101, 6) as usize;
        let mut header = if last { 0u128 } else { 0x11800 };
        header |= (stage as u128) << 18 | u128::from(msg) << 35 | u128::from(next) << 40;
        if msg == 7 && !last {
            header |= 1 << 24 | 1 << 17;
        }
        if msg == 5 && !last {
            header |= 1 << 24;
        }
        assert_eq!(raw >> 83, header);
        let post = fma & !1023 == 0x6ee400;
        assert_eq!(post, pending.is_some());
        if msg != 0 {
            assert_eq!(mode, 8);
            let va = u64::from(read(add)) | u64::from(read(add >> 3)) << 32;
            assert!(va <= 0xffff_fffc && va.is_multiple_of(4));
            if msg == 6 {
                assert!(last && base != 0);
                assert_eq!((fma, add & !63), (0x701963, 0x62c40));
                let expected = if pairs == 5 && x >= u32_at(job, 352) {
                    let scratch = u64::from_le_bytes(job[344..352].try_into().unwrap());
                    scratch + 4 * u64::from(x - u32_at(job, 352))
                } else {
                    base + u64::from(pairs != 4) * 4 + 4 * u64::from(x)
                };
                assert_eq!(va, expected);
                stored = Some((va, r[stage].unwrap()));
                continue;
            }
            assert_eq!((stage, va), (2, address));
            assert!(access.replace(msg).is_none());
            let word = &mut *image.as_mut().expect("unexpected image operation").1;
            let old = *word;
            if msg == 5 {
                assert!(!last && pairs == 4 && next == 6);
                assert_eq!((fma, add & !63), (0x701963, 0x60c40));
                r[stage] = Some(old);
                continue;
            }
            assert_eq!(msg, 7);
            let arg = r[stage].unwrap();
            match add {
                n if n & !511 == 0xd7400 => {
                    assert_eq!(fma & 511, add & 511);
                    assert_eq!((p0, p1, (add >> 6) & 7), (0, 2, 1));
                    assert_eq!(fma & !8191, if last { 0x2f4000 } else { 0x2f6000 });
                    let op = (fma >> 9) & 15;
                    *word = fold(op, old, read(add >> 6));
                    if !last {
                        let [a, b] = split(op, old);
                        r[stage] = Some(a);
                        r[stage + 1] = Some(b);
                        pending = Some(op);
                    }
                }
                n if matches!(n & !63, 0x640c0 | 0x644c0) => {
                    assert_eq!(fma, 0x701963);
                    if n & !63 == 0x640c0 || old == r[stage + 1].unwrap() {
                        *word = arg;
                    }
                    r[stage] = Some(old);
                }
                _ => panic!("unknown atomic ADD slot {add:#x}"),
            }
            continue;
        }
        assert_eq!(stage, 0);
        assert!((!last || (pairs == 4 && image.is_none() && base == 0)) && dst < 16);
        r[dst] = Some(if fma == 0x701963 {
            assert_eq!(mode, 13);
            match add & !63 {
                0xbc600 => read(add).wrapping_add(read(add >> 3)),
                0xbd600 => read(add).wrapping_sub(read(add >> 3)),
                _ => panic!("unknown ADD slot {add:#x}"),
            }
        } else if fma & !4095 == 0x2e7000 {
            assert_eq!((mode, add), (3, 0x3d964));
            if read(fma) >= read(fma >> 3) {
                read(fma >> 6)
            } else {
                read(fma >> 9)
            }
        } else {
            assert_eq!((mode, add), (9, 0x3d964));
            match fma {
                n if n & !7 == 0x701968 => read(n),
                n if n & !511 == 0x317000 => (read(n) << (read(n >> 6) & 255)) | read(n >> 3),
                _ if post => {
                    let op = (fma >> 6) & 15;
                    assert_eq!(pending.take(), Some(op));
                    assert_eq!((p0, p1, fma & 63), (2, 3, 8));
                    fold(op, read(fma), read(fma >> 3))
                }
                _ => panic!("unknown FMA slot {fma:#x}"),
            }
        });
    }
    assert!(pending.is_none() && next == 0);
    if pairs != 4 {
        assert_eq!(access, Some(7));
    } else {
        assert_eq!(access.is_some(), image.is_some());
        assert_eq!(stored.is_some(), base != 0);
    }
    stored
}
