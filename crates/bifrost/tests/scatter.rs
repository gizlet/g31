//! Independently decode the actual JM record, v7 format-0 tuples and
//! format-12 constants. No generated shader is evaluated via its IR.
use g31_bifrost::{
    COMPUTE_BYTES, Error,
    scatter::{Launch, MAX_BYTES, MAX_NODES, MAX_PUSH_BYTES, MAX_STORES, Node::*, Program, Store},
};

const BASE: Launch<'static> = Launch {
    job: 0x2000000,
    code: 0x3000000,
    scratch: 0x4000040,
    storage: 0xffff_f000,
    push: &[],
};

fn store(word: u32, value: u32, guard: Option<u32>) -> Store {
    Store { word, value, guard }
}
fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn execute(p: &Program, a: Launch<'_>, data: &mut [u32]) -> Vec<u32> {
    let job = p.encode(a).unwrap();
    assert_eq!(word(&job, 16), 0x10109);
    assert_eq!(&job[20..40], &[0; 20]);
    assert_eq!(word(&job, 40), 3 << 26);
    assert_eq!(word(&job, 208), 2 << 12);
    let pairs = 2 + a.push.len().div_ceil(2);
    assert_eq!(word(&job, 240), (pairs as u32) << 15);
    assert_eq!(word(&job, 320), a.storage as u32);
    assert_eq!(word(&job, 328), a.scratch as u32);
    assert_eq!(data.len() * 4, p.required_bytes() as usize);
    let mut scratch = vec![None; p.scratch_bytes() as usize / 4];
    let mut regs = [None; 16];
    let mut writes = Vec::new();
    let mut loads = Vec::new();
    let mut expected = 0;
    let (quads, tail) = p.code().strip_suffix(&[0; 112]).unwrap().as_chunks::<16>();
    assert!(tail.is_empty());
    let mut iter = quads.iter().peekable();
    while let Some(q) = iter.next() {
        let v = u128::from_le_bytes(*q);
        let b = |i: u32, n: u32| ((v >> i) & ((1u128 << n) - 1)) as u32;
        let fau = b(8, 8) as usize;
        let pair = match q[0] & 0xf8 {
            8 => {
                assert_eq!(fau >> 4, 4);
                let c = u128::from_le_bytes(*iter.next().unwrap());
                assert_eq!(c & 255, 0x70);
                assert_eq!(c >> 68, 0);
                [((c >> 8) as u32) << 4 | (fau as u32 & 15), 0]
            }
            0x48 if fau == 0 => [0; 2],
            0x48 => {
                assert!((128..128 + pairs).contains(&fau));
                let lo = 320 + 8 * (fau - 128);
                [word(&job, lo), word(&job, lo + 4)]
            }
            _ => panic!("unexpected encoding"),
        };
        let (msg, last) = (b(118, 5), iter.peek().is_none());
        assert_eq!(msg, expected);
        expected = b(123, 5);
        if last {
            assert_eq!(msg, 6);
        }
        assert_eq!(b(94, 3), if last { 0 } else { 3 });
        assert_eq!(b(99, 1), u32::from(!last));
        assert_eq!(b(100, 1), u32::from(msg == 6 && !last));
        assert_eq!(b(107, 8), u32::from(msg != 0 && !last));
        assert_eq!(b(115, 3), 0);
        let mut mode = b(39, 4);
        let mut ports = [b(28, 5), b(33, 6), b(22, 6)];
        let dst = b(16, 6) as usize;
        if mode == 0 {
            mode = ports[1] >> 2;
            if ports[1] & 2 != 0 {
                ports[0] = 64;
            }
            ports[1] = 64;
        }
        if mode != 3 {
            assert_eq!(ports[2], dst as u32);
            ports[2] = 64;
        }
        let src = |n: u32| match n & 7 {
            k @ 0..=2 => regs[ports[k as usize] as usize].expect("undefined register"),
            3 => 0,
            4 => pair[0],
            5 => pair[1],
            _ => panic!("unexpected passthrough"),
        };
        let fma = b(43, 23);
        let add = b(66, 17) | (b(0, 3) << 17);
        if msg != 0 {
            assert_eq!((mode, fma), (8, 0x701963));
            assert_eq!(
                (msg, add),
                if msg == 5 { (5, 0x60c68) } else { (6, 0x62c68) }
            );
            let addr = u64::from(src(add)) | (u64::from(src(add >> 3)) << 32);
            assert!(addr.is_multiple_of(4));
            let reg = b(101, 6) as usize;
            if (a.storage..a.storage + u64::from(p.required_bytes())).contains(&addr) {
                let i = ((addr - a.storage) / 4) as usize;
                if msg == 5 {
                    regs[reg] = Some(data[i]);
                    loads.push(i as u32);
                } else {
                    data[i] = regs[reg].unwrap();
                    writes.push(i as u32);
                }
            } else {
                let i = (addr.checked_sub(a.scratch).unwrap() / 4) as usize;
                if msg == 5 {
                    regs[reg] = Some(scratch[i].expect("undefined scratch word"));
                } else {
                    scratch[i] = Some(regs[reg].unwrap());
                }
            }
        } else {
            regs[dst] = Some(match (mode, fma, add) {
                (9, n, 0x3d964) if n & !7 == 0x701968 => src(n),
                (13, 0x701963, 0xbc620) => src(add).checked_add(src(add >> 3)).unwrap(),
                (3 | 9, n, 0x3d964) if n & !4095 == 0x2e3000 => {
                    assert_ne!(n & 7, 2);
                    assert_ne!((n >> 3) & 7, 2);
                    if src(n) == src(n >> 3) {
                        src(n >> 6)
                    } else {
                        src(n >> 9)
                    }
                }
                _ => panic!("unexpected tuple {mode} {fma:x} {add:x}"),
            });
        }
    }
    assert_eq!(expected, 0);
    assert_eq!(loads, p.reads().collect::<Vec<_>>());
    writes
}

#[test]
fn all_word_patterns_and_unsigned_nonzero_are_bit_exact() {
    let nodes = [
        Read(2),
        Push(0),
        Equal(0, 1),
        Literal(0x0100_0003),
        Literal(0xffff_8000),
        Select(0, 3, 4),
        Literal(0x7f80_0123),
        Select(2, 6, 5),
        Read(7),
        Equal(8, 3),
        Push(15),
    ];
    let stores = [
        store(3, 5, None),
        store(5, 7, Some(0)),
        store(8, 2, Some(9)),
        store(13, 0, None),
        store(1023, 10, Some(1)),
    ];
    let p = Program::new(&nodes, &stores, 64, 4096).unwrap();
    assert_eq!(p.stores(), stores);
    let mut seed = 5u32;
    for i in 0..2048 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = [
            0,
            1,
            0x8000_0000,
            0x7f80_0001,
            0xffc0_0000,
            0xffff_ffff,
            0x0100_0003,
        ]
        .get(i / 4)
        .copied()
        .unwrap_or(seed);
        let y = if i & 1 == 0 { x } else { x ^ 1 };
        let mut push = [0x9999; 16];
        push[0] = y;
        push[15] = seed;
        let mut data = [0xcccc_cccc; 1024];
        data[2] = x;
        data[7] = if i & 2 == 0 { 0x0100_0003 } else { 0x0100_0004 };
        let mut expected = data;
        expected[3] = if x != 0 { 0x0100_0003 } else { 0xffff_8000 };
        let mut writes = vec![3];
        if x != 0 {
            expected[5] = if x == y { 0x7f80_0123 } else { expected[3] };
            writes.push(5);
        }
        if i & 2 == 0 {
            expected[8] = u32::from(x == y);
            writes.push(8);
        }
        expected[13] = x;
        writes.push(13);
        if y != 0 {
            expected[1023] = seed;
            writes.push(1023);
        }
        assert_eq!(
            execute(
                &p,
                Launch {
                    push: &push,
                    ..BASE
                },
                &mut data
            ),
            writes
        );
        assert_eq!(data, expected);
    }
}

#[test]
fn reject_aliases_bad_ssa_and_truncated_private_ranges() {
    let nodes = [Read(0), Push(0), Equal(0, 1)];
    let s = store(1, 2, Some(0));
    let make = |n: &[_], s: &[_]| Program::new(n, s, 4, 8);
    for bad in [
        Read(2),
        Read(u32::MAX),
        Push(1),
        Push(u32::MAX),
        Equal(0, 1),
        Select(0, 0, 1),
    ] {
        assert!(make(&[bad], &[store(1, 0, None)]).is_err());
    }
    assert!(make(&nodes, &[s, s]).is_err());
    for bad in [
        store(0, 1, None),
        store(1, 3, None),
        store(1, 2, Some(3)),
        store(2, 1, None),
    ] {
        assert!(make(&nodes, &[bad]).is_err());
    }
    assert!(make(&[], &[s]).is_err());
    assert!(make(&nodes, &[]).is_err());
    assert!(make(&[Literal(0); MAX_NODES + 1], &[s]).is_err());
    assert!(make(&nodes, &[s; MAX_STORES + 1]).is_err());
    for (push, bytes) in [
        (5, 8),
        (MAX_PUSH_BYTES + 4, 8),
        (4, 7),
        (4, 0),
        (4, MAX_BYTES + 4),
    ] {
        assert!(Program::new(&nodes, &[s], push, bytes).is_err());
    }
    let p = make(&nodes, &[s]).unwrap();
    let a = Launch {
        push: &[0xffff_ffff],
        ..BASE
    };
    let mut image = p.encode(a).unwrap();
    p.validate(a, &image).unwrap();
    for i in 0..COMPUTE_BYTES {
        image[i] ^= 1;
        assert_eq!(p.validate(a, &image), Err(Error::InvalidJob));
        image[i] ^= 1;
    }
    for scratch in [a.job, a.code, a.storage + 4, a.scratch + 1, 0xffff_fffc] {
        assert!(p.encode(Launch { scratch, ..a }).is_err());
    }
    assert!(
        p.encode(Launch {
            storage: 0xffff_fffc,
            ..a
        })
        .is_err()
    );
    assert!(
        p.encode(Launch {
            code: 0x03ff_fff0,
            ..a
        })
        .is_err()
    );
    assert!(p.encode(BASE).is_err());
}
