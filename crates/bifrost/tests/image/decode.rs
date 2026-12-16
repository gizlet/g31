//! Independent decode of the JM invocation descriptor and v7 scalar
//! tuples. The evaluator only sees raw job bytes, code and a global XY.
pub(super) fn word(job: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(job[at..at + 4].try_into().unwrap())
}
pub(super) fn ptr(job: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(job[at..at + 8].try_into().unwrap())
}

pub(super) fn dimensions(job: &[u8]) -> ([u32; 2], [u32; 2]) {
    let values = u64::from(word(job, 32));
    let shifts = word(job, 36);
    let positions = [
        0,
        shifts & 31,
        shifts >> 5 & 31,
        shifts >> 10 & 63,
        shifts >> 16 & 63,
        shifts >> 22 & 63,
        32,
    ];
    assert_eq!(shifts >> 28, positions[3]);
    let [lx, ly, lz, gx, gy, gz] = std::array::from_fn(|i| {
        let width = positions[i + 1] - positions[i];
        let n = (values >> positions[i] & ((1u64 << width) - 1)) as u32 + 1;
        if i < 5 {
            assert_eq!(width, n.next_power_of_two().ilog2());
        }
        n
    });
    assert_eq!((gz, lz), (1, 1));
    let split = (lx.ilog2() + 1) + (ly.ilog2() + 1) + 1;
    assert_eq!(word(job, 40), split << 26);
    assert_eq!(word(job, 240) & 0x7fff, 0x3000);
    ([gx, gy], [lx, ly])
}

pub(super) fn invoke(job: &[u8], code: &[u8], x: u32, y: u32) -> (u64, [u8; 4]) {
    with_source(
        job,
        code,
        x,
        y,
        |_| panic!("unexpected image read"),
        |_, _| {},
    )
}

pub(super) fn with_source(
    job: &[u8],
    code: &[u8],
    x: u32,
    y: u32,
    mut load: impl FnMut(u64) -> u32,
    mut write: impl FnMut(usize, u32),
) -> (u64, [u8; 4]) {
    let pairs = word(job, 240) >> 15 & 127;
    assert!((8..=32).contains(&pairs));
    let mut regs = [None; 64];
    regs[60] = Some(x);
    regs[61] = Some(y);
    let (ops, tail) = code.split_at(code.len() - 112);
    assert_eq!(tail, [0; 112]);
    assert!(ops.len().is_multiple_of(16));
    let mut expect_load = false;
    for (i, op) in ops.as_chunks::<16>().0.iter().enumerate() {
        let raw = u128::from_le_bytes(*op);
        let bits = |at: u32, n: u32| ((raw >> at) & ((1u128 << n) - 1)) as u32;
        assert_eq!(bits(3, 5), 9);
        let add = bits(66, 17) | (bits(0, 3) << 17);
        let fma = bits(43, 23);
        let fau = bits(8, 8);
        let dst = bits(16, 6) as usize;
        let ctrl = bits(39, 4);
        let ports = [bits(28, 5), bits(33, 6), bits(22, 6)];
        let mode = if ctrl == 0 { ports[1] >> 2 } else { ctrl };
        let read = |select: u32| match select & 7 {
            0 => {
                assert!(ctrl != 0 || ports[1] & 2 == 0);
                let high = if ctrl == 0 { (ports[1] & 1) << 5 } else { 0 };
                regs[(ports[0] | high) as usize].unwrap()
            }
            1 => {
                assert!(ctrl != 0 && ports[0] < ports[1]);
                regs[ports[1] as usize].unwrap()
            }
            2 => {
                assert_eq!(mode, 3);
                regs[ports[2] as usize].unwrap()
            }
            3 => 0,
            lane @ (4 | 5) => {
                let index = fau.checked_sub(128).unwrap();
                assert!(index < pairs);
                word(job, 320 + 8 * index as usize + 4 * (lane as usize & 1))
            }
            _ => panic!("invalid short-clause source"),
        };
        let float = |s| f32::from_bits(read(s));
        if expect_load {
            assert_eq!((fma, add), (0x701963, 0x60c68));
            assert_eq!(raw >> 83, 0x11800 | 3 << 18 | 1 << 24 | 5u128 << 35);
            let address = u64::from(read(add)) | (u64::from(read(add >> 3)) << 32);
            regs[bits(101, 6) as usize] = Some(load(address));
            expect_load = false;
            continue;
        }
        if i + 1 == ops.len() / 16 {
            assert_eq!((fma, add), (0x701963, 0x62c68));
            assert_eq!(raw >> 83, 6u128 << 35);
            let value = regs[bits(101, 6) as usize].unwrap();
            return (
                u64::from(read(add)) | (u64::from(read(add >> 3)) << 32),
                value.to_le_bytes(),
            );
        }
        expect_load = bits(123, 5) == 5;
        let header = if expect_load {
            0x11800 | 1 << 24 | 5u128 << 40
        } else if i + 2 == ops.len() / 16 {
            0x11800 | 1 << 24 | 6u128 << 40
        } else {
            0x11800
        };
        assert_eq!(raw >> 83, header);
        assert!(dst < 16);
        let value = if fma == 0x701963 {
            assert_eq!(mode, 13);
            match add {
                0x3cbc8 => (read(add) as f32).to_bits(),
                0x3c988 => {
                    let n = float(add);
                    assert!((0.0..=255.0).contains(&n));
                    n.round_ties_even() as u32
                }
                v if v & !63 == 0xbc600 => read(v).wrapping_add(read(v >> 3)),
                v if v & !63 == 0xbd600 => read(v).wrapping_sub(read(v >> 3)),
                v if v & !63 == 0 => float(v).max(float(v >> 3)).to_bits(),
                v if v & !63 == 0x10000 => float(v).min(float(v >> 3)).to_bits(),
                _ => panic!("unexpected ADD {add:x}"),
            }
        } else {
            assert_eq!(add, 0x3d964);
            assert!(matches!(mode, 3 | 9));
            match fma {
                v if v & !7 == 0x701968 => read(v),
                v if v & !511 == 0x317000 => (read(v) << (read(v >> 6) & 255)) | read(v >> 3),
                v if v & !511 == 0x307000 => (read(v) >> (read(v >> 6) & 255)) | read(v >> 3),
                v if v & !511 == 0x309000 => (read(v) >> (read(v >> 6) & 255)) & read(v >> 3),
                v if v & !4095 == 0x2e7000 => {
                    if read(v) >= read(v >> 3) {
                        read(v >> 6)
                    } else {
                        read(v >> 9)
                    }
                }
                v if v & !63 == 0x73c0c0 => read(v).wrapping_mul(read(v >> 3)),
                v if v & !63 == 0x2c0000 => (float(v) + float(v >> 3)).to_bits(),
                v if v & !63 == 0x2c0100 => (float(v) - float(v >> 3)).to_bits(),
                v if v & !63 == 0x0400c0 => (float(v) * float(v >> 3)).to_bits(),
                v if v & !511 == 0 => float(v).mul_add(float(v >> 3), float(v >> 6)).to_bits(),
                _ => panic!("unexpected FMA {fma:x}"),
            }
        };
        write(dst, value);
        regs[dst] = Some(value);
    }
    panic!("missing terminal STORE")
}
