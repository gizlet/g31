// Independent v7 physical decoder. Read operand registers before
// updating either destination. The following register block names the
// two writers, while T0/T1 come from the previous instruction in order.
fn run_schedule(words: [[u8; 16]; 6], extra:Option<[u8;16]>,r: &mut [f32; 16], push: &[u32]) {
    let [a, b, d, e, g, h] = words.map(u128::from_le_bytes);
    assert_eq!(a >> 83, 0x11800);
    assert_eq!(
        [a & 248, b & 248, d & 255, e & 248, g & 192, h & 248],
        [0x28, 0x20, 0x01, 0x60, 0xc0, if extra.is_some(){0x18}else{0x58}]
    );
    assert_eq!(d >> 113 & 511, 0);
    // Independent bit-by-bit extraction, including both split tuples.
    let bits = |word: u128, from: usize, len: usize| word >> from & ((1u128 << len) - 1);
    let normal = |q: u128, hi: usize| bits(q, 8, 75) | bits(q, hi, 3) << 75;
    let split = |l, u, hi| bits(l, 83, 45) | bits(u, 83, 30) << 45 | bits(u, hi, 3) << 75;
    let ec = (bits(g, 113, 15) << 4 | bits(h, 83, 45) << 19) as u64;
    let mut banks=[ec,0,0];
    if let Some(payload)=extra{
        assert_eq!(payload[0],0x79);
        let packed=u128::from_le_bytes(payload);
        banks[1]=((packed>>8)as u64)<<4;
        banks[2]=((packed>>68)as u64)<<4;
        let m1=(banks[1]>>60).wrapping_sub(banks[2]>>60)&15;
        assert!(m1==0||m1>=8);
    }
    let tuples = [
        normal(a, 0),
        normal(b, 0),
        split(b, d, 125),
        normal(d, 122),
        normal(e, 0),
        split(e, g, 0),
        normal(g, 3),
        normal(h, 0),
    ];
    let mut previous = [None; 2];
    for (lane, &q) in tuples.iter().enumerate() {
        let fma = (q >> 35 & 0x7fffff) as u32;
        let add = (q >> 58) as u32;
        let read = |s: u32, t: Option<f32>| match s & 7 {
            0 => r[(q >> 20 & 31) as usize],
            1 => r[(q >> 25 & 63) as usize],
            2 => r[(q >> 14 & 63) as usize],
            4 | 5 if (0x40..0x70).contains(&(q&255)) => {
                let selector=((q>>4)&15)as usize-4;
                assert!(selector==0||extra.is_some());
                let pair = banks[selector] | (q & 15) as u64;
                f32::from_bits((pair >> (32 * (s & 1))) as u32)
            }
            3 => t.unwrap(),
            4 | 5 => f32::from_bits(push[2 * (q as u8 - 128) as usize + (s as usize & 1)]),
            k @ (6 | 7) => previous[(k - 6) as usize].unwrap(),
            _ => panic!("unexpected selector"),
        };
        let f = if fma == 0x701963 {
            None
        } else {
            let (x, y) = (read(fma, None), read(fma >> 3, None));
            Some(match fma & !63 {
                0x2c0000 => x + y,
                0x2c0100 => x - y,
                0x400c0 => x.mul_add(y, -0.),
                _ => {
                    assert_eq!(fma & !0x201ff, 0);
                    x.mul_add(
                        if fma & 0x20000 == 0 { y } else { -y },
                        read(fma >> 6, None),
                    )
                }
            })
        };
        let z = if add == 0x3d964 {
            None
        } else {
            let x = read(add, f);
            Some(match add & !7 {
                0x3e828 => x.round_ties_even(),
                0x67a80 | 0x67a88 => {
                    assert_ne!(add & 7, 3);
                    let a = f64::from(x.to_bits() & 63) * std::f64::consts::PI / 32.;
                    if add & 8 == 0 {
                        a.sin() as f32
                    } else {
                        a.cos() as f32
                    }
                }
                _ => {
                    let y = read(add >> 3, f);
                    match add & !63 {
                        0x20000 => x + y,
                        0x20100 => x - y,
                        _ => panic!("unexpected ADD"),
                    }
                }
            })
        };
        previous = [f, z];
        let w = tuples[(lane + 1) % 8];
        let ctrl = if w >> 31 & 15 == 0 {
            w >> 27 & 15
        } else {
            w >> 31 & 15
        };
        let (p2, p3) = ((w >> 14 & 63) as usize, (w >> 8 & 63) as usize);
        match (ctrl, lane == 7) {
            (1, false) | (9, true) => {
                assert_eq!(p2, p3);
                r[p3] = f.unwrap()
            }
            (5, false) | (13, true) => {
                assert_eq!(p2, p3);
                r[p3] = z.unwrap()
            }
            (15, false) => {
                assert_ne!(p2, p3);
                r[p2] = f.unwrap();
                r[p3] = z.unwrap()
            }
            (11, false) | (4, false) => assert_eq!(p2, p3),
            (3, _) => r[p3] = f.unwrap(),
            (6, _) => r[p3] = z.unwrap(),
            _ => panic!("invalid writer {ctrl} in lane {lane}"),
        }
    }
}
