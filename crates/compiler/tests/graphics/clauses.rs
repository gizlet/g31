// Interpret the actual graphics clauses using an independent split into
// four physical dwords. Emulate only the scalar ALU. I/O messages capture
// their staging vector, without pretending to rasterize or interpolate.
pub(super) fn model(code: &[u8], push: &[u32], input: [f32; 4]) -> [Option<[f32; 4]>; 2] {
    let [a, b, _, _] = model_all(code, push, [input, [f32::NAN; 4], [f32::NAN; 4]]);
    [a, b]
}

pub(super) fn model_all(code: &[u8], push: &[u32], inputs: [[f32; 4]; 3]) -> [Option<[f32; 4]>; 4] {
    let (out, _) = model_outputs(code, push, inputs);
    out[..4].try_into().unwrap()
}

pub(super) fn model_outputs(
    code: &[u8],
    push: &[u32],
    inputs: [[f32; 4]; 3],
) -> ([Option<[f32; 4]>; 8], Option<f32>) {
    model_exports(code, push, inputs, |_, _| {})
}

pub(super) fn model_exports<const N: usize>(
    code: &[u8],
    push: &[u32],
    inputs: [[f32; 4]; N],
    blend: impl FnMut(usize, [f32; 4]),
) -> ([Option<[f32; 4]>; 8], Option<f32>) {
    model_sample(code, push, inputs, blend, |s, t| [s, t, 0.75, 0.5])
}

pub(super) fn model_sample<const N: usize>(
    code: &[u8],
    push: &[u32],
    inputs: [[f32; 4]; N],
    blend: impl FnMut(usize, [f32; 4]),
    mut sample: impl FnMut(f32, f32) -> [f32; 4],
) -> ([Option<[f32; 4]>; 8], Option<f32>) {
    model_samples(code, push, inputs, blend, |unit, u, v| {
        assert_eq!(unit, 0);
        sample(u, v)
    })
}

pub(super) fn model_samples<const N: usize>(
    code: &[u8],
    push: &[u32],
    inputs: [[f32; 4]; N],
    mut blend: impl FnMut(usize, [f32; 4]),
    mut sample: impl FnMut(usize, f32, f32) -> [f32; 4],
) -> ([Option<[f32; 4]>; 8], Option<f32>) {
    let mut coverage = None;
    let mut r = [f32::NAN; 16];
    let mut addr = None;
    let mut output = [None; 8];
    let mut discarded = false;
    let mut next = None;
    let mut quads = code.as_chunks::<16>().0.iter().enumerate();
    while let Some((i, clause)) = quads.next() {
        let [a, b, c, d] = std::array::from_fn(|n| {
            u32::from_le_bytes(clause[n * 4..n * 4 + 4].try_into().unwrap())
        });
        let fma = (b >> 11) | ((c & 3) << 21);
        let add = (c >> 2) & 0x1ffff | (a & 7) << 17;
        let msg = (d >> 22) & 31;
        if a & 0xf8 == 0x28 {
            assert_eq!(msg, 0);
            assert_eq!(next.unwrap_or(0), 0);
            let (_, b) = quads.next().unwrap();
            let (_, c) = quads.next().unwrap();
            let (_, d) = quads.next().unwrap();
            let (_, e) = quads.next().unwrap();
            let (_, f) = quads.next().unwrap();
            let extra = (f[0] & 64 == 0).then(|| *quads.next().unwrap().1);
            run_schedule([*clause, *b, *c, *d, *e, *f], extra, &mut r, push);
            next = Some(0);
            continue;
        }
        let ec0 = if a & 0xf8 == 0x08 {
            // Independently reconstruct both FAU halves from format 12.
            let (_, q) = quads.next().unwrap();
            assert_eq!((msg, (a >> 12) & 15), (0, 4));
            if add != 0x3d964 {
                assert_eq!(add & !63, 0x20000);
                assert_eq!(fma & !63, 0x0400c0);
                assert!(matches!((fma & 7, fma >> 3 & 7), (4, 0..=1) | (0..=1, 4)));
                assert!(matches!((add & 7, add >> 3 & 7), (3, 0..=1) | (0..=1, 3)));
            }
            assert_eq!(q[0], 0x70);
            assert_eq!(q[8] >> 4, 0);
            assert_eq!(q[9..15], [0; 6]);
            assert_eq!(q[15], q[8] << 4);
            let word = |at| u32::from_le_bytes(q[at..at + 4].try_into().unwrap());
            let lo = (word(1) << 4) | ((a >> 8) & 15);
            let hi = (word(4) >> 4) | (u32::from(q[8]) << 28);
            if add != 0x3d964 {
                assert_eq!(hi, 0);
            }
            Some([lo, hi])
        } else {
            assert_eq!(a & 0xf8, 0x48);
            None
        };
        if let Some(expected) = next {
            assert_eq!(msg, expected);
        }
        next = Some(d >> 27);
        let sr = (d >> 5) & 63;
        match add {
            // Explicit single-result forwarding. Decode each operation
            // separately to detect any contraction or operand reordering.
            _ if fma != 0x701963 && (add == 0x3e82b || matches!(add & !63, 0x20000 | 0x20100)) => {
                assert_eq!(msg, 0);
                let mode = b >> 7 & 15;
                assert_eq!(if mode == 0 { b >> 3 & 15 } else { mode }, 13);
                let dst = (a >> 16) & 63;
                assert_eq!((a >> 22) & 63, dst);
                let ports = [(a >> 28) | ((b & 1) << 4), (b >> 1) & 63];
                let input = |op: u32, t: Option<f32>| match op & 7 {
                    n @ 0..=1 => r[ports[n as usize] as usize],
                    3 => t.unwrap(),
                    4 if ec0.is_some() => f32::from_bits(ec0.unwrap()[0]),
                    n @ (4 | 5) => {
                        let fau = (a >> 8) & 255;
                        assert!((0x80..=0x9f).contains(&fau));
                        f32::from_bits(push[(2 * (fau - 128) + (n & 1)) as usize])
                    }
                    _ => panic!("invalid forwarded slot"),
                };
                let (x, y) = (input(fma, None), input(fma >> 3, None));
                let t = match fma & !63 {
                    0x0400c0 => x.mul_add(y, -0.),
                    0x2c0000 => x + y,
                    0x2c0100 => x - y,
                    _ => panic!("unexpected forwarding producer"),
                };
                r[dst as usize] = if add == 0x3e82b {
                    t.round_ties_even()
                } else {
                    assert_ne!(add & 7 == 3, add >> 3 & 7 == 3);
                    let (x, y) = (input(add, Some(t)), input(add >> 3, Some(t)));
                    if add & (1 << 8) == 0 { x + y } else { x - y }
                };
            }
            0x43808 | 0x43848 | 0x43888 | 0x438c8 => {
                assert_eq!((msg, sr), (2, 8));
                r[8..12].copy_from_slice(&inputs[((add >> 6) & 15) as usize]);
            }
            0x528a4 => {
                assert_eq!((msg, sr), (1, 8));
                // A synthetic hardware point coordinate, independent of
                // ordinary interpolants. Poison any non-existent ZW lanes.
                r[8..12].copy_from_slice(&[0.25, 0.75, f32::NAN, f32::NAN]);
            }
            0x53b03 | 0x53b0b | 0x53b13 => {
                assert_eq!((msg, sr), (1, 8));
                // The caller supplies each flat value from a single
                // provoking vertex. This message has no sample operand.
                r[8..12].copy_from_slice(&inputs[((add >> 3) & 31) as usize]);
            }
            0x50304 | 0x5030c | 0x50314 => {
                assert_eq!((msg, sr), (1, 8));
                r[8..12].copy_from_slice(&inputs[((add >> 3) & 31) as usize]);
            }
            0xc8ca0 => {
                assert_eq!(msg, 0);
                let r0 = ((a >> 28) | (b & 1) << 4) as usize;
                assert_eq!(a >> 8 & 255, 0);
                discarded |= r[r0] < 0.0;
            }
            op if op & !255 == 0xc8c00 => {
                assert_eq!((msg, fma, a >> 8 & 0xfffff), (0, 0x701963, 0));
                assert!(coverage.is_none(), "discard after ATEST");
                let p = (a >> 28) | (b & 1) << 4;
                let q = (b >> 1) & 63;
                match b >> 7 & 15 {
                    0 => assert_eq!((q, op & 63), (32, 0)),
                    8 => assert!(p < q && q < 16 && matches!(op & 63, 8 | 1)),
                    mode => panic!("discard writes a register in mode {mode}"),
                }
                let source = |s: u32| r[[p, q][(s & 7) as usize] as usize];
                let (x, y) = (source(op), source(op >> 3));
                discarded |= match (op >> 6) & 3 {
                    0 => x == y,
                    1 => x != y,
                    2 => x < y,
                    _ => x <= y,
                };
            }
            0x58008 | 0x58448 => {
                assert_eq!((msg, sr), (3, 0));
                let texture = ((add >> 6) & 7) as usize;
                assert_eq!((add >> 10) & 7, texture as u32);
                let sampled = sample(texture, r[8], r[9]);
                // Force coordinate and texture lifetimes to stay separate.
                // A later lookup must reload or explicitly save its UV.
                r[8..12].fill(f32::NAN);
                r[..4].copy_from_slice(&sampled);
            }
            opcode if opcode & !(15 << 6) == 0xc0808 => {
                assert_eq!((msg, sr), (2, 4));
                addr = Some(((add >> 6) & 15) as usize);
            }
            opcode if opcode & !(3 << 9) == 0xc9888 => {
                assert_eq!((msg, sr), (6, 0));
                let count = 1 + ((add >> 9) & 3) as usize;
                let mut out = [f32::NAN; 4];
                out[..count].copy_from_slice(&r[..count]);
                output[addr.take().unwrap()] = Some(out);
            }
            0xc8f41 => {
                assert_eq!((msg, sr), (13, 60));
                assert!(coverage.replace(r[3]).is_none(), "multiple ATEST clauses");
            }
            0xca960 => {
                assert_eq!((msg, sr), (9, 0));
                assert!(coverage.is_some(), "BLEND without ATEST");
                let fau = (a >> 8) & 255;
                assert!((8..=15).contains(&fau));
                let target = (fau - 8) as usize;
                if !discarded {
                    blend(target, r[4..8].try_into().unwrap());
                    assert!(output[target].replace(r[..4].try_into().unwrap()).is_none());
                }
                // A BLEND call may destroy all low registers. Poison them
                // to catch an export relying on stale interpolation or ALU.
                r.fill(f32::NAN);
            }
            opcode
                if matches!(
                    opcode & !7,
                    0x66000 | 0x66100 | 0x3ec28 | 0x3e828 | 0x67a80 | 0x67a88
                ) || matches!(opcode & !63, 0 | 0x10000) =>
            {
                assert_eq!(fma, 0x701963);
                let ports = [(a >> 28) | (b & 1) << 4, (b >> 1) & 63, (a >> 22) & 63];
                let x = r[ports[(opcode & 7) as usize] as usize];
                let value = if opcode & !7 == 0x66000 {
                    x.recip()
                } else if opcode & !7 == 0x66100 {
                    x.sqrt().recip()
                } else if opcode & !7 == 0x3ec28 {
                    x.floor()
                } else if opcode & !7 == 0x3e828 {
                    x.round_ties_even()
                } else if opcode & !15 == 0x67a80 {
                    // Independently reconstruct the periodic lookup from
                    // the physical six-bit index, without the SSA source.
                    let angle = f64::from(x.to_bits() & 63) * std::f64::consts::PI / 32.;
                    if opcode & 8 == 0 {
                        angle.sin() as f32
                    } else {
                        angle.cos() as f32
                    }
                } else {
                    let y = r[ports[((opcode >> 3) & 7) as usize] as usize];
                    if opcode & 0x10000 == 0 {
                        x.max(y)
                    } else {
                        x.min(y)
                    }
                };
                r[((a >> 16) & 63) as usize] = value;
            }
            0x3cbc0 | 0x3cbc8 => {
                assert_eq!((msg, fma, (b >> 3) & 15), (0, 0x701963, 13));
                let src = ((a >> 28) | (b & 1) << 4) as usize;
                let word = r[src].to_bits();
                r[((a >> 16) & 63) as usize] = if add == 0x3cbc0 {
                    word as i32 as f32
                } else {
                    word as f32
                };
            }
            0x3cbc4 | 0x3cbc5 => {
                // S32_TO_F32 uses selector 4 or 5 directly, converts
                // the loaded raw bits and writes through the ADD port.
                assert_eq!((msg, fma, (b >> 3) & 15), (0, 0x701963, 13));
                let pair = ((a >> 8) & 0xff).checked_sub(0x80).unwrap();
                assert!(pair < 32);
                let word = (2 * pair + (add & 1)) as usize;
                r[((a >> 16) & 63) as usize] = push[word] as i32 as f32;
            }
            op if op & !63 == 0xbd600 => {
                assert_eq!((msg, fma), (0, 0x701963));
                let ports = [(a >> 28) | (b & 1) << 4, (b >> 1) & 63];
                let lhs = r[ports[(op & 7) as usize] as usize].to_bits();
                let rhs = r[ports[((op >> 3) & 7) as usize] as usize].to_bits();
                r[((a >> 16) & 63) as usize] = f32::from_bits(lhs.wrapping_sub(rhs));
            }
            0x3d964 => {
                assert_eq!(msg, 0);
                let ports = [(a >> 28) | (b & 1) << 4, (b >> 1) & 63, (a >> 22) & 63];
                let get = |sel: u32| match sel & 7 {
                    n @ 0..=2 => r[ports[n as usize] as usize],
                    3 => 0.0,
                    n @ (4 | 5) => f32::from_bits(match ec0 {
                        Some(pair) => pair[(n & 1) as usize],
                        None => push[((a >> 8) & 127) as usize * 2 + (n & 1) as usize],
                    }),
                    _ => panic!("unexpected selector"),
                };
                let x = get(fma);
                let v = if fma & !0xfff == 0x2e3000 {
                    assert_eq!((fma >> 3) & 7, 3);
                    assert!((4..=5).contains(&((fma >> 6) & 7)));
                    assert_ne!((a >> 8) & 0x80, 0);
                    if x.to_bits() == get(fma >> 3).to_bits() {
                        get(fma >> 6)
                    } else {
                        get(fma >> 9)
                    }
                } else if fma & !7 == 0x701968 {
                    x
                } else {
                    let y = get(fma >> 3);
                    match fma & !63 {
                        0x2c0000 => x + y,
                        0x2c0100 => x - y,
                        _ => {
                            assert_eq!(fma & !0x601ff, 0);
                            let z = get(fma >> 6);
                            let y = if fma & 0x20000 != 0 { -y } else { y };
                            x.mul_add(y, if fma & 0x40000 != 0 { -z } else { z })
                        }
                    }
                };
                r[((a >> 16) & 63) as usize] = v;
            }
            _ => panic!("unknown opcode {add:x}"),
        }
        if ((c >> 30) | ((d & 1) << 2)) == 0 {
            assert_eq!(&code[(i + 1) * 16..], &[0; 112]);
            return (output, if discarded { None } else { coverage });
        }
    }
    panic!("missing termination")
}

include!("scheduled.rs");
