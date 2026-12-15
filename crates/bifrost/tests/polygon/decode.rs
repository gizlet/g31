//! Independent test-only decoder for the JM compute packet, format-0
//! tuples and format-12 constants. No access to the builder's expression
//! graph or any polygon math. Byte addresses come from executed clauses.
use g31_bifrost::polygon::{Kernel, Launch};

const INPUT: u64 = 0x0400_0000;
const OUTPUT: u64 = 0x4000_0000;
const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const COUNTER: u64 = 0xffff_fffc;

struct Tuple {
    fma: u32,
    add: u32,
    mode: u32,
    reads: [usize; 3],
    dst: usize,
    ec: u64,
    msg: u32,
    stage: usize,
}

fn decode(k: &Kernel, push: &[u8]) -> Vec<Tuple> {
    let code = k.code();
    let (body, tail) = code.split_at(code.len() - 112);
    assert_eq!(tail, [0; 112]);
    let (words, extra) = body.as_chunks::<16>();
    assert!(extra.is_empty());
    let mut tuples = Vec::new();
    let mut next = 0;
    let mut at = 0;
    while at < words.len() {
        let v = u128::from_le_bytes(words[at]);
        at += 1;
        let b = |i: u32, n: u32| ((v >> i) & ((1u128 << n) - 1)) as u32;
        let fau = b(8, 8);
        assert_eq!(b(3, 3), 1);
        assert_eq!(b(7, 1), 0);
        let ec = if b(6, 1) == 0 {
            let pair = u128::from_le_bytes(words[at]);
            at += 1;
            assert_eq!(pair & 255, 0x70);
            assert_eq!((pair >> 64) & 15, pair >> 124);
            assert_eq!(fau >> 4, 4);
            ((pair >> 4) as u64 & !15) | u64::from(fau & 15)
        } else if fau == 0 {
            0
        } else {
            let start = fau.checked_sub(128).unwrap() as usize * 8;
            u64::from_le_bytes(push[start..start + 8].try_into().unwrap())
        };
        let msg = b(118, 5);
        assert_eq!(msg, next);
        next = b(123, 5);
        let end = at == words.len();
        assert_eq!(b(94, 3), if end { 0 } else { 3 });
        assert_eq!(b(99, 1), u32::from(!end));
        let staging_read = msg == 6 || msg == 7 && b(43, 23) & !511 == 0x2f4400;
        assert_eq!(b(100, 1), u32::from(staging_read && !end));
        assert_eq!(b(107, 8), u32::from(msg != 0 && !end));
        assert_eq!(b(115, 3), 0);
        let (mut a, mut c, mut mode) = (b(28, 5), b(33, 6), b(39, 4));
        if mode == 0 {
            mode = c >> 2;
            a = if c & 2 != 0 { 64 } else { a | ((c & 1) << 5) };
            c = 64;
        } else if a > c {
            a = 63 - a;
            c = 63 - c;
        }
        let third = if mode == 3 {
            b(22, 6)
        } else {
            assert_eq!(b(22, 6), b(16, 6));
            64
        };
        tuples.push(Tuple {
            reads: [a as usize, c as usize, third as usize],
            mode,
            ec,
            msg,
            dst: b(16, 6) as usize,
            stage: b(101, 6) as usize,
            fma: b(43, 23),
            add: b(66, 17) | (b(0, 3) << 17),
        });
    }
    assert_eq!(next, 0);
    assert!(matches!(tuples.last().unwrap().msg, 6 | 7));
    assert_eq!(tuples.iter().any(|t| t.msg == 7), k.uses_counter());
    tuples
}

struct Lane<'a> {
    r: [Option<u32>; 64],
    tls: Vec<Option<u32>>,
    input: &'a [f32],
    output: &'a mut [Option<f32>],
    counter: &'a mut u32,
    input_base: u64,
    output_base: u64,
}
impl Lane<'_> {
    fn step(&mut self, t: &Tuple) {
        let src = |op: u32| match op & 7 {
            n @ 0..=2 => self.r[t.reads[n as usize]].expect("uninitialized work register"),
            3 if t.fma != 0x701963 => 0,
            4 => t.ec as u32,
            5 => (t.ec >> 32) as u32,
            _ => panic!("invalid source selector"),
        };
        let f = |op: u32| f32::from_bits(src(op));
        let op = t.fma;
        let add = t.add;
        if t.msg == 7 {
            // Check both pipes' addresses and the data source shared
            // between ATOM_C and ATOM_CX. AINC has no source payload.
            assert_eq!(
                (t.mode, op & 63, add & !511, add & 63),
                (8, 44, 0xd7400, 44)
            );
            for half in [op, add] {
                let address = u64::from(src(half)) | u64::from(src(half >> 3)) << 32;
                assert_eq!(address, COUNTER);
            }
            let increment = match op & !511 {
                0x2f5e00 => {
                    assert_eq!(((op >> 6) & 7, (add >> 6) & 7, t.stage), (0, 5, 0));
                    1
                }
                0x2f4400 => {
                    assert_eq!(((op >> 6) & 7, (add >> 6) & 7), (0, 0));
                    assert_eq!((t.reads[0], t.stage), (2, 2));
                    let payload = src(add >> 6);
                    assert!(payload <= 1);
                    // Treat the entire staging pair as clobbered.
                    self.r[t.stage..t.stage + 2].fill(None);
                    payload
                }
                _ => panic!("unknown atomic {op:#x}"),
            };
            *self.counter = self.counter.wrapping_add(increment);
            return;
        }
        if t.msg != 0 {
            assert_eq!((t.mode, op), (8, 0x701963));
            let (store, n) = match add & 0xffe00 {
                0x60c00 => (false, 1),
                0x62c00 => (true, 1),
                0x61000 => (false, 4),
                0x61200 => (true, 4),
                _ => panic!("unknown transfer {add:#x}"),
            };
            assert_eq!(t.msg, if store { 6 } else { 5 });
            let va = u64::from(src(add)) | (u64::from(src(add >> 3)) << 32);
            assert_eq!(va % (n as u64 * 4), 0);
            for i in 0..n {
                let address = va + i as u64 * 4;
                let stage = &mut self.r[t.stage + i];
                match ((add >> 6) & 7, store) {
                    (1, false) => {
                        let at = address.checked_sub(self.input_base).unwrap() as usize / 4;
                        *stage = Some(self.input[at].to_bits());
                    }
                    (1, true) => {
                        let at = address.checked_sub(self.output_base).unwrap() as usize / 4;
                        assert!(
                            self.output[at]
                                .replace(f32::from_bits(stage.unwrap()))
                                .is_none(),
                            "duplicate slot"
                        );
                    }
                    (7, false) => {
                        *stage =
                            Some(self.tls[address as usize / 4].expect("uninitialized TL load"))
                    }
                    (7, true) => self.tls[address as usize / 4] = Some(stage.unwrap()),
                    _ => panic!("unexpected memory segment"),
                }
            }
            return;
        }
        assert!(!matches!(t.dst, 55 | 57 | 60));
        let bits = if op == 0x701963 {
            assert_eq!(t.mode, 13);
            match add & !7 {
                0x3cbc8 => (src(add) as f32).to_bits(),
                0x3ec28 => f(add).floor().to_bits(),
                0x3c9b8 => {
                    // The shader must clamp first. Don't let a saturating
                    // host float cast mask invalid F32_TO_U32.rtz inputs.
                    let x = f(add);
                    assert!((0.0..=16_777_216.).contains(&x));
                    x.trunc() as u32
                }
                0x66000 => f(add).recip().to_bits(),
                _ => match add & !63 {
                    0xbc600 => src(add).checked_add(src(add >> 3)).unwrap(),
                    0x10000 => f(add).min(f(add >> 3)).to_bits(),
                    0 => f(add).max(f(add >> 3)).to_bits(),
                    _ => panic!("unknown ADD {add:#x}"),
                },
            }
        } else {
            assert!(matches!(t.mode, 3 | 9));
            assert_eq!(add, 0x3d964);
            match op {
                _ if op & !7 == 0x701968 => src(op),
                _ if op & !63 == 0x73c0c0 => src(op).checked_mul(src(op >> 3)).unwrap(),
                _ if op & !511 == 0x319000 => (src(op) << src(op >> 6)) & src(op >> 3),
                _ if op & !511 == 0x307000 => (src(op) >> (src(op >> 6) & 31)) | src(op >> 3),
                _ if op & !0x3fff == 0x2e0000 => {
                    let (x, y) = (f(op), f(op >> 3));
                    let pick = match (op >> 12) & 3 {
                        0 => x == y,
                        1 => x > y,
                        2 => x >= y,
                        _ => panic!("bad CSEL"),
                    };
                    let (a, b) = (src(op >> 6), src(op >> 9));
                    if pick { a } else { b }
                }
                _ if op & !63 == 0x2c0000 => (f(op) + f(op >> 3)).to_bits(),
                _ if op & !63 == 0x2c0100 => (f(op) - f(op >> 3)).to_bits(),
                _ if op & !0x401ff == 0 => {
                    let z = f(op >> 6);
                    f(op)
                        .mul_add(f(op >> 3), if op & 0x40000 != 0 { -z } else { z })
                        .to_bits()
                }
                _ => panic!("unknown FMA {op:#x}"),
            }
        };
        self.r[t.dst] = Some(bits);
    }
}

pub fn run(kernel: &Kernel, input: &[f32], params: &[f32]) -> Vec<f32> {
    assert!(!kernel.uses_counter(), "missing atomic counter");
    run_with_counter(kernel, input, params, &mut 0)
}

pub fn run_with_counter(
    kernel: &Kernel,
    input: &[f32],
    params: &[f32],
    counter: &mut u32,
) -> Vec<f32> {
    let src = (kernel.input_stride() / 4) as usize;
    let dst = (kernel.output_stride() / 4) as usize;
    assert!(input.len().is_multiple_of(src));
    let records = u32::try_from(input.len() / src).unwrap();
    let groups = records.checked_mul(kernel.groups_per_record()).unwrap();
    assert_eq!(
        kernel.input_bytes(groups).unwrap() as usize,
        input.len() * 4
    );
    let scratch = kernel.tls_per_thread();
    let tls = if scratch == 0 { 0 } else { 0x8000_0000 };
    let job = kernel
        .encode_with_counter(
            Launch {
                job: JOB,
                code: CODE,
                input: INPUT,
                output: OUTPUT,
                tls,
                groups,
                uniforms: params,
                shader_present: 1,
                threads_per_core: 256,
            },
            if kernel.uses_counter() { COUNTER } else { 0 },
        )
        .unwrap();
    let word = |i: usize| u32::from_le_bytes(job[i..i + 4].try_into().unwrap());
    let addr = |i| u64::from(word(i)) | u64::from(word(i + 4)) << 32;
    assert_eq!(
        (word(16), addr(24), addr(112), addr(120)),
        (0x10109, 0, JOB + 320, JOB + 192)
    );
    assert_eq!((addr(176), addr(192), word(208)), (JOB + 256, CODE, 0));
    assert_eq!(word(240) & 0x7fff, 0x1280);
    assert_eq!(addr(264), tls);
    let local = kernel.local();
    let shift = local.next_power_of_two().ilog2();
    let end = shift + groups.next_power_of_two().ilog2();
    assert_eq!(word(32), (local - 1) | ((groups - 1) << shift));
    assert_eq!(
        word(36),
        shift | shift << 5 | shift << 10 | end << 16 | end << 22 | shift << 28
    );
    let pairs = ((word(240) >> 15) & 127) as usize;
    let mut count = params.len();
    if kernel.gathers_records() {
        assert_eq!(word(336 + 4 * count), ((records - 1) as f32).to_bits());
        count += 1;
    }
    if kernel.gathers_words() {
        assert_eq!(word(336 + 4 * count), ((input.len() - 1) as f32).to_bits());
        count += 1;
    }
    if kernel.uses_counter() {
        if !count.is_multiple_of(2) {
            assert_eq!(word(336 + 4 * count), 0);
            count += 1;
        }
        assert_eq!(addr(336 + 4 * count), COUNTER);
        count += 2;
    }
    assert_eq!(pairs, 2 + count.div_ceil(2));
    let tuples = decode(kernel, &job[320..320 + 8 * pairs]);
    let mut out = vec![None; dst * (groups * local) as usize];
    for (global, chunk) in out.chunks_exact_mut(dst).enumerate() {
        let group = global / local as usize;
        let record = group / kernel.groups_per_record() as usize;
        let indexed = kernel.gathers_records() || kernel.gathers_words();
        let mut lane = Lane {
            r: [None; 64],
            tls: vec![None; scratch as usize / 4],
            input: if indexed {
                input
            } else {
                &input[src * record..][..src]
            },
            output: chunk,
            counter,
            input_base: if indexed {
                INPUT
            } else {
                INPUT + (record * src * 4) as u64
            },
            output_base: OUTPUT + (global * dst * 4) as u64,
        };
        lane.r[55] = Some(global as u32 % local);
        lane.r[57] = Some(group as u32);
        lane.r[60] = Some(global as u32);
        for t in &tuples {
            lane.step(t);
        }
    }
    out.into_iter()
        .map(|v| v.expect("unwritten result"))
        .collect()
}
