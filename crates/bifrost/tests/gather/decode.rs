//! Interpreter for the emitted v7 tuples, independent of program.rs.
//! The only source data provided to it is the packed index buffer.
//! Track the addresses actually loaded and both writes of each lane.
use super::{Prepared, read};

// Decode the emitted bytes independently of the source instruction
// builders. Reject malformed message order and uninitialized operands.
#[derive(Debug)]
struct Decoded {
    op: u32,
    add: u32,
    ports: [usize; 3],
    dst: usize,
    stage: usize,
    msg: u32,
    imm: [u32; 2],
}
fn decode(code: &[u8], job: &[u8]) -> Vec<Decoded> {
    let data = code.strip_suffix(&[0; 112]).unwrap();
    let (body, extra) = data.as_chunks::<16>();
    assert!(extra.is_empty());
    let mut v = Vec::new();
    let mut next = 0;
    let mut messages = vec![];
    for (idx, quad) in body.iter().enumerate() {
        let [a, b, c, d] = std::array::from_fn(|k| read(quad, 4 * k));
        assert_eq!(a & 0xf8, 0x48);
        let op = (b >> 11) | (c & 3) << 21;
        let add = ((c >> 2) & 0x1ffff) | (a & 7) << 17;
        let mut x = a >> 28 | (b & 1) << 4;
        let mut y = (b >> 1) & 63;
        let mut mode = (b >> 7) & 15;
        let dst = (a >> 16) & 63;
        let mut z = (a >> 22) & 63;
        if mode == 0 {
            mode = y >> 2;
            x = if y & 2 != 0 { 64 } else { x | (y & 1) << 5 };
            y = 64;
        }
        if mode != 3 {
            assert_eq!(z, dst);
            z = 64;
        }
        let stage = (d >> 5) & 63;
        let fau = (a >> 8) & 255;
        let imm = if fau == 0 {
            [0; 2]
        } else {
            assert!(fau >= 128 && fau - 128 < read(job, 240) >> 15);
            std::array::from_fn(|n| read(job, 320 + (fau as usize - 128) * 8 + n * 4))
        };
        let last = idx + 1 == body.len();
        let msg = (d >> 22) & 31;
        assert_eq!(msg, next);
        next = d >> 27;
        if msg != 0 {
            messages.push(msg);
        }
        assert_eq!(
            mode,
            if msg != 0 {
                8
            } else if op == 0x701963 {
                13
            } else if z != 64 {
                3
            } else {
                9
            }
        );
        assert_eq!((d >> 19) & 7, 0);
        assert_eq!((d >> 11) & 255, u32::from(msg != 0 && !last));
        assert_eq!((d >> 4) & 1, u32::from(msg == 6 && !last));
        assert_eq!((d >> 3) & 1, u32::from(!last));
        assert_eq!((c >> 30) | (d & 1) << 2, if last { 0 } else { 3 });
        v.push(Decoded {
            op,
            add,
            ports: [x as usize, y as usize, z as usize],
            dst: dst as usize,
            stage: stage as usize,
            msg,
            imm,
        });
    }
    assert_eq!(messages, [5, 5, 5, 6, 6]);
    assert_eq!(next, 0);
    v
}

pub fn data(va: u64) -> u32 {
    // No floating point round-trip. Include infinities and NaN payloads.
    match (va >> 2) & 7 {
        0 => 0x7fc1_4321,
        1 => 0x8000_0000,
        2 => 0xff80_0000,
        _ => (va as u32).wrapping_mul(0x639495b9),
    }
}

struct Vm<'a> {
    batch: &'a Prepared,
    indices: &'a [u8],
    scratch: &'a mut [u8],
    zero: u64,
}
impl Vm<'_> {
    fn lane(&mut self, index: u32, program: &[Decoded]) -> [u64; 2] {
        let mut r = [None; 64];
        r[60] = Some(index);
        let mut loads = 0;
        let mut used = [0; 2];
        let mut stored = [false; 2];
        for t in program {
            let src = |s: u32| match s & 7 {
                i @ 0..=2 => r[t.ports[i as usize]].unwrap(),
                3 => 0,
                4 => t.imm[0],
                5 => t.imm[1],
                _ => panic!("invalid selector"),
            };
            let (op, a) = (t.op, t.add);
            if t.msg != 0 {
                assert_eq!(op, 0x701963);
                let va = u64::from(src(a)) | (u64::from(src(a >> 3)) << 32);
                match (t.msg, a & !63) {
                    (5, 0x63240 | 0x60c40) if loads == 0 => {
                        let width = if a & !63 == 0x63240 { 2 } else { 4 };
                        assert_eq!(va % width, 0);
                        let input = self.batch.indices();
                        assert_eq!(va, input.va + u64::from(index) * width);
                        assert_eq!(input.bytes, self.indices.len() as u64);
                        let at = (va - input.va) as usize;
                        let value = if width == 2 {
                            u32::from(u16::from_le_bytes(
                                self.indices[at..at + 2].try_into().unwrap(),
                            ))
                        } else {
                            read(self.indices, at)
                        };
                        r[t.stage] = Some(value);
                        loads += 1;
                    }
                    (5, 0x60c40) => {
                        assert!(matches!(loads, 1 | 2));
                        assert_eq!(va % 4, 0);
                        used[loads - 1] = va;
                        let value = if va == self.zero || va == self.zero + 4 {
                            read(self.scratch, (va - self.zero) as usize)
                        } else {
                            let span = self.batch.vertices().unwrap();
                            assert!(va >= span.va && va + 4 <= span.va + span.bytes);
                            data(va)
                        };
                        r[t.stage] = Some(value);
                        loads += 1;
                    }
                    (6, 0x62e40) | (6, 0x62c40) => {
                        assert_eq!(loads, 3);
                        let n = if a & !63 == 0x62e40 { 2 } else { 1 };
                        let base = if n == 2 {
                            self.batch.stream().va
                        } else {
                            self.batch.status().va
                        };
                        assert_eq!(va, base + u64::from(index) * n * 4);
                        assert!(!std::mem::replace(&mut stored[n as usize - 1], true));
                        for i in 0..n {
                            let at = (va - self.zero + i * 4) as usize;
                            self.scratch[at..at + 4]
                                .copy_from_slice(&r[t.stage + i as usize].unwrap().to_le_bytes());
                        }
                    }
                    _ => panic!("unexpected memory opcode 0x{a:x}"),
                }
                continue;
            }
            let value = if op == 0x701963 {
                match a & !63 {
                    0xbc600 => src(a).wrapping_add(src(a >> 3)),
                    0xbd600 => src(a).wrapping_sub(src(a >> 3)),
                    _ => panic!("bad add 0x{a:x}"),
                }
            } else {
                assert_eq!(a, 0x3d964);
                match op {
                    n if n & !7 == 0x701968 => src(n),
                    n if n & !63 == 0x73c0c0 => src(n).wrapping_mul(src(n >> 3)),
                    n if n & !4095 == 0x2e7000 => {
                        if src(n) >= src(n >> 3) {
                            src(n >> 6)
                        } else {
                            src(n >> 9)
                        }
                    }
                    _ => panic!("bad fma 0x{op:x}"),
                }
            };
            r[t.dst] = Some(value);
        }
        assert_eq!(stored, [true, true]);
        used
    }
}
pub fn run(batch: &Prepared, indices: &[u8], scratch: &mut [u8], zero: u64) -> Vec<[u64; 2]> {
    let job = batch.job();
    let code = decode(batch.code(), job);
    let shift = read(job, 36) >> 10 & 63;
    assert_eq!(shift, 2);
    let packed = read(job, 32);
    assert_eq!(packed & 3, 2);
    let n = ((packed >> shift) + 1) * 3;
    assert_eq!(read(job, 240), 0x49000);
    assert_eq!(batch.stream().bytes, u64::from(n) * 8);
    let mut vm = Vm {
        batch,
        indices,
        scratch,
        zero,
    };
    let mut reads = vec![[0; 2]; n as usize];
    for i in (0..n).rev() {
        reads[i as usize] = vm.lane(i, &code);
    }
    reads
}
