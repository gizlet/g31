//! Independent v7 tuple reader. Memory messages are executed against a
//! sparse command/element/vertex address space. No graph or emitter APIs.
use super::*;

struct Op {
    fma: u32,
    add: u32,
    dst: usize,
    ports: [usize; 3],
    msg: u32,
    stage: usize,
    fau: [u32; 2],
}
pub(super) struct Program {
    ops: Vec<Op>,
    counted: bool,
    empty: [u32; 5],
}
#[derive(Default)]
pub(super) struct Trace {
    pub writes: Vec<(u64, u32)>,
    pub indices: Vec<u64>,
    pub vertices: Vec<u64>,
    pub commands: Vec<u64>,
    pub count_load: Option<u64>,
    pub redirected: usize,
}
impl Trace {
    pub fn get(&self, va: u64) -> u32 {
        self.writes
            .iter()
            .find(|s| s.0 == va)
            .expect("missing store")
            .1
    }
}

impl Program {
    pub fn decode(p: &Prepared) -> Self {
        let mut ops = Vec::new();
        let mut next = 0;
        let (body, tail) = p.code().strip_suffix(&[0; 112]).unwrap().as_chunks::<16>();
        assert!(tail.is_empty());
        let job = p.job();
        assert_eq!(word(job, 208), 0);
        let pairs = word(job, 240) >> 15;
        assert!(matches!(pairs, 20 | 22));
        assert_eq!(word(job, 240), pairs << 15 | 1 << 12);
        for (idx, quad) in body.iter().enumerate() {
            let [a, b, c, d] = std::array::from_fn(|i| word(quad, 4 * i));
            let fma = (b >> 11) | (c & 3) << 21;
            let add = ((c >> 2) & 0x1ffff) | (a & 7) << 17;
            assert_eq!(a & 0xf8, 0x48);
            let mut x = a >> 28 | (b & 1) << 4;
            let mut y = (b >> 1) & 63;
            let mut mode = b >> 7 & 15;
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
            let slot = a >> 8 & 255;
            let fau = if slot == 0 {
                [0; 2]
            } else {
                assert!((128..128 + pairs).contains(&slot));
                std::array::from_fn(|n| word(job, 320 + (slot as usize - 128) * 8 + n * 4))
            };
            let last = idx + 1 == body.len();
            let msg = d >> 22 & 31;
            assert_eq!(msg, next);
            next = d >> 27;
            let expected = if msg != 0 {
                8
            } else if fma == 0x701963 {
                13
            } else if z != 64 {
                3
            } else {
                9
            };
            assert_eq!(mode, expected);
            assert_eq!((d >> 19) & 7, 0);
            assert_eq!((d >> 11) & 255, u32::from(msg != 0 && !last));
            assert_eq!((d >> 4) & 1, u32::from(msg == 6 && !last));
            assert_eq!((d >> 3) & 1, u32::from(!last));
            assert_eq!((c >> 30) | (d & 1) << 2, if last { 0 } else { 3 });
            ops.push(Op {
                fma,
                add,
                ports: [x as usize, y as usize, z as usize],
                msg,
                stage: ((d >> 5) & 63) as usize,
                dst: dst as usize,
                fau,
            });
        }
        assert_eq!(next, 0);
        Self {
            ops,
            counted: pairs == 22,
            empty: std::array::from_fn(|i| word(job, 512 + 4 * i)),
        }
    }

    pub fn run(
        &self,
        plan: Plan,
        a: Addresses,
        lane: u32,
        cmd: [u32; 5],
        index: impl Fn(u32) -> u32,
    ) -> Trace {
        assert!(!plan.counted);
        self.run_counted(plan, a, lane, 0, cmd, index)
    }

    pub fn run_counted(
        &self,
        plan: Plan,
        a: Addresses,
        lane: u32,
        count: u32,
        cmd: [u32; 5],
        index: impl Fn(u32) -> u32,
    ) -> Trace {
        assert_eq!(self.counted, plan.counted);
        assert_eq!(self.counted, a.count.is_some());
        let mut r = [None; 64];
        r[60] = Some(lane);
        let mut trace = Trace::default();
        let size = if plan.width == 0 { 16 } else { 20 };
        let enabled = !self.counted || plan.draw_index < count;
        let source = if enabled { a.command } else { a.job + 512 };
        for t in &self.ops {
            let src = |s: u32| match s & 7 {
                i @ 0..=2 => r[t.ports[i as usize]].expect("uninitialized register"),
                3 => 0,
                4 => t.fau[0],
                5 => t.fau[1],
                _ => panic!("invalid source"),
            };
            let (f, add) = (t.fma, t.add);
            if t.msg != 0 {
                assert_eq!(f, 0x701963);
                let va = u64::from(src(add)) | u64::from(src(add >> 3)) << 32;
                match (t.msg, add & !63) {
                    (5, tag @ (0x63640 | 0x63240 | 0x60c40)) => {
                        let n = match tag {
                            0x63640 => 1,
                            0x63240 => 2,
                            _ => 4,
                        };
                        assert_eq!(va % n, 0);
                        let in_span = |s: Span| va >= s.va && va + n <= s.va + s.bytes;
                        r[t.stage] = Some(if self.counted && trace.count_load.is_none() {
                            assert_eq!(n, 4);
                            assert_eq!(Some(va), a.count);
                            trace.count_load = Some(va);
                            count
                        } else if trace.commands.len() < size / 4 {
                            let i = trace.commands.len();
                            assert_eq!(n, 4);
                            assert_eq!(va, source + 4 * i as u64);
                            trace.commands.push(va);
                            if enabled { cmd[i] } else { self.empty[i] }
                        } else if let Some(s) = a.indices.filter(|&s| in_span(s)) {
                            assert_eq!(n, u64::from(plan.width));
                            trace.indices.push(va);
                            let raw = index(((va - s.va) / n) as u32);
                            raw & (u32::MAX >> (32 - n * 8))
                        } else if in_span(a.vertices) {
                            assert_eq!(n, 4);
                            trace.vertices.push(va);
                            pixel(va)
                        } else if va == a.scratch || va == a.scratch + 4 {
                            trace.redirected += 1;
                            0
                        } else {
                            panic!("out-of-bounds fetch {va:#x}")
                        });
                    }
                    (6, tag @ (0x62c40 | 0x62e40)) => {
                        let words = if tag == 0x62c40 { 1 } else { 2 };
                        assert_eq!(va % (words * 4), 0);
                        for i in 0..words {
                            let at = va + i * 4;
                            assert!(!trace.writes.iter().any(|w| w.0 == at));
                            trace.writes.push((at, r[t.stage + i as usize].unwrap()));
                        }
                    }
                    _ => panic!("unknown message"),
                }
                continue;
            }
            let value = if f == 0x701963 {
                match add & !63 {
                    0xbc600 => src(add).wrapping_add(src(add >> 3)),
                    0xbd600 => src(add).wrapping_sub(src(add >> 3)),
                    _ => panic!("unknown add unit opcode"),
                }
            } else {
                assert_eq!(add, 0x3d964);
                match f {
                    n if n & !7 == 0x701968 => src(n),
                    n if n & !63 == 0x73c0c0 => src(n).wrapping_mul(src(n >> 3)),
                    n if n & !0x1fff == 0x2e6000 => {
                        let (x, y) = (src(n), src(n >> 3));
                        let yes = if n & 0x1000 != 0 { x >= y } else { x > y };
                        src(n >> if yes { 6 } else { 9 })
                    }
                    _ => panic!("unknown fma unit opcode"),
                }
            };
            r[t.dst] = Some(value);
        }
        assert_eq!(trace.count_load, a.count);
        assert_eq!(trace.commands.len(), size / 4);
        trace
    }
}
