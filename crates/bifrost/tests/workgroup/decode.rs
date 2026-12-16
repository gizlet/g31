//! Decode real clauses and run complete four-thread warps up to each
//! rendezvous. Alternate warp order across phases and reuse dirty WLS slots.
use std::collections::BTreeMap;

pub fn word(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}
pub fn pair(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}

struct Clause {
    fma: u32,
    add: u32,
    dst: usize,
    ports: [usize; 3],
    fau: u64,
    stage: usize,
    message: u32,
}

fn decode(bin: &[u8], job: &[u8]) -> Vec<Vec<Clause>> {
    let (body, pad) = bin.split_at(bin.len() - 112);
    assert_eq!(pad, [0; 112]);
    let mut phases = vec![Vec::new()];
    let mut pc = 0;
    let mut next = 0;
    let mut messages = Vec::new();
    while pc < body.len() {
        let [a, b, c, d] = std::array::from_fn(|i| word(body, pc + 4 * i));
        pc += 16;
        let fma = b >> 11 | (c & 3) << 21;
        let add = c >> 2 & 0x1ffff | (a & 7) << 17;
        let message = d >> 22 & 31;
        assert_eq!(message, next);
        next = d >> 27;
        let stage = (d >> 5 & 63) as usize;
        let slot = d >> 19 & 7;
        let waits = d >> 11 & 255;
        let dst = (a >> 16 & 63) as usize;
        let z = (a >> 22 & 63) as usize;
        let (mut x, mut y, mut mode) = ((a >> 28) | (b & 1) << 4, b >> 1 & 63, b >> 7 & 15);
        if mode == 0 {
            mode = y >> 2;
            x = if y & 2 != 0 { 64 } else { x | (y & 1) << 5 };
            y = 64;
        }
        let fau = a >> 8 & 255;
        let value = if a & 64 == 0 {
            assert_eq!(fau >> 4, 4);
            assert_eq!(body[pc], 0x70);
            let raw = pair(body, pc) >> 4 & !15 | u64::from(fau & 15);
            pc += 16;
            raw
        } else if fau >= 128 {
            assert!(fau - 128 < word(job, 240) >> 15);
            pair(job, 320 + 8 * (fau - 128) as usize)
        } else {
            assert_eq!(fau, 0);
            0
        };
        let end = pc == body.len();
        assert_eq!(d >> 3 & 1, u32::from(!end));
        assert_eq!((c >> 30) | ((d & 1) << 2), if end { 0 } else { 3 });
        assert_eq!(d >> 4 & 1, u32::from(message == 6 && !end));
        if message != 0 {
            messages.push(message);
        }
        if message == 8 {
            assert_eq!((fma, add, slot, waits), (0x701963, 0xd7874, 7, 128));
            phases.push(Vec::new());
            continue;
        }
        assert_eq!(slot, 0);
        assert_eq!(
            waits,
            if next == 8 {
                63
            } else {
                u32::from(message != 0 && !end)
            }
        );
        let expected_mode = if message != 0 {
            8
        } else if fma & 0x7fe000 == 0x2e6000 {
            3
        } else if add == 0x3d964 {
            9
        } else {
            13
        };
        assert_eq!(mode, expected_mode);
        phases.last_mut().unwrap().push(Clause {
            fma,
            add,
            dst,
            ports: [x as usize, y as usize, z],
            fau: value,
            stage,
            message,
        });
    }
    assert_eq!(next, 0);
    assert_eq!(messages, [6, 8, 5, 8, 6, 8, 5, 6, 6]);
    phases
}

impl Clause {
    fn execute(&self, r: &mut [u32; 64], shared: &mut [u32], out: &mut BTreeMap<u64, u32>) {
        let read = |s: u32| match s & 7 {
            0..=2 => r[self.ports[(s & 7) as usize]],
            3 => 0,
            4 => self.fau as u32,
            5 => (self.fau >> 32) as u32,
            _ => panic!("unexpected source selector"),
        };
        let (f, a) = (self.fma, self.add);
        match self.message {
            0 => {
                r[self.dst] = match (f, a) {
                    (0x700cc8, 0x3d964) => read(f) & 0xffff,
                    (0x317118, 0x3d964) => read(f) << read(f >> 6),
                    (0x70196b, 0x3d964) => 0,
                    (0x701963, 0xbd604) => read(a).wrapping_sub(read(a >> 3)),
                    (0x701963, 0xbc620) => read(a).wrapping_add(read(a >> 3)),
                    (0x319160, 0x3d964) => (read(f) << read(f >> 6)) & read(f >> 3),
                    (op, 0x3d964) if op & !4095 == 0x2e7000 => {
                        if read(op) >= read(op >> 3) {
                            read(op >> 6)
                        } else {
                            read(op >> 9)
                        }
                    }
                    _ => panic!("unexpected tuple {f:x}/{a:x}"),
                }
            }
            5 | 6 => {
                let addr = u64::from(read(a)) | u64::from(read(a >> 3)) << 32;
                assert_eq!(addr % 4, 0);
                match (self.message, a & !63) {
                    (5, 0x60c80) => r[self.stage] = shared[addr as usize / 4],
                    (6, 0x62c80) => shared[addr as usize / 4] = r[self.stage],
                    (6, 0x62c40) => {
                        assert!(out.insert(addr, r[self.stage]).is_none(), "aliased output")
                    }
                    bad => panic!("unexpected message {bad:?}"),
                }
            }
            _ => panic!("unsupported message"),
        }
    }
}

pub fn run(bin: &[u8], job: &[u8], allocation: u32) -> BTreeMap<u64, u32> {
    let sx = word(job, 36) >> 10 & 63;
    let packed = word(job, 32);
    let groups = 1 + (packed >> sx);
    let local = 1 + (packed & ((1 << sx) - 1));
    let control = word(job, 260);
    assert_eq!(word(job, 208), 0x2800);
    assert_eq!(word(job, 240), 0x11080);
    assert_eq!(word(job, 36) >> 28, sx);
    assert_eq!(sx, local.next_power_of_two().ilog2());
    assert_eq!(word(job, 40), (local.ilog2() + 3) << 26);
    let words = 1usize << ((control >> 8 & 31) - 3);
    let instances = 1usize << (control & 31);
    // Model a shader mask with a hole, using only physical IDs 0 and 2.
    assert_eq!(allocation as usize, words * 4 * instances * 3);
    assert!(words >= local as usize && words >= 32);
    let phases = decode(bin, job);
    let dirty = 0xbaad_f00d;
    let mut shared = vec![dirty; words * instances * 3];
    let mut out = BTreeMap::new();
    let lanes = local as usize;
    for group in 0..groups {
        let slot = group as usize % instances;
        let core = (group as usize / instances % 2) * 2;
        let base = (core * instances + slot) * words;
        let mut regs = vec![[0xfeed_beef; 64]; lanes];
        for (i, r) in regs.iter_mut().enumerate() {
            r[55] = 0xcafe_0000 | i as u32;
            r[60] = group * local + i as u32;
        }
        for (phase, clauses) in phases.iter().enumerate() {
            let warps = lanes.div_ceil(4);
            for i in 0..warps {
                let warp = if phase % 2 == 0 { i } else { warps - 1 - i };
                let start = warp * 4;
                let range = start..(start + 4).min(lanes);
                for clause in clauses {
                    for r in &mut regs[range.clone()] {
                        clause.execute(r, &mut shared[base..base + lanes], &mut out);
                    }
                }
            }
            if phase == 0 {
                assert!(shared[base..base + lanes].iter().all(|&v| v == 0));
            }
        }
        for (i, &v) in shared[base..base + lanes].iter().enumerate() {
            assert_eq!(v, (group * local + i as u32).wrapping_add(word(job, 328)));
        }
        assert!(
            shared[base + lanes..base + words]
                .iter()
                .all(|&v| v == dirty)
        );
    }
    assert!(
        shared[instances * words..2 * instances * words]
            .iter()
            .all(|&v| v == dirty)
    );
    out
}
