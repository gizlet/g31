//! V7 compute register allocation. r0/r1 hold the group input and lane
//! output bases. r2/r3 are address/select temporaries, r4..7 are a cached
//! vector load or a store payload. Keep the hardware IDs r55/r57/r60 live.
use super::{Error, MAX_CODE_BYTES, NONE, Node, Op};
use crate::isa::{ADD_NOP, Alu, FMA_NOP, PREFETCH_PADDING, clause, extended, full_alu, full_ports};

const AVAILABLE: u64 = !0xff & !(1 << 55 | 1 << 57 | 1 << 60);
const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u128 = 5;
const STORE: u128 = 6;
const MOV: u32 = 0x701968;

#[derive(Default)]
struct Binary {
    bytes: Vec<u8>,
    last: Option<usize>,
    loaded: Option<u32>,
}

impl Binary {
    fn push(&mut self, clause: &[u8]) -> Result<(), Error> {
        let pos = self.bytes.len();
        if pos + clause.len() + PREFETCH_PADDING > MAX_CODE_BYTES {
            return Err(Error::InvalidJob);
        }
        if let Some(last) = self.last {
            let kind = u16::from_le_bytes([clause[14], clause[15]]) >> 6;
            self.bytes[last + 15] |= (kind as u8) << 3;
        }
        self.last = Some(pos);
        self.bytes
            .try_reserve(clause.len() + PREFETCH_PADDING)
            .map_err(|_| Error::InvalidJob)?;
        self.bytes.extend_from_slice(clause);
        Ok(())
    }
    fn finish(mut self) -> Result<Vec<u8>, Error> {
        let last = self.last.ok_or(Error::InvalidJob)?;
        let tail = &mut self.bytes[last..];
        // Last instruction is always a global STORE with no EC0. Clear
        // flow, prefetch, staging barrier and the successor wait.
        let mut bits = u128::from_le_bytes(tail[..].try_into().map_err(|_| Error::InvalidJob)?);
        if bits >> 118 != STORE {
            return Err(Error::InvalidJob);
        }
        bits &= !((NEXT | (1 << 17) | (1 << 24)) << 83);
        tail.copy_from_slice(&bits.to_le_bytes());
        self.bytes.resize(self.bytes.len() + PREFETCH_PADDING, 0);
        Ok(self.bytes)
    }
    fn base(&mut self, reg: u8, index: u8, stride: u32, fau: u128) -> Result<(), Error> {
        // The complete group/lane ranges are checked at launch. Neither
        // the 32-bit multiplication nor either address addition can wrap.
        let (r, s) = full_ports(reg, &[index], false)?;
        self.push(&extended(r, 0x73c0e0 | s, ADD_NOP, NEXT, u64::from(stride)))?;
        let (r, s) = full_ports(reg, &[reg], true)?;
        self.push(&clause(r | fau, FMA_NOP, 0xbc620 | s, NEXT))
    }
    fn memory(
        &mut self,
        reg: u8,
        offset: u32,
        store: bool,
        quad: bool,
        tls: bool,
    ) -> Result<(), Error> {
        let opcode = match (store, quad) {
            (false, false) => 0x60c00,
            (false, true) => 0x61000,
            (true, false) => 0x62c00,
            (true, true) => 0x61200,
        };
        // Serialize memory operations, including scratch fills following
        // spills. A staging barrier protects stores from payload reuse.
        let h = NEXT
            | (u128::from(reg) << 18)
            | (1 << 24)
            | if store {
                (STORE << 35) | (1 << 17)
            } else {
                LOAD << 35
            };
        if tls {
            // V7 TL addresses are per-thread offsets. Supply the low/high
            // halves of the offset from EC0 instead of a global pointer.
            return self.push(&extended(
                34 << 25,
                FMA_NOP,
                opcode | 0x1ec,
                h,
                u64::from(offset),
            ));
        }
        let (base, fau) = if store { (1, 0x80) } else { (0, 0x81) };
        let addr = if offset == 0 {
            base
        } else {
            let (r, s) = full_ports(2, &[base], true)?;
            self.push(&extended(r, FMA_NOP, 0xbc620 | s, NEXT, u64::from(offset)))?;
            2
        };
        let regs = fau | u128::from(addr) << 20 | 32 << 25;
        self.push(&clause(regs, FMA_NOP, opcode | 0x68, h))
    }
    fn mov(&mut self, dst: u8, src: u8) -> Result<(), Error> {
        let (r, s) = full_ports(dst, &[src], false)?;
        self.push(&clause(r, MOV | s, ADD_NOP, NEXT))
    }
    fn leaf(&mut self, dst: u8, op: Op) -> Result<(), Error> {
        match op {
            Op::Literal(bits) => {
                let (r, _) = full_ports(dst, &[], false)?;
                if bits == 0 {
                    self.push(&clause(r, MOV | 3, ADD_NOP, NEXT))
                } else {
                    self.push(&extended(r, MOV | 4, ADD_NOP, NEXT, u64::from(bits)))
                }
            }
            Op::Uniform(i) => {
                let (r, _) = full_ports(dst, &[], false)?;
                self.push(&clause(
                    r | u128::from(0x82 + i / 2),
                    MOV | 4 | u32::from(i & 1),
                    ADD_NOP,
                    NEXT,
                ))
            }
            Op::Id(r) => {
                // local_y is zero for the one-dimensional launch, but
                // explicitly discard the packed high half of r55.
                let src = if r == 55 {
                    let (bits, s) = full_ports(3, &[55], false)?;
                    self.push(&extended(bits, 0x3190e0 | s, ADD_NOP, NEXT, 65535))?;
                    3
                } else {
                    r
                };
                let (bits, s) = full_ports(dst, &[src], true)?;
                self.push(&clause(bits, FMA_NOP, 0x3cbc8 | s, NEXT))
            }
            Op::Load(at) => self.memory(dst, at, false, false, false),
            Op::Quad(at, lane) => {
                if self.loaded != Some(at) {
                    self.memory(4, at, false, true, false)?;
                    self.loaded = Some(at);
                }
                self.mov(dst, 4 + lane)
            }
            _ => Err(Error::InvalidRegister),
        }
    }
    fn operation(
        &mut self,
        op: Op,
        dst: u8,
        [x, y, z, w]: [u8; 4],
        immediate: Option<(usize, u32)>,
    ) -> Result<(), Error> {
        let alu = match op {
            Op::Add => Alu::FAdd(x, y),
            Op::Sub => Alu::FSub(x, y),
            Op::Mul => Alu::FMul(x, y),
            Op::Min => Alu::FMin(x, y),
            Op::Max => Alu::FMax(x, y),
            Op::Rcp => Alu::Reciprocal(x),
            Op::Fma => Alu::Fma(x, y, z),
            Op::Eq | Op::Gt | Op::Ge => {
                let cmp = match op {
                    Op::Eq => 0,
                    Op::Gt => 1,
                    _ => 2,
                };
                // Most clipping decisions compare with zero or a constant
                // lane. They fit in one CSEL using FMA zero or EC0.
                if let Some((slot, bits)) = immediate {
                    let mut args = [x, y, z, w];
                    args[slot..].rotate_left(1);
                    let (r, s) = full_ports(dst, &args[..3], false)?;
                    let below = (1 << (3 * slot)) - 1;
                    let select = if bits == 0 { 3 } else { 4 };
                    let op = 0x2e0000
                        | (cmp << 12)
                        | (s & below)
                        | ((s & !below) << 3)
                        | (select << (3 * slot));
                    return if bits == 0 {
                        self.push(&clause(r, op, ADD_NOP, NEXT))
                    } else {
                        self.push(&extended(r, op, ADD_NOP, NEXT, u64::from(bits)))
                    };
                }
                // CSEL compares two values and chooses two more, while
                // a single tuple has only three read ports. For four
                // register inputs materialize the predicate in r3 first.
                let (r, s) = full_ports(3, &[x, y], false)?;
                self.push(&extended(
                    r,
                    0x2e0000 | (cmp << 12) | (3 << 9) | (4 << 6) | s,
                    ADD_NOP,
                    NEXT,
                    u64::from(1f32.to_bits()),
                ))?;
                let (r, s) = full_ports(dst, &[3, z, w], false)?;
                let select = 0x2e1000 | (s & 7) | (3 << 3) | ((s & !7) << 3);
                return self.push(&clause(r, select, ADD_NOP, NEXT));
            }
            Op::Store(at) => return self.memory(x, at, true, false, false),
            Op::Store4(at) => {
                self.loaded = None;
                for (i, v) in [x, y, z, w].into_iter().enumerate() {
                    self.mov(i as u8 + 4, v)?;
                }
                return self.memory(4, at, true, true, false);
            }
            _ => return Err(Error::InvalidJob),
        };
        self.push(&full_alu(dst, alu)?)
    }
}

#[derive(Clone, Copy, Default)]
struct Place {
    next: usize,
    reg: Option<u8>,
    spill: Option<u32>,
}
struct Allocator<'a> {
    nodes: &'a [Node],
    places: Vec<Place>,
    reg: [u32; 64],
    free: u64,
    recycled: Vec<u32>,
    tls: u32,
    binary: Binary,
}

impl Allocator<'_> {
    fn register(&mut self, id: u32, pc: usize) -> Result<u8, Error> {
        let reg = if self.free != 0 {
            let r = self.free.trailing_zeros() as u8;
            self.free &= !(1 << r);
            r
        } else {
            // Evict the farthest future use, never a source needed by this
            // instruction. Constants, IDs and immutable loads can be rebuilt.
            let (r, victim) = self
                .reg
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v != NONE && self.places[v as usize].next > pc)
                .max_by_key(|&(_, v)| self.places[v as usize].next)
                .ok_or(Error::InvalidRegister)?;
            let place = &mut self.places[victim as usize];
            place.reg = None;
            if place.spill.is_none() && self.nodes[victim as usize].args[0] != NONE {
                let offset = self.recycled.pop().unwrap_or_else(|| {
                    let offset = self.tls;
                    self.tls += 4;
                    offset
                });
                self.binary.memory(r as u8, offset, true, false, true)?;
                place.spill = Some(offset);
            }
            r as u8
        };
        self.reg[reg as usize] = id;
        self.places[id as usize].reg = Some(reg);
        Ok(reg)
    }
    fn read(&mut self, id: u32, pc: usize) -> Result<u8, Error> {
        if let Some(r) = self.places[id as usize].reg {
            return Ok(r);
        }
        let r = self.register(id, pc)?;
        if let Some(at) = self.places[id as usize].spill {
            self.binary.memory(r, at, false, false, true)?;
        } else {
            self.binary.leaf(r, self.nodes[id as usize].op)?;
        }
        Ok(r)
    }
    fn release(&mut self, id: u32, next: usize) {
        let place = &mut self.places[id as usize];
        place.next = next;
        if next == usize::MAX {
            if let Some(r) = place.reg.take() {
                self.free |= 1 << r;
                self.reg[r as usize] = NONE;
            }
            if let Some(slot) = place.spill.take() {
                self.recycled.push(slot);
            }
        }
    }
}

fn array<T: Clone>(n: usize, v: T) -> Result<Vec<T>, Error> {
    let mut result = Vec::new();
    result.try_reserve_exact(n).map_err(|_| Error::InvalidJob)?;
    result.resize(n, v);
    Ok(result)
}

pub(super) fn compile(nodes: &[Node], input: u32, output: u32) -> Result<(Vec<u8>, u32), Error> {
    let mut alloc = Allocator {
        nodes,
        places: array(nodes.len(), Place::default())?,
        reg: [NONE; 64],
        free: AVAILABLE,
        recycled: Vec::new(),
        tls: 0,
        binary: Binary::default(),
    };
    alloc
        .recycled
        .try_reserve_exact(nodes.len())
        .map_err(|_| Error::InvalidJob)?;
    // Mark live dataflow in reverse so unused expressions do not force
    // memory traffic. Record the next consuming instruction per operand.
    let mut after = array(nodes.len(), [usize::MAX; 4])?;
    for (pc, node) in nodes.iter().enumerate().rev() {
        if node.store() || alloc.places[pc].next != 0 {
            for (i, &arg) in node.args.iter().enumerate().rev() {
                if arg != NONE {
                    let next = &mut alloc.places[arg as usize].next;
                    if *next != 0 {
                        after[pc][i] = *next;
                    }
                    *next = pc;
                }
            }
        }
    }
    alloc.binary.base(0, 57, input, 0x81)?;
    alloc.binary.base(1, 60, output, 0x80)?;
    for (pc, node) in nodes.iter().enumerate() {
        if node.args[0] == NONE || !node.store() && alloc.places[pc].next == 0 {
            continue;
        }
        let mut regs = [0; 4];
        let immediate = if matches!(node.op, Op::Eq | Op::Gt | Op::Ge) {
            node.args()
                .enumerate()
                .filter_map(|(i, a)| match nodes[a as usize].op {
                    Op::Literal(bits) => Some((i, bits)),
                    _ => None,
                })
                .min_by_key(|&(_, bits)| bits)
        } else {
            None
        };
        for (i, arg) in node.args().enumerate() {
            if immediate.is_none_or(|(slot, _)| slot != i) {
                regs[i] = alloc.read(arg, pc)?;
            }
        }
        let dst = if node.store() {
            0
        } else {
            alloc.register(pc as u32, pc)?
        };
        alloc.binary.operation(node.op, dst, regs, immediate)?;
        for (i, arg) in node.args().enumerate() {
            alloc.release(arg, after[pc][i]);
        }
    }
    Ok((alloc.binary.finish()?, alloc.tls))
}
