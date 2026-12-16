use super::{Error, Expr, Kernel, MAX_INPUT_WORDS, MAX_NODES, SOURCE_WORDS};
use crate::isa::{ADD_NOP, Alu, FMA_NOP, PREFETCH_PADDING, clause, full_alu, full_ports};

const NEXT: u128 = (3 << 11) | (1 << 16);
const STORE: u128 = 6;
const MAX_CLAUSES: usize = 4096;
mod load;

impl Expr {
    fn sources(self) -> impl Iterator<Item = usize> {
        let none = usize::MAX;
        let (slots, n) = match self {
            Self::Add(x, y) | Self::Sub(x, y) | Self::Mul(x, y) => ([x, y, none], 2),
            Self::Fma(x, y, z) => ([x, y, z], 3),
            _ => ([none; 3], 0),
        };
        slots.into_iter().take(n)
    }
}
struct Builder {
    code: Vec<u8>,
    lanes: u8,
    inputs: usize,
    literals: Vec<u32>,
}
impl Builder {
    fn extra_words(&self) -> usize {
        usize::from(self.lanes != 0) * SOURCE_WORDS
    }
    fn emit(&mut self, bytes: [u8; 16]) -> Result<(), Error> {
        if self.code.len() >= MAX_CLAUSES * 16 {
            return Err(Error::InvalidJob);
        }
        self.code
            .try_reserve(16)
            .map_err(|_| Error::InvalidScratch)?;
        self.code.extend_from_slice(&bytes);
        Ok(())
    }
    fn alu(&mut self, dst: u8, op: Alu) -> Result<(), Error> {
        self.emit(full_alu(dst, op)?)
    }
    fn literal(&mut self, bits: u32) -> Result<u8, Error> {
        if let Some(i) = [0, 1f32.to_bits(), 255f32.to_bits()]
            .iter()
            .position(|x| *x == bits)
        {
            return Ok(11 + i as u8);
        }
        let slot = if let Some(i) = self.literals.iter().position(|x| *x == bits) {
            i
        } else {
            if self.extra_words() + self.inputs + self.literals.len() >= MAX_INPUT_WORDS {
                return Err(Error::InvalidUniform);
            }
            self.literals.push(bits);
            self.literals.len() - 1
        };
        Ok((14 + self.extra_words() + self.inputs + slot) as u8)
    }

    fn channel(&mut self, nodes: &[Expr], root: usize) -> Result<(), Error> {
        let mut refs = [0u16; MAX_NODES];
        let mut regs = [0u8; MAX_NODES];
        refs[root] = 1;
        for i in (0..=root).rev() {
            if refs[i] > 0 {
                for src in nodes[i].sources() {
                    refs[src] += 1;
                }
            }
        }
        // Hold r0 for packed RGBA and r1 for clamp constants. Only the
        // low sixteen work registers are used in the 32-register mode.
        let mut used = 3u16 | (u16::from(self.lanes) << 12);
        for (i, &expr) in nodes[..=root].iter().enumerate() {
            if refs[i] == 0 {
                continue;
            }
            if let Expr::Load(lane) = expr {
                regs[i] = 12 + lane;
                continue;
            }
            let dst = used.trailing_ones() as u8;
            if dst >= 16 {
                return Err(Error::InvalidRegister);
            }
            used |= 1 << dst;
            let op = match expr {
                Expr::X | Expr::Y => Alu::IntegerToFloat {
                    src: if expr == Expr::X { 60 } else { 61 },
                    signed: false,
                },
                Expr::Literal(bits) => Alu::Uniform(self.literal(bits)?),
                Expr::Uniform(slot) => Alu::Uniform(14 + self.extra_words() as u8 + slot),
                Expr::Load(_) => unreachable!(),
                Expr::Add(x, y) => Alu::FAdd(regs[x], regs[y]),
                Expr::Sub(x, y) => Alu::FSub(regs[x], regs[y]),
                Expr::Mul(x, y) => Alu::FMul(regs[x], regs[y]),
                Expr::Fma(x, y, z) => Alu::Fma(regs[x], regs[y], regs[z]),
            };
            self.alu(dst, op)?;
            for src in expr.sources() {
                refs[src] -= 1;
                if refs[src] == 0 && !matches!(nodes[src], Expr::Load(_)) {
                    used &= !(1 << regs[src]);
                }
            }
            regs[i] = dst;
        }
        // Never clamp or pack a shared source register in place.
        let lane = if matches!(nodes[root], Expr::Load(_)) {
            let (r, s) = full_ports(2, &[regs[root]], false)?;
            self.emit(clause(r, 0x701968 | s, ADD_NOP, NEXT))?;
            2
        } else {
            regs[root]
        };
        for (slot, op) in [
            (11, Alu::FMax(lane, 1)),
            (12, Alu::FMin(lane, 1)),
            (13, Alu::FMul(lane, 1)),
        ] {
            self.alu(1, Alu::Uniform(slot))?;
            self.alu(lane, op)?;
        }
        // ADD.F32_TO_U32.rte then FMA.LSHIFT_OR.i32 r0,r0,lane,#8.
        let (r, s) = full_ports(lane, &[lane], true)?;
        self.emit(clause(r, FMA_NOP, 0x3c988 | s, NEXT))?;
        let (r, s) = full_ports(0, &[0, lane], false)?;
        self.emit(clause(r | 0x86, 0x317000 | s | 4 << 6, ADD_NOP, NEXT))
    }

    fn select(&mut self, coord: u8, fallback: u8, high: bool) -> Result<(), Error> {
        // CSEL.u32.ge r2, coord, u2.{x,y}, fallback, r2. The comparison
        // may only read port 0 or 1. Reserve port 2 for the final source.
        let (r, s) = full_ports(2, &[coord, fallback, 2], false)?;
        let op = 0x2e7000 | (s & 7) | (4 + u32::from(high)) << 3 | (s & !7) << 3;
        let header = if high {
            NEXT | 1 << 24 | STORE << 40
        } else {
            NEXT
        };
        self.emit(clause(r | 0x82, op, ADD_NOP, header))
    }

    fn store(&mut self) -> Result<(), Error> {
        // All VA additions stay in low words for live addresses. No
        // memory operation is issued for either discarded candidate.
        let (r, s) = full_ports(1, &[60], false)?;
        self.emit(clause(
            r | 0x85,
            0x317000 | s | 3 << 3 | 5 << 6,
            ADD_NOP,
            NEXT,
        ))?;
        let (r, _) = full_ports(2, &[], false)?;
        self.emit(clause(r | 0x80, 0x70196c, ADD_NOP, NEXT))?;
        self.alu(3, Alu::Uniform(4))?;
        self.alu(3, Alu::Mul(61, 3))?;
        self.alu(2, Alu::Add(2, 3))?;
        self.alu(2, Alu::Add(2, 1))?;
        self.alu(4, Alu::Uniform(0))?;
        self.alu(4, Alu::Add(4, 1))?;
        // Right strip: y * (grid_width - width) + (x - width).
        // Bottom: y * grid_width + x - width * height. The latter
        // follows every right-edge word and wins in the lower right.
        for (dst, step, bias) in [(5, 6, 7), (6, 5, 8)] {
            self.alu(dst, Alu::Uniform(step))?;
            self.alu(dst, Alu::Mul(61, dst))?;
            self.alu(dst, Alu::Add(dst, 4))?;
            self.alu(7, Alu::Uniform(bias))?;
            self.alu(dst, Alu::Sub(dst, 7))?;
        }
        self.select(60, 5, false)?;
        self.select(61, 6, true)?;
        // STORE.i32 @r0 to the selected r2 low word and the zero upper
        // half of the verified output address at u0.w1.
        self.emit(clause(
            0x80 | (2 << 20) | (32 << 25),
            FMA_NOP,
            0x62c68,
            STORE << 35,
        ))
    }
}

pub(super) fn compile(nodes: &[Expr], outputs: [usize; 4]) -> Result<Kernel, Error> {
    if nodes.len() > MAX_NODES || outputs.iter().any(|i| *i >= nodes.len()) {
        return Err(Error::InvalidJob);
    }
    let mut inputs = 0;
    for (i, &expr) in nodes.iter().enumerate() {
        if expr.sources().any(|s| s >= i) || matches!(expr, Expr::Load(4..)) {
            return Err(Error::InvalidJob);
        }
        if let Expr::Uniform(slot) = expr {
            inputs = inputs.max(usize::from(slot) + 1);
            if inputs > MAX_INPUT_WORDS {
                return Err(Error::InvalidUniform);
            }
        }
    }
    let mut live = [false; MAX_NODES];
    for i in outputs {
        live[i] = true;
    }
    let mut lanes = 0;
    for (i, expr) in nodes.iter().enumerate().rev() {
        if live[i] {
            if let Expr::Load(lane) = *expr {
                lanes |= 1u8 << lane;
            }
            for s in expr.sources() {
                live[s] = true;
            }
        }
    }
    let mut b = Builder {
        code: Vec::new(),
        lanes,
        inputs,
        literals: Vec::new(),
    };
    if inputs + b.extra_words() > MAX_INPUT_WORDS {
        return Err(Error::InvalidUniform);
    }
    b.literals
        .try_reserve_exact(MAX_INPUT_WORDS)
        .map_err(|_| Error::InvalidScratch)?;
    if lanes != 0 {
        b.load()?;
    }
    let body = b.code.len();
    b.alu(0, Alu::Uniform(11))?;
    for root in outputs.into_iter().rev() {
        b.channel(nodes, root)?;
    }
    b.store()?;
    b.code
        .try_reserve_exact(PREFETCH_PADDING)
        .map_err(|_| Error::InvalidScratch)?;
    b.code.resize(b.code.len() + PREFETCH_PADDING, 0);
    let unbound = if lanes != 0 {
        // Same register allocation and FAU slots as the bound program.
        // Unbound reads return zero, without any memory transaction.
        let mut code = Vec::new();
        code.try_reserve_exact(b.code.len())
            .map_err(|_| Error::InvalidScratch)?;
        for lane in 0..4 {
            if lanes & (1 << lane) != 0 {
                code.extend_from_slice(&full_alu(12 + lane, Alu::Uniform(11))?);
            }
        }
        code.extend_from_slice(&b.code[body..]);
        Some(code.into())
    } else {
        None
    };
    Ok(Kernel {
        code: b.code.into(),
        unbound,
        inputs,
        literals: b.literals,
    })
}
