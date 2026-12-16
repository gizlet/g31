//! Schedule all components of a pure arithmetic vector in SSA order.
//! This keeps loop-carried values near their next uses. Per-lane DFS can
//! keep every iteration of one accumulator until another starts.
use super::*;

pub(super) fn arithmetic(e: Expr, r: impl Fn(usize) -> u8, line: usize) -> Result<Alu> {
    Ok(match e {
        Expr::IAdd(x, y) => Alu::Add(r(x), r(y)),
        Expr::ISub(x, y) => Alu::Sub(r(x), r(y)),
        Expr::IMul(x, y) => Alu::Mul(r(x), r(y)),
        Expr::Bitwise(op, x, y) => Alu::Bitwise {
            op,
            left: r(x),
            right: r(y),
        },
        Expr::IntegerToFloat { input, signed } => Alu::IntegerToFloat {
            src: r(input),
            signed,
        },
        Expr::FAdd(x, y) => Alu::FAdd(r(x), r(y)),
        Expr::FSub(x, y) => Alu::FSub(r(x), r(y)),
        Expr::FMul(x, y) => Alu::FMul(r(x), r(y)),
        Expr::Reciprocal(x) => Alu::Reciprocal(r(x)),
        Expr::ReciprocalSqrt(x) => Alu::ReciprocalSqrt(r(x)),
        Expr::Floor(x) => Alu::Floor(r(x)),
        Expr::RoundEven(x) => Alu::RoundEven(r(x)),
        Expr::SinTable(x) => Alu::SinTable(r(x)),
        Expr::CosTable(x) => Alu::CosTable(r(x)),
        Expr::FMin(x, y) => Alu::FMin(r(x), r(y)),
        Expr::FMax(x, y) => Alu::FMax(r(x), r(y)),
        Expr::Fma(x, y, z) => Alu::Fma(r(x), r(y), r(z)),
        _ => return Err(error(line, "invalid graphics instruction type")),
    })
}

fn allocate(free: &mut u16, line: usize) -> Result<u8> {
    if *free == 0 {
        return Err(error(
            line,
            "register pressure exceeds vector graphics limit",
        ));
    }
    let reg = free.trailing_zeros() as u8;
    *free &= !(1 << reg);
    Ok(reg)
}

fn reload(e: Expr) -> bool {
    matches!(e, Expr::Literal(..) | Expr::Input(_, 4..))
}

impl Emitter<'_> {
    fn ensure(&mut self, id: usize, regs: &mut [u8], free: &mut u16) -> Result<()> {
        if regs[id] != u8::MAX {
            return Ok(());
        }
        let line = self.shader.lines[id];
        let dst = allocate(free, line)?;
        match self.shader.nodes[id] {
            Expr::Literal(_, bits) => {
                let op = self.literal(dst, bits, line)?;
                self.emit(op)?;
            }
            Expr::Input(_, slot @ 4..=59) => self.emit(Op::Push {
                dst,
                word: self.uniform_map[usize::from(slot - 4)],
            })?,
            Expr::Input(_, _) if self.shader.stage == Stage::Vertex => {
                // Attribute loads may replace r8..11. They cannot touch
                // this schedule's live temporaries outside that bank.
                self.scalar_with(id, dst, 0)?;
            }
            _ => return Err(error(line, "unsupported vector shader input")),
        }
        regs[id] = dst;
        Ok(())
    }

    pub(super) fn pack_joint(&mut self, value: Value) -> Result<()> {
        let source = self.shader;
        let roots = &value.idx[..value.len];
        let vertex = source.stage == Stage::Vertex;
        if roots.is_empty() || roots.len() > 4 {
            return Err(error(1, "expected a pure arithmetic vector"));
        }
        let mut free = if vertex { 0xf0ffu16 } else { u16::MAX };
        let mut uses = reserve(source.nodes.len()).map_err(|_| error(1, "out of memory"))?;
        let mut regs = reserve(source.nodes.len()).map_err(|_| error(1, "out of memory"))?;
        uses.resize(source.nodes.len(), 0u16);
        regs.resize(source.nodes.len(), u8::MAX);
        for &root in roots {
            uses[root] += 1;
        }
        let mut fixed = 0u16;
        for (i, &node) in source.nodes.iter().enumerate().rev() {
            if uses[i] == 0 {
                continue;
            }
            if let Expr::Input(_, slot @ 0..4) = node {
                let r = 8 + slot;
                if fixed & (1 << r) != 0 {
                    return Err(error(source.lines[i], "duplicate vector input"));
                }
                fixed |= 1 << r;
                free &= !(1 << r);
                regs[i] = r;
            }
            for s in node.sources() {
                uses[s] += 1;
            }
        }
        for (i, &node) in source.nodes.iter().enumerate() {
            if uses[i] == 0 || matches!(node, Expr::Input(..) | Expr::Literal(..)) {
                continue;
            }
            for s in node.sources() {
                self.ensure(s, &mut regs, &mut free)?;
            }
            let line = source.lines[i];
            let op = arithmetic(node, |s| regs[s], line)?;
            // One clause reads every port before writing its result.
            // Rematerialize FAU literals and uniform or attribute inputs.
            for s in node.sources() {
                uses[s] -= 1;
                let r = regs[s];
                if r != u8::MAX && (uses[s] == 0 || reload(source.nodes[s])) {
                    if !vertex || !(8..12).contains(&r) {
                        free |= 1 << r;
                    }
                    regs[s] = u8::MAX;
                }
            }
            let dst = allocate(&mut free, line)?;
            self.emit(Op::Arithmetic { dst, op })?;
            regs[i] = dst;
        }
        // Parallel copy. Evacuate results in the output bank before any
        // destination overwrites another live lane or a repeated swizzle.
        free &= !15;
        for &root in roots {
            self.ensure(root, &mut regs, &mut free)?;
            let src = regs[root];
            if src < 4 {
                let dst = allocate(&mut free, source.lines[root])?;
                self.emit(Op::Move { dst, src })?;
                regs[root] = dst;
            }
        }
        for dst in 0..4 {
            let src = regs[*roots.get(usize::from(dst)).unwrap_or(&roots[0])];
            self.emit(Op::Move { dst, src })?;
        }
        Ok(())
    }
}
