//! Fast SSA optimization pass for GLSL graphics shaders (opt-in via `enable_fast_opt`).
//!
//! Performs:
//! 1. Full FP32 constant folding (including `sin`, `cos`, `inversesqrt`, `recip`,
//!    `floor`, `roundEven`, `min`, `max`).
//! 2. Compact shared Bifrost v7 trig lowering (`FMA(x, 2/pi, 0x49400000)` +
//!    `FSIN_TABLE.u6`/`FCOS_TABLE.u6` + 2nd-order Taylor, sharing all common terms
//!    between `sin(x)` and `cos(x)` on the same argument).
//! 3. Algebraic simplification, constant-factor reassociation/distribution,
//!    `mix` simplification, and FMA / FNMA contraction.
//! 4. Commutative canonicalization (non-literal first, literal second) and GVN/CSE.
//! 5. Reachability-based dead-code elimination and node compaction.
use super::*;
use crate::Type;
use std::collections::HashMap;

const SINCOS_BIAS: f32 = f32::from_bits(0x4940_0000); // 1.5 * 2^19 = 786432.0
const FRAC_2_PI: f32 = std::f32::consts::FRAC_2_PI;
const NEG_FRAC_PI_2: f32 = -std::f32::consts::FRAC_PI_2;

#[derive(Clone, Copy)]
struct SharedTrig {
    sin_tbl: usize,
    cos_tbl: usize,
    e: usize,
    m: usize,
}

struct Builder {
    nodes: Vec<Expr>,
    lines: Vec<usize>,
    gvn: HashMap<Expr, usize>,
}

impl Builder {
    fn new(cap: usize) -> Option<Self> {
        let mut nodes = Vec::new();
        let mut lines = Vec::new();
        let mut gvn = HashMap::new();
        nodes.try_reserve(cap).ok()?;
        lines.try_reserve(cap).ok()?;
        gvn.try_reserve(cap).ok()?;
        Some(Self { nodes, lines, gvn })
    }

    fn push(&mut self, expr: Expr, line: usize) -> Option<usize> {
        let expr = self.canonical(expr);
        if let Some(&id) = self.gvn.get(&expr) {
            return Some(id);
        }
        if self.nodes.len() >= super::MAX_NODES {
            return None;
        }
        let id = self.nodes.len();
        self.nodes.push(expr);
        self.lines.push(line);
        self.gvn.insert(expr, id);
        Some(id)
    }

    fn lit(&mut self, v: f32, line: usize) -> Option<usize> {
        let bits = if v == 0.0 { 0 } else { v.to_bits() };
        self.push(Expr::Literal(Type::F32, bits), line)
    }

    fn lit_bits(&mut self, bits: u32, line: usize) -> Option<usize> {
        self.push(Expr::Literal(Type::F32, bits), line)
    }

    fn f32_val(&self, id: usize) -> Option<f32> {
        match self.nodes[id] {
            Expr::Literal(Type::F32, bits) => {
                let v = f32::from_bits(bits);
                v.is_finite().then_some(v)
            }
            _ => None,
        }
    }

    fn is_lit(&self, id: usize) -> bool {
        matches!(self.nodes[id], Expr::Literal(Type::F32, _))
    }

    fn order_pair(&self, a: usize, b: usize) -> (usize, usize) {
        let rank = |id: usize| -> u8 {
            match self.nodes[id] {
                Expr::Literal(Type::F32, _) => 3,
                Expr::Input(_, 4..=59) => 2,
                Expr::Input(_, 0..4) => 0,
                _ => 1,
            }
        };
        let (ra, rb) = (rank(a), rank(b));
        if ra < rb || (ra == rb && a <= b) {
            (a, b)
        } else {
            (b, a)
        }
    }

    fn canonical(&self, expr: Expr) -> Expr {
        use Expr::*;
        match expr {
            FAdd(a, b) => {
                let (x, y) = self.order_pair(a, b);
                FAdd(x, y)
            }
            FMul(a, b) => {
                let (x, y) = self.order_pair(a, b);
                FMul(x, y)
            }
            FMin(a, b) => {
                let (x, y) = self.order_pair(a, b);
                FMin(x, y)
            }
            FMax(a, b) => {
                let (x, y) = self.order_pair(a, b);
                FMax(x, y)
            }
            Fma(a, b, c) => {
                let (x, y) = self.order_pair(a, b);
                Fma(x, y, c)
            }
            FNma(a, b, c) => {
                let (x, y) = self.order_pair(a, b);
                FNma(x, y, c)
            }
            other => other,
        }
    }

    fn eval_const(&self, expr: Expr) -> Option<f32> {
        use Expr::*;
        let res = match expr {
            Literal(Type::F32, bits) => f32::from_bits(bits),
            IntegerToFloat { input, signed } => match self.nodes[input] {
                Literal(Type::I32 | Type::U32, w) => {
                    if signed {
                        w as i32 as f32
                    } else {
                        w as f32
                    }
                }
                _ => return None,
            },
            FAdd(a, b) => self.f32_val(a)? + self.f32_val(b)?,
            FSub(a, b) => self.f32_val(a)? - self.f32_val(b)?,
            FMul(a, b) => self.f32_val(a)? * self.f32_val(b)?,
            Fma(a, b, c) => self.f32_val(a)?.mul_add(self.f32_val(b)?, self.f32_val(c)?),
            FNma(a, b, c) => (-self.f32_val(a)?).mul_add(self.f32_val(b)?, self.f32_val(c)?),
            Reciprocal(a) => {
                let x = self.f32_val(a)?;
                if x == 0.0 {
                    return None;
                }
                1.0 / x
            }
            ReciprocalSqrt(a) => {
                let x = self.f32_val(a)?;
                if x <= 0.0 {
                    return None;
                }
                (1.0 / f64::from(x).sqrt()) as f32
            }
            Floor(a) => self.f32_val(a)?.floor(),
            RoundEven(a) => self.f32_val(a)?.round_ties_even(),
            FMin(a, b) => self.f32_val(a)?.min(self.f32_val(b)?),
            FMax(a, b) => self.f32_val(a)?.max(self.f32_val(b)?),
            SinTable(a) => {
                let Expr::Literal(Type::F32, bits) = self.nodes[a] else {
                    return None;
                };
                let k = (bits & 63) as f64;
                (k * std::f64::consts::PI / 32.0).sin() as f32
            }
            CosTable(a) => {
                let Expr::Literal(Type::F32, bits) = self.nodes[a] else {
                    return None;
                };
                let k = (bits & 63) as f64;
                (k * std::f64::consts::PI / 32.0).cos() as f32
            }
            _ => return None,
        };
        res.is_finite().then_some(res)
    }

    fn emit_fast_trig(
        &mut self,
        x: usize,
        cosine: bool,
        line: usize,
        cache: &mut HashMap<usize, SharedTrig>,
    ) -> Option<usize> {
        if let Some(xv) = self.f32_val(x) {
            let v = if cosine {
                f64::from(xv).cos() as f32
            } else {
                f64::from(xv).sin() as f32
            };
            return self.lit(v, line);
        }
        let shared = if let Some(&s) = cache.get(&x) {
            s
        } else {
            let k_2_pi = self.lit(FRAC_2_PI, line)?;
            let bias = self.lit_bits(SINCOS_BIAS.to_bits(), line)?;
            let k_mpi2 = self.lit(NEG_FRAC_PI_2, line)?;
            let neg_half = self.lit(-0.5, line)?;
            let one = self.lit(1.0, line)?;

            let idx = self.push(Expr::Fma(x, k_2_pi, bias), line)?;
            let coarse = self.push(Expr::FSub(idx, bias), line)?;
            let e = self.push(Expr::Fma(coarse, k_mpi2, x), line)?;
            let sin_tbl = self.push(Expr::SinTable(idx), line)?;
            let cos_tbl = self.push(Expr::CosTable(idx), line)?;
            let e2 = self.push(Expr::FMul(e, e), line)?;
            let m = self.push(Expr::Fma(e2, neg_half, one), line)?;
            let s = SharedTrig {
                sin_tbl,
                cos_tbl,
                e,
                m,
            };
            cache.insert(x, s);
            s
        };
        if cosine {
            let base = self.push(Expr::FMul(shared.cos_tbl, shared.m), line)?;
            self.push(Expr::FNma(shared.e, shared.sin_tbl, base), line)
        } else {
            let base = self.push(Expr::FMul(shared.sin_tbl, shared.m), line)?;
            self.push(Expr::Fma(shared.e, shared.cos_tbl, base), line)
        }
    }

    fn simplify(&mut self, expr: Expr, line: usize, uses: &[u32]) -> Option<usize> {
        use Expr::*;
        if let Some(v) = self.eval_const(expr) {
            return self.lit(v, line);
        }
        match expr {
            FMul(a, b) => {
                let (x, y) = self.order_pair(a, b);
                if let Some(c) = self.f32_val(y) {
                    if c == 0.0 {
                        return self.lit(0.0, line);
                    }
                    if c == 1.0 {
                        return Some(x);
                    }
                    // (u * c1) * c2 -> u * (c1 * c2)
                    if let FMul(u, v) = self.nodes[x]
                        && let Some(c1) = self.f32_val(v)
                    {
                        let prod = c1 * c;
                        if prod.is_finite() {
                            let k = self.lit(prod, line)?;
                            return self.simplify(FMul(u, k), line, uses);
                        }
                    }
                    // (u + c1) * c2 -> Fma(u, c2, c1 * c2)
                    if let FAdd(u, v) = self.nodes[x]
                        && let Some(c1) = self.f32_val(v)
                    {
                        let bias = c1 * c;
                        if bias.is_finite() {
                            let b_id = self.lit(bias, line)?;
                            return self.simplify(Fma(u, y, b_id), line, uses);
                        }
                    }
                    // (a * c1 + b * c2) * c3 -> a * (c1 * c3) + b * (c2 * c3)
                    if let FAdd(lhs, rhs) = self.nodes[x]
                        && let (FMul(p, cp), FMul(q, cq)) = (self.nodes[lhs], self.nodes[rhs])
                        && let (Some(c1), Some(c2)) = (self.f32_val(cp), self.f32_val(cq))
                    {
                        let (k1, k2) = (c1 * c, c2 * c);
                        if k1.is_finite() && k2.is_finite() {
                            let l1 = self.lit(k1, line)?;
                            let l2 = self.lit(k2, line)?;
                            let m1 = self.simplify(FMul(p, l1), line, uses)?;
                            let m2 = self.simplify(FMul(q, l2), line, uses)?;
                            return self.simplify(FAdd(m1, m2), line, uses);
                        }
                    }
                    // Fma(p, c1, q * c2) * c3 -> Fma(p, c1*c3, q*(c2*c3))
                    if let Fma(p, cp, rhs) = self.nodes[x]
                        && let (Some(c1), FMul(q, cq)) = (self.f32_val(cp), self.nodes[rhs])
                        && let Some(c2) = self.f32_val(cq)
                    {
                        let (k1, k2) = (c1 * c, c2 * c);
                        if k1.is_finite() && k2.is_finite() {
                            let l1 = self.lit(k1, line)?;
                            let l2 = self.lit(k2, line)?;
                            let m2 = self.simplify(FMul(q, l2), line, uses)?;
                            return self.simplify(Fma(p, l1, m2), line, uses);
                        }
                    }
                    // Fma(p, c1, Fma(q, c2, c3)) * c4 -> Fma(p, c1*c4, Fma(q, c2*c4, c3*c4))
                    if let Fma(p, cp, rhs) = self.nodes[x]
                        && let (Some(c1), Fma(q, cq, cb)) = (self.f32_val(cp), self.nodes[rhs])
                        && let (Some(c2), Some(c3)) = (self.f32_val(cq), self.f32_val(cb))
                    {
                        let (k1, k2, k3) = (c1 * c, c2 * c, c3 * c);
                        if k1.is_finite() && k2.is_finite() && k3.is_finite() {
                            let l1 = self.lit(k1, line)?;
                            let l2 = self.lit(k2, line)?;
                            let l3 = self.lit(k3, line)?;
                            let inner = self.simplify(Fma(q, l2, l3), line, uses)?;
                            return self.simplify(Fma(p, l1, inner), line, uses);
                        }
                    }
                    // Fma(p, c1, c2) * c3 -> Fma(p, c1*c3, c2*c3)
                    if let Fma(p, cp, cb) = self.nodes[x]
                        && let (Some(c1), Some(c2)) = (self.f32_val(cp), self.f32_val(cb))
                    {
                        let (k1, k2) = (c1 * c, c2 * c);
                        if k1.is_finite() && k2.is_finite() {
                            let l1 = self.lit(k1, line)?;
                            let l2 = self.lit(k2, line)?;
                            return self.simplify(Fma(p, l1, l2), line, uses);
                        }
                    }
                }
                self.push(FMul(x, y), line)
            }
            FSub(a, b) => {
                if a == b {
                    return self.lit(0.0, line);
                }
                if let Some(c) = self.f32_val(b) {
                    if c == 0.0 {
                        return Some(a);
                    }
                    if c.to_bits() != SINCOS_BIAS.to_bits() {
                        let neg = self.lit(-c, line)?;
                        return self.simplify(FAdd(a, neg), line, uses);
                    }
                }
                // c - (p * q) -> Fma(p, -q, c) if const else FNma(p, q, c)
                if let FMul(p, q) = self.nodes[b] {
                    if let Some(cq) = self.f32_val(q) {
                        let nq = self.lit(-cq, line)?;
                        return self.simplify(Fma(p, nq, a), line, uses);
                    }
                    if let Some(cp) = self.f32_val(p) {
                        let np = self.lit(-cp, line)?;
                        return self.simplify(Fma(q, np, a), line, uses);
                    }
                    return self.push(FNma(p, q, a), line);
                }
                self.push(FSub(a, b), line)
            }
            FAdd(a, b) => {
                let (x, y) = self.order_pair(a, b);
                if let Some(c) = self.f32_val(y) {
                    if c == 0.0 {
                        return Some(x);
                    }
                    // (u + c1) + c2 -> u + (c1 + c2)
                    if let FAdd(u, v) = self.nodes[x]
                        && let Some(c1) = self.f32_val(v)
                    {
                        let sum = c1 + c;
                        if sum.is_finite() {
                            let k = self.lit(sum, line)?;
                            return self.simplify(FAdd(u, k), line, uses);
                        }
                    }
                    // Fma(p, q, c1) + c2 -> Fma(p, q, c1 + c2)
                    if let Fma(p, q, v) = self.nodes[x]
                        && let Some(c1) = self.f32_val(v)
                    {
                        let sum = c1 + c;
                        if sum.is_finite() {
                            let k = self.lit(sum, line)?;
                            return self.simplify(Fma(p, q, k), line, uses);
                        }
                    }
                }
                // mix(xv, yv, f) pattern: FMul(xv, FSub(1.0, f)) + FMul(yv, f)
                // Also handles post-canonicalization: FSub(1.0, f) may be FAdd(FMul(f, -1), 1)
                for (left, right) in [(x, y), (y, x)] {
                    if let (FMul(p1, p2), FMul(q1, q2)) = (self.nodes[left], self.nodes[right]) {
                        let mut matched = None;
                        for (xv, omf) in [(p1, p2), (p2, p1)] {
                            if let FSub(one_id, f_id) = self.nodes[omf]
                                && self.f32_val(one_id) == Some(1.0)
                            {
                                if q1 == f_id {
                                    matched = Some((xv, q2, f_id));
                                    break;
                                } else if q2 == f_id {
                                    matched = Some((xv, q1, f_id));
                                    break;
                                }
                            }
                        }
                        if let Some((xv, yv, f_id)) = matched {
                            let diff = self.simplify(FSub(yv, xv), line, uses)?;
                            return self.simplify(Fma(f_id, diff, xv), line, uses);
                        }
                    }
                }
                // FMA contraction: FMul(p, q) + other -> Fma(p, q, other)
                // Also handles (-u) * v + other -> FNma(u, v, other)
                let neg_of = |id: usize| -> Option<usize> {
                    match self.nodes[id] {
                        FSub(z, u) if self.f32_val(z) == Some(0.0) => Some(u),
                        FMul(u, m) if self.f32_val(m) == Some(-1.0) => Some(u),
                        _ => None,
                    }
                };
                for (lhs, rhs) in [(x, y), (y, x)] {
                    if let FMul(p, q) = self.nodes[lhs] {
                        if let Some(u) = neg_of(p) {
                            return self.simplify(FNma(u, q, rhs), line, uses);
                        }
                        if let Some(u) = neg_of(q) {
                            return self.simplify(FNma(p, u, rhs), line, uses);
                        }
                    }
                }
                // Prefer contracting a side whose FMul involves a literal (so FmaPair/FmaLiterals can trigger)
                // or has a single use.
                let prefer_mul = |id: usize| -> Option<(usize, usize, bool)> {
                    if let FMul(p, q) = self.nodes[id] {
                        let has_lit = self.is_lit(p) || self.is_lit(q);
                        let single = uses.get(id).copied().unwrap_or(1) <= 1;
                        if has_lit || single {
                            return Some((p, q, has_lit));
                        }
                    }
                    None
                };
                match (prefer_mul(x), prefer_mul(y)) {
                    (Some((p, q, true)), _) => return self.simplify(Fma(p, q, y), line, uses),
                    (_, Some((p, q, true))) => return self.simplify(Fma(p, q, x), line, uses),
                    (Some((p, q, false)), _) => return self.simplify(Fma(p, q, y), line, uses),
                    (_, Some((p, q, false))) => return self.simplify(Fma(p, q, x), line, uses),
                    (None, None) => {}
                }
                // Push addend into a single-use FMA chain ending in FMul or constant bias:
                // e.g. Fma(p, c1, Fma(q, c2, k1)) + Fma(u, k2, k3) -> Fma(p, c1, Fma(q, c2, Fma(u, k2, k1+k3)))
                if let Some(absorbed) = self.try_absorb_add(x, y, line, uses, 4) {
                    return Some(absorbed);
                }
                if let Some(absorbed) = self.try_absorb_add(y, x, line, uses, 4) {
                    return Some(absorbed);
                }
                self.push(FAdd(x, y), line)
            }
            Fma(a, b, c) => {
                let (x, y) = self.order_pair(a, b);
                if let Some(cv) = self.f32_val(y) {
                    if cv == 0.0 {
                        return Some(c);
                    }
                    if cv == 1.0 {
                        return self.simplify(FAdd(x, c), line, uses);
                    }
                    // Fma(u * c1, c2, c) -> Fma(u, c1 * c2, c)
                    if let FMul(u, v) = self.nodes[x]
                        && let Some(c1) = self.f32_val(v)
                    {
                        let prod = c1 * cv;
                        if prod.is_finite() {
                            let k = self.lit(prod, line)?;
                            return self.simplify(Fma(u, k, c), line, uses);
                        }
                    }
                }
                if self.f32_val(c) == Some(0.0) {
                    return self.simplify(FMul(x, y), line, uses);
                }
                self.push(Fma(x, y, c), line)
            }
            FNma(a, b, c) => {
                let (x, y) = self.order_pair(a, b);
                if let Some(cv) = self.f32_val(y) {
                    let neg = self.lit(-cv, line)?;
                    return self.simplify(Fma(x, neg, c), line, uses);
                }
                self.push(FNma(x, y, c), line)
            }
            other => self.push(other, line),
        }
    }

    fn try_absorb_add(
        &mut self,
        chain: usize,
        addend: usize,
        line: usize,
        uses: &[u32],
        depth: u8,
    ) -> Option<usize> {
        if depth == 0 || uses.get(chain).copied().unwrap_or(2) > 1 {
            return None;
        }
        match self.nodes[chain] {
            Expr::FMul(p, q) => self.simplify(Expr::Fma(p, q, addend), line, uses),
            Expr::Fma(a, b, c) => {
                if let Some(c1) = self.f32_val(c) {
                    if let Some(c2) = self.f32_val(addend) {
                        let sum = c1 + c2;
                        if sum.is_finite() {
                            let k = self.lit(sum, line)?;
                            return self.simplify(Expr::Fma(a, b, k), line, uses);
                        }
                    }
                    // Fma(a, b, c1) + Fma(u, v, c2) -> Fma(a, b, Fma(u, v, c1 + c2))
                    if uses.get(addend).copied().unwrap_or(2) <= 1
                        && let Expr::Fma(u, v, c2_id) = self.nodes[addend]
                        && let Some(c2) = self.f32_val(c2_id)
                    {
                        let sum = c1 + c2;
                        if sum.is_finite() {
                            let k = self.lit(sum, line)?;
                            let inner = self.simplify(Expr::Fma(u, v, k), line, uses)?;
                            return self.simplify(Expr::Fma(a, b, inner), line, uses);
                        }
                    }
                    // Fma(a, b, c1) + FMul(u, v) -> Fma(a, b, Fma(u, v, c1))
                    if uses.get(addend).copied().unwrap_or(2) <= 1
                        && let Expr::FMul(u, v) = self.nodes[addend]
                    {
                        let inner = self.simplify(Expr::Fma(u, v, c), line, uses)?;
                        return self.simplify(Expr::Fma(a, b, inner), line, uses);
                    }
                }
                let new_c = self.try_absorb_add(c, addend, line, uses, depth - 1)?;
                self.simplify(Expr::Fma(a, b, new_c), line, uses)
            }
            _ => None,
        }
    }
}

fn count_uses(nodes: &[Expr], roots: &[usize]) -> Vec<u32> {
    let mut uses = vec![0u32; nodes.len()];
    for &e in nodes {
        for s in e.sources() {
            if let Some(slot) = uses.get_mut(s) {
                *slot = slot.saturating_add(1);
            }
        }
    }
    for &r in roots {
        if let Some(slot) = uses.get_mut(r) {
            *slot = slot.saturating_add(1);
        }
    }
    uses
}

fn run_pass(
    nodes: &[Expr],
    lines: &[usize],
    roots: &mut [usize],
) -> Option<(Vec<Expr>, Vec<usize>)> {
    let mut b = Builder::new(nodes.len().min(super::MAX_NODES))?;
    let mut map = vec![0usize; nodes.len()];
    let old_uses = count_uses(nodes, roots);
    let mut new_uses = Vec::new();
    for (i, &e) in nodes.iter().enumerate() {
        let remapped = e.remap(&map);
        let id = b.simplify(remapped, lines[i], &new_uses)?;
        map[i] = id;
        if new_uses.len() <= b.nodes.len() {
            new_uses.resize(b.nodes.len(), 0);
        }
        new_uses[id] = new_uses[id].saturating_add(old_uses[i]);
    }
    for r in roots.iter_mut() {
        *r = map[*r];
    }
    Some((b.nodes, b.lines))
}

fn compact_live(
    nodes: &[Expr],
    lines: &[usize],
    roots: &mut [usize],
) -> Option<(Vec<Expr>, Vec<usize>)> {
    let mut live = vec![false; nodes.len()];
    for &r in roots.iter() {
        if r < live.len() {
            live[r] = true;
        }
    }
    for i in (0..nodes.len()).rev() {
        if !live[i] {
            continue;
        }
        for s in nodes[i].sources() {
            live[s] = true;
        }
    }
    let count = live.iter().filter(|&&v| v).count();
    let mut out_nodes = Vec::new();
    let mut out_lines = Vec::new();
    out_nodes.try_reserve_exact(count).ok()?;
    out_lines.try_reserve_exact(count).ok()?;
    let mut map = vec![0usize; nodes.len()];
    for i in 0..nodes.len() {
        if !live[i] {
            continue;
        }
        let id = out_nodes.len();
        map[i] = id;
        out_nodes.push(nodes[i].remap(&map));
        out_lines.push(lines[i]);
    }
    for r in roots.iter_mut() {
        *r = map[*r];
    }
    Some((out_nodes, out_lines))
}

fn collect_roots(shader: &Shader<'_>) -> Vec<usize> {
    let mut roots = Vec::new();
    roots.extend_from_slice(&shader.main.idx[..shader.main.len]);
    if let Some(v) = shader.varying {
        roots.extend_from_slice(&v.idx[..v.len]);
    }
    for (_, val) in &shader.extra {
        if let Some(v) = val {
            roots.extend_from_slice(&v.idx[..v.len]);
        }
    }
    for entry in &shader.outputs.entries {
        if let Some(v) = entry.value {
            roots.extend_from_slice(&v.idx[..v.len]);
        }
    }
    for d in &shader.discards {
        roots.push(d.left);
        roots.push(d.right);
    }
    if let Some(ps) = shader.point_size {
        roots.push(ps);
    }
    for c in shader.clip.into_iter().flatten() {
        roots.push(c);
    }
    roots
}

fn write_roots(shader: &mut Shader<'_>, roots: &[usize]) {
    let mut at = 0usize;
    let mut next = || {
        let v = roots[at];
        at += 1;
        v
    };
    for lane in &mut shader.main.idx[..shader.main.len] {
        *lane = next();
    }
    if let Some(v) = &mut shader.varying {
        for lane in &mut v.idx[..v.len] {
            *lane = next();
        }
    }
    for (_, val) in &mut shader.extra {
        if let Some(v) = val {
            for lane in &mut v.idx[..v.len] {
                *lane = next();
            }
        }
    }
    for entry in &mut shader.outputs.entries {
        if let Some(v) = &mut entry.value {
            for lane in &mut v.idx[..v.len] {
                *lane = next();
            }
        }
    }
    for d in &mut shader.discards {
        d.left = next();
        d.right = next();
    }
    if let Some(ps) = &mut shader.point_size {
        *ps = next();
    }
    for slot in shader.clip.iter_mut().flatten() {
        *slot = next();
    }
    debug_assert_eq!(at, roots.len());
}

pub(super) fn optimize<'a>(shader: &Shader<'a>) -> Option<Shader<'a>> {
    if !shader.fast_opt
        || shader.language == Language::Spirv
        || !shader.block_nodes.is_empty()
        || !shader.tables.is_empty()
        || !shader.lookups.is_empty()
    {
        return None;
    }

    let mut roots = collect_roots(shader);
    // Pass 1: Constant fold + replace slow 21-op trig expansions with shared 9-op Bifrost trig.
    let mut trig_by_result = HashMap::<usize, (usize, bool)>::new();
    for &(res, x, is_cos) in &shader.trig_ops {
        trig_by_result.insert(res, (x, is_cos));
    }
    let mut b = Builder::new(shader.nodes.len().min(super::MAX_NODES))?;
    let mut map = vec![0usize; shader.nodes.len()];
    let mut trig_cache = HashMap::<usize, SharedTrig>::new();
    let old_uses = count_uses(&shader.nodes, &roots);
    let mut new_uses = Vec::new();
    for (i, &e) in shader.nodes.iter().enumerate() {
        let line = shader.lines[i];
        let id = if let Some(&(raw_x, is_cos)) = trig_by_result.get(&i) {
            let x = map[raw_x];
            b.emit_fast_trig(x, is_cos, line, &mut trig_cache)?
        } else {
            let remapped = e.remap(&map);
            b.simplify(remapped, line, &new_uses)?
        };
        map[i] = id;
        if new_uses.len() <= b.nodes.len() {
            new_uses.resize(b.nodes.len(), 0);
        }
        new_uses[id] = new_uses[id].saturating_add(old_uses[i]);
    }
    for r in &mut roots {
        *r = map[*r];
    }
    let (mut nodes, mut lines) = compact_live(&b.nodes, &b.lines, &mut roots)?;

    // Pass 2: Iterated algebraic simplification, constant distribution, FMA contraction, and GVN.
    for _ in 0..3 {
        let prev_len = nodes.len();
        let (next_nodes, next_lines) = run_pass(&nodes, &lines, &mut roots)?;
        let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
        nodes = comp_nodes;
        lines = comp_lines;
        if nodes.len() >= prev_len {
            break;
        }
    }

    let mut out = Shader {
        stage: shader.stage,
        language: shader.language,
        uniforms: shader.uniforms.clone(),
        blocks: blocks::Declarations::new(shader.stage, shader.language, 0),
        block_nodes: Vec::new(),
        tables: Vec::new(),
        integer: shader.integer.clone(),
        input: shader.input,
        output: shader.output,
        extra: shader.extra.clone(),
        outputs: shader.outputs.clone(),
        nodes,
        lines,
        main: shader.main,
        discards: shader.discards.clone(),
        staged_discard: shader.staged_discard,
        staged_tint: shader.staged_tint,
        mesh_alu: shader.mesh_alu,
        fast_opt: shader.fast_opt,
        disable_fp16_blend: shader.disable_fp16_blend,
        fragment_alu: shader.fragment_alu,
        sample_alu: shader.sample_alu,
        alpha_test: shader.alpha_test,
        trig: shader.trig.clone(),
        trig_ops: Vec::new(),
        point_size: shader.point_size,
        sample_point: shader.sample_point,
        varying: shader.varying,
        sampler: shader.sampler,
        second_sampler: shader.second_sampler,
        lookups: Vec::new(),
        buffer_sampler: shader.buffer_sampler,
        fetch: shader.fetch,
        sampled_binding: shader.sampled_binding,
        uv: shader.uv,
        color: shader.color,
        color_varying: shader.color_varying,
        locations: shader.locations,
        attributes: shader.attributes.clone(),
        clip: shader.clip,
        clip_count: shader.clip_count,
    };
    write_roots(&mut out, &roots);
    Some(out)
}

#[cfg(test)]
mod tests {
    use crate::glsl::graphics::{FragmentAlu, Stage, compile_shader, compile_uv_vertex, link};

    const FULLSCREEN_VS: &str = "#version 300 es
in vec2 vertexPosition;
in vec2 vertexTexCoord;
out vec2 vUv;
void main() {
    vUv = vertexTexCoord;
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
}";

    const ALU_FS: &str = "#version 300 es
precision highp float;
in vec2 vUv;
uniform vec4 uParams;
out vec4 frag;
void main() {
    vec2 p = (vUv - 0.5) * vec2(uParams.y, 1.0) * 6.0;
    float h = 0.0;
    vec2 g = vec2(0.0);
    float a = 0.5;
    for (int k = 0; k < 24; k++) {
        float fk = float(k);
        vec2 d = vec2(cos(fk * 2.399963), sin(fk * 2.399963));
        float f = 0.6 + 0.09 * fk;
        float s = dot(d, p) * f + uParams.x * (0.3 + 0.02 * fk) + fk * 1.7;
        h += a * sin(s);
        g += (a * f * cos(s)) * d;
        a *= 0.93;
    }
    vec3 n = normalize(vec3(-0.35 * g, 1.0));
    vec3 l = normalize(vec3(0.4, 0.5, 0.75));
    float diff = max(dot(n, l), 0.0);
    vec3 hv = normalize(l + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, hv), 0.0), 12.0);
    vec3 base = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + 1.3 * h);
    frag = vec4(base * (0.25 + 0.75 * diff) + 0.3 * spec, 1.0);
}";

    const GROUND_VS: &str = "#version 300 es
in vec3 vertexPosition;
uniform mat4 uViewProj;
out vec2 vXZ;
void main() {
    vXZ = vertexPosition.xz;
    gl_Position = uViewProj * vec4(vertexPosition, 1.0);
}";

    const GROUND_FS: &str = "#version 300 es
precision highp float;
in vec2 vXZ;
uniform vec4 uEye;
uniform vec4 uSky;
out vec4 frag;
void main() {
    vec2 cell = floor(vXZ * 0.5);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 c = mix(vec3(0.16, 0.20, 0.17), vec3(0.22, 0.27, 0.21), checker);
    c *= 1.0 - 0.35 * smoothstep(10.0, 30.0, length(vXZ));
    float d = length(vec3(vXZ.x, 0.0, vXZ.y) - uEye.xyz);
    float fog = clamp((d - 14.0) / 26.0, 0.0, 0.85);
    frag = vec4(mix(c, uSky.rgb, fog), 1.0);
}";

    const ROCK_VS: &str = "#version 300 es
in vec3 vertexPosition;
in vec3 vertexNormal;
in vec4 instOffset;
in vec4 instColor;
uniform mat4 uViewProj;
uniform vec4 uTime;
uniform vec4 uEye;
out vec3 vColor;
out float vFog;
void main() {
    float ang = uTime.x + instColor.a;
    float c = cos(ang);
    float s = sin(ang);
    vec3 p = vertexPosition * instOffset.w;
    p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
    vec3 n = vec3(c * vertexNormal.x + s * vertexNormal.z, vertexNormal.y, -s * vertexNormal.x + c * vertexNormal.z);
    float hemi = 0.5 + 0.5 * n.y;
    float diff = max(dot(n, normalize(vec3(0.35, 0.8, 0.45))), 0.0);
    vColor = instColor.rgb * (0.3 + 0.25 * hemi + 0.55 * diff);
    vec3 w = p + instOffset.xyz;
    vFog = uEye.w * clamp((length(w - uEye.xyz) - 14.0) / 26.0, 0.0, 0.85);
    gl_Position = uViewProj * vec4(w, 1.0);
}";

    const ROCK_FS: &str = "#version 300 es
precision highp float;
in vec3 vColor;
in float vFog;
uniform vec4 uSky;
out vec4 frag;
void main() {
    frag = vec4(mix(vColor, uSky.rgb, vFog), 1.0);
}";

    const FILL_VS: &str = "#version 300 es
in vec2 vertexPosition;
in vec2 vertexTexCoord;
uniform vec4 uLayer;
out vec2 vUv;
void main() {
    vUv = vertexTexCoord * uLayer.zw + uLayer.xy;
    gl_Position = vec4(vertexPosition, 0.0, 1.0);
}";

    const FILL_FS: &str = "#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec4 uTint;
out vec4 frag;
void main() {
    vec4 t = texture(uTex, vUv);
    frag = vec4(t.rgb * uTint.rgb, t.a * uTint.a);
}";

    const TEX_FS: &str = "#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform vec4 uScale;
uniform vec4 uOffA;
uniform vec4 uOffB;
out vec4 frag;
void main() {
    vec2 ua = vUv * uScale.xy;
    vec2 ub = vUv * uScale.zw;
    vec4 c = texture(uTexA, ua + uOffA.xy) + texture(uTexA, ua + uOffA.zw)
           + texture(uTexB, ub + uOffB.xy) + texture(uTexB, ub + uOffB.zw);
    frag = vec4(c.rgb * 0.25, 1.0);
}";

    #[test]
    fn fast_opt_shrinks_benchmark_shaders() {
        use crate::glsl::graphics::compile_sampled_fragment;
        let dump_dir = std::env::var("G31_DUMP_ISA_DIR").ok();
        let legacy_alu = FragmentAlu {
            dual_alu: true,
            fau_pairs: true,
            const_fold: true,
            uniform_alu: true,
            trig_share: true,
            reuse_literals: true,
            port_schedule: true,
            port_constants: true,
        };
        let legacy_sample = crate::glsl::graphics::SampleAlu {
            reuse: true,
            direct_export: true,
        };
        for (name, vs_src, fs_src) in [
            ("ALU", FULLSCREEN_VS, ALU_FS),
            ("GROUND", GROUND_VS, GROUND_FS),
            ("ROCK", ROCK_VS, ROCK_FS),
            ("FILL", FILL_VS, FILL_FS),
            ("TEX", FULLSCREEN_VS, TEX_FS),
        ] {
            let mut vs0 = compile_shader(Stage::Vertex, vs_src)
                .or_else(|_| compile_uv_vertex(vs_src))
                .unwrap();
            let mut fs0 = compile_shader(Stage::Fragment, fs_src)
                .or_else(|_| compile_sampled_fragment(fs_src))
                .unwrap();
            vs0.enable_mesh_alu();
            fs0.set_fragment_alu(legacy_alu);
            fs0.set_sample_alu(legacy_sample);
            let p0 = link(&vs0, &fs0).unwrap();

            let mut vs1 = compile_shader(Stage::Vertex, vs_src)
                .or_else(|_| compile_uv_vertex(vs_src))
                .unwrap();
            let mut fs1 = compile_shader(Stage::Fragment, fs_src)
                .or_else(|_| compile_sampled_fragment(fs_src))
                .unwrap();
            vs1.enable_mesh_alu();
            vs1.enable_fast_opt();
            fs1.set_fragment_alu(legacy_alu);
            fs1.set_sample_alu(legacy_sample);
            fs1.enable_fast_opt();
            let p1 = link(&vs1, &fs1).unwrap();

            let vs0_bytes = p0.fragment_entry();
            let fs0_bytes = p0.fragment_end() - p0.fragment_entry();
            let vs1_bytes = p1.fragment_entry();
            let fs1_bytes = p1.fragment_end() - p1.fragment_entry();
            let s0 = p0.fragment_schedule();
            let s1 = p1.fragment_schedule();
            eprintln!(
                "{name}: VS {vs0_bytes}B -> {vs1_bytes}B | FS {fs0_bytes}B ({}t, {}grp) -> {fs1_bytes}B ({}t, {}grp)",
                p0.fragment_tuples(),
                s0.groups,
                p1.fragment_tuples(),
                s1.groups,
            );
            if let Some(dir) = &dump_dir {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(
                    format!("{dir}/{name}.vs.bin"),
                    &p1.code()[..p1.fragment_entry() - 112],
                );
                let _ = std::fs::write(
                    format!("{dir}/{name}.fs.bin"),
                    &p1.code()[p1.fragment_entry()..p1.fragment_end() - 112],
                );
                if let Some((pos, var)) = p1.idvs_entries() {
                    let _ = std::fs::write(
                        format!("{dir}/{name}.idvs_pos.bin"),
                        &p1.code()[pos..var - 112],
                    );
                    let _ = std::fs::write(
                        format!("{dir}/{name}.idvs_var.bin"),
                        &p1.code()[var..p1.code().len() - 112],
                    );
                }
            }
            assert!(
                fs1_bytes <= fs0_bytes,
                "{name} FS grew: {fs0_bytes} -> {fs1_bytes}"
            );
            assert!(
                vs1_bytes <= vs0_bytes,
                "{name} VS grew: {vs0_bytes} -> {vs1_bytes}"
            );
        }
    }
}
