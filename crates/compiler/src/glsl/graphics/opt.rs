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
mod byte_select;
pub(super) mod operands;
pub(super) mod pixel;
#[cfg(test)]
mod selector_tests;
mod shifted;
use crate::Type;
use crate::quick::{Map, Set};
use terms::Needs;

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
    gvn: Map<Expr, usize>,
    max_nodes: usize,
}

impl Builder {
    fn new(cap: usize, max_nodes: usize) -> Option<Self> {
        let mut nodes = Vec::new();
        let mut lines = Vec::new();
        let mut gvn = Map::default();
        nodes.try_reserve(cap).ok()?;
        lines.try_reserve(cap).ok()?;
        gvn.try_reserve(cap).ok()?;
        Some(Self {
            nodes,
            lines,
            gvn,
            max_nodes,
        })
    }

    fn push(&mut self, expr: Expr, line: usize) -> Option<usize> {
        let expr = self.canonical(expr);
        if let Some(&id) = self.gvn.get(&expr) {
            return Some(id);
        }
        if self.nodes.len() >= self.max_nodes {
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

    fn exact_int_float_range(&self, id: usize, depth: u8) -> Option<(f64, f64)> {
        if depth == 0 {
            return None;
        }
        let d = depth - 1;
        use Expr::*;
        match self.nodes[id] {
            Literal(Type::F32, bits) => {
                let v = f64::from(f32::from_bits(bits));
                (v.is_finite() && v.fract() == 0.0).then_some((v, v))
            }
            FCompare(..) => Some((0.0, 1.0)),
            Floor(_) | RoundEven(_) | IntegerToFloat { .. } => {
                Some(super::buffer::float_bounds(&self.nodes, id, 12))
            }
            Fma(a, b, c) => {
                // Exact modular remainder `u - d * (u >= d - 0.5)` for `u in [0, 2*d - 1]`
                // lands in `[0, d - 1]` (so `d == 2` is an exact `{0, 1}` boolean!).
                let check_mod = |q: usize, scale: usize, base: usize| -> Option<(f64, f64)> {
                    let s = f64::from(self.f32_val(scale)?);
                    if s >= 0.0 || s.fract() != 0.0 {
                        return None;
                    }
                    let step = -s;
                    if let FCompare(g31_bifrost::isa::FloatCmp::Ge, u, thresh) = self.nodes[q]
                        && u == base
                        && self.f32_val(thresh) == Some((step - 0.5) as f32)
                        && let Some((lo, hi)) = self.exact_int_float_range(u, d)
                        && lo >= 0.0
                        && hi <= 2.0 * step - 1.0
                    {
                        return Some((0.0, step - 1.0));
                    }
                    None
                };
                if let Some(r) = check_mod(a, b, c).or_else(|| check_mod(b, a, c)) {
                    return Some(r);
                }
                let (al, ah) = self.exact_int_float_range(a, d)?;
                let (bl, bh) = self.exact_int_float_range(b, d)?;
                let (cl, ch) = self.exact_int_float_range(c, d)?;
                if al.is_finite()
                    && ah.is_finite()
                    && bl.is_finite()
                    && bh.is_finite()
                    && cl.is_finite()
                    && ch.is_finite()
                {
                    let p = [al * bl, al * bh, ah * bl, ah * bh];
                    Some((
                        p.into_iter().fold(f64::INFINITY, f64::min) + cl,
                        p.into_iter().fold(f64::NEG_INFINITY, f64::max) + ch,
                    ))
                } else {
                    None
                }
            }
            FMin(a, b) => {
                let (al, ah) = self.exact_int_float_range(a, d)?;
                let (bl, bh) = self.exact_int_float_range(b, d)?;
                Some((al.min(bl), ah.min(bh)))
            }
            FMax(a, b) => {
                let (al, ah) = self.exact_int_float_range(a, d)?;
                let (bl, bh) = self.exact_int_float_range(b, d)?;
                Some((al.max(bl), ah.max(bh)))
            }
            FSelect { yes, no, .. } => {
                let (yl, yh) = self.exact_int_float_range(yes, d)?;
                let (nl, nh) = self.exact_int_float_range(no, d)?;
                Some((yl.min(nl), yh.max(nh)))
            }
            _ => None,
        }
    }

    /// Return exact inclusive integer bounds `[lo, hi]` when `nodes[id]` is guaranteed
    /// to evaluate to an exact FP32 integer within `[-2^23, 2^23]`.
    fn exact_int_float_bounds(&self, id: usize, depth: u8) -> Option<(i32, i32)> {
        const LIM: f64 = 8_388_608.0;
        let (lo, hi) = self.exact_int_float_range(id, depth)?;
        if lo.is_finite() && hi.is_finite() && lo >= -LIM && hi <= LIM && lo <= hi {
            Some((lo.ceil() as i32, hi.floor() as i32))
        } else {
            None
        }
    }

    fn is_bool(&self, id: usize, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        let d = depth - 1;
        match self.nodes[id] {
            Expr::Literal(Type::F32, bits) => bits == 0 || bits == 1.0f32.to_bits(),
            Expr::FCompare(..) => true,
            Expr::Fma(..) if self.exact_int_float_bounds(id, 4) == Some((0, 1)) => true,
            Expr::FSub(a, b) => self.f32_val(a) == Some(1.0) && self.is_bool(b, d),
            Expr::FMin(a, b) | Expr::FMax(a, b) | Expr::FMul(a, b) => {
                self.is_bool(a, d) && self.is_bool(b, d)
            }
            Expr::FSelect { yes, no, .. } => self.is_bool(yes, d) && self.is_bool(no, d),
            _ => false,
        }
    }

    fn equality_test(&self, id: usize) -> Option<(usize, u32)> {
        let Expr::FCompare(g31_bifrost::isa::FloatCmp::IEq, a, b) = self.nodes[id] else {
            return None;
        };
        match (self.nodes[a], self.nodes[b]) {
            (_, Expr::Literal(Type::U32 | Type::I32, w)) => Some((a, w)),
            (Expr::Literal(Type::U32 | Type::I32, w), _) => Some((b, w)),
            _ => None,
        }
    }

    // Collect a contiguous set of raw words for a single integer expression.
    // Refuse gaps, floating equality, heterogeneous keys and deep branches.
    fn key_range(&self, id: usize, depth: u8) -> Option<(usize, u32, u32)> {
        if depth == 0 {
            return None;
        }
        if let Some((key, k)) = self.equality_test(id) {
            return Some((key, k, k));
        }
        if let Expr::FMax(a, b) = self.nodes[id] {
            let (x, al, ah) = self.key_range(a, depth - 1)?;
            let (y, bl, bh) = self.key_range(b, depth - 1)?;
            if x == y && al <= bh.saturating_add(1) && bl <= ah.saturating_add(1) {
                return Some((x, al.min(bl), ah.max(bh)));
            }
        }
        None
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
            FAbs(a) => self.f32_val(a)?.abs(),
            FMin(a, b) => self.f32_val(a)?.min(self.f32_val(b)?),
            FMax(a, b) => self.f32_val(a)?.max(self.f32_val(b)?),
            FCompare(cmp, a, b) => {
                use g31_bifrost::isa::FloatCmp;
                let ok = match cmp {
                    FloatCmp::Eq | FloatCmp::Gt | FloatCmp::Ge => {
                        let (x, y) = (self.f32_val(a)?, self.f32_val(b)?);
                        match cmp {
                            FloatCmp::Eq => x == y,
                            FloatCmp::Gt => x > y,
                            FloatCmp::Ge => x >= y,
                            _ => unreachable!(),
                        }
                    }
                    FloatCmp::IEq
                    | FloatCmp::SGt
                    | FloatCmp::SGe
                    | FloatCmp::UGt
                    | FloatCmp::UGe => {
                        let (Literal(Type::U32 | Type::I32, x), Literal(Type::U32 | Type::I32, y)) =
                            (self.nodes[a], self.nodes[b])
                        else {
                            return None;
                        };
                        match cmp {
                            FloatCmp::IEq => x == y,
                            FloatCmp::SGt => (x as i32) > (y as i32),
                            FloatCmp::SGe => (x as i32) >= (y as i32),
                            FloatCmp::UGt => x > y,
                            FloatCmp::UGe => x >= y,
                            _ => unreachable!(),
                        }
                    }
                };
                if ok { 1.0 } else { 0.0 }
            }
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
        cache: &mut Map<usize, SharedTrig>,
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
        let value = if cosine {
            let base = self.push(Expr::FMul(shared.cos_tbl, shared.m), line)?;
            self.push(Expr::FNma(shared.e, shared.sin_tbl, base), line)?
        } else {
            let base = self.push(Expr::FMul(shared.sin_tbl, shared.m), line)?;
            self.push(Expr::Fma(shared.e, shared.cos_tbl, base), line)?
        };
        // For angles above some hundred thousand, `e` is no small number any more. The
        // hardware limits a product without another instruction.
        let least = self.lit(-1.0, line)?;
        let most = self.lit(1.0, line)?;
        let value = self.push(Expr::FMax(value, least), line)?;
        self.push(Expr::FMin(value, most), line)
    }

    fn simplify(&mut self, expr: Expr, line: usize, uses: &[u32]) -> Option<usize> {
        use Expr::*;
        if let Some(v) = self.eval_const(expr) {
            return self.lit(v, line);
        }
        let folded = expr.fold(&self.nodes);
        if matches!(folded, Literal(Type::U32 | Type::I32, _)) {
            return self.push(folded, line);
        }
        match expr {
            FCompare(cmp, a, b) => {
                use g31_bifrost::isa::FloatCmp;
                // Simplify comparisons against `{0.0, 1.0}` booleans.
                if matches!(cmp, FloatCmp::Gt | FloatCmp::Ge | FloatCmp::Eq) {
                    if self.is_bool(a, 6)
                        && let Some(k) = self.f32_val(b)
                    {
                        match (cmp, k) {
                            (FloatCmp::Gt, k) if (0.0..1.0).contains(&k) => return Some(a),
                            (FloatCmp::Ge, k) if k > 0.0 && k <= 1.0 => return Some(a),
                            (FloatCmp::Eq, 1.0) => return Some(a),
                            (FloatCmp::Eq, 0.0) => {
                                let one = self.lit(1.0, line)?;
                                return self.simplify(FSub(one, a), line, uses);
                            }
                            _ => {}
                        }
                    }
                    if self.is_bool(b, 6)
                        && let Some(k) = self.f32_val(a)
                    {
                        match (cmp, k) {
                            (FloatCmp::Gt, k) if k > 0.0 && k <= 1.0 => {
                                let one = self.lit(1.0, line)?;
                                return self.simplify(FSub(one, b), line, uses);
                            }
                            (FloatCmp::Ge, k) if (0.0..1.0).contains(&k) => {
                                let one = self.lit(1.0, line)?;
                                return self.simplify(FSub(one, b), line, uses);
                            }
                            (FloatCmp::Eq, 1.0) => return Some(b),
                            (FloatCmp::Eq, 0.0) => {
                                let one = self.lit(1.0, line)?;
                                return self.simplify(FSub(one, b), line, uses);
                            }
                            _ => {}
                        }
                    }
                    // Exact positive power-of-two scale cancellation: (x * s) cmp k -> x cmp (k / s).
                    if let FMul(u, v) = self.nodes[a]
                        && let (Some(s), Some(k)) = (self.f32_val(v), self.f32_val(b))
                        && s > 0.0
                        && s.is_normal()
                        && s.to_bits() & 0x7fffff == 0
                        && k.is_finite()
                        && (k / s).is_normal()
                    {
                        let rhs = self.lit(k / s, line)?;
                        return self.simplify(FCompare(cmp, u, rhs), line, uses);
                    }
                    if let FMul(u, v) = self.nodes[b]
                        && let (Some(s), Some(k)) = (self.f32_val(v), self.f32_val(a))
                        && s > 0.0
                        && s.is_normal()
                        && s.to_bits() & 0x7fffff == 0
                        && k.is_finite()
                        && (k / s).is_normal()
                    {
                        let lhs = self.lit(k / s, line)?;
                        return self.simplify(FCompare(cmp, lhs, u), line, uses);
                    }
                    // Canonicalize comparisons of exact-integer floats (optionally scaled by
                    // a positive finite constant `s`):
                    //   `u * s >= k` / `u * s > k` -> `u >= (t - 0.5)` (or constant `0.0`/`1.0`)
                    //   `k > u * s` / `k >= u * s` -> `1.0 - (u >= (t - 0.5))`
                    // so distinct thresholds like `cx * 0.25 < 0.4`, `cx < 1.6`, and `cx >= 1.5`
                    // share a single canonical `FCompare(Ge, cx, 1.5)` node.
                    if matches!(cmp, FloatCmp::Gt | FloatCmp::Ge) {
                        let unwrap_scaled_int = |id: usize| -> Option<(usize, f32, i32, i32)> {
                            if let Some((lo, hi)) = self.exact_int_float_bounds(id, 6) {
                                return Some((id, 1.0, lo, hi));
                            }
                            if let FMul(u, v) = self.nodes[id]
                                && let Some(s) = self.f32_val(v)
                                && s.is_finite()
                                && s > 0.0
                                && let Some((lo, hi)) = self.exact_int_float_bounds(u, 6)
                            {
                                return Some((u, s, lo, hi));
                            }
                            None
                        };
                        let eval_scaled = |x: i32, s: f32| -> f32 {
                            if s == 1.0 { x as f32 } else { (x as f32) * s }
                        };
                        if let Some(k) = self.f32_val(b)
                            && k.is_finite()
                            && let Some((u, s, lo, hi)) = unwrap_scaled_int(a)
                        {
                            let pred = |x: i32| -> bool {
                                let v = eval_scaled(x, s);
                                if cmp == FloatCmp::Ge { v >= k } else { v > k }
                            };
                            if pred(lo) {
                                return self.lit(1.0, line);
                            }
                            if !pred(hi) {
                                return self.lit(0.0, line);
                            }
                            let est = (f64::from(k) / f64::from(s)).floor() as i64;
                            let mut t = None;
                            for cand in
                                (est - 2).max(i64::from(lo) + 1)..=(est + 2).min(i64::from(hi))
                            {
                                let ci = cand as i32;
                                if pred(ci) && !pred(ci - 1) {
                                    t = Some(ci);
                                    break;
                                }
                            }
                            if let Some(t) = t {
                                let thresh = (t as f32) - 0.5;
                                if a != u || cmp != FloatCmp::Ge || k != thresh {
                                    let rhs = self.lit(thresh, line)?;
                                    return self.simplify(
                                        FCompare(FloatCmp::Ge, u, rhs),
                                        line,
                                        uses,
                                    );
                                }
                            }
                        }
                        if let Some(k) = self.f32_val(a)
                            && k.is_finite()
                            && let Some((u, s, lo, hi)) = unwrap_scaled_int(b)
                        {
                            // `k > u * s` / `k >= u * s` is monotonically non-increasing in `u`.
                            let pred = |x: i32| -> bool {
                                let v = eval_scaled(x, s);
                                if cmp == FloatCmp::Ge { k >= v } else { k > v }
                            };
                            if !pred(lo) {
                                return self.lit(0.0, line);
                            }
                            if pred(hi) {
                                return self.lit(1.0, line);
                            }
                            let est = (f64::from(k) / f64::from(s)).floor() as i64;
                            let mut t = None;
                            for cand in
                                (est - 2).max(i64::from(lo) + 1)..=(est + 2).min(i64::from(hi))
                            {
                                let ci = cand as i32;
                                if !pred(ci) && pred(ci - 1) {
                                    t = Some(ci);
                                    break;
                                }
                            }
                            if let Some(t) = t {
                                let thresh = (t as f32) - 0.5;
                                // Only rewrite into `1.0 - (u >= thresh)` when eliminating a scale
                                // or non-half-integer threshold; leave already-canonical `thresh > u`
                                // intact so we don't synthesize an extra `FSub(1.0, ...)`.
                                if b != u || cmp != FloatCmp::Gt || k != thresh {
                                    let rhs = self.lit(thresh, line)?;
                                    let ge =
                                        self.simplify(FCompare(FloatCmp::Ge, u, rhs), line, uses)?;
                                    let one = self.lit(1.0, line)?;
                                    return self.simplify(FSub(one, ge), line, uses);
                                }
                            }
                        }
                    }
                    // Interval-based constant comparison elimination (guarding against
                    // FP32 rounding by using a tiny safety margin when comparing non-literals).
                    let (al, ah) = super::buffer::float_bounds(&self.nodes, a, 16);
                    let (bl, bh) = super::buffer::float_bounds(&self.nodes, b, 16);
                    if al.is_finite() && bh.is_finite() {
                        let eps = 1e-4 * (1.0 + al.abs().max(bh.abs()));
                        if al > bh + eps {
                            return self.lit(
                                match cmp {
                                    FloatCmp::Gt | FloatCmp::Ge => 1.0,
                                    FloatCmp::Eq => 0.0,
                                    _ => unreachable!(),
                                },
                                line,
                            );
                        }
                    }
                    if ah.is_finite() && bl.is_finite() {
                        let eps = 1e-4 * (1.0 + ah.abs().max(bl.abs()));
                        if ah + eps < bl {
                            return self.lit(0.0, line);
                        }
                    }
                }
                // Fold `FCompare(Ge, IntegerToFloat { input: x, signed: true }, t - 0.5)`
                // into `FCompare(SGe, x, t)` when `x` is within `[-2^23, 2^23]` so integer
                // comparisons share CSE with `(x & p)` / `x >= t` and eliminate `IntegerToFloat`.
                if cmp == FloatCmp::Ge
                    && let IntegerToFloat {
                        input: xi,
                        signed: true,
                    } = self.nodes[a]
                    && let Some(k) = self.f32_val(b)
                    && k.is_finite()
                {
                    let (il, ih) = super::buffer::int_bounds(&self.nodes, xi, 12);
                    if il >= -8_388_608 && ih <= 8_388_608 {
                        let t = f64::from(k).ceil() as i64;
                        if t <= il {
                            return self.lit(1.0, line);
                        }
                        if t > ih {
                            return self.lit(0.0, line);
                        }
                        let lit_t = self.push(Literal(Type::I32, t as i32 as u32), line)?;
                        return self.simplify(FCompare(FloatCmp::SGe, xi, lit_t), line, uses);
                    }
                }
                // Fold `(x & p) == 0` -> `1.0 - (x >= p)` when integer `x` has `int_bounds`
                // in `[0, 2*p - 1]` with `p` a power of two (e.g. `(cx & 2) != 0` for
                // `cx in [0, 3]` shares `cx >= 2`).
                if cmp == FloatCmp::IEq {
                    for (lhs, rhs) in [(a, b), (b, a)] {
                        if matches!(self.nodes[rhs], Literal(Type::I32 | Type::U32, 0))
                            && let Bitwise(g31_bifrost::isa::Bitwise::And, x, m) = self.nodes[lhs]
                            && let Literal(Type::I32 | Type::U32, mask) = self.nodes[m]
                            && mask.is_power_of_two()
                            && (2..=(1 << 22)).contains(&mask)
                        {
                            let (il, ih) = super::buffer::int_bounds(&self.nodes, x, 12);
                            if il >= 0 && ih < i64::from(mask) * 2 {
                                let lit_m = self.push(Literal(Type::I32, mask), line)?;
                                let ge =
                                    self.simplify(FCompare(FloatCmp::SGe, x, lit_m), line, uses)?;
                                let one = self.lit(1.0, line)?;
                                return self.simplify(FSub(one, ge), line, uses);
                            }
                        }
                    }
                }
                // Fold `FloatToInt(rem_f) == rhs` -> `rem_f == float(int(rhs))`
                // when `rem_f` is an exact non-negative integer in `[0, d)` (`d < 2^20`).
                // Every integer in `[0, 2^24]` is exact in f32 and any other 32-bit
                // pattern converts as signed `i32` to `< 0` or `>= d`, so this is
                // bit-exact for all 32-bit signed/unsigned `rhs` values.
                if cmp == FloatCmp::IEq {
                    let exact_rem_f = |nodes: &[Expr], id: usize| -> Option<usize> {
                        let Expr::FloatToInt {
                            input,
                            signed: false,
                        } = nodes[id]
                        else {
                            return None;
                        };
                        let (d_opt, qfl, uf) = match nodes[input] {
                            Expr::FNma(df, qfl, uf) => {
                                let d = match nodes[df] {
                                    Expr::Literal(Type::F32, db) => Some(f32::from_bits(db)),
                                    _ => None,
                                };
                                (d, qfl, uf)
                            }
                            Expr::Fma(a, b, uf) => {
                                if let Expr::Literal(Type::F32, nb) = nodes[b] {
                                    (Some(-f32::from_bits(nb)), a, uf)
                                } else if let Expr::Literal(Type::F32, nb) = nodes[a] {
                                    (Some(-f32::from_bits(nb)), b, uf)
                                } else {
                                    (None, a, uf)
                                }
                            }
                            _ => return None,
                        };
                        if let Some(d) = d_opt
                            && d >= 1.0
                            && d < (1u32 << 20) as f32
                            && d.fract() == 0.0
                            && let Expr::Floor(m) = nodes[qfl]
                            && let Expr::FMul(u2, iv) = nodes[m]
                            && u2 == uf
                            && let Expr::Literal(Type::F32, ib) = nodes[iv]
                            && let inv = f32::from_bits(ib)
                            && inv > 0.0
                            && (inv * d - 1.0).abs() < 1e-4
                            && matches!(nodes[uf], Expr::IntegerToFloat { .. })
                        {
                            Some(input)
                        } else {
                            None
                        }
                    };
                    if let Some(rf) = exact_rem_f(&self.nodes, a) {
                        let rhs_f = if let Some(rf2) = exact_rem_f(&self.nodes, b) {
                            rf2
                        } else if let Literal(_, bits) = self.nodes[b] {
                            self.lit((bits as i32) as f32, line)?
                        } else {
                            self.push(
                                IntegerToFloat {
                                    input: b,
                                    signed: true,
                                },
                                line,
                            )?
                        };
                        return self.simplify(FCompare(FloatCmp::Eq, rf, rhs_f), line, uses);
                    }
                    if let Some(rf) = exact_rem_f(&self.nodes, b) {
                        let lhs_f = if let Literal(_, bits) = self.nodes[a] {
                            self.lit((bits as i32) as f32, line)?
                        } else {
                            self.push(
                                IntegerToFloat {
                                    input: a,
                                    signed: true,
                                },
                                line,
                            )?
                        };
                        return self.simplify(FCompare(FloatCmp::Eq, lhs_f, rf), line, uses);
                    }
                }
                self.push(FCompare(cmp, a, b), line)
            }
            FSelect { cond, yes, no } => {
                if yes == no {
                    return Some(yes);
                }
                if let Some(c) = self.f32_val(cond) {
                    return Some(if c > 0.0 { yes } else { no });
                }
                // For the high unsigned tail all equality tests below the
                // upper bound fail. Drop the outer check if their fallback
                // already agrees with the outside value.
                if let FCompare(g31_bifrost::isa::FloatCmp::UGe, bound, key) = self.nodes[cond]
                    && let Literal(Type::U32 | Type::I32, limit) = self.nodes[bound]
                {
                    let mut tail = yes;
                    for _ in 0..8 {
                        let FSelect {
                            cond: next,
                            no: next_no,
                            ..
                        } = self.nodes[tail]
                        else {
                            break;
                        };
                        let Some((other, tag)) = self.equality_test(next) else {
                            break;
                        };
                        if key != other || tag > limit {
                            break;
                        }
                        tail = next_no;
                        if tail == no {
                            return Some(yes);
                        }
                    }
                }
                // A distinct integer equality cannot be true on the selected
                // branch. If falling through that chain already returns the
                // same value, the outer select is redundant.
                if let Some((key, tag)) = self.equality_test(cond) {
                    let mut tail = no;
                    for _ in 0..8 {
                        let FSelect {
                            cond: next,
                            no: next_no,
                            ..
                        } = self.nodes[tail]
                        else {
                            break;
                        };
                        let Some((other_key, other_tag)) = self.equality_test(next) else {
                            break;
                        };
                        if key != other_key || tag == other_tag {
                            break;
                        }
                        tail = next_no;
                        if tail == yes {
                            return Some(no);
                        }
                    }
                }
                if let FSub(one, p) = self.nodes[cond]
                    && self.f32_val(one) == Some(1.0)
                    && self.is_bool(p, 6)
                {
                    return self.simplify(
                        FSelect {
                            cond: p,
                            yes: no,
                            no: yes,
                        },
                        line,
                        uses,
                    );
                }
                if let FSelect {
                    cond: c2,
                    yes: y2,
                    no: n2,
                } = self.nodes[cond]
                {
                    if self.f32_val(y2) == Some(1.0) && self.f32_val(n2) == Some(0.0) {
                        return self.simplify(FSelect { cond: c2, yes, no }, line, uses);
                    }
                    if self.f32_val(y2) == Some(0.0) && self.f32_val(n2) == Some(1.0) {
                        return self.simplify(
                            FSelect {
                                cond: c2,
                                yes: no,
                                no: yes,
                            },
                            line,
                            uses,
                        );
                    }
                }
                if self.is_bool(cond, 6) {
                    let yv = self.f32_val(yes);
                    let nv = self.f32_val(no);
                    if yv == Some(1.0) && nv == Some(0.0) {
                        return Some(cond);
                    }
                    if yv == Some(0.0) && nv == Some(1.0) {
                        let one = self.lit(1.0, line)?;
                        return self.simplify(FSub(one, cond), line, uses);
                    }
                    if nv == Some(0.0) && self.is_bool(yes, 6) {
                        let cheap_atom = |id: usize| {
                            matches!(
                                self.nodes[id],
                                Literal(..) | Input(..) | FMul(..) | FAdd(..) | FSub(..)
                            )
                        };
                        let cheap_yes = match self.nodes[yes] {
                            Literal(..) | Input(..) | FMin(..) | FMax(..) => true,
                            FCompare(_, a, b) => cheap_atom(a) && cheap_atom(b),
                            FSub(o, p) => {
                                self.f32_val(o) == Some(1.0)
                                    && matches!(
                                        self.nodes[p],
                                        Literal(..) | Input(..) | FCompare(..)
                                    )
                            }
                            _ => false,
                        };
                        if cheap_yes {
                            return self.simplify(FMin(cond, yes), line, uses);
                        }
                    }
                    if yv == Some(1.0) && self.is_bool(no, 6) {
                        return self.simplify(FMax(cond, no), line, uses);
                    }
                    // c ? (a + k) : a -> Fma(c, k, a) for 0/1 boolean c and constant k.
                    if let FAdd(u, v) = self.nodes[yes]
                        && u == no
                        && self.f32_val(v).is_some()
                    {
                        return self.simplify(Fma(cond, v, no), line, uses);
                    }
                    if let FAdd(u, v) = self.nodes[no]
                        && u == yes
                        && let Some(k) = self.f32_val(v)
                    {
                        let base = no;
                        let nk = self.lit(-k, line)?;
                        return self.simplify(Fma(cond, nk, base), line, uses);
                    }
                }
                // Factor identical shared addend/subtrahend out of `FSelect`:
                // c ? (p + b1) : (p + b2) -> p + (c ? b1 : b2)
                // c ? (b1 - p) : (b2 - p) -> (c ? b1 : b2) - p
                // c ? (x * k + b1) : (x * k + b2) -> x * k + (c ? b1 : b2)
                if let (FAdd(p1, b1), FAdd(p2, b2)) = (self.nodes[yes], self.nodes[no])
                    && p1 == p2
                {
                    let sel = self.simplify(
                        FSelect {
                            cond,
                            yes: b1,
                            no: b2,
                        },
                        line,
                        uses,
                    )?;
                    return self.simplify(FAdd(p1, sel), line, uses);
                }
                if let (FSub(b1, p1), FSub(b2, p2)) = (self.nodes[yes], self.nodes[no])
                    && p1 == p2
                {
                    let sel = self.simplify(
                        FSelect {
                            cond,
                            yes: b1,
                            no: b2,
                        },
                        line,
                        uses,
                    )?;
                    return self.simplify(FSub(sel, p1), line, uses);
                }
                if let (Fma(x1, k1, b1), Fma(x2, k2, b2)) = (self.nodes[yes], self.nodes[no])
                    && x1 == x2
                    && k1 == k2
                {
                    let sel = self.simplify(
                        FSelect {
                            cond,
                            yes: b1,
                            no: b2,
                        },
                        line,
                        uses,
                    )?;
                    return self.simplify(Fma(x1, k1, sel), line, uses);
                }
                // Specialize nested `FSelect(cond, ...)` inside each arm (e.g. loop
                // `continue` path writing `i + 1` before `acc += float(i) * k`).
                let no_spec = self.assume_select_arm(no, cond, false, line, uses, 5)?;
                let mut yes_spec = self.assume_select_arm(yes, cond, true, line, uses, 5)?;
                // When `cond` is a boolean conjunction `c1 && c2` (`FMin(c1, c2)`) or
                // `!c1 && c2` (`FSelect(c1, 0.0, c2)`), both conjuncts hold in `yes`.
                let conj = match self.nodes[cond] {
                    FMin(c1, c2) if self.is_bool(c1, 5) && self.is_bool(c2, 5) => {
                        Some((c1, true, c2, true))
                    }
                    FSelect {
                        cond: c1,
                        yes: y1,
                        no: c2,
                    } if self.f32_val(y1) == Some(0.0)
                        && self.is_bool(c1, 5)
                        && self.is_bool(c2, 5) =>
                    {
                        Some((c1, false, c2, true))
                    }
                    _ => None,
                };
                if let Some((c1, v1, c2, v2)) = conj {
                    yes_spec = self.assume_select_arm(yes_spec, c1, v1, line, uses, 5)?;
                    yes_spec = self.assume_select_arm(yes_spec, c2, v2, line, uses, 5)?;
                    // Factor a shared conjunct out of the `no` arm:
                    // `(c1 && c2) ? yes : (c1 ? ny : nn)` -> `c1 ? (c2 ? yes : ny) : nn`
                    if v1
                        && v2
                        && let FSelect {
                            cond: nc,
                            yes: ny,
                            no: nn,
                        } = self.nodes[no_spec]
                        && (nc == c1 || nc == c2)
                    {
                        let other = if nc == c1 { c2 } else { c1 };
                        let inner = self.simplify(
                            FSelect {
                                cond: other,
                                yes: yes_spec,
                                no: ny,
                            },
                            line,
                            uses,
                        )?;
                        return self.simplify(
                            FSelect {
                                cond: nc,
                                yes: inner,
                                no: nn,
                            },
                            line,
                            uses,
                        );
                    }
                }
                if no_spec != no || yes_spec != yes {
                    return self.simplify(
                        FSelect {
                            cond,
                            yes: yes_spec,
                            no: no_spec,
                        },
                        line,
                        uses,
                    );
                }
                // Collapse `cond ? (base + 1) : ((cond ? (base + 1) : base) + 1)` -> `base + 1`
                // and similar 1-step integer adds referencing `FSelect(cond, ...)` in either arm.
                if let SAdd(na, nb) | IAdd(na, nb) = self.nodes[no] {
                    let is_s = matches!(self.nodes[no], SAdd(..));
                    let na2 = match self.nodes[na] {
                        FSelect {
                            cond: c2, no: n2, ..
                        } if c2 == cond => n2,
                        _ => na,
                    };
                    let nb2 = match self.nodes[nb] {
                        FSelect {
                            cond: c2, no: n2, ..
                        } if c2 == cond => n2,
                        _ => nb,
                    };
                    if na2 != na || nb2 != nb {
                        let new_no =
                            self.push(if is_s { SAdd(na2, nb2) } else { IAdd(na2, nb2) }, line)?;
                        return self.simplify(
                            FSelect {
                                cond,
                                yes,
                                no: new_no,
                            },
                            line,
                            uses,
                        );
                    }
                }
                if let SAdd(ya, yb) | IAdd(ya, yb) = self.nodes[yes] {
                    let is_s = matches!(self.nodes[yes], SAdd(..));
                    let ya2 = match self.nodes[ya] {
                        FSelect {
                            cond: c2, yes: y2, ..
                        } if c2 == cond => y2,
                        _ => ya,
                    };
                    let yb2 = match self.nodes[yb] {
                        FSelect {
                            cond: c2, yes: y2, ..
                        } if c2 == cond => y2,
                        _ => yb,
                    };
                    if ya2 != ya || yb2 != yb {
                        let new_yes =
                            self.push(if is_s { SAdd(ya2, yb2) } else { IAdd(ya2, yb2) }, line)?;
                        return self.simplify(
                            FSelect {
                                cond,
                                yes: new_yes,
                                no,
                            },
                            line,
                            uses,
                        );
                    }
                }
                self.push(FSelect { cond, yes, no }, line)
            }
            Floor(a) => {
                if matches!(
                    self.nodes[a],
                    IntegerToFloat { .. } | Floor(_) | RoundEven(_)
                ) {
                    return Some(a);
                }
                // floor(float(exact_int) + c) == float(exact_int) for 0 <= c < 1.
                if let FAdd(u, v) = self.nodes[a]
                    && let IntegerToFloat { input, signed } = self.nodes[u]
                    && let Some(c) = self.f32_val(v)
                    && (0.0..1.0).contains(&c)
                {
                    let (il, ih) = super::buffer::int_bounds(&self.nodes, input, 6);
                    if (signed || il >= 0) && il >= -(1 << 23) && ih <= (1 << 23) {
                        return Some(u);
                    }
                }
                let (al, ah) = super::buffer::float_bounds(&self.nodes, a, 16);
                if al.is_finite() && ah.is_finite() {
                    let eps = 1e-5 * (1.0 + al.abs().max(ah.abs()));
                    let fl = (al - eps).floor();
                    let fh = (ah + eps).floor();
                    if fl == fh {
                        return self.lit(fl as f32, line);
                    }
                }
                // `floor(u * inv_d)` on a small non-negative exact integer `u in [0, hi]`
                // whose quotient takes only `{0, 1}` is `u >= d - 0.5` (e.g. `floor(cx * 0.5)`
                // for `cx in [0, 3]` shares `cx >= 1.5` and eliminates `FMul` + `Floor`).
                if let FMul(u, v) = self.nodes[a]
                    && let Some(s) = self.f32_val(v)
                    && s.is_finite()
                    && s > 0.0
                    && s < 1.0
                    && let Some((0, hi)) = self.exact_int_float_bounds(u, 6)
                    && hi >= 1
                    && ((hi as f32) * s).floor() == 1.0
                {
                    let est = (1.0 / f64::from(s)).round() as i32;
                    for d in (est - 1).max(1)..=(est + 1).min(hi) {
                        if (((d - 1) as f32) * s).floor() == 0.0 && ((d as f32) * s).floor() == 1.0
                        {
                            let rhs = self.lit((d as f32) - 0.5, line)?;
                            return self.simplify(
                                FCompare(g31_bifrost::isa::FloatCmp::Ge, u, rhs),
                                line,
                                uses,
                            );
                        }
                    }
                }
                self.push(Floor(a), line)
            }
            FMin(a, b) => {
                use g31_bifrost::isa::FloatCmp;
                if a == b {
                    return Some(a);
                }
                if let FMin(p, q) = self.nodes[a]
                    && (p == b || q == b)
                {
                    return Some(a);
                }
                if let FMin(p, q) = self.nodes[b]
                    && (p == a || q == a)
                {
                    return Some(b);
                }
                // min(a, c ? min(a, b) : a) -> c ? min(a, b) : a (and symmetric).
                for (u, sel) in [(a, b), (b, a)] {
                    if let FSelect { yes, no, .. } = self.nodes[sel] {
                        let le_u = |arm: usize| {
                            arm == u || matches!(self.nodes[arm], FMin(p, q) if p == u || q == u)
                        };
                        if le_u(yes) && le_u(no) {
                            return Some(sel);
                        }
                    }
                }
                let (x, y) = self.order_pair(a, b);
                if self.is_bool(x, 6) {
                    if self.f32_val(y) == Some(1.0) {
                        return Some(x);
                    }
                    if self.f32_val(y) == Some(0.0) {
                        return Some(y);
                    }
                }
                let not_of = |id: usize| -> Option<usize> {
                    if let FSub(one, p) = self.nodes[id]
                        && self.f32_val(one) == Some(1.0)
                        && self.is_bool(p, 5)
                    {
                        Some(p)
                    } else {
                        None
                    }
                };
                if not_of(x) == Some(y) || not_of(y) == Some(x) {
                    return self.lit(0.0, line);
                }
                // a && !(a && b) -> a && !b
                for (p, q) in [(x, y), (y, x)] {
                    if let Some(inner) = not_of(q)
                        && let FMin(m1, m2) = self.nodes[inner]
                        && (m1 == p || m2 == p)
                    {
                        let other = if m1 == p { m2 } else { m1 };
                        let one = self.lit(1.0, line)?;
                        let not_other = self.simplify(FSub(one, other), line, uses)?;
                        return self.simplify(FMin(p, not_other), line, uses);
                    }
                }
                // !a && !b -> !(a || b)
                if let (Some(px), Some(py)) = (not_of(x), not_of(y)) {
                    let or_xy = self.simplify(FMax(px, py), line, uses)?;
                    let one = self.lit(1.0, line)?;
                    return self.simplify(FSub(one, or_xy), line, uses);
                }
                // (u >= k1) && (u >= k2) -> u >= max(k1, k2)
                if let (FCompare(c1, u1, v1), FCompare(c2, u2, v2)) = (self.nodes[x], self.nodes[y])
                    && c1 == c2
                    && matches!(c1, FloatCmp::Ge | FloatCmp::Gt)
                    && u1 == u2
                    && let (Some(k1), Some(k2)) = (self.f32_val(v1), self.f32_val(v2))
                {
                    let kv = self.lit(k1.max(k2), line)?;
                    return self.simplify(FCompare(c1, u1, kv), line, uses);
                }
                if let Some(k) = self.f32_val(y)
                    && k.is_finite()
                {
                    let (xl, xh) = super::buffer::float_bounds(&self.nodes, x, 12);
                    if xh.is_finite() && xh <= f64::from(k) {
                        return Some(x);
                    }
                    if xl.is_finite() && xl >= f64::from(k) {
                        return Some(y);
                    }
                }
                self.push(FMin(x, y), line)
            }
            FMax(a, b) => {
                use g31_bifrost::isa::FloatCmp;
                if a == b {
                    return Some(a);
                }
                if let FMax(p, q) = self.nodes[a]
                    && (p == b || q == b)
                {
                    return Some(a);
                }
                if let FMax(p, q) = self.nodes[b]
                    && (p == a || q == a)
                {
                    return Some(b);
                }
                let (x, y) = self.order_pair(a, b);
                // The union of consecutive integer keys starting at zero is
                // exactly one unsigned comparison, even for signed inputs.
                for (zero, rest) in [(x, y), (y, x)] {
                    if let Some((key, 0)) = self.equality_test(zero)
                        && let Some((other, lo, hi)) = self.key_range(rest, 8)
                        && other == key
                        && lo <= 1
                    {
                        let limit = self.push(Literal(Type::U32, hi), line)?;
                        return self.push(FCompare(FloatCmp::UGe, limit, key), line);
                    }
                }
                if self.is_bool(x, 6) {
                    if self.f32_val(y) == Some(0.0) {
                        return Some(x);
                    }
                    if self.f32_val(y) == Some(1.0) {
                        return Some(y);
                    }
                }
                let not_of = |id: usize| -> Option<usize> {
                    if let FSub(one, p) = self.nodes[id]
                        && self.f32_val(one) == Some(1.0)
                        && self.is_bool(p, 5)
                    {
                        Some(p)
                    } else {
                        None
                    }
                };
                if not_of(x) == Some(y) || not_of(y) == Some(x) {
                    return self.lit(1.0, line);
                }
                // !a || !b -> !(a && b)
                if let (Some(px), Some(py)) = (not_of(x), not_of(y)) {
                    let and_xy = self.simplify(FMin(px, py), line, uses)?;
                    let one = self.lit(1.0, line)?;
                    return self.simplify(FSub(one, and_xy), line, uses);
                }
                // (u >= v1) || (u >= v2) -> u >= min(v1, v2) for finite v1, v2.
                if let (FCompare(c1, u1, v1), FCompare(c2, u2, v2)) = (self.nodes[x], self.nodes[y])
                    && c1 == c2
                    && matches!(c1, FloatCmp::Ge | FloatCmp::Gt)
                    && u1 == u2
                {
                    let (l1, h1) = super::buffer::float_bounds(&self.nodes, v1, 12);
                    let (l2, h2) = super::buffer::float_bounds(&self.nodes, v2, 12);
                    if l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite() {
                        let mv = self.simplify(FMin(v1, v2), line, uses)?;
                        return self.simplify(FCompare(c1, u1, mv), line, uses);
                    }
                }
                // (u >= v1) || (c && (u >= v2)) -> u >= (c ? min(v1, v2) : v1) for finite v1, v2.
                for (p, q) in [(x, y), (y, x)] {
                    if let FCompare(c1, u1, v1) = self.nodes[p]
                        && matches!(c1, FloatCmp::Ge | FloatCmp::Gt)
                    {
                        let guarded = match self.nodes[q] {
                            FSelect { cond, yes, no }
                                if self.is_bool(cond, 6) && self.f32_val(no) == Some(0.0) =>
                            {
                                Some((cond, yes))
                            }
                            FMin(m1, m2) => {
                                if matches!(self.nodes[m2], FCompare(c2, u2, _) if c2 == c1 && u2 == u1)
                                    && self.is_bool(m1, 6)
                                {
                                    Some((m1, m2))
                                } else if matches!(self.nodes[m1], FCompare(c2, u2, _) if c2 == c1 && u2 == u1)
                                    && self.is_bool(m2, 6)
                                {
                                    Some((m2, m1))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some((cond, inner)) = guarded
                            && let FCompare(c2, u2, v2) = self.nodes[inner]
                            && c2 == c1
                            && u2 == u1
                        {
                            let (l1, h1) = super::buffer::float_bounds(&self.nodes, v1, 12);
                            let (l2, h2) = super::buffer::float_bounds(&self.nodes, v2, 12);
                            if l1.is_finite() && h1.is_finite() && l2.is_finite() && h2.is_finite()
                            {
                                let mv = self.simplify(FMin(v1, v2), line, uses)?;
                                let lim = self.simplify(
                                    FSelect {
                                        cond,
                                        yes: mv,
                                        no: v1,
                                    },
                                    line,
                                    uses,
                                )?;
                                return self.simplify(FCompare(c1, u1, lim), line, uses);
                            }
                        }
                    }
                }
                // max(floor(u), 0.0) -> floor(max(u, 0.0)) so max(u, 0.0) fuses into `.clamp_0_inf`.
                if self.f32_val(y) == Some(0.0)
                    && uses.get(x).copied().unwrap_or(2) <= 1
                    && let Floor(u) = self.nodes[x]
                    && matches!(
                        self.nodes[u],
                        FMul(..)
                            | Fma(..)
                            | FNma(..)
                            | FAdd(..)
                            | FSub(..)
                            | FMin(..)
                            | FMax(..)
                            | FAbs(..)
                    )
                {
                    let clamped = self.push(FMax(u, y), line)?;
                    return self.push(Floor(clamped), line);
                }
                if let Some(k) = self.f32_val(y)
                    && k.is_finite()
                {
                    let (xl, xh) = super::buffer::float_bounds(&self.nodes, x, 12);
                    if xl.is_finite() && xl >= f64::from(k) {
                        return Some(x);
                    }
                    if xh.is_finite() && xh <= f64::from(k) {
                        return Some(y);
                    }
                }
                self.push(FMax(x, y), line)
            }
            FloatToInt { input, signed } => {
                if let Some(v) = self.f32_val(input) {
                    let bits = if signed { v as i32 as u32 } else { v as u32 };
                    return self.push(Literal(Type::U32, bits), line);
                }
                let mut cur = input;
                loop {
                    let next = match self.nodes[cur] {
                        Floor(u) if super::buffer::float_bounds(&self.nodes, u, 12).0 >= 0.0 => u,
                        FMin(a, b)
                            if signed && self.f32_val(b).is_some_and(|k| k >= 2_147_483_520.0) =>
                        {
                            a
                        }
                        FMax(a, b)
                            if signed && self.f32_val(b).is_some_and(|k| k <= -2_147_483_648.0) =>
                        {
                            a
                        }
                        _ => break,
                    };
                    cur = next;
                }
                if let FMin(a, k) = self.nodes[cur]
                    && let Floor(u) = self.nodes[a]
                    && self
                        .f32_val(k)
                        .is_some_and(|kv| kv >= 0.0 && kv.fract() == 0.0)
                    && super::buffer::float_bounds(&self.nodes, u, 12).0 >= 0.0
                {
                    let clamped = self.simplify(FMin(u, k), line, uses)?;
                    return self.push(
                        FloatToInt {
                            input: clamped,
                            signed,
                        },
                        line,
                    );
                }
                self.push(FloatToInt { input: cur, signed }, line)
            }
            ClampIndex { input, limit } => {
                if let Literal(_, k) = self.nodes[input] {
                    return self.push(Literal(Type::U32, if k >= limit { 0 } else { k }), line);
                }
                self.push(ClampIndex { input, limit }, line)
            }
            IAdd(a, b) => {
                if matches!(self.nodes[b], Literal(_, 0)) {
                    return Some(a);
                }
                if matches!(self.nodes[a], Literal(_, 0)) {
                    return Some(b);
                }
                // Keep the constant on the outside when that shares an
                // already available 32-bit sum. All additions wrap identically.
                for (nested, other) in [(a, b), (b, a)] {
                    if let IAdd(x, y) = self.nodes[nested] {
                        for (base, offset) in [(x, y), (y, x)] {
                            if matches!(self.nodes[offset], Literal(Type::U32 | Type::I32, _))
                                && !matches!(self.nodes[other], Literal(..))
                                && let Some(&sum) = self
                                    .gvn
                                    .get(&IAdd(base, other))
                                    .or_else(|| self.gvn.get(&IAdd(other, base)))
                            {
                                return self.push(IAdd(sum, offset), line);
                            }
                        }
                    }
                }
                self.push(IAdd(a, b), line)
            }
            SAdd(a, b) => {
                if matches!(self.nodes[b], Literal(_, 0)) {
                    return Some(a);
                }
                if matches!(self.nodes[a], Literal(_, 0)) {
                    return Some(b);
                }
                self.push(SAdd(a, b), line)
            }
            ISub(a, b) => {
                if let Some(result) = self.shifted_rem(a, b, line, uses) {
                    return Some(result);
                }
                // Subtracting a subset of the set bits never borrows. This
                // also folds x - (x / d) * d after power-of-two lowering.
                use g31_bifrost::isa::Bitwise as Bw;
                if let Bitwise(Bw::And, x, m) = self.nodes[b]
                    && x == a
                    && let Literal(_, mask) = self.nodes[m]
                {
                    let keep = self.push(Literal(Type::U32, !mask), line)?;
                    return self.push(Bitwise(Bw::And, a, keep), line);
                }
                if matches!(self.nodes[b], Literal(_, 0)) {
                    return Some(a);
                }
                if a == b {
                    return self.push(Literal(Type::U32, 0), line);
                }
                self.push(ISub(a, b), line)
            }
            SSub(a, b) => {
                if matches!(self.nodes[b], Literal(_, 0)) {
                    return Some(a);
                }
                if a == b {
                    return self.push(Literal(Type::I32, 0), line);
                }
                self.push(SSub(a, b), line)
            }
            IMul(a, b) | SMul(a, b) => {
                let signed = matches!(expr, SMul(..));
                let zero_ty = if signed { Type::I32 } else { Type::U32 };
                let (lhs, rhs) = if matches!(self.nodes[b], Literal(..)) {
                    (a, b)
                } else {
                    (b, a)
                };
                if let Literal(_, k) = self.nodes[rhs] {
                    if k == 0 {
                        return self.push(Literal(zero_ty, 0), line);
                    }
                    if k == 1 {
                        return Some(lhs);
                    }
                    if k.is_power_of_two() {
                        let sh = self.push(Literal(Type::U32, k.trailing_zeros()), line)?;
                        let shifted =
                            self.push(Bitwise(g31_bifrost::isa::Bitwise::Shl, lhs, sh), line)?;
                        return if signed {
                            self.push(ToSigned(shifted), line)
                        } else {
                            Some(shifted)
                        };
                    }
                }
                self.push(expr, line)
            }
            Bitwise(op @ g31_bifrost::isa::Bitwise::Shl, a, b) => {
                use g31_bifrost::isa::Bitwise as Bw;
                if let Literal(_, s) = self.nodes[b] {
                    let sh = s & 31;
                    if sh == 0 {
                        return Some(a);
                    }
                    // Left shift removes every sign-extension bit from a
                    // matching right shift, leaving just the high-bit mask.
                    if s < 32
                        && let Bitwise(Bw::AShr | Bw::Shr, x, y) = self.nodes[a]
                        && matches!(self.nodes[y], Literal(_, right) if right == s)
                    {
                        let keep = self.push(Literal(Type::U32, u32::MAX << sh), line)?;
                        return self.push(Bitwise(Bw::And, x, keep), line);
                    }
                    if let Bitwise(Bw::And, x, y) = self.nodes[a] {
                        let keep = u32::MAX.wrapping_shl(sh);
                        if matches!(self.nodes[y], Literal(_, m) if m.wrapping_shl(sh) == keep) {
                            return self.push(Bitwise(op, x, b), line);
                        }
                        if matches!(self.nodes[x], Literal(_, m) if m.wrapping_shl(sh) == keep) {
                            return self.push(Bitwise(op, y, b), line);
                        }
                    }
                }
                self.push(Bitwise(op, a, b), line)
            }
            Bitwise(op @ g31_bifrost::isa::Bitwise::And, a, b) => {
                use g31_bifrost::isa::Bitwise as Bw;
                let (val, m_id) = if matches!(self.nodes[b], Literal(..)) {
                    (a, b)
                } else {
                    (b, a)
                };
                if let Literal(_, mask) = self.nodes[m_id] {
                    if mask == u32::MAX {
                        return Some(val);
                    }
                    if let Bitwise(Bw::Or, x, y) = self.nodes[val] {
                        let lo_zero = |z: usize| {
                            matches!(self.nodes[z], Bitwise(Bw::Shl, _, s) if matches!(self.nodes[s], Literal(_, sh) if (u32::MAX.wrapping_shl(sh & 31) & mask) == 0))
                                || matches!(self.nodes[z], Literal(_, v) if (v & mask) == 0)
                        };
                        if lo_zero(y) {
                            return self.simplify(Bitwise(op, x, m_id), line, uses);
                        }
                        if lo_zero(x) {
                            return self.simplify(Bitwise(op, y, m_id), line, uses);
                        }
                    }
                }
                if let Literal(_, mask) = self.nodes[m_id]
                    && mask != 0
                    && mask.wrapping_add(1) & mask == 0
                {
                    let strip = |id: usize, nodes: &[Expr]| -> usize {
                        match nodes[id] {
                            Bitwise(g31_bifrost::isa::Bitwise::And, u, v) => {
                                if let Literal(_, m2) = nodes[v]
                                    && m2 & mask == mask
                                {
                                    u
                                } else if let Literal(_, m2) = nodes[u]
                                    && m2 & mask == mask
                                {
                                    v
                                } else {
                                    id
                                }
                            }
                            _ => id,
                        }
                    };
                    match self.nodes[val] {
                        IAdd(p, q) => {
                            let (np, nq) = (strip(p, &self.nodes), strip(q, &self.nodes));
                            if np != p || nq != q {
                                let sum = self.push(IAdd(np, nq), line)?;
                                return self.push(Bitwise(op, sum, m_id), line);
                            }
                        }
                        SAdd(p, q) => {
                            let (np, nq) = (strip(p, &self.nodes), strip(q, &self.nodes));
                            if np != p || nq != q {
                                let sum = self.push(SAdd(np, nq), line)?;
                                return self.push(Bitwise(op, sum, m_id), line);
                            }
                        }
                        _ => {}
                    }
                }
                self.push(Bitwise(op, a, b), line)
            }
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
                    if let Some((part, k)) = self.scaled_remainder(x, c, line, uses)? {
                        return self.simplify(FMul(part, k), line, uses);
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
                    // (c1 - u) * c2 -> Fma(u, -c2, c1 * c2), (u - c1) * c2 -> Fma(u, c2, -c1 * c2)
                    if let FSub(u, v) = self.nodes[x] {
                        if let Some(c1) = self.f32_val(u)
                            && !self.is_lit(v)
                        {
                            let (slope, bias) = (-c, c1 * c);
                            if slope.is_finite() && bias.is_finite() {
                                let s_id = self.lit(slope, line)?;
                                let b_id = self.lit(bias, line)?;
                                return self.simplify(Fma(v, s_id, b_id), line, uses);
                            }
                        }
                        if let Some(c1) = self.f32_val(v)
                            && !self.is_lit(u)
                        {
                            let bias = -c1 * c;
                            if bias.is_finite() {
                                let b_id = self.lit(bias, line)?;
                                return self.simplify(Fma(u, y, b_id), line, uses);
                            }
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
                // k - (k2 - p) -> p + (k - k2)
                if let FSub(k2_id, p) = self.nodes[b]
                    && let (Some(k1), Some(k2)) = (self.f32_val(a), self.f32_val(k2_id))
                    && (k1 - k2).is_finite()
                {
                    let diff = self.lit(k1 - k2, line)?;
                    return self.simplify(FAdd(p, diff), line, uses);
                }
                // c - (p * q) -> Fma(p, -q, c) if const else FNma(p, q, c)
                // Only contract single-use products so multi-use products stay shared
                // and allow their consumers to run on the ADD pipe (`+FADD.f32`).
                if uses.get(b).copied().unwrap_or(1) <= 1
                    && let FMul(p, q) = self.nodes[b]
                {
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
                // Contract only single-use products so multi-use products stay shared
                // and leave `FAdd` / `FSub` free to dual-issue on the ADD pipe.
                let prefer_mul = |id: usize| -> Option<(usize, usize, bool)> {
                    if let FMul(p, q) = self.nodes[id]
                        && uses.get(id).copied().unwrap_or(1) <= 1
                    {
                        let has_lit = self.is_lit(p) || self.is_lit(q);
                        return Some((p, q, has_lit));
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
                // Fold `other + (bool ? k1 : k2)` -> `Fma(bool, k1 - k2, other + k2)` when
                // the select is single-use, eliminating the `FAdd` + `CSEL` pair.
                for (sel_id, other) in [(x, y), (y, x)] {
                    if uses.get(sel_id).copied().unwrap_or(1) <= 1
                        && let FSelect { cond, yes, no } = self.nodes[sel_id]
                        && self.is_bool(cond, 6)
                        && let (Some(k1), Some(k2)) = (self.f32_val(yes), self.f32_val(no))
                        && (k1 - k2).is_finite()
                    {
                        let diff = self.lit(k1 - k2, line)?;
                        let base = self.simplify(FAdd(other, no), line, uses)?;
                        return self.simplify(Fma(cond, diff, base), line, uses);
                    }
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
                    if cv == -1.0 {
                        return self.simplify(FSub(c, x), line, uses);
                    }
                    if let Some((part, k)) = self.scaled_remainder(x, cv, line, uses)? {
                        return self.simplify(Fma(part, k, c), line, uses);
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
                    // Reassociate `Fma(u, k, FAdd(base, c_lit))` -> `FAdd(base, Fma(u, k, c_lit))`
                    // when `u` is a scalar push uniform and `k, c_lit` are literals, so `Fma(r_u, k, c_lit)`
                    // packs `(k, c_lit)` into one FAU constant slot and forwards via `T` into `ADD=FAdd`.
                    if cv.is_finite()
                        && matches!(self.nodes[x], Input(_, 4..=59))
                        && uses.get(c).copied().unwrap_or(2) <= 1
                        && let FAdd(u_b, v_b) = self.nodes[c]
                        && let Some((base, c_lit)) = if self.is_lit(v_b) && !self.is_lit(u_b) {
                            Some((u_b, v_b))
                        } else if self.is_lit(u_b) && !self.is_lit(v_b) {
                            Some((v_b, u_b))
                        } else {
                            None
                        }
                    {
                        let inner = self.push(Fma(x, y, c_lit), line)?;
                        return self.push(FAdd(base, inner), line);
                    }
                    // Factor matching constant multiplier across a single-use FMA/FMul chain:
                    // `x * k + (... + u * k + ...)` -> `(x + u) * k + (...)`, moving the
                    // extra term from the FMA pipe onto the ADD pipe (`FAdd`).
                    if cv.is_finite()
                        && let Some(y_bits) = match self.nodes[y] {
                            Literal(Type::F32, b) => Some(b),
                            _ => None,
                        }
                        && uses.get(c).copied().unwrap_or(2) <= 1
                        && let Some((other_x, rest)) =
                            self.extract_same_const_mul(c, y_bits, line, uses, 8)?
                    {
                        let sum = self.simplify(FAdd(x, other_x), line, uses)?;
                        return match rest {
                            Some(r) => self.simplify(Fma(sum, y, r), line, uses),
                            None => self.simplify(FMul(sum, y), line, uses),
                        };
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
            Reciprocal(a) => {
                // `1 / length(v)` lowers as `Reciprocal(Reciprocal(ReciprocalSqrt(dot)))`;
                // for `ReciprocalSqrt(u)` (`>= 0` or `NaN`), `1 / (1 / rsq) == rsq`.
                if let Reciprocal(inner) = self.nodes[a]
                    && matches!(self.nodes[inner], ReciprocalSqrt(..))
                {
                    return Some(inner);
                }
                self.push(Reciprocal(a), line)
            }
            IntegerToFloat { input, signed } => {
                // `float(int(u))` is the identity when `u` is already an exact integer float
                // within the signed/unsigned representable range.
                if let FloatToInt { input: u, .. } = self.nodes[input]
                    && let Some((lo, _)) = self.exact_int_float_bounds(u, 6)
                    && (signed || lo >= 0)
                {
                    return Some(u);
                }
                self.push(IntegerToFloat { input, signed }, line)
            }
            other => self.push(other, line),
        }
    }

    /// `mod(x, n) * scale` as `(q - floor(q)) * (n * scale)` with `q = x / n`, which
    /// is there already. This has the same bits if `n` is a power of two. Lookups of
    /// a tile in a texture come down to two sums that way. None if `id` is no such
    /// remainder, or if somebody else needs it as well.
    #[allow(clippy::option_option)]
    fn scaled_remainder(
        &mut self,
        id: usize,
        scale: f32,
        line: usize,
        uses: &[u32],
    ) -> Option<Option<(usize, usize)>> {
        use Expr::{FSub, Floor, Fma};
        let Fma(whole, n, x) = self.nodes[id] else {
            return Some(None);
        };
        let (Floor(q), Some(n)) = (self.nodes[whole], self.f32_val(n)) else {
            return Some(None);
        };
        let power = n < 0. && n.is_normal() && n.to_bits() & 0x7f_ffff == 0;
        let k = -n * scale;
        if !power
            || !k.is_finite()
            || uses.get(id).copied().unwrap_or(2) > 1
            || !self.is_scaled(q, x, -1. / n, 6)
        {
            return Some(None);
        }
        let part = self.simplify(FSub(q, whole), line, uses)?;
        let k = self.lit(k, line)?;
        Some(Some((part, k)))
    }

    /// Whether `q` has the value of `x * s`, for a power of two `s`. It moves through
    /// sums and products without another rounding.
    fn is_scaled(&self, q: usize, x: usize, s: f32, depth: u8) -> bool {
        use Expr::{FAdd, FMul, Fma};
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        let scaled = |q, x| self.is_scaled(q, x, s, depth);
        if let (Some(a), Some(b)) = (self.f32_val(q), self.f32_val(x)) {
            return a == b * s;
        }
        match (self.nodes[q], self.nodes[x]) {
            (FMul(u, v), _) if u == x && self.f32_val(v) == Some(s) => true,
            (Fma(u, v, w), FAdd(a, b)) if self.f32_val(v) == Some(s) => {
                u == a && scaled(w, b) || u == b && scaled(w, a)
            }
            (FAdd(u, v), FAdd(a, b)) => {
                scaled(u, a) && scaled(v, b) || scaled(u, b) && scaled(v, a)
            }
            (FMul(u, v), FMul(a, b)) => u == a && scaled(v, b),
            (Fma(u, v, w), Fma(a, b, c)) => u == a && scaled(v, b) && scaled(w, c),
            _ => false,
        }
    }

    fn assume_select_arm(
        &mut self,
        id: usize,
        cond: usize,
        take_yes: bool,
        line: usize,
        uses: &[u32],
        depth: u8,
    ) -> Option<usize> {
        use Expr::*;
        if id == cond && self.is_bool(cond, 6) {
            return self.lit(if take_yes { 1.0 } else { 0.0 }, line);
        }
        if let FSelect { cond: c2, yes, no } = self.nodes[id]
            && c2 == cond
        {
            return Some(if take_yes { yes } else { no });
        }
        if depth == 0 {
            return Some(id);
        }
        let d = depth - 1;
        match self.nodes[id] {
            FMin(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(FMin(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            FMax(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(FMax(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            FSelect { cond: c2, yes, no } => {
                // Only specialize the condition of a single-use nested `FSelect`
                // (e.g. `(a && b) ? ((b && d) ? x : y) : z` -> `d ? x : y`), never
                // cloning a shared dynamic-index mux (`arr[idx]`) across every arm.
                if uses.get(id).copied().unwrap_or(1) > 1 {
                    return Some(id);
                }
                let c3 = self.assume_select_arm(c2, cond, take_yes, line, uses, d)?;
                if c3 != c2 {
                    self.simplify(FSelect { cond: c3, yes, no }, line, uses)
                } else {
                    Some(id)
                }
            }
            FAdd(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(FAdd(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            FSub(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(FSub(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            FMul(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(FMul(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            Fma(a, b, c) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                let c2 = self.assume_select_arm(c, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b || c2 != c {
                    self.simplify(Fma(a2, b2, c2), line, uses)
                } else {
                    Some(id)
                }
            }
            IAdd(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(IAdd(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            SAdd(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(SAdd(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            ISub(a, b) => {
                let a2 = self.assume_select_arm(a, cond, take_yes, line, uses, d)?;
                let b2 = self.assume_select_arm(b, cond, take_yes, line, uses, d)?;
                if a2 != a || b2 != b {
                    self.simplify(ISub(a2, b2), line, uses)
                } else {
                    Some(id)
                }
            }
            IntegerToFloat { input, signed } => {
                let i2 = self.assume_select_arm(input, cond, take_yes, line, uses, d)?;
                if i2 != input {
                    self.simplify(IntegerToFloat { input: i2, signed }, line, uses)
                } else {
                    Some(id)
                }
            }
            FloatToInt { input, signed } => {
                let i2 = self.assume_select_arm(input, cond, take_yes, line, uses, d)?;
                if i2 != input {
                    self.simplify(FloatToInt { input: i2, signed }, line, uses)
                } else {
                    Some(id)
                }
            }
            _ => Some(id),
        }
    }

    fn extract_same_const_mul(
        &mut self,
        id: usize,
        k_bits: u32,
        line: usize,
        uses: &[u32],
        depth: u8,
    ) -> Option<Option<(usize, Option<usize>)>> {
        if depth == 0 || uses.get(id).copied().unwrap_or(2) > 1 {
            return Some(None);
        }
        let is_k = |n: usize| matches!(self.nodes[n], Expr::Literal(Type::F32, b) if b == k_bits);
        match self.nodes[id] {
            Expr::FMul(u, v) if is_k(v) => Some(Some((u, None))),
            Expr::FMul(u, v) if is_k(u) => Some(Some((v, None))),
            Expr::Fma(u, v, tail) if is_k(v) => Some(Some((u, Some(tail)))),
            Expr::Fma(u, v, tail) if is_k(u) => Some(Some((v, Some(tail)))),
            Expr::Fma(u, v, tail) => {
                if let Some((found, new_tail)) =
                    self.extract_same_const_mul(tail, k_bits, line, uses, depth - 1)?
                {
                    let rebuilt = match new_tail {
                        Some(nt) => self.push(Expr::Fma(u, v, nt), line)?,
                        None => self.push(Expr::FMul(u, v), line)?,
                    };
                    Some(Some((found, Some(rebuilt))))
                } else {
                    Some(None)
                }
            }
            Expr::FAdd(a, b) => {
                if let Some((found, na)) =
                    self.extract_same_const_mul(a, k_bits, line, uses, depth - 1)?
                {
                    let rebuilt = match na {
                        Some(x) => self.simplify(Expr::FAdd(x, b), line, uses)?,
                        None => b,
                    };
                    Some(Some((found, Some(rebuilt))))
                } else if let Some((found, nb)) =
                    self.extract_same_const_mul(b, k_bits, line, uses, depth - 1)?
                {
                    let rebuilt = match nb {
                        Some(x) => self.simplify(Expr::FAdd(a, x), line, uses)?,
                        None => a,
                    };
                    Some(Some((found, Some(rebuilt))))
                } else {
                    Some(None)
                }
            }
            _ => Some(None),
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
    max_nodes: usize,
) -> Option<(Vec<Expr>, Vec<usize>)> {
    let mut b = Builder::new(nodes.len().min(max_nodes), max_nodes)?;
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

fn is_safe_reassoc_factor(nodes: &[Expr], id: usize) -> bool {
    match nodes[id] {
        Expr::Literal(Type::F32, bits) => {
            let v = f32::from_bits(bits);
            v.is_finite()
                && v != 0.0
                && v != 1.0
                && v != -1.0
                && bits != SINCOS_BIAS.to_bits()
                && (1e-10..=1e10).contains(&v.abs())
        }
        Expr::Literal(..) => false,
        _ => true,
    }
}

/// Reassociate one highest-savings pair `(a, b)` of factors across single-use
/// `FMul` chains (`((x * a) * b)` and `Fma(x * a, b, c)` -> `x * (a * b)` /
/// `Fma(x, a * b, c)`). Returns `None` once no pair yields positive savings.
fn reassociate_shared_muls(
    nodes: &[Expr],
    lines: &[usize],
    roots: &mut [usize],
    max_nodes: usize,
) -> Option<(Vec<Expr>, Vec<usize>)> {
    use Expr::*;
    let uses = count_uses(nodes, roots);
    let mut existing_mul = Set::<(usize, usize)>::default();
    for &e in nodes {
        if let FMul(a, b) = e {
            existing_mul.insert((a.min(b), a.max(b)));
        }
    }
    let mut counts = Map::<(usize, usize), usize>::default();
    for &e in nodes {
        let (lhs, rhs) = match e {
            FMul(a, b) | Fma(a, b, _) | FNma(a, b, _) => (a, b),
            _ => continue,
        };
        let mut seen = [(usize::MAX, usize::MAX); 4];
        let mut nseen = 0usize;
        for (inner, outer) in [(lhs, rhs), (rhs, lhs)] {
            if uses[inner] != 1 {
                continue;
            }
            let FMul(u, v) = nodes[inner] else {
                continue;
            };
            if !is_safe_reassoc_factor(nodes, outer) {
                continue;
            }
            for f in [u, v] {
                if !is_safe_reassoc_factor(nodes, f) {
                    continue;
                }
                if matches!(nodes[f], Literal(..)) && matches!(nodes[outer], Literal(..)) {
                    continue;
                }
                let pair = (f.min(outer), f.max(outer));
                if !seen[..nseen].contains(&pair) {
                    seen[nseen] = pair;
                    nseen += 1;
                    *counts.entry(pair).or_default() += 1;
                }
            }
        }
    }

    let mut best: Option<((usize, usize), usize, bool, usize)> = None;
    for (pair, count) in counts {
        let exists = existing_mul.contains(&pair);
        let gain = if exists {
            count
        } else {
            count.saturating_sub(1)
        };
        if gain == 0 {
            continue;
        }
        let better = match best {
            None => true,
            Some((bp, bg, be, bc)) => {
                (gain, exists, count, std::cmp::Reverse(pair)) > (bg, be, bc, std::cmp::Reverse(bp))
            }
        };
        if better {
            best = Some((pair, gain, exists, count));
        }
    }
    let ((best_a, best_b), _, _, _) = best?;

    let mut b = Builder::new(nodes.len().min(max_nodes), max_nodes)?;
    let mut map = vec![0usize; nodes.len()];
    let mut new_uses = Vec::new();
    let mut changed = false;
    for (i, &e) in nodes.iter().enumerate() {
        let line = lines[i];
        let mut rewritten = None;
        let parts = match e {
            FMul(a, c) => Some((a, c, None, false)),
            Fma(a, c, acc) => Some((a, c, Some(acc), false)),
            FNma(a, c, acc) => Some((a, c, Some(acc), true)),
            _ => None,
        };
        if let Some((lhs, rhs, acc_opt, neg)) = parts {
            for (inner, outer) in [(lhs, rhs), (rhs, lhs)] {
                if uses[inner] != 1 {
                    continue;
                }
                let FMul(u, v) = nodes[inner] else {
                    continue;
                };
                let rem = if (u.min(outer), u.max(outer)) == (best_a, best_b) {
                    Some(v)
                } else if (v.min(outer), v.max(outer)) == (best_a, best_b) {
                    Some(u)
                } else {
                    None
                };
                if let Some(rem_id) = rem {
                    let prod = b.simplify(FMul(map[best_a], map[best_b]), line, &new_uses)?;
                    let rebuilt = match (acc_opt, neg) {
                        (None, _) => FMul(map[rem_id], prod),
                        (Some(acc), false) => Fma(map[rem_id], prod, map[acc]),
                        (Some(acc), true) => FNma(map[rem_id], prod, map[acc]),
                    };
                    rewritten = Some(b.simplify(rebuilt, line, &new_uses)?);
                    changed = true;
                    break;
                }
            }
        }
        let id = match rewritten {
            Some(id) => id,
            None => b.simplify(e.remap(&map), line, &new_uses)?,
        };
        map[i] = id;
        if new_uses.len() <= b.nodes.len() {
            new_uses.resize(b.nodes.len(), 0);
        }
        new_uses[id] = new_uses[id].saturating_add(uses[i]);
    }
    if !changed {
        return None;
    }
    for r in roots.iter_mut() {
        *r = map[*r];
    }
    Some((b.nodes, b.lines))
}

#[derive(Clone, Copy)]
struct SumTerm {
    neg: bool,
    factors: [usize; 3],
    len: usize,
}

fn push_mul_term(
    nodes: &[Expr],
    uses: &[u32],
    neg: bool,
    a: usize,
    b: usize,
    out: &mut Vec<SumTerm>,
) {
    if out.len() >= 32 {
        return;
    }
    if uses[a] == 1
        && let Expr::FMul(a1, a2) = nodes[a]
    {
        out.push(SumTerm {
            neg,
            factors: [a1, a2, b],
            len: 3,
        });
    } else if uses[b] == 1
        && let Expr::FMul(b1, b2) = nodes[b]
    {
        out.push(SumTerm {
            neg,
            factors: [a, b1, b2],
            len: 3,
        });
    } else {
        out.push(SumTerm {
            neg,
            factors: [a, b, 0],
            len: 2,
        });
    }
}

fn flatten_sum(
    nodes: &[Expr],
    uses: &[u32],
    id: usize,
    neg: bool,
    is_root: bool,
    out: &mut Vec<SumTerm>,
) -> bool {
    if out.len() >= 32 {
        return false;
    }
    if !is_root && uses[id] != 1 {
        out.push(SumTerm {
            neg,
            factors: [id, 0, 0],
            len: 1,
        });
        return true;
    }
    match nodes[id] {
        Expr::FAdd(a, b) => {
            flatten_sum(nodes, uses, a, neg, false, out)
                && flatten_sum(nodes, uses, b, neg, false, out)
        }
        Expr::FSub(a, b) => {
            flatten_sum(nodes, uses, a, neg, false, out)
                && flatten_sum(nodes, uses, b, !neg, false, out)
        }
        Expr::Fma(a, b, c) => {
            push_mul_term(nodes, uses, neg, a, b, out);
            flatten_sum(nodes, uses, c, neg, false, out)
        }
        Expr::FNma(a, b, c) => {
            push_mul_term(nodes, uses, !neg, a, b, out);
            flatten_sum(nodes, uses, c, neg, false, out)
        }
        Expr::FMul(a, b) if uses[id] == 1 => {
            push_mul_term(nodes, uses, neg, a, b, out);
            true
        }
        _ => {
            out.push(SumTerm {
                neg,
                factors: [id, 0, 0],
                len: 1,
            });
            true
        }
    }
}

fn build_signed_sum(
    b: &mut Builder,
    terms: &[(bool, usize)],
    line: usize,
    new_uses: &[u32],
) -> Option<usize> {
    let mut pos: Vec<usize> = Vec::new();
    let mut neg: Vec<usize> = Vec::new();
    for &(is_neg, val) in terms {
        if is_neg {
            neg.push(val);
        } else {
            pos.push(val);
        }
    }
    if pos.is_empty() {
        let mut acc = *neg.first()?;
        for &v in &neg[1..] {
            acc = b.simplify(Expr::FAdd(acc, v), line, new_uses)?;
        }
        let zero = b.lit(0.0, line)?;
        return b.simplify(Expr::FSub(zero, acc), line, new_uses);
    }
    let mut acc = pos[0];
    for &v in &pos[1..] {
        acc = b.simplify(Expr::FAdd(acc, v), line, new_uses)?;
    }
    for &v in &neg {
        acc = b.simplify(Expr::FSub(acc, v), line, new_uses)?;
    }
    Some(acc)
}

/// Factor a common non-literal multiplier `f` out of 2+ single-use product terms
/// inside maximal sum trees (`dot(n, v * inv)` -> `dot(n, v) * inv`,
/// `base * light + base * lamp + base * em` -> `base * (light + lamp + em)`).
fn factor_common_sum_mul(
    nodes: &[Expr],
    lines: &[usize],
    roots: &mut [usize],
    max_nodes: usize,
) -> Option<(Vec<Expr>, Vec<usize>)> {
    use Expr::*;
    let uses = count_uses(nodes, roots);
    let mut is_root_vec = vec![false; nodes.len()];
    for &r in roots.iter() {
        if r < is_root_vec.len() {
            is_root_vec[r] = true;
        }
    }
    let mut consumed_by_sum = vec![false; nodes.len()];
    for &e in nodes {
        match e {
            FAdd(a, b) | FSub(a, b) => {
                consumed_by_sum[a] = true;
                consumed_by_sum[b] = true;
            }
            Fma(_, _, c) | FNma(_, _, c) => {
                consumed_by_sum[c] = true;
            }
            _ => {}
        }
    }

    let mut plans = Map::<usize, (usize, Vec<SumTerm>)>::default();
    for (i, &e) in nodes.iter().enumerate() {
        if !matches!(e, FAdd(..) | FSub(..) | Fma(..) | FNma(..)) {
            continue;
        }
        let maximal = uses[i] > 1 || is_root_vec[i] || !consumed_by_sum[i];
        if !maximal {
            continue;
        }
        let mut terms = Vec::new();
        if !flatten_sum(nodes, &uses, i, false, true, &mut terms) || terms.len() < 2 {
            continue;
        }
        let mut fcounts = Map::<usize, usize>::default();
        for t in &terms {
            if t.len < 2 {
                continue;
            }
            let mut seen = [usize::MAX; 3];
            let mut nseen = 0usize;
            for &f in &t.factors[..t.len] {
                if matches!(nodes[f], Literal(..)) || seen[..nseen].contains(&f) {
                    continue;
                }
                seen[nseen] = f;
                nseen += 1;
                *fcounts.entry(f).or_default() += 1;
            }
        }
        let best_f = fcounts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .max_by_key(|&(f, c)| (c, std::cmp::Reverse(f)))
            .map(|(f, _)| f);
        if let Some(f) = best_f {
            plans.insert(i, (f, terms));
        }
    }

    if plans.is_empty() {
        return None;
    }

    let mut b = Builder::new(nodes.len().min(max_nodes), max_nodes)?;
    let mut map = vec![0usize; nodes.len()];
    let mut new_uses = Vec::new();
    for (i, &e) in nodes.iter().enumerate() {
        let line = lines[i];
        let id = if let Some((f, terms)) = plans.get(&i) {
            let mut with_f: Vec<(bool, usize)> = Vec::new();
            let mut without_f: Vec<(bool, usize)> = Vec::new();
            for t in terms {
                if t.len >= 2
                    && let Some(pos) = t.factors[..t.len].iter().position(|&x| x == *f)
                {
                    let mut rem = [0usize; 2];
                    let mut rlen = 0usize;
                    for (k, &x) in t.factors[..t.len].iter().enumerate() {
                        if k != pos {
                            rem[rlen] = map[x];
                            rlen += 1;
                        }
                    }
                    let val = if rlen == 1 {
                        rem[0]
                    } else {
                        b.simplify(FMul(rem[0], rem[1]), line, &new_uses)?
                    };
                    with_f.push((t.neg, val));
                } else {
                    let val = match t.len {
                        1 => map[t.factors[0]],
                        2 => {
                            b.simplify(FMul(map[t.factors[0]], map[t.factors[1]]), line, &new_uses)?
                        }
                        _ => {
                            let p = b.simplify(
                                FMul(map[t.factors[0]], map[t.factors[1]]),
                                line,
                                &new_uses,
                            )?;
                            b.simplify(FMul(p, map[t.factors[2]]), line, &new_uses)?
                        }
                    };
                    without_f.push((t.neg, val));
                }
            }
            let inner_sum = build_signed_sum(&mut b, &with_f, line, &new_uses)?;
            let factored = b.simplify(FMul(inner_sum, map[*f]), line, &new_uses)?;
            if without_f.is_empty() {
                factored
            } else {
                without_f.push((false, factored));
                build_signed_sum(&mut b, &without_f, line, &new_uses)?
            }
        } else {
            b.simplify(e.remap(&map), line, &new_uses)?
        };
        map[i] = id;
        if new_uses.len() <= b.nodes.len() {
            new_uses.resize(b.nodes.len(), 0);
        }
        new_uses[id] = new_uses[id].saturating_add(uses[i]);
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

/// What the shader hands on.
fn exports(shader: &Shader<'_>) -> Vec<usize> {
    let mut roots = Vec::new();
    roots.extend_from_slice(&shader.main.idx[..shader.main.len]);
    if let Some(v) = &shader.varying {
        roots.extend_from_slice(&v.idx[..v.len]);
    }
    for (_, val) in &shader.extra {
        if let Some(v) = val {
            roots.extend_from_slice(&v.idx[..v.len]);
        }
    }
    for entry in &shader.outputs.entries {
        if let Some(v) = &entry.value {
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
    roots.extend(shader.frag_depth);
    roots.extend(shader.sample_mask);
    for c in shader.clip.into_iter().flatten() {
        roots.push(c);
    }
    for varying in &shader.general_varyings_out {
        if let Some(v) = &varying.value {
            roots.extend_from_slice(&v.idx[..v.len]);
        }
    }
    for act in &shader.compute.acts {
        roots.extend(act.sources());
    }
    roots
}

fn collect_roots(shader: &Shader<'_>) -> Vec<usize> {
    let mut roots = exports(shader);
    for l in &shader.lookups {
        l.for_each_source(|s| roots.push(s));
    }
    for lp in &shader.general_loops {
        roots.extend_from_slice(&lp.init);
        roots.extend_from_slice(&lp.phis);
        roots.push(lp.cond);
        roots.extend_from_slice(&lp.next);
        if let Some(b) = lp.broken {
            roots.push(b);
        }
        roots.extend_from_slice(&lp.outs);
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
        // Fuse `Discard(Less, 0.0, FCompare(cmp, a, b))` into `Discard(dcmp, a, b)`
        // (eliminating the intermediate CSEL + 0.0 literal on `if (a < b) discard;`).
        if matches!(d.cmp, g31_bifrost::isa::DiscardComparison::Less)
            && matches!(shader.nodes[d.left], Expr::Literal(Type::F32, bits) if f32::from_bits(bits) == 0.0)
            && let Expr::FCompare(fc, a, b) = shader.nodes[d.right]
        {
            use g31_bifrost::isa::{DiscardComparison as Dc, FloatCmp as Fc};
            match fc {
                Fc::Eq => {
                    d.cmp = Dc::Equal;
                    d.left = a;
                    d.right = b;
                }
                Fc::Gt => {
                    d.cmp = Dc::Less;
                    d.left = b;
                    d.right = a;
                }
                Fc::Ge => {
                    d.cmp = Dc::LessEqual;
                    d.left = b;
                    d.right = a;
                }
                _ => {}
            }
        }
    }
    if let Some(ps) = &mut shader.point_size {
        *ps = next();
    }
    let last = [&mut shader.frag_depth, &mut shader.sample_mask];
    for node in last.into_iter().flatten() {
        *node = next();
    }
    for slot in shader.clip.iter_mut().flatten() {
        *slot = next();
    }
    for varying in &mut shader.general_varyings_out {
        if let Some(v) = &mut varying.value {
            for lane in &mut v.idx[..v.len] {
                *lane = next();
            }
        }
    }
    for act in &mut shader.compute.acts {
        act.map_sources(|_| next());
    }
    for l in &mut shader.lookups {
        l.map_sources(|_| next());
    }
    for lp in &mut shader.general_loops {
        for x in &mut lp.init {
            *x = next();
        }
        for x in &mut lp.phis {
            *x = next();
        }
        lp.cond = next();
        for x in &mut lp.next {
            *x = next();
        }
        if let Some(b) = &mut lp.broken {
            *b = next();
        }
        for x in &mut lp.outs {
            *x = next();
        }
    }
    debug_assert_eq!(at, roots.len());
}

pub(super) fn optimize<'a>(shader: &Shader<'a>) -> Option<Shader<'a>> {
    if !shader.fast_opt
        || shader.language == Language::Spirv
        || !shader.block_nodes.is_empty()
        || !shader.tables.is_empty()
        || (!shader.general && !shader.lookups.is_empty())
    {
        return None;
    }

    let mut roots = collect_roots(shader);
    // Pass 1: Constant fold + replace slow 21-op trig expansions with shared 9-op Bifrost trig.
    let mut trig_by_result = Map::<usize, (usize, bool)>::default();
    for &(res, x, is_cos) in &shader.trig_ops {
        trig_by_result.insert(res, (x, is_cos));
    }
    let max_nodes = if shader.general {
        super::general::MAX_GENERAL_NODES
    } else {
        super::MAX_NODES
    };
    let mut b = Builder::new(shader.nodes.len().min(max_nodes), max_nodes)?;
    let mut map = vec![0usize; shader.nodes.len()];
    let mut trig_cache = Map::<usize, SharedTrig>::default();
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
        let (next_nodes, next_lines) = run_pass(&nodes, &lines, &mut roots, max_nodes)?;
        let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
        nodes = comp_nodes;
        lines = comp_lines;
        if nodes.len() >= prev_len {
            break;
        }
    }

    // Pass 2b: Reassociate left-chained scalar products shared across vector lanes
    // (`((v.x * s1) * s2)` -> `v.x * (s1 * s2)`) and factor common non-constant
    // multipliers out of sum / dot-product trees (`dot(n, v * inv)` -> `dot(n, v) * inv`,
    // `base * light + base * lamp + base * em` -> `base * (light + lamp + em)`).
    if shader.general {
        let mut changed = false;
        for _ in 0..16 {
            let Some((next_nodes, next_lines)) =
                reassociate_shared_muls(&nodes, &lines, &mut roots, max_nodes)
            else {
                break;
            };
            let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
            nodes = comp_nodes;
            lines = comp_lines;
            changed = true;
        }
        for _ in 0..4 {
            let Some((next_nodes, next_lines)) =
                factor_common_sum_mul(&nodes, &lines, &mut roots, max_nodes)
            else {
                break;
            };
            let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
            nodes = comp_nodes;
            lines = comp_lines;
            changed = true;
        }
        if changed {
            for _ in 0..3 {
                let prev_len = nodes.len();
                let (next_nodes, next_lines) = run_pass(&nodes, &lines, &mut roots, max_nodes)?;
                let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
                nodes = comp_nodes;
                lines = comp_lines;
                if nodes.len() >= prev_len {
                    break;
                }
            }
        }
    }

    let mut out = Shader {
        stage: shader.stage,
        language: shader.language,
        translated: shader.translated,
        source: shader.source,
        attempt: shader.attempt,
        choices: shader.choices,
        uniforms: shader.uniforms.clone(),
        blocks: shader.blocks.clone(),
        block_nodes: Vec::new(),
        tables: Vec::new(),
        integer: shader.integer.clone(),
        input: shader.input,
        output: shader.output,
        extra: shader.extra.clone(),
        outputs: shader.outputs.clone(),
        nodes,
        lines,
        main: shader.main.clone(),
        discards: shader.discards.clone(),
        staged_discard: shader.staged_discard,
        staged_tint: shader.staged_tint,
        mesh_alu: shader.mesh_alu,
        fast_opt: shader.fast_opt,
        uniform_guard_specs: Vec::new(),
        vs_const_specs: Vec::new(),
        disable_fp16_blend: shader.disable_fp16_blend,
        fixed_function_mrt: shader.fixed_function_mrt,
        fragment_alu: shader.fragment_alu,
        sample_alu: shader.sample_alu,
        alpha_test: shader.alpha_test,
        trig: shader.trig.clone(),
        trig_ops: Vec::new(),
        point_size: shader.point_size,
        frag_depth: shader.frag_depth,
        sample_mask: shader.sample_mask,
        sample_point: shader.sample_point,
        varying: shader.varying.clone(),
        sampler: shader.sampler,
        second_sampler: shader.second_sampler,
        lookups: shader.lookups.clone(),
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
        general: shader.general,
        general_attrs: shader.general_attrs.clone(),
        general_varyings_in: shader.general_varyings_in.clone(),
        general_varyings_out: shader.general_varyings_out.clone(),
        exchange: shader.exchange.clone(),
        general_samplers: shader.general_samplers.clone(),
        general_uniforms: shader.general_uniforms.clone(),
        uniform_locations: shader.uniform_locations,
        general_ubo_slices: shader.general_ubo_slices.clone(),
        general_loops: shader.general_loops.clone(),
        compute: shader.compute.clone(),
    };
    write_roots(&mut out, &roots);
    let mut changed = !out.general_loops.is_empty() && optimize_general_loops(&mut out, max_nodes);
    // What a round removes can leave more selections with one possible arm.
    const ROUNDS: usize = 4;
    for _ in 0..ROUNDS {
        changed |= out.general && settle(&mut out);
        if !std::mem::take(&mut changed) {
            break;
        }
        let mut roots = collect_roots(&out);
        let mut nodes = std::mem::take(&mut out.nodes);
        let mut lines = std::mem::take(&mut out.lines);
        let (c_nodes, c_lines) = compact_live(&nodes, &lines, &mut roots)?;
        nodes = c_nodes;
        lines = c_lines;
        for _ in 0..3 {
            let prev_len = nodes.len();
            let (next_nodes, next_lines) = run_pass(&nodes, &lines, &mut roots, max_nodes)?;
            let (comp_nodes, comp_lines) = compact_live(&next_nodes, &next_lines, &mut roots)?;
            nodes = comp_nodes;
            lines = comp_lines;
            if nodes.len() >= prev_len {
                break;
            }
        }
        out.nodes = nodes;
        out.lines = lines;
        write_roots(&mut out, &roots);
    }
    if out.general && out.stage == Stage::Fragment && out.general_loops.is_empty() {
        let mut roots = collect_roots(&out);
        if let Some(packed) = byte_select::pack(&out.nodes, &out.lines, &mut roots, max_nodes) {
            (out.nodes, out.lines) = packed;
            write_roots(&mut out, &roots);
        }
    }
    if out.stage == Stage::Fragment {
        let mut roots = collect_roots(&out);
        let mut nodes = std::mem::take(&mut out.nodes);
        let mut lines = std::mem::take(&mut out.lines);
        if factor_repeated_fma_scale(&mut nodes, &mut lines, &mut roots, max_nodes)
            && let Some((c_nodes, c_lines)) = compact_live(&nodes, &lines, &mut roots)
        {
            nodes = c_nodes;
            lines = c_lines;
        }
        out.nodes = nodes;
        out.lines = lines;
        write_roots(&mut out, &roots);
    }
    Some(out)
}

/// Replace selections that matter only in one arm of another selection on the
/// same condition by what they are there.
fn settle(shader: &mut Shader<'_>) -> bool {
    let live = vec![true; shader.nodes.len()];
    // A loop has to end in pixels that do not need it, too.
    let Some(needs) = Needs::new(shader, &live, &exports(shader), true) else {
        return false;
    };
    let mut map: Vec<usize> = (0..live.len()).collect();
    let mut found = false;
    for i in 0..map.len() {
        if let Some(arm) = needs.only_arm(shader, i) {
            map[i] = map[arm];
            found = true;
        }
    }
    if found {
        for node in &mut shader.nodes {
            *node = node.remap(&map);
        }
        let mut roots = collect_roots(shader);
        for r in &mut roots {
            *r = map[*r];
        }
        write_roots(shader, &roots);
    }
    found
}

/// Split repeated `Fma(x, pow2_k, c_i)` (same `(x, k)` appearing >= 2 times)
/// into one shared `FMul(x, pow2_k)` plus `FAdd(scaled, c_i)`. Because `pow2_k`
/// is a normal power of two (mantissa == 0), scaling is bit-exact, eliminates
/// duplicate scale literals, and moves each bias add onto the ADD pipe.
fn factor_repeated_fma_scale(
    nodes: &mut Vec<Expr>,
    lines: &mut Vec<usize>,
    roots: &mut [usize],
    max_nodes: usize,
) -> bool {
    let uses = count_uses(nodes, roots);
    let mut counts: Map<(usize, u32), u32> = Map::default();
    let is_pow2 = |bits: u32| -> bool {
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x007f_ffff;
        exp != 0
            && exp != 0xff
            && mant == 0
            && bits != 1.0f32.to_bits()
            && bits != (-1.0f32).to_bits()
    };
    for (i, &e) in nodes.iter().enumerate() {
        if uses[i] == 0 {
            continue;
        }
        if let Expr::Fma(x, y, _c) = e
            && let Expr::Literal(Type::F32, kbits) = nodes[y]
            && is_pow2(kbits)
        {
            *counts.entry((x, kbits)).or_insert(0) += 1;
        }
    }
    if !counts.values().any(|&cnt| cnt >= 2) {
        return false;
    }
    let mut shared: Map<(usize, u32), usize> = Map::default();
    let mut out_nodes = Vec::with_capacity(nodes.len() + 4);
    let mut out_lines = Vec::with_capacity(lines.len() + 4);
    let mut map = vec![0usize; nodes.len()];
    let mut changed = false;
    for (i, &e) in nodes.iter().enumerate() {
        let line = lines[i];
        let remapped = e.remap(&map);
        if uses[i] > 0
            && let Expr::Fma(a, b, c) = remapped
            && matches!(out_nodes[a], Expr::Input(_, 4..=59))
            && matches!(out_nodes[b], Expr::Literal(Type::F32, _))
            && let Expr::FAdd(u_b, v_b) = out_nodes[c]
            && let Some((base, c_lit)) = if matches!(out_nodes[v_b], Expr::Literal(Type::F32, _))
                && !matches!(out_nodes[u_b], Expr::Literal(..))
            {
                Some((u_b, v_b))
            } else if matches!(out_nodes[u_b], Expr::Literal(Type::F32, _))
                && !matches!(out_nodes[v_b], Expr::Literal(..))
            {
                Some((v_b, u_b))
            } else {
                None
            }
            && out_nodes.len() + 2 <= max_nodes
        {
            let inner = out_nodes.len();
            out_nodes.push(Expr::Fma(a, b, c_lit));
            out_lines.push(line);
            map[i] = out_nodes.len();
            out_nodes.push(Expr::FAdd(base, inner));
            out_lines.push(line);
            changed = true;
            continue;
        }
        if uses[i] > 0
            && let Expr::Fma(x, y, c) = e
            && let Expr::Literal(Type::F32, kbits) = nodes[y]
            && counts.get(&(x, kbits)).copied().unwrap_or(0) >= 2
        {
            let scaled = if let Some(&id) = shared.get(&(x, kbits)) {
                id
            } else {
                if out_nodes.len() + 2 > max_nodes {
                    return false;
                }
                let id = out_nodes.len();
                out_nodes.push(Expr::FMul(map[x], map[y]));
                out_lines.push(line);
                shared.insert((x, kbits), id);
                id
            };
            if out_nodes.len() >= max_nodes {
                return false;
            }
            map[i] = out_nodes.len();
            out_nodes.push(Expr::FAdd(scaled, map[c]));
            out_lines.push(line);
            changed = true;
            continue;
        }
        if out_nodes.len() >= max_nodes {
            return false;
        }
        map[i] = out_nodes.len();
        out_nodes.push(remapped);
        out_lines.push(line);
    }
    if changed {
        for r in roots.iter_mut() {
            *r = map[*r];
        }
        *nodes = out_nodes;
        *lines = out_lines;
    }
    changed
}

fn is_bool_slice(nodes: &[Expr], id: usize, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(&e) = nodes.get(id) else {
        return false;
    };
    let d = depth - 1;
    match e {
        Expr::FCompare(..) => true,
        Expr::Literal(Type::F32, bits) => {
            let v = f32::from_bits(bits);
            v == 0.0 || v == 1.0
        }
        Expr::FMin(a, b) | Expr::FMax(a, b) => {
            is_bool_slice(nodes, a, d) && is_bool_slice(nodes, b, d)
        }
        Expr::FSelect { yes, no, .. } => {
            is_bool_slice(nodes, yes, d) && is_bool_slice(nodes, no, d)
        }
        Expr::FSub(one, p) => {
            matches!(nodes.get(one), Some(&Expr::Literal(Type::F32, bits)) if f32::from_bits(bits) == 1.0)
                && is_bool_slice(nodes, p, d)
        }
        _ => false,
    }
}

fn cond_implies_true(nodes: &[Expr], c: usize, b: usize, depth: u8) -> bool {
    if c == b {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let d = depth - 1;
    match nodes.get(c).copied() {
        Some(Expr::FMax(x, y)) => {
            cond_implies_true(nodes, x, b, d) || cond_implies_true(nodes, y, b, d)
        }
        Some(Expr::FSelect { cond, yes, no }) => {
            let y_one = matches!(nodes.get(yes), Some(&Expr::Literal(Type::F32, bits)) if f32::from_bits(bits) == 1.0);
            (y_one && cond_implies_true(nodes, cond, b, d)) || cond_implies_true(nodes, no, b, d)
        }
        _ => false,
    }
}

fn cond_implies_zero(nodes: &[Expr], c: usize, b: usize, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let d = depth - 1;
    let fval = |id: usize| match nodes.get(id) {
        Some(&Expr::Literal(Type::F32, bits)) => Some(f32::from_bits(bits)),
        _ => None,
    };
    if fval(c) == Some(0.0) {
        return true;
    }
    match nodes.get(c).copied() {
        Some(Expr::FloatToInt { input, .. }) | Some(Expr::IntegerToFloat { input, .. }) => {
            cond_implies_zero(nodes, input, b, d)
        }
        Some(Expr::FSub(one, inner)) if fval(one) == Some(1.0) => {
            cond_implies_true(nodes, inner, b, 6)
        }
        Some(Expr::FMul(x, y)) | Some(Expr::FMin(x, y)) => {
            cond_implies_zero(nodes, x, b, d) || cond_implies_zero(nodes, y, b, d)
        }
        Some(Expr::FSelect { cond, yes, no }) => {
            if cond_implies_true(nodes, cond, b, 6) {
                cond_implies_zero(nodes, yes, b, d)
            } else if cond_implies_zero(nodes, cond, b, d) {
                cond_implies_zero(nodes, no, b, d)
            } else {
                cond_implies_zero(nodes, yes, b, d) && cond_implies_zero(nodes, no, b, d)
            }
        }
        _ => false,
    }
}

fn is_preserved_when_true(nodes: &[Expr], expr: usize, phi: usize, b: usize, depth: u8) -> bool {
    if expr == phi {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let d = depth - 1;
    let fval = |id: usize| match nodes.get(id) {
        Some(&Expr::Literal(Type::F32, bits)) => Some(f32::from_bits(bits)),
        _ => None,
    };
    match nodes.get(expr).copied() {
        Some(Expr::FSelect { cond, yes, no }) => {
            if cond_implies_true(nodes, cond, b, 6) {
                is_preserved_when_true(nodes, yes, phi, b, d)
            } else if cond_implies_zero(nodes, cond, b, 6) {
                is_preserved_when_true(nodes, no, phi, b, d)
            } else {
                is_preserved_when_true(nodes, yes, phi, b, d)
                    && is_preserved_when_true(nodes, no, phi, b, d)
            }
        }
        // `opt` folds `c ? (a + 1.0) : a` -> `FAdd(a, c)` (and integer `IAdd`/`SAdd`).
        Some(Expr::FAdd(x, y) | Expr::IAdd(x, y) | Expr::SAdd(x, y)) => {
            (is_preserved_when_true(nodes, x, phi, b, d) && cond_implies_zero(nodes, y, b, 6))
                || (is_preserved_when_true(nodes, y, phi, b, d)
                    && cond_implies_zero(nodes, x, b, 6))
        }
        // `opt` folds `c ? a : (a + 1)` -> `ISub(IAdd(a, 1), int(c))`.
        Some(Expr::ISub(base, c)) => {
            let is_int_one = |id: usize| {
                matches!(
                    nodes.get(id),
                    Some(&Expr::Literal(Type::I32 | Type::U32, 1))
                )
            };
            if cond_implies_zero(nodes, c, b, 6) {
                is_preserved_when_true(nodes, base, phi, b, d)
            } else if let Some(&Expr::FloatToInt { input: ci, .. }) = nodes.get(c)
                && cond_implies_true(nodes, ci, b, 6)
                && let Some(Expr::IAdd(u, v) | Expr::SAdd(u, v)) = nodes.get(base).copied()
            {
                (is_int_one(v) && is_preserved_when_true(nodes, u, phi, b, d))
                    || (is_int_one(u) && is_preserved_when_true(nodes, v, phi, b, d))
            } else {
                false
            }
        }
        // `opt` folds `c ? a : (a + 1.0)` -> `FSub(FAdd(a, 1.0), c)`.
        Some(Expr::FSub(base, c)) => {
            if cond_implies_zero(nodes, c, b, 6) {
                is_preserved_when_true(nodes, base, phi, b, d)
            } else if cond_implies_true(nodes, c, b, 6)
                && let Some(Expr::FAdd(u, v)) = nodes.get(base).copied()
            {
                (fval(v) == Some(1.0) && is_preserved_when_true(nodes, u, phi, b, d))
                    || (fval(u) == Some(1.0) && is_preserved_when_true(nodes, v, phi, b, d))
            } else {
                false
            }
        }
        // `opt` folds `c ? (a + k) : a` -> `Fma(c, k, a)` and `c ? a : (a + k)` -> `Fma(c, -k, FAdd(a, k))`.
        Some(Expr::Fma(c, nk, base)) => {
            if (cond_implies_zero(nodes, c, b, 6) || cond_implies_zero(nodes, nk, b, 6))
                && is_preserved_when_true(nodes, base, phi, b, d)
            {
                true
            } else if cond_implies_true(nodes, c, b, 6)
                && let (Some(nkv), Some(Expr::FAdd(u, kv_id))) =
                    (fval(nk), nodes.get(base).copied())
            {
                (fval(kv_id) == Some(-nkv) && is_preserved_when_true(nodes, u, phi, b, d))
                    || (fval(u) == Some(-nkv) && is_preserved_when_true(nodes, kv_id, phi, b, d))
            } else {
                false
            }
        }
        _ => false,
    }
}

fn collect_false_implied(nodes: &[Expr], b: usize, out: &mut Vec<usize>, depth: u8) {
    if out.contains(&b) {
        return;
    }
    out.push(b);
    if depth == 0 {
        return;
    }
    match nodes.get(b).copied() {
        Some(Expr::FMax(x, y)) if is_bool_slice(nodes, x, 6) && is_bool_slice(nodes, y, 6) => {
            collect_false_implied(nodes, x, out, depth - 1);
            collect_false_implied(nodes, y, out, depth - 1);
        }
        Some(Expr::FSelect { cond, yes, no })
            if matches!(nodes.get(yes), Some(&Expr::Literal(Type::F32, bits)) if f32::from_bits(bits) == 1.0)
                && is_bool_slice(nodes, cond, 6)
                && is_bool_slice(nodes, no, 6) =>
        {
            collect_false_implied(nodes, cond, out, depth - 1);
            collect_false_implied(nodes, no, out, depth - 1);
        }
        _ => {}
    }
}

fn subst_node(
    nodes: &mut Vec<Expr>,
    lines: &mut Vec<usize>,
    id: usize,
    zero_id: usize,
    zeros: &[usize],
    memo: &mut Map<usize, usize>,
    max_nodes: usize,
) -> Option<usize> {
    if zeros.contains(&id) {
        return Some(zero_id);
    }
    if let Some(&hit) = memo.get(&id) {
        return Some(hit);
    }
    let expr = nodes[id];
    let line = lines[id];
    let mut changed = false;
    let mut map_src = |s: usize| -> Option<usize> {
        let r = subst_node(nodes, lines, s, zero_id, zeros, memo, max_nodes)?;
        if r != s {
            changed = true;
        }
        Some(r)
    };
    let mut remap_pairs = [0usize; 4];
    let mut orig_srcs = [0usize; 4];
    let mut slen = 0usize;
    for s in expr.sources() {
        orig_srcs[slen] = s;
        remap_pairs[slen] = map_src(s)?;
        slen += 1;
    }
    let res = if !changed {
        id
    } else {
        if nodes.len() >= max_nodes {
            return None;
        }
        let mut tbl = vec![0usize; id + 1];
        for k in 0..slen {
            tbl[orig_srcs[k]] = remap_pairs[k];
        }
        let nid = nodes.len();
        nodes.push(expr.remap(&tbl));
        lines.push(line);
        nid
    };
    memo.insert(id, res);
    Some(res)
}

fn optimize_general_loops(shader: &mut Shader<'_>, max_nodes: usize) -> bool {
    let n = shader.nodes.len();
    let nloops = shader.general_loops.len();
    let mut live_lanes: Vec<Vec<bool>> = shader
        .general_loops
        .iter()
        .map(|lp| vec![false; lp.phis.len()])
        .collect();
    let mut used_out_node = vec![false; n];
    // Mark all roots outside loop bodies.
    let mut ext_roots = exports(shader);
    for l in &shader.lookups {
        l.for_each_source(|s| ext_roots.push(s));
    }
    for lp in &shader.general_loops {
        ext_roots.push(lp.cond);
        if let Some(b) = lp.broken {
            ext_roots.push(b);
        }
    }
    let mut ext_live = vec![false; n];
    for &r in &ext_roots {
        if r < n {
            ext_live[r] = true;
        }
    }
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            if ext_live[i] {
                for s in shader.nodes[i].sources() {
                    if !ext_live[s] {
                        ext_live[s] = true;
                        changed = true;
                    }
                }
            }
        }
        for lid in 0..nloops {
            let lp = &shader.general_loops[lid];
            for j in 0..lp.phis.len() {
                if !live_lanes[lid][j] && (ext_live[lp.outs[j]] || ext_live[lp.phis[j]]) {
                    live_lanes[lid][j] = true;
                    if ext_live[lp.outs[j]] {
                        used_out_node[lp.outs[j]] = true;
                    }
                    ext_live[lp.init[j]] = true;
                    ext_live[lp.next[j]] = true;
                    changed = true;
                } else if ext_live[lp.outs[j]] {
                    used_out_node[lp.outs[j]] = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut any_changed = false;
    // 1. Drop dead loop-carried lanes (never read outside and never read by cond/broken/live next).
    for lid in 0..nloops {
        let lp = &mut shader.general_loops[lid];
        let keep_cnt = live_lanes[lid].iter().filter(|&&b| b).count();
        if keep_cnt > 0 && keep_cnt < lp.phis.len() {
            let mut j = 0;
            let mask = &live_lanes[lid];
            lp.init.retain(|_| {
                let k = mask[j];
                j += 1;
                k
            });
            j = 0;
            lp.phis.retain(|_| {
                let k = mask[j];
                j += 1;
                k
            });
            j = 0;
            lp.next.retain(|_| {
                let k = mask[j];
                j += 1;
                k
            });
            j = 0;
            lp.outs.retain(|_| {
                let k = mask[j];
                j += 1;
                k
            });
            any_changed = true;
        }
    }

    // 2. Hoist `lp.broken` to an early exit at the top of the loop body whenever every
    //    live-out lane is guaranteed preserved on break, then substitute `broken = 0.0`
    //    into `lp.next` so per-iteration break guards fold away.
    for lid in 0..nloops {
        let (b, early, phis, nexts, outs) = {
            let lp = &shader.general_loops[lid];
            (
                lp.broken,
                lp.early_break,
                lp.phis.clone(),
                lp.next.clone(),
                lp.outs.clone(),
            )
        };
        let Some(b) = b else {
            continue;
        };
        // What such a loop does to memory comes before the end of an iteration.
        if early || shader.has_effects(shader.general_loops[lid].acts.clone()) {
            continue;
        }
        let all_preserved = (0..phis.len()).all(|j| {
            !used_out_node[outs[j]]
                || is_preserved_when_true(&shader.nodes, nexts[j], phis[j], b, 8)
        });
        if !all_preserved {
            continue;
        }
        let mut zeros = Vec::new();
        collect_false_implied(&shader.nodes, b, &mut zeros, 6);
        let zero_id = match shader
            .nodes
            .iter()
            .position(|e| matches!(e, Expr::Literal(Type::F32, 0)))
        {
            Some(id) => id,
            None => {
                if shader.nodes.len() >= max_nodes {
                    continue;
                }
                let id = shader.nodes.len();
                shader.nodes.push(Expr::Literal(Type::F32, 0));
                shader.lines.push(shader.general_loops[lid].line);
                id
            }
        };
        let mut memo = Map::default();
        let mut new_nexts = Vec::with_capacity(nexts.len());
        let mut ok = true;
        for &nx in &nexts {
            if let Some(rn) = subst_node(
                &mut shader.nodes,
                &mut shader.lines,
                nx,
                zero_id,
                &zeros,
                &mut memo,
                max_nodes,
            ) {
                new_nexts.push(rn);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            shader.general_loops[lid].next = new_nexts;
            shader.general_loops[lid].early_break = true;
            any_changed = true;
        }
    }

    // 3. Fold `early_break` conditions directly into `lp.cond` (and hoist loop-invariant
    //    upper-bound breaks `if (guard && i >= bound) break;` into a preheader `eff_lim`)
    //    so each iteration executes a single conditional back-edge branch.
    for lid in 0..nloops {
        let (early, Some(b), cond, phis, line) = ({
            let lp = &shader.general_loops[lid];
            (lp.early_break, lp.broken, lp.cond, lp.phis.clone(), lp.line)
        }) else {
            continue;
        };
        if !early || shader.nodes.len() + 32 > max_nodes {
            continue;
        }
        let in_loop = shader.changes_with(&phis, lid);
        let is_lit_f32 = |nodes: &[Expr], id: usize, v: f32| matches!(nodes.get(id), Some(&Expr::Literal(Type::F32, bits)) if f32::from_bits(bits) == v);
        let is_lit_u32 = |nodes: &[Expr], id: usize, v: u32| matches!(nodes.get(id), Some(&Expr::Literal(Type::U32 | Type::I32, bits)) if bits == v);
        // Match `phi < lim` (signed int or float, including `float(int_phi) < lim` handled via disjuncts).
        let match_lt = |nodes: &[Expr], id: usize| -> Option<(usize, usize, bool)> {
            use g31_bifrost::isa::FloatCmp as Fc;
            match *nodes.get(id)? {
                Expr::FCompare(Fc::SGt, lim, p) if phis.contains(&p) && !in_loop[lim] => {
                    Some((p, lim, true))
                }
                Expr::FCompare(Fc::Gt, lim, p) if phis.contains(&p) && !in_loop[lim] => {
                    Some((p, lim, false))
                }
                Expr::FSub(one, inner) if is_lit_f32(nodes, one, 1.0) => match *nodes.get(inner)? {
                    Expr::FCompare(Fc::SGe, p, lim) if phis.contains(&p) && !in_loop[lim] => {
                        Some((p, lim, true))
                    }
                    Expr::FCompare(Fc::Ge, p, lim) if phis.contains(&p) && !in_loop[lim] => {
                        Some((p, lim, false))
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        let mut disjuncts = Vec::new();
        let mut stack = vec![b];
        while let Some(cur) = stack.pop() {
            if disjuncts.len() > 8 {
                break;
            }
            match shader.nodes.get(cur).copied() {
                Some(Expr::FMax(x, y)) => {
                    stack.push(y);
                    stack.push(x);
                }
                Some(Expr::FSelect {
                    cond: x,
                    yes,
                    no: y,
                }) if is_lit_f32(&shader.nodes, yes, 1.0) => {
                    stack.push(y);
                    stack.push(x);
                }
                Some(_) => disjuncts.push(cur),
                None => {}
            }
        }
        let match_ge_atom = |nodes: &[Expr],
                             id: usize,
                             phi: usize,
                             signed: bool|
         -> Option<usize> {
            use g31_bifrost::isa::FloatCmp as Fc;
            match *nodes.get(id)? {
                Expr::FCompare(Fc::SGe, p, bd) if signed && p == phi && !in_loop[bd] => Some(bd),
                Expr::FCompare(Fc::Ge, p, bd) if !signed && p == phi && !in_loop[bd] => Some(bd),
                Expr::FSub(one, inner) if is_lit_f32(nodes, one, 1.0) => match *nodes.get(inner)? {
                    Expr::FCompare(Fc::SGt, bd, p) if signed && p == phi && !in_loop[bd] => {
                        Some(bd)
                    }
                    Expr::FCompare(Fc::Gt, bd, p) if !signed && p == phi && !in_loop[bd] => {
                        Some(bd)
                    }
                    _ => None,
                },
                _ => None,
            }
        };
        let match_ge_f32_of_iphi = |nodes: &[Expr], id: usize, phi: usize| -> Option<usize> {
            use g31_bifrost::isa::FloatCmp as Fc;
            let is_fp = |n: usize| matches!(nodes.get(n), Some(&Expr::IntegerToFloat { input, .. }) if input == phi);
            match *nodes.get(id)? {
                Expr::FCompare(Fc::Ge, p, bd) if is_fp(p) && !in_loop[bd] => Some(bd),
                Expr::FSub(one, inner) if is_lit_f32(nodes, one, 1.0) => {
                    if let Some(&Expr::FCompare(Fc::Gt, bd, p)) = nodes.get(inner)
                        && is_fp(p)
                        && !in_loop[bd]
                    {
                        Some(bd)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        type GuardedBound = (Option<(usize, bool)>, usize, bool);
        let match_guarded =
            |nodes: &[Expr], id: usize, phi: usize, signed: bool| -> Option<GuardedBound> {
                let try_atom = |n: usize| -> Option<(usize, bool)> {
                    if let Some(bd) = match_ge_atom(nodes, n, phi, signed) {
                        return Some((bd, false));
                    }
                    if signed && let Some(bd) = match_ge_f32_of_iphi(nodes, n, phi) {
                        return Some((bd, true));
                    }
                    None
                };
                if let Some((bd, is_f)) = try_atom(id) {
                    return Some((None, bd, is_f));
                }
                match *nodes.get(id)? {
                    Expr::FSelect { cond: g, yes, no }
                        if is_lit_f32(nodes, no, 0.0) || is_lit_u32(nodes, no, 0) =>
                    {
                        if !in_loop[g]
                            && let Some((bd, is_f)) = try_atom(yes)
                        {
                            return Some((Some((g, false)), bd, is_f));
                        }
                        if !in_loop[yes]
                            && let Some((bd, is_f)) = try_atom(g)
                        {
                            return Some((Some((yes, false)), bd, is_f));
                        }
                        None
                    }
                    Expr::FSelect { cond: g, yes, no }
                        if is_lit_f32(nodes, yes, 0.0) || is_lit_u32(nodes, yes, 0) =>
                    {
                        if !in_loop[g]
                            && let Some((bd, is_f)) = try_atom(no)
                        {
                            return Some((Some((g, true)), bd, is_f));
                        }
                        None
                    }
                    Expr::FMul(x, y) | Expr::FMin(x, y) => {
                        if !in_loop[x]
                            && let Some((bd, is_f)) = try_atom(y)
                        {
                            return Some((Some((x, false)), bd, is_f));
                        }
                        if !in_loop[y]
                            && let Some((bd, is_f)) = try_atom(x)
                        {
                            return Some((Some((y, false)), bd, is_f));
                        }
                        None
                    }
                    _ => None,
                }
            };
        let push_node = |shader: &mut Shader<'_>, e: Expr| -> usize {
            let id = shader.nodes.len();
            shader.nodes.push(e);
            shader.lines.push(line);
            id
        };
        let mut merged_hoisted = false;
        if !disjuncts.is_empty()
            && disjuncts.len() <= 8
            && let Some((phi, lim, signed)) = match_lt(&shader.nodes, cond)
        {
            let mut matched = Vec::with_capacity(disjuncts.len());
            for &dj in &disjuncts {
                if let Some(m) = match_guarded(&shader.nodes, dj, phi, signed) {
                    matched.push(m);
                } else {
                    matched.clear();
                    break;
                }
            }
            if matched.len() == disjuncts.len() {
                let any_float_bd = matched.iter().any(|&(_, _, is_f)| is_f);
                let all_float_bd = matched.iter().all(|&(_, _, is_f)| is_f);
                let init_zero = shader.general_loops[lid]
                    .phis
                    .iter()
                    .position(|&p| p == phi)
                    .is_some_and(|j| {
                        is_lit_u32(&shader.nodes, shader.general_loops[lid].init[j], 0)
                    });
                if !any_float_bd || (signed && all_float_bd && init_zero) {
                    use g31_bifrost::isa::FloatCmp as Fc;
                    if !any_float_bd {
                        let mut eff = lim;
                        for (g_opt, bd, _) in matched {
                            let mn = if signed {
                                let lt = push_node(shader, Expr::FCompare(Fc::SGt, bd, eff));
                                push_node(
                                    shader,
                                    Expr::FSelect {
                                        cond: lt,
                                        yes: eff,
                                        no: bd,
                                    },
                                )
                            } else {
                                push_node(shader, Expr::FMin(eff, bd))
                            };
                            eff = if let Some((g, inv)) = g_opt {
                                push_node(
                                    shader,
                                    Expr::FSelect {
                                        cond: g,
                                        yes: if inv { eff } else { mn },
                                        no: if inv { mn } else { eff },
                                    },
                                )
                            } else {
                                mn
                            };
                        }
                        let new_cond = push_node(
                            shader,
                            Expr::FCompare(if signed { Fc::SGt } else { Fc::Gt }, eff, phi),
                        );
                        shader.general_loops[lid].cond = new_cond;
                        shader.general_loops[lid].broken = None;
                        merged_hoisted = true;
                        any_changed = true;
                    } else if let Expr::Literal(Type::U32 | Type::I32, lim_bits) = shader.nodes[lim]
                        && (lim_bits as i32) >= 0
                        && (lim_bits as i32) <= 1_000_000
                    {
                        let mut eff = push_node(
                            shader,
                            Expr::Literal(Type::F32, ((lim_bits as i32) as f32).to_bits()),
                        );
                        for (g_opt, bd, _) in matched {
                            let mn = push_node(shader, Expr::FMin(eff, bd));
                            eff = if let Some((g, inv)) = g_opt {
                                push_node(
                                    shader,
                                    Expr::FSelect {
                                        cond: g,
                                        yes: if inv { eff } else { mn },
                                        no: if inv { mn } else { eff },
                                    },
                                )
                            } else {
                                mn
                            };
                        }
                        // Exact for integer `phi >= 0`: `float(phi) < eff` iff `phi < ceil(eff)`.
                        let zf = push_node(shader, Expr::Literal(Type::F32, 0.0f32.to_bits()));
                        let neg = push_node(shader, Expr::FSub(zf, eff));
                        let fl = push_node(shader, Expr::Floor(neg));
                        let ceil_f = push_node(shader, Expr::FSub(zf, fl));
                        let cl = push_node(shader, Expr::FMax(ceil_f, zf));
                        let eff_i = push_node(
                            shader,
                            Expr::FloatToInt {
                                input: cl,
                                signed: true,
                            },
                        );
                        let new_cond = push_node(shader, Expr::FCompare(Fc::SGt, eff_i, phi));
                        shader.general_loops[lid].cond = new_cond;
                        shader.general_loops[lid].broken = None;
                        merged_hoisted = true;
                        any_changed = true;
                    }
                }
            }
        }
        if !merged_hoisted {
            let one = push_node(shader, Expr::Literal(Type::F32, 1.0f32.to_bits()));
            let zero = push_node(shader, Expr::Literal(Type::F32, 0.0f32.to_bits()));
            let not_b = push_node(shader, Expr::FSub(one, b));
            let new_cond = push_node(
                shader,
                Expr::FSelect {
                    cond,
                    yes: not_b,
                    no: zero,
                },
            );
            shader.general_loops[lid].cond = new_cond;
            shader.general_loops[lid].broken = None;
            any_changed = true;
        }
    }
    any_changed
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
