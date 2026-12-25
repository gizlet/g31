//! Component-wise floating-point, integer, bitcast, packing, and boolean-vector
//! builtins lowered to explicit FP32/U32 SSA.
//! Values contain node IDs. Reassigning a local cannot change earlier uses.
use super::*;
mod trig;

pub(super) fn builtin(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "sign"
            | "cross"
            | "step"
            | "floor"
            | "fract"
            | "round"
            | "inversesqrt"
            | "sqrt"
            | "length"
            | "distance"
            | "normalize"
            | "dot"
            | "min"
            | "max"
            | "mod"
            | "pow"
            | "exp2"
            | "log2"
            | "exp"
            | "log"
            | "atan"
            | "sin"
            | "cos"
            | "mix"
            | "clamp"
            | "smoothstep"
            | "floatBitsToUint"
            | "floatBitsToInt"
            | "uintBitsToFloat"
            | "intBitsToFloat"
            | "packUnorm2x16"
            | "unpackUnorm2x16"
            | "lessThan"
            | "lessThanEqual"
            | "greaterThan"
            | "greaterThanEqual"
            | "equal"
            | "notEqual"
            | "any"
            | "all"
            | "not"
            | "dFdx"
            | "dFdy"
            | "fwidth"
    )
}

impl Reader<'_> {
    pub(super) fn assign_local(&mut self, locals: Option<&[bool; MAX_NAMES]>) -> Result<bool> {
        let token = self.p.current();
        let Some(index) = self
            .names
            .iter()
            .rposition(|(name, _)| *name == token.text)
            .filter(|&index| {
                locals.map_or_else(|| self.general_locals[index], |flags| flags[index])
            })
        else {
            return Ok(false);
        };
        let lhs = self.names[index].1;
        let saved = self.p.at;
        self.p.take()?;

        // Struct field assignment (`res.v = ...; res.v.x = ...;`) in general profile.
        if self.profile == Profile::General
            && let Some(sid) = lhs.struct_id
        {
            if self.p.eat(".") {
                let field_tok = self.p.take()?;
                let field = self.structs[usize::from(sid)]
                    .fields
                    .iter()
                    .find(|f| f.name == field_tok.text)
                    .cloned()
                    .ok_or(error(field_tok.line, "unknown struct field"))?;
                let mut swizzle_lanes = [0usize; 4];
                let mut swizzle_len = 0usize;
                if self.p.eat(".") {
                    let sw = self.p.take()?;
                    let alphabet = ["xyzw", "rgba", "stpq"]
                        .into_iter()
                        .find(|set| sw.text.chars().all(|c| set.contains(c)))
                        .ok_or(error(sw.line, "invalid assignment swizzle"))?;
                    if sw.text.is_empty()
                        || sw.text.len() > 4
                        || field.width == 1
                        || field.columns != 1
                    {
                        return Err(error(sw.line, "invalid assignment swizzle size"));
                    }
                    for c in sw.text.chars() {
                        let lane = alphabet.find(c).unwrap();
                        if lane >= field.width || swizzle_lanes[..swizzle_len].contains(&lane) {
                            return Err(error(
                                sw.line,
                                "duplicate or out-of-range assignment swizzle",
                            ));
                        }
                        swizzle_lanes[swizzle_len] = lane;
                        swizzle_len += 1;
                    }
                }
                let op = self.p.take()?;
                if !matches!(op.text, "=" | "+=" | "-=" | "*=" | "/=") {
                    self.p.at = saved;
                    return Ok(false);
                }
                let rhs = self.expr(0, 0)?;
                let mut cur_field = Value::floats(field.width, field.columns);
                cur_field.class = field.class;
                cur_field.idx[..field.width]
                    .copy_from_slice(&lhs.idx[field.offset..field.offset + field.width]);
                let updated = self.apply_assign_op(
                    cur_field,
                    &swizzle_lanes[..swizzle_len],
                    op.text,
                    rhs,
                    op.line,
                )?;
                let mut next = lhs;
                next.idx[field.offset..field.offset + field.width]
                    .copy_from_slice(&updated.idx[..field.width]);
                let committed = self.predicate_value(lhs, next, op.line)?;
                self.names[index].1 = committed;
                return Ok(true);
            }
            if !self.p.eat("=") {
                self.p.at = saved;
                return Ok(false);
            }
            let rhs = self.expr(0, 0)?;
            if rhs.struct_id != Some(sid) {
                return Err(error(token.line, "struct assignment type mismatch"));
            }
            let committed = self.predicate_value(lhs, rhs, token.line)?;
            self.names[index].1 = committed;
            return Ok(true);
        }

        // Matrix column subscript assignment (`m[0] = ...; m[0] += ...; m[0].xyz = ...;`).
        if self.profile == Profile::General
            && lhs.struct_id.is_none()
            && lhs.columns > 1
            && self.p.eat("[")
        {
            let idx_val = self.expr(0, 0)?;
            self.p.expect("]")?;
            if idx_val.len != 1 || idx_val.columns != 1 || idx_val.class == Class::Float {
                return Err(error(
                    token.line,
                    "matrix column index must be scalar integer",
                ));
            }
            let rows = lhs.len / lhs.columns;
            let mut swizzle_lanes = [0usize; 4];
            let mut swizzle_len = 0usize;
            if self.p.eat(".") {
                let sw = self.p.take()?;
                let alphabet = ["xyzw", "rgba", "stpq"]
                    .into_iter()
                    .find(|set| sw.text.chars().all(|c| set.contains(c)))
                    .ok_or(error(sw.line, "invalid assignment swizzle"))?;
                if sw.text.is_empty() || sw.text.len() > 4 {
                    return Err(error(sw.line, "invalid assignment swizzle size"));
                }
                for c in sw.text.chars() {
                    let lane = alphabet.find(c).unwrap();
                    if lane >= rows || swizzle_lanes[..swizzle_len].contains(&lane) {
                        return Err(error(
                            sw.line,
                            "duplicate or out-of-range assignment swizzle",
                        ));
                    }
                    swizzle_lanes[swizzle_len] = lane;
                    swizzle_len += 1;
                }
            }
            let op = self.p.take()?;
            if !matches!(op.text, "=" | "+=" | "-=" | "*=" | "/=") {
                self.p.at = saved;
                return Ok(false);
            }
            let rhs = self.expr(0, 0)?;
            let mut updated_mat = lhs;
            if let Expr::Literal(_, k) = self.p.nodes[idx_val.idx[0]] {
                let ci = k as usize;
                if ci >= lhs.columns {
                    return Err(error(token.line, "matrix column out of range"));
                }
                let mut cur_col = Value::floats(rows, 1);
                cur_col.class = lhs.class;
                cur_col.idx[..rows].copy_from_slice(&lhs.idx[ci * rows..(ci + 1) * rows]);
                let next_col = self.apply_assign_op(
                    cur_col,
                    &swizzle_lanes[..swizzle_len],
                    op.text,
                    rhs,
                    op.line,
                )?;
                let committed = self.predicate_value(cur_col, next_col, op.line)?;
                updated_mat.idx[ci * rows..(ci + 1) * rows].copy_from_slice(&committed.idx[..rows]);
            } else {
                for ci in 0..lhs.columns {
                    let k_lit = self.p.push(Expr::Literal(Type::U32, ci as u32), op.line)?;
                    let eq = self.p.push(
                        Expr::FCompare(g31_bifrost::isa::FloatCmp::IEq, idx_val.idx[0], k_lit),
                        op.line,
                    )?;
                    let write_pred = self.and_pred(self.cf.active, Some(eq), op.line)?;
                    let mut cur_col = Value::floats(rows, 1);
                    cur_col.class = lhs.class;
                    cur_col.idx[..rows].copy_from_slice(&lhs.idx[ci * rows..(ci + 1) * rows]);
                    let next_col = self.apply_assign_op(
                        cur_col,
                        &swizzle_lanes[..swizzle_len],
                        op.text,
                        rhs,
                        op.line,
                    )?;
                    let prev_act = self.cf.active;
                    self.cf.active = write_pred;
                    let committed = self.predicate_value(cur_col, next_col, op.line)?;
                    self.cf.active = prev_act;
                    updated_mat.idx[ci * rows..(ci + 1) * rows]
                        .copy_from_slice(&committed.idx[..rows]);
                }
            }
            self.names[index].1 = updated_mat;
            return Ok(true);
        }

        let mut swizzle_lanes = [0usize; 4];
        let mut swizzle_len = 0usize;
        if self.profile == Profile::General && self.p.eat(".") {
            let sw = self.p.take()?;
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|set| sw.text.chars().all(|c| set.contains(c)));
            let Some(alphabet) = alphabet else {
                self.p.at = saved;
                return Err(error(sw.line, "invalid assignment swizzle"));
            };
            if sw.text.is_empty() || sw.text.len() > 4 || lhs.len == 1 || lhs.columns != 1 {
                self.p.at = saved;
                return Err(error(sw.line, "invalid assignment swizzle size"));
            }
            for c in sw.text.chars() {
                let lane = alphabet.find(c).unwrap();
                if lane >= lhs.len || swizzle_lanes[..swizzle_len].contains(&lane) {
                    self.p.at = saved;
                    return Err(error(
                        sw.line,
                        "duplicate or out-of-range assignment swizzle",
                    ));
                }
                swizzle_lanes[swizzle_len] = lane;
                swizzle_len += 1;
            }
        }
        let op = self.p.current();
        if self.profile == Profile::General && swizzle_len == 0 && matches!(op.text, "++" | "--") {
            self.p.take()?;
            let next = self.step_local(lhs, op.text == "++", op.line)?;
            let committed = self.predicate_value(lhs, next, op.line)?;
            self.names[index].1 = committed;
            return Ok(true);
        }
        let op = self.p.take()?;
        let is_assign = matches!(
            op.text,
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
        );
        if !is_assign {
            if self.profile == Profile::General {
                self.p.at = saved;
                return Ok(false);
            }
            return Err(error(
                op.line,
                "expected a scalar or vector local assignment",
            ));
        }
        let rhs = self.expr(0, 0)?;
        let next =
            self.apply_assign_op(lhs, &swizzle_lanes[..swizzle_len], op.text, rhs, op.line)?;
        let committed = if self.profile == Profile::General {
            self.predicate_value(lhs, next, op.line)?
        } else {
            next
        };
        self.names[index].1 = committed;
        Ok(true)
    }

    pub(super) fn step_local(&mut self, lhs: Value, inc: bool, line: usize) -> Result<Value> {
        if lhs.len != 1 || lhs.columns != 1 {
            return Err(error(line, "++/-- requires a scalar local"));
        }
        if lhs.class != Class::Float {
            let mut one = Value::single(self.p.push(Expr::Literal(Type::U32, 1), line)?);
            one.class = lhs.class;
            self.integer_binary(if inc { "+" } else { "-" }, lhs, one, line)
        } else {
            let one = self.literal(1.0, line)?;
            let node = if inc {
                self.p.push(Expr::FAdd(lhs.idx[0], one), line)?
            } else {
                self.p.push(Expr::FSub(lhs.idx[0], one), line)?
            };
            Ok(Value::single(node))
        }
    }

    pub(super) fn apply_assign_op(
        &mut self,
        lhs: Value,
        swizzle: &[usize],
        op: &str,
        rhs: Value,
        line: usize,
    ) -> Result<Value> {
        let target_len = if swizzle.is_empty() {
            lhs.len
        } else {
            swizzle.len()
        };
        if lhs.class != Class::Float {
            if rhs.class != lhs.class
                || rhs.columns != 1
                || (rhs.len != target_len && (op == "=" || rhs.len != 1))
            {
                return Err(error(line, "integer local assignment type mismatch"));
            }
            if !swizzle.is_empty() {
                let mut cur = Value::floats(target_len, 1);
                cur.class = lhs.class;
                for (i, &dst_lane) in swizzle.iter().enumerate() {
                    cur.idx[i] = lhs.idx[dst_lane];
                }
                let val = if op == "=" {
                    rhs
                } else {
                    let bin = op.strip_suffix('=').unwrap();
                    self.integer_binary(bin, cur, rhs, line)?
                };
                let mut next = lhs;
                for (i, &dst_lane) in swizzle.iter().enumerate() {
                    next.idx[dst_lane] = val.idx[i];
                }
                return Ok(next);
            }
            return match op {
                "=" => Ok(rhs),
                "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" => {
                    let bin = op.strip_suffix('=').unwrap();
                    self.integer_binary(bin, lhs, rhs, line)
                }
                _ => Err(error(line, "unsupported integer compound assignment")),
            };
        }
        let rhs = self.float_operand(rhs, line)?;
        if lhs.columns > 1 {
            if !swizzle.is_empty() {
                return Err(error(line, "cannot swizzle matrix assignment"));
            }
            if op == "=" {
                if rhs.len != lhs.len || rhs.columns != lhs.columns {
                    return Err(error(line, "matrix assignment dimensions differ"));
                }
                return Ok(rhs);
            }
            return Err(error(line, "compound matrix assignment unsupported"));
        }
        if rhs.columns != 1 || (target_len != rhs.len && (op == "=" || rhs.len != 1)) {
            return Err(error(line, "local assignment widths differ"));
        }
        if !matches!(op, "=" | "+=" | "-=" | "*=" | "/=") {
            return Err(error(line, "unsupported float assignment operator"));
        }
        let mut next = lhs;
        for i in 0..target_len {
            let dst_lane = if swizzle.is_empty() { i } else { swizzle[i] };
            let (a, b) = (lhs.idx[dst_lane], rhs.component(i));
            next.idx[dst_lane] = match op {
                "=" => b,
                "+=" => self.p.push(Expr::FAdd(a, b), line)?,
                "-=" => self.p.push(Expr::FSub(a, b), line)?,
                "*=" => self.p.push(Expr::FMul(a, b), line)?,
                _ => self.divide(a, b, line)?,
            };
        }
        Ok(next)
    }

    fn divide(&mut self, x: usize, y: usize, line: usize) -> Result<usize> {
        let reciprocal = self.p.push(Expr::Reciprocal(y), line)?;
        self.p.push(Expr::FMul(x, reciprocal), line)
    }

    fn literal(&mut self, n: f32, line: usize) -> Result<usize> {
        self.p.push(Expr::Literal(Type::F32, n.to_bits()), line)
    }

    fn limit(&mut self, x: usize, lo: usize, hi: usize, line: usize) -> Result<usize> {
        let x = self.p.push(Expr::FMax(x, lo), line)?;
        self.p.push(Expr::FMin(x, hi), line)
    }

    fn dot(&mut self, mut x: Value, mut y: Value, line: usize) -> Result<usize> {
        // Factor a shared `rsqrt` scale out of `dot(normalize(a), b)` into
        // `dot(a, b) * rsqrt(dot(a, a))`, saving `len - 1` multiplies and
        // allowing `dot(a, b)` to overlap `rsqrt` latency.
        let mut factors = [None; 2];
        if self.profile == Profile::General && x.len >= 2 {
            let common_rsqrt = |v: Value, exprs: &[Expr]| -> Option<(Value, usize)> {
                let cands = match *exprs.get(v.idx[0])? {
                    Expr::FMul(a, b) => [a, b],
                    _ => return None,
                };
                for s in cands {
                    if !matches!(exprs.get(s), Some(Expr::ReciprocalSqrt(_))) {
                        continue;
                    }
                    let mut stripped = v;
                    let mut ok = true;
                    for i in 0..v.len {
                        match exprs.get(v.idx[i]) {
                            Some(&Expr::FMul(a, b)) if a == s => stripped.idx[i] = b,
                            Some(&Expr::FMul(a, b)) if b == s => stripped.idx[i] = a,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        return Some((stripped, s));
                    }
                }
                None
            };
            if let Some((sx, s)) = common_rsqrt(x, &self.p.nodes) {
                x = sx;
                factors[0] = Some(s);
            }
            if let Some((sy, s)) = common_rsqrt(y, &self.p.nodes) {
                y = sy;
                factors[1] = Some(s);
            }
        }
        let mut sum = None;
        for i in 0..x.len {
            sum = Some(match sum {
                None => self.p.push(Expr::FMul(x.idx[i], y.idx[i]), line)?,
                Some(acc) if self.profile == Profile::General => {
                    self.p.push(Expr::Fma(x.idx[i], y.idx[i], acc), line)?
                }
                Some(acc) => {
                    let term = self.p.push(Expr::FMul(x.idx[i], y.idx[i]), line)?;
                    self.p.push(Expr::FAdd(acc, term), line)?
                }
            });
        }
        let mut out = sum.ok_or(error(line, "expected a nonempty vector"))?;
        for f in factors.into_iter().flatten() {
            out = self.p.push(Expr::FMul(out, f), line)?;
        }
        Ok(out)
    }

    fn abs_scalar(&mut self, v: usize, line: usize) -> Result<usize> {
        if self.profile == Profile::General {
            self.p.push(Expr::FAbs(v), line)
        } else {
            let zero = self.literal(0., line)?;
            let neg = self.p.push(Expr::FSub(zero, v), line)?;
            self.p.push(Expr::FMax(v, neg), line)
        }
    }

    /// IEEE-754 `2^x` for FP32 via native Bifrost `+FEXP.f32` (3 instructions)
    /// in `Profile::General`, or degree-5 minimax fallback elsewhere.
    fn exp2_scalar(&mut self, x: usize, line: usize) -> Result<usize> {
        use g31_bifrost::isa::Bitwise;
        if let Expr::Literal(Type::F32, bits) = self.p.nodes[x] {
            let v = f32::from_bits(bits).exp2();
            if v.is_finite() {
                return self.literal(v, line);
            }
        }
        if self.profile == Profile::General {
            let scale24 = self.literal(16_777_216.0, line)?;
            let scaled = self.p.push(Expr::FMul(x, scale24), line)?;
            let fixed = self.p.push(Expr::FloatToIntNearest(scaled), line)?;
            return self.p.push(Expr::FExp { fixed, scaled }, line);
        }
        let lo = self.literal(-126.0, line)?;
        let hi = self.literal(127.999, line)?;
        let xc = self.limit(x, lo, hi, line)?;
        let n = self.p.push(Expr::Floor(xc), line)?;
        let f = self.p.push(Expr::FSub(xc, n), line)?;
        #[allow(clippy::excessive_precision)]
        let (c5, c4, c3, c2, c1) = (
            self.literal(0.0018775767, line)?,
            self.literal(0.0089893397, line)?,
            self.literal(0.0558263180, line)?,
            self.literal(0.2401536170, line)?,
            self.literal(0.6931530730, line)?,
        );
        let c0 = self.literal(1.0, line)?;
        let p = self.p.push(Expr::Fma(c5, f, c4), line)?;
        let p = self.p.push(Expr::Fma(p, f, c3), line)?;
        let p = self.p.push(Expr::Fma(p, f, c2), line)?;
        let p = self.p.push(Expr::Fma(p, f, c1), line)?;
        let p = self.p.push(Expr::Fma(p, f, c0), line)?;
        let ni = self.p.push(
            Expr::FloatToInt {
                input: n,
                signed: true,
            },
            line,
        )?;
        let bias = self.p.push(Expr::Literal(Type::U32, 127), line)?;
        let e = self.p.push(Expr::IAdd(ni, bias), line)?;
        let s23 = self.p.push(Expr::Literal(Type::U32, 23), line)?;
        let scale = self.p.push(Expr::Bitwise(Bitwise::Shl, e, s23), line)?;
        self.p.push(Expr::FMul(p, scale), line)
    }

    /// IEEE-754 `log2(x)` for positive FP32 via native Bifrost `FREXPE.f32.log`,
    /// `FADD_LSCALE.f32`, and `FLOGD.f32` (5 instructions / 3 tuples) in
    /// `Profile::General`, or odd degree-9 series fallback elsewhere.
    fn log2_scalar(&mut self, x: usize, line: usize) -> Result<usize> {
        use g31_bifrost::isa::Bitwise;
        if let Expr::Literal(Type::F32, bits) = self.p.nodes[x] {
            let v = f32::from_bits(bits);
            if v > 0.0 && v.is_finite() {
                return self.literal(v.log2(), line);
            }
        }
        if self.profile == Profile::General {
            let exp_i = self.p.push(Expr::FrexpeLog(x), line)?;
            let exp_f = self.p.push(
                Expr::IntegerToFloat {
                    input: exp_i,
                    signed: true,
                },
                line,
            )?;
            let neg_one = self.literal(-1.0, line)?;
            let lscale = self.p.push(Expr::FAddLScale(neg_one, x), line)?;
            let logd = self.p.push(Expr::FLogD(x), line)?;
            return self.p.push(Expr::Fma(logd, lscale, exp_f), line);
        }
        let s23 = self.p.push(Expr::Literal(Type::U32, 23), line)?;
        let e_raw = self.p.push(Expr::Bitwise(Bitwise::Shr, x, s23), line)?;
        let c127 = self.p.push(Expr::Literal(Type::U32, 127), line)?;
        let e_int = self.p.push(Expr::ISub(e_raw, c127), line)?;
        let ef = self.p.push(
            Expr::IntegerToFloat {
                input: e_int,
                signed: true,
            },
            line,
        )?;
        let mask_m = self.p.push(Expr::Literal(Type::U32, 0x007F_FFFF), line)?;
        let exp0 = self.p.push(Expr::Literal(Type::U32, 0x3F80_0000), line)?;
        let m_lo = self.p.push(Expr::Bitwise(Bitwise::And, x, mask_m), line)?;
        let m = self.p.push(Expr::Bitwise(Bitwise::Or, m_lo, exp0), line)?;
        let one = self.literal(1.0, line)?;
        let num = self.p.push(Expr::FSub(m, one), line)?;
        let den = self.p.push(Expr::FAdd(m, one), line)?;
        let t = self.divide(num, den, line)?;
        let t2 = self.p.push(Expr::FMul(t, t), line)?;
        let k4 = self.literal((2.0 / (9.0 * std::f64::consts::LN_2)) as f32, line)?;
        let k3 = self.literal((2.0 / (7.0 * std::f64::consts::LN_2)) as f32, line)?;
        let k2 = self.literal((2.0 / (5.0 * std::f64::consts::LN_2)) as f32, line)?;
        let k1 = self.literal((2.0 / (3.0 * std::f64::consts::LN_2)) as f32, line)?;
        let k0 = self.literal((2.0 / std::f64::consts::LN_2) as f32, line)?;
        let poly = self.p.push(Expr::Fma(k4, t2, k3), line)?;
        let poly = self.p.push(Expr::Fma(poly, t2, k2), line)?;
        let poly = self.p.push(Expr::Fma(poly, t2, k1), line)?;
        let poly = self.p.push(Expr::Fma(poly, t2, k0), line)?;
        self.p.push(Expr::Fma(t, poly, ef), line)
    }

    /// Four-quadrant `atan(y, x)` using octant fold + degree-9 minimax polynomial
    /// (max abs error `< 1.2e-5` across all quadrants).
    fn atan2_scalar(&mut self, y: usize, x: usize, line: usize) -> Result<usize> {
        use g31_bifrost::isa::FloatCmp;
        if let (Expr::Literal(Type::F32, yb), Expr::Literal(Type::F32, xb)) =
            (self.p.nodes[y], self.p.nodes[x])
        {
            let v = f32::from_bits(yb).atan2(f32::from_bits(xb));
            if v.is_finite() {
                return self.literal(v, line);
            }
        }
        let zero = self.literal(0.0, line)?;
        let ax = self.abs_scalar(x, line)?;
        let ay = self.abs_scalar(y, line)?;
        let mn = self.p.push(Expr::FMin(ax, ay), line)?;
        let mx = self.p.push(Expr::FMax(ax, ay), line)?;
        let eps = self.literal(1e-30, line)?;
        let mx_safe = self.p.push(Expr::FMax(mx, eps), line)?;
        let a = self.divide(mn, mx_safe, line)?;
        let s = self.p.push(Expr::FMul(a, a), line)?;
        #[allow(clippy::excessive_precision)]
        let (a4, a3, a2, a1, a0) = (
            self.literal(0.0208351, line)?,
            self.literal(-0.0851330, line)?,
            self.literal(0.1801410, line)?,
            self.literal(-0.3302995, line)?,
            self.literal(0.9998660, line)?,
        );
        let p = self.p.push(Expr::Fma(a4, s, a3), line)?;
        let p = self.p.push(Expr::Fma(p, s, a2), line)?;
        let p = self.p.push(Expr::Fma(p, s, a1), line)?;
        let p = self.p.push(Expr::Fma(p, s, a0), line)?;
        let r = self.p.push(Expr::FMul(a, p), line)?;
        let swap = self.p.push(Expr::FCompare(FloatCmp::Gt, ay, ax), line)?;
        let half_pi = self.literal(std::f32::consts::FRAC_PI_2, line)?;
        let comp = self.p.push(Expr::FSub(half_pi, r), line)?;
        let r = self.p.push(
            Expr::FSelect {
                cond: swap,
                yes: comp,
                no: r,
            },
            line,
        )?;
        let xneg = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, x), line)?;
        let pi = self.literal(std::f32::consts::PI, line)?;
        let pi_r = self.p.push(Expr::FSub(pi, r), line)?;
        let r = self.p.push(
            Expr::FSelect {
                cond: xneg,
                yes: pi_r,
                no: r,
            },
            line,
        )?;
        let yneg = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, y), line)?;
        let neg_r = self.p.push(Expr::FSub(zero, r), line)?;
        self.p.push(
            Expr::FSelect {
                cond: yneg,
                yes: neg_r,
                no: r,
            },
            line,
        )
    }

    fn deriv_scalar(&mut self, v: usize, y_axis: bool, line: usize) -> Result<usize> {
        use g31_bifrost::isa::Bitwise;
        if matches!(self.p.nodes[v], Expr::Literal(..)) {
            return self.literal(0.0, line);
        }
        let lane = self.p.push(Expr::LaneId, line)?;
        let (or_mask, and_mask) = if y_axis { (2u32, 1u32) } else { (1u32, 2u32) };
        let c_or = self.p.push(Expr::Literal(Type::U32, or_mask), line)?;
        let c_and = self.p.push(Expr::Literal(Type::U32, and_mask), line)?;
        let hi_lane = self.p.push(Expr::Bitwise(Bitwise::Or, lane, c_or), line)?;
        let lo_lane = self
            .p
            .push(Expr::Bitwise(Bitwise::And, lane, c_and), line)?;
        let hi = self.p.push(Expr::ClperOld(v, hi_lane), line)?;
        let lo = self.p.push(Expr::ClperOld(v, lo_lane), line)?;
        self.p.push(Expr::FSub(hi, lo), line)
    }

    fn unary(&mut self, name: &str, x: Value, line: usize) -> Result<Value> {
        let mut result = x;
        if matches!(name, "length" | "normalize") {
            if x.len == 1 {
                // The scalar length is abs(x). Avoid squaring finite
                // values outside the representable range of sqrt(f32).
                let v = x.idx[0];
                let zero = self.literal(0., line)?;
                let neg = self.p.push(Expr::FSub(zero, v), line)?;
                let magnitude = self.p.push(Expr::FMax(v, neg), line)?;
                return Ok(Value::single(if name == "length" {
                    magnitude
                } else {
                    self.divide(v, magnitude, line)?
                }));
            }
            let norm = self.dot(x, x, line)?;
            let inv = self.p.push(Expr::ReciprocalSqrt(norm), line)?;
            if name == "length" {
                // sqrt(0) must not turn into 0 * infinity.
                return Ok(Value::single(self.p.push(Expr::Reciprocal(inv), line)?));
            }
            for v in &mut result.idx[..x.len] {
                *v = self.p.push(Expr::FMul(*v, inv), line)?;
            }
            return Ok(result);
        }
        for v in &mut result.idx[..x.len] {
            if name == "abs" {
                *v = self.abs_scalar(*v, line)?;
            } else if name == "sign" {
                let zero = self.literal(0., line)?;
                let pos = self.p.push(
                    Expr::FCompare(g31_bifrost::isa::FloatCmp::Gt, *v, zero),
                    line,
                )?;
                let neg = self.p.push(
                    Expr::FCompare(g31_bifrost::isa::FloatCmp::Gt, zero, *v),
                    line,
                )?;
                *v = self.p.push(Expr::FSub(pos, neg), line)?;
            } else if matches!(name, "sin" | "cos") {
                *v = self.trig(*v, name == "cos", line)?;
            } else if name == "exp2" {
                *v = self.exp2_scalar(*v, line)?;
            } else if name == "exp" {
                let k = self.literal(std::f32::consts::LOG2_E, line)?;
                let scaled = self.p.push(Expr::FMul(*v, k), line)?;
                *v = self.exp2_scalar(scaled, line)?;
            } else if name == "log2" {
                *v = self.log2_scalar(*v, line)?;
            } else if name == "log" {
                let l = self.log2_scalar(*v, line)?;
                let k = self.literal(std::f32::consts::LN_2, line)?;
                *v = self.p.push(Expr::FMul(l, k), line)?;
            } else if name == "atan" {
                let one = self.literal(1.0, line)?;
                *v = self.atan2_scalar(*v, one, line)?;
            } else if matches!(name, "dFdx" | "dFdy" | "fwidth") {
                if self.stage != Stage::Fragment {
                    return Err(error(line, "derivatives require fragment stage"));
                }
                if name == "fwidth" {
                    let dx = self.deriv_scalar(*v, false, line)?;
                    let dy = self.deriv_scalar(*v, true, line)?;
                    let adx = self.abs_scalar(dx, line)?;
                    let ady = self.abs_scalar(dy, line)?;
                    *v = self.p.push(Expr::FAdd(adx, ady), line)?;
                } else {
                    *v = self.deriv_scalar(*v, name == "dFdy", line)?;
                }
            } else if name == "round" {
                *v = self.p.push(Expr::RoundEven(*v), line)?;
            } else if matches!(name, "floor" | "fract") {
                let floor = self.p.push(Expr::Floor(*v), line)?;
                *v = if name == "floor" {
                    floor
                } else {
                    self.p.push(Expr::FSub(*v, floor), line)?
                };
            } else {
                let inv = self.p.push(Expr::ReciprocalSqrt(*v), line)?;
                *v = if name == "sqrt" {
                    self.p.push(Expr::Reciprocal(inv), line)?
                } else {
                    inv
                };
            }
        }
        Ok(result)
    }

    fn modulo(&mut self, x: usize, y: usize, line: usize) -> Result<usize> {
        use g31_bifrost::isa::FloatCmp;
        // Exact power-of-two literal divisor needs no boundary correction.
        if let Expr::Literal(Type::F32, bits) = self.p.nodes[y] {
            let scale = f32::from_bits(bits);
            if bits == 1.0f32.to_bits() {
                let floor = self.p.push(Expr::Floor(x), line)?;
                return self.p.push(Expr::FSub(x, floor), line);
            }
            if scale.is_normal() && scale.recip().is_normal() && bits & 0x7fffff == 0 {
                let inv = self.literal(scale.recip(), line)?;
                let scaled = self.p.push(Expr::FMul(x, inv), line)?;
                let floor = self.p.push(Expr::Floor(scaled), line)?;
                if self.profile == Profile::General {
                    return self.p.push(Expr::FNma(y, floor, x), line);
                }
                let period = self.p.push(Expr::FMul(y, floor), line)?;
                return self.p.push(Expr::FSub(x, period), line);
            }
        }
        if self.profile != Profile::General {
            return Err(error(line, "mod requires a power-of-two literal divisor"));
        }
        let (scaled, nonneg_r) = if let Expr::Literal(Type::F32, bits) = self.p.nodes[y] {
            let scale = f32::from_bits(bits);
            if scale > 0.0 && scale.is_normal() {
                let (xl, xh) =
                    super::buffer::float_bounds_with(&self.p.nodes, x, 16, &self.loop_tmp_bounds);
                let s64 = f64::from(scale);
                if 0.0 <= xl && xh.is_finite() {
                    if xh < s64 * (1.0 - 1e-6) {
                        return Ok(x);
                    }
                    if xh < 2.0 * s64 * (1.0 - 1e-6) {
                        let ge = self.p.push(Expr::FCompare(FloatCmp::Ge, x, y), line)?;
                        let sub = self.p.push(Expr::FSub(x, y), line)?;
                        return self.p.push(
                            Expr::FSelect {
                                cond: ge,
                                yes: sub,
                                no: x,
                            },
                            line,
                        );
                    }
                    if scale.fract() == 0.0
                        && (3.0..=1_048_576.0).contains(&scale)
                        && super::buffer::is_int_valued_float(&self.p.nodes, x, 8)
                        && let Some(inv_up) =
                            super::buffer::exact_const_rcp_f32(scale as u32, xh.ceil() as u64)
                    {
                        let inv = self.literal(inv_up, line)?;
                        let scaled = self.p.push(Expr::FMul(x, inv), line)?;
                        let floor = self.p.push(Expr::Floor(scaled), line)?;
                        return self.p.push(Expr::FNma(y, floor, x), line);
                    }
                    let safe = (1.0f64 / s64 * 0.9999995f64) as f32;
                    let prod = f64::from(safe) * s64;
                    if xh <= 5e5 * s64 && prod < 1.0 - 2e-7 && 1.0 - prod < 2e-6 {
                        let inv = self.literal(safe, line)?;
                        (self.p.push(Expr::FMul(x, inv), line)?, true)
                    } else {
                        let inv = self.literal(scale.recip(), line)?;
                        (self.p.push(Expr::FMul(x, inv), line)?, false)
                    }
                } else {
                    let inv = self.literal(scale.recip(), line)?;
                    (self.p.push(Expr::FMul(x, inv), line)?, false)
                }
            } else {
                let inv = self.literal(scale.recip(), line)?;
                (self.p.push(Expr::FMul(x, inv), line)?, false)
            }
        } else {
            (self.divide(x, y, line)?, false)
        };
        let floor = self.p.push(Expr::Floor(scaled), line)?;
        let mut r = self.p.push(Expr::FNma(y, floor, x), line)?;
        // Correct 1-ULP reciprocal boundary wrap so `mod(k * y, y) == 0.0`.
        let ge = self.p.push(Expr::FCompare(FloatCmp::Ge, r, y), line)?;
        let r_sub = self.p.push(Expr::FSub(r, y), line)?;
        r = self.p.push(
            Expr::FSelect {
                cond: ge,
                yes: r_sub,
                no: r,
            },
            line,
        )?;
        if nonneg_r {
            return Ok(r);
        }
        let zero = self.literal(0.0, line)?;
        let lt = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, r), line)?;
        let r_add = self.p.push(Expr::FAdd(r, y), line)?;
        self.p.push(
            Expr::FSelect {
                cond: lt,
                yes: r_add,
                no: r,
            },
            line,
        )
    }

    fn smooth(&mut self, a: usize, b: usize, x: usize, line: usize) -> Result<usize> {
        let numerator = self.p.push(Expr::FSub(x, a), line)?;
        let denominator = self.p.push(Expr::FSub(b, a), line)?;
        let raw = self.divide(numerator, denominator, line)?;
        let zero = self.literal(0., line)?;
        let one = self.literal(1., line)?;
        let t = self.limit(raw, zero, one, line)?;
        let two = self.literal(2., line)?;
        let three = self.literal(3., line)?;
        let twice = self.p.push(Expr::FMul(two, t), line)?;
        let factor = self.p.push(Expr::FSub(three, twice), line)?;
        let square = self.p.push(Expr::FMul(t, t), line)?;
        self.p.push(Expr::FMul(square, factor), line)
    }

    fn int_abs(&mut self, x: usize, line: usize) -> Result<usize> {
        use g31_bifrost::isa::Bitwise;
        let s31 = self.p.push(Expr::Literal(Type::U32, 31), line)?;
        let mask = self.p.push(
            Expr::Bitwise(Bitwise::AShr, x, s31).fold(&self.p.nodes),
            line,
        )?;
        let xored = self.p.push(
            Expr::Bitwise(Bitwise::Xor, x, mask).fold(&self.p.nodes),
            line,
        )?;
        self.p
            .push(Expr::ISub(xored, mask).fold(&self.p.nodes), line)
    }

    fn int_minmax(
        &mut self,
        class: Class,
        is_max: bool,
        x: usize,
        y: usize,
        line: usize,
    ) -> Result<usize> {
        use g31_bifrost::isa::FloatCmp;
        let cmp = if class == Class::Sint {
            FloatCmp::SGt
        } else {
            FloatCmp::UGt
        };
        let cond = if is_max {
            self.p.push(Expr::FCompare(cmp, x, y), line)?
        } else {
            self.p.push(Expr::FCompare(cmp, y, x), line)?
        };
        self.p.push(
            Expr::FSelect {
                cond,
                yes: x,
                no: y,
            },
            line,
        )
    }

    pub(super) fn math_call(&mut self, name: &str, depth: usize, line: usize) -> Result<Value> {
        if self.declares(name) {
            return Err(error(line, "called a variable as a function"));
        }
        self.p.expect("(")?;
        let (min_arity, max_arity) = match name {
            "atan" => (1, 2),
            "min" | "max" | "mod" | "dot" | "distance" | "pow" | "cross" | "step" | "lessThan"
            | "lessThanEqual" | "greaterThan" | "greaterThanEqual" | "equal" | "notEqual" => (2, 2),
            "mix" | "clamp" | "smoothstep" => (3, 3),
            _ => (1, 1),
        };
        let mut args = [Value::floats(0, 1); 3];
        let mut arity = 0usize;
        for (i, slot) in args.iter_mut().enumerate().take(max_arity) {
            if i != 0 {
                if i >= min_arity && !self.p.eat(",") {
                    break;
                }
                if i < min_arity {
                    self.p.expect(",")?;
                }
            }
            *slot = self.expr(0, depth + 1)?;
            arity += 1;
        }
        self.p.expect(")")?;
        self.eval_math_call(name, &args[..arity], line)
    }

    #[inline(never)]
    fn eval_math_call(&mut self, name: &str, args: &[Value], line: usize) -> Result<Value> {
        use g31_bifrost::isa::{Bitwise, FloatCmp};
        // Bitcast and packing builtins (Profile::General / ES 3.00).
        if matches!(
            name,
            "floatBitsToUint"
                | "floatBitsToInt"
                | "uintBitsToFloat"
                | "intBitsToFloat"
                | "packUnorm2x16"
                | "unpackUnorm2x16"
                | "any"
                | "all"
                | "not"
        ) {
            let arg = args[0];
            if arg.columns != 1 {
                return Err(error(line, "expected scalar or vector argument"));
            }
            return match name {
                "floatBitsToUint" | "floatBitsToInt" => {
                    if arg.class != Class::Float {
                        return Err(error(line, "floatBitsTo* expects float input"));
                    }
                    let target = if name == "floatBitsToUint" {
                        Class::Uint
                    } else {
                        Class::Sint
                    };
                    let mut out = arg;
                    out.class = target;
                    for lane in &mut out.idx[..out.len] {
                        if let Expr::Literal(_, bits) = self.p.nodes[*lane] {
                            *lane = self.p.push(Expr::Literal(Type::U32, bits), line)?;
                        }
                    }
                    Ok(out)
                }
                "uintBitsToFloat" | "intBitsToFloat" => {
                    let expected = if name == "uintBitsToFloat" {
                        Class::Uint
                    } else {
                        Class::Sint
                    };
                    if arg.class != expected {
                        return Err(error(line, "*BitsToFloat expects matching integer input"));
                    }
                    let mut out = arg;
                    out.class = Class::Float;
                    for lane in &mut out.idx[..out.len] {
                        if let Expr::Literal(_, bits) = self.p.nodes[*lane] {
                            *lane = self.p.push(Expr::Literal(Type::F32, bits), line)?;
                        }
                    }
                    Ok(out)
                }
                "packUnorm2x16" => {
                    if arg.class != Class::Float || arg.len != 2 {
                        return Err(error(line, "packUnorm2x16 expects vec2"));
                    }
                    let zero = self.literal(0.0, line)?;
                    let one = self.literal(1.0, line)?;
                    let scale = self.literal(65535.0, line)?;
                    let x = self.limit(arg.idx[0], zero, one, line)?;
                    let y = self.limit(arg.idx[1], zero, one, line)?;
                    let xs = self.p.push(Expr::FMul(x, scale), line)?;
                    let ys = self.p.push(Expr::FMul(y, scale), line)?;
                    let xr = self.p.push(Expr::RoundEven(xs), line)?;
                    let yr = self.p.push(Expr::RoundEven(ys), line)?;
                    let lo = self.p.push(
                        Expr::FloatToInt {
                            input: xr,
                            signed: false,
                        },
                        line,
                    )?;
                    let hi = self.p.push(
                        Expr::FloatToInt {
                            input: yr,
                            signed: false,
                        },
                        line,
                    )?;
                    let s16 = self.p.push(Expr::Literal(Type::U32, 16), line)?;
                    let hi_s = self.p.push(Expr::Bitwise(Bitwise::Shl, hi, s16), line)?;
                    let packed = self.p.push(Expr::Bitwise(Bitwise::Or, lo, hi_s), line)?;
                    let mut out = Value::single(packed);
                    out.class = Class::Uint;
                    Ok(out)
                }
                "unpackUnorm2x16" => {
                    if arg.class != Class::Uint || arg.len != 1 {
                        return Err(error(line, "unpackUnorm2x16 expects uint"));
                    }
                    let mask = self.p.push(Expr::Literal(Type::U32, 0xFFFF), line)?;
                    let s16 = self.p.push(Expr::Literal(Type::U32, 16), line)?;
                    let lo_u = self
                        .p
                        .push(Expr::Bitwise(Bitwise::And, arg.idx[0], mask), line)?;
                    let hi_u = self
                        .p
                        .push(Expr::Bitwise(Bitwise::Shr, arg.idx[0], s16), line)?;
                    let lo_f = self.p.push(
                        Expr::IntegerToFloat {
                            input: lo_u,
                            signed: false,
                        },
                        line,
                    )?;
                    let hi_f = self.p.push(
                        Expr::IntegerToFloat {
                            input: hi_u,
                            signed: false,
                        },
                        line,
                    )?;
                    let inv = self.literal((1.0f64 / 65535.0) as f32, line)?;
                    let mut out = Value::floats(2, 1);
                    out.idx[0] = self.p.push(Expr::FMul(lo_f, inv), line)?;
                    out.idx[1] = self.p.push(Expr::FMul(hi_f, inv), line)?;
                    Ok(out)
                }
                "any" => {
                    let mut acc = arg.idx[0];
                    for &lane in &arg.idx[1..arg.len] {
                        acc = self.p.push(Expr::FMax(acc, lane), line)?;
                    }
                    Ok(Value::single(acc))
                }
                "all" => {
                    let mut acc = arg.idx[0];
                    for &lane in &arg.idx[1..arg.len] {
                        acc = self.p.push(Expr::FMul(acc, lane), line)?;
                    }
                    Ok(Value::single(acc))
                }
                "not" => {
                    let one = self.literal(1.0, line)?;
                    let mut out = arg;
                    for lane in &mut out.idx[..out.len] {
                        *lane = self.p.push(Expr::FSub(one, *lane), line)?;
                    }
                    Ok(out)
                }
                _ => unreachable!(),
            };
        }

        // Component-wise vector relational builtins returning bvecN.
        if matches!(
            name,
            "lessThan"
                | "lessThanEqual"
                | "greaterThan"
                | "greaterThanEqual"
                | "equal"
                | "notEqual"
        ) {
            let (a, b) = (args[0], args[1]);
            if a.columns != 1 || b.columns != 1 || a.len != b.len || a.class != b.class || a.len < 2
            {
                return Err(error(line, "relational builtin expects matching vectors"));
            }
            let op = match name {
                "lessThan" => "<",
                "lessThanEqual" => "<=",
                "greaterThan" => ">",
                "greaterThanEqual" => ">=",
                "equal" => "==",
                _ => "!=",
            };
            let mut out = Value::floats(a.len, 1);
            for i in 0..a.len {
                let mut sa = Value::single(a.idx[i]);
                sa.class = a.class;
                let mut sb = Value::single(b.idx[i]);
                sb.class = b.class;
                out.idx[i] = self.general_compare(op, sa, sb, line)?.idx[0];
            }
            return Ok(out);
        }

        // `atan` accepts 1 or 2 arguments.
        if name == "atan" {
            let a = args[0];
            if a.columns != 1 || a.class != Class::Float || !(1..=4).contains(&a.len) {
                return Err(error(line, "expected floating-point scalar or vector"));
            }
            if args.len() == 2 {
                let b = args[1];
                if b.columns != 1 || b.class != Class::Float || b.len != a.len {
                    return Err(error(line, "incompatible atan argument widths"));
                }
                let mut out = a;
                for i in 0..a.len {
                    out.idx[i] = self.atan2_scalar(a.idx[i], b.idx[i], line)?;
                }
                return Ok(out);
            }
            return self.unary("atan", a, line);
        }

        for arg in args {
            if arg.columns != 1 || !(1..=4).contains(&arg.len) {
                return Err(error(line, "expected scalar or vector argument"));
            }
        }
        let arity = args.len();
        let a = args[0];
        let b = args.get(1).copied().unwrap_or(Value::floats(0, 1));
        let c = args.get(2).copied().unwrap_or(Value::floats(0, 1));

        // Integer overloads for abs, sign, min, max, clamp in Profile::General.
        if a.class != Class::Float {
            if self.profile != Profile::General {
                return Err(error(line, "expected floating-point scalar or vector"));
            }
            let class = a.class;
            match name {
                "abs" => {
                    if class != Class::Sint {
                        return Ok(a);
                    }
                    let mut out = a;
                    for lane in &mut out.idx[..out.len] {
                        *lane = self.int_abs(*lane, line)?;
                    }
                    return Ok(out);
                }
                "sign" => {
                    let mut out = a;
                    let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                    let one = self.p.push(Expr::Literal(Type::U32, 1), line)?;
                    let neg_one = self
                        .p
                        .push(Expr::Literal(Type::U32, (-1i32) as u32), line)?;
                    for lane in &mut out.idx[..out.len] {
                        let cmp = if class == Class::Sint {
                            FloatCmp::SGt
                        } else {
                            FloatCmp::UGt
                        };
                        let pos = self.p.push(Expr::FCompare(cmp, *lane, zero), line)?;
                        let mut v = self.p.push(
                            Expr::FSelect {
                                cond: pos,
                                yes: one,
                                no: zero,
                            },
                            line,
                        )?;
                        if class == Class::Sint {
                            let neg = self
                                .p
                                .push(Expr::FCompare(FloatCmp::SGt, zero, *lane), line)?;
                            v = self.p.push(
                                Expr::FSelect {
                                    cond: neg,
                                    yes: neg_one,
                                    no: v,
                                },
                                line,
                            )?;
                        }
                        *lane = v;
                    }
                    return Ok(out);
                }
                "min" | "max" => {
                    if b.class != class || (b.len != 1 && b.len != a.len) {
                        return Err(error(line, "incompatible integer min/max arguments"));
                    }
                    let mut out = a;
                    for i in 0..out.len {
                        out.idx[i] =
                            self.int_minmax(class, name == "max", a.idx[i], b.component(i), line)?;
                    }
                    return Ok(out);
                }
                "clamp" => {
                    if b.class != class
                        || c.class != class
                        || b.len != c.len
                        || (b.len != 1 && b.len != a.len)
                    {
                        return Err(error(line, "incompatible integer clamp arguments"));
                    }
                    let mut out = a;
                    for i in 0..out.len {
                        let hi = self.int_minmax(class, true, a.idx[i], b.component(i), line)?;
                        out.idx[i] = self.int_minmax(class, false, hi, c.component(i), line)?;
                    }
                    return Ok(out);
                }
                _ => return Err(error(line, "expected floating-point scalar or vector")),
            }
        }

        if args[..arity].iter().any(|arg| arg.class != Class::Float) {
            return Err(error(line, "expected floating-point scalar or vector"));
        }
        if arity == 1 {
            return self.unary(name, a, line);
        }
        let ok = match name {
            "dot" | "distance" | "pow" => a.len == b.len,
            "cross" => a.len == 3 && b.len == 3,
            "step" => a.len == 1 || a.len == b.len,
            "mix" => a.len == b.len && (c.len == 1 || c.len == a.len),
            "clamp" => b.len == c.len && (b.len == 1 || b.len == a.len),
            "smoothstep" => a.len == b.len && (a.len == 1 || a.len == c.len),
            _ => b.len == 1 || a.len == b.len,
        };
        if !ok {
            return Err(error(line, "incompatible builtin argument widths"));
        }
        if name == "dot" {
            return Ok(Value::single(self.dot(a, b, line)?));
        }
        if name == "distance" {
            let mut diff = a;
            for i in 0..a.len {
                diff.idx[i] = self.p.push(Expr::FSub(a.idx[i], b.idx[i]), line)?;
            }
            return self.unary("length", diff, line);
        }
        if name == "cross" {
            let mut out = Value::floats(3, 1);
            for (i, dst) in out.idx.iter_mut().enumerate().take(3) {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let p = self.p.push(Expr::FMul(a.idx[j], b.idx[k]), line)?;
                let q = self.p.push(Expr::FMul(a.idx[k], b.idx[j]), line)?;
                *dst = self.p.push(Expr::FSub(p, q), line)?;
            }
            return Ok(out);
        }
        let mut result = if name == "smoothstep" {
            c
        } else if name == "step" {
            b
        } else {
            a
        };
        for i in 0..result.len {
            let (x, y) = (a.component(i), b.component(i));
            result.idx[i] = match name {
                "min" => self.p.push(Expr::FMin(x, y), line)?,
                "max" => self.p.push(Expr::FMax(x, y), line)?,
                "step" => self.p.push(Expr::FCompare(FloatCmp::Ge, y, x), line)?,
                "mod" => self.modulo(x, y, line)?,
                "pow" => match self.integer_power(x, y, line) {
                    Ok(id) => id,
                    Err(e) => {
                        if self.profile == Profile::General {
                            let lx = self.log2_scalar(x, line)?;
                            let prod = self.p.push(Expr::FMul(y, lx), line)?;
                            self.exp2_scalar(prod, line)?
                        } else {
                            return Err(e);
                        }
                    }
                },
                "mix" => {
                    let f = c.component(i);
                    let one = self.literal(1., line)?;
                    let back = self.p.push(Expr::FSub(one, f), line)?;
                    let left = self.p.push(Expr::FMul(x, back), line)?;
                    let right = self.p.push(Expr::FMul(y, f), line)?;
                    self.p.push(Expr::FAdd(left, right), line)?
                }
                "clamp" => self.limit(x, y, c.component(i), line)?,
                "smoothstep" => self.smooth(x, y, c.idx[i], line)?,
                _ => return Err(error(line, "unsupported math function")),
            }
        }
        Ok(result)
    }
}
