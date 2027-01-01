//! Preserve integer texels until an explicit constructor or a permitted
//! implicit conversion. Signedness is a property of the expression, so a
//! cast need not use the original sampler's interpretation.
use super::{
    Class, Decl, Expr, Interpolation, Language, Reader, Result, TexelClass, Type, Value, error,
};

pub(super) fn sampler_type(name: &str) -> Option<TexelClass> {
    match name {
        "samplerBuffer" => Some(TexelClass::Float),
        "isamplerBuffer" => Some(TexelClass::Sint),
        "usamplerBuffer" => Some(TexelClass::Uint),
        _ => None,
    }
}

pub(super) fn integer_type(name: &str) -> Option<(Class, usize)> {
    let (class, width) = match name {
        "int" => (Class::Sint, 1),
        "uint" => (Class::Uint, 1),
        "ivec2" => (Class::Sint, 2),
        "ivec3" => (Class::Sint, 3),
        "ivec4" => (Class::Sint, 4),
        "uvec2" => (Class::Uint, 2),
        "uvec3" => (Class::Uint, 3),
        "uvec4" => (Class::Uint, 4),
        _ => return None,
    };
    Some((class, width))
}

impl Reader<'_> {
    /// Desktop GLSL 1.40/3.30 §§4.1.10, 5.8 permit implicit conversion
    /// to float on assignment. ESSL needs a float or vector constructor.
    pub(super) fn float_operand(&mut self, value: Value, line: usize) -> Result<Value> {
        if value.class == Class::Bool {
            return Err(error(line, "boolean in place of a number"));
        }
        if value.class != Class::Float && matches!(self.language, Language::Es(_)) {
            return Err(error(
                line,
                "integer texels require explicit float conversion in ES",
            ));
        }
        self.cast_float(value, line)
    }
    pub(super) fn integer_texels(&self) -> bool {
        matches!(
            self.buffer_sampler,
            Some(TexelClass::Sint | TexelClass::Uint)
        )
    }

    pub(super) fn cast_float(&mut self, mut value: Value, line: usize) -> Result<Value> {
        if value.class == Class::Bool {
            value.class = Class::Float;
        }
        if value.class != Class::Float {
            let signed = value.class == Class::Sint;
            for input in &mut value.idx[..value.len] {
                if self.profile == super::Profile::General
                    && let Expr::Literal(Type::U32 | Type::I32, w) = self.p.nodes[*input]
                {
                    let f = if signed { w as i32 as f32 } else { w as f32 };
                    *input = self.p.push(Expr::Literal(Type::F32, f.to_bits()), line)?;
                } else {
                    *input = self.p.push(
                        Expr::IntegerToFloat {
                            input: *input,
                            signed,
                        },
                        line,
                    )?;
                }
            }
            value.class = Class::Float;
        }
        Ok(value)
    }

    pub(super) fn integer_literal(&mut self, text: &str, line: usize) -> Result<Value> {
        let (class, number) = match text.strip_suffix(['u', 'U']) {
            Some(digits) => (Class::Uint, digits),
            None => (Class::Sint, text),
        };
        let bits = if let Some(hex) = number
            .strip_prefix("0x")
            .or_else(|| number.strip_prefix("0X"))
        {
            u32::from_str_radix(hex, 16).map_err(|_| error(line, "hex integer out of range"))?
        } else {
            let octal = number.len() > 1 && number.starts_with('0');
            let radix = if octal { 8 } else { 10 };
            let v = u32::from_str_radix(number, radix)
                .map_err(|_| error(line, "integer out of range"))?;
            // Larger numbers keep their bits in the general front end only.
            if self.profile != super::Profile::General
                && (octal || class == Class::Sint && v > i32::MAX as u32)
            {
                return Err(error(line, "expected a representable decimal integer"));
            }
            v
        };
        let mut v = Value::single(self.p.push(Expr::Literal(Type::U32, bits), line)?);
        v.class = class;
        Ok(v)
    }

    /// Divide a full-width integer by a nontrivial literal with one exact
    /// residual correction. Truncation toward zero is symmetric, so neither
    /// dividend nor remainder needs a branchless absolute value/sign fixup.
    fn corrected_const_divmod(
        &mut self,
        a: usize,
        d: usize,
        signed: bool,
        line: usize,
    ) -> Result<Option<(usize, usize)>> {
        let Expr::Literal(Type::U32 | Type::I32, bits) = self.p.nodes[d] else {
            return Ok(None);
        };
        let magnitude = if signed {
            (bits as i32).unsigned_abs()
        } else {
            bits
        };
        let Some([estimate, correction]) = corrected_const_scales(magnitude) else {
            return Ok(None);
        };
        let mut step = |input, inv: f32| {
            let inv = if signed && (bits as i32) < 0 {
                -inv
            } else {
                inv
            };
            let scale = self.p.push(Expr::Literal(Type::F32, inv.to_bits()), line)?;
            let x = self.p.push(Expr::IntegerToFloat { input, signed }, line)?;
            let product = self.p.push(Expr::FMul(x, scale), line)?;
            let q = self.p.push(
                Expr::FloatToInt {
                    input: product,
                    signed,
                },
                line,
            )?;
            let multiple = self.p.push(Expr::IMul(q, d), line)?;
            let r = self.p.push(Expr::ISub(input, multiple), line)?;
            Ok((q, r))
        };
        let (q0, r0) = step(a, estimate)?;
        let (q1, r) = step(r0, correction)?;
        let q = self.p.push(Expr::IAdd(q0, q1), line)?;
        Ok(Some((q, r)))
    }

    /// Exact 32-bit unsigned `(u / d, u % d)` using two-step FP32 reciprocal
    /// refinement + exact unsigned `CSEL.u32.ge` remainder correction.
    /// Exact for all `u in 0..=u32::MAX` and `d in 1..=u32::MAX`.
    fn udivmod32(&mut self, u: usize, d: usize, line: usize) -> Result<(usize, usize)> {
        use g31_bifrost::isa::{Bitwise, FloatCmp};
        if let (Expr::Literal(_, ua), Expr::Literal(_, db)) = (self.p.nodes[u], self.p.nodes[d]) {
            if db == 0 {
                let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                return Ok((z, z));
            }
            let q = self.p.push(Expr::Literal(Type::U32, ua / db), line)?;
            let r = self.p.push(Expr::Literal(Type::U32, ua % db), line)?;
            return Ok((q, r));
        }
        if let Expr::Literal(_, db) = self.p.nodes[d] {
            if db == 0 {
                let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                return Ok((z, z));
            }
            if db == 1 {
                let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                return Ok((u, z));
            }
            if db.is_power_of_two() {
                let shift = self
                    .p
                    .push(Expr::Literal(Type::U32, db.trailing_zeros()), line)?;
                let mask = self.p.push(Expr::Literal(Type::U32, db - 1), line)?;
                let q = self.p.push(
                    Expr::Bitwise(Bitwise::Shr, u, shift).fold(&self.p.nodes),
                    line,
                )?;
                let r = self.p.push(
                    Expr::Bitwise(Bitwise::And, u, mask).fold(&self.p.nodes),
                    line,
                )?;
                return Ok((q, r));
            }
        }
        let const_d = matches!(self.p.nodes[d], Expr::Literal(_, _));
        let (u_lo, u_hi) = if const_d {
            int_bounds_with(&self.p.nodes, u, 16, &self.loop_tmp_bounds)
        } else {
            (i32::MIN as i64, i32::MAX as i64)
        };
        let exact_inv = if let Expr::Literal(_, db) = self.p.nodes[d]
            && db >= 3
            && 0 <= u_lo
            && u_hi >= 0
        {
            exact_const_rcp_f32(db, u_hi as u64)
        } else {
            None
        };
        if exact_inv.is_none()
            && const_d
            && let Some(result) = self.corrected_const_divmod(u, d, false, line)?
        {
            return Ok(result);
        }
        let inv_d = if let Some(inv) = exact_inv {
            self.p.push(Expr::Literal(Type::F32, inv.to_bits()), line)?
        } else if let Expr::Literal(_, db) = self.p.nodes[d] {
            let safe = (1.0f64 / f64::from(db) * 0.9999995f64) as f32;
            self.p
                .push(Expr::Literal(Type::F32, safe.to_bits()), line)?
        } else {
            let df = self.p.push(
                Expr::IntegerToFloat {
                    input: d,
                    signed: false,
                },
                line,
            )?;
            let rcp = self.p.push(Expr::Reciprocal(df), line)?;
            let guard = self
                .p
                .push(Expr::Literal(Type::F32, 0.999995f32.to_bits()), line)?;
            self.p.push(Expr::FMul(rcp, guard), line)?
        };
        let one_u = self.p.push(Expr::Literal(Type::U32, 1), line)?;
        let mut exact_uf_q0f = None;
        let q0 = if const_d {
            // db >= 3 here, so u * inv_d < 2^32 / 3 < 2^31 — no u32 overflow.
            // Prefer `signed: true` when `u` fits in `0..=i32::MAX` so `u_f`
            // CSEs with `float(i)` on signed loop counters.
            let u_f = self.p.push(
                Expr::IntegerToFloat {
                    input: u,
                    signed: 0 <= u_lo && u_hi <= i32::MAX as i64,
                },
                line,
            )?;
            let q0_f = self.p.push(Expr::FMul(u_f, inv_d), line)?;
            exact_uf_q0f = Some((u_f, q0_f));
            self.p.push(
                Expr::FloatToInt {
                    input: q0_f,
                    signed: false,
                },
                line,
            )?
        } else {
            let u_half = self.p.push(Expr::Bitwise(Bitwise::Shr, u, one_u), line)?;
            let u_half_f = self.p.push(
                Expr::IntegerToFloat {
                    input: u_half,
                    signed: false,
                },
                line,
            )?;
            let q0_half_f = self.p.push(Expr::FMul(u_half_f, inv_d), line)?;
            let q0_half = self.p.push(
                Expr::FloatToInt {
                    input: q0_half_f,
                    signed: false,
                },
                line,
            )?;
            self.p
                .push(Expr::Bitwise(Bitwise::Shl, q0_half, one_u), line)?
        };
        if exact_inv.is_some()
            && let Some((u_f, q0_f)) = exact_uf_q0f
            && let Expr::Literal(_, db) = self.p.nodes[d]
            && db < (1 << 20)
            && 0 <= u_lo
            && u_hi < (1 << 24)
        {
            // Both `u` and `db` are exact f32 integers and `exact_inv` gives
            // `floor(u_f * inv_d) == u / db`, so `u_f - db * floor(q0_f)` is
            // the exact integer remainder in `[0, db)` (avoiding `F32_TO_U32`
            // + `IMul` + `ISub` when only `%` is live, and matching `opt`'s
            // direct float equality fold on `rem == k`).
            let d_f = self
                .p
                .push(Expr::Literal(Type::F32, (db as f32).to_bits()), line)?;
            let q_fl = self.p.push(Expr::Floor(q0_f), line)?;
            let r_f = self.p.push(Expr::FNma(d_f, q_fl, u_f), line)?;
            let r1 = self.p.push(
                Expr::FloatToInt {
                    input: r_f,
                    signed: false,
                },
                line,
            )?;
            return Ok((q0, r1));
        }
        let p0 = self.p.push(Expr::IMul(q0, d), line)?;
        let r1 = self.p.push(Expr::ISub(u, p0), line)?;
        if exact_inv.is_some() {
            return Ok((q0, r1));
        }
        let small_exact_const = if let Expr::Literal(_, db) = self.p.nodes[d]
            && db >= 3
        {
            let safe = (1.0f64 / f64::from(db) * 0.9999995f64) as f32;
            let prod = f64::from(safe) * f64::from(db);
            0 <= u_lo && u_hi <= (1 << 20) && prod < 1.0 - 2e-7 && 1.0 - prod < 2e-6
        } else {
            false
        };
        let (mut q, mut r) = if small_exact_const {
            (q0, r1)
        } else {
            let r1_f = self.p.push(
                Expr::IntegerToFloat {
                    input: r1,
                    signed: false,
                },
                line,
            )?;
            let q1_f = self.p.push(Expr::FMul(r1_f, inv_d), line)?;
            let q1 = self.p.push(
                Expr::FloatToInt {
                    input: q1_f,
                    signed: false,
                },
                line,
            )?;
            let q = self.p.push(Expr::IAdd(q0, q1), line)?;
            let p1 = self.p.push(Expr::IMul(q1, d), line)?;
            let r = self.p.push(Expr::ISub(r1, p1), line)?;
            (q, r)
        };
        let corr_steps = if const_d { 1 } else { 3 };
        for _ in 0..corr_steps {
            let cond = self.p.push(Expr::FCompare(FloatCmp::UGe, r, d), line)?;
            let r_sub = self.p.push(Expr::ISub(r, d), line)?;
            let q_inc = self.p.push(Expr::IAdd(q, one_u), line)?;
            r = self.p.push(
                Expr::FSelect {
                    cond,
                    yes: r_sub,
                    no: r,
                },
                line,
            )?;
            q = self.p.push(
                Expr::FSelect {
                    cond,
                    yes: q_inc,
                    no: q,
                },
                line,
            )?;
        }
        Ok((q, r))
    }

    /// Exact 32-bit signed `(a / b, a % b)` truncating toward zero (GLSL spec).
    fn sdivmod32(&mut self, a: usize, b: usize, line: usize) -> Result<(usize, usize)> {
        use g31_bifrost::isa::Bitwise;
        if let (Expr::Literal(_, aw), Expr::Literal(_, bw)) = (self.p.nodes[a], self.p.nodes[b]) {
            let (ai, bi) = (aw as i32, bw as i32);
            if bi == 0 {
                let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                return Ok((z, z));
            }
            let q = self
                .p
                .push(Expr::Literal(Type::U32, ai.wrapping_div(bi) as u32), line)?;
            let r = self
                .p
                .push(Expr::Literal(Type::U32, ai.wrapping_rem(bi) as u32), line)?;
            return Ok((q, r));
        }
        let (a_lo, a_hi) = int_bounds_with(&self.p.nodes, a, 16, &self.loop_tmp_bounds);
        if let Expr::Literal(Type::U32 | Type::I32, bits) = self.p.nodes[b]
            && (bits as i32).unsigned_abs().is_power_of_two()
        {
            use g31_bifrost::isa::FloatCmp;
            // Arithmetic shift rounds down. Bias negative dividends by |b|-1
            // to truncate toward zero, then remove the same bias from the
            // low bits to recover the signed remainder, including at i32::MIN.
            let divisor = bits as i32;
            let d = divisor.unsigned_abs();
            let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
            if d == 1 {
                let q = if divisor < 0 {
                    self.p.push(Expr::ISub(zero, a), line)?
                } else {
                    a
                };
                return Ok((q, zero));
            }
            let mask = self.p.push(Expr::Literal(Type::U32, d - 1), line)?;
            let shift = self
                .p
                .push(Expr::Literal(Type::U32, d.trailing_zeros()), line)?;
            let bias = if a_lo >= 0 {
                zero
            } else if a_hi < 0 {
                mask
            } else {
                let negative = self.p.push(Expr::FCompare(FloatCmp::SGt, zero, a), line)?;
                self.p.push(
                    Expr::FSelect {
                        cond: negative,
                        yes: mask,
                        no: zero,
                    },
                    line,
                )?
            };
            let n = if bias == zero {
                a
            } else {
                self.p.push(Expr::IAdd(a, bias), line)?
            };
            let q = self.p.push(Expr::Bitwise(Bitwise::AShr, n, shift), line)?;
            let q = if divisor < 0 {
                self.p.push(Expr::ISub(zero, q), line)?
            } else {
                q
            };
            let low = self.p.push(Expr::Bitwise(Bitwise::And, n, mask), line)?;
            let r = if bias == zero {
                low
            } else {
                self.p.push(Expr::ISub(low, bias), line)?
            };
            return Ok((q, r));
        }
        let (b_lo, _) = int_bounds_with(&self.p.nodes, b, 16, &self.loop_tmp_bounds);
        if 0 <= a_lo
            && let Expr::Literal(_, bw) = self.p.nodes[b]
        {
            let bi = bw as i32;
            if bi > 0 {
                let bi64 = i64::from(bi);
                if a_hi < bi64 {
                    let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                    return Ok((z, a));
                }
                if a_hi < 2 * bi64 {
                    use g31_bifrost::isa::FloatCmp;
                    let z = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                    let one = self.p.push(Expr::Literal(Type::U32, 1), line)?;
                    let ge = self.p.push(Expr::FCompare(FloatCmp::UGe, a, b), line)?;
                    let sub = self.p.push(Expr::ISub(a, b), line)?;
                    let q = self.p.push(
                        Expr::FSelect {
                            cond: ge,
                            yes: one,
                            no: z,
                        },
                        line,
                    )?;
                    let r = self.p.push(
                        Expr::FSelect {
                            cond: ge,
                            yes: sub,
                            no: a,
                        },
                        line,
                    )?;
                    return Ok((q, r));
                }
            }
        }
        if 0 <= a_lo && 0 < b_lo {
            return self.udivmod32(a, b, line);
        }
        if let Some(result) = self.corrected_const_divmod(a, b, true, line)? {
            return Ok(result);
        }
        let s31 = self.p.push(Expr::Literal(Type::U32, 31), line)?;
        let (sa, ua) = if 0 <= a_lo {
            (self.p.push(Expr::Literal(Type::U32, 0), line)?, a)
        } else {
            let sa = self.p.push(
                Expr::Bitwise(Bitwise::AShr, a, s31).fold(&self.p.nodes),
                line,
            )?;
            let ax = self
                .p
                .push(Expr::Bitwise(Bitwise::Xor, a, sa).fold(&self.p.nodes), line)?;
            let ua = self.p.push(Expr::ISub(ax, sa).fold(&self.p.nodes), line)?;
            (sa, ua)
        };
        let (sb, ub) = if 0 < b_lo {
            (self.p.push(Expr::Literal(Type::U32, 0), line)?, b)
        } else if let Expr::Literal(_, bw) = self.p.nodes[b] {
            let bi = bw as i32;
            let sb = self
                .p
                .push(Expr::Literal(Type::U32, (bi >> 31) as u32), line)?;
            let ub = self
                .p
                .push(Expr::Literal(Type::U32, bi.unsigned_abs()), line)?;
            (sb, ub)
        } else {
            let sb = self.p.push(Expr::Bitwise(Bitwise::AShr, b, s31), line)?;
            let bx = self.p.push(Expr::Bitwise(Bitwise::Xor, b, sb), line)?;
            let ub = self.p.push(Expr::ISub(bx, sb), line)?;
            (sb, ub)
        };
        let (uq, ur) = self.udivmod32(ua, ub, line)?;
        let sq = self.p.push(
            Expr::Bitwise(Bitwise::Xor, sa, sb).fold(&self.p.nodes),
            line,
        )?;
        let qx = self.p.push(
            Expr::Bitwise(Bitwise::Xor, uq, sq).fold(&self.p.nodes),
            line,
        )?;
        let q = self.p.push(Expr::ISub(qx, sq).fold(&self.p.nodes), line)?;
        let rx = self.p.push(
            Expr::Bitwise(Bitwise::Xor, ur, sa).fold(&self.p.nodes),
            line,
        )?;
        let r = self.p.push(Expr::ISub(rx, sa).fold(&self.p.nodes), line)?;
        Ok((q, r))
    }

    pub(super) fn integer_binary(
        &mut self,
        op: &str,
        mut a: Value,
        b: Value,
        line: usize,
    ) -> Result<Value> {
        use g31_bifrost::isa::Bitwise;
        let shift = matches!(op, "<<" | ">>");
        if !shift && a.class != b.class {
            return Err(error(line, "signed and unsigned operands cannot be mixed"));
        }
        if a.len != b.len && b.len != 1 && (a.len != 1 || shift) {
            return Err(error(line, "invalid integer vector dimensions"));
        }
        let left = a.clone();
        a.len = a.len.max(b.len);
        for i in 0..a.len {
            let (x, y) = (left.component(i), b.component(i));
            if matches!(op, "/" | "%") && self.profile == super::Profile::General {
                let (q, r) = if left.class == Class::Sint {
                    self.sdivmod32(x, y, line)?
                } else {
                    self.udivmod32(x, y, line)?
                };
                a.idx[i] = if op == "/" { q } else { r };
                continue;
            }
            let n = match op {
                "+" => Expr::IAdd(x, y),
                "-" => Expr::ISub(x, y),
                "*" => Expr::IMul(x, y),
                "&" => Expr::Bitwise(Bitwise::And, x, y),
                "|" => Expr::Bitwise(Bitwise::Or, x, y),
                "^" => Expr::Bitwise(Bitwise::Xor, x, y),
                "<<" | ">>" => {
                    if self.profile != super::Profile::General
                        && !matches!(self.p.nodes[y], Expr::Literal(Type::U32, 0..=31))
                    {
                        return Err(error(line, "expected a constant shift in 0..32"));
                    }
                    let kind = match (op, left.class) {
                        ("<<", _) => Bitwise::Shl,
                        (_, Class::Sint) => Bitwise::AShr,
                        _ => Bitwise::Shr,
                    };
                    Expr::Bitwise(kind, x, y)
                }
                _ => return Err(error(line, "invalid integer operation")),
            };
            a.idx[i] = self.p.push(n.fold(&self.p.nodes), line)?;
        }
        Ok(a)
    }

    pub(super) fn texel_local(&mut self) -> Result<bool> {
        if !self.integer_texels() {
            return Ok(false);
        };
        let head = self.p.current();
        let prec = matches!(head.text, "highp" | "mediump" | "lowp");
        let i = self.p.at + usize::from(prec);
        let Some((class, width)) = integer_type(self.p.tokens[i].text) else {
            return Ok(false);
        };
        // Leave the independent integer textureSize alias to size_local.
        if class == Class::Sint
            && width == 1
            && self
                .p
                .tokens
                .get(i + 3)
                .is_some_and(|t| t.text == "textureSize")
        {
            return Ok(false);
        }

        self.p.at = i + 1;
        let name = self.language.identifier(&mut self.p)?;
        if self.names.len() + self.sizes.names.len() >= super::MAX_NAMES
            || self.lookup(name).is_some()
            || matches!(name, "texelFetch" | "texture" | "textureSize")
        {
            return Err(error(head.line, "invalid integer texel local"));
        }
        self.blocks.global(name, head.line)?;
        self.p.expect("=")?;
        let value = self.expr(0, 0)?;
        if value.class != class || value.len != width || value.columns != 1 {
            return Err(error(head.line, "integer texel local type mismatch"));
        }
        self.define(
            Decl {
                name,
                width,
                line: head.line,
                interpolation: Interpolation::Implicit,
            },
            value,
        )?;
        Ok(true)
    }
}

// The initial reciprocal has a downward bias of 5e-7. Even allowing
// one f32 epsilon each for rounding the constant, converting a and
// multiplying, the magnitude of the product lies strictly between
// (1 - 2^-20) * |a/d| and |a/d| for a != 0. Thus q0 cannot overshoot
// and the exact integer residual has the sign of a and magnitude
// < |d| + 2^32 * 2^-20. Only use this path if the existing exact
// reciprocal proof covers that entire interval, including multiples.
pub(super) fn corrected_const_scales(magnitude: u32) -> Option<[f32; 2]> {
    let correction = exact_const_rcp_f32(magnitude, u64::from(magnitude) + 4096)?;
    let estimate = (0.9999995f64 / f64::from(magnitude)) as f32;
    Some([estimate, correction])
}

/// Returns a rounded-up `f32` reciprocal `inv` of integer `d >= 3` such that
/// `floor(RN_f32(u * inv)) == u / d` (exact, zero correction) for every integer
/// `0 <= u <= max_u`.
pub(super) fn exact_const_rcp_f32(d: u32, max_u: u64) -> Option<f32> {
    if d < 3 || max_u > (1 << 22) {
        return None;
    }
    let d64 = f64::from(d);
    let mut inv = (1.0f64 / d64) as f32;
    if !inv.is_normal() {
        return None;
    }
    if f64::from(inv) * d64 < 1.0 {
        inv = f32::from_bits(inv.to_bits() + 1);
    }
    if !inv.is_normal() || f64::from(inv) * d64 < 1.0 {
        return None;
    }
    // For u = k*d (exact f32), u*inv >= k in R and k is exact f32 => RN(u*inv) >= k.
    // For u = k*d + r (r <= d-1), RN(u*inv) <= u*inv*(1 + eps/2); require
    // u*(inv*(1 + eps) - 1/d) < 0.9/d so the result stays strictly below k + 1.
    let err = f64::from(inv) * d64 * (1.0 + f64::from(f32::EPSILON)) - 1.0;
    (err >= 0.0 && (max_u as f64) * err < 0.9).then_some(inv)
}

/// True when `idx` is proven to evaluate to a finite mathematical integer.
pub(super) fn is_int_valued_float(nodes: &[Expr], idx: usize, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(&expr) = nodes.get(idx) else {
        return false;
    };
    let d = depth - 1;
    match expr {
        Expr::Literal(Type::F32, bits) => {
            let v = f32::from_bits(bits);
            v.is_finite() && v.fract() == 0.0
        }
        Expr::IntegerToFloat { .. } | Expr::Floor(_) | Expr::RoundEven(_) | Expr::FCompare(..) => {
            true
        }
        Expr::FAbs(a) => is_int_valued_float(nodes, a, d),
        Expr::FAdd(a, b)
        | Expr::FSub(a, b)
        | Expr::FMul(a, b)
        | Expr::FMin(a, b)
        | Expr::FMax(a, b) => is_int_valued_float(nodes, a, d) && is_int_valued_float(nodes, b, d),
        Expr::Fma(a, b, c) | Expr::FNma(a, b, c) => {
            is_int_valued_float(nodes, a, d)
                && is_int_valued_float(nodes, b, d)
                && is_int_valued_float(nodes, c, d)
        }
        Expr::FSelect { yes, no, .. } => {
            is_int_valued_float(nodes, yes, d) && is_int_valued_float(nodes, no, d)
        }
        _ => false,
    }
}

pub(super) fn float_bounds(nodes: &[Expr], idx: usize, depth: u8) -> (f64, f64) {
    float_bounds_with(nodes, idx, depth, &[])
}

pub(super) fn float_bounds_with(
    nodes: &[Expr],
    idx: usize,
    depth: u8,
    hints: &[(usize, i64, i64)],
) -> (f64, f64) {
    const ANY: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
    if depth == 0 {
        return ANY;
    }
    let Some(&expr) = nodes.get(idx) else {
        return ANY;
    };
    let d = depth - 1;
    // Nothing is known about a sum or a product without bounds for each of
    // its operands. Most often the first one has none.
    let bounds = |i: usize| float_bounds_with(nodes, i, d, hints);
    let finite = |i: usize| Some(bounds(i)).filter(|b| b.0.is_finite() && b.1.is_finite());
    let product = |(al, ah): (f64, f64), (bl, bh): (f64, f64)| {
        let p = [al * bl, al * bh, ah * bl, ah * bh];
        (
            p.into_iter().fold(f64::INFINITY, f64::min),
            p.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    match expr {
        Expr::Literal(Type::F32, bits) => {
            let v = f64::from(f32::from_bits(bits));
            if v.is_nan() { ANY } else { (v, v) }
        }
        // v7 r59 carries two unsigned 16-bit pixel indices. The window
        // transform adds 0.5 or reflects Y as height - 0.5 - index. An
        // odd-height target may have a helper lane one row past its edge.
        Expr::Input(Type::F32, super::general::GENERAL_FRAG_COORD_X) => (0.5, 65535.5),
        Expr::Input(Type::F32, super::general::GENERAL_FRAG_COORD_Y) => (-0.5, 65535.5),
        Expr::FCompare(..) => (0.0, 1.0),
        Expr::IntegerToFloat { input, signed } => {
            let (il, ih) = int_bounds_with(nodes, input, d, hints);
            if signed || il >= 0 {
                (il as f64, ih as f64)
            } else {
                ANY
            }
        }
        Expr::FAbs(a) => {
            let (al, ah) = float_bounds_with(nodes, a, d, hints);
            if al.is_finite() && ah.is_finite() {
                let lo = if al <= 0.0 && 0.0 <= ah {
                    0.0
                } else {
                    al.abs().min(ah.abs())
                };
                (lo, al.abs().max(ah.abs()))
            } else {
                (0.0, f64::INFINITY)
            }
        }
        Expr::FSelect { yes, no, .. } => {
            let (yl, yh) = bounds(yes);
            if (yl, yh) == ANY {
                return ANY;
            }
            let (nl, nh) = bounds(no);
            (yl.min(nl), yh.max(nh))
        }
        Expr::FMin(a, b) => {
            let (al, ah) = float_bounds_with(nodes, a, d, hints);
            let (bl, bh) = float_bounds_with(nodes, b, d, hints);
            (al.min(bl), ah.min(bh))
        }
        Expr::FMax(a, b) => {
            let (al, ah) = float_bounds_with(nodes, a, d, hints);
            let (bl, bh) = float_bounds_with(nodes, b, d, hints);
            (al.max(bl), ah.max(bh))
        }
        Expr::Floor(a) => {
            let (al, ah) = float_bounds_with(nodes, a, d, hints);
            (al.floor(), ah.floor())
        }
        Expr::RoundEven(a) => {
            let (al, ah) = float_bounds_with(nodes, a, d, hints);
            (al.round_ties_even(), ah.round_ties_even())
        }
        Expr::FAdd(a, b) => {
            let Some((al, ah)) = finite(a) else {
                return ANY;
            };
            let Some((bl, bh)) = finite(b) else {
                return ANY;
            };
            (al + bl, ah + bh)
        }
        Expr::FSub(a, b) => {
            if nodes.get(b) == Some(&Expr::Floor(a)) {
                return (0.0, 1.0);
            }
            let Some((al, ah)) = finite(a) else {
                return ANY;
            };
            let Some((bl, bh)) = finite(b) else {
                return ANY;
            };
            (al - bh, ah - bl)
        }
        Expr::FMul(a, b) => {
            let Some(a) = finite(a) else {
                return ANY;
            };
            finite(b).map_or(ANY, |b| product(a, b))
        }
        Expr::Fma(a, b, c) => {
            // Exact modular remainder `u - d * (u >= d - 0.5)` for `u in [0, 2*d - 1]`
            // lands in `[0, d - 1]`.
            let check_mod = |q: usize, scale: usize, base: usize| -> Option<(f64, f64)> {
                let Expr::Literal(Type::F32, sbits) = *nodes.get(scale)? else {
                    return None;
                };
                let s = f64::from(f32::from_bits(sbits));
                if !s.is_finite() || s >= 0.0 || s.fract() != 0.0 {
                    return None;
                }
                let step = -s;
                if let Some(&Expr::FCompare(g31_bifrost::isa::FloatCmp::Ge, u, thresh)) =
                    nodes.get(q)
                    && u == base
                    && let Some(&Expr::Literal(Type::F32, tbits)) = nodes.get(thresh)
                    && f32::from_bits(tbits) == (step - 0.5) as f32
                {
                    let (ul, uh) = float_bounds_with(nodes, u, d, hints);
                    if ul >= 0.0 && uh <= 2.0 * step - 1.0 {
                        return Some((0.0, step - 1.0));
                    }
                }
                None
            };
            if let Some(r) = check_mod(a, b, c).or_else(|| check_mod(b, a, c)) {
                return r;
            }
            let Some(a) = finite(a) else {
                return ANY;
            };
            let Some(b) = finite(b) else {
                return ANY;
            };
            let Some((cl, ch)) = finite(c) else {
                return ANY;
            };
            let (low, high) = product(a, b);
            (low + cl, high + ch)
        }
        Expr::FNma(divisor, quotient, u) => {
            // The remainder that `udivmod32` takes in floats.
            let literal = |i: usize| match nodes.get(i) {
                Some(&Expr::Literal(Type::F32, bits)) => Some(f32::from_bits(bits)),
                _ => None,
            };
            let remainder = || {
                let n = literal(divisor).filter(|n| n.fract() == 0.0)?;
                let Expr::Floor(exact) = *nodes.get(quotient)? else {
                    return None;
                };
                let Expr::FMul(of, inverse) = *nodes.get(exact)? else {
                    return None;
                };
                let (least, most) = bounds(u);
                let whole = 0.0 <= least && most <= f64::from(1 << 24);
                let known = whole && of == u && (3.0..f64::from(1 << 20)).contains(&n.into());
                let used = literal(inverse)?;
                let right = known && exact_const_rcp_f32(n as u32, most as u64) == Some(used);
                let right = right && is_int_valued_float(nodes, u, 8);
                right.then_some((0.0, f64::from(n) - 1.0))
            };
            remainder().unwrap_or(ANY)
        }
        _ => ANY,
    }
}

/// Conservative signed `i32` interval `[lo, hi]` for `nodes[idx]`.
pub(super) fn int_bounds(nodes: &[Expr], idx: usize, depth: u8) -> (i64, i64) {
    int_bounds_with(nodes, idx, depth, &[])
}

/// Where the hints of `int_bounds_with` have an input of the whole shader, which can
/// have many nodes.
pub(super) const fn input_hint(slot: u16) -> usize {
    usize::MAX - slot as usize
}

pub(super) fn int_bounds_with(
    nodes: &[Expr],
    idx: usize,
    depth: u8,
    hints: &[(usize, i64, i64)],
) -> (i64, i64) {
    use g31_bifrost::isa::{Bitwise, FloatCmp};
    const MIN: i64 = i32::MIN as i64;
    const MAX: i64 = i32::MAX as i64;
    if depth == 0 {
        return (MIN, MAX);
    }
    let Some(&expr) = nodes.get(idx) else {
        return (MIN, MAX);
    };
    let d = depth - 1;
    let fit = |lo: i64, hi: i64| {
        if lo >= MIN && hi <= MAX && lo <= hi {
            (lo, hi)
        } else {
            (MIN, MAX)
        }
    };
    match expr {
        Expr::Input(Type::I32 | Type::U32, slot) => {
            let known = |h: &&(usize, i64, i64)| h.0 == idx || h.0 == input_hint(slot);
            if let Some(&(_, lo, hi)) = hints.iter().find(known) {
                (lo, hi)
            } else {
                (MIN, MAX)
            }
        }
        Expr::Literal(Type::U32 | Type::I32, w) => {
            let v = i64::from(w as i32);
            (v, v)
        }
        Expr::ToSigned(x) | Expr::ToUnsigned(x) => int_bounds_with(nodes, x, d, hints),
        Expr::ClampIndex { limit, .. } if limit > 0 && limit - 1 <= i32::MAX as u32 => {
            (0, i64::from(limit - 1))
        }
        Expr::Bitwise(Bitwise::And, a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            let mut hi = MAX;
            if 0 <= al {
                hi = hi.min(ah);
            }
            if 0 <= bl {
                hi = hi.min(bh);
            }
            if 0 <= al || 0 <= bl {
                (0, hi)
            } else {
                (MIN, MAX)
            }
        }
        Expr::Bitwise(Bitwise::Or | Bitwise::Xor, a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            if 0 <= al && 0 <= bl {
                // No bit above the highest one of both.
                let bits = i64::BITS - (ah | bh).leading_zeros();
                (0, (1 << bits) - 1)
            } else {
                (MIN, MAX)
            }
        }
        Expr::Bitwise(Bitwise::Shl, a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            if 0 <= al && bl == bh && (0..32).contains(&bl) {
                fit(al << bl, ah << bl)
            } else {
                (MIN, MAX)
            }
        }
        Expr::Bitwise(Bitwise::Shr, a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            if bl == bh && (1..32).contains(&bl) {
                let s = bl as u32;
                if 0 <= al {
                    (al >> s, ah >> s)
                } else {
                    (0, i64::from(u32::MAX >> s))
                }
            } else if bl == bh && bl == 0 {
                (al, ah)
            } else {
                (MIN, MAX)
            }
        }
        Expr::FloatToInt { input, signed } => {
            let (fl, fh) = float_bounds_with(nodes, input, d, hints);
            let lo_cap = if signed { MIN as f64 } else { 0.0 };
            if fl.is_finite() && fh.is_finite() && fl >= lo_cap && fh <= MAX as f64 {
                fit(fl.trunc() as i64, fh.trunc() as i64)
            } else {
                (MIN, MAX)
            }
        }
        Expr::SAdd(a, b) | Expr::IAdd(a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            fit(al.saturating_add(bl), ah.saturating_add(bh))
        }
        Expr::SSub(a, b) | Expr::ISub(a, b) => {
            // Recognize branchless integer `abs(x) = (x ^ (x >> 31)) - (x >> 31)`.
            if let Some(&Expr::Bitwise(Bitwise::Xor, x, s1)) = nodes.get(a)
                && s1 == b
                && let Some(&Expr::Bitwise(Bitwise::AShr, x2, c31)) = nodes.get(b)
                && x2 == x
                && matches!(
                    nodes.get(c31),
                    Some(&Expr::Literal(Type::U32 | Type::I32, 31))
                )
            {
                let (xl, xh) = int_bounds_with(nodes, x, d, hints);
                if xl > MIN {
                    let hi = xl.abs().max(xh.abs());
                    let lo = if xl <= 0 && 0 <= xh {
                        0
                    } else {
                        xl.abs().min(xh.abs())
                    };
                    return fit(lo, hi);
                }
            }
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            fit(al.saturating_sub(bh), ah.saturating_sub(bl))
        }
        Expr::SMul(a, b) | Expr::IMul(a, b) => {
            let (al, ah) = int_bounds_with(nodes, a, d, hints);
            let (bl, bh) = int_bounds_with(nodes, b, d, hints);
            let p = [
                al.saturating_mul(bl),
                al.saturating_mul(bh),
                ah.saturating_mul(bl),
                ah.saturating_mul(bh),
            ];
            let lo = p.into_iter().min().unwrap_or(MIN);
            let hi = p.into_iter().max().unwrap_or(MAX);
            fit(lo, hi)
        }
        Expr::FSelect { cond, yes, no } => {
            let (yl, yh) = int_bounds_with(nodes, yes, d, hints);
            let (nl, nh) = int_bounds_with(nodes, no, d, hints);
            if let Some(&Expr::FCompare(cmp, l, r)) = nodes.get(cond) {
                match cmp {
                    // max(x, y): (x > y) ? x : y
                    FloatCmp::SGt | FloatCmp::SGe if (l, r) == (yes, no) => {
                        return (yl.max(nl), yh.max(nh));
                    }
                    // min(x, y): (x > y) ? y : x
                    FloatCmp::SGt | FloatCmp::SGe if (l, r) == (no, yes) => {
                        return (yl.min(nl), yh.min(nh));
                    }
                    _ => {}
                }
            }
            (yl.min(nl), yh.max(nh))
        }
        _ => (MIN, MAX),
    }
}

#[cfg(test)]
mod constant;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::{Stage, compile_general_shader};
    use g31_bifrost::isa::FloatCmp;

    #[test]
    fn signed_power_of_two_divmod_preserves_bits_after_optimization() {
        // Read raw integer inputs immediately before conversion to float. This
        // catches low-bit errors at magnitudes that f32 cannot distinguish.
        for shift in 0..32 {
            for d in [1i32.wrapping_shl(shift), (-1i32).wrapping_shl(shift)] {
                let lit = if d == i32::MIN {
                    "(-2147483647 - 1)".to_string()
                } else {
                    format!("({d})")
                };
                let src = format!(
                    "#version 300 es\nprecision highp float; precision highp int; uniform int x; out vec4 c; void main(){{ int q = x / {lit}; c=vec4(float(q),float(x % {lit}),float(x - q * {lit}),1.0); }}"
                );
                let mut shader = compile_general_shader(Stage::Fragment, &src).unwrap();
                shader.enable_fast_opt();
                let shader = super::super::opt::optimize(&shader).unwrap();
                let roots = &shader.outputs.entries[0].value.as_ref().unwrap().idx;
                for a in [
                    i32::MIN,
                    i32::MIN + 1,
                    -257,
                    -256,
                    -255,
                    -1,
                    0,
                    1,
                    255,
                    256,
                    257,
                    d.wrapping_sub(1),
                    d,
                    d.wrapping_add(1),
                    i32::MAX,
                ] {
                    let mut values = Vec::new();
                    for &e in &shader.nodes {
                        let raw = |i: usize| match values[i] {
                            Expr::Literal(_, w) => w,
                            _ => panic!("unfolded operation"),
                        };
                        let v = match e.fold(&values) {
                            Expr::Input(t, _) => Expr::Literal(t, a as u32),
                            Expr::FCompare(FloatCmp::SGt, x, y) => Expr::Literal(
                                Type::F32,
                                if (raw(x) as i32) > (raw(y) as i32) {
                                    1f32.to_bits()
                                } else {
                                    0
                                },
                            ),
                            Expr::FSelect { cond, yes, no } => {
                                values[if raw(cond) != 0 { yes } else { no }]
                            }
                            Expr::IntegerToFloat {
                                input,
                                signed: true,
                            } => values[input],
                            Expr::ToSigned(i) | Expr::ToUnsigned(i) => values[i],
                            lit @ Expr::Literal(..) => lit,
                            other => panic!("unexpected {other:?} for divisor {d}"),
                        };
                        values.push(v);
                    }
                    let rem = a.wrapping_rem(d);
                    for (i, want) in [a.wrapping_div(d), rem, rem].into_iter().enumerate() {
                        let Expr::Literal(_, got) = values[roots[i]] else {
                            unreachable!()
                        };
                        assert_eq!(got as i32, want, "{a} / {d} lane {i}");
                    }
                }
            }
        }
    }
}
