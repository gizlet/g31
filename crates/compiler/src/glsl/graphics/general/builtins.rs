//! Functions of GLSL ES 3.00 that are combinations of simpler ones. `math.rs`
//! has those that need an instruction or an approximation of their own.
use super::*;

/// Translated text has this function around an operation that no other one may take in.
pub(in super::super) const EXACT: &str = "_exact";

/// The functions here, with the number of their arguments and how many further
/// results they have.
fn arguments(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "radians" | "degrees" | "tan" | "asin" | "acos" | "sinh" | "cosh" | "tanh" | "asinh"
        | "acosh" | "atanh" | "ceil" | "trunc" | "roundEven" | "isnan" | "isinf"
        | "packSnorm2x16" | "unpackSnorm2x16" | "packHalf2x16" | "unpackHalf2x16" | "transpose"
        | "determinant" | "inverse" => (1, 0),
        "modf" => (1, 1),
        EXACT => (1, 0),
        "reflect" | "matrixCompMult" | "outerProduct" => (2, 0),
        "faceforward" | "refract" => (3, 0),
        _ => return None,
    })
}

impl<'a> Reader<'a> {
    pub(super) fn number(&mut self, v: f32, line: usize) -> Result<usize> {
        self.p.push(Expr::Literal(Type::F32, v.to_bits()), line)
    }
    pub(super) fn word(&mut self, v: u32, line: usize) -> Result<usize> {
        self.p.push(Expr::Literal(Type::U32, v), line)
    }

    /// The arguments of a builtin function whose name has been read, and the
    /// variables that get its further results.
    pub(super) fn call_arguments(
        &mut self,
        inputs: usize,
        outputs: usize,
        depth: usize,
        line: usize,
    ) -> Result<(Vec<Value>, Vec<Target>)> {
        self.p.expect("(")?;
        let mut values = Vec::with_capacity(inputs);
        let mut targets = Vec::with_capacity(outputs);
        for i in 0..inputs + outputs {
            if i > 0 {
                self.p.expect(",")?;
            }
            if i < inputs {
                values.push(self.general_expr(0, depth + 1)?);
            } else {
                let target = self.target(depth)?;
                let missing = error(line, "a builtin function needs a variable for its result");
                targets.push(target.ok_or(missing)?);
            }
        }
        self.p.expect(")")?;
        Ok((values, targets))
    }

    /// Call one of the functions here, or return None without reading anything.
    pub(super) fn builtin(&mut self, depth: usize) -> Result<Option<Value>> {
        let name = self.p.current();
        let next = self.p.tokens.get(self.p.at + 1);
        let known = next.is_some_and(|t| t.text == "(") && (self.translated || name.text != EXACT);
        let Some((inputs, outputs)) = arguments(name.text).filter(|_| known) else {
            return Ok(None);
        };
        let line = name.line;
        if !self.language.modern()
            && !matches!(
                name.text,
                "radians"
                    | "degrees"
                    | "tan"
                    | "asin"
                    | "acos"
                    | "ceil"
                    | "reflect"
                    | "refract"
                    | "faceforward"
                    | "matrixCompMult"
            )
        {
            return Ok(None);
        }
        self.p.take()?;
        let (mut args, targets) = self.call_arguments(inputs, outputs, depth, line)?;
        if !name.text.starts_with("unpack") && self.converts(name.text, &args) {
            for arg in args.iter_mut().filter(|a| a.class.is_integer()) {
                *arg = self.cast_float(arg.clone(), line)?;
            }
        }
        let value = self.combined(name.text, &args, line)?;
        if let [target] = &targets[..] {
            // `modf` returns the fraction and stores the rest.
            let mut fraction = args[0].clone();
            for (dst, &whole) in fraction.idx.iter_mut().zip(&value.idx).take(value.len) {
                *dst = self.p.push(Expr::FSub(*dst, whole), line)?;
            }
            self.store(target, value, line)?;
            return Ok(Some(fraction));
        }
        Ok(Some(value))
    }

    fn combined(&mut self, name: &str, args: &[Value], line: usize) -> Result<Value> {
        let wrong = error(line, "wrong argument type of a builtin function");
        let a = args[0].clone();
        if a.struct_id.is_some() || a.is_array() {
            return Err(wrong);
        }
        let vector = |v: &Value| v.class == Class::Float && v.columns == 1 && !v.is_array();
        if name == EXACT {
            let mut out = a;
            for v in &mut out.idx[..out.len] {
                *v = self.p.push(Expr::Exact(*v), line)?;
            }
            if out.len == 1 {
                out.idx = Lanes::all(out.idx[0]);
            }
            return Ok(out);
        }
        match name {
            "transpose" | "determinant" | "inverse" | "matrixCompMult" => {
                if a.columns == 1 {
                    return Err(wrong);
                }
                return match name {
                    "transpose" => Ok(transposed(a)),
                    "matrixCompMult" => {
                        let b = args[1].clone();
                        if b.ty() != a.ty() {
                            return Err(wrong);
                        }
                        let mut out = a.clone();
                        for i in 0..a.len {
                            out.idx[i] = self.p.push(Expr::FMul(a.idx[i], b.idx[i]), line)?;
                        }
                        Ok(out)
                    }
                    _ if a.len != a.columns * a.columns => Err(wrong),
                    "determinant" => Ok(Value::single(self.determinant(a, line)?)),
                    _ => self.inverse(a, line),
                };
            }
            "outerProduct" => {
                let b = args[1].clone();
                if !vector(&a) || !vector(&b) {
                    return Err(wrong);
                }
                let mut out = Value::floats(a.len * b.len, b.len);
                for c in 0..b.len {
                    for r in 0..a.len {
                        out.idx[c * a.len + r] =
                            self.p.push(Expr::FMul(a.idx[r], b.idx[c]), line)?;
                    }
                }
                return Ok(out);
            }
            "unpackSnorm2x16" | "unpackHalf2x16" => {
                if a.class != Class::Uint || a.len != 1 {
                    return Err(wrong);
                }
                let mut out = Value::floats(2, 1);
                for (i, dst) in out.idx.iter_mut().enumerate().take(2) {
                    *dst = if name == "unpackHalf2x16" {
                        self.unpack_half(a.idx[0], i as u32 * 16, line)?
                    } else {
                        self.unpack_snorm(a.idx[0], i as u32 * 16, 16, line)?
                    };
                }
                return Ok(out);
            }
            _ => {}
        }
        if !args.iter().all(vector) {
            return Err(wrong);
        }
        match name {
            "packSnorm2x16" | "packHalf2x16" => {
                if a.len != 2 {
                    return Err(wrong);
                }
                let mut halves = [0; 2];
                for (dst, &v) in halves.iter_mut().zip(&a.idx) {
                    *dst = if name == "packHalf2x16" {
                        self.pack_half(v, line)?
                    } else {
                        self.pack_snorm(v, 16, line)?
                    };
                }
                let shift = self.word(16, line)?;
                let high = self
                    .p
                    .push(Expr::Bitwise(Bitwise::Shl, halves[1], shift), line)?;
                let mut out = Value::single(
                    self.p
                        .push(Expr::Bitwise(Bitwise::Or, halves[0], high), line)?,
                );
                out.class = Class::Uint;
                Ok(out)
            }
            "reflect" | "faceforward" | "refract" => {
                let b = args[1].clone();
                if b.len != a.len {
                    return Err(wrong);
                }
                match name {
                    "reflect" => {
                        // I - 2 dot(N, I) N
                        let dot = self.dot(b.clone(), a.clone(), line)?;
                        let twice = self.p.push(Expr::FAdd(dot, dot), line)?;
                        self.along(a, b, twice, line)
                    }
                    "faceforward" => {
                        let c = args[2].clone();
                        if c.len != a.len {
                            return Err(wrong);
                        }
                        let dot = self.dot(c, b, line)?;
                        let zero = self.number(0.0, line)?;
                        let keeps = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, dot), line)?;
                        let mut out = a.clone();
                        for v in &mut out.idx[..a.len] {
                            let other = self.p.push(Expr::FSub(zero, *v), line)?;
                            *v = self.p.push(
                                Expr::FSelect {
                                    cond: keeps,
                                    yes: *v,
                                    no: other,
                                },
                                line,
                            )?;
                        }
                        Ok(out)
                    }
                    _ => self.refract(a, b, args[2].clone(), line),
                }
            }
            _ => {
                let mut out = a.clone();
                for v in &mut out.idx[..a.len] {
                    *v = self.combined_scalar(name, *v, line)?;
                }
                if out.len == 1 {
                    out.idx = Lanes::all(out.idx[0]);
                }
                if matches!(name, "isnan" | "isinf") {
                    out.class = Class::Bool;
                }
                Ok(out)
            }
        }
    }

    fn combined_scalar(&mut self, name: &str, x: usize, line: usize) -> Result<usize> {
        let zero = self.number(0.0, line)?;
        match name {
            "radians" | "degrees" => {
                let factor = if name == "radians" {
                    1f32.to_radians()
                } else {
                    1f32.to_degrees()
                };
                let factor = self.number(factor, line)?;
                self.p.push(Expr::FMul(x, factor), line)
            }
            "tan" => {
                let x = Value::single(x);
                let sin = self.unary("sin", x.clone(), line)?.idx[0];
                let cos = self.unary("cos", x, line)?.idx[0];
                let inverse = self.p.push(Expr::Reciprocal(cos), line)?;
                self.p.push(Expr::FMul(sin, inverse), line)
            }
            "asin" | "acos" => {
                // The other side of a right triangle.
                let one = self.number(1.0, line)?;
                let square = self.p.push(Expr::FNma(x, x, one), line)?;
                let square = self.p.push(Expr::FMax(square, zero), line)?;
                let other = self.root(square, line)?;
                if name == "asin" {
                    self.atan2_scalar(x, other, line)
                } else {
                    self.atan2_scalar(other, x, line)
                }
            }
            "sinh" | "cosh" => {
                let up = self.unary("exp", Value::single(x), line)?.idx[0];
                let down = self.p.push(Expr::Reciprocal(up), line)?;
                let sum = if name == "sinh" {
                    self.p.push(Expr::FSub(up, down), line)?
                } else {
                    self.p.push(Expr::FAdd(up, down), line)?
                };
                let half = self.number(0.5, line)?;
                self.p.push(Expr::FMul(sum, half), line)
            }
            "tanh" => {
                // 1 - 2 / (exp(2x) + 1) stays finite for all x.
                let twice = self.p.push(Expr::FAdd(x, x), line)?;
                let up = self.unary("exp", Value::single(twice), line)?.idx[0];
                let one = self.number(1.0, line)?;
                let sum = self.p.push(Expr::FAdd(up, one), line)?;
                let inverse = self.p.push(Expr::Reciprocal(sum), line)?;
                let two = self.number(2.0, line)?;
                self.p.push(Expr::FNma(two, inverse, one), line)
            }
            "asinh" => {
                let one = self.number(1.0, line)?;
                let size = self.p.push(Expr::FAbs(x), line)?;
                let square = self.p.push(Expr::Fma(x, x, one), line)?;
                let root = self.root(square, line)?;
                let sum = self.p.push(Expr::FAdd(size, root), line)?;
                let log = self.unary("log", Value::single(sum), line)?.idx[0];
                let negative = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, x), line)?;
                let other = self.p.push(Expr::FSub(zero, log), line)?;
                self.p.push(
                    Expr::FSelect {
                        cond: negative,
                        yes: other,
                        no: log,
                    },
                    line,
                )
            }
            "acosh" => {
                let minus = self.number(-1.0, line)?;
                let square = self.p.push(Expr::Fma(x, x, minus), line)?;
                let root = self.root(square, line)?;
                let sum = self.p.push(Expr::FAdd(x, root), line)?;
                Ok(self.unary("log", Value::single(sum), line)?.idx[0])
            }
            "atanh" => {
                let one = self.number(1.0, line)?;
                let above = self.p.push(Expr::FAdd(one, x), line)?;
                let below = self.p.push(Expr::FSub(one, x), line)?;
                let inverse = self.p.push(Expr::Reciprocal(below), line)?;
                let ratio = self.p.push(Expr::FMul(above, inverse), line)?;
                let log = self.unary("log", Value::single(ratio), line)?.idx[0];
                let half = self.number(0.5, line)?;
                self.p.push(Expr::FMul(log, half), line)
            }
            "roundEven" => self.p.push(Expr::RoundEven(x), line),
            "ceil" | "trunc" | "modf" => {
                let below = self.p.push(Expr::FSub(zero, x), line)?;
                let below = self.p.push(Expr::Floor(below), line)?;
                let ceil = self.p.push(Expr::FSub(zero, below), line)?;
                if name == "ceil" {
                    return Ok(ceil);
                }
                let floor = self.p.push(Expr::Floor(x), line)?;
                let positive = self.p.push(Expr::FCompare(FloatCmp::Gt, x, zero), line)?;
                self.p.push(
                    Expr::FSelect {
                        cond: positive,
                        yes: floor,
                        no: ceil,
                    },
                    line,
                )
            }
            // Comparisons of numbers cannot tell, but the bits can.
            _ => {
                let mask = self.word(0x7fff_ffff, line)?;
                let infinite = self.word(0x7f80_0000, line)?;
                let bits = self.p.push(Expr::Bitwise(Bitwise::And, x, mask), line)?;
                let cmp = if name == "isnan" {
                    FloatCmp::UGt
                } else {
                    FloatCmp::IEq
                };
                self.p.push(Expr::FCompare(cmp, bits, infinite), line)
            }
        }
    }

    /// The square root, with that of zero being zero.
    fn root(&mut self, x: usize, line: usize) -> Result<usize> {
        Ok(self.unary("sqrt", Value::single(x), line)?.idx[0])
    }

    /// `a - factor * b`
    fn along(&mut self, a: Value, b: Value, factor: usize, line: usize) -> Result<Value> {
        let mut out = a.clone();
        for i in 0..a.len {
            out.idx[i] = self.p.push(Expr::FNma(factor, b.idx[i], a.idx[i]), line)?;
        }
        Ok(out)
    }

    fn refract(&mut self, i: Value, n: Value, eta: Value, line: usize) -> Result<Value> {
        if eta.len != 1 {
            return Err(error(line, "refract expects a scalar ratio"));
        }
        let eta = eta.idx[0];
        let one = self.number(1.0, line)?;
        let zero = self.number(0.0, line)?;
        let dot = self.dot(n.clone(), i.clone(), line)?;
        // k = 1 - eta * eta * (1 - dot * dot)
        let rest = self.p.push(Expr::FNma(dot, dot, one), line)?;
        let square = self.p.push(Expr::FMul(eta, eta), line)?;
        let k = self.p.push(Expr::FNma(square, rest, one), line)?;
        let inside = self.p.push(Expr::FCompare(FloatCmp::Gt, zero, k), line)?;
        let root = self.root(k, line)?;
        let factor = self.p.push(Expr::Fma(eta, dot, root), line)?;
        let mut scaled = i.clone();
        for v in &mut scaled.idx[..i.len] {
            *v = self.p.push(Expr::FMul(eta, *v), line)?;
        }
        let mut out = self.along(scaled, n, factor, line)?;
        for v in &mut out.idx[..i.len] {
            *v = self.p.push(
                Expr::FSelect {
                    cond: inside,
                    yes: zero,
                    no: *v,
                },
                line,
            )?;
        }
        Ok(out)
    }

    /// The determinant of the matrix without the first of `columns` and one of
    /// `rows` after the other.
    fn minor(
        &mut self,
        m: &Value,
        columns: &[usize],
        rows: &[usize],
        line: usize,
    ) -> Result<usize> {
        let at = |c: usize, r: usize| m.idx[c * m.columns + r];
        if let ([c], [r]) = (columns, rows) {
            return Ok(at(*c, *r));
        }
        let mut sum = None;
        for (i, &r) in rows.iter().enumerate() {
            let others: Vec<_> = rows.iter().copied().filter(|&o| o != r).collect();
            let rest = self.minor(m, &columns[1..], &others, line)?;
            let term = self.p.push(Expr::FMul(at(columns[0], r), rest), line)?;
            sum = Some(match sum {
                None => term,
                Some(sum) if i % 2 == 1 => self.p.push(Expr::FSub(sum, term), line)?,
                Some(sum) => self.p.push(Expr::FAdd(sum, term), line)?,
            });
        }
        sum.ok_or(error(line, "empty matrix"))
    }

    fn determinant(&mut self, m: Value, line: usize) -> Result<usize> {
        let all = [0, 1, 2, 3];
        self.minor(&m, &all[..m.columns], &all[..m.columns], line)
    }

    fn inverse(&mut self, m: Value, line: usize) -> Result<Value> {
        let n = m.columns;
        let without = |k: usize| (0..n).filter(|&i| i != k).collect::<Vec<_>>();
        let mut out = m.clone();
        let zero = self.number(0.0, line)?;
        for c in 0..n {
            for r in 0..n {
                // The cofactors, with rows and columns exchanged.
                let minor = self.minor(&m, &without(r), &without(c), line)?;
                out.idx[c * n + r] = if (c + r) % 2 == 1 {
                    self.p.push(Expr::FSub(zero, minor), line)?
                } else {
                    minor
                };
            }
        }
        // Expand the determinant along the first column.
        let mut sum = None;
        for r in 0..n {
            let term = self.p.push(Expr::FMul(m.idx[r], out.idx[r * n]), line)?;
            sum = Some(match sum {
                None => term,
                Some(sum) => self.p.push(Expr::FAdd(sum, term), line)?,
            });
        }
        let scale = self.p.push(
            Expr::Reciprocal(sum.ok_or(error(line, "empty matrix"))?),
            line,
        )?;
        for v in &mut out.idx[..m.len] {
            *v = self.p.push(Expr::FMul(*v, scale), line)?;
        }
        Ok(out)
    }

    /// A number from `low` to 1 as an integer up to `most`.
    fn scale_up(&mut self, x: usize, low: f32, most: u32, line: usize) -> Result<usize> {
        let (low, high) = (self.number(low, line)?, self.number(1.0, line)?);
        let x = self.p.push(Expr::FMax(x, low), line)?;
        let x = self.p.push(Expr::FMin(x, high), line)?;
        let scale = self.number(most as f32, line)?;
        let x = self.p.push(Expr::FMul(x, scale), line)?;
        let x = self.p.push(Expr::RoundEven(x), line)?;
        let whole = Expr::FloatToInt {
            input: x,
            signed: true,
        };
        self.p.push(whole, line)
    }

    /// A number from 0 to 1 in the lowest `bits`.
    pub(super) fn pack_unorm(&mut self, x: usize, bits: u32, line: usize) -> Result<usize> {
        self.scale_up(x, 0.0, (1 << bits) - 1, line)
    }

    /// A number from -1 to 1 in the lowest `bits`.
    pub(super) fn pack_snorm(&mut self, x: usize, bits: u32, line: usize) -> Result<usize> {
        let x = self.scale_up(x, -1.0, (1 << (bits - 1)) - 1, line)?;
        let mask = self.word((1 << bits) - 1, line)?;
        self.p.push(Expr::Bitwise(Bitwise::And, x, mask), line)
    }

    /// The number from 0 to 1 that `bits` of a word from `shift` on stand for.
    pub(super) fn unpack_unorm(
        &mut self,
        word: usize,
        shift: u32,
        bits: u32,
        line: usize,
    ) -> Result<usize> {
        let shift = self.word(shift, line)?;
        let v = self
            .p
            .push(Expr::Bitwise(Bitwise::Shr, word, shift), line)?;
        let mask = self.word((1 << bits) - 1, line)?;
        let v = self.p.push(Expr::Bitwise(Bitwise::And, v, mask), line)?;
        let whole = Expr::IntegerToFloat {
            input: v,
            signed: false,
        };
        let v = self.p.push(whole, line)?;
        let scale = self.number(1.0 / ((1 << bits) - 1) as f32, line)?;
        self.p.push(Expr::FMul(v, scale), line)
    }

    /// The same for a number from -1 to 1.
    pub(super) fn unpack_snorm(
        &mut self,
        word: usize,
        shift: u32,
        bits: u32,
        line: usize,
    ) -> Result<usize> {
        let up = self.word(32 - bits - shift, line)?;
        let down = self.word(32 - bits, line)?;
        let v = self.p.push(Expr::Bitwise(Bitwise::Shl, word, up), line)?;
        let v = self.p.push(Expr::Bitwise(Bitwise::AShr, v, down), line)?;
        let v = self.p.push(
            Expr::IntegerToFloat {
                input: v,
                signed: true,
            },
            line,
        )?;
        let scale = self.number(1.0 / ((1 << (bits - 1)) - 1) as f32, line)?;
        let v = self.p.push(Expr::FMul(v, scale), line)?;
        let low = self.number(-1.0, line)?;
        self.p.push(Expr::FMax(v, low), line)
    }

    /// Moving the exponent by a multiplication leaves the rest to shifts.
    pub(super) fn pack_half(&mut self, x: usize, line: usize) -> Result<usize> {
        let size = self.p.push(Expr::FAbs(x), line)?;
        let scale = self.p.push(Expr::Literal(Type::F32, 0x0780_0000), line)?;
        let scaled = self.p.push(Expr::FMul(size, scale), line)?;
        // Round to the nearest, and to even between two.
        let shift = self.word(13, line)?;
        let one = self.word(1, line)?;
        let odd = self
            .p
            .push(Expr::Bitwise(Bitwise::Shr, scaled, shift), line)?;
        let odd = self.p.push(Expr::Bitwise(Bitwise::And, odd, one), line)?;
        let almost = self.word(0xfff, line)?;
        let up = self.p.push(Expr::IAdd(odd, almost), line)?;
        let rounded = self.p.push(Expr::IAdd(scaled, up), line)?;
        let half = self
            .p
            .push(Expr::Bitwise(Bitwise::Shr, rounded, shift), line)?;
        let infinite = self.word(0x7c00, line)?;
        let above = self
            .p
            .push(Expr::FCompare(FloatCmp::UGt, half, infinite), line)?;
        let half = self.p.push(
            Expr::FSelect {
                cond: above,
                yes: infinite,
                no: half,
            },
            line,
        )?;
        // The sign, and NaN.
        let limit = self.word(0x7f80_0000, line)?;
        let nan = self
            .p
            .push(Expr::FCompare(FloatCmp::UGt, size, limit), line)?;
        let quiet = self.word(0x7e00, line)?;
        let half = self.p.push(
            Expr::FSelect {
                cond: nan,
                yes: quiet,
                no: half,
            },
            line,
        )?;
        let sixteen = self.word(16, line)?;
        let sign = self.p.push(Expr::Bitwise(Bitwise::Shr, x, sixteen), line)?;
        let mask = self.word(0x8000, line)?;
        let sign = self.p.push(Expr::Bitwise(Bitwise::And, sign, mask), line)?;
        self.p.push(Expr::Bitwise(Bitwise::Or, half, sign), line)
    }

    pub(super) fn unpack_half(&mut self, word: usize, shift: u32, line: usize) -> Result<usize> {
        let shift = self.word(shift, line)?;
        let half = self
            .p
            .push(Expr::Bitwise(Bitwise::Shr, word, shift), line)?;
        let mask = self.word(0x7fff, line)?;
        let size = self.p.push(Expr::Bitwise(Bitwise::And, half, mask), line)?;
        let up = self.word(13, line)?;
        let bits = self.p.push(Expr::Bitwise(Bitwise::Shl, size, up), line)?;
        let scale = self.p.push(Expr::Literal(Type::F32, 0x7780_0000), line)?;
        let value = self.p.push(Expr::FMul(bits, scale), line)?;
        // Infinity and NaN keep their bits behind the largest exponent.
        let largest = self.word(0x7bff, line)?;
        let special = self
            .p
            .push(Expr::FCompare(FloatCmp::UGt, size, largest), line)?;
        let exponent = self.word(0x7f80_0000, line)?;
        let other = self
            .p
            .push(Expr::Bitwise(Bitwise::Or, bits, exponent), line)?;
        let value = self.p.push(
            Expr::FSelect {
                cond: special,
                yes: other,
                no: value,
            },
            line,
        )?;
        let bit = self.word(0x8000, line)?;
        let sign = self.p.push(Expr::Bitwise(Bitwise::And, half, bit), line)?;
        let sixteen = self.word(16, line)?;
        let sign = self
            .p
            .push(Expr::Bitwise(Bitwise::Shl, sign, sixteen), line)?;
        self.p.push(Expr::Bitwise(Bitwise::Or, value, sign), line)
    }
}

fn transposed(m: Value) -> Value {
    let rows = m.len / m.columns;
    let mut out = m.clone();
    out.columns = rows;
    for c in 0..m.columns {
        for r in 0..rows {
            out.idx[r * m.columns + c] = m.idx[c * rows + r];
        }
    }
    out
}
