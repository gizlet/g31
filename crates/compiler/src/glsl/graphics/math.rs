//! Component-wise floating-point builtins lowered to explicit FP32 SSA.
//! Values contain node IDs. Reassigning a local cannot change earlier uses.
use super::*;
mod trig;

pub(super) fn builtin(name: &str) -> bool {
    matches!(
        name,
        "floor"
            | "fract"
            | "inversesqrt"
            | "sqrt"
            | "length"
            | "normalize"
            | "dot"
            | "min"
            | "max"
            | "mod"
            | "pow"
            | "sin"
            | "cos"
            | "mix"
            | "clamp"
            | "smoothstep"
    )
}

impl Reader<'_> {
    pub(super) fn assign_local(&mut self, locals: &[bool; MAX_NAMES]) -> Result<bool> {
        let token = self.p.current();
        let Some(index) = self
            .names
            .iter()
            .position(|(name, _)| *name == token.text)
            .filter(|&index| locals[index])
        else {
            return Ok(false);
        };
        let lhs = self.names[index].1;
        self.p.take()?;
        let op = self.p.take()?;
        if !matches!(op.text, "=" | "+=" | "-=" | "*=" | "/=") || lhs.columns != 1 {
            return Err(error(
                op.line,
                "expected a scalar or vector local assignment",
            ));
        }
        let rhs = self.expr(0, 0)?;
        let rhs = self.float_operand(rhs, op.line)?;
        if rhs.columns != 1 || (lhs.len != rhs.len && (op.text == "=" || rhs.len != 1)) {
            return Err(error(op.line, "local assignment widths differ"));
        }
        let mut next = lhs;
        for i in 0..lhs.len {
            let (a, b) = (lhs.idx[i], rhs.component(i));
            next.idx[i] = match op.text {
                "=" => b,
                "+=" => self.p.push(Expr::FAdd(a, b), op.line)?,
                "-=" => self.p.push(Expr::FSub(a, b), op.line)?,
                "*=" => self.p.push(Expr::FMul(a, b), op.line)?,
                _ => self.divide(a, b, op.line)?,
            };
        }
        self.names[index].1 = next;
        Ok(true)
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

    fn dot(&mut self, x: Value, y: Value, line: usize) -> Result<usize> {
        let mut sum = None;
        for i in 0..x.len {
            let product = self.p.push(Expr::FMul(x.idx[i], y.idx[i]), line)?;
            sum = Some(match sum {
                None => product,
                Some(n) => self.p.push(Expr::FAdd(n, product), line)?,
            })
        }
        sum.ok_or(error(line, "expected a nonempty vector"))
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
            if matches!(name, "sin" | "cos") {
                *v = self.trig(*v, name == "cos", line)?;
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
        // A reciprocal rounded below an integer quotient can jump an
        // entire period at floor(). Restrict divisors to exact scales.
        let Expr::Literal(Type::F32, bits) = self.p.nodes[y] else {
            return Err(error(line, "mod requires a power-of-two literal divisor"));
        };
        let scale = f32::from_bits(bits);
        if !scale.is_normal() || !scale.recip().is_normal() || bits & 0x7fffff != 0 {
            return Err(error(line, "mod requires a normal power-of-two scale"));
        }
        let inv = self.literal(scale.recip(), line)?;
        let scaled = self.p.push(Expr::FMul(x, inv), line)?;
        let floor = self.p.push(Expr::Floor(scaled), line)?;
        let period = self.p.push(Expr::FMul(y, floor), line)?;
        self.p.push(Expr::FSub(x, period), line)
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

    pub(super) fn math_call(&mut self, name: &str, depth: usize, line: usize) -> Result<Value> {
        if self.declares(name) {
            return Err(error(line, "called a variable as a function"));
        }
        self.p.expect("(")?;
        let arity = match name {
            "min" | "max" | "mod" | "dot" | "pow" => 2,
            "mix" | "clamp" | "smoothstep" => 3,
            _ => 1,
        };
        let mut args = [Value::floats(0, 1); 3];
        for (i, arg) in args.iter_mut().take(arity).enumerate() {
            if i != 0 {
                self.p.expect(",")?;
            }
            *arg = self.expr(0, depth + 1)?;
            if arg.columns != 1 || arg.class != Class::Float || !(1..=4).contains(&arg.len) {
                return Err(error(line, "expected floating-point scalar or vector"));
            }
        }
        self.p.expect(")")?;
        let [a, b, c] = args;
        if arity == 1 {
            return self.unary(name, a, line);
        }
        let ok = match name {
            "dot" | "pow" => a.len == b.len,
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
        let mut result = if name == "smoothstep" { c } else { a };
        for i in 0..result.len {
            let (x, y) = (a.component(i), b.component(i));
            result.idx[i] = match name {
                "min" => self.p.push(Expr::FMin(x, y), line)?,
                "max" => self.p.push(Expr::FMax(x, y), line)?,
                "mod" => self.modulo(x, y, line)?,
                "pow" => self.integer_power(x, y, line)?,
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
