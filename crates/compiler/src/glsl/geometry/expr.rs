//! Typed scalar and vector expressions. Geometry IDs are represented by
//! exact-valued floats, but retain their GLSL type through type checking.
use super::*;
use stream::{Quad, select_vec};
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Ty {
    Int,
    Bool,
    Float(usize),
}
impl Ty {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "int" => Self::Int,
            "bool" => Self::Bool,
            "float" => Self::Float(1),
            "vec2" => Self::Float(2),
            "vec3" => Self::Float(3),
            "vec4" => Self::Float(4),
            _ => return None,
        })
    }
    fn width(self) -> usize {
        if let Self::Float(n) = self { n } else { 1 }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Data {
    pub ty: Ty,
    pub v: Quad,
    pub number: Option<i32>,
}
impl Data {
    pub fn int(b: &Builder, n: i32) -> Self {
        Self {
            ty: Ty::Int,
            v: [b.literal(n as f32); 4],
            number: Some(n),
        }
    }
    fn scalar(ty: Ty, value: V) -> Self {
        Self {
            ty,
            v: [value; 4],
            number: None,
        }
    }
    pub fn condition(self, line: usize) -> Result<V> {
        if self.ty != Ty::Bool {
            return Err(error(line, "expected boolean condition"));
        }
        Ok(self.v[0])
    }
    pub fn merge(b: &Builder, condition: V, x: Self, y: Self) -> Self {
        Self {
            ty: x.ty,
            v: select_vec(b, condition, x.v, y.v),
            number: x.number.filter(|i| Some(*i) == y.number),
        }
    }
}
impl Reader<'_, '_> {
    fn constructor(
        &mut self,
        state: &State<'_>,
        ty: Ty,
        depth: usize,
        line: usize,
    ) -> Result<Data> {
        self.p.expect("(")?;
        let mut lanes = [self.b.literal(0.); 4];
        let mut used = 0;
        loop {
            let arg = self.expr(state, 0, depth + 1)?;
            if !matches!(ty, Ty::Float(_)) || arg.ty == Ty::Bool || used >= ty.width() {
                return Err(error(line, "invalid numeric constructor"));
            }
            let n = arg.ty.width().min(ty.width() - used);
            lanes[used..used + n].copy_from_slice(&arg.v[..n]);
            used += n;
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        if used == 1 {
            lanes = [lanes[0]; 4]
        } else if used != ty.width() {
            return Err(error(line, "too few constructor components"));
        }
        Ok(Data {
            ty,
            v: lanes,
            number: None,
        })
    }
    fn input(&mut self, state: &State<'_>, depth: usize, line: usize) -> Result<Data> {
        if self.p.eat(".") {
            self.p.expect("length")?;
            self.p.expect("(")?;
            self.p.expect(")")?;
            return Ok(Data::int(self.b, self.h.input as i32));
        }
        self.p.expect("[")?;
        let x = self.expr(state, 0, depth + 1)?;
        self.p.expect("]")?;
        self.p.expect(".")?;
        self.p.expect("gl_Position")?;
        let v = if let Some(i) = x.number.filter(|i| *i >= 0 && (*i as u32) < self.h.input) {
            self.b.load4(i as u32 * 16)
        } else if x.ty == Ty::Int
            && self.p.version == 320
            && x.v[0] == self.stream.invocation
            && self.h.invocations <= self.h.input
        {
            let mut v = self.b.load4(0);
            for i in 1..self.h.invocations {
                let next = self.b.load4(i * 16);
                let at = self.b.literal(i as f32);
                v = std::array::from_fn(|j| self.b.eq(x.v[0], at, next[j], v[j]));
            }
            v
        } else {
            return Err(error(line, "gl_in index is not statically in range"));
        };
        Ok(Data {
            ty: Ty::Float(4),
            v,
            number: None,
        })
    }
    pub fn expr(&mut self, state: &State<'_>, min: u8, depth: usize) -> Result<Data> {
        self.step(depth)?;
        let t = self.p.take()?;
        let b = self.b;
        let mut lhs = match t.text {
            "gl_in" => self.input(state, depth, t.line)?,
            "gl_PrimitiveIDIn" => Data::scalar(Ty::Int, self.stream.id),
            "gl_InvocationID" if self.p.version == 320 => {
                Data::scalar(Ty::Int, self.stream.invocation)
            }
            "true" | "false" => Data::scalar(Ty::Bool, b.literal(f32::from(t.text == "true"))),
            "-" => {
                let x = self.expr(state, 8, depth + 1)?;
                if x.ty == Ty::Bool {
                    return Err(error(t.line, "expected a number"));
                }
                Data {
                    ty: x.ty,
                    v: x.v.map(|v| b.sub(b.literal(0.), v)),
                    number: x.number.map(|n| -n),
                }
            }
            "!" => {
                let x = self.expr(state, 8, depth + 1)?.condition(t.line)?;
                Data::scalar(Ty::Bool, b.sub(b.literal(1.), x))
            }
            "(" => {
                let d = self.expr(state, 0, depth + 1)?;
                self.p.expect(")")?;
                d
            }
            name if Ty::parse(name).is_some() => {
                self.constructor(state, Ty::parse(name).unwrap(), depth, t.line)?
            }
            s if s.as_bytes()[0].is_ascii_digit() || s.starts_with('.') => {
                if s.contains(['.', 'e', 'E']) {
                    let v = s
                        .parse::<f32>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or(error(t.line, "invalid float"))?;
                    Data::scalar(Ty::Float(1), b.literal(v))
                } else {
                    let n = s
                        .parse::<i32>()
                        .ok()
                        .filter(|v| *v <= 1 << 24 && (*v == 0 || !s.starts_with('0')))
                        .ok_or(error(t.line, "integer literal out of range"))?;
                    Data::int(b, n)
                }
            }
            name => state
                .vars
                .iter()
                .rev()
                .find(|v| v.name == name)
                .and_then(|v| v.data)
                .ok_or(error(t.line, "undeclared or undefined geometry value"))?,
        };
        while self.p.eat(".") {
            let sw = self.p.take()?;
            if !matches!(lhs.ty, Ty::Float(2..=4)) || sw.text.len() > 4 {
                return Err(error(sw.line, "invalid vector swizzle"));
            }
            let set = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|s| sw.text.chars().all(|c| s.contains(c)))
                .ok_or(error(sw.line, "invalid swizzle components"))?;
            let prev = lhs;
            for (i, c) in sw.text.chars().enumerate() {
                let index = set.find(c).unwrap();
                if index >= prev.ty.width() {
                    return Err(error(sw.line, "swizzle out of bounds"));
                }
                lhs.v[i] = prev.v[index];
            }
            lhs.ty = Ty::Float(sw.text.len());
        }
        loop {
            let op = self.p.current();
            let level = match op.text {
                "||" => 1,
                "&&" => 2,
                "==" | "!=" => 3,
                "<" | ">" | "<=" | ">=" => 4,
                "+" | "-" => 5,
                "*" | "/" | "%" => 6,
                _ => break,
            };
            if level < min {
                break;
            }
            self.p.take()?;
            let rhs = self.expr(state, level + 1, depth + 1)?;
            lhs = binary(b, op.text, lhs, rhs, op.line)?;
        }
        Ok(lhs)
    }
}
pub(super) fn binary(b: &Builder, op: &str, x: Data, y: Data, line: usize) -> Result<Data> {
    let a = x.v[0];
    let d = y.v[0];
    let zero = b.literal(0.);
    let one = b.literal(1.);
    if matches!(op, "<" | ">" | ">=" | "<=" | "==" | "!=" | "&&" | "||") {
        if x.ty != y.ty || x.ty.width() != 1 {
            return Err(error(line, "incompatible scalar comparison"));
        }
        let e = match op {
            "==" => b.eq(a, d, one, zero),
            "!=" => b.eq(a, d, zero, one),
            "&&" if x.ty == Ty::Bool => b.min(a, d),
            "||" if x.ty == Ty::Bool => b.max(a, d),
            ">" if x.ty != Ty::Bool => b.gt(a, d, one, zero),
            "<" if x.ty != Ty::Bool => b.gt(d, a, one, zero),
            ">=" if x.ty != Ty::Bool => b.ge(a, d, one, zero),
            "<=" if x.ty != Ty::Bool => b.ge(d, a, one, zero),
            _ => return Err(error(line, "invalid operand types")),
        };
        return Ok(Data::scalar(Ty::Bool, e));
    }
    if x.ty == Ty::Int && y.ty == Ty::Int {
        let value = match op {
            "+" => b.add(a, d),
            "-" => b.sub(a, d),
            "*" => b.mul(a, d),
            "%" => {
                if !y.number.is_some_and(|v| v > 0) {
                    return Err(error(line, "expected positive integer modulo divisor"));
                }
                let z = stream::remainder(b, b.max(a, b.sub(zero, a)), d);
                b.ge(a, zero, z, b.sub(zero, z))
            }
            _ => return Err(error(line, "unsupported integer operation")),
        };
        let number = if let (Some(x), Some(y)) = (x.number, y.number) {
            let n = match op {
                "+" => x.checked_add(y),
                "-" => x.checked_sub(y),
                "*" => x.checked_mul(y),
                _ => x.checked_rem(y),
            };
            Some(
                n.filter(|v| v.unsigned_abs() <= 1 << 24)
                    .ok_or(error(line, "integer expression out of range"))?,
            )
        } else {
            None
        };
        return Ok(Data {
            ty: Ty::Int,
            v: [value; 4],
            number,
        });
    }
    let (Ty::Float(m), Ty::Float(n)) = (x.ty, y.ty) else {
        return Err(error(line, "expected numeric operands of matching type"));
    };
    if m != n && m != 1 && n != 1 {
        return Err(error(line, "mismatched vector dimensions"));
    }
    let mut v = [zero; 4];
    for (i, lane) in v.iter_mut().enumerate().take(m.max(n)) {
        let a = x.v[if m == 1 { 0 } else { i }];
        let d = y.v[if n == 1 { 0 } else { i }];
        *lane = match op {
            "+" => b.add(a, d),
            "-" => b.sub(a, d),
            "*" => b.mul(a, d),
            "/" => b.mul(a, b.rcp(d)),
            _ => return Err(error(line, "unknown float operation")),
        };
    }
    Ok(Data {
        ty: Ty::Float(m.max(n)),
        v,
        number: None,
    })
}
