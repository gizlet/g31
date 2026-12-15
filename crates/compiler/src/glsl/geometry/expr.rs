//! Typed scalar and vector expressions. Geometry IDs are represented by
//! exact-valued floats, but retain their GLSL type through type checking.
use super::*;
use stream::select_vec;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::glsl) enum Ty {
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
pub(in crate::glsl) struct Data<W = V> {
    pub ty: Ty,
    pub v: [W; 4],
    pub number: Option<i32>,
}
impl<W: Copy> Data<W> {
    pub fn int(b: &impl Ops<W>, n: i32) -> Self {
        Self {
            ty: Ty::Int,
            v: [b.literal(n as f32); 4],
            number: Some(n),
        }
    }
    pub fn scalar(ty: Ty, value: W) -> Self {
        Self {
            ty,
            v: [value; 4],
            number: None,
        }
    }
    pub fn condition(self, line: usize) -> Result<W> {
        if self.ty != Ty::Bool {
            return Err(error(line, "expected boolean condition"));
        }
        Ok(self.v[0])
    }
}
impl Data<V> {
    pub fn merge(b: &Builder, condition: V, x: Self, y: Self) -> Self {
        Self {
            ty: x.ty,
            v: select_vec(b, condition, x.v, y.v),
            number: x.number.filter(|i| Some(*i) == y.number),
        }
    }
}

// Shared typed expression lowering. Direct geometry programs emit native
// values immediately. TCS/TES retain indices into an immutable graph that
// can be instantiated with different patch layouts and coordinates.
#[derive(Clone, Copy, Debug)]
pub(in crate::glsl) enum Alu<W> {
    Literal(f32),
    Add(W, W),
    Sub(W, W),
    Mul(W, W),
    Min(W, W),
    Max(W, W),
    Rcp(W),
    Eq(W, W, W, W),
    Gt(W, W, W, W),
    Ge(W, W, W, W),
    Remainder(W, W),
}
impl<W: Copy> Alu<W> {
    pub fn lower(self, b: &Builder, get: impl Fn(W) -> V) -> V {
        match self {
            Self::Literal(x) => b.literal(x),
            Self::Add(x, y) => b.add(get(x), get(y)),
            Self::Sub(x, y) => b.sub(get(x), get(y)),
            Self::Mul(x, y) => b.mul(get(x), get(y)),
            Self::Min(x, y) => b.min(get(x), get(y)),
            Self::Max(x, y) => b.max(get(x), get(y)),
            Self::Rcp(x) => b.rcp(get(x)),
            Self::Eq(x, y, v, f) => b.eq(get(x), get(y), get(v), get(f)),
            Self::Gt(x, y, v, f) => b.gt(get(x), get(y), get(v), get(f)),
            Self::Ge(x, y, v, f) => b.ge(get(x), get(y), get(v), get(f)),
            Self::Remainder(x, y) => stream::remainder(b, get(x), get(y)),
        }
    }
}
pub(in crate::glsl) trait Ops<W: Copy> {
    fn op(&self, op: Alu<W>) -> W;
    fn literal(&self, x: f32) -> W {
        self.op(Alu::Literal(x))
    }
    fn add(&self, x: W, y: W) -> W {
        self.op(Alu::Add(x, y))
    }
    fn sub(&self, x: W, y: W) -> W {
        self.op(Alu::Sub(x, y))
    }
    fn mul(&self, x: W, y: W) -> W {
        self.op(Alu::Mul(x, y))
    }
    fn min(&self, x: W, y: W) -> W {
        self.op(Alu::Min(x, y))
    }
    fn max(&self, x: W, y: W) -> W {
        self.op(Alu::Max(x, y))
    }
    fn rcp(&self, x: W) -> W {
        self.op(Alu::Rcp(x))
    }
    fn eq(&self, x: W, y: W, a: W, d: W) -> W {
        self.op(Alu::Eq(x, y, a, d))
    }
    fn ge(&self, x: W, y: W, a: W, d: W) -> W {
        self.op(Alu::Ge(x, y, a, d))
    }
    fn gt(&self, x: W, y: W, a: W, d: W) -> W {
        self.op(Alu::Gt(x, y, a, d))
    }
}
impl Ops<V> for Builder {
    fn op(&self, op: Alu<V>) -> V {
        op.lower(self, |v| v)
    }
}

pub(in crate::glsl) enum Access<'a, W> {
    Position(Data<W>),
    Length,
    Level(bool, u32),
    Name(&'a str),
}
pub(in crate::glsl) struct Expression<'a, 'src, W: Copy, B> {
    pub p: &'a mut Parser<'src>,
    pub b: &'a B,
    pub budget: &'a mut usize,
    pub resolve: &'a dyn Fn(Access<'src, W>, usize) -> Result<Data<W>>,
}

impl Reader<'_, '_> {
    pub fn expr(&mut self, state: &State<'_>, min: u8, depth: usize) -> Result<Data> {
        let b = self.b;
        let input = self.h.input;
        let invocations = self.h.invocations;
        let version = self.p.version;
        let stream = &self.stream;
        let load = |i| {
            b.load4(if self.tessellated {
                16 + i * 48
            } else {
                i * 16
            })
        };
        let resolve = |access: Access<'_, V>, line| {
            Ok(match access {
                Access::Name("gl_PrimitiveIDIn") => Data::scalar(Ty::Int, stream.id),
                Access::Name("gl_InvocationID") if version == 320 => {
                    Data::scalar(Ty::Int, stream.invocation)
                }
                Access::Name(name) => state
                    .vars
                    .iter()
                    .rev()
                    .find(|v| v.name == name)
                    .and_then(|v| v.data)
                    .ok_or(error(line, "undeclared or undefined geometry value"))?,
                Access::Length => Data::int(b, input as i32),
                Access::Level(..) => {
                    return Err(error(
                        line,
                        "geometry shader cannot read tessellation levels",
                    ));
                }
                Access::Position(x) => {
                    let v = if let Some(i) = x.number.filter(|i| *i >= 0 && (*i as u32) < input) {
                        load(i as u32)
                    } else if x.ty == Ty::Int
                        && version == 320
                        && x.v[0] == stream.invocation
                        && invocations <= input
                    {
                        let mut v = load(0);
                        for i in 1..invocations {
                            let next = load(i);
                            let at = b.literal(i as f32);
                            v = std::array::from_fn(|j| b.eq(x.v[0], at, next[j], v[j]));
                        }
                        v
                    } else {
                        return Err(error(line, "gl_in index is not statically in range"));
                    };
                    Data {
                        ty: Ty::Float(4),
                        v,
                        number: None,
                    }
                }
            })
        };
        Expression {
            p: &mut self.p,
            b,
            budget: &mut self.budget,
            resolve: &resolve,
        }
        .expr(min, depth)
    }
}

impl<W: Copy, B: Ops<W>> Expression<'_, '_, W, B> {
    fn step(&mut self, depth: usize) -> Result<()> {
        if depth >= 32 || *self.budget == 0 {
            return Err(error(
                self.p.current().line,
                "expression nesting or expansion limit",
            ));
        }
        *self.budget -= 1;
        Ok(())
    }
    fn builtin(&mut self, name: &str, depth: usize, line: usize) -> Result<Data<W>> {
        let b = self.b;
        self.p.expect("(")?;
        let x = self.expr(0, depth + 1)?;
        self.p.expect(",")?;
        let y = self.expr(0, depth + 1)?;
        let z = if matches!(name, "mix" | "clamp") {
            self.p.expect(",")?;
            self.expr(0, depth + 1)?
        } else {
            y
        };
        self.p.expect(")")?;
        let Ty::Float(n) = x.ty else {
            return Err(error(line, "expected floating-point argument"));
        };
        if !(y.ty == x.ty || y.ty == Ty::Float(1))
            || !(z.ty == x.ty || z.ty == Ty::Float(1))
            || name == "mix" && x.ty != y.ty
            || name == "clamp" && y.ty != z.ty
        {
            return Err(error(line, "incompatible function arguments"));
        }
        let mut out = x;
        for i in 0..n {
            let a = x.v[i];
            let d = y.v[if y.ty.width() == 1 { 0 } else { i }];
            let w = z.v[if z.ty.width() == 1 { 0 } else { i }];
            out.v[i] = match name {
                "mix" => b.add(b.mul(a, b.sub(b.literal(1.), w)), b.mul(d, w)),
                "clamp" => b.min(b.max(a, d), w),
                "min" => b.min(a, d),
                _ => b.max(a, d),
            }
        }
        Ok(out)
    }
    fn constructor(&mut self, ty: Ty, depth: usize, line: usize) -> Result<Data<W>> {
        self.p.expect("(")?;
        let mut lanes = [self.b.literal(0.); 4];
        let mut used = 0;
        loop {
            let arg = self.expr(0, depth + 1)?;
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
    pub fn expr(&mut self, min: u8, depth: usize) -> Result<Data<W>> {
        self.step(depth)?;
        let t = self.p.take()?;
        let b = self.b;
        let mut lhs = match t.text {
            "gl_in" => {
                if self.p.eat(".") {
                    self.p.expect("length")?;
                    self.p.expect("(")?;
                    self.p.expect(")")?;
                    (self.resolve)(Access::Length, t.line)?
                } else {
                    self.p.expect("[")?;
                    let index = self.expr(0, depth + 1)?;
                    for token in ["]", ".", "gl_Position"] {
                        self.p.expect(token)?;
                    }
                    (self.resolve)(Access::Position(index), t.line)?
                }
            }
            "gl_TessLevelInner" | "gl_TessLevelOuter" => {
                self.p.expect("[")?;
                let i = self.p.decimal()?;
                self.p.expect("]")?;
                (self.resolve)(Access::Level(t.text == "gl_TessLevelOuter", i), t.line)?
            }
            name @ ("clamp" | "mix" | "min" | "max") if self.p.current().text == "(" => {
                self.builtin(name, depth, t.line)?
            }
            "true" | "false" => Data::scalar(Ty::Bool, b.literal(f32::from(t.text == "true"))),
            "-" => {
                let x = self.expr(8, depth + 1)?;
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
                let x = self.expr(8, depth + 1)?.condition(t.line)?;
                Data::scalar(Ty::Bool, b.sub(b.literal(1.), x))
            }
            "(" => {
                let d = self.expr(0, depth + 1)?;
                self.p.expect(")")?;
                d
            }
            name if Ty::parse(name).is_some() => {
                self.constructor(Ty::parse(name).unwrap(), depth, t.line)?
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
            name => (self.resolve)(Access::Name(name), t.line)?,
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
            let rhs = self.expr(level + 1, depth + 1)?;
            lhs = binary(b, op.text, lhs, rhs, op.line)?;
        }
        if min == 0 && self.p.eat("?") {
            let test = lhs.condition(t.line)?;
            let yes = self.expr(0, depth + 1)?;
            self.p.expect(":")?;
            let no = self.expr(0, depth + 1)?;
            if yes.ty != no.ty {
                return Err(error(t.line, "conditional expression type mismatch"));
            }
            lhs = Data {
                ty: yes.ty,
                v: std::array::from_fn(|i| b.gt(test, b.literal(0.), yes.v[i], no.v[i])),
                number: yes.number.filter(|v| Some(*v) == no.number),
            };
        }
        Ok(lhs)
    }
}
pub(in crate::glsl) fn binary<W: Copy>(
    b: &impl Ops<W>,
    op: &str,
    x: Data<W>,
    y: Data<W>,
    line: usize,
) -> Result<Data<W>> {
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
                let z = b.op(Alu::Remainder(b.max(a, b.sub(zero, a)), d));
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
