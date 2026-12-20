//! Common typed, lane-wise lowering for straight-line compute programs.
use crate::Type::{self, F32, I32, U32};
use g31_bifrost::vector::{MAX_OPS, Op, Space};

pub(crate) type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug)]
pub(crate) struct Value {
    pub ty: Type,
    pub lanes: [usize; 4],
    pub len: usize,
}
impl Value {
    pub fn scalar(ty: Type, id: usize) -> Self {
        Self {
            ty,
            lanes: [id; 4],
            len: 1,
        }
    }
    pub fn get(self, n: usize) -> usize {
        self.lanes[if self.len == 1 { 0 } else { n }]
    }
    pub fn expect(self, ty: Type, len: usize) -> Result<Self> {
        if (self.ty, self.len) != (ty, len) {
            return Err("compute value has the wrong type or width");
        }
        Ok(self)
    }
    pub fn index(self) -> Result<usize> {
        if self.len != 1 || self.ty == F32 {
            return Err("expected scalar integer index");
        }
        Ok(self.lanes[0])
    }
    pub fn select(self, fields: &[usize]) -> Result<Self> {
        if fields.is_empty() || fields.len() > 4 || fields.iter().any(|&x| x >= self.len) {
            return Err("invalid vector component");
        }
        let mut v = Self::scalar(self.ty, self.lanes[fields[0]]);
        v.len = fields.len();
        for (dst, &i) in v.lanes.iter_mut().zip(fields) {
            *dst = self.lanes[i];
        }
        Ok(v)
    }
    pub fn construct(ty: Type, len: usize, args: &[Self]) -> Result<Self> {
        if !(1..=4).contains(&len) || args.is_empty() || args.iter().any(|v| v.ty != ty) {
            return Err("invalid constructor operands");
        }
        let mut v = Self::scalar(ty, args[0].lanes[0]);
        v.len = len;
        if args.len() == 1 && args[0].len == 1 {
            return Ok(v);
        }
        if args.iter().map(|v| v.len).sum::<usize>() != len {
            return Err("invalid constructor width");
        }
        for (out, &id) in v
            .lanes
            .iter_mut()
            .zip(args.iter().flat_map(|v| &v.lanes[..v.len]))
        {
            *out = id;
        }
        Ok(v)
    }
}

#[derive(Default)]
pub(crate) struct Builder {
    pub ops: Vec<Op>,
}
impl Builder {
    pub fn emit(&mut self, op: Op) -> Result<usize> {
        if self.ops.len() >= MAX_OPS {
            return Err("compute instruction limit");
        }
        self.ops.push(op);
        Ok(self.ops.len() - 1)
    }
    pub fn scalar(&mut self, ty: Type, op: Op) -> Result<Value> {
        Ok(Value::scalar(ty, self.emit(op)?))
    }
    pub fn invocation(&mut self, local: bool) -> Result<Value> {
        let x = self.emit(if local { Op::LocalX } else { Op::X })?;
        let y = self.emit(if local { Op::LocalY } else { Op::Y })?;
        let z = self.emit(Op::Literal(0))?;
        Ok(Value {
            ty: U32,
            lanes: [x, y, z, z],
            len: 3,
        })
    }
    pub fn load(&mut self, space: Space, index: Value) -> Result<Value> {
        let i = index.index()?;
        let mut lanes = [0; 4];
        for (n, id) in lanes.iter_mut().enumerate() {
            *id = self.emit(Op::Load(space, i, n as u8))?;
        }
        Ok(Value {
            ty: F32,
            lanes,
            len: 4,
        })
    }
    pub fn store(&mut self, space: Space, index: Value, value: Value) -> Result<()> {
        self.emit(Op::Store(
            space,
            index.index()?,
            value.expect(F32, 4)?.lanes,
        ))?;
        Ok(())
    }
    pub fn image(&mut self, coord: Value, value: Value) -> Result<()> {
        coord.expect(I32, 2)?;
        if self.ops[coord.lanes[0]] != Op::X || self.ops[coord.lanes[1]] != Op::Y {
            return Err("only global XY image coordinates are supported");
        }
        self.emit(Op::Image(value.expect(F32, 4)?.lanes))?;
        Ok(())
    }
    pub fn convert(&mut self, mut value: Value, to: Type) -> Result<Value> {
        if value.ty == to {
            return Ok(value);
        }
        match (value.ty, to) {
            (U32, F32) => {
                for id in &mut value.lanes[..value.len] {
                    *id = self.emit(Op::ToFloat(*id))?;
                }
            }
            (U32, I32) | (I32, U32) => (),
            _ => return Err("unsupported compute conversion"),
        }
        value.ty = to;
        Ok(value)
    }
    pub fn binary(&mut self, op: &str, a: Value, b: Value) -> Result<Value> {
        if a.ty != b.ty || (a.len != b.len && a.len != 1 && b.len != 1) {
            return Err("incompatible binary operands");
        }
        let mut out = Value {
            ty: a.ty,
            len: a.len.max(b.len),
            lanes: [0; 4],
        };
        for i in 0..out.len {
            let (x, y) = (a.get(i), b.get(i));
            let node = match (a.ty, op) {
                (U32 | I32, "+") => Op::Add(x, y),
                (U32 | I32, "-") => Op::Sub(x, y),
                (U32 | I32, "*") => Op::Mul(x, y),
                (U32 | I32, "^") => Op::Xor(x, y),
                (U32 | I32, "&") => Op::And(x, y),
                (U32 | I32, "|") => Op::Or(x, y),
                (U32, "%") => {
                    let Op::Literal(n @ 1..) = self.ops[y] else {
                        return Err("expected nonzero constant uint divisor");
                    };
                    Op::Rem(x, n)
                }
                (F32, "+") => Op::FAdd(x, y),
                (F32, "-") => Op::FSub(x, y),
                (F32, "*") => Op::FMul(x, y),
                (F32, "min") => Op::FMin(x, y),
                (F32, "max") => Op::FMax(x, y),
                (F32, "/") => {
                    let Op::Literal(bits) = self.ops[y] else {
                        return Err("expected constant float divisor");
                    };
                    let d = f32::from_bits(bits);
                    if !d.is_finite() || !d.recip().is_finite() {
                        return Err("invalid float divisor");
                    }
                    let reciprocal = self.emit(Op::Literal(d.recip().to_bits()))?;
                    Op::FMul(x, reciprocal)
                }
                _ => return Err("unsupported compute operator"),
            };
            out.lanes[i] = self.emit(node)?;
        }
        Ok(out)
    }
    pub fn clamp(&mut self, x: Value, min: Value, max: Value) -> Result<Value> {
        if min.len != max.len || (min.len != 1 && min.len != x.len) {
            return Err("invalid clamp bounds");
        }
        let y = self.binary("max", x, min)?;
        self.binary("min", y, max)
    }
}
