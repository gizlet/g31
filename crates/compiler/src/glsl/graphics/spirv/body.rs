//! Typed vector operations in the one-block graphics profile.
use super::*;

impl Module<'_> {
    fn data(&self, id: u32) -> Option<(u32, Value)> {
        let Def::Data { ty, value, .. } = self.def(id)? else {
            return None;
        };
        Some((ty, value))
    }

    fn operand(&self, id: u32, ty: u32) -> Option<Value> {
        let (actual, value) = self.data(id)?;
        (actual == ty).then_some(value)
    }

    fn result(&mut self, id: u32, ty: u32, value: Value) -> Option<()> {
        if self.width(ty)? != value.len {
            return None;
        }
        self.define(
            id,
            Def::Data {
                ty,
                value,
                constant: false,
            },
        )
    }

    pub(super) fn construct(
        &mut self,
        ty: u32,
        id: u32,
        parts: &[u32],
        constant: bool,
    ) -> Option<()> {
        let width = self.width(ty)?;
        if width < 2 || parts.len() > width {
            return None;
        }
        let mut value = Value {
            idx: [0; 16],
            len: 0,
            columns: 1,
        };
        for &part in parts {
            let Def::Data {
                value: src,
                constant: literal,
                ..
            } = self.def(part)?
            else {
                return None;
            };
            if constant && (!literal || src.len != 1) || value.len + src.len > width {
                return None;
            }
            value.idx[value.len..value.len + src.len].copy_from_slice(&src.idx[..src.len]);
            value.len += src.len;
        }
        if value.len != width {
            return None;
        }
        self.define(
            id,
            Def::Data {
                ty,
                value,
                constant,
            },
        )
    }

    fn access(&mut self, ptr: u32, id: u32, base: u32, index: u32) -> Option<()> {
        let i = self.index(index)? as usize;
        let Ty::Pointer(class, ty) = self.ty(ptr)? else {
            return None;
        };
        let Def::Pointer { ty: source, place } = self.def(base)? else {
            return None;
        };
        let place = match (class, self.ty(ty)?, place) {
            (OUTPUT, Ty::Float(4), Place::Block(position)) if position == i => Place::Position,
            (INPUT, Ty::Float(1), Place::Input) if i < self.width(source)? => Place::Lane(i),
            _ => return None,
        };
        self.define(id, Def::Pointer { ty, place })
    }

    fn load(&mut self, ty: u32, id: u32, pointer: u32) -> Option<()> {
        let Def::Pointer { ty: pointee, place } = self.def(pointer)? else {
            return None;
        };
        if pointee != ty {
            return None;
        }
        let value = match place {
            Place::Sampler => return self.define(id, Def::SampledImage),
            Place::Draw(n) => return self.define(id, Def::Draw(n)),
            Place::Input => self.input?,
            Place::Lane(i) => Value::single(self.input?.idx[i]),
            Place::Local(v) => v?,
            Place::Output => self.output?,
            Place::Position => self.position?,
            Place::Block(_) => return None,
        };
        self.result(id, ty, value)
    }

    fn sample(&mut self, ty: u32, id: u32, image: u32, coordinates: u32) -> Option<()> {
        let (_, uv) = self.data(coordinates)?;
        let varying = self.input?;
        if self.stage != Stage::Fragment
            || self.sampled_binding.is_none()
            || self.texel.is_some()
            || !matches!(self.def(image)?, Def::SampledImage)
            || self.width(ty)? != 4
            || varying.len != 2
            || uv.len != 2
            || uv.idx[..2] != varying.idx[..2]
        {
            return None;
        }
        let mut result = Value {
            len: 4,
            idx: [0; 16],
            columns: 1,
        };
        for (i, slot) in result.idx[..4].iter_mut().enumerate() {
            *slot = self.push(Expr::Input(Type::F32, i as u8))?;
        }
        self.texel = Some(result);
        self.result(id, ty, result)
    }

    pub(super) fn valid_sampling(&self) -> bool {
        let Some(texel) = self.texel else {
            return self.sampled_binding.is_none();
        };
        let (Some(uv), Some(out)) = (self.input, self.output) else {
            return false;
        };
        // The current v7 sampler consumes the two interpolated lanes and
        // repurposes the input registers for the four sampled components.
        // Do not silently use sampled RG when a later expression needs UV.
        let mut live = [false; MAX_NODES];
        for &i in &out.idx[..out.len] {
            live[i] = true;
        }
        for (i, node) in self.nodes.iter().enumerate().rev() {
            if live[i] {
                for src in node.sources() {
                    live[src] = true;
                }
            }
        }
        texel.idx[..4].iter().any(|&i| live[i]) && !uv.idx[..2].iter().any(|&i| live[i])
    }

    fn store(&mut self, pointer: u32, id: u32) -> Option<()> {
        let Def::Pointer { ty, place } = self.def(pointer)? else {
            return None;
        };
        let value = self.operand(id, ty)?;
        match place {
            Place::Position if self.position.is_none() => self.position = Some(value),
            Place::Output if self.output.is_none() => self.output = Some(value),
            Place::Local(_) => {
                self.ids[pointer as usize].def = Def::Pointer {
                    ty,
                    place: Place::Local(Some(value)),
                }
            }
            _ => return None,
        }
        Some(())
    }

    pub(super) fn body(&mut self, op: u16, args: &[u32]) -> Option<()> {
        match (op, args) {
            (61, [ty, id, ptr]) => self.load(*ty, *id, *ptr),
            (62, [ptr, id]) => self.store(*ptr, *id),
            (65, [ptr, id, base, index]) => self.access(*ptr, *id, *base, *index),
            (79, [ty, id, a, b, lanes @ ..]) => {
                let (_, x) = self.data(*a)?;
                let (_, y) = self.data(*b)?;
                if x.len < 2 || y.len < 2 || lanes.len() < 2 || lanes.len() != self.width(*ty)? {
                    return None;
                }
                let mut result = Value {
                    idx: [0; 16],
                    len: lanes.len(),
                    columns: 1,
                };
                for (i, &lane) in lanes.iter().enumerate() {
                    let lane = lane as usize;
                    result.idx[i] = if lane < x.len {
                        x.idx[lane]
                    } else {
                        *y.idx[..y.len].get(lane - x.len)?
                    };
                }
                self.result(*id, *ty, result)
            }
            (80, [ty, id, parts @ ..]) => self.construct(*ty, *id, parts, false),
            (81, [ty, id, obj, lane]) => {
                let (_, v) = self.data(*obj)?;
                if v.len < 2 || *lane as usize >= v.len {
                    return None;
                }
                self.result(*id, *ty, Value::single(v.idx[*lane as usize]))
            }
            (83, [ty, id, obj]) => self.result(*id, *ty, self.operand(*obj, *ty)?),
            (87, [ty, id, image, uv]) => self.sample(*ty, *id, *image, *uv),
            (111, [ty, id, obj]) if self.ty(*ty)? == Ty::Float(1) => {
                let Def::Draw(n) = self.def(*obj)? else {
                    return None;
                };
                let node = self.push(Expr::Input(Type::F32, DRAW_INPUT + n))?;
                self.result(*id, *ty, Value::single(node))
            }
            (127, [ty, id, obj]) => {
                let mut v = self.operand(*obj, *ty)?;
                let neg = self.push(Expr::Literal(Type::F32, (-1.0f32).to_bits()))?;
                for i in 0..v.len {
                    v.idx[i] = self.push(Expr::FMul(v.idx[i], neg))?;
                }
                self.result(*id, *ty, v)
            }
            (129 | 131 | 133 | 142, [ty, id, a, b]) => {
                let mut x = self.operand(*a, *ty)?;
                let (rhs, y) = self.data(*b)?;
                if op == 142 {
                    if x.len < 2 || y.len != 1 {
                        return None;
                    }
                } else if rhs != *ty {
                    return None;
                }
                for i in 0..x.len {
                    let (a, b) = (x.idx[i], y.component(i));
                    x.idx[i] = self.push(match op {
                        129 => Expr::FAdd(a, b),
                        131 => Expr::FSub(a, b),
                        _ => Expr::FMul(a, b),
                    })?;
                }
                self.result(*id, *ty, x)
            }
            (12, [ty, id, set, 50, a, b, c]) if matches!(self.def(*set)?, Def::Glsl450) => {
                let mut x = self.operand(*a, *ty)?;
                let y = self.operand(*b, *ty)?;
                let z = self.operand(*c, *ty)?;
                for i in 0..x.len {
                    x.idx[i] = self.push(Expr::Fma(x.idx[i], y.idx[i], z.idx[i]))?;
                }
                self.result(*id, *ty, x)
            }
            _ => None,
        }
    }
}
