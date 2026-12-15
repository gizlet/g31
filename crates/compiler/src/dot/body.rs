use super::*;

struct Integer {
    element: u32,
    width: u32,
    count: u32,
    signed: bool,
}

impl Parser<'_> {
    fn format(&self, ty: u32) -> Option<Integer> {
        let (element, count) = match self.ty(ty)? {
            Type::Packed(t, n) => (t, n),
            Type::Vector(t) => (t, 3),
            _ => (ty, 1),
        };
        let (width, signed) = match self.ty(element)? {
            Type::Uint => (32, false),
            Type::Int => (32, true),
            Type::Unsigned(w) => (w, false),
            Type::Signed(w) => (w, true),
            _ => return None,
        };
        Some(Integer {
            element,
            width,
            count,
            signed,
        })
    }

    fn parts(&self, id: u32) -> Option<(u32, [u16; 4])> {
        let Def::Value(ty, Value::Parts(bits)) = self.def(id)? else {
            return None;
        };
        Some((ty, bits))
    }

    fn bitcast(&self, ty: u32, src: u32) -> Option<Value> {
        let Def::Value(from, value) = self.def(src)? else {
            return None;
        };
        if ty == from {
            return None;
        }
        let a = self.format(from)?;
        let b = self.format(ty)?;
        if a.width == b.width && a.count == b.count {
            return Some(value);
        }
        // glslang unpacks one uint into 2x16 or 4x8, low component first.
        if (a.width, a.count) != (32, 1) || b.width * b.count != 32 {
            return None;
        }
        let Value::Parts([word, ..]) = value else {
            return None;
        };
        let mut lanes = [0; 4];
        for i in 0..b.count {
            lanes[i as usize] = word + (i * b.width) as u16;
        }
        Some(Value::Parts(lanes))
    }

    fn composite(&self, ty: u32, operands: &[u32]) -> Option<Value> {
        let result = self.format(ty)?;
        if result.count < 2 || operands.len() != result.count as usize {
            return None;
        }
        let mut lanes = [0; 4];
        for (lane, &id) in lanes.iter_mut().zip(operands) {
            let (t, parts) = self.parts(id)?;
            if t != result.element {
                return None;
            }
            *lane = parts[0];
        }
        Some(Value::Parts(lanes))
    }

    fn extract(&self, ty: u32, base: u32, i: u32) -> Option<Value> {
        let Def::Value(t, value) = self.def(base)? else {
            return None;
        };
        let v = self.format(t)?;
        if v.element != ty || v.count < 2 || i >= v.count {
            return None;
        }
        match value {
            Value::Invocation if i == 0 => Some(Value::X),
            Value::Parts(lanes) => Some(Value::Parts([lanes[i as usize], 0, 0, 0])),
            _ => None,
        }
    }

    fn shuffle(&self, ty: u32, left: u32, right: u32, selectors: &[u32]) -> Option<Value> {
        let result = self.format(ty)?;
        let (t, a) = self.parts(left)?;
        let (u, b) = self.parts(right)?;
        let (x, y) = (self.format(t)?, self.format(u)?);
        if result.count < 2
            || x.count < 2
            || y.count < 2
            || result.count as usize != selectors.len()
            || result.element != x.element
            || result.element != y.element
        {
            return None;
        }
        let mut lanes = [0; 4];
        for (dst, &i) in lanes.iter_mut().zip(selectors) {
            *dst = if i < x.count {
                a[i as usize]
            } else if i < x.count + y.count {
                b[(i - x.count) as usize]
            } else {
                return None;
            };
        }
        Some(Value::Parts(lanes))
    }

    fn dot(&self, ty: u32, field: u8, args: &[u32], words: usize) -> Option<(Shape, bool)> {
        let [left, right, tail @ ..] = args else {
            return None;
        };
        let (t, a) = self.parts(*left)?;
        let (u, b) = self.parts(*right)?;
        let (x, y) = (self.format(t)?, self.format(u)?);
        let packed = x.count == 1;
        let unsigned = field % 3 == 1;
        let mixed = field % 3 == 2;
        // SDot and UDot require equal operand types. SUDot interprets the
        // first operand as signed and the second as unsigned. Packed scalar
        // signedness is independent of the 4x8 format operand.
        if !matches!(self.ty(ty)?, Type::Uint | Type::Int)
            || unsigned && self.ty(ty)? != Type::Uint
            || !mixed && t != u
            || x.width != y.width
            || x.count != y.count
            || !packed && (mixed || unsigned) && y.signed
        {
            return None;
        }
        let (width, components, inputs, scalar_caps) = if packed {
            if x.width != 32 {
                return None;
            }
            (8, 4, 4, 0)
        } else {
            let mask = if (x.width, x.count) == (8, 4) { 3 } else { 1 };
            let caps = match x.width {
                8 => 1,
                16 => 2,
                32 => 0,
                _ => return None,
            };
            (x.width, x.count, mask, caps)
        };
        if self.dot_inputs & inputs == 0 || self.scalar_caps != scalar_caps {
            return None;
        }
        let shape = Shape::new(width, components).ok()?;
        if shape.push_words() != words {
            return None;
        }
        let gap = ((words - 1) / 2 * 32) as u16;
        for i in 0..x.count {
            let bit = (i * x.width) as u16;
            let lhs = if bit < 32 { bit | XOR } else { bit };
            if a[i as usize] != lhs || b[i as usize] != gap + bit {
                return None;
            }
        }
        let format = if field >= 3 {
            let (acc, remaining) = tail.split_first()?;
            let (at, parts) = self.parts(*acc)?;
            if at != ty || parts[0] != gap * 2 {
                return None;
            }
            remaining
        } else {
            tail
        };
        if !matches!((packed, format), (true, [0]) | (false, [])) {
            return None;
        }
        Some((shape, packed))
    }

    pub(super) fn interpret(&mut self, local_x: u32) -> Option<Module> {
        let iface = self.interface()?;
        let (set, binding) = self.descriptor(self.storage?)?;
        let mut layout = None;
        let (mut computed, mut stored) = (0u8, 0u8);
        loop {
            match self.next()? {
                (65 | 66, [ty, id, base, indices @ ..]) => {
                    let p = self.access(&iface, *ty, *base, indices)?;
                    self.define(*id, Def::Pointer(*ty, p))?;
                }
                (61, [ty, id, from]) => self.load(*ty, *id, *from)?,
                (62, [to, src]) => match self.def(*to)? {
                    Def::Local(p, _) => self.store_local(*to, p, *src)?,
                    Def::Pointer(p, Place::Output(i)) => {
                        let ty = self.pointer(p, iface.storage_class)?;
                        if self.value(*src, ty)? != Value::Result(i) || stored & (1 << i) != 0 {
                            return None;
                        }
                        stored |= 1 << i;
                    }
                    _ => return None,
                },
                (253, []) => break,
                (op, [ty, id, operands @ ..]) => {
                    let value = match (op, operands) {
                        (198, [a, b]) if self.ty(*ty)? == Type::Uint => {
                            let pair = (self.value(*a, *ty)?, self.value(*b, *ty)?);
                            if !matches!(
                                pair,
                                (Value::X, Value::Parts([0, 0, 0, 0]))
                                    | (Value::Parts([0, 0, 0, 0]), Value::X)
                            ) {
                                return None;
                            }
                            Value::Parts([XOR, 0, 0, 0])
                        }
                        (124, [src]) => self.bitcast(*ty, *src)?,
                        (79, [a, b, selectors @ ..]) => self.shuffle(*ty, *a, *b, selectors)?,
                        (80, args) => self.composite(*ty, args)?,
                        (81, [base, i]) => self.extract(*ty, *base, *i)?,
                        (83, [v]) => self.value(*v, *ty)?,
                        (4450..=4455, args) => {
                            let field = (op - 4450) as u8;
                            let desc = self.dot(*ty, field, args, iface.words)?;
                            if computed & (1 << field) != 0
                                || layout.replace(desc).is_some_and(|prior| prior != desc)
                            {
                                return None;
                            }
                            computed |= 1 << field;
                            Value::Result(field)
                        }
                        _ => return None,
                    };
                    self.define(*id, Def::Value(*ty, value))?;
                }
                _ => return None,
            }
        }
        if (computed, stored) != (0x3f, 0x3f) {
            return None;
        }
        let (shape, packed) = layout?;
        Some(Module {
            set,
            binding,
            local_x,
            shape,
            packed,
            maintenance4: self.size_id,
        })
    }
}
