use super::*;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Value {
    Global,
    X,
    Lane,
    Push(u32),
    Known(u32),
    Xor(u32),
    Shifted,
    Bit,
    Predicate,
    Ballot,
    BoolResult(usize),
    Output(usize),
    Pair([u32; 2]),
    Packed { kind: usize, words: [u32; 2] },
    Broadcast { kind: usize, first: bool },
    Wide,
}

impl Value {
    // A folded X ^ 0 has exactly the same payload as X. Keep these
    // distinct for SSBO indexing and for the broadcast source proof.
    fn payload_mask(self) -> Option<u32> {
        match self {
            Self::X => Some(0),
            Self::Xor(mask) => Some(mask),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    X,
    Push(u32),
    Word(usize),
    Mask(usize),
    LocalComponent(u32, usize),
}

#[derive(Default)]
struct Flow {
    next: usize,
    counts: [u8; 8],
    source: Option<Source>,
    dynamic_id: bool,
    xor: [Option<u32>; 5],
}
impl Flow {
    fn same_xor(&mut self, k: usize, v: u32) -> Option<()> {
        let x = self.xor.get_mut(k)?;
        if x.is_some_and(|w| w != v) {
            return None;
        }
        *x = Some(v);
        Some(())
    }
    fn finish(self, p: &Parser<'_>, i: &Interface, local_x: u32) -> Option<Module> {
        if self.next != i.shape.words() {
            return None;
        }
        let source = self.source?;
        let operation = match (i.shape, self.counts) {
            (Shape::Ballot, [1, 1, 1, 1, 1, 3, 1, 1]) => Operation::Ballot { xor: self.xor[0]? },
            (Shape::Packed, [4, 3, 0, 0, 0, 0, 0, 0]) => Operation::Packed {
                xor: [
                    self.xor[0]?,
                    self.xor[1]?,
                    self.xor[2]?,
                    self.xor[3]?,
                    self.xor[4]?,
                ],
            },
            _ => return None,
        };
        Some(Module {
            set: i.set,
            binding: i.binding,
            local_x,
            stride: operation.stride().try_into().ok()?,
            push_bytes: i.shape.push(),
            declared_push_mask: i.declared_push_mask,
            source,
            operation,
            requires: Features {
                basic: true,
                ballot: true,
                dynamic_id: self.dynamic_id,
                extended_types: i.shape == Shape::Packed,
                int8: p.scalar_caps & 1 != 0,
                int16: p.scalar_caps & 2 != 0,
                float16: p.scalar_caps & 4 != 0,
                int64: p.scalar_caps & 8 != 0,
                maintenance4: p.size_id,
            },
        })
    }
}

impl Parser<'_> {
    fn uint(&self, id: u32) -> Option<Value> {
        let Def::Value(t, v) = self.def(id)? else {
            return None;
        };
        (self.ty(t)? == Type::Uint).then_some(v)
    }
    fn literal(&self, id: u32) -> Option<u32> {
        let Def::Constant { ty, word, .. } = self.def(id)? else {
            return None;
        };
        (self.ty(ty)? == Type::Uint).then_some(word)
    }
    fn vuint(&self, ty: u32, n: u32) -> bool {
        matches!(self.ty(ty),Some(Type::Packed(t,w)) if n==w && self.ty(t)==Some(Type::Uint))
    }

    fn operand(&self, id: u32, ty: u32) -> Option<Value> {
        if self.ty(ty)? == Type::Uint
            && let Some(c) = self.literal(id)
        {
            return Some(Value::Known(c));
        }
        self.value(id, ty)
    }

    // The SPIR-V instruction class and the value's origin are separate.
    // OpSpecConstant is a constant instruction. OpCopyObject and OpLoad
    // yield SSA IDs even if we can propagate a literal through them.
    fn source(
        &self,
        id: u32,
        broadcast: bool,
        flow: &mut Flow,
        reason: &mut Option<Error>,
    ) -> Option<()> {
        let chosen = if let Some(c) = self.literal(id) {
            Source::Constant(c)
        } else {
            // VUID 06277 is for Broadcast, not BallotBitExtract. This
            // kernel also needs the latter's index to equal the former.
            if broadcast {
                if self.version() < 0x10500 {
                    *reason = Some(Error::DynamicIdBeforeSpirv15);
                    return None;
                }
                flow.dynamic_id = true;
            }
            match self.uint(id)? {
                Value::Known(word) => Source::Constant(word),
                Value::Push(0) => Source::Push { offset: 0 },
                Value::X | Value::Lane | Value::Xor(_) | Value::Shifted | Value::Bit
                    if broadcast =>
                {
                    *reason = Some(Error::NonUniformId);
                    return None;
                }
                _ => {
                    *reason = Some(Error::UnsupportedSource);
                    return None;
                }
            }
        };
        if matches!(chosen,Source::Constant(word) if word>=SIZE) {
            *reason = Some(Error::InactiveOrOutOfBoundsLane);
            return None;
        }
        if flow.source.is_some_and(|s| s != chosen) {
            *reason = Some(Error::UnsupportedSource);
            return None;
        }
        flow.source = Some(chosen);
        Some(())
    }

    fn access(&self, i: &Interface, ty: u32, root: u32, indices: &[u32]) -> Option<Place> {
        let ptr = match self.def(root)? {
            Def::Global(p) | Def::Local(p, _) => p,
            _ => return None,
        };
        let Type::Pointer(class, base) = self.ty(ptr)? else {
            return None;
        };
        if self.ty(self.pointer(ty, class)?)? != Type::Uint {
            return None;
        }
        let member = self.integer(*indices.first()?, false)? as usize;
        match (class, indices) {
            (INPUT, [_]) if self.input == Some(root) && member == 0 => Some(Place::X),
            (INPUT, [_]) if self.vuint(base, 4) && member == 0 => {
                let b = self.builtin(root)?;
                Some(Place::Mask(
                    [4416, 4420, 4419, 4417, 4418]
                        .iter()
                        .position(|&k| k == b)?,
                ))
            }
            (PUSH, [_]) => Some(Place::Push(self.field_offset(i.push, member)?)),
            (FUNCTION, [_])
                if (self.vuint(base, 4) && member < 4) || (self.vuint(base, 2) && member < 2) =>
            {
                Some(Place::LocalComponent(root, member))
            }
            (STORAGE, [_, x, f, tail @ ..]) if member == 0 && self.uint(*x)? == Value::X => {
                let field = self.integer(*f, false)? as usize;
                let Type::Struct(fields) = self.ty(i.row)? else {
                    return None;
                };
                let component = match (self.ty(*fields.get(field)?)?, tail) {
                    (Type::Uint, []) => 0,
                    (Type::Fixed(_, n), [id]) => {
                        let v = self.integer(*id, false)?;
                        if v >= n {
                            return None;
                        }
                        v as usize
                    }
                    _ => return None,
                };
                let at = self.field_offset(i.row, field)? as usize / 4 + component;
                (at < i.shape.words()).then_some(Place::Word(at))
            }
            _ => None,
        }
    }
    fn component(&self, ty: u32, v: Value, n: usize) -> Option<Value> {
        use Value::*;
        match v {
            Ballot if self.vuint(ty, 4) && n < 4 => Some(Output(3 + n)),
            Wide if self.vuint(ty, 2) && n < 2 => Some(Output(3 + n)),
            Global if n == 0 && matches!(self.ty(ty)?, Type::Vector(_)) => Some(X),
            _ => None,
        }
    }

    fn load(&mut self, ty: u32, id: u32, from: u32) -> Option<()> {
        use Value::*;
        let (p, c, v) = match self.def(from)? {
            Def::Global(p) if self.input == Some(from) => (p, INPUT, Global),
            Def::Global(p) if self.subgroup_input(from, id)? == 3 => (p, INPUT, Lane),
            Def::Local(p, Some(v)) => (p, FUNCTION, v),
            Def::Pointer(p, Place::Push(offset)) => (p, PUSH, Push(offset)),
            Def::Pointer(p, Place::X) => (p, INPUT, X),
            Def::Pointer(p, Place::Mask(k)) => (p, INPUT, Output(14 + k)),
            Def::Pointer(p, Place::LocalComponent(base, n)) => {
                let Def::Local(local, Some(value)) = self.def(base)? else {
                    return None;
                };
                (
                    p,
                    FUNCTION,
                    self.component(self.pointer(local, FUNCTION)?, value, n)?,
                )
            }
            _ => return None,
        };
        if self.pointer(p, c)? != ty {
            return None;
        }
        self.define(id, Def::Value(ty, v))
    }
    fn kind(&self, ty: u32) -> Option<usize> {
        match self.ty(ty)? {
            Type::Packed(t, 4) if self.ty(t)? == Type::Unsigned(8) => Some(0),
            Type::Packed(t, 2) if self.ty(t)? == Type::Unsigned(16) => Some(1),
            Type::Packed(t, 2) if self.ty(t)? == Type::Half => Some(2),
            Type::Unsigned(64) => Some(3),
            _ => None,
        }
    }
    fn cast(&self, ty: u32, source: u32) -> Option<Value> {
        use Value::*;
        let Def::Value(t, v) = self.def(source)? else {
            return None;
        };
        match v {
            X | Xor(_) if self.ty(t)? == Type::Uint && self.kind(ty)? < 3 => Some(Packed {
                kind: self.kind(ty)?,
                words: [v.payload_mask()?, 0],
            }),
            Pair(words) if self.vuint(t, 2) && self.kind(ty)? == 3 => {
                Some(Packed { kind: 3, words })
            }
            Broadcast {
                kind: 3,
                first: false,
            } if self.kind(t)? == 3 && self.vuint(ty, 2) => Some(Wide),
            Broadcast { kind, first }
                if self.ty(ty)? == Type::Uint && kind < 3 && self.kind(t)? == kind =>
            {
                Some(Output(if first { kind + 5 } else { kind }))
            }
            _ => None,
        }
    }

    fn collective(
        &mut self,
        op: u16,
        args: &[u32],
        i: &Interface,
        flow: &mut Flow,
        reason: &mut Option<Error>,
    ) -> Option<()> {
        use Value::*;
        let &[ty, id, scope, ref operands @ ..] = args else {
            return None;
        };
        if self.integer(scope, false)? != 3 {
            return None;
        }
        let count = &mut flow.counts[(op - 337) as usize];
        *count = count.checked_add(1)?;
        let value = match (op, operands) {
            (337, [v, _]) | (338, [v]) => {
                let first = op == 338;
                if !first {
                    self.source(operands[1], true, flow, reason)?;
                }
                match (i.shape, self.value(*v, ty)?) {
                    (Shape::Ballot, value) => {
                        flow.same_xor(0, value.payload_mask()?)?;
                        Output(if first { 2 } else { 1 })
                    }
                    (Shape::Packed, Packed { kind, words }) if kind == self.kind(ty)? => {
                        flow.same_xor(kind, words[0])?;
                        if kind == 3 {
                            flow.same_xor(4, words[1])?;
                        }
                        Broadcast { kind, first }
                    }
                    _ => return None,
                }
            }
            (339, [test])
                if self.vuint(ty, 4) && matches!(self.def(*test)?, Def::Value(_, Predicate)) =>
            {
                Ballot
            }
            (340, [vote])
                if self.ty(ty)? == Type::Bool
                    && matches!(self.def(*vote)?, Def::Value(_, Ballot)) =>
            {
                BoolResult(7)
            }
            (341, [vote, source])
                if self.ty(ty)? == Type::Bool
                    && matches!(self.def(*vote)?, Def::Value(_, Ballot)) =>
            {
                self.source(*source, false, flow, reason)?;
                BoolResult(8)
            }
            (342, [mode @ 0..=2, vote])
                if self.ty(ty)? == Type::Uint
                    && matches!(self.def(*vote)?, Def::Value(_, Ballot)) =>
            {
                Output(9 + *mode as usize)
            }
            (343 | 344, [vote])
                if self.ty(ty)? == Type::Uint
                    && matches!(self.def(*vote)?, Def::Value(_, Ballot)) =>
            {
                Output(12 + (op - 343) as usize)
            }
            _ => return None,
        };
        self.define(id, Def::Value(ty, value))
    }

    pub(super) fn interpret(
        &mut self,
        i: Interface,
        local_x: u32,
        reason: &mut Option<Error>,
    ) -> Option<Module> {
        use Value::*;
        let mut flow = Flow::default();
        loop {
            match self.next()? {
                (65 | 66, [ty, id, root, indices @ ..]) => {
                    let p = self.access(&i, *ty, *root, indices)?;
                    self.define(*id, Def::Pointer(*ty, p))?;
                }
                (61, [ty, id, from]) => self.load(*ty, *id, *from)?,
                (62, [dst, src]) => match self.def(*dst)? {
                    Def::Local(ptr, _) => {
                        let v = self.operand(*src, self.pointer(ptr, FUNCTION)?)?;
                        self.assign_local(*dst, v)?;
                    }
                    Def::Pointer(_, Place::Word(n)) if n == flow.next => {
                        let expected = if n == 0 && i.shape == Shape::Ballot {
                            Lane
                        } else {
                            Output(n)
                        };
                        if self.uint(*src)? != expected {
                            return None;
                        }
                        flow.next += 1;
                    }
                    _ => return None,
                },
                (83, [ty, id, v]) => self.define(*id, Def::Value(*ty, self.operand(*v, *ty)?))?,
                (81, [ty, id, vector, k]) if self.ty(*ty)? == Type::Uint => {
                    let Def::Value(t, v) = self.def(*vector)? else {
                        return None;
                    };
                    self.define(*id, Def::Value(*ty, self.component(t, v, *k as usize)?))?;
                }
                (80, [ty, id, lo, hi]) if self.vuint(*ty, 2) => {
                    let lo = self.uint(*lo)?.payload_mask()?;
                    let hi = self.uint(*hi)?.payload_mask()?;
                    self.define(*id, Def::Value(*ty, Pair([lo, hi])))?;
                }
                (124, [ty, id, src]) => {
                    let out = self.cast(*ty, *src)?;
                    self.define(*id, Def::Value(*ty, out))?;
                }
                (198, [ty, id, a, b]) if self.ty(*ty)? == Type::Uint => {
                    let mask = if self.uint(*a) == Some(X) {
                        self.literal(*b)?
                    } else if self.uint(*b) == Some(X) {
                        self.literal(*a)?
                    } else {
                        return None;
                    };
                    self.define(*id, Def::Value(*ty, Xor(mask)))?;
                }
                (194, [ty, id, p, lane])
                    if self.ty(*ty)? == Type::Uint
                        && self.value(*p, *ty)? == Push(4)
                        && self.value(*lane, *ty)? == Lane =>
                {
                    self.define(*id, Def::Value(*ty, Shifted))?
                }
                (199, [ty, id, bits, one])
                    if self.ty(*ty)? == Type::Uint
                        && self.value(*bits, *ty)? == Shifted
                        && self.literal(*one)? == 1 =>
                {
                    self.define(*id, Def::Value(*ty, Bit))?
                }
                (171, [ty, id, bit, zero])
                    if self.ty(*ty)? == Type::Bool
                        && self.uint(*bit)? == Bit
                        && self.literal(*zero)? == 0 =>
                {
                    self.define(*id, Def::Value(*ty, Predicate))?
                }
                (169, [ty, id, cond, t, f])
                    if self.ty(*ty)? == Type::Uint
                        && self.literal(*t)? == 1
                        && self.literal(*f)? == 0 =>
                {
                    let Def::Value(_, BoolResult(n)) = self.def(*cond)? else {
                        return None;
                    };
                    self.define(*id, Def::Value(*ty, Output(n)))?;
                }
                (op @ 337..=344, args) => self.collective(op, args, &i, &mut flow, reason)?,
                (253, []) => break,
                _ => return None,
            }
        }
        flow.finish(self, &i, local_x)
    }
}
