//! Inline single-use, parameterless functions. Private variables bridge
//! an entry wrapper and its callees. Function variables stay in scope.
use super::*;
impl Reader<'_> {
    pub(super) fn initial(&self, ty: u32, args: &[u32]) -> Option<Option<Data>> {
        match args {
            [] => Some(None),
            [id] => {
                let (t, v) = self.data(*id)?;
                (t == ty && matches!(v, Data::Num(_) | Data::Null)).then_some(Some(v))
            }
            _ => None,
        }
    }
    fn pointer(&self, id: u32) -> Option<(u32, u32, Ptr)> {
        if let Def::Pointer(class, t, ptr) = self.def(id)? {
            Some((class, t, ptr))
        } else {
            None
        }
    }
    fn access(&mut self, ty: u32, id: u32, base: u32, path: &[u32]) -> Option<()> {
        let (class, mut pointee, mut p) = self.pointer(base)?;
        if path.is_empty() || path.len() > 8 {
            return None;
        }
        for &step in path {
            match (p, self.ty(pointee)?) {
                (Ptr::Uniform | Ptr::Array(Space::Storage), Ty::Struct(field))
                    if self.constant(step)? == 0 =>
                {
                    pointee = field
                }
                (Ptr::Array(space), Ty::Array(t, _)) => {
                    let index = self.value(step)?;
                    index.index().ok()?;
                    p = Ptr::Element(space, index);
                    pointee = t;
                }
                _ => return None,
            }
        }
        if self.ty(ty) != Some(Ty::Ptr(class, pointee)) {
            return None;
        }
        self.define(id, Def::Pointer(class, pointee, p))
    }
    fn uniform(&mut self, ty: u32) -> Option<Data> {
        if matches!(self.ty(ty)?, Ty::Struct(_)) {
            return Some(Data::Uniform);
        }
        if self.numeric(ty)? != (F32, 4) {
            return None;
        }
        let mut v = Value {
            ty: F32,
            len: 4,
            lanes: [0; 4],
        };
        for (i, word) in v.lanes.iter_mut().enumerate() {
            *word = self.b.emit(Op::Input(i as u8)).ok()?;
        }
        Some(Data::Num(v))
    }
    fn load(&mut self, ty: u32, id: u32, addr: u32) -> Option<()> {
        let (_, t, p) = self.pointer(addr)?;
        if ty != t {
            return None;
        }
        let data = match p {
            Ptr::Var(Some(Data::Null)) => {
                let (ty, len) = self.numeric(t)?;
                let zero = self.b.emit(Op::Literal(0)).ok()?;
                Data::Num(Value {
                    ty,
                    len,
                    lanes: [zero; 4],
                })
            }
            Ptr::Var(Some(v)) => v,
            Ptr::Builtin(29) => Data::LocalIndex,
            Ptr::Builtin(b) => Data::Num(self.b.invocation(b == 27).ok()?),
            Ptr::Uniform => self.uniform(t)?,
            Ptr::Image => Data::Image,
            Ptr::Element(space, index) => Data::Num(self.b.load(space, index).ok()?),
            _ => return None,
        };
        self.define(id, Def::Data(t, data))
    }
    fn store(&mut self, addr: u32, value: u32, conditional: bool) -> Option<()> {
        let (class, t, p) = self.pointer(addr)?;
        let (ty, v) = self.data(value)?;
        if ty != t {
            return None;
        }
        match (p, v) {
            // The cooperative prologue zeroes every element before the
            // first user instruction. Repeating the same whole-array clear
            // has no effect, even in a conditional, until a lane writes.
            (Ptr::Array(Space::Shared), Data::Null) if !self.dirty => (),
            _ if conditional => return None,
            (Ptr::Var(_), Data::Num(_)) => {
                self.ids[addr as usize].def = Def::Pointer(class, t, Ptr::Var(Some(v)))
            }
            (Ptr::Element(space, index), Data::Num(value)) => {
                self.b.store(space, index, value).ok()?;
                self.dirty |= space == Space::Shared;
            }
            _ => return None,
        }
        Some(())
    }
    fn extract(&mut self, ty: u32, id: u32, src: u32, field: u32) -> Option<()> {
        let (t, data) = self.data(src)?;
        match data {
            Data::Num(v) if v.len > 1 => self.put(id, ty, v.select(&[field as usize]).ok()?),
            Data::Uniform if self.ty(t) == Some(Ty::Struct(ty)) && field == 0 => {
                let data = self.uniform(ty)?;
                self.define(id, Def::Data(ty, data))
            }
            _ => None,
        }
    }
    fn shuffle(&mut self, ty: u32, id: u32, a: u32, b: u32, lanes: &[u32]) -> Option<()> {
        let (a, b) = (self.value(a)?, self.value(b)?);
        let (t, n) = self.numeric(ty)?;
        if n < 2 || lanes.len() != n || a.ty != t || b.ty != t || a.len < 2 || b.len < 2 {
            return None;
        }
        let mut result = Value {
            ty: t,
            len: n,
            lanes: [0; 4],
        };
        for (out, &index) in result.lanes.iter_mut().zip(lanes) {
            let k = index as usize;
            *out = if k < a.len {
                a.lanes[k]
            } else {
                *b.lanes[..b.len].get(k - a.len)?
            };
        }
        self.put(id, ty, result)
    }
    fn binary(&mut self, op: u16, ty: u32, id: u32, x: u32, y: u32) -> Option<()> {
        let (a, b) = (self.value(x)?, self.value(y)?);
        let (t, n) = self.numeric(ty)?;
        let float = matches!(op, 129 | 131 | 133 | 136 | 142);
        if float != (t == F32)
            || (a.ty, a.len) != (t, n)
            || b.ty != t
            || b.len != if op == 142 { 1 } else { n }
            || op == 142 && n == 1
        {
            return None;
        }
        let token = match op {
            128 | 129 => "+",
            130 | 131 => "-",
            132 | 133 | 142 => "*",
            136 => "/",
            137 => "%",
            197 => "|",
            198 => "^",
            199 => "&",
            _ => return None,
        };
        let v = self.b.binary(token, a, b).ok()?;
        self.put(id, ty, v)
    }
    fn instruction(&mut self, op: u16, args: &[u32]) -> Option<()> {
        match (op, args) {
            (59, [ty, id, FUNCTION, init @ ..]) => {
                let Ty::Ptr(FUNCTION, t) = self.ty(*ty)? else {
                    return None;
                };
                self.numeric(t)?;
                let v = self.initial(t, init)?;
                self.define(*id, Def::Pointer(FUNCTION, t, Ptr::Var(v)))
            }
            (61, [ty, id, p]) => self.load(*ty, *id, *p),
            (62, [p, v]) => self.store(*p, *v, false),
            (65, [ty, id, p, path @ ..]) => self.access(*ty, *id, *p, path),
            (79, [ty, id, a, b, lanes @ ..]) => self.shuffle(*ty, *id, *a, *b, lanes),
            (80, [ty, id, fields @ ..]) => self.vector(*ty, *id, fields),
            (81, [ty, id, src, field]) => self.extract(*ty, *id, *src, *field),
            (99, [image, coord, value]) => {
                let (_, Data::Image) = self.data(*image)? else {
                    return None;
                };
                self.b.image(self.value(*coord)?, self.value(*value)?).ok()
            }
            (112 | 124, [ty, id, src]) => {
                let source = self.value(*src)?;
                let (target, _) = self.numeric(*ty)?;
                match (op, source.ty, target) {
                    (112, U32, F32) | (124, I32, U32) | (124, U32, I32) => (),
                    _ => return None,
                }
                let value = self.b.convert(source, target).ok()?;
                self.put(*id, *ty, value)
            }
            (128..=133 | 136 | 137 | 142 | 197..=199, [ty, id, x, y]) => {
                self.binary(op, *ty, *id, *x, *y)
            }
            (12, [ty, id, import, 43, x, a, b]) => {
                if !matches!(self.def(*import)?, Def::Import) {
                    return None;
                }
                let x = self.value(*x)?;
                let a = self.value(*a)?.expect(F32, x.len).ok()?;
                let b = self.value(*b)?.expect(F32, x.len).ok()?;
                let v = self.b.clamp(x, a, b).ok()?;
                self.put(*id, *ty, v)
            }
            (170, [ty, id, a, b]) => {
                if self.ty(*ty) != Some(Ty::Bool)
                    || self.data(*a)?.0 != self.data(*b)?.0
                    || self.numeric(self.data(*a)?.0)? != (U32, 1)
                {
                    return None;
                }
                // The predicate can only control stores proven redundant.
                // It cannot become a numeric value or guard a barrier.
                if !matches!(self.data(*a)?.1, Data::Num(_) | Data::LocalIndex)
                    || !matches!(self.data(*b)?.1, Data::Num(_) | Data::LocalIndex)
                {
                    return None;
                }
                self.define(*id, Def::Data(*ty, Data::Predicate))
            }
            (224, [exec, memory, semantics]) => {
                let scope = self.constant(*exec)?;
                let memory = self.constant(*memory)?;
                let semantics = self.constant(*semantics)?;
                // All supported barriers are unconditional and precede the
                // only externally visible store. Waiting for the whole group
                // also satisfies uniform subgroup execution dependencies.
                if !matches!(scope, 2 | 3)
                    || !matches!(memory, 1..=3)
                    || semantics & 0x108 != 0x108
                    || semantics & !0x9c8 != 0
                {
                    return None;
                }
                self.b.emit(Op::Barrier).ok()?;
                Some(())
            }
            (57, [ty, id, fun]) if self.ty(*ty) == Some(Ty::Void) => {
                self.define(*id, Def::Seen)?;
                self.call(*fun)
            }
            _ => None,
        }
    }
    fn label(&mut self, c: &mut Cursor<'_>, expected: u32) -> Option<()> {
        let (248, [id]) = c.next()? else { return None };
        if *id != expected {
            return None;
        }
        self.define(*id, Def::Seen)
    }
    // Structured selection with no live conditional side effects or phi
    // values. No arbitrary branch target, loop, call or divergent barrier.
    fn selection(&mut self, c: &mut Cursor<'_>, merge: u32) -> Option<()> {
        let (250, [condition, yes, no]) = c.next()? else {
            return None;
        };
        if !matches!(self.data(*condition)?.1, Data::Predicate) {
            return None;
        }
        for &target in [yes, no] {
            if target == merge {
                continue;
            }
            self.label(c, target)?;
            while c.peek() == Some(62) {
                let (62, [p, v]) = c.next()? else { return None };
                self.store(*p, *v, true)?;
            }
            if c.next()? != (249, &[merge][..]) {
                return None;
            }
        }
        self.label(c, merge)
    }
    pub(super) fn call(&mut self, fun: u32) -> Option<()> {
        let Def::Function(mut c) = self.def(fun)? else {
            return None;
        };
        // Mark as consumed before lowering the body. Each function is
        // visited at most once, including on malformed recursive calls.
        self.ids[fun as usize].def = Def::Seen;
        self.functions = self.functions.checked_sub(1)?;
        let previous = std::mem::replace(&mut self.scope, fun);
        let (248, [entry]) = c.next()? else {
            return None;
        };
        self.define(*entry, Def::Seen)?;
        loop {
            match c.next()? {
                (249, [target]) => self.label(&mut c, *target)?,
                (247, [merge, 0]) => self.selection(&mut c, *merge)?,
                (253, []) => {
                    let (56, []) = c.next()? else { return None };
                    break;
                }
                (op, words) => self.instruction(op, words)?,
            }
        }
        self.scope = previous;
        Some(())
    }
}
