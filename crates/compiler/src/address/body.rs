//! Symbolic execution of a single straight-line block. Pointer values are
//! tagged by their push member / table slot and retain their SPIR-V type.
//! This never converts an application address into a host pointer.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Value {
    Invocations,
    X,
    Table,
    Src,
    Dst,
    Factor,
    Bias,
    Loaded,
    Product,
    Result,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    GlobalX,
    Push(Value),
    TableEntry(Value),
    Data(Value),
}

#[derive(Default)]
struct Effects {
    source: bool,
    table_src: bool,
    table_dst: bool,
    destination: bool,
}

impl Effects {
    fn table(&mut self, field: Value) -> Option<()> {
        let flag = match field {
            Value::Src => &mut self.table_src,
            Value::Dst => &mut self.table_dst,
            _ => return None,
        };
        (!std::mem::replace(flag, true)).then_some(())
    }
    fn complete(&self, op: Operation) -> bool {
        let data = op != Operation::Publish;
        let table = op != Operation::Direct;
        self.source == data
            && self.destination == data
            && self.table_src == table
            && self.table_dst == table
    }
}

impl Parser<'_> {
    fn value(&self, id: u32, expected: u32) -> Option<Value> {
        let Def::Value(ty, v) = self.def(id)? else {
            return None;
        };
        (ty == expected).then_some(v)
    }

    fn access(&self, op: Operation, base: u32, indices: &[u32], result: u32) -> Option<Place> {
        use Value::*;
        let member = self.integer(*indices.first()?, false)? as usize;
        let (class, element, place) = match (self.def(base)?, indices) {
            (Def::Global(ptr), [_]) if self.input == Some(base) && member == 0 => {
                let Type::Vector(t) = self.ty(self.pointer(ptr, INPUT)?)? else {
                    return None;
                };
                (INPUT, t, Place::GlobalX)
            }
            (Def::Global(ptr), [_]) if self.push == Some(base) => {
                let Type::Struct(fields) = self.ty(self.pointer(ptr, PUSH)?)? else {
                    return None;
                };
                let roles: &[Value] = match op {
                    Operation::Publish => &[Table, Src, Dst],
                    Operation::Direct => &[Src, Dst, Factor, Bias],
                    Operation::Indirect => &[Table, Factor, Bias],
                };
                (PUSH, *fields.get(member)?, Place::Push(*roles.get(member)?))
            }
            (Def::Value(ptr, Table), [_]) => {
                let Type::Struct(fields) = self.ty(self.pointer(ptr, PHYSICAL)?)? else {
                    return None;
                };
                (
                    PHYSICAL,
                    *fields.get(member)?,
                    Place::TableEntry(*[Src, Dst].get(member)?),
                )
            }
            (Def::Value(ptr, role @ (Src | Dst)), [_, x]) if member == 0 => {
                let Type::Struct([array]) = self.ty(self.pointer(ptr, PHYSICAL)?)? else {
                    return None;
                };
                let Type::Array(t) = self.ty(*array)? else {
                    return None;
                };
                if self.value(*x, t)? != X {
                    return None;
                }
                (PHYSICAL, t, Place::Data(role))
            }
            _ => return None,
        };
        (self.pointer(result, class)? == element).then_some(place)
    }

    fn load(
        &self,
        op: Operation,
        p: u32,
        ty: u32,
        memory: &[u32],
        effects: &mut Effects,
    ) -> Option<Value> {
        use Value::*;
        let (ptr, class, value) = match (self.def(p)?, memory) {
            (Def::Global(ptr), []) if self.input == Some(p) => (ptr, INPUT, Invocations),
            (Def::Local(ptr, Some(v)), []) => (ptr, FUNCTION, v),
            (Def::Pointer(ptr, Place::GlobalX), []) => (ptr, INPUT, X),
            (Def::Pointer(ptr, Place::Push(v)), []) => (ptr, PUSH, v),
            (Def::Pointer(ptr, Place::TableEntry(v)), [2, 8]) if op == Operation::Indirect => {
                effects.table(v)?;
                (ptr, PHYSICAL, v)
            }
            (Def::Pointer(ptr, Place::Data(Src)), [2, 4]) if !effects.source => {
                effects.source = true;
                (ptr, PHYSICAL, Loaded)
            }
            _ => return None,
        };
        (self.pointer(ptr, class)? == ty).then_some(value)
    }

    fn store(
        &mut self,
        op: Operation,
        p: u32,
        id: u32,
        memory: &[u32],
        effects: &mut Effects,
    ) -> Option<()> {
        match (self.def(p)?, memory) {
            (Def::Local(ptr, _), []) => {
                let v = self.value(id, self.pointer(ptr, FUNCTION)?)?;
                self.ids[p as usize].def = Def::Local(ptr, Some(v));
            }
            (Def::Pointer(ptr, Place::TableEntry(role)), [2, 8]) if op == Operation::Publish => {
                if self.value(id, self.pointer(ptr, PHYSICAL)?)? != role {
                    return None;
                }
                effects.table(role)?;
            }
            (Def::Pointer(ptr, Place::Data(Value::Dst)), [2, 4]) if !effects.destination => {
                if self.value(id, self.pointer(ptr, PHYSICAL)?)? != Value::Result {
                    return None;
                }
                effects.destination = true;
            }
            _ => return None,
        }
        Some(())
    }

    pub(super) fn body(&mut self, op: Operation) -> Option<()> {
        use Value::*;
        let mut effects = Effects::default();
        while self.peek()? == 59 {
            let (_, [ptr, id, FUNCTION]) = self.next()? else {
                return None;
            };
            if self.ty(self.pointer(*ptr, FUNCTION)?)? != Type::Uint {
                return None;
            }
            self.define(*id, Def::Local(*ptr, None))?;
        }
        loop {
            match self.next()? {
                (65 | 66, [ptr, id, base, indices @ ..]) => {
                    let place = self.access(op, *base, indices, *ptr)?;
                    self.define(*id, Def::Pointer(*ptr, place))?;
                }
                (61, [ty, id, p, memory @ ..]) => {
                    let v = self.load(op, *p, *ty, memory, &mut effects)?;
                    self.define(*id, Def::Value(*ty, v))?;
                }
                (62, [p, id, memory @ ..]) => self.store(op, *p, *id, memory, &mut effects)?,
                (81, [ty, id, vector, 0]) => {
                    let Def::Value(t, Invocations) = self.def(*vector)? else {
                        return None;
                    };
                    if self.ty(t)? != Type::Vector(*ty) {
                        return None;
                    }
                    self.define(*id, Def::Value(*ty, X))?;
                }
                (83, [ty, id, source]) => {
                    let v = self.value(*source, *ty)?;
                    self.define(*id, Def::Value(*ty, v))?;
                }
                (arith @ (128 | 132), [ty, id, a, b]) if self.ty(*ty)? == Type::Uint => {
                    let v = match (arith, self.value(*a, *ty)?, self.value(*b, *ty)?) {
                        (132, Loaded, Factor) | (132, Factor, Loaded) => Product,
                        (128, Product, Bias) | (128, Bias, Product) => Result,
                        _ => return None,
                    };
                    self.define(*id, Def::Value(*ty, v))?;
                }
                (253, []) => break,
                _ => return None,
            }
        }
        let (56, []) = self.next()? else {
            return None;
        };
        (self.at == self.code.len() && effects.complete(op)).then_some(())
    }
}
