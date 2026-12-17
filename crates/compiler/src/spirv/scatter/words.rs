//! Typed pointer and value checks. Only the control-flow graph proves
//! visibility; parsing a physically earlier arm cannot expose its IDs.
use super::*;
use control::Block;

impl Builder<'_, '_> {
    fn value(&mut self, id: u32, visible: u64) -> Option<(u32, u32)> {
        match self.parser.def(id)? {
            Def::Constant { ty, word, .. } => Some((ty, self.emit(Node::Literal(word))?)),
            Def::Value(ty, value) if visible & value.block != 0 => Some((ty, value.id)),
            _ => None,
        }
    }
    pub(super) fn typed(&mut self, id: u32, ty: u32, visible: u64) -> Option<u32> {
        let (t, v) = self.value(id, visible)?;
        (t == ty).then_some(v)
    }
    pub(super) fn boolean(&mut self, id: u32, visible: u64) -> Option<u32> {
        let (t, v) = self.value(id, visible)?;
        (self.parser.ty(t)? == Type::Bool).then_some(v)
    }
    fn integer(&mut self, id: u32, visible: u64) -> Option<u32> {
        let (t, v) = self.value(id, visible)?;
        matches!(self.parser.ty(t)?, Type::Int | Type::Uint).then_some(v)
    }
    pub(super) fn define(&mut self, id: u32, ty: u32, node: u32, block: u64) -> Option<()> {
        if !matches!(self.parser.ty(ty)?, Type::Bool | Type::Int | Type::Uint) {
            return None;
        }
        self.parser
            .define(id, Def::Value(ty, Value { id: node, block }))
    }
    fn pointer(&self, id: u32, visible: u64) -> Option<(u32, Address)> {
        let Def::Pointer(ty, ptr) = self.parser.def(id)? else {
            return None;
        };
        if ptr.block & visible == 0 {
            return None;
        }
        let Type::Pointer(_, element) = self.parser.ty(ty)? else {
            return None;
        };
        Some((element, ptr.address))
    }

    fn access(
        &mut self,
        ptr: u32,
        result: u32,
        base: u32,
        indices: &[u32],
        block: &Block,
    ) -> Option<()> {
        let address = match (self.parser.def(base)?, indices) {
            (Def::Global(t), [member, index]) if base == self.storage => {
                let Type::Struct([array]) = self.parser.ty(self.parser.pointer(t, STORAGE)?)?
                else {
                    return None;
                };
                let Type::Array(ty) = self.parser.ty(*array)? else {
                    return None;
                };
                let word = self.parser.integer(*index, true)?;
                if self.parser.integer(*member, false)? != 0
                    || self.parser.pointer(ptr, STORAGE)? != ty
                    || word >= MAX_BYTES / 4
                {
                    return None;
                }
                Address::Storage(word)
            }
            (Def::Global(t), [member]) if Some(base) == self.parser.push => {
                let layout = self.parser.pointer(t, PUSH)?;
                let Type::Struct(fields) = self.parser.ty(layout)? else {
                    return None;
                };
                let slot = self.parser.integer(*member, false)? as usize;
                if self.parser.pointer(ptr, PUSH)? != *fields.get(slot)? {
                    return None;
                }
                Address::Push(self.parser.field_offset(layout, slot)? / 4)
            }
            (Def::Local(t, Some(value)), [index]) if value.block & block.visible != 0 => {
                let Type::Fixed(ty, _) = self.parser.ty(self.parser.pointer(t, FUNCTION)?)? else {
                    return None;
                };
                if self.parser.pointer(ptr, FUNCTION)? != ty {
                    return None;
                }
                Address::Table {
                    index: self.integer(*index, block.visible)?,
                    array: value.id,
                }
            }
            _ => return None,
        };
        self.parser.define(
            result,
            Def::Pointer(
                ptr,
                Pointer {
                    block: block.bit,
                    address,
                },
            ),
        )
    }

    // Lower a finite expression of selected literal indices. Every
    // reachable leaf must be in range, with no speculative memory read.
    fn lookup(&mut self, words: &[u32], index: u32, depth: u8) -> Option<u32> {
        if depth > 6 {
            return None;
        }
        match self.nodes[index as usize] {
            Node::Literal(i) => {
                let value = self.parser.integer(*words.get(i as usize)?, false)?;
                self.emit(Node::Literal(value))
            }
            Node::Select(cond, x, y) => {
                let a = self.lookup(words, x, depth + 1)?;
                let b = self.lookup(words, y, depth + 1)?;
                self.select(cond, a, b)
            }
            _ => None,
        }
    }

    pub(super) fn instruction(
        &mut self,
        op: u16,
        args: &[u32],
        block: &mut Block,
        unconditional: bool,
    ) -> Option<()> {
        let visible = block.visible;
        let value = match (op, args) {
            (65, [ty, id, base, indices @ ..]) => {
                return self.access(*ty, *id, *base, indices, block);
            }
            (61, [ty, _, id]) => {
                let (t, p) = self.pointer(*id, visible)?;
                if *ty != t {
                    return None;
                }
                match p {
                    Address::Push(word) => self.emit(Node::Push(word))?,
                    Address::Storage(word) if unconditional => self.emit(Node::Read(word))?,
                    Address::Table { index, array } => {
                        let Def::Table(_, values) = self.parser.def(array)? else {
                            return None;
                        };
                        self.lookup(values, index, 0)?
                    }
                    _ => return None,
                }
            }
            (62, [dst, id]) => {
                if let Def::Local(t, None) = self.parser.def(*dst)? {
                    let Def::Table(ty, _) = self.parser.def(*id)? else {
                        return None;
                    };
                    if self.parser.pointer(t, FUNCTION)? != ty {
                        return None;
                    }
                    return self.parser.assign_local(
                        *dst,
                        Value {
                            block: block.bit,
                            id: *id,
                        },
                    );
                }
                let (ty, Address::Storage(word)) = self.pointer(*dst, visible)? else {
                    return None;
                };
                let value = self.typed(*id, ty, visible)?;
                return block.store(Store {
                    word,
                    value,
                    guard: None,
                });
            }
            (124, [ty, _, id]) if matches!(self.parser.ty(*ty)?, Type::Int | Type::Uint) => {
                self.integer(*id, visible)?
            }
            (169, [ty, _, cond, yes, no]) => {
                let c = self.boolean(*cond, visible)?;
                let a = self.typed(*yes, *ty, visible)?;
                let b = self.typed(*no, *ty, visible)?;
                self.select(c, a, b)?
            }
            (170 | 171, [ty, _, a, b]) if self.parser.ty(*ty)? == Type::Bool => {
                let x = self.integer(*a, visible)?;
                let y = self.integer(*b, visible)?;
                let equals = self.equal(x, y)?;
                if op == 170 { equals } else { self.not(equals)? }
            }
            (168, [ty, _, a]) if self.parser.ty(*ty)? == Type::Bool => {
                let v = self.boolean(*a, visible)?;
                self.not(v)?
            }
            (166 | 167, [ty, _, a, b]) if self.parser.ty(*ty)? == Type::Bool => {
                let x = self.boolean(*a, visible)?;
                let y = self.boolean(*b, visible)?;
                let bit = self.emit(Node::Literal(u32::from(op == 166)))?;
                if op == 166 {
                    self.select(x, bit, y)?
                } else {
                    self.select(x, y, bit)?
                }
            }
            _ => return None,
        };
        self.define(args[1], args[0], value, block.bit)
    }
}
