//! Type graph, annotations and memory layout for address-bearing records.
use super::*;

impl<'a> Parser<'a> {
    pub(super) fn debug(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let text = match (op, args) {
            (3, [_, _]) => return Some(()),
            (4 | 330, text) => text,
            (5, [id, text @ ..]) if *id != 0 => {
                self.ids.get_mut(*id as usize)?.named = true;
                text
            }
            (6, [id, member, text @ ..]) if *id != 0 && *member < 4 => {
                self.ids.get_mut(*id as usize)?.members |= 1 << member;
                text
            }
            _ => return None,
        };
        let mut data = reserve(text.len() * 4).ok()?;
        data.extend(text.iter().flat_map(|w| w.to_le_bytes()));
        let end = data.iter().position(|&b| b == 0)?;
        if data.len() - end > 4 || data[end..].iter().any(|&b| b != 0) {
            return None;
        }
        std::str::from_utf8(&data[..end]).ok()?;
        Some(())
    }

    pub(super) fn decorate(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let (&id, tail) = args.split_first()?;
        if id == 0 {
            return None;
        }
        let d = &mut self.ids.get_mut(id as usize)?.decor;
        match (op, tail) {
            (71, [1, key]) if d.spec.is_none() => d.spec = Some(*key),
            (71, [2]) if !d.block => d.block = true,
            (71, [6, 4]) if !d.stride => d.stride = true,
            (71, [11, b @ (25 | 28)]) if d.builtin.is_none() => d.builtin = Some(*b),
            (72, [i, 35, offset]) if *i < 4 && offset.is_multiple_of(4) => {
                if d.offset[*i as usize].replace(*offset).is_some() {
                    return None;
                }
            }
            (72, [i, kind @ (24 | 25)]) if *i < 4 => {
                let bit = 1 << i;
                if (d.read_only | d.write_only) & bit != 0 {
                    return None;
                }
                if *kind == 24 {
                    d.read_only |= bit;
                } else {
                    d.write_only |= bit;
                }
            }
            _ => return None,
        }
        Some(())
    }

    pub(super) fn declare(&mut self, op: u16, args: &'a [u32], specs: &[[u32; 2]]) -> Option<()> {
        use Type::*;
        let (id, ty) = match (op, args) {
            (19, [id]) => (*id, Void),
            (21, [id, 32, 0]) => (*id, Uint),
            (21, [id, 32, 1]) => (*id, Int),
            (23, [id, t, 3]) if self.ty(*t)? == Uint => (*id, Vector(*t)),
            (29, [id, t]) if self.ty(*t)? == Uint => (*id, Array(*t)),
            (30, [id, fields @ ..]) if (1..=4).contains(&fields.len()) => {
                for &field in fields {
                    if !matches!(
                        self.def(field)?,
                        Def::Forward | Def::Type(Uint | Array(_) | Pointer(PHYSICAL, _))
                    ) {
                        return None;
                    }
                }
                (*id, Struct(fields))
            }
            (32, [id, class, t]) => {
                let element = self.ty(*t)?;
                match (*class, element) {
                    (INPUT, Uint | Vector(_))
                    | (FUNCTION, Uint)
                    | (PUSH | PHYSICAL, Uint | Struct(_) | Pointer(PHYSICAL, _)) => (),
                    _ => return None,
                }
                if self.def(*id) == Some(Def::Forward) {
                    if *class != PHYSICAL || !matches!(element, Struct(_)) {
                        return None;
                    }
                    self.ids[*id as usize].def = Def::Type(Pointer(*class, *t));
                    return Some(());
                }
                (*id, Pointer(*class, *t))
            }
            (33, [id, ret]) if self.ty(*ret)? == Void => (*id, Signature),
            (39, [id, PHYSICAL]) => return self.define(*id, Def::Forward),
            (43 | 50, [ty, id, default]) if matches!(self.ty(*ty)?, Uint | Int) => {
                let special = op == 50;
                let mut word = *default;
                if special
                    && let Some(key) = self.ids.get(*id as usize)?.decor.spec
                    && let Some(pair) = specs.iter().find(|s| s[0] == key)
                {
                    word = pair[1];
                }
                return self.define(
                    *id,
                    Def::Constant {
                        ty: *ty,
                        word,
                        special,
                    },
                );
            }
            (44 | 51, [ty, id, x, y, z]) => {
                let Vector(t) = self.ty(*ty)? else {
                    return None;
                };
                let mut words = [0; 3];
                for (dst, &part) in words.iter_mut().zip([x, y, z]) {
                    let Def::Constant { ty, word, special } = self.def(part)? else {
                        return None;
                    };
                    if ty != t || op == 44 && special {
                        return None;
                    }
                    *dst = word;
                }
                return self.define(*id, Def::Composite(words));
            }
            (59, [ptr, id, class]) => {
                let element = self.ty(self.pointer(*ptr, *class)?)?;
                let variable = match (*class, element) {
                    (PUSH, Struct(_)) => &mut self.push,
                    (INPUT, Vector(_)) => &mut self.input,
                    _ => return None,
                };
                if variable.replace(*id).is_some() {
                    return None;
                }
                return self.define(*id, Def::Global(*ptr));
            }
            _ => return None,
        };
        // Only aggregates may be redeclared with identical structure.
        if !matches!(ty, Struct(_) | Array(_)) && self.ids.iter().any(|v| v.def == Def::Type(ty)) {
            return None;
        }
        self.define(id, Def::Type(ty))
    }

    pub(super) fn metadata(&self, local: [u32; 3]) -> Option<()> {
        let mut group = false;
        for (index, record) in self.ids.iter().enumerate() {
            let mut d = record.decor;
            let mut named_members = record.members;
            match record.def {
                Def::Forward => return None,
                Def::Empty if record.named => return None,
                Def::Global(_) if self.input == Some(index as u32) => {
                    if d.builtin.take() != Some(28) {
                        return None;
                    }
                }
                Def::Constant { special: true, .. } => d.spec = None,
                Def::Composite(size) if d.builtin == Some(25) => {
                    if group || size != local {
                        return None;
                    }
                    group = true;
                    d.builtin = None;
                }
                Def::Type(Type::Array(_)) if d.stride => d.stride = false,
                Def::Type(Type::Array(_)) => return None,
                Def::Type(Type::Struct(fields)) => {
                    if !d.block {
                        return None;
                    }
                    d.block = false;
                    for i in 0..fields.len() {
                        d.offset[i].take()?;
                        d.read_only &= !(1 << i);
                        d.write_only &= !(1 << i);
                        named_members &= !(1 << i);
                    }
                }
                _ => (),
            }
            if d != Decoration::default() || named_members != 0 {
                return None;
            }
        }
        Some(())
    }

    fn block(&self, ty: u32, layout: &[u32], read: u8, write: u8) -> Option<&'a [u32]> {
        let Type::Struct(fields) = self.ty(ty)? else {
            return None;
        };
        let d = self.ids.get(ty as usize)?.decor;
        if d.read_only != read
            || d.write_only != write
            || fields.len() != layout.len()
            || layout
                .iter()
                .enumerate()
                .any(|(i, &n)| d.offset[i] != Some(n))
        {
            return None;
        }
        Some(fields)
    }
    // Dereference only these two finite shapes. Unsupported recursive
    // physical pointer graphs cannot trigger recursion or bypass a check.
    fn data(&self, pointer: u32, source: bool) -> Option<()> {
        let ty = self.pointer(pointer, PHYSICAL)?;
        let [field] = self.block(ty, &[0], u8::from(source), u8::from(!source))? else {
            return None;
        };
        matches!(self.ty(*field)?, Type::Array(_)).then_some(())
    }
    fn table(&self, pointer: u32, publish: bool) -> Option<(u32, u32)> {
        let ty = self.pointer(pointer, PHYSICAL)?;
        let [src, dst] = self.block(
            ty,
            &[0, 8],
            if publish { 0 } else { 3 },
            if publish { 3 } else { 0 },
        )?
        else {
            return None;
        };
        self.data(*src, true)?;
        self.data(*dst, false)?;
        Some((*src, *dst))
    }
    pub(super) fn layout(&self, interfaces: &[u32]) -> Option<Operation> {
        let push = self.push?;
        let Def::Global(ptr) = self.def(push)? else {
            return None;
        };
        let ty = self.pointer(ptr, PUSH)?;
        let expected = [self.input, (self.code[1] >= 0x10400).then_some(push)];
        if interfaces.len() != expected.iter().flatten().count()
            || !expected.iter().flatten().all(|id| interfaces.contains(id))
        {
            return None;
        }
        if self.input.is_none() {
            let [table, src, dst] = self.block(ty, &[0, 8, 16], 0, 0)? else {
                return None;
            };
            if self.table(*table, true)? != (*src, *dst) {
                return None;
            }
            Some(Operation::Publish)
        } else {
            if let Some([src, dst, factor, bias]) = self.block(ty, &[0, 8, 16, 20], 0, 0) {
                self.data(*src, true)?;
                self.data(*dst, false)?;
                if self.ty(*factor)? == Type::Uint && self.ty(*bias)? == Type::Uint {
                    return Some(Operation::Direct);
                }
            }
            let [table, factor, bias] = self.block(ty, &[0, 8, 12], 0, 0)? else {
                return None;
            };
            self.table(*table, false)?;
            (self.ty(*factor)? == Type::Uint && self.ty(*bias)? == Type::Uint)
                .then_some(Operation::Indirect)
        }
    }
}
