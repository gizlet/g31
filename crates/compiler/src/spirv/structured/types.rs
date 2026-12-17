//! Type graph and annotations. Physical pointer forward declarations
//! are restricted to the physical model. Logical Vulkan modules have one
//! storage descriptor containing a runtime array of fixed-size records.
use super::*;

impl<'a, V: Copy + Eq, P: Copy + Eq> Parser<'a, V, P> {
    pub(super) fn debug(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let text = match (op, args) {
            (3, [_, _]) => return Some(()),
            (4, text) => text,
            (330, text) if self.version() >= 0x10100 => text,
            (5, [id, text @ ..]) if *id != 0 => {
                self.ids.get_mut(*id as usize)?.named = true;
                text
            }
            (6, [id, member, text @ ..]) if *id != 0 && *member < 17 => {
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
            (71, [0]) if matches!(self.model, Model::Subgroup | Model::Ballot) && !d.relaxed => {
                d.relaxed = true
            }
            (71, [25])
                if matches!(
                    self.model,
                    Model::Subgroup | Model::Ballot | Model::Dot | Model::Workgroup
                ) && !d.non_readable =>
            {
                d.non_readable = true
            }
            (71, [1, key]) if d.spec.is_none() => d.spec = Some(*key),
            (71, [2]) if !d.block && !d.buffer_block => d.block = true,
            // BufferBlock was removed in SPIR-V 1.4. In this dialect it
            // denotes a storage buffer in the legacy Uniform class only.
            (71, [3])
                if self.model == Model::Dot
                    && self.code[1] < 0x10400
                    && !d.block
                    && !d.buffer_block =>
            {
                d.buffer_block = true
            }
            (71, [6, stride])
                if d.stride.is_none()
                    && matches!(
                        (self.model, *stride),
                        (Model::Physical | Model::Scatter, 4)
                            | (Model::Workgroup, 8)
                            | (Model::Logical, 16)
                            | (Model::Subgroup | Model::Dot, 32)
                            | (Model::Ballot, 4 | 64 | 128)
                    ) =>
            {
                d.stride = Some(*stride)
            }
            (71, [33, binding]) if self.model != Model::Physical && d.binding.is_none() => {
                d.binding = Some(*binding)
            }
            (71, [34, set]) if self.model != Model::Physical && d.set.is_none() => {
                d.set = Some(*set)
            }
            (71, [11, b @ (36 | 38 | 40 | 41)])
                if self.model == Model::Subgroup && d.builtin.is_none() =>
            {
                d.builtin = Some(*b)
            }
            (71, [11, b @ (41 | 4416..=4420)])
                if self.model == Model::Ballot && d.builtin.is_none() =>
            {
                d.builtin = Some(*b)
            }
            (71, [11, b @ (25 | 28)]) if d.builtin.is_none() => d.builtin = Some(*b),
            (71, [11, 27]) if self.model == Model::Workgroup && d.builtin.is_none() => {
                d.builtin = Some(27)
            }
            (72, [i, 35, offset]) if *i < 17 && offset.is_multiple_of(4) => {
                let encoded = std::num::NonZeroU32::new(offset.checked_add(1)?)?;
                if d.offset[*i as usize].replace(encoded).is_some() {
                    return None;
                }
            }
            (72, [0, 25])
                if matches!(
                    self.model,
                    Model::Subgroup | Model::Ballot | Model::Dot | Model::Workgroup
                ) && d.write_only == 0 =>
            {
                d.write_only = 1
            }
            (72, [i, kind @ (24 | 25)]) if *i < 4 && self.model == Model::Physical => {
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
            (21, [id, width @ (8 | 16), sign @ (0 | 1)]) if self.model == Model::Dot => {
                let mask = if *width == 8 { 1 } else { 2 };
                if self.scalar_caps & mask == 0 {
                    return None;
                }
                (
                    *id,
                    if *sign == 0 {
                        Unsigned(*width)
                    } else {
                        Signed(*width)
                    },
                )
            }
            (20, [id])
                if matches!(self.model, Model::Subgroup | Model::Ballot | Model::Scatter) =>
            {
                (*id, Bool)
            }
            (21, [id, w @ (8 | 16 | 64), 0]) if self.model == Model::Ballot => {
                let bit = match *w {
                    8 => 1,
                    16 => 2,
                    _ => 8,
                };
                if self.scalar_caps & bit == 0 {
                    return None;
                }
                (*id, Unsigned(*w))
            }
            (22, [id, 16]) if self.model == Model::Ballot && self.scalar_caps & 4 != 0 => {
                (*id, Half)
            }
            (21, [id, 32, 0]) => (*id, Uint),
            (21, [id, 32, 1]) => (*id, Int),
            (23, [id, t, 3]) if self.ty(*t)? == Uint => (*id, Vector(*t)),
            (23, [id, t, 2]) if self.model == Model::Workgroup && self.ty(*t)? == Uint => {
                (*id, Packed(*t, 2))
            }
            (23, [id, t, n @ 2..=4])
                if self.model == Model::Dot
                    && matches!(self.ty(*t)?, Uint | Int | Unsigned(8 | 16) | Signed(8 | 16)) =>
            {
                (*id, Packed(*t, *n))
            }
            (23, [id, t, n])
                if self.model == Model::Ballot
                    && matches!(
                        (self.ty(*t)?, *n),
                        (Uint, 2 | 4) | (Half | Unsigned(16), 2) | (Unsigned(8), 4)
                    ) =>
            {
                (*id, Packed(*t, *n))
            }
            (28, [id, t, len]) if self.model == Model::Ballot && self.ty(*t)? == Uint => {
                let n = self.integer(*len, false)?;
                if !matches!(n, 4 | 8 | 13) {
                    return None;
                }
                (*id, Fixed(*t, n))
            }
            (28, [id, t, len])
                if self.model == Model::Scatter && matches!(self.ty(*t)?, Uint | Int) =>
            {
                let n = self.integer(*len, false)?;
                if !(1..=64).contains(&n) {
                    return None;
                }
                (*id, Fixed(*t, n))
            }
            (28, [id, t, len]) if self.model == Model::Workgroup && self.ty(*t)? == Uint => {
                let n = self.integer(*len, true)?;
                if !(1..=64).contains(&n) {
                    return None;
                }
                (*id, Fixed(*t, n))
            }
            (29, [id, t])
                if self.model == Model::Workgroup && matches!(self.ty(*t)?, Packed(_, 2)) =>
            {
                (*id, Array(*t))
            }
            (29, [id, t]) if self.model == Model::Ballot && matches!(self.ty(*t)?, Struct(_)) => {
                (*id, Array(*t))
            }
            (29, [id, t])
                if matches!(
                    (self.model, self.ty(*t)?),
                    (Model::Physical | Model::Scatter, Uint)
                        | (Model::Logical, Struct([_, _, _, _]))
                        | (
                            Model::Subgroup | Model::Dot,
                            Struct([_, _, _, _, _, _, _, _])
                        )
                ) =>
            {
                (*id, Array(*t))
            }
            (30, [id, fields @ ..])
                if (1..=4).contains(&fields.len())
                    || self.model == Model::Scatter && (1..=16).contains(&fields.len())
                    || self.model == Model::Subgroup && fields.len() == 8
                    || self.model == Model::Dot && matches!(fields.len(), 5 | 7 | 8 | 9)
                    || self.model == Model::Ballot && fields.len() == 17 =>
            {
                for &field in fields {
                    if !matches!(
                        self.def(field)?,
                        Def::Forward
                            | Def::Type(Uint | Array(_) | Fixed(..) | Pointer(PHYSICAL, _))
                    ) {
                        return None;
                    }
                }
                (*id, Struct(fields))
            }
            (32, [id, class, t]) => {
                let element = self.ty(*t)?;
                match (*class, element) {
                    (INPUT, Uint | Vector(_)) | (FUNCTION, Uint) | (PUSH, Uint | Struct(_)) => (),
                    (FUNCTION, Int | Fixed(..)) if self.model == Model::Scatter => (),
                    (WORKGROUP, Uint | Fixed(..)) | (STORAGE, Packed(_, 2))
                        if self.model == Model::Workgroup => {}
                    (PUSH, Pointer(PHYSICAL, _))
                    | (PHYSICAL, Uint | Struct(_) | Pointer(PHYSICAL, _))
                        if self.model == Model::Physical => {}
                    (INPUT, Packed(_, 4)) | (FUNCTION, Packed(..) | Bool | Unsigned(64))
                        if self.model == Model::Ballot => {}
                    (FUNCTION, Packed(..) | Vector(_))
                        if matches!(self.model, Model::Dot | Model::Workgroup) => {}
                    (UNIFORM, Uint | Struct(_))
                        if self.model == Model::Dot && self.version() < 0x10400 => {}
                    (STORAGE, Uint | Struct(_))
                        if self.model != Model::Physical
                            && (self.version() >= 0x10300 || self.storage_class_extension) => {}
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
            (39, [id, PHYSICAL]) if self.model == Model::Physical => {
                return self.define(*id, Def::Forward);
            }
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
            (44, [ty, id, items @ ..])
                if self.model == Model::Scatter && matches!(self.ty(*ty)?, Fixed(..)) =>
            {
                let Fixed(element, n) = self.ty(*ty)? else {
                    return None;
                };
                if items.len() != n as usize {
                    return None;
                }
                for &item in items {
                    if !matches!(self.def(item)?,Def::Constant{ty:t,special:false,..} if t==element)
                    {
                        return None;
                    }
                }
                return self.define(*id, Def::Table(*ty, items));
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
                if matches!(self.model, Model::Dot | Model::Workgroup)
                    && op == 51
                    && self.builtin(*id) == Some(25)
                {
                    self.specialized_group = true;
                }
                return self.define(*id, Def::Composite(words));
            }
            (46, [ty, id])
                if self.model == Model::Workgroup && matches!(self.ty(*ty)?, Fixed(..)) =>
            {
                return self.define(*id, Def::NullArray(*ty));
            }
            // The local-size specialization feeds both the array bound and
            // the final peer index. Resolve the typed expression before
            // checking either against the effective workgroup size.
            (52, [ty, id, op, a, b]) if self.model == Model::Workgroup && self.ty(*ty)? == Uint => {
                if self.ids.get(*id as usize)?.decor.spec.is_some() {
                    return None;
                }
                let word = match (op, self.def(*a)?) {
                    (81, Def::Composite(size)) if *b == 0 => size[0],
                    (130, Def::Constant { ty: t, word, .. }) if t == *ty => {
                        let one = Def::Constant {
                            ty: *ty,
                            word: 1,
                            special: false,
                        };
                        if self.def(*b)? != one {
                            return None;
                        }
                        word.checked_sub(1)?
                    }
                    _ => return None,
                };
                return self.define(
                    *id,
                    Def::Constant {
                        ty: *ty,
                        word,
                        special: true,
                    },
                );
            }
            (59, [ptr, id, WORKGROUP, init]) if self.model == Model::Workgroup => {
                let ty = self.pointer(*ptr, WORKGROUP)?;
                if self.def(*init)? != Def::NullArray(ty) || self.shared.replace(*id).is_some() {
                    return None;
                }
                return self.define(*id, Def::Global(*ptr));
            }
            (59, [ptr, id, class]) => {
                let element = self.ty(self.pointer(*ptr, *class)?)?;
                let variable = match (*class, element) {
                    (PUSH, Struct(_))
                        if self.model != Model::Subgroup
                            && !self
                                .ids
                                .get(self.pointer(*ptr, PUSH)? as usize)?
                                .decor
                                .buffer_block =>
                    {
                        &mut self.push
                    }
                    (INPUT, Vector(_))
                        if self.model == Model::Workgroup && self.builtin(*id) == Some(27) =>
                    {
                        &mut self.local_input
                    }
                    (INPUT, Vector(_)) => &mut self.input,
                    (STORAGE | UNIFORM, Struct(_)) if self.model != Model::Physical => {
                        let block = self.ids.get(self.pointer(*ptr, *class)? as usize)?.decor;
                        if (*class == UNIFORM) != block.buffer_block {
                            return None;
                        }
                        &mut self.storage
                    }
                    (INPUT, Uint) if self.model == Model::Ballot && self.builtin(*id)? == 41 => {
                        &mut self.subgroup[3]
                    }
                    (INPUT, Packed(t, 4)) if self.model == Model::Ballot && self.ty(t)? == Uint => {
                        let b = self.builtin(*id)?;
                        let k = [4416, 4420, 4419, 4417, 4418]
                            .iter()
                            .position(|&a| a == b)?;
                        &mut self.subgroup[4 + k]
                    }
                    (INPUT, Uint) if self.model == Model::Subgroup => {
                        let builtin = self.ids.get(*id as usize)?.decor.builtin?;
                        let field = [36, 38, 40, 41].iter().position(|&n| n == builtin)?;
                        &mut self.subgroup[field]
                    }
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
        if !matches!(ty, Struct(_) | Array(_) | Fixed(..))
            && self.ids.iter().any(|v| v.def == Def::Type(ty))
        {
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
                Def::Global(_) if self.local_input == Some(index as u32) => {
                    if d.builtin.take() != Some(27) {
                        return None;
                    }
                }
                Def::Global(_) if self.subgroup.contains(&Some(index as u32)) => {
                    d.builtin.take()?;
                    d.relaxed = false;
                }
                Def::Global(_) if self.storage == Some(index as u32) => {
                    if matches!(
                        self.model,
                        Model::Subgroup | Model::Ballot | Model::Dot | Model::Workgroup
                    ) {
                        if !d.non_readable {
                            return None;
                        }
                        d.non_readable = false;
                    }
                    d.set.take()?;
                    d.binding.take()?;
                }
                Def::Constant { special: true, .. } => d.spec = None,
                Def::Composite(size) if d.builtin == Some(25) => {
                    if group || size != local {
                        return None;
                    }
                    group = true;
                    d.builtin = None;
                }
                Def::Type(Type::Array(_)) if d.stride.is_some() => d.stride = None,
                Def::Type(Type::Fixed(..))
                    if matches!(self.model, Model::Workgroup | Model::Scatter)
                        && d.stride.is_none() => {}
                Def::Type(Type::Fixed(..)) if d.stride == Some(4) => d.stride = None,
                Def::Type(Type::Fixed(..)) => return None,
                Def::Type(Type::Array(_)) => return None,
                Def::Type(Type::Struct(fields)) => {
                    let nested = matches!(
                        (self.model, fields.len()),
                        (Model::Logical, 4) | (Model::Subgroup | Model::Dot, 8)
                    ) || self.model == Model::Ballot
                        && (fields.len() == 17 || matches!(self.ty(fields[0])?, Type::Fixed(..)));
                    if (d.block || d.buffer_block) == nested {
                        return None;
                    }
                    d.block = false;
                    d.buffer_block = false;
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

    // glslang marks some built-in inputs and their loads as relaxed
    // precision. Consume that decoration only for the typed field load,
    // never for GlobalInvocationId or a computed storage index.
    pub(crate) fn subgroup_input(&mut self, variable: u32, result: u32) -> Option<usize> {
        let field = self.subgroup.iter().position(|v| *v == Some(variable))?;
        self.ids.get_mut(result as usize)?.decor.relaxed = false;
        Some(field)
    }

    pub(crate) fn block(&self, ty: u32, layout: &[u32], read: u8, write: u8) -> Option<&'a [u32]> {
        let Type::Struct(fields) = self.ty(ty)? else {
            return None;
        };
        let d = self.ids.get(ty as usize)?.decor;
        if d.read_only != u32::from(read)
            || d.write_only != u32::from(write)
            || fields.len() != layout.len()
            || layout
                .iter()
                .enumerate()
                .any(|(i, &n)| self.field_offset(ty, i) != Some(n))
        {
            return None;
        }
        Some(fields)
    }
}
