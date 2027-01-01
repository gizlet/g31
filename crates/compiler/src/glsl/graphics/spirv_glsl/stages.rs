//! Variables between the stages, inputs of vertices and colors. The text has a variable
//! for each location. Members of a structure are variables of their own, and those that
//! share a location are parts of one vector.
use super::*;

/// What a module says about one of them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub location: u32,
    /// The first of its channels there.
    component: u32,
    pub ty: u32,
    flat: bool,
    relaxed: bool,
    /// The color of a target that it is, the first or the second one.
    index: u32,
}

/// A structure of such variables, or an array of structures.
#[derive(Clone, Copy, Debug)]
pub(super) struct Group {
    at: Piece,
    output: bool,
}

/// Locations of which several variables have a part, in both directions.
pub(super) type Shared = HashSet<(bool, u32)>;

/// What `main` does first and last with variables that the text has in another form.
#[derive(Default)]
pub(super) struct Copies {
    pub before: String,
    pub after: String,
}

impl SpvModule {
    /// How many locations a variable has.
    fn locations(&self, ty: u32) -> u32 {
        match self.types.get(&ty) {
            Some(Ty::Mat(_, columns)) => *columns,
            Some(&Ty::Array { elem, len }) => len * self.locations(elem),
            Some(Ty::Struct(members)) => members.iter().map(|&m| self.locations(m)).sum(),
            _ => 1,
        }
    }

    /// The structure in an array, or in an array of them.
    fn is_grouped(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            Some(Ty::Struct(_)) => true,
            Some(&Ty::Array { elem, .. }) => self.is_grouped(elem),
            _ => false,
        }
    }

    fn member(&self, of: Piece, k: u32) -> Option<Piece> {
        let Ty::Struct(members) = self.types.get(&of.ty)? else {
            return None;
        };
        let ty = *members.get(k as usize)?;
        let none = Decs::default();
        let d = self.dec(of.ty).unwrap_or(&none);
        // Without a number of its own a member follows the one before.
        let named = (0..=k).rev().find(|k| d.member_location.contains_key(k));
        let (from, start) = match named {
            Some(j) => (j, d.member_location[&j]),
            None => (0, of.location),
        };
        let between = &members[from as usize..k as usize];
        let between: u32 = between.iter().map(|&m| self.locations(m)).sum();
        Some(Piece {
            location: start + between,
            component: d.member_component.get(&k).copied().unwrap_or(0),
            ty,
            flat: of.flat || d.member_flat.contains(&k),
            relaxed: of.relaxed || d.member_relaxed.contains(&k),
            ..of
        })
    }

    fn element_of(&self, of: Piece, k: u32) -> Option<Piece> {
        let &Ty::Array { elem, len } = self.types.get(&of.ty)? else {
            return None;
        };
        (k < len).then(|| Piece {
            location: of.location + k * self.locations(elem),
            ty: elem,
            ..of
        })
    }

    /// The single variables of one that can have members.
    fn pieces(&self, of: Piece, out: &mut Vec<Piece>) {
        match self.types.get(&of.ty) {
            Some(Ty::Struct(members)) => {
                let parts = (0..members.len() as u32).filter_map(|k| self.member(of, k));
                parts.for_each(|part| self.pieces(part, out));
            }
            Some(&Ty::Array { len, .. }) if self.is_grouped(of.ty) => {
                let parts = (0..len).filter_map(|k| self.element_of(of, k));
                parts.for_each(|part| self.pieces(part, out));
            }
            _ => out.push(of),
        }
    }

    fn variable(&self, g: &GlobalVar) -> Piece {
        let none = Decs::default();
        let d = self.dec(g.id).unwrap_or(&none);
        Piece {
            location: d.location.unwrap_or(0),
            component: d.component.unwrap_or(0),
            ty: g.pointee,
            flat: d.flat,
            relaxed: d.relaxed,
            index: d.index.unwrap_or(0),
        }
    }

    /// Whether the stage has this variable from another one or from the application, or
    /// for them.
    fn is_exchanged(&self, g: &GlobalVar) -> bool {
        matches!(g.sc, 1 | 3)
            && self.dec(g.id).is_none_or(|d| d.builtin.is_none())
            && !self.is_per_vertex(g.pointee)
    }

    fn exchanged(&self) -> Vec<(bool, Piece)> {
        let mut all = Vec::new();
        for g in self.globals.iter().filter(|g| self.is_exchanged(g)) {
            let mut pieces = Vec::new();
            self.pieces(self.variable(g), &mut pieces);
            all.extend(pieces.into_iter().map(|piece| (g.sc == 3, piece)));
        }
        all
    }

    /// Whether a target gets two colors, for blending.
    pub(super) fn has_second_color(&self) -> bool {
        let second = |g: &GlobalVar| g.sc == 3 && self.dec(g.id).is_some_and(|d| d.index.is_some());
        self.stage == Stage::Fragment && self.globals.iter().any(second)
    }

    pub(super) fn shared_locations(&self) -> Shared {
        let parts = self.exchanged().into_iter();
        let parts = parts.filter(|(_, piece)| piece.component != 0);
        let all = parts.flat_map(|(output, piece)| {
            let locations = piece.location..piece.location + self.locations(piece.ty);
            locations.map(move |location| (output, location))
        });
        all.collect()
    }

    /// The elements of an array, also of one in arrays, with their subscripts.
    fn elements(&self, of: Piece, name: &str, out: &mut Vec<(Piece, String)>) {
        match self.types.get(&of.ty) {
            Some(&Ty::Array { len, .. }) => {
                let parts = (0..len).filter_map(|k| Some((k, self.element_of(of, k)?)));
                parts.for_each(|(k, part)| self.elements(part, &format!("{name}[{k}]"), out));
            }
            _ => out.push((of, name.into())),
        }
    }
}

impl Emitter<'_> {
    fn location_name(&self, output: bool, piece: Piece) -> String {
        let at = piece.location;
        match (self.m.stage, output, piece.index) {
            (Stage::Vertex, false, _) => format!("_a{at}"),
            (Stage::Vertex, true, _) | (_, false, _) => format!("_v{at}"),
            (_, true, 0) => format!("_o{at}"),
            (_, true, index) => format!("_o{at}_{index}"),
        }
    }

    /// Whether `main` has an array of its own for this one. No attribute is an array,
    /// and elements can share their locations with other variables.
    fn is_copied(&self, output: bool, piece: Piece) -> bool {
        let mut locations = piece.location..piece.location + self.m.locations(piece.ty);
        matches!(self.m.types.get(&piece.ty), Some(Ty::Array { .. }))
            && (self.m.stage == Stage::Vertex && !output
                || locations.any(|location| self.shared.contains(&(output, location))))
    }

    /// An expression for one of these variables.
    fn piece_name(&self, output: bool, piece: Piece) -> Result<String> {
        let name = self.location_name(output, piece);
        if self.is_copied(output, piece) {
            return Ok(format!("{name}c{}", piece.component));
        }
        if !self.shared.contains(&(output, piece.location)) {
            return Ok(name);
        }
        let start = piece.component as usize;
        let channels = start..start + self.m.vec_len(piece.ty) as usize;
        let channels = COMP_CHARS.get(channels);
        let whole = self.m.lane_type(piece.ty).is_some();
        let channels = channels.filter(|_| whole);
        let channels = channels.ok_or_else(|| error(1, "unsupported components of a location"))?;
        Ok(format!("{name}.{}", channels.iter().collect::<String>()))
    }

    /// Where a variable of this kind is.
    pub(super) fn exchanged(&self, g: &GlobalVar) -> Result<Addr> {
        let group = Group {
            at: self.m.variable(g),
            output: g.sc == 3,
        };
        self.part(group)
    }

    fn part(&self, group: Group) -> Result<Addr> {
        Ok(match self.m.is_grouped(group.at.ty) {
            true => Addr::Group(group),
            false => Addr::Expr(self.piece_name(group.output, group.at)?, group.at.ty),
        })
    }

    /// A member of a structure, or a structure in an array.
    pub(super) fn part_of(&self, group: Group, index: u32) -> Result<Addr> {
        let missing = || {
            error(
                1,
                "an index of variables between stages that is no constant",
            )
        };
        let k = self.m.const_u32(index).ok_or_else(missing)?;
        let member = self.m.member(group.at, k);
        let at = member.or_else(|| self.m.element_of(group.at, k));
        let at = at.ok_or_else(|| error(1, "no such variable between stages"))?;
        self.part(Group { at, ..group })
    }

    /// All of a structure as one value.
    pub(super) fn load_group(&mut self, group: Group) -> Result<String> {
        let count = match self.m.types.get(&group.at.ty) {
            Some(Ty::Struct(members)) => members.len() as u32,
            Some(&Ty::Array { len, .. }) => len,
            _ => return self.piece_name(group.output, group.at),
        };
        if !self.m.is_grouped(group.at.ty) {
            return self.piece_name(group.output, group.at);
        }
        let ty = self.m.glsl_type(group.at.ty, &mut self.structs)?;
        let parts = (0..count).map(|k| {
            let at = self.m.member(group.at, k);
            let at = at.or_else(|| self.m.element_of(group.at, k));
            let at = at.ok_or_else(|| error(1, "no such variable between stages"))?;
            self.load_group(Group { at, ..group })
        });
        let parts = parts.collect::<Result<Vec<_>>>()?;
        Ok(format!("{ty}({})", parts.join(", ")))
    }

    pub(super) fn store_group(&mut self, group: Group, value: &str, indent: &str) -> Result<()> {
        if !self.m.is_grouped(group.at.ty) {
            let name = self.piece_name(group.output, group.at)?;
            let _ = writeln!(self.body, "{indent}{name} = {value};");
            return Ok(());
        }
        let (count, member) = match self.m.types.get(&group.at.ty) {
            Some(Ty::Struct(members)) => (members.len() as u32, true),
            Some(&Ty::Array { len, .. }) => (len, false),
            _ => return Err(error(1, "unsupported OpStore pointer")),
        };
        let whole = self.fresh_tmp("g");
        let decl = self
            .m
            .glsl_var_decl(group.at.ty, &whole, &mut self.structs)?;
        let _ = writeln!(self.body, "{indent}{decl} = {value};");
        for k in 0..count {
            let (at, part) = match member {
                true => (self.m.member(group.at, k), format!("{whole}._m{k}")),
                false => (self.m.element_of(group.at, k), format!("{whole}[{k}]")),
            };
            let at = at.ok_or_else(|| error(1, "no such variable between stages"))?;
            self.store_group(Group { at, ..group }, &part, indent)?;
        }
        Ok(())
    }

    /// Declare all of them. Gives the location, the size and the kind of each input of a
    /// vertex, and what `main` has to do with arrays.
    #[allow(clippy::type_complexity)]
    pub(super) fn declare_exchanged(
        &mut self,
        out: &mut String,
    ) -> Result<(Vec<(u32, u8, bool)>, Copies)> {
        let mut inputs = Vec::new();
        let mut shared: BTreeMap<(bool, u32), Piece> = BTreeMap::new();
        let vertex = self.m.stage == Stage::Vertex;
        let mut copies = Copies::default();
        let mut pieces = Vec::new();
        for (output, piece) in self.m.exchanged() {
            if !self.is_copied(output, piece) {
                pieces.push((output, piece));
                continue;
            }
            let name = self.piece_name(output, piece)?;
            let decl = self.m.glsl_var_decl(piece.ty, &name, &mut self.structs)?;
            let _ = writeln!(copies.before, "    {decl};");
            let mut elements = Vec::new();
            self.m.elements(piece, &name, &mut elements);
            for (element, own) in elements {
                let other = self.piece_name(output, element)?;
                let _ = match output {
                    true => writeln!(copies.after, "    {other} = {own};"),
                    false => writeln!(copies.before, "    {own} = {other};"),
                };
                pieces.push((output, element));
            }
        }
        for (output, piece) in pieces {
            let Piece { location, ty, .. } = piece;
            if self.shared.contains(&(output, location)) {
                let all = shared.entry((output, location)).or_insert(piece);
                all.flat |= piece.flat;
                if self.m.texels(all.ty) != self.m.texels(ty) {
                    return Err(error(1, "a location with different kinds of numbers"));
                }
                continue;
            }
            if vertex && !output {
                let whole = self.m.is_int_or_ivec(ty).is_some();
                match self.m.mat_dims(ty) {
                    Some((columns, rows)) => {
                        inputs.extend((0..columns).map(|k| (location + k, rows as u8, false)));
                    }
                    None => inputs.push((location, self.m.vec_len(ty) as u8, whole)),
                }
            }
            let name = self.location_name(output, piece);
            let decl = self.m.glsl_var_decl(ty, &name, &mut self.structs)?;
            self.declare_location(out, output, piece, piece.relaxed, &decl);
        }
        for ((output, location), piece) in shared {
            let texels = self.m.texels(piece.ty);
            if vertex && !output {
                inputs.push((location, 4, texels != TexelClass::Float));
            }
            let letter = match texels {
                TexelClass::Float => "",
                TexelClass::Sint => "i",
                TexelClass::Uint => "u",
            };
            let decl = format!("{letter}vec4 {}", self.location_name(output, piece));
            self.declare_location(out, output, piece, false, &decl);
        }
        inputs.sort_by_key(|&(location, ..)| location);
        Ok((inputs, copies))
    }

    fn declare_location(
        &self,
        out: &mut String,
        output: bool,
        piece: Piece,
        relaxed: bool,
        decl: &str,
    ) {
        let fragment = self.m.stage == Stage::Fragment;
        // Integers always are. Only the other stage has to say that.
        let between = fragment != output;
        let mut numbers = piece.ty;
        while let Some(&Ty::Array { elem, .. }) = self.m.types.get(&numbers) {
            numbers = elem;
        }
        let flat = piece.flat || self.m.texels(numbers) != TexelClass::Float;
        // Only what a fragment shader reads can be stored with fewer bits.
        let coarse = relaxed && !flat && fragment && !output;
        let flat = if flat && between { "flat " } else { "" };
        let precision = if coarse { "mediump " } else { "" };
        let way = if output { "out" } else { "in" };
        let index = match self.m.has_second_color() && output {
            true => format!(", index = {}", piece.index),
            false => String::new(),
        };
        let _ = writeln!(
            out,
            "layout(location = {}{index}) {flat}{way} {precision}{decl};",
            piece.location
        );
    }
}
