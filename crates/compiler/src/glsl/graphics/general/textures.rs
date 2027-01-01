//! Texture lookups. Every language version has its own names for the same few
//! operations, and a sampler is a value that holds the number of its unit.
use super::*;
use lookups::{ArrayLod, LookupKind, Task};

/// What a function does besides `texture(sampler, position)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    /// The last coordinate divides the others.
    project: bool,
    level: Level,
    offset: bool,
    /// The component of a gather comes later, and a level has two forms.
    task: Task,
    /// What the sampler gives, which the name does not say.
    texels: TexelClass,
}
impl Form {
    const PLAIN: Self = Self {
        project: false,
        level: Level::Fitting,
        offset: false,
        task: Task::Filter,
        texels: TexelClass::Float,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    /// The level that fits, moved by an optional bias.
    Fitting,
    Explicit,
    Gradient,
}

/// What a name such as `texture2DProjLodEXT` stands for, with the only kinds of
/// samplers that the older functions take.
fn form(name: &str, language: Language) -> Option<(Form, Option<&'static [SamplerKind]>)> {
    let mut form = Form::PLAIN;
    if let Some(rest) = name.strip_prefix("texelFetch") {
        form.task = Task::Fetch;
        form.level = Level::Explicit;
        form.offset = rest == "Offset";
        return (language.modern() && matches!(rest, "" | "Offset")).then_some((form, None));
    }
    if let Some(rest) = name.strip_prefix("textureGather") {
        form.task = Task::Gather(0);
        form.offset = rest == "Offset";
        return (language.es310() && matches!(rest, "" | "Offset")).then_some((form, None));
    }
    if name == "textureQueryLod" {
        // ES has it only in an extension, and in what comes from SPIR-V.
        form.task = Task::Level { existing: true };
        let new = matches!(language, Language::Es(320..) | Language::Desktop(400..));
        return new.then_some((form, None));
    }
    let old: [(&str, &'static [SamplerKind]); 4] = [
        ("texture2D", &[SamplerKind::Tex2D]),
        ("textureCube", &[SamplerKind::Cube]),
        ("texture3D", &[SamplerKind::Tex3D]),
        ("shadow2D", &[SamplerKind::Tex2DShadow]),
    ];
    let old = old
        .iter()
        .find_map(|&(prefix, kinds)| Some((name.strip_prefix(prefix)?, kinds)));
    let (mut rest, kinds) = match old {
        Some((rest, kinds)) => {
            if matches!(language, Language::Es(300..)) {
                return None;
            }
            let rest = rest
                .strip_suffix("EXT")
                .or(rest.strip_suffix("ARB"))
                .unwrap_or(rest);
            (rest, Some(kinds))
        }
        None if language.modern() => (name.strip_prefix("texture")?, None),
        None => return None,
    };
    let mut eat = |word: &str| {
        let behind = rest.strip_prefix(word);
        rest = behind.unwrap_or(rest);
        behind.is_some()
    };
    form.project = eat("Proj");
    form.level = if eat("Lod") {
        Level::Explicit
    } else if eat("Grad") {
        Level::Gradient
    } else {
        Level::Fitting
    };
    form.offset = kinds.is_none() && eat("Offset");
    rest.is_empty().then_some((form, kinds))
}

impl<'a> Reader<'a> {
    /// Call a lookup function, or return None without having read anything.
    pub(super) fn texture_call(&mut self, depth: usize) -> Result<Option<Value>> {
        let t = self.p.current();
        let next = self.p.tokens.get(self.p.at + 1).map_or("", |t| t.text);
        if next != "(" {
            return Ok(None);
        }
        if t.text == "textureSize" && self.language.modern() {
            self.p.take()?;
            return self.texture_size(depth, t.line).map(Some);
        }
        let Some((form, kinds)) = form(t.text, self.language) else {
            return Ok(None);
        };
        self.p.take()?;
        self.p.expect("(")?;
        let sampler = self.general_expr(0, depth + 1)?;
        let mut args = Vec::with_capacity(4);
        while self.p.eat(",") {
            args.push(self.general_expr(0, depth + 1)?);
        }
        self.p.expect(")")?;
        let Class::Sampler(kind, texels) = sampler.class else {
            return Err(error(t.line, "expected a sampler"));
        };
        if sampler.len != 1 || kinds.is_some_and(|kinds| !kinds.contains(&kind)) {
            return Err(error(t.line, "wrong kind of sampler"));
        }
        let form = Form { texels, ..form };
        let result = self.lookup_in(sampler.idx[0], form, kind, &args, t.line)?;
        if kinds.is_none() || kind != SamplerKind::Tex2DShadow || t.text.ends_with("EXT") {
            return Ok(Some(result));
        }
        // `shadow2D` of old desktop versions returns a gray color.
        let mut gray = Value::floats(4, 1);
        gray.idx[..3].fill(result.idx[0]);
        gray.idx[3] = self
            .p
            .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?;
        Ok(Some(gray))
    }

    /// Look up in the texture of a unit. An element of an array of samplers can
    /// be a choice between several.
    fn lookup_in(
        &mut self,
        unit: usize,
        form: Form,
        kind: SamplerKind,
        args: &[Value],
        line: usize,
    ) -> Result<Value> {
        match self.p.nodes[unit] {
            Expr::Literal(_, unit) => self.unit_lookup(unit as u8, form, kind, args, line),
            Expr::FSelect { cond, yes, no } => {
                let yes = self.lookup_in(yes, form, kind, args, line)?;
                let no = self.lookup_in(no, form, kind, args, line)?;
                self.merge_value(cond, yes, no, line)
            }
            _ => Err(error(line, "unknown sampler")),
        }
    }

    fn unit_lookup(
        &mut self,
        unit: u8,
        form: Form,
        kind: SamplerKind,
        args: &[Value],
        line: usize,
    ) -> Result<Value> {
        let wrong = error(line, "wrong arguments of a texture function");
        let mut args = args.iter().cloned();
        let vector = |v: Option<Value>| {
            v.filter(|v| v.columns == 1 && !v.is_array() && v.struct_id.is_none())
                .ok_or(wrong)
        };
        let position = vector(args.next())?;
        if form.task == Task::Fetch {
            // A buffer has only one level.
            let level = (kind != SamplerKind::Buffer).then(|| vector(args.next()));
            let level = level.transpose()?;
            let offset = form.offset.then(|| vector(args.next())).transpose()?;
            if args.next().is_some() {
                return Err(wrong);
            }
            let Some(level) = level else {
                return self.fetch_from_buffer(unit, position, offset, form.texels, line);
            };
            let position = match offset {
                Some(offset) => self.beside(position, offset, kind, line)?,
                None => position,
            };
            return self.fetch(unit, kind, position, level, form.texels, line);
        }
        if matches!(
            kind,
            SamplerKind::Tex2DMS | SamplerKind::Tex2DMSArray | SamplerKind::Buffer
        ) {
            return Err(wrong);
        }
        let mut position = self.float_operand(position, line)?;
        let further = || args.clone().collect::<Vec<_>>();
        match form.task {
            Task::Gather(_) => {
                return self.gather(unit, kind, position, &further(), form, line);
            }
            Task::Level { .. } if further().is_empty() => {
                return self.level_of(unit, kind, position, line);
            }
            Task::Level { .. } => return Err(wrong),
            Task::Filter | Task::Fetch => {}
        }
        // Four coordinates leave no room for the depth to compare with.
        let apart = kind == SamplerKind::CubeArrayShadow;
        let wanted = kind.coordinates() + usize::from(kind.compares() && !apart);
        let fits = match (form.project, kind) {
            (false, _) => position.len == wanted,
            (true, SamplerKind::Tex2D) => matches!(position.len, 3 | 4),
            (true, SamplerKind::Tex3D | SamplerKind::Tex2DShadow) => position.len == 4,
            (true, _) => false,
        };
        if !fits {
            return Err(wrong);
        }
        if form.project {
            let last = position.idx[position.len - 1];
            let scale = self.p.push(Expr::Reciprocal(last), line)?;
            for lane in &mut position.idx[..wanted] {
                *lane = self.p.push(Expr::FMul(*lane, scale), line)?;
            }
        }
        let mut number = |r: &mut Self, len: usize| {
            let value = vector(args.next())?;
            let value = r.float_operand(value, line)?;
            if value.len == len {
                Ok(value)
            } else {
                Err(wrong)
            }
        };
        let reference = match kind.compares() {
            true if apart => Some(number(self, 1)?.idx[0]),
            true => Some(position.idx[wanted - 1]),
            false => None,
        };
        let mut steps = None;
        let pixel = self.stage == Stage::Fragment;
        let mut lod = match form.level {
            // Only pixels have neighbors that a level could come from.
            Level::Fitting if !pixel => ArrayLod::Zero,
            Level::Fitting => ArrayLod::Implicit,
            Level::Explicit => {
                let level = number(self, 1)?.idx[0];
                match self.const_f32(level) {
                    Some(0.0) => ArrayLod::Zero,
                    _ => ArrayLod::Explicit(level),
                }
            }
            Level::Gradient => {
                let size = match kind {
                    _ if kind.is_cube() => 3,
                    SamplerKind::Tex3D => 3,
                    _ => 2,
                };
                steps = Some([number(self, size)?, number(self, size)?]);
                ArrayLod::Implicit
            }
        };
        let offset = if form.offset {
            Some(self.offset(vector(args.next())?, kind, line)?)
        } else {
            None
        };
        if form.level == Level::Fitting
            && pixel
            && let Some(bias) = args.next()
        {
            let bias = self.float_operand(vector(Some(bias))?, line)?;
            if bias.len != 1 {
                return Err(wrong);
            }
            if self.const_f32(bias.idx[0]) != Some(0.0) {
                lod = ArrayLod::Bias(bias.idx[0]);
            }
        }
        if args.next().is_some() {
            return Err(wrong);
        }

        let mut uv = [position.idx[0], position.idx[1]];
        let third = position.idx[2];
        let layer = kind.layer().map(|i| position.idx[i]);
        let cube = kind.is_cube();
        let level = steps.is_none();
        if let Some([x, y]) = steps {
            let mut plane = [[x.idx[0], x.idx[1]], [y.idx[0], y.idx[1]]];
            if cube {
                let steps = [&x, &y].map(|step| [step.idx[0], step.idx[1], step.idx[2]]);
                let direction = [position.idx[0], position.idx[1], third];
                (uv, plane) = self.cube_position(direction, Some(steps), line)?;
            }
            let z = (kind == SamplerKind::Tex3D).then_some([x.idx[2], y.idx[2]]);
            lod = ArrayLod::Steps(lookups::Steps { plane, z });
        }
        let floats = form.texels == TexelClass::Float;
        let plain = offset.is_none() && level && floats;
        let kind = match (kind, lod) {
            (SamplerKind::Tex2D, ArrayLod::Implicit) if plain => LookupKind::Sample2D,
            (SamplerKind::Tex2D, ArrayLod::Bias(bias)) if plain => LookupKind::Bias { bias },
            (SamplerKind::Tex2D, ArrayLod::Explicit(lod)) if plain => LookupKind::Lod { lod },
            (SamplerKind::Tex2D, ArrayLod::Zero) if plain => {
                let lod = self.p.push(Expr::Literal(Type::F32, 0), line)?;
                LookupKind::Lod { lod }
            }
            (SamplerKind::Tex3D, ArrayLod::Implicit) if plain => LookupKind::Volume { z: third },
            (SamplerKind::Tex2DShadow, ArrayLod::Implicit) if plain => {
                LookupKind::Shadow { reference: third }
            }
            (SamplerKind::Tex2DArray, lod) if plain => LookupKind::Array { layer: third, lod },
            _ if cube && offset.is_none() => {
                if level {
                    let direction = [position.idx[0], position.idx[1], third];
                    (uv, _) = self.cube_position(direction, None, line)?;
                }
                LookupKind::Any(lookups::Access {
                    reference,
                    layer,
                    lod,
                    cube: true,
                    texels: form.texels,
                    ..lookups::Access::PLAIN
                })
            }
            _ if cube => return Err(wrong),
            _ => LookupKind::Any(lookups::Access {
                z: (kind == SamplerKind::Tex3D).then_some(third),
                reference,
                layer,
                lod,
                offset,
                texels: form.texels,
                ..lookups::Access::PLAIN
            }),
        };
        let result = self.emit_general_lookup(unit, uv, kind, line)?;
        Ok(match kind {
            LookupKind::Shadow { .. }
            | LookupKind::Any(lookups::Access {
                reference: Some(_), ..
            }) => Value::single(result.idx[0]),
            _ => result,
        })
    }

    /// `textureGather`: one component of each of the four texels that a filter
    /// would mix, or how they compare with a depth.
    fn gather(
        &mut self,
        unit: u8,
        kind: SamplerKind,
        position: Value,
        args: &[Value],
        form: Form,
        line: usize,
    ) -> Result<Value> {
        let wrong = error(line, "wrong arguments of textureGather");
        let mut args = args.iter().cloned();
        let mut next = || args.next().filter(|v| v.columns == 1 && !v.is_array());
        let coordinates = kind.coordinates();
        if kind == SamplerKind::Tex3D || position.len != coordinates {
            return Err(wrong);
        }
        let reference = match kind.compares() {
            true => {
                let depth = self.float_operand(next().ok_or(wrong)?, line)?;
                (depth.len == 1)
                    .then_some(depth.idx[0])
                    .ok_or(wrong)?
                    .into()
            }
            false => None,
        };
        let cube = kind.is_cube();
        let offset = match form.offset {
            true if !cube => Some(self.offset(next().ok_or(wrong)?, kind, line)?),
            true => return Err(wrong),
            false => None,
        };
        let component = match next() {
            None => 0,
            Some(v) if reference.is_none() && v.len == 1 && v.class.is_integer() => {
                let component = self.eval_const_u32(v.idx[0], 0).filter(|&c| c < 4);
                component.ok_or(error(line, "the component must be a constant from 0 to 3"))?
            }
            Some(_) => return Err(wrong),
        };
        if next().is_some() {
            return Err(wrong);
        }
        let [x, y, third] = std::array::from_fn(|lane| position.idx[lane]);
        let uv = match cube {
            true => self.cube_position([x, y, third], None, line)?.0,
            false => [x, y],
        };
        let access = lookups::Access {
            reference,
            layer: kind.layer().map(|i| position.idx[i]),
            lod: ArrayLod::Zero,
            offset,
            task: Task::Gather(component as u8),
            cube,
            texels: form.texels,
            ..lookups::Access::PLAIN
        };
        // The texture unit goes through the texels row by row. The language
        // starts at (0, 1) and goes around them: (1, 1), (1, 0), (0, 0).
        let rows = self.emit_general_lookup(unit, uv, LookupKind::Any(access), line)?;
        let mut around = rows.clone();
        for (to, from) in around.idx.iter_mut().zip([2, 3, 1, 0]) {
            *to = rows.idx[from];
        }
        Ok(around)
    }

    /// `textureQueryLod`: the level that a lookup would take of those that the
    /// texture has, and the one that would fit.
    fn level_of(
        &mut self,
        unit: u8,
        kind: SamplerKind,
        position: Value,
        line: usize,
    ) -> Result<Value> {
        let cube = kind.is_cube();
        let volume = kind == SamplerKind::Tex3D;
        // The layer makes no difference, so it is not there.
        if position.len != if cube || volume { 3 } else { 2 } {
            return Err(error(line, "wrong arguments of textureQueryLod"));
        }
        if self.stage != Stage::Fragment {
            return Err(error(line, "only pixels have a level that fits"));
        }
        let [x, y, third] = std::array::from_fn(|lane| position.idx[lane]);
        let uv = match cube {
            true => self.cube_position([x, y, third], None, line)?.0,
            false => [x, y],
        };
        let shift = self.p.push(Expr::Literal(Type::U32, 16), line)?;
        let step = self
            .p
            .push(Expr::Literal(Type::F32, (1.0f32 / 256.0).to_bits()), line)?;
        let mut out = Value::floats(2, 1);
        for (level, existing) in out.idx.iter_mut().zip([true, false]) {
            let access = lookups::Access {
                z: volume.then_some(third),
                task: Task::Level { existing },
                cube,
                texels: TexelClass::Uint,
                ..lookups::Access::PLAIN
            };
            // It is a signed number in the lower half of the word.
            let word = self.emit_general_lookup(unit, uv, LookupKind::Any(access), line)?;
            let up = Expr::Bitwise(Bitwise::Shl, word.idx[0], shift);
            let up = self.p.push(up, line)?;
            let number = self.p.push(Expr::Bitwise(Bitwise::AShr, up, shift), line)?;
            let number = Expr::IntegerToFloat {
                input: number,
                signed: true,
            };
            let number = self.p.push(number, line)?;
            *level = self.p.push(Expr::FMul(number, step), line)?;
        }
        Ok(out)
    }

    /// Whole texels as the texture unit wants them, a byte for each axis.
    fn offset(&mut self, offset: Value, kind: SamplerKind, line: usize) -> Result<u32> {
        let axes = if kind == SamplerKind::Tex3D { 3 } else { 2 };
        if offset.len != axes || !offset.class.is_integer() {
            return Err(error(line, "wrong type of a texel offset"));
        }
        let mut bytes = 0;
        for (axis, &node) in offset.idx[..axes].iter().enumerate() {
            let texels = self
                .eval_const_u32(node, 0)
                .ok_or(error(line, "texel offset must be constant"))?;
            if !(-31..=31).contains(&(texels as i32)) {
                return Err(error(line, "texel offset out of range"));
            }
            bytes |= (texels & 0xff) << (8 * axis);
        }
        Ok(bytes)
    }

    /// The texel that is so many texels away.
    fn beside(
        &mut self,
        mut position: Value,
        offset: Value,
        kind: SamplerKind,
        line: usize,
    ) -> Result<Value> {
        let axes = if kind == SamplerKind::Tex3D { 3 } else { 2 };
        let samples = matches!(kind, SamplerKind::Tex2DMS | SamplerKind::Tex2DMSArray);
        if offset.len != axes || !offset.class.is_integer() || samples {
            return Err(error(line, "wrong type of a texel offset"));
        }
        for (lane, &by) in position.idx.iter_mut().zip(&offset.idx).take(axes) {
            let moved = Expr::IAdd(*lane, by).fold(&self.p.nodes);
            *lane = self.p.push(moved, line)?;
        }
        Ok(position)
    }

    fn fetch(
        &mut self,
        unit: u8,
        kind: SamplerKind,
        position: Value,
        level: Value,
        texels: TexelClass,
        line: usize,
    ) -> Result<Value> {
        let axes = match kind {
            SamplerKind::Tex2D | SamplerKind::Tex2DMS => 2,
            SamplerKind::Tex2DArray | SamplerKind::Tex2DMSArray | SamplerKind::Tex3D => 3,
            _ => return Err(error(line, "texelFetch of this kind of texture")),
        };
        if position.len != axes || !position.class.is_integer() {
            return Err(error(line, "texelFetch expects integer coordinates"));
        }
        if level.len != 1 || !level.class.is_integer() {
            return Err(error(line, "texelFetch expects scalar integer lod"));
        }
        let uv = [position.idx[0], position.idx[1]];
        let third = position.idx[2];
        let (lod, layer) = match kind {
            // The last argument is the number of the sample.
            SamplerKind::Tex2DMS => {
                let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                (zero, Some(level.idx[0]))
            }
            SamplerKind::Tex2DMSArray => {
                let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
                let two = self.p.push(Expr::Literal(Type::U32, 2), line)?;
                let first = Expr::Bitwise(Bitwise::Shl, third, two).fold(&self.p.nodes);
                let first = self.p.push(first, line)?;
                let layer = Expr::IAdd(first, level.idx[0]).fold(&self.p.nodes);
                (zero, Some(self.p.push(layer, line)?))
            }
            SamplerKind::Tex2DArray => (level.idx[0], Some(third)),
            _ => (level.idx[0], None),
        };
        let volume = kind == SamplerKind::Tex3D;
        let kind = if volume || texels != TexelClass::Float {
            LookupKind::Any(lookups::Access {
                z: volume.then_some(third),
                layer,
                lod: ArrayLod::Explicit(lod),
                task: Task::Fetch,
                texels,
                ..lookups::Access::PLAIN
            })
        } else {
            LookupKind::Fetch { lod, layer }
        };
        self.emit_general_lookup(unit, uv, kind, line)
    }

    /// A buffer is a texture with a single row.
    fn fetch_from_buffer(
        &mut self,
        unit: u8,
        position: Value,
        offset: Option<Value>,
        texels: TexelClass,
        line: usize,
    ) -> Result<Value> {
        if position.len != 1 || !position.class.is_integer() || offset.is_some() {
            return Err(error(line, "wrong arguments of texelFetch for a buffer"));
        }
        let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
        let uv = [position.idx[0], zero];
        let access = lookups::Access {
            lod: ArrayLod::Explicit(zero),
            task: Task::Fetch,
            texels,
            ..lookups::Access::PLAIN
        };
        self.emit_general_lookup(unit, uv, LookupKind::Any(access), line)
    }

    /// `textureSize(sampler, level)`. The draw provides the size of level 0.
    fn texture_size(&mut self, depth: usize, line: usize) -> Result<Value> {
        self.p.expect("(")?;
        let sampler = self.general_expr(0, depth + 1)?;
        let Class::Sampler(kind, _) = sampler.class else {
            return Err(error(line, "expected a sampler"));
        };
        let without_levels = matches!(
            kind,
            SamplerKind::Tex2DMS | SamplerKind::Tex2DMSArray | SamplerKind::Buffer
        );
        if without_levels && sampler.len == 1 {
            self.p.expect(")")?;
            let mut size = self.size_of(sampler.idx[0], line)?;
            size.len = kind.coordinates();
            return Ok(size);
        }
        self.p.expect(",")?;
        let level = self.general_expr(0, depth + 1)?;
        self.p.expect(")")?;
        if sampler.len != 1 || level.len != 1 || !level.class.is_integer() {
            return Err(error(line, "wrong arguments of textureSize"));
        }
        let mut size = self.size_of(sampler.idx[0], line)?;
        let (axes, shrinks) = match kind {
            _ if kind.layer().is_some() => (3, 2),
            SamplerKind::Tex3D => (3, 3),
            _ => (2, 2),
        };
        size.len = axes;
        if self.eval_const_u32(level.idx[0], 0) == Some(0) {
            return Ok(size);
        }
        let one = self.p.push(Expr::Literal(Type::U32, 1), line)?;
        for lane in &mut size.idx[..shrinks] {
            let smaller = Expr::Bitwise(Bitwise::Shr, *lane, level.idx[0]);
            let smaller = self.p.push(smaller, line)?;
            let some = self
                .p
                .push(Expr::FCompare(FloatCmp::UGt, smaller, one), line)?;
            *lane = self.p.push(
                Expr::FSelect {
                    cond: some,
                    yes: smaller,
                    no: one,
                },
                line,
            )?;
        }
        Ok(size)
    }

    fn size_of(&mut self, unit: usize, line: usize) -> Result<Value> {
        let unit = match self.p.nodes[unit] {
            Expr::Literal(_, unit) => unit as usize,
            Expr::FSelect { cond, yes, no } => {
                let yes = self.size_of(yes, line)?;
                let no = self.size_of(no, line)?;
                return self.merge_value(cond, yes, no, line);
            }
            _ => return Err(error(line, "unknown sampler")),
        };
        let sampler = &self.general_samplers[unit].name;
        let name = std::borrow::Cow::Owned(format!("{TEXTURE_SIZE}{sampler}"));
        self.driver_uniform(name, Ty::plain(Class::Sint, 3, 1), line)
    }

    /// Where a direction meets a cube: the position on one of its sides, as the
    /// texture unit wants it. The number of the side takes the place of the
    /// upper three bits of the first coordinate, which are the same for all
    /// numbers from 0 to 1 that matter. For steps of the direction there are
    /// those of the position.
    ///
    /// Both coordinates have to stay between 0 and 1. The unit never answers for
    /// some that rounding brings just below 0 at an edge, and the GPU hangs.
    fn cube_position(
        &mut self,
        direction: [usize; 3],
        steps: Option<[[usize; 3]; 2]>,
        line: usize,
    ) -> Result<([usize; 2], [[usize; 2]; 2])> {
        let mut push = |e: Expr| {
            let e = e.fold(&self.p.nodes);
            self.p.push(e, line)
        };
        let float = |v: f32| Expr::Literal(Type::F32, v.to_bits());
        let zero = push(float(0.0))?;
        // Whether the direction goes to the positive end of an axis.
        let mut up = [0; 3];
        for (up, v) in up.iter_mut().zip(direction) {
            *up = push(Expr::FCompare(FloatCmp::Ge, v, zero))?;
        }
        // Both coordinates and the length on the sides of each axis, for the
        // direction or for one of its steps.
        let sides = |push: &mut dyn FnMut(Expr) -> Result<usize>, v: [usize; 3], step: bool| {
            let [x, _, z] = v;
            let mut minus = [0; 3];
            for (minus, v) in minus.iter_mut().zip(v) {
                *minus = push(Expr::FSub(zero, v))?;
            }
            let [minus_x, minus_y, minus_z] = minus;
            let ends = [
                [[minus_z, z], [minus_y, minus_y]],
                [[x, x], [z, minus_z]],
                [[x, minus_x], [minus_y, minus_y]],
            ];
            let mut axes = [[0; 3]; 3];
            for (i, axis) in axes.iter_mut().enumerate() {
                let length = [v[i], minus[i]];
                axis[2] = match step {
                    true => 0,
                    false => push(Expr::FAbs(v[i]))?,
                };
                let choices = [ends[i][0], ends[i][1], length];
                let count = if step { 3 } else { 2 };
                for (out, [yes, no]) in axis.iter_mut().zip(choices).take(count) {
                    let cond = up[i];
                    *out = match yes == no {
                        true => yes,
                        false => push(Expr::FSelect { cond, yes, no })?,
                    };
                }
            }
            Ok(axes)
        };
        let axes = sides(&mut push, direction, false)?;
        let mut numbers = [0; 3];
        for (i, number) in numbers.iter_mut().enumerate() {
            let side = |n: usize| Expr::Literal(Type::U32, (n as u32) << 29);
            let [yes, no] = [push(side(2 * i))?, push(side(2 * i + 1))?];
            let cond = up[i];
            *number = push(Expr::FSelect { cond, yes, no })?;
        }
        // The longest axis, the first one of equal ones.
        let y_or_z = push(Expr::FCompare(FloatCmp::Ge, axes[1][2], axes[2][2]))?;
        let pick = |push: &mut dyn FnMut(Expr) -> Result<usize>, cond, yes: usize, no: usize| {
            push(Expr::FSelect { cond, yes, no })
        };
        let beside = pick(&mut push, y_or_z, axes[1][2], axes[2][2])?;
        let x_or_other = push(Expr::FCompare(FloatCmp::Ge, axes[0][2], beside))?;
        let choose = |push: &mut dyn FnMut(Expr) -> Result<usize>, [x, y, z]: [usize; 3]| {
            let other = pick(push, y_or_z, y, z)?;
            pick(push, x_or_other, x, other)
        };
        let of = |axes: &[[usize; 3]; 3], k: usize| [axes[0][k], axes[1][k], axes[2][k]];
        let face = choose(&mut push, numbers)?;
        let s = choose(&mut push, of(&axes, 0))?;
        let t = choose(&mut push, of(&axes, 1))?;
        let longest = choose(&mut push, of(&axes, 2))?;
        let least = push(float(1e-12))?;
        let longest = push(Expr::FMax(longest, least))?;
        let inverse = push(Expr::Reciprocal(longest))?;
        let half = push(float(0.5))?;
        let scale = push(Expr::FMul(half, inverse))?;
        let mut plane = [[0; 2]; 2];
        for (out, step) in plane.iter_mut().zip(steps.into_iter().flatten()) {
            let axes = sides(&mut push, step, true)?;
            let longer = choose(&mut push, of(&axes, 2))?;
            let shrinks = push(Expr::FMul(longer, inverse))?;
            for ((out, at), k) in out.iter_mut().zip([s, t]).zip(0..) {
                // The position is `at / longest`, and both of them move.
                let moved = choose(&mut push, of(&axes, k))?;
                let less = push(Expr::FMul(at, shrinks))?;
                let moved = push(Expr::FSub(moved, less))?;
                *out = push(Expr::FMul(moved, scale))?;
            }
        }
        let one = push(float(1.0))?;
        let mut on_side = |at: usize| {
            let at = push(Expr::Fma(at, scale, half))?;
            let at = push(Expr::FMax(at, zero))?;
            push(Expr::FMin(at, one))
        };
        let [s, t] = [on_side(s)?, on_side(t)?];
        let mask = push(Expr::Literal(Type::U32, u32::MAX >> 3))?;
        let low = push(Expr::Bitwise(Bitwise::And, s, mask))?;
        let packed = push(Expr::Bitwise(Bitwise::Or, low, face))?;
        Ok(([packed, t], plane))
    }

    fn emit_general_lookup(
        &mut self,
        unit: u8,
        uv: [usize; 2],
        kind: lookups::LookupKind,
        line: usize,
    ) -> Result<Value> {
        let class = match kind {
            LookupKind::Any(access) => access.texels.into(),
            _ => Class::Float,
        };
        let same = |l: &lookups::Lookup| l.unit == unit && l.uv == uv && l.kind == kind;
        let existing = self.lookups.iter().position(same);
        let idx = existing.unwrap_or(self.lookups.len());
        if idx >= MAX_GENERAL_LOOKUPS {
            return Err(error(line, TOO_MANY_LOOKUPS));
        }
        let base = GENERAL_LOOKUP_BASE + 4 * idx as u16;
        let first = self.p.nodes.len();
        let mut out = Value {
            class,
            ..Value::floats(4, 1)
        };
        for (lane, dst) in out.idx.iter_mut().enumerate().take(4) {
            let result = Expr::Input(class.node(), base + lane as u16);
            *dst = self.p.push(result, line)?;
        }
        if existing.is_some() {
            return Ok(out);
        }
        self.lookups.push(lookups::Lookup {
            unit,
            uv,
            kind,
            first,
            line,
        });
        self.sampled = true;
        Ok(out)
    }
}
