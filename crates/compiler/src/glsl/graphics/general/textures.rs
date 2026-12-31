//! Texture lookups. Every language version has its own names for the same few
//! operations, and a sampler is a value that holds the number of its unit.
use super::*;
use lookups::{ArrayLod, LookupKind};

/// What a function does besides `texture(sampler, position)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    /// The last coordinate divides the others.
    project: bool,
    level: Level,
    offset: bool,
    fetch: bool,
    /// What the sampler gives, which the name does not say.
    texels: TexelClass,
}
impl Form {
    const PLAIN: Self = Self {
        project: false,
        level: Level::Fitting,
        offset: false,
        fetch: false,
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
        form.fetch = true;
        form.level = Level::Explicit;
        form.offset = rest == "Offset";
        return (language.modern() && matches!(rest, "" | "Offset")).then_some((form, None));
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
        let mut args = args.iter().copied();
        let vector = |v: Option<Value>| {
            v.filter(|v| v.columns == 1 && v.array == 0 && v.struct_id.is_none())
                .ok_or(wrong)
        };
        let position = vector(args.next())?;
        if form.fetch {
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
            return self.fetch(unit, kind, position, level, offset, line);
        }
        if matches!(kind, SamplerKind::Tex2DMS | SamplerKind::Buffer) {
            return Err(wrong);
        }
        let mut position = self.float_operand(position, line)?;
        let wanted = kind.coordinates() + usize::from(kind.compares());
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
        let mut gradient = None;
        let vertex = self.stage == Stage::Vertex;
        let mut lod = match form.level {
            // Vertices have no neighbors that a level could come from.
            Level::Fitting if vertex => ArrayLod::Zero,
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
                    SamplerKind::Cube | SamplerKind::CubeShadow | SamplerKind::Tex3D => 3,
                    _ => 2,
                };
                gradient = Some([number(self, size)?, number(self, size)?]);
                ArrayLod::Implicit
            }
        };
        let offset = if form.offset {
            Some(self.offset(vector(args.next())?, kind, line)?)
        } else {
            None
        };
        if form.level == Level::Fitting
            && !vertex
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
        let reference = kind.compares().then(|| position.idx[wanted - 1]);
        if let Some([x, y]) = gradient {
            if kind != SamplerKind::Tex2D || offset.is_some() {
                return Err(error(line, "unsupported lookup with gradients"));
            }
            let kind = LookupKind::Grad {
                ddx: [x.idx[0], x.idx[1]],
                ddy: [y.idx[0], y.idx[1]],
            };
            return self.emit_general_lookup(unit, uv, kind, line);
        }
        let plain = offset.is_none();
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
            (SamplerKind::Cube | SamplerKind::CubeShadow, _) if plain => {
                uv = self.cube_position([position.idx[0], position.idx[1], third], line)?;
                LookupKind::Any(lookups::Access {
                    reference,
                    lod,
                    cube: true,
                    ..lookups::Access::PLAIN
                })
            }
            (SamplerKind::Cube | SamplerKind::CubeShadow, _) => return Err(wrong),
            _ => LookupKind::Any(lookups::Access {
                z: (kind == SamplerKind::Tex3D).then_some(third),
                reference,
                layer: matches!(
                    kind,
                    SamplerKind::Tex2DArray | SamplerKind::Tex2DArrayShadow
                )
                .then_some(third),
                lod,
                offset,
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

    fn fetch(
        &mut self,
        unit: u8,
        kind: SamplerKind,
        mut position: Value,
        level: Value,
        offset: Option<Value>,
        line: usize,
    ) -> Result<Value> {
        let samples = kind == SamplerKind::Tex2DMS;
        let axes = match kind {
            SamplerKind::Tex2D | SamplerKind::Tex2DMS => 2,
            SamplerKind::Tex2DArray | SamplerKind::Tex3D => 3,
            _ => return Err(error(line, "texelFetch of this kind of texture")),
        };
        if position.len != axes || !position.class.is_integer() {
            return Err(error(line, "texelFetch expects integer coordinates"));
        }
        if level.len != 1 || !level.class.is_integer() {
            return Err(error(line, "texelFetch expects scalar integer lod"));
        }
        if let Some(offset) = offset {
            let moved = if kind == SamplerKind::Tex3D { 3 } else { 2 };
            if offset.len != moved || !offset.class.is_integer() || samples {
                return Err(error(line, "wrong type of a texel offset"));
            }
            for (lane, by) in position.idx.iter_mut().zip(offset.idx).take(moved) {
                *lane = self
                    .p
                    .push(Expr::IAdd(*lane, by).fold(&self.p.nodes), line)?;
            }
        }
        let uv = [position.idx[0], position.idx[1]];
        let lod = level.idx[0];
        let kind = match kind {
            SamplerKind::Tex3D => LookupKind::Any(lookups::Access {
                z: Some(position.idx[2]),
                lod: ArrayLod::Explicit(lod),
                fetch: true,
                ..lookups::Access::PLAIN
            }),
            SamplerKind::Tex2DArray => LookupKind::Fetch {
                lod,
                layer: Some(position.idx[2]),
            },
            // The last argument is the number of the sample.
            SamplerKind::Tex2DMS => LookupKind::Fetch {
                lod: self.p.push(Expr::Literal(Type::U32, 0), line)?,
                layer: Some(lod),
            },
            _ => LookupKind::Fetch { lod, layer: None },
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
            fetch: true,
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
        let without_levels = matches!(kind, SamplerKind::Tex2DMS | SamplerKind::Buffer);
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
            SamplerKind::Tex2DArray | SamplerKind::Tex2DArrayShadow => (3, 2),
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
    /// numbers from 0 to 1 that matter.
    fn cube_position(&mut self, direction: [usize; 3], line: usize) -> Result<[usize; 2]> {
        let mut push = |e: Expr| {
            let e = e.fold(&self.p.nodes);
            self.p.push(e, line)
        };
        let float = |v: f32| Expr::Literal(Type::F32, v.to_bits());
        let [x, _, z] = direction;
        let zero = push(float(0.0))?;
        let mut minus = [0; 3];
        for (minus, v) in minus.iter_mut().zip(direction) {
            *minus = push(Expr::FSub(zero, v))?;
        }
        let [minus_x, minus_y, minus_z] = minus;
        // The coordinates on the sides that an axis goes through, first where
        // it is positive.
        let sides = [
            [[minus_z, minus_y], [z, minus_y]],
            [[x, z], [x, minus_z]],
            [[x, minus_y], [minus_x, minus_y]],
        ];
        // Side, coordinates and length, if that axis is the longest one.
        let mut axes = [[0; 4]; 3];
        for (i, [up, down]) in sides.into_iter().enumerate() {
            let cond = push(Expr::FCompare(FloatCmp::Ge, direction[i], zero))?;
            let number = |n: usize| Expr::Literal(Type::U32, (n as u32) << 29);
            let numbers = [push(number(2 * i))?, push(number(2 * i + 1))?];
            axes[i][3] = push(Expr::FAbs(direction[i]))?;
            let choices = [[numbers[0], numbers[1]], [up[0], down[0]], [up[1], down[1]]];
            for (out, [yes, no]) in axes[i].iter_mut().zip(choices) {
                *out = match yes == no {
                    true => yes,
                    false => push(Expr::FSelect { cond, yes, no })?,
                };
            }
        }
        let mut longer = |a: [usize; 4], b: [usize; 4]| -> Result<[usize; 4]> {
            let cond = push(Expr::FCompare(FloatCmp::Ge, a[3], b[3]))?;
            let mut out = a;
            for (yes, no) in out.iter_mut().zip(b) {
                *yes = push(Expr::FSelect {
                    cond,
                    yes: *yes,
                    no,
                })?;
            }
            Ok(out)
        };
        let [on_x, on_y, on_z] = axes;
        let beside = longer(on_y, on_z)?;
        let [face, s, t, longest] = longer(on_x, beside)?;
        let least = push(float(1e-12))?;
        let longest = push(Expr::FMax(longest, least))?;
        let inverse = push(Expr::Reciprocal(longest))?;
        let half = push(float(0.5))?;
        let scale = push(Expr::FMul(half, inverse))?;
        let s = push(Expr::Fma(s, scale, half))?;
        let t = push(Expr::Fma(t, scale, half))?;
        let mask = push(Expr::Literal(Type::U32, u32::MAX >> 3))?;
        let low = push(Expr::Bitwise(Bitwise::And, s, mask))?;
        let packed = push(Expr::Bitwise(Bitwise::Or, low, face))?;
        Ok([packed, t])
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
