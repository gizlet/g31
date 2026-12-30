//! Texture lookups. Every language version has its own names for the same few
//! operations, and a sampler is a value that holds the number of its unit.
use super::*;
use lookups::{ArrayLod, LookupKind};

/// What a function does besides `texture(sampler, position)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Form {
    /// The last coordinate divides the others.
    project: bool,
    level: Level,
    offset: bool,
    fetch: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Level {
    /// The level that fits, moved by an optional bias.
    #[default]
    Fitting,
    Explicit,
    Gradient,
}

/// What a name such as `texture2DProjLodEXT` stands for, with the only kinds of
/// samplers that the older functions take.
fn form(name: &str, language: Language) -> Option<(Form, Option<&'static [SamplerKind]>)> {
    let mut form = Form::default();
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
        let Class::Sampler(kind) = sampler.class else {
            return Err(error(t.line, "expected a sampler"));
        };
        if sampler.len != 1 || kinds.is_some_and(|kinds| !kinds.contains(&kind)) {
            return Err(error(t.line, "wrong kind of sampler"));
        }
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
            let level = vector(args.next())?;
            let offset = form.offset.then(|| vector(args.next())).transpose()?;
            if args.next().is_some() {
                return Err(wrong);
            }
            return self.fetch(unit, kind, position, level, offset, line);
        }
        let mut position = self.float_operand(position, line)?;
        let wanted = if kind == SamplerKind::Tex2D { 2 } else { 3 };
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
                let size = if kind == SamplerKind::Tex2DArray {
                    2
                } else {
                    wanted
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
            (SamplerKind::Cube, _) if plain => {
                let direction = [position.idx[0], position.idx[1], third];
                let (on_face, layer) = self.project_cube_coords(direction, line)?;
                uv = on_face;
                LookupKind::Array {
                    layer,
                    lod: ArrayLod::Zero,
                }
            }
            (SamplerKind::Cube, _) => return Err(wrong),
            _ => LookupKind::Any(lookups::Access {
                z: (kind == SamplerKind::Tex3D).then_some(third),
                reference: (kind == SamplerKind::Tex2DShadow).then_some(third),
                layer: (kind == SamplerKind::Tex2DArray).then_some(third),
                lod,
                offset,
                fetch: false,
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
        let axes = match kind {
            SamplerKind::Tex2D => 2,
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
            if offset.len != moved || !offset.class.is_integer() {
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
                reference: None,
                layer: None,
                lod: ArrayLod::Explicit(lod),
                offset: None,
                fetch: true,
            }),
            SamplerKind::Tex2DArray => LookupKind::Fetch {
                lod,
                layer: Some(position.idx[2]),
            },
            _ => LookupKind::Fetch { lod, layer: None },
        };
        self.emit_general_lookup(unit, uv, kind, line)
    }

    /// `textureSize(sampler, level)`. The draw provides the size of level 0.
    fn texture_size(&mut self, depth: usize, line: usize) -> Result<Value> {
        self.p.expect("(")?;
        let sampler = self.general_expr(0, depth + 1)?;
        self.p.expect(",")?;
        let level = self.general_expr(0, depth + 1)?;
        self.p.expect(")")?;
        let Class::Sampler(kind) = sampler.class else {
            return Err(error(line, "expected a sampler"));
        };
        if sampler.len != 1 || level.len != 1 || !level.class.is_integer() {
            return Err(error(line, "wrong arguments of textureSize"));
        }
        let mut size = self.size_of(sampler.idx[0], line)?;
        let (axes, shrinks) = match kind {
            SamplerKind::Tex2D | SamplerKind::Tex2DShadow | SamplerKind::Cube => (2, 2),
            SamplerKind::Tex2DArray => (3, 2),
            SamplerKind::Tex3D => (3, 3),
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
        let sampler = &self.general_samplers[unit].0;
        let name = std::borrow::Cow::Owned(format!("{TEXTURE_SIZE}{sampler}"));
        self.driver_uniform(name, Ty::plain(Class::Sint, 3, 1), line)
    }

    fn project_cube_coords(&mut self, dir: [usize; 3], line: usize) -> Result<([usize; 2], usize)> {
        if let (Some(x), Some(y), Some(z)) = (
            self.const_f32(dir[0]),
            self.const_f32(dir[1]),
            self.const_f32(dir[2]),
        ) {
            let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
            let (face, sc, tc, ma) = if ax >= ay && ax >= az {
                if x >= 0.0 {
                    (0.0f32, -z, -y, ax)
                } else {
                    (1.0f32, z, -y, ax)
                }
            } else if ay >= az {
                if y >= 0.0 {
                    (2.0f32, x, z, ay)
                } else {
                    (3.0f32, x, -z, ay)
                }
            } else if z >= 0.0 {
                (4.0f32, x, -y, az)
            } else {
                (5.0f32, -x, -y, az)
            };
            let inv = if ma > 0.0 { 0.5 / ma } else { 0.0 };
            let u = self
                .p
                .push(Expr::Literal(Type::F32, (sc * inv + 0.5).to_bits()), line)?;
            let v = self
                .p
                .push(Expr::Literal(Type::F32, (tc * inv + 0.5).to_bits()), line)?;
            let f = self
                .p
                .push(Expr::Literal(Type::F32, face.to_bits()), line)?;
            return Ok(([u, v], f));
        }
        let [x, y, z] = dir;
        let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
        let neg_x = self.p.push(Expr::FSub(zero, x), line)?;
        let neg_y = self.p.push(Expr::FSub(zero, y), line)?;
        let neg_z = self.p.push(Expr::FSub(zero, z), line)?;
        let ax = self.p.push(Expr::FAbs(x), line)?;
        let ay = self.p.push(Expr::FAbs(y), line)?;
        let az = self.p.push(Expr::FAbs(z), line)?;

        let f0 = self
            .p
            .push(Expr::Literal(Type::F32, 0.0f32.to_bits()), line)?;
        let f1 = self
            .p
            .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?;
        let f2 = self
            .p
            .push(Expr::Literal(Type::F32, 2.0f32.to_bits()), line)?;
        let f3 = self
            .p
            .push(Expr::Literal(Type::F32, 3.0f32.to_bits()), line)?;
        let f4 = self
            .p
            .push(Expr::Literal(Type::F32, 4.0f32.to_bits()), line)?;
        let f5 = self
            .p
            .push(Expr::Literal(Type::F32, 5.0f32.to_bits()), line)?;

        let pos_x = self.p.push(Expr::FCompare(FloatCmp::Ge, x, zero), line)?;
        let pos_y = self.p.push(Expr::FCompare(FloatCmp::Ge, y, zero), line)?;
        let pos_z = self.p.push(Expr::FCompare(FloatCmp::Ge, z, zero), line)?;

        let x_face = self.p.push(
            Expr::FSelect {
                cond: pos_x,
                yes: f0,
                no: f1,
            },
            line,
        )?;
        let x_sc = self.p.push(
            Expr::FSelect {
                cond: pos_x,
                yes: neg_z,
                no: z,
            },
            line,
        )?;
        let x_tc = neg_y;

        let y_face = self.p.push(
            Expr::FSelect {
                cond: pos_y,
                yes: f2,
                no: f3,
            },
            line,
        )?;
        let y_sc = x;
        let y_tc = self.p.push(
            Expr::FSelect {
                cond: pos_y,
                yes: z,
                no: neg_z,
            },
            line,
        )?;

        let z_face = self.p.push(
            Expr::FSelect {
                cond: pos_z,
                yes: f4,
                no: f5,
            },
            line,
        )?;
        let z_sc = self.p.push(
            Expr::FSelect {
                cond: pos_z,
                yes: x,
                no: neg_x,
            },
            line,
        )?;
        let z_tc = neg_y;

        let y_ge_z = self.p.push(Expr::FCompare(FloatCmp::Ge, ay, az), line)?;
        let yz_face = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_face,
                no: z_face,
            },
            line,
        )?;
        let yz_sc = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_sc,
                no: z_sc,
            },
            line,
        )?;
        let yz_tc = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_tc,
                no: z_tc,
            },
            line,
        )?;
        let yz_ma = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: ay,
                no: az,
            },
            line,
        )?;

        let x_ge_yz = self.p.push(Expr::FCompare(FloatCmp::Ge, ax, yz_ma), line)?;
        let face = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_face,
                no: yz_face,
            },
            line,
        )?;
        let sc = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_sc,
                no: yz_sc,
            },
            line,
        )?;
        let tc = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_tc,
                no: yz_tc,
            },
            line,
        )?;
        let ma = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: ax,
                no: yz_ma,
            },
            line,
        )?;

        let eps = self
            .p
            .push(Expr::Literal(Type::F32, 1e-12f32.to_bits()), line)?;
        let safe_ma = self.p.push(Expr::FMax(ma, eps), line)?;
        let rcp_ma = self.p.push(Expr::Reciprocal(safe_ma), line)?;
        let half = self
            .p
            .push(Expr::Literal(Type::F32, 0.5f32.to_bits()), line)?;
        let scale = self.p.push(Expr::FMul(half, rcp_ma), line)?;
        let u = self.p.push(Expr::Fma(sc, scale, half), line)?;
        let v = self.p.push(Expr::Fma(tc, scale, half), line)?;
        Ok(([u, v], face))
    }

    fn emit_general_lookup(
        &mut self,
        unit: u8,
        uv: [usize; 2],
        kind: lookups::LookupKind,
        line: usize,
    ) -> Result<Value> {
        if let Some(existing_idx) = self
            .lookups
            .iter()
            .position(|l| l.unit == unit && l.uv == uv && l.kind == kind)
        {
            let base = GENERAL_LOOKUP_BASE + 4 * existing_idx as u16;
            let mut out = Value::floats(4, 1);
            for (lane, dst) in out.idx.iter_mut().enumerate().take(4) {
                *dst = self
                    .p
                    .push(Expr::Input(Type::F32, base + lane as u16), line)?;
            }
            return Ok(out);
        }
        let idx = self.lookups.len();
        if idx >= MAX_GENERAL_LOOKUPS {
            return Err(error(line, TOO_MANY_LOOKUPS));
        }
        let base = GENERAL_LOOKUP_BASE + 4 * idx as u16;
        let first = self.p.nodes.len();
        let mut out = Value::floats(4, 1);
        for (lane, dst) in out.idx.iter_mut().enumerate().take(4) {
            *dst = self
                .p
                .push(Expr::Input(Type::F32, base + lane as u16), line)?;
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
