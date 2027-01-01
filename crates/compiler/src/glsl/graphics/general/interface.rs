//! Declarations of what a shader exchanges with the application, with the other
//! stage and with the framebuffer.
use super::*;
use crate::glsl::graphics::blocks::Precision;
use std::borrow::Cow;

/// Everything in front of the type of a declaration.
#[derive(Clone, Copy, Default)]
struct Qualifiers {
    location: Option<u32>,
    index: u8,
    interpolation: Interpolation,
    invariant: bool,
    precision: Option<Precision>,
    input: bool,
    output: bool,
    uniform: bool,
    /// The texture unit of a sampler, or the unit of an image.
    binding: Option<u32>,
    /// Of an atomic counter in its buffer.
    offset: Option<u32>,
    image: images::ImageQualifiers,
    /// A layout that belongs to the whole shader and not to a variable.
    lone: bool,
    /// How the shader changes the depth, which makes no difference here.
    depth: bool,
}

/// One name of a declaration.
struct Item<'a> {
    name: &'a str,
    /// The interface block that has it as a member, or an empty name.
    block: &'a str,
    ty: Ty,
    line: usize,
}

/// The class of the values of a sampler type.
pub(super) fn sampler(ty: &str, language: Language) -> Option<Class> {
    let (name, texels) = match ty.as_bytes().first()? {
        b'i' => (&ty[1..], TexelClass::Sint),
        b'u' => (&ty[1..], TexelClass::Uint),
        _ => (ty, TexelClass::Float),
    };
    let floats = texels == TexelClass::Float;
    // What Vulkan has beyond OpenGL ES 3.1.
    let newest = matches!(language, Language::Es(320..));
    let kind = match name {
        _ if !floats && !language.modern() => return None,
        "sampler2D" => SamplerKind::Tex2D,
        "sampler2DArray" => SamplerKind::Tex2DArray,
        "sampler3D" => SamplerKind::Tex3D,
        "samplerCube" => SamplerKind::Cube,
        "samplerCubeArray" if newest => SamplerKind::CubeArray,
        "sampler2DMS" => SamplerKind::Tex2DMS,
        "sampler2DMSArray" if newest => SamplerKind::Tex2DMSArray,
        "sampler2DShadow" if floats => SamplerKind::Tex2DShadow,
        "sampler2DArrayShadow" if floats => SamplerKind::Tex2DArrayShadow,
        "samplerCubeShadow" if floats => SamplerKind::CubeShadow,
        "samplerCubeArrayShadow" if floats && newest => SamplerKind::CubeArrayShadow,
        "samplerBuffer" => SamplerKind::Buffer,
        _ => return None,
    };
    Some(Class::Sampler(kind, texels))
}

impl<'a> Reader<'a> {
    /// Whether the next token is a qualifier of such a declaration.
    pub(super) fn interface_follows(&self) -> bool {
        matches!(
            self.p.current().text,
            "layout"
                | "invariant"
                | "precise"
                | "flat"
                | "smooth"
                | "centroid"
                | "in"
                | "out"
                | "inout"
                | "attribute"
                | "varying"
                | "uniform"
        ) || self.access_follows()
    }

    /// Whether a qualifier for the memory of an image is next.
    fn access_follows(&self) -> bool {
        self.stage == Stage::Compute
            && matches!(
                self.p.current().text,
                "readonly" | "writeonly" | "coherent" | "volatile" | "restrict"
            )
    }

    fn qualifiers(&mut self) -> Result<Qualifiers> {
        let mut q = Qualifiers::default();
        let modern = self.language.modern();
        let vertex = self.stage == Stage::Vertex;
        loop {
            let t = self.p.current();
            if t.text == "layout" {
                self.layout_of(&mut q)?;
                continue;
            }
            if self.access_follows() {
                let [reads, writes] = &mut q.image.only;
                *reads |= t.text == "readonly";
                *writes |= t.text == "writeonly";
                self.p.take()?;
                continue;
            }
            let (input, output) = match t.text {
                "attribute" if vertex && !modern => (true, false),
                "varying" if !modern => (!vertex, vertex),
                "in" if modern => (true, false),
                "out" if modern => (false, true),
                "inout" if modern && !vertex => (true, true),
                "uniform" => {
                    q.uniform = true;
                    self.p.take()?;
                    continue;
                }
                "invariant" => {
                    q.invariant = true;
                    self.p.take()?;
                    continue;
                }
                "highp" | "mediump" | "lowp" => {
                    q.precision = Precision::parse(t.text);
                    self.p.take()?;
                    continue;
                }
                "precise" | "centroid" => {
                    self.p.take()?;
                    continue;
                }
                "flat" | "smooth" => {
                    q.interpolation = Interpolation::parse(&mut self.p);
                    continue;
                }
                "attribute" | "varying" | "in" | "out" | "inout" => {
                    return Err(error(t.line, "invalid storage qualifier for this language"));
                }
                _ => break,
            };
            self.p.take()?;
            q.input |= input;
            q.output |= output;
        }
        Ok(q)
    }

    /// `layout(location = 1, binding = 2)`
    fn layout_of(&mut self, q: &mut Qualifiers) -> Result<()> {
        self.p.expect("layout")?;
        self.p.expect("(")?;
        let es = matches!(self.language, Language::Es(300..));
        let fragment = self.stage == Stage::Fragment;
        let mut index = None;
        loop {
            let t = self.p.take()?;
            match t.text {
                "noncoherent" if fragment && es => {}
                "depth_any" | "depth_greater" | "depth_less" | "depth_unchanged" if fragment => {
                    q.depth = true;
                }
                name if name.starts_with("blend_support_") && self.has_blend_equations() => {
                    self.outputs.advanced.add(name, t.line)?;
                    q.lone = true;
                }
                "location" | "index" | "binding" | "offset" => {
                    self.p.expect("=")?;
                    let value = Some(self.p.decimal()?);
                    match t.text {
                        "location" => q.location = value,
                        "binding" => q.binding = value,
                        "offset" => q.offset = value,
                        _ => index = value,
                    }
                }
                name if self.stage == Stage::Compute => {
                    let format = images::ImageFormat::parse(name);
                    let wrong = error(t.line, "unsupported layout qualifier");
                    q.image.format = Some(format.ok_or(wrong)?);
                }
                _ => return Err(error(t.line, "unsupported layout qualifier")),
            }
            if !self.p.eat(",") {
                break;
            }
        }
        let line = self.p.current().line;
        self.p.expect(")")?;
        let dual = fragment
            && (self.language == Language::Desktop(330)
                || es && self.extensions.has(Feature::SecondColor));
        if let Some(index) = index {
            if index > 1 || q.location.is_none() || !dual {
                let what = "fragment index requires a location and index 0 or 1";
                return Err(error(line, what));
            }
            q.index = index as u8;
        }
        Ok(())
    }

    /// A declaration with a storage qualifier.
    pub(super) fn interface_declaration(&mut self) -> Result<()> {
        let line = self.p.current().line;
        let q = self.qualifiers()?;
        if !(q.input || q.output || q.uniform) {
            if q.invariant {
                // Every result here is the same for the same input already.
                while !self.p.eat(";") {
                    self.p.take()?;
                }
                return Ok(());
            }
            return Err(error(line, "expected a storage qualifier"));
        }
        if q.lone {
            // `layout(blend_support_multiply) out;`
            if !q.output {
                return Err(error(line, "expected an output"));
            }
            return self.p.expect(";");
        }
        let next = self.p.tokens.get(self.p.at + 1).map_or("", |t| t.text);
        if q.output && self.declares_again(next) {
            self.p.take()?;
            self.p.take()?;
            return self.p.expect(";");
        }
        if q.depth {
            return Err(error(line, "expected gl_FragDepth"));
        }
        if next == "{" && !q.uniform {
            return self.interface_block(&q);
        }
        if q.uniform && self.image_follows() {
            return self.image_declaration(q.image, [q.location, q.binding]);
        }
        if q.uniform && self.counter_follows() && q.location.is_none() {
            return self.counter_declaration(q.binding, q.offset, q.precision);
        }
        if q.offset.is_some() {
            return Err(error(line, "only atomic counters have an offset"));
        }
        let t = self.p.take()?;
        let ty = self
            .resolve_type(t.text)
            .ok_or(error(line, "unsupported declaration type"))?;
        let shared = self.lengths()?;
        if q.precision.is_none()
            && !self.default_precision
            && self.has_floats(ty)
            && ty.struct_id.is_none()
        {
            return Err(error(line, "expected explicit floating-point precision"));
        }
        let mut names = 0;
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let ty = self.array_of(ty, shared, line)?;
            // SPIR-V can have arrays of arrays there.
            let nested = !q.uniform && ty.element().is_array() && !self.translated;
            if ty.array.is_open() || nested {
                return Err(error(line, "unsupported array between the stages"));
            }
            names += 1;
            if q.location.is_some() && names > 1 {
                return Err(error(line, "one location for several names"));
            }
            let item = Item {
                name,
                block: "",
                ty,
                line,
            };
            if q.binding.is_some() && !(q.uniform && matches!(ty.class, Class::Sampler(..))) {
                return Err(error(line, "only blocks and samplers have a binding"));
            }
            if q.uniform {
                self.next_uniform = [q.location, q.binding];
                self.uniform_locations |= q.location.is_some();
                let starts = matches!(self.language, Language::Desktop(120..)) && self.p.eat("=");
                let initial = if starts {
                    self.start_of(ty, line)?
                } else {
                    Vec::new()
                };
                self.default_uniform(item)?;
                self.next_uniform = [None; 2];
                if let Some(uniform) = self.general_uniforms.last_mut().filter(|_| starts) {
                    uniform.initial = initial;
                }
            } else {
                self.stage_variable(&q, item)?;
            }
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
        }
    }

    /// Whether the declaration is that of an output which is there without it.
    fn declares_again(&self, name: &str) -> bool {
        let ty = self.p.current().text;
        match self.stage {
            Stage::Vertex => matches!(
                (ty, name),
                ("vec4", "gl_Position") | ("float", "gl_PointSize")
            ),
            Stage::Fragment => (ty, name) == ("float", "gl_FragDepth"),
            Stage::Compute => false,
        }
    }

    fn has_floats(&self, ty: Ty) -> bool {
        let mut classes = Vec::new();
        self.classes(ty, &mut classes);
        classes.contains(&Class::Float)
    }

    pub(super) fn has_opaque(&self, ty: Ty) -> bool {
        let mut classes = Vec::new();
        self.classes(ty, &mut classes);
        classes.iter().any(|class| class.is_opaque())
    }

    /// `out Name { vec2 uv; } instance;` Its members are variables of their own.
    fn interface_block(&mut self, q: &Qualifiers) -> Result<()> {
        let t = self.p.take()?;
        let start = self.p.at;
        self.p.expect("{")?;
        if (self.stage == Stage::Vertex) == q.input || self.stage == Stage::Compute {
            return Err(error(t.line, "unsupported interface block"));
        }
        if t.text == "gl_PerVertex" {
            // The usual members have variables already.
            self.skip_braces(t.line)?;
            while !self.p.eat(";") {
                self.p.take()?;
            }
            return Ok(());
        }
        // The members of an instance are the fields of one variable. Read
        // them again as such, behind a look at the name.
        self.skip_braces(t.line)?;
        let instance = if self.p.eat(";") {
            None
        } else {
            let name = self.language.identifier(&mut self.p)?;
            if !self.lengths()?.is_empty() {
                return Err(error(t.line, "arrays of interface blocks unsupported"));
            }
            self.p.expect(";")?;
            Some(name)
        };
        let after = self.p.at;
        self.p.at = start;
        let fields = self.struct_fields(true)?;
        self.p.at = after;
        let Some(name) = instance else {
            for (field, interpolation) in fields {
                // A member can have a precision that is not known here.
                let q = Qualifiers {
                    interpolation,
                    precision: Some(Precision::High),
                    ..*q
                };
                let item = Item {
                    name: field.name,
                    block: t.text,
                    ty: field.ty,
                    line: t.line,
                };
                self.stage_variable(&q, item)?;
            }
            return Ok(());
        };
        let (fields, interpolations): (Vec<_>, Vec<_>) = fields.into_iter().unzip();
        let ty = self.add_struct("", fields);
        let first = self.varyings(q).len();
        self.exchange.add(t.text, ty, first);
        let item = Item {
            name,
            block: t.text,
            ty,
            line: t.line,
        };
        self.varying(q, &item)?;
        // The other stage can call the instance another name. The vectors count
        // from the start of the block.
        let fields = self.structs.last().unwrap().fields.clone();
        let mut at = first;
        for (field, interpolation) in fields.into_iter().zip(interpolations) {
            let mut parts = Vec::new();
            self.vectors(field.ty, 0, &mut parts);
            for (part, _) in parts.iter().enumerate() {
                let varying = &mut self.varyings(q)[at];
                varying.decl.name = field.name;
                varying.decl.interpolation = interpolation;
                varying.part = part as u8;
                at += 1;
            }
        }
        self.check_varyings(q, first, t.line)
    }

    fn varyings(&mut self, q: &Qualifiers) -> &mut Vec<Varying<'a>> {
        if q.output {
            &mut self.general_varyings_out
        } else {
            &mut self.general_varyings_in
        }
    }

    fn stage_variable(&mut self, q: &Qualifiers, item: Item<'a>) -> Result<()> {
        match (self.stage, q.input, q.output) {
            (Stage::Vertex, true, _) => self.attribute(q, item),
            (Stage::Vertex, ..) | (Stage::Fragment, true, false) => {
                let first = self.varyings(q).len();
                self.exchange.add(item.name, item.ty, first);
                self.varying(q, &item)?;
                self.check_varyings(q, first, item.line)
            }
            (Stage::Fragment, ..) => self.color(q, item),
            (Stage::Compute, ..) => Err(error(item.line, "a compute shader has no such variables")),
        }
    }

    fn check_varyings(&mut self, q: &Qualifiers, first: usize, line: usize) -> Result<()> {
        if self.varyings(q).len() > MAX_GENERAL_INTERFACE {
            return Err(error(line, "too many varyings"));
        }
        let wrong = |v: &Varying<'_>| {
            v.class != Class::Float && v.decl.interpolation != Interpolation::Flat
        };
        // Blocks get the qualifiers of their members after this.
        if self.varyings(q)[first..].iter().any(wrong) {
            return Err(error(line, "integer varyings must be flat"));
        }
        Ok(())
    }

    fn varying(&mut self, q: &Qualifiers, item: &Item<'a>) -> Result<()> {
        let mut parts = Vec::new();
        self.vectors(item.ty, 0, &mut parts);
        let first = self.varyings(q).len();
        let simple = parts.len() == 1;
        // The members of a structure have precisions of their own.
        let coarse = q.input
            && matches!(self.language, Language::Es(_))
            && item.ty.struct_id.is_none()
            && q.precision.or(self.blocks.float_precision()) != Some(Precision::High);
        for (k, part) in parts.iter().enumerate() {
            if !matches!(part.ty.class, Class::Float | Class::Sint | Class::Uint) {
                return Err(error(item.line, "unsupported type between the stages"));
            }
            let varying = Varying {
                decl: Decl {
                    interpolation: q.interpolation,
                    name: item.name,
                    width: part.ty.width,
                    line: item.line,
                },
                block: item.block,
                class: part.ty.class,
                part: k as u8,
                location: q.location.map(|n| (n + k as u32) as u8),
                coarse: coarse && part.ty.class == Class::Float,
                value: None,
                written: false,
            };
            self.varyings(q).push(varying);
        }
        let decl = Decl {
            interpolation: q.interpolation,
            name: item.name,
            width: item.ty.width,
            line: item.line,
        };
        if q.output {
            return self.vertex_output(decl, item.ty, first);
        }
        if first + parts.len() > MAX_GENERAL_INTERFACE {
            return Err(error(item.line, "too many varyings"));
        }
        if simple && !item.ty.is_array() && item.ty.struct_id.is_none() {
            let base = usize::from(GENERAL_VARYING_BASE) + 4 * first;
            return self
                .leaf_with_class(decl, 1, base, item.ty.class)
                .map(|_| ());
        }
        let lanes = self.input_lanes(GENERAL_VARYING_BASE, first, &parts, item.line)?;
        self.define_lanes(item.name, item.ty, &lanes, item.line)
    }

    /// Nodes for the scalars of `parts`, of which each has four slots.
    fn input_lanes(
        &mut self,
        base: u16,
        first: usize,
        parts: &[VectorPart],
        line: usize,
    ) -> Result<Vec<usize>> {
        let mut lanes = Vec::new();
        for (k, part) in parts.iter().enumerate() {
            for lane in 0..part.ty.width {
                let slot = base + (4 * (first + k) + lane) as u16;
                lanes.push(self.p.push(Expr::Input(part.ty.class.node(), slot), line)?);
            }
        }
        Ok(lanes)
    }

    /// Define an input or uniform whose scalars are `lanes`.
    pub(super) fn define_lanes(
        &mut self,
        name: &'a str,
        ty: Ty,
        lanes: &[usize],
        line: usize,
    ) -> Result<()> {
        let element = ty.element().value(line)?;
        let mut elems = Vec::new();
        for lanes in lanes.chunks(element.lanes()) {
            let mut value = Value::of(element);
            value.idx[..lanes.len()].copy_from_slice(lanes);
            if value.len == 1 {
                value.idx = Lanes::all(lanes[0]);
            }
            elems.push(value);
        }
        if !ty.is_array() {
            return self.define_variable(name, elems.remove(0), false, line);
        }
        self.local_arrays.push(LocalArray {
            name,
            elems,
            after: self.names.len(),
            constant: true,
        });
        Ok(())
    }

    fn attribute(&mut self, q: &Qualifiers, item: Item<'a>) -> Result<()> {
        if item.ty.is_array() || item.ty.struct_id.is_some() {
            return Err(error(item.line, "unsupported vertex attribute type"));
        }
        if q.location
            .is_some_and(|s| !self.language.locations() || s >= 16)
        {
            return Err(error(item.line, "unsupported vertex attribute location"));
        }
        let mut parts = Vec::new();
        self.vectors(item.ty, 0, &mut parts);
        let first = self.general_attrs.len();
        if first + parts.len() > MAX_DECLARED_ATTRIBUTES {
            return Err(error(item.line, "too many vertex attributes"));
        }
        let decl = Decl {
            interpolation: q.interpolation,
            name: item.name,
            width: item.ty.width,
            line: item.line,
        };
        for (k, part) in parts.iter().enumerate() {
            self.general_attrs.push(Attribute {
                decl: Decl {
                    width: part.ty.width,
                    ..decl
                },
                class: part.ty.class,
                part: k as u8,
                columns: parts.len() as u8,
                location: q.location.map(|n| (n + k as u32) as u8),
            });
        }
        if parts.len() == 1 {
            let base = usize::from(ATTRIBUTE_BASE) + 4 * first;
            return self
                .leaf_with_class(decl, 1, base, item.ty.class)
                .map(|_| ());
        }
        let lanes = self.input_lanes(ATTRIBUTE_BASE, first, &parts, item.line)?;
        self.define_lanes(item.name, item.ty, &lanes, item.line)
    }

    fn color(&mut self, q: &Qualifiers, item: Item<'a>) -> Result<()> {
        let Item { name, ty, line, .. } = item;
        let integer = matches!(ty.class, Class::Sint | Class::Uint);
        if ty.columns > 1 || ty.struct_id.is_some() || !(integer || ty.class == Class::Float) {
            return Err(error(line, "unsupported fragment output type"));
        }
        let decl = Decl {
            interpolation: q.interpolation,
            name,
            width: ty.width,
            line,
        };
        let count = u8::try_from(ty.array.all());
        let count = count.map_err(|_| error(line, "fragment output limit is eight"))?;
        for k in 0..count {
            let element = ty.is_array().then_some((k, count));
            let location = q.location.map(|first| first + u32::from(k));
            self.outputs
                .declare_element(decl, ty.class, element, location, q.index)?;
        }
        if !q.input {
            return self.color_output(decl, ty, None);
        }
        if integer || ty.is_array() || q.location.unwrap_or(0) != 0 || q.index != 0 {
            return Err(error(line, "framebuffer fetch requires location 0"));
        }
        if ty.width != 4 {
            return Err(error(line, "framebuffer fetch inout requires vec4"));
        }
        let mut tile = Value::floats(4, 1);
        for (lane, dst) in tile.idx.iter_mut().enumerate().take(4) {
            let slot = GENERAL_TILE_BASE + lane as u16;
            *dst = self.p.push(Expr::Input(Type::F32, slot), line)?;
        }
        self.color_output(decl, ty, Some(tile))
    }

    /// The words of the constant that a uniform starts with.
    fn start_of(&mut self, ty: Ty, line: usize) -> Result<Vec<u32>> {
        if ty.struct_id.is_some() || matches!(ty.class, Class::Sampler(..)) {
            return Err(error(line, "unsupported value of a uniform"));
        }
        let value = self.general_expr(0, 0)?;
        let value = self.coerce_value(value, ty.value(line)?, line)?;
        let word = |&node: &usize| match ty.class {
            Class::Float => self.const_f32(node).map(f32::to_bits),
            // The driver keeps them as numbers.
            Class::Bool => self.const_bool(node).map(|v| f32::from(v).to_bits()),
            _ => self.eval_const_u32(node, 0),
        };
        let words: Option<Vec<u32>> = value.idx[..value.len].iter().map(word).collect();
        words.ok_or(error(line, "value of a uniform must be constant"))
    }

    fn default_uniform(&mut self, item: Item<'a>) -> Result<()> {
        let Item { name, ty, line, .. } = item;
        if self.variable(name).is_some() || self.general_uniforms.iter().any(|u| u.name == name) {
            return Err(error(line, "duplicate uniform declaration"));
        }
        if ty.array.all() > 4096 {
            return Err(error(line, "unsupported uniform array length"));
        }
        self.blocks.default_uniform(name, line)?;
        let plain = ty.struct_id.is_none() && !matches!(ty.class, Class::Sampler(..));
        if plain && ty.array.all() > 1 {
            // The buffer has its elements one after the other, so that any
            // subscript can select one.
            let location = self.take_location(ty.array.all(), line)?;
            self.general_uniforms.push(GeneralUniform {
                name: Cow::Borrowed(name),
                width: ty.width,
                columns: ty.columns,
                array_len: ty.array.all(),
                lengths: ty.array,
                line,
                class: ty.class,
                push_slot: None,
                initial: Vec::new(),
                location,
            });
            return Ok(());
        }
        let mut lanes = Vec::new();
        self.uniform_lanes(Cow::Borrowed(name), ty, line, &mut lanes)?;
        self.define_lanes(item.name, item.ty, &lanes, item.line)
    }

    /// Create the uniforms that a type consists of, and nodes for their scalars.
    fn uniform_lanes(
        &mut self,
        name: Cow<'a, str>,
        ty: Ty,
        line: usize,
        lanes: &mut Vec<usize>,
    ) -> Result<()> {
        if ty.is_array() && (ty.struct_id.is_some() || matches!(ty.class, Class::Sampler(..))) {
            for k in 0..ty.array.outer() {
                let name = Cow::Owned(format!("{name}[{k}]"));
                self.uniform_lanes(name, ty.element(), line, lanes)?;
            }
            return Ok(());
        }
        if let Some(id) = ty.struct_id {
            for field in self.structs[usize::from(id)].fields.clone() {
                let name = Cow::Owned(format!("{name}.{}", field.name));
                self.uniform_lanes(name, field.ty, line, lanes)?;
            }
            return Ok(());
        }
        if let Class::Sampler(kind, texels) = ty.class {
            // The program has room for `MAX_SAMPLERS` of those in use.
            if self.general_samplers.len() >= MAX_DECLARED_SAMPLERS {
                return Err(error(line, "too many sampler uniforms"));
            }
            let number = self.general_samplers.len() as u32;
            let unit = self.next_uniform[1];
            if unit.is_some_and(|unit| unit >= MAX_UNITS) {
                return Err(error(line, "no such texture unit"));
            }
            self.next_uniform[1] = unit.map(|unit| unit + 1);
            let location = self.take_location(1, line)?;
            self.general_samplers.push(GeneralSampler {
                name,
                kind,
                texels,
                location,
                unit: unit.map(|unit| unit as u8),
            });
            lanes.push(self.p.push(Expr::Literal(Type::U32, number), line)?);
            return Ok(());
        }
        let budget = match self.stage {
            Stage::Vertex => MAX_GENERAL_VS_PUSH_WORDS,
            Stage::Fragment => MAX_GENERAL_FS_PUSH_WORDS,
            Stage::Compute => MAX_GENERAL_CS_PUSH_WORDS,
        };
        let push_slot = (ty.array.all() == 1 && self.uniform_words + ty.width <= budget)
            .then_some((4 + self.uniform_words) as u8);
        let index = self.general_uniforms.len();
        let location = self.take_location(ty.array.all(), line)?;
        self.general_uniforms.push(GeneralUniform {
            name,
            width: ty.width,
            columns: ty.columns,
            array_len: ty.array.all(),
            lengths: ty.array,
            line,
            class: ty.class,
            push_slot,
            initial: Vec::new(),
            location,
        });
        if push_slot.is_some() {
            self.uniform_words += ty.width;
        }
        self.read_uniform(index, lanes)
    }

    /// The location of so many elements, if the shader names it. The members of
    /// a structure follow each other.
    fn take_location(&mut self, count: usize, line: usize) -> Result<Option<u16>> {
        let Some(first) = self.next_uniform[0] else {
            return Ok(None);
        };
        let next = u32::try_from(count).ok().and_then(|n| first.checked_add(n));
        let next = next.filter(|&next| next <= MAX_UNIFORM_LOCATIONS);
        self.next_uniform[0] = Some(next.ok_or(error(line, "uniform location is too large"))?);
        Ok(Some(first as u16))
    }

    /// Nodes for all scalars of a uniform.
    fn read_uniform(&mut self, index: usize, lanes: &mut Vec<usize>) -> Result<()> {
        let u = &self.general_uniforms[index];
        let (width, count, line) = (u.width, u.array_len, u.line);
        if let Some(slot) = u.push_slot {
            let ty = u.class.node();
            for lane in 0..width as u16 {
                let input = Expr::Input(ty, u16::from(slot) + lane);
                lanes.push(self.p.push(input, line)?);
            }
            return Ok(());
        }
        for element in 0..count as u32 {
            let element = (count > 1).then_some(Expr::Literal(Type::U32, element));
            let element = element.map(|e| self.p.push(e, line)).transpose()?;
            for lane in 0..width as u8 {
                let load = Expr::UniformLoad {
                    base_word: index as u16,
                    dynamic_index: element,
                    stride_words: if element.is_some() { width as u8 } else { 0 },
                    lane,
                    array_len: count as u16,
                };
                lanes.push(self.p.push(load, line)?);
            }
        }
        Ok(())
    }

    /// An array of the default block: an element, all of it, or its length.
    pub(super) fn uniform_array(&mut self, depth: usize) -> Result<Option<Value>> {
        let t = self.p.current();
        if self.variable(t.text).is_some() {
            return Ok(None);
        }
        let mut uniforms = self.general_uniforms.iter();
        let Some(uniform) = uniforms.position(|u| u.array_len > 1 && u.name == t.text) else {
            return Ok(None);
        };
        let u = &self.general_uniforms[uniform];
        let (width, count) = (u.width, u.array_len);
        let mut ty = Ty {
            array: u.lengths,
            ..Ty::plain(u.class, width, u.columns)
        };
        self.p.take()?;
        // The number of the first element that the subscripts leave.
        let mut first = None;
        while ty.is_array() {
            if self.eat_length() {
                return self.signed_number(ty.array.outer(), t.line).map(Some);
            }
            if !self.p.eat("[") {
                break;
            }
            let subscript = self.general_expr(0, depth + 1)?;
            self.p.expect("]")?;
            if subscript.len != 1 || subscript.columns != 1 || !subscript.class.is_integer() {
                return Err(error(t.line, "array index must be scalar integer"));
            }
            ty = ty.element();
            let mut step = subscript.idx[0];
            if ty.is_array() {
                let inner = self.word(ty.array.all() as u32, t.line)?;
                let product = Expr::IMul(step, inner).fold(&self.p.nodes);
                step = self.p.push(product, t.line)?;
            }
            first = Some(match first {
                Some(before) => {
                    let sum = Expr::IAdd(before, step).fold(&self.p.nodes);
                    self.p.push(sum, t.line)?
                }
                None => step,
            });
        }
        let mut value = Value::of(ty.value(t.line)?);
        for k in 0..ty.array.all() {
            let element = match first {
                Some(first) if k == 0 => first,
                Some(first) => {
                    let k = self.word(k as u32, t.line)?;
                    let sum = Expr::IAdd(first, k).fold(&self.p.nodes);
                    self.p.push(sum, t.line)?
                }
                None => self.word(k as u32, t.line)?,
            };
            for lane in 0..width {
                value.idx[k * width + lane] = self.p.push(
                    Expr::UniformLoad {
                        base_word: uniform as u16,
                        dynamic_index: Some(element),
                        stride_words: width as u8,
                        lane: lane as u8,
                        array_len: count as u16,
                    },
                    t.line,
                )?;
            }
        }
        if value.len == 1 {
            value.idx = Lanes::all(value.idx[0]);
        }
        Ok(Some(value))
    }

    /// A uniform that the driver sets for every draw.
    pub(super) fn driver_uniform(
        &mut self,
        name: Cow<'a, str>,
        ty: Ty,
        line: usize,
    ) -> Result<Value> {
        let known = self.general_uniforms.iter().position(|u| u.name == name);
        let mut lanes = Vec::new();
        match known {
            Some(index) => self.read_uniform(index, &mut lanes)?,
            None => self.uniform_lanes(name, ty, line, &mut lanes)?,
        }
        let mut value = Value::of(ty);
        value.idx[..lanes.len()].copy_from_slice(&lanes);
        Ok(value)
    }
}
