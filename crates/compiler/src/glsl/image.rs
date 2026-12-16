//! A write-only RGBA8 image and an optional read-only source. Both use
//! global XY. Each invocation reads its own texel before the terminal store.
use super::{MAX_DEPTH, MAX_NODES, Parser, Result, Type, Uniform, error, reserve};
use g31_bifrost::image::{Expr, Kernel, MAX_INPUT_WORDS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInput<'a> {
    pub name: &'a str,
    pub location: u8,
    pub binding: u32,
}

#[derive(Debug)]
pub struct ImageStore<'a> {
    /// Declared source, including an unused binding that the linker must validate.
    pub source: Option<ImageInput<'a>>,
    pub kernel: Kernel,
    pub version: u16,
    pub local_size: [u32; 3],
    pub name: &'a str,
    pub location: u8,
    pub binding: u32,
    pub uniforms: Vec<Uniform<'a>>,
}

#[derive(Clone, Copy)]
struct Value {
    lanes: [usize; 4],
    len: usize,
}
impl Value {
    fn scalar(x: usize) -> Self {
        Self {
            lanes: [x; 4],
            len: 1,
        }
    }
    fn get(self, i: usize) -> usize {
        self.lanes[if self.len == 1 { 0 } else { i }]
    }
}

const SLOTS: usize = 62;
#[derive(Clone, Copy)]
struct Decl<'a> {
    name: &'a str,
    location: Option<u8>,
    image: Option<u32>,
}
struct Reader<'a> {
    p: Parser<'a>,
    nodes: Vec<Expr>,
    locals: Vec<(&'a str, Value)>,
    coord: Option<&'a str>,
    image: &'a str,
    source: Option<&'a str>,
    loaded: Option<Value>,
}
fn width(ty: &str) -> Option<usize> {
    match ty {
        "float" => Some(1),
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}
fn identifier<'a>(p: &mut Parser<'a>) -> Result<&'a str> {
    let language = super::graphics::Language::Es(p.version);
    let line = p.current().line;
    let s = language.identifier(p)?;
    // ESSL 3.10/3.20 §3.6. The shared declaration parser already
    // handles type names and the common arithmetic/control keywords.
    if matches!(
        s,
        "imageStore"
            | "imageLoad"
            | "barrier"
            | "fma"
            | "continue"
            | "centroid"
            | "patch"
            | "sample"
            | "precise"
            | "inout"
            | "noperspective"
            | "subroutine"
            | "common"
            | "partition"
            | "active"
            | "asm"
            | "class"
            | "union"
            | "enum"
            | "typedef"
            | "template"
            | "this"
            | "resource"
            | "goto"
            | "inline"
            | "noinline"
            | "public"
            | "static"
            | "extern"
            | "external"
            | "interface"
            | "superp"
            | "input"
            | "output"
            | "filter"
            | "sizeof"
            | "cast"
            | "namespace"
            | "using"
            | "row_major"
    ) {
        return Err(error(line, "reserved image shader name"));
    }
    Ok(s)
}
fn claim(mask: &mut u64, explicit: Option<u8>, line: usize) -> Result<u8> {
    let loc = explicit.unwrap_or_else(|| mask.trailing_ones() as u8);
    if usize::from(loc) >= SLOTS || *mask & (1u64 << loc) != 0 {
        return Err(error(line, "invalid or repeated compute uniform location"));
    }
    *mask |= 1u64 << loc;
    Ok(loc)
}

pub(super) fn compile(mut p: Parser<'_>) -> Result<ImageStore<'_>> {
    let mut local = None;
    let mut decls = Vec::new();
    let mut image = None;
    let mut source = None;
    let mut has_precision = false;
    let mut mask = 0u64;
    while p.current().text != "void" {
        let line = p.current().line;
        if p.eat("precision") {
            p.expect("highp")?;
            match p.take()?.text {
                "float" | "int" => (),
                "image2D" => has_precision = true,
                _ => return Err(error(line, "invalid compute precision")),
            }
            p.expect(";")?;
            continue;
        }
        let (mut binding, mut location, mut rgba) = (None, None, false);
        if p.eat("layout") {
            p.expect("(")?;
            if p.current().text.starts_with("local_size_") {
                if local.replace(p.workgroup(2)?).is_some() {
                    return Err(error(line, "duplicate compute local size"));
                }
                continue;
            }
            loop {
                match p.take()?.text {
                    "rgba8" if !rgba => rgba = true,
                    "binding" if binding.is_none() => {
                        p.expect("=")?;
                        binding = Some(p.decimal()?);
                    }
                    "location" if location.is_none() => {
                        p.expect("=")?;
                        let index = u8::try_from(p.decimal()?)
                            .map_err(|_| error(line, "invalid image uniform location"))?;
                        location = Some(claim(&mut mask, Some(index), line)?);
                    }
                    _ => return Err(error(line, "unsupported or duplicate image layout")),
                }
                if !p.eat(",") {
                    break;
                }
            }
            p.expect(")")?;
        }
        let (mut access, mut high, mut uniform) = (None, false, false);
        loop {
            match p.current().text {
                "readonly" | "writeonly" if access.is_none() => access = Some(p.take()?.text),
                "uniform" if !uniform => {
                    p.take()?;
                    uniform = true;
                }
                "highp" if !high => {
                    p.take()?;
                    high = true;
                }
                _ => break,
            }
        }
        let ty = p.take()?;
        if !uniform {
            return Err(error(line, "expected a uniform declaration"));
        }
        let unit = match (ty.text, access) {
            ("float", None) if !rgba && binding.is_none() => None,
            ("image2D", Some(role)) if rgba && (high || has_precision) => {
                let resource = if role == "readonly" {
                    &mut source
                } else {
                    &mut image
                };
                if resource.replace(decls.len()).is_some() {
                    return Err(error(
                        line,
                        "only one image of each access mode is supported",
                    ));
                }
                Some(binding.unwrap_or(0))
            }
            _ => {
                return Err(error(
                    ty.line,
                    "expected highp readonly or writeonly rgba8 image2D or scalar float",
                ));
            }
        };
        let name = identifier(&mut p)?;
        if decls.len() >= SLOTS || decls.iter().any(|d: &Decl<'_>| d.name == name) {
            return Err(error(line, "duplicate or excessive image uniforms"));
        }
        p.expect(";")?;
        decls.push(Decl {
            name,
            location,
            image: unit,
        });
    }
    let line = p.current().line;
    let image = image.ok_or(error(line, "missing image declaration"))?;
    let local_size = local.ok_or(error(line, "missing compute local size"))?;
    let budget = p.tokens.len().min(MAX_NODES);
    let mut r = Reader {
        p,
        nodes: reserve(budget).map_err(|_| error(line, "out of memory"))?,
        locals: Vec::new(),
        coord: None,
        image: decls[image].name,
        source: source.map(|i| decls[i].name),
        loaded: None,
    };
    let mut locations = Vec::new();
    let mut uniforms = Vec::new();
    for d in &decls {
        let at = match d.location {
            Some(at) => at,
            None => claim(&mut mask, None, line)?,
        };
        locations.push(at);
        if d.image.is_none() {
            // Compact hardware input words independently of sparse GL locations.
            let id = r.node(Expr::Uniform(uniforms.len() as u8), line)?;
            r.locals.push((d.name, Value::scalar(id)));
            uniforms.push(Uniform {
                name: d.name,
                location: at,
                ty: Type::F32,
            });
        }
    }
    let outputs = r.body()?;
    // Only active uniforms participate in the executable. Visit every
    // input before remapping to preserve declaration order.
    let mut live = vec![false; r.nodes.len()];
    for i in outputs {
        live[i] = true;
    }
    for (i, e) in r.nodes.iter().enumerate().rev() {
        if !live[i] {
            continue;
        }
        match *e {
            Expr::Add(a, b) | Expr::Mul(a, b) | Expr::Sub(a, b) => {
                live[a] = true;
                live[b] = true;
            }
            Expr::Fma(a, b, c) => {
                live[a] = true;
                live[b] = true;
                live[c] = true;
            }
            _ => (),
        }
    }
    let mut active = 0u8;
    for (i, e) in r.nodes.iter_mut().take(uniforms.len()).enumerate() {
        if live[i] {
            *e = Expr::Uniform(active);
            active += 1;
        } else {
            *e = Expr::Literal(0);
        }
    }
    let mut ordinal = 0;
    uniforms.retain(|_| {
        ordinal += 1;
        live[ordinal - 1]
    });
    if uniforms.len() > MAX_INPUT_WORDS {
        return Err(error(line, "too many image kernel input words"));
    }
    let kernel =
        Kernel::new(&r.nodes, outputs).map_err(|_| error(line, "image kernel lowering failed"))?;
    let source = source.map(|i| ImageInput {
        name: decls[i].name,
        location: locations[i],
        binding: decls[i].image.unwrap(),
    });
    Ok(ImageStore {
        kernel,
        source,
        version: r.p.version,
        local_size,
        name: r.image,
        location: locations[image],
        binding: decls[image].image.unwrap(),
        uniforms,
    })
}

impl Reader<'_> {
    fn node(&mut self, e: Expr, line: usize) -> Result<usize> {
        if self.nodes.len() >= MAX_NODES {
            return Err(error(line, "image color expression too large"));
        }
        self.nodes.push(e);
        Ok(self.nodes.len() - 1)
    }

    fn coordinate(&mut self) -> Result<()> {
        if self.coord == Some(self.p.current().text) {
            self.p.take()?;
        } else {
            self.p.expect("ivec2")?;
            self.p.expect("(")?;
            self.p.expect("gl_GlobalInvocationID")?;
            self.p.expect(".")?;
            self.xy()?;
            self.p.expect(")")?;
        }
        while self.p.eat(".") {
            self.xy()?;
        }
        Ok(())
    }

    fn xy(&mut self) -> Result<()> {
        let pair = self.p.take()?;
        match pair.text {
            "xy" | "rg" | "st" => Ok(()),
            _ => Err(error(
                pair.line,
                "expected invocation coordinates in XY order",
            )),
        }
    }
    fn load(&mut self, line: usize) -> Result<Value> {
        self.p.expect("(")?;
        if Some(self.p.take()?.text) != self.source {
            return Err(error(line, "expected the read-only image uniform"));
        }
        self.p.expect(",")?;
        self.coordinate()?;
        self.p.expect(")")?;
        // The straight-line body has no stores or barriers before this
        // point. Identical reads may share their four channel nodes.
        if let Some(value) = self.loaded {
            return Ok(value);
        }
        let mut value = Value {
            lanes: [0; 4],
            len: 4,
        };
        for (i, lane) in value.lanes.iter_mut().enumerate() {
            *lane = self.node(Expr::Load(i as u8), line)?;
        }
        self.loaded = Some(value);
        Ok(value)
    }
    fn component(&mut self, axis: &str, line: usize) -> Result<usize> {
        self.node(
            match axis {
                "x" | "r" => Expr::X,
                "y" | "g" => Expr::Y,
                _ => return Err(error(line, "expected X or Y invocation coordinate")),
            },
            line,
        )
    }
    fn color(&mut self, min: u8, d: usize) -> Result<Value> {
        let t = self.p.take()?;
        if d >= MAX_DEPTH {
            return Err(error(t.line, "image expression nesting limit"));
        }
        let mut lhs = match t.text {
            "imageLoad" => self.load(t.line)?,
            "(" => {
                let v = self.color(0, d + 1)?;
                self.p.expect(")")?;
                v
            }
            "-" => {
                let mut v = self.color(3, d + 1)?;
                let minus = self.node(Expr::Literal((-1f32).to_bits()), t.line)?;
                for id in &mut v.lanes[..v.len] {
                    *id = self.node(Expr::Mul(*id, minus), t.line)?;
                }
                v
            }
            "fma" if self.p.version == 320 => {
                self.p.expect("(")?;
                let mut a = self.color(0, d + 1)?;
                self.p.expect(",")?;
                let b = self.color(0, d + 1)?;
                self.p.expect(",")?;
                let c = self.color(0, d + 1)?;
                self.p.expect(")")?;
                if a.len != b.len || a.len != c.len {
                    return Err(error(t.line, "mismatched fma widths"));
                }
                for j in 0..a.len {
                    a.lanes[j] =
                        self.node(Expr::Fma(a.lanes[j], b.lanes[j], c.lanes[j]), t.line)?;
                }
                a
            }
            ty if width(ty).is_some() => {
                let n = width(ty).unwrap();
                self.p.expect("(")?;
                let mut v = Value {
                    lanes: [0; 4],
                    len: 0,
                };
                loop {
                    let token = self.p.current();
                    if v.len == n {
                        return Err(error(token.line, "excess constructor component"));
                    }
                    let arg = if token.text == "gl_GlobalInvocationID"
                        || Some(token.text) == self.coord
                    {
                        self.p.take()?;
                        if n == 1 {
                            self.p.expect(".")?;
                            let axis = self.p.take()?;
                            Value::scalar(self.component(axis.text, axis.line)?)
                        } else {
                            if token.text == "gl_GlobalInvocationID" || self.p.current().text == "."
                            {
                                self.p.expect(".")?;
                                self.p.expect("xy")?;
                            }
                            Value {
                                lanes: [
                                    self.node(Expr::X, t.line)?,
                                    self.node(Expr::Y, t.line)?,
                                    0,
                                    0,
                                ],
                                len: 2,
                            }
                        }
                    } else {
                        self.color(0, d + 1)?
                    };
                    let count = arg.len.min(n - v.len);
                    v.lanes[v.len..v.len + count].copy_from_slice(&arg.lanes[..count]);
                    v.len += count;
                    if !self.p.eat(",") {
                        break;
                    }
                }
                self.p.expect(")")?;
                if v.len == 1 {
                    v.lanes = [v.lanes[0]; 4];
                    v.len = n;
                }
                if v.len != n {
                    return Err(error(t.line, "too few image color components"));
                }
                v
            }
            s if s.contains('.') && s != "." => {
                let value = s
                    .parse::<f32>()
                    .map_err(|_| error(t.line, "invalid color literal"))?;
                if !value.is_finite() {
                    return Err(error(t.line, "color literal out of range"));
                }
                Value::scalar(self.node(Expr::Literal(value.to_bits()), t.line)?)
            }
            s => self
                .locals
                .iter()
                .find_map(|&(name, v)| (name == s).then_some(v))
                .ok_or(error(t.line, "expected a declared floating operand"))?,
        };
        while self.p.eat(".") {
            let sw = self.p.take()?;
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|s| sw.text.chars().all(|c| s.contains(c)))
                .ok_or(error(sw.line, "invalid image swizzle"))?;
            if lhs.len == 1 || sw.text.len() > 4 {
                return Err(error(sw.line, "invalid image swizzle width"));
            }
            let old = lhs;
            lhs.len = sw.text.len();
            for (j, c) in sw.text.chars().enumerate() {
                let index = alphabet.find(c).unwrap();
                if index >= old.len {
                    return Err(error(sw.line, "color component out of range"));
                }
                lhs.lanes[j] = old.lanes[index];
            }
        }
        loop {
            let op = self.p.current();
            let prec = match op.text {
                "+" | "-" => 1,
                "*" => 2,
                _ => break,
            };
            if prec < min {
                break;
            }
            self.p.take()?;
            let rhs = self.color(prec + 1, d + 1)?;
            if lhs.len != rhs.len && lhs.len != 1 && rhs.len != 1 {
                return Err(error(op.line, "incompatible image vector widths"));
            }
            let old = lhs;
            lhs.len = lhs.len.max(rhs.len);
            for j in 0..lhs.len {
                let (a, b) = (old.get(j), rhs.get(j));
                lhs.lanes[j] = self.node(
                    match op.text {
                        "+" => Expr::Add(a, b),
                        "-" => Expr::Sub(a, b),
                        _ => Expr::Mul(a, b),
                    },
                    op.line,
                )?;
            }
        }
        Ok(lhs)
    }

    fn body(&mut self) -> Result<[usize; 4]> {
        self.p.expect("void")?;
        self.p.expect("main")?;
        self.p.expect("(")?;
        self.p.eat("void");
        self.p.expect(")")?;
        self.p.expect("{")?;
        while !self.p.eat("imageStore") {
            self.p.eat("highp");
            let ty = self.p.take()?;
            let name = identifier(&mut self.p)?;
            if self.locals.len() >= 256
                || name == self.image
                || Some(name) == self.source
                || Some(name) == self.coord
                || self.locals.iter().any(|(s, _)| *s == name)
            {
                return Err(error(ty.line, "duplicate or excessive image local"));
            }
            self.p.expect("=")?;
            if ty.text == "ivec2" && self.coord.is_none() {
                self.coordinate()?;
                self.coord = Some(name);
            } else {
                let n = width(ty.text).ok_or(error(
                    ty.line,
                    "expected a floating local or invocation coordinates",
                ))?;
                let color = self.color(0, 0)?;
                if color.len != n {
                    return Err(error(ty.line, "incorrect local color width"));
                }
                self.locals.push((name, color));
            }
            self.p.expect(";")?;
        }
        let line = self.p.current().line;
        self.p.expect("(")?;
        if self.p.take()?.text != self.image {
            return Err(error(line, "unknown image uniform"));
        }
        self.p.expect(",")?;
        self.coordinate()?;
        self.p.expect(",")?;
        let value = self.color(0, 0)?;
        self.p.expect(")")?;
        self.p.expect(";")?;
        self.p.expect("}")?;
        if value.len != 4 || !self.p.current().text.is_empty() {
            return Err(error(line, "expected a single vec4 image store"));
        }
        Ok(value.lanes)
    }
}
