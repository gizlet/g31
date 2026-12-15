//! Floating-point, nonindexed, single-target shader pairs. The vertex
//! input is a vec2 position. Optional smooth interpolation uses one
//! varying, packed to an f32 vec4. Matrices are column-major. Unsupported
//! constructs produce source-line diagnostics before a job is assembled.
mod emit;
pub use emit::{Program, Uniform, depth_restore, link, link_with_clip_distances};

use super::{MAX_DEPTH, MAX_NODES, Parser, Result, error, lex, reserve};
use crate::{Expr, Type};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    Es(u16),
    Desktop(u16),
}

impl Language {
    fn modern(self) -> bool {
        matches!(self, Self::Es(300..) | Self::Desktop(130..))
    }
    fn locations(self) -> bool {
        matches!(self, Self::Es(300..) | Self::Desktop(330))
    }
}

#[derive(Clone, Copy, Debug)]
struct Value {
    idx: [usize; 16],
    len: usize,
}

impl Value {
    fn single(i: usize) -> Self {
        Self {
            idx: [i; 16],
            len: 1,
        }
    }
    fn component(self, lane: usize) -> usize {
        self.idx[if self.len == 1 { 0 } else { lane }]
    }
}

#[derive(Clone, Copy, Debug)]
struct Decl<'a> {
    name: &'a str,
    width: usize,
    line: usize,
}

#[derive(Debug)]
pub struct Shader<'a> {
    stage: Stage,
    language: Language,
    uniforms: Vec<Decl<'a>>,
    input: Option<Decl<'a>>,
    output: Option<Decl<'a>>,
    nodes: Vec<Expr>,
    lines: Vec<usize>,
    main: Value,
    varying: Option<Value>,
    sampler: Option<&'a str>,
    uv: Option<Decl<'a>>,
    locations: [Option<u8>; 3],
    clip: [Option<usize>; 8],
}

impl Shader<'_> {
    pub fn language(&self) -> Language {
        self.language
    }
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn clip_outputs(&self) -> u8 {
        self.clip
            .iter()
            .enumerate()
            .fold(0, |mask, (i, id)| mask | (u8::from(id.is_some()) << i))
    }
}

fn width(s: &str) -> Option<usize> {
    match s {
        "float" => Some(1),
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

struct Reader<'a> {
    p: Parser<'a>,
    stage: Stage,
    language: Language,
    default_precision: bool,
    names: Vec<(&'a str, Value)>,
    uniforms: Vec<Decl<'a>>,
    input: Option<Decl<'a>>,
    output: Option<Decl<'a>>,
    uniform_words: usize,
    allow_uv: bool,
    uv: Option<Decl<'a>>,
    locations: [Option<u8>; 3],
}

impl<'a> Reader<'a> {
    fn declaration(&mut self, location: Option<u32>) -> Result<()> {
        let storage = self.p.take()?;
        let line = storage.line;
        let modern = self.language.modern();
        let vertex = self.stage == Stage::Vertex;
        let (input, output) = match storage.text {
            "attribute" if !modern && vertex => (true, false),
            "varying" if !modern => (!vertex, vertex),
            "in" if modern => (true, false),
            "out" if modern => (false, true),
            "uniform" => (false, false),
            _ => return Err(error(line, "invalid storage qualifier for this language")),
        };
        let uv = self.allow_uv
            && vertex
            && input
            && (location == Some(1) || (location.is_none() && self.input.is_some()));
        if let Some(slot) = location
            && ((slot != 0 && !uv)
                || !self.language.locations()
                || !(vertex && input || !vertex && output))
        {
            return Err(error(
                line,
                "only attribute or fragment output location 0 is supported",
            ));
        }
        let decl = self.typed_name()?;
        if (input || output) && decl.width == 16 {
            return Err(error(line, "matrix stage interfaces are unsupported"));
        }
        self.p.expect(";")?;
        if vertex && input {
            self.locations[usize::from(uv)] = location.map(|n| n as u8);
        }
        if uv {
            if decl.width != 2 || self.uv.replace(decl).is_some() {
                return Err(error(line, "expected one vec2 UV attribute"));
            }
            self.leaf(decl, 2)?;
        } else if input {
            if (vertex && decl.width != 2) || self.input.replace(decl).is_some() {
                return Err(error(
                    line,
                    "expected a single vec2 position or fragment varying",
                ));
            }
            self.leaf(decl, 0)?;
        } else if output {
            if (!vertex && decl.width != 4) || self.output.replace(decl).is_some() {
                return Err(error(line, "expected one varying or vec4 target"));
            }
        } else {
            if self.uniform_words + decl.width > 56 {
                return Err(error(line, "uniform word limit"));
            }
            self.leaf(decl, self.uniform_words + 4)?;
            self.uniforms.push(decl);
            self.uniform_words += decl.width;
        }
        Ok(())
    }

    fn leaf(&mut self, d: Decl<'a>, first: usize) -> Result<()> {
        let mut v = Value {
            idx: [0; 16],
            len: d.width,
        };
        for lane in 0..v.len {
            v.idx[lane] = self
                .p
                .push(Expr::Input(Type::F32, (first + lane) as u8), d.line)?;
        }
        self.names.push((d.name, v));
        Ok(())
    }

    fn typed_name(&mut self) -> Result<Decl<'a>> {
        let line = self.p.current().line;
        let highp = self.p.eat("highp");
        if highp && matches!(self.language, Language::Desktop(110 | 120)) {
            return Err(error(line, "precision not supported in this version"));
        }
        if !highp && !self.default_precision {
            return Err(error(line, "expected explicit highp precision"));
        }
        let ty = self.p.take()?;
        let width = if ty.text == "mat4" {
            16
        } else {
            width(ty.text).ok_or(error(line, "expected float, vector or mat4"))?
        };
        let name = self.p.name()?;
        if self.names.len() >= 256
            || self.names.iter().any(|(s, _)| *s == name)
            || self.output.is_some_and(|o| o.name == name)
        {
            return Err(error(line, "duplicate or excessive declarations"));
        }
        Ok(Decl { name, width, line })
    }

    fn expr(&mut self, minimum: u8, depth: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(error(self.p.current().line, "expression nesting limit"));
        }
        let t = self.p.take()?;
        let mut lhs = match t.text {
            "(" => {
                let v = self.expr(0, depth + 1)?;
                self.p.expect(")")?;
                v
            }
            "-" => {
                let v = self.expr(3, depth + 1)?;
                let mut result = v;
                let minus_one = self
                    .p
                    .push(Expr::Literal(Type::F32, (-1.0f32).to_bits()), t.line)?;
                for i in 0..v.len {
                    result.idx[i] = match self.p.nodes[v.idx[i]] {
                        Expr::Literal(Type::F32, bits) => self
                            .p
                            .push(Expr::Literal(Type::F32, bits ^ 0x80000000), t.line)?,
                        _ => self.p.push(Expr::FMul(v.idx[i], minus_one), t.line)?,
                    };
                }
                result
            }
            ty if width(ty).is_some() => self.constructor(width(ty).unwrap(), depth, t.line)?,
            "fma" if self.language == Language::Es(320) => {
                self.p.expect("(")?;
                let x = self.expr(0, depth + 1)?;
                self.p.expect(",")?;
                let y = self.expr(0, depth + 1)?;
                self.p.expect(",")?;
                let z = self.expr(0, depth + 1)?;
                self.p.expect(")")?;
                if x.len > 4 || x.len != y.len || y.len != z.len {
                    return Err(error(t.line, "fma argument widths differ"));
                }
                let mut result = x;
                for i in 0..x.len {
                    result.idx[i] = self
                        .p
                        .push(Expr::Fma(x.idx[i], y.idx[i], z.idx[i]), t.line)?;
                }
                result
            }
            s if s.contains('.') && s != "." => {
                let value: f32 = s
                    .parse()
                    .map_err(|_| error(t.line, "invalid float literal"))?;
                if !value.is_finite() {
                    return Err(error(t.line, "float out of range"));
                }
                Value::single(
                    self.p
                        .push(Expr::Literal(Type::F32, value.to_bits()), t.line)?,
                )
            }
            name => self
                .names
                .iter()
                .find_map(|&(s, v)| (name == s).then_some(v))
                .ok_or(error(
                    t.line,
                    "undeclared variable or unsupported expression",
                ))?,
        };
        while self.p.eat(".") {
            let sw = self.p.take()?;
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|set| sw.text.chars().all(|c| set.contains(c)));
            let alphabet = alphabet.ok_or(error(sw.line, "invalid swizzle"))?;
            if sw.text.len() > 4 || lhs.len == 1 || lhs.len > 4 {
                return Err(error(sw.line, "invalid swizzle size"));
            }
            let before = lhs;
            lhs.len = sw.text.len();
            for (i, c) in sw.text.chars().enumerate() {
                let lane = alphabet.find(c).unwrap();
                if lane >= before.len {
                    return Err(error(sw.line, "swizzle out of range"));
                }
                lhs.idx[i] = before.idx[lane];
            }
        }
        loop {
            let op = self.p.current();
            let precedence = match op.text {
                "+" | "-" => 1,
                "*" => 2,
                _ => break,
            };
            if precedence < minimum {
                break;
            }
            self.p.take()?;
            let rhs = self.expr(precedence + 1, depth + 1)?;
            if op.text == "*" && matches!((lhs.len, rhs.len), (16, 4) | (4, 16) | (16, 16)) {
                lhs = self.multiply(lhs, rhs, op.line)?;
                continue;
            }
            if lhs.len != rhs.len && lhs.len != 1 && rhs.len != 1 {
                return Err(error(op.line, "incompatible vector widths"));
            }
            let left = lhs;
            lhs.len = left.len.max(rhs.len);
            for i in 0..lhs.len {
                let (a, b) = (left.component(i), rhs.component(i));
                let n = match op.text {
                    "+" => Expr::FAdd(a, b),
                    "-" => Expr::FSub(a, b),
                    _ => Expr::FMul(a, b),
                };
                lhs.idx[i] = self.p.push(n, op.line)?;
            }
        }
        Ok(lhs)
    }

    /// A vec4 on the left is a row vector, on the right a column.
    /// Emit individual products and sums with no implicit contraction.
    fn multiply(&mut self, lhs: Value, rhs: Value, line: usize) -> Result<Value> {
        let rows = if lhs.len == 16 { 4 } else { 1 };
        let columns = if rhs.len == 16 { 4 } else { 1 };
        let mut result = Value {
            idx: [0; 16],
            len: rows * columns,
        };
        for col in 0..columns {
            for row in 0..rows {
                let mut sum = None;
                for k in 0..4 {
                    let a = lhs.idx[rows * k + row];
                    let b = rhs.idx[col * 4 + k];
                    let term = self.p.push(Expr::FMul(a, b), line)?;
                    sum = Some(if let Some(acc) = sum {
                        self.p.push(Expr::FAdd(acc, term), line)?
                    } else {
                        term
                    });
                }
                result.idx[col * rows + row] = sum.unwrap();
            }
        }
        Ok(result)
    }

    fn constructor(&mut self, n: usize, depth: usize, line: usize) -> Result<Value> {
        self.p.expect("(")?;
        let mut v = Value {
            idx: [0; 16],
            len: 0,
        };
        loop {
            if v.len == n {
                return Err(error(line, "extra constructor argument"));
            }
            let arg = self.expr(0, depth + 1)?;
            if arg.len > 4 {
                return Err(error(line, "matrix conversion unsupported"));
            }
            let count = arg.len.min(n - v.len);
            v.idx[v.len..v.len + count].copy_from_slice(&arg.idx[..count]);
            v.len += count;
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        if v.len == 1 {
            v.idx = [v.idx[0]; 16];
            v.len = n;
        }
        if v.len != n {
            return Err(error(line, "not enough constructor components"));
        }
        Ok(v)
    }

    fn parse(mut self) -> Result<Shader<'a>> {
        let clip_supported =
            self.stage == Stage::Vertex && matches!(self.language, Language::Desktop(130..));
        let mut bound = None;
        let mut clip = [None; 8];
        while self.p.current().text != "void" {
            let ahead = &self.p.tokens[self.p.at..];
            if clip_supported
                && ahead.len() >= 3
                && ahead[0].text == "out"
                && ahead[1].text == "float"
                && ahead[2].text == "gl_ClipDistance"
            {
                let line = ahead[0].line;
                for t in ["out", "float", "gl_ClipDistance", "["] {
                    self.p.expect(t)?;
                }
                let n = self.p.decimal()?;
                if !(1..=8).contains(&n) || bound.replace(n).is_some() {
                    return Err(error(line, "invalid clip distance array"));
                }
                self.p.expect("]")?;
                self.p.expect(";")?;
                continue;
            }
            if self.p.eat("precision") {
                if matches!(self.language, Language::Desktop(110 | 120)) {
                    return Err(error(self.p.current().line, "precision not supported"));
                }
                self.p.expect("highp")?;
                self.p.expect("float")?;
                self.p.expect(";")?;
                self.default_precision = true;
                continue;
            }
            let location = if self.p.eat("layout") {
                self.p.expect("(")?;
                self.p.expect("location")?;
                self.p.expect("=")?;
                let n = self.p.decimal()?;
                self.p.expect(")")?;
                Some(n)
            } else {
                None
            };
            self.declaration(location)?;
        }
        self.p.expect("void")?;
        self.p.expect("main")?;
        self.p.expect("(")?;
        self.p.eat("void");
        self.p.expect(")")?;
        self.p.expect("{")?;
        let mut main = None;
        let mut varying = None;
        while !self.p.eat("}") {
            let t = self.p.current();
            if t.text == "gl_ClipDistance" {
                if !clip_supported {
                    return Err(error(
                        t.line,
                        "clip distance not supported for this language or stage",
                    ));
                }
                self.p.take()?;
                self.p.expect("[")?;
                let index = self.p.decimal()?;
                if index >= bound.unwrap_or(8) {
                    return Err(error(t.line, "clip distance index out of range"));
                }
                self.p.expect("]")?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                if value.len != 1 || clip[index as usize].replace(value.idx[0]).is_some() {
                    return Err(error(
                        t.line,
                        "expected one scalar assignment to clip distance",
                    ));
                }
            } else if t.text == "highp" || t.text == "mat4" || width(t.text).is_some() {
                let d = self.typed_name()?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                if value.len != d.width {
                    return Err(error(t.line, "local variable type mismatch"));
                }
                self.names.push((d.name, value));
            } else {
                let target = self.p.take()?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                let declared = self.output.filter(|d| d.name == target.text);
                let (slot, expected) = match self.stage {
                    Stage::Vertex if target.text == "gl_Position" => (&mut main, 4),
                    Stage::Vertex if declared.is_some() => (&mut varying, declared.unwrap().width),
                    Stage::Fragment
                        if declared.is_some()
                            || (!self.language.modern() && target.text == "gl_FragColor") =>
                    {
                        (&mut main, 4)
                    }
                    _ => return Err(error(t.line, "assignment to undeclared shader output")),
                };
                if value.len != expected || slot.replace(value).is_some() {
                    return Err(error(t.line, "invalid or repeated output assignment"));
                }
            }
            self.p.expect(";")?;
        }
        let tail = self.p.current();
        if !tail.text.is_empty() {
            return Err(error(tail.line, "extra tokens after main"));
        }
        let main = main.ok_or(error(tail.line, "missing shader output"))?;
        if self.stage == Stage::Vertex {
            if self.input.is_none() {
                return Err(error(tail.line, "missing vec2 position attribute"));
            }
            if self.output.is_some() && varying.is_none() {
                return Err(error(tail.line, "missing varying assignment"));
            }
        }
        Ok(Shader {
            stage: self.stage,
            language: self.language,
            uniforms: self.uniforms,
            input: self.input,
            output: self.output,
            nodes: self.p.nodes,
            lines: self.p.lines,
            main,
            varying,
            sampler: None,
            uv: self.uv,
            locations: self.locations,
            clip,
        })
    }
}

fn preamble(source: &str) -> Result<(Parser<'_>, Language)> {
    let mut p = Parser {
        tokens: lex(source)?,
        at: 0,
        version: 0,
        names: Vec::new(),
        nodes: reserve(MAX_NODES).map_err(|_| error(1, "out of memory"))?,
        lines: reserve(MAX_NODES).map_err(|_| error(1, "out of memory"))?,
    };
    let first = p.current().line;
    p.expect("#")?;
    p.expect("version")?;
    let version = p.decimal()?;
    let language = match version {
        100 => Language::Es(100),
        300 | 310 | 320 => {
            p.expect("es")?;
            Language::Es(version as u16)
        }
        110 | 120 | 130 | 140 | 150 | 330 => {
            if version >= 150 {
                p.eat("core");
            }
            Language::Desktop(version as u16)
        }
        _ => return Err(error(first, "unsupported graphics language version")),
    };
    if p.tokens[p.at - 1].line != first || p.current().line == first {
        return Err(error(first, "malformed version directive"));
    }
    Ok((p, language))
}

pub fn compile_shader(stage: Stage, source: &str) -> Result<Shader<'_>> {
    compile_inputs(stage, source, false)
}

/// Opt-in two-attribute vertex profile. The second vec2 is supplied by
/// the raster draw's UV snapshot, and is not fetched from the position.
pub fn compile_uv_vertex(source: &str) -> Result<Shader<'_>> {
    compile_inputs(Stage::Vertex, source, true)
}

fn compile_inputs(stage: Stage, source: &str, allow_uv: bool) -> Result<Shader<'_>> {
    let (p, language) = preamble(source)?;
    let default_precision = !matches!(language, Language::Es(_)) || stage == Stage::Vertex;
    Reader {
        p,
        stage,
        language,
        default_precision,
        names: reserve(256).map_err(|_| error(1, "out of memory"))?,
        uniforms: reserve(56).map_err(|_| error(1, "out of memory"))?,
        input: None,
        output: None,
        uniform_words: 0,
        allow_uv,
        uv: None,
        locations: [None; 3],
    }
    .parse()
}

/// Opt-in sampled profile. A single smooth vec2 varying supplies normalized
/// coordinates. Unit zero is selected by the caller, with an optional
/// multiplicative vec4 tint. GLSL 1.10/1.20 and ES 1.00 use texture2D.
pub fn compile_sampled_fragment(source: &str) -> Result<Shader<'_>> {
    let (mut p, language) = preamble(source)?;
    let modern = language.modern();
    let mut default_float = matches!(language, Language::Desktop(_));
    let mut input = None;
    let mut output = None;
    let mut tint: Option<Decl<'_>> = None;
    let mut sampler = None;
    let mut names = reserve(4).map_err(|_| error(1, "out of memory"))?;
    while p.current().text != "void" {
        let line = p.current().line;
        if p.eat("precision") {
            if matches!(language, Language::Desktop(110 | 120)) {
                return Err(error(line, "unexpected precision"));
            }
            if !matches!(p.take()?.text, "highp" | "mediump" | "lowp") {
                return Err(error(line, "invalid default precision"));
            }
            p.expect("float")?;
            p.expect(";")?;
            default_float = true;
            continue;
        }
        let located = p.eat("layout");
        if located {
            if !language.locations() {
                return Err(error(line, "output location not supported"));
            }
            for token in ["(", "location", "=", "0", ")"] {
                p.expect(token)?;
            }
        }
        let storage = p.take()?.text;
        if located && storage != "out" {
            return Err(error(line, "expected output location"));
        }
        let precision = matches!(p.current().text, "highp" | "mediump" | "lowp");
        if precision {
            if matches!(language, Language::Desktop(110 | 120)) {
                return Err(error(line, "unexpected precision"));
            }
            p.take()?;
        }
        let ty = p.take()?.text;
        if ty != "sampler2D" && !precision && !default_float {
            return Err(error(line, "floating-point precision missing"));
        }
        let name = p.name()?;
        if names.contains(&name) || matches!(name, "sampler2D" | "texture" | "texture2D") {
            return Err(error(line, "invalid sampled interface name"));
        }
        p.expect(";")?;
        let decl = Decl {
            name,
            width: width(ty).unwrap_or(0),
            line,
        };
        match (storage, ty) {
            ("in", "vec2") if modern && input.is_none() => input = Some(decl),
            ("varying", "vec2") if !modern && input.is_none() => input = Some(decl),
            ("uniform", "sampler2D") if sampler.is_none() => sampler = Some(name),
            ("uniform", "vec4") if tint.is_none() => tint = Some(decl),
            ("out", "vec4") if modern && output.is_none() => output = Some(decl),
            _ => return Err(error(line, "unsupported sampled interface")),
        }
        names.push(name);
    }
    let input = input.ok_or(error(1, "missing vec2 varying"))?;
    let sampler = sampler.ok_or(error(1, "missing sampler2D"))?;
    let target = if modern {
        output.ok_or(error(1, "missing vec4 output"))?.name
    } else {
        "gl_FragColor"
    };
    p.expect("void")?;
    p.expect("main")?;
    p.expect("(")?;
    p.eat("void");
    p.expect(")")?;
    p.expect("{")?;
    let line = p.current().line;
    if p.take()?.text != target {
        return Err(error(line, "unknown color output"));
    }
    p.expect("=")?;
    let leading = tint.is_some_and(|t| t.name == p.current().text);
    if leading {
        p.take()?;
        p.expect("*")?;
    }
    p.expect(if modern { "texture" } else { "texture2D" })?;
    p.expect("(")?;
    if p.name()? != sampler {
        return Err(error(line, "unknown sampler"));
    }
    p.expect(",")?;
    if p.name()? != input.name {
        return Err(error(line, "unknown texture coordinates"));
    }
    p.expect(")")?;
    let trailing = p.eat("*");
    if trailing && (leading || Some(p.name()?) != tint.map(|t| t.name)) {
        return Err(error(line, "unknown tint or unsupported product"));
    }
    p.expect(";")?;
    p.expect("}")?;
    if !p.current().text.is_empty() {
        return Err(error(p.current().line, "unexpected trailing tokens"));
    }
    let mut uniforms = reserve(1).map_err(|_| error(1, "out of memory"))?;
    let use_tint = leading || trailing;
    if use_tint {
        uniforms.push(tint.ok_or(error(line, "missing texture tint"))?);
    }
    // TEXS consumes uv.xy, then replaces the interpolation lanes with
    // the sampled color. Selectors in the post-sample DAG read that vector.
    let mut result = Value {
        idx: [0; 16],
        len: 4,
    };
    for (i, node) in result.idx[..4].iter_mut().enumerate() {
        let channel = p.push(Expr::Input(Type::F32, i as u8), line)?;
        *node = if use_tint {
            let factor = p.push(Expr::Input(Type::F32, 4 + i as u8), line)?;
            p.push(Expr::FMul(channel, factor), line)?
        } else {
            channel
        };
    }
    Ok(Shader {
        stage: Stage::Fragment,
        language,
        uniforms,
        input: Some(input),
        output,
        nodes: p.nodes,
        lines: p.lines,
        main: result,
        varying: None,
        sampler: Some(sampler),
        uv: None,
        locations: [None; 3],
        clip: [None; 8],
    })
}
