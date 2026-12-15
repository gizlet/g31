use super::super::geometry::syntax::{identifier, parse};
use super::*;
use graph::{Build, Graph, Node};

struct Header<'a> {
    vertices: u32,
    mode: Option<Mode>,
    counter: Option<(&'a str, &'a str)>,
    varying: Option<&'a str>,
    flat: bool,
    point_size: bool,
}

fn layout<'a>(p: &mut Parser<'a>, control: bool) -> Result<Header<'a>> {
    let version = p.current().line;
    for word in ["#", "version", "320", "es"] {
        p.expect(word)?
    }
    p.version = 320;
    if p.tokens[p.at - 1].line != version || p.current().line == version {
        return Err(error(version, "malformed ES 320 version directive"));
    }
    let mut header = Header {
        vertices: 0,
        mode: None,
        counter: None,
        varying: None,
        flat: false,
        point_size: false,
    };
    while p.eat("#") {
        let line = p.tokens[p.at - 1].line;
        p.expect("extension")?;
        if control
            || !matches!(
                p.take()?.text,
                "GL_EXT_tessellation_point_size" | "GL_OES_tessellation_point_size"
            )
        {
            return Err(error(line, "unsupported tessellation extension"));
        }
        p.expect(":")?;
        header.point_size = match p.take()?.text {
            "require" | "enable" => true,
            "disable" => false,
            _ => return Err(error(line, "unsupported extension directive")),
        };
        if p.tokens[p.at - 1].line != line || p.current().line == line {
            return Err(error(line, "malformed extension directive"));
        }
    }
    let (mut domain, mut spacing, mut clockwise, mut points) = (None, None, None, false);
    while p.current().text != "void" {
        let line = p.current().line;
        if p.eat("precision") {
            p.expect("highp")?;
            if !p.eat("float") {
                p.expect("int")?
            }
        } else if p.eat("layout") {
            p.expect("(")?;
            if matches!(p.current().text, "binding" | "std430") {
                if !control || header.counter.is_some() {
                    return Err(error(
                        line,
                        "only a single control counter block is supported",
                    ));
                }
                let std = p.eat("std430");
                if std {
                    p.expect(",")?
                }
                for word in ["binding", "=", "0"] {
                    p.expect(word)?
                }
                if !std {
                    p.expect(",")?;
                    p.expect("std430")?
                }
                p.expect(")")?;
                p.expect("buffer")?;
                let block = identifier(p)?;
                p.expect("{")?;
                p.eat("highp");
                p.expect("uint")?;
                let name = identifier(p)?;
                if block == name {
                    return Err(error(line, "duplicate counter name"));
                }
                p.expect(";")?;
                p.expect("}")?;
                header.counter = Some((block, name));
            } else if control {
                p.expect("vertices")?;
                p.expect("=")?;
                let count = p.decimal()?;
                if header.vertices != 0 || !(1..=32).contains(&count) {
                    return Err(error(line, "invalid or repeated control patch size"));
                }
                header.vertices = count;
                p.expect(")")?;
                p.expect("out")?;
            } else {
                loop {
                    let t = p.take()?;
                    match t.text {
                        kind @ ("triangles" | "quads" | "isolines") if domain.is_none() => {
                            domain = Some(match kind {
                                "triangles" => Domain::Triangles,
                                "quads" => Domain::Quads,
                                _ => Domain::Isolines,
                            })
                        }
                        kind @ ("equal_spacing"
                        | "fractional_even_spacing"
                        | "fractional_odd_spacing")
                            if spacing.is_none() =>
                        {
                            spacing = Some(match kind {
                                "equal_spacing" => Spacing::Equal,
                                "fractional_even_spacing" => Spacing::Even,
                                _ => Spacing::Odd,
                            })
                        }
                        kind @ ("cw" | "ccw") if clockwise.is_none() => {
                            clockwise = Some(kind == "cw")
                        }
                        "point_mode" if !points => points = true,
                        _ => {
                            return Err(error(
                                t.line,
                                "invalid or duplicate tessellation input layout",
                            ));
                        }
                    }
                    if !p.eat(",") {
                        break;
                    }
                }
                p.expect(")")?;
                p.expect("in")?;
            }
        } else if !control && header.varying.is_none() {
            header.flat = p.eat("flat");
            if !header.flat {
                p.eat("smooth");
            }
            p.expect("out")?;
            p.eat("highp");
            p.expect("vec4")?;
            header.varying = Some(identifier(p)?);
        } else {
            return Err(error(line, "unsupported tessellation interface"));
        }
        p.expect(";")?;
    }
    if control {
        if header.vertices == 0 {
            return Err(error(p.current().line, "missing output patch size"));
        }
    } else {
        header.mode = Some(Mode {
            domain: domain.ok_or(error(p.current().line, "missing evaluation domain"))?,
            spacing: spacing.unwrap_or(Spacing::Equal),
            clockwise: clockwise.unwrap_or(false),
            points,
        });
    }
    for word in ["void", "main", "("] {
        p.expect(word)?
    }
    p.eat("void");
    p.expect(")")?;
    p.expect("{")?;
    if let Some((_, counter)) = header.counter {
        p.expect("atomicAdd")?;
        p.expect("(")?;
        if p.take()?.text != counter {
            return Err(error(p.current().line, "expected control counter member"));
        }
        for word in [",", "1u", ")", ";"] {
            p.expect(word)?
        }
    }
    Ok(header)
}

struct Reader<'a> {
    p: Parser<'a>,
    h: Header<'a>,
    values: Build,
    vars: Vec<(&'a str, Data<usize>, bool)>,
    position: Option<[usize; 4]>,
    tint: Option<[usize; 4]>,
    size: Option<usize>,
    levels: [Option<usize>; 6],
    budget: usize,
}

fn level(outer: bool, index: u32, line: usize) -> Result<usize> {
    match (outer, index) {
        (true, 0..4) => Ok(index as usize),
        (false, 0..2) => Ok(index as usize + 4),
        _ => Err(error(line, "tessellation level index out of bounds")),
    }
}

impl<'a> Reader<'a> {
    fn expression(&mut self) -> Result<Data<usize>> {
        let control = self.h.vertices != 0;
        let b = &self.values;
        let access = |source: Access<'a, usize>, line| {
            Ok(match source {
                Access::Name("gl_PrimitiveID") => Data::scalar(Ty::Int, b.push(Node::Patch)),
                Access::Name("gl_PatchVerticesIn") | Access::Length => {
                    Data::scalar(Ty::Int, b.push(Node::Count))
                }
                Access::Name("gl_InvocationID") if control => {
                    Data::scalar(Ty::Int, b.push(Node::Invocation))
                }
                Access::Name("gl_TessCoord") if !control => Data {
                    ty: Ty::Float(3),
                    v: std::array::from_fn(|i| b.push(Node::Coord((i % 3) as u8))),
                    number: None,
                },
                Access::Name(name) => {
                    self.vars
                        .iter()
                        .rev()
                        .find(|v| v.0 == name)
                        .ok_or(error(line, "unknown tessellation value"))?
                        .1
                }
                Access::Level(outer, index) if !control => Data::scalar(
                    Ty::Float(1),
                    b.push(Node::Level(level(outer, index, line)?)),
                ),
                Access::Level(..) => {
                    return Err(error(line, "control level reads require synchronization"));
                }
                Access::Position(index) => {
                    let vertex = if let Some(n) = index.number.filter(|n| (0..32).contains(n)) {
                        Some(n as u32)
                    } else if control && index.ty == Ty::Int && b.invocation(index.v[0]) {
                        None
                    } else {
                        return Err(error(
                            line,
                            "expected constant gl_in index or gl_InvocationID",
                        ));
                    };
                    Data {
                        ty: Ty::Float(4),
                        v: std::array::from_fn(|i| {
                            b.push(Node::Position {
                                vertex,
                                lane: i as u8,
                            })
                        }),
                        number: None,
                    }
                }
            })
        };
        Expression {
            p: &mut self.p,
            b,
            budget: &mut self.budget,
            resolve: &access,
        }
        .expr(0, 0)
    }

    fn declare(
        &mut self,
        name: &'a str,
        value: Data<usize>,
        constant: bool,
        line: usize,
    ) -> Result<()> {
        if self.vars.len() >= 128
            || self.vars.iter().any(|v| v.0 == name)
            || self.h.varying == Some(name)
            || self.h.counter.is_some_and(|(_, n)| n == name)
        {
            return Err(error(
                line,
                "duplicate tessellation name or declaration limit",
            ));
        }
        self.vars.push((name, value, constant));
        Ok(())
    }

    fn block(&mut self, level_block: bool, depth: usize) -> Result<()> {
        let scope = self.vars.len();
        while !self.p.eat("}") {
            let line = self.p.current().line;
            if depth >= 16 || self.budget == 0 {
                return Err(error(line, "tessellation statement limit"));
            }
            self.budget -= 1;
            let control = self.h.vertices != 0;
            if self.p.eat("if") {
                if !control || level_block {
                    return Err(error(line, "expected a single invocation-zero level block"));
                }
                self.p.expect("(")?;
                if self.p.eat("0") {
                    self.p.expect("==")?;
                    self.p.expect("gl_InvocationID")?
                } else {
                    self.p.expect("gl_InvocationID")?;
                    self.p.expect("==")?;
                    self.p.expect("0")?
                }
                self.p.expect(")")?;
                self.p.expect("{")?;
                self.block(true, depth + 1)?;
                continue;
            }
            if self.p.eat(";") {
                continue;
            }
            let constant = self.p.eat("const");
            let high = self.p.eat("highp");
            let t = self.p.take()?;
            if let Some(ty) = Ty::parse(t.text) {
                let name = identifier(&mut self.p)?;
                self.p.expect("=")?;
                let value = self.expression()?;
                if ty != value.ty {
                    return Err(error(line, "mismatched tessellation initializer"));
                }
                self.declare(name, value, constant, line)?;
            } else {
                if constant || high {
                    return Err(error(line, "expected local type"));
                }
                let output = t.text;
                if level_block && matches!(output, "gl_TessLevelInner" | "gl_TessLevelOuter") {
                    self.p.expect("[")?;
                    let index = self.p.decimal()?;
                    self.p.expect("]")?;
                    self.p.expect("=")?;
                    let i = level(output == "gl_TessLevelOuter", index, line)?;
                    let v = self.expression()?;
                    if v.ty != Ty::Float(1) || self.levels[i].replace(v.v[0]).is_some() {
                        return Err(error(line, "invalid or repeated tessellation level"));
                    }
                } else {
                    if control && output == "gl_out" && !level_block {
                        for word in ["[", "gl_InvocationID", "]", ".", "gl_Position"] {
                            self.p.expect(word)?
                        }
                    }
                    self.p.expect("=")?;
                    let v = self.expression()?;
                    let valid = match output {
                        "gl_out" if control && !level_block => {
                            v.ty == Ty::Float(4) && self.position.replace(v.v).is_none()
                        }
                        "gl_Position" if !control => {
                            v.ty == Ty::Float(4) && self.position.replace(v.v).is_none()
                        }
                        "gl_PointSize" if !control && self.h.point_size => {
                            v.ty == Ty::Float(1) && self.size.replace(v.v[0]).is_none()
                        }
                        name if Some(name) == self.h.varying => {
                            v.ty == Ty::Float(4) && self.tint.replace(v.v).is_none()
                        }
                        name => {
                            let (i, dst) = self
                                .vars
                                .iter_mut()
                                .enumerate()
                                .find(|(_, item)| item.0 == name)
                                .ok_or(error(line, "unsupported tessellation assignment"))?;
                            if dst.2 || v.ty != dst.1.ty || level_block && i < scope {
                                false
                            } else {
                                dst.1 = v;
                                true
                            }
                        }
                    };
                    if !valid {
                        return Err(error(line, "invalid or repeated output assignment"));
                    }
                }
            }
            self.p.expect(";")?;
        }
        self.vars.truncate(scope);
        Ok(())
    }
}

pub(super) fn shader(source: &str, control: bool) -> Result<(ModeOrControl<'_>, Graph)> {
    let mut p = parse(source)?;
    let h = layout(&mut p, control)?;
    let mut r = Reader {
        p,
        h,
        values: Build::default(),
        vars: Vec::new(),
        position: None,
        tint: None,
        size: None,
        levels: [None; 6],
        budget: 4096,
    };
    r.block(false, 0)?;
    let tail = r.p.current();
    if !tail.text.is_empty() {
        return Err(error(tail.line, "extra tokens after main"));
    }
    if r.h.varying.is_some() && r.tint.is_none() {
        return Err(error(tail.line, "missing vec4 varying"));
    }
    if control && (r.levels[0].is_none() || r.levels[1].is_none()) {
        return Err(error(tail.line, "missing outer tessellation level"));
    }
    let graph = Graph {
        nodes: r.values.finish(),
        position: r
            .position
            .ok_or(error(tail.line, "missing tessellation position"))?,
        varying: r.tint,
        size: r.size,
        levels: r.levels,
    };
    Ok((
        ModeOrControl {
            vertices: r.h.vertices,
            mode: r.h.mode,
            counter: r.h.counter,
            varying: r.h.varying,
            flat: r.h.flat,
        },
        graph,
    ))
}

pub(super) struct ModeOrControl<'a> {
    pub vertices: u32,
    pub mode: Option<Mode>,
    pub counter: Option<(&'a str, &'a str)>,
    pub varying: Option<&'a str>,
    pub flat: bool,
}
