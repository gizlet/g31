//! Geometry shaders for the post-vertex stream. A group consumes one
//! input primitive and each invocation owns a complete output segment.
use super::{Diagnostic, Parser, Result, error};
use g31_bifrost::polygon::{Builder, Kernel, Value as V};
pub(super) mod expr;
pub(super) mod stream;
pub(super) mod syntax;
use expr::{Data, Ty};
use stream::Stream;
use syntax::{Header, identifier};

/// The one active std430 SSBO, declared without an instance.
#[derive(Debug, PartialEq, Eq)]
pub struct Counter {
    pub block: String,
    pub name: String,
    pub binding: u32,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct Shader {
    pub version: u16,
    pub input_vertices: u32,
    pub output_vertices: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub invocations: u32,
    pub varying: String,
    pub flat: bool,
    pub writes_primitive_id: bool,
    pub writes_point_size: bool,
    pub counter: Option<Counter>,
    pub kernel: Kernel,
    pub(crate) source: String,
}

#[derive(Clone, Copy)]
struct Variable<'a> {
    name: &'a str,
    ty: Ty,
    data: Option<Data>,
    readonly: bool,
}
#[derive(Clone)]
struct State<'a> {
    vars: Vec<Variable<'a>>,
    live: V,
    emitted: u32,
}
impl<'a> State<'a> {
    fn declare(
        &mut self,
        name: &'a str,
        ty: Ty,
        data: Option<Data>,
        readonly: bool,
        line: usize,
    ) -> Result<()> {
        if self.vars.len() >= 128 || self.vars.iter().any(|v| v.name == name) {
            return Err(error(line, "duplicate name or declaration limit"));
        }
        if data.is_some_and(|d| d.ty != ty) {
            return Err(error(line, "initializer type mismatch"));
        }
        self.vars.push(Variable {
            name,
            ty,
            data,
            readonly,
        });
        Ok(())
    }
}

struct Reader<'a, 'b> {
    p: Parser<'a>,
    h: Header<'a>,
    b: &'b Builder,
    stream: Stream<'b>,
    size: bool,
    primitive: bool,
    budget: usize,
    tessellated: bool,
}

impl<'a> Reader<'a, '_> {
    fn step(&mut self, depth: usize) -> Result<()> {
        if depth >= 32 || self.budget == 0 {
            return Err(error(
                self.p.current().line,
                "geometry nesting or expansion limit",
            ));
        }
        self.budget -= 1;
        Ok(())
    }
    fn emit(&mut self, s: &mut State<'a>, line: usize) -> Result<()> {
        let b = self.b;
        if s.live != b.literal(0.) {
            s.emitted += 1;
            if s.emitted > self.h.max {
                return Err(error(line, "geometry path exceeds max_vertices"));
            }
        }
        let position = s.vars[0]
            .data
            .ok_or(error(line, "EmitVertex requires gl_Position"))?;
        let varying = s.vars[1]
            .data
            .ok_or(error(line, "EmitVertex requires the vec4 output"))?;
        let id = s.vars[2].data.map_or(self.stream.id, |x| x.v[0]);
        let size = s.vars[3].data.map_or(b.literal(1.), |x| x.v[0]);
        self.stream.emit(
            s.live,
            [
                position.v,
                varying.v,
                [size, id, b.literal(0.), b.literal(0.)],
            ],
            line,
        )?;
        // EmitVertex invalidates every output, but local copies remain live.
        for v in &mut s.vars[..4] {
            v.data = None
        }
        Ok(())
    }

    fn scoped(&mut self, s: &mut State<'a>, depth: usize) -> Result<()> {
        let n = s.vars.len();
        self.statement(s, depth)?;
        s.vars.truncate(n);
        Ok(())
    }
    fn branch(&mut self, s: &mut State<'a>, depth: usize, line: usize) -> Result<()> {
        self.p.expect("(")?;
        let test = self.expr(s, 0, depth)?.condition(line)?;
        self.p.expect(")")?;
        let b = self.b;
        let zero = b.literal(0.);
        let mut other = s.clone();
        s.live = stream::select(b, test, s.live, zero);
        other.live = stream::select(b, test, zero, other.live);
        self.scoped(s, depth)?;
        if self.p.eat("else") {
            self.scoped(&mut other, depth)?
        }
        if s.live == zero {
            *s = other
        } else if other.live != zero {
            for (dst, src) in s.vars.iter_mut().zip(other.vars) {
                dst.data = dst
                    .data
                    .zip(src.data)
                    .map(|(a, d)| Data::merge(b, test, a, d));
            }
            s.live = b.max(s.live, other.live);
            s.emitted = s.emitted.max(other.emitted);
        }
        Ok(())
    }

    fn repeat(&mut self, s: &mut State<'a>, depth: usize, line: usize) -> Result<()> {
        self.p.expect("(")?;
        self.p.expect("int")?;
        let index = identifier(&mut self.p)?;
        self.p.expect("=")?;
        let start = self.p.decimal()?;
        self.p.expect(";")?;
        if self.p.take()?.text != index {
            return Err(error(line, "expected loop index"));
        }
        self.p.expect("<")?;
        let end = self
            .expr(s, 0, depth)?
            .number
            .filter(|n| (0..=64).contains(n))
            .ok_or(error(line, "expected bounded loop count"))? as u32;
        self.p.expect(";")?;
        let prefix = self.p.eat("++");
        if self.p.take()?.text != index {
            return Err(error(line, "expected loop increment"));
        }
        if !prefix {
            self.p.expect("++")?
        }
        self.p.expect(")")?;
        if end <= start {
            return Err(error(line, "empty or reversed geometry loop"));
        }
        let body = self.p.at;
        for i in start..end {
            self.p.at = body;
            s.declare(
                index,
                Ty::Int,
                Some(Data::int(self.b, i as i32)),
                true,
                line,
            )?;
            self.scoped(s, depth)?;
            s.vars.pop();
        }
        Ok(())
    }

    fn statement(&mut self, s: &mut State<'a>, depth: usize) -> Result<()> {
        self.step(depth)?;
        let line = self.p.current().line;
        if self.p.eat("{") {
            let n = s.vars.len();
            while !self.p.eat("}") {
                self.statement(s, depth + 1)?
            }
            s.vars.truncate(n);
            return Ok(());
        }
        if self.p.eat("if") {
            return self.branch(s, depth + 1, line);
        }
        if self.p.eat("for") {
            return self.repeat(s, depth + 1, line);
        }
        if self.p.eat("return") {
            s.live = self.b.literal(0.);
        } else if self.p.eat(";") {
            return Ok(());
        } else if matches!(self.p.current().text, "EmitVertex" | "EndPrimitive") {
            let emit = self.p.take()?.text == "EmitVertex";
            self.p.expect("(")?;
            self.p.expect(")")?;
            if emit {
                self.emit(s, line)?
            } else {
                self.stream.end(s.live)
            }
        } else {
            let constant = self.p.eat("const");
            let precision = self.p.eat("highp");
            if let Some(ty) = Ty::parse(self.p.current().text) {
                self.p.take()?;
                let name = identifier(&mut self.p)?;
                let data = if self.p.eat("=") {
                    Some(self.expr(s, 0, depth + 1)?)
                } else if constant {
                    return Err(error(line, "constant requires an initializer"));
                } else {
                    None
                };
                s.declare(name, ty, data, constant, line)?;
            } else {
                if constant || precision {
                    return Err(error(line, "expected local type"));
                }
                let name = self.p.take()?.text;
                let index = s
                    .vars
                    .iter()
                    .position(|v| v.name == name)
                    .ok_or(error(line, "unknown geometry output or local"))?;
                if s.vars[index].readonly {
                    return Err(error(line, "read-only geometry value"));
                }
                let op = self.p.take()?.text;
                if !matches!(op, "=" | "+=" | "-=" | "*=") {
                    return Err(error(line, "expected assignment"));
                }
                let mut data = self.expr(s, 0, depth + 1)?;
                if op != "=" {
                    let previous = s.vars[index]
                        .data
                        .ok_or(error(line, "undefined compound assignment"))?;
                    data = expr::binary(self.b, &op[..1], previous, data, line)?;
                }
                if data.ty != s.vars[index].ty {
                    return Err(error(line, "geometry assignment type mismatch"));
                }
                self.primitive |= index == 2;
                self.size |= index == 3;
                s.vars[index].data = Some(data);
            }
        }
        self.p.expect(";")
    }
}

/// The only launch words are the first input primitive number and the
/// positive number of primitives per instance. Both must be exact f32
/// integers, including the last primitive number of this batch.
pub fn compile(source: &str) -> Result<Shader> {
    lower(source, false)
}
impl Shader {
    /// The primitive generator supplies [valid, primitive ID, 0, 0]
    /// followed by one 48-byte evaluation result per input vertex.
    pub fn tessellated_kernel(&self) -> Result<Kernel> {
        lower(&self.source, true).map(|s| s.kernel)
    }
}
fn lower(source: &str, tessellated: bool) -> Result<Shader> {
    let mut p = syntax::parse(source)?;
    let h = syntax::header(&mut p)?;
    let max_primitives = h.max.saturating_sub(h.output - 1).max(1);
    let version = p.version;
    let backend = |e| Diagnostic {
        line: 1,
        reason: "geometry kernel lowering failed",
        lowering: Some(crate::Error::Encoding(e)),
    };
    let b = Builder::new(
        if tessellated {
            16 + 48 * h.input
        } else {
            h.input * 16
        },
        16 + max_primitives * h.output * 48,
        h.invocations,
    )
    .map_err(backend)?;
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let live = if tessellated {
        b.eq(b.load(0), one, one, zero)
    } else {
        one
    };
    let mut s = State {
        vars: Vec::new(),
        live,
        emitted: 0,
    };
    s.declare("gl_Position", Ty::Float(4), None, false, 1)?;
    s.declare(h.name, Ty::Float(4), None, false, 1)?;
    s.declare("gl_PrimitiveID", Ty::Int, None, false, 1)?;
    s.declare("gl_PointSize", Ty::Float(1), None, !h.point_size, 1)?;
    if let Some((_, counter)) = h.counter {
        // Prevent shadowing or other uses of this storage member.
        s.declare(counter, Ty::Int, None, true, 1)?;
    }
    let id = if tessellated {
        b.load(4)
    } else {
        stream::remainder(&b, b.add(b.group_x(), b.uniform(0)), b.uniform(1))
    };
    let stream = Stream::new(&b, h.output, max_primitives, h.max, id);
    let mut reader = Reader {
        p,
        h,
        b: &b,
        stream,
        size: false,
        primitive: false,
        budget: 8192,
        tessellated,
    };
    reader.p.expect("{")?;
    if let Some((_, counter)) = reader.h.counter {
        // First statement only. A return, branch or loop must never
        // suppress or duplicate this per-invocation side effect.
        reader.p.expect("atomicAdd")?;
        reader.p.expect("(")?;
        if reader.p.take()?.text != counter {
            return Err(error(reader.p.current().line, "expected bound counter"));
        }
        for token in [",", "1u", ")", ";"] {
            reader.p.expect(token)?;
        }
        if tessellated {
            b.atomic_increment_if(live);
        } else {
            b.atomic_increment();
        }
    }
    while !reader.p.eat("}") {
        reader.statement(&mut s, 1)?;
    }
    if !reader.p.current().text.is_empty() {
        return Err(error(
            reader.p.current().line,
            "unexpected tokens after geometry main",
        ));
    }
    let Reader {
        stream,
        h,
        size,
        primitive,
        ..
    } = reader;
    stream.finish();
    Ok(Shader {
        version,
        source: source.into(),
        input_vertices: h.input,
        output_vertices: h.output,
        max_vertices: h.max,
        max_primitives,
        invocations: h.invocations,
        varying: h.name.to_owned(),
        flat: h.flat,
        writes_primitive_id: primitive,
        writes_point_size: size,
        counter: h.counter.map(|(block, name)| Counter {
            block: block.into(),
            name: name.into(),
            binding: 0,
        }),
        kernel: b.finish().map_err(backend)?,
    })
}
