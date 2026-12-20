//! Highp ES compute with one std430 vec4 runtime array. All statements
//! execute for every invocation. Shared memory barriers are unconditional.
use super::*;
use crate::vector::{Builder, Value};
use Type::{F32, I32, U32};
use g31_bifrost::vector::{Kernel, MAX_INPUTS, MAX_SHARED, Op, Space};

#[derive(Debug)]
pub struct VectorUniform<'a> {
    pub name: &'a str,
    pub location: u8,
    pub width: u8,
}
#[derive(Debug)]
pub struct VectorModule<'a> {
    pub kernel: Kernel,
    pub local_size: [u32; 3],
    pub uniforms: Vec<VectorUniform<'a>>,
    pub image: Option<ImageInput<'a>>,
    pub binding: u32,
    pub block: &'a str,
    pub member: &'a str,
    pub instance: Option<&'a str>,
}
struct Block<'a> {
    binding: u32,
    block: &'a str,
    member: &'a str,
    instance: Option<&'a str>,
    access: Option<&'a str>,
}
#[derive(Default)]
struct Interface<'a> {
    block: Option<Block<'a>>,
    image: Option<ImageInput<'a>>,
    shared: Option<(&'a str, u32)>,
    local: Option<[u32; 3]>,
    uniforms: Vec<VectorUniform<'a>>,
}
struct Reader<'a> {
    p: Parser<'a>,
    b: Builder,
    env: Interface<'a>,
    values: Vec<(&'a str, Value)>,
}
fn ty(name: &str) -> Option<(Type, usize)> {
    Some(match name {
        "float" => (F32, 1),
        "uint" => (U32, 1),
        "int" => (I32, 1),
        "vec2" => (F32, 2),
        "vec3" => (F32, 3),
        "vec4" => (F32, 4),
        "ivec2" => (I32, 2),
        "uvec2" => (U32, 2),
        "uvec3" => (U32, 3),
        _ => return None,
    })
}
impl<'a> Reader<'a> {
    fn name(&mut self) -> Result<&'a str> {
        let line = self.p.current().line;
        let name = compute_identifier(&mut self.p)?;
        if matches!(name, "memoryBarrierShared" | "main") {
            return Err(error(line, "reserved compute identifier"));
        }
        self.p.define(name, 0, line)?;
        Ok(name)
    }
    fn declarations(&mut self) -> Result<()> {
        let mut slot = 0usize;
        let mut image_precision = false;
        while self.p.current().text != "void" {
            let line = self.p.current().line;
            if self.p.eat("precision") {
                self.p.expect("highp")?;
                match self.p.take()?.text {
                    "float" | "int" => (),
                    "image2D" => image_precision = true,
                    _ => return Err(error(line, "invalid precision")),
                }
                self.p.expect(";")?;
                continue;
            }
            if self.p.eat("shared") {
                self.p.eat("highp");
                self.p.expect("vec4")?;
                let name = self.name()?;
                self.p.expect("[")?;
                let n = self.p.decimal()?;
                self.p.expect("]")?;
                self.p.expect(";")?;
                if !(1..=MAX_SHARED).contains(&n) || self.env.shared.replace((name, n)).is_some() {
                    return Err(error(line, "unsupported shared array"));
                }
                continue;
            }
            let (mut binding, mut storage, mut rgba) = (None, false, false);
            if self.p.eat("layout") {
                self.p.expect("(")?;
                if self.p.current().text.starts_with("local_size_") {
                    if self.env.local.replace(self.p.workgroup(2)?).is_some() {
                        return Err(error(line, "duplicate local size"));
                    }
                    continue;
                }
                loop {
                    match self.p.take()?.text {
                        "binding" if binding.is_none() => {
                            self.p.expect("=")?;
                            binding = Some(self.p.decimal()?);
                        }
                        "std430" if !storage => storage = true,
                        "rgba8" if !rgba => rgba = true,
                        _ => return Err(error(line, "unsupported layout qualifier")),
                    }
                    if !self.p.eat(",") {
                        break;
                    }
                }
                self.p.expect(")")?;
            }
            let (mut access, mut uniform, mut high) = (None, false, false);
            loop {
                match self.p.current().text {
                    "uniform" if !uniform => uniform = true,
                    "highp" if !high => high = true,
                    "readonly" | "writeonly" if access.is_none() => {
                        access = Some(self.p.current().text)
                    }
                    _ => break,
                }
                self.p.take()?;
            }
            if storage && !uniform && !rgba && !high && self.env.block.is_none() {
                self.p.expect("buffer")?;
                let block = self.name()?;
                self.p.expect("{")?;
                self.p.eat("highp");
                self.p.expect("vec4")?;
                let member = compute_identifier(&mut self.p)?;
                self.p.expect("[")?;
                self.p.expect("]")?;
                self.p.expect(";")?;
                self.p.expect("}")?;
                let instance = if self.p.current().text == ";" {
                    self.p.define(member, 0, line)?;
                    None
                } else {
                    Some(self.name()?)
                };
                self.env.block = Some(Block {
                    binding: binding.unwrap_or(0),
                    block,
                    member,
                    instance,
                    access,
                });
            } else if uniform
                && !storage
                && rgba
                && access == Some("writeonly")
                && self.env.image.is_none()
                && (high || image_precision)
            {
                self.p.expect("image2D")?;
                let name = self.name()?;
                self.env.image = Some(ImageInput {
                    name,
                    location: MAX_INPUTS as u8,
                    binding: binding.unwrap_or(0),
                });
            } else if uniform && !storage && !rgba && binding.is_none() && access.is_none() {
                let width = match self.p.take()?.text {
                    "float" => 1,
                    "vec2" => 2,
                    "vec3" => 3,
                    "vec4" => 4,
                    _ => return Err(error(line, "expected float or vector uniform")),
                };
                if slot + width > MAX_INPUTS {
                    return Err(error(line, "compute input limit"));
                }
                let name = self.name()?;
                let mut value = Value {
                    ty: F32,
                    len: width,
                    lanes: [0; 4],
                };
                for (i, word) in value.lanes.iter_mut().enumerate().take(width) {
                    *word = self
                        .b
                        .emit(Op::Input((slot + i) as u8))
                        .map_err(|e| error(line, e))?;
                }
                self.values.push((name, value));
                self.env.uniforms.push(VectorUniform {
                    name,
                    location: slot as u8,
                    width: width as u8,
                });
                slot += width;
            } else {
                return Err(error(line, "unsupported vector compute declaration"));
            }
            self.p.expect(";")?;
        }
        if self.env.block.is_none() || self.env.local.is_none() {
            return Err(error(
                self.p.current().line,
                "missing storage or local size",
            ));
        }
        Ok(())
    }
    fn array(&mut self, name: &str, write: bool, depth: usize) -> Result<Option<(Space, Value)>> {
        let line = self.p.current().line;
        let block = self.env.block.as_ref().unwrap();
        let space = if name == block.instance.unwrap_or(block.member) {
            if block.access == Some(if write { "readonly" } else { "writeonly" }) {
                return Err(error(line, "invalid storage access"));
            }
            if block.instance.is_some() {
                self.p.expect(".")?;
                if self.p.take()?.text != block.member {
                    return Err(error(line, "unknown member"));
                }
            }
            Space::Storage
        } else if self.env.shared.is_some_and(|x| x.0 == name) {
            Space::Shared
        } else {
            return Ok(None);
        };
        self.p.expect("[")?;
        let index = self.expr(0, depth + 1)?;
        self.p.expect("]")?;
        Ok(Some((space, index)))
    }
    fn primary(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.current();
        let err = |e| error(t.line, e);
        if t.text
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_digit() || *c == b'.')
        {
            let id = self.p.expr(u8::MAX, 0)?;
            let Expr::Literal(ty, n) = self.p.nodes[id] else {
                return Err(err("expected numeric literal"));
            };
            return self.b.scalar(ty, Op::Literal(n)).map_err(err);
        }
        self.p.take()?;
        if t.text == "(" {
            let v = self.expr(0, depth + 1)?;
            self.p.expect(")")?;
            return Ok(v);
        }
        if matches!(t.text, "gl_GlobalInvocationID" | "gl_LocalInvocationID") {
            return self
                .b
                .invocation(t.text == "gl_LocalInvocationID")
                .map_err(err);
        }
        if let Some((space, index)) = self.array(t.text, false, depth)? {
            return self.b.load(space, index).map_err(err);
        }
        if self.p.eat("(") {
            let mut args = Vec::new();
            loop {
                if args.len() == 4 {
                    return Err(err("too many constructor arguments"));
                }
                args.push(self.expr(0, depth + 1)?);
                if !self.p.eat(",") {
                    break;
                }
            }
            self.p.expect(")")?;
            if let Some((ty, len)) = ty(t.text) {
                if args.len() == 1 && args[0].ty != ty {
                    args[0] = self.b.convert(args[0], ty).map_err(err)?;
                }
                return Value::construct(ty, len, &args).map_err(err);
            }
            return match (t.text, args.as_slice()) {
                ("clamp", [x, min, max]) => self.b.clamp(*x, *min, *max),
                ("min" | "max", [a, b]) if a.len >= b.len => self.b.binary(t.text, *a, *b),
                _ => Err("unsupported compute call"),
            }
            .map_err(err);
        }
        self.values
            .iter()
            .find_map(|(name, v)| (*name == t.text).then_some(*v))
            .ok_or(err("unknown compute value"))
    }
    fn expr(&mut self, min: u8, depth: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(error(self.p.current().line, "expression nesting limit"));
        }
        let mut lhs = self.primary(depth)?;
        while self.p.eat(".") {
            let field = self.p.take()?;
            if lhs.len == 1 || field.text.len() > 4 {
                return Err(error(field.line, "invalid swizzle"));
            }
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|s| field.text.chars().all(|c| s.contains(c)))
                .ok_or(error(field.line, "invalid swizzle"))?;
            let mask = field
                .text
                .chars()
                .map(|c| alphabet.find(c).unwrap())
                .collect::<Vec<_>>();
            lhs = lhs.select(&mask).map_err(|e| error(field.line, e))?;
        }
        loop {
            let op = self.p.current();
            let prec = match op.text {
                "|" => 1,
                "^" => 2,
                "&" => 3,
                "+" | "-" => 4,
                "*" | "/" | "%" => 5,
                _ => break,
            };
            if prec < min {
                break;
            }
            self.p.take()?;
            let rhs = self.expr(prec + 1, depth + 1)?;
            lhs = self
                .b
                .binary(op.text, lhs, rhs)
                .map_err(|e| error(op.line, e))?;
        }
        Ok(lhs)
    }
    fn body(&mut self) -> Result<()> {
        self.p.expect("void")?;
        self.p.expect("main")?;
        self.p.expect("(")?;
        self.p.eat("void");
        self.p.expect(")")?;
        self.p.expect("{")?;
        while !self.p.eat("}") {
            let line = self.p.current().line;
            let err = |e| error(line, e);
            if self.p.eat("imageStore") {
                self.p.expect("(")?;
                let name = self.p.take()?.text;
                if self.env.image.is_none_or(|x| x.name != name) {
                    return Err(err("expected writable image"));
                }
                self.p.expect(",")?;
                let coord = self.expr(0, 0)?;
                self.p.expect(",")?;
                let value = self.expr(0, 0)?;
                self.p.expect(")")?;
                self.b.image(coord, value).map_err(err)?;
            } else if matches!(self.p.current().text, "memoryBarrierShared" | "barrier") {
                if self.p.eat("memoryBarrierShared") {
                    self.p.expect("(")?;
                    self.p.expect(")")?;
                    self.p.expect(";")?;
                }
                self.p.expect("barrier")?;
                self.p.expect("(")?;
                self.p.expect(")")?;
                self.b.emit(Op::Barrier).map_err(err)?;
            } else {
                self.p.eat("highp");
                let tok = self.p.take()?;
                if let Some((ty, n)) = ty(tok.text) {
                    let name = self.name()?;
                    self.p.expect("=")?;
                    let value = self.expr(0, 0)?.expect(ty, n).map_err(err)?;
                    self.values.push((name, value));
                } else {
                    let (space, index) = self
                        .array(tok.text, true, 0)?
                        .ok_or(err("expected array store"))?;
                    self.p.expect("=")?;
                    let value = self.expr(0, 0)?;
                    self.b.store(space, index, value).map_err(err)?;
                }
            }
            self.p.expect(";")?;
        }
        if !self.p.current().text.is_empty() {
            return Err(error(self.p.current().line, "unexpected trailing tokens"));
        }
        Ok(())
    }
}

pub(super) fn compile(p: Parser<'_>) -> Result<VectorModule<'_>> {
    let mut r = Reader {
        p,
        env: Interface::default(),
        b: Builder::default(),
        values: vec![],
    };
    r.declarations()?;
    r.body()?;
    let line = r.p.current().line;
    let local_size = r.env.local.unwrap();
    let [x, y, _] = local_size;
    let k =
        Kernel::new([x, y], r.env.shared.map_or(0, |s| s.1), &r.b.ops).map_err(|e| Diagnostic {
            line,
            reason: "invalid vector compute kernel",
            lowering: Some(Error::Encoding(e)),
        })?;
    let block = r.env.block.unwrap();
    if k.writes_image() != r.env.image.is_some() {
        return Err(error(line, "mismatched image binding"));
    }
    Ok(VectorModule {
        kernel: k,
        local_size,
        uniforms: r.env.uniforms,
        image: r.env.image,
        binding: block.binding,
        block: block.block,
        member: block.member,
        instance: block.instance,
    })
}
