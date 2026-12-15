//! GLSL ES 3.10 / 3.20 highp scalar compute frontend. The accepted subset
//! has explicit uniform locations, one std430 scalar output and one local
//! invocation. Reject unsupported syntax rather than dropping qualifiers.
use crate::{Error, Expr, MAX_NODES, ScalarKernel, Type, compile, reserve};
use std::fmt;

pub mod graphics;

const MAX_SOURCE: usize = 128 * 1024;
const MAX_TOKENS: usize = 16 * 1024;
const MAX_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub line: usize,
    pub reason: &'static str,
    pub lowering: Option<Error>,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.line, self.reason)?;
        if let Some(err) = self.lowering {
            write!(f, " ({err})")?;
        }
        Ok(())
    }
}
impl std::error::Error for Diagnostic {}

fn error(line: usize, reason: &'static str) -> Diagnostic {
    Diagnostic {
        line,
        reason,
        lowering: None,
    }
}

type Result<T> = std::result::Result<T, Diagnostic>;

#[derive(Debug, PartialEq, Eq)]
pub struct Uniform<'a> {
    pub name: &'a str,
    pub location: u8,
    pub ty: Type,
}

#[derive(Debug)]
pub struct Module<'a> {
    pub kernel: ScalarKernel,
    pub version: u16,
    pub uniforms: Vec<Uniform<'a>>,
    pub binding: u32,
    pub block: &'a str,
    pub member: &'a str,
}

#[derive(Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    line: usize,
}

fn lex(source: &str) -> Result<Vec<Token<'_>>> {
    if source.len() > MAX_SOURCE {
        return Err(error(1, "source size limit"));
    }
    let mut tokens = reserve(source.len().min(MAX_TOKENS) + 1)
        .map_err(|_| error(1, "token allocation failed"))?;
    let mut b = source.as_bytes();
    let mut line = 1;
    while let Some(&c) = b.first() {
        if c.is_ascii_whitespace() {
            line += usize::from(c == b'\n');
            b = &b[1..];
            continue;
        }
        if b.starts_with(b"//") {
            let n = b.iter().position(|&v| v == b'\n').unwrap_or(b.len());
            b = &b[n..];
            continue;
        }
        if b.starts_with(b"/*") {
            let n = b[2..]
                .windows(2)
                .position(|q| q == b"*/")
                .ok_or(error(line, "unterminated comment"))?
                + 4;
            line += b[..n].iter().filter(|&&v| v == b'\n').count();
            b = &b[n..];
            continue;
        }
        if tokens.len() == MAX_TOKENS {
            return Err(error(line, "token count limit"));
        }
        let mut end = 1;
        if c.is_ascii_alphabetic() || c == b'_' {
            while b
                .get(end)
                .is_some_and(|v| v.is_ascii_alphanumeric() || *v == b'_')
            {
                end += 1;
            }
        } else if c.is_ascii_digit() {
            while b.get(end).is_some_and(u8::is_ascii_digit) {
                end += 1;
            }
            if b.get(end) == Some(&b'.') {
                end += 1;
                while b.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
            } else if b.get(end) == Some(&b'u') {
                end += 1;
            }
        } else if !b"#(){}[]=,;+*-.".contains(&c) || b.starts_with(b"--") || b.starts_with(b"++") {
            return Err(error(line, "unsupported token"));
        }
        if end > 128 {
            return Err(error(line, "token size limit"));
        }
        let text = std::str::from_utf8(&b[..end]).map_err(|_| error(line, "invalid token"))?;
        tokens.push(Token { text, line });
        b = &b[end..];
    }
    tokens.push(Token { text: "", line });
    Ok(tokens)
}

struct Parser<'a> {
    tokens: Vec<Token<'a>>,
    at: usize,
    version: u16,
    names: Vec<(&'a str, usize)>,
    nodes: Vec<Expr>,
    lines: Vec<usize>,
}

impl<'a> Parser<'a> {
    fn current(&self) -> Token<'a> {
        self.tokens[self.at]
    }
    fn take(&mut self) -> Result<Token<'a>> {
        let t = self.current();
        if t.text.is_empty() {
            return Err(error(t.line, "unexpected end of shader"));
        }
        self.at += 1;
        Ok(t)
    }
    fn eat(&mut self, text: &str) -> bool {
        if self.current().text != text {
            return false;
        }
        self.at += 1;
        true
    }
    fn expect(&mut self, text: &'static str) -> Result<()> {
        if self.eat(text) {
            Ok(())
        } else {
            Err(error(self.current().line, text))
        }
    }
    fn name(&mut self) -> Result<&'a str> {
        let t = self.take()?;
        let c = t.text.as_bytes()[0];
        if !(c.is_ascii_alphabetic() || c == b'_')
            || t.text.starts_with("gl_")
            || t.text.contains("__")
            || matches!(
                t.text,
                "in" | "out"
                    | "attribute"
                    | "varying"
                    | "smooth"
                    | "flat"
                    | "invariant"
                    | "vec2"
                    | "vec3"
                    | "vec4"
                    | "mat2"
                    | "mat3"
                    | "mat4"
                    | "uniform"
                    | "layout"
                    | "buffer"
                    | "void"
                    | "main"
                    | "float"
                    | "uint"
                    | "int"
                    | "highp"
                    | "lowp"
                    | "mediump"
                    | "writeonly"
                    | "fma"
                    | "const"
                    | "if"
                    | "else"
                    | "bool"
                    | "true"
                    | "false"
                    | "for"
                    | "while"
                    | "return"
                    | "break"
                    | "struct"
                    | "switch"
                    | "case"
                    | "do"
                    | "discard"
                    | "default"
                    | "precision"
                    | "shared"
                    | "readonly"
                    | "coherent"
                    | "restrict"
                    | "volatile"
            )
        {
            return Err(error(t.line, "invalid identifier"));
        }
        Ok(t.text)
    }
    fn decimal(&mut self) -> Result<u32> {
        let t = self.take()?;
        if t.text.len() > 1 && t.text.starts_with('0') {
            return Err(error(t.line, "ambiguous decimal"));
        }
        t.text
            .parse()
            .map_err(|_| error(t.line, "expected unsigned decimal"))
    }
    fn ty(&mut self) -> Result<Type> {
        self.expect("highp")?;
        let t = self.take()?;
        match t.text {
            "uint" => Ok(Type::U32),
            "float" => Ok(Type::F32),
            _ => Err(error(t.line, "expected float or uint")),
        }
    }
    fn define(&mut self, name: &'a str, index: usize) -> Result<()> {
        if self.names.iter().any(|&(s, _)| s == name) {
            return Err(error(self.current().line, "duplicate identifier"));
        }
        self.names.push((name, index));
        Ok(())
    }
    fn push(&mut self, e: Expr, line: usize) -> Result<usize> {
        if self.nodes.len() >= MAX_NODES {
            return Err(error(line, "expression size limit"));
        }
        self.nodes.push(e);
        self.lines.push(line);
        Ok(self.nodes.len() - 1)
    }
    fn expr(&mut self, min: u8, depth: usize) -> Result<usize> {
        use Expr::*;
        let t = self.current();
        if depth == MAX_DEPTH {
            return Err(error(t.line, "expression nesting limit"));
        }
        let mut lhs = if self.eat("(") {
            let n = self.expr(0, depth + 1)?;
            self.expect(")")?;
            n
        } else if self.eat("fma") {
            if self.version < 320 {
                return Err(error(t.line, "fma requires ES 3.20"));
            }
            self.expect("(")?;
            let x = self.expr(0, depth + 1)?;
            self.expect(",")?;
            let y = self.expr(0, depth + 1)?;
            self.expect(",")?;
            let z = self.expr(0, depth + 1)?;
            self.expect(")")?;
            self.push(Fma(x, y, z), t.line)?
        } else if t.text.as_bytes().first().is_some_and(u8::is_ascii_digit) || t.text == "-" {
            let negative = self.eat("-");
            let n = self.take()?;
            let literal = if let Some(s) = n.text.strip_suffix('u') {
                if negative || (s.starts_with('0') && s.len() > 1) {
                    return Err(error(n.line, "unsupported uint literal"));
                }
                Literal(
                    Type::U32,
                    s.parse().map_err(|_| error(n.line, "uint out of range"))?,
                )
            } else if n.text.contains('.') {
                let value: f32 = n.text.parse().map_err(|_| error(n.line, "invalid float"))?;
                if !value.is_finite() {
                    return Err(error(n.line, "float out of range"));
                }
                Literal(Type::F32, (if negative { -value } else { value }).to_bits())
            } else {
                return Err(error(n.line, "expected decimal uint or float literal"));
            };
            self.push(literal, t.line)?
        } else {
            let name = self.name()?;
            self.names
                .iter()
                .find_map(|&(s, i)| (s == name).then_some(i))
                .ok_or(error(t.line, "undeclared variable"))?
        };
        loop {
            let op = self.current();
            let precedence = match op.text {
                "+" | "-" => 1,
                "*" => 2,
                _ => break,
            };
            if precedence < min {
                break;
            }
            self.take()?;
            let rhs = self.expr(precedence + 1, depth + 1)?;
            let ty = self.nodes[lhs].ty();
            if ty != self.nodes[rhs].ty() {
                return Err(error(op.line, "operand types differ"));
            }
            let operation = match (ty, op.text) {
                (Type::U32, "+") => IAdd(lhs, rhs),
                (Type::U32, "-") => ISub(lhs, rhs),
                (Type::U32, "*") => IMul(lhs, rhs),
                (Type::F32, "+") => FAdd(lhs, rhs),
                (Type::F32, "-") => FSub(lhs, rhs),
                (Type::F32, "*") => FMul(lhs, rhs),
                _ => unreachable!(),
            };
            lhs = self.push(operation, op.line)?;
        }
        Ok(lhs)
    }

    fn parse(mut self) -> Result<Module<'a>> {
        let line = self.current().line;
        self.expect("#")?;
        self.expect("version")?;
        let version = self.decimal()?;
        if !matches!(version, 310 | 320) {
            return Err(error(line, "unsupported ES compute version"));
        }
        self.version = version as u16;
        self.expect("es")?;
        if self.tokens[self.at - 1].line != line || self.current().line == line {
            return Err(error(line, "malformed version directive"));
        }
        self.expect("layout")?;
        self.expect("(")?;
        self.expect("local_size_x")?;
        self.expect("=")?;
        self.expect("1")?;
        for axis in ["local_size_y", "local_size_z"] {
            if self.eat(",") {
                self.expect(axis)?;
                self.expect("=")?;
                self.expect("1")?;
            }
        }
        self.expect(")")?;
        self.expect("in")?;
        self.expect(";")?;
        let mut uniforms: Vec<Uniform<'a>> =
            reserve(62).map_err(|_| error(line, "uniform allocation failed"))?;
        loop {
            self.expect("layout")?;
            self.expect("(")?;
            if !self.eat("location") {
                break;
            }
            let t = self.current();
            self.expect("=")?;
            let loc = self.decimal()?;
            if loc >= 62 || uniforms.iter().any(|u| u32::from(u.location) == loc) {
                return Err(error(t.line, "duplicate or unsupported location"));
            }
            self.expect(")")?;
            self.expect("uniform")?;
            let ty = self.ty()?;
            let name = self.name()?;
            self.expect(";")?;
            let location = loc as u8;
            let index = self.push(Expr::Input(ty, location), t.line)?;
            self.define(name, index)?;
            uniforms.push(Uniform { name, location, ty });
        }
        let first_std = self.eat("std430");
        if first_std {
            self.expect(",")?;
        }
        self.expect("binding")?;
        self.expect("=")?;
        let binding = self.decimal()?;
        if !first_std {
            self.expect(",")?;
            self.expect("std430")?;
        }
        self.expect(")")?;
        self.expect("writeonly")?;
        self.expect("buffer")?;
        let block = self.name()?;
        self.expect("{")?;
        let expected = self.ty()?;
        let member = self.name()?;
        self.expect(";")?;
        self.expect("}")?;
        let instance = self.name()?;
        if self.names.iter().any(|&(s, _)| s == instance) {
            return Err(error(self.current().line, "duplicate block instance"));
        }
        self.expect(";")?;
        self.expect("void")?;
        self.expect("main")?;
        self.expect("(")?;
        self.expect(")")?;
        self.expect("{")?;
        while self.current().text == "highp" {
            let line = self.current().line;
            let ty = self.ty()?;
            let name = self.name()?;
            if name == instance {
                return Err(error(line, "block instance shadowing unsupported"));
            }
            self.expect("=")?;
            let value = self.expr(0, 0)?;
            self.expect(";")?;
            if self.nodes[value].ty() != ty {
                return Err(error(line, "initializer type mismatch"));
            }
            if self.names.len() >= MAX_NODES {
                return Err(error(line, "local name limit"));
            }
            self.define(name, value)?;
        }
        let output = self.take()?;
        self.expect(".")?;
        if output.text != instance || self.take()?.text != member {
            return Err(error(output.line, "unknown storage output"));
        }
        self.expect("=")?;
        let root = self.expr(0, 0)?;
        self.expect(";")?;
        self.expect("}")?;
        if !self.current().text.is_empty() {
            return Err(error(self.current().line, "extra tokens after main"));
        }
        if self.nodes[root].ty() != expected {
            return Err(error(output.line, "storage output type mismatch"));
        }
        let kernel = compile(&self.nodes, root).map_err(|e| {
            let line = match e {
                Error::TypeMismatch { node } | Error::RegisterPressure { node } => self.lines[node],
                _ => output.line,
            };
            Diagnostic {
                line,
                reason: "compute lowering failed",
                lowering: Some(e),
            }
        })?;
        Ok(Module {
            kernel,
            version: self.version,
            uniforms,
            binding,
            block,
            member,
        })
    }
}

/// Compile an ES compute shader. Uniform locations map to input words in
/// the scalar kernel. The caller binds the reflected output SSBO as dst.
pub fn compile_compute(source: &str) -> Result<Module<'_>> {
    let tokens = lex(source)?;
    let budget = tokens.len().min(MAX_NODES);
    let alloc = |_| error(1, "out of memory");
    Parser {
        tokens,
        at: 0,
        version: 0,
        nodes: reserve(budget).map_err(alloc)?,
        names: reserve(budget).map_err(alloc)?,
        lines: reserve(budget).map_err(alloc)?,
    }
    .parse()
}
