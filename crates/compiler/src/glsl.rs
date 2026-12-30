//! Shared GLSL lexer and GLSL ES 3.10 / 3.20 compute expressions.
use crate::{Error, Expr, MAX_NODES, ScalarKernel, Type, reserve};
use std::fmt;

mod compute;
mod image;
pub use compute::{
    AtomicKernel, AtomicModule, ComputeStage, VectorModule, VectorUniform, WordCoordinates,
    WordModule, WordStream, compile_compute, compile_compute_stage,
};
pub use image::{ImageInput, ImageStore};
pub mod geometry;
pub mod graphics;
pub mod tessellation;

const MAX_SOURCE: usize = 1024 * 1024;
const MAX_TOKENS: usize = 128 * 1024;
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
    /// Only uniforms reachable from the stored expression, in declaration
    /// order. Locations index kernel input words and may contain holes.
    pub uniforms: Vec<Uniform<'a>>,
    pub binding: u32,
    pub block: &'a str,
    pub member: &'a str,
    /// Without an instance, the member is directly accessible by name.
    pub instance: Option<&'a str>,
    pub local_size: [u32; 3],
    /// True only for a runtime array indexed by gl_GlobalInvocationID.x.
    pub indexed: bool,
    pub member_type: Type,
}

#[derive(Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    line: usize,
    logical_line: usize,
    leading_space: bool,
    spliced_prev: bool,
}

fn compute_identifier<'a>(p: &mut Parser<'a>) -> Result<&'a str> {
    let language = graphics::Language::Es(p.version);
    let line = p.current().line;
    let s = language.identifier(p)?;
    // Language::identifier already checked shared and ESSL keywords.
    if matches!(s, "imageStore" | "imageLoad" | "barrier" | "row_major") || s.contains("__") {
        return Err(error(line, "reserved compute shader name"));
    }
    Ok(s)
}

fn lex(source: &str) -> Result<Vec<Token<'_>>> {
    lex_bounded(source, MAX_SOURCE, MAX_TOKENS)
}

fn lex_bounded(source: &str, max_source: usize, max_tokens: usize) -> Result<Vec<Token<'_>>> {
    if source.len() > max_source {
        return Err(error(1, "source size limit"));
    }
    let mut tokens = reserve(source.len().min(max_tokens) + 1)
        .map_err(|_| error(1, "token allocation failed"))?;
    let mut b = source.as_bytes();
    let mut line = 1;
    let mut logical_line = 1;
    let mut leading_space = false;
    let mut spliced_prev = false;
    while let Some(&c) = b.first() {
        if b.starts_with(b"\\\n") {
            line += 1;
            if !leading_space {
                spliced_prev = true;
            }
            b = &b[2..];
            continue;
        }
        if b.starts_with(b"\\\r\n") {
            line += 1;
            if !leading_space {
                spliced_prev = true;
            }
            b = &b[3..];
            continue;
        }
        if c.is_ascii_whitespace() {
            if c == b'\n' {
                line += 1;
                logical_line += 1;
            }
            leading_space = true;
            spliced_prev = false;
            b = &b[1..];
            continue;
        }
        if b.starts_with(b"//") {
            let mut n = 2;
            while n < b.len() {
                if b[n] == b'\\' && b.get(n + 1) == Some(&b'\n') {
                    line += 1;
                    n += 2;
                    continue;
                }
                if b[n] == b'\\' && b.get(n + 1) == Some(&b'\r') && b.get(n + 2) == Some(&b'\n') {
                    line += 1;
                    n += 3;
                    continue;
                }
                if b[n] == b'\n' {
                    break;
                }
                n += 1;
            }
            leading_space = true;
            spliced_prev = false;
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
            leading_space = true;
            spliced_prev = false;
            b = &b[n..];
            continue;
        }
        if tokens.len() == max_tokens {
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
        } else if b.starts_with(b"0x") || b.starts_with(b"0X") {
            end = 2;
            while b.get(end).is_some_and(u8::is_ascii_hexdigit) {
                end += 1;
            }
            if end == 2 {
                return Err(error(line, "empty hexadecimal integer"));
            }
            if matches!(b.get(end), Some(b'u' | b'U')) {
                end += 1;
            }
        } else if c.is_ascii_digit() || (c == b'.' && b.get(1).is_some_and(u8::is_ascii_digit)) {
            let mut has_dot = c == b'.';
            while b.get(end).is_some_and(u8::is_ascii_digit) {
                end += 1;
            }
            if !has_dot && b.get(end) == Some(&b'.') {
                has_dot = true;
                end += 1;
                while b.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
            }
            let mut has_exp = false;
            if matches!(b.get(end), Some(b'e' | b'E')) {
                end += 1;
                if matches!(b.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
                let digits_start = end;
                while b.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
                if end == digits_start {
                    return Err(error(line, "malformed float exponent"));
                }
                has_exp = true;
            }
            if has_dot || has_exp {
                if matches!(b.get(end), Some(b'f' | b'F')) {
                    end += 1;
                }
            } else if matches!(b.get(end), Some(b'u' | b'U')) {
                end += 1;
            }
        } else if matches!(b, [b'<', b'<', b'=', ..] | [b'>', b'>', b'=', ..]) {
            end = 3;
        } else if matches!(
            b,
            [b'<', b'<' | b'=', ..]
                | [b'>', b'>' | b'=', ..]
                | [
                    b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^',
                    b'=',
                    ..
                ]
                | [b'+', b'+', ..]
                | [b'-', b'-', ..]
                | [b'=' | b'!', b'=', ..]
                | [b'&', b'&', ..]
                | [b'|', b'|', ..]
                | [b'^', b'^', ..]
        ) {
            end = 2;
        } else if !c.is_ascii() {
            // Any character may stand in a line that the preprocessor drops.
            while b.get(end).is_some_and(|v| v & 0xc0 == 0x80) {
                end += 1;
            }
        }
        if end > 1024 {
            return Err(error(line, "token size limit"));
        }
        let text = std::str::from_utf8(&b[..end]).map_err(|_| error(line, "invalid token"))?;
        tokens.push(Token {
            text,
            line,
            logical_line,
            leading_space,
            spliced_prev,
        });
        leading_space = false;
        spliced_prev = false;
        b = &b[end..];
    }
    tokens.push(Token {
        text: "",
        line,
        logical_line,
        leading_space: true,
        spliced_prev: false,
    });
    Ok(tokens)
}

const TOO_MANY_NODES: &str = "expression size limit";

struct Parser<'a> {
    tokens: Vec<Token<'a>>,
    at: usize,
    version: u16,
    names: Vec<(&'a str, usize)>,
    nodes: Vec<Expr>,
    lines: Vec<usize>,
    max_nodes: usize,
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
        let t = self.current();
        if t.text.contains("__") {
            return Err(error(t.line, "invalid identifier"));
        }
        self.reserved_name()
    }
    /// As above, but with names that contain `__`. They are reserved, which
    /// does not make a graphics shader wrong.
    fn reserved_name(&mut self) -> Result<&'a str> {
        let t = self.take()?;
        let c = t.text.as_bytes()[0];
        if !(c.is_ascii_alphabetic() || c == b'_')
            || t.text.starts_with("gl_")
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
                    | "continue"
                    | "inout"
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
        // Compute stages default to highp int (including uint) and float.
        self.eat("highp");
        let t = self.take()?;
        match t.text {
            "uint" => Ok(Type::U32),
            "int" => Ok(Type::I32),
            "float" => Ok(Type::F32),
            "mediump" | "lowp" => Err(error(t.line, "only highp compute values are supported")),
            _ => Err(error(t.line, "expected float, int or uint")),
        }
    }
    fn define(&mut self, name: &'a str, index: usize, line: usize) -> Result<()> {
        if self.names.iter().any(|&(s, _)| s == name) {
            return Err(error(line, "duplicate identifier"));
        }
        self.names.push((name, index));
        Ok(())
    }
    fn push(&mut self, e: Expr, line: usize) -> Result<usize> {
        if self.nodes.len() >= self.max_nodes {
            return Err(error(line, TOO_MANY_NODES));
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
        } else if self.eat("gl_GlobalInvocationID") {
            if !self.eat(".") || !self.eat("x") {
                return Err(error(t.line, "only gl_GlobalInvocationID.x is supported"));
            }
            self.push(GlobalInvocationX, t.line)?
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
            if [x, y, z]
                .into_iter()
                .any(|i| self.nodes[i].ty() != Type::F32)
            {
                return Err(error(t.line, "fma expects three float operands"));
            }
            self.push(Fma(x, y, z), t.line)?
        } else if matches!(t.text, "int" | "uint") {
            let ty = self.ty()?;
            self.expect("(")?;
            let value = self.expr(0, depth + 1)?;
            self.expect(")")?;
            match (ty, self.nodes[value].ty()) {
                (Type::I32, Type::U32) => self.push(ToSigned(value), t.line)?,
                (Type::U32, Type::I32) => self.push(ToUnsigned(value), t.line)?,
                (a, b) if a == b => value,
                _ => return Err(error(t.line, "expected an integer constructor operand")),
            }
        } else if self.eat("-") {
            let i = self.expr(3, depth + 1)?;
            let ty = self.nodes[i].ty();
            if let Literal(_, bits) = self.nodes[i] {
                let raw = if ty == Type::F32 {
                    bits ^ (1 << 31)
                } else {
                    bits.wrapping_neg()
                };
                self.push(Literal(ty, raw), t.line)?
            } else {
                let zero = self.push(Literal(ty, 0), t.line)?;
                let negate = match ty {
                    Type::I32 => SSub(zero, i),
                    Type::U32 => ISub(zero, i),
                    Type::F32 => return Err(error(t.line, "expected a floating literal")),
                };
                self.push(negate, t.line)?
            }
        } else if t
            .text
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_digit() || *c == b'.')
        {
            let n = self.take()?;
            let is_hex = n.text.starts_with("0x") || n.text.starts_with("0X");
            let is_float = !is_hex && (n.text.contains('.') || n.text.contains(['e', 'E']));
            let literal = if is_float {
                let s = n.text.strip_suffix(['f', 'F']).unwrap_or(n.text);
                let value: f32 = s.parse().map_err(|_| error(n.line, "invalid float"))?;
                if !value.is_finite() {
                    return Err(error(n.line, "float out of range"));
                }
                Literal(Type::F32, value.to_bits())
            } else {
                // ESSL §4.1.3 uses the complete 32-bit pattern even for
                // signed constants. A leading minus is a separate operator.
                let (ty, digits) = if let Some(s) = n.text.strip_suffix(['u', 'U']) {
                    (Type::U32, s)
                } else {
                    (Type::I32, n.text)
                };
                let (radix, s) = if digits.starts_with("0x") || digits.starts_with("0X") {
                    (16, &digits[2..])
                } else if digits.starts_with('0') && (digits.len() > 1) {
                    (8, digits)
                } else {
                    (10, digits)
                };
                let word = u32::from_str_radix(s, radix)
                    .map_err(|_| error(n.line, "invalid or oversized integer"))?;
                Literal(ty, word)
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
                (Type::I32, "+") => SAdd(lhs, rhs),
                (Type::I32, "-") => SSub(lhs, rhs),
                (Type::I32, "*") => SMul(lhs, rhs),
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
}
