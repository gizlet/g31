//! Geometry shaders additionally need relational operators, increments
//! and optional extension directives. Keep original token line numbers.
use super::super::{MAX_SOURCE, MAX_TOKENS, Token, reserve};
use super::*;
pub(in crate::glsl) fn parse(source: &str) -> Result<Parser<'_>> {
    if source.len() > MAX_SOURCE {
        return Err(error(1, "source size limit"));
    }
    let mut tokens = reserve(source.len().min(MAX_TOKENS) + 1)
        .map_err(|_| error(1, "token allocation failed"))?;
    let mut line = 1;
    let mut s = source;
    while !s.is_empty() {
        let bytes = s.as_bytes();
        let c = bytes[0];
        if c.is_ascii_whitespace() {
            line += usize::from(c == b'\n');
            s = &s[1..];
            continue;
        }
        if s.starts_with("//") {
            s = &s[s.find('\n').unwrap_or(s.len())..];
            continue;
        }
        if let Some(rest) = s.strip_prefix("/*") {
            let n = rest.find("*/").ok_or(error(line, "unterminated comment"))?;
            line += rest[..n].bytes().filter(|&v| v == b'\n').count();
            s = &rest[n + 2..];
            continue;
        }
        if tokens.len() >= MAX_TOKENS {
            return Err(error(line, "token count limit"));
        }
        let mut n = 1;
        if c.is_ascii_alphabetic() || c == b'_' {
            while bytes
                .get(n)
                .is_some_and(|v| v.is_ascii_alphanumeric() || *v == b'_')
            {
                n += 1
            }
        } else if c.is_ascii_digit() || c == b'.' && bytes.get(1).is_some_and(u8::is_ascii_digit) {
            n = 0;
            while bytes.get(n).is_some_and(u8::is_ascii_digit) {
                n += 1
            }
            if bytes.get(n) == Some(&b'.') {
                n += 1;
                while bytes.get(n).is_some_and(u8::is_ascii_digit) {
                    n += 1
                }
            }
            if bytes.get(n) == Some(&b'u') {
                n += 1;
            } else if matches!(bytes.get(n), Some(b'e' | b'E')) {
                n += 1;
                if matches!(bytes.get(n), Some(b'-' | b'+')) {
                    n += 1;
                }
                while bytes.get(n).is_some_and(u8::is_ascii_digit) {
                    n += 1
                }
            }
        } else if [
            "==", "!=", "<=", ">=", "&&", "||", "++", "--", "+=", "-=", "*=",
        ]
        .iter()
        .any(|op| s.starts_with(op))
        {
            n = 2;
        } else if !b"#(){}[]=,;+*-./:<>!%?".contains(&c) {
            return Err(error(line, "unsupported geometry token"));
        }
        if n > 128 {
            return Err(error(line, "token size limit"));
        }
        tokens.push(Token {
            text: &s[..n],
            line,
            logical_line: line,
            leading_space: false,
            spliced_prev: false,
        });
        s = &s[n..];
    }
    tokens.push(Token {
        text: "",
        line,
        logical_line: line,
        leading_space: true,
        spliced_prev: false,
    });
    Ok(Parser {
        tokens,
        at: 0,
        version: 0,
        names: Vec::new(),
        nodes: Vec::new(),
        lines: Vec::new(),
        max_nodes: super::super::MAX_NODES,
    })
}

pub(super) struct Header<'a> {
    pub input: u32,
    pub output: u32,
    pub max: u32,
    pub invocations: u32,
    pub name: &'a str,
    pub flat: bool,
    pub point_size: bool,
    pub counter: Option<(&'a str, &'a str)>,
}
fn set(slot: &mut u32, n: u32, line: usize) -> Result<()> {
    if n == 0 || *slot != 0 {
        return Err(error(line, "zero or repeated layout qualifier"));
    }
    *slot = n;
    Ok(())
}
pub(in crate::glsl) fn identifier<'a>(p: &mut Parser<'a>) -> Result<&'a str> {
    let line = p.current().line;
    let name = p.name()?;
    if matches!(
        name,
        "atomicAdd"
            | "EmitVertex"
            | "EndPrimitive"
            | "inout"
            | "continue"
            | "switch"
            | "sampler2D"
            | "centroid"
            | "sample"
            | "patch"
            | "double"
            | "precision"
            | "buffer"
            | "attribute"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "discard"
    ) {
        return Err(error(line, "reserved geometry identifier"));
    }
    Ok(name)
}
pub(super) fn header<'a>(p: &mut Parser<'a>) -> Result<Header<'a>> {
    let line = p.current().line;
    p.expect("#")?;
    p.expect("version")?;
    p.version = match p.decimal()? {
        330 => {
            p.eat("core");
            330
        }
        320 => {
            p.expect("es")?;
            320
        }
        _ => return Err(error(line, "expected GLSL 330 core or ES 320")),
    };
    if p.tokens[p.at - 1].line != line || p.current().line == line {
        return Err(error(line, "malformed version directive"));
    }
    let mut h = Header {
        input: 0,
        output: 0,
        max: 0,
        invocations: 0,
        name: "",
        flat: false,
        point_size: p.version == 330,
        counter: None,
    };
    while p.eat("#") {
        let line = p.tokens[p.at - 1].line;
        p.expect("extension")?;
        if p.version != 320
            || !matches!(
                p.take()?.text,
                "GL_EXT_geometry_point_size" | "GL_OES_geometry_point_size"
            )
        {
            return Err(error(line, "unsupported geometry extension"));
        }
        p.expect(":")?;
        h.point_size = match p.take()?.text {
            "require" | "enable" => true,
            "disable" => false,
            _ => return Err(error(line, "expected extension behavior")),
        };
        if p.tokens[p.at - 1].line != line || p.current().line == line {
            return Err(error(line, "malformed extension directive"));
        }
    }
    while p.current().text != "void" {
        let line = p.current().line;
        if p.eat("precision") {
            p.expect("highp")?;
            if !p.eat("int") {
                p.expect("float")?
            }
        } else if p.eat("layout") {
            p.expect("(")?;
            if matches!(p.current().text, "std430" | "binding") {
                if p.version != 320 || h.counter.is_some() {
                    return Err(error(line, "only one ES counter block is supported"));
                }
                let standard_first = p.eat("std430");
                if standard_first {
                    p.expect(",")?;
                }
                p.expect("binding")?;
                p.expect("=")?;
                p.expect("0")?;
                if !standard_first {
                    p.expect(",")?;
                    p.expect("std430")?;
                }
                p.expect(")")?;
                p.expect("buffer")?;
                let block = identifier(p)?;
                p.expect("{")?;
                p.eat("highp");
                p.expect("uint")?;
                let counter = identifier(p)?;
                if block == counter {
                    return Err(error(line, "counter conflicts with block name"));
                }
                h.counter = Some((block, counter));
                p.expect(";")?;
                p.expect("}")?;
                p.expect(";")?;
                continue;
            }
            let (mut kind, mut max, mut inv) = (None, 0, 0);
            loop {
                let t = p.take()?;
                match t.text {
                    "max_vertices" => {
                        p.expect("=")?;
                        set(&mut max, p.decimal()?, t.line)?;
                    }
                    "invocations" if p.version == 320 => {
                        p.expect("=")?;
                        set(&mut inv, p.decimal()?, t.line)?;
                    }
                    "points" | "lines" | "triangles" | "line_strip" | "triangle_strip"
                        if kind.is_none() =>
                    {
                        kind = Some(t.text)
                    }
                    _ => return Err(error(t.line, "invalid geometry layout qualifier")),
                }
                if !p.eat(",") {
                    break;
                }
            }
            p.expect(")")?;
            let input = p.eat("in");
            if !input {
                p.expect("out")?
            }
            if (input && max != 0) || (!input && inv != 0) {
                return Err(error(line, "layout on wrong interface"));
            }
            if let Some(kind) = kind {
                let n = match (input, kind) {
                    (_, "points") => 1,
                    (true, "lines") | (false, "line_strip") => 2,
                    (true, "triangles") | (false, "triangle_strip") => 3,
                    _ => return Err(error(line, "invalid geometry topology")),
                };
                set(if input { &mut h.input } else { &mut h.output }, n, line)?;
            }
            if max != 0 {
                set(&mut h.max, max, line)?;
            }
            if inv != 0 {
                set(&mut h.invocations, inv, line)?;
            }
        } else {
            h.flat = p.eat("flat");
            if !h.flat {
                p.eat("smooth");
            }
            p.expect("out")?;
            p.eat("highp");
            p.expect("vec4")?;
            if !h.name.is_empty() {
                return Err(error(line, "only one geometry vec4 varying is supported"));
            }
            h.name = identifier(p)?;
        }
        p.expect(";")?;
    }
    if h.input == 0
        || h.output == 0
        || h.name.is_empty()
        || !(1..=64).contains(&h.max)
        || h.invocations > 32
    {
        return Err(error(
            p.current().line,
            "missing geometry interface or unsupported output limit",
        ));
    }
    h.invocations = h.invocations.max(1);
    p.expect("void")?;
    p.expect("main")?;
    p.expect("(")?;
    p.eat("void");
    p.expect(")")?;
    Ok(h)
}
