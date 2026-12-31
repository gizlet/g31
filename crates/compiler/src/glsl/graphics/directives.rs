//! GLSL ES 1.00/3.00 and desktop preprocessor operating on borrowed lexer tokens.
//!
//! Supports object-like (including empty and multi-token) and function-like macros,
//! nested expansion with hideset (blue-paint) recursion suppression, `#undef`,
//! nested `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` with `defined` and
//! full integer constant expressions, `#extension`, `#pragma`, `#line`, and `#error`.
//! Expanded tokens stay zero-copy (`&'a str`) and preserve use-site physical lines.
use super::super::{MAX_DEPTH, MAX_TOKENS, Token};
use super::{Parser, Result, error};
use crate::quick::{Map, Set};
use std::sync::OnceLock;

const MAX_EXPANSIONS: usize = 65_536;
const MAX_HIDESETS: usize = 65_536;
const MAX_PENDING: usize = MAX_TOKENS * 4;
const MAX_LINE_STR: usize = 16_384;

fn line_str(line: usize) -> Option<&'static str> {
    static CACHE: OnceLock<Box<[String]>> = OnceLock::new();
    let table = CACHE.get_or_init(|| {
        (0..=MAX_LINE_STR)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    table.get(line).map(String::as_str)
}

fn is_dynamic_builtin(name: &str) -> bool {
    matches!(name, "__LINE__" | "__FILE__")
}

fn static_joined_word(s: &str) -> Option<&'static str> {
    Some(match s {
        "define" => "define",
        "undef" => "undef",
        "ifdef" => "ifdef",
        "ifndef" => "ifndef",
        "if" => "if",
        "elif" => "elif",
        "else" => "else",
        "endif" => "endif",
        "defined" => "defined",
        "extension" => "extension",
        "pragma" => "pragma",
        "error" => "error",
        "line" => "line",
        "GL_ES" => "GL_ES",
        "GL_FRAGMENT_PRECISION_HIGH" => "GL_FRAGMENT_PRECISION_HIGH",
        "__VERSION__" => "__VERSION__",
        "__LINE__" => "__LINE__",
        "__FILE__" => "__FILE__",
        "void" => "void",
        "float" => "float",
        "int" => "int",
        "uint" => "uint",
        "bool" => "bool",
        "vec2" => "vec2",
        "vec3" => "vec3",
        "vec4" => "vec4",
        "ivec2" => "ivec2",
        "ivec3" => "ivec3",
        "ivec4" => "ivec4",
        "uvec2" => "uvec2",
        "uvec3" => "uvec3",
        "uvec4" => "uvec4",
        "mat2" => "mat2",
        "mat3" => "mat3",
        "mat4" => "mat4",
        "return" => "return",
        "discard" => "discard",
        "true" => "true",
        "false" => "false",
        "const" => "const",
        "uniform" => "uniform",
        "in" => "in",
        "out" => "out",
        "inout" => "inout",
        "varying" => "varying",
        "attribute" => "attribute",
        "precision" => "precision",
        "highp" => "highp",
        "mediump" => "mediump",
        "lowp" => "lowp",
        "for" => "for",
        "while" => "while",
        "break" => "break",
        "continue" => "continue",
        "struct" => "struct",
        "sampler2D" => "sampler2D",
        "gl_Position" => "gl_Position",
        "gl_FragColor" => "gl_FragColor",
        "gl_FragCoord" => "gl_FragCoord",
        "gl_VertexID" => "gl_VertexID",
        "gl_InstanceID" => "gl_InstanceID",
        "==" => "==",
        "!=" => "!=",
        "<=" => "<=",
        ">=" => ">=",
        "&&" => "&&",
        "||" => "||",
        "<<" => "<<",
        ">>" => ">>",
        "<<=" => "<<=",
        ">>=" => ">>=",
        "+=" => "+=",
        "-=" => "-=",
        "*=" => "*=",
        "/=" => "/=",
        "%=" => "%=",
        "&=" => "&=",
        "|=" => "|=",
        "^=" => "^=",
        "++" => "++",
        "--" => "--",
        _ => return None,
    })
}

fn can_join_ident(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    ab.first()
        .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        && bb
            .first()
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

fn coalesce_spliced<'a>(tokens: &mut Vec<Token<'a>>, start: usize) -> Result<()> {
    if !tokens[start..].iter().any(|t| t.spliced_prev) {
        return Ok(());
    }
    let mut seen: Set<&'a str> = Set::default();
    for t in tokens.iter() {
        if !t.text.is_empty() && !t.spliced_prev {
            seen.insert(t.text);
        }
    }
    let mut out: Vec<Token<'a>> = Vec::with_capacity(tokens.len());
    out.extend_from_slice(&tokens[..start]);
    let mut i = start;
    while i < tokens.len() {
        let first = tokens[i];
        if first.text.is_empty() || i + 1 >= tokens.len() || !tokens[i + 1].spliced_prev {
            out.push(Token {
                spliced_prev: false,
                ..first
            });
            i += 1;
            continue;
        }
        if can_join_ident(first.text, tokens[i + 1].text) {
            let mut joined = String::from(first.text);
            let mut j = i + 1;
            while j < tokens.len()
                && tokens[j].spliced_prev
                && can_join_ident(&joined, tokens[j].text)
            {
                joined.push_str(tokens[j].text);
                j += 1;
            }
            let text = seen
                .get(joined.as_str())
                .copied()
                .or_else(|| static_joined_word(&joined))
                .ok_or_else(|| error(first.line, "unsupported line splice inside identifier"))?;
            out.push(Token {
                text,
                spliced_prev: false,
                ..first
            });
            i = j;
            continue;
        }
        let next = tokens[i + 1];
        let mut op = String::with_capacity(first.text.len() + next.text.len() + 1);
        op.push_str(first.text);
        op.push_str(next.text);
        if i + 2 < tokens.len() && tokens[i + 2].spliced_prev {
            let mut op3 = op.clone();
            op3.push_str(tokens[i + 2].text);
            if let Some(s) = static_joined_word(&op3) {
                out.push(Token {
                    text: s,
                    spliced_prev: false,
                    ..first
                });
                i += 3;
                continue;
            }
        }
        if let Some(s) = static_joined_word(&op) {
            out.push(Token {
                text: s,
                spliced_prev: false,
                ..first
            });
            i += 2;
            continue;
        }
        out.push(Token {
            spliced_prev: false,
            ..first
        });
        i += 1;
    }
    *tokens = out;
    Ok(())
}

fn is_ident_word(s: &str) -> bool {
    s.as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
}

/// Valid user-definable macro / parameter name per GLSL ES 3.00 §3.3.
/// `GL_*` and `defined` are reserved; `gl_*` is permitted as a macro name
/// (matching Mesa `glcpp`, e.g. `#define gl_VertexIndex gl_VertexID`). Names
/// that contain `__` are reserved as well, but defining one is no error.
fn macro_identifier(s: &str) -> bool {
    is_ident_word(s)
        && !s.starts_with("GL_")
        && !matches!(s, "defined" | "__VERSION__" | "__LINE__" | "__FILE__")
}

#[derive(Clone)]
struct Macro<'a> {
    params: Option<Vec<&'a str>>,
    body: Vec<(&'a str, bool)>,
}

impl Macro<'_> {
    fn same_definition(&self, other: &Self) -> bool {
        if self.params != other.params || self.body.len() != other.body.len() {
            return false;
        }
        self.body
            .iter()
            .zip(&other.body)
            .all(|((a, _), (b, _))| a == b)
    }
}

#[derive(Clone, Copy)]
struct ExpTok<'a> {
    text: &'a str,
    line: usize,
    logical_line: usize,
    leading_space: bool,
    hide: u32,
}

impl<'a> ExpTok<'a> {
    fn from_token(t: Token<'a>) -> Self {
        Self {
            text: t.text,
            line: t.line,
            logical_line: t.logical_line,
            leading_space: t.leading_space,
            hide: 0,
        }
    }

    fn into_token(self, call_line: Option<usize>) -> Token<'a> {
        Token {
            text: self.text,
            line: call_line.unwrap_or(self.line),
            logical_line: self.logical_line,
            leading_space: self.leading_space,
            spliced_prev: false,
        }
    }
}

#[derive(Default)]
struct Hidesets<'a>(Vec<Vec<&'a str>>);

impl<'a> Hidesets<'a> {
    fn slice(&self, id: u32) -> &[&'a str] {
        if id == 0 {
            &[]
        } else {
            &self.0[id as usize - 1]
        }
    }

    fn contains(&self, id: u32, name: &str) -> bool {
        self.slice(id).contains(&name)
    }

    fn intern(&mut self, set: Vec<&'a str>, line: usize) -> Result<u32> {
        if set.is_empty() {
            return Ok(0);
        }
        if self.0.len() >= MAX_HIDESETS {
            return Err(error(line, "macro expansion limit"));
        }
        self.0
            .try_reserve(1)
            .map_err(|_| error(line, "out of memory"))?;
        self.0.push(set);
        Ok(self.0.len() as u32)
    }

    fn add(&mut self, id: u32, name: &'a str, line: usize) -> Result<u32> {
        if self.contains(id, name) {
            return Ok(id);
        }
        let mut set = self.slice(id).to_vec();
        set.push(name);
        self.intern(set, line)
    }

    fn intersect(&mut self, a: u32, b: u32, line: usize) -> Result<u32> {
        if a == 0 || b == 0 {
            return Ok(0);
        }
        if a == b {
            return Ok(a);
        }
        let sa = self.slice(a);
        let sb = self.slice(b);
        let set: Vec<&'a str> = sa.iter().copied().filter(|s| sb.contains(s)).collect();
        self.intern(set, line)
    }

    fn union(&mut self, a: u32, b: u32, line: usize) -> Result<u32> {
        if a == 0 {
            return Ok(b);
        }
        if b == 0 || a == b {
            return Ok(a);
        }
        let mut set = self.slice(a).to_vec();
        for &s in self.slice(b) {
            if !set.contains(&s) {
                set.push(s);
            }
        }
        self.intern(set, line)
    }
}

struct Expander<'a, 'm> {
    macros: &'m Map<&'a str, Macro<'a>>,
    hidesets: &'m mut Hidesets<'a>,
    expansions: usize,
}

impl<'a, 'm> Expander<'a, 'm> {
    fn expand(
        &mut self,
        input: &[ExpTok<'a>],
        is_if_expr: bool,
        call_line: Option<usize>,
        out: &mut Vec<ExpTok<'a>>,
    ) -> Result<()> {
        let mut pending: Vec<ExpTok<'a>> = Vec::new();
        pending
            .try_reserve(input.len())
            .map_err(|_| error(call_line.unwrap_or(1), "out of memory"))?;
        pending.extend(input.iter().rev().copied());
        while let Some(t) = pending.pop() {
            let line = call_line.unwrap_or(t.line);
            if is_if_expr && t.text == "defined" {
                let next = pending
                    .pop()
                    .ok_or_else(|| error(line, "expected identifier after defined"))?;
                let name = if next.text == "(" {
                    let id = pending
                        .pop()
                        .ok_or_else(|| error(line, "expected identifier after defined"))?;
                    let close = pending
                        .pop()
                        .ok_or_else(|| error(line, "expected ) after defined identifier"))?;
                    if close.text != ")" {
                        return Err(error(line, "expected ) after defined identifier"));
                    }
                    id
                } else {
                    next
                };
                if !is_ident_word(name.text) {
                    return Err(error(line, "expected identifier after defined"));
                }
                if out.len() >= MAX_TOKENS {
                    return Err(error(line, "token count limit"));
                }
                out.push(ExpTok {
                    text: if is_dynamic_builtin(name.text) || self.macros.contains_key(name.text) {
                        "1"
                    } else {
                        "0"
                    },
                    line,
                    logical_line: t.logical_line,
                    leading_space: t.leading_space,
                    hide: 0,
                });
                continue;
            }
            if t.text == "__LINE__" {
                let s = line_str(line).ok_or_else(|| error(line, "line number limit"))?;
                if out.len() >= MAX_TOKENS {
                    return Err(error(line, "token count limit"));
                }
                out.push(ExpTok {
                    text: s,
                    line,
                    logical_line: t.logical_line,
                    leading_space: t.leading_space,
                    hide: 0,
                });
                continue;
            }
            if t.text == "__FILE__" {
                if out.len() >= MAX_TOKENS {
                    return Err(error(line, "token count limit"));
                }
                out.push(ExpTok {
                    text: "0",
                    line,
                    logical_line: t.logical_line,
                    leading_space: t.leading_space,
                    hide: 0,
                });
                continue;
            }
            if !self.hidesets.contains(t.hide, t.text)
                && let Some(m) = self.macros.get(t.text)
            {
                match &m.params {
                    None => {
                        self.bump_expansions(line)?;
                        let new_hide = self.hidesets.add(t.hide, t.text, line)?;
                        if pending.len() + m.body.len() > MAX_PENDING {
                            return Err(error(line, "macro expansion limit"));
                        }
                        pending
                            .try_reserve(m.body.len())
                            .map_err(|_| error(line, "out of memory"))?;
                        for (i, &(text, sp)) in m.body.iter().enumerate().rev() {
                            pending.push(ExpTok {
                                text,
                                line,
                                logical_line: t.logical_line,
                                leading_space: if i == 0 { t.leading_space } else { sp },
                                hide: new_hide,
                            });
                        }
                        continue;
                    }
                    Some(params) if pending.last().is_some_and(|n| n.text == "(") => {
                        self.bump_expansions(line)?;
                        let _open = pending.pop().unwrap();
                        let (raw_args, close_hide) = Self::collect_args(&mut pending, line)?;
                        if params.is_empty() {
                            if raw_args.len() > 1 || raw_args.first().is_some_and(|a| !a.is_empty())
                            {
                                return Err(error(line, "wrong number of macro arguments"));
                            }
                        } else if raw_args.len() != params.len() {
                            return Err(error(line, "wrong number of macro arguments"));
                        }
                        let mut expanded_args: Vec<Vec<ExpTok<'a>>> = Vec::new();
                        expanded_args
                            .try_reserve(raw_args.len())
                            .map_err(|_| error(line, "out of memory"))?;
                        for arg in &raw_args {
                            let mut buf = Vec::new();
                            self.expand(arg, false, Some(line), &mut buf)?;
                            expanded_args.push(buf);
                        }
                        let shared = self.hidesets.intersect(t.hide, close_hide, line)?;
                        let call_hide = self.hidesets.add(shared, t.text, line)?;
                        let mut subst: Vec<ExpTok<'a>> = Vec::new();
                        for &(text, sp) in &m.body {
                            if let Some(pos) = params.iter().position(|&p| p == text) {
                                for (ai, &at) in expanded_args[pos].iter().enumerate() {
                                    let hide = self.hidesets.union(at.hide, call_hide, line)?;
                                    if subst.len() >= MAX_PENDING {
                                        return Err(error(line, "macro expansion limit"));
                                    }
                                    subst.push(ExpTok {
                                        text: at.text,
                                        line,
                                        logical_line: t.logical_line,
                                        leading_space: if ai == 0 { sp } else { at.leading_space },
                                        hide,
                                    });
                                }
                            } else {
                                if subst.len() >= MAX_PENDING {
                                    return Err(error(line, "macro expansion limit"));
                                }
                                subst.push(ExpTok {
                                    text,
                                    line,
                                    logical_line: t.logical_line,
                                    leading_space: sp,
                                    hide: call_hide,
                                });
                            }
                        }
                        if let Some(first) = subst.first_mut() {
                            first.leading_space = t.leading_space;
                        }
                        if pending.len() + subst.len() > MAX_PENDING {
                            return Err(error(line, "macro expansion limit"));
                        }
                        pending
                            .try_reserve(subst.len())
                            .map_err(|_| error(line, "out of memory"))?;
                        pending.extend(subst.into_iter().rev());
                        continue;
                    }
                    Some(_) => {}
                }
            }
            if out.len() >= MAX_TOKENS {
                return Err(error(line, "token count limit"));
            }
            out.push(ExpTok {
                text: t.text,
                line,
                logical_line: t.logical_line,
                leading_space: t.leading_space,
                hide: t.hide,
            });
        }
        Ok(())
    }

    fn bump_expansions(&mut self, line: usize) -> Result<()> {
        self.expansions += 1;
        if self.expansions > MAX_EXPANSIONS {
            return Err(error(line, "macro expansion limit"));
        }
        Ok(())
    }

    fn collect_args(
        pending: &mut Vec<ExpTok<'a>>,
        line: usize,
    ) -> Result<(Vec<Vec<ExpTok<'a>>>, u32)> {
        let mut args: Vec<Vec<ExpTok<'a>>> = Vec::new();
        let mut cur: Vec<ExpTok<'a>> = Vec::new();
        let mut depth = 0usize;
        while let Some(tok) = pending.pop() {
            if tok.text == "(" {
                depth += 1;
                if depth > MAX_DEPTH {
                    return Err(error(line, "macro argument nesting limit"));
                }
                cur.push(tok);
            } else if tok.text == ")" {
                if depth == 0 {
                    if !args.is_empty() || !cur.is_empty() {
                        args.push(cur);
                    }
                    return Ok((args, tok.hide));
                }
                depth -= 1;
                cur.push(tok);
            } else if tok.text == "," && depth == 0 {
                args.push(std::mem::take(&mut cur));
            } else {
                cur.push(tok);
            }
        }
        Err(error(line, "unterminated macro invocation"))
    }
}

struct ExprEval<'a> {
    tokens: &'a [ExpTok<'a>],
    at: usize,
    line: usize,
    depth: usize,
}

impl<'a> ExprEval<'a> {
    fn peek(&self) -> Option<&'a str> {
        self.tokens.get(self.at).map(|t| t.text)
    }

    fn eat(&mut self, s: &str) -> bool {
        if self.peek() == Some(s) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(error(self.line, "preprocessor expression nesting limit"));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn eval_ternary(&mut self, active: bool) -> Result<i64> {
        let cond = self.eval_or(active)?;
        if self.eat("?") {
            let t = self.eval_ternary(active && cond != 0)?;
            if !self.eat(":") {
                return Err(error(self.line, "expected : in preprocessor expression"));
            }
            let f = self.eval_ternary(active && cond == 0)?;
            Ok(if cond != 0 { t } else { f })
        } else {
            Ok(cond)
        }
    }

    fn eval_or(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_and(active)?;
        while self.eat("||") {
            let rhs = self.eval_and(active && lhs == 0)?;
            lhs = i64::from(lhs != 0 || rhs != 0);
        }
        Ok(lhs)
    }

    fn eval_and(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_bitor(active)?;
        while self.eat("&&") {
            let rhs = self.eval_bitor(active && lhs != 0)?;
            lhs = i64::from(lhs != 0 && rhs != 0);
        }
        Ok(lhs)
    }

    fn eval_bitor(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_bitxor(active)?;
        while self.eat("|") {
            lhs |= self.eval_bitxor(active)?;
        }
        Ok(lhs)
    }

    fn eval_bitxor(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_bitand(active)?;
        while self.eat("^") {
            lhs ^= self.eval_bitand(active)?;
        }
        Ok(lhs)
    }

    fn eval_bitand(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_eq(active)?;
        while self.eat("&") {
            lhs &= self.eval_eq(active)?;
        }
        Ok(lhs)
    }

    fn eval_eq(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_rel(active)?;
        loop {
            if self.eat("==") {
                let rhs = self.eval_rel(active)?;
                lhs = i64::from(lhs == rhs);
            } else if self.eat("!=") {
                let rhs = self.eval_rel(active)?;
                lhs = i64::from(lhs != rhs);
            } else {
                return Ok(lhs);
            }
        }
    }

    fn eval_rel(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_shift(active)?;
        loop {
            if self.eat("<") {
                lhs = i64::from(lhs < self.eval_shift(active)?);
            } else if self.eat("<=") {
                lhs = i64::from(lhs <= self.eval_shift(active)?);
            } else if self.eat(">") {
                lhs = i64::from(lhs > self.eval_shift(active)?);
            } else if self.eat(">=") {
                lhs = i64::from(lhs >= self.eval_shift(active)?);
            } else {
                return Ok(lhs);
            }
        }
    }

    fn eval_shift(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_add(active)?;
        loop {
            if self.eat("<<") {
                let rhs = self.eval_add(active)?;
                lhs = if active {
                    lhs.wrapping_shl((rhs as u32) & 63)
                } else {
                    0
                };
            } else if self.eat(">>") {
                let rhs = self.eval_add(active)?;
                lhs = if active {
                    lhs.wrapping_shr((rhs as u32) & 63)
                } else {
                    0
                };
            } else {
                return Ok(lhs);
            }
        }
    }

    fn eval_add(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_mul(active)?;
        loop {
            if self.eat("+") {
                lhs = lhs.wrapping_add(self.eval_mul(active)?);
            } else if self.eat("-") {
                lhs = lhs.wrapping_sub(self.eval_mul(active)?);
            } else {
                return Ok(lhs);
            }
        }
    }

    fn eval_mul(&mut self, active: bool) -> Result<i64> {
        let mut lhs = self.eval_unary(active)?;
        loop {
            if self.eat("*") {
                lhs = lhs.wrapping_mul(self.eval_unary(active)?);
            } else if self.eat("/") {
                let rhs = self.eval_unary(active)?;
                if active {
                    if rhs == 0 {
                        return Err(error(self.line, "division by zero in preprocessor"));
                    }
                    lhs = lhs.wrapping_div(rhs);
                }
            } else if self.eat("%") {
                let rhs = self.eval_unary(active)?;
                if active {
                    if rhs == 0 {
                        return Err(error(self.line, "modulo by zero in preprocessor"));
                    }
                    lhs = lhs.wrapping_rem(rhs);
                }
            } else {
                return Ok(lhs);
            }
        }
    }

    fn eval_unary(&mut self, active: bool) -> Result<i64> {
        self.enter()?;
        let res = if self.eat("+") {
            self.eval_unary(active)
        } else if self.eat("-") {
            Ok(self.eval_unary(active)?.wrapping_neg())
        } else if self.eat("!") {
            Ok(i64::from(self.eval_unary(active)? == 0))
        } else if self.eat("~") {
            Ok(!self.eval_unary(active)?)
        } else if self.eat("(") {
            let v = self.eval_ternary(active)?;
            if !self.eat(")") {
                Err(error(self.line, "expected ) in preprocessor expression"))
            } else {
                Ok(v)
            }
        } else {
            let Some(tok) = self.tokens.get(self.at) else {
                return Err(error(self.line, "expected preprocessor integer expression"));
            };
            self.at += 1;
            if is_ident_word(tok.text) {
                // Undefined identifiers evaluate to 0 per GLSL ES 3.00 §3.3.
                Ok(0)
            } else {
                parse_pp_int(tok.text, self.line)
            }
        };
        self.leave();
        res
    }
}

fn parse_pp_int(s: &str, line: usize) -> Result<i64> {
    if s.contains(['.', 'e', 'E']) && !(s.starts_with("0x") || s.starts_with("0X")) {
        return Err(error(
            line,
            "floating-point literal in preprocessor expression",
        ));
    }
    let trimmed = s.strip_suffix(['u', 'U']).unwrap_or(s);
    let val = if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else if trimmed.len() > 1 && trimmed.starts_with('0') {
        u64::from_str_radix(&trimmed[1..], 8)
    } else {
        trimmed.parse::<u64>()
    };
    val.map(|v| v as i64)
        .map_err(|_| error(line, "invalid integer literal in preprocessor expression"))
}

fn eval_if_expr<'a>(
    raw: &[Token<'a>],
    line: usize,
    macros: &Map<&'a str, Macro<'a>>,
    hidesets: &mut Hidesets<'a>,
) -> Result<bool> {
    if raw.is_empty() {
        return Err(error(line, "expected preprocessor integer expression"));
    }
    let exp_in: Vec<ExpTok<'a>> = raw.iter().copied().map(ExpTok::from_token).collect();
    let mut expanded = Vec::new();
    let mut expander = Expander {
        macros,
        hidesets,
        expansions: 0,
    };
    expander.expand(&exp_in, true, Some(line), &mut expanded)?;
    let mut ev = ExprEval {
        tokens: &expanded,
        at: 0,
        line,
        depth: 0,
    };
    let val = ev.eval_ternary(true)?;
    if ev.at != expanded.len() {
        return Err(error(line, "unexpected token in preprocessor expression"));
    }
    Ok(val != 0)
}

#[derive(Clone, Copy)]
struct CondFrame {
    line: usize,
    parent_active: bool,
    any_taken: bool,
    active: bool,
    saw_else: bool,
}

fn parse_define<'a>(args: &[Token<'a>], line: usize) -> Result<(&'a str, Macro<'a>)> {
    let Some((name_tok, rest)) = args.split_first() else {
        return Err(error(line, "expected macro name after #define"));
    };
    let name = name_tok.text;
    if !macro_identifier(name) {
        return Err(error(line, "invalid or reserved macro name"));
    }
    let (params, body_slice) = if rest
        .first()
        .is_some_and(|t| t.text == "(" && !t.leading_space)
    {
        let mut idx = 1usize;
        let mut params = Vec::new();
        if rest.get(idx).is_some_and(|t| t.text == ")") {
            idx += 1;
        } else {
            loop {
                let Some(pt) = rest.get(idx) else {
                    return Err(error(line, "unterminated macro parameter list"));
                };
                if !macro_identifier(pt.text) || params.contains(&pt.text) {
                    return Err(error(line, "invalid or duplicate macro parameter"));
                }
                params.push(pt.text);
                idx += 1;
                let Some(sep) = rest.get(idx) else {
                    return Err(error(line, "unterminated macro parameter list"));
                };
                idx += 1;
                if sep.text == ")" {
                    break;
                }
                if sep.text != "," {
                    return Err(error(line, "expected , or ) in macro parameter list"));
                }
            }
        }
        (Some(params), &rest[idx..])
    } else {
        (None, rest)
    };
    if body_slice.iter().any(|t| t.text == "#") {
        return Err(error(
            line,
            "token pasting and stringification are unsupported",
        ));
    }
    let body = body_slice
        .iter()
        .map(|t| (t.text, t.leading_space))
        .collect();
    Ok((name, Macro { params, body }))
}

/// Extensions that a shader has to ask for before it uses them.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Extensions {
    pub blend_func_extended: bool,
    pub image_atomic: bool,
}
impl Extensions {
    fn set(&mut self, name: &str, on: bool) {
        match name {
            "GL_EXT_blend_func_extended" => self.blend_func_extended = on,
            "GL_OES_shader_image_atomic" => self.image_atomic = on,
            "all" if !on => *self = Self::default(),
            _ => (),
        }
    }
}

fn supported_extension(name: &str) -> bool {
    matches!(
        name,
        "GL_OES_standard_derivatives"
            | "GL_EXT_shader_framebuffer_fetch"
            | "GL_EXT_shader_framebuffer_fetch_non_coherent"
            | "GL_EXT_blend_func_extended"
            | "GL_EXT_frag_depth"
            | "GL_OES_shader_image_atomic"
    )
}

fn version_str(version: u16) -> &'static str {
    match version {
        100 => "100",
        110 => "110",
        120 => "120",
        130 => "130",
        140 => "140",
        150 => "150",
        300 => "300",
        310 => "310",
        320 => "320",
        330 => "330",
        _ => "100",
    }
}

fn flush_chunk<'a>(
    chunk: &[Token<'a>],
    macros: &Map<&'a str, Macro<'a>>,
    hidesets: &mut Hidesets<'a>,
    out: &mut Vec<Token<'a>>,
) -> Result<()> {
    if chunk.is_empty() {
        return Ok(());
    }
    let exp_in: Vec<ExpTok<'a>> = chunk.iter().copied().map(ExpTok::from_token).collect();
    let mut expanded = Vec::new();
    let mut expander = Expander {
        macros,
        hidesets,
        expansions: 0,
    };
    expander.expand(&exp_in, false, None, &mut expanded)?;
    if out.len() + expanded.len() > MAX_TOKENS {
        return Err(error(chunk[0].line, "token count limit"));
    }
    out.try_reserve(expanded.len())
        .map_err(|_| error(chunk[0].line, "out of memory"))?;
    out.extend(expanded.into_iter().map(|t| t.into_token(None)));
    Ok(())
}

pub(super) fn apply(
    p: &mut Parser<'_>,
    version: u16,
    is_es: bool,
    highp: bool,
) -> Result<Extensions> {
    coalesce_spliced(&mut p.tokens, p.at)?;
    if !p.tokens[p.at..].iter().any(|t| {
        matches!(
            t.text,
            "#" | "GL_ES"
                | "__VERSION__"
                | "__LINE__"
                | "__FILE__"
                | "GL_FRAGMENT_PRECISION_HIGH"
                | "GL_EXT_shader_framebuffer_fetch"
                | "GL_EXT_shader_framebuffer_fetch_non_coherent"
                | "GL_EXT_blend_func_extended"
                | "GL_EXT_frag_depth"
                | "GL_OES_shader_image_atomic"
        )
    }) {
        return Ok(Extensions::default());
    }
    let mut macros: Map<&str, Macro<'_>> = Map::default();
    macros.insert(
        "__VERSION__",
        Macro {
            params: None,
            body: vec![(version_str(version), false)],
        },
    );
    if is_es {
        macros.insert(
            "GL_ES",
            Macro {
                params: None,
                body: vec![("1", false)],
            },
        );
        for ext in [
            "GL_EXT_shader_framebuffer_fetch",
            "GL_EXT_shader_framebuffer_fetch_non_coherent",
            "GL_EXT_blend_func_extended",
            "GL_EXT_frag_depth",
            "GL_OES_shader_image_atomic",
        ] {
            macros.insert(
                ext,
                Macro {
                    params: None,
                    body: vec![("1", false)],
                },
            );
        }
    }
    if highp {
        macros.insert(
            "GL_FRAGMENT_PRECISION_HIGH",
            Macro {
                params: None,
                body: vec![("1", false)],
            },
        );
    }
    let mut hidesets = Hidesets::default();
    let mut stack: Vec<CondFrame> = Vec::new();
    let mut extensions = Extensions::default();
    let mut out: Vec<Token<'_>> = Vec::new();
    out.try_reserve(p.tokens.len())
        .map_err(|_| error(1, "out of memory"))?;
    out.extend_from_slice(&p.tokens[..p.at]);
    let mut src = p.at;
    let mut chunk_start = src;
    while !p.tokens[src].text.is_empty() {
        let t = p.tokens[src];
        if t.text != "#" {
            src += 1;
            continue;
        }
        let skip = stack.last().is_some_and(|f| !f.active);
        if !skip {
            flush_chunk(
                &p.tokens[chunk_start..src],
                &macros,
                &mut hidesets,
                &mut out,
            )?;
        }
        if src > 0 && p.tokens[src - 1].logical_line == t.logical_line {
            return Err(error(t.line, "directive must start a line"));
        }
        let first = src;
        while !p.tokens[src].text.is_empty() && p.tokens[src].logical_line == t.logical_line {
            src += 1;
        }
        chunk_start = src;
        let line_toks = &p.tokens[first + 1..src];
        let Some((dir, args)) = line_toks.split_first() else {
            // Bare `#` is a valid null directive per GLSL ES 3.00 §3.3.
            continue;
        };
        match dir.text {
            "ifdef" | "ifndef" => {
                if stack.len() >= MAX_DEPTH {
                    return Err(error(t.line, "conditional directive nesting limit"));
                }
                if args.len() != 1 || !is_ident_word(args[0].text) {
                    return Err(error(t.line, "expected identifier after #ifdef/#ifndef"));
                }
                let defined = is_dynamic_builtin(args[0].text) || macros.contains_key(args[0].text);
                let taken = if dir.text == "ifdef" {
                    defined
                } else {
                    !defined
                };
                let parent_active = !skip;
                stack.push(CondFrame {
                    line: t.line,
                    parent_active,
                    any_taken: parent_active && taken,
                    active: parent_active && taken,
                    saw_else: false,
                });
            }
            "if" => {
                if stack.len() >= MAX_DEPTH {
                    return Err(error(t.line, "conditional directive nesting limit"));
                }
                if args.is_empty() {
                    return Err(error(t.line, "expected preprocessor integer expression"));
                }
                let parent_active = !skip;
                let taken = if parent_active {
                    eval_if_expr(args, t.line, &macros, &mut hidesets)?
                } else {
                    false
                };
                stack.push(CondFrame {
                    line: t.line,
                    parent_active,
                    any_taken: taken,
                    active: taken,
                    saw_else: false,
                });
            }
            "elif" => {
                let Some(frame) = stack.last_mut() else {
                    return Err(error(t.line, "unmatched #elif directive"));
                };
                if frame.saw_else {
                    return Err(error(t.line, "#elif after #else"));
                }
                if args.is_empty() {
                    return Err(error(t.line, "expected preprocessor integer expression"));
                }
                if frame.parent_active && !frame.any_taken {
                    let taken = eval_if_expr(args, t.line, &macros, &mut hidesets)?;
                    frame.active = taken;
                    frame.any_taken = taken;
                } else {
                    frame.active = false;
                }
            }
            "else" => {
                let Some(frame) = stack.last_mut() else {
                    return Err(error(t.line, "unmatched #else directive"));
                };
                if frame.saw_else || !args.is_empty() {
                    return Err(error(t.line, "malformed #else directive"));
                }
                frame.saw_else = true;
                frame.active = frame.parent_active && !frame.any_taken;
                frame.any_taken = true;
            }
            "endif" => {
                if !args.is_empty() || stack.pop().is_none() {
                    return Err(error(t.line, "unmatched or malformed #endif directive"));
                }
            }
            _ if skip => {}
            "define" => {
                let (name, def) = parse_define(args, t.line)?;
                if let Some(old) = macros.get(name)
                    && !old.same_definition(&def)
                {
                    return Err(error(t.line, "conflicting macro redefinition"));
                }
                macros
                    .try_reserve(1)
                    .map_err(|_| error(t.line, "out of memory"))?;
                macros.insert(name, def);
            }
            "undef" => {
                if args.len() != 1 || !macro_identifier(args[0].text) {
                    return Err(error(t.line, "invalid or reserved macro name"));
                }
                macros.remove(args[0].text);
            }
            "extension" => match args {
                [ext, colon, behavior] if colon.text == ":" && is_ident_word(ext.text) => {
                    match behavior.text {
                        "warn" => extensions.set(ext.text, true),
                        "disable" => extensions.set(ext.text, false),
                        "enable" => {
                            // GLSL ES 3.00 §3.3 allows unknown extensions with `: enable`
                            // (treated as unsupported with a warning); `all` may not be enabled.
                            if ext.text == "all" {
                                return Err(error(t.line, "cannot enable all extensions"));
                            }
                            extensions.set(ext.text, true);
                        }
                        "require" => {
                            if ext.text == "all" || !supported_extension(ext.text) {
                                return Err(error(t.line, "unsupported required extension"));
                            }
                            extensions.set(ext.text, true);
                        }
                        _ => {
                            return Err(error(t.line, "unsupported or malformed #extension"));
                        }
                    }
                }
                _ => return Err(error(t.line, "unsupported or malformed #extension")),
            },
            "pragma" => {}
            "line" => {
                if args.is_empty()
                    || args.len() > 2
                    || args.iter().any(|a| parse_pp_int(a.text, t.line).is_err())
                {
                    return Err(error(t.line, "malformed #line directive"));
                }
            }
            "error" => return Err(error(t.line, "#error directive")),
            _ => return Err(error(t.line, "unsupported or malformed graphics directive")),
        }
    }
    if let Some(frame) = stack.last() {
        return Err(error(frame.line, "unterminated conditional directive"));
    }
    flush_chunk(
        &p.tokens[chunk_start..src],
        &macros,
        &mut hidesets,
        &mut out,
    )?;
    out.push(p.tokens[src]);
    p.tokens = out;
    Ok(extensions)
}
