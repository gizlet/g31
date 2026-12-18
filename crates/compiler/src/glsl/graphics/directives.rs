//! Handle directives in source order, borrowing identifier spellings from
//! the source. A replacement keeps the use site's line and token boundary.
use super::{Parser, Result, error};
use std::collections::HashMap;

fn identifier(s: &str) -> bool {
    // The lexer already grouped the complete ASCII identifier.
    s.as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        && !s.starts_with("GL_")
        && !s.contains("__")
        && s != "defined"
}

pub(super) fn apply(
    p: &mut Parser<'_>,
    source: &str,
    highp: bool,
    allow_numeric: bool,
) -> Result<()> {
    if !p.tokens[p.at..].iter().any(|t| t.text == "#") {
        return Ok(());
    }
    // A splice can extend a line comment over a following directive.
    if source.contains('\\')
        && let Some(line) = source.lines().position(|s| s.ends_with('\\'))
    {
        return Err(error(line + 1, "line splicing is unsupported"));
    }
    // Keys with None are replacement targets. Reject nested aliases in
    // either declaration order so a single substitution is always enough.
    let mut aliases = HashMap::new();
    let mut start = None;
    let mut skip = false;
    let mut src = p.at;
    let mut dst = src;
    while !p.tokens[src].text.is_empty() {
        let mut t = p.tokens[src];
        if t.text != "#" {
            if !skip {
                if let Some(&Some(value)) = aliases.get(t.text) {
                    t.text = value;
                }
                p.tokens[dst] = t;
                dst += 1;
            }
            src += 1;
            continue;
        }
        if p.tokens[src - 1].line == t.line {
            return Err(error(t.line, "directive must start a line"));
        }
        let first = src;
        while !p.tokens[src].text.is_empty() && p.tokens[src].line == t.line {
            src += 1;
        }
        match &p.tokens[first + 1..src] {
            [directive, name, value] if directive.text == "define" => {
                let (name, value) = (name.text, value.text);
                let is_num =
                    allow_numeric && value.as_bytes().first().is_some_and(u8::is_ascii_digit);
                if !identifier(name) || !(identifier(value) || is_num) || name.starts_with("gl_") {
                    return Err(error(
                        t.line,
                        "expected a single identifier or numeric alias",
                    ));
                }
                if !skip {
                    if name == value
                        || (!is_num && matches!(aliases.get(value), Some(Some(_))))
                        || aliases.get(name).is_some_and(|old| *old != Some(value))
                    {
                        return Err(error(
                            t.line,
                            "recursive, nested or conflicting macro alias",
                        ));
                    }
                    aliases
                        .try_reserve(2)
                        .map_err(|_| error(t.line, "out of memory"))?;
                    aliases.insert(name, Some(value));
                    if !is_num {
                        aliases.insert(value, None);
                    }
                }
            }
            [directive, ext, colon, behavior]
                if directive.text == "extension"
                    && colon.text == ":"
                    && ext.text == "GL_OES_standard_derivatives"
                    && matches!(behavior.text, "enable" | "require" | "warn" | "disable") => {}
            [directive, flag]
                if highp
                    && start.is_none()
                    && directive.text == "ifdef"
                    && flag.text == "GL_FRAGMENT_PRECISION_HIGH" =>
            {
                start = Some(t.line);
            }
            [directive] if start.is_some() && !skip && directive.text == "else" => skip = true,
            [directive] if start.is_some() && directive.text == "endif" => {
                start = None;
                skip = false;
            }
            _ => return Err(error(t.line, "unsupported or malformed graphics directive")),
        }
    }
    if let Some(line) = start {
        return Err(error(line, "unterminated precision directive"));
    }
    p.tokens[dst] = p.tokens[src];
    p.tokens.truncate(dst + 1);
    Ok(())
}
