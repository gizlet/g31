//! The order of the qualifiers in front of a type.
use super::*;
use std::ops::Range;

const LAYOUT: u8 = 0;
const MEMORY: u8 = 5;

/// Where a qualifier is among the others, as the parsers read them.
fn place(text: &str) -> Option<u8> {
    Some(match text {
        "layout" => LAYOUT,
        "precise" => 1,
        "invariant" => 2,
        "flat" | "smooth" | "noperspective" => 3,
        "centroid" | "sample" | "patch" => 4,
        "coherent" | "volatile" | "restrict" | "readonly" | "writeonly" => MEMORY,
        "const" => 6,
        "in" | "out" | "inout" | "uniform" | "buffer" | "shared" | "attribute" | "varying" => 7,
        "highp" | "mediump" | "lowp" => 8,
        _ => return None,
    })
}

impl<'a> Reader<'a> {
    /// Since GLSL ES 3.10 qualifiers can have any order. Give them the one that
    /// they had to have before, and refuse another one in older shaders.
    pub(super) fn arrange_qualifiers(&mut self) -> Result<()> {
        if self.translated {
            return Ok(());
        }
        let mut at = 0;
        let mut found = Vec::new();
        while at < self.p.tokens.len() {
            found.clear();
            let mut end = at;
            while let Some((place, next)) = self.qualifier(end) {
                found.push((place, end..next));
                end = next;
            }
            if found.len() > 1 {
                self.arrange(&mut found, at..end)?;
            }
            at = end.max(at + 1);
        }
        Ok(())
    }

    /// The qualifier at a token, and where the next one is.
    fn qualifier(&self, at: usize) -> Option<(u8, usize)> {
        let text = |i: usize| self.p.tokens.get(i).map_or("", |t| t.text);
        let place = place(text(at))?;
        if place != LAYOUT {
            return Some((place, at + 1));
        }
        let mut open = 0;
        for i in at + 1.. {
            match text(i) {
                "(" => open += 1,
                ")" => open -= 1,
                "" => return None,
                _ => {}
            }
            // It is a name where no list follows.
            if open == 0 {
                return (i > at + 1).then_some((place, i + 1));
            }
        }
        None
    }

    fn arrange(&mut self, found: &mut [(u8, Range<usize>)], all: Range<usize>) -> Result<()> {
        let line = self.p.tokens[all.start].line;
        let sorted = found.is_sorted_by_key(|q| q.0);
        if !sorted && !self.language.es310() {
            return Err(error(line, "qualifiers in the wrong order"));
        }
        found.sort_by_key(|q| q.0);
        let twice = |pair: &[(u8, Range<usize>)]| {
            pair[0].0 == pair[1].0 && !matches!(pair[0].0, LAYOUT | MEMORY)
        };
        if found.windows(2).any(twice) {
            return Err(error(line, "two qualifiers of the same kind"));
        }
        if !sorted {
            let tokens = found.iter().flat_map(|q| &self.p.tokens[q.1.clone()]);
            let tokens: Vec<_> = tokens.copied().collect();
            self.p.tokens[all].copy_from_slice(&tokens);
        }
        Ok(())
    }
}
