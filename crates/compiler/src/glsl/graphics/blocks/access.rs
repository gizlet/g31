use super::{Declarations, Kind, Parser, Result, Selection, Shape, Word, error, lex};

fn index(p: &mut Parser<'_>, bound: u32) -> Result<u32> {
    p.expect("[")?;
    let line = p.current().line;
    let i = p.decimal()?;
    if i >= bound {
        return Err(error(line, "constant uniform index out of bounds"));
    }
    p.expect("]")?;
    Ok(i)
}

fn swizzle(p: &mut Parser<'_>, offsets: &[u32]) -> Result<Vec<u32>> {
    let token = p.take()?;
    let bad = error(token.line, "invalid block swizzle");
    if token.text.len() > 4 {
        return Err(bad);
    }
    for alphabet in [b"xyzw", b"rgba", b"stpq"] {
        if token.text.as_bytes().iter().all(|c| alphabet.contains(c)) {
            return token
                .text
                .bytes()
                .map(|c| {
                    let lane = alphabet.iter().position(|&b| b == c).ok_or(bad)?;
                    offsets.get(lane).copied().ok_or(bad)
                })
                .collect();
        }
    }
    Err(bad)
}

fn positions(
    p: &mut Parser<'_>,
    mut shape: Shape,
    offset: u32,
    row_major: bool,
) -> Result<(Shape, Vec<u32>)> {
    let mut first = 0;
    if shape.columns > 1 && p.current().text == "[" {
        first = index(p, u32::from(shape.columns))?;
        shape.columns = 1;
    }
    let mut words = Vec::new();
    for c in first..first + u32::from(shape.columns) {
        for r in 0..u32::from(shape.rows) {
            let (vector, lane) = if row_major { (r, c) } else { (c, r) };
            words.push(offset + 16 * vector + 4 * lane);
        }
    }
    while shape.columns == 1 && shape.rows > 1 {
        if p.current().text == "[" {
            words = vec![words[index(p, u32::from(shape.rows))? as usize]];
        } else if p.eat(".") {
            words = swizzle(p, &words)?;
        } else {
            break;
        }
        shape.rows = words.len() as u8;
    }
    Ok((shape, words))
}

impl Declarations {
    /// Single static expression for tools and tests. Unknown roots, dynamic
    /// indices and aggregate loads are diagnosed, never treated as offset zero.
    pub fn select(&mut self, expression: &str) -> Result<Selection> {
        let mut p = Parser {
            tokens: lex(expression)?,
            at: 0,
            version: 0,
            names: Vec::new(),
            nodes: Vec::new(),
            lines: Vec::new(),
        };
        let end = self.words.len();
        let result = self.operand(&mut p)?;
        if !p.current().text.is_empty() {
            for w in self.words.drain(end..) {
                self.inputs.remove(&(w.block, w.offset));
            }
            return Err(error(p.current().line, "invalid uniform selection"));
        }
        result.ok_or(error(p.current().line, "expected uniform operand"))
    }

    /// Invoke before Reader consumes an identifier. On a miss, consume
    /// nothing and allow the original expression parser to handle the name.
    pub(in super::super) fn operand(&mut self, p: &mut Parser<'_>) -> Result<Option<Selection>> {
        let root = p.current();
        let Some(def) = self.definitions.iter().find(|d| match &d.instance {
            Some(instance) => instance == root.text,
            None => d.record.members().iter().any(|f| f.name == root.text),
        }) else {
            return Ok(None);
        };
        let mut element = 0;
        if def.instance.is_some() {
            p.take()?;
            for &dim in &def.dimensions {
                element = element * dim + index(p, dim)?;
            }
            p.expect(".")?;
        }
        let block = def.first + element as usize;
        let mut node = &*def.record;
        let mut offset = 0;
        loop {
            match &node.kind {
                Kind::Record(_, fields) => {
                    let name = p.take()?;
                    let field = fields
                        .iter()
                        .find(|f| f.name == name.text)
                        .ok_or(error(name.line, "unknown block member"))?;
                    offset += field.offset;
                    node = &field.node;
                }
                Kind::Array(next, count, stride) => {
                    offset += index(p, *count)? * stride;
                    node = next;
                }
                Kind::Value(shape, row_major, _) => {
                    let (shape, offsets) = positions(p, *shape, offset, *row_major)?;
                    let mut slots = Vec::new();
                    for offset in offsets {
                        let word = Word {
                            block,
                            offset,
                            scalar: shape.scalar,
                        };
                        let slot = self.inputs.entry((block, offset)).or_insert_with(|| {
                            let slot = self.words.len();
                            self.words.push(word);
                            slot
                        });
                        slots.push(*slot);
                    }
                    return Ok(Some(Selection { shape, slots }));
                }
            }
            if matches!(node.kind, Kind::Record(..)) {
                p.expect(".")?;
            }
        }
    }
}
