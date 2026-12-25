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

// One FAU word carries the integer selector and a second word carries
// integer one. The stage linker checks the remaining live lanes, other
// uniforms and literals against the same 64-word limit.
const MAX_CASES: u32 = 64 - 2;

struct Dynamic {
    index: Word,
    count: u32,
    stride: u32,
}
struct Resolved {
    shape: Shape,
    block: usize,
    offsets: Vec<u32>,
    dynamic: Option<Dynamic>,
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
            max_nodes: super::super::MAX_NODES,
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
        Ok(self.read(p, &|_| false)?.map(|(selection, _)| selection))
    }

    fn intern(&mut self, word: Word) -> usize {
        *self
            .inputs
            .entry((word.block, word.offset))
            .or_insert_with(|| {
                let slot = self.words.len();
                self.words.push(word);
                slot
            })
    }

    /// Resolve a single dynamic member array index. Block instance indices
    /// and any subscripts in the selector itself must remain static. Pack
    /// slots by element, then by the selected logical component order.
    pub(in super::super) fn read(
        &mut self,
        p: &mut Parser<'_>,
        allow_dynamic: &dyn Fn(&str) -> bool,
    ) -> Result<Option<(Selection, Option<usize>)>> {
        let Some(Resolved {
            shape,
            block,
            offsets,
            dynamic,
        }) = self.resolve(p, allow_dynamic)?
        else {
            return Ok(None);
        };
        let (selector, count, stride) = dynamic.map_or((None, 1, 0), |d| {
            (Some(self.intern(d.index)), d.count, d.stride)
        });
        let mut slots = super::super::reserve(offsets.len() * count as usize)
            .map_err(|_| error(p.current().line, "uniform table allocation failed"))?;
        for element in 0..count {
            for &base in &offsets {
                slots.push(self.intern(Word {
                    block,
                    offset: base + stride * element,
                    scalar: shape.scalar,
                }));
            }
        }
        Ok(Some((Selection { shape, slots }, selector)))
    }

    fn resolve(
        &self,
        p: &mut Parser<'_>,
        allow_dynamic: &dyn Fn(&str) -> bool,
    ) -> Result<Option<Resolved>> {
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
        let mut dynamic = None;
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
                    if p.current().text == "["
                        && p.tokens[p.at + 1]
                            .text
                            .as_bytes()
                            .first()
                            .is_some_and(|x| x.is_ascii_alphabetic() || *x == b'_')
                        && allow_dynamic(p.tokens[p.at + 1].text)
                    {
                        let line = p.take()?.line;
                        if dynamic.is_some() || *count > MAX_CASES {
                            return Err(error(
                                line,
                                "unsupported dynamic uniform array dimensions",
                            ));
                        }
                        let bad =
                            error(line, "expected a scalar int or uint uniform block selector");
                        let s = self.resolve(p, &|_| false)?.ok_or(bad)?;
                        if !matches!(s.shape.scalar, super::Scalar::Int | super::Scalar::Uint)
                            || s.offsets.len() != 1
                        {
                            return Err(bad);
                        }
                        p.expect("]")?;
                        dynamic = Some(Dynamic {
                            index: Word {
                                block: s.block,
                                offset: s.offsets[0],
                                scalar: s.shape.scalar,
                            },
                            count: *count,
                            stride: *stride,
                        });
                    } else {
                        offset += index(p, *count)? * stride;
                    }
                    node = next;
                }
                Kind::Value(shape, row_major, _) => {
                    let (shape, offsets) = positions(p, *shape, offset, *row_major)?;
                    return Ok(Some(Resolved {
                        shape,
                        block,
                        offsets,
                        dynamic,
                    }));
                }
            }
            if matches!(node.kind, Kind::Record(..)) {
                p.expect(".")?;
            }
        }
    }
}
