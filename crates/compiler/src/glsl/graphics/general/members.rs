//! Reads from uniform blocks. Fields and constant subscripts add up to an
//! offset, and all other subscripts to one index into the uniform buffer.
use super::*;
use crate::glsl::graphics::blocks::{Part, Place};
use places::Subscript;

/// Part of a block that starts at a position known only at run time.
#[derive(Clone, Copy)]
struct Moving {
    /// A node with the number of the element, already multiplied to units of
    /// `stride`.
    index: usize,
    /// Words from one unit to the next.
    stride: u32,
    /// Units up to the last element, and one more.
    count: u32,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl<'a> Reader<'a> {
    /// Read a part of a uniform block, such as `frame.lights[i].color`. What
    /// follows a vector or a scalar is left to the caller. Returns None if the
    /// name does not belong to a block.
    pub(super) fn block_member(&mut self, depth: usize) -> Result<Option<Value>> {
        let name = self.p.current();
        // Variables of functions hide the names of blocks.
        if self.variable(name.text).is_some() {
            return Ok(None);
        }
        let Some((mut place, dimensions)) = self.blocks.place(name.text) else {
            return Ok(None);
        };
        let dimensions = dimensions.to_vec();
        self.p.take()?;
        let mut element = 0;
        for count in dimensions {
            self.p.expect("[")?;
            match self.subscript(count as usize, depth)? {
                Subscript::Constant(k) => element = element * count as usize + k,
                Subscript::Node(_) => {
                    return Err(error(name.line, "uniform block index must be constant"));
                }
            }
        }
        place.block += element;
        let mut moving = None;
        loop {
            let line = self.p.current().line;
            match place.part() {
                Part::Record(_) if self.p.eat(".") => {
                    let field = self.p.take()?;
                    place = place
                        .field(field.text)
                        .ok_or(error(field.line, "unknown block member"))?;
                }
                Part::Array(count, stride) if self.p.eat("[") => {
                    place.offset += self.block_index(&mut moving, count, stride, depth)?;
                    place = place.element();
                }
                Part::Array(count, _) if self.eat_length() => {
                    return self.signed_number(count as usize, line).map(Some);
                }
                Part::Value(shape, row_major) => {
                    let [mut columns, mut rows] = [shape.columns, shape.rows].map(u32::from);
                    let (to_column, to_row) = if row_major { (4, 16) } else { (16, 4) };
                    if columns > 1 && self.p.eat("[") {
                        let at = self.block_index(&mut moving, columns, to_column, depth)?;
                        place.offset += at;
                        columns = 1;
                    }
                    // Subscripts of a vector that are constant select a scalar
                    // of the loaded value. Nothing else is needed for them.
                    if columns == 1
                        && rows > 1
                        && self.p.current().text == "["
                        && !self.p.tokens.get(self.p.at + 1).is_some_and(|t| {
                            t.text.as_bytes().first().is_some_and(u8::is_ascii_digit)
                        })
                    {
                        self.p.take()?;
                        place.offset += self.block_index(&mut moving, rows, to_row, depth)?;
                        rows = 1;
                    }
                    let offsets = (0..columns)
                        .flat_map(|c| (0..rows).map(move |r| c * to_column + r * to_row));
                    let class = match shape.scalar {
                        blocks::Scalar::Float => Class::Float,
                        blocks::Scalar::Int => Class::Sint,
                        blocks::Scalar::Uint => Class::Uint,
                        blocks::Scalar::Bool => Class::Bool,
                    };
                    let ty = Ty::plain(class, (columns * rows) as usize, columns as usize);
                    let mut value = Value::of(ty);
                    for (dst, at) in value.idx.iter_mut().zip(offsets) {
                        *dst = self.block_word(&place, moving, at, shape.scalar, name.line)?;
                    }
                    if value.len == 1 {
                        value.idx = Lanes::all(value.idx[0]);
                    }
                    return Ok(Some(value));
                }
                Part::Record(_) | Part::Array(..) => {
                    let ty = self
                        .block_type(&place)
                        .ok_or(error(line, "unsupported block member type"))?
                        .value(line)?;
                    let mut value = Value::of(ty);
                    let mut lanes = Vec::with_capacity(value.len);
                    self.block_lanes(&place, moving, name.line, &mut lanes)?;
                    value.idx[..value.len].copy_from_slice(&lanes);
                    return Ok(Some(value));
                }
            }
        }
    }

    /// Read `index]` of an array in a block. Returns the constant part of the
    /// offset in bytes and adds the rest to `moving`.
    fn block_index(
        &mut self,
        moving: &mut Option<Moving>,
        count: u32,
        stride: u32,
        depth: usize,
    ) -> Result<u32> {
        let line = self.p.current().line;
        let at = self.p.at;
        let node = match self.subscript(count as usize, depth)? {
            Subscript::Constant(k) => return Ok(k as u32 * stride),
            Subscript::Node(node) => node,
        };
        debug_assert!(self.p.at > at);
        let number = |node| Value {
            class: Class::Uint,
            ..Value::single(node)
        };
        let index = number(node);
        let stride = stride / 4;
        let (outer, inner) = match *moving {
            None => (None, stride),
            Some(m) => (Some(m), gcd(m.stride, stride)),
        };
        // `UniformLoad` keeps the stride in a byte.
        let unit = if inner > 252 { 4 } else { inner };
        let mut units = (count - 1) * (stride / unit);
        let mut index = self.scaled(index, stride / unit, line)?;
        if let Some(m) = outer {
            units += (m.count - 1) * (m.stride / unit);
            let before = self.scaled(number(m.index), m.stride / unit, line)?;
            index = self.integer_binary("+", before, index, line)?;
        }
        *moving = Some(Moving {
            index: index.idx[0],
            stride: unit,
            count: units + 1,
        });
        Ok(0)
    }

    fn scaled(&mut self, index: Value, factor: u32, line: usize) -> Result<Value> {
        if factor == 1 {
            return Ok(index);
        }
        let mut factor = Value::single(self.p.push(Expr::Literal(Type::U32, factor), line)?);
        factor.class = Class::Uint;
        self.integer_binary("*", index, factor, line)
    }

    /// The scalar `at` bytes behind the start of `place`.
    fn block_word(
        &mut self,
        place: &Place,
        moving: Option<Moving>,
        at: u32,
        scalar: blocks::Scalar,
        line: usize,
    ) -> Result<usize> {
        // Neighbors in 16 bytes are loaded together.
        let start = place.offset & !15;
        let at = place.offset - start + at;
        let slice = blocks::Slice {
            block: place.block,
            word: (start / 4) as u16,
        };
        let known = self.general_ubo_slices.iter().position(|s| *s == slice);
        let slice = known.unwrap_or_else(|| {
            self.general_ubo_slices.push(slice);
            self.general_ubo_slices.len() - 1
        });
        let word = self.p.push(
            Expr::UniformLoad {
                base_word: GENERAL_UBO_TAG + slice as u16,
                dynamic_index: moving.map(|m| m.index),
                stride_words: moving.map_or(0, |m| m.stride as u8),
                lane: (at / 4) as u8,
                array_len: moving.map_or(1, |m| m.count as u16),
            },
            line,
        )?;
        if scalar != blocks::Scalar::Bool {
            return Ok(word);
        }
        // The buffer has an integer, and every one but zero is true.
        let zero = self.p.push(Expr::Literal(Type::U32, 0), line)?;
        let unset = self
            .p
            .push(Expr::FCompare(FloatCmp::IEq, word, zero), line)?;
        self.not_pred(unset, line)
    }

    /// All scalars of a structure or an array, in the order of a value.
    fn block_lanes(
        &mut self,
        place: &Place,
        moving: Option<Moving>,
        line: usize,
        out: &mut Vec<usize>,
    ) -> Result<()> {
        match place.part() {
            Part::Record(_) => {
                for field in place.fields() {
                    self.block_lanes(&field, moving, line, out)?;
                }
            }
            Part::Array(count, stride) => {
                for k in 0..count {
                    let mut element = place.element();
                    element.offset += k * stride;
                    self.block_lanes(&element, moving, line, out)?;
                }
            }
            Part::Value(shape, row_major) => {
                let (to_column, to_row) = if row_major { (4, 16) } else { (16, 4) };
                for c in 0..u32::from(shape.columns) {
                    for r in 0..u32::from(shape.rows) {
                        let at = c * to_column + r * to_row;
                        out.push(self.block_word(place, moving, at, shape.scalar, line)?);
                    }
                }
            }
        }
        Ok(())
    }

    /// The type of a block member as a value.
    pub(super) fn block_type(&self, place: &Place) -> Option<Ty> {
        Some(match place.part() {
            Part::Record(name) => self.resolve_type(name)?,
            Part::Array(count, _) => {
                let element = self.block_type(&place.element())?;
                if element.array > 0 {
                    return None;
                }
                Ty {
                    array: count as usize,
                    ..element
                }
            }
            Part::Value(shape, _) => {
                let class = match shape.scalar {
                    blocks::Scalar::Float => Class::Float,
                    blocks::Scalar::Int => Class::Sint,
                    blocks::Scalar::Uint => Class::Uint,
                    blocks::Scalar::Bool => Class::Bool,
                };
                let [columns, rows] = [shape.columns, shape.rows].map(usize::from);
                Ty::plain(class, columns * rows, columns)
            }
        })
    }
}
