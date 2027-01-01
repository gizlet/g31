//! Conversions between types, and comparisons of whole values.
use super::*;

impl<'a> Reader<'a> {
    fn arguments(&mut self, depth: usize) -> Result<Vec<Value>> {
        self.p.expect("(")?;
        let mut args = Vec::new();
        loop {
            args.push(self.general_expr(0, depth + 1)?);
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        Ok(args)
    }

    /// Whether the language turns numbers of one class into another one where it needs
    /// those, without a constructor.
    pub(in crate::glsl::graphics) fn becomes(&self, from: Class, to: Class) -> bool {
        let asked = self.extensions.has(Feature::Conversions);
        match (from, to) {
            (Class::Sint | Class::Uint, Class::Float) => {
                asked || !matches!(self.language, Language::Es(_))
            }
            (Class::Sint, Class::Uint) => {
                asked || matches!(self.language, Language::Desktop(400..))
            }
            _ => false,
        }
    }

    /// Two operands with numbers of one class, as far as the language makes them so.
    pub(super) fn alike(&mut self, a: Value, b: Value, line: usize) -> Result<(Value, Value)> {
        let plain = |v: &Value| v.struct_id.is_none() && !v.is_array();
        if !plain(&a) || !plain(&b) {
            return Ok((a, b));
        }
        if self.becomes(a.class, b.class) {
            let class = b.class;
            return Ok((self.convert(a, class, line)?, b));
        }
        if self.becomes(b.class, a.class) {
            let class = a.class;
            return Ok((a, self.convert(b, class, line)?));
        }
        Ok((a, b))
    }

    /// The numbers of a value as numbers of another class.
    pub(super) fn convert(&mut self, mut value: Value, class: Class, line: usize) -> Result<Value> {
        if value.struct_id.is_some() || value.is_array() || value.class.is_opaque() {
            return Err(error(line, "unsupported conversion"));
        }
        match (value.class, class) {
            _ if value.class == class => {}
            (_, Class::Float) => value = self.cast_float(value, line)?,
            (Class::Float | Class::Bool, Class::Sint | Class::Uint) => {
                let signed = class == Class::Sint;
                for lane in &mut value.idx[..value.len] {
                    let number = match self.p.nodes[*lane] {
                        Expr::Literal(Type::F32, bits) => {
                            let number = f32::from_bits(bits);
                            let number = if signed {
                                number as i32 as u32
                            } else {
                                number as u32
                            };
                            Expr::Literal(Type::U32, number)
                        }
                        _ => Expr::FloatToInt {
                            input: *lane,
                            signed,
                        },
                    };
                    *lane = self.p.push(number, line)?;
                }
            }
            (_, Class::Bool) => {
                for lane in &mut value.idx[..value.len] {
                    let mut number = Value::single(*lane);
                    number.class = value.class;
                    let mut zero =
                        Value::single(self.p.push(Expr::Literal(value.class.node(), 0), line)?);
                    zero.class = value.class;
                    *lane = self.general_compare("!=", number, zero, line)?.idx[0];
                }
            }
            // Integers keep their bits.
            _ => {}
        }
        value.class = class;
        if value.len == 1 {
            value.idx = Lanes::all(value.idx[0]);
        }
        Ok(value)
    }

    /// `vec4(x, y, z, w)`, `int(x)` and all others for scalars and vectors.
    pub(super) fn vector_constructor(
        &mut self,
        class: Class,
        width: usize,
        depth: usize,
        line: usize,
    ) -> Result<Value> {
        let args = self.arguments(depth)?;
        let mut out = Value::of(Ty::plain(class, width, 1));
        let mut filled = 0;
        let single = args.len() == 1;
        for arg in args {
            if filled == width {
                return Err(error(line, "extra constructor argument"));
            }
            let arg = self.convert(arg, class, line)?;
            let count = arg.len.min(width - filled);
            out.idx[filled..filled + count].copy_from_slice(&arg.idx[..count]);
            filled += count;
        }
        if filled == 1 && single {
            out.idx = Lanes::all(out.idx[0]);
        } else if filled != width {
            return Err(error(line, "not enough constructor components"));
        }
        Ok(out)
    }

    pub(super) fn matrix_constructor(
        &mut self,
        (columns, rows): (usize, usize),
        depth: usize,
        line: usize,
    ) -> Result<Value> {
        let args = self.arguments(depth)?;
        let total = columns * rows;
        let mut out = Value::floats(total, columns);
        // From a matrix, take the part that both have. A scalar becomes the
        // diagonal. Everything else comes from the identity matrix.
        if let [arg] = &args[..]
            && (arg.columns > 1 || arg.len == 1)
        {
            let source = self.convert(arg.clone(), Class::Float, line)?;
            let source_rows = source.len / source.columns;
            let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
            let one = if source.columns > 1 {
                self.p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?
            } else {
                source.idx[0]
            };
            for col in 0..columns {
                for row in 0..rows {
                    let copied = source.columns > 1 && col < source.columns && row < source_rows;
                    out.idx[col * rows + row] = if copied {
                        source.idx[col * source_rows + row]
                    } else if col == row {
                        one
                    } else {
                        zero
                    };
                }
            }
            return Ok(out);
        }
        // Concatenate scalar/vector column components.
        let mut filled = 0usize;
        for arg in args {
            let a = self.convert(arg, Class::Float, line)?;
            if a.columns != 1 {
                return Err(error(line, "unexpected matrix in component constructor"));
            }
            let take = a.len.min(total - filled);
            out.idx[filled..filled + take].copy_from_slice(&a.idx[..take]);
            filled += take;
        }
        if filled != total {
            return Err(error(line, "wrong component count in matrix constructor"));
        }
        Ok(out)
    }

    /// `S(a, b)`
    pub(super) fn struct_constructor(
        &mut self,
        id: u16,
        ty: Ty,
        depth: usize,
        line: usize,
    ) -> Result<Value> {
        let args = self.arguments(depth)?;
        let fields = self.structs[usize::from(id)].fields.clone();
        if args.len() != fields.len() {
            return Err(error(line, "wrong number of struct fields"));
        }
        let mut out = Value::of(ty.value(line)?);
        for (field, arg) in fields.iter().zip(args) {
            let value = self.coerce_value(arg, field.ty, line)?;
            let at = field.offset;
            out.idx[at..at + value.len].copy_from_slice(&value.idx[..value.len]);
        }
        Ok(out)
    }

    /// `a == b` and `a != b` for all types.
    pub(super) fn equality(
        &mut self,
        operator: &str,
        a: Value,
        b: Value,
        line: usize,
    ) -> Result<Value> {
        if a.len == 1 && b.len == 1 && a.struct_id.is_none() && b.struct_id.is_none() {
            return self.general_compare(operator, a, b, line);
        }
        let (a, b) = self.alike(a, b, line)?;
        if a.ty() != b.ty() {
            return Err(error(line, "comparison of different types"));
        }
        let mut classes = Vec::new();
        self.classes(a.ty(), &mut classes);
        let mut all = None;
        for (lane, class) in classes.into_iter().enumerate() {
            let scalar = |v: &Value| Value {
                class,
                ..Value::single(v.idx[lane])
            };
            let same = self.general_compare("==", scalar(&a), scalar(&b), line)?;
            all = self.and_pred(all, Some(same.idx[0]), line)?;
        }
        let all = all.ok_or(error(line, "comparison of values without components"))?;
        Ok(Value::boolean(if operator == "==" {
            all
        } else {
            self.not_pred(all, line)?
        }))
    }
}
