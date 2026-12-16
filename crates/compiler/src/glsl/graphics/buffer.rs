//! Preserve integer texels until an explicit constructor or a permitted
//! implicit conversion. Signedness is a property of the expression, so a
//! cast need not use the original sampler's interpretation.
use super::{Class, Decl, Expr, Interpolation, Language, Reader, Result, Type, Value, error};

pub(super) fn sampler_type(name: &str) -> Option<Class> {
    match name {
        "samplerBuffer" => Some(Class::Float),
        "isamplerBuffer" => Some(Class::Sint),
        "usamplerBuffer" => Some(Class::Uint),
        _ => None,
    }
}

pub(super) fn integer_type(name: &str) -> Option<(Class, usize)> {
    let (class, width) = match name {
        "int" => (Class::Sint, 1),
        "uint" => (Class::Uint, 1),
        "ivec2" => (Class::Sint, 2),
        "ivec3" => (Class::Sint, 3),
        "ivec4" => (Class::Sint, 4),
        "uvec2" => (Class::Uint, 2),
        "uvec3" => (Class::Uint, 3),
        "uvec4" => (Class::Uint, 4),
        _ => return None,
    };
    Some((class, width))
}

impl Reader<'_> {
    /// Desktop GLSL 1.40/3.30 §§4.1.10, 5.8 permit implicit conversion
    /// to float on assignment. ESSL needs a float or vector constructor.
    pub(super) fn float_operand(&mut self, value: Value, line: usize) -> Result<Value> {
        if value.class != Class::Float && matches!(self.language, Language::Es(_)) {
            return Err(error(
                line,
                "integer texels require explicit float conversion in ES",
            ));
        }
        self.cast_float(value, line)
    }
    pub(super) fn integer_texels(&self) -> bool {
        matches!(self.buffer_sampler, Some(Class::Sint | Class::Uint))
    }

    pub(super) fn cast_float(&mut self, mut value: Value, line: usize) -> Result<Value> {
        if value.class != Class::Float {
            for input in &mut value.idx[..value.len] {
                *input = self.p.push(
                    Expr::IntegerToFloat {
                        input: *input,
                        signed: value.class == Class::Sint,
                    },
                    line,
                )?;
            }
            value.class = Class::Float;
        }
        Ok(value)
    }

    pub(super) fn integer_literal(&mut self, text: &str, line: usize) -> Result<Value> {
        let (class, number) = match text.strip_suffix('u') {
            Some(digits) => (Class::Uint, digits),
            None => (Class::Sint, text),
        };
        let bits = number
            .parse::<u32>()
            .map_err(|_| error(line, "integer out of range"))?;
        if number.len() > 1 && number.starts_with('0')
            || class == Class::Sint && bits > i32::MAX as u32
        {
            return Err(error(line, "expected a representable decimal integer"));
        }
        let mut v = Value::single(self.p.push(Expr::Literal(Type::U32, bits), line)?);
        v.class = class;
        Ok(v)
    }

    pub(super) fn integer_binary(
        &mut self,
        op: &str,
        mut a: Value,
        b: Value,
        line: usize,
    ) -> Result<Value> {
        use g31_bifrost::isa::Bitwise;
        let shift = matches!(op, "<<" | ">>");
        if !shift && a.class != b.class {
            return Err(error(line, "signed and unsigned operands cannot be mixed"));
        }
        if a.len != b.len && b.len != 1 && (a.len != 1 || shift) {
            return Err(error(line, "invalid integer vector dimensions"));
        }
        let left = a;
        a.len = a.len.max(b.len);
        for i in 0..a.len {
            let (x, y) = (left.component(i), b.component(i));
            let n = match op {
                "+" => Expr::IAdd(x, y),
                "-" => Expr::ISub(x, y),
                "*" => Expr::IMul(x, y),
                "&" => Expr::Bitwise(Bitwise::And, x, y),
                "|" => Expr::Bitwise(Bitwise::Or, x, y),
                "^" => Expr::Bitwise(Bitwise::Xor, x, y),
                "<<" | ">>" => {
                    if !matches!(self.p.nodes[y], Expr::Literal(Type::U32, 0..=31)) {
                        return Err(error(line, "expected a constant shift in 0..32"));
                    }
                    let kind = match (op, left.class) {
                        ("<<", _) => Bitwise::Shl,
                        (_, Class::Sint) => Bitwise::AShr,
                        _ => Bitwise::Shr,
                    };
                    Expr::Bitwise(kind, x, y)
                }
                _ => return Err(error(line, "invalid integer operation")),
            };
            a.idx[i] = self.p.push(n.fold(&self.p.nodes), line)?;
        }
        Ok(a)
    }

    pub(super) fn texel_local(&mut self) -> Result<bool> {
        if !self.integer_texels() {
            return Ok(false);
        };
        let head = self.p.current();
        let prec = matches!(head.text, "highp" | "mediump" | "lowp");
        let i = self.p.at + usize::from(prec);
        let Some((class, width)) = integer_type(self.p.tokens[i].text) else {
            return Ok(false);
        };
        // Leave the independent integer textureSize alias to size_local.
        if class == Class::Sint
            && width == 1
            && self
                .p
                .tokens
                .get(i + 3)
                .is_some_and(|t| t.text == "textureSize")
        {
            return Ok(false);
        }

        self.p.at = i + 1;
        let name = self.language.identifier(&mut self.p)?;
        if self.names.len() + self.sizes.names.len() >= super::MAX_NAMES
            || self.lookup(name).is_some()
            || matches!(name, "texelFetch" | "texture" | "textureSize")
        {
            return Err(error(head.line, "invalid integer texel local"));
        }
        self.blocks.global(name, head.line)?;
        self.p.expect("=")?;
        let value = self.expr(0, 0)?;
        if value.class != class || value.len != width || value.columns != 1 {
            return Err(error(head.line, "integer texel local type mismatch"));
        }
        self.define(
            Decl {
                name,
                width,
                line: head.line,
                interpolation: Interpolation::Implicit,
            },
            value,
        )?;
        Ok(true)
    }
}
