//! Source-level buffer sampler types. A program has one lookup and
//! floating color exports, so a live integer lane can be converted once
//! after LD_CVT. Keep its source type until GLSL permits that conversion.
use super::{Class, Decl, Interpolation, Language, Reader, Result, Value, error};

pub(super) fn sampler_type(name: &str) -> Option<Class> {
    match name {
        "samplerBuffer" => Some(Class::Float),
        "isamplerBuffer" => Some(Class::Sint),
        "usamplerBuffer" => Some(Class::Uint),
        _ => None,
    }
}

fn integer_type(name: &str) -> Option<(Class, usize)> {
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
    pub(super) fn float_operand(&self, mut value: Value, line: usize) -> Result<Value> {
        if value.class != Class::Float && matches!(self.language, Language::Es(_)) {
            return Err(error(
                line,
                "integer texels require explicit float conversion in ES",
            ));
        }
        value.class = Class::Float;
        Ok(value)
    }

    pub(super) fn texel_local(&mut self) -> Result<bool> {
        let Some(sampler @ (Class::Sint | Class::Uint)) = self.buffer_sampler else {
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
        if class != sampler {
            return Err(error(head.line, "integer texel type mismatch"));
        }
        self.p.at = i + 1;
        let name = self.p.name()?;
        if self.names.len() + self.sizes.names.len() >= 256
            || self.lookup(name).is_some()
            || self.language.buffer_keyword(name)
            || integer_type(name).is_some()
            || matches!(name, "sampler2D" | "texelFetch" | "texture" | "textureSize")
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
