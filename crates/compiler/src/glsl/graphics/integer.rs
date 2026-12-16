//! Limited integer forwarding for GL draw packets that represent a single
//! assembled primitive. The provoking vertex is selected before encoding.
//! Its original integer bits and the instance ordinal remain separate.
use super::{Fetch, Interpolation, Language, Reader, Result, Shader, Stage, error};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Expression {
    Attribute,
    PlusInstance(u32),
}

#[derive(Debug, Default)]
pub(super) struct Interface<'a> {
    pub attribute: Option<(&'a str, Option<u32>)>,
    pub varying: Option<&'a str>,
    pub assignment: Option<Expression>,
}

impl Interface<'_> {
    pub fn active(&self) -> bool {
        self.varying.is_some() || self.attribute.is_some()
    }
    pub fn declares(&self, name: &str) -> bool {
        self.attribute.is_some_and(|(a, _)| a == name) || self.varying == Some(name)
    }
}

impl Reader<'_> {
    pub(super) fn integer_declaration(
        &mut self,
        storage: &str,
        interpolation: Interpolation,
        location: Option<u32>,
        line: usize,
    ) -> Result<bool> {
        let high = self.p.current().text == "highp";
        if self.p.tokens[self.p.at + usize::from(high)].text != "int" {
            return Ok(false);
        }
        if !matches!(self.language, Language::Desktop(140..) | Language::Es(320)) {
            return Err(error(
                line,
                "integer texel coordinates require desktop GLSL 140 or ES 320",
            ));
        }
        self.p.eat("highp");
        self.p.expect("int")?;
        let name = self.p.name()?;
        if self.language.buffer_keyword(name)
            || matches!(name, "texelFetch" | "texture" | "sampler2D" | "ftransform")
        {
            return Err(error(line, "reserved integer input name"));
        }
        self.blocks.global(name, line)?;
        self.p.expect(";")?;
        match (self.stage, storage, interpolation) {
            (Stage::Vertex, "in", Interpolation::Implicit)
                if self.integer.attribute.is_none()
                    && location.is_none_or(|l| self.language.locations() && l < 16) =>
            {
                self.integer.attribute = Some((name, location));
            }
            (Stage::Vertex, "out", Interpolation::Flat)
            | (Stage::Fragment, "in", Interpolation::Flat)
                if self.integer.varying.is_none() && location.is_none() =>
            {
                self.integer.varying = Some(name);
            }
            _ => return Err(error(line, "unsupported integer declaration")),
        }
        Ok(true)
    }

    pub(super) fn assign_integer(&mut self, line: usize) -> Result<()> {
        self.p.take()?;
        self.p.expect("=")?;
        let ident = self.p.name()?;
        if self.integer.assignment.is_some()
            || !self
                .integer
                .attribute
                .is_some_and(|(name, _)| name == ident)
        {
            return Err(error(
                line,
                "expected one flat integer attribute assignment",
            ));
        }
        self.integer.assignment = Some(if self.p.eat("+") {
            // Keep the declared signed decimal domain. One immediate
            // multiply handles every positive stride without unrolling.
            let stride = if self.p.eat("gl_InstanceID") {
                if self.p.eat("*") {
                    self.p.decimal()?
                } else {
                    1
                }
            } else {
                let k = self.p.decimal()?;
                self.p.expect("*")?;
                self.p.expect("gl_InstanceID")?;
                k
            };
            match stride {
                0 => Expression::Attribute,
                1..=0x7fff_ffff => Expression::PlusInstance(stride),
                _ => return Err(error(line, "instance stride exceeds signed int")),
            }
        } else {
            Expression::Attribute
        });
        Ok(())
    }
}

impl Shader<'_> {
    pub(super) fn check_integer(&self, line: usize) -> Result<()> {
        if !self.integer.active() {
            return Ok(());
        }
        let compatible = match self.stage {
            Stage::Vertex => {
                self.integer.attribute.is_some_and(|(_, location)| {
                    (location.is_none() || location != self.locations[0].map(u32::from))
                        && self.input.is_some_and(|d| d.width == 2)
                }) && self.integer.assignment.is_some()
                    && self.output.is_none()
                    && self.extra.is_empty()
                    && self.uv.is_none()
                    && self.color.is_none()
                    && self.point_size.is_none()
                    && self.clip_count == 0
            }
            Stage::Fragment => {
                matches!(self.fetch, Some(Fetch::Flat))
                    && self.outputs.entries.len() == 1
                    && self.input.is_none()
                    && self.color_varying.is_none()
            }
        };
        if !compatible {
            return Err(error(
                line,
                "flat integer requires simple position and buffer texel stages",
            ));
        }
        Ok(())
    }
}
