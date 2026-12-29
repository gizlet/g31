//! Color outputs are assigned independently of vertex attributes, varyings
//! and FBO attachment numbers. Save declaration order until after linking.
use super::{Decl, Result, Value, error};
use g31_bifrost::blend::Advanced;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Builtin {
    Color,
    Data,
}

#[derive(Debug, Clone)]
pub(super) struct Output<'a> {
    pub name: Option<&'a str>,
    location: Option<u8>,
    pub index: u8,
    line: usize,
    /// Number of components in the shader. The value always has four.
    pub width: usize,
    pub value: Option<Value>,
}

impl Output<'_> {
    /// The components of `value` that the shader can see.
    pub fn declared(&self, mut value: Value) -> Value {
        value.len = self.width;
        value
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct Outputs<'a> {
    pub entries: Vec<Output<'a>>,
    pub builtin: Option<Builtin>,
    pub advanced: BlendSupport,
    /// The shader writes no color, and its only entry stands in for one.
    pub colorless: bool,
}

impl<'a> Outputs<'a> {
    fn add(
        &mut self,
        name: Option<&'a str>,
        location: Option<u8>,
        index: u8,
        line: usize,
        width: usize,
        value: Option<Value>,
    ) -> Result<()> {
        if self.entries.len() >= 8 {
            return Err(error(line, "fragment output limit is eight"));
        }
        self.entries
            .try_reserve(1)
            .map_err(|_| error(line, "out of memory"))?;
        self.entries.push(Output {
            name,
            location,
            index,
            line,
            width,
            value,
        });
        Ok(())
    }

    pub fn declare(&mut self, decl: Decl<'a>, location: Option<u32>, index: u8) -> Result<()> {
        if !(1..=4).contains(&decl.width) || location.is_some_and(|i| i >= 8) {
            return Err(error(
                decl.line,
                "expected fragment output with up to four components at location 0..7",
            ));
        }
        self.add(
            Some(decl.name),
            location.map(|i| i as u8),
            index,
            decl.line,
            decl.width,
            None,
        )
    }

    pub fn assign(&mut self, name: &str, value: Value, line: usize) -> Result<()> {
        let dest = self
            .entries
            .iter_mut()
            .find(|d| d.name == Some(name))
            .ok_or(error(line, "assignment to undeclared fragment output"))?;
        // Only the general front end widens smaller outputs.
        if value.len != 4
            || dest.width != 4
            || value.columns != 1
            || dest.value.replace(value).is_some()
        {
            return Err(error(
                line,
                "invalid or repeated fragment output assignment",
            ));
        }
        Ok(())
    }

    pub fn assign_builtin(
        &mut self,
        kind: Builtin,
        index: u32,
        value: Value,
        line: usize,
    ) -> Result<()> {
        if value.len != 4 || value.columns != 1 || index >= 8 {
            return Err(error(line, "expected vec4 fragment output at index 0..7"));
        }
        if self.builtin.is_some_and(|v| v != kind) || self.entries.iter().any(|d| d.name.is_some())
        {
            return Err(error(
                line,
                "cannot mix built-in and named fragment outputs or gl_FragColor and gl_FragData",
            ));
        }
        let slot = index as u8;
        if self
            .entries
            .iter()
            .any(|d| d.location == Some(slot) && d.index == 0)
        {
            return Err(error(line, "repeated fragment output assignment"));
        }
        self.builtin = Some(kind);
        self.add(None, Some(slot), 0, line, 4, Some(value))
    }

    pub fn assign_secondary_builtin(&mut self, value: Value, line: usize) -> Result<()> {
        if value.len != 4 || value.columns != 1 {
            return Err(error(line, "expected vec4 secondary fragment output"));
        }
        if self.builtin.is_some_and(|v| v != Builtin::Color)
            || self.entries.iter().any(|d| d.name.is_some())
        {
            return Err(error(
                line,
                "cannot mix gl_SecondaryFragColorEXT with named outputs or gl_FragData",
            ));
        }
        if self
            .entries
            .iter()
            .any(|d| d.location == Some(0) && d.index == 1)
        {
            return Err(error(line, "repeated secondary fragment output assignment"));
        }
        self.builtin = Some(Builtin::Color);
        self.add(None, Some(0), 1, line, 4, Some(value))
    }

    /// GLSL ES 3.00 through 3.20 require every fragment location in
    /// the source once more than one output variable is declared,
    /// unless `GL_EXT_blend_func_extended` allows link-time binding via
    /// `glBindFragDataLocationIndexedEXT`.
    pub fn validate_es(&self, allow_unlocated: bool) -> Result<()> {
        if self.entries.len() > 1 {
            let mut reserved = 0u16;
            for output in &self.entries {
                let Some(location) = output.location else {
                    if allow_unlocated {
                        continue;
                    }
                    return Err(error(
                        output.line,
                        "multiple ES fragment outputs require explicit locations",
                    ));
                };
                let bit = 1u16 << (u16::from(location) + 8 * u16::from(output.index));
                if reserved & bit != 0 {
                    return Err(error(output.line, "conflicting fragment output locations"));
                }
                reserved |= bit;
            }
        }
        Ok(())
    }

    /// Such a fragment still covers its pixel for depth and stencil. The
    /// draw paths expect a color from it, which must not reach any target.
    pub fn without_color(&mut self, any: Value, line: usize) -> Result<()> {
        self.entries.clear();
        self.colorless = true;
        self.add(None, Some(0), 0, line, 4, Some(any))
    }

    pub fn values(&self) -> impl Iterator<Item = Value> + '_ {
        self.entries.iter().filter_map(|d| d.value)
    }

    pub fn resolve(&self, binding: impl Fn(&str) -> Option<(u32, u32)>) -> Result<Slots> {
        let mut slots = Slots::default();
        let mut automatic = [false; 8];
        // Reserve every statically assigned location, including explicit
        // bindings declared after an automatically placed variable.
        for (i, output) in self.entries.iter().enumerate() {
            if output.value.is_none() {
                continue;
            }
            let requested = output
                .location
                .map(|loc| (u32::from(loc), u32::from(output.index)))
                .or_else(|| output.name.and_then(&binding));
            if let Some((location, index)) = requested {
                let place = match (index, location) {
                    (0, 0..=7) => &mut slots.primary[location as usize],
                    (1, 0) => &mut slots.secondary,
                    _ => {
                        return Err(error(
                            output.line,
                            "fragment location or blend source index out of range",
                        ));
                    }
                };
                if place.replace(i).is_some() {
                    return Err(error(output.line, "conflicting fragment output locations"));
                }
            } else {
                automatic[i] = true;
            }
        }
        for (i, needed) in automatic.into_iter().enumerate() {
            if needed {
                let slot = slots
                    .primary
                    .iter_mut()
                    .find(|v| v.is_none())
                    .ok_or(error(1, "fragment output limit is eight"))?;
                *slot = Some(i);
            }
        }
        if let Some(i) = slots.secondary
            && slots.primary[1..].iter().any(Option::is_some)
        {
            return Err(error(
                self.entries[i].line,
                "dual-source blending is limited to color target zero",
            ));
        }
        Ok(slots)
    }
}

#[derive(Default, Copy, Clone)]
pub(super) struct Slots {
    pub primary: [Option<usize>; 8],
    pub secondary: Option<usize>,
}
impl Slots {
    pub fn iter(&self) -> impl Iterator<Item = (u8, usize)> + '_ {
        self.primary
            .iter()
            .enumerate()
            .filter_map(|(location, i)| i.map(|i| (location as u8, i)))
    }
    pub fn mask(&self) -> u8 {
        self.iter()
            .fold(u8::from(self.secondary.is_some()), |mask, (slot, _)| {
                mask | (1 << slot)
            })
    }
}

/// ESSL 3.20 sections 4.4 and 4.4.2. These are shader-wide declarations.
/// Repeated qualifiers accumulate. The draw operation separately checks
/// which draw buffers are enabled and which equation will actually run.
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct BlendSupport(u16);
impl BlendSupport {
    pub fn contains(self, mode: Advanced) -> bool {
        self.0 & (1 << (mode as u8)) != 0
    }
    pub fn add(&mut self, name: &str, line: usize) -> Result<()> {
        use Advanced::*;
        let mode = match name {
            "blend_support_all_equations" => {
                self.0 = (1u16 << Advanced::ALL.len()) - 1;
                return Ok(());
            }
            "blend_support_multiply" => Multiply,
            "blend_support_screen" => Screen,
            "blend_support_overlay" => Overlay,
            "blend_support_darken" => Darken,
            "blend_support_lighten" => Lighten,
            "blend_support_colordodge" => ColorDodge,
            "blend_support_colorburn" => ColorBurn,
            "blend_support_hardlight" => HardLight,
            "blend_support_softlight" => SoftLight,
            "blend_support_difference" => Difference,
            "blend_support_exclusion" => Exclusion,
            "blend_support_hsl_hue" => HslHue,
            "blend_support_hsl_saturation" => HslSaturation,
            "blend_support_hsl_color" => HslColor,
            "blend_support_hsl_luminosity" => HslLuminosity,
            _ => return Err(error(line, "unknown advanced blend qualifier")),
        };
        self.0 |= 1 << (mode as u8);
        Ok(())
    }
}
