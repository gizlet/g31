//! Color outputs are assigned independently of vertex attributes, varyings
//! and FBO attachment numbers. Save declaration order until after linking.
use super::{Decl, Result, Value, error};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Builtin {
    Color,
    Data,
}

#[derive(Debug)]
pub(super) struct Output<'a> {
    pub name: Option<&'a str>,
    location: Option<u8>,
    line: usize,
    pub value: Option<Value>,
}

#[derive(Debug, Default)]
pub(super) struct Outputs<'a> {
    pub entries: Vec<Output<'a>>,
    pub builtin: Option<Builtin>,
}

impl<'a> Outputs<'a> {
    fn add(
        &mut self,
        name: Option<&'a str>,
        location: Option<u8>,
        line: usize,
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
            line,
            value,
        });
        Ok(())
    }

    pub fn declare(&mut self, decl: Decl<'a>, location: Option<u32>) -> Result<()> {
        if decl.width != 4 || location.is_some_and(|i| i >= 8) {
            return Err(error(
                decl.line,
                "expected vec4 fragment output at location 0..7",
            ));
        }
        self.add(Some(decl.name), location.map(|i| i as u8), decl.line, None)
    }

    pub fn assign(&mut self, name: &str, value: Value, line: usize) -> Result<()> {
        let dest = self
            .entries
            .iter_mut()
            .find(|d| d.name == Some(name))
            .ok_or(error(line, "assignment to undeclared fragment output"))?;
        if value.len != 4 || dest.value.replace(value).is_some() {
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
        if value.len != 4 || index >= 8 {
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
        if self.entries.iter().any(|d| d.location == Some(slot)) {
            return Err(error(line, "repeated fragment output assignment"));
        }
        self.builtin = Some(kind);
        self.add(None, Some(slot), line, Some(value))
    }

    /// GLSL ES 3.00 through 3.20 require every fragment location in
    /// the source once more than one output variable is declared.
    pub fn validate_es(&self) -> Result<()> {
        if self.entries.len() > 1 {
            let mut reserved = 0u8;
            for output in &self.entries {
                let location = output.location.ok_or(error(
                    output.line,
                    "multiple ES fragment outputs require explicit locations",
                ))?;
                if reserved & (1 << location) != 0 {
                    return Err(error(output.line, "conflicting fragment output locations"));
                }
                reserved |= 1 << location;
            }
        }
        Ok(())
    }

    pub fn values(&self) -> impl Iterator<Item = Value> + '_ {
        self.entries.iter().filter_map(|d| d.value)
    }

    pub fn resolve(&self, bindings: &[(&str, u32)]) -> Result<Slots> {
        let mut slots = Slots::default();
        let mut automatic = [false; 8];
        // Reserve every statically assigned location, including explicit
        // bindings declared after an automatically placed variable.
        for (i, output) in self.entries.iter().enumerate() {
            if output.value.is_none() {
                continue;
            }
            let binding = output.location.map(u32::from).or_else(|| {
                let name = output.name?;
                bindings
                    .iter()
                    .rev()
                    .find_map(|&(n, slot)| (n == name).then_some(slot))
            });
            if let Some(location) = binding {
                let place = slots
                    .0
                    .get_mut(location as usize)
                    .ok_or(error(output.line, "output location out of range"))?;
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
                    .0
                    .iter_mut()
                    .find(|v| v.is_none())
                    .ok_or(error(1, "fragment output limit is eight"))?;
                *slot = Some(i);
            }
        }
        if slots.mask() == 0 {
            return Err(error(1, "missing fragment output"));
        }
        Ok(slots)
    }
}

#[derive(Default, Copy, Clone)]
pub(super) struct Slots(pub [Option<usize>; 8]);
impl Slots {
    pub fn iter(&self) -> impl Iterator<Item = (u8, usize)> + '_ {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(location, i)| i.map(|i| (location as u8, i)))
    }
    pub fn mask(&self) -> u8 {
        self.iter().fold(0, |mask, (slot, _)| mask | (1 << slot))
    }
}
