//! The locations that shaders name for uniforms.
use super::*;

/// Those of all uniforms that the stages declare, whether they use them or not.
#[derive(Default)]
pub(super) struct Locations<'s>(Vec<Named<'s>>);

struct Named<'s> {
    name: &'s str,
    first: u16,
    count: u16,
}

impl<'s> Locations<'s> {
    pub fn new(shaders: &[&'s Shader<'_>]) -> Result<Self> {
        let mut locations = Self::default();
        for shader in shaders {
            for u in &shader.general_uniforms {
                locations.add(&u.name, u.location, u.array_len as u16)?;
            }
            for sampler in &shader.general_samplers {
                locations.add(&sampler.name, sampler.location, 1)?;
            }
        }
        Ok(locations)
    }

    /// `count` elements follow each other from `first` on, if the shader names that.
    /// The other stage can have said the same.
    pub fn add(&mut self, name: &'s str, first: Option<u16>, count: u16) -> Result<()> {
        let Some(first) = first else {
            return Ok(());
        };
        if let Some(known) = self.0.iter().find(|known| known.name == name) {
            return match known.first == first {
                true => Ok(()),
                false => Err(error(1, "layout of a uniform differs between stages")),
            };
        }
        let end = u32::from(first) + u32::from(count);
        let apart = |known: &Named<'_>| {
            let known_end = u32::from(known.first) + u32::from(known.count);
            end <= known.first.into() || known_end <= first.into()
        };
        if !self.0.iter().all(apart) {
            return Err(error(1, "two uniforms have the same location"));
        }
        self.0.push(Named { name, first, count });
        Ok(())
    }

    /// What one of the stages says about a uniform of both.
    pub fn of(&self, name: &str) -> Option<u16> {
        let found = self.0.iter().find(|known| known.name == name);
        found.map(|known| known.first)
    }
}
