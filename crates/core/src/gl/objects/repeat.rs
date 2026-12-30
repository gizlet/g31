//! What a draw has in common with the one before.
//!
//! Programs draw many meshes in a row that differ in nothing but their
//! vertices and uniforms. Such a draw takes the program, the textures and the
//! state over from the last one instead of capturing them again. Any command
//! that can change one of them makes the context forget the last draw first:
//! all of `dispatch::current`, but not those of `dispatch::within`.
use super::*;
use crate::gl::raster::Captured;

#[derive(Default)]
pub(in crate::gl) struct Repeat {
    last: Option<Box<Last>>,
    /// Draws in a row that were different from the ones before.
    changes: u8,
}

pub(in crate::gl) struct Last {
    pub source: Arc<Source>,
    pub raster: Arc<Captured>,
    /// Inputs of the vertex shader.
    pub attributes: u8,
    /// Texture units of the samplers that the program has.
    units: SamplerUnits,
    /// Changes that the textures had seen by then.
    textures: [u64; MAX_SAMPLERS],
    variant: Option<(SpecKey, Option<SpecVariant>)>,
}

impl Repeat {
    #[inline]
    pub fn forget(&mut self) {
        if self.last.is_some() {
            self.last = None;
        }
    }
    #[inline]
    pub fn is_some(&self) -> bool {
        self.last.is_some()
    }
    /// The caller gives it back with `keep`.
    #[inline]
    pub fn take(&mut self) -> Option<Box<Last>> {
        self.last.take()
    }
    #[inline]
    pub fn keep(&mut self, last: Box<Last>) {
        self.changes = 0;
        self.last = Some(last);
    }
}

impl Binding {
    /// Remember a draw that has been recorded, if another one can do without
    /// a capture of its own.
    pub(in crate::gl) fn remember(
        &mut self,
        source: &Arc<Source>,
        raster: &Arc<Captured>,
        attributes: u8,
    ) {
        // Do not spend time on it while a program changes something for every
        // draw, but find out when that ends.
        let changes = self.repeat.changes;
        self.repeat.changes = changes.wrapping_add(1).max(8);
        if changes < 8 || changes.is_multiple_of(8) {
            self.repeat.last = self.last_draw(source, raster, attributes);
        }
    }

    fn last_draw(
        &self,
        source: &Arc<Source>,
        raster: &Arc<Captured>,
        attributes: u8,
    ) -> Option<Box<Last>> {
        if self.compatibility || source.texel_extent.is_some() {
            return None;
        }
        let bin = self.bound.as_ref()?.1.graphics().ok()?;
        let program = &source.program;
        let count = bin.program.sampler_count();
        if program.buffer_sampler() || bin.builtin_mvp.is_some() {
            return None;
        }
        let src = lock(&bin.values);
        let variant = if Arc::ptr_eq(program, &bin.program) && !bin.program.has_specializations() {
            None
        } else {
            // A variant of the program that depends on some uniforms.
            let key = bin.specialization(&src.numeric)?;
            let variant = bin.try_cached_specialize(key)?;
            let same = variant.as_ref().map_or(&bin.program, |v| &v.program);
            if !Arc::ptr_eq(program, same) {
                return None;
            }
            Some((key, variant))
        };
        let units = src.samplers;
        let mut textures = [0; MAX_SAMPLERS];
        for (i, seen) in textures[..count].iter_mut().enumerate() {
            *seen = self
                .textures
                .changes(units[i], bin.program.sampler_kind(i))?;
        }
        Some(Box::new(Last {
            source: source.clone(),
            raster: raster.clone(),
            attributes,
            units,
            textures,
            variant,
        }))
    }

    /// The uniforms of a draw that is like `last` otherwise. None if the
    /// program takes another form with them, or reads other textures.
    pub(in crate::gl) fn repeat_uniforms(&self, last: &Last) -> Result<Option<SmallValues>> {
        let (_, bin) = self.bound.as_ref().ok_or(INVALID_OPERATION)?;
        let bin = bin.graphics()?;
        let count = bin.program.sampler_count();
        for i in 0..count {
            let seen = self
                .textures
                .changes(last.units[i], bin.program.sampler_kind(i));
            if seen != Some(last.textures[i]) {
                return Ok(None);
            }
        }
        let gathers = !bin.gather.is_empty();
        let mut src = lock(&bin.values);
        if src.samplers[..count] != last.units[..count] {
            return Ok(None);
        }
        let mut values = match &last.variant {
            Some((key, variant)) => {
                if bin.specialization(&src.numeric) != Some(*key) {
                    return Ok(None);
                }
                match variant {
                    Some(variant) => variant.values(&mut src)?,
                    None => src.capture(bin.program.uniform_words(), gathers)?,
                }
            }
            None => src.capture(bin.program.uniform_words(), gathers)?,
        };
        if gathers {
            let bindings = src.bindings;
            drop(src);
            let base = values.len();
            let program = &last.source.program;
            values.resize(program.uniform_words(), 0.);
            blocks::Gather::fill(&bin.gather, self, program, &bindings, &mut values[base..])?;
        }
        Ok(Some(values))
    }
}
