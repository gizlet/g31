//! What a draw has in common with the one before.
//!
//! Programs draw many meshes in a row that differ in nothing but their
//! vertices, uniforms and textures. Such a draw takes the program and the state
//! over from the last one instead of capturing them again, and the textures if
//! they are the same. Any command that can change something else makes the
//! context forget the last draw first: all of `dispatch::current`, but not those
//! of `dispatch::within`.
use super::*;
use crate::gl::raster::Captured;
use g31_linux::Primitive;

#[derive(Default)]
pub(in crate::gl) struct Repeat {
    last: Option<Box<Last>>,
    /// Draws in a row that were different from the ones before.
    changes: u8,
}

/// Textures, and the changes that they had seen when a draw took them.
type Seen = [(usize, u64); MAX_SAMPLERS];
/// The first two of them, which is all that most programs have.
type Pair = [(usize, u64); 2];

pub(in crate::gl) struct Last {
    pub source: Arc<Source>,
    /// The state for points, lines and triangles, as far as there were some.
    rasters: [Option<Arc<Captured>>; 3],
    /// Inputs of the vertex shader.
    pub attributes: u8,
    /// Samplers of the program, and their texture units.
    samplers: u8,
    units: SamplerUnits,
    textures: Seen,
    /// The program can take other textures without more changes.
    exchangeable: bool,
    variant: Option<(SpecKey, Option<SpecVariant>)>,
    /// Programs go back and forth between a few textures. These are the sources
    /// of draws before the last one, with one or two other textures.
    others: [Option<(Pair, Arc<Source>)>; 4],
    next: u8,
}

impl Last {
    /// Go on with the source of an earlier draw. False if none of the last few
    /// had these textures.
    fn go_back(&mut self, seen: &Pair) -> bool {
        let known = |other: &&mut Option<(Pair, Arc<Source>)>| {
            other.as_ref().is_some_and(|(pair, _)| pair == seen)
        };
        let Some(Some((pair, source))) = self.others.iter_mut().find(known) else {
            return false;
        };
        *pair = [self.textures[0], self.textures[1]];
        std::mem::swap(source, &mut self.source);
        self.textures[..2].copy_from_slice(seen);
        true
    }
}

impl Repeat {
    #[inline]
    pub fn forget(&mut self) {
        if self.last.is_some() {
            self.last = None;
        }
    }
    /// A sampler gets another texture.
    #[inline]
    pub fn change_texture(&mut self) {
        if self.last.as_ref().is_some_and(|last| !last.exchangeable) {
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

/// The place of the state for `primitive` in `Last::rasters`.
const fn place(primitive: Primitive) -> usize {
    primitive.vertices() - 1
}

impl Binding {
    /// Remember a draw that has been recorded, if another one can do without
    /// a capture of its own.
    pub(in crate::gl) fn remember(
        &mut self,
        source: &Arc<Source>,
        raster: (Primitive, &Arc<Captured>),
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
        (primitive, raster): (Primitive, &Arc<Captured>),
        attributes: u8,
    ) -> Option<Box<Last>> {
        // Triangles that become lines do not get here, but lines do.
        if self.compatibility || source.texel_extent.is_some() || self.raster.polygon_mode() {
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
        let mut textures = [(0, 0); MAX_SAMPLERS];
        for (i, seen) in textures[..count].iter_mut().enumerate() {
            *seen = self
                .textures
                .changes(units[i], bin.program.sampler_kind(i))?;
        }
        // A variant can read fewer of them, and some programs know the size.
        let exchangeable =
            variant.is_none() && source.textures().count() == count && bin.texture_sizes.is_empty();
        let mut rasters = [const { None }; 3];
        rasters[place(primitive)] = Some(raster.clone());
        Some(Box::new(Last {
            source: source.clone(),
            rasters,
            attributes,
            samplers: count as u8,
            units,
            textures,
            exchangeable,
            variant,
            others: Default::default(),
            next: 0,
        }))
    }

    /// The state for a draw of `primitive` that is like `last` otherwise.
    pub(in crate::gl) fn raster_like(
        &mut self,
        last: &mut Last,
        primitive: Primitive,
    ) -> Arc<Captured> {
        let raster = &mut last.rasters[place(primitive)];
        if let Some(raster) = raster {
            return raster.clone();
        }
        let program = &last.source.program;
        let slots = self.frames.draw_slots() & program.written_colors();
        let new = self.raster.for_mesh(self.client, primitive, program, slots);
        raster.insert(self.inputs.share_raster(new)).clone()
    }

    /// Textures and uniforms of a draw that is like `last` otherwise. None if
    /// the program takes another form with them. `last` is of no use then, or
    /// after an error.
    pub(in crate::gl) fn repeat(&self, last: &mut Last) -> Result<Option<Recorded>> {
        let (_, bin) = self.bound.as_ref().ok_or(INVALID_OPERATION)?;
        let bin = bin.graphics()?;
        bin.refresh();
        let count = usize::from(last.samplers);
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
        let bindings = gathers.then(|| src.bindings);
        // No texture may be waited for while the program is locked.
        drop(src);
        if count != 0 && !self.repeat_textures(bin, last, count)? {
            return Ok(None);
        }
        if let Some(bindings) = bindings {
            let base = values.len();
            let program = &last.source.program;
            values.resize(program.uniform_words(), 0.);
            blocks::Gather::fill(&bin.gather, self, program, &bindings, &mut values[base..])?;
        }
        Ok(Some(Recorded {
            source: last.source.clone(),
            values,
        }))
    }

    /// Give `last` the textures that the units have now. False if the program
    /// cannot take them.
    fn repeat_textures(&self, bin: &Executable, last: &mut Last, count: usize) -> Result<bool> {
        let kind = |i: usize| bin.program.sampler_kind(i);
        let mut seen: Seen = [(0, 0); MAX_SAMPLERS];
        for i in 0..count {
            let Some(now) = self.textures.changes(last.units[i], kind(i)) else {
                return Ok(false);
            };
            seen[i] = now;
        }
        if seen[..count] == last.textures[..count] {
            return Ok(true);
        }
        if !last.exchangeable {
            return Ok(false);
        }
        let few = count <= 2;
        if few && last.go_back(&[seen[0], seen[1]]) {
            return Ok(true);
        }
        let take = |i: usize| self.capture_unit(last.units[i], &bin.program, i);
        let source = self.inputs.share_source(Source {
            program: last.source.program.clone(),
            locations: last.source.locations,
            all_locations: last.source.all_locations,
            texture: Some(take(0)?),
            second_texture: (count > 1).then(|| take(1).map(Box::new)).transpose()?,
            extra_textures: (2..count).map(take).collect::<Result<_>>()?,
            texel_extent: None,
        });
        let before = std::mem::replace(&mut last.source, source);
        if few {
            let pair = [last.textures[0], last.textures[1]];
            last.others[usize::from(last.next)] = Some((pair, before));
            last.next = (last.next + 1) % last.others.len() as u8;
        }
        last.textures = seen;
        Ok(true)
    }
}
