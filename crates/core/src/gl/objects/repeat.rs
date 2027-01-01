//! What a draw has in common with the one before.
//!
//! Programs draw many meshes in a row that differ in nothing but their
//! vertices, uniforms and textures. Such a draw takes the program and the state
//! over from the last one instead of capturing them again, and the textures if
//! they are the same. Any command that can change something else makes the
//! context forget the last draw first: all of `dispatch::current`, but not those
//! of `dispatch::within`. Programs that take turns find their own last draws.
use super::*;
use crate::gl::raster::Captured;
use g31_linux::Primitive;

/// Programs whose last draws a context remembers.
const PROGRAMS: usize = 64;

#[derive(Default)]
pub(in crate::gl) struct Repeat {
    last: Option<Box<Last>>,
    /// The last draws of other programs, with the addresses of those. Nothing but
    /// what a draw may find different has changed since.
    others: Vec<(usize, Box<Last>)>,
    /// Draws in a row that were different from the ones before.
    changes: u8,
}

/// Textures, and the changes that they had seen when a draw took them.
type Seen = [(usize, u64); MAX_SAMPLERS];
/// The first two of them, which is all that most programs have.
type Pair = [(usize, u64); 2];

pub(in crate::gl) struct Last {
    /// Nothing else can get its address as long as this is here.
    executable: Arc<Executable>,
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
        if self.is_some() {
            self.last = None;
            self.others.clear();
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
        self.last.is_some() || !self.others.is_empty()
    }
    /// The last draw of `program`. The caller gives it back with `keep`.
    #[inline]
    fn take(&mut self, program: &Arc<Executable>) -> Option<Box<Last>> {
        match self.last.take() {
            Some(last) if Arc::ptr_eq(&last.executable, program) => Some(last),
            last => self.exchange(last, program),
        }
    }
    /// Put the last draw of another program aside.
    fn exchange(
        &mut self,
        last: Option<Box<Last>>,
        program: &Arc<Executable>,
    ) -> Option<Box<Last>> {
        let wanted = Arc::as_ptr(program) as usize;
        let at = self.others.iter().position(|other| other.0 == wanted);
        let found = at.map(|at| self.others.swap_remove(at).1);
        if let Some(last) = last {
            if self.others.len() == PROGRAMS {
                self.others.clear();
            }
            let address = Arc::as_ptr(&last.executable) as usize;
            self.others.push((address, last));
        }
        found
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
    /// The last draw of the program in use, if the next one can be like it.
    pub(in crate::gl) fn last_of_program(&mut self) -> Option<Box<Last>> {
        // Draws without all of their stages end elsewhere.
        if self.pipelines.stale && !matches!(self.install_pipeline(), Ok(true)) {
            return None;
        }
        match &self.bound {
            Some((_, Installed::Linked(bin))) => self.repeat.take(bin),
            _ => None,
        }
    }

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
        self.repeat.changes = changes.checked_add(1).unwrap_or(8);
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
        let Some((_, Installed::Linked(bin))) = &self.bound else {
            return None;
        };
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
        drop(src);
        Some(Box::new(Last {
            executable: bin.clone(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::dispatch::{current, within};

    const VERTEX: &str = "#version 300 es
        in vec4 at; uniform vec4 by; void main() { gl_Position = at + by; }";

    /// A program with one color for everything.
    fn program(c: &mut Binding, color: usize) -> u32 {
        let fragment = format!(
            "#version 300 es
            precision mediump float; out vec4 o; void main() {{ o = vec4({color}.0 / 9.0); }}"
        );
        let mut table = lock(&c.objects);
        let name = table.new_program().unwrap();
        for (stage, text) in [(Stage::Vertex, VERTEX), (Stage::Fragment, &*fragment)] {
            let id = table.new_shader(stage).unwrap();
            let shader = table.shaders.get_mut(&id).unwrap();
            shader.source = text.into();
            shader.compile(Client::Es);
            table.attach(name, id, Client::Es).unwrap();
        }
        drop(table);
        c.link(name).unwrap();
        assert!(lock(&c.objects).programs[&name].linked());
        name
    }

    /// The draw that the next one of the program in use is compared with.
    fn draw(c: &mut Binding) -> Arc<Source> {
        if let Some(mut last) = c.last_of_program() {
            let again = c.repeat(&mut last).unwrap().unwrap();
            c.repeat.keep(last);
            return again.source.clone();
        }
        let source = c.capture(false).unwrap().source.clone();
        let primitive = Primitive::Triangles;
        let state = c.raster.for_mesh(c.client, primitive, &source.program, 1);
        c.remember(&source, (primitive, &state.captured()), 1);
        source
    }

    #[test]
    fn programs_that_take_turns_go_on_with_their_own_last_draws() {
        // SAFETY: a context of this thread without a device.
        unsafe {
            let api = &*crate::gl::table();
            let context = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!context.is_null() && (api.bind)(context));
            let all: Vec<_> = (0..3).map(|i| current(|c| Ok(program(c, i)))).collect();
            let turn = |name| {
                let mut source = None;
                within(|c| {
                    c.use_program(name)?;
                    source = Some(draw(c));
                    Ok(())
                });
                source.unwrap()
            };
            let first: Vec<_> = all.iter().map(|&name| turn(name)).collect();
            for (source, other) in first.iter().zip(&first[1..]) {
                assert!(!Arc::ptr_eq(&source.program, &other.program));
            }
            for at in [0, 2, 2, 1, 0] {
                assert!(Arc::ptr_eq(&turn(all[at]), &first[at]));
            }
            within(|c| {
                assert_eq!(c.repeat.others.len(), 2);
                Ok(())
            });
            // Anything else makes the context forget all of them.
            current(|_| Ok(()));
            within(|c| {
                assert!(!c.repeat.is_some());
                Ok(())
            });
            for at in 0..3 {
                let now = turn(all[at]);
                assert!(!Arc::ptr_eq(&now, &first[at]));
                assert!(Arc::ptr_eq(&now.program, &first[at].program));
            }
            assert!((api.unbind)(context));
            (api.destroy)(context);
        }
    }

    #[test]
    fn a_context_remembers_only_so_many_programs() {
        let mut repeat = Repeat::default();
        // SAFETY: as above.
        unsafe {
            let api = &*crate::gl::table();
            let context = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!context.is_null() && (api.bind)(context));
            current(|c| {
                let name = program(c, 1);
                for _ in 0..PROGRAMS + 2 {
                    // Each time it is linked it becomes another one.
                    c.link(name)?;
                    c.use_program(name)?;
                    c.repeat.changes = 0;
                    draw(c);
                    let last = c.repeat.last.take().unwrap();
                    assert!(repeat.take(&last.executable).is_none());
                    assert!(repeat.others.len() <= PROGRAMS);
                    repeat.keep(last);
                }
                assert_eq!(repeat.others.len(), 1);
                c.use_program(0)
            });
            drop(repeat);
            assert!((api.unbind)(context));
            (api.destroy)(context);
        }
    }
}
