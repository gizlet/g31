//! Textures of several images: the sides of a cube, the layers of an array and
//! the slices of a volume. Each image is a 2D texture that no texture name
//! refers to, so that uploads, copies, passes and mipmaps work with it as with
//! any other. A draw sees them all together, as a `Stack`.
use super::super::{framebuffer, vertex};
use super::upload::{Definition, Input};
use super::*;
use g31_compiler::graphics::SamplerKind;
use g31_linux::{Layers, Packing, Texels, TextureFormat};
use std::io;

/// Layers of an array.
pub(in crate::gl) const MAX_LAYERS: i32 = 256;

/// Which image of a texture with several this one is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gl) enum Place {
    /// A texture of its own.
    #[default]
    Alone,
    /// The side of a cube that this target selects.
    Side(u32),
    /// A layer of an array, or a slice of a volume.
    Layer(u32),
}

/// The images of a texture. Those of a cube are in the order of their targets.
pub(super) type Images = Arc<Vec<Slot>>;

/// The cube map that is bound while no other one is.
pub(super) struct NoCube {
    pub texture: Slot,
    pub sides: Images,
}
impl Default for NoCube {
    fn default() -> Self {
        let texture = Slot::default();
        let sides = lock(&texture).sides();
        Self { texture, sides }
    }
}

/// Levels down to a single texel.
fn most_levels(size: [u32; 2], layers: Layers) -> usize {
    levels_for([size[0].max(size[1]), layers.slices(0)])
}

/// The images of a texture as a draw sees them.
pub(super) struct Stack {
    pub layers: Layers,
    pub size: [u32; 2],
    levels: usize,
    /// All levels of the first image, then those of the next one. A volume has
    /// all slices of its first level, then those of the next one.
    pub images: Vec<Arc<Level>>,
    /// They are in one piece of memory that passes or shaders write.
    rows: bool,
    /// Lookups find the stencil, not the depth.
    stencil: bool,
    gpu: Mutex<Cache>,
}

/// The image or slice, and the level, of all that a stack has, in its order.
pub(super) fn order(layers: Layers, levels: usize) -> impl Iterator<Item = (usize, usize)> {
    let volume = matches!(layers, Layers::Volume(_));
    let outer = if volume { levels } else { layers.surfaces() };
    (0..outer).flat_map(move |i| {
        let inner = match volume {
            true => layers.slices(i) as usize,
            false => levels,
        };
        (0..inner).map(move |k| if volume { (k, i) } else { (i, k) })
    })
}

impl Stack {
    /// Layers, or slices of the first level.
    pub fn depth(&self) -> u32 {
        match self.layers {
            Layers::Array(n) | Layers::Volume(n) => n.into(),
            Layers::Cube => 6,
            Layers::Cubes(n) => 6 * u32::from(n),
        }
    }

    fn place(&self, image: usize, level: usize) -> usize {
        if !matches!(self.layers, Layers::Volume(_)) {
            return image * self.levels + level;
        }
        let before = (0..level).map(|level| self.layers.slices(level) as usize);
        before.sum::<usize>() + image
    }

    /// The form in which the GPU reads it. None for tiles, which have fewer
    /// bits if that is enough for all colors.
    fn format(&self, device: &Device, sampler: Sampler) -> io::Result<Option<TextureFormat>> {
        let first = &self.images[0];
        if self.rows {
            return Ok(plane_format(first.internal).map(|format| format.texture().0));
        }
        if let Some(spec) = first.block() {
            let support = device.info().block_support(spec.format, spec.srgb);
            return blocks::gpu::select(spec, sampler, support).map(Some);
        }
        if let Some(depths) = Depths::of(first.internal) {
            return Ok(Some(depths.texture(self.stencil)));
        }
        let tiled = tileable(first.internal)
            && !matches!(self.layers, Layers::Volume(_))
            && self.size.iter().all(|&n| n >= 16)
            && !sampler.wrap.contains(&Wrap::Border);
        Ok((!tiled).then(|| host_format(first.internal)))
    }

    /// What a draw with this sampler reads.
    pub fn view(
        &self,
        device: &Device,
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<blocks::gpu::View<SampledImage>> {
        let format = self.format(device, sampler)?;
        lock(&self.gpu).resolve(
            (device.id(), format, format.is_none()),
            device.info().page_size,
            sampler,
            params,
            || self.upload(device, format, sampler, params),
            |image, charge| {
                let view = device.resample(image, sampler, params)?;
                match charge {
                    Some(charge) => view.with_texture_charge(charge),
                    None => Ok(view),
                }
            },
        )
    }

    fn upload(
        &self,
        device: &Device,
        format: Option<TextureFormat>,
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<blocks::gpu::View<SampledImage>> {
        let first = &self.images[0];
        if self.rows
            && let Source::Rendered(plane) = &first.source
            && let Some(format) = plane_format(first.internal)
        {
            let (size, layers, levels) = (self.size, self.layers, self.levels);
            let memory = &plane.buffer;
            let image =
                device.sample_images(memory, size, layers, levels, format, sampler, params)?;
            return Ok(blocks::gpu::View {
                image,
                charge: None,
            });
        }
        // Blocks that the GPU has no format for.
        let mut decoded = Vec::new();
        if let (Some(spec), Some(format)) = (first.block(), format)
            && format != TextureFormat::Block(spec.format)
        {
            for image in &self.images {
                decoded.push(blocks::gpu::decode(spec, format, image)?);
            }
        }
        let mut rows: Vec<&[u8]> = Vec::with_capacity(self.images.len());
        for (i, image) in self.images.iter().enumerate() {
            rows.push(match (&image.source, decoded.get(i)) {
                (_, Some(texels)) => texels,
                (Source::Owned(pixels) | Source::Blocks(pixels), None) => &pixels.bytes,
                _ => return Err(io::ErrorKind::Unsupported.into()),
            });
        }
        let texels = match format {
            Some(format) => Texels::Rows(format),
            None if first.srgb() => Texels::Tiles(Packing::RGBA8),
            None => Texels::Tiles(Packing::smallest(&rows)),
        };
        let (Source::Owned(pixels) | Source::Blocks(pixels)) = &first.source else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        let bytes = Device::image_bytes(self.size, self.layers, self.levels, texels)?;
        let page = device.info().page_size;
        let reserve =
            || g31_linux::TextureCharge::reserve(&pixels.budget, MAX_STORAGE, bytes, page);
        let charge = reserve().or_else(|e| {
            if e.kind() != io::ErrorKind::OutOfMemory {
                return Err(e);
            }
            drain_retired();
            reserve()
        })?;
        let image = device.upload_images(
            self.size,
            self.layers,
            self.levels,
            texels,
            |image, level| Ok(rows[self.place(image, level)]),
            sampler,
            params,
            first.srgb(),
        )?;
        Ok(blocks::gpu::View {
            image: image.with_texture_charge(&charge)?,
            charge: Some(charge),
        })
    }

    fn sample(self: Arc<Self>, sampler: Sampler, params: SamplerParams) -> Sample {
        Sample::from_inner(SampleInner {
            utiled: false,
            texels: None,
            row: false,
            level: self.images[0].clone(),
            chain: None,
            stencil: self.stencil,
            stack: Some(self),
            sampler,
            params,
            cached_host: None,
            settled: Default::default(),
        })
    }
}

fn image_of(name: u32, place: Place, changes: &Arc<AtomicU64>) -> Slot {
    Arc::new(Mutex::new(Texture {
        name,
        target: TARGET,
        place,
        changes: Some(changes.clone()),
        ..Default::default()
    }))
}

impl Texture {
    /// Forget what draws have made of the levels, because one of them changes.
    /// Returns what they had for mipmaps.
    pub(super) fn touch(&mut self) -> Option<Arc<Mips>> {
        self.copies.clear();
        if let Some(changes) = &self.changes {
            changes.fetch_add(1, Ordering::Release);
        }
        self.chain.take()
    }

    /// The sides of a cube map.
    pub(super) fn sides(&mut self) -> Images {
        let changes = self.changes.get_or_insert_default();
        let side = |i| {
            image_of(
                self.name,
                Place::Side(TEXTURE_CUBE_MAP_POSITIVE_X + i),
                changes,
            )
        };
        if self.images.is_none() {
            self.images = Some(Arc::new((0..6).map(side).collect()));
            self.hand_on_limits();
        }
        self.images.clone().unwrap_or_default()
    }

    /// The images have the limits of their texture for levels, because framebuffers
    /// ask an image whether its levels are complete.
    pub(super) fn hand_on_limits(&self) {
        let (base, max) = (self.params.base_level, self.params.max_level);
        for image in self.images.iter().flat_map(|images| images.iter()) {
            let params = &mut lock(image).params;
            (params.base_level, params.max_level) = (base, max);
        }
    }

    /// The first `count` layers or slices.
    pub(super) fn layers_up_to(&mut self, count: usize) -> Vec<Slot> {
        let changes = self.changes.get_or_insert_default();
        let images = self.images.get_or_insert_default();
        if images.len() < count {
            let images = Arc::make_mut(images);
            for n in images.len()..count {
                images.push(image_of(self.name, Place::Layer(n as u32), changes));
            }
            self.hand_on_limits();
        }
        let images = self.images.as_ref();
        images.map_or_else(Vec::new, |images| images[..count].to_vec())
    }

    /// Layers or slices of a level.
    pub(super) fn depth(&self, level: usize) -> usize {
        self.depths.get(level).map_or(0, |&n| n.into())
    }

    /// A level in the memory of the CPU. A copy of what the GPU has stays until
    /// one of the levels changes.
    fn host_level(&mut self, level: usize) -> Result<Option<Arc<Level>>> {
        let Some(found) = self.at(level).cloned() else {
            return Ok(None);
        };
        if matches!(found.source, Source::Owned(_) | Source::Blocks(_)) {
            return Ok(Some(found));
        }
        if let Some((_, copy)) = self.copies.iter().find(|(n, _)| *n == level) {
            return Ok(Some(copy.clone()));
        }
        let copy = self.materialize(&found)?;
        self.copies.push((level, copy.clone()));
        Ok(Some(copy))
    }

    /// Whether `host_level` has to wait for the GPU for one of the levels.
    fn reads_back(&self) -> bool {
        let known = |level: usize| self.copies.iter().any(|(n, _)| *n == level);
        (0..=self.higher.len()).any(|level| {
            let image = self.at(level);
            image.is_some_and(|image| image.source.buffer().is_some()) && !known(level)
        })
    }

    /// The first image at the base level, what the images make together and how many
    /// levels they have, up to `most`. None if they do not belong together.
    fn shape(&self, target: u32, first: usize, most: usize) -> Option<(Arc<Level>, Layers, usize)> {
        let count = match target {
            TEXTURE_CUBE_MAP => 6,
            _ => self.depth(first),
        };
        let images = self.images.as_ref().filter(|_| count != 0)?;
        let base = lock(&images[0]).at(first).cloned()?;
        let size = base.size;
        let layers = match target {
            _ if size.contains(&0) => return None,
            TEXTURE_CUBE_MAP if size[0] != size[1] => return None,
            TEXTURE_CUBE_MAP => Layers::Cube,
            TEXTURE_3D => Layers::Volume(count as u16),
            _ => Layers::Array(count as u16),
        };
        let volume = target == TEXTURE_3D;
        let images_of = |level| match volume {
            true => layers.slices(level) as usize,
            false => count,
        };
        let levels = most.min(most_levels(size, layers));
        let fits = |level| self.depth(first + level) == images_of(level);
        (target == TEXTURE_CUBE_MAP || (0..levels).all(fits)).then_some((base, layers, levels))
    }

    /// Whether it is complete for the filter among its own parameters. This does not
    /// ask whether a filter can take such numbers.
    pub(super) fn is_complete(&self) -> bool {
        if self.immutable || self.samples.is_some() {
            return true;
        }
        let (first, last) = self.window();
        let most = match self.params.sampling.min >= 0x2700 {
            true if first > last => return false,
            true => last - first + 1,
            false => 1,
        };
        let fits = |image: Option<&Arc<Level>>, base: &Level, level: usize| {
            image.is_some_and(|image| image.fits(base, level))
        };
        let Some(images) = &self.images else {
            let base = self.at(first).filter(|base| !base.size.contains(&0));
            return base.is_some_and(|base| {
                let levels = most.min(levels_for(base.size));
                (0..levels).all(|level| fits(self.at(first + level), base, level))
            });
        };
        let shape = self.shape(self.target, first, most);
        shape.is_some_and(|(base, layers, levels)| {
            order(layers, levels)
                .all(|(image, level)| fits(lock(&images[image]).at(first + level), &base, level))
        })
    }

    /// Up to `most` levels of all images, from the base level on. None if they
    /// do not belong together.
    fn gather(&self, target: u32, first: usize, most: usize) -> Result<Option<Stack>> {
        let Some((base, layers, levels)) = self.shape(target, first, most) else {
            return Ok(None);
        };
        let Some(images) = &self.images else {
            return Ok(None);
        };
        let size = base.size;
        let mut all = Vec::new();
        for (image, level) in order(layers, levels) {
            let found = lock(&images[image]).host_level(first + level)?;
            let Some(found) = found.filter(|image| image.fits(&base, level)) else {
                return Ok(None);
            };
            all.push(found);
        }
        Ok(Some(Stack {
            layers,
            size,
            levels,
            stencil: self.shows_stencil(&base),
            images: all,
            rows: false,
            gpu: Mutex::default(),
        }))
    }

    /// All images if they are in one piece of memory that draws can read as it
    /// is, with the levels that a sampler with or without mipmaps needs.
    fn in_rows(&self, target: u32, mip: bool) -> Option<Stack> {
        let images = self.images.as_ref()?;
        let (base, levels) = {
            let first = lock(images.first()?);
            let count = (0..).take_while(|&level| first.at(level).is_some()).count();
            (first.at(0)?.clone(), count)
        };
        let Source::Rendered(plane) = &base.source else {
            return None;
        };
        let layers = match target {
            TEXTURE_CUBE_MAP => Layers::Cube,
            TEXTURE_3D => Layers::Volume(self.depth(0) as u16),
            _ => Layers::Array(self.depth(0) as u16),
        };
        let (first, last) = self.window();
        let most = (last + 1).min(most_levels(base.size, layers));
        if first != 0 || mip && most != levels {
            return None;
        }
        let format = plane_format(base.internal)?;
        let places = g31_linux::ImagePlaces::new(base.size, layers, levels, format).ok()?;
        let mut all = Vec::new();
        for (image, level) in order(layers, levels) {
            let found = lock(images.get(image)?).at(level)?.clone();
            let Source::Rendered(own) = &found.source else {
                return None;
            };
            let place = places.at(image, level);
            if !own.buffer.shares_image(&plane.buffer)
                || own.samples != 0
                || [own.offset, own.stride] != [place.offset, place.row_pitch]
                || found.internal != base.internal
                || found.size != mip_extent(base.size, level)
            {
                return None;
            }
            all.push(found);
        }
        (!all.is_empty()).then(|| Stack {
            layers,
            size: base.size,
            levels,
            images: all,
            rows: true,
            stencil: false,
            gpu: Mutex::default(),
        })
    }

    /// All images for a draw. None if the texture is not complete.
    fn stack(&mut self, target: u32, sampling: sampler::Sampling) -> Result<Option<Sample>> {
        let (first, last) = self.window();
        let mip = sampling.min >= 0x2700;
        if mip && first > last {
            return Ok(None);
        }
        let most = if mip { last - first + 1 } else { 1 };
        let changes = self.changes.as_ref().map(|n| n.load(Ordering::Acquire));
        // A sampler without mipmaps does not look at the other levels.
        let serves =
            |stack: &Stack| !mip || stack.levels == most.min(most_levels(stack.size, stack.layers));
        let same_part = |stack: &Stack| stack.stencil == self.shows_stencil(&stack.images[0]);
        let kept = self.stack.as_ref().filter(|(count, base, stack)| {
            changes == Some(*count) && *base == first && serves(stack) && same_part(stack)
        });
        let stack = match kept {
            Some((.., stack)) => stack.clone(),
            None => {
                let found = match self.in_rows(target, mip) {
                    Some(stack) => Some(stack),
                    None => self.gather(target, first, most)?,
                };
                let Some(stack) = found else {
                    return Ok(None);
                };
                // Passes leave the images where they are, so the descriptors for them
                // stay right.
                let old = self.stack.as_ref().filter(|(_, base, old)| {
                    let images = old.images.iter().zip(&stack.images);
                    old.rows
                        && stack.rows
                        && *base == first
                        && [old.levels, old.images.len()] == [stack.levels, stack.images.len()]
                        && images.into_iter().all(|(a, b)| Arc::ptr_eq(a, b))
                });
                let old = old.map(|(.., old)| old.clone());
                let stack = old.unwrap_or_else(|| Arc::new(stack));
                self.stack = changes.map(|count| (count, first, stack.clone()));
                stack
            }
        };
        let texels = match stack.stencil {
            true => stencil::TEXELS,
            false => stack.images[0].internal,
        };
        if !sampling.fits(texels) {
            return Ok(None);
        }
        let mut params = sampling.params()?;
        params.swizzle = self.params.swizzle;
        if stack.rows && matches!(texels, RGB | RGB8) {
            // Nobody has to write an alpha that the format does not have.
            params.swizzle = params.swizzle.map(|from| if from == 3 { 5 } else { from });
        }
        params.border = stack.images[0].border(params.border, stack.stencil);
        if let Some(depths) = Depths::of(stack.images[0].internal) {
            params.swizzle = depths.channels(stack.stencil, params.swizzle);
        }
        let mut sampler = sampling.sampler(mip && stack.levels > 1);
        match target {
            // Filters go on beyond the edges.
            TEXTURE_CUBE_MAP => sampler.wrap = [Wrap::Clamp; 2],
            TEXTURE_3D => params.wrap_r = sampling.wrap_r(),
            _ => (),
        }
        Ok(Some(stack.sample(sampler, params)))
    }
}

impl Units {
    /// The texture with several images that a sampler of this kind reads, and
    /// the target of such textures.
    fn stacked(&self, unit: i32, kind: SamplerKind) -> Option<(&Slot, u32)> {
        let unit = usize::try_from(unit).ok().filter(|&unit| unit < UNITS)?;
        Some(match kind {
            SamplerKind::Tex2D
            | SamplerKind::Tex2DShadow
            | SamplerKind::Tex2DMS
            | SamplerKind::Buffer => return None,
            // No such textures are in OpenGL yet.
            SamplerKind::CubeArray | SamplerKind::CubeArrayShadow | SamplerKind::Tex2DMSArray => {
                return None;
            }
            SamplerKind::Cube | SamplerKind::CubeShadow => (self.cube_unit(unit), TEXTURE_CUBE_MAP),
            SamplerKind::Tex2DArray | SamplerKind::Tex2DArrayShadow => {
                (self.array_unit(unit), TEXTURE_2D_ARRAY)
            }
            SamplerKind::Tex3D => (self.volume_unit(unit), TEXTURE_3D),
        })
    }

    /// The texture of `capture_stack` if that reads images back that passes have
    /// written, and how often it has been so.
    pub(in crate::gl) fn needs_stack_sync(
        &self,
        unit: i32,
        kind: SamplerKind,
    ) -> Option<(Slot, u32)> {
        let (slot, target) = self.stacked(unit, kind)?;
        let state = self.samplers[unit as usize].as_ref();
        let state = state.map(|s| *lock(&s.state));
        let mut texture = lock(slot);
        let mip = state.unwrap_or(texture.params.sampling).min >= 0x2700;
        let changes = texture.changes.as_ref().map(|n| n.load(Ordering::Acquire));
        let known = texture.stack.as_ref().map(|(count, ..)| *count);
        let mut images = texture.images.iter().flat_map(|images| images.iter());
        let needed = (known.is_none() || known != changes)
            && images.any(|i| lock(i).reads_back())
            && texture.in_rows(target, mip).is_none();
        needed.then(|| {
            texture.read_backs = texture.read_backs.saturating_add(1);
            (slot.clone(), texture.read_backs)
        })
    }

    pub(super) fn capture_stack(
        &self,
        unit: i32,
        kind: SamplerKind,
        texels: TexelClass,
    ) -> Result<Sample> {
        let (slot, target) = self.stacked(unit, kind).ok_or(INVALID_OPERATION)?;
        let state = self.samplers[unit as usize].as_ref();
        let state = state.map(|s| *lock(&s.state));
        let mut texture = lock(slot);
        let mut sampling = state.unwrap_or(texture.params.sampling);
        let mut compare = None;
        if kind.compares() {
            let (without, how) = sampling.shadow()?;
            (sampling, compare) = (without, Some(how));
        }
        let Some(sample) = texture.stack(target, sampling)? else {
            drop(texture);
            return self.missing(kind, texels, compare);
        };
        if compare.is_none() {
            return Ok(sample);
        }
        if !is_depth_format(sample.level.internal) {
            return Err(INVALID_OPERATION);
        }
        let stack = sample.stack.clone().ok_or(INVALID_OPERATION)?;
        let params = SamplerParams {
            compare,
            ..sample.params
        };
        Ok(stack.sample(sample.sampler, params))
    }

    /// What a lookup in an incomplete texture finds: opaque black, or a depth
    /// of zero.
    pub(in crate::gl) fn missing(
        &self,
        kind: SamplerKind,
        texels: TexelClass,
        compare: Option<g31_linux::Compare>,
    ) -> Result<Sample> {
        let [floats, signed, unsigned] = &self.black;
        let (known, internal, alpha) = match (compare, texels) {
            (Some(_), _) => (&self.nearest, DEPTH24, 0),
            (None, TexelClass::Float) => (floats, RGBA8, 255),
            (None, TexelClass::Sint) => (signed, 0x8d8e, 1),
            (None, TexelClass::Uint) => (unsigned, 0x8d7c, 1),
        };
        if known.get().is_none() {
            let mut data = Pixels::new(&Arc::default(), [1, 1])?;
            data.bytes[3] = alpha;
            let _ = known.set(Arc::new(Level::new([1, 1], internal, Source::Owned(data))));
        }
        let level = known.get().ok_or(OUT_OF_MEMORY)?.clone();
        let params = SamplerParams {
            compare,
            ..Default::default()
        };
        let layers = match kind {
            SamplerKind::Tex2D | SamplerKind::Tex2DShadow | SamplerKind::Buffer => {
                let mut inner = plain_sample(level, false);
                inner.params = params;
                return Ok(Sample::from_inner(inner));
            }
            SamplerKind::Cube | SamplerKind::CubeShadow => Layers::Cube,
            SamplerKind::CubeArray | SamplerKind::CubeArrayShadow => Layers::Cubes(1),
            SamplerKind::Tex3D => Layers::Volume(1),
            SamplerKind::Tex2DArray
            | SamplerKind::Tex2DArrayShadow
            | SamplerKind::Tex2DMS
            | SamplerKind::Tex2DMSArray => Layers::Array(1),
        };
        let stack = Arc::new(Stack {
            layers,
            size: [1, 1],
            levels: 1,
            images: vec![level; layers.surfaces()],
            rows: false,
            stencil: false,
            gpu: Mutex::default(),
        });
        Ok(stack.sample(Sampler::NEAREST, params))
    }
}

/// The texture that a command with three dimensions works on.
fn bound(c: &Binding, target: u32) -> Result<Slot> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    match target {
        TEXTURE_2D_ARRAY | TEXTURE_3D => c.textures.sampling_target(target).cloned(),
        _ => Err(INVALID_ENUM),
    }
}

/// The size of a level, and how many images it has.
fn extent_of(target: u32, level: i32, [w, h, d]: [i32; 3]) -> Result<([u32; 2], usize)> {
    if !(0..=14).contains(&level) || d < 0 {
        return Err(INVALID_VALUE);
    }
    let [most, deepest] = match target {
        TEXTURE_3D => [MAX_3D >> level; 2],
        _ => [16384 >> level, MAX_LAYERS],
    };
    if w > most || h > most || d > deepest {
        return Err(INVALID_VALUE);
    }
    Ok((extent(w, h)?, d as usize))
}

/// Give a level these images, and no others.
fn define(c: &mut Binding, slot: &Slot, level: i32, images: Vec<Arc<Level>>) -> Result<()> {
    let slots = {
        let mut texture = lock(slot);
        texture.stack = None;
        let had = texture.images.as_ref().map_or(0, |images| images.len());
        texture.layers_up_to(images.len().max(had))
    };
    for image in &slots {
        framebuffer::before_orphan(c, image, Some(level))?;
    }
    let count = images.len();
    let mut images = images.into_iter();
    for slot in &slots {
        let mut image = lock(slot);
        let place = image.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)?;
        let old = std::mem::replace(place, images.next());
        image.touch();
        drop(image);
        if let Some(old) = old {
            retire_level(old);
        }
    }
    lock(slot).depths[level as usize] = count as u16;
    bump_slot_mutation(Arc::as_ptr(slot) as usize);
    framebuffer::invalidate_completeness();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn image(
    target: u32,
    level: i32,
    internal: i32,
    w: i32,
    h: i32,
    depth: i32,
    border: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    current(|c| {
        let slot = bound(c, target)?;
        let (size, count) = extent_of(target, level, [w, h, depth])?;
        if border != 0 {
            return Err(INVALID_VALUE);
        }
        let [internal, format, ty] = asked::level(c.client, internal as u32, format, ty);
        let kind = Definition::new(c, internal, format, ty, src)?;
        if kind.rgtc.is_some() || target == TEXTURE_3D && kind.depth || lock(&slot).immutable {
            return Err(INVALID_OPERATION);
        }
        let rows = kind.rows(c.textures.unpack, size, format, ty)?;
        let (rows, pitch, span) = c.textures.unpack.slices(rows, size, count)?;
        let budget = lock(&c.objects).textures.budget.clone();
        let mut images = Vec::with_capacity(count);
        for _ in 0..count {
            images.push(upload::new_level(c, &budget, size, kind.internal)?);
        }
        vertex::unpack(c, src.expose_provenance(), span, |source| {
            for (i, image) in images.iter_mut().enumerate() {
                if source.is_null() {
                    image.make_opaque(kind.internal);
                    continue;
                }
                image.written = true;
                let rows = rows.behind(i * pitch);
                // SAFETY: the span covers the rows of all images.
                unsafe { kind.copy(&rows, source, size, ty, &mut image.bytes) };
            }
            Ok(())
        })?;
        let level_of = |pixels| Arc::new(Level::new(size, kind.internal, Source::Owned(pixels)));
        define(c, &slot, level, images.into_iter().map(level_of).collect())
    })
}

/// The images that the program is going to change in a part of a level, and the
/// format.
fn part(c: &Binding, target: u32, level: i32, z: i32, count: i32) -> Result<(Vec<Slot>, u32)> {
    let slot = bound(c, target)?;
    let found = images_of(&slot, target, level, z, count)?;
    // Draws that are done leave the images to this change.
    lock(&slot).stack = None;
    Ok(found)
}

fn images_of(slot: &Slot, target: u32, level: i32, z: i32, count: i32) -> Result<(Vec<Slot>, u32)> {
    let last = match target {
        TEXTURE_3D => MAX_3D.ilog2() as i32,
        _ => 14,
    };
    if !(0..=last).contains(&level) || z < 0 || count < 0 {
        return Err(INVALID_VALUE);
    }
    let mut texture = lock(slot);
    let depth = texture.depth(level as usize);
    if depth == 0 {
        return Err(INVALID_OPERATION);
    }
    let [z, count] = [z, count].map(|n| n as usize);
    if z + count > depth {
        return Err(INVALID_VALUE);
    }
    let mut images = texture.layers_up_to(depth);
    let internal = lock(&images[0]).at(level as usize).map(|l| l.internal);
    images.truncate(z + count);
    images.drain(..z);
    bump_slot_mutation(Arc::as_ptr(slot) as usize);
    Ok((images, internal.ok_or(INVALID_OPERATION)?))
}

/// The layer that a copy writes a part of. It can stay where draws find it.
pub(super) fn written(c: &Binding, target: u32, level: i32, layer: i32) -> Result<Slot> {
    let (mut images, _) = images_of(&bound(c, target)?, target, level, layer, 1)?;
    images.pop().ok_or(INVALID_OPERATION)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn sub(
    target: u32,
    level: i32,
    x: i32,
    y: i32,
    z: i32,
    w: i32,
    h: i32,
    depth: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    current(|c| {
        bound(c, target)?;
        if x < 0 || y < 0 {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        let (images, internal) = part(c, target, level, z, depth)?;
        let at = [x as u32, y as u32];
        let [format, ty] = asked::texels(c.client, format, ty);
        if !known_texels(c.client, format, ty) {
            return Err(INVALID_ENUM);
        }
        if integers::are_in(format) != Integers::of(internal).is_some()
            || upload::misplaced(c, ty, src)
        {
            return Err(INVALID_OPERATION);
        }
        let unpack = c.textures.unpack;
        let depths = matches!(format, DEPTH_COMPONENT | DEPTH_STENCIL);
        let rows = if depths {
            unpack.depth_rows(size, format, ty)?
        } else if is_extended_format(internal) {
            unpack.raw_rows(size, internal, format, ty)?
        } else {
            unpack.rows(size, format, ty)?
        };
        let (rows, pitch, _) = unpack.slices(rows, size, images.len())?;
        for (i, image) in images.iter().enumerate() {
            let rows = rows.behind(i * pitch);
            if depths {
                upload::depth_sub(c, image, level, at, size, rows, ty, src)?;
            } else {
                let input = Input::Client(src, false);
                upload::patch(c, image, level, at, size, rows, input)?;
            }
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn compressed(
    target: u32,
    level: i32,
    internal: u32,
    w: i32,
    h: i32,
    depth: i32,
    border: i32,
    bytes: i32,
    src: *const c_void,
) {
    current(|c| {
        let slot = bound(c, target)?;
        let spec = blocks::supported(c.client, internal).ok_or(INVALID_ENUM)?;
        let (size, count) = extent_of(target, level, [w, h, depth])?;
        if border != 0 {
            return Err(INVALID_VALUE);
        }
        // These formats have two dimensions.
        if target == TEXTURE_3D || lock(&slot).immutable {
            return Err(INVALID_OPERATION);
        }
        let images = blocks::read(c, spec, size, count, bytes, src, false)?;
        let level_of = |pixels| Arc::new(Level::new(size, internal, Source::Blocks(pixels)));
        define(c, &slot, level, images.into_iter().map(level_of).collect())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C" fn compressed_sub(
    target: u32,
    level: i32,
    x: i32,
    y: i32,
    z: i32,
    w: i32,
    h: i32,
    depth: i32,
    internal: u32,
    bytes: i32,
    src: *const c_void,
) {
    current(|c| {
        let spec = blocks::supported(c.client, internal).ok_or(INVALID_ENUM)?;
        let (images, actual) = part(c, target, level, z, depth)?;
        if x < 0 || y < 0 {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        if actual != internal {
            return Err(INVALID_OPERATION);
        }
        let patch = blocks::Patch::new(target, level, internal, [x as u32, y as u32], size);
        for image in &images {
            let image = lock(image);
            patch.validate(image.at(level as usize).ok_or(INVALID_OPERATION)?, spec)?;
        }
        let data = blocks::read(c, spec, size, images.len(), bytes, src, true)?;
        for (image, data) in images.iter().zip(data) {
            patch.apply_to(c, image, &data.bytes)?;
        }
        Ok(())
    })
}

pub(super) extern "C" fn storage(
    target: u32,
    levels: i32,
    format: u32,
    w: i32,
    h: i32,
    depth: i32,
) {
    current(|c| {
        let slot = bound(c, target)?;
        let format = kept_as(c.client, format);
        let compressed = storable(c.client, format)?;
        let (size, count) = extent_of(target, 0, [w, h, depth])?;
        if size.contains(&0) || count == 0 || levels < 1 {
            return Err(INVALID_VALUE);
        }
        let layers = match target {
            TEXTURE_3D => Layers::Volume(count as u16),
            _ => Layers::Array(count as u16),
        };
        if levels as usize > most_levels(size, layers)
            || target == TEXTURE_3D && (compressed.is_some() || is_depth_format(format))
        {
            return Err(INVALID_OPERATION);
        }
        let images = {
            // The default texture has no name.
            let mut texture = lock(&slot);
            if texture.immutable || texture.name == 0 {
                return Err(INVALID_OPERATION);
            }
            let had = texture.images.as_ref().map_or(0, |images| images.len());
            texture.layers_up_to(count.max(had))
        };
        let slices = |level: usize| match layers {
            Layers::Volume(_) => layers.slices(level) as usize,
            _ => count,
        };
        let budget = lock(&c.objects).textures.budget.clone();
        // Commit the immutable store only after every allocation succeeded.
        let mut stores = Vec::with_capacity(images.len());
        for (i, image) in images.iter().enumerate() {
            framebuffer::before_orphan(c, image, None)?;
            let mut next = Texture::default();
            for level in (0..levels as usize).filter(|&level| i < slices(level)) {
                let shape = mip_extent(size, level);
                let source = match compressed {
                    Some(spec) => Source::Blocks(Pixels::allocate(&budget, spec.bytes(shape)?)?),
                    None => Source::Owned(blank(&budget, shape, format)?),
                };
                *next.at_mut(level as i32)? = Some(Arc::new(Level::new(shape, format, source)));
            }
            stores.push(next);
        }
        for (image, next) in images.iter().zip(stores) {
            let mut image = lock(image);
            *image = Texture {
                name: image.name,
                target: image.target,
                place: image.place,
                changes: image.changes.clone(),
                immutable: true,
                ..next
            };
            image.touch();
        }
        let mut texture = lock(&slot);
        texture.stack = None;
        texture.immutable = true;
        for level in 0..texture.depths.len() {
            let some = level < levels as usize;
            texture.depths[level] = if some { slices(level) as u16 } else { 0 };
        }
        bump_slot_mutation(Arc::as_ptr(&slot) as usize);
        framebuffer::invalidate_completeness();
        Ok(())
    })
}

/// `glGenerateMipmap` for a texture with several images.
pub(super) fn fill_mipmaps(c: &mut Binding, target: u32) -> Result<()> {
    let slot = c.textures.sampling_target(target)?.clone();
    let (window, images) = {
        let mut texture = lock(&slot);
        let (first, last) = texture.window();
        let count = match target {
            TEXTURE_CUBE_MAP => 6,
            _ => texture.depth(first),
        };
        if count == 0 {
            return Err(INVALID_OPERATION);
        }
        texture.stack = None;
        let images = match target {
            TEXTURE_CUBE_MAP => c.textures.faces(c.textures.active).to_vec(),
            _ => texture.layers_up_to(count),
        };
        ((first, last), images)
    };
    if target == TEXTURE_3D {
        return halve_volume(c, &slot, window, &images);
    }
    if target == TEXTURE_CUBE_MAP {
        // All sides belong together.
        let sides = images.iter().map(|side| lock(side).at(window.0).cloned());
        let sides: Option<Vec<_>> = sides.collect();
        let sides = sides.ok_or(INVALID_OPERATION)?;
        let [w, h] = sides[0].size;
        if w != h || sides.iter().any(|side| !side.fits(&sides[0], 0)) {
            return Err(INVALID_OPERATION);
        }
    }
    for image in &images {
        super::fill_mipmaps(c, image, window)?;
    }
    if target == TEXTURE_2D_ARRAY {
        let present = |level: usize| lock(&images[0]).at(level).is_some();
        let mut texture = lock(&slot);
        for level in (0..texture.depths.len()).filter(|&level| present(level)) {
            texture.depths[level] = images.len() as u16;
        }
    }
    bump_slot_mutation(Arc::as_ptr(&slot) as usize);
    Ok(())
}

/// The other levels of a volume. Each of their slices covers two of the level
/// before, or parts of more if their number is odd.
fn halve_volume(
    c: &mut Binding,
    slot: &Slot,
    (first, last): (usize, usize),
    images: &[Slot],
) -> Result<()> {
    let mut slices = Vec::with_capacity(images.len());
    for image in images {
        framebuffer::before_generate_mipmap(c, image, first as i32)?;
        let level = lock(image).host_level(first)?;
        slices.push(level.ok_or(INVALID_OPERATION)?);
    }
    let base = slices[0].clone();
    if base.block().is_some() || !makes_mipmaps(c.client, base.internal) {
        return Err(INVALID_OPERATION);
    }
    let immutable = lock(slot).immutable;
    let layers = Layers::Volume(images.len() as u16);
    let end = last.min(first + most_levels(base.size, layers) - 1);
    for level in first + 1..=end {
        if immutable && lock(slot).depth(level) == 0 {
            break;
        }
        let small = slices.iter().map(|slice| match slice.size {
            [1, 1] => Ok(slice.clone()),
            _ => shrink(slice),
        });
        let small = small.collect::<Result<Vec<_>>>()?;
        let count = (small.len() / 2).max(1);
        slices.clear();
        for i in 0..count {
            slices.push(average(&small, i, count)?);
        }
        define(c, slot, level as i32, slices.clone())?;
    }
    Ok(())
}

/// Slice `i` of `count` that replace all of these.
fn average(slices: &[Arc<Level>], i: usize, count: usize) -> Result<Arc<Level>> {
    let all = slices.len();
    if all == count {
        return Ok(slices[i].clone());
    }
    // How much of each slice counts, in parts of one that is `count` thick.
    let (from, to) = (i * all, (i + 1) * all);
    let mut parts = Vec::new();
    for (k, slice) in slices.iter().enumerate() {
        let weight = to.min((k + 1) * count).saturating_sub(from.max(k * count));
        let Source::Owned(pixels) = &slice.source else {
            return Err(INVALID_OPERATION);
        };
        if weight != 0 {
            parts.push((pixels, weight as u64));
        }
    }
    let first = &slices[0];
    let budget = &parts[0].0.budget;
    let mut out = Pixels::level(budget, first.size, first.internal)?;
    if let Some(floats) = Floats::of(first.internal) {
        let bytes = floats.bytes();
        for (at, texel) in out.bytes.chunks_exact_mut(bytes).enumerate() {
            let mut sum = [0.0; 4];
            for (pixels, weight) in &parts {
                let color = floats.load(&pixels.bytes[at * bytes..][..bytes]);
                for (sum, value) in sum.iter_mut().zip(color) {
                    *sum += value * *weight as f32;
                }
            }
            floats.store(sum.map(|v| v / all as f32), texel);
        }
    } else if first.internal == RGB10_A2 {
        for (at, texel) in out.bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let one = |p: &Pixels| u32::from_le_bytes(p.bytes.as_chunks().0[at]);
            let texels = parts.iter().map(|(p, w)| (one(p), *w));
            *texel = ten::average(texels, all as u64).to_le_bytes();
        }
    } else {
        let decode = first.srgb().then(|| &*srgb::DECODE);
        for (at, byte) in out.bytes.iter_mut().enumerate() {
            let linear = decode.filter(|_| at % 4 != 3);
            let value = |v: u8| linear.map_or(u64::from(v), |lut| lut[usize::from(v)].into());
            let sum: u64 = parts.iter().map(|(p, w)| value(p.bytes[at]) * w).sum();
            *byte = match linear {
                Some(_) => srgb::encode(sum, all as u64),
                None => ((sum + all as u64 / 2) / all as u64) as u8,
            };
        }
    }
    let source = Source::Owned(out);
    Ok(Arc::new(Level::new(first.size, first.internal, source)))
}

/// A layer or slice of the texture with this name, for a framebuffer.
pub(in crate::gl) fn layer(slot: &Slot, layer: i32) -> Result<Slot> {
    let mut texture = lock(slot);
    let most = match texture.target {
        TEXTURE_2D_ARRAY => MAX_LAYERS,
        TEXTURE_3D => MAX_3D,
        _ => return Err(INVALID_OPERATION),
    };
    if !(0..most).contains(&layer) {
        return Err(INVALID_VALUE);
    }
    let images = texture.layers_up_to(layer as usize + 1);
    Ok(images[layer as usize].clone())
}
