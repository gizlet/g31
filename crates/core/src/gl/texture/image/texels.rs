//! Where shaders find the texels of an image unit. They access them in place,
//! in rows in the memory of the GPU. All images and levels of such a texture
//! are in one piece, which draws can sample as it is.
use super::*;
use g31_compiler::graphics::{Image, ImageShape, ImageWord};
use g31_linux::{Buffer, Layers, LinearMip, StorageLayout};

/// The texels of a level: of one image, or of several with the same distance.
pub(in crate::gl) struct Texels {
    pub buffer: Buffer,
    first: LinearMip,
    size: [u32; 2],
    layers: u32,
    /// Bytes from one image to the next.
    layer: u32,
}

impl Texels {
    /// What a shader has to know about them.
    pub fn word(&self, what: ImageWord) -> u32 {
        match what {
            ImageWord::Address => (self.buffer.gpu_va() + u64::from(self.first.offset)) as u32,
            ImageWord::Width => self.size[0],
            ImageWord::Height => self.size[1],
            ImageWord::Layers => self.layers,
            ImageWord::Row => self.first.row_pitch,
            ImageWord::Layer => self.layer,
        }
    }
}

/// Bytes of the texels of a format that shaders can access in place. An image
/// unit takes all formats with texels of the same size for each other.
fn accessible(internal: u32) -> Option<u32> {
    let bytes = match internal {
        RGBA8 | SRGB8_ALPHA8 | RGB9_E5 => 4,
        // Those that the GPU stores in another way are left out.
        _ if only_on_host(internal) => return None,
        _ => native_bpp(internal).filter(|&n| client_bytes(internal) == Some(n))?,
    };
    Some(bytes as u32)
}

/// A texture with all its images.
struct Whole {
    texture: Slot,
    target: u32,
    /// Itself, its layers or slices, or the sides of a cube.
    images: Vec<Slot>,
    levels: usize,
}

impl Whole {
    fn new(texture: &Slot) -> Self {
        let own = lock(texture);
        let images = match &own.images {
            None => vec![texture.clone()],
            Some(images) => {
                let count = match own.target {
                    TEXTURE_CUBE_MAP => 6,
                    _ => own.depth(0),
                };
                images.iter().take(count).cloned().collect()
            }
        };
        let levels = {
            let first = images.first().filter(|_| own.images.is_some()).map(lock);
            let first = first.as_deref().unwrap_or(&*own);
            (0..).take_while(|&level| first.at(level).is_some()).count()
        };
        Self {
            texture: texture.clone(),
            target: own.target,
            images,
            levels,
        }
    }

    /// Whether the images belong together and can move.
    fn is_movable(&self) -> bool {
        let Some(layers) = self.layers().filter(|_| !self.images.is_empty()) else {
            return false;
        };
        let level = |image: usize, level: usize| lock(&self.images[image]).at(level).cloned();
        let Some(base) = level(0, 0) else {
            return false;
        };
        let movable = |found: &Level, level: usize| {
            found.fits(&base, level)
                && plane_format(found.internal).is_some()
                && matches!(found.source, Source::Owned(_) | Source::Rendered(_))
                && !found.size.contains(&0)
        };
        layers::order(layers, self.levels)
            .all(|(i, k)| level(i, k).is_some_and(|found| movable(&found, k)))
    }

    fn layers(&self) -> Option<Layers> {
        let count = self.images.len() as u16;
        match self.target {
            TEXTURE_CUBE_MAP => Some(Layers::Cube),
            TEXTURE_2D_ARRAY => Some(Layers::Array(count)),
            TEXTURE_3D => Some(Layers::Volume(count)),
            _ => None,
        }
    }

    /// The one piece of memory in which all images have their texels in rows.
    fn memory(&self, device: &Device) -> Option<Buffer> {
        let mut found: Option<Buffer> = None;
        for image in &self.images {
            let image = lock(image);
            for level in (0..self.levels).map_while(|i| image.at(i)) {
                let Source::Rendered(plane) = &level.source else {
                    return None;
                };
                let buffer = &plane.buffer;
                let fits = plane.samples == 0
                    && buffer.storage_layout() == StorageLayout::Linear
                    && buffer.file_id() == device.id();
                match &found {
                    _ if !fits => return None,
                    Some(known) if !known.shares_image(buffer) => return None,
                    Some(_) => (),
                    None => found = Some(buffer.clone()),
                }
            }
        }
        found
    }

    /// Give the images new memory in one piece. Draws that are recorded already
    /// keep the old one. Nothing may draw into the images any more.
    fn move_together(&self, c: &Binding, device: &Device) -> Result<()> {
        let old = |image: usize, level: usize| lock(&self.images[image]).at(level).cloned();
        let base = old(0, 0).ok_or(INVALID_OPERATION)?;
        let (size, internal) = (base.size, base.internal);
        let format = framebuffer::target_format_for_gl(internal);
        let budget = lock(&c.objects).textures.budget.clone();
        let no_memory = |_| OUT_OF_MEMORY;
        let all = (0..self.images.len()).flat_map(|i| (0..self.levels).map(move |k| (i, k)));
        let all = all.filter_map(|(i, k)| Some((i, k, old(i, k)?)));
        let all: Vec<(usize, usize, Arc<Level>)> = all.collect();
        let (buffer, places): (Buffer, Vec<LinearMip>) = match self.layers() {
            None if self.levels == 1 => {
                let plane = Plane::texture_for_format(device, size, internal, &budget, false)?;
                let place = LinearMip {
                    offset: plane.offset,
                    row_pitch: plane.stride,
                };
                (plane.buffer, vec![place])
            }
            None => device
                .allocate_texture_mip_chain(size, self.levels, format, &budget, MAX_STORAGE)
                .map_err(no_memory)?,
            Some(layers) => {
                let made =
                    device.allocate_images(size, layers, self.levels, format, &budget, MAX_STORAGE);
                let (buffer, places) = made.map_err(no_memory)?;
                let places = all
                    .iter()
                    .map(|(image, level, _)| places.at(*image, *level));
                (buffer, places.collect())
            }
        };
        let fourcc = framebuffer::fourcc_for_gl(internal);
        let mut planes = Vec::with_capacity(all.len());
        for ((_, _, old), place) in all.iter().zip(places) {
            let (offset, stride) = (place.offset, place.row_pitch);
            let plane = Plane::mip_slice(old.size, offset, buffer.clone(), stride, fourcc);
            fill(device, old, &plane)?;
            planes.push(plane);
        }
        for ((image, level, old), plane) in all.into_iter().zip(planes) {
            let slot = &self.images[image];
            let mut texture = lock(slot);
            let place = texture.at_mut_for_slot(level as i32, Arc::as_ptr(slot) as usize)?;
            *place = Some(Arc::new(Level::new(
                old.size,
                old.internal,
                Source::Rendered(plane),
            )));
            texture.plane_budget = Some(budget.clone());
            texture.dynamic_spare = None;
            texture.retired_store = None;
            texture.cached_sample = None;
            texture.touch();
            drop(texture);
            retire_level(old);
        }
        bump_slot_mutation(Arc::as_ptr(&self.texture) as usize);
        framebuffer::invalidate_completeness();
        Ok(())
    }

    /// A shader changes texels in this memory. Whoever samples it sees that, but
    /// copies that the CPU has are no longer right.
    fn forget_copies(&self) {
        let mut forgotten = false;
        for slot in &self.images {
            let mut image = lock(slot);
            if !image.copies.is_empty() {
                image.touch();
                bump_slot_mutation(Arc::as_ptr(slot) as usize);
                forgotten = true;
            }
        }
        if forgotten {
            bump_slot_mutation(Arc::as_ptr(&self.texture) as usize);
        }
    }
}

/// Fill the plane of a new level with what the old one has.
fn fill(device: &Device, old: &Level, to: &Plane) -> Result<()> {
    match &old.source {
        // New memory has zeros.
        Source::Owned(pixels) if !pixels.written => Ok(()),
        Source::Owned(_) => copy::seed(device, old, to),
        Source::Rendered(from) => {
            let from = from.local(device)?.linear_view()?;
            framebuffer::copy_bits(device, &from, to)
        }
        Source::External(_) | Source::Blocks(_) => Err(INVALID_OPERATION),
    }
}

/// Put the images of a texture that passes draw into again and again where draws can
/// read them. All passes have to be complete. Textures that cannot move stay as they
/// are, and so do those of which the current framebuffer has an image.
pub(in crate::gl) fn share(c: &Binding, texture: &Slot) -> Result<()> {
    let whole = Whole::new(texture);
    for image in &whole.images {
        if framebuffer::draws_to(c, image, None)? {
            return Ok(());
        }
    }
    match &c.frames.device {
        Some(device) if whole.is_movable() => whole.move_together(c, device),
        _ => Ok(()),
    }
}

/// The part of a buffer whose texels a shader has as an image. None if there is nothing
/// that it can use.
pub(in crate::gl) fn in_buffer(c: &Binding, image: &Image) -> Option<buffer::Part> {
    let unit = c.textures.image(image.binding).ok()?;
    let texture = lock(unit.slot.as_ref()?);
    texture.buffer.as_ref()?.part(image.format.bytes() as usize)
}

/// What a shader finds in the unit of an image, before a dispatch that does not
/// run beside a recorded pass. None if there is nothing that it can use.
pub(in crate::gl) fn find(
    c: &mut Binding,
    device: &Device,
    image: &Image,
) -> Result<Option<Texels>> {
    let unit = c.textures.image(image.binding)?.clone();
    let Some(slot) = unit.slot else {
        return Ok(None);
    };
    let level = unit.level as usize;
    let (window, layers) = {
        let texture = lock(&slot);
        if !texture.immutable || texture.buffer.is_some() || texture.samples.is_some() {
            return Ok(None);
        }
        let count = match (&texture.images, texture.target) {
            (None, _) => None,
            (Some(_), TEXTURE_CUBE_MAP) => Some(6),
            (Some(_), _) => Some(texture.depth(level)),
        };
        (texture.window(), count)
    };
    if !(window.0..=window.1).contains(&level) {
        return Ok(None);
    }
    // The images of this level that the shader sees.
    let seen = match layers {
        None => 0..1,
        Some(count) if !unit.layered => {
            let layer = unit.layer as usize;
            layer..(layer + 1).min(count)
        }
        Some(count) if image.shape == ImageShape::Flat => 0..count.min(1),
        Some(count) => 0..count,
    };
    if seen.is_empty() {
        return Ok(None);
    }
    let whole = Whole::new(&slot);
    let same_size = |level: &Arc<Level>| {
        accessible(level.internal) == Some(image.format.bytes())
            && matches!(level.source, Source::Owned(_) | Source::Rendered(_))
            && !level.size.contains(&0)
    };
    if !lock(&whole.images[seen.start])
        .at(level)
        .is_some_and(same_size)
    {
        return Ok(None);
    }
    let known = whole.memory(device).filter(|memory| {
        let res = memory.mapping().reservation;
        !image.changed || !vertex::handoff::is_recorded(c, res)
    });
    if known.is_none() {
        // Passes that draw into the images are submitted, but may still run.
        vertex::handoff::join(c)?;
        whole.move_together(c, device)?;
    } else if image.changed {
        whole.forget_copies();
    }
    let place = |image: usize| {
        let texture = lock(&whole.images[image]);
        match &texture.at(level)?.source {
            Source::Rendered(plane) => Some(plane.clone()),
            _ => None,
        }
    };
    let first = place(seen.start).ok_or(INVALID_OPERATION)?;
    if first.buffer.image_failed() {
        return Err(INVALID_OPERATION);
    }
    let layer = match seen.len() {
        1 => 0,
        _ => place(seen.start + 1).ok_or(INVALID_OPERATION)?.offset - first.offset,
    };
    Ok(Some(Texels {
        first: LinearMip {
            offset: first.offset,
            row_pitch: first.stride,
        },
        size: first.size,
        layers: seen.len() as u32,
        layer,
        buffer: first.buffer,
    }))
}

#[cfg(test)]
#[test]
fn images_take_formats_with_texels_of_four_eight_or_sixteen_bytes() {
    for (internal, bytes) in [
        (RGBA8, 4),
        (SRGB8_ALPHA8, 4),
        (RGB10_A2, 4),
        (R11F_G11F_B10F, 4),
        (RGB9_E5, 4),
        (R32F, 4),
        (R32UI, 4),
        (RG16F, 4),
        (RGBA16F, 8),
        (RG32F, 8),
        (RGBA32F, 16),
        (0x8d70, 16),
    ] {
        assert_eq!(accessible(internal), Some(bytes), "{internal:#x}");
    }
    // Shaders name no format with smaller texels.
    for (internal, bytes) in [(R16F, 2), (0x8231, 1), (0x8237, 2)] {
        assert_eq!(accessible(internal), Some(bytes), "{internal:#x}");
    }
    for internal in [R8, RG8, RGB8, RGB565, RGB16F, RGB8_SNORM, RGB32F, DEPTH24] {
        assert_eq!(accessible(internal), None, "{internal:#x}");
    }
}
