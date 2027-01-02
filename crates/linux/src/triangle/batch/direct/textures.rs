//! Tables with the textures and with the samplers that shaders look into.
use super::*;
use crate::triangle::TextureTable;
use raster::tables::DESCRIPTOR;

/// Whether a program can look into these images, where this encoder puts their
/// tables.
pub(super) fn fit(program: &Program, texture: Option<&SampledImage>) -> bool {
    let views = texture.map_or(0, |t| t.view_count());
    if texture.is_some() != program.needs_sampled_image()
        || !pair::matches_views(program, views)
        || views > MAX_TEXTURES
    {
        return false;
    }
    // Only the driver itself reads depth and stencil at once.
    texture.is_none_or(|image| {
        let depth_pair = image.info.plane().is_some_and(|p| p.depth_pair);
        depth_pair == program.restores_depth()
            && image.info.texels().is_none()
            && (views == 1
                || image
                    .views()
                    .all(|v| pair::ordinary(v.info) && !v.attachment_load))
    })
}

/// Look at an image and at those behind it. Returns how much room `place`
/// needs for them.
pub(super) fn room(device: &Device, image: &SampledImage) -> io::Result<usize> {
    let (mut views, mut surfaces, mut stays) = (0, 0, false);
    for view in image.views() {
        let tables = view.tables(device)?;
        views += 1;
        surfaces += tables.room();
        stays |= !tables.can_move();
    }
    Ok(match views {
        1 if stays => 0,
        _ => (2 * DESCRIPTOR * views).next_multiple_of(64) + surfaces + 64,
    })
}

/// Addresses of the textures and of the samplers of an image that `room` has
/// looked at, for a draw with this program.
pub(super) fn place(
    image: &SampledImage,
    program: Option<&Program>,
    memory: &mut Memory<'_>,
) -> io::Result<[u64; 2]> {
    let views = image.view_count();
    if views == 1 && !image.known_tables()?.can_move() {
        // The view has just such tables itself.
        let pair = image.info.plane().is_some_and(|p| p.depth_pair);
        let table = TextureTable::new(pair, program);
        return Ok(table.addresses(image.info.mapping.gpu_va));
    }
    let bytes = DESCRIPTOR * views;
    let table = memory.leave(2 * bytes, 64);
    for (i, view) in image.views().enumerate() {
        let tables = view.known_tables()?;
        let (surfaces, address) = memory.fill(tables.room(), 64);
        let descriptors = tables.place(surfaces, address);
        for (part, descriptor) in descriptors.iter().enumerate() {
            let to = table.from(part * bytes + i * DESCRIPTOR, DESCRIPTOR);
            // SAFETY: the memory is borrowed here.
            unsafe { to.write(descriptor) };
        }
    }
    Ok([table.gpu, table.gpu + bytes as u64])
}

/// All memory besides that of the tables which lookups in these images read.
pub(super) fn buffers<'a>(
    images: impl Iterator<Item = &'a SampledImage>,
) -> io::Result<Vec<Buffer>> {
    let mut buffers: Vec<Buffer> = Vec::new();
    for view in images.flat_map(SampledImage::views) {
        if !view.known_tables()?.can_move() {
            buffers.push(view.buffer.clone());
        }
        buffers.extend(view.source.clone());
    }
    Ok(unique(buffers))
}

/// Where the shaders of a draw find their textures.
#[derive(Clone, Copy, Default)]
pub(super) struct Found {
    /// The addresses of the textures and of the samplers.
    pub tables: [u64; 2],
    /// How many there are, as the states of shaders have it.
    pub counts: u32,
}

/// An image that draws of the pass read.
struct Known<'a> {
    image: &'a SampledImage,
    /// The last program that the image was found to fit.
    program: &'a Program,
    found: Found,
}

/// References to images that a pass finds at once.
const SEEN: usize = 64;

/// The images of a pass.
#[derive(Default)]
pub(super) struct Tables<'a> {
    all: Vec<Known<'a>>,
    /// Numbers of images plus one, by the hash of their addresses.
    seen: Vec<u16>,
}

impl<'a> Tables<'a> {
    fn place_of(&mut self, image: &SampledImage) -> &mut u16 {
        if self.seen.is_empty() {
            self.seen.resize(SEEN, 0);
        }
        let hash = (image.address() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
        &mut self.seen[hash as usize % SEEN]
    }

    fn find(&mut self, image: &SampledImage) -> Option<&mut Known<'a>> {
        /// Others than those that `seen` has.
        const FEW: usize = 8;
        let address = image.address();
        let views = || image.views().map(SampledImage::descriptor_generation);
        let same = |known: &Known<'_>| {
            known.image.address() == address
                // Several ones can be put together again for each draw.
                || image.second.is_some()
                    && known.image.views().map(SampledImage::descriptor_generation).eq(views())
        };
        let number = usize::from(*self.place_of(image)).checked_sub(1);
        let number = match number.filter(|&i| same(&self.all[i])) {
            Some(number) => number,
            None => {
                let last = self.all.iter().enumerate().rev().take(FEW);
                let (number, _) = last.into_iter().find(|(_, known)| same(known))?;
                *self.place_of(image) = number as u16 + 1;
                number
            }
        };
        self.all.get_mut(number)
    }

    fn add(&mut self, known: Known<'a>) -> io::Result<()> {
        let number = u16::try_from(self.all.len() + 1).map_err(io::Error::other)?;
        *self.place_of(known.image) = number;
        self.all.push(known);
        Ok(())
    }

    /// The buffers of all textures, and the images that passes can write. The
    /// write lease of the pass covers what it samples from its own images, such
    /// as another level of its target.
    pub fn buffers<'b>(
        &'b self,
        written: &[&Buffer],
    ) -> io::Result<(Vec<Buffer>, Vec<&'b Buffer>)> {
        let mut buffers = Vec::with_capacity(2 * self.all.len());
        let mut sources = Vec::with_capacity(self.all.len());
        for view in self.all.iter().flat_map(|known| known.image.views()) {
            if !view.known_tables()?.can_move() {
                buffers.push(view.buffer.clone());
            }
            if let Some(source) = &view.source {
                let shared = view.sampled_plane().is_some();
                sources.push((source.handle(), !shared, source));
            }
        }
        sources.sort_unstable_by_key(|&(handle, own, _)| (handle, own));
        sources.dedup_by_key(|&mut (handle, ..)| handle);
        let mut planes: Vec<&Buffer> = Vec::with_capacity(sources.len());
        for &(_, own, source) in &sources {
            buffers.push(source.clone());
            let mut known = planes.iter().copied().chain(written.iter().copied());
            if !own && !known.any(|old| old.shares_image(source)) {
                planes.push(source);
            }
        }
        Ok((buffers, planes))
    }
}

impl<'a, S: Supply> Encoder<'a, S> {
    /// Where the shaders of a draw find these images. None if they cannot.
    pub(super) fn textures(
        &mut self,
        program: &'a Program,
        image: Option<&'a SampledImage>,
    ) -> io::Result<Option<Found>> {
        let Some(image) = image else {
            return Ok(fit(program, None).then(Found::default));
        };
        if let Some(known) = self.textures.find(image) {
            if !std::ptr::eq(known.program, program) {
                if !fit(program, Some(image)) {
                    return Ok(None);
                }
                known.program = program;
            }
            return Ok(Some(known.found));
        }
        if !fit(program, Some(image)) {
            return Ok(None);
        }
        let bytes = room(self.device, image)?;
        self.reserve(bytes)?;
        let counts = match program.restores_depth() {
            true => TextureTable::new(true, Some(program)).counts(),
            false => {
                let views = image.view_count() as u32;
                views << 16 | views
            }
        };
        let found = Found {
            tables: place(image, Some(program), &mut self.memory)?,
            counts,
        };
        self.textures.add(Known {
            image,
            program,
            found,
        })?;
        Ok(Some(found))
    }
}
