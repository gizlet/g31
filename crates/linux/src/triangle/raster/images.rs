//! Textures of several images: arrays, cubes and volumes. One allocation has
//! the descriptors, the table of all surfaces and the texels. Views with other
//! samplers have descriptors of their own and share the table.
use super::*;
use g31_bifrost::{
    raster::TargetFormat,
    texture::{HEAD_BYTES, Layered, Layers, SURFACE_BYTES},
};
use std::sync::{Arc, atomic::AtomicUsize};

/// How the texels of an upload are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texels {
    /// In rows, as they are.
    Rows(Format),
    /// In tiles, converted from RGBA8.
    Tiles(Packing),
}

impl Texels {
    pub(super) fn format(self) -> Format {
        match self {
            Self::Rows(format) => format,
            Self::Tiles(packing) => packing.format,
        }
    }
    /// The parts of one image, or of one slice, in memory.
    fn level(self, size: [u32; 2], mip: usize) -> io::Result<upload::Level> {
        match self {
            Self::Rows(format) => upload::layout(size, mip, format),
            Self::Tiles(packing) => utiled::level(size, mip, packing),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::triangle) struct Images {
    pub layers: Layers,
    pub texels: Texels,
}

/// Where somebody else has put the images of a texture, all in rows: the levels
/// of the first one, and how far it is to the next one. The slices of a volume
/// follow each other without gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub levels: [LinearMip; MAX_MIPS],
    pub image: u32,
}

impl Images {
    /// Whether what is stored has room for the border of the sampler.
    pub(super) fn serves(self, sampler: Sampler) -> bool {
        match self.texels {
            Texels::Rows(_) => true,
            Texels::Tiles(packing) => packing.serves(sampler),
        }
    }
}

/// Where everything is in the allocation.
pub(super) struct Plan {
    images: Images,
    count: usize,
    /// The levels of one image, and where they start in it.
    levels: [(u32, upload::Level); MAX_MIPS],
    /// The first texel, and the bytes of each image.
    pub first: u32,
    image: u32,
    pub bytes: u32,
}

impl Plan {
    pub fn new(images: Images, size: [u32; 2], count: usize) -> io::Result<Self> {
        if !(1..=MAX_MIPS).contains(&count) {
            return Err(invalid("invalid mip count of a layered texture"));
        }
        let large = || invalid("a layered texture exceeds the allocation limit");
        let mut levels = [Default::default(); MAX_MIPS];
        let mut image = 0u32;
        for (mip, place) in levels[..count].iter_mut().enumerate() {
            let level = images.texels.level(size, mip)?;
            *place = (image, level);
            image = level
                .bytes
                .checked_mul(images.layers.slices(mip))
                .and_then(|bytes| bytes.checked_add(image))
                .ok_or_else(large)?;
        }
        let surfaces = images.layers.surfaces();
        let first = (HEAD_BYTES + SURFACE_BYTES * count * surfaces).next_multiple_of(64) as u32;
        let bytes = image
            .checked_mul(surfaces as u32)
            .and_then(|bytes| bytes.checked_add(first))
            .and_then(|bytes| {
                bytes.checked_add(upload::behind(&levels[count - 1].1, images.texels.format()))
            })
            .ok_or_else(large)?;
        Ok(Self {
            images,
            count,
            levels,
            first,
            image,
            bytes,
        })
    }

    /// The same for images that somebody else has put there. `bytes` goes up to
    /// the end of the last one.
    fn placed(
        images: Images,
        size: [u32; 2],
        count: usize,
        placement: &Placement,
    ) -> io::Result<Self> {
        if !(1..=MAX_MIPS).contains(&count) {
            return Err(invalid("invalid mip count of a layered texture"));
        }
        let format = images.texels.format();
        let mut levels = [Default::default(); MAX_MIPS];
        let mut bytes = 0u32;
        for (mip, place) in levels[..count].iter_mut().enumerate() {
            let rows = upload::layout(size, mip, format)?;
            let external = placement.levels[mip];
            let slice = external.range(size, mip, format)?;
            let level = upload::Level {
                pitch: external.row_pitch,
                bytes: (slice.end - slice.start) as u32,
                ..rows
            };
            let others = images.layers.surfaces() as u32 - 1;
            let end = others
                .checked_mul(placement.image)
                .and_then(|at| at.checked_add(external.offset))
                .zip(level.bytes.checked_mul(images.layers.slices(mip)))
                .and_then(|(start, bytes)| start.checked_add(bytes));
            bytes = bytes.max(end.ok_or_else(|| invalid("images beyond their memory"))?);
            *place = (external.offset, level);
        }
        if !placement.image.is_multiple_of(64) {
            return Err(invalid("invalid distance of images"));
        }
        Ok(Self {
            images,
            count,
            levels,
            first: 0,
            image: placement.image,
            bytes,
        })
    }

    /// Where a surface starts, and what it consists of.
    fn place(&self, image: usize, mip: usize) -> (u32, &upload::Level) {
        let (at, level) = &self.levels[mip];
        (self.first + image as u32 * self.image + at, level)
    }

    /// The surface with this number in the table, for an allocation at `gpu`.
    fn surface(&self, gpu: u64, i: usize) -> (usize, Surface) {
        let mip = i % self.count;
        let (at, level) = self.place(i / self.count, mip);
        let pitch = level.pitch;
        let surface = Surface {
            gpu: gpu + u64::from(at),
            bytes: u64::from(level.bytes) * u64::from(self.images.layers.slices(mip)),
            layout: match self.images.texels {
                Texels::Rows(_) => Layout::Linear { pitch },
                Texels::Tiles(_) => Layout::UTiled { pitch },
            },
        };
        (mip, surface)
    }
}

impl TextureInfo {
    pub(super) fn images(self) -> Option<Images> {
        match self.source {
            TextureSource::Images(_, images)
            | TextureSource::Rows(_, images)
            | TextureSource::Placed(_, images, _) => Some(images),
            _ => None,
        }
    }
    fn plan(self, images: Images) -> io::Result<Plan> {
        let count = self.levels.into();
        match self.source {
            TextureSource::Placed(_, _, placement) => {
                Plan::placed(images, self.size, count, &placement)
            }
            _ => Plan::new(images, self.size, count),
        }
    }
    fn layered(self, images: Images) -> Layered {
        Layered {
            size: self.size,
            format: images.texels.format(),
            srgb: self.srgb,
            layers: images.layers,
            levels: self.levels,
            tiled: matches!(images.texels, Texels::Tiles(_)),
        }
    }
    /// Where the texels are.
    fn storage(self) -> Mapping {
        self.separate_storage().unwrap_or(self.mapping)
    }
    /// The address of the table of surfaces: in front of the texels, or behind
    /// the descriptors if nobody has left room for it there.
    fn table_address(self) -> u64 {
        let home = match self.source {
            TextureSource::Placed(..) => self.mapping,
            _ => self.storage(),
        };
        home.gpu_va + HEAD_BYTES as u64
    }
    /// The surface `i` of images that somebody else has put into memory.
    pub(super) fn placed_surface(self, i: usize) -> Option<LinearMip> {
        let TextureSource::Placed(_, images, _) = self.source else {
            return None;
        };
        let plan = self.plan(images).ok()?;
        let count = usize::from(self.levels);
        let (offset, level) = (i < self.surfaces()).then(|| plan.place(i / count, i % count))?;
        Some(LinearMip {
            offset,
            row_pitch: level.pitch,
        })
    }

    /// The descriptors of the texture and its sampler.
    pub(super) fn images_head(
        self,
        images: Images,
        features: [u64; 4],
    ) -> io::Result<[u8; TEXTURE_BYTES]> {
        let plan = self.plan(images)?;
        if self.storage().size < u64::from(plan.bytes) {
            return Err(invalid("incomplete storage of a layered texture"));
        }
        if !images.serves(self.sampler) {
            return Err(invalid("no room for the color of the border"));
        }
        let params = match images.texels {
            Texels::Tiles(packing) => packing.view(self.params),
            Texels::Rows(_) => self.params,
        };
        let head = self
            .layered(images)
            .encode(self.table_address(), self.sampler, params, features)
            .map_err(io::Error::other)?;
        let mut out = [0; TEXTURE_BYTES];
        out[..HEAD_BYTES].copy_from_slice(&head);
        Ok(out)
    }

    /// Entry `i` of the table, for checks of a whole draw.
    pub(super) fn images_entry(self, images: Images, i: usize) -> io::Result<[u8; SURFACE_BYTES]> {
        let (mip, surface) = self.plan(images)?.surface(self.storage().gpu_va, i);
        let layered = self.layered(images);
        layered.entry(mip, &surface).map_err(io::Error::other)
    }

    /// All of the table.
    pub(super) fn surface_table(self, images: Images) -> io::Result<Vec<u8>> {
        self.table(&self.plan(images)?)
    }

    /// The table of surfaces.
    fn table(self, plan: &Plan) -> io::Result<Vec<u8>> {
        let layered = self.layered(plan.images);
        let gpu = self.storage().gpu_va;
        let mut table = Vec::with_capacity(SURFACE_BYTES * layered.surfaces());
        for i in 0..layered.surfaces() {
            let (mip, surface) = plan.surface(gpu, i);
            let entry = layered.entry(mip, &surface).map_err(io::Error::other)?;
            table.extend_from_slice(&entry);
        }
        Ok(table)
    }
}

/// Where the images of a texture are that passes and compute shaders write. Each
/// of them has its texels in rows.
pub struct ImagePlaces(Plan);

impl ImagePlaces {
    pub fn new(
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        format: TargetFormat,
    ) -> io::Result<Self> {
        let texels = Texels::Rows(format.texture().0);
        Plan::new(Images { layers, texels }, size, levels).map(Self)
    }

    /// A level of an image, or of a slice of a volume.
    pub fn at(&self, image: usize, level: usize) -> LinearMip {
        let (offset, row_pitch) = match self.0.images.layers {
            Layers::Volume(_) => {
                let (first, slice) = self.0.place(0, level);
                (first + image as u32 * slice.bytes, slice.pitch)
            }
            _ => {
                let (offset, level) = self.0.place(image, level);
                (offset, level.pitch)
            }
        };
        LinearMip { offset, row_pitch }
    }
}

impl Device {
    /// Memory for the images of a texture that passes and compute shaders write,
    /// with zeros in all texels. `sample_images` makes views of it for draws.
    pub fn allocate_images(
        &self,
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        format: TargetFormat,
        budget: &Arc<AtomicUsize>,
        limit: usize,
    ) -> io::Result<(Buffer, ImagePlaces)> {
        let places = ImagePlaces::new(size, layers, levels, format)?;
        let bytes = places.0.bytes;
        let charge = crate::TextureCharge::reserve(budget, limit, bytes, self.info().page_size)?;
        let mut buffer = self.allocate(bytes, MemoryKind::Data)?;
        buffer.set_target_format(format);
        buffer.charge_texture(&charge, None)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels as u8,
            clamped: true,
            srgb: format.texture().1,
            sampler: Sampler::NEAREST,
            params: SamplerParams::default(),
            source: TextureSource::Images(None, places.0.images),
        };
        buffer.write(HEAD_BYTES as u64, &info.table(&places.0)?)?;
        Ok((buffer, places))
    }

    /// All images in memory from `allocate_images`, without a copy.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_images(
        &self,
        source: &Buffer,
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        format: TargetFormat,
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        if source.file_id() != self.id() || !source.transfer_data() {
            return Err(invalid("images in memory of somebody else"));
        }
        let (format, srgb) = format.texture();
        upload::available(self.info(), format, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        let texels = Texels::Rows(format);
        let buffer = self.allocate_unzeroed(TEXTURE_BYTES as u32)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: u8::try_from(levels).map_err(io::Error::other)?,
            clamped: true,
            srgb,
            sampler,
            params,
            source: TextureSource::Rows(source.mapping(), Images { layers, texels }),
        };
        let head = info.descriptor_with_features(self.info().texture_features)?;
        buffer.write(0, &head)?;
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: Some(source.clone()),
            info,
            attachment_load: false,
        }))
    }

    /// Images that somebody else has put into `source`, without a copy. This only
    /// makes descriptors and the table of their surfaces.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_placed(
        &self,
        source: &Buffer,
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        placement: &Placement,
        (format, srgb): (Format, bool),
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        if source.file_id() != self.id() || !source.transfer_data() {
            return Err(invalid("images in memory of somebody else"));
        }
        upload::available(self.info(), format, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        let texels = Texels::Rows(format);
        let source_of =
            TextureSource::Placed(source.mapping(), Images { layers, texels }, *placement);
        let info = TextureInfo {
            mapping: source.mapping(),
            size,
            levels: u8::try_from(levels).map_err(io::Error::other)?,
            clamped: true,
            srgb,
            sampler,
            params,
            source: source_of,
        };
        self.view_of(info, source.clone(), false)
    }

    /// Descriptors for texels in `source`, with the table of surfaces if it is
    /// not there.
    pub(super) fn view_of(
        &self,
        info: TextureInfo,
        source: Buffer,
        attachment_load: bool,
    ) -> io::Result<SampledImage> {
        let own_table = match info.source {
            TextureSource::Placed(_, images, _) => Some(images),
            _ => None,
        };
        let bytes = match own_table {
            Some(_) => HEAD_BYTES + SURFACE_BYTES * info.surfaces(),
            None => TEXTURE_BYTES,
        };
        let buffer = self.allocate_unzeroed(bytes.max(TEXTURE_BYTES) as u32)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            ..info
        };
        info.check_owner(self.id(), buffer.mapping(), Some(source.mapping()))?;
        let head = info.descriptor_with_features(self.info().texture_features)?;
        match own_table {
            Some(images) => {
                let mut all = head[..HEAD_BYTES].to_vec();
                all.extend(info.surface_table(images)?);
                buffer.write(0, &all)?;
            }
            None => buffer.write(0, &head)?,
        }
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: Some(source),
            info,
            attachment_load,
        }))
    }

    /// Bytes that `upload_images` allocates.
    pub fn image_bytes(
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        texels: Texels,
    ) -> io::Result<u32> {
        Ok(Plan::new(Images { layers, texels }, size, levels)?.bytes)
    }

    /// Upload a texture of several images. `source` has the rows of a level of
    /// an image, or of a slice of a volume, without gaps: its first argument is
    /// the image or slice, the second one the level.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_images<'a>(
        &self,
        size: [u32; 2],
        layers: Layers,
        levels: usize,
        texels: Texels,
        source: impl Fn(usize, usize) -> io::Result<&'a [u8]>,
        sampler: Sampler,
        params: SamplerParams,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        upload::available(self.info(), texels.format(), srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        let images = Images { layers, texels };
        let plan = Plan::new(images, size, levels)?;
        // Nobody reads what lies between the levels or beyond their edges.
        let mut buffer = self.allocate_unzeroed(plan.bytes)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels as u8,
            clamped: true,
            srgb,
            sampler,
            params,
            source: TextureSource::Images(None, images),
        };
        let head = info.descriptor_with_features(self.info().texture_features)?;
        let table = info.table(&plan)?;
        let mut written = Ok(());
        buffer.initialize_data(plan.bytes, |out| {
            out[..HEAD_BYTES].copy_from_slice(&head[..HEAD_BYTES]);
            out[HEAD_BYTES..][..table.len()].copy_from_slice(&table);
            written = plan.write(size, &source, out);
        })?;
        written?;
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: None,
            info,
            attachment_load: false,
        }))
    }
}

impl Plan {
    fn write<'a>(
        &self,
        size: [u32; 2],
        source: &impl Fn(usize, usize) -> io::Result<&'a [u8]>,
        out: &mut [u8],
    ) -> io::Result<()> {
        let layers = self.images.layers;
        for image in 0..layers.surfaces() {
            for mip in 0..self.count {
                let (at, level) = self.place(image, mip);
                let slices = out[at as usize..].chunks_exact_mut(level.bytes as usize);
                for (slice, pixels) in slices.take(layers.slices(mip) as usize).enumerate() {
                    // A volume has one surface, and the others one slice.
                    let texels = source(image + slice, mip)?;
                    self.write_level(size, mip, level, texels, pixels)?;
                }
            }
        }
        Ok(())
    }

    fn write_level(
        &self,
        size: [u32; 2],
        mip: usize,
        level: &upload::Level,
        texels: &[u8],
        pixels: &mut [u8],
    ) -> io::Result<()> {
        let width = (size[0] >> mip).max(1) as usize;
        let row = match self.images.texels {
            Texels::Rows(_) => level.row as usize,
            Texels::Tiles(_) => 4 * width,
        };
        if texels.len() != row * level.rows as usize {
            return Err(invalid("expected the rows of an image without gaps"));
        }
        if let Texels::Tiles(packing) = self.images.texels {
            let tiles = utiled::all_tiles(level, packing);
            return utiled::pack_tiles(level, texels, width, tiles, pixels, packing);
        }
        let rows = pixels.chunks_exact_mut(level.pitch as usize);
        for (to, from) in rows.zip(texels.chunks_exact(row)) {
            to[..row].copy_from_slice(from);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
