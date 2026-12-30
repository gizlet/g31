//! Textures of several images: arrays, cubes and volumes. One allocation has
//! the descriptors, the table of all surfaces and the texels. Views with other
//! samplers have descriptors of their own and share the table.
use super::*;
use g31_bifrost::texture::{HEAD_BYTES, Layered, Layers, SURFACE_BYTES};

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
            TextureSource::Images(_, images) => Some(images),
            _ => None,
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
    /// Where the texels are, and the table in front of them.
    fn storage(self) -> Mapping {
        self.separate_storage().unwrap_or(self.mapping)
    }

    /// The descriptors of the texture and its sampler.
    pub(super) fn images_head(
        self,
        images: Images,
        features: [u64; 4],
    ) -> io::Result<[u8; TEXTURE_BYTES]> {
        let plan = Plan::new(images, self.size, self.levels.into())?;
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
        let table = self.storage().gpu_va + HEAD_BYTES as u64;
        let head = self
            .layered(images)
            .encode(table, self.sampler, params, features)
            .map_err(io::Error::other)?;
        let mut out = [0; TEXTURE_BYTES];
        out[..HEAD_BYTES].copy_from_slice(&head);
        Ok(out)
    }

    /// Entry `i` of the table, for checks of a whole draw.
    pub(super) fn images_entry(self, images: Images, i: usize) -> io::Result<[u8; SURFACE_BYTES]> {
        let plan = Plan::new(images, self.size, self.levels.into())?;
        let (mip, surface) = plan.surface(self.storage().gpu_va, i);
        let layered = self.layered(images);
        layered.entry(mip, &surface).map_err(io::Error::other)
    }

    /// The table in front of the texels.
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

impl Device {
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
        Ok(SampledImage {
            second: None,
            buffer,
            source: None,
            info,
            attachment_load: false,
        })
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
