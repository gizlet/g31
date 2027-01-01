//! Textures of several images: arrays, cubes and volumes. The table with the
//! entries of all surfaces can be anywhere, so that many samplers share it.
use super::*;

/// Layers of an array.
pub const MAX_LAYERS: u16 = 2048;
/// Slices of a volume.
pub const MAX_SLICES: u16 = 2048;

/// What the images of a texture are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layers {
    /// So many pictures.
    Array(u16),
    /// The six sides of a cube, in the order of OpenGL and Vulkan.
    Cube,
    /// So many cubes, one after the other.
    Cubes(u16),
    /// So many slices of a volume on its first level. Each other level has half
    /// as many as the one before.
    Volume(u16),
}

impl Layers {
    /// Surfaces of each level. All slices of a volume are in one.
    pub fn surfaces(self) -> usize {
        match self {
            Self::Array(n) => n.into(),
            Self::Cube => 6,
            Self::Cubes(n) => 6 * usize::from(n),
            Self::Volume(_) => 1,
        }
    }
    /// Slices that follow each other in a surface of this level.
    pub fn slices(self, level: usize) -> u32 {
        match self {
            Self::Volume(n) => (u32::from(n) >> level).max(1),
            _ => 1,
        }
    }
}

/// A texture of several images with the same size, format and levels.
#[derive(Clone, Copy, Debug)]
pub struct Layered {
    pub size: [u32; 2],
    pub format: Format,
    pub srgb: bool,
    pub layers: Layers,
    pub levels: u8,
    /// Whether the texels are in tiles of 16x16, or in rows.
    pub tiled: bool,
}

impl Layered {
    /// Entries of the table: all levels of the first image, then those of the
    /// next one.
    pub fn surfaces(&self) -> usize {
        self.layers.surfaces() * usize::from(self.levels)
    }

    /// The descriptors of the texture and its sampler, with the table at this
    /// address.
    pub fn encode(
        &self,
        table: u64,
        sampler: Sampler,
        params: SamplerParams,
        features: [u64; 4],
    ) -> Result<[u8; HEAD_BYTES], Error> {
        let square = self.size[0] == self.size[1];
        let (dimension, array, depth, valid) = match self.layers {
            Layers::Array(n) => (2, n, 1, (1..=MAX_LAYERS).contains(&n)),
            Layers::Cube => (0, 1, 1, square),
            Layers::Cubes(n) => (0, n, 1, square && (1..=MAX_LAYERS / 6).contains(&n)),
            Layers::Volume(n) => (3, 1, n, (1..=MAX_SLICES).contains(&n)),
        };
        if !valid {
            return Err(Error::InvalidExtent);
        }
        end(table, (SURFACE_BYTES * self.surfaces()) as u64, 16)?;
        if dimension == 3
            && (self.tiled || self.format.is_depth() || matches!(self.format, Format::Block(_)))
        {
            return Err(Error::InvalidTarget);
        }
        let head = Head {
            size: self.size,
            format: self.format,
            srgb: self.srgb,
            compressed: false,
            dimension,
            array: array.into(),
            depth: depth.into(),
            levels: self.levels.into(),
            layout: if self.tiled { 1 } else { 2 },
            table,
        };
        head.encode(sampler, params, features, params.swizzle)
    }

    /// The entry of one level of an image.
    pub fn entry(&self, level: usize, surface: &Surface) -> Result<[u8; SURFACE_BYTES], Error> {
        let slices = self.layers.slices(level);
        let (entry, layout, _) = super::surface(self.size, self.format, level, slices, surface)?;
        if (layout == 1) != self.tiled || level >= usize::from(self.levels) {
            return Err(Error::InvalidTarget);
        }
        Ok(entry)
    }
}
