//! Lookups in the stencil of a texture that has both depth and stencil. The GPU
//! reads the words of such texels as integers.
use super::*;
use g31_linux::TextureFormat;

/// The format of a texture with nothing but such numbers.
pub(super) const TEXELS: u32 = 0x8232;

fn rendered(level: &Level) -> Option<&Plane> {
    match &level.source {
        Source::Rendered(plane) if plane.samples == 0 => Some(plane),
        _ => None,
    }
}

/// Whether passes have written all levels in one piece of memory.
pub(super) fn in_one_buffer(levels: &[Arc<Level>]) -> bool {
    let mut memory = levels.iter().map(|level| {
        let plane = rendered(level)?;
        Some(plane.buffer.mapping().reservation)
    });
    let first = memory.next().flatten();
    first.is_some() && memory.all(|other| other == first)
}

impl Texture {
    /// Whether a lookup in this level finds the stencil.
    pub(super) fn shows_stencil(&self, level: &Level) -> bool {
        self.params.stencil && matches!(level.internal, DEPTH_STENCIL | D24S8 | D32FS8)
    }
}

impl SampleInner {
    /// How memory has the depths of the texture, which are the only thing that a
    /// caller asks about.
    pub(super) fn depths(&self) -> Depths {
        Depths::of(self.level.internal).unwrap_or(Depths::Packed)
    }

    /// How the GPU reads what a lookup finds in a level with depths.
    pub(super) fn depth_format(&self) -> TextureFormat {
        self.depths().texture(self.stencil)
    }

    /// The levels where passes have left them. A single one can be compressed.
    pub(super) fn rendered_stencil(
        &self,
        device: &Device,
        levels: &[Arc<Level>],
    ) -> std::io::Result<SampledImage> {
        let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
        let base = rendered(&self.level).ok_or_else(invalid)?;
        if levels.len() == 1 {
            let format = g31_linux::raw_fourcc(match self.depths() {
                Depths::FloatStencil => g31_linux::RawFormat::Rg32Uint,
                Depths::Packed | Depths::Float => g31_linux::RawFormat::Rgba8Uint,
            });
            let view = device.sample_linear_with_sampler(
                &base.buffer,
                base.offset,
                self.level.size,
                base.stride,
                format,
                self.sampler,
            )?;
            return device.resample(&view, self.sampler, self.params);
        }
        let mut places = Vec::with_capacity(levels.len());
        for level in levels {
            let plane = rendered(level).ok_or_else(invalid)?;
            places.push(g31_linux::LinearMip {
                offset: plane.offset,
                row_pitch: plane.stride,
            });
        }
        device.sample_mips(
            &base.buffer,
            self.level.size,
            &places,
            self.depth_format(),
            false,
            self.sampler,
            self.params,
        )
    }
}
