//! Immutable sampled resources and per-draw raster state. Upload a new
//! generation for updates. Both JS1 and JS0 retain the sampled storage.
use super::{Buffer, Device, Mapping, MemoryKind, Triangle, batch::BatchDraw, invalid, sampled};
use g31_bifrost::{
    ClearPass, Color, Depth, Layout, Samples, Surface, Target,
    raster::RasterState,
    texture::{Filter, Format, Sampler, TEXTURE_BYTES, Texture2D},
    triangle::{CONTEXT, StoreOrder},
};
use std::io;

#[derive(Clone, Debug)]
pub struct SampledImage {
    pub(super) buffer: Buffer,
    pub(super) info: TextureInfo,
}

#[derive(Debug, Clone, Copy)]
pub struct RasterDraw<'a> {
    pub draw: BatchDraw<'a>,
    pub state: RasterState,
    pub texture: Option<&'a SampledImage>,
}

#[derive(Debug, Clone, Copy)]
pub struct DepthStencil<'a> {
    pub buffer: &'a Buffer,
    pub stride: u32,
    pub clear_depth: f32,
    pub clear_stencil: u8,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DepthInfo {
    pub mapping: Mapping,
    pub stride: u32,
    pub depth: f32,
    pub stencil: u8,
}

impl DepthInfo {
    pub fn frame(
        self,
        draw: Triangle,
        order: StoreOrder,
        a: g31_bifrost::triangle::Addresses,
        out: &mut [u8],
    ) -> io::Result<()> {
        let color = Target {
            surface: Surface {
                gpu: a.target,
                bytes: u64::from(draw.stride) * u64::from(draw.size[1]),
                layout: Layout::Linear { pitch: draw.stride },
            },
            clear: match order {
                StoreOrder::Rgba => Color::Rgba8(draw.clear),
                StoreOrder::Bgra => Color::Bgra8(draw.clear),
            },
            resolve: false,
        };
        let depth = Surface {
            gpu: self.mapping.gpu_va,
            bytes: self.mapping.size,
            layout: Layout::Linear { pitch: self.stride },
        };
        let n = ClearPass {
            extent: draw.size,
            samples: Samples::One,
            colors: &[color],
            depth: Some((depth, Depth::D24S8(self.depth, self.stencil))),
        }
        .encode(a.fragment, out)
        .map_err(io::Error::other)?;
        if n != 576 {
            return Err(invalid("bad D24S8 frame length"));
        }
        out[120..128].copy_from_slice(&(a.geometry + CONTEXT as u64).to_le_bytes());
        Ok(())
    }
}

impl From<DepthStencil<'_>> for DepthInfo {
    fn from(v: DepthStencil<'_>) -> Self {
        Self {
            mapping: v.buffer.mapping(),
            stride: v.stride,
            depth: v.clear_depth,
            stencil: v.clear_stencil,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TextureInfo {
    pub mapping: Mapping,
    pub size: [u32; 2],
    pub linear: bool,
}
impl TextureInfo {
    pub fn probe(mapping: Mapping) -> Self {
        Self {
            mapping,
            size: [8, 8],
            linear: false,
        }
    }
    pub fn descriptor(self) -> io::Result<[u8; TEXTURE_BYTES]> {
        let gpu = self.mapping.gpu_va;
        let (pitch, bytes) = layout(self.size)?;
        if u64::from(bytes) > self.mapping.size {
            return Err(invalid("texture image out of range"));
        }
        let filter = if self.linear {
            Filter::Linear
        } else {
            Filter::Nearest
        };
        Texture2D {
            size: self.size,
            format: Format::Rgba8,
            srgb: false,
            mips: &[Surface {
                gpu: gpu
                    .checked_add(sampled::PIXELS as u64)
                    .ok_or(invalid("texture address overflow"))?,
                bytes: u64::from(bytes) - sampled::PIXELS as u64,
                layout: Layout::Linear { pitch },
            }],
        }
        .encode(
            gpu,
            Sampler {
                min: filter,
                mag: filter,
                ..Sampler::NEAREST
            },
        )
        .map_err(io::Error::other)
    }
}

fn layout([width, height]: [u32; 2]) -> io::Result<(u32, u32)> {
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err(invalid("invalid texture extent"));
    }
    let pitch = (width * 4).next_multiple_of(64);
    Ok((pitch, sampled::PIXELS as u32 + pitch * height))
}

fn upload_image(info: TextureInfo, src: &[u8]) -> io::Result<Vec<u8>> {
    let (pitch, size) = layout(info.size)?;
    let width = info.size[0] as usize * 4;
    if src.len() != width * info.size[1] as usize {
        return Err(invalid("expected tightly packed RGBA8 texture"));
    }
    let descriptor = info.descriptor()?;
    let mut data = Vec::new();
    data.try_reserve_exact(size as usize)
        .map_err(io::Error::other)?;
    data.resize(size as usize, 0);
    data[..TEXTURE_BYTES].copy_from_slice(&descriptor);
    for (row, source) in data[sampled::PIXELS..]
        .chunks_exact_mut(pitch as usize)
        .zip(src.chunks_exact(width))
    {
        row[..width].copy_from_slice(source);
    }
    Ok(data)
}

impl Device {
    /// Copy normalized RGBA8 into an immutable GPU snapshot. Clamp both
    /// axes to the edge. linear selects bilinear filtering, otherwise nearest.
    pub fn upload_rgba8(
        &self,
        size: [u32; 2],
        src: &[u8],
        linear: bool,
    ) -> io::Result<SampledImage> {
        let (_, bytes) = layout(size)?;
        if src.len() != size[0] as usize * size[1] as usize * 4 {
            return Err(invalid("invalid RGBA8 upload size"));
        }
        let buffer = self.allocate(bytes, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            linear,
        };
        buffer.write(0, &upload_image(info, src)?)?;
        Ok(SampledImage { buffer, info })
    }
}
