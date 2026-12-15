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
    pub(super) source: Option<Buffer>,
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
    pub sampler: Sampler,
    pub plane: Option<Plane>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    pub mapping: Mapping,
    pub offset: u32,
    pub stride: u32,
    pub format: Format,
}

fn fourcc(value: u32) -> io::Result<Format> {
    match &value.to_le_bytes() {
        b"AB24" => Ok(Format::Rgba8),
        b"XB24" => Ok(Format::Rgbx8),
        b"AR24" => Ok(Format::Bgra8),
        b"XR24" => Ok(Format::Bgrx8),
        _ => Err(invalid("unsupported linear texture FourCC")),
    }
}

fn clamp(linear: bool) -> Sampler {
    let filter = if linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    Sampler {
        min: filter,
        mag: filter,
        ..Sampler::NEAREST
    }
}
impl TextureInfo {
    pub fn probe(mapping: Mapping) -> Self {
        Self {
            mapping,
            size: [8, 8],
            sampler: Sampler::NEAREST,
            plane: None,
        }
    }
    pub fn descriptor(self) -> io::Result<[u8; TEXTURE_BYTES]> {
        let gpu = self.mapping.gpu_va;
        if self.sampler.mip.is_some() || self.mapping.size < TEXTURE_BYTES as u64 {
            return Err(invalid(
                "expected one texture level and a complete descriptor",
            ));
        }
        let (pitch, _) = layout(self.size)?;
        let plane = self.plane.unwrap_or(Plane {
            mapping: self.mapping,
            offset: sampled::PIXELS as u32,
            stride: pitch,
            format: Format::Rgba8,
        });
        let offset = u64::from(plane.offset);
        let bytes = plane
            .mapping
            .size
            .checked_sub(offset)
            .ok_or(invalid("offset past sampled plane"))?;
        Texture2D {
            size: self.size,
            format: plane.format,
            srgb: false,
            mips: &[Surface {
                gpu: plane
                    .mapping
                    .gpu_va
                    .checked_add(offset)
                    .ok_or(invalid("texture address overflow"))?,
                bytes,
                layout: Layout::Linear {
                    pitch: plane.stride,
                },
            }],
        }
        .encode(gpu, self.sampler)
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
        self.upload_rgba8_with_sampler(size, src, clamp(linear))
    }

    pub fn upload_rgba8_with_sampler(
        &self,
        size: [u32; 2],
        src: &[u8],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        let (_, bytes) = layout(size)?;
        if src.len() != size[0] as usize * size[1] as usize * 4 {
            return Err(invalid("invalid RGBA8 upload size"));
        }
        let buffer = self.allocate(bytes, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            sampler,
            plane: None,
        };
        buffer.write(0, &upload_image(info, src)?)?;
        Ok(SampledImage {
            buffer,
            source: None,
            info,
        })
    }

    /// Retain a linear color plane in this render file without mapping or
    /// copying its contents. Callers must supply the producer fence on draw
    /// and keep the image stable until the returned fence retires.
    pub fn sample_linear(
        &self,
        bo: &Buffer,
        offset: u32,
        size: [u32; 2],
        stride: u32,
        format: u32,
        linear: bool,
    ) -> io::Result<SampledImage> {
        self.sample_linear_with_sampler(bo, offset, size, stride, format, clamp(linear))
    }

    pub fn sample_linear_with_sampler(
        &self,
        bo: &Buffer,
        offset: u32,
        size: [u32; 2],
        stride: u32,
        format: u32,
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        if bo.is_heap() {
            return Err(invalid("expected a non-heap source plane"));
        }
        // An EGL image can outlive its original render context. GEM names
        // and GPU addresses are meaningful only in the submitting file.
        // PRIME import installs a new local mapping of the same storage.
        let local = if bo.file_id() == self.id() {
            bo.clone()
        } else {
            use std::os::fd::AsFd;
            let fd = bo.export()?;
            self.import(fd.as_fd())?
        };
        let plane = Plane {
            mapping: local.mapping(),
            offset,
            stride,
            format: fourcc(format)?,
        };
        let buffer = self.allocate(TEXTURE_BYTES as u32, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            sampler,
            plane: Some(plane),
        };
        buffer.write(0, &info.descriptor()?)?;
        Ok(SampledImage {
            buffer,
            source: Some(local),
            info,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Wrap;
    const BO: Mapping = Mapping {
        handle: 6,
        generation: 1,
        gpu_va: 0x03000000,
        size: 4096,
        reservation: 6,
        file: 1,
        bda: false,
    };
    const SRC: Mapping = Mapping {
        handle: 7,
        generation: 1,
        gpu_va: 0x04000000,
        size: 4096,
        reservation: 7,
        file: 1,
        bda: false,
    };
    fn read(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn independent_sampler_filters_and_all_fourccs() {
        let sampler = Sampler {
            min: Filter::Nearest,
            mag: Filter::Linear,
            wrap: [Wrap::Repeat, Wrap::Mirrored],
            mip: None,
        };
        for (four, order) in [(*b"AB24", 0), (*b"XB24", 16), (*b"AR24", 4), (*b"XR24", 20)] {
            let info = TextureInfo {
                mapping: BO,
                size: [13, 7],
                sampler,
                plane: Some(Plane {
                    mapping: SRC,
                    offset: 192,
                    stride: 128,
                    format: fourcc(u32::from_le_bytes(four)).unwrap(),
                }),
            };
            let bytes = info.descriptor().unwrap();
            assert_eq!(read(&bytes, 0), 0x2ec00022 | (order << 10));
            assert_eq!(read(&bytes, 4), 0x0006000c);
            assert_eq!(read(&bytes, 32), 0x4e28c901);
            assert_eq!(read(&bytes, 64), 0x040000c0);
            assert_eq!(read(&bytes, 72), 128);
            assert_eq!(read(&bytes, 76), 896);
        }
        assert!(fourcc(u32::from_le_bytes(*b"NV12")).is_err());
    }

    #[test]
    fn tight_rows_are_repacked_and_invalid_planes_are_rejected() {
        let mut info = TextureInfo {
            mapping: BO,
            size: [3, 2],
            sampler: clamp(false),
            plane: None,
        };
        let data: [u8; 24] = std::array::from_fn(|i| i as u8);
        let b = upload_image(info, &data).unwrap();
        let dst = &b[sampled::PIXELS..];
        assert_eq!(&dst[..12], &data[..12]);
        assert_eq!(&dst[64..76], &data[12..]);
        assert!(dst[12..64].iter().all(|&n| n == 0));
        assert!(upload_image(info, &data[..23]).is_err());
        for (offset, stride) in [(1, 64), (0, 12), (4032, 64), (0, u32::MAX)] {
            info.plane = Some(Plane {
                mapping: SRC,
                offset,
                stride,
                format: Format::Rgba8,
            });
            assert!(info.descriptor().is_err());
        }
        info.plane = None;
        info.sampler.mip = Some(Filter::Linear);
        assert!(info.descriptor().is_err());
    }
}
