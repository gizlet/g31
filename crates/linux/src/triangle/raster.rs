//! Immutable sampled resources and per-draw raster state. Upload a new
//! generation for updates. Both JS1 and JS0 retain the sampled storage.
use super::{Buffer, Device, Mapping, MemoryKind, Triangle, batch::BatchDraw, invalid, sampled};
use g31_bifrost::{
    ClearPass, Color, Depth, Layout, Samples, Surface, Target,
    raster::RasterState,
    texture::{Filter, Format, MAX_MIPS, Sampler, TEXTURE_BYTES, Texture2D},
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
    pub levels: u8,
    /// The client explicitly limited its accessible mip range.
    pub clamped: bool,
    pub sampler: Sampler,
    pub plane: Option<Plane>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    pub depth_pair: bool,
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
            levels: 1,
            clamped: false,
            sampler: Sampler::NEAREST,
            plane: None,
        }
    }
    pub fn descriptor(self) -> io::Result<[u8; TEXTURE_BYTES]> {
        let gpu = self.mapping.gpu_va;
        let count = usize::from(self.levels);
        let allocation = chain_size(self.size, count, self.sampler, self.clamped)?;
        if self.mapping.size < TEXTURE_BYTES as u64 || self.plane.is_some() && count != 1 {
            return Err(invalid(
                "expected one external level and a complete descriptor",
            ));
        }
        let mut surfaces = [Surface {
            gpu: 0,
            bytes: 0,
            layout: Layout::Linear { pitch: 0 },
        }; MAX_MIPS];
        let format = if let Some(plane) = self.plane {
            let offset = u64::from(plane.offset);
            surfaces[0] = Surface {
                gpu: plane
                    .mapping
                    .gpu_va
                    .checked_add(offset)
                    .ok_or(invalid("texture address overflow"))?,
                bytes: plane
                    .mapping
                    .size
                    .checked_sub(offset)
                    .ok_or(invalid("offset past sampled plane"))?,
                layout: Layout::Linear {
                    pitch: plane.stride,
                },
            };
            plane.format
        } else {
            if self.mapping.size < u64::from(allocation) {
                return Err(invalid("incomplete mip storage"));
            }
            let mut offset = sampled::PIXELS as u64;
            for (i, s) in surfaces[..count].iter_mut().enumerate() {
                let (pitch, length) = level_layout(self.size, i)?;
                *s = Surface {
                    gpu: gpu
                        .checked_add(offset)
                        .ok_or(invalid("mip address overflow"))?,
                    bytes: u64::from(length),
                    layout: Layout::Linear { pitch },
                };
                offset += u64::from(length);
            }
            Format::Rgba8
        };
        if self.plane.is_some_and(|p| p.depth_pair) {
            if self.sampler != Sampler::NEAREST || format != Format::Rgba8 {
                return Err(invalid("invalid D24S8 view"));
            }
            return g31_bifrost::texture::depth_stencil_views(gpu, self.size, surfaces[0])
                .map_err(io::Error::other);
        }
        Texture2D {
            size: self.size,
            format,
            srgb: false,
            mips: &surfaces[..count],
        }
        .encode(gpu, self.sampler)
        .map_err(io::Error::other)
    }
}

pub(super) fn level_layout([w, h]: [u32; 2], i: usize) -> io::Result<(u32, u32)> {
    if i >= MAX_MIPS {
        return Err(invalid("invalid mip level"));
    }
    let [width, height] = [(w >> i).max(1), (h >> i).max(1)];
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err(invalid("invalid texture extent"));
    }
    let pitch = (width * 4).next_multiple_of(64);
    Ok((pitch, pitch * height))
}

fn chain_size(size: [u32; 2], count: usize, sampler: Sampler, clamped: bool) -> io::Result<u32> {
    if size.contains(&0) || size.iter().any(|&n| n > 16384) {
        return Err(invalid("invalid mip base"));
    }
    let max = size[0].max(size[1]).ilog2() as usize + 1;
    if count == 0 || count > max || (!clamped && sampler.mip.is_some() && count != max) {
        return Err(invalid("incomplete or excess mip levels"));
    }
    let mut total = sampled::PIXELS as u32;
    for i in 0..count {
        total = total
            .checked_add(level_layout(size, i)?.1)
            .ok_or(invalid("mip storage overflow"))?;
    }
    Ok(total)
}

fn validate_upload(
    size: [u32; 2],
    levels: &[(&[u8], usize)],
    sampler: Sampler,
    clamped: bool,
) -> io::Result<u32> {
    let bytes = chain_size(size, levels.len(), sampler, clamped)?;
    for (i, &(src, pitch)) in levels.iter().enumerate() {
        let width = (size[0] >> i).max(1) as usize * 4;
        let height = (size[1] >> i).max(1) as usize;
        let end = pitch
            .checked_mul(height - 1)
            .and_then(|n| n.checked_add(width))
            .ok_or(invalid("source mip pitch overflow"))?;
        if pitch < width || src.len() < end {
            return Err(invalid("source mip overrun"));
        }
    }
    Ok(bytes)
}

fn upload_image(info: TextureInfo, levels: &[(&[u8], usize)]) -> io::Result<Vec<u8>> {
    if info.plane.is_some() || levels.len() != usize::from(info.levels) {
        return Err(invalid("mip layout mismatch"));
    }
    let size = validate_upload(info.size, levels, info.sampler, info.clamped)?;
    let descriptor = info.descriptor()?;
    let mut data = Vec::new();
    data.try_reserve_exact(size as usize)
        .map_err(io::Error::other)?;
    data.resize(size as usize, 0);
    data[..TEXTURE_BYTES].copy_from_slice(&descriptor);
    let mut at = sampled::PIXELS;
    for (i, &(src, pitch)) in levels.iter().enumerate() {
        let (row, len) = level_layout(info.size, i)?;
        let width = (info.size[0] >> i).max(1) as usize * 4;
        for (y, dst) in data[at..at + len as usize]
            .chunks_exact_mut(row as usize)
            .enumerate()
        {
            dst[..width].copy_from_slice(&src[y * pitch..y * pitch + width]);
        }
        at += len as usize;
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
        self.upload_levels(size, &[src], sampler)
    }

    /// Tightly packed RGBA8 mip inputs, base level first. Mip-filtering
    /// samplers require every level through the 1×1 image.
    pub fn upload_levels(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        self.upload_tight(size, levels, sampler, false)
    }

    /// Upload exactly the level range selected by GL_TEXTURE_MAX_LEVEL or
    /// the last immutable level. The caller must verify that every required
    /// level through that limit is defined and pass it without gaps. Both
    /// texture and sampler LOD bounds are limited to the last supplied mip.
    pub fn upload_levels_clamped(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        self.upload_tight(size, levels, sampler, true)
    }

    fn upload_tight(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        clamped: bool,
    ) -> io::Result<SampledImage> {
        chain_size(size, levels.len(), sampler, clamped)?;
        let mut pitched = [(&[][..], 0usize); MAX_MIPS];
        for (i, src) in levels.iter().enumerate() {
            let width = (size[0] >> i).max(1) as usize * 4;
            let height = (size[1] >> i).max(1) as usize;
            if src.len() != width * height {
                return Err(invalid("expected tight mip data"));
            }
            pitched[i] = (*src, width);
        }
        self.upload_pitched(size, &pitched[..levels.len()], sampler, clamped)
    }

    /// Each tuple is a source byte slice and its row pitch in bytes. Only
    /// visible texels are read. Padding after the last row is optional.
    pub fn upload_pitched_levels(
        &self,
        size: [u32; 2],
        levels: &[(&[u8], usize)],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        self.upload_pitched(size, levels, sampler, false)
    }

    fn upload_pitched(
        &self,
        size: [u32; 2],
        levels: &[(&[u8], usize)],
        sampler: Sampler,
        clamped: bool,
    ) -> io::Result<SampledImage> {
        let bytes = validate_upload(size, levels, sampler, clamped)?;
        let buffer = self.allocate(bytes, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels.len() as u8,
            clamped,
            sampler,
            plane: None,
        };
        buffer.write(0, &upload_image(info, levels)?)?;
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
            depth_pair: false,
            mapping: local.mapping(),
            offset,
            stride,
            format: fourcc(format)?,
        };
        let buffer = self.allocate(TEXTURE_BYTES as u32, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: false,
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
    pub(super) fn depth_pair(
        &self,
        bo: &Buffer,
        size: [u32; 2],
        stride: u32,
    ) -> io::Result<SampledImage> {
        if bo.file_id() != self.id() || bo.is_heap() {
            return Err(invalid("foreign depth snapshot"));
        }
        let buffer = self.allocate(TEXTURE_BYTES as u32, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: false,
            sampler: Sampler::NEAREST,
            plane: Some(Plane {
                depth_pair: true,
                mapping: bo.mapping(),
                offset: 0,
                stride,
                format: Format::Rgba8,
            }),
        };
        buffer.write(0, &info.descriptor()?)?;
        Ok(SampledImage {
            buffer,
            source: Some(bo.clone()),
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
    fn limited_chain_never_addresses_a_level_above_the_supplied_maximum() {
        let sampler = Sampler {
            mip: Some(Filter::Linear),
            ..clamp(true)
        };
        let mut info = TextureInfo {
            mapping: BO,
            size: [13, 9],
            sampler,
            levels: 2,
            clamped: true,
            plane: None,
        };
        let src = [(&[0xa7; 13 * 9 * 4][..], 52), (&[0xce; 6 * 4 * 4][..], 24)];
        let image = upload_image(info, &src).unwrap();
        // Level 0 starts at 320, level 1 at 896. Each uses a separate
        // 64-byte pitch, with exactly 9 and 4 stored rows respectively.
        assert_eq!(image.len(), 320 + 64 * (9 + 4));
        assert_eq!(read(&image, 64), BO.gpu_va as u32 + 320);
        assert_eq!(read(&image, 80), BO.gpu_va as u32 + 896);
        assert!(image[96..TEXTURE_BYTES].iter().all(|&b| b == 0));
        assert_eq!(read(&image, 8) >> 16, 1);
        assert_eq!(read(&image, 12), 1 << 24);
        assert_eq!(read(&image, 36), 1 << 24);
        assert_eq!(read(&image, 32) >> 30, 3);
        assert!(image[896..920].iter().all(|&b| b == 0xce));
        assert!(upload_image(info, &src[..1]).is_err());
        assert!(upload_image(info, &[src[0], (&[0; 95], 24)]).is_err());
        info.clamped = false;
        assert!(upload_image(info, &src).is_err());
        info.clamped = true;
        info.levels = 1;
        let single = upload_image(info, &src[..1]).unwrap();
        assert_eq!(read(&single, 8) >> 16, 0);
        assert_eq!(read(&single, 12) | read(&single, 36), 0);
        assert!(single[80..TEXTURE_BYTES].iter().all(|&b| b == 0));
        for count in 0..=MAX_MIPS + 1 {
            assert_eq!(
                chain_size([13, 9], count, sampler, true).is_ok(),
                (1..=4).contains(&count)
            );
            assert_eq!(
                chain_size([13, 9], count, sampler, false).is_ok(),
                count == 4
            );
        }
    }

    #[test]
    fn non_power_of_two_trilinear_levels_have_independent_pitches() {
        let sampler = Sampler {
            mip: Some(Filter::Linear),
            ..clamp(true)
        };
        let info = TextureInfo {
            mapping: BO,
            size: [5, 3],
            levels: 3,
            clamped: false,
            sampler,
            plane: None,
        };
        let base: [u8; 68] = std::array::from_fn(|i| i as u8);
        let middle = [0xa9; 8];
        let tail = [0x65; 4];
        let levels = [(&base[..], 24), (&middle[..], 8), (&tail[..], 32)];
        let image = upload_image(info, &levels).unwrap();
        assert_eq!(image.len(), 640);
        assert_eq!(read(&image, 8), 0x00022688);
        assert_eq!(read(&image, 12), 2 << 24);
        assert_eq!(read(&image, 32) >> 30, 3);
        assert_eq!(read(&image, 36), 2 << 24);
        for (at, offset, len) in [(64, 320, 192), (80, 512, 64), (96, 576, 64)] {
            assert_eq!(read(&image, at), BO.gpu_va as u32 + offset);
            assert_eq!((read(&image, at + 8), read(&image, at + 12)), (64, len));
        }
        for i in 0..3 {
            let start = 320 + 64 * i;
            assert_eq!(&image[start..start + 20], &base[i * 24..i * 24 + 20]);
            assert!(image[start + 20..start + 64].iter().all(|&b| b == 0));
        }
        assert_eq!(&image[512..520], middle.as_slice());
        assert_eq!(&image[576..580], tail.as_slice());
        for count in [0, 1, 2, 4, 15, usize::MAX] {
            assert!(chain_size(info.size, count, sampler, false).is_err());
        }
        assert!(chain_size([1, 1], 1, sampler, false).is_ok());
        assert!(chain_size([16384, 1], 15, sampler, false).is_ok());
        assert!(chain_size([0, 1], 1, sampler, false).is_err());
        let mut nearest = info;
        nearest.sampler.mip = Some(Filter::Nearest);
        assert_eq!(read(&nearest.descriptor().unwrap(), 32) >> 30, 0);
        nearest.mapping.size = 639;
        assert!(nearest.descriptor().is_err());
        for bad in [(&base[..67], 24), (&base[..], 19), (&base[..], usize::MAX)] {
            assert!(upload_image(info, &[bad, levels[1], levels[2]]).is_err());
        }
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
                levels: 1,
                clamped: false,
                sampler,
                plane: Some(Plane {
                    depth_pair: false,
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
            levels: 1,
            clamped: false,
            sampler: clamp(false),
            plane: None,
        };
        let data: [u8; 24] = std::array::from_fn(|i| i as u8);
        let b = upload_image(info, &[(&data, 12)]).unwrap();
        let dst = &b[sampled::PIXELS..];
        assert_eq!(&dst[..12], &data[..12]);
        assert_eq!(&dst[64..76], &data[12..]);
        assert!(dst[12..64].iter().all(|&n| n == 0));
        assert!(upload_image(info, &[(&data[..23], 12)]).is_err());
        for (offset, stride) in [(1, 64), (0, 12), (4032, 64), (0, u32::MAX)] {
            info.plane = Some(Plane {
                depth_pair: false,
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
