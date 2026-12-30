//! The framebuffer metadata is shared by all draws in one chain. A hole
//! consumes a hardware location, with no color BO or writeback address.
use super::*;
use crate::triangle::{Addresses, Mapping, ptr, raster::DepthInfo};
use g31_bifrost::{
    Color, MAX_CLEAR_BYTES, MrtPass, Surface, Target, raster::ColorState, triangle::CONTEXT,
};
use g31_execution::{Address, AddressSpace, Chain};

#[derive(Clone, Copy)]
pub(in crate::triangle) struct Plane {
    pub mapping: Mapping,
    pub offset: u32,
    pub stride: u32,
    pub bgra: bool,
    pub opaque: bool,
    pub rg16f: bool,
    pub layout: crate::StorageLayout,
    pub clear: [u8; 4],
}
#[derive(Clone, Copy)]
pub(in crate::triangle) struct Frame {
    pub extent: [u32; 2],
    pub slots: [Option<Plane>; 8],
    pub count: usize,
}
pub(in crate::triangle) type Routes = [Option<ColorState>; 8];

pub(in crate::triangle) struct Batch<'a> {
    pub frame: Frame,
    pub routes: Vec<Routes>,
    pub extra: Vec<&'a Buffer>,
    pub polygons: crate::triangle::polygon::Streams<'a>,
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        sign | 0x7c00
    } else if exp < -14 {
        if exp < -24 {
            sign
        } else {
            let shift = (-14 - exp) as u32;
            sign | (((mant | 0x0080_0000) >> (shift + 13)) as u16)
        }
    } else {
        sign | (((exp + 15) as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn pack_rg16f_clear(clear: [u8; 4]) -> u32 {
    let r = f32_to_f16(f32::from(clear[0]) / 255.0);
    let g = f32_to_f16(f32::from(clear[1]) / 255.0);
    u32::from(r) | (u32::from(g) << 16)
}

fn pack_rgba16f_clear(clear: [u8; 4]) -> [u16; 4] {
    [
        f32_to_f16(f32::from(clear[0]) / 255.0),
        f32_to_f16(f32::from(clear[1]) / 255.0),
        f32_to_f16(f32::from(clear[2]) / 255.0),
        f32_to_f16(f32::from(clear[3]) / 255.0),
    ]
}

impl Plane {
    pub(super) fn clear_color(self) -> [u8; 4] {
        let mut color = self.clear;
        if self.opaque {
            color[3] = 255;
        }
        color
    }
    fn span(self, size: [u32; 2], mode: SampleMode) -> io::Result<u64> {
        self.span_format(
            size,
            mode,
            self.effective_format(crate::TargetFormat::Rgba8),
        )
    }
    fn effective_format(self, fallback: crate::TargetFormat) -> crate::TargetFormat {
        if self.rg16f {
            crate::TargetFormat::Rg16Float
        } else {
            fallback
        }
    }
    fn span_format(
        self,
        size: [u32; 2],
        mode: SampleMode,
        format: crate::TargetFormat,
    ) -> io::Result<u64> {
        let bytes = if self.layout.is_afbc() {
            u64::from(
                g31_bifrost::afbc_tiled_layout(size, 4)
                    .map_err(io::Error::other)?
                    .total_bytes,
            )
        } else {
            let cpp = format.bytes_per_pixel();
            u64::from(crate::triangle::pass::plane_bytes(size, self.stride, cpp)?)
                * u64::from(mode.color_planes())
        };
        if !self.offset.is_multiple_of(64) || u64::from(self.offset) + bytes > self.mapping.size {
            return Err(invalid("color slot exceeds its BO"));
        }
        Ok(bytes)
    }
    fn target(
        self,
        size: [u32; 2],
        mode: SampleMode,
        format: crate::TargetFormat,
    ) -> io::Result<Target> {
        let format = self.effective_format(format);
        let gpu = self
            .mapping
            .gpu_va
            .checked_add(u64::from(self.offset))
            .ok_or(invalid("MRT address overflow"))?;
        let clear = match format {
            crate::TargetFormat::Rg16Float => Color::Raw32(pack_rg16f_clear(self.clear)),
            crate::TargetFormat::R8 => Color::R8(self.clear[0]),
            crate::TargetFormat::Rg8 => Color::Rg8([self.clear[0], self.clear[1]]),
            crate::TargetFormat::Rgb565 => Color::Rgb565(self.clear),
            crate::TargetFormat::Srgb8Alpha8 => Color::Srgb8Alpha8(self.clear_color()),
            crate::TargetFormat::Rgba16Float => Color::Rgba16Float(pack_rgba16f_clear(self.clear)),
            crate::TargetFormat::Rgba8 => {
                if self.bgra {
                    Color::Bgra8(self.clear_color())
                } else {
                    Color::Rgba8(self.clear_color())
                }
            }
        };
        Ok(Target {
            surface: Surface {
                gpu,
                bytes: self.span_format(size, mode, format)?,
                layout: self.layout.to_bifrost(self.stride),
            },
            clear,
            resolve: false,
        })
    }
}

impl Frame {
    pub(in crate::triangle) fn target_formats_for(
        &self,
        primary: &Buffer,
        extra: &[&Buffer],
    ) -> [crate::TargetFormat; 8] {
        std::array::from_fn(|slot| {
            let Some(plane) = self.slots[slot] else {
                return crate::TargetFormat::Rgba8;
            };
            if plane.rg16f {
                return crate::TargetFormat::Rg16Float;
            }
            let handle = plane.mapping.handle;
            if primary.handle() == handle {
                return primary.target_format();
            }
            extra
                .iter()
                .find(|b| b.handle() == handle)
                .map_or(crate::TargetFormat::Rgba8, |b| b.target_format())
        })
    }
    pub(super) fn opaque(&self) -> u8 {
        self.slots
            .iter()
            .enumerate()
            .fold(0, |bits, (slot, plane)| {
                bits | (u8::from(plane.is_some_and(|p| p.opaque)) << slot)
            })
    }
    /// Whether anything of a color with this mask gets into the slot.
    pub fn writes(&self, slot: usize, mask: u8) -> bool {
        let mask = if self.opaque() & (1 << slot) != 0 {
            mask & 7
        } else {
            mask
        };
        mask != 0 && self.slots[slot].is_some()
    }
    pub fn active(&self) -> u8 {
        self.slots
            .iter()
            .enumerate()
            .fold(0, |mask, (i, v)| mask | (u8::from(v.is_some()) << i))
    }
    pub fn routes(&self, writes: u8, masks: [u8; 8], blend: [BlendMode; 8]) -> Routes {
        let enabled = self.active() & writes;
        let masks = writable(masks, self.opaque());
        std::array::from_fn(|i| {
            (enabled & (1 << i) != 0 && masks[i] != 0).then_some(ColorState {
                blend: blend[i],
                mask: masks[i],
            })
        })
    }

    #[allow(dead_code)]
    pub fn encode(
        &self,
        a: Addresses,
        depth: Option<DepthInfo>,
        mode: SampleMode,
        out: &mut [u8],
    ) -> io::Result<()> {
        self.encode_with_formats(a, depth, mode, &[crate::TargetFormat::Rgba8; 8], out)
    }

    pub fn encode_with_formats(
        &self,
        a: Addresses,
        depth: Option<DepthInfo>,
        mode: SampleMode,
        formats: &[crate::TargetFormat; 8],
        out: &mut [u8],
    ) -> io::Result<()> {
        if !(1..=8).contains(&self.count)
            || self.slots[self.count..].iter().any(Option::is_some)
            || mode.resolve()
        {
            return Err(invalid("invalid MRT slot count or sample mode"));
        }
        let mut colors = [None; 8];
        for (i, slot) in self.slots.iter().copied().enumerate() {
            if let Some(plane) = slot {
                colors[i] = Some(plane.target(self.extent, mode, formats[i])?);
            }
        }
        if colors
            .iter()
            .flatten()
            .next()
            .is_none_or(|target| target.surface.gpu != a.target)
        {
            return Err(invalid("MRT primary attachment mismatch"));
        }
        let zs = depth.map(|z| z.attachment(mode)).transpose()?;
        let tiler = a
            .geometry
            .checked_add(CONTEXT as u64)
            .ok_or(invalid("MRT tiler address overflow"))?;
        let n = MrtPass {
            extent: self.extent,
            samples: mode.samples(),
            colors: &colors[..self.count],
            depth: zs,
        }
        .encode_for_tiler(a.fragment, tiler, out)
        .map_err(io::Error::other)?;
        if n != out.len() {
            return Err(invalid("incorrect MRT fragment job size"));
        }
        Ok(())
    }

    // Check the entire descriptor image (including disabled slots and tile
    // locations), then independently add every live sample span to JS0.
    #[allow(
        clippy::too_many_arguments,
        reason = "Verify FBD bytes against both mapping identities and the attachment contract"
    )]
    pub fn reference_with_formats(
        &self,
        space: &mut AddressSpace,
        chain: &mut Chain,
        fb: Address,
        mappings: [Mapping; 5],
        depth: Option<DepthInfo>,
        mode: SampleMode,
        formats: &[crate::TargetFormat; 8],
        image: &[u8],
    ) -> io::Result<()> {
        let [geom, frag, code, heap, dst] = mappings;
        let mut slots = self.slots.iter().flatten();
        let primary = slots.next().ok_or(invalid("empty MRT frame"))?;
        if primary.mapping != dst || image.len() > MAX_CLEAR_BYTES {
            return Err(invalid("invalid MRT primary BO"));
        }
        let mut expected = [0; MAX_CLEAR_BYTES];
        let a = Addresses {
            geometry: geom.gpu_va,
            fragment: frag.gpu_va,
            heap: heap.gpu_va,
            code: code.gpu_va,
            target: dst
                .gpu_va
                .checked_add(u64::from(primary.offset))
                .ok_or(invalid("invalid MRT suballocation"))?,
        };
        self.encode_with_formats(a, depth, mode, formats, &mut expected[..image.len()])?;
        if image != &expected[..image.len()] {
            return Err(invalid("inconsistent MRT descriptor"));
        }
        let start = 224 + 64 * usize::from(depth.is_some());
        for (i, slot) in self.slots.iter().copied().enumerate() {
            if let Some(plane) = slot {
                let m = plane.mapping;
                if [geom, frag, code, heap]
                    .iter()
                    .any(|b| b.handle == m.handle)
                    || self.slots[..i].iter().flatten().any(|b| {
                        b.mapping.handle == m.handle || b.mapping.reservation == m.reservation
                    })
                    || depth.is_some_and(|z| {
                        z.mapping.handle == m.handle || z.mapping.reservation == m.reservation
                    })
                {
                    return Err(invalid("overlapping MRT resources"));
                }
                let key = space.insert(m).map_err(io::Error::other)?;
                let span = plane.span(self.extent, mode)?;
                let addr_at = if plane.layout.is_afbc() {
                    start - 16 + 64 * i
                } else {
                    start + 64 * i
                };
                chain.reference(
                    fb,
                    Address::new(key, u64::from(plane.offset), span),
                    ptr(image, addr_at),
                );
            }
        }
        Ok(())
    }
}
