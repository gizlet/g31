//! Immutable sampled resources and per-draw raster state. Upload a new
//! generation for updates. Both JS1 and JS0 retain the sampled storage.
use super::{Buffer, Device, Mapping, MemoryKind, Triangle, batch::BatchDraw, invalid, sampled};
use g31_bifrost::{
    ClearPass, Color, Depth, Layout, Surface, Target,
    raster::RasterState,
    texture::{Filter, Format, MAX_MIPS, Sampler, SamplerParams, TEXTURE_BYTES, Texture2D},
    triangle::{CONTEXT, SampleMode, StoreOrder},
};
use std::io;
mod mips;
pub(super) mod pair;
mod texels;
mod upload;
mod utiled;
pub use mips::{LinearMip, validate_mips};
pub use upload::{BlockSupport, texture_bytes};
pub use utiled::{afbc_texture_bytes, utiled_texture_bytes};

#[derive(Clone, Debug)]
pub struct SampledImage {
    pub(super) second: Option<std::sync::Arc<SampledImage>>,
    pub(super) buffer: Buffer,
    pub(super) source: Option<Buffer>,
    pub(super) info: TextureInfo,
    // Pass-internal loads use an existing attachment reservation or an
    // explicitly ordered private snapshot. They must not contend with
    // their own writer. Never put a live lease in a cached descriptor.
    pub(super) attachment_load: bool,
}

impl SampledImage {
    /// Monotonic generation ID of this image's immutable descriptor BO.
    #[inline]
    pub fn descriptor_generation(&self) -> u64 {
        self.buffer.generation()
    }

    /// Bind a reservation exactly once to the freshly allocated descriptor
    /// BO. A rebound sampler's source already owns the texel reservation.
    pub fn with_texture_charge(
        mut self,
        charge: &std::sync::Arc<crate::TextureCharge>,
    ) -> io::Result<Self> {
        if self.second.is_some()
            || self.attachment_load
            || self.info.plane().is_some()
            || self.info.external(0).is_some()
        {
            return Err(invalid("attachment views do not own texture storage"));
        }
        self.info.check_owner(
            self.buffer.file_id(),
            self.buffer.mapping(),
            self.source.as_ref().map(Buffer::mapping),
        )?;
        self.buffer.charge_texture(charge, self.source.as_ref())?;
        Ok(self)
    }
    pub(super) fn sampled_plane(&self) -> Option<&Buffer> {
        if self.attachment_load || self.info.plane().is_none() && self.info.external(0).is_none() {
            None
        } else {
            self.source.as_ref()
        }
    }

    pub(super) fn views(&self) -> impl Iterator<Item = &SampledImage> {
        std::iter::successors(Some(self), |cur| cur.second.as_deref())
    }
    pub(super) fn view_count(&self) -> usize {
        self.views().count()
    }
    pub(super) fn validate(&self, device: &Device) -> io::Result<()> {
        if self.second.is_none() {
            if !super::batch::strict_audit()
                && !self.attachment_load
                && self.info.texels().is_none()
                && self.info.plane().is_none()
                && self.info.external(0).is_none()
                && !matches!(
                    self.info.source,
                    TextureSource::UTiled(_) | TextureSource::Afbc(_)
                )
            {
                let dev_id = device.id();
                if self.buffer.file_id() != dev_id
                    || !self.buffer.transfer_data()
                    || self
                        .source
                        .as_ref()
                        .is_some_and(|b| b.file_id() != dev_id || !b.transfer_data())
                {
                    return Err(invalid("invalid or failed sampled storage"));
                }
                return Ok(());
            }
            return self.validate_view(device);
        }
        let count = self.view_count();
        if count > g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS {
            return Err(invalid("more than 8 sampled textures per draw"));
        }
        for view in self.views() {
            if view.attachment_load || !pair::ordinary(view.info) {
                return Err(invalid("invalid nonordinary multi-sampler view"));
            }
            view.validate_view(device)?;
        }
        Ok(())
    }
    fn validate_view(&self, device: &Device) -> io::Result<()> {
        if matches!(
            self.info.source,
            TextureSource::UTiled(_) | TextureSource::Afbc(_)
        ) && (self.attachment_load
            || self.buffer.is_imported()
            || self.source.as_ref().is_some_and(Buffer::is_imported))
        {
            return Err(invalid("expected private U-tiled texture storage"));
        }
        if let Some(view) = self.info.texels() {
            if self.attachment_load {
                return Err(invalid("buffer textures cannot restore attachments"));
            }
            view.prepare()?;
        } else {
            upload::available(
                device.info(),
                self.info.format()?,
                self.info.srgb,
                self.info.sampler,
            )?;
        }
        if !self.buffer.transfer_data()
            || self
                .source
                .as_ref()
                .is_some_and(|b| !b.transfer_data() || b.shares_image(&self.buffer))
        {
            return Err(invalid("invalid or failed sampled storage"));
        }
        self.info.check_owner(
            device.id(),
            self.buffer.mapping(),
            self.source.as_ref().map(Buffer::mapping),
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RasterDraw<'a> {
    /// Already assembled arrays for slots 1..=3 of a four-input VS.
    pub extra: Option<g31_bifrost::triangle::ExtraAttributes<'a>>,
    pub occlusion: Option<&'a crate::Occlusion>,
    pub draw: BatchDraw<'a>,
    pub state: RasterState,
    pub texture: Option<&'a SampledImage>,
}

impl RasterDraw<'_> {
    // Inspect the entire stream before splitting it. An invalid tail must
    // not leave a prefix of a multi-batch draw visible on the target.
    pub(super) fn validate_extra(&self) -> io::Result<()> {
        let expects_extra = self.draw.program.four_attributes().is_some()
            || (self.draw.program.is_general() && self.draw.program.general_attributes().len() > 1);
        if expects_extra != self.extra.is_some()
            || self
                .extra
                .is_some_and(|rows| rows.iter().flatten().flatten().any(|x| !x.is_finite()))
        {
            return Err(invalid("missing, unexpected or invalid attribute arrays"));
        }
        Ok(())
    }
}

/// Format belongs to the image binding, independently of the BO's layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthFormat {
    D24S8,
    D16,
}

impl DepthFormat {
    pub(crate) fn bytes(self) -> u32 {
        match self {
            Self::D16 => 2,
            Self::D24S8 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DepthStencil<'a> {
    pub format: DepthFormat,
    pub buffer: &'a Buffer,
    /// Byte offset of the first depth sample plane in this BO.
    pub offset: u32,
    pub stride: u32,
    pub clear_depth: f32,
    pub clear_stencil: u8,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DepthInfo {
    pub format: DepthFormat,
    pub mapping: Mapping,
    pub offset: u32,
    pub stride: u32,
    pub depth: f32,
    pub stencil: u8,
    pub layout: crate::StorageLayout,
}

pub(super) fn surface_bytes(
    size: [u32; 2],
    stride: u32,
    mode: SampleMode,
    layout: crate::StorageLayout,
) -> io::Result<u64> {
    if layout.is_afbc() {
        Ok(u64::from(
            g31_bifrost::afbc_tiled_layout(size, 4)
                .map_err(io::Error::other)?
                .total_bytes,
        ))
    } else {
        Ok(u64::from(stride) * u64::from(size[1]) * u64::from(mode.color_planes()))
    }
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

pub(super) fn color_for_target(
    order: StoreOrder,
    clear: [u8; 4],
    fmt: crate::TargetFormat,
) -> Color {
    match fmt {
        crate::TargetFormat::R8 => Color::R8(clear[0]),
        crate::TargetFormat::Rg8 => Color::Rg8([clear[0], clear[1]]),
        crate::TargetFormat::Rgb565 => Color::Rgb565(clear),
        crate::TargetFormat::Srgb8Alpha8 => Color::Srgb8Alpha8(clear),
        crate::TargetFormat::Rg16Float => {
            let r = f32_to_f16(f32::from(clear[0]) / 255.0);
            let g = f32_to_f16(f32::from(clear[1]) / 255.0);
            Color::Raw32(u32::from(r) | (u32::from(g) << 16))
        }
        crate::TargetFormat::Rgba16Float => Color::Rgba16Float([
            f32_to_f16(f32::from(clear[0]) / 255.0),
            f32_to_f16(f32::from(clear[1]) / 255.0),
            f32_to_f16(f32::from(clear[2]) / 255.0),
            f32_to_f16(f32::from(clear[3]) / 255.0),
        ]),
        crate::TargetFormat::Rgba8 => match order {
            StoreOrder::Rgba => Color::Rgba8(clear),
            StoreOrder::Bgra => Color::Bgra8(clear),
        },
    }
}

pub(super) fn encode_color_frame_format(
    draw: Triangle,
    order: StoreOrder,
    mode: SampleMode,
    color_layout: crate::StorageLayout,
    target_format: crate::TargetFormat,
    a: g31_bifrost::triangle::Addresses,
    out: &mut [u8],
) -> io::Result<()> {
    let bytes = surface_bytes(draw.size, draw.stride, mode, color_layout)?;
    encode_color_frame_bytes_format(
        draw,
        order,
        mode,
        color_layout,
        target_format,
        bytes,
        a,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_color_frame_bytes_format(
    draw: Triangle,
    order: StoreOrder,
    mode: SampleMode,
    color_layout: crate::StorageLayout,
    target_format: crate::TargetFormat,
    color_bytes: u64,
    a: g31_bifrost::triangle::Addresses,
    out: &mut [u8],
) -> io::Result<()> {
    let color = Target {
        surface: Surface {
            gpu: a.target,
            bytes: color_bytes,
            layout: color_layout.to_bifrost(draw.stride),
        },
        clear: color_for_target(order, draw.clear, target_format),
        resolve: mode.resolve(),
    };
    let n = ClearPass {
        extent: draw.size,
        samples: mode.samples(),
        colors: &[color],
        depth: None,
    }
    .encode_for_tiler(a.fragment, a.geometry + CONTEXT as u64, out)
    .map_err(io::Error::other)?;
    if n != out.len() {
        return Err(invalid("bad color frame length"));
    }
    Ok(())
}

impl DepthInfo {
    pub fn attachment(self, mode: SampleMode) -> io::Result<(Surface, Depth)> {
        let depth = match self.format {
            DepthFormat::D24S8 => Depth::D24S8(self.depth, self.stencil),
            DepthFormat::D16
                if mode == SampleMode::Single
                    && self.layout == crate::StorageLayout::Linear
                    && self.stencil == 0 =>
            {
                Depth::D16(self.depth)
            }
            DepthFormat::D16 => return Err(invalid("invalid D16 surface, stencil or samples")),
        };
        Ok((self.surface()?, depth))
    }

    // Keep the original BO mapping for address-space and alias checks. Only
    // the hardware surface starts at the attachment's suballocation.
    pub fn surface(self) -> io::Result<Surface> {
        let offset = u64::from(self.offset);
        if !offset.is_multiple_of(64)
            || (offset != 0 && self.layout != crate::StorageLayout::Linear)
        {
            return Err(invalid("invalid depth offset or layout"));
        }
        Ok(Surface {
            gpu: self
                .mapping
                .gpu_va
                .checked_add(offset)
                .ok_or(invalid("depth address overflow"))?,
            bytes: self
                .mapping
                .size
                .checked_sub(offset)
                .ok_or(invalid("depth offset exceeds BO"))?,
            layout: self.layout.to_bifrost(self.stride),
        })
    }

    pub fn frame(
        self,
        draw: Triangle,
        order: StoreOrder,
        mode: SampleMode,
        color_layout: crate::StorageLayout,
        a: g31_bifrost::triangle::Addresses,
        out: &mut [u8],
    ) -> io::Result<()> {
        self.frame_with_store(draw, order, mode, color_layout, a, out, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frame_with_store(
        self,
        draw: Triangle,
        order: StoreOrder,
        mode: SampleMode,
        color_layout: crate::StorageLayout,
        a: g31_bifrost::triangle::Addresses,
        out: &mut [u8],
        store_zs: bool,
    ) -> io::Result<()> {
        self.frame_with_store_format(
            draw,
            order,
            mode,
            color_layout,
            crate::TargetFormat::Rgba8,
            a,
            out,
            store_zs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frame_with_store_format(
        self,
        draw: Triangle,
        order: StoreOrder,
        mode: SampleMode,
        color_layout: crate::StorageLayout,
        target_format: crate::TargetFormat,
        a: g31_bifrost::triangle::Addresses,
        out: &mut [u8],
        store_zs: bool,
    ) -> io::Result<()> {
        let bytes = surface_bytes(draw.size, draw.stride, mode, color_layout)?;
        self.frame_with_store_bytes_format(
            draw,
            order,
            mode,
            color_layout,
            target_format,
            bytes,
            a,
            out,
            store_zs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn frame_with_store_bytes_format(
        self,
        draw: Triangle,
        order: StoreOrder,
        mode: SampleMode,
        color_layout: crate::StorageLayout,
        target_format: crate::TargetFormat,
        color_bytes: u64,
        a: g31_bifrost::triangle::Addresses,
        out: &mut [u8],
        store_zs: bool,
    ) -> io::Result<()> {
        if !store_zs && self.format == DepthFormat::D16 {
            return Err(invalid("transient D16 storage is unsupported"));
        }
        let color = Target {
            surface: Surface {
                gpu: a.target,
                bytes: color_bytes,
                layout: color_layout.to_bifrost(draw.stride),
            },
            clear: color_for_target(order, draw.clear, target_format),
            resolve: mode.resolve(),
        };
        let pass = ClearPass {
            extent: draw.size,
            samples: mode.samples(),
            colors: &[color],
            depth: Some(self.attachment(mode)?),
        };
        let (n, expected) = if store_zs {
            (
                pass.encode_for_tiler(a.fragment, a.geometry + CONTEXT as u64, out)
                    .map_err(io::Error::other)?,
                576,
            )
        } else {
            (
                pass.encode_for_tiler_transient_depth(a.fragment, a.geometry + CONTEXT as u64, out)
                    .map_err(io::Error::other)?,
                512,
            )
        };
        if n != expected {
            return Err(invalid("bad depth frame length"));
        }
        Ok(())
    }
}

impl From<DepthStencil<'_>> for DepthInfo {
    fn from(v: DepthStencil<'_>) -> Self {
        Self {
            format: v.format,
            mapping: v.buffer.mapping(),
            offset: v.offset,
            stride: v.stride,
            depth: v.clear_depth,
            stencil: v.clear_stencil,
            layout: v.buffer.storage_layout(),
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
    /// Decode only the RGB channels of an owned normalized upload.
    pub srgb: bool,
    pub sampler: Sampler,
    pub params: SamplerParams,
    pub source: TextureSource,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum TextureSource {
    /// Packed levels following this descriptor, starting at PIXELS.
    Inline(Format),
    /// Levels in the original upload, never an intermediate view.
    Levels(Mapping, Format),
    /// Layer-major 2D array (`1..=MAX_MIPS` layers, single mip level 0 per layer).
    Array(Option<Mapping>, Format, u16),
    /// Linear volume. A single surface describes all Z slices at level zero.
    Volume(Option<Mapping>, Format, u16),
    /// Private RGBA8 mip chain. A separate descriptor holds the original mapping.
    UTiled(Option<Mapping>),
    /// Private AFBC Tiled (YTR) RGBA8 mip chain starting at `UTILED_PIXELS`.
    Afbc(Option<Mapping>),
    Mips(Mapping, Format, [LinearMip; MAX_MIPS]),
    Plane(Plane),
    Texels(
        Mapping,
        u64,
        crate::TexelFormat,
        [u8; g31_bifrost::texel::DESCRIPTOR_BYTES],
    ),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    pub depth_pair: bool,
    pub layout: crate::StorageLayout,
    pub mapping: Mapping,
    pub offset: u32,
    pub stride: u32,
    pub format: Format,
}

fn fourcc(value: u32) -> io::Result<(Format, bool)> {
    match &value.to_le_bytes() {
        b"AB24" => Ok((Format::Rgba8, false)),
        b"SB24" => Ok((Format::Rgba8, true)),
        b"XB24" => Ok((Format::Rgbx8, false)),
        b"AR24" => Ok((Format::Bgra8, false)),
        b"XR24" => Ok((Format::Bgrx8, false)),
        b"R8  " => Ok((Format::R8Unorm, false)),
        b"GR88" => Ok((Format::Rg8Unorm, false)),
        b"RG16" => Ok((Format::Rgb565, false)),
        b"RA44" => Ok((Format::Rgba4444, false)),
        b"RF16" => Ok((Format::Rg16Float, false)),
        b"AB4H" => Ok((Format::Rgba16Float, false)),
        b"Z16 " => Ok((Format::Z16, false)),
        b"Z24X" => Ok((Format::Z24X8, false)),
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
            srgb: false,
            sampler: Sampler::NEAREST,
            params: SamplerParams::default(),
            source: TextureSource::Inline(Format::Rgba8),
        }
    }

    pub fn plane(self) -> Option<Plane> {
        match self.source {
            TextureSource::Plane(p) => Some(p),
            _ => None,
        }
    }
    pub fn layers(self) -> u16 {
        match self.source {
            TextureSource::Array(_, _, n) => n,
            _ => 1,
        }
    }
    pub fn format(self) -> io::Result<Format> {
        Ok(match self.source {
            TextureSource::Inline(format)
            | TextureSource::Levels(_, format)
            | TextureSource::Array(_, format, _)
            | TextureSource::Volume(_, format, _)
            | TextureSource::Mips(_, format, _) => format,
            TextureSource::UTiled(_) | TextureSource::Afbc(_) => Format::Rgba8,
            TextureSource::Plane(p) => p.format,
            TextureSource::Texels(..) => {
                return Err(invalid(
                    "buffer textures cannot use two-dimensional sampling",
                ));
            }
        })
    }

    pub fn separate_storage(self) -> Option<Mapping> {
        match self.source {
            TextureSource::Plane(p) => Some(p.mapping),
            TextureSource::Levels(m, _)
            | TextureSource::Mips(m, _, _)
            | TextureSource::Texels(m, ..) => Some(m),
            TextureSource::Array(m, _, _)
            | TextureSource::Volume(m, _, _)
            | TextureSource::UTiled(m)
            | TextureSource::Afbc(m) => m,
            TextureSource::Inline(_) => None,
        }
    }

    fn check_owner(
        self,
        file: u64,
        descriptor: Mapping,
        source: Option<Mapping>,
    ) -> io::Result<()> {
        if descriptor.file != file
            || descriptor != self.mapping
            || source != self.separate_storage()
            || source.is_some_and(|m| m.file != file || m.handle == descriptor.handle)
        {
            return Err(invalid("foreign or stale sampled texture"));
        }
        Ok(())
    }

    pub fn rebound(self, mapping: Mapping, sampler: Sampler, params: SamplerParams) -> Self {
        let source = match self.source {
            TextureSource::Inline(format) => TextureSource::Levels(self.mapping, format),
            TextureSource::Array(None, format, layers) => {
                TextureSource::Array(Some(self.mapping), format, layers)
            }
            TextureSource::Volume(None, format, depth) => {
                TextureSource::Volume(Some(self.mapping), format, depth)
            }
            TextureSource::UTiled(None) => TextureSource::UTiled(Some(self.mapping)),
            TextureSource::Afbc(None) => TextureSource::Afbc(Some(self.mapping)),
            source => source,
        };
        Self {
            mapping,
            sampler,
            params,
            source,
            ..self
        }
    }

    /// Interpret the two v7 surface words without trusting the encoded
    /// length, pitch or ASTC tag. Only the untagged pointer enters the BO
    /// graph. Both JS1 and JS0 must retain the complete padded level.
    pub fn mip_span(self, surface_idx: usize, tagged: u64, strides: u64) -> io::Result<(u64, u64)> {
        let total = usize::from(self.levels) * usize::from(self.layers());
        if surface_idx >= total {
            return Err(invalid("invalid texture mip"));
        }
        let mip = surface_idx % usize::from(self.levels);
        if let Some(p) = self.plane()
            && p.layout.is_afbc()
        {
            let expected_tag = u64::from(p.layout.ytr()) | 8 | 16 | 32;
            let afbc = g31_bifrost::afbc_tiled_layout(self.size, 4).map_err(io::Error::other)?;
            if tagged & 63 != expected_tag
                || strides as u32 != afbc.tex_row_stride
                || strides >> 32 != u64::from(afbc.total_bytes)
            {
                return Err(invalid("AFBC texture surface tag or stride mismatch"));
            }
            return Ok((tagged & !63, u64::from(afbc.total_bytes)));
        }
        if matches!(self.source, TextureSource::Afbc(_)) {
            let expected_tag = 1u64 | 8 | 16 | 32;
            let afbc = g31_bifrost::afbc_tiled_layout(
                [(self.size[0] >> mip).max(1), (self.size[1] >> mip).max(1)],
                4,
            )
            .map_err(io::Error::other)?;
            if tagged & 63 != expected_tag
                || strides as u32 != afbc.tex_row_stride
                || strides >> 32 != u64::from(afbc.total_bytes)
            {
                return Err(invalid("AFBC mip surface tag or stride mismatch"));
            }
            return Ok((tagged & !63, u64::from(afbc.total_bytes)));
        }
        if tagged & 63 != self.format()?.surface_tag() {
            return Err(invalid("invalid texture mip or compression tag"));
        }
        let (pitch, bytes) = if let Some(p) = self.plane() {
            if p.layout.is_utiled() {
                let row = p.stride * 16;
                (row, u64::from(row) * u64::from(self.size[1].div_ceil(16)))
            } else {
                (p.stride, u64::from(p.stride) * u64::from(self.size[1]))
            }
        } else if matches!(self.source, TextureSource::UTiled(_)) {
            let l = utiled::level(self.size, mip)?;
            (l.pitch * 16, u64::from(l.bytes))
        } else if let Some(level) = self.external(mip) {
            let span = level.range(self.size, mip, self.format()?)?;
            (level.row_pitch, span.end - span.start)
        } else {
            let level = upload::layout(self.size, mip, self.format()?)?;
            (level.pitch, u64::from(level.bytes))
        };
        if strides as u32 != pitch || strides >> 32 != bytes {
            return Err(invalid("texture surface row or layer stride mismatch"));
        }
        // The stride in the descriptor is for one slice. Keep every slice
        // resident in the JS1 and JS0 graphs, including padding on the last row.
        let depth = match self.source {
            TextureSource::Volume(_, _, d) => u64::from(d),
            _ => 1,
        };
        Ok((tagged & !63, bytes * depth))
    }

    pub fn descriptor(self) -> io::Result<[u8; TEXTURE_BYTES]> {
        self.descriptor_with_features([0; 4])
    }
    pub fn descriptor_with_features(self, features: [u64; 4]) -> io::Result<[u8; TEXTURE_BYTES]> {
        self.check_owner(self.mapping.file, self.mapping, self.separate_storage())?;
        let gpu = self.mapping.gpu_va;
        let count = usize::from(self.levels);
        let layers = self.layers();
        let format = self.format()?;
        let tiled = matches!(self.source, TextureSource::UTiled(_));
        let afbc = matches!(self.source, TextureSource::Afbc(_));
        let allocation =
            if let TextureSource::Array(_, _, n) | TextureSource::Volume(_, _, n) = self.source {
                let limit = if matches!(self.source, TextureSource::Volume(..)) {
                    2048
                } else {
                    MAX_MIPS
                };
                if count != 1 || n == 0 || usize::from(n) > limit {
                    return Err(invalid("invalid layered texture layout"));
                }
                let lvl = upload::layout(self.size, 0, format)?;
                (sampled::PIXELS as u32)
                    .checked_add(
                        lvl.bytes
                            .checked_mul(u32::from(n))
                            .ok_or_else(|| invalid("array storage overflow"))?,
                    )
                    .ok_or_else(|| invalid("array storage overflow"))?
            } else if tiled {
                if self.clamped {
                    return Err(invalid("invalid tiled upload interpretation"));
                }
                utiled_texture_bytes(self.size, count)?
            } else if afbc {
                if self.clamped {
                    return Err(invalid("invalid AFBC upload interpretation"));
                }
                utiled::afbc_texture_bytes(self.size, count)?
            } else {
                upload::chain_size(self.size, count, self.sampler, self.clamped, format)?
            };
        if self.mapping.size < TEXTURE_BYTES as u64 || self.plane().is_some() && count != 1 {
            return Err(invalid(
                "expected one external level and a complete descriptor",
            ));
        }
        let mut surfaces = [Surface {
            gpu: 0,
            bytes: 0,
            layout: Layout::Linear { pitch: 0 },
        }; MAX_MIPS];
        if let Some(plane) = self.plane() {
            if (self.srgb && plane.depth_pair)
                || !matches!(
                    (format, self.srgb),
                    (
                        Format::Rgba8 | Format::Bgra8 | Format::Rgbx8 | Format::Bgrx8,
                        _
                    ) | (
                        Format::R8Unorm
                            | Format::Rg8Unorm
                            | Format::Rgb565
                            | Format::Rgba4444
                            | Format::Rg16Float
                            | Format::Rgba16Float
                            | Format::Z16
                            | Format::Z24X8,
                        false
                    )
                )
            {
                return Err(invalid("unsupported linear texture plane format"));
            }
            let offset = u64::from(plane.offset);
            surfaces[0] = Surface {
                gpu: plane
                    .mapping
                    .gpu_va
                    .checked_add(offset)
                    .ok_or_else(|| invalid("texture address overflow"))?,
                bytes: plane
                    .mapping
                    .size
                    .checked_sub(offset)
                    .ok_or_else(|| invalid("offset past sampled plane"))?,
                layout: plane.layout.to_bifrost(plane.stride),
            };
        } else if let TextureSource::Mips(source, format, levels) = self.source {
            validate_mips(self.size, &levels[..count], format, source.size)?;
            for (i, s) in surfaces[..count].iter_mut().enumerate() {
                let level = levels[i];
                let span = level.range(self.size, i, format)?;
                *s = Surface {
                    gpu: source
                        .gpu_va
                        .checked_add(span.start)
                        .ok_or_else(|| invalid("external mip address overflow"))?,
                    bytes: span.end - span.start,
                    layout: Layout::Linear {
                        pitch: level.row_pitch,
                    },
                };
            }
        } else if let TextureSource::Volume(_, _, depth) = self.source {
            let upload = self.separate_storage().unwrap_or(self.mapping);
            if upload.size < u64::from(allocation) {
                return Err(invalid("incomplete volume storage"));
            }
            let lvl = upload::layout(self.size, 0, format)?;
            let surface = Surface {
                gpu: upload
                    .gpu_va
                    .checked_add(sampled::PIXELS as u64)
                    .ok_or_else(|| invalid("volume address overflow"))?,
                bytes: u64::from(lvl.bytes) * u64::from(depth),
                layout: Layout::Linear { pitch: lvl.pitch },
            };
            return Texture2D {
                size: self.size,
                format,
                srgb: self.srgb,
                mips: &[surface],
            }
            .encode_volume_with_features(gpu, self.sampler, self.params, features, depth)
            .map_err(io::Error::other);
        } else if let TextureSource::Array(_, _, n) = self.source {
            let upload = self.separate_storage().unwrap_or(self.mapping);
            if upload.size < u64::from(allocation) {
                return Err(invalid("incomplete array storage"));
            }
            let lvl = upload::layout(self.size, 0, format)?;
            let mut offset = sampled::PIXELS as u64;
            for s in surfaces[..usize::from(n)].iter_mut() {
                *s = Surface {
                    gpu: upload
                        .gpu_va
                        .checked_add(offset)
                        .ok_or_else(|| invalid("array layer address overflow"))?,
                    bytes: u64::from(lvl.bytes),
                    layout: Layout::Linear { pitch: lvl.pitch },
                };
                offset += u64::from(lvl.bytes);
            }
            return Texture2D {
                size: self.size,
                format,
                srgb: self.srgb,
                mips: &surfaces[..usize::from(n)],
            }
            .encode_array_with_features(gpu, self.sampler, self.params, features, layers)
            .map_err(io::Error::other);
        } else {
            let upload = self.separate_storage().unwrap_or(self.mapping);
            if upload.size < u64::from(allocation) {
                return Err(invalid("incomplete mip storage"));
            }
            let mut offset = if afbc {
                sampled::AFBC_PIXELS as u64
            } else if tiled {
                sampled::UTILED_PIXELS as u64
            } else {
                sampled::PIXELS as u64
            };
            for (i, s) in surfaces[..count].iter_mut().enumerate() {
                if afbc {
                    let mw = (self.size[0] >> i).max(1);
                    let mh = (self.size[1] >> i).max(1);
                    let lay =
                        g31_bifrost::afbc_tiled_layout([mw, mh], 4).map_err(io::Error::other)?;
                    *s = Surface {
                        gpu: upload
                            .gpu_va
                            .checked_add(offset)
                            .ok_or_else(|| invalid("AFBC mip address overflow"))?,
                        bytes: u64::from(lay.total_bytes),
                        layout: Layout::AfbcTiled { ytr: true },
                    };
                    offset += u64::from(lay.total_bytes);
                    continue;
                }
                let upload::Level {
                    pitch,
                    bytes: length,
                    ..
                } = if tiled {
                    utiled::level(self.size, i)?
                } else {
                    upload::layout(self.size, i, format)?
                };
                *s = Surface {
                    gpu: upload
                        .gpu_va
                        .checked_add(offset)
                        .ok_or_else(|| invalid("mip address overflow"))?,
                    bytes: u64::from(length),
                    layout: if tiled {
                        Layout::UTiled { pitch }
                    } else {
                        Layout::Linear { pitch }
                    },
                };
                offset += u64::from(length);
            }
        }
        if self.plane().is_some_and(|p| p.depth_pair) {
            if self.sampler != Sampler::NEAREST
                || self.params != SamplerParams::default()
                || format != Format::Rgba8
            {
                return Err(invalid("invalid D24S8 view"));
            }
            return g31_bifrost::texture::depth_stencil_views(gpu, self.size, surfaces[0])
                .map_err(io::Error::other);
        }
        Texture2D {
            size: self.size,
            format,
            srgb: self.srgb,
            mips: &surfaces[..count],
        }
        .encode_with_features(gpu, self.sampler, self.params, features)
        .map_err(io::Error::other)
    }
}

#[cfg(test)]
fn chain_size(size: [u32; 2], count: usize, sampler: Sampler, clamped: bool) -> io::Result<u32> {
    upload::chain_size(size, count, sampler, clamped, Format::Rgba8)
}
#[cfg(test)]
fn upload_image(info: TextureInfo, levels: &[(&[u8], usize)]) -> io::Result<Vec<u8>> {
    if info.separate_storage().is_some() || levels.len() != usize::from(info.levels) {
        return Err(invalid("mip layout mismatch"));
    }
    let plan = upload::Upload::new(
        info.size,
        levels,
        info.format()?,
        info.sampler,
        info.clamped,
    )?;
    let mut data = vec![0; plan.bytes as usize];
    plan.write(&mut data, &info.descriptor()?);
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
        self.upload_tight(
            size,
            levels,
            sampler,
            SamplerParams::default(),
            false,
            (Format::Rgba8, false),
        )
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
        self.upload_levels_clamped_with_params(size, levels, sampler, SamplerParams::default())
    }

    /// Upload an explicitly bounded mip chain with its initial sampling state.
    pub fn upload_levels_clamped_with_params(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        self.upload_levels_with_encoding(size, levels, sampler, params, false)
    }

    /// Upload exactly the accessible levels in tightly packed RGBA8 form.
    /// Expand RGB8 with opaque alpha before calling. For sRGB input, keep
    /// the encoded bytes unchanged and let the texture unit decode RGB.
    /// Upload a `1..=MAX_MIPS`-layer 2D texture array (or 6-face cubemap stored
    /// as a 6-layer 2D array) in tightly packed linear rows.
    pub fn upload_array_with_format(
        &self,
        size: [u32; 2],
        layers: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: Format,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        if layers.is_empty() || layers.len() > MAX_MIPS {
            return Err(invalid("unsupported 2D array layer count"));
        }
        let source = TextureSource::Array(None, format, layers.len() as u16);
        self.upload_slices(size, layers, sampler, params, source, srgb)
    }

    /// A volume is one linear surface with continuous Z coordinates. Keep
    /// slices adjacent at the padded row pitch, even with a single slice.
    pub fn upload_volume_with_format(
        &self,
        size: [u32; 2],
        slices: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: Format,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        if !(1..=2048).contains(&slices.len())
            || matches!(format, Format::Block(_) | Format::Z16 | Format::Z24X8)
        {
            return Err(invalid("unsupported volume format or depth"));
        }
        let source = TextureSource::Volume(None, format, slices.len() as u16);
        self.upload_slices(size, slices, sampler, params, source, srgb)
    }

    fn upload_slices(
        &self,
        size: [u32; 2],
        layers: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        source: TextureSource,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        let format = match source {
            TextureSource::Array(_, format, _) | TextureSource::Volume(_, format, _) => format,
            _ => return Err(invalid("expected a layered texture")),
        };
        upload::available(self.info(), format, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        let lvl = upload::layout(size, 0, format)?;
        let expected_layer = (lvl.row as usize)
            .checked_mul(lvl.rows as usize)
            .ok_or_else(|| invalid("array layer byte size overflow"))?;
        for layer in layers {
            if layer.len() != expected_layer {
                return Err(invalid("array layer byte length mismatch"));
            }
        }
        let total_bytes = (sampled::PIXELS as u32)
            .checked_add(
                lvl.bytes
                    .checked_mul(layers.len() as u32)
                    .ok_or_else(|| invalid("array storage overflow"))?,
            )
            .ok_or_else(|| invalid("array storage overflow"))?;
        let mut buffer = self.allocate(total_bytes, MemoryKind::Data)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: true,
            srgb,
            sampler,
            params,
            source,
        };
        let desc = info.descriptor_with_features(self.info().texture_features)?;
        // Populate the private mapping directly. Large volumes otherwise
        // require an extra CPU copy of every padded slice at once.
        buffer.initialize_data(total_bytes, |dst| {
            dst[..TEXTURE_BYTES].copy_from_slice(&desc);
            dst[TEXTURE_BYTES..sampled::PIXELS].fill(0);
            let slices = dst[sampled::PIXELS..].chunks_exact_mut(lvl.bytes as usize);
            for (slice, layer) in slices.zip(layers) {
                let src_rows = layer.chunks_exact(lvl.row as usize);
                for (row, src) in slice.chunks_exact_mut(lvl.pitch as usize).zip(src_rows) {
                    row[..src.len()].copy_from_slice(src);
                    row[src.len()..].fill(0);
                }
            }
        })?;
        Ok(SampledImage {
            second: None,
            buffer,
            source: None,
            info,
            attachment_load: false,
        })
    }

    pub fn upload_levels_with_encoding(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        self.upload_levels_with_format(size, levels, sampler, params, Format::Rgba8, srgb)
    }

    fn upload_tight(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        clamped: bool,
        encoding: (Format, bool),
    ) -> io::Result<SampledImage> {
        let pitched = upload::tight(size, levels, encoding.0)?;
        self.upload_pitched(
            size,
            &pitched[..levels.len()],
            sampler,
            params,
            clamped,
            encoding,
        )
    }

    /// Each tuple is a source byte slice and its row pitch in bytes. Only
    /// visible texels are read. Padding after the last row is optional.
    pub fn upload_pitched_levels(
        &self,
        size: [u32; 2],
        levels: &[(&[u8], usize)],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        self.upload_pitched(
            size,
            levels,
            sampler,
            SamplerParams::default(),
            false,
            (Format::Rgba8, false),
        )
    }

    fn upload_pitched(
        &self,
        size: [u32; 2],
        levels: &[(&[u8], usize)],
        sampler: Sampler,
        params: SamplerParams,
        clamped: bool,
        (format, srgb): (Format, bool),
    ) -> io::Result<SampledImage> {
        upload::available(self.info(), format, srgb, sampler)?;
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        let plan = upload::Upload::new(size, levels, format, sampler, clamped)?;
        let mut buffer = self.allocate_tex_upload(plan.bytes)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: levels.len() as u8,
            clamped,
            srgb,
            sampler,
            params,
            source: TextureSource::Inline(format),
        };
        let descriptor = info.descriptor_with_features(self.info().texture_features)?;
        buffer.initialize_data(plan.bytes, |out| plan.write(out, &descriptor))?;
        Ok(SampledImage {
            second: None,
            buffer,
            source: None,
            info,
            attachment_load: false,
        })
    }

    /// Reuse the exact pixel allocation with different sampler state.
    /// Only the new header, sampler and level pointers are uploaded. Prior
    /// views remain immutable and external image synchronization is unchanged.
    pub fn resample(
        &self,
        image: &SampledImage,
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        image.validate(self)?;
        if image.second.is_some() {
            return Err(invalid("resample individual views before pairing"));
        }
        let old = image.info;
        if old.texels().is_some() {
            return Err(invalid("buffer textures have no sampler state"));
        }
        if old.plane().is_some_and(|p| p.depth_pair) {
            return Err(invalid("depth restore requires its fixed sampler"));
        }
        if sampler == old.sampler && params == old.params {
            old.descriptor_with_features(self.info().texture_features)?;
            return Ok(image.clone());
        }
        params
            .validate()
            .map_err(|_| invalid("invalid sampler parameters"))?;
        upload::available(self.info(), old.format()?, old.srgb, sampler)?;
        if matches!(old.source, TextureSource::UTiled(_)) {
            utiled_texture_bytes(old.size, usize::from(old.levels))?;
        } else if matches!(old.source, TextureSource::Afbc(_)) {
            utiled::afbc_texture_bytes(old.size, usize::from(old.levels))?;
        } else {
            upload::chain_size(
                old.size,
                usize::from(old.levels),
                sampler,
                old.clamped,
                old.format()?,
            )?;
        }
        let buffer = self.allocate_tex_upload(TEXTURE_BYTES as u32)?;
        let info = old.rebound(buffer.mapping(), sampler, params);
        let source = image.source.as_ref().unwrap_or(&image.buffer).clone();
        info.check_owner(self.id(), buffer.mapping(), Some(source.mapping()))?;
        buffer.write(
            0,
            &info.descriptor_with_features(self.info().texture_features)?,
        )?;
        Ok(SampledImage {
            second: None,
            buffer,
            source: Some(source),
            info,
            attachment_load: image.attachment_load,
        })
    }

    /// Retain a linear color plane in this render file without mapping or
    /// copying its contents. Supply the producer fence on draw. Sampling a
    /// plane with an active local writer returns WouldBlock. The descriptor
    /// stays idle between draws, with a read lease for each admitted JS0
    /// job until its physical retirement.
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

    fn cached_view_descriptor(
        &self,
        key: crate::ViewKey,
        size: [u32; 2],
        sampler: Sampler,
        plane: Plane,
    ) -> io::Result<(Buffer, TextureInfo)> {
        const MAX_VIEW_CACHE: usize = 128;
        if let Some(buffer) = {
            let mut cache = self.0.view_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.iter().position(|(k, _)| *k == key).map(|idx| {
                let bo = cache[idx].1.clone();
                if idx + 4 < cache.len() {
                    let entry = cache.remove(idx);
                    cache.push(entry);
                }
                bo
            })
        } {
            let info = TextureInfo {
                mapping: buffer.mapping(),
                size,
                levels: 1,
                clamped: false,
                srgb: key.srgb,
                sampler,
                params: SamplerParams::default(),
                source: TextureSource::Plane(plane),
            };
            return Ok((buffer, info));
        }
        let buffer = self.allocate_tex_upload(TEXTURE_BYTES as u32)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: false,
            srgb: key.srgb,
            sampler,
            params: SamplerParams::default(),
            source: TextureSource::Plane(plane),
        };
        buffer.write(0, &info.descriptor()?)?;
        buffer.seal();
        let mut cache = self.0.view_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = cache.iter().position(|(k, _)| *k == key) {
            cache.remove(idx);
        } else if cache.len() >= MAX_VIEW_CACHE {
            cache.remove(0);
        }
        cache.push((key, buffer.clone()));
        Ok((buffer, info))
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
        if !bo.transfer_data() {
            return Err(invalid("expected a valid data plane"));
        }
        // An EGL image can outlive its original render context. GEM names
        // and GPU addresses are meaningful only in the submitting file.
        // PRIME import installs a new local mapping of the same storage.
        let local = if bo.file_id() == self.id() {
            bo.clone()
        } else {
            use std::os::fd::AsFd;
            let fd = bo.export()?;
            let imported = self.import(fd.as_fd())?;
            imported.set_storage_layout(bo.storage_layout());
            imported.set_target_format(bo.target_format());
            imported
        };
        let layout = local.storage_layout();
        let mapping = local.mapping();
        let (fmt, srgb) = fourcc(format)?;
        let plane = Plane {
            depth_pair: false,
            layout,
            mapping,
            offset,
            stride,
            format: fmt,
        };
        let key = crate::ViewKey {
            gpu_va: mapping.gpu_va,
            bo_size: mapping.size,
            offset,
            size,
            stride,
            format: fmt,
            srgb,
            layout,
            sampler,
            depth_pair: false,
        };
        let (buffer, info) = self.cached_view_descriptor(key, size, sampler, plane)?;
        Ok(SampledImage {
            second: None,
            buffer,
            source: Some(local),
            info,
            attachment_load: false,
        })
    }
    pub(super) fn depth_pair(
        &self,
        bo: &Buffer,
        offset: u32,
        size: [u32; 2],
        stride: u32,
    ) -> io::Result<SampledImage> {
        if bo.file_id() != self.id() || !bo.transfer_data() {
            return Err(invalid("foreign depth snapshot"));
        }
        let layout = bo.storage_layout();
        let mapping = bo.mapping();
        let plane = Plane {
            depth_pair: true,
            layout,
            mapping,
            offset,
            stride,
            format: Format::Rgba8,
        };
        let key = crate::ViewKey {
            gpu_va: mapping.gpu_va,
            bo_size: mapping.size,
            offset,
            size,
            stride,
            format: Format::Rgba8,
            srgb: false,
            layout,
            sampler: Sampler::NEAREST,
            depth_pair: true,
        };
        let (buffer, info) = self.cached_view_descriptor(key, size, Sampler::NEAREST, plane)?;
        Ok(SampledImage {
            second: None,
            buffer,
            source: Some(bo.clone()),
            info,
            attachment_load: true,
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
    fn volume_rebinding_preserves_one_pointer_and_the_full_padded_span() {
        let extent = [7, 3];
        let bytes = 64 * 3 * 16;
        let volume = TextureInfo {
            size: extent,
            source: TextureSource::Volume(None, Format::Rgba8, 16),
            clamped: true,
            ..TextureInfo::probe(SRC)
        };
        let d = volume.descriptor().unwrap();
        let ptr = SRC.gpu_va + sampled::PIXELS as u64;
        assert_eq!(volume.layers(), 1);
        assert_eq!(read(&d, 64), ptr as u32);
        assert_eq!((read(&d, 72), read(&d, 76)), (64, 192));
        assert_eq!(
            volume.mip_span(0, ptr, (192 << 32) | 64).unwrap(),
            (ptr, bytes)
        );
        assert!(volume.mip_span(0, ptr, (bytes << 32) | 64).is_err());
        assert!(volume.mip_span(1, ptr, (192 << 32) | 64).is_err());
        let rebound = volume.rebound(
            BO,
            Sampler::NEAREST,
            SamplerParams {
                wrap_r: Wrap::Repeat,
                ..Default::default()
            },
        );
        assert_eq!(rebound.separate_storage(), Some(SRC));
        let desc = rebound.descriptor().unwrap();
        assert_eq!(desc[64..], d[64..]);
        assert_eq!(read(&desc, 32) >> 8 & 15, 8);
        let short = TextureInfo {
            mapping: Mapping {
                size: sampled::PIXELS as u64 + bytes - 1,
                ..SRC
            },
            ..volume
        };
        assert!(short.descriptor().is_err());
    }

    #[test]
    fn fixed_lod_changes_only_effective_filters_of_the_rebound_view() {
        let sampler = Sampler {
            mag: Filter::Linear,
            mip: Some(Filter::Nearest),
            ..Sampler::NEAREST
        };
        let upload = TextureInfo {
            clamped: true,
            sampler,
            ..TextureInfo::probe(SRC)
        };
        let original = upload.descriptor().unwrap();
        for (lod, bits) in [(-1., 0), (0., 0), (1. / 1024., 3), (1., 3)] {
            let params = SamplerParams {
                min_lod: lod,
                max_lod: lod,
                ..Default::default()
            };
            let view = upload.rebound(BO, sampler, params);
            let descriptor = view.descriptor().unwrap();
            assert_eq!((read(&descriptor, 32) >> 27) & 3, bits);
            assert_eq!(view.sampler, sampler);
            assert_eq!(view.params, params);
            assert_eq!(view.separate_storage(), Some(SRC));
            assert_eq!(descriptor[64..], original[64..]);
        }
        assert_eq!((read(&original, 32) >> 27) & 3, 1);
        assert_eq!(upload.descriptor().unwrap(), original);
    }

    #[test]
    fn srgb_is_an_owned_texture_attribute_and_does_not_rewrite_pixels() {
        let info = TextureInfo {
            size: [4, 2],
            levels: 2,
            clamped: true,
            srgb: true,
            sampler: Sampler {
                mip: Some(Filter::Linear),
                ..clamp(true)
            },
            ..TextureInfo::probe(SRC)
        };
        // Encoded RGB, including expanded opaque RGB8 and fractional alpha.
        let pixels = [11, 43, 173, 255, 128, 97, 241, 64].repeat(4);
        let mip = [188, 100, 17, 33, 63, 0, 3, 255];
        let levels = [(pixels.as_slice(), 16), (mip.as_slice(), 8)];
        let srgb = upload_image(info, &levels).unwrap();
        let linear = upload_image(
            TextureInfo {
                srgb: false,
                ..info
            },
            &levels,
        )
        .unwrap();
        assert_eq!(read(&srgb, 0), 0x6ec0_0022);
        assert_eq!(read(&linear, 0), 0x2ec0_0022);
        assert_eq!(srgb[4..], linear[4..]);
        assert_eq!(srgb[320..336], pixels[..16]);
        assert_eq!(srgb[384..400], pixels[16..]);
        assert_eq!(srgb[448..456], mip);
        let view = info.rebound(BO, Sampler::NEAREST, SamplerParams::default());
        let descriptor = view.descriptor().unwrap();
        assert_eq!(read(&descriptor, 0), 0x6ec0_0022);
        assert_eq!(read(&descriptor, 32) & (1 << 22), 0); // sRGB override disabled
        assert_eq!(descriptor[64..], srgb[64..TEXTURE_BYTES]);
        assert_eq!(view.separate_storage(), Some(SRC));
    }

    #[test]
    fn depth_restore_cannot_opt_in_to_srgb_while_color_planes_may() {
        for depth_pair in [false, true] {
            let original = TextureInfo {
                source: TextureSource::Plane(Plane {
                    depth_pair,
                    layout: crate::StorageLayout::Linear,
                    mapping: SRC,
                    format: Format::Rgba8,
                    stride: 64,
                    offset: 0,
                }),
                ..TextureInfo::probe(BO)
            };
            original.descriptor().unwrap();
            let srgb_res = TextureInfo {
                srgb: true,
                ..original
            }
            .descriptor();
            if depth_pair {
                assert_eq!(srgb_res.unwrap_err().kind(), io::ErrorKind::InvalidInput);
            } else {
                assert!(srgb_res.is_ok());
            }
        }
    }

    #[test]
    fn sampler_views_reuse_the_original_levels_and_their_limits() {
        let original = TextureInfo {
            size: [13, 9],
            levels: 2,
            clamped: true,
            ..TextureInfo::probe(SRC)
        };
        let base = original.descriptor().unwrap();
        let sampler = Sampler {
            mip: Some(Filter::Linear),
            ..clamp(true)
        };
        let params = SamplerParams {
            min_lod: 0.25,
            max_lod: 1.5,
            bias: -0.5,
            ..Default::default()
        };
        let desc = Mapping {
            size: TEXTURE_BYTES as u64,
            ..BO
        };
        let view = original.rebound(desc, sampler, params);
        let b = view.descriptor().unwrap();
        assert_eq!(view.separate_storage(), Some(SRC));
        assert_eq!(read(&b, 16), 0x0300_0040);
        assert_eq!(read(&b, 36), 0x0100_0040);
        assert_eq!(read(&b, 40), 0xff80);
        assert_eq!((read(&b, 64), read(&b, 80)), (0x0400_0140, 0x0400_0380));
        assert_eq!(&b[64..], &base[64..]);
        let next = Mapping {
            handle: 8,
            gpu_va: 0x0500_0000,
            reservation: 8,
            ..desc
        };
        let changed = view.rebound(next, Sampler::NEAREST, SamplerParams::default());
        assert_eq!(changed.separate_storage(), Some(SRC));
        assert_eq!(&changed.descriptor().unwrap()[32..], &base[32..]);
        assert_eq!(original.descriptor().unwrap(), base);
        assert!(upload_image(view, &[(&[0; 468], 52), (&[0; 96], 24)]).is_err());
        assert!(
            TextureInfo {
                clamped: false,
                ..view
            }
            .descriptor()
            .is_err()
        );
        assert!(
            TextureInfo {
                source: TextureSource::Levels(Mapping { size: 1151, ..SRC }, Format::Rgba8),
                ..view
            }
            .descriptor()
            .is_err()
        );
    }

    #[test]
    fn separate_sampler_requires_both_exact_local_bo_generations() {
        let original = TextureInfo::probe(SRC);
        let view = original.rebound(BO, clamp(true), SamplerParams::default());
        assert!(view.check_owner(1, BO, Some(SRC)).is_ok());
        assert!(view.check_owner(2, BO, Some(SRC)).is_err());
        assert!(view.check_owner(1, BO, None).is_err());
        assert!(
            view.check_owner(
                1,
                Mapping {
                    generation: 2,
                    ..BO
                },
                Some(SRC)
            )
            .is_err()
        );
        for mismatched in [
            Mapping {
                generation: 2,
                ..SRC
            },
            Mapping { file: 2, ..SRC },
            Mapping {
                gpu_va: 0x0700_0000,
                ..SRC
            },
            Mapping { size: 1000, ..SRC },
            BO,
        ] {
            assert!(view.check_owner(1, BO, Some(mismatched)).is_err());
        }
        for bad in [SRC, Mapping { file: 2, ..BO }, Mapping { size: 303, ..BO }] {
            assert!(
                original
                    .rebound(bad, clamp(false), SamplerParams::default())
                    .descriptor()
                    .is_err()
            );
        }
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
            srgb: false,
            params: SamplerParams::default(),
            source: TextureSource::Inline(Format::Rgba8),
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
            srgb: false,
            sampler,
            params: SamplerParams::default(),
            source: TextureSource::Inline(Format::Rgba8),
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
                srgb: false,
                sampler,
                params: SamplerParams::default(),
                source: TextureSource::Plane(Plane {
                    layout: crate::StorageLayout::Linear,
                    depth_pair: false,
                    mapping: SRC,
                    offset: 192,
                    stride: 128,
                    format: fourcc(u32::from_le_bytes(four)).unwrap().0,
                }),
            };
            let bytes = info.descriptor().unwrap();
            assert_eq!(read(&bytes, 0), 0x2ec00022 | (order << 10));
            assert_eq!(read(&bytes, 4), 0x0006000c);
            assert_eq!(read(&bytes, 32), 0x4e28c901);
            assert_eq!(read(&bytes, 64), 0x040000c0);
            assert_eq!(read(&bytes, 72), 128);
            assert_eq!(read(&bytes, 76), 896);
            let swapped = info.rebound(
                Mapping {
                    handle: 8,
                    reservation: 8,
                    gpu_va: 0x0500_0000,
                    ..BO
                },
                Sampler {
                    wrap: [Wrap::Border; 2],
                    ..sampler
                },
                SamplerParams {
                    border: [0.25, 0.5, 0.75, 1.],
                    ..Default::default()
                },
            );
            let updated = swapped.descriptor().unwrap();
            assert_eq!(swapped.separate_storage(), Some(SRC));
            assert_eq!(&updated[..16], &bytes[..16]);
            assert_eq!(read(&updated, 16), 0x0500_0040);
            assert_eq!(read(&updated, 48), 0x3e80_0000);
            assert_eq!(&updated[64..], &bytes[64..]);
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
            srgb: false,
            sampler: clamp(false),
            params: SamplerParams::default(),
            source: TextureSource::Inline(Format::Rgba8),
        };
        let data: [u8; 24] = std::array::from_fn(|i| i as u8);
        let b = upload_image(info, &[(&data, 12)]).unwrap();
        let dst = &b[sampled::PIXELS..];
        assert_eq!(&dst[..12], &data[..12]);
        assert_eq!(&dst[64..76], &data[12..]);
        assert!(dst[12..64].iter().all(|&n| n == 0));
        assert!(upload_image(info, &[(&data[..23], 12)]).is_err());
        for (offset, stride) in [(1, 64), (0, 12), (4032, 64), (0, u32::MAX)] {
            info.source = TextureSource::Plane(Plane {
                layout: crate::StorageLayout::Linear,
                depth_pair: false,
                mapping: SRC,
                offset,
                stride,
                format: Format::Rgba8,
            });
            assert!(info.descriptor().is_err());
        }
        info.source = TextureSource::Inline(Format::Rgba8);
        info.sampler.mip = Some(Filter::Linear);
        assert!(info.descriptor().is_err());
    }
}
