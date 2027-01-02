//! Per-share-group texture names and per-context units. A recording pins the
//! selected image and sampler together. A subsequent upload may mutate a
//! unique CPU store, but never an in-flight or externally owned generation.
mod blocks;
mod buffer;
mod convert;
mod depths;
mod floats;
pub(super) mod image;
mod integers;
mod layers;
pub(super) use buffer::{TEXELS as MAX_TEXELS, TexelCache, capture_texels, texel_extent};
pub(super) use depths::{Depths, canonical_depth_format, is_depth_format};
pub(super) use floats::Floats;
#[cfg(test)]
use floats::f16_to_f32;
use floats::f32_to_f16;
pub(super) use integers::{Integers, of_raw_target, raw_target};
pub(super) use layers::{MAX_LAYERS, Place, layer};
pub(super) mod copy;
pub(super) fn compressed_formats(client: Client) -> impl Iterator<Item = u32> {
    blocks::formats(client)
}
pub(super) mod asked;
pub(super) mod given;
mod parameter;
pub(super) mod readback;
mod sampler;
mod srgb;
mod stencil;
mod stored;
mod ten;
pub(super) mod texels;
use super::framebuffer::{Plane, synchronize};
use super::{
    dispatch::{current, within},
    objects::*,
};
use crate::interop::{self, Image};
use g31_linux::ClearColor;
use g31_linux::{
    Border, Device, Filter, Packing, SampledImage, Sampler, SamplerParams, TexelClass, Wrap,
};
#[cfg(test)]
use integers::RED_INTEGER;
use parameter::Params;
pub(super) use parameter::Value;
use std::{
    collections::HashMap,
    ffi::c_void,
    ptr::null,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};
use stored::Stored;

const INVALID_ENUM: u32 = 0x500;
const TARGET: u32 = 0x0de1;
const TEXTURE_CUBE_MAP: u32 = 0x8513;
const TEXTURE_CUBE_MAP_POSITIVE_X: u32 = 0x8515;
const TEXTURE_CUBE_MAP_NEGATIVE_Z: u32 = 0x851a;
const TEXTURE_2D_ARRAY: u32 = 0x8c1a;
const TEXTURE_3D: u32 = 0x806f;
const MAX_3D: i32 = 2048;
pub(super) const VOLUME: u32 = TEXTURE_3D;
pub(super) const UNIT0: u32 = 0x84c0;
pub(super) const UNITS: usize = 48;
/// Those of desktop OpenGL, whose old functions have a bit for each.
pub(super) const OLD_UNITS: usize = 32;
/// One of something for each unit.
struct Each<T>([T; UNITS]);
impl<T: Default> Default for Each<T> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| T::default()))
    }
}
impl<T> std::ops::Deref for Each<T> {
    type Target = [T; UNITS];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> std::ops::DerefMut for Each<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
/// How many of them a client has.
fn units(client: Client) -> usize {
    match client {
        Client::Es => UNITS,
        Client::Desktop => OLD_UNITS,
    }
}
const RGBA: u32 = 0x1908;
const RGBA8: u32 = 0x8058;
pub(super) const R32I: u32 = 0x8235;
pub(super) const R32UI: u32 = 0x8236;
pub(super) const R16F: u32 = 0x822d;
pub(super) const RG16F: u32 = 0x822f;
const RGB16F: u32 = 0x881b;
pub(super) const RGBA16F: u32 = 0x881a;
pub(super) const R32F: u32 = 0x822e;
pub(super) const RG32F: u32 = 0x8230;
pub(super) const RGB32F: u32 = 0x8815;
pub(super) const RGBA32F: u32 = 0x8814;
pub(super) const RGB10_A2: u32 = 0x8059;
pub(super) const R11F_G11F_B10F: u32 = 0x8c3a;
pub(super) const RGB9_E5: u32 = 0x8c3d;
pub(super) const R8_SNORM: u32 = 0x8f94;
pub(super) const RG8_SNORM: u32 = 0x8f95;
pub(super) const RGB8_SNORM: u32 = 0x8f96;
pub(super) const RGBA8_SNORM: u32 = 0x8f97;
const R16: u32 = 0x822a;
const RG16: u32 = 0x822c;
const RGB16: u32 = 0x8054;
const RGBA16: u32 = 0x805b;
const R16_SNORM: u32 = 0x8f98;
const RG16_SNORM: u32 = 0x8f99;
const RGB16_SNORM: u32 = 0x8f9a;
const RGBA16_SNORM: u32 = 0x8f9b;
const ALPHA32F: u32 = 0x8816;
const LUMINANCE32F: u32 = 0x8818;
const LUMINANCE_ALPHA32F: u32 = 0x8819;
const ALPHA16F: u32 = 0x881c;
const LUMINANCE16F: u32 = 0x881e;
const LUMINANCE_ALPHA16F: u32 = 0x881f;
const BYTE: u32 = 0x1400;
const SHORT: u32 = 0x1402;
const HALF_FLOAT: u32 = 0x140b;
const UNSIGNED_INT_2_10_10_10_REV: u32 = 0x8368;
const UNSIGNED_INT_10F_11F_11F_REV: u32 = 0x8c3b;
const UNSIGNED_INT_5_9_9_9_REV: u32 = 0x8c3e;
const INT: u32 = 0x1404;
const UINT: u32 = 0x1405;
const R8: u32 = 0x8229;
const RG8: u32 = 0x822b;
const RGB8: u32 = 0x8051;
pub(super) const SRGB8: u32 = 0x8c41;
const SRGB8_ALPHA8: u32 = 0x8c43;
/// Only red, or red and green, in sRGB.
const SR8: u32 = 0x8fbd;
const SRG8: u32 = 0x8fbe;
const ALPHA: u32 = 0x1906;
const LUMINANCE: u32 = 0x1909;
const LUMINANCE_ALPHA: u32 = 0x190a;
pub(super) const RGB: u32 = 0x1907;
const BGRA: u32 = 0x80e1;
const BGRA8: u32 = 0x93a1;

/// The format that stands for the one that an application asks for. Textures
/// and renderbuffers keep red first. The order of `GL_EXT_texture_format_BGRA8888`
/// matters only for pixels on their way in and out.
pub(super) fn kept_as(client: Client, internal: u32) -> u32 {
    match internal {
        _ if client != Client::Es => internal,
        BGRA => RGBA,
        BGRA8 => RGBA8,
        // The older formats with a size, and ten bits without an alpha.
        0x803c => ALPHA,
        0x8040 => LUMINANCE,
        0x8043 | 0x8045 => LUMINANCE_ALPHA,
        0x8052 => RGB,
        _ => internal,
    }
}
const RED: u32 = 0x1903;
const RG: u32 = 0x8227;
const U8: u32 = 0x1401;
const UNSIGNED_SHORT_4_4_4_4: u32 = 0x8033;
const UNSIGNED_SHORT_5_5_5_1: u32 = 0x8034;
const UNSIGNED_SHORT_5_6_5: u32 = 0x8363;
const RGBA4: u32 = 0x8056;
const RGB5_A1: u32 = 0x8057;
const RGB565: u32 = 0x8d62;
const U16: u32 = 0x1403;
const FLOAT: u32 = 0x1406;
const UNSIGNED_INT_24_8: u32 = 0x84fa;
const FLOAT_32_UNSIGNED_INT_24_8_REV: u32 = 0x8dad;
pub(super) const DEPTH_COMPONENT: u32 = 0x1902;
pub(super) const DEPTH_STENCIL: u32 = 0x84f9;
const DEPTH16: u32 = 0x81a5;
const DEPTH24: u32 = 0x81a6;
const DEPTH32F: u32 = 0x8cac;
const D24S8: u32 = 0x88f0;
const D32FS8: u32 = 0x8cad;
pub(super) const MAX_STORAGE: usize = 256 << 20;
const NEAREST: i32 = 0x2600;
const LINEAR: i32 = 0x2601;
const REPEAT: i32 = 0x2901;
const CLAMP: i32 = 0x812f;
const MIRRORED: i32 = 0x8370;
const MAG_FILTER: u32 = 0x2800;
const MIN_FILTER: u32 = 0x2801;
const WRAP_S: u32 = 0x2802;
const WRAP_T: u32 = 0x2803;
const MAX_LEVEL: u32 = 0x813d;
const BASE_LEVEL: u32 = 0x813c;

struct Pixels {
    budget: Arc<AtomicUsize>,
    bytes: Stored,
    /// False only for storage `blank` defined without contents (TexImage
    /// with a null pointer, TexStorage) that nothing has written since.
    /// Any other storage counts as application data, whatever its values.
    written: bool,
}
impl Pixels {
    fn new(budget: &Arc<AtomicUsize>, size: [u32; 2]) -> Result<Self> {
        Self::level(budget, size, RGBA8)
    }
    /// Storage for a whole level. Texels take four bytes unless the format
    /// has a size of its own.
    fn level(budget: &Arc<AtomicUsize>, size: [u32; 2], internal: u32) -> Result<Self> {
        let len = (size[0] as usize)
            .checked_mul(size[1] as usize)
            .and_then(|v| v.checked_mul(host_bpp(internal)))
            .ok_or(OUT_OF_MEMORY)?;
        Self::allocate(budget, len)
    }
    /// The averages of a level above, which are RGBA8.
    fn below(budget: &Arc<AtomicUsize>, size: [u32; 2], above: &Arc<Level>) -> Result<Self> {
        let len = size[0] as usize * size[1] as usize * 4;
        Self::reserve(budget, len)?;
        Ok(Self {
            budget: budget.clone(),
            bytes: Stored::below(above, len),
            written: true,
        })
    }
    fn reserve(budget: &Arc<AtomicUsize>, len: usize) -> Result<()> {
        let reserve = || {
            budget.try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(len).filter(|n| *n <= MAX_STORAGE)
            })
        };
        if reserve().is_err() {
            drain_retired();
            reserve().map_err(|_| OUT_OF_MEMORY)?;
        }
        Ok(())
    }
    fn allocate(budget: &Arc<AtomicUsize>, len: usize) -> Result<Self> {
        Self::reserve(budget, len)?;
        let Some(bytes) = super::untouched(len) else {
            budget.fetch_sub(len, Ordering::AcqRel);
            return Err(OUT_OF_MEMORY);
        };
        Ok(Self {
            budget: budget.clone(),
            bytes: bytes.into(),
            written: true,
        })
    }
    /// What a level without alpha has before something is written to it.
    fn make_opaque(&mut self, internal: u32) {
        if native_bpp(internal).is_none()
            && !is_depth_format(internal)
            && components(internal) < 4
            && !matches!(internal, ALPHA | LUMINANCE_ALPHA)
        {
            for pixel in self.bytes.as_chunks_mut::<4>().0 {
                pixel[3] = 255;
            }
        }
    }
}
impl Drop for Pixels {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes.len(), Ordering::AcqRel);
    }
}
enum Source {
    Blocks(Pixels),
    Owned(Pixels),
    External(Arc<Image>),
    Rendered(Plane),
}
impl Source {
    fn buffer(&self) -> Option<&g31_linux::Buffer> {
        match self {
            Self::Rendered(p) => Some(&p.buffer),
            Self::External(img) => Some(&img.planes[0].buffer),
            Self::Owned(_) | Self::Blocks(_) => None,
        }
    }
}
struct Level {
    size: [u32; 2],
    internal: u32,
    source: Source,
    gpu: Mutex<Cache>,
    drawable: std::sync::OnceLock<bool>,
}
impl Level {
    fn new(size: [u32; 2], internal: u32, source: Source) -> Self {
        Self {
            size,
            internal,
            source,
            gpu: Mutex::default(),
            drawable: Default::default(),
        }
    }
    fn block(&self) -> Option<blocks::Spec> {
        blocks::spec(self.internal)
    }
    fn channels(&self) -> u32 {
        self.block()
            .map_or_else(|| components(self.internal), |spec| spec.channels())
    }
    fn srgb(&self) -> bool {
        matches!(self.internal, SRGB8 | SRGB8_ALPHA8 | SR8 | SRG8)
            || self.block().is_some_and(|info| info.srgb)
    }
    /// RGBA8 storage of a color without alpha. A pass leaves the fourth byte
    /// undefined, so it has to read as one. Raw formats have no spare byte.
    fn opaque(&self) -> bool {
        self.channels() < 4
            && !matches!(self.internal, ALPHA | LUMINANCE_ALPHA)
            && native_bpp(self.internal).is_none()
            && !is_depth_format(self.internal)
    }
    /// The color of a border as a texture of this format can have it.
    fn border(&self, color: Border, stencil: bool) -> Border {
        let mut color = match color {
            // All channels are the one that has the stencil.
            Border::Integer([s, ..]) if stencil => return Border::Integer([s; 4]),
            Border::Float([s, ..]) if stencil => return Border::Float([s; 4]),
            Border::Integer(mut color) => {
                let missing = [0, 0, 0, 1].into_iter().enumerate();
                for (i, missing) in missing.skip(self.channels() as usize) {
                    color[i] = missing;
                }
                return Border::Integer(color);
            }
            Border::Float(color) => color,
        };
        let components = self.channels() as usize;
        let [l, _, _, a] = color;
        match self.internal {
            ALPHA | ALPHA16F | ALPHA32F => color = [0., 0., 0., a],
            LUMINANCE | LUMINANCE16F | LUMINANCE32F => color = [l, l, l, 1.],
            LUMINANCE_ALPHA | LUMINANCE_ALPHA16F | LUMINANCE_ALPHA32F => color = [l, l, l, a],
            _ if components < 4 => {
                color[components..3].fill(0.);
                color[3] = 1.;
            }
            _ => (),
        }
        Border::Float(color)
    }
    // A mip chain must agree on its component type. Equal byte size
    // permits an image-unit view but does not establish mip completeness.
    fn same_mip_format(&self, other: &Self) -> bool {
        self.channels() == other.channels()
            && (!legacy_color(self.internal) && !legacy_color(other.internal)
                || self.internal == other.internal)
            && half_float_bpp(self.internal) == half_float_bpp(other.internal)
            && is_extended_format(self.internal) == is_extended_format(other.internal)
            && (!is_extended_format(self.internal) || self.internal == other.internal)
            && Depths::of(self.internal) == Depths::of(other.internal)
            && self.srgb() == other.srgb()
            && self.block() == other.block()
    }
    /// Whether it can be this level of an image that starts with `base`.
    fn fits(&self, base: &Self, level: usize) -> bool {
        self.size == mip_extent(base.size, level) && self.same_mip_format(base)
    }
    /// Whether a framebuffer takes it as a color.
    fn renderable(&self) -> bool {
        self.block().is_none()
            && ((self.channels() == 4 && !is_extended_format(self.internal))
                || raw_target(self.internal).is_some()
                || matches!(
                    self.internal,
                    R8 | RG8 | RGB | RGB8 | RGB565 | SRGB8_ALPHA8 | RGB10_A2 | RG16F | RGBA16F
                )
                || matches!(self.source, Source::External(_)))
    }
    /// Whether the driver can draw into it. That includes formats which no
    /// framebuffer takes.
    fn drawable(&self) -> bool {
        let find = || self.renderable() || legacy_color(self.internal);
        *self.drawable.get_or_init(find)
    }
}
pub(super) fn half_float_bpp(internal: u32) -> Option<usize> {
    match internal {
        R16F => Some(2),
        RG16F => Some(4),
        RGB16F | RGBA16F => Some(8),
        _ => None,
    }
}
/// The one client format and type taken by each format whose texels are
/// stored as uploaded. Uploads of RG16F and RGBA16F have a way of their own,
/// which display lists use as well.
fn raw_layout(internal: u32) -> Option<(u32, u32)> {
    Some(match internal {
        RG16F | RGBA16F => return None,
        RGB10_A2 => (RGBA, UNSIGNED_INT_2_10_10_10_REV),
        _ => match Floats::of(internal) {
            Some(floats) => floats.client(),
            None => return Integers::of(internal).map(Integers::client),
        },
    })
}
/// Bytes per client texel if a raw format takes this client format and type.
fn raw_client_bpp(internal: u32, format: u32, ty: u32) -> Option<usize> {
    let (stored_format, stored_type) = raw_layout(internal)?;
    if format != stored_format {
        return None;
    }
    if let Some(floats) = Floats::of(internal) {
        return floats.client_bytes(ty);
    }
    (ty == stored_type).then(|| client_bytes(internal))?
}
/// Bytes of a texel that a program uploads without a change, for the formats
/// whose texels are stored that way.
pub(super) fn client_bytes(internal: u32) -> Option<usize> {
    if let Some(integers) = Integers::of(internal) {
        return Some(integers.client_bytes());
    }
    if let Some(floats) = Floats::of(internal) {
        return floats.client_bytes(floats.client().1);
    }
    let stored = native_bpp(internal)?;
    Some(stored - fourth(internal).len())
}
/// The bytes of the number one where a level has a channel more than the
/// program knows.
fn fourth(internal: u32) -> &'static [u8] {
    match Floats::of(internal) {
        Some(floats) => floats.fourth(),
        None => Integers::of(internal).map_or(&[], Integers::fourth),
    }
}
pub(super) fn is_extended_format(internal: u32) -> bool {
    raw_layout(internal).is_some()
}
/// Whether the colors of a format can become those of another one. Of the ones
/// that are stored as uploaded, those are floats and the ones that a pass may
/// have drawn.
pub(super) fn converts(internal: u32) -> bool {
    !is_extended_format(internal) || internal == RGB10_A2 || Floats::of(internal).is_some()
}
/// Whether a framebuffer can be copied to levels of a format that stores its
/// texels as uploaded.
fn takes_copies(internal: u32) -> bool {
    let floats = Floats::of(internal).is_some_and(Floats::takes_copies);
    floats || internal == RGB10_A2 || Integers::of(internal).is_some()
}
/// Whether no pass can draw into levels of a format, so that copies to them are
/// made in host memory.
fn only_on_host(internal: u32) -> bool {
    is_extended_format(internal) && internal != RGB10_A2 && raw_target(internal).is_none()
}
/// Whether a level of this format can get its mipmaps from a command. ES asks
/// for one that is filtered and that some framebuffer takes. All floats are
/// filtered with GL_OES_texture_float_linear.
fn makes_mipmaps(client: Client, internal: u32) -> bool {
    let old = Floats::of(internal).is_some_and(|floats| floats.spread().is_some());
    converts(internal) && (client != Client::Es || old || !only_on_host(internal))
}
pub(super) fn native_bpp(internal: u32) -> Option<usize> {
    match internal {
        RGB10_A2 => Some(4),
        _ => match Floats::of(internal) {
            Some(floats) => Some(floats.bytes()),
            None => Integers::of(internal).map(|i| i.texture.block_bytes() as usize),
        },
    }
}
/// Bytes of a texel in the memory of the CPU.
fn host_bpp(internal: u32) -> usize {
    let depths = Depths::of(internal).map(Depths::bytes);
    depths.or(native_bpp(internal)).unwrap_or(4)
}
/// How the GPU samples the texels of a host level.
fn host_format(internal: u32) -> g31_linux::TextureFormat {
    use g31_linux::TextureFormat as F;
    match internal {
        RGB10_A2 => F::Rgb10A2Unorm,
        _ => match (Depths::of(internal), Floats::of(internal)) {
            (Some(depths), _) => depths.texture(false),
            (_, Some(floats)) => floats.texture(),
            _ => Integers::of(internal).map_or(F::Rgba8, |i| i.texture),
        },
    }
}
fn legacy_color(format: u32) -> bool {
    matches!(format, ALPHA | LUMINANCE | LUMINANCE_ALPHA)
}
/// Where a level stored as `internal` takes its channels from when colors are
/// copied into it. The old formats of ES are kept as shaders see them.
pub(super) fn copied_channels(internal: u32) -> [u8; 4] {
    const ZERO: u8 = 4;
    const ONE: u8 = 5;
    match internal {
        ALPHA => [ZERO, ZERO, ZERO, 3],
        LUMINANCE => [0, 0, 0, ONE],
        LUMINANCE_ALPHA => [0, 0, 0, 3],
        _ => Floats::of(internal)
            .and_then(Floats::copied)
            .unwrap_or([0, 1, 2, 3]),
    }
}
fn components(format: u32) -> u32 {
    match format {
        ALPHA | LUMINANCE | RED | R8 | SR8 => 1,
        LUMINANCE_ALPHA | RG | RG8 | SRG8 => 2,
        RGB | RGB8 | SRGB8 | RGB565 => 3,
        _ if is_depth_format(format) => 1,
        _ => match Floats::of(format) {
            Some(floats) => floats.channels.into(),
            None => Integers::of(format).map_or(4, |i| i.channels.into()),
        },
    }
}
fn blank(budget: &Arc<AtomicUsize>, size: [u32; 2], internal: u32) -> Result<Pixels> {
    let mut pixels = Pixels::level(budget, size, internal)?;
    pixels.written = false;
    pixels.make_opaque(internal);
    Ok(pixels)
}
#[derive(Clone)]
pub(super) struct Sample(Arc<SampleInner>);
pub(super) struct SampleInner {
    utiled: bool,
    /// The level is a row of such texels from a buffer.
    texels: Option<g31_linux::TexelFormat>,
    /// The texture unit reads them, and not an attribute of the first compiler.
    row: bool,
    level: Arc<Level>,
    chain: Option<Arc<Mips>>,
    /// Set for a texture with several images. `level` is the first of them.
    stack: Option<Arc<layers::Stack>>,
    /// Lookups find the stencil, not the depth.
    stencil: bool,
    sampler: Sampler,
    params: SamplerParams,
    cached_host: Option<std::sync::OnceLock<(u64, blocks::gpu::View<SampledImage>)>>,
    /// What stays in the place of that one: a compressed copy, or the same if there is none.
    settled: std::sync::OnceLock<(u64, blocks::gpu::View<SampledImage>)>,
}
impl Sample {
    /// The same for samples that nothing has changed in between.
    #[inline]
    pub(super) fn address(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}
impl std::ops::Deref for Sample {
    type Target = SampleInner;
    #[inline]
    fn deref(&self) -> &SampleInner {
        &self.0
    }
}
struct Mips {
    first: usize,
    levels: Vec<Arc<Level>>,
    gpu: Mutex<Cache>,
}
/// What to do about a sampled image that a pass still writes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Others {
    /// Report it. The pass may belong to this context, which has to wait.
    Report,
    /// Read next to it. All passes of this context are accounted for, so it
    /// belongs to another one.
    Join,
}

/// Hold a shared source through submission and the terminal fragment wait.
/// A descriptor cache entry itself must not keep a permanent read lease.
pub(super) struct Prepared {
    /// Released before the image, whose memory can then be used again.
    _read: Option<g31_linux::ImageRead>,
    pub(super) image: SampledImage,
    _charge: Option<Arc<blocks::gpu::Charge>>,
    /// What keeps the other images of the draw.
    _others: Vec<Prepared>,
}
/// Colors that host levels keep as RGBA8.
fn tileable(internal: u32) -> bool {
    legacy_color(internal)
        || matches!(
            internal,
            RGBA | RGBA8 | RGBA4 | RGB5_A1 | R8 | RG8 | RGB | RGB8 | RGB565 | SRGB8 | SRGB8_ALPHA8
        )
}

/// The form in which the GPU gets a texture, for formats with one that is always right.
fn known_packing(internal: u32) -> Option<Packing> {
    match internal {
        R8 => Some(Packing::RED),
        RG8 => Some(Packing::RED_GREEN),
        LUMINANCE => Some(Packing::GRAY),
        ALPHA => Some(Packing::BLACK),
        _ => None,
    }
}

/// Whether all levels behind the first one are still to be made, and the GPU is better at that.
fn lacks_levels(levels: &[Arc<Level>]) -> bool {
    /// So many texels take the CPU about as long as the jobs for the GPU.
    const FEW: u32 = 128 * 128;
    let is_next = |pair: &[Arc<Level>]| match &pair[1].source {
        Source::Owned(p) => p.bytes.above().is_some_and(|l| Arc::ptr_eq(&l, &pair[0])),
        _ => false,
    };
    let [width, height] = levels[0].size;
    levels.len() > 1
        && width.is_power_of_two()
        && height.is_power_of_two()
        && width * height >= FEW
        && levels.windows(2).all(is_next)
}

impl SampleInner {
    // A materialized external image can also look like an owned level.
    // Compare each Arc with the original texture while still holding its
    // lock. Only a complete, private RGBA8 pyramid starting at zero fits.
    fn owned_pyramid(&self, texture: &Texture) -> bool {
        let Some(mips) = self.chain.as_ref() else {
            return false;
        };
        mips.first == 0
            && mips.levels.len() == levels_for(self.level.size)
            && mips.levels.iter().enumerate().all(|(i, l)| {
                tileable(l.internal)
                    && l.srgb() == self.level.srgb()
                    && matches!(l.source, Source::Owned(_))
                    && texture
                        .at(i)
                        .is_some_and(|original| Arc::ptr_eq(l, original))
            })
    }

    fn owned_utiled(&self, texture: &Texture) -> bool {
        // Small forms of a texture have no room for the color of a border.
        if texture.sub_updates >= 2 || self.sampler.wrap.contains(&g31_linux::Wrap::Border) {
            return false;
        }
        if self.owned_pyramid(texture) {
            return true;
        }
        self.chain.is_none()
            && self.level.size[0] >= 32
            && self.level.size[1] >= 32
            && tileable(self.level.internal)
            && matches!(self.level.source, Source::Owned(_))
            && texture
                .at(0)
                .is_some_and(|original| Arc::ptr_eq(&self.level, original))
    }
}
impl Sample {
    #[inline]
    fn from_inner(inner: SampleInner) -> Self {
        Self(Arc::new(inner))
    }
    /// The texels of a buffer for lookups of the texture unit.
    pub(super) fn in_a_row(self) -> Self {
        let inner = plain_sample(self.level.clone(), false);
        Self::from_inner(SampleInner {
            texels: self.texels,
            row: true,
            ..inner
        })
    }
    /// The same level with its channels in another order.
    pub(super) fn swizzled(self, swizzle: [u8; 4]) -> Self {
        if self.params.swizzle == swizzle {
            return self;
        }
        let mut inner = plain_sample(self.level.clone(), false);
        inner.params.swizzle = swizzle;
        inner.stencil = self.stencil;
        Self::from_inner(inner)
    }
    #[inline]
    pub(super) fn same_single_key(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.0, &other.0) {
            return self.stack.is_none();
        }
        self.utiled == other.utiled
            && self.stencil == other.stencil
            && self.texels == other.texels
            && self.row == other.row
            && self.sampler == other.sampler
            && self.params == other.params
            && self.stack.is_none()
            && other.stack.is_none()
            && Arc::ptr_eq(&self.level, &other.level)
            && match (&self.chain, &other.chain) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }
    /// Width, height, and depth or layers.
    pub(super) fn size(&self) -> [u32; 3] {
        let [width, height] = self.level.size;
        let depth = self.stack.as_ref().map_or(1, |stack| stack.depth());
        [width, height, depth]
    }
    /// The plane of a depth texture that passes have rendered to.
    #[inline]
    pub(super) fn depth_plane(&self) -> Option<&Plane> {
        match &self.level.source {
            Source::Rendered(plane) if is_depth_format(self.level.internal) => Some(plane),
            _ => None,
        }
    }
    fn tiled_upload(
        &self,
        device: &Device,
        levels: &[Arc<Level>],
    ) -> std::io::Result<blocks::gpu::View<SampledImage>> {
        let invalid = std::io::ErrorKind::InvalidInput;
        let Source::Owned(base) = &self.level.source else {
            return Err(invalid.into());
        };
        let srgb = self.level.srgb();
        for (i, l) in levels.iter().enumerate() {
            let Source::Owned(p) = &l.source else {
                return Err(invalid.into());
            };
            if !tileable(l.internal)
                || l.srgb() != srgb
                || l.size != mip_extent(self.level.size, i)
                || !Arc::ptr_eq(&p.budget, &base.budget)
            {
                return Err(invalid.into());
            }
        }
        if lacks_levels(levels)
            && let Ok(made) = self.upload_base(device, base, levels.len())
        {
            return Ok(made);
        }
        let mut sources = [&[][..]; 15];
        for (source, level) in sources.iter_mut().zip(levels) {
            if let Source::Owned(p) = &level.source {
                *source = &p.bytes;
            }
        }
        let packing = match known_packing(self.level.internal) {
            _ if srgb => Packing::RGBA8,
            Some(known) => known,
            None => Packing::smallest(&sources[..levels.len()]),
        };
        let charge = self.charge(device, base, levels.len(), packing)?;
        let image = device.upload_utiled(
            self.level.size,
            &sources[..levels.len()],
            packing,
            self.sampler,
            self.params,
            srgb,
            &charge,
        )?;
        Ok(blocks::gpu::View {
            image,
            charge: Some(charge),
        })
    }

    /// Upload the first one of so many levels, and have the GPU make the others.
    fn upload_base(
        &self,
        device: &Device,
        base: &Pixels,
        levels: usize,
    ) -> std::io::Result<blocks::gpu::View<SampledImage>> {
        let srgb = self.level.srgb();
        let packing = match known_packing(self.level.internal) {
            _ if srgb => Packing::RGBA8,
            Some(known) => known,
            None => {
                let few = match (self.level.internal, base.bytes.packed()) {
                    (RGB | RGB565, Some(UNSIGNED_SHORT_5_6_5)) => Some(Packing::RGB565),
                    (RGBA | RGB5_A1, Some(UNSIGNED_SHORT_5_5_5_1)) => Some(Packing::RGB5A1),
                    (RGB565, _) => Some(Packing::RGB565).filter(|few| few.fits(&base.bytes)),
                    (RGB5_A1, _) => Some(Packing::RGB5A1).filter(|few| few.fits(&base.bytes)),
                    _ => None,
                };
                few.unwrap_or_else(|| Packing::smallest_with_levels(&base.bytes))
            }
        };
        let charge = self.charge(device, base, levels, packing)?;
        let image = device.upload_utiled_base(
            self.level.size,
            &base.bytes,
            packing,
            self.sampler,
            self.params,
            srgb,
            &charge,
        )?;
        Ok(blocks::gpu::View {
            image,
            charge: Some(charge),
        })
    }

    /// The share of the budget that a texture with so many levels takes in tiles.
    fn charge(
        &self,
        device: &Device,
        base: &Pixels,
        levels: usize,
        packing: Packing,
    ) -> std::io::Result<Arc<g31_linux::TextureCharge>> {
        let bytes = g31_linux::utiled_texture_bytes(self.level.size, levels, packing)?;
        match g31_linux::TextureCharge::reserve(
            &base.budget,
            MAX_STORAGE,
            bytes,
            device.info().page_size,
        ) {
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                drain_retired();
                g31_linux::TextureCharge::reserve(
                    &base.budget,
                    MAX_STORAGE,
                    bytes,
                    device.info().page_size,
                )
            }
            result => result,
        }
    }
    /// A host snapshot may have a private upload cache, but cannot read
    /// a previous pass's color or depth attachment through a GPU alias.
    pub(super) fn host_snapshot(&self) -> bool {
        self.level.source.buffer().is_none()
            && self.chain.as_ref().is_none_or(|mips| {
                mips.levels
                    .iter()
                    .all(|level| level.source.buffer().is_none())
            })
    }

    fn uses(&self, level: &Arc<Level>) -> bool {
        let chain = self.chain.iter().flat_map(|mips| &mips.levels);
        chain.chain([&self.level]).any(|l| Arc::ptr_eq(l, level))
    }

    pub(super) fn gpu_reservation(&self) -> Option<u64> {
        self.level.source.buffer().map(|b| b.mapping().reservation)
    }

    pub(super) fn gpu_buffer(&self) -> Option<&g31_linux::Buffer> {
        self.level.source.buffer()
    }

    pub(super) fn is_texel_buffer(&self) -> bool {
        self.texels.is_some() && !self.row
    }
    #[inline]
    pub(super) fn single_cache_slot(&self) -> usize {
        let ptr = match &self.chain {
            Some(c) => Arc::as_ptr(c) as usize,
            None => Arc::as_ptr(&self.level) as usize,
        };
        (ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) & 511
    }

    fn prepare_one(
        &self,
        device: &Device,
        owned_writes: &[g31_linux::ImageWrite],
        skip_ids: &[u64],
        others: Others,
    ) -> std::io::Result<Prepared> {
        // The same level can be recorded before another context fails
        // to finish writing it. Recheck even on a descriptor cache hit.
        // Skip acquiring a read lease when the caller already owns the
        // exclusive GPU write lease for this exact image and chains via fs_wait.
        let pin = self
            .level
            .source
            .buffer()
            .filter(|b| {
                !owned_writes.iter().any(|w| w.owns(b))
                    && !skip_ids.contains(&b.mapping().reservation)
            })
            .map(|b| match others {
                Others::Report => b.image_read(),
                Others::Join => b.image_read_shared(),
            })
            .transpose()?;
        let view = self.descriptor(device)?;
        Ok(Prepared {
            image: view.image,
            _read: pin,
            _charge: view.charge,
            _others: Vec::new(),
        })
    }

    pub(super) fn prepare_draw_all(
        &self,
        device: &Device,
        second: Option<&Self>,
        extras: &[Self],
        owned_writes: &[g31_linux::ImageWrite],
        skip_ids: &[u64],
        others: Others,
    ) -> std::io::Result<Prepared> {
        let mut first = self.prepare_one(device, owned_writes, skip_ids, others)?;
        if second.is_none() && extras.is_empty() {
            return Ok(first);
        }
        let mut preps: Vec<Prepared> =
            Vec::with_capacity(1 + usize::from(second.is_some()) + extras.len());
        for s in second.into_iter().chain(extras) {
            preps.push(s.prepare_one(device, owned_writes, skip_ids, others)?);
        }
        if preps.len() == 1 {
            first.image = device.sample_pair(&first.image, &preps[0].image)?;
        } else {
            let mut refs: Vec<&SampledImage> = Vec::with_capacity(1 + preps.len());
            refs.push(&first.image);
            for p in &preps {
                refs.push(&p.image);
            }
            first.image = device.sample_multi(&refs)?;
        }
        first._others = preps;
        Ok(first)
    }

    fn descriptor(&self, device: &Device) -> std::io::Result<blocks::gpu::View<SampledImage>> {
        if let Some((dev_id, view)) = self.settled.get()
            && *dev_id == device.id()
            && !device.is_lost()
        {
            return Ok(view.clone());
        }
        if let Some(cell) = &self.cached_host
            && let Some((dev_id, view)) = cell.get()
            && *dev_id == device.id()
            && !device.is_lost()
        {
            return self.compressed(device, view);
        }
        let view = self.descriptor_uncached(device)?;
        if let Some(cell) = &self.cached_host
            && !device.is_lost()
        {
            let _ = cell.set((device.id(), view.clone()));
        }
        Ok(view)
    }

    /// The compressed copy of a texture that stays the same. `view` has its tiles.
    fn compressed(
        &self,
        device: &Device,
        view: &blocks::gpu::View<SampledImage>,
    ) -> std::io::Result<blocks::gpu::View<SampledImage>> {
        let Source::Owned(pixels) = &self.level.source else {
            return Ok(view.clone());
        };
        let once = self.utiled && self.chain.is_none();
        let settled = !once || {
            let image = || (&view.image, self.level.size);
            lock(&self.level.gpu).compress(device, image, &pixels.budget)
        };
        if !settled {
            return Ok(view.clone());
        }
        let view = match once {
            true => self.descriptor_uncached(device)?,
            false => view.clone(),
        };
        let _ = self.settled.set((device.id(), view.clone()));
        Ok(view)
    }

    fn descriptor_uncached(
        &self,
        device: &Device,
    ) -> std::io::Result<blocks::gpu::View<SampledImage>> {
        if let Some(stack) = &self.stack {
            return stack.view(device, self.sampler, self.params);
        }
        let (cache, levels) = match &self.chain {
            Some(mips) => (&mips.gpu, mips.levels.as_slice()),
            None => (&self.level.gpu, std::slice::from_ref(&self.level)),
        };
        let format = self
            .level
            .block()
            .map(|spec| {
                let caps = device.info().block_support(spec.format, spec.srgb);
                blocks::gpu::select(spec, self.sampler, caps)
            })
            .transpose()?;
        let row = self.texels.filter(|_| self.row);
        let row = row.map(g31_linux::TextureFormat::Texel);
        let key = format.or(row);
        let key = key.or(self.stencil.then(|| self.depth_format()));
        let page = device.info().page_size;
        // The recording already owns its levels. Only this generation's
        // descriptor cache is locked here. No texture name or shared GL
        // object lock survives into upload or the subsequent fence wait.
        lock(cache).resolve(
            (device.id(), key, self.utiled),
            page,
            self.sampler,
            self.params,
            || {
                if self.utiled {
                    return self.tiled_upload(device, levels);
                }
                if let Some(texels) = self.texels {
                    let Source::Owned(pixels) = &self.level.source else {
                        return Err(std::io::ErrorKind::InvalidInput.into());
                    };
                    let src = &pixels.bytes;
                    if let Some(format) = row {
                        let size = self.level.size;
                        let (sampler, params) = (self.sampler, self.params);
                        let levels = [&src[..]];
                        return Ok(blocks::gpu::View {
                            image: device.upload_levels_with_format(
                                size, &levels, sampler, params, format, false,
                            )?,
                            charge: None,
                        });
                    }
                    let charge = g31_linux::TextureCharge::reserve(
                        &pixels.budget,
                        MAX_STORAGE,
                        src.len() as u32,
                        page,
                    )?;
                    return Ok(blocks::gpu::View {
                        image: device.upload_texels(src, texels, &charge)?,
                        charge: Some(charge),
                    });
                }
                if let Some(format) = format {
                    return blocks::gpu::upload(levels, format, page, |src, charge| {
                        device
                            .upload_levels_with_format(
                                self.level.size,
                                src,
                                self.sampler,
                                self.params,
                                format,
                                self.level.srgb(),
                            )?
                            .with_texture_charge(charge)
                    });
                }
                Ok(blocks::gpu::View {
                    image: self.uncompressed(device, levels)?,
                    charge: None,
                })
            },
            |image, charge| {
                let view = device.resample(image, self.sampler, self.params)?;
                match charge {
                    Some(token) => view.with_texture_charge(token),
                    None => Ok(view),
                }
            },
        )
    }

    fn uncompressed(
        &self,
        device: &Device,
        levels: &[Arc<Level>],
    ) -> std::io::Result<SampledImage> {
        let level = &self.level;
        let view = match &level.source {
            Source::Owned(_) => {
                let mut src = [&[][..]; 15];
                for (dst, mip) in src.iter_mut().zip(levels) {
                    let Source::Owned(data) = &mip.source else {
                        return Err(std::io::ErrorKind::Unsupported.into());
                    };
                    *dst = &data.bytes;
                }
                if native_bpp(level.internal).is_some() {
                    return device.upload_levels_with_format(
                        level.size,
                        &src[..levels.len()],
                        self.sampler,
                        self.params,
                        host_format(level.internal),
                        false,
                    );
                }
                if level.internal == R8 {
                    let mut packed: Vec<Vec<u8>> = Vec::with_capacity(levels.len());
                    for data in &src[..levels.len()] {
                        let mut out = Vec::with_capacity(data.len() / 4);
                        for px in data.as_chunks::<4>().0 {
                            out.push(px[0]);
                        }
                        packed.push(out);
                    }
                    let refs: Vec<&[u8]> = packed.iter().map(Vec::as_slice).collect();
                    return device.upload_levels_with_format(
                        level.size,
                        &refs,
                        self.sampler,
                        self.params,
                        g31_linux::TextureFormat::R8Unorm,
                        false,
                    );
                }
                if level.internal == RG8 {
                    let mut packed: Vec<Vec<u8>> = Vec::with_capacity(levels.len());
                    for data in &src[..levels.len()] {
                        let mut out = Vec::with_capacity(data.len() / 2);
                        for px in data.as_chunks::<4>().0 {
                            out.extend_from_slice(&px[..2]);
                        }
                        packed.push(out);
                    }
                    let refs: Vec<&[u8]> = packed.iter().map(Vec::as_slice).collect();
                    return device.upload_levels_with_format(
                        level.size,
                        &refs,
                        self.sampler,
                        self.params,
                        g31_linux::TextureFormat::Rg8Unorm,
                        false,
                    );
                }
                if is_depth_format(level.internal) {
                    return device.upload_levels_with_format(
                        level.size,
                        &src[..levels.len()],
                        self.sampler,
                        self.params,
                        self.depth_format(),
                        false,
                    );
                }
                return device.upload_levels_with_encoding(
                    level.size,
                    &src[..levels.len()],
                    self.sampler,
                    self.params,
                    level.srgb(),
                );
            }
            Source::Rendered(p)
                if levels.len() > 1
                    && !p.buffer.is_afbc()
                    && p.samples == 0
                    && plane_format(level.internal).is_some()
                    && levels.iter().all(|l| {
                        matches!(
                            &l.source,
                            Source::Rendered(lp)
                                if lp.samples == 0
                                    && !lp.buffer.is_afbc()
                                    && lp.buffer.mapping().reservation
                                        == p.buffer.mapping().reservation
                        )
                    }) =>
            {
                let format = plane_format(level.internal).unwrap();
                let (tex_fmt, is_srgb) = format.texture();
                let mut mips = [g31_linux::LinearMip::default(); 15];
                for (dst, l) in mips.iter_mut().zip(levels) {
                    let Source::Rendered(lp) = &l.source else {
                        unreachable!()
                    };
                    *dst = g31_linux::LinearMip {
                        offset: lp.offset,
                        row_pitch: lp.stride,
                    };
                }
                let mut params = self.params;
                if matches!(level.internal, RGB | RGB8 | RGB565) && params.swizzle[3] == 3 {
                    params.swizzle[3] = 5;
                }
                return device.sample_mips(
                    &p.buffer,
                    level.size,
                    &mips[..levels.len()],
                    tex_fmt,
                    is_srgb,
                    self.sampler,
                    params,
                );
            }
            Source::Rendered(p) if self.stencil && p.samples == 0 => {
                return self.rendered_stencil(device, levels);
            }
            Source::Rendered(p) if p.samples != 0 => {
                let local = p.local(device);
                let local = local.map_err(|_| std::io::ErrorKind::InvalidInput)?;
                use g31_linux::TextureFormat;
                // Colors without alpha have some in memory.
                let format = match level.internal {
                    format if is_depth_format(format) => self.depth_format(),
                    format if native_bpp(format).is_some() => host_format(format),
                    _ if local.opaque() => TextureFormat::Rgbx8,
                    _ => TextureFormat::Rgba8,
                };
                let mut params = self.params;
                let known = components(level.internal) as u8;
                let stored =
                    is_depth_format(level.internal) || native_bpp(level.internal).is_some();
                for channel in &mut params.swizzle {
                    // Green and blue of a texture that has only red are zero.
                    if (known..3).contains(channel) && !stored {
                        *channel = 4;
                    }
                }
                return device.sample_samples(
                    &local.buffer,
                    local.offset,
                    level.size,
                    local.stride,
                    (format, level.srgb()),
                    params,
                );
            }
            Source::Rendered(p) if level.srgb() => {
                let local = p
                    .local(device)
                    .map_err(|_| std::io::ErrorKind::InvalidInput)?;
                return device.sample_linear_with_sampler(
                    &local.buffer,
                    local.offset,
                    level.size,
                    local.stride,
                    super::framebuffer::SRGB8_ALPHA8_FOURCC,
                    self.sampler,
                );
            }
            Source::Rendered(p) if is_depth_format(level.internal) => device
                .sample_linear_with_sampler(
                    &p.buffer,
                    p.offset,
                    level.size,
                    p.stride,
                    self.depths().fourcc(),
                    self.sampler,
                )?,
            Source::Rendered(p) => device.sample_linear_with_sampler(
                &p.buffer,
                p.offset,
                level.size,
                p.stride,
                p.format,
                self.sampler,
            )?,
            Source::External(image) => {
                let p = &image.planes[0];
                device.sample_linear_with_sampler(
                    &p.buffer,
                    p.offset,
                    level.size,
                    p.stride,
                    image.format,
                    self.sampler,
                )?
            }
            Source::Blocks(_) => return Err(std::io::ErrorKind::InvalidInput.into()),
        };
        if self.params == SamplerParams::default() {
            Ok(view)
        } else {
            device.resample(&view, self.sampler, self.params)
        }
    }
}

// A level or chain keeps two immutable sampler views. Alternating samplers
// on the same pixels reuses both descriptors and their common backing BO.
struct Cache<T = SampledImage, P = Plane> {
    // Immutable CPU mip uploads used by imageLoad are independent of
    // minification filters, sampled descriptors and multi-level views.
    load_plane: Option<Arc<P>>,
    key: Option<(u64, Option<g31_linux::TextureFormat>, bool)>,
    views: [Option<(Sampler, SamplerParams, blocks::gpu::View<T>)>; 2],
    copy: Compressed,
}
/// What is known about a compressed copy of a texture in tiles.
#[derive(Default)]
enum Compressed {
    #[default]
    Unused,
    /// When a pass has read the texture for the first time.
    Since(std::time::Instant),
    Asked(Arc<crate::compress::Smaller>),
    /// It is there, or there is none.
    Settled,
}
impl<T, P> Default for Cache<T, P> {
    fn default() -> Self {
        Self {
            load_plane: None,
            key: None,
            views: [None, None],
            copy: Compressed::default(),
        }
    }
}
impl<T: Clone, P> Cache<T, P> {
    fn resolve(
        &mut self,
        key: (u64, Option<g31_linux::TextureFormat>, bool),
        page: u32,
        sampler: Sampler,
        params: SamplerParams,
        upload: impl FnOnce() -> std::io::Result<blocks::gpu::View<T>>,
        rebind: impl FnOnce(&T, Option<&Arc<blocks::gpu::Charge>>) -> std::io::Result<T>,
    ) -> std::io::Result<blocks::gpu::View<T>> {
        if self.key != Some(key) {
            // Changing the sampler device or encoding does not replace
            // the image generation. A texel update resets the whole cache.
            self.key = Some(key);
            self.views = [None, None];
            self.copy = Compressed::default();
        }
        if let Some(i) = self.views.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|(s, p, _)| *s == sampler && *p == params)
        }) {
            self.views.swap(0, i);
            return Ok(self.views[0].as_ref().unwrap().2.clone());
        }
        // Return the least recently used descriptor's page before asking
        // for a new one. Outstanding Prepared copies retain their own pin.
        if key.1.is_some() || key.2 {
            self.views[1] = None;
        }
        let view = match &self.views[0] {
            Some((_, _, v)) => v.rebind(page, rebind)?,
            None => upload()?,
        };
        self.views[1] = self.views[0].take();
        self.views[0] = Some((sampler, params, view.clone()));
        Ok(view)
    }
}
impl Cache {
    fn images(&self) -> Vec<&SampledImage> {
        let views = self.views.iter().flatten();
        views.map(|(_, _, view)| &view.image).collect()
    }
    /// Whether the views are what they will be from now on. A texture that stays the same gets
    /// a compressed copy after a while, which takes the place of the tiles.
    fn compress<'a>(
        &mut self,
        device: &Device,
        tiles: impl FnOnce() -> (&'a SampledImage, [u32; 2]),
        budget: &Arc<AtomicUsize>,
    ) -> bool {
        /// Textures that an application makes for a few frames never get that old.
        const WAIT: std::time::Duration = std::time::Duration::from_millis(100);
        match &self.copy {
            Compressed::Unused => self.copy = Compressed::Since(std::time::Instant::now()),
            Compressed::Since(start) if start.elapsed() < WAIT => (),
            Compressed::Since(_) => {
                let (image, size) = tiles();
                let copy = crate::compress::Smaller::of(device, image, size, budget, MAX_STORAGE);
                self.copy = copy.map_or(Compressed::Settled, Compressed::Asked);
            }
            Compressed::Asked(copy) => {
                let Some(copy) = copy.get() else {
                    return false;
                };
                if let Some((image, charge)) = copy {
                    let view = blocks::gpu::View {
                        image: image.clone(),
                        charge: Some(charge.clone()),
                    };
                    let (sampler, params) = (Sampler::NEAREST, SamplerParams::default());
                    self.views = [Some((sampler, params, view)), None];
                }
                self.copy = Compressed::Settled;
            }
            Compressed::Settled => (),
        }
        matches!(self.copy, Compressed::Settled)
    }
    /// Write a part of the level again, whose texels are all in `texels`. False
    /// if draws need another image for that.
    fn change(&mut self, texels: &[u8], at: [u32; 2], size: [u32; 2]) -> bool {
        self.load_plane = None;
        // A copy that is being made has the older texels.
        if !matches!(self.copy, Compressed::Settled) {
            self.copy = Compressed::default();
        }
        let images = self.images();
        SampledImage::change_utiled(&images, texels, at, size).is_ok_and(|done| done)
    }
}
#[derive(Default)]
pub(super) struct Texture {
    name: u32,
    // Binding a texture name fixes its target.
    target: u32,
    // The outer option fixes the target. Detaching only resets the view.
    buffer: Option<buffer::State>,
    plane_budget: Option<Arc<AtomicUsize>>,
    // At most one texture in the share group owns a superseded compute
    // level. Dropping this texture also returns its spare's page charge.
    retired_store: Option<Arc<Level>>,
    // One idle linear GPU plane for 2-slot ping-pong on dynamically updated
    // textures (avoids per-frame BO allocation/free and descriptor rebuilds).
    dynamic_spare: Option<Arc<Level>>,
    params: Params,
    level: Option<Arc<Level>>,
    higher: [Option<Arc<Level>>; 14],
    chain: Option<Arc<Mips>>,
    /// Set on a cube map, an array and a volume. They have no levels of their
    /// own.
    images: Option<layers::Images>,
    /// Which of these it is.
    place: Place,
    /// How many layers or slices each level has.
    depths: [u16; 15],
    /// Counts the changes of all images of a texture with several. That
    /// texture and its images have the same one.
    changes: Option<Arc<AtomicU64>>,
    /// What draws have made of the images, with the count and the base level
    /// at that time.
    stack: Option<(u64, usize, Arc<layers::Stack>)>,
    /// Copies in the memory of the CPU of levels that the GPU has written, for
    /// an image of such a texture.
    copies: Vec<(usize, Arc<Level>)>,
    /// How often the CPU has read such images back for a draw.
    read_backs: u32,
    /// Set on a texture with several samples. `level` is a view of that image.
    samples: Option<super::framebuffer::Multisampled>,
    immutable: bool,
    sub_updates: u32,
    /// When a change of the texture had to wait for the GPU.
    waited: Option<std::time::Instant>,
    cached_sample: Option<(sampler::Sampling, [u8; 4], usize, usize, bool, Sample)>,
}
pub(super) fn is_volume(slot: &Slot) -> bool {
    lock(slot).target == VOLUME
}
/// Whether an attachment call can name an image with this target.
pub(super) fn is_flat_image(target: u32) -> bool {
    matches!(target, TARGET | samples::TARGET) || is_face(target)
}
/// Whether the layout and the type of texels are some that a program can give. This says
/// nothing about whether they go together.
fn known_texels(client: Client, format: u32, ty: u32) -> bool {
    const BGR: u32 = 0x80e0;
    let layout = matches!(
        format,
        RED | RG
            | RGB
            | RGBA
            | BGRA
            | ALPHA
            | LUMINANCE
            | LUMINANCE_ALPHA
            | DEPTH_COMPONENT
            | DEPTH_STENCIL
            | 0x8d94
            | 0x8228
            | 0x8d98
            | 0x8d99 // integers
    ) || client == Client::Desktop && matches!(format, BGR | 0x1904 | 0x1905);
    layout
        && matches!(
            ty,
            0x1400..=0x1406 // bytes to floats
                | HALF_FLOAT | 0x8d61
                | 0x8032..=0x8036 | 0x8362..=0x8368 // words with several channels
                | 0x8c3b | 0x8c3e
                | UNSIGNED_INT_24_8 | FLOAT_32_UNSIGNED_INT_24_8_REV
        )
}
fn is_face(target: u32) -> bool {
    (TEXTURE_CUBE_MAP_POSITIVE_X..=TEXTURE_CUBE_MAP_NEGATIVE_Z).contains(&target)
}
fn mip_extent(base: [u32; 2], index: usize) -> [u32; 2] {
    base.map(|n| (n >> index).max(1))
}
fn levels_for(size: [u32; 2]) -> usize {
    size[0]
        .max(size[1])
        .checked_ilog2()
        .map_or(0, |n| n as usize + 1)
}
impl Texture {
    /// A pass is going to draw to this level, which stays where it is. What draws have
    /// made of the levels becomes old, except views of the same memory.
    fn drawn(&mut self, level: i32, slot: *const Mutex<Texture>) {
        let shared = self.changes.is_none()
            && self.chain.as_ref().is_some_and(|chain| {
                chain.first == level as usize
                    && self.is_shared_rendered_mips(chain.first, chain.levels.len())
            });
        if !shared && self.touch().is_some() {
            bump_slot_mutation(slot as usize);
        }
    }
    fn at_mut(&mut self, index: i32) -> Result<&mut Option<Arc<Level>>> {
        bump_storage_epoch();
        if index == 0 {
            return Ok(&mut self.level);
        }
        self.higher
            .get_mut(index.wrapping_sub(1) as usize)
            .ok_or(INVALID_VALUE)
    }
    fn at_mut_for_slot(&mut self, index: i32, slot_ptr: usize) -> Result<&mut Option<Arc<Level>>> {
        TEX_STORAGE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        bump_slot_mutation(slot_ptr);
        if index == 0 {
            return Ok(&mut self.level);
        }
        self.higher
            .get_mut(index.wrapping_sub(1) as usize)
            .ok_or(INVALID_VALUE)
    }
    fn at(&self, index: usize) -> Option<&Arc<Level>> {
        if index == 0 {
            self.level.as_ref()
        } else {
            self.higher.get(index - 1)?.as_ref()
        }
    }

    fn immutable_levels(&self) -> usize {
        if let Some(first) = self.images.as_ref().and_then(|images| images.first()) {
            lock(first).immutable_levels()
        } else if self.immutable {
            1 + self.higher.iter().take_while(|l| l.is_some()).count()
        } else {
            0
        }
    }

    // The sampling window is relative to the effective base. The stored
    // parameters remain unchanged by the immutable storage clamp.
    fn window(&self) -> (usize, usize) {
        let base = self.params.base_level as usize;
        let max = self.params.max_level as usize;
        if self.immutable {
            let last = self.immutable_levels() - 1;
            let base = base.min(last);
            (base, max.clamp(base, last))
        } else {
            (base, max)
        }
    }
    /// Whether a draw has used this level as it is now. That draw uploads it,
    /// or will do so in a worker, and shares it until then.
    fn has_been_drawn(&self, level: usize) -> bool {
        let uploaded = |cache: &Mutex<Cache>| lock(cache).key.is_some();
        self.at(level)
            .is_some_and(|l| Arc::strong_count(l) > 1 || uploaded(&l.gpu))
            || self.chain.as_ref().is_some_and(|mips| uploaded(&mips.gpu))
    }
    fn is_shared_rendered_mips(&self, first: usize, n: usize) -> bool {
        if n <= 1 {
            return false;
        }
        let Some(base) = self.at(first) else {
            return false;
        };
        if plane_format(base.internal).is_none() {
            return false;
        }
        let Source::Rendered(p0) = &base.source else {
            return false;
        };
        if p0.samples != 0 || p0.buffer.is_afbc() {
            return false;
        }
        let res = p0.buffer.mapping().reservation;
        (0..n).all(|i| {
            self.at(first + i).is_some_and(|l| {
                l.size == mip_extent(base.size, i)
                    && l.same_mip_format(base)
                    && matches!(
                        &l.source,
                        Source::Rendered(lp)
                            if lp.samples == 0
                                && !lp.buffer.is_afbc()
                                && lp.buffer.mapping().reservation == res
                    )
            })
        })
    }

    fn materialize(&self, image: &Arc<Level>) -> Result<Arc<Level>> {
        if matches!(image.source, Source::Owned(_) | Source::Blocks(_)) {
            return Ok(image.clone());
        }
        in_host_memory(image, self.plane_budget.as_ref().ok_or(INVALID_OPERATION)?)
    }

    fn snapshot(
        &mut self,
        override_state: Option<sampler::Sampling>,
        allow_utiled: bool,
    ) -> Result<Option<Sample>> {
        let sampling = override_state.unwrap_or(self.params.sampling);
        let (first, last) = self.window();
        let Some(base_ref) = self.at(first) else {
            return Ok(None);
        };
        let stencil = self.shows_stencil(base_ref);
        if let Some((c_samp, c_swiz, c_first, c_last, c_utiled, c_sample)) = &self.cached_sample
            && *c_first == first
            && c_sample.stencil == stencil
            && *c_last == last
            && *c_utiled == allow_utiled
            && *c_swiz == self.params.swizzle
            && c_samp.same_key(&sampling)
            && Arc::ptr_eq(&c_sample.level, base_ref)
            && match (&c_sample.chain, &self.chain) {
                (None, _) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (Some(_), None) => false,
            }
        {
            if base_ref.source.buffer().is_some_and(|b| b.image_failed()) {
                return Err(INVALID_OPERATION);
            }
            return Ok(Some(c_sample.clone()));
        }
        let base = base_ref.clone();
        let texels = if stencil {
            stencil::TEXELS
        } else {
            base.internal
        };
        if base.size.contains(&0) || !sampling.fits(texels) {
            return Ok(None);
        }
        if base.source.buffer().is_some_and(|b| b.image_failed()) {
            return Err(INVALID_OPERATION);
        }
        let want_mips = sampling.min >= 0x2700;
        if want_mips && first > last {
            return Ok(None);
        }
        let n = if want_mips {
            levels_for(base.size).min(last - first + 1)
        } else {
            1
        };
        let mip = n > 1;
        if mip
            && self.chain.as_ref().is_none_or(|chain| {
                chain.levels.len() != n
                    || chain.first != first
                    || matches!(base.source, Source::External(_))
            })
        {
            let mut levels = Vec::new();
            levels.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
            for i in 0..n {
                let Some(level) = self.at(first + i) else {
                    return Ok(None);
                };
                if level.size != mip_extent(base.size, i) || !level.same_mip_format(&base) {
                    return Ok(None);
                }
                levels.push(level.clone());
            }
            // The GPU reads the stencil where passes have left it.
            let shared_rendered_mips = self.is_shared_rendered_mips(first, n)
                || stencil && stencil::in_one_buffer(&levels);
            if !shared_rendered_mips {
                for level in &mut levels {
                    if !matches!(level.source, Source::Owned(_) | Source::Blocks(_)) {
                        *level = self.materialize(level)?;
                    }
                }
            }
            let replaced = self.chain.is_some();
            self.chain = Some(Arc::new(Mips {
                first,
                levels,
                gpu: Mutex::default(),
            }));
            if replaced {
                bump_mutation_epoch();
            }
        }
        let chain = if mip { self.chain.clone() } else { None };
        // Uploaded normalized formats share an RGBA8 backing. Apply the
        // logical texture's missing components to the captured border only.
        // One sampler can be used with several different base formats.
        let mut params = sampling.params()?;
        params.swizzle = self.params.swizzle;
        params.border = base.border(params.border, stencil);
        if let Some(depths) = Depths::of(base.internal) {
            params.swizzle = depths.channels(stencil, params.swizzle);
        }
        let external = matches!(base.source, Source::External(_));
        let level = chain
            .as_ref()
            .map_or_else(|| base.clone(), |m| m.levels[0].clone());
        let same_base = Arc::ptr_eq(&level, &base);
        let mut inner = SampleInner {
            utiled: false,
            texels: None,
            row: false,
            level,
            chain,
            stack: None,
            stencil,
            sampler: sampling.sampler(mip),
            params,
            cached_host: None,
            settled: Default::default(),
        };
        if allow_utiled {
            inner.utiled = inner.owned_utiled(self);
        }
        let host_snap = inner.level.source.buffer().is_none()
            && inner
                .chain
                .as_ref()
                .is_none_or(|mips| mips.levels.iter().all(|l| l.source.buffer().is_none()));
        if !external && same_base && host_snap {
            inner.cached_host = Some(std::sync::OnceLock::new());
        }
        let sample = Sample::from_inner(inner);
        if !external
            && same_base
            && let Some((_, _, _, _, _, old)) = self.cached_sample.replace((
                sampling,
                self.params.swizzle,
                first,
                last,
                allow_utiled,
                sample.clone(),
            ))
        {
            retire_sample(old);
        }
        Ok(Some(sample))
    }
}
/// The level with its texels in memory of the CPU.
fn in_host_memory(image: &Arc<Level>, budget: &Arc<AtomicUsize>) -> Result<Arc<Level>> {
    let plane = match &image.source {
        Source::Owned(_) | Source::Blocks(_) => return Ok(image.clone()),
        Source::Rendered(plane) => plane.clone(),
        Source::External(external) => Plane::imported(external)?,
    };
    // Passes may only have remembered what they cleared a level to.
    if let Some(depths) = Depths::of(image.internal)
        && let Some((d, s)) = plane.initialized.uniform_clear()
    {
        let mut pixels = Pixels::level(budget, plane.size, image.internal)?;
        depths.fill((d, s), &mut pixels.bytes);
        return Ok(Arc::new(Level::new(
            image.size,
            image.internal,
            Source::Owned(pixels),
        )));
    }
    // A submitted render pass has retired before a mip chain can be
    // generated or sampled. Prevent shared writers across the entire
    // read and charge the resulting shadow to the share group.
    let _pin = plane
        .buffer
        .image_read_waiting()
        .map_err(|_| INVALID_OPERATION)?;
    let plane = plane.linear_view()?;
    let pixels = readback::copy_plane_fourcc(
        budget,
        plane.size,
        plane.stride,
        plane.offset,
        plane.bpp(),
        plane.format,
        plane.bgra(),
        image.opaque(),
        |offset, dst| plane.read_linear(offset, dst),
    )?;
    Ok(Arc::new(Level::new(
        image.size,
        image.internal,
        Source::Owned(pixels),
    )))
}

pub(super) type Slot = Arc<Mutex<Texture>>;
pub(super) fn name(slot: &Slot) -> u32 {
    lock(slot).name
}
/// Which image of a texture this is.
pub(super) fn place(slot: &Slot) -> Place {
    lock(slot).place
}
/// The image that an attachment call names by a texture and an image target.
pub(super) fn attached_image(slot: Slot, target: u32) -> Result<Slot> {
    let texture = lock(&slot);
    let image = match &texture.images {
        Some(sides) if is_face(target) && texture.target == TEXTURE_CUBE_MAP => {
            sides[(target - TEXTURE_CUBE_MAP_POSITIVE_X) as usize].clone()
        }
        None if target == TARGET && matches!(texture.target, 0 | TARGET) => slot.clone(),
        _ => return Err(INVALID_OPERATION),
    };
    drop(texture);
    Ok(image)
}
pub(super) fn attachment_level(slot: &Slot, level: i32, client: Client) -> Result<()> {
    if !(0..=14).contains(&level) {
        return Err(INVALID_VALUE);
    }
    let texture = lock(slot);
    if texture.buffer.is_some() {
        return Err(INVALID_OPERATION);
    }
    if client == Client::Es && texture.immutable && level as usize >= texture.immutable_levels() {
        return Err(INVALID_VALUE);
    }
    Ok(())
}

// GLES 3.2 §9.4.1. A non-layered immutable image is independent of the
// sampler's window. Mutable attachments must be in [base,q] and, away
// from the base, form a complete chain even with a non-mipmapped filter.
pub(super) fn es_attachment_complete(slot: &Slot, level: i32) -> bool {
    let t = lock(slot);
    let index = level as usize;
    if t.immutable {
        return t.at(index).is_some();
    }
    let (first, limit) = t.window();
    let Some(base) = t.at(first) else {
        return false;
    };
    if base.size.contains(&0) {
        return false;
    }
    let last = limit.min(first + levels_for(base.size) - 1);
    if !(first..=last).contains(&index) {
        return false;
    }
    index == first
        || (first + 1..=last).all(|n| {
            t.at(n).is_some_and(|image| {
                image.size == mip_extent(base.size, n - first) && image.same_mip_format(base)
            })
        })
}

pub(super) fn info(slot: &Slot, level: i32) -> Option<([u32; 2], u32)> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?;
    Some((image.size, image.internal))
}
pub(super) fn local_target(slot: &Slot, level: i32) -> bool {
    lock(slot)
        .at(level as usize)
        .is_some_and(|image| matches!(image.source, Source::Owned(_) | Source::Rendered(_)))
}
/// The plane of a level that passes or shaders have written.
pub(super) fn plane(slot: &Slot, level: i32) -> Option<Plane> {
    match &lock(slot).at(level as usize)?.source {
        Source::Rendered(plane) => Some(plane.clone()),
        Source::External(image) => Plane::imported(image).ok(),
        Source::Owned(_) | Source::Blocks(_) => None,
    }
}
pub(super) fn has_gpu_storage(slot: &Slot) -> bool {
    let t = lock(slot);
    t.level
        .iter()
        .chain(t.higher.iter().flatten())
        .any(|v| v.source.buffer().is_some())
}
/// Returns `(has_gpu_backing, reservation_id)` for the targeted level (or all
/// levels when `level` is `None`). `reservation_id` is `Some(id)` when there is
/// a single known reservation ID across the inspected GPU backing buffer(s).
pub(super) fn gpu_reservation(slot: &Slot, level: Option<i32>) -> (bool, Option<u64>) {
    let t = lock(slot);
    if let Some(i) = level {
        return match t.at(i as usize).and_then(|v| v.source.buffer()) {
            Some(buf) => (true, buf.image_reservation()),
            None => (false, None),
        };
    }
    let mut found: Option<u64> = None;
    for lvl in t.level.iter().chain(t.higher.iter().flatten()) {
        if let Some(buf) = lvl.source.buffer() {
            let Some(id) = buf.image_reservation() else {
                return (true, None);
            };
            match found {
                None => found = Some(id),
                Some(prev) if prev == id => (),
                Some(_) => return (true, None),
            }
        }
    }
    (found.is_some(), found)
}
/// Single-lock inspection for the RGBA8 `glCopyTexSubImage2D` fast path:
/// validates format and returns `(size, ready_nearest_sample)`.
pub(super) fn copy_src_rgba8(slot: &Slot, level: i32) -> Option<([u32; 2], Option<Sample>)> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?;
    if !matches!(image.internal, RGBA | RGBA8) {
        return None;
    }
    let size = image.size;
    let sample = if let Source::Rendered(plane) = &image.source
        && plane.samples == 0
        && !plane.opaque()
        && !plane.bgra()
    {
        Some(Sample::from_inner(plain_sample(image.clone(), false)))
    } else {
        None
    };
    Some((size, sample))
}
/// Single-lock inspection for the RGBA8 `glCopyTexSubImage2D` destination:
/// validates the format and returns `(size, is_local_target, has_gpu_storage,
/// format)`. The old formats of ES are stored as RGBA8 as well.
pub(super) fn copy_dst_rgba8(slot: &Slot, level: i32) -> Option<([u32; 2], bool, bool, u32)> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?;
    if !matches!(image.internal, RGBA | RGBA8) && !legacy_color(image.internal) {
        return None;
    }
    let local = matches!(image.source, Source::Owned(_) | Source::Rendered(_));
    let has_gpu = image.source.buffer().is_some()
        || tex
            .level
            .iter()
            .chain(tex.higher.iter().flatten())
            .any(|v| v.source.buffer().is_some());
    Some((image.size, local, has_gpu, image.internal))
}
pub(super) fn dimensions(slot: &Slot, level: i32) -> Option<[u32; 2]> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?;
    image.renderable().then_some(image.size)
}
pub(super) fn blit_source(slot: &Slot, level: i32, device: &Device) -> Result<Plane> {
    let tex = lock(slot);
    let image = tex.at(level as usize).cloned().ok_or(INVALID_OPERATION)?;
    drop(tex);
    image_plane(&image, device, false)
}

/// A captured layer owns a reference to the materialized renderbuffer.
/// Sampling uses the regular per-submission read lease, never a CPU copy.
pub(super) fn color_layer(mut plane: Plane, offset: u32) -> Sample {
    plane.samples = 0;
    plane.offset = offset;
    plane_sample(plane, RGBA8, false)
}

/// Sample a rendered image that belongs to no texture.
pub(super) fn plane_sample(plane: Plane, internal: u32, linear: bool) -> Sample {
    let level = Level::new(plane.size, internal, Source::Rendered(plane));
    Sample::from_inner(plain_sample(Arc::new(level), linear))
}

/// Sample one level as it is, without the parameters of its texture.
fn plain_sample(level: Arc<Level>, linear: bool) -> SampleInner {
    let filter = if linear {
        g31_linux::Filter::Linear
    } else {
        g31_linux::Filter::Nearest
    };
    SampleInner {
        utiled: false,
        texels: None,
        row: false,
        level,
        chain: None,
        stack: None,
        stencil: false,
        sampler: Sampler {
            min: filter,
            mag: filter,
            ..Sampler::NEAREST
        },
        params: SamplerParams::default(),
        cached_host: None,
        settled: Default::default(),
    }
}

/// The source of a blit as a draw samples it. An image of another process is
/// left to the direct copy, which waits for its owner.
pub(super) fn blit_sample(
    slot: &Slot,
    level: i32,
    linear: bool,
    allow_utiled: bool,
) -> Option<Sample> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?.clone();
    let local = match &image.source {
        Source::Rendered(plane) => plane.samples == 0 && !plane.buffer.image_failed(),
        Source::Owned(_) => true,
        Source::External(_) | Source::Blocks(_) => false,
    };
    // The program of such a draw has no integers.
    if !local || !image.drawable() || Integers::of(image.internal).is_some() {
        return None;
    }
    let mut inner = plain_sample(image, linear);
    // Share the upload with draws that sample the same texture.
    inner.utiled = allow_utiled && inner.owned_utiled(&tex);
    Some(Sample::from_inner(inner))
}

/// Whether planes have the texels of a format as the program has uploaded them,
/// and only a copy of their bits can move them.
fn in_raw_plane(internal: u32) -> bool {
    raw_target(internal).is_some() || internal == RGB9_E5
}

/// Whether a new plane for a level may be compressed. Image units access
/// integers in place, and sRGB planes stay linear.
fn allow_tiled(internal: u32) -> bool {
    !matches!(
        internal,
        SRGB8 | SRGB8_ALPHA8 | R8 | RG8 | RGB10_A2 | RG16F | RGBA16F
    ) && !in_raw_plane(internal)
}
#[test]
fn integer_and_srgb_levels_never_move_to_a_compressed_plane() {
    for internal in [R32I, R32UI, SRGB8, SRGB8_ALPHA8, RGB10_A2] {
        assert!(!allow_tiled(internal), "{internal:#x}");
    }
    for internal in [RGBA, RGBA8, RGB8, RGBA4] {
        assert!(allow_tiled(internal), "{internal:#x}");
    }
}

fn image_plane(old: &Level, device: &Device, has_mips: bool) -> Result<Plane> {
    if !old.drawable() || old.size.contains(&0) {
        return Err(INVALID_OPERATION);
    }
    match &old.source {
        Source::Blocks(_) => Err(INVALID_OPERATION),
        Source::External(source) => Plane::imported(source)?.local(device),
        Source::Rendered(plane) => plane.local(device),
        Source::Owned(store) => {
            if has_mips
                && old.size[0].is_power_of_two()
                && old.size[1].is_power_of_two()
                && let Some((_, target_fmt, _)) = gpu_mip_tex_format(old.internal)
            {
                let (buffer, mips) = device
                    .allocate_texture_mip_chain(
                        old.size,
                        levels_for(old.size),
                        target_fmt,
                        &store.budget,
                        MAX_STORAGE,
                    )
                    .map_err(|_| OUT_OF_MEMORY)?;
                let format = super::framebuffer::fourcc_for_gl(old.internal);
                let plane =
                    Plane::mip_slice(old.size, mips[0].offset, buffer, mips[0].row_pitch, format);
                copy::seed(device, old, &plane)?;
                return Ok(plane);
            }
            let plane = Plane::texture_for_format(
                device,
                old.size,
                old.internal,
                &store.budget,
                allow_tiled(old.internal),
            )?;
            copy::seed(device, old, &plane)?;
            Ok(plane)
        }
    }
}

pub(super) fn depth_state(slot: &Slot, level: i32) -> Option<Arc<super::framebuffer::DepthState>> {
    let tex = lock(slot);
    let image = tex.at(level as usize)?;
    match &image.source {
        Source::Rendered(plane) => Some(plane.initialized.clone()),
        _ => None,
    }
}
pub(super) fn depth_target(slot: &Slot, level: i32, device: &Device) -> Result<Plane> {
    let mut tex = lock(slot);
    let old = tex.at(level as usize).cloned().ok_or(INVALID_OPERATION)?;
    let depths = Depths::of(old.internal).filter(|_| !old.size.contains(&0));
    let depths = depths.ok_or(INVALID_OPERATION)?;
    let plane = match &old.source {
        Source::Rendered(plane) => {
            let plane = plane.local(device)?;
            tex.drawn(level, Arc::as_ptr(slot));
            return Ok(plane);
        }
        Source::Owned(store) => {
            // CPU-initialised depth contents must survive becoming an
            // attachment. They can only be uploaded into a linear plane, so
            // only such textures give up AFBC; empty ones keep it.
            let seeded = store.written;
            let plane = Plane::depths(device, old.size, 0, depths, seeded)?;
            if seeded {
                debug_assert!(!plane.buffer.is_afbc());
                plane.write_linear_rect([0, 0], old.size, &store.bytes)?;
                plane.initialized.set_materialized();
            }
            tex.plane_budget = Some(store.budget.clone());
            plane
        }
        _ => return Err(INVALID_OPERATION),
    };
    tex.touch();
    *tex.at_mut(level)? = Some(Arc::new(Level::new(
        old.size,
        old.internal,
        Source::Rendered(plane.clone()),
    )));
    super::framebuffer::invalidate_completeness();
    Ok(plane)
}
/// A pass draws again to a level whose plane its framebuffer has found before.
pub(super) fn drawn_again(slot: &Slot, level: i32) {
    lock(slot).drawn(level, Arc::as_ptr(slot));
}
/// Single-lock check + resolve for a local, single-sample color texture FBO
/// attachment: replaces three sequential mutex locks (`samples`, `local_target`,
/// `render_target`) on every FBO handoff switch.
pub(super) fn local_render_target(
    slot: &Slot,
    level: i32,
    device: &Device,
) -> Result<Option<Plane>> {
    let mut tex = lock(slot);
    let Some(old_ref) = tex.at(level as usize) else {
        return Ok(None);
    };
    if !matches!(old_ref.source, Source::Owned(_) | Source::Rendered(_)) {
        return Ok(None);
    }
    if let Source::Rendered(plane) = &old_ref.source {
        if plane.samples != 0 {
            return Ok(None);
        }
        if !old_ref.renderable() || old_ref.size.contains(&0) {
            return Err(INVALID_OPERATION);
        }
        let plane = if plane.buffer.file_id() == device.id() {
            plane.clone()
        } else {
            plane.local(device)?
        };
        tex.drawn(level, Arc::as_ptr(slot));
        return Ok(Some(plane));
    }
    if matches!(old_ref.source, Source::Owned(_)) {
        let old = old_ref.clone();
        let has_mips = level == 0 && tex.higher[0].is_some();
        let plane = image_plane(&old, device, has_mips)?;
        tex.touch();
        if let Source::Owned(store) = &old.source {
            tex.plane_budget = Some(store.budget.clone());
            *tex.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)? = Some(Arc::new(Level::new(
                old.size,
                old.internal,
                Source::Rendered(plane.clone()),
            )));
            super::framebuffer::invalidate_completeness();
        }
        return Ok(Some(plane));
    }
    let has_mips = level == 0 && tex.higher[0].is_some();
    let plane = image_plane(old_ref, device, has_mips)?;
    if tex.touch().is_some() {
        bump_slot_mutation(Arc::as_ptr(slot) as usize);
    }
    Ok(Some(plane))
}
pub(super) fn render_target(slot: &Slot, level: i32, device: &Device) -> Result<Plane> {
    let mut tex = lock(slot);
    // Invalidate the sampled chain but only replace this attachment.
    // Earlier draws retain their snapshots of the previous generation.
    let old_ref = tex.at(level as usize).ok_or(INVALID_OPERATION)?;
    if let Source::Rendered(plane) = &old_ref.source
        && plane.format != super::framebuffer::RGBA4_FOURCC
    {
        if !old_ref.drawable() || old_ref.size.contains(&0) {
            return Err(INVALID_OPERATION);
        }
        let plane = if plane.buffer.file_id() == device.id() {
            plane.clone()
        } else {
            plane.local(device)?
        };
        // A shared single-BO GPU mip pyramid keeps the exact same BO, offsets,
        // strides and descriptor across renders to level 0 + `glGenerateMipmap`;
        // preserving `tex.chain` avoids per-frame `SampledImage` descriptor BO
        // allocations and global MRU invalidations.
        tex.drawn(level, Arc::as_ptr(slot));
        return Ok(plane);
    }
    if matches!(old_ref.source, Source::Rendered(_)) {
        let old = old_ref.clone();
        let mat = tex.materialize(&old)?;
        let has_mips = level == 0 && tex.higher[0].is_some();
        let plane = image_plane(&mat, device, has_mips)?;
        tex.touch();
        tex.cached_sample = None;
        tex.dynamic_spare = None;
        *tex.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)? = Some(Arc::new(Level::new(
            old.size,
            old.internal,
            Source::Rendered(plane.clone()),
        )));
        return Ok(plane);
    }
    if matches!(old_ref.source, Source::Owned(_)) {
        let old = old_ref.clone();
        let has_mips = level == 0 && tex.higher[0].is_some();
        let plane = image_plane(&old, device, has_mips)?;
        tex.touch();
        if let Source::Owned(store) = &old.source {
            tex.plane_budget = Some(store.budget.clone());
            *tex.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)? = Some(Arc::new(Level::new(
                old.size,
                old.internal,
                Source::Rendered(plane.clone()),
            )));
            super::framebuffer::invalidate_completeness();
        }
        return Ok(plane);
    }
    let has_mips = level == 0 && tex.higher[0].is_some();
    let plane = image_plane(old_ref, device, has_mips)?;
    if tex.touch().is_some() {
        bump_slot_mutation(Arc::as_ptr(slot) as usize);
    }
    Ok(plane)
}
#[derive(Default)]
pub(super) struct Names {
    names: super::FastMap<Option<Slot>>,
    retired_store: Arc<Mutex<std::sync::Weak<Level>>>,
    samplers: sampler::Names,
    last: u32,
    budget: Arc<AtomicUsize>,
}
impl Names {
    pub(super) fn lookup(&self, id: u32) -> Result<Slot> {
        self.names
            .get(&id)
            .and_then(Clone::clone)
            .ok_or(INVALID_OPERATION)
    }
    fn generate(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.names.len().saturating_add(n) > 65536 {
            return Err(OUT_OF_MEMORY);
        }
        self.names.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
        // Legacy binding can create an arbitrary unused name ahead of
        // the generator. Never replace such a texture with a reservation.
        let mut next = self.last;
        let mut free = 0;
        while free < n {
            next = next.checked_add(1).ok_or(OUT_OF_MEMORY)?;
            free = if self.names.contains_key(&next) {
                0
            } else {
                free + 1
            };
        }
        self.last = next;
        let first = next - (n as u32 - 1);
        for id in first..=self.last {
            self.names.insert(id, None);
        }
        Ok(first)
    }
    fn acquire(&mut self, key: u32, implicit: bool, is_buffer: bool) -> Result<Slot> {
        if !self.names.contains_key(&key) && implicit {
            if self.names.len() >= 65536 {
                return Err(OUT_OF_MEMORY);
            }
            self.names.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            self.names.insert(key, None);
        }
        let slot = self.names.get_mut(&key).ok_or(INVALID_OPERATION)?;
        let tex = slot
            .get_or_insert_with(|| {
                Arc::new(Mutex::new(Texture {
                    name: key,
                    buffer: is_buffer.then(buffer::State::default),
                    ..Default::default()
                }))
            })
            .clone();
        Ok(tex)
    }
}
#[derive(Clone, Copy)]
struct Unpack {
    alignment: usize,
    row_length: usize,
    skip_pixels: usize,
    skip_rows: usize,
    image_height: usize,
    skip_images: usize,
}
impl Default for Unpack {
    fn default() -> Self {
        Self {
            alignment: 4,
            row_length: 0,
            skip_pixels: 0,
            skip_rows: 0,
            image_height: 0,
            skip_images: 0,
        }
    }
}
#[derive(Clone, Copy)]
struct Rows {
    span: usize,
    start: usize,
    pitch: usize,
    row_bytes: usize,
    format: u32,
    /// These rows are for a level of half floats.
    half_float: bool,
    /// Type of the client's floats if the level stores smaller ones.
    convert: Option<u32>,
    /// The type of texels that have all channels in one word.
    packed: Option<u32>,
    /// The raw format of the level that these rows are for.
    raw: Option<u32>,
}
impl Unpack {
    fn layout(self, size: [u32; 2], bpp: usize) -> Result<(usize, usize, usize, usize)> {
        let [w, h] = size.map(|n| n as usize);
        let width = if self.row_length == 0 {
            w
        } else {
            self.row_length
        };
        let pitch = width
            .checked_mul(bpp)
            .and_then(|v| v.checked_next_multiple_of(self.alignment))
            .ok_or(INVALID_VALUE)?;
        let start = self
            .skip_rows
            .checked_mul(pitch)
            .and_then(|v| v.checked_add(self.skip_pixels.checked_mul(bpp)?))
            .ok_or(INVALID_VALUE)?;
        let row_bytes = w.checked_mul(bpp).ok_or(INVALID_VALUE)?;
        let end = start
            .checked_add(
                pitch
                    .checked_mul(h.saturating_sub(1))
                    .ok_or(INVALID_VALUE)?,
            )
            .and_then(|v| v.checked_add(row_bytes))
            .filter(|v| *v <= isize::MAX as usize)
            .ok_or(INVALID_VALUE)?;
        Ok((
            if size.contains(&0) { 0 } else { end },
            start,
            pitch,
            row_bytes,
        ))
    }

    /// Rows for a level of a raw format.
    fn raw_rows(self, size: [u32; 2], internal: u32, format: u32, ty: u32) -> Result<Rows> {
        let (_, stored_type) = raw_layout(internal).ok_or(INVALID_ENUM)?;
        let bpp = raw_client_bpp(internal, format, ty).ok_or(INVALID_OPERATION)?;
        let spread = Floats::of(internal).and_then(Floats::spread);
        let (span, start, pitch, row_bytes) = self.layout(size, bpp)?;
        Ok(Rows {
            span,
            start,
            pitch,
            row_bytes,
            format,
            half_float: half_float_bpp(internal).is_some(),
            convert: (ty != stored_type || spread.is_some()).then_some(ty),
            packed: None,
            raw: Some(internal),
        })
    }

    /// Fails if no color has such texels, both of which are `known_texels`.
    fn rows(self, size: [u32; 2], format: u32, ty: u32) -> Result<Rows> {
        let half_float = matches!(ty, HALF_FLOAT | FLOAT);
        let packed = match (format, ty) {
            (RGB, UNSIGNED_SHORT_5_6_5) => Some(2),
            (RGBA, UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1) => Some(2),
            (RGB | RGBA, UNSIGNED_INT_2_10_10_10_REV) => Some(4),
            _ => None,
        };
        if ty != U8 && !half_float && packed.is_none() {
            return Err(INVALID_OPERATION);
        }
        let bpp = if let Some(bytes) = packed {
            bytes
        } else if half_float {
            let floats = match format {
                RED => 1,
                RG => 2,
                RGB => 3,
                RGBA => 4,
                _ => return Err(INVALID_OPERATION),
            };
            if ty == FLOAT { 4 * floats } else { 2 * floats }
        } else {
            match format {
                RGBA | BGRA => 4,
                RGB => 3,
                ALPHA | LUMINANCE | RED => 1,
                LUMINANCE_ALPHA | RG => 2,
                _ => return Err(INVALID_OPERATION),
            }
        };
        let (span, start, pitch, row_bytes) = self.layout(size, bpp)?;
        Ok(Rows {
            span,
            start,
            pitch,
            row_bytes,
            format,
            half_float,
            convert: (ty == FLOAT).then_some(ty),
            packed: packed.map(|_| ty),
            raw: None,
        })
    }
}
impl Rows {
    /// The same rows so many bytes further on.
    fn behind(mut self, bytes: usize) -> Self {
        self.start += bytes;
        self.span += bytes;
        self
    }

    /// Copy tight rows of raw texels, such as integers or floats of 32 bits, or
    /// convert floats to them.
    /// SAFETY: caller guarantees `base` has the validated unpack span.
    unsafe fn copy_raw(
        &self,
        base: *const c_void,
        size: [u32; 2],
        dst: &mut [u8],
        at: [u32; 2],
        dst_width: u32,
    ) {
        if size.contains(&0) {
            return;
        }
        let w = size[0] as usize;
        let client_bpp = self.row_bytes / w;
        let internal = self.raw.unwrap_or(0);
        let bpp = native_bpp(internal).unwrap_or(client_bpp);
        for y in 0..size[1] as usize {
            let from = self.start + y * self.pitch;
            let offset = bpp * ((at[1] as usize + y) * dst_width as usize + at[0] as usize);
            let output = &mut dst[offset..offset + bpp * w];
            // SAFETY: checked end arithmetic, caller guarantees active rows.
            let row =
                unsafe { std::slice::from_raw_parts(base.cast::<u8>().add(from), self.row_bytes) };
            let Some(ty) = self.convert else {
                if client_bpp == bpp {
                    output.copy_from_slice(row);
                    continue;
                }
                // The level has a channel more than the program.
                let one = fourth(internal);
                for (texel, out) in row
                    .chunks_exact(client_bpp)
                    .zip(output.chunks_exact_mut(bpp))
                {
                    let (known, fourth) = out.split_at_mut(client_bpp);
                    known.copy_from_slice(texel);
                    fourth.copy_from_slice(one);
                }
                continue;
            };
            let Some(floats) = Floats::of(internal) else {
                return;
            };
            for (texel, out) in row
                .chunks_exact(client_bpp)
                .zip(output.chunks_exact_mut(bpp))
            {
                let given = floats::color_of(ty, texel);
                let color = floats.spread().map_or(given, |from| {
                    from.map(|i| match i {
                        4 => 0.0,
                        5 => 1.0,
                        _ => given[usize::from(i)],
                    })
                });
                floats.store(color, out);
            }
        }
    }

    /// SAFETY: the caller provides the required source bytes in the unpack
    /// layout, excluding padding beyond the last active row.
    unsafe fn copy(
        &self,
        base: *const c_void,
        size: [u32; 2],
        dst: &mut [u8],
        at: [u32; 2],
        dst_width: u32,
        channels: u32,
    ) {
        if size.contains(&0) {
            return;
        }
        if self.raw.is_some() {
            // SAFETY: the contract of this function is the same.
            unsafe { self.copy_raw(base, size, dst, at, dst_width) };
            return;
        }
        let w = size[0] as usize;
        if self.half_float {
            // The texel sizes of R16F, RG16F and RGBA16F in `native_bpp`.
            let dst_bpp = match channels {
                1 => 2,
                2 => 4,
                _ => 8,
            };
            let src_bpp = self.row_bytes / w;
            let one_f16 = 0x3c00u16.to_le_bytes();
            for y in 0..size[1] as usize {
                let from = self.start + y * self.pitch;
                let offset = dst_bpp * ((at[1] as usize + y) * dst_width as usize + at[0] as usize);
                let output = &mut dst[offset..offset + dst_bpp * w];
                // SAFETY: checked end arithmetic, caller guarantees active rows.
                let row = unsafe {
                    std::slice::from_raw_parts(base.cast::<u8>().add(from), self.row_bytes)
                };
                if self.convert == Some(FLOAT) {
                    for (texel, out) in row
                        .chunks_exact(src_bpp)
                        .zip(output.chunks_exact_mut(dst_bpp))
                    {
                        let mut color = [0, 0, 0, 0x3c00];
                        for (v, &bytes) in color.iter_mut().zip(texel.as_chunks().0) {
                            *v = f32_to_f16(f32::from_le_bytes(bytes));
                        }
                        for (bytes, v) in out.as_chunks_mut().0.iter_mut().zip(color) {
                            *bytes = v.to_le_bytes();
                        }
                    }
                    continue;
                }
                if src_bpp == dst_bpp {
                    output.copy_from_slice(row);
                    continue;
                }
                for (p, out) in row
                    .chunks_exact(src_bpp)
                    .zip(output.chunks_exact_mut(dst_bpp))
                {
                    out.fill(0);
                    let copy_n = src_bpp.min(dst_bpp);
                    out[..copy_n].copy_from_slice(&p[..copy_n]);
                    if dst_bpp == 8 && src_bpp < 8 {
                        out[6..8].copy_from_slice(&one_f16);
                    }
                }
            }
            return;
        }
        for y in 0..size[1] as usize {
            let from = self.start + y * self.pitch;
            let offset = 4 * ((at[1] as usize + y) * dst_width as usize + at[0] as usize);
            let output = &mut dst[offset..offset + 4 * w];
            // SAFETY: checked end arithmetic, caller guarantees active rows.
            let row =
                unsafe { std::slice::from_raw_parts(base.cast::<u8>().add(from), self.row_bytes) };
            match self.packed {
                Some(ty) => convert::packed(ty, channels, row, output),
                None => convert::bytes(self.format, channels, row, output),
            }
        }
    }
}

static TEX_DELETE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static TEX_MUTATION_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static TEX_STORAGE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
const MUT_EPOCH_BUCKETS: usize = 64;
static TEX_MUT_BUCKETS: [std::sync::atomic::AtomicU64; MUT_EPOCH_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(1) }; MUT_EPOCH_BUCKETS];

#[inline]
fn slot_mut_bucket(slot_ptr: usize) -> usize {
    ((slot_ptr >> 6).wrapping_mul(0x9e37_79b9)) & (MUT_EPOCH_BUCKETS - 1)
}

#[inline]
pub(super) fn bump_slot_mutation(slot_ptr: usize) {
    TEX_MUT_BUCKETS[slot_mut_bucket(slot_ptr)].fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
fn combined_mut_epoch(slot_ptr: usize) -> u64 {
    let global = TEX_MUTATION_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let local =
        TEX_MUT_BUCKETS[slot_mut_bucket(slot_ptr)].load(std::sync::atomic::Ordering::Acquire);
    (global << 32) | (local & 0xffff_ffff)
}

#[inline]
pub(super) fn bump_mutation_epoch() {
    TEX_MUTATION_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(super) fn bump_storage_epoch() {
    TEX_STORAGE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    TEX_MUTATION_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(super) fn storage_epoch() -> u64 {
    TEX_STORAGE_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

struct SampleMruEntry {
    epoch: u64,
    slot_ptr: usize,
    sampler_ptr: usize,
    utiled: bool,
    no_mip_sync: bool,
    sample: Sample,
}

enum RetiredTex {
    Sample(Sample),
    Level(Arc<Level>),
    Drain(std::sync::mpsc::SyncSender<()>),
}

static TEX_RETIRE_TX: std::sync::OnceLock<std::sync::mpsc::SyncSender<RetiredTex>> =
    std::sync::OnceLock::new();

fn retire_sender() -> Option<&'static std::sync::mpsc::SyncSender<RetiredTex>> {
    if cfg!(any(test, debug_assertions)) || super::vertex::strict_audit() {
        return None;
    }
    Some(TEX_RETIRE_TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<RetiredTex>(64);
        let _ = std::thread::Builder::new()
            .name("g31-tex-retire".into())
            .spawn(move || {
                let _own = g31_linux::threads::DriverThread::new();
                while let Ok(item) = rx.recv() {
                    match item {
                        RetiredTex::Sample(s) => drop(s),
                        RetiredTex::Level(l) => drop(l),
                        RetiredTex::Drain(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            });
        tx
    }))
}

fn retire_sample(sample: Sample) {
    if Arc::strong_count(&sample.0) == 1
        && let Some(tx) = retire_sender()
    {
        let _ = tx.try_send(RetiredTex::Sample(sample));
    }
}

fn retire_level(level: Arc<Level>) {
    if Arc::strong_count(&level) == 1
        && let Some(tx) = retire_sender()
    {
        let _ = tx.try_send(RetiredTex::Level(level));
    }
}

fn drain_retired() {
    if let Some(tx) = TEX_RETIRE_TX.get() {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        if tx.send(RetiredTex::Drain(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

const SAMPLE_MRU_SETS: usize = 128;
const SAMPLE_MRU_SLOTS: usize = SAMPLE_MRU_SETS * 2;
const TEX2D_CACHE_SLOTS: usize = 1024;

#[inline]
fn sample_mru_base(slot_ptr: usize, sampler_ptr: usize) -> usize {
    ((((slot_ptr >> 6).wrapping_mul(0x9e37_79b9)) ^ (sampler_ptr >> 4)) & (SAMPLE_MRU_SETS - 1))
        << 1
}

#[derive(Default)]
struct SampleMruCache {
    delete_epoch: u64,
    entries: Vec<Option<SampleMruEntry>>,
}

#[derive(Default)]
pub(super) struct Units {
    pub(super) utiled: bool,
    images: [image::Unit; image::LIMIT as usize],
    active: usize,
    ids: Each<u32>,
    cube_ids: Each<u32>,
    array_ids: Each<u32>,
    samplers: Each<Option<Arc<sampler::Object>>>,
    /// What a lookup without a texture finds, as floats and as integers with
    /// and without a sign.
    black: [std::sync::OnceLock<Arc<Level>>; 3],
    /// The least depth.
    nearest: std::sync::OnceLock<Arc<Level>>,
    default_texture: Slot,
    default_cube: layers::NoCube,
    default_array: Slot,
    default_volume: Slot,
    volumes: Each<Option<Slot>>,
    multisampled: Each<Option<Slot>>,
    default_multisampled: Slot,
    textures: Each<Option<Slot>>,
    cubes: Each<Option<Slot>>,
    cube_faces: Each<Option<layers::Images>>,
    arrays: Each<Option<Slot>>,
    buffers: Each<Option<Slot>>,
    default_buffer: std::sync::OnceLock<Slot>,
    unpack: Unpack,
    tex2d_cache: Vec<(u32, Option<Slot>)>,
    tex2d_cache_epoch: u64,
    sample_mru: std::cell::RefCell<SampleMruCache>,
}
impl Units {
    fn unit(&self, i: usize) -> &Slot {
        self.textures[i].as_ref().unwrap_or(&self.default_texture)
    }
    /// The texture that a sampler of this kind reads, and a number that counts
    /// up whenever something changes in it. None if several counts would be
    /// needed.
    pub(super) fn changes(
        &self,
        unit: i32,
        kind: g31_compiler::graphics::SamplerKind,
    ) -> Option<(usize, u64)> {
        use g31_compiler::graphics::SamplerKind;
        let i = usize::try_from(unit).ok().filter(|&i| i < UNITS)?;
        let slot = match kind {
            SamplerKind::Tex2D | SamplerKind::Tex2DShadow => self.unit(i),
            SamplerKind::Tex2DArray | SamplerKind::Tex2DArrayShadow => self.array_unit(i),
            SamplerKind::Tex3D => self.volume_unit(i),
            SamplerKind::Tex2DMS => self.samples_unit(i),
            SamplerKind::Cube
            | SamplerKind::CubeShadow
            | SamplerKind::CubeArray
            | SamplerKind::CubeArrayShadow
            | SamplerKind::Tex2DMSArray
            | SamplerKind::Buffer => return None,
        };
        let slot = Arc::as_ptr(slot) as usize;
        Some((slot, combined_mut_epoch(slot)))
    }
    fn cube_unit(&self, i: usize) -> &Slot {
        self.cubes[i].as_ref().unwrap_or(&self.default_cube.texture)
    }
    fn faces(&self, i: usize) -> &layers::Images {
        self.cube_faces[i]
            .as_ref()
            .unwrap_or(&self.default_cube.sides)
    }
    fn array_unit(&self, i: usize) -> &Slot {
        self.arrays[i].as_ref().unwrap_or(&self.default_array)
    }
    fn volume_unit(&self, i: usize) -> &Slot {
        self.volumes[i].as_ref().unwrap_or(&self.default_volume)
    }
    fn sampling_target(&self, target: u32) -> Result<&Slot> {
        match target {
            TEXTURE_3D => Ok(self.volume_unit(self.active)),
            _ if is_face(target) => Err(INVALID_ENUM),
            _ => self.active(target),
        }
    }
    /// The texture whose levels an image target selects.
    fn image_target(&self, target: u32) -> Result<&Slot> {
        if target == TARGET || is_face(target) {
            self.active(target)
        } else {
            Err(INVALID_ENUM)
        }
    }
    pub(in crate::gl) fn active(&self, target: u32) -> Result<&Slot> {
        match target {
            TARGET => Ok(self.unit(self.active)),
            TEXTURE_CUBE_MAP => Ok(self.cube_unit(self.active)),
            _ if is_face(target) => {
                Ok(&self.faces(self.active)[(target - TEXTURE_CUBE_MAP_POSITIVE_X) as usize])
            }
            TEXTURE_2D_ARRAY => Ok(self.array_unit(self.active)),
            samples::TARGET => Ok(self.samples_unit(self.active)),
            _ => Err(INVALID_ENUM),
        }
    }
    /// True only when capturing `index` will read back a GPU-rendered level on
    /// the CPU to assemble a mipmap chain. Single-level sampling defers sync to
    /// submission so draw recording overlaps in-flight FBO rendering.
    pub(super) fn needs_mip_sync(&self, index: i32) -> bool {
        if !(0..UNITS as i32).contains(&index) {
            return false;
        }
        let override_state = self.samplers[index as usize]
            .as_ref()
            .map(|s| *lock(&s.state));
        let t = lock(self.unit(index as usize));
        let sampling = override_state.unwrap_or(t.params.sampling);
        if sampling.min < 0x2700 {
            return false;
        }
        let (first, last) = t.window();
        let Some(base) = t.at(first) else {
            return false;
        };
        if base.size.contains(&0) || first > last {
            return false;
        }
        let n = levels_for(base.size).min(last - first + 1);
        if n <= 1 {
            return false;
        }
        let needs_chain = t.chain.as_ref().is_none_or(|chain| {
            chain.levels.len() != n
                || chain.first != first
                || matches!(base.source, Source::External(_))
        });
        if !needs_chain || t.is_shared_rendered_mips(first, n) {
            return false;
        }
        (0..n).any(|i| t.at(first + i).is_some_and(|v| v.source.buffer().is_some()))
    }
    /// Drop what later draws would use again of a texture that changes.
    fn forget_samples(&mut self, slot: &Slot) {
        for entry in &mut self.sample_mru.get_mut().entries {
            if entry
                .as_ref()
                .is_some_and(|e| e.slot_ptr == Arc::as_ptr(slot) as usize)
            {
                *entry = None;
            }
        }
    }
    pub(super) fn selected(&self, index: i32) -> Result<Option<Sample>> {
        if !(0..UNITS as i32).contains(&index) {
            return Err(INVALID_OPERATION);
        }
        let state = self.samplers[index as usize]
            .as_ref()
            .map(|s| *lock(&s.state));
        let mut texture = lock(self.unit(index as usize));
        texture.snapshot(state, self.utiled)
    }
    /// Single-lock fast path combining `needs_mip_sync` + `capture` for `Tex2D`.
    /// Returns `Ok(None)` only when `check_mip_sync` is true and a GPU-backed
    /// mipmap chain must synchronize detached handoff passes before materializing.
    pub(super) fn capture_tex2d_or_sync(
        &self,
        index: i32,
        texels: TexelClass,
        check_mip_sync: bool,
    ) -> Result<Option<Sample>> {
        if !(0..UNITS as i32).contains(&index) {
            return Err(INVALID_OPERATION);
        }
        let idx = index as usize;
        let slot = self.unit(idx);
        let slot_ptr = Arc::as_ptr(slot) as usize;
        let sampler_ptr = self.samplers[idx]
            .as_ref()
            .map_or(0usize, |s| Arc::as_ptr(s) as usize);
        let mut_epoch = combined_mut_epoch(slot_ptr);
        let del_epoch = TEX_DELETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let mru_base = sample_mru_base(slot_ptr, sampler_ptr);
        {
            let mru = self.sample_mru.borrow();
            if mru.delete_epoch == del_epoch && mru.entries.len() == SAMPLE_MRU_SLOTS {
                for off in 0..2 {
                    if let Some(entry) = mru.entries[mru_base + off].as_ref()
                        && entry.epoch == mut_epoch
                        && entry.slot_ptr == slot_ptr
                        && entry.sampler_ptr == sampler_ptr
                        && entry.utiled == self.utiled
                        && (!check_mip_sync || entry.no_mip_sync)
                    {
                        if entry
                            .sample
                            .level
                            .source
                            .buffer()
                            .is_some_and(|b| b.image_failed())
                        {
                            return Err(INVALID_OPERATION);
                        }
                        return Ok(Some(entry.sample.clone()));
                    }
                }
            }
        }
        let pre_epoch = if sampler_ptr != 0 {
            combined_mut_epoch(slot_ptr)
        } else {
            0
        };
        let state = self.samplers[idx].as_ref().map(|s| *lock(&s.state));
        let mut texture = lock(slot);
        let sampling = state.unwrap_or(texture.params.sampling);
        let mut no_mip_sync = sampling.min < 0x2700;
        if !no_mip_sync {
            let (first, last) = texture.window();
            if let Some(base) = texture.at(first)
                && !base.size.contains(&0)
                && first <= last
            {
                let n = levels_for(base.size).min(last - first + 1);
                if n <= 1 {
                    no_mip_sync = true;
                } else {
                    let any_gpu = (0..n).any(|i| {
                        texture
                            .at(first + i)
                            .is_some_and(|v| v.source.buffer().is_some())
                    });
                    if !any_gpu || texture.is_shared_rendered_mips(first, n) {
                        no_mip_sync = true;
                    } else if check_mip_sync {
                        let needs_chain = texture.chain.as_ref().is_none_or(|chain| {
                            chain.levels.len() != n
                                || chain.first != first
                                || matches!(base.source, Source::External(_))
                        });
                        if needs_chain {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        let snapshot = texture.snapshot(state, self.utiled)?;
        let cur_epoch = if sampler_ptr != 0 {
            pre_epoch
        } else {
            combined_mut_epoch(slot_ptr)
        };
        let cur_del = TEX_DELETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        drop(texture);
        if let Some(sample) = snapshot {
            if sample.stack.is_none()
                && !matches!(sample.level.source, Source::External(_))
                && (sample.chain.is_none() || no_mip_sync)
            {
                let mut mru = self.sample_mru.borrow_mut();
                if mru.delete_epoch != cur_del || mru.entries.len() != SAMPLE_MRU_SLOTS {
                    for slot_entry in &mut mru.entries {
                        if let Some(old) = slot_entry.take() {
                            retire_sample(old.sample);
                        }
                    }
                    if mru.entries.len() != SAMPLE_MRU_SLOTS {
                        mru.entries.resize_with(SAMPLE_MRU_SLOTS, || None);
                    }
                    mru.delete_epoch = cur_del;
                }
                let new_entry = SampleMruEntry {
                    epoch: cur_epoch,
                    slot_ptr,
                    sampler_ptr,
                    utiled: self.utiled,
                    no_mip_sync,
                    sample: sample.clone(),
                };
                let replace_way0 = mru.entries[mru_base].as_ref().is_none_or(|e| {
                    (e.slot_ptr == slot_ptr && e.sampler_ptr == sampler_ptr)
                        || e.epoch != combined_mut_epoch(e.slot_ptr)
                });
                if replace_way0 {
                    if let Some(old) = mru.entries[mru_base].replace(new_entry) {
                        retire_sample(old.sample);
                    }
                    if mru.entries[mru_base + 1]
                        .as_ref()
                        .is_some_and(|e| e.slot_ptr == slot_ptr && e.sampler_ptr == sampler_ptr)
                        && let Some(old) = mru.entries[mru_base + 1].take()
                    {
                        retire_sample(old.sample);
                    }
                } else {
                    // Promote new entry into way 0, demoting previous way 0 to way 1 (2-way LRU).
                    let old0 = mru.entries[mru_base].replace(new_entry);
                    if let Some(prev0) = old0
                        && let Some(evicted) = mru.entries[mru_base + 1].replace(prev0)
                    {
                        retire_sample(evicted.sample);
                    }
                }
            }
            return Ok(Some(sample));
        }
        let kind = g31_compiler::graphics::SamplerKind::Tex2D;
        self.missing(kind, texels, None).map(Some)
    }
    #[cfg(test)]
    fn capture(&self, index: i32) -> Result<Sample> {
        let kind = g31_compiler::graphics::SamplerKind::Tex2D;
        self.capture_kind(index, kind, TexelClass::Float)
    }
    /// The texture that a sampler of this kind reads. If there is none, a
    /// lookup finds black, as what the sampler has.
    pub(super) fn capture_kind(
        &self,
        index: i32,
        kind: g31_compiler::graphics::SamplerKind,
        texels: TexelClass,
    ) -> Result<Sample> {
        use g31_compiler::graphics::SamplerKind;
        match kind {
            SamplerKind::Tex2D => match self.selected(index)? {
                Some(sample) => Ok(sample),
                None => self.missing(kind, texels, None),
            },
            SamplerKind::Tex2DShadow => {
                if !(0..UNITS as i32).contains(&index) {
                    return Err(INVALID_OPERATION);
                }
                let state = self.samplers[index as usize]
                    .as_ref()
                    .map(|s| *lock(&s.state));
                let mut texture = lock(self.unit(index as usize));
                let (sampling, compare) = state.unwrap_or(texture.params.sampling).shadow()?;
                let Some(sample) = texture.snapshot(Some(sampling), false)? else {
                    drop(texture);
                    return self.missing(kind, texels, Some(compare));
                };
                if !is_depth_format(sample.level.internal) {
                    return Err(INVALID_OPERATION);
                }
                let mut params = sample.params;
                params.compare = Some(compare);
                Ok(Sample::from_inner(SampleInner {
                    utiled: sample.utiled,
                    texels: sample.texels,
                    row: sample.row,
                    level: sample.level.clone(),
                    chain: sample.chain.clone(),
                    stack: None,
                    stencil: false,
                    sampler: sample.sampler,
                    params,
                    cached_host: None,
                    settled: Default::default(),
                }))
            }
            SamplerKind::Tex2DMS => self.capture_samples(index, texels),
            _ => self.capture_stack(index, kind, texels),
        }
    }
}
unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let first = lock(&c.objects).textures.generate(n as usize)?;
        // SAFETY: caller supplied space for n texture names.
        for i in 0..n {
            unsafe { out.add(i as usize).write(first + i as u32) }
        }
        Ok(())
    })
}
/// Whether a texture among `names` takes part in what has been recorded as a
/// target. As a source it lives on until its last draw has ended.
fn any_target(c: &Binding, names: &[u32]) -> bool {
    let objects = lock(&c.objects);
    names.iter().any(|name| {
        let Some(Some(tex)) = objects.textures.names.get(name) else {
            return false;
        };
        let images = lock(tex).images.clone();
        std::iter::once(tex)
            .chain(images.iter().flat_map(|images| images.iter()))
            .any(|slot| c.frames.has_attached(slot) || super::vertex::is_copy_target(c, slot))
    })
}
unsafe extern "C" fn delete(n: i32, ptr: *const u32) {
    let targets = current(|c| {
        if n <= 0 || ptr.is_null() {
            return Ok(false);
        }
        // SAFETY: the caller supplies `n` readable names.
        Ok(any_target(c, unsafe {
            std::slice::from_raw_parts(ptr, n as usize)
        }))
    });
    if targets && !synchronize() {
        return;
    }
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if n < 0 || (n > 0 && ptr.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut objects = lock(&c.objects);
        let mut deleted_any = false;
        for i in 0..n as usize {
            // SAFETY: caller supplies n readable names.
            let key = unsafe { ptr.add(i).read() };
            if let Some(Some(tex)) = objects.textures.names.remove(&key) {
                deleted_any = true;
                let images = lock(&tex).images.clone();
                let images = images.iter().flat_map(|images| images.iter());
                for slot in std::iter::once(&tex).chain(images) {
                    c.frames.forget_texture(slot);
                    c.textures.forget_image(slot);
                }
                for slot in c.textures.buffers.iter_mut() {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                    }
                }
                for (unit, slot) in c.textures.textures.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                        c.textures.ids[unit] = 0;
                        if c.compatibility {
                            c.legacy.bound_texture(unit, 0);
                        }
                    }
                }
                for (unit, slot) in c.textures.cubes.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                        c.textures.cube_faces[unit] = None;
                        c.textures.cube_ids[unit] = 0;
                    }
                }
                let units = &mut c.textures;
                for slot in units
                    .volumes
                    .iter_mut()
                    .chain(units.multisampled.iter_mut())
                {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                    }
                }
                for (unit, slot) in c.textures.arrays.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                        c.textures.array_ids[unit] = 0;
                    }
                }
            }
        }
        if deleted_any {
            TEX_DELETE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            bump_storage_epoch();
            c.textures.tex2d_cache = Default::default();
            c.textures.tex2d_cache_epoch = 0;
            c.textures.sample_mru.get_mut().entries = Default::default();
            c.textures.sample_mru.get_mut().delete_epoch = 0;
        }
        Ok(())
    })
}
extern "C" fn is_texture(id: u32) -> u8 {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        Ok(lock(&c.objects)
            .textures
            .names
            .get(&id)
            .is_some_and(Option::is_some) as u8)
    })
}
/// The kinds of textures that keep their texels themselves.
fn has_parameters(target: u32) -> bool {
    matches!(
        target,
        TARGET | TEXTURE_CUBE_MAP | TEXTURE_2D_ARRAY | TEXTURE_3D | samples::TARGET
    )
}
extern "C" fn bind(target: u32, id: u32) {
    within(|c| {
        if target == TARGET && !c.compatibility {
            // The next draw finds out by itself which one it has.
            c.repeat.change_texture();
        } else {
            c.repeat.forget();
        }
        if target != buffer::TARGET && !has_parameters(target) {
            return Err(INVALID_ENUM);
        }
        if c.compatibility {
            return super::legacy::bind_texture(c, target, id);
        }
        bind_name(c, target, id)
    })
}
pub(super) fn bind_name(c: &mut Binding, target: u32, id: u32) -> Result<()> {
    if target == TARGET {
        let active = c.textures.active;
        if id == 0 {
            if c.textures.ids[active] == 0 && c.textures.textures[active].is_none() {
                if c.compatibility {
                    c.legacy.bound_texture(active, 0);
                }
                return Ok(());
            }
            c.textures.textures[active] = None;
            c.textures.ids[active] = 0;
            if c.compatibility {
                c.legacy.bound_texture(active, 0);
            }
            return Ok(());
        }
        let epoch = TEX_DELETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let cache_idx = (id as usize) & (TEX2D_CACHE_SLOTS - 1);
        if c.textures.tex2d_cache_epoch == epoch {
            if c.textures.ids[active] == id && c.textures.textures[active].is_some() {
                if c.compatibility {
                    c.legacy.bound_texture(active, id);
                }
                return Ok(());
            }
            if let Some((cid, Some(tex))) = c.textures.tex2d_cache.get(cache_idx)
                && *cid == id
            {
                c.textures.textures[active] = Some(tex.clone());
                c.textures.ids[active] = id;
                if c.compatibility {
                    c.legacy.bound_texture(active, id);
                }
                return Ok(());
            }
        }
        let tex = lock(&c.objects).textures.acquire(
            id,
            c.compatibility || c.client == Client::Es,
            false,
        )?;
        {
            let mut locked = lock(&tex);
            if locked.buffer.is_some() {
                return Err(INVALID_OPERATION);
            }
            if locked.target == 0 {
                locked.target = TARGET;
            } else if locked.target != TARGET {
                return Err(INVALID_OPERATION);
            }
        }
        if c.textures.tex2d_cache_epoch != epoch
            || c.textures.tex2d_cache.len() != TEX2D_CACHE_SLOTS
        {
            c.textures.tex2d_cache.clear();
            c.textures
                .tex2d_cache
                .resize_with(TEX2D_CACHE_SLOTS, || (0, None));
            c.textures.tex2d_cache_epoch = epoch;
        }
        c.textures.tex2d_cache[cache_idx] = (id, Some(tex.clone()));
        c.textures.textures[active] = Some(tex);
        c.textures.ids[active] = id;
        if c.compatibility {
            c.legacy.bound_texture(active, id);
        }
        return Ok(());
    }
    let tex = if id == 0 {
        None
    } else {
        let is_buffer = target == buffer::TARGET;
        let tex = lock(&c.objects).textures.acquire(
            id,
            c.compatibility || c.client == Client::Es,
            is_buffer,
        )?;
        let mut locked = lock(&tex);
        if locked.buffer.is_some() != is_buffer {
            return Err(INVALID_OPERATION);
        }
        if !is_buffer {
            if locked.target == 0 {
                locked.target = target;
            } else if locked.target != target {
                return Err(INVALID_OPERATION);
            }
        }
        if target == samples::TARGET && locked.samples.is_none() {
            locked.samples = Some(super::framebuffer::Multisampled::new(id));
        }
        drop(locked);
        Some(tex)
    };
    if target == buffer::TARGET {
        c.textures.buffers[c.textures.active] = tex;
        return Ok(());
    }
    if target == TEXTURE_CUBE_MAP {
        c.textures.cube_faces[c.textures.active] = tex.as_ref().map(|tex| lock(tex).sides());
        c.textures.cubes[c.textures.active] = tex;
        c.textures.cube_ids[c.textures.active] = id;
        return Ok(());
    }
    if target == TEXTURE_3D {
        c.textures.volumes[c.textures.active] = tex;
        return Ok(());
    }
    if target == samples::TARGET {
        c.textures.multisampled[c.textures.active] = tex;
        return Ok(());
    }
    if target == TEXTURE_2D_ARRAY {
        c.textures.arrays[c.textures.active] = tex;
        c.textures.array_ids[c.textures.active] = id;
        return Ok(());
    }
    c.textures.textures[c.textures.active] = tex;
    c.textures.ids[c.textures.active] = id;
    if c.compatibility {
        c.legacy.bound_texture(c.textures.active, id);
    }
    Ok(())
}
pub(super) fn select(c: &mut Binding, unit: u32) -> Result<()> {
    let id = unit.wrapping_sub(UNIT0) as usize;
    if id >= units(c.client) {
        return Err(INVALID_ENUM);
    }
    c.textures.active = id;
    if c.compatibility {
        c.legacy.select_texture(id);
    }
    Ok(())
}
extern "C" fn active(unit: u32) {
    current(|c| {
        if c.compatibility {
            super::legacy::active_texture(c, unit)
        } else {
            select(c, unit)
        }
    })
}
extern "C" fn pixel_store(name: u32, value: i32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if matches!(name, 0x0d02..=0x0d05) {
            return super::pack::set(c, name, value);
        }
        let n = usize::try_from(value).map_err(|_| INVALID_VALUE)?;
        let unpack = &mut c.textures.unpack;
        match name {
            0x0cf5 if matches!(n, 1 | 2 | 4 | 8) => unpack.alignment = n,
            0x0cf5 => return Err(INVALID_VALUE),
            0x0cf2 => unpack.row_length = n,
            0x0cf3 => unpack.skip_rows = n,
            0x0cf4 => unpack.skip_pixels = n,
            0x806d => unpack.skip_images = n,
            0x806e => unpack.image_height = n,
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    })
}
pub(super) fn parameter(c: &Binding, target: u32, p: u32, v: Value) -> Result<()> {
    let slot = c.textures.sampling_target(target)?;
    if target == samples::TARGET {
        samples::takes_parameter(p, v)?;
    }
    {
        let mut tex = lock(slot);
        if tex.params.set(c.client, p, v)? {
            bump_slot_mutation(Arc::as_ptr(slot) as usize);
        }
        if matches!(p, BASE_LEVEL | MAX_LEVEL) {
            tex.hand_on_limits();
        }
    }
    if matches!(p, BASE_LEVEL | MAX_LEVEL) {
        super::framebuffer::invalidate_completeness();
    }
    Ok(())
}
#[cfg(test)]
fn param(target: u32, p: u32, v: i32) {
    current(|c| parameter(c, target, p, Value::Integer(v)))
}
pub(super) fn integer(c: &Binding, p: u32) -> Result<i32> {
    let most = units(c.client);
    let units = &c.textures;
    let active = units.active;
    Ok(match p {
        0x0cf2 => units.unpack.row_length as i32,
        0x0cf3 => units.unpack.skip_rows as i32,
        0x0cf4 => units.unpack.skip_pixels as i32,
        0x0cf5 => units.unpack.alignment as i32,
        0x806d => units.unpack.skip_images as i32,
        0x806e => units.unpack.image_height as i32,
        0x0d33 => 16384,
        0x8b4d => most as i32,
        0x84e0 => (UNIT0 + active as u32) as i32,
        0x8069 => units.ids[active] as i32,
        0x806a => name(units.volume_unit(active)) as i32,
        0x9104 => name(units.samples_unit(active)) as i32,
        0x8073 => MAX_3D,
        0x8514 => units.cube_ids[active] as i32,
        0x8c1d => units.array_ids[active] as i32,
        0x8c2c => units.buffers[active]
            .as_ref()
            .map_or(0, |v| lock(v).name as i32),
        0x8c2b => buffer::TEXELS as i32,
        0x919f if c.client == Client::Es => buffer::ALIGNMENT as i32,
        0x8919 if !c.compatibility => units.samplers[active].as_ref().map_or(0, |s| s.name as i32),
        0x84fd => g31_linux::MAX_LOD_BIAS as i32,
        0x84ff => 16,
        _ => return Err(INVALID_ENUM),
    })
}
fn extent(width: i32, height: i32) -> Result<[u32; 2]> {
    if !(0..=16384).contains(&width) || !(0..=16384).contains(&height) {
        return Err(INVALID_VALUE);
    }
    Ok([width as u32, height as u32])
}
mod samples;
mod upload;
pub(super) use samples::{TARGET as MULTISAMPLED, attached as multisampled};
pub(super) use upload::Upload;
use upload::{image, sub};
/// Whether `glTexStorage` takes a format, with that of its blocks if it has any.
fn storable(client: Client, format: u32) -> Result<Option<blocks::Spec>> {
    let compressed = blocks::supported(client, format);
    if compressed.is_none()
        && Integers::of(format).is_none()
        && Floats::of(format).is_none()
        && !matches!(
            format,
            R8 | RG8
                | RGB8
                | RGB565
                | RGBA4
                | RGB5_A1
                | RGBA8
                | SRGB8
                | SRGB8_ALPHA8
                | RGB10_A2
                | DEPTH16
                | DEPTH24
                | DEPTH32F
                | D24S8
                | D32FS8
        )
    {
        return Err(INVALID_ENUM);
    }
    Ok(compressed)
}
extern "C" fn storage(target: u32, levels: i32, format: u32, w: i32, h: i32) {
    current(|c| {
        let format = kept_as(c.client, format);
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !matches!(target, TARGET | TEXTURE_CUBE_MAP) {
            return Err(INVALID_ENUM);
        }
        let slot = c.textures.active(target)?.clone();
        {
            // The default texture has no name.
            let tex = lock(&slot);
            if tex.name == 0 || tex.immutable {
                return Err(INVALID_OPERATION);
            }
        }
        let compressed = storable(c.client, format)?;
        let size = extent(w, h)?;
        if size.contains(&0) || levels < 1 {
            return Err(INVALID_VALUE);
        }
        if levels as usize > levels_for(size) {
            return Err(INVALID_OPERATION);
        }
        let images = if target == TEXTURE_CUBE_MAP {
            if w != h {
                return Err(INVALID_VALUE);
            }
            c.textures.faces(c.textures.active).to_vec()
        } else {
            vec![slot.clone()]
        };
        let budget = lock(&c.objects).textures.budget.clone();
        // Commit the immutable store only after every allocation succeeded.
        let mut stores = Vec::with_capacity(images.len());
        for image in &images {
            super::framebuffer::before_orphan(c, image, None)?;
            let mut next = Texture {
                immutable: true,
                ..Default::default()
            };
            for i in 0..levels {
                let shape = mip_extent(size, i as usize);
                let source = if let Some(spec) = compressed {
                    Source::Blocks(Pixels::allocate(&budget, spec.bytes(shape)?)?)
                } else {
                    Source::Owned(blank(&budget, shape, format)?)
                };
                *next.at_mut(i)? = Some(Arc::new(Level::new(shape, format, source)));
            }
            stores.push(next);
        }
        for (image, next) in images.iter().zip(stores) {
            let mut tex = lock(image);
            *tex = Texture {
                name: tex.name,
                target: tex.target,
                place: tex.place,
                changes: tex.changes.clone(),
                params: tex.params,
                ..next
            };
            tex.touch();
        }
        lock(&slot).immutable = true;
        super::framebuffer::invalidate_completeness();
        Ok(())
    })
}
extern "C" fn image_target(target: u32, key: g31_abi::Handle) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = c.textures.active(target)?.clone();
        let img = interop::image(key).ok_or(INVALID_VALUE)?;
        if img.planes.len() != 1
            || !matches!(
                &img.format.to_le_bytes(),
                b"AR24" | b"AB24" | b"XR24" | b"XB24"
            )
            || img.planes[0].modifier != 0
            || !img.planes[0].offset.is_multiple_of(64)
            || !img.planes[0].stride.is_multiple_of(64)
        {
            return Err(INVALID_OPERATION);
        }
        super::framebuffer::before_orphan(c, &slot, None)?;
        let budget = lock(&c.objects).textures.budget.clone();
        let mut tex = lock(&slot);
        if tex.immutable {
            return Err(INVALID_OPERATION);
        }
        tex.plane_budget = Some(budget);
        tex.touch();
        tex.dynamic_spare = None;
        tex.higher.fill(None);
        tex.level = Some(Arc::new(Level::new(
            [img.width, img.height],
            if matches!(&img.format.to_le_bytes(), b"XR24" | b"XB24") {
                0x8051
            } else {
                RGBA8
            },
            Source::External(img),
        )));
        bump_storage_epoch();
        super::framebuffer::invalidate_completeness();
        Ok(())
    })
}
fn gpu_downsample_shader() -> Result<&'static g31_compiler::graphics::Program> {
    static PROG: std::sync::OnceLock<std::result::Result<g31_compiler::graphics::Program, ()>> =
        std::sync::OnceLock::new();
    let res = PROG.get_or_init(|| {
        let mut vs = g31_compiler::graphics::compile_uv_vertex(
            "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}",
        )
        .map_err(|_| ())?;
        let mut fs = g31_compiler::graphics::compile_sampled_fragment(
            "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D source; layout(location=0) out vec4 color; void main(){color=texture(source,uv);}",
        )
        .map_err(|_| ())?;
        if !cfg!(any(test, debug_assertions)) {
            vs.enable_fast_opt();
            fs.enable_fast_opt();
        }
        g31_compiler::graphics::link(&vs, &fs).map_err(|_| ())
    });
    res.as_ref().map_err(|_| INVALID_OPERATION)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MipViewKey {
    dev_id: u64,
    bo_gen: u64,
    offset: u32,
    stride: u32,
    size: [u32; 2],
    internal: u32,
    linear: bool,
}

#[allow(clippy::too_many_arguments)]
fn cached_mip_source_view(
    device: &Device,
    bo: &g31_linux::Buffer,
    size: [u32; 2],
    mip: g31_linux::LinearMip,
    internal: u32,
    tex_fmt: g31_linux::TextureFormat,
    is_srgb: bool,
    linear: bool,
) -> Result<SampledImage> {
    static CACHE: std::sync::OnceLock<Mutex<Vec<(MipViewKey, SampledImage)>>> =
        std::sync::OnceLock::new();
    let key = MipViewKey {
        dev_id: device.id(),
        bo_gen: bo.generation(),
        offset: mip.offset,
        stride: mip.row_pitch,
        size,
        internal,
        linear,
    };
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(32)));
    {
        let guard = lock(mutex);
        if let Some((_, view)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(view.clone());
        }
    }
    let filter = if linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let sampler = Sampler {
        min: filter,
        mag: filter,
        wrap: [Wrap::Clamp, Wrap::Clamp],
        ..Sampler::NEAREST
    };
    let mut params = SamplerParams::default();
    if matches!(internal, RGB | RGB8 | RGB565) {
        params.swizzle[3] = 5;
    }
    let view = device
        .sample_mips(bo, size, &[mip], tex_fmt, is_srgb, sampler, params)
        .map_err(|_| INVALID_OPERATION)?;
    let mut guard = lock(mutex);
    if guard.len() >= 64 {
        guard.drain(..16);
    }
    guard.push((key, view.clone()));
    Ok(view)
}

/// Formats that a draw for each level can shrink.
fn gpu_mip_tex_format(
    internal: u32,
) -> Option<(g31_linux::TextureFormat, g31_linux::TargetFormat, bool)> {
    let known = matches!(
        internal,
        R8 | RG8
            | RGB565
            | RGB
            | RGB8
            | RGBA
            | RGBA8
            | ALPHA
            | LUMINANCE
            | LUMINANCE_ALPHA
            | SRGB8_ALPHA8
            | RGB10_A2
    );
    known.then(|| {
        let target = super::framebuffer::target_format_for_gl(internal);
        let (texture, srgb) = target.texture();
        (texture, target, srgb)
    })
}

/// How levels of a format are in memory that passes and shaders write, if draws
/// can read several of them there together.
fn plane_format(internal: u32) -> Option<g31_linux::TargetFormat> {
    let known = gpu_mip_tex_format(internal).is_some()
        || raw_target(internal).is_some()
        || matches!(internal, RG16F | RGBA16F);
    known.then(|| super::framebuffer::target_format_for_gl(internal))
}

fn mip_pyramid_layout(
    base_size: [u32; 2],
    levels: usize,
    cpp: u32,
) -> Option<(u32, Vec<g31_linux::LinearMip>)> {
    let mut cursor = 0u32;
    let mut out = Vec::with_capacity(levels);
    for i in 0..levels {
        let mw = (base_size[0] >> i).max(1);
        let mh = (base_size[1] >> i).max(1);
        let stride = mw.checked_mul(cpp)?.checked_next_multiple_of(64)?;
        let plane_bytes = stride.checked_mul(mh)?;
        let offset = cursor.checked_next_multiple_of(64)?;
        cursor = offset.checked_add(plane_bytes)?;
        out.push(g31_linux::LinearMip {
            offset,
            row_pitch: stride,
        });
    }
    Some((cursor, out))
}

#[allow(clippy::too_many_arguments)]
fn generate_mips_gpu(
    c: &mut Binding,
    device: &Device,
    base_plane: &Plane,
    base_size: [u32; 2],
    internal: u32,
    max: usize,
    budget: &Arc<AtomicUsize>,
    mut stolen: Option<(g31_linux::ImageWrite, Vec<g31_linux::Fence>)>,
) -> Result<(Option<Plane>, Vec<Plane>)> {
    let (tex_fmt, target_fmt, is_srgb) = gpu_mip_tex_format(internal).ok_or(INVALID_OPERATION)?;
    let shader = gpu_downsample_shader()?;
    let src_base = base_plane.local(device)?;
    if src_base.buffer.is_afbc() {
        return Err(INVALID_OPERATION);
    }
    let full_levels = levels_for(base_size);
    let (total_bytes, mips) = mip_pyramid_layout(base_size, max + 1, target_fmt.bytes_per_pixel())
        .ok_or(INVALID_OPERATION)?;
    let in_place = src_base.offset == 0
        && src_base.stride == mips[0].row_pitch
        && src_base.buffer.size() >= u64::from(total_bytes)
        && src_base.buffer.target_format() == target_fmt;
    let (bo, replaced_base) = if in_place {
        (src_base.buffer.clone(), None)
    } else {
        if let Some((w, _)) = stolen.take() {
            w.complete();
        }
        let (new_bo, new_mips) = device
            .allocate_texture_mip_chain(base_size, full_levels, target_fmt, budget, MAX_STORAGE)
            .map_err(|_| OUT_OF_MEMORY)?;
        let base_out = Plane::mip_slice(
            base_size,
            new_mips[0].offset,
            new_bo.clone(),
            new_mips[0].row_pitch,
            src_base.format,
        );
        (new_bo, Some(base_out))
    };

    const FULL_TRI: [[[f32; 2]; 3]; 1] = [[[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]];
    const FULL_UV: [[[f32; 2]; 3]; 1] = [[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]];

    let (writer, initial_waits) = match (in_place, stolen) {
        (true, Some((w, waits))) => (w, waits),
        _ => (
            bo.image_write_waiting().map_err(|_| INVALID_OPERATION)?,
            Vec::new(),
        ),
    };
    let owned_writes = [writer];
    let pooled = c.batch_pool.as_ref().map(|p| device.with_batch_pool(p));
    let dev = pooled.as_ref().unwrap_or(device);

    // Fast path: single-ioctl chained JS1 compute 2x2 downsample for in-place
    // linear power-of-two pyramids (`R8`, `RG8`, `RGB565`, `RGBA8`, `SRGB8_ALPHA8`).
    let compute_fmt = match internal {
        R8 => Some(g31_linux::MipFormat::R8),
        RG8 => Some(g31_linux::MipFormat::Rg8),
        RGB565 => Some(g31_linux::MipFormat::Rgb565),
        RGBA | RGBA8 | ALPHA | LUMINANCE | LUMINANCE_ALPHA => Some(g31_linux::MipFormat::Rgba8),
        SRGB8_ALPHA8 => Some(g31_linux::MipFormat::Srgb8Alpha8),
        _ => None,
    };
    if in_place
        && base_size[0] >= 2
        && base_size[1] >= 2
        && let Some(mip_fmt) = compute_fmt
    {
        let mut steps = Vec::with_capacity(max);
        let mut prev_size = base_size;
        let mut exact_halves = true;
        for k in 0..max {
            let next = mip_extent(prev_size, 1);
            if prev_size[0] != next[0] * 2 || prev_size[1] != next[1] * 2 {
                exact_halves = false;
                break;
            }
            steps.push(g31_linux::MipStep {
                src: &bo,
                src_offset: u64::from(mips[k].offset),
                src_stride: mips[k].row_pitch,
                dst: &bo,
                dst_offset: u64::from(mips[k + 1].offset),
                dst_stride: mips[k + 1].row_pitch,
                dst_size: next,
                format: mip_fmt,
                dep_prev: k > 0,
            });
            prev_size = next;
        }
        if exact_halves && !steps.is_empty() {
            let mut out_planes = Vec::with_capacity(max);
            let mut ps = base_size;
            for k in 0..max {
                let next = mip_extent(ps, 1);
                out_planes.push(Plane::mip_slice(
                    next,
                    mips[k + 1].offset,
                    bo.clone(),
                    mips[k + 1].row_pitch,
                    src_base.format,
                ));
                ps = next;
            }
            if !cfg!(any(test, debug_assertions))
                && !c.trace_lists
                && super::vertex::handoff::can_publish_compute(c, device, &src_base)
            {
                let [writer] = owned_writes;
                let res = src_base.buffer.mapping().reservation;
                drop(steps);
                super::vertex::handoff::queue_compute_mip(
                    c,
                    super::vertex::handoff::PendingGlMip {
                        device: device.clone(),
                        bo,
                        base_size,
                        mips,
                        max,
                        format: mip_fmt,
                        res,
                        writer,
                        waits: initial_waits,
                    },
                )?;
                return Ok((None, out_planes));
            }
            let wait_refs: Vec<&g31_linux::Fence> = initial_waits.iter().collect();
            if let Ok(fence) = dev.downsample_mips(&steps, &wait_refs, &owned_writes) {
                let [writer] = owned_writes;
                if super::vertex::handoff::can_publish_compute(c, device, &src_base) {
                    super::vertex::handoff::push_compute_write(
                        c,
                        fence,
                        &src_base,
                        writer,
                        Box::new(initial_waits),
                    );
                } else {
                    let res = fence.wait(std::time::Duration::from_secs(5));
                    drop(initial_waits);
                    match res {
                        Ok(()) => writer.complete(),
                        Err(_) => return Err(0x507u32),
                    }
                }
                return Ok((None, out_planes));
            }
        }
    }

    let submit_step = |sampled: &SampledImage,
                       dst_size: [u32; 2],
                       dst_mip: g31_linux::LinearMip,
                       waits: &[&g31_linux::Fence]|
     -> Result<g31_linux::Fence> {
        let target = g31_linux::ColorAttachment {
            buffer: &bo,
            size: dst_size,
            stride: dst_mip.row_pitch,
            bgra: false,
        };
        let draw = g31_linux::ListDraw::arrays(g31_linux::TriangleArrays {
            program: shader,
            uniforms: &[],
            texture: Some(sampled),
            state: g31_linux::RasterState::default().into(),
            per_instance: 1,
            points: &FULL_TRI,
            z: None,
            uv: Some(&FULL_UV),
            colors: None,
            extra: None,
        });
        let opts = g31_linux::ListSubmitOpts {
            store_zs: false,
            allow_crc: false,
            tile_bounds: None,
        };
        let targets = g31_linux::DrawTargets {
            size: dst_size,
            colors: &[Some(g31_linux::MrtColor {
                target,
                opaque: false,
                format: bo.target_format(),
                offset: u64::from(dst_mip.offset),
                load: g31_linux::ColorLoad::Clear(ClearColor::default()),
            })],
            opts,
            ..Default::default()
        };
        let waits = g31_linux::PassWaits {
            fragment: waits,
            writes: &owned_writes,
            ..Default::default()
        };
        let draws = std::slice::from_ref(&draw);
        if !super::vertex::audited()
            && let Some(fence) = dev
                .try_submit_ops(&targets, draws, &[], waits)
                .map_err(|_| INVALID_OPERATION)?
        {
            return Ok(fence);
        }
        let batch = g31_linux::PreparedLists::prepare_draws(
            dst_size,
            dst_mip.row_pitch,
            ClearColor::default(),
            draws,
            false,
        )
        .map_err(|_| INVALID_OPERATION)?
        .ok_or(INVALID_OPERATION)?;
        dev.submit_lists_deferred_waits_opts(
            batch,
            target,
            u64::from(dst_mip.offset),
            None,
            waits.inputs,
            waits.fragment,
            None,
            waits.writes,
            None,
            opts,
        )
        .map_err(|_| INVALID_OPERATION)
    };

    let mut keep_alive: Vec<g31_linux::Fence> = Vec::with_capacity(max + 1 + initial_waits.len());
    let mut last_fence: Option<g31_linux::Fence> = None;
    let _src_pin = if replaced_base.is_some() {
        let pin = src_base
            .buffer
            .image_read_shared()
            .map_err(|_| INVALID_OPERATION)?;
        let sampled = cached_mip_source_view(
            device,
            &src_base.buffer,
            base_size,
            g31_linux::LinearMip {
                offset: src_base.offset,
                row_pitch: src_base.stride,
            },
            internal,
            tex_fmt,
            is_srgb,
            false,
        )?;
        let fence = submit_step(&sampled, base_size, mips[0], &[])?;
        last_fence = Some(fence);
        Some(pin)
    } else {
        None
    };

    let mut prev_size = base_size;
    let mut out_planes = Vec::with_capacity(max);
    for k in 0..max {
        let next = mip_extent(prev_size, 1);
        let sampled = cached_mip_source_view(
            device, &bo, prev_size, mips[k], internal, tex_fmt, is_srgb, true,
        )?;
        let fence = if k == 0 && last_fence.is_none() && !initial_waits.is_empty() {
            let refs: Vec<&g31_linux::Fence> = initial_waits.iter().collect();
            submit_step(&sampled, next, mips[k + 1], &refs)?
        } else {
            let wait_arr;
            let refs: &[&g31_linux::Fence] = match last_fence.as_ref() {
                Some(f) => {
                    wait_arr = [f];
                    &wait_arr
                }
                None => &[],
            };
            submit_step(&sampled, next, mips[k + 1], refs)?
        };
        if let Some(old) = last_fence.replace(fence) {
            keep_alive.push(old);
        }
        let dst_plane = Plane::mip_slice(
            next,
            mips[k + 1].offset,
            bo.clone(),
            mips[k + 1].row_pitch,
            src_base.format,
        );
        out_planes.push(dst_plane);
        prev_size = next;
    }
    keep_alive.extend(initial_waits);

    let [writer] = owned_writes;
    let publish_plane = replaced_base.as_ref().unwrap_or(&src_base);
    if let Some(fence) = last_fence {
        if super::vertex::handoff::can_publish_compute(c, device, publish_plane) {
            super::vertex::handoff::push_compute_write(
                c,
                fence,
                publish_plane,
                writer,
                Box::new((keep_alive, _src_pin)),
            );
        } else {
            let res = fence.wait(std::time::Duration::from_secs(5));
            drop(keep_alive);
            drop(_src_pin);
            match res {
                Ok(()) => writer.complete(),
                Err(_) => return Err(0x507u32),
            }
        }
    } else {
        writer.complete();
    }
    Ok((replaced_base, out_planes))
}

/// The next level, in linear light. Each of its texels is the average of the part of the picture
/// that it covers.
fn shrink(source: &Arc<Level>) -> Result<Arc<Level>> {
    let Source::Owned(pixels) = &source.source else {
        return Err(INVALID_OPERATION);
    };
    if source.size.contains(&0) {
        return Err(INVALID_OPERATION);
    }
    let next = mip_extent(source.size, 1);
    let [w, h] = source.size.map(|v| v as usize);
    let [nw, nh] = next.map(|v| v as usize);
    if let Some(floats) = Floats::of(source.internal) {
        let mut dst = Pixels::level(&pixels.budget, next, source.internal)?;
        let bytes = floats.bytes();
        let total = (w * h) as f32;
        for (at, texel) in dst.bytes.chunks_exact_mut(bytes).enumerate() {
            let (x0, y0) = (at % nw * w, at / nw * h);
            let (x1, y1) = (x0 + w, y0 + h);
            let mut sum = [0.0f32; 4];
            for py in y0 / nh..y1.div_ceil(nh) {
                let wy = (y1.min((py + 1) * nh) - y0.max(py * nh)) as f32;
                for px in x0 / nw..x1.div_ceil(nw) {
                    let wx = (x1.min((px + 1) * nw) - x0.max(px * nw)) as f32;
                    let from = (py * w + px) * bytes;
                    let color = floats.load(&pixels.bytes[from..from + bytes]);
                    for (sum, value) in sum.iter_mut().zip(color) {
                        *sum += value * wy * wx;
                    }
                }
            }
            floats.store(sum.map(|v| v / total), texel);
        }
        return Ok(Arc::new(Level::new(
            next,
            source.internal,
            Source::Owned(dst),
        )));
    }
    if source.internal == RGB10_A2 {
        let mut dst = Pixels::new(&pixels.budget, next)?;
        let texels = pixels.bytes.as_chunks::<4>().0;
        for (at, texel) in dst.bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = (at % nw * w, at / nw * h);
            let share = |at: usize, unit: usize, from: usize, length: usize| {
                (from + length).min((at + 1) * unit) - from.max(at * unit)
            };
            let rows = (y / nh..(y + h).div_ceil(nh)).map(|v| (v, share(v, nh, y, h)));
            let parts = rows.flat_map(|(v, high)| {
                let columns = (x / nw..(x + w).div_ceil(nw)).map(|u| (u, share(u, nw, x, w)));
                columns.map(move |(u, wide)| (v * w + u, (high * wide) as u64))
            });
            let texels = parts.map(|(at, weight)| (u32::from_le_bytes(texels[at]), weight));
            *texel = ten::average(texels, (w * h) as u64).to_le_bytes();
        }
        return Ok(Arc::new(Level::new(
            next,
            source.internal,
            Source::Owned(dst),
        )));
    }
    // Its texels come once somebody asks for them.
    let texels = Pixels::below(&pixels.budget, next, source)?;
    Ok(Arc::new(Level::new(
        next,
        source.internal,
        Source::Owned(texels),
    )))
}
extern "C" fn generate_mipmap(target: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        match target {
            TEXTURE_CUBE_MAP | TEXTURE_2D_ARRAY | TEXTURE_3D => {
                return layers::fill_mipmaps(c, target);
            }
            TARGET => (),
            _ => return Err(INVALID_ENUM),
        }
        let texture = c.textures.active(target)?.clone();
        let window = lock(&texture).window();
        fill_mipmaps(c, &texture, window)
    })
}
/// Make the levels of a 2D texture, or of one image of another one, from the
/// first up to the last one.
fn fill_mipmaps(c: &mut Binding, texture: &Slot, (first, last): (usize, usize)) -> Result<()> {
    // A level that a recorded pass draws to gets its image when the pass is submitted.
    super::framebuffer::flush_for_async_mipmap(c, texture)?;
    let (max, base, immutable, existing_budget) = {
        let tex = lock(texture);
        let base = tex.at(first).ok_or(INVALID_OPERATION)?.clone();
        if base.block().is_some() && c.client == Client::Es
            || !makes_mipmaps(c.client, base.internal)
        {
            return Err(INVALID_OPERATION);
        }
        let max = levels_for(base.size)
            .saturating_sub(1)
            .min(last.saturating_sub(first));
        if max == 0 {
            return Ok(());
        }
        (max, base, tex.immutable, tex.plane_budget.clone())
    };
    let gpu_eligible = gpu_mip_tex_format(base.internal).is_some()
        && base.size[0].is_power_of_two()
        && base.size[1].is_power_of_two()
        && matches!(
            &base.source,
            Source::Rendered(p) if p.samples == 0 && !p.bgra() && !p.buffer.is_afbc()
        )
        && c.frames.device.is_some()
        && existing_budget.is_some();
    let stolen = if gpu_eligible {
        let Source::Rendered(plane) = &base.source else {
            unreachable!()
        };
        let device = c.frames.device.as_ref().unwrap().clone();
        if let Some(s) = super::vertex::handoff::steal_mip_writer(c, &device, plane) {
            Some(s)
        } else {
            super::vertex::handoff::join_writers(
                c,
                Some(plane.buffer.mapping().reservation),
                false,
            )?;
            None
        }
    } else {
        super::framebuffer::before_generate_mipmap(c, texture, first as i32)?;
        None
    };
    // Fast GPU downsample path when the base level was just rendered on the GPU
    // (avoids a full GPU -> CPU -> GPU round-trip and reuses a single mip-pyramid BO).
    let gpu_generated = if gpu_eligible
        && let Source::Rendered(plane) = &base.source
        && let Some(device) = c.frames.device.clone()
        && let Some(budget) = existing_budget.as_ref()
    {
        let count = if immutable {
            let tex = lock(texture);
            tex.higher
                .iter()
                .skip(first)
                .take(max)
                .take_while(|s| s.is_some())
                .count()
        } else {
            max
        };
        if count > 0 {
            generate_mips_gpu(
                c,
                &device,
                plane,
                base.size,
                base.internal,
                count,
                budget,
                stolen,
            )
            .ok()
        } else {
            if let Some((w, _)) = stolen {
                w.complete();
            }
            Some((None, Vec::new()))
        }
    } else {
        if let Some((w, _)) = stolen {
            w.complete();
        }
        None
    };
    let mut tex = lock(texture);
    if let Some((replaced_base, generated)) = gpu_generated {
        let layout_unchanged = replaced_base.is_none()
            && tex
                .higher
                .iter()
                .skip(first)
                .take(generated.len())
                .zip(&generated)
                .all(|(slot, p)| {
                    slot.as_ref().is_some_and(|lvl| {
                        lvl.size == p.size
                            && lvl.internal == base.internal
                            && matches!(
                                &lvl.source,
                                Source::Rendered(ep)
                                    if ep.buffer.mapping().reservation
                                        == p.buffer.mapping().reservation
                                        && ep.offset == p.offset
                                        && ep.stride == p.stride
                            )
                    })
                });
        if !layout_unchanged {
            if let Some(new_base) = replaced_base {
                let new_lvl = Arc::new(Level::new(
                    base.size,
                    base.internal,
                    Source::Rendered(new_base),
                ));
                if first == 0 {
                    tex.level = Some(new_lvl);
                } else if let Some(slot) = tex.higher.get_mut(first - 1) {
                    *slot = Some(new_lvl);
                }
            }
            let mut levels = tex.higher.clone();
            for (slot, p) in levels.iter_mut().skip(first).zip(generated) {
                *slot = Some(Arc::new(Level::new(
                    p.size,
                    base.internal,
                    Source::Rendered(p),
                )));
            }
            tex.higher = levels;
            tex.touch();
            tex.cached_sample = None;
            bump_slot_mutation(Arc::as_ptr(texture) as usize);
            super::framebuffer::invalidate_completeness();
        }
        return Ok(());
    }
    let mut levels = tex.higher.clone();
    let mut previous = tex.materialize(&base)?;
    for slot in levels.iter_mut().skip(first).take(max) {
        if tex.immutable && slot.is_none() {
            break;
        }
        previous = if previous.block().is_some() {
            blocks::rgtc::mip(&previous)?
        } else {
            shrink(&previous)?
        };
        *slot = Some(previous.clone());
    }
    tex.higher = levels;
    tex.touch();
    tex.cached_sample = None;
    bump_slot_mutation(Arc::as_ptr(texture) as usize);
    super::framebuffer::invalidate_completeness();
    Ok(())
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenTextures" => generate as _,
        b"glDeleteTextures" => delete as _,
        b"glIsTexture" => is_texture as _,
        b"glActiveTexture" => active as _,
        b"glBindTexture" => bind as _,
        b"glBindImageTexture" => image::bind as _,
        b"glTexBuffer" => buffer::attach as _,
        b"glTexBufferRange" => buffer::range as _,
        b"glPixelStorei" => pixel_store as _,
        b"glGetTexImage" => readback::get_image as _,
        b"glCompressedTexImage2D" => blocks::image as _,
        b"glCompressedTexSubImage2D" => blocks::sub as _,
        b"glCompressedTexImage3D" => layers::compressed as _,
        b"glCompressedTexSubImage3D" => layers::compressed_sub as _,
        b"glGetCompressedTexImage" => blocks::readback as _,
        b"glTexImage2D" => image as _,
        b"glTexSubImage2D" => sub as _,
        b"glTexImage3D" => layers::image as _,
        b"glTexSubImage3D" => layers::sub as _,
        b"glTexStorage2D" => storage as _,
        b"glTexStorage2DMultisample" => samples::storage as _,
        b"glTexImage2DMultisample" => samples::image as _,
        b"glTexStorage3D" => layers::storage as _,
        b"glGenerateMipmap" => generate_mipmap as _,
        b"glEGLImageTargetTexture2DOES" => image_target as _,
        _ => sampler::lookup(name),
    }
}

#[cfg(test)]
mod tests {
    mod application;
    mod arrays;
    mod cube;
    mod image_copies;
    mod mip_budget;
    mod samplers;
    mod uploads;
    mod utiled;
    mod volume;
    use super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;
    /// Host words and the `written` flag of level 0 of the bound texture.
    fn depth_level() -> (Vec<u32>, bool) {
        let mut out = None;
        current(|c| {
            let slot = c.textures.active(TARGET)?.clone();
            let tex = lock(&slot);
            let Some(Source::Owned(p)) = tex.at(0).map(|l| &l.source) else {
                panic!("expected host storage");
            };
            let words = p
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            out = Some((words, p.written));
            Ok(())
        });
        out.unwrap()
    }
    fn gl_error() -> u32 {
        // SAFETY: glGetError takes no arguments.
        unsafe {
            let p = ((*table()).get_proc)(c"glGetError".as_ptr());
            assert!(!p.is_null());
            std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(p)()
        }
    }
    #[test]
    fn depth_sub_image_packs_like_tex_image_for_every_depth_format() {
        let _ctx = Session::open();
        // (internal, format, type, bytes per client texel)
        let cases = [
            (DEPTH16, DEPTH_COMPONENT, U16, 2usize),
            (DEPTH16, DEPTH_COMPONENT, UINT, 4),
            (DEPTH_COMPONENT, DEPTH_COMPONENT, U16, 2),
            (DEPTH24, DEPTH_COMPONENT, UINT, 4),
            (DEPTH32F, DEPTH_COMPONENT, FLOAT, 4),
            (D24S8, DEPTH_STENCIL, UNSIGNED_INT_24_8, 4),
            (DEPTH_STENCIL, DEPTH_STENCIL, UNSIGNED_INT_24_8, 4),
            (D32FS8, DEPTH_STENCIL, FLOAT_32_UNSIGNED_INT_24_8_REV, 8),
        ];
        let (w, h) = (5usize, 3usize);
        for (internal, format, ty, bpp) in cases {
            // Distinct, non-trivial client texels, including 0.0 and 1.0.
            let texel = |i: usize| -> Vec<u8> {
                let t = i as f32 / (w * h - 1) as f32;
                match ty {
                    U16 => ((t * 65535.0) as u16 ^ 0x0101).to_le_bytes().to_vec(),
                    UINT => ((t * 4_294_967_295.0) as u32 ^ 0x0102_0304)
                        .to_le_bytes()
                        .to_vec(),
                    UNSIGNED_INT_24_8 => (((t * 16_777_215.0) as u32) << 8
                        | ((i as u32 * 17) & 0xff))
                        .to_le_bytes()
                        .to_vec(),
                    FLOAT => t.to_le_bytes().to_vec(),
                    _ => {
                        let mut v = t.to_le_bytes().to_vec();
                        v.extend_from_slice(&[(i * 13) as u8, 0xee, 0xdd, 0xcc]);
                        v
                    }
                }
            };
            let full: Vec<u8> = (0..w * h).flat_map(texel).collect();
            assert_eq!(full.len(), w * h * bpp);
            // Reference: TexImage of the whole image.
            named_texture();
            // Rows padded to the default 4-byte unpack alignment.
            let padded = |src: &[u8], cols: usize| -> Vec<u8> {
                let row = cols * bpp;
                let pitch = row.next_multiple_of(4);
                let mut out = vec![0u8; pitch * (src.len() / row)];
                for (y, r) in src.chunks_exact(row).enumerate() {
                    out[y * pitch..y * pitch + row].copy_from_slice(r);
                }
                out
            };
            let full_padded = padded(&full, w);
            unsafe {
                image(
                    TARGET,
                    0,
                    internal as i32,
                    w as i32,
                    h as i32,
                    0,
                    format,
                    ty,
                    full_padded.as_ptr().cast(),
                )
            };
            assert_eq!(gl_error(), 0, "teximage {internal:#x}/{ty:#x}");
            let (reference, _) = depth_level();
            // Same data through NULL TexImage + two TexSubImage halves.
            named_texture();
            unsafe {
                image(
                    TARGET,
                    0,
                    internal as i32,
                    w as i32,
                    h as i32,
                    0,
                    format,
                    ty,
                    null(),
                )
            };
            assert!(!depth_level().1);
            let left = 2usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            for y in 0..h {
                let row = &full[y * w * bpp..(y + 1) * w * bpp];
                a.extend_from_slice(&row[..left * bpp]);
                b.extend_from_slice(&row[left * bpp..]);
            }
            let (a, b) = (padded(&a, left), padded(&b, w - left));
            unsafe {
                sub(
                    TARGET,
                    0,
                    0,
                    0,
                    left as i32,
                    h as i32,
                    format,
                    ty,
                    a.as_ptr().cast(),
                );
            }
            assert_eq!(gl_error(), 0, "sub {internal:#x}/{ty:#x}");
            let (after_left, written) = depth_level();
            assert!(written);
            // A stencil beside a float has a word of its own.
            let words = host_bpp(internal) / 4;
            assert_eq!(reference.len(), words * w * h);
            for (i, word) in after_left.iter().enumerate() {
                let (x, y) = (i / words % w, i / words / w);
                let want = if x < left { reference[i] } else { 0 };
                assert_eq!(*word, want, "{internal:#x} ({x},{y})");
            }
            unsafe {
                sub(
                    TARGET,
                    0,
                    left as i32,
                    0,
                    (w - left) as i32,
                    h as i32,
                    format,
                    ty,
                    b.as_ptr().cast(),
                );
            }
            assert_eq!(gl_error(), 0);
            assert_eq!(depth_level().0, reference, "{internal:#x}/{ty:#x}");
        }
    }
    #[test]
    fn depth_sub_image_validates_type_range_and_leaves_storage_untouched() {
        let _ctx = Session::open();
        named_texture();
        unsafe {
            image(
                TARGET,
                0,
                DEPTH16 as i32,
                4,
                4,
                0,
                DEPTH_COMPONENT,
                U16,
                null(),
            );
        }
        let one = [0xffu8; 8];
        // A depth type not accepted for this internal format.
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                1,
                1,
                DEPTH_COMPONENT,
                FLOAT,
                one.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), INVALID_OPERATION);
        // Depth-stencil data on a depth-only level, then an invalid type.
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                1,
                1,
                DEPTH_STENCIL,
                UNSIGNED_INT_24_8,
                one.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), INVALID_OPERATION);
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                1,
                1,
                DEPTH_COMPONENT,
                U8,
                one.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), INVALID_OPERATION);
        unsafe {
            sub(
                TARGET,
                0,
                3,
                3,
                2,
                1,
                DEPTH_COMPONENT,
                U16,
                one.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), INVALID_VALUE);
        let (words, written) = depth_level();
        assert!(!written && words.iter().all(|&w| w == 0));
        // A colour level rejects depth data.
        named_texture();
        unsafe { image(TARGET, 0, RGBA8 as i32, 2, 2, 0, RGBA, U8, null()) };
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                1,
                1,
                DEPTH_COMPONENT,
                U16,
                one.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), INVALID_OPERATION);
        // Unpack row length and skips select the same texels as for colour.
        named_texture();
        unsafe {
            image(
                TARGET,
                0,
                DEPTH24 as i32,
                2,
                2,
                0,
                DEPTH_COMPONENT,
                UINT,
                null(),
            )
        };
        let src: Vec<u8> = (0u32..12).flat_map(|i| (i << 24).to_le_bytes()).collect();
        current(|c| {
            c.textures.unpack.row_length = 4;
            c.textures.unpack.skip_rows = 1;
            c.textures.unpack.skip_pixels = 1;
            Ok(())
        });
        unsafe {
            sub(
                TARGET,
                0,
                0,
                0,
                2,
                2,
                DEPTH_COMPONENT,
                UINT,
                src.as_ptr().cast(),
            )
        };
        assert_eq!(gl_error(), 0);
        current(|c| {
            c.textures.unpack = Unpack::default();
            Ok(())
        });
        // Texels 5, 6, 9, 10 of the 4-wide source, each `i << 24 >> 8`.
        assert_eq!(depth_level().0, [5 << 16, 6 << 16, 9 << 16, 10 << 16]);
    }
    #[test]
    fn depth_levels_record_cpu_writes_independent_of_values() {
        fn written() -> bool {
            let mut out = None;
            current(|c| {
                let slot = c.textures.active(TARGET)?.clone();
                let tex = lock(&slot);
                let Some(Source::Owned(p)) = tex.at(0).map(|l| &l.source) else {
                    panic!("expected host storage");
                };
                out = Some(p.written);
                Ok(())
            });
            out.unwrap()
        }
        let _ctx = Session::open();
        named_texture();
        // SAFETY: a null pointer defines the level without contents.
        unsafe {
            image(
                TARGET,
                0,
                DEPTH16 as i32,
                2,
                2,
                0,
                DEPTH_COMPONENT,
                U16,
                null(),
            )
        };
        assert!(!written());
        // All-zero depth (0.0) is still application data.
        let zeros = [0u16; 4];
        // SAFETY: two 4-byte rows of two depth components.
        unsafe {
            image(
                TARGET,
                0,
                DEPTH16 as i32,
                2,
                2,
                0,
                DEPTH_COMPONENT,
                U16,
                zeros.as_ptr().cast(),
            );
        }
        assert!(written());
        // SAFETY: as above.
        unsafe {
            image(
                TARGET,
                0,
                DEPTH16 as i32,
                2,
                2,
                0,
                DEPTH_COMPONENT,
                U16,
                null(),
            )
        };
        assert!(!written());
    }
    #[test]
    fn odd_pyramid_and_mutation_keep_exact_per_draw_levels() {
        let _ctx = Session::open();
        let mut bitmap = [0u8; 5 * 3 * 4];
        for (i, pixel) in bitmap.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *pixel = [
                if i % 5 == 4 { 255 } else { 0 },
                if i / 5 == 2 { 255 } else { 0 },
                0,
                255,
            ];
        }
        // SAFETY: exactly three tight rows.
        unsafe {
            image(
                TARGET,
                0,
                RGBA8 as i32,
                5,
                3,
                0,
                RGBA,
                U8,
                bitmap.as_ptr().cast(),
            );
        }
        generate_mipmap(TARGET);
        let a = checked_capture();
        let pyramid = &a.chain.as_ref().unwrap().levels;
        assert_eq!(
            pyramid.iter().map(|p| p.size).collect::<Vec<_>>(),
            [[5, 3], [2, 1], [1, 1]]
        );
        let Source::Owned(last) = &pyramid[2].source else {
            unreachable!()
        };
        assert_eq!(last.bytes, [51, 85, 0, 255]);
        let patch = [99u8; 4];
        // SAFETY: one RGBA8 pixel.
        unsafe {
            sub(TARGET, 2, 0, 0, 1, 1, RGBA, U8, patch.as_ptr().cast());
        }
        let b = checked_capture();
        let next = &b.chain.as_ref().unwrap().levels;
        assert!(Arc::ptr_eq(&pyramid[0], &next[0]) && Arc::ptr_eq(&pyramid[1], &next[1]));
        assert!(!Arc::ptr_eq(&pyramid[2], &next[2]));
        assert_eq!(last.bytes, [51, 85, 0, 255]);
        param(TARGET, MAX_LEVEL, 1);
        assert_eq!(checked_capture().chain.as_ref().unwrap().levels.len(), 2);
        param(TARGET, MAX_LEVEL, 0);
        assert!(checked_capture().chain.is_none());
    }
    #[test]
    fn immutable_mip_range_ends_at_allocated_level() {
        let _ctx = Session::open();
        named_texture();
        storage(TARGET, 3, RGBA8, 32, 16);
        let sample = checked_capture();
        assert_eq!(sample.chain.as_ref().unwrap().levels.len(), 3);
        assert_eq!(sample.sampler.mip, Some(Filter::Linear));
        let fresh = checked_capture();
        let before = fresh.chain.as_ref().unwrap().clone();
        // SAFETY: level three is unallocated and must not consume the pointer.
        unsafe { sub(TARGET, 3, 0, 0, 1, 1, RGBA, U8, null()) };
        assert!(Arc::ptr_eq(
            &before.levels[2],
            &checked_capture().chain.as_ref().unwrap().levels[2]
        ));
    }
    struct Session(g31_abi::Handle);
    fn named_texture() -> u32 {
        let mut id = 0;
        // SAFETY: a single name is requested and writable.
        unsafe {
            generate(1, &mut id);
        }
        assert_ne!(id, 0);
        bind(TARGET, id);
        id
    }
    impl Session {
        fn open() -> Self {
            // SAFETY: use the process-lifetime core shader table and own the returned handle.
            unsafe {
                let gl = &*table();
                let ctx = (gl.create)(0x30a0, null_mut());
                assert!(!ctx.is_null() && (gl.bind)(ctx));
                Self(ctx)
            }
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: last client of the test binding.
            unsafe {
                let gl = &*table();
                (gl.unbind)(self.0);
                (gl.destroy)(self.0);
            }
        }
    }
    fn checked_capture() -> Sample {
        current(|c| Ok(Some(c.textures.capture(0)?))).expect("valid sample")
    }
    fn rgba(sample: &Sample) -> &[u8] {
        match &sample.level.source {
            Source::Owned(p) => &p.bytes,
            _ => panic!("unexpected GPU storage"),
        }
    }
    #[test]
    fn stride_skips_and_tight_final_row_are_preserved() {
        let _session = Session::open();
        let mut id = 0;
        // SAFETY: checked calls consume the input synchronously; no DRM node is opened.
        unsafe { generate(1, &mut id) }
        assert_ne!(id, 0);
        assert_eq!(is_texture(id), 0);
        bind(TARGET, id);
        assert_eq!(is_texture(id), 1);
        param(TARGET, MIN_FILTER, NEAREST);
        pixel_store(0x0cf2, 3);
        pixel_store(0x0cf3, 1);
        pixel_store(0x0cf4, 1);
        let mut input = [0x7bu8; 33];
        input[15..21].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        input[27..33].copy_from_slice(&[7, 8, 9, 10, 11, 12]);
        // SAFETY: each of the requested RGB rows has 6 readable bytes.
        unsafe {
            image(
                TARGET,
                0,
                RGB as i32,
                2,
                2,
                0,
                RGB,
                U8,
                input.as_ptr().cast(),
            )
        }
        input.fill(0);
        let old = checked_capture();
        assert_eq!(
            rgba(&old),
            [1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]
        );
        pixel_store(0x0cf2, 0);
        pixel_store(0x0cf3, 0);
        pixel_store(0x0cf4, 0);
        param(TARGET, WRAP_S, CLAMP);
        // SAFETY: update one pixel of a still-referenced texture.
        unsafe {
            sub(
                TARGET,
                0,
                1,
                0,
                1,
                1,
                RGB,
                U8,
                [11u8, 22, 33].as_ptr().cast(),
            )
        }
        let next = checked_capture();
        assert_ne!(old.sampler, next.sampler);
        assert!(!Arc::ptr_eq(&old.level, &next.level));
        assert_eq!(&rgba(&old)[4..8], [4, 5, 6, 255]);
        assert_eq!(&rgba(&next)[4..8], [11, 22, 33, 255]);
        assert_eq!(&rgba(&old)[8..], &rgba(&next)[8..]);
        // SAFETY: returned name remains valid through deletion.
        unsafe { delete(1, &id) }
        assert_eq!(is_texture(id), 0);
        assert_eq!(rgba(&old)[0], 1);
        let budget = current(|c| Ok(Some(lock(&c.objects).textures.budget.clone()))).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), 32);
        drop((old, next));
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }

    #[test]
    fn immutable_storage_and_rejected_uploads_leave_previous_image() {
        let _session = Session::open();
        named_texture();
        storage(TARGET, 1, RGBA8, 2, 2);
        let old = checked_capture();
        // SAFETY: a null pointer is valid for storage allocation. All invalid ranges
        // must be rejected before any source access.
        unsafe {
            image(TARGET, 0, RGBA as i32, 4, 4, 0, RGBA, U8, null());
            sub(TARGET, 0, 2, 1, 1, 1, RGBA, U8, null());
        }
        image_target(TARGET, std::ptr::dangling_mut::<u8>().cast());
        let next = checked_capture();
        assert!(Arc::ptr_eq(&old.level, &next.level));
        assert_eq!(rgba(&next), [0u8; 16]);
        let huge = Unpack {
            alignment: 8,
            row_length: i32::MAX as usize,
            skip_rows: i32::MAX as usize,
            ..Default::default()
        };
        assert!(huge.rows([3, 2], RGBA, U8).is_err());
        assert!(Pixels::new(&Arc::default(), [16384, 16384]).is_err());
    }

    #[test]
    fn independent_unit_and_sampler_state() {
        let _session = Session::open();
        let mut ids = [0; 2];
        // SAFETY: caller supplies the two writable names.
        unsafe { generate(2, ids.as_mut_ptr()) }
        for (index, id) in ids.iter().enumerate() {
            active(UNIT0 + index as u32);
            bind(TARGET, *id);
            let src = [index as u8, 2, 3, 4];
            // SAFETY: valid RGBA8 input.
            unsafe {
                image(
                    TARGET,
                    0,
                    RGBA as i32,
                    1,
                    1,
                    0,
                    RGBA,
                    U8,
                    src.as_ptr().cast(),
                )
            }
        }
        active(UNIT0 + UNITS as u32); // invalid, must not change unit 1
        param(TARGET, MAG_FILTER, NEAREST);
        current(|c| {
            let a = c.textures.capture(0)?;
            let b = c.textures.capture(1)?;
            assert_eq!(rgba(&a)[0], 0);
            assert_eq!(rgba(&b)[0], 1);
            assert_eq!(a.sampler.mag, Filter::Linear);
            assert_eq!(b.sampler.mag, Filter::Nearest);
            assert!(c.textures.capture(-1).is_err());
            assert!(c.textures.capture(UNITS as i32).is_err());
            Ok(())
        });
    }

    #[test]
    fn small_packed16_upload_dedups_identical_and_updates_on_change() {
        let _session = Session::open();
        let id = named_texture();
        bind(TARGET, id);
        param(TARGET, MIN_FILTER, NEAREST);
        param(TARGET, MIN_FILTER, NEAREST);
        // RGB565: pure red = 0xf800, pure green = 0x07e0, pure blue = 0x001f.
        let mut clut: [u16; 4] = [0xf800, 0x07e0, 0x001f, 0xffff];
        // SAFETY: valid 4x1 RGB565 buffer.
        unsafe {
            image(
                TARGET,
                0,
                RGB as i32,
                4,
                1,
                0,
                RGB,
                UNSIGNED_SHORT_5_6_5,
                clut.as_ptr().cast(),
            );
        }
        let first = checked_capture();
        assert_eq!(
            rgba(&first),
            [
                255, 0, 0, 255, // red
                0, 255, 0, 255, // green
                0, 0, 255, 255, // blue
                255, 255, 255, 255, // white
            ]
        );
        // Byte-identical re-upload must preserve the existing Level Arc.
        // SAFETY: valid 4x1 RGB565 buffer.
        unsafe {
            image(
                TARGET,
                0,
                RGB as i32,
                4,
                1,
                0,
                RGB,
                UNSIGNED_SHORT_5_6_5,
                clut.as_ptr().cast(),
            );
        }
        let same = checked_capture();
        assert!(Arc::ptr_eq(&first.level, &same.level));
        // Mutating one pixel must allocate a new Level with updated RGBA8 values.
        clut[1] = 0x0000;
        // SAFETY: valid 4x1 RGB565 buffer.
        unsafe {
            image(
                TARGET,
                0,
                RGB as i32,
                4,
                1,
                0,
                RGB,
                UNSIGNED_SHORT_5_6_5,
                clut.as_ptr().cast(),
            );
        }
        let changed = checked_capture();
        assert!(!Arc::ptr_eq(&first.level, &changed.level));
        assert_eq!(&rgba(&changed)[4..8], [0, 0, 0, 255]);
        assert_eq!(&rgba(&changed)[0..4], [255, 0, 0, 255]);
        // Also verify RGBA4444 and RGBA5551 unpacking with hoisted loop.
        let p4444: [u16; 2] = [0xf008, 0x0f0f];
        // SAFETY: valid 2x1 RGBA4444 buffer.
        unsafe {
            image(
                TARGET,
                0,
                RGBA as i32,
                2,
                1,
                0,
                RGBA,
                UNSIGNED_SHORT_4_4_4_4,
                p4444.as_ptr().cast(),
            );
        }
        let s4444 = checked_capture();
        assert_eq!(rgba(&s4444), [255, 0, 0, 0x88, 0, 255, 0, 255]);
        let p5551: [u16; 2] = [0xf801, 0x07c0];
        // SAFETY: valid 2x1 RGBA5551 buffer.
        unsafe {
            image(
                TARGET,
                0,
                RGBA as i32,
                2,
                1,
                0,
                RGBA,
                UNSIGNED_SHORT_5_5_5_1,
                p5551.as_ptr().cast(),
            );
        }
        let s5551 = checked_capture();
        assert_eq!(rgba(&s5551), [255, 0, 0, 255, 0, 255, 0, 0]);
    }

    #[test]
    fn per_slot_mru_epoch_invalidates_mutated_texture_without_evicting_other() {
        let _session = Session::open();
        let mut ids = [0u32; 2];
        // SAFETY: two writable texture names.
        unsafe { generate(2, ids.as_mut_ptr()) }
        for (i, id) in ids.iter().enumerate() {
            active(UNIT0 + i as u32);
            bind(TARGET, *id);
            let px = [i as u8 * 50 + 10, 20, 30, 255];
            // SAFETY: valid 1x1 RGBA8 input.
            unsafe {
                image(
                    TARGET,
                    0,
                    RGBA as i32,
                    1,
                    1,
                    0,
                    RGBA,
                    U8,
                    px.as_ptr().cast(),
                );
            }
        }
        let (slot_a, slot_b, snap_a1, snap_b1) = current(|c| {
            let sa = Arc::as_ptr(c.textures.unit(0)) as usize;
            let sb = Arc::as_ptr(c.textures.unit(1)) as usize;
            let a = c
                .textures
                .capture_tex2d_or_sync(0, TexelClass::Float, false)?
                .unwrap();
            let b = c
                .textures
                .capture_tex2d_or_sync(1, TexelClass::Float, false)?
                .unwrap();
            Ok(Some((sa, sb, a, b)))
        })
        .unwrap();
        assert_eq!(snap_a1.sampler.mag, Filter::Linear);
        assert_eq!(snap_b1.sampler.mag, Filter::Linear);
        let bucket_a_before = TEX_MUT_BUCKETS[slot_mut_bucket(slot_a)].load(Ordering::Acquire);
        // Mutate texture A's filter on unit 0.
        active(UNIT0);
        param(TARGET, MAG_FILTER, NEAREST);
        let bucket_a_after = TEX_MUT_BUCKETS[slot_mut_bucket(slot_a)].load(Ordering::Acquire);
        assert!(bucket_a_after > bucket_a_before);
        current(|c| {
            let a2 = c
                .textures
                .capture_tex2d_or_sync(0, TexelClass::Float, false)?
                .unwrap();
            let b2 = c
                .textures
                .capture_tex2d_or_sync(1, TexelClass::Float, false)?
                .unwrap();
            assert_eq!(a2.sampler.mag, Filter::Nearest);
            assert_eq!(b2.sampler.mag, Filter::Linear);
            assert!(Arc::ptr_eq(&b2.0, &snap_b1.0));
            let mru = c.textures.sample_mru.borrow();
            let base_b = sample_mru_base(slot_b, 0);
            assert!(
                (0..2).any(|off| {
                    mru.entries[base_b + off]
                        .as_ref()
                        .is_some_and(|e| e.slot_ptr == slot_b && Arc::ptr_eq(&e.sample.0, &b2.0))
                }),
                "texture B should remain present in sample_mru"
            );
            Ok(())
        });
    }

    #[test]
    fn extended_es30_formats_store_native_bpp_and_mipgen_pot_and_half_float() {
        let _s = Session::open();
        let id = named_texture();
        bind(TARGET, id);
        param(TARGET, MIN_FILTER, NEAREST);
        let cases: &[(u32, u32, u32, usize)] = &[
            (R16F, RED, HALF_FLOAT, 2),
            (R32F, RED, FLOAT, 4),
            (RG32F, RG, FLOAT, 8),
            (RGB32F, RGB, FLOAT, 12),
            (RGBA32F, RGBA, FLOAT, 16),
            (RGB10_A2, RGBA, UNSIGNED_INT_2_10_10_10_REV, 4),
            (R11F_G11F_B10F, RGB, UNSIGNED_INT_10F_11F_11F_REV, 4),
            (R8_SNORM, RED, BYTE, 1),
            (RG8_SNORM, RG, BYTE, 2),
            (RGBA8_SNORM, RGBA, BYTE, 4),
        ];
        for &(internal, format, ty, bpp) in cases {
            let payload = vec![0x3cu8; 4 * 2 * bpp];
            // SAFETY: tightly packed 4x2 payload matching `bpp`.
            unsafe {
                image(
                    TARGET,
                    0,
                    internal as i32,
                    4,
                    2,
                    0,
                    format,
                    ty,
                    payload.as_ptr().cast(),
                );
            }
            let snap = checked_capture();
            let Source::Owned(px) = &snap.level.source else {
                panic!("expected Owned storage for {internal:#x}");
            };
            assert_eq!(
                px.bytes.len(),
                4 * 2 * bpp,
                "bpp mismatch for {internal:#x}"
            );
            assert_eq!(px.bytes, payload);
        }

        // Fast POT 2x2 RGBA8 box filter.
        let pot_rgba: [u8; 4 * 2 * 4] = [
            0, 10, 20, 255, 100, 10, 20, 255, 200, 30, 40, 255, 255, 50, 60, 255, 0, 10, 20, 255,
            100, 10, 20, 255, 200, 30, 40, 255, 255, 50, 60, 255,
        ];
        unsafe {
            image(
                TARGET,
                0,
                RGBA8 as i32,
                4,
                2,
                0,
                RGBA,
                U8,
                pot_rgba.as_ptr().cast(),
            );
        }
        generate_mipmap(TARGET);
        let mip1 = current(|c| {
            let slot = c.textures.active(TARGET)?;
            let tex = lock(slot);
            let lvl = tex.at(1).unwrap();
            let Source::Owned(px) = &lvl.source else {
                panic!("expected Owned mip1");
            };
            Ok(px.bytes.to_vec())
        });
        assert_eq!(mip1, [50, 10, 20, 255, 228, 40, 50, 255]);

        // Half-float mipgen (RGBA16F 2x1 -> 1x1).
        let hf: [u16; 8] = [
            f32_to_f16(1.0),
            f32_to_f16(2.0),
            f32_to_f16(0.0),
            f32_to_f16(1.0),
            f32_to_f16(3.0),
            f32_to_f16(4.0),
            f32_to_f16(2.0),
            f32_to_f16(1.0),
        ];
        unsafe {
            image(
                TARGET,
                0,
                RGBA16F as i32,
                2,
                1,
                0,
                RGBA,
                HALF_FLOAT,
                hf.as_ptr().cast(),
            );
        }
        generate_mipmap(TARGET);
        let hf_mip1 = current(|c| {
            let slot = c.textures.active(TARGET)?;
            let tex = lock(slot);
            let lvl = tex.at(1).unwrap();
            let Source::Owned(px) = &lvl.source else {
                panic!("expected Owned half-float mip1");
            };
            Ok(px
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
                .collect::<Vec<_>>())
        });
        assert_eq!(hf_mip1, [2.0, 3.0, 1.0, 1.0]);
    }
}
