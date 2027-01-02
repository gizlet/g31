//! A framebuffer is a context-local set of strong references. Deleting the
//! name of a texture or renderbuffer never redirects an old attachment to
//! a new object, even if an application later recycles that name.
mod blit;
mod clear;
mod defaults;
#[cfg(test)]
mod msaa_tests;
pub(super) mod query;
mod region;
mod routing;
pub(super) mod samples;
use super::{
    dispatch::{associate, current, within},
    objects::*,
    raster::Targets,
    texture::{self, Slot},
    vertex,
};
use crate::interop;
use g31_abi::{FrameApi, Handle};
use g31_linux::{Buffer, Contents, Device};
use std::{
    ffi::c_void,
    os::fd::AsFd,
    ptr::null,
    sync::{Arc, Mutex},
};
use texture::Depths;
const INVALID_ENUM: u32 = 0x500;
const INVALID_FRAMEBUFFER: u32 = 0x506;
const FBO: u32 = 0x8d40;
const RBO: u32 = 0x8d41;
const DRAW: u32 = 0x8ca9;
const READ: u32 = 0x8ca8;
const COLOR0: u32 = 0x8ce0;
const COLOR7: u32 = COLOR0 + 7;
const DEPTH: u32 = 0x8d00;
const STENCIL: u32 = 0x8d20;
const DEPTH_STENCIL: u32 = 0x821a;
const TEXTURE_2D: u32 = 0xde1;
const R8: u32 = 0x8229;
const RG8: u32 = 0x822b;
const SRGB8_ALPHA8: u32 = 0x8c43;
const RGBA8: u32 = 0x8058;
const RGB8: u32 = 0x8051;
const RGBA4: u32 = 0x8056;
const RGB5_A1: u32 = 0x8057;
const RGB565: u32 = 0x8d62;
const D24S8: u32 = 0x88f0;

fn is_color_renderbuffer(format: u32) -> bool {
    matches!(
        format,
        RGBA8
            | RGB8
            | RGB565
            | RGBA4
            | RGB5_A1
            | R8
            | RG8
            | SRGB8_ALPHA8
            | texture::RGB10_A2
            | texture::RG16F
            | texture::RGBA16F
    ) || texture::raw_target(format).is_some()
}
/// Whether a renderbuffer can have depths, stencils or both in this format.
fn is_depth_renderbuffer(format: u32) -> bool {
    matches!(
        format,
        D24S8 | DEPTH16 | DEPTH24 | DEPTH32F | D32FS8 | STENCIL8
    )
}
fn is_opaque_renderbuffer(format: u32) -> bool {
    matches!(format, RGB8 | RGB565)
}
pub(super) fn target_format_for_gl(format: u32) -> g31_linux::TargetFormat {
    match format {
        R8 => g31_linux::TargetFormat::R8,
        RG8 => g31_linux::TargetFormat::Rg8,
        RGB565 => g31_linux::TargetFormat::Rgb565,
        SRGB8_ALPHA8 => g31_linux::TargetFormat::Srgb8Alpha8,
        texture::RGB10_A2 => g31_linux::TargetFormat::Rgb10A2,
        texture::RG16F => g31_linux::TargetFormat::Rg16Float,
        texture::RGBA16F => g31_linux::TargetFormat::Rgba16Float,
        _ => match texture::raw_target(format) {
            Some(raw) => g31_linux::TargetFormat::Raw(raw),
            None => g31_linux::TargetFormat::Rgba8,
        },
    }
}
pub(super) fn fourcc_for_gl(format: u32) -> u32 {
    match format {
        R8 => R8_FOURCC,
        RG8 => RG8_FOURCC,
        RGB565 => RGB565_FOURCC,
        SRGB8_ALPHA8 => SRGB8_ALPHA8_FOURCC,
        texture::RGB10_A2 => RGB10_A2_FOURCC,
        texture::RG16F => RG16F_FOURCC,
        texture::RGBA16F => RGBA16F_FOURCC,
        texture::RGB9_E5 => RGB9_E5_FOURCC,
        RGB8 | texture::RGB => u32::from_le_bytes(*b"XB24"),
        _ => match texture::raw_target(format) {
            Some(raw) => g31_linux::raw_fourcc(raw),
            None => u32::from_le_bytes(*b"AB24"),
        },
    }
}
/// How the plane of an image stores its colors. Passes with samples have no
/// normalized format smaller than eight bits for each of four channels, which has
/// room for all colors of the smaller ones.
fn stored_fourcc(format: u32, samples: u32) -> u32 {
    let target = target_format_for_gl(format);
    if samples != 0 && target.bytes_per_pixel() <= 2 && target.raw().is_none() {
        u32::from_le_bytes(*b"XB24")
    } else {
        fourcc_for_gl(format)
    }
}
/// The sized format that describes the channels of a plane.
pub(super) fn gl_for_fourcc(fourcc: u32) -> u32 {
    match fourcc {
        R8_FOURCC => R8,
        RG8_FOURCC => RG8,
        RGB565_FOURCC => RGB565,
        RGBA4_FOURCC => RGBA4,
        SRGB8_ALPHA8_FOURCC => SRGB8_ALPHA8,
        RGB10_A2_FOURCC => texture::RGB10_A2,
        RG16F_FOURCC => texture::RG16F,
        RGBA16F_FOURCC => texture::RGBA16F,
        RGB9_E5_FOURCC => texture::RGB9_E5,
        _ if matches!(&fourcc.to_le_bytes(), b"XR24" | b"XB24") => RGB8,
        _ => g31_linux::raw_of_fourcc(fourcc)
            .and_then(texture::of_raw_target)
            .unwrap_or(RGBA8),
    }
}
fn lacks_alpha(fourcc: u32) -> bool {
    matches!(
        fourcc,
        R8_FOURCC | RG8_FOURCC | RGB565_FOURCC | RG16F_FOURCC
    ) || matches!(&fourcc.to_le_bytes(), b"XR24" | b"XB24")
        || g31_linux::raw_of_fourcc(fourcc).is_some_and(|raw| raw.channels() < 4)
}
#[test]
fn every_raw_target_has_a_plane_format_of_its_own() {
    for raw in g31_linux::RawFormat::ALL {
        let fourcc = g31_linux::raw_fourcc(raw);
        assert_eq!(g31_linux::raw_of_fourcc(fourcc), Some(raw));
        if let Some(internal) = texture::of_raw_target(raw) {
            assert_eq!(fourcc_for_gl(internal), fourcc);
            assert_eq!(gl_for_fourcc(fourcc), internal);
            let target = g31_linux::TargetFormat::Raw(raw);
            assert_eq!(target_format_for_gl(internal), target);
        }
    }
}
#[test]
fn only_formats_with_alpha_feed_it_to_blending() {
    for format in [R8, RG8, RGB565, RGB8, texture::RGB, texture::RG16F] {
        assert!(lacks_alpha(fourcc_for_gl(format)), "{format:#x}");
    }
    for format in [
        RGBA4,
        RGBA8,
        SRGB8_ALPHA8,
        texture::RGB10_A2,
        texture::RGBA16F,
    ] {
        assert!(!lacks_alpha(fourcc_for_gl(format)), "{format:#x}");
    }
    // The window surface comes with or without alpha.
    let window = |code: &[u8; 4]| lacks_alpha(u32::from_le_bytes(*code));
    assert!(window(b"XR24"));
    assert!(!window(b"AR24"));
}
/// The format to sample plane `from` in when its texels are drawn into plane
/// `to` and must keep their stored values.
pub(super) fn copy_view(from: u32, to: u32) -> u32 {
    const PLAIN: u32 = u32::from_le_bytes(*b"AB24");
    match (from, to) {
        // An sRGB target encodes what it receives, so decode for it alone.
        (PLAIN, SRGB8_ALPHA8_FOURCC) => SRGB8_ALPHA8_FOURCC,
        (SRGB8_ALPHA8_FOURCC, SRGB8_ALPHA8_FOURCC) => from,
        (SRGB8_ALPHA8_FOURCC, _) => PLAIN,
        // No target packs four bits per channel. Its plane is written as
        // RG8, which moves both bytes of a texel unchanged.
        (RGBA4_FOURCC, RGBA4_FOURCC) => RG8_FOURCC,
        // Packed depth and stencil move as four plain bytes.
        (Z24X8_FOURCC, _) => PLAIN,
        _ => from,
    }
}
#[test]
fn plane_copies_sample_the_source_format_and_keep_encoded_bytes() {
    let view = |from: &[u8; 4], to: &[u8; 4]| {
        copy_view(u32::from_le_bytes(*from), u32::from_le_bytes(*to)).to_le_bytes()
    };
    for same in [
        b"AB24", b"XB24", b"AR24", b"XR24", b"SB24", b"R8  ", b"GR88", b"RG16",
    ] {
        assert_eq!(&view(same, same), same);
    }
    for finer in [b"RF16", b"AB4H", b"AB30"] {
        assert_eq!(&view(finer, finer), finer);
        assert_eq!(&view(finer, b"AB24"), finer);
        assert_eq!(&view(b"AB24", finer), b"AB24");
    }
    assert_eq!(&view(b"SB24", b"AB24"), b"AB24");
    assert_eq!(&view(b"AB24", b"SB24"), b"SB24");
    assert_eq!(&view(b"RA44", b"RA44"), b"GR88");
    assert_eq!(&view(b"RA44", b"AB24"), b"RA44");
    assert_eq!(&view(b"XB24", b"RG16"), b"XB24");
    // Sampled as depth, the texels would arrive as colors.
    for to in [*b"AB24", Z24X8_FOURCC.to_le_bytes()] {
        assert_eq!(&view(&Z24X8_FOURCC.to_le_bytes(), &to), b"AB24");
    }
}
const DEPTH16: u32 = 0x81a5;
const DEPTH24: u32 = 0x81a6;
const DEPTH32F: u32 = 0x8cac;
const D32FS8: u32 = 0x8cad;
const STENCIL8: u32 = 0x8d48;
const COMPLETE: u32 = 0x8cd5;
pub(super) const R8_FOURCC: u32 = u32::from_le_bytes(*b"R8  ");
pub(super) const RG8_FOURCC: u32 = u32::from_le_bytes(*b"GR88");
pub(super) const RGB565_FOURCC: u32 = u32::from_le_bytes(*b"RG16");
pub(super) const RGBA4_FOURCC: u32 = u32::from_le_bytes(*b"RA44");
pub(super) const SRGB8_ALPHA8_FOURCC: u32 = u32::from_le_bytes(*b"SB24");
pub(super) const RGB10_A2_FOURCC: u32 = u32::from_le_bytes(*b"AB30");
pub(super) const RG16F_FOURCC: u32 = u32::from_le_bytes(*b"RF16");
pub(super) const RGBA16F_FOURCC: u32 = u32::from_le_bytes(*b"AB4H");
/// Only shaders change such a plane, through image units.
pub(super) const RGB9_E5_FOURCC: u32 = u32::from_le_bytes(*b"BGR9");
pub(super) const Z24X8_FOURCC: u32 = u32::from_le_bytes(*b"Z24X");
const MISSING: u32 = 0x8cd7;
const INCOMPLETE: u32 = 0x8cd6;
const INCOMPLETE_DRAW_BUFFER: u32 = 0x8cdb;
const INCOMPLETE_READ_BUFFER: u32 = 0x8cdc;
const INCOMPLETE_MULTISAMPLE: u32 = 0x8d56;
const UNSUPPORTED: u32 = 0x8cdd;

pub(super) use blit::copy::{copy_fbo, direct as direct_copy};
pub(super) use blit::{
    copy_bits, is_copy_target, prepare_patch, record_patch, store_cleared_depth,
};
static API: g31_abi::FrameHandoff = g31_abi::FrameHandoff {
    base: g31_abi::FrameReplay {
        base: g31_abi::FrameCopy {
            base: FrameApi {
                associate,
                bound,
                flush,
                read,
                bind,
                flush_depth: vertex::flush_depth,
                blit: blit::invoke,
            },
            copy_tex: blit::copy::invoke,
        },
        copy: super::legacy::replay::copy,
        call: super::legacy::replay::call,
        calls: super::legacy::replay::calls,
    },
    try_bind: handoff::try_bind,
};
mod handoff;
pub(super) extern "C" fn table() -> *const FrameApi {
    std::ptr::addr_of!(API).cast()
}

/// Tracks whether a depth/stencil attachment's backing BO is uninitialized,
/// holds materialized pixel data, or logically holds a uniform clear value
/// whose DRAM writeback was elided because no draw touched depth or stencil.
///
/// This is the state after every pass that was submitted so far. Whoever
/// submits a pass updates it at once: the next pass decides what to load
/// long before this one completes.
#[derive(Default)]
pub(super) struct DepthState {
    state: std::sync::atomic::AtomicU64,
    stencil_dirty: std::sync::atomic::AtomicBool,
    sampled: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DepthPublish {
    Materialized,
    UniformClear(f32, u8),
    Keep,
}

impl DepthState {
    const MATERIALIZED: u64 = 1;
    const UNIFORM_TAG: u64 = 2;

    pub(super) fn new(materialized: bool) -> Self {
        Self {
            state: std::sync::atomic::AtomicU64::new(u64::from(materialized)),
            stencil_dirty: std::sync::atomic::AtomicBool::new(materialized),
            sampled: std::sync::atomic::AtomicBool::new(false),
        }
    }
    /// No pass has written or cleared the plane.
    pub(super) fn is_undefined(&self) -> bool {
        self.state.load(std::sync::atomic::Ordering::Acquire) == 0
    }
    /// Shaders read this plane.
    pub(super) fn set_sampled(&self) {
        self.sampled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    /// Later passes only need to know the value of a clear, but shaders need
    /// it in memory.
    fn must_store_clears(&self) -> bool {
        self.sampled.load(std::sync::atomic::Ordering::Acquire)
    }
    pub(super) fn is_materialized(&self) -> bool {
        self.state.load(std::sync::atomic::Ordering::Acquire) == Self::MATERIALIZED
    }
    pub(super) fn is_stencil_dirty(&self) -> bool {
        self.stencil_dirty
            .load(std::sync::atomic::Ordering::Acquire)
    }
    fn stencil_known_zero(&self) -> bool {
        !self.is_stencil_dirty() && self.uniform_clear().is_none_or(|(_, s)| s == 0)
    }
    pub(super) fn set_stencil_dirty(&self, dirty: bool) {
        self.stencil_dirty
            .store(dirty, std::sync::atomic::Ordering::Release);
    }
    pub(super) fn uniform_clear(&self) -> Option<(f32, u8)> {
        let v = self.state.load(std::sync::atomic::Ordering::Acquire);
        if (v & 0xff) == Self::UNIFORM_TAG {
            Some((f32::from_bits((v >> 32) as u32), ((v >> 8) & 0xff) as u8))
        } else {
            None
        }
    }
    pub(super) fn set_materialized(&self) {
        self.state
            .store(Self::MATERIALIZED, std::sync::atomic::Ordering::Release);
    }
    pub(super) fn set_uniform_clear(&self, depth: f32, stencil: u8) {
        let v = Self::UNIFORM_TAG | (u64::from(stencil) << 8) | (u64::from(depth.to_bits()) << 32);
        self.state.store(v, std::sync::atomic::Ordering::Release);
    }
    /// Record what a pass that was just submitted leaves behind.
    /// `stencil` means that it may leave something other than zero there. A
    /// new texture has no state yet when its first draws are recorded.
    pub(super) fn publish(&self, state: DepthPublish, stencil: bool) {
        match state {
            DepthPublish::Materialized => self.set_materialized(),
            DepthPublish::UniformClear(d, s) => self.set_uniform_clear(d, s),
            DepthPublish::Keep => (),
        }
        if stencil {
            self.set_stencil_dirty(true);
        }
    }
}

#[derive(Clone)]
pub(super) struct Plane {
    pub samples: u32,
    pub buffer: Buffer,
    pub offset: u32,
    pub stride: u32,
    pub size: [u32; 2],
    pub format: u32,
    pub initialized: Arc<DepthState>,
}
impl Plane {
    /// Whether some memory belongs to both of them.
    fn overlaps(&self, other: &Self) -> bool {
        if !self.buffer.shares_image(&other.buffer) {
            return false;
        }
        let whole = |p: &Self| p.samples != 0 || p.buffer.storage_layout() != Default::default();
        let end = |p: &Self| u64::from(p.offset) + u64::from(p.stride) * u64::from(p.size[1]);
        whole(self)
            || whole(other)
            || u64::from(self.offset) < end(other) && u64::from(other.offset) < end(self)
    }
    /// Whether a pass that does not use depth or stencil can leave out this
    /// plane. A `cleared` plane has one value everywhere.
    pub(super) fn can_be_left_out(&self, cleared: bool) -> bool {
        !self.buffer.is_imported() && !(cleared && self.initialized.must_store_clears())
    }
}
fn afbc_eligible(size: [u32; 2], samples: u32) -> bool {
    samples == 0 && size[0] >= 64 && size[1] >= 64
}

pub(super) fn pooled_device(c: &Binding) -> Option<Device> {
    let dev = c.frames.device.as_ref()?;
    Some(
        c.batch_pool
            .as_ref()
            .map_or_else(|| dev.clone(), |pool| dev.with_batch_pool(pool)),
    )
}

/// The memory that a pass writes, each piece once.
pub(super) fn written_memory<'a>(colors: &'a Colors, depth: Option<&'a Plane>) -> Vec<&'a Buffer> {
    let mut all: Vec<&Buffer> = Vec::with_capacity(9);
    for plane in colors.iter().flatten().chain(depth) {
        if !all.iter().any(|known| known.shares_image(&plane.buffer)) {
            all.push(&plane.buffer);
        }
    }
    all
}

pub(super) enum ReadView {
    Plane(Plane),
    Bytes {
        bytes: Vec<u8>,
        size: [u32; 2],
        stride: u32,
        bgra: bool,
        opaque: bool,
    },
}

impl ReadView {
    pub fn size(&self) -> [u32; 2] {
        match self {
            Self::Plane(p) => p.size,
            Self::Bytes { size, .. } => *size,
        }
    }
    pub fn stride(&self) -> u32 {
        match self {
            Self::Plane(p) => p.stride,
            Self::Bytes { stride, .. } => *stride,
        }
    }
    pub fn offset(&self) -> u64 {
        match self {
            Self::Plane(p) => u64::from(p.offset),
            Self::Bytes { .. } => 0,
        }
    }
    pub fn bgra(&self) -> bool {
        match self {
            Self::Plane(p) => p.bgra(),
            Self::Bytes { bgra, .. } => *bgra,
        }
    }
    pub fn opaque(&self) -> bool {
        match self {
            Self::Plane(p) => p.opaque(),
            Self::Bytes { opaque, .. } => *opaque,
        }
    }
    pub fn contiguous_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes { bytes, .. } => Some(bytes.as_slice()),
            Self::Plane(_) => None,
        }
    }
    pub fn read_linear(&self, at: u64, row: &mut [u8]) -> Result<()> {
        match self {
            Self::Plane(p) => p.read_linear(at, row),
            Self::Bytes { bytes, .. } => {
                let at = usize::try_from(at).map_err(|_| INVALID_OPERATION)?;
                let src = bytes
                    .get(at..)
                    .and_then(|b| b.get(..row.len()))
                    .ok_or(INVALID_OPERATION)?;
                row.copy_from_slice(src);
                Ok(())
            }
        }
    }
}

impl Plane {
    pub fn allocate(device: &Device, size: [u32; 2]) -> Result<Self> {
        Self::storage_for_format(device, size, 0, false)
    }
    /// A linear plane for a caller that writes every texel of it.
    pub fn texture_to_fill(
        device: &Device,
        size: [u32; 2],
        internal: u32,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
    ) -> Result<Self> {
        Self::texture_with_contents(device, size, internal, budget, false, Contents::Any)
    }
    /// The CPU generation can still be sampled when the plane is created.
    /// Reserve its replacement separately until the old references retire.
    pub fn texture_for_format(
        device: &Device,
        size: [u32; 2],
        internal: u32,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
        allow_compressed: bool,
    ) -> Result<Self> {
        let contents = Contents::Zero;
        Self::texture_with_contents(device, size, internal, budget, allow_compressed, contents)
    }
    fn texture_with_contents(
        device: &Device,
        size: [u32; 2],
        internal: u32,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
        allow_compressed: bool,
        contents: Contents,
    ) -> Result<Self> {
        let target_fmt = target_format_for_gl(internal);
        let can_afbc = allow_compressed
            && device.info().has_afbc()
            && afbc_eligible(size, 0)
            && matches!(
                target_fmt,
                g31_linux::TargetFormat::Rgba8 | g31_linux::TargetFormat::Srgb8Alpha8
            );
        let (buffer, stride) = if !allow_compressed && internal == RGBA4 {
            device
                .allocate_texture_color_format(
                    size,
                    g31_linux::TargetFormat::Rg8,
                    budget,
                    texture::MAX_STORAGE,
                    contents,
                )
                .map_err(|_| OUT_OF_MEMORY)?
        } else if can_afbc {
            let (b, s) = device
                .allocate_texture_color_afbc(size, budget, texture::MAX_STORAGE)
                .map_err(|_| OUT_OF_MEMORY)?;
            b.set_target_format(target_fmt);
            (b, s)
        } else {
            device
                .allocate_texture_color_format(
                    size,
                    target_fmt,
                    budget,
                    texture::MAX_STORAGE,
                    contents,
                )
                .map_err(|_| OUT_OF_MEMORY)?
        };
        let mut plane = Self::owned(size, 0, buffer, stride);
        plane.format = if !allow_compressed && internal == RGBA4 {
            RGBA4_FOURCC
        } else {
            fourcc_for_gl(internal)
        };
        Ok(plane)
    }
    fn storage(device: &Device, size: [u32; 2], samples: u32) -> Result<Self> {
        Self::storage_for_format(device, size, samples, true)
    }
    /// The color of a pass that has no image for one.
    fn unseen(device: &Device, size: [u32; 2], samples: u32) -> Result<Self> {
        let (buffer, stride) = device
            .allocate_unseen_color(size, samples)
            .map_err(|_| OUT_OF_MEMORY)?;
        Ok(Self::owned(size, samples, buffer, stride))
    }
    /// Memory for the depths of a texture or a renderbuffer. The CPU can write
    /// it if it is `linear`, but then it is never compressed.
    pub(super) fn depths(
        device: &Device,
        size: [u32; 2],
        samples: u32,
        depths: Depths,
        linear: bool,
    ) -> Result<Self> {
        let mut plane = match depths {
            Depths::Packed if linear && samples == 0 => Self::storage_linear(device, size)?,
            Depths::Packed => Self::storage_for_format(device, size, samples, false)?,
            // The GPU has no compressed form of floats.
            Depths::Float | Depths::FloatStencil => {
                let (buffer, stride) = device
                    .allocate_rows(size, depths.bytes() as u32, samples)
                    .map_err(|_| OUT_OF_MEMORY)?;
                Self::owned(size, samples, buffer, stride)
            }
        };
        plane.format = depths.fourcc();
        Ok(plane)
    }
    pub(super) fn storage_for_gl_format(
        device: &Device,
        size: [u32; 2],
        samples: u32,
        gl_format: u32,
    ) -> Result<Self> {
        if let Some(depths) = Depths::of(gl_format) {
            return Self::depths(device, size, samples, depths, false);
        }
        let target_fmt = target_format_for_gl(gl_format);
        if target_fmt == g31_linux::TargetFormat::Rgba8 {
            let mut plane =
                Self::storage_for_format(device, size, samples, is_color_renderbuffer(gl_format))?;
            if is_opaque_renderbuffer(gl_format) {
                plane.format = u32::from_le_bytes(*b"XB24");
            }
            return Ok(plane);
        }
        let four_samples = samples == 4 && target_fmt == g31_linux::TargetFormat::Rgb10A2;
        if target_fmt == g31_linux::TargetFormat::Srgb8Alpha8 || four_samples {
            let mut plane = Self::storage_for_format(device, size, samples, true)?;
            plane.buffer.set_target_format(target_fmt);
            plane.format = fourcc_for_gl(gl_format);
            return Ok(plane);
        }
        if samples != 0 && target_fmt.raw().is_none() {
            if target_fmt.bytes_per_pixel() > 2 {
                return Err(INVALID_OPERATION);
            }
            let mut plane = Self::storage_for_format(device, size, samples, true)?;
            plane.format = stored_fourcc(gl_format, samples);
            return Ok(plane);
        }
        let (buffer, stride) = device
            .allocate_rows(size, target_fmt.bytes_per_pixel(), samples)
            .map_err(|_| OUT_OF_MEMORY)?;
        buffer.set_target_format(target_fmt);
        let mut plane = Self::owned(size, samples, buffer, stride);
        plane.format = fourcc_for_gl(gl_format);
        Ok(plane)
    }
    pub(super) fn storage_for_format(
        device: &Device,
        size: [u32; 2],
        samples: u32,
        is_color: bool,
    ) -> Result<Self> {
        let (buffer, stride) = match samples {
            0 if device.info().has_afbc() && afbc_eligible(size, 0) => {
                device.allocate_color_afbc(size, is_color)
            }
            0 => device.allocate_color(size),
            4 => device.allocate_color_msaa4(size),
            _ => return Err(INVALID_OPERATION),
        }
        .map_err(|_| OUT_OF_MEMORY)?;
        Ok(Self::owned(size, samples, buffer, stride))
    }
    /// Single-sample render storage that is never AFBC, for planes whose
    /// initial contents are uploaded by the CPU.
    pub(super) fn storage_linear(device: &Device, size: [u32; 2]) -> Result<Self> {
        let (buffer, stride) = device.allocate_color(size).map_err(|_| OUT_OF_MEMORY)?;
        Ok(Self::owned(size, 0, buffer, stride))
    }
    fn owned(size: [u32; 2], samples: u32, buffer: Buffer, stride: u32) -> Self {
        Self {
            samples,
            buffer,
            stride,
            offset: 0,
            size,
            format: u32::from_le_bytes(*b"AB24"),
            initialized: Arc::default(),
        }
    }
    pub(super) fn mip_slice(
        size: [u32; 2],
        offset: u32,
        buffer: Buffer,
        stride: u32,
        format: u32,
    ) -> Self {
        Self {
            samples: 0,
            buffer,
            stride,
            offset,
            size,
            format,
            initialized: Arc::default(),
        }
    }
    pub fn imported(img: &interop::Image) -> Result<Self> {
        if img.planes.len() != 1
            || !matches!(
                &img.format.to_le_bytes(),
                b"AR24" | b"AB24" | b"XR24" | b"XB24"
            )
        {
            return Err(INVALID_OPERATION);
        }
        let p = &img.planes[0];
        if p.modifier != 0
            || !p.offset.is_multiple_of(64)
            || !p.stride.is_multiple_of(64)
            || u64::from(p.offset) + u64::from(p.stride) * u64::from(img.height) > p.buffer.size()
        {
            return Err(INVALID_OPERATION);
        }
        Ok(Self {
            samples: 0,
            buffer: p.buffer.clone(),
            offset: p.offset,
            stride: p.stride,
            size: [img.width, img.height],
            format: img.format,
            initialized: Arc::default(),
        })
    }
    pub fn local(&self, device: &Device) -> Result<Self> {
        if self.buffer.image_failed() {
            return Err(INVALID_OPERATION);
        }
        let mut plane = self.clone();
        if device.id() != plane.buffer.file_id() {
            let layout = plane.buffer.storage_layout();
            let target_fmt = plane.buffer.target_format();
            let fd = plane.buffer.export().map_err(|_| INVALID_OPERATION)?;
            plane.buffer = device.import(fd.as_fd()).map_err(|_| INVALID_OPERATION)?;
            plane.buffer.set_storage_layout(layout);
            plane.buffer.set_target_format(target_fmt);
        }
        Ok(plane)
    }
    pub fn linear_view(&self) -> Result<Self> {
        if !self.buffer.is_afbc() {
            return Ok(self.clone());
        }
        let device = self.buffer.owner_device();
        let src = g31_linux::ColorAttachment {
            buffer: &self.buffer,
            size: self.size,
            stride: self.stride,
            bgra: self.bgra(),
        };
        let (buffer, stride) = device
            .linearize_plane(src, self.offset)
            .map_err(|_| INVALID_OPERATION)?;
        Ok(Self {
            samples: 0,
            buffer,
            offset: 0,
            stride,
            size: self.size,
            format: self.format,
            initialized: Arc::default(),
        })
    }
    /// The pixels of a rectangle, and where it is among them. `device` is for those that have to
    /// be copied first.
    pub fn read_rect(
        &self,
        device: impl FnOnce() -> Option<Device>,
        rect: [i32; 4],
    ) -> Result<(ReadView, [i32; 4])> {
        if !self.buffer.is_afbc() {
            return Ok((ReadView::Plane(self.clone()), rect));
        }
        if rect[2] <= 0 || rect[3] <= 0 {
            return Ok((
                ReadView::Bytes {
                    bytes: Vec::new(),
                    size: [0, 0],
                    stride: 0,
                    bgra: self.bgra(),
                    opaque: self.opaque(),
                },
                rect,
            ));
        }
        let x0 = i64::from(rect[0]).max(0);
        let x1 = (i64::from(rect[0]) + i64::from(rect[2])).min(i64::from(self.size[0]));
        let y0 = i64::from(rect[1]).max(0);
        let y1 = (i64::from(rect[1]) + i64::from(rect[3])).min(i64::from(self.size[1]));
        if x1 <= x0 || y1 <= y0 {
            return Ok((
                ReadView::Bytes {
                    bytes: Vec::new(),
                    size: [0, 0],
                    stride: 0,
                    bgra: self.bgra(),
                    opaque: self.opaque(),
                },
                rect,
            ));
        }
        let rx = x0 as u32;
        let ry = y0 as u32;
        let rw = (x1 - x0) as u32;
        let rh = (y1 - y0) as u32;
        let shifted = [rect[0] - rx as i32, rect[1] - ry as i32, rect[2], rect[3]];
        if self.samples == 0
            && !self.bgra()
            && self.bpp() == 4
            && !self.rg16f()
            && let Some((bytes, stride)) =
                crate::afbc::try_read_rect(&self.buffer, self.offset, self.size, [rx, ry, rw, rh])
                    .map_err(|_| INVALID_OPERATION)?
        {
            return Ok((
                ReadView::Bytes {
                    bytes,
                    size: [rw, rh],
                    stride,
                    bgra: false,
                    opaque: self.opaque(),
                },
                shifted,
            ));
        }
        let own = |device: &Device| device.id() == self.buffer.file_id();
        let dev = device().filter(own);
        let dev = dev.unwrap_or_else(|| self.buffer.owner_device());
        let src = g31_linux::ColorAttachment {
            buffer: &self.buffer,
            size: self.size,
            stride: self.stride,
            bgra: self.bgra(),
        };
        let (bytes, stride) = dev
            .linearize_rect(src, self.offset, [rx, ry, rw, rh])
            .map_err(|_| INVALID_OPERATION)?;
        Ok((
            ReadView::Bytes {
                bytes,
                size: [rw, rh],
                stride,
                bgra: self.bgra(),
                opaque: self.opaque(),
            },
            shifted,
        ))
    }
    /// Make later draws encode their colors. The plane is private to the
    /// caller and its texels already hold sRGB bytes.
    pub fn into_srgb(mut self) -> Self {
        self.buffer
            .set_target_format(g31_linux::TargetFormat::Srgb8Alpha8);
        self.format = SRGB8_ALPHA8_FOURCC;
        self
    }
    pub fn opaque(&self) -> bool {
        matches!(&self.format.to_le_bytes(), b"XR24" | b"XB24")
    }
    /// Blending has to read one as the alpha of this target. A draw into half
    /// floats and other raw targets does so by itself.
    pub fn lacks_alpha(&self) -> bool {
        lacks_alpha(self.format) && self.target_format().raw().is_none()
    }
    pub fn bgra(&self) -> bool {
        matches!(&self.format.to_le_bytes(), b"AR24" | b"XR24")
    }
    pub fn rg16f(&self) -> bool {
        self.format == RG16F_FOURCC
    }
    /// Whether passes take the path for several targets even if this is the only
    /// one. The other path knows only colors, and half floats without samples.
    pub fn raw(&self) -> bool {
        let format = self.target_format();
        matches!(format, g31_linux::TargetFormat::Raw(_))
            || self.samples != 0 && format.raw().is_some()
    }
    /// How the plane stores its colors as a target.
    pub fn target_format(&self) -> g31_linux::TargetFormat {
        match g31_linux::raw_of_fourcc(self.format) {
            Some(raw) => g31_linux::TargetFormat::Raw(raw),
            None if self.rg16f() => g31_linux::TargetFormat::Rg16Float,
            None => self.buffer.target_format(),
        }
    }
    pub fn bpp(&self) -> usize {
        match self.format {
            R8_FOURCC => 1,
            RG8_FOURCC | RGB565_FOURCC | RGBA4_FOURCC => 2,
            RGBA16F_FOURCC => 8,
            _ => match g31_linux::raw_of_fourcc(self.format) {
                Some(raw) => raw.bytes() as usize,
                None => Depths::of_plane(self.format).bytes(),
            },
        }
    }
    /// Whether these are depths that only the path for several targets knows.
    pub fn has_float_depths(&self) -> bool {
        Depths::of_plane(self.format) != Depths::Packed
    }
    /// The plane as what a pass has for its depths, with what a clear leaves.
    pub fn as_depth(&self, (clear_depth, clear_stencil): (f32, u8)) -> g31_linux::DepthStencil<'_> {
        let format = Depths::of_plane(self.format).target();
        let clear_stencil = if format.has_stencil() {
            clear_stencil
        } else {
            0
        };
        g31_linux::DepthStencil {
            format,
            offset: self.offset,
            buffer: &self.buffer,
            stride: self.stride,
            clear_depth,
            clear_stencil,
        }
    }
    pub fn read_linear(&self, at: u64, row: &mut [u8]) -> Result<()> {
        if !self.buffer.is_utiled() {
            return self.buffer.read(at, row).map_err(|_| INVALID_OPERATION);
        }
        if row.is_empty() {
            return Ok(());
        }
        let rel = at
            .checked_sub(u64::from(self.offset))
            .ok_or(INVALID_OPERATION)?;
        let stride = u64::from(self.stride);
        if stride == 0 {
            return Err(INVALID_OPERATION);
        }
        let y = u32::try_from(rel / stride).map_err(|_| INVALID_OPERATION)?;
        let x_bytes = (rel % stride) as u32;
        if !x_bytes.is_multiple_of(4) || !row.len().is_multiple_of(4) {
            return Err(INVALID_OPERATION);
        }
        let x0 = x_bytes / 4;
        let pixels = (row.len() / 4) as u32;
        if y >= self.size[1] || x0.saturating_add(pixels) > self.size[0] {
            return Err(INVALID_OPERATION);
        }
        let ty = y / 16;
        let ly = y & 15;
        let tx0 = x0 / 16;
        let tx1 = (x0 + pixels - 1) / 16;
        let tile_count = (tx1 - tx0 + 1) as usize;
        let tile_row_bytes = stride * 16;
        let base = u64::from(self.offset) + u64::from(ty) * tile_row_bytes + u64::from(tx0) * 1024;
        let mut tiles = vec![0u8; tile_count * 1024];
        self.buffer
            .read(base, &mut tiles)
            .map_err(|_| INVALID_OPERATION)?;
        for i in 0..pixels {
            let x = x0 + i;
            let tx = (x / 16 - tx0) as usize;
            let lx = x & 15;
            let src = tx * 1024 + utiled_morton(lx, ly) * 4;
            let dst = (i as usize) * 4;
            row[dst..dst + 4].copy_from_slice(&tiles[src..src + 4]);
        }
        Ok(())
    }
    pub fn write_linear_rect(&self, at_xy: [u32; 2], size: [u32; 2], data: &[u8]) -> Result<()> {
        if size.contains(&0) {
            return Ok(());
        }
        if !self.buffer.is_utiled() {
            let bpp = self.bpp() as u32;
            let offset = u64::from(self.offset)
                + u64::from(at_xy[1]) * u64::from(self.stride)
                + u64::from(at_xy[0]) * u64::from(bpp);
            return self
                .buffer
                .write_rows(offset, self.stride, size[0] * bpp, data)
                .map_err(|_| INVALID_OPERATION);
        }
        let x0 = at_xy[0];
        let y0 = at_xy[1];
        let w = size[0];
        let h = size[1];
        if x0.saturating_add(w) > self.size[0]
            || y0.saturating_add(h) > self.size[1]
            || data.len() < (w as usize) * (h as usize) * 4
        {
            return Err(INVALID_OPERATION);
        }
        let stride = u64::from(self.stride);
        let tile_row_bytes = stride * 16;
        let tx0 = x0 / 16;
        let tx1 = (x0 + w - 1) / 16;
        let ty0 = y0 / 16;
        let ty1 = (y0 + h - 1) / 16;
        let tile_count = (tx1 - tx0 + 1) as usize;
        let mut tiles = vec![0u8; tile_count * 1024];
        let full_x = x0.is_multiple_of(16) && w.is_multiple_of(16);
        for ty in ty0..=ty1 {
            let y_lo = (ty * 16).max(y0);
            let y_hi = ((ty + 1) * 16).min(y0 + h);
            let full_tile_row = full_x && y_lo == ty * 16 && y_hi == (ty + 1) * 16;
            let base =
                u64::from(self.offset) + u64::from(ty) * tile_row_bytes + u64::from(tx0) * 1024;
            if full_tile_row {
                tiles.fill(0);
            } else {
                self.buffer
                    .read(base, &mut tiles)
                    .map_err(|_| INVALID_OPERATION)?;
            }
            for y in y_lo..y_hi {
                let ly = y & 15;
                let src_row = ((y - y0) as usize) * (w as usize) * 4;
                for i in 0..w {
                    let x = x0 + i;
                    let tx = (x / 16 - tx0) as usize;
                    let lx = x & 15;
                    let dst = tx * 1024 + utiled_morton(lx, ly) * 4;
                    let src = src_row + (i as usize) * 4;
                    tiles[dst..dst + 4].copy_from_slice(&data[src..src + 4]);
                }
            }
            self.buffer
                .write(base, &tiles)
                .map_err(|_| INVALID_OPERATION)?;
        }
        Ok(())
    }
}
fn utiled_morton(lx: u32, ly: u32) -> usize {
    let mut m = 0u32;
    for shift in 0..4 {
        let q = (((lx ^ ly) >> shift) & 1) | (((ly >> shift) & 1) << 1);
        m |= q << (2 * shift);
    }
    m as usize
}
/// Acquire every destination before issuing work. Failure at any point
/// leaves earlier planes healthy, since no write has reached the kernel.
pub(super) fn acquire_writes<'a>(
    buffers: impl Iterator<Item = &'a Buffer>,
) -> std::io::Result<Vec<g31_linux::ImageWrite>> {
    acquire_with(buffers, |b| b.begin_image_write(None))
}

/// The same for a context that has no pass of its own on the images. What is
/// in the way then belongs to another one.
pub(super) fn acquire_writes_waiting<'a>(
    buffers: impl Iterator<Item = &'a Buffer>,
) -> std::io::Result<Vec<g31_linux::ImageWrite>> {
    acquire_with(buffers, Buffer::image_write_waiting)
}

fn acquire_with<'a>(
    buffers: impl Iterator<Item = &'a Buffer>,
    acquire: impl Fn(&Buffer) -> std::io::Result<g31_linux::ImageWrite>,
) -> std::io::Result<Vec<g31_linux::ImageWrite>> {
    let mut leases = Vec::new();
    leases
        .try_reserve_exact(9)
        .map_err(|_| std::io::ErrorKind::OutOfMemory)?;
    for b in buffers {
        // Layers of a texture can be in one piece of memory.
        if leases
            .iter()
            .any(|lease: &g31_linux::ImageWrite| lease.owns(b))
        {
            continue;
        }
        match acquire(b) {
            Ok(lease) => leases.push(lease),
            Err(e) => {
                for lease in leases {
                    lease.complete()
                }
                return Err(e);
            }
        }
    }
    Ok(leases)
}

#[derive(Default)]
struct Renderbuffer {
    name: u32,
    /// It belongs to the texture with that name.
    texture: bool,
    samples: u32,
    size: [u32; 2],
    format: u32,
    plane: Option<Plane>,
}
type Shared = Arc<Mutex<Renderbuffer>>;

/// The image of a texture with several samples. A framebuffer has no other use
/// for it than for a renderbuffer.
#[derive(Clone)]
pub(super) struct Multisampled(Shared);
impl Multisampled {
    /// Without an image yet.
    pub fn new(name: u32) -> Self {
        Self(Arc::new(Mutex::new(Renderbuffer {
            name,
            texture: true,
            ..Default::default()
        })))
    }
    pub fn takes(format: u32) -> bool {
        is_color_renderbuffer(format) || is_depth_renderbuffer(format) && format != STENCIL8
    }
    pub fn define(
        &self,
        device: Option<&Device>,
        size: [u32; 2],
        format: u32,
    ) -> Result<Option<Plane>> {
        let device = device.filter(|_| !size.contains(&0));
        let plane = device
            .map(|device| Plane::storage_for_gl_format(device, size, 4, format))
            .transpose()?;
        let mut image = lock(&self.0);
        *image = Renderbuffer {
            name: image.name,
            texture: true,
            samples: 4,
            size,
            format,
            plane: plane.clone(),
        };
        Ok(plane)
    }
}
#[derive(Clone)]
enum Attachment {
    Texture(Slot, i32),
    Buffer(Shared),
}
impl Attachment {
    /// The plane that it has already.
    fn plane(&self) -> Option<Plane> {
        match self {
            Self::Buffer(b) => lock(b).plane.clone(),
            Self::Texture(t, level) => texture::plane(t, *level),
        }
    }
    fn same_image(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Texture(a, i), Self::Texture(b, j)) => i == j && Arc::ptr_eq(a, b),
            (Self::Buffer(a), Self::Buffer(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
    fn color_extent(&self) -> Option<([u32; 2], u32)> {
        let (size, samples) = match self {
            // Only return a size when the actual level is renderable.
            // Sampling support alone does not qualify a color attachment.
            Self::Texture(tex, level) => (texture::dimensions(tex, *level)?, 0),
            Self::Buffer(buf) => {
                let b = lock(buf);
                is_color_renderbuffer(b.format).then_some((b.size, b.samples))?
            }
        };
        (!size.contains(&0)).then_some((size, samples))
    }
    fn resolve(&self, device: &Device) -> Result<Plane> {
        match self {
            Self::Texture(tex, level) => texture::render_target(tex, *level, device),
            Self::Buffer(buf) => {
                let mut b = lock(buf);
                if b.plane.is_none() {
                    let plane = Plane::storage_for_gl_format(device, b.size, b.samples, b.format)?;
                    b.plane = Some(plane);
                }
                b.plane.as_ref().ok_or(INVALID_FRAMEBUFFER)?.local(device)
            }
        }
    }
    /// The image as a draw can sample it for a blit, or `None` if only the
    /// direct copy can read it.
    fn sample(&self, device: &Device, linear: bool, allow_utiled: bool) -> Option<texture::Sample> {
        match self {
            Self::Texture(tex, level) => texture::blit_sample(tex, *level, linear, allow_utiled),
            Self::Buffer(buf) => {
                let b = lock(buf);
                let plane = b.plane.as_ref()?.local(device).ok()?;
                // The program of such a draw has no integers.
                let colors = texture::Integers::of(b.format).is_none();
                (b.samples == 0 && colors && plane.buffer.private_image())
                    .then(|| texture::plane_sample(plane, b.format, linear))
            }
        }
    }
    /// Only this process writes the image, so its passes can be recorded.
    fn is_local(&self) -> bool {
        match self {
            Self::Texture(tex, level) => texture::local_target(tex, *level),
            Self::Buffer(buf) => lock(buf)
                .plane
                .as_ref()
                .is_none_or(|plane| plane.buffer.private_image()),
        }
    }
    fn resolve_depth(&self, device: &Device) -> Result<Plane> {
        match self {
            Self::Texture(tex, level) => texture::depth_target(tex, *level, device),
            Self::Buffer(_) => self.resolve(device),
        }
    }
    fn zs_info(&self) -> Option<([u32; 2], u32, u32)> {
        match self {
            Self::Buffer(buf) => {
                let b = lock(buf);
                Some((b.size, b.samples, b.format))
            }
            Self::Texture(tex, level) => {
                let (size, fmt) = texture::info(tex, *level)?;
                Some((size, 0, texture::canonical_depth_format(fmt)))
            }
        }
    }
    fn zs_format(&self) -> u32 {
        self.zs_info().map_or(0, |(_, _, f)| f)
    }
    fn depth_state(&self) -> Option<Arc<DepthState>> {
        match self {
            Self::Buffer(buf) => lock(buf).plane.as_ref().map(|p| p.initialized.clone()),
            Self::Texture(tex, level) => texture::depth_state(tex, *level),
        }
    }
}
static COMPLETE_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) fn invalidate_completeness() {
    COMPLETE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

struct ResolvedSingle {
    device_id: u64,
    complete_epoch: u64,
    tex_epoch: u64,
    color: Plane,
    depth: Option<Plane>,
}

#[derive(Default)]
struct Frame {
    desktop: bool,
    /// What it is like without any image.
    defaults: defaults::Defaults,
    routes: routing::Routes,
    colors: [Option<Attachment>; 8],
    attached_mask: u8,
    depth: Option<Attachment>,
    stencil: Option<Attachment>,
    complete_epoch: std::cell::Cell<u64>,
    storage_complete_epoch: std::cell::Cell<u64>,
    /// What the color attachments hold, known since it is complete.
    held: std::cell::Cell<Targets>,
    resolved_single: std::cell::RefCell<Option<ResolvedSingle>>,
}
impl Frame {
    fn extent(&self) -> Option<([u32; 2], u32)> {
        if let Some(color) = self.colors.iter().flatten().next() {
            return color.color_extent();
        }
        let Some(image) = self.depth.as_ref().or(self.stencil.as_ref()) else {
            return self.defaults.extent();
        };
        let (size, samples, _) = image.zs_info()?;
        Some((size, samples))
    }
    fn is_empty(&self) -> bool {
        let mut images = self.colors.iter().chain([&self.depth, &self.stencil]);
        images.all(Option::is_none)
    }
    fn samples(&self) -> u32 {
        // Texture attachments in this binding are always single-sample.
        // Only renderbuffers can carry a multisample count.
        match self
            .colors
            .iter()
            .flatten()
            .next()
            .or(self.depth.as_ref())
            .or(self.stencil.as_ref())
        {
            Some(Attachment::Buffer(b)) => lock(b).samples,
            Some(_) => 0,
            None => self.defaults.samples(),
        }
    }
    // Each FBD writeback needs exclusive ownership of its plane. Never
    // mistake two references to our own destination for external contention.
    fn aliases(&self, slots: u8) -> bool {
        if slots.count_ones() < 2 {
            return false;
        }
        let mut seen: [Option<(&Attachment, Option<Plane>)>; 8] = Default::default();
        for i in 0..8 {
            if slots & (1 << i) == 0 {
                continue;
            }
            let Some(a) = self.draw_attachment(i) else {
                continue;
            };
            let plane = a.plane();
            if seen[..i].iter().flatten().any(|(b, other)| {
                let planes = plane.as_ref().zip(other.as_ref());
                a.same_image(b) || planes.is_some_and(|(a, b)| a.overlaps(b))
            }) {
                return true;
            }
            seen[i] = Some((a, plane));
        }
        false
    }
    fn status(&self) -> u32 {
        let epoch = COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        if self.complete_epoch.get() == epoch {
            return COMPLETE;
        }
        let result = self.compute_status();
        self.held.set(self.find_held());
        if result == COMPLETE && COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire) == epoch
        {
            self.complete_epoch.set(epoch);
        } else {
            self.complete_epoch.set(0);
        }
        result
    }
    fn find_held(&self) -> Targets {
        let mut held = Targets::default();
        for (i, color) in self.colors.iter().enumerate() {
            let format = match color {
                Some(Attachment::Texture(slot, level)) => {
                    texture::info(slot, *level).map(|(_, format)| format)
                }
                Some(Attachment::Buffer(image)) => Some(lock(image).format),
                None => None,
            };
            if let Some(format) = format {
                let opaque = lacks_alpha(fourcc_for_gl(format));
                held.insert(i, target_format_for_gl(format), opaque);
            }
        }
        held
    }
    fn compute_status(&self) -> u32 {
        let physical = self.storage_status();
        if physical != COMPLETE {
            return physical;
        }
        // ES 3.2 §9.4.1 applies mip completeness to mutable non-base
        // attachments. This is a recording-time constraint. Later changes
        // to other levels must not invalidate a previously recorded pass.
        if !self.desktop
            && self
                .colors
                .iter()
                .chain([&self.depth, &self.stencil])
                .flatten()
                .any(|a| {
                    matches!(a, Attachment::Texture(t, level) if !texture::es_attachment_complete(t, *level))
                })
        {
            return INCOMPLETE;
        }
        if self.aliases(self.routes.active) {
            return UNSUPPORTED;
        }
        if !self.desktop || self.is_empty() {
            return COMPLETE;
        }
        // GL 3.3 §4.4.4 checks both selectors for the FBO under test.
        // ES framebuffers can have enabled but unattached color slots.
        if self.routes.active & !self.attached() != 0 {
            return INCOMPLETE_DRAW_BUFFER;
        }
        if self.routes.read != u8::MAX && self.read_attachment().is_none() {
            return INCOMPLETE_READ_BUFFER;
        }
        COMPLETE
    }
    fn storage_status(&self) -> u32 {
        let Some((size, samples)) = self.extent() else {
            return if self.colors.iter().all(Option::is_none) {
                MISSING
            } else {
                INCOMPLETE
            };
        };
        for color in self.colors.iter().flatten() {
            let Some((other, count)) = color.color_extent() else {
                return INCOMPLETE;
            };
            if count != samples {
                return INCOMPLETE_MULTISAMPLE;
            }
            if other != size {
                return UNSUPPORTED;
            }
        }
        for (i, other) in [&self.depth, &self.stencil].iter().enumerate() {
            if let Some(att) = other {
                let Some((b_size, b_samples, b_format)) = att.zs_info() else {
                    return INCOMPLETE;
                };
                if b_size.contains(&0)
                    || !(matches!(b_format, D24S8 | D32FS8)
                        || (i == 0 && matches!(b_format, DEPTH24 | DEPTH16 | DEPTH32F))
                        || (i == 1 && b_format == STENCIL8))
                {
                    return INCOMPLETE;
                }
                if b_samples != samples {
                    return INCOMPLETE_MULTISAMPLE;
                }
                if size != b_size {
                    return UNSUPPORTED;
                }
            }
        }
        if let (Some(a), Some(b)) = (&self.depth, &self.stencil)
            && !a.same_image(b)
        {
            return UNSUPPORTED;
        }
        COMPLETE
    }
    /// Single-lock fast resolve for a single-color local texture FBO (`writes == 1`).
    fn storage_complete(&self) -> bool {
        let current = COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        if self.complete_epoch.get() == current || self.storage_complete_epoch.get() == current {
            return true;
        }
        if self.storage_status() == COMPLETE {
            if COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire) == current {
                self.storage_complete_epoch.set(current);
            }
            true
        } else {
            self.storage_complete_epoch.set(0);
            false
        }
    }
    fn resolve_local_single(&self, d: &Device) -> Result<Option<Output>> {
        if self.routes.map[0] != 0 {
            return Ok(None);
        }
        let Some(Attachment::Texture(tex, level)) = &self.colors[0] else {
            return Ok(None);
        };
        let dev_id = d.id();
        let comp_ep = COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let tex_ep = texture::storage_epoch();
        if let Some(hit) = self.resolved_single.borrow().as_ref()
            && hit.device_id == dev_id
            && hit.complete_epoch == comp_ep
            && hit.tex_epoch == tex_ep
            && !hit.color.buffer.image_failed()
            && hit.depth.as_ref().is_none_or(|z| !z.buffer.image_failed())
        {
            texture::drawn_again(tex, *level);
            if let Some(Attachment::Texture(tex, level)) =
                self.depth.as_ref().or(self.stencil.as_ref())
            {
                texture::drawn_again(tex, *level);
            }
            let mut colors: Colors = Default::default();
            colors[0] = Some(hit.color.clone());
            return Ok(Some(Output {
                colors,
                depth: hit.depth.clone(),
            }));
        }
        if !self.storage_complete() || self.aliases(1) {
            return Err(INVALID_FRAMEBUFFER);
        }
        let Some(plane) = texture::local_render_target(tex, *level, d)? else {
            return Ok(None);
        };
        let extent = (plane.size, plane.samples);
        let depth = self
            .depth
            .as_ref()
            .or(self.stencil.as_ref())
            .map(|a| a.resolve_depth(d))
            .transpose()?;
        if depth
            .as_ref()
            .is_some_and(|p| (p.size, p.samples) != extent)
        {
            return Err(INVALID_FRAMEBUFFER);
        }
        if COMPLETE_EPOCH.load(std::sync::atomic::Ordering::Acquire) == comp_ep
            && texture::storage_epoch() == tex_ep
        {
            *self.resolved_single.borrow_mut() = Some(ResolvedSingle {
                device_id: dev_id,
                complete_epoch: comp_ep,
                tex_epoch: tex_ep,
                color: plane.clone(),
                depth: depth.clone(),
            });
        }
        let mut colors: Colors = Default::default();
        colors[0] = Some(plane);
        Ok(Some(Output { colors, depth }))
    }
    fn resolve(
        &self,
        d: &Device,
        writes: u8,
        private: Option<&std::cell::RefCell<Option<Plane>>>,
    ) -> Result<Output> {
        // Commands passed completeness checks when recorded. New selectors
        // can invalidate subsequent draws without invalidating this prefix.
        // A successful recording-time completeness check already covered
        // every attachment. Revalidate storage if any definition changed,
        // and still compare the resolved extents and actual write routes.
        if !self.storage_complete() || self.aliases(writes) {
            return Err(INVALID_FRAMEBUFFER);
        }
        let mut colors: Colors = Default::default();
        let extent = if writes == 1
            && self.routes.map[0] == 0
            && let Some(Attachment::Texture(tex, level)) = &self.colors[0]
            && let Ok(p) = texture::render_target(tex, *level, d)
        {
            let extent = (p.size, p.samples);
            colors[0] = Some(p);
            extent
        } else {
            let extent = self.extent().ok_or(INVALID_FRAMEBUFFER)?;
            for (i, slot) in colors.iter_mut().enumerate() {
                if writes & (1 << i) != 0 {
                    let p = self
                        .draw_attachment(i)
                        .ok_or(INVALID_FRAMEBUFFER)?
                        .resolve(d)?;
                    if (p.size, p.samples) != extent {
                        return Err(INVALID_FRAMEBUFFER);
                    }
                    *slot = Some(p);
                }
            }
            extent
        };
        // A Z/S-only pass must never acquire or rewrite an unselected
        // attachment. The tiler still needs a valid color descriptor.
        if writes == 0 {
            let local = || self.local_depth_extent().is_some() || self.is_empty();
            let private = private.filter(|_| local());
            colors[0] = Some(if let Some(cache) = private {
                // This plane never has a client-visible name. The handoff
                // tracks both reservations as normal outputs, including on
                // reuse after a shader has sampled the associated depth.
                let mut cached = cache.borrow_mut();
                if let Some(p) = &*cached
                    && p.size == extent.0
                    && p.samples == extent.1
                    && p.buffer.file_id() == d.id()
                    && !p.buffer.is_imported()
                    && !p.buffer.image_failed()
                {
                    p.clone()
                } else {
                    let plane = Plane::unseen(d, extent.0, extent.1)?;
                    *cached = Some(plane.clone());
                    plane
                }
            } else {
                Plane::unseen(d, extent.0, extent.1)?
            });
        }

        let depth = self
            .depth
            .as_ref()
            .or(self.stencil.as_ref())
            .map(|a| a.resolve_depth(d))
            .transpose()?;
        if depth
            .as_ref()
            .is_some_and(|p| (p.size, p.samples) != extent)
        {
            return Err(INVALID_FRAMEBUFFER);
        }
        // Stencil can be written by indirect and geometry draws too. Never
        // infer its contents from a later depth-only view of this storage.
        if extent.1 != 0
            && self.stencil.is_some()
            && let Some(z) = &depth
        {
            z.initialized.set_stencil_dirty(true);
        }
        Ok(Output { colors, depth })
    }
}
pub(super) type Colors = [Option<Plane>; 8];
pub(super) struct Output {
    pub colors: Colors,
    pub depth: Option<Plane>,
}

#[derive(Default)]
struct Names<T> {
    map: super::FastMap<Option<T>>,
    last: u32,
}
impl<T> Names<T> {
    const MOST: usize = 65536;
    /// Names that nobody has, one after the other.
    fn reserve(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.map.len().saturating_add(n) > Self::MOST {
            return Err(OUT_OF_MEMORY);
        }
        self.map.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
        let mut free = 0;
        while free < n {
            self.last = self.last.checked_add(1).ok_or(OUT_OF_MEMORY)?;
            free = match self.map.contains_key(&self.last) {
                true => 0,
                false => free + 1,
            };
        }
        let first = self.last - (n as u32 - 1);
        self.map
            .extend((first..=self.last).map(|name| (name, None)));
        Ok(first)
    }
    /// What has this name. Programs for OpenGL ES can bind names that they have
    /// chosen themselves.
    fn bound(&mut self, name: u32, client: Client) -> Result<&mut Option<T>> {
        if client == Client::Es && !self.map.contains_key(&name) {
            if self.map.len() >= Self::MOST || self.map.try_reserve(1).is_err() {
                return Err(OUT_OF_MEMORY);
            }
            self.map.insert(name, None);
        }
        self.map.get_mut(&name).ok_or(INVALID_OPERATION)
    }
}
#[derive(Default)]
pub(super) struct Buffers(Names<Shared>);
#[derive(Default)]
pub(super) struct Bindings {
    default_draw: Option<u32>,
    default_read: Option<u32>,
    pub device: Option<Device>,
    names: Names<Frame>,
    // One resident private target per context, independent of FBO count.
    depth_only_color: std::cell::RefCell<Option<Plane>>,
    draw: u32,
    read: u32,
    buffer: Option<(u32, Shared)>,
    pub(super) default_zs: bool,
    pub(super) default_stencil_dirty: bool,
    pub(super) default_zs_clear: Option<(f32, u8)>,
}
impl Bindings {
    /// Make a framebuffer for a name that nobody has bound before.
    fn prepare(&mut self, name: u32, client: Client) -> Result<()> {
        self.names
            .bound(name, client)?
            .get_or_insert_with(|| Frame {
                desktop: client == Client::Desktop,
                ..Default::default()
            });
        Ok(())
    }
    pub(super) fn default_bound(&self) -> bool {
        self.draw == 0
    }
    /// A depth-only attachment may hide the stencil bytes of a shared
    /// D24S8 renderbuffer. A full depth clear can also write zero there
    /// only while this exact storage generation is known to contain zero.
    pub(super) fn hidden_msaa_stencil_clean(&self) -> bool {
        let Ok(frame) = self.frame(DRAW) else {
            return false;
        };
        let (Some(Attachment::Buffer(rbo)), None) = (&frame.depth, &frame.stencil) else {
            return false;
        };
        let rb = lock(rbo);
        rb.format == D24S8
            && rb.samples == 4
            && rb
                .plane
                .as_ref()
                .is_some_and(|z| !z.buffer.is_imported() && z.initialized.stencil_known_zero())
    }
    pub(super) fn draw_color_size(&self) -> Option<[u32; 2]> {
        if self.draw == 0 {
            None
        } else {
            self.frame(DRAW)
                .ok()?
                .colors
                .first()
                .and_then(|c| c.as_ref())
                .and_then(Attachment::color_extent)
                .map(|(size, _)| size)
        }
    }
    pub(super) fn stencil_clean(&self) -> bool {
        if self.draw == 0 {
            self.default_zs && !self.default_stencil_dirty
        } else {
            self.frame(DRAW).ok().is_some_and(|f| {
                f.depth
                    .as_ref()
                    .or(f.stencil.as_ref())
                    .and_then(Attachment::depth_state)
                    .is_some_and(|st| !st.is_stencil_dirty())
            })
        }
    }
    pub(super) fn set_stencil_dirty(&mut self, dirty: bool) {
        if self.draw == 0 {
            self.default_stencil_dirty = dirty;
        } else if let Ok(f) = self.frame(DRAW)
            && let Some(st) = f
                .depth
                .as_ref()
                .or(f.stencil.as_ref())
                .and_then(Attachment::depth_state)
        {
            st.set_stencil_dirty(dirty);
        }
    }
    pub(super) fn samples(&self) -> Result<u32> {
        self.require_draw()?;
        if self.draw == 0 {
            Ok(0)
        } else {
            Ok(self.frame(DRAW)?.samples())
        }
    }
    pub(super) fn query(&self, key: u32) -> Result<i32> {
        Ok(match key {
            0x8ca6 => self.draw,
            0x8caa => self.read,
            0x8ca7 => self.buffer.as_ref().map_or(0, |b| b.0),
            _ => return Err(INVALID_ENUM),
        } as i32)
    }
    fn id(&self, target: u32) -> Result<u32> {
        match target {
            FBO | DRAW => Ok(self.draw),
            READ => Ok(self.read),
            _ => Err(INVALID_ENUM),
        }
    }
    fn frame(&self, target: u32) -> Result<&Frame> {
        self.names
            .map
            .get(&self.id(target)?)
            .and_then(Option::as_ref)
            .ok_or(INVALID_OPERATION)
    }
    fn frame_mut(&mut self, target: u32) -> Result<&mut Frame> {
        let key = self.id(target)?;
        let f = self
            .names
            .map
            .get_mut(&key)
            .and_then(Option::as_mut)
            .ok_or(INVALID_OPERATION)?;
        f.complete_epoch.set(0);
        f.storage_complete_epoch.set(0);
        f.resolved_single.borrow_mut().take();
        Ok(f)
    }
    pub fn aspects(&self) -> (bool, bool) {
        if self.draw == 0 {
            (self.default_zs, self.default_zs)
        } else {
            self.frame(DRAW)
                .map_or((false, false), |f| (f.depth.is_some(), f.stencil.is_some()))
        }
    }

    // A hardware load clear initializes the entire packed plane. A view
    // of just one aspect must preserve the other for later attachments.
    pub(super) fn full_zs_view(&self) -> bool {
        if self.draw == 0 {
            return true;
        }
        self.frame(DRAW)
            .is_ok_and(|f| match (&f.depth, &f.stencil) {
                (Some(z), None) => matches!(z.zs_format(), DEPTH24 | DEPTH16 | DEPTH32F),
                (None, Some(s)) => s.zs_format() == STENCIL8,
                _ => true,
            })
    }
    /// Whether the depths are alone in their image. A stencil beside them has to
    /// stay, even if nobody has attached it.
    pub(super) fn has_only_depths(&self) -> bool {
        let alone = |f: &Frame| f.depth.is_some() && f.stencil.is_none();
        self.draw != 0 && self.frame(DRAW).is_ok_and(alone) && self.full_zs_view()
    }
    pub fn require_draw(&self) -> Result<()> {
        if self.draw != 0 && self.frame(DRAW)?.status() != COMPLETE {
            return Err(INVALID_FRAMEBUFFER);
        }
        Ok(())
    }
    /// The format and the type to read the framebuffer with, unless those are
    /// colors of eight bits.
    pub(super) fn read_layout(&self) -> Option<(u32, u32)> {
        if self.read == 0 {
            return None;
        }
        let internal = match self.frame(READ).ok()?.read_attachment()? {
            Attachment::Texture(slot, level) => texture::info(slot, *level)?.1,
            Attachment::Buffer(image) => lock(image).format,
        };
        match internal {
            texture::RGB10_A2 => Some(super::pack::TEN_BITS),
            _ => match texture::Floats::of(internal) {
                Some(floats) => Some(floats.client()),
                None => texture::Integers::of(internal).map(texture::Integers::client),
            },
        }
    }
    pub(super) fn require_read(&self) -> Result<()> {
        if !self.read_color() {
            return Err(INVALID_OPERATION);
        }
        if self.read != 0 && self.frame(READ)?.status() != COMPLETE {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }
    /// Whether deleting the texture takes it off a bound framebuffer.
    pub fn has_attached(&self, tex: &Slot) -> bool {
        let samples = texture::multisampled(tex, 0).ok();
        [self.draw, self.read].iter().any(|id| {
            let frame = self.names.map.get(id).and_then(Option::as_ref);
            frame.is_some_and(|f| {
                let mut slots = f.colors.iter().chain([&f.depth, &f.stencil]).flatten();
                slots.any(|image| match (image, &samples) {
                    (Attachment::Texture(t, _), _) => Arc::ptr_eq(t, tex),
                    (Attachment::Buffer(b), Some(Multisampled(own))) => Arc::ptr_eq(b, own),
                    _ => false,
                })
            })
        })
    }
    pub fn forget_texture(&mut self, tex: &Slot) {
        if let Ok(Multisampled(image)) = texture::multisampled(tex, 0) {
            self.forget_buffer(&image);
        }
        for id in [self.draw, self.read] {
            if let Some(Some(f)) = self.names.map.get_mut(&id) {
                for slot in f.colors.iter_mut().chain([&mut f.depth, &mut f.stencil]) {
                    if matches!(slot, Some(Attachment::Texture(t, _)) if Arc::ptr_eq(t, tex)) {
                        *slot = None;
                        f.complete_epoch.set(0);
                        f.storage_complete_epoch.set(0);
                        f.resolved_single.borrow_mut().take();
                    }
                }
                f.refresh_attached();
            }
        }
    }
    fn forget_buffer(&mut self, buf: &Shared) {
        if self.buffer.as_ref().is_some_and(|b| Arc::ptr_eq(&b.1, buf)) {
            self.buffer = None
        }
        for id in [self.draw, self.read] {
            let Some(Some(f)) = self.names.map.get_mut(&id) else {
                continue;
            };
            for slot in f.colors.iter_mut().chain([&mut f.depth, &mut f.stencil]) {
                if matches!(slot,Some(Attachment::Buffer(b)) if Arc::ptr_eq(b,buf)) {
                    *slot = None;
                    f.complete_epoch.set(0);
                    f.storage_complete_epoch.set(0);
                    f.resolved_single.borrow_mut().take();
                }
            }
            f.refresh_attached();
        }
    }
    fn resolve(&self, writes: u8) -> Result<(Device, Output)> {
        let d = self.device.as_ref().ok_or(INVALID_OPERATION)?;
        Ok((d.clone(), self.frame(DRAW)?.resolve(d, writes, None)?))
    }
}
pub(super) extern "C" fn bound(read: bool) -> bool {
    within(|c| Ok(if read { c.frames.read } else { c.frames.draw } != 0))
}
extern "C" fn flush() -> i32 {
    flush_with(true)
}
pub(super) fn flush_with(wait: bool) -> i32 {
    if !bound(false) {
        return 0;
    }
    if wait && !cfg!(any(test, debug_assertions)) {
        let chained = within(|c| {
            if c.fbo_handoff == vertex::handoff::Mode::Off
                || c.legacy.in_begin()
                || vertex::lost(c)
                || vertex::has_flight_or_server_waits(c)
                || (!vertex::has_work(c) && c.inputs.copy_target.is_none())
                || !vertex::handoff::pending(c)
            {
                return Ok(None);
            }
            match handoff::flush_draw_async(c) {
                Ok(0 | g31_abi::FRAME_DECLINED) => Ok(None),
                Ok(code) => Ok(Some(Ok(code))),
                Err(error) => Ok(Some(Err(error))),
            }
        });
        match chained {
            Some(Ok(code)) => return code,
            Some(Err(error)) => {
                super::dispatch::record_error(error);
                return match error {
                    0x507 => -1,
                    OUT_OF_MEMORY => g31_abi::NO_MEMORY,
                    _ => g31_abi::INVALID_LAYOUT,
                };
            }
            None => (),
        }
    }
    if let Some(code) = vertex::before_flush(wait) {
        return code;
    }
    let resolved = within(|c| {
        let output = if vertex::lost(c) {
            Err(0x507)
        } else {
            c.frames.resolve(vertex::written_slots(c))
        };
        Ok(Some(output))
    });
    match resolved {
        Some(Ok((device, out))) => {
            vertex::flush_target_mode(&device, &out.colors, out.depth.as_ref(), false, wait)
        }
        Some(Err(error)) => {
            super::dispatch::record_error(error);
            match error {
                0x507 => -1,
                OUT_OF_MEMORY => g31_abi::NO_MEMORY,
                _ => g31_abi::INVALID_LAYOUT,
            }
        }
        None => g31_abi::INVALID_LAYOUT,
    }
}
fn flush_result(status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        -1 => Err(0x507),
        g31_abi::NO_MEMORY => Err(OUT_OF_MEMORY),
        _ => Err(INVALID_OPERATION),
    }
}
pub(super) fn synchronize() -> bool {
    if !bound(false) {
        return within(|c| {
            if c.inputs.copy_target.is_some() {
                vertex::flush_copy_target(c, false)?;
            }
            vertex::handoff::join(c)?;
            Ok(true)
        });
    }
    if let Err(e) = flush_result(flush()) {
        super::dispatch::record_error(e);
        return false;
    }
    true
}

/// Before attachments change or go away: what has been recorded still goes to
/// the current ones. Passes on their way hold all that they need, so that
/// nobody waits for them. Some programs attach another texture every frame.
pub(super) fn leave_attachments() -> bool {
    let left = current(|c| {
        if vertex::lost(c) || vertex::has_flight_or_server_waits(c) {
            return Ok(None);
        }
        let copied = vertex::flush_copy_target(c, true);
        // Draws to the window have nothing to do with these objects.
        let recorded = c.frames.draw != 0 && vertex::has_work(c);
        let status = match copied {
            Ok(()) if !recorded => Ok(()),
            Ok(()) if c.fbo_handoff == vertex::handoff::Mode::Off || c.legacy.in_begin() => {
                return Ok(None);
            }
            Ok(()) => match handoff::flush_draw_async(c) {
                Ok(g31_abi::FRAME_DECLINED) => return Ok(None),
                Ok(code) => flush_result(code),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        };
        Ok(Some(status))
    });
    match left {
        Some(Ok(())) => true,
        Some(Err(error)) => {
            super::dispatch::record_error(error);
            false
        }
        None => synchronize(),
    }
}

/// A texture upload from a display list or sub-image patch can change the
/// attachment after earlier draws were recorded. Wait only for detached passes
/// that actually write this level's GPU backing (or have untracked outputs),
/// and flush the active draw FBO only if this level is attached to it.
pub(super) fn before_update(c: &mut Binding, slot: &Slot, level: i32) -> Result<()> {
    before_change(c, slot, Some(level), ChangeMode::Update)
}
/// Replacing a level (`glTexImage2D`, `glTexStorage2D`, `glEGLImageTargetTexture2DOES`)
/// allocates a brand-new `Level` generation without touching any previous GPU
/// plane. In-flight detached passes keep their own pinned references to the old
/// plane, so we never drain detached passes—only flush the active draw FBO if
/// this texture/level is currently attached to it.
pub(super) fn before_orphan(c: &mut Binding, slot: &Slot, level: Option<i32>) -> Result<()> {
    before_change(c, slot, level, ChangeMode::Replace)
}
/// `glGenerateMipmap` reads `base_level` and replaces higher levels with fresh
/// allocations. Join detached writers only if `base_level` itself has GPU
/// storage actively targeted by an in-flight pass.
pub(super) fn before_generate_mipmap(c: &mut Binding, slot: &Slot, base_level: i32) -> Result<()> {
    before_change(c, slot, Some(base_level), ChangeMode::ReadBase)
}
/// Flush the currently bound draw FBO asynchronously if `slot` is attached,
/// without joining detached writers on CPU (used when `generate_mips_gpu`
/// will steal the producer's write lease and chain via GPU `fs_wait`).
pub(super) fn flush_for_async_mipmap(c: &mut Binding, slot: &Slot) -> Result<()> {
    if c.inputs
        .copy_target
        .as_ref()
        .is_some_and(|(t, _)| Arc::ptr_eq(t, slot))
    {
        vertex::flush_copy_target(c, false)?;
    }
    if !vertex::has_work(c) || c.frames.draw == 0 {
        return Ok(());
    }
    let attached = {
        let f = c.frames.frame(DRAW)?;
        f.colors
            .iter()
            .chain([&f.depth, &f.stencil])
            .any(|a| matches!(a, Some(Attachment::Texture(t, _)) if Arc::ptr_eq(t, slot)))
    };
    if !attached {
        return Ok(());
    }
    match handoff::flush_draw_async(c)? {
        0 => Ok(()),
        g31_abi::FRAME_DECLINED => flush_current(c),
        status => flush_result(status),
    }
}
/// A compute image store that publishes a fresh (or provably idle) plane
/// for `level`. A detached pass that only samples or renders the current
/// planes keeps running: the store never touches them. Passes that need
/// full serialization, and this FBO's own unflushed draws, still come first.
pub(super) fn before_overwrite(c: &mut Binding, slot: &Slot, level: i32) -> Result<()> {
    before_change(c, slot, Some(level), ChangeMode::Overwrite)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChangeMode {
    Replace,
    Update,
    ReadBase,
    Overwrite,
}
fn before_change(c: &mut Binding, slot: &Slot, level: Option<i32>, mode: ChangeMode) -> Result<()> {
    let flush_level = match mode {
        ChangeMode::ReadBase => None,
        _ => level,
    };
    let same = c
        .inputs
        .copy_target
        .as_ref()
        .is_some_and(|(t, i)| Arc::ptr_eq(t, slot) && flush_level.is_none_or(|n| n == *i));
    // Draws that stand behind another copy have to be visible below.
    if same || c.inputs.has_aside() {
        vertex::flush_copy_target(c, !same)?;
    }
    match mode {
        ChangeMode::Replace => {}
        ChangeMode::Overwrite => {
            if texture::has_gpu_storage(slot) {
                vertex::handoff::join_unknown(c)?;
            }
        }
        ChangeMode::Update | ChangeMode::ReadBase => {
            let (has_gpu, reservation) = texture::gpu_reservation(slot, level);
            if has_gpu {
                match reservation {
                    Some(id) => vertex::handoff::join_writers(c, Some(id), false)?,
                    None => vertex::handoff::join_unknown(c)?,
                }
            }
        }
    }
    if vertex::has_work(c) && draws_to(c, slot, flush_level)? {
        flush_current(c)?;
    }
    Ok(())
}
/// Whether the texture is attached to the framebuffer that draws go to.
pub(super) fn draws_to(c: &Binding, slot: &Slot, level: Option<i32>) -> Result<bool> {
    if c.frames.draw == 0 {
        return Ok(false);
    }
    let f = c.frames.frame(DRAW)?;
    Ok(f.colors
        .iter()
        .chain([&f.depth, &f.stencil])
        .any(|a| matches!(a, Some(Attachment::Texture(t, i)) if Arc::ptr_eq(t, slot) && level.is_none_or(|n| n == *i))))
}
/// Split only a private offscreen pass admitted by the existing transition
/// path. A decline preserves the queue.
pub(super) fn finish_mesh_prefix(c: &mut Binding) -> Result<()> {
    match handoff::flush_draw_async(c)? {
        g31_abi::FRAME_DECLINED => Ok(()),
        status => flush_result(status),
    }
}

/// Hand over the draws into the current framebuffer object, before a dispatch
/// that may read their results.
pub(super) fn finish_draws(c: &mut Binding) -> Result<()> {
    if !vertex::has_work(c) || c.frames.draw == 0 {
        return Ok(());
    }
    match handoff::flush_draw_async(c)? {
        0 => Ok(()),
        g31_abi::FRAME_DECLINED => flush_current(c),
        status => flush_result(status),
    }
}

fn flush_current(c: &mut Binding) -> Result<()> {
    if vertex::lost(c) {
        return Err(0x507);
    }
    vertex::flush_copy_target(c, true)?;
    if !vertex::has_work(c) {
        return Ok(());
    }
    let (device, out) = c.frames.resolve(vertex::written_slots(c))?;
    flush_result(vertex::flush_bound(
        c,
        &device,
        &out.colors,
        out.depth.as_ref(),
        false,
    ))
}
extern "C" fn bind(target: u32, name: u32) {
    if !synchronize() {
        return;
    }
    current(|c| {
        c.frames.id(target)?;
        if name != 0 {
            c.frames.prepare(name, c.client)?;
        }
        if target != READ {
            c.frames.draw = name;
        }
        if target != DRAW {
            c.frames.read = name;
        }
        Ok(())
    })
}
unsafe extern "C" fn read(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, pixels: Handle) {
    if !synchronize() {
        return;
    }
    within(|c| {
        let request = g31_abi::pixel::Request {
            rect: [x, y, w, h],
            format,
            ty: texture::asked::type_of(c.client, ty),
            data: pixels,
        };
        let frame = c.frames.frame(READ)?;
        if frame.status() != COMPLETE {
            return Err(INVALID_FRAMEBUFFER);
        }
        if frame.samples() != 0 {
            return Err(INVALID_OPERATION);
        }
        if !c.frames.read_color() {
            return Err(INVALID_OPERATION);
        }
        let attachment = frame.read_attachment().ok_or(INVALID_OPERATION)?;
        if let Attachment::Texture(tex, level) = attachment {
            // SAFETY: forward the same GL client/PBO destination contract.
            return unsafe { texture::readback::attachment(c, request, tex, *level) };
        }
        let plane = attachment.resolve(c.frames.device.as_ref().ok_or(INVALID_OPERATION)?)?;
        if plane.samples != 0 {
            return Err(INVALID_OPERATION);
        }
        let _read = plane
            .buffer
            .image_read_waiting()
            .map_err(|_| INVALID_OPERATION)?;
        let (view, rect) = plane.read_rect(|| pooled_device(c), request.rect)?;
        let request = g31_abi::pixel::Request { rect, ..request };
        let source = g31_abi::pixel::Source {
            size: view.size(),
            stride: view.stride(),
            offset: view.offset(),
            top_down: false,
            bgra: view.bgra(),
            opaque: view.opaque(),
        };
        let format = gl_for_fourcc(plane.format);
        if super::pack::wants_raw(c, format, request) {
            let texels = |at, row: &mut [u8]| view.read_linear(at, row);
            // SAFETY: this forwards the contract of the destination.
            return unsafe { super::pack::read_raw(c, request, source, format, texels) };
        }
        if let Some(bytes) = view.contiguous_bytes()
            && unsafe { super::pack::read_contiguous_rgba8(c, request, source, bytes)? }
        {
            return Ok(());
        }
        let (source, rows) =
            texture::texels::rgba8_rows(format, source, |at, row| view.read_linear(at, row));
        // SAFETY: the conversion leaves the destination contract as it is.
        unsafe { super::pack::read(c, request, source, rows) }
    })
}
unsafe extern "C" fn generate<const FRAME: bool>(n: i32, out: *mut u32) {
    current(|c| {
        if n < 0 || n > 0 && out.is_null() {
            return Err(INVALID_VALUE);
        }
        let first = if FRAME {
            c.frames.names.reserve(n as usize)?
        } else {
            lock(&c.objects).renderbuffers.0.reserve(n as usize)?
        };
        // SAFETY: the caller provides n GLuint output slots.
        for i in 0..n as usize {
            unsafe { out.add(i).write(first + i as u32) };
        }
        Ok(())
    })
}
unsafe extern "C" fn delete<const FRAME: bool>(n: i32, ids: *const u32) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        if n < 0 || n > 0 && ids.is_null() {
            return Err(INVALID_VALUE);
        }
        for i in 0..n as usize {
            // SAFETY: caller owns a readable array of n names.
            let id = unsafe { ids.add(i).read() };
            if id == 0 {
                continue;
            }
            if FRAME {
                if c.frames.draw == id {
                    c.frames.draw = 0
                }
                if c.frames.read == id {
                    c.frames.read = 0
                }
                c.frames.names.map.remove(&id);
            } else if let Some(Some(buf)) = lock(&c.objects).renderbuffers.0.map.remove(&id) {
                c.frames.forget_buffer(&buf);
            }
        }
        Ok(())
    })
}
extern "C" fn is_name<const FRAME: bool>(id: u32) -> u8 {
    current(|c| {
        let v = if FRAME {
            c.frames.names.map.get(&id).is_some_and(Option::is_some)
        } else {
            lock(&c.objects)
                .renderbuffers
                .0
                .map
                .get(&id)
                .is_some_and(Option::is_some)
        };
        Ok(v.into())
    })
}
extern "C" fn bind_renderbuffer(target: u32, name: u32) {
    current(|c| {
        if target != RBO {
            return Err(INVALID_ENUM);
        }
        c.frames.buffer = if name == 0 {
            None
        } else {
            let mut group = lock(&c.objects);
            let slot = group.renderbuffers.0.bound(name, c.client)?;
            let object = slot.get_or_insert_with(|| {
                Arc::new(Mutex::new(Renderbuffer {
                    name,
                    ..Default::default()
                }))
            });
            Some((name, object.clone()))
        };
        Ok(())
    })
}
extern "C" fn renderbuffer_storage(target: u32, format: u32, w: i32, h: i32) {
    renderbuffer_ms(target, 0, format, w, h)
}
extern "C" fn renderbuffer_ms(target: u32, requested: i32, format: u32, w: i32, h: i32) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        // Blue comes first only for the texels that a program gives.
        let format = match texture::kept_as(c.client, format) {
            kept if kept != format => RGBA8,
            _ => format,
        };
        if target != RBO || !(is_color_renderbuffer(format) || is_depth_renderbuffer(format)) {
            return Err(INVALID_ENUM);
        }
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if requested < 0 || !(0..=16384).contains(&w) || !(0..=16384).contains(&h) {
            return Err(INVALID_VALUE);
        }
        if requested > 4 {
            return Err(if c.client == Client::Es {
                INVALID_OPERATION
            } else {
                INVALID_VALUE
            });
        }
        let (name, buf) = c.frames.buffer.as_ref().ok_or(INVALID_OPERATION)?;
        let size = [w as u32, h as u32];
        let samples = if requested == 0 { 0 } else { 4 };
        // Reject a 4 GiB span before replacing the previous definition.
        // The kernel's BO size field and all sample-plane offsets are u32.
        let bpp = match Depths::of(format) {
            Some(depths) => depths.bytes() as u32,
            None => target_format_for_gl(format).bytes_per_pixel(),
        };
        let pitch = size[0]
            .checked_mul(bpp)
            .and_then(|n| n.checked_next_multiple_of(64))
            .ok_or(OUT_OF_MEMORY)?;
        pitch
            .checked_mul(size[1])
            .and_then(|n| n.checked_mul(samples.max(1)))
            .ok_or(OUT_OF_MEMORY)?;
        let plane = match &c.frames.device {
            Some(d) if !size.contains(&0) => {
                Some(Plane::storage_for_gl_format(d, size, samples, format)?)
            }
            _ => None,
        };
        *lock(buf) = Renderbuffer {
            name: *name,
            // GL asks for a minimum count. Four is the first supported
            // nonzero count for these formats. The actual count is queried.
            texture: false,
            samples,
            size,
            format,
            plane,
        };
        invalidate_completeness();
        Ok(())
    })
}
extern "C" fn bind_image(target: u32, key: Handle) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        if target != RBO {
            return Err(INVALID_ENUM);
        }
        let (name, buf) = c.frames.buffer.as_ref().ok_or(INVALID_OPERATION)?;
        let image = interop::image(key).ok_or(INVALID_VALUE)?;
        let plane = Plane::imported(&image)?;
        *lock(buf) = Renderbuffer {
            name: *name,
            texture: false,
            samples: 0,
            size: plane.size,
            format: RGBA8,
            plane: Some(plane),
        };
        invalidate_completeness();
        Ok(())
    })
}
extern "C" fn attach_buffer(target: u32, attachment: u32, kind: u32, id: u32) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        if kind != RBO {
            return Err(INVALID_ENUM);
        }
        let buf = if id == 0 {
            None
        } else {
            Some(
                lock(&c.objects)
                    .renderbuffers
                    .0
                    .map
                    .get(&id)
                    .and_then(|v| v.clone())
                    .ok_or(INVALID_OPERATION)?,
            )
        };
        let f = c.frames.frame_mut(target)?;
        let att = buf.map(Attachment::Buffer);
        match attachment {
            COLOR0..=COLOR7 => {
                f.colors[(attachment - COLOR0) as usize] = att;
                f.refresh_attached();
            }
            DEPTH => f.depth = att,
            STENCIL => f.stencil = att,
            DEPTH_STENCIL => {
                f.depth = att.clone();
                f.stencil = att
            }
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    })
}
extern "C" fn attach_texture(target: u32, attachment: u32, kind: u32, id: u32, level: i32) {
    attach_image(target, attachment, id, |tex| {
        if !texture::is_flat_image(kind) {
            return Err(INVALID_ENUM);
        }
        if kind == texture::MULTISAMPLED {
            let Multisampled(image) = texture::multisampled(&tex, level)?;
            return Ok(Attachment::Buffer(image));
        }
        Ok(Attachment::Texture(
            texture::attached_image(tex, kind)?,
            level,
        ))
    });
}
extern "C" fn attach_layer(target: u32, attachment: u32, id: u32, level: i32, layer: i32) {
    attach_image(target, attachment, id, |tex| {
        Ok(Attachment::Texture(texture::layer(&tex, layer)?, level))
    });
}
/// A slice of a volume. The command is older than that for all textures with layers.
extern "C" fn attach_slice(
    target: u32,
    attachment: u32,
    kind: u32,
    id: u32,
    level: i32,
    layer: i32,
) {
    attach_image(target, attachment, id, |tex| {
        if kind != texture::VOLUME {
            return Err(INVALID_ENUM);
        }
        if !texture::is_volume(&tex) {
            return Err(INVALID_OPERATION);
        }
        Ok(Attachment::Texture(texture::layer(&tex, layer)?, level))
    });
}
fn attach_image(
    target: u32,
    attachment: u32,
    id: u32,
    image: impl FnOnce(texture::Slot) -> Result<Attachment>,
) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        if (COLOR0 + 8..=COLOR0 + 31).contains(&attachment) {
            return Err(INVALID_OPERATION);
        }
        if !(COLOR0..=COLOR7).contains(&attachment)
            && !matches!(attachment, DEPTH | STENCIL | DEPTH_STENCIL)
        {
            return Err(INVALID_ENUM);
        }
        let slot = if id == 0 {
            // Detaching ignores both the texture target and level.
            None
        } else {
            let tex = lock(&c.objects).textures.lookup(id)?;
            let image = image(tex)?;
            if let Attachment::Texture(tex, level) = &image {
                texture::attachment_level(tex, *level, c.client)?;
            }
            Some(image)
        };
        let f = c.frames.frame_mut(target)?;
        match attachment {
            COLOR0..=COLOR7 => {
                f.colors[(attachment - COLOR0) as usize] = slot;
                f.refresh_attached();
            }
            DEPTH => f.depth = slot,
            STENCIL => f.stencil = slot,
            DEPTH_STENCIL => {
                f.depth = slot.clone();
                f.stencil = slot;
            }
            _ => unreachable!(),
        }
        Ok(())
    })
}
extern "C" fn check(target: u32) -> u32 {
    current(|c| {
        if c.frames.id(target)? == 0 {
            Ok(COMPLETE)
        } else {
            Ok(c.frames.frame(target)?.status())
        }
    })
}
unsafe fn invalidate_inner(
    target: u32,
    count: i32,
    attachments: *const u32,
    sub: Option<[i32; 4]>,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let id = c.frames.id(target)?;
        if count < 0 || (count > 0 && attachments.is_null()) {
            return Err(INVALID_VALUE);
        }
        if let Some([_, _, w, h]) = sub
            && (w < 0 || h < 0)
        {
            return Err(INVALID_VALUE);
        }
        // SAFETY: caller supplies `count` readable GLenum attachment names.
        let list = if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(attachments, count as usize) }
        };
        let mut discard_depth = false;
        let mut discard_stencil = false;
        for &att in list {
            if id == 0 {
                match att {
                    0x1800 => {}
                    0x1801 => discard_depth = true,
                    0x1802 => discard_stencil = true,
                    _ => return Err(INVALID_ENUM),
                }
            } else {
                match att {
                    COLOR0..=COLOR7 => {}
                    DEPTH => discard_depth = true,
                    STENCIL => discard_stencil = true,
                    DEPTH_STENCIL => {
                        discard_depth = true;
                        discard_stencil = true;
                    }
                    _ if (COLOR7 + 1..=COLOR0 + 31).contains(&att) => {
                        return Err(INVALID_OPERATION);
                    }
                    _ => return Err(INVALID_ENUM),
                }
            }
        }
        if sub.is_none() && target != READ {
            let (has_d, has_s) = c.frames.aspects();
            if has_s && discard_stencil {
                c.frames.set_stencil_dirty(false);
            }
            if (has_d || has_s) && (!has_d || discard_depth) && (!has_s || discard_stencil) {
                c.inputs.discard_zs = true;
            }
        }
        Ok(())
    });
}
unsafe extern "C" fn invalidate_framebuffer(target: u32, count: i32, attachments: *const u32) {
    unsafe { invalidate_inner(target, count, attachments, None) }
}
unsafe extern "C" fn invalidate_sub_framebuffer(
    target: u32,
    count: i32,
    attachments: *const u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) {
    unsafe { invalidate_inner(target, count, attachments, Some([x, y, width, height])) }
}
pub(super) fn lookup(n: &[u8]) -> *const c_void {
    let n = n.strip_suffix(b"EXT").unwrap_or(n);
    match n {
        b"glDiscardFramebuffer" | b"glInvalidateFramebuffer" => invalidate_framebuffer as _,
        b"glInvalidateSubFramebuffer" => invalidate_sub_framebuffer as _,
        b"glCopyTexImage2D" => blit::copy::image as _,
        b"glCopyTexSubImage2D" => blit::copy::sub as _,
        b"glCopyTexSubImage3D" => blit::copy::sub_of_layer as _,
        b"glCopyImageSubData" => blit::images::copy as _,
        b"glReadBuffer" => routing::read as _,
        b"glDrawBuffer" => routing::draw as _,
        b"glDrawBuffers" => routing::draw_many as _,
        b"glGenFramebuffers" => generate::<true> as _,
        b"glGenRenderbuffers" => generate::<false> as _,
        b"glIsFramebuffer" => is_name::<true> as _,
        b"glIsRenderbuffer" => is_name::<false> as _,
        b"glDeleteFramebuffers" => delete::<true> as _,
        b"glDeleteRenderbuffers" => delete::<false> as _,
        b"glBindFramebuffer" => bind as _,
        b"glBlitFramebuffer" => blit::command as _,
        b"glBindRenderbuffer" => bind_renderbuffer as _,
        b"glFramebufferTexture2D" => attach_texture as _,
        b"glFramebufferTextureLayer" => attach_layer as _,
        b"glFramebufferTexture3D" => attach_slice as _,
        b"glFramebufferParameteri" => defaults::set as _,
        b"glGetFramebufferParameteriv" => defaults::get as _,
        b"glFramebufferRenderbuffer" => attach_buffer as _,
        b"glRenderbufferStorage" => renderbuffer_storage as _,
        b"glRenderbufferStorageMultisample" => renderbuffer_ms as _,
        b"glGetMultisamplefv" => samples::location as _,
        b"glGetInternalformativ" => samples::formats as _,
        b"glSampleMaski" => samples::mask as _,
        b"glSampleCoverage" => samples::coverage as _,
        b"glCheckFramebufferStatus" => check as _,
        b"glGetFramebufferAttachmentParameteriv" => query::attachment as _,
        b"glGetRenderbufferParameteriv" => query::renderbuffer as _,
        b"glEGLImageTargetRenderbufferStorageOES" => bind_image as _,
        _ => clear::lookup(n),
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::table;
    use super::*;
    struct Context(Handle);
    impl Context {
        fn create(share: Handle) -> Self {
            // SAFETY: the supplied share token stays live across creation.
            unsafe {
                let t = &*table();
                let ctx = (t.create)(0x30a0, share);
                assert!(!ctx.is_null() && (t.bind)(ctx));
                Self(ctx)
            }
        }
    }
    impl Drop for Context {
        fn drop(&mut self) {
            // SAFETY: return the token to the owner after conditional unbind.
            unsafe {
                let t = &*table();
                (t.unbind)(self.0);
                (t.destroy)(self.0)
            }
        }
    }
    #[test]
    fn hidden_stencil_reset_needs_a_known_zero_value() {
        let z = DepthState::new(false);
        assert!(z.stencil_known_zero());
        z.set_uniform_clear(0.25, 3);
        assert!(!z.stencil_known_zero());
        z.set_uniform_clear(0.75, 0);
        z.set_stencil_dirty(true);
        z.set_materialized();
        assert!(!z.stencil_known_zero());
        z.set_stencil_dirty(false);
        assert!(z.stencil_known_zero());
        assert!(!DepthState::new(true).stencil_known_zero());
    }
    #[test]
    fn each_submitted_pass_replaces_the_state_before_it() {
        let z = DepthState::default();
        assert!(z.is_undefined() && !z.is_stencil_dirty());
        // The draws of a first pass find no state that they could mark.
        z.publish(DepthPublish::Materialized, true);
        assert!(z.is_materialized() && z.is_stencil_dirty());
        z.publish(DepthPublish::UniformClear(0.25, 7), false);
        for _ in 0..2 {
            assert_eq!(z.uniform_clear(), Some((0.25, 7)));
            assert!(!z.is_materialized() && !z.is_undefined());
            z.publish(DepthPublish::Keep, false);
        }
        assert!(!z.must_store_clears());
        z.set_sampled();
        z.publish(DepthPublish::UniformClear(1., 0), false);
        assert!(z.must_store_clears());
    }
    #[test]
    fn packed_storage_does_not_enable_the_missing_aspect() {
        let mut state = Bindings::default();
        let packed = Arc::new(Mutex::new(Renderbuffer {
            texture: false,
            name: 1,
            samples: 0,
            format: D24S8,
            size: [16, 16],
            plane: None,
        }));
        state.names.map.insert(
            1,
            Some(Frame {
                depth: Some(Attachment::Buffer(packed.clone())),
                ..Frame::default()
            }),
        );
        state.draw = 1;
        assert_eq!(state.aspects(), (true, false));
        assert!(!state.full_zs_view());
        lock(&packed).format = DEPTH24;
        assert!(state.full_zs_view());
        lock(&packed).format = D24S8;
        let f = state.frame_mut(DRAW).unwrap();
        f.stencil = Some(Attachment::Buffer(packed));
        assert_eq!(state.aspects(), (true, true));
        assert!(state.full_zs_view());
        state.frame_mut(DRAW).unwrap().depth = None;
        assert_eq!(state.aspects(), (false, true));
        assert!(!state.full_zs_view());
        state.draw = 0;
        assert_eq!(state.aspects(), (false, false));
        state.default_zs = true;
        assert_eq!(state.aspects(), (true, true));
    }

    #[test]
    fn framebuffers_are_local_attachments_are_shared_and_checked() {
        let c = Context::create(null::<c_void>().cast_mut());
        let mut fb = [0; 2];
        let mut rb = [0; 2];
        // SAFETY: each output has the capacity for two names.
        unsafe {
            generate::<true>(2, fb.as_mut_ptr());
            generate::<false>(2, rb.as_mut_ptr());
        }
        assert_eq!(is_name::<true>(fb[0]), 0);
        bind(FBO, fb[0]);
        assert_eq!(check(FBO), MISSING);
        bind_renderbuffer(RBO, rb[0]);
        attach_buffer(FBO, COLOR0, RBO, rb[0]);
        assert_eq!(check(DRAW), INCOMPLETE);
        renderbuffer_storage(RBO, RGBA8, 64, 48);
        assert_eq!(check(READ), COMPLETE);
        bind_renderbuffer(RBO, rb[1]);
        renderbuffer_storage(RBO, D24S8, 63, 48);
        attach_buffer(FBO, DEPTH_STENCIL, RBO, rb[1]);
        assert_eq!(check(FBO), UNSUPPORTED);
        renderbuffer_storage(RBO, D24S8, 64, 48);
        assert_eq!(check(FBO), COMPLETE);
        bind(READ, fb[1]);
        assert_eq!(check(READ), MISSING);
        assert_eq!(check(DRAW), COMPLETE);
        {
            let _sibling = Context::create(c.0);
            assert_eq!(is_name::<true>(fb[0]), 0);
            assert_eq!(is_name::<false>(rb[0]), 1);
            // SAFETY: one returned GLuint. Existing sibling attachment stays live.
            unsafe {
                delete::<false>(1, rb.as_ptr());
            }
        }
        // SAFETY: original external owner is still live.
        assert!(unsafe { ((*table()).bind)(c.0) });
        assert_eq!(is_name::<false>(rb[0]), 0);
        assert_eq!(check(DRAW), COMPLETE);
        // SAFETY: both names were returned in this context.
        unsafe {
            delete::<true>(2, fb.as_ptr());
        }
        assert!(!bound(false) && !bound(true));
    }

    #[test]
    fn unknown_image_must_not_replace_valid_storage() {
        let _c = Context::create(std::ptr::null_mut());
        let mut fb = 0;
        let mut rb = 0;
        // SAFETY: both outputs are stack-owned GLuints.
        unsafe {
            generate::<true>(1, &mut fb);
            generate::<false>(1, &mut rb);
        }
        bind(FBO, fb);
        bind_renderbuffer(RBO, rb);
        renderbuffer_storage(RBO, RGBA8, 16, 16);
        attach_buffer(FBO, COLOR0, RBO, rb);
        bind_image(RBO, std::ptr::dangling_mut::<u8>().cast());
        assert_eq!(check(FBO), COMPLETE);
        // SAFETY: one readable name from this context.
        unsafe {
            delete::<false>(1, &rb);
        }
        assert_eq!(check(FBO), MISSING);
        assert_eq!(vertex::clear_mask(0x4000, u32::MAX), INVALID_FRAMEBUFFER);
        assert!(!vertex::pending());
    }

    #[test]
    fn rgb_and_rgb565_attachments_are_complete() {
        let _c = Context::create(std::ptr::null_mut());
        let mut fb = 0;
        let mut rb = 0;
        // SAFETY: both outputs are stack-owned GLuints.
        unsafe {
            generate::<true>(1, &mut fb);
            generate::<false>(1, &mut rb);
        }
        bind(FBO, fb);
        bind_renderbuffer(RBO, rb);
        for fmt in [RGB8, RGB565] {
            renderbuffer_storage(RBO, fmt, 32, 32);
            attach_buffer(FBO, COLOR0, RBO, rb);
            assert_eq!(check(FBO), COMPLETE);
        }
        // SAFETY: valid owned names in this context.
        unsafe {
            delete::<true>(1, &fb);
            delete::<false>(1, &rb);
        }
    }

    #[test]
    fn r8_rg8_srgb8_alpha8_and_rgba16f_fbo_attachments_are_complete() {
        let _c = Context::create(std::ptr::null_mut());
        let mut fb = 0;
        let mut rb = 0;
        let mut tex = 0u32;
        unsafe {
            generate::<true>(1, &mut fb);
            generate::<false>(1, &mut rb);
        }
        bind(FBO, fb);
        bind_renderbuffer(RBO, rb);
        for fmt in [R8, RG8, SRGB8_ALPHA8, texture::RG16F, texture::RGBA16F] {
            renderbuffer_storage(RBO, fmt, 32, 32);
            attach_buffer(FBO, COLOR0, RBO, rb);
            assert_eq!(check(FBO), COMPLETE, "renderbuffer fmt {fmt:#x}");
        }
        let gen_tex = unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(i32, *mut u32)>(
                texture::lookup(b"glGenTextures"),
            )
        };
        let bind_tex = unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(u32, u32)>(texture::lookup(
                b"glBindTexture",
            ))
        };
        let tex_image = unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void),
            >(texture::lookup(b"glTexImage2D"))
        };
        unsafe {
            gen_tex(1, &mut tex);
            bind_tex(TEXTURE_2D, tex);
        }
        for (internal, format, ty, expected) in [
            (R8, 0x1903, 0x1401, COMPLETE),
            (RG8, 0x8227, 0x1401, COMPLETE),
            (RGB8, 0x1907, 0x1401, COMPLETE),
            (RGB565, 0x1907, 0x1401, COMPLETE),
            (RGBA4, 0x1908, 0x1401, COMPLETE),
            (RGB5_A1, 0x1908, 0x1401, COMPLETE),
            (SRGB8_ALPHA8, 0x1908, 0x1401, COMPLETE),
            (texture::RGBA16F, 0x1908, 0x140b, COMPLETE),
            (0x8c41, 0x1907, 0x1401, INCOMPLETE), // SRGB8 is not color-renderable
        ] {
            unsafe {
                tex_image(
                    TEXTURE_2D,
                    0,
                    internal as i32,
                    16,
                    16,
                    0,
                    format,
                    ty,
                    null(),
                );
            }
            attach_texture(FBO, COLOR0, TEXTURE_2D, tex, 0);
            assert_eq!(check(FBO), expected, "texture fmt {internal:#x}");
        }
        // Unattached CPU texture reports no GPU backing / reservation and
        // `before_orphan` succeeds cleanly without joining.
        let slot = current(|c| lock(&c.objects).textures.lookup(tex));
        assert_eq!(texture::gpu_reservation(&slot, Some(0)), (false, None));
        assert!(current(|c| before_orphan(c, &slot, Some(0)).map(|_| true)));
        unsafe {
            delete::<true>(1, &fb);
            delete::<false>(1, &rb);
        }
    }
}
