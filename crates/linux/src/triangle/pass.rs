//! Ordered linear-color render passes. A load from an existing image is
//! implemented by drawing a sampled full-screen quad before user geometry.
//! A same-image load snapshots through a separate GPU BO first, so no pass
//! ever samples its own writeback target.
pub(super) mod depths;
pub(super) mod msaa;
pub use depths::DepthLoad;
pub use msaa::ResolveRegion;
mod probe;
#[cfg(test)]
mod snapshot_tests;
pub(in crate::triangle) mod stream;
use super::{Buffer, Device, Fence, MemoryKind, Program, ShaderStage, invalid};
use crate::ClearColor;
use crate::Contents;
use crate::{
    Arithmetic, BatchDraw, BlendMode, Compare, DepthStencil, DepthTest, MAX_BATCH_DRAWS,
    RasterDraw, RasterState, SampledImage, Sampler, StencilOp, StencilTest, Triangle,
};
use g31_bifrost::triangle::SampleMode;
use std::{io, sync::OnceLock};
pub use stream::StreamCursor;

/// The ordered GL path supplies a distinct proof when the work must
/// fit per row band instead of in a single fragment job.
pub(super) enum Work {
    Ordinary,
    Opaque,
    Bands(super::batch::OpaqueBands),
}

#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment<'a> {
    pub buffer: &'a Buffer,
    pub size: [u32; 2],
    pub stride: u32,
    pub bgra: bool,
}

/// Attachment loads use the pass owner's reservations. Callers keep each
/// From/FromAt source stable through the last dependent GPU operation,
/// including if a wait times out. They can already own a write reservation
/// on the same image during an alias snapshot.
#[derive(Clone, Copy, Debug)]
pub enum ColorLoad<'a> {
    Clear(ClearColor),
    /// Snapshot the destination before writing to it.
    Keep,
    /// A separate image with the same extent, for example another FBO.
    From(ColorAttachment<'a>),
    /// Load an aligned subresource in a separate single-plane BO.
    FromAt(ColorAttachment<'a>, u32),
}

impl ColorLoad<'_> {
    pub fn is_keep(&self) -> bool {
        matches!(self, Self::Keep)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RectClear {
    /// Logical RGBA independent of memory order. Set bits 0..3 to
    /// select channels. The default mask writes no color channels.
    pub color: ClearColor,
    pub color_mask: u8,
    /// Storage-space [x,y,width,height]. None covers the whole target.
    pub scissor: Option<[i32; 4]>,
    pub depth: Option<f32>,
    /// Reference and write mask. Unmasked bits are retained.
    pub stencil: Option<(u8, u8)>,
    /// The targets that the blend unit can only store, one bit for each. A
    /// shader has to leave some of their channels as they are.
    pub raw: u8,
}

#[derive(Clone, Copy, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "A draw captures three vertices inline. Passes are bounded, so preserve Copy and avoid a heap allocation per triangle."
)]
pub enum RenderOp<'a> {
    Draw(RasterDraw<'a>),
    Clear(RectClear),
}

pub(super) fn footprint(size: [u32; 2], stride: u32) -> io::Result<u32> {
    plane_bytes(size, stride, 4)
}

pub(super) fn plane_bytes(size: [u32; 2], stride: u32, cpp: u32) -> io::Result<u32> {
    if size.iter().any(|n| !(1..=16384).contains(n))
        || !stride.is_multiple_of(64)
        || stride < size[0] * cpp
    {
        return Err(invalid("invalid linear attachment size or pitch"));
    }
    stride
        .checked_mul(size[1])
        .ok_or_else(|| invalid("attachment byte size overflow"))
}

impl DepthStencil<'_> {
    pub(super) fn fits(self, size: [u32; 2]) -> io::Result<bool> {
        let layout = self.buffer.storage_layout();
        if self.format != crate::DepthFormat::D24S8
            && (!self.format.takes(layout) || self.clear_stencil != 0 && !self.format.has_stencil())
        {
            return Ok(false);
        }
        Ok(self.offset.is_multiple_of(64)
            && (self.offset == 0 || layout == crate::StorageLayout::Linear)
            && u64::from(self.offset) + u64::from(self.bytes(size)?) <= self.buffer.size())
    }

    /// What one plane takes.
    fn bytes(self, size: [u32; 2]) -> io::Result<u32> {
        let texel = self.format.bytes();
        let rows = plane_bytes(size, self.stride, texel)?;
        if !self.buffer.storage_layout().is_afbc() {
            return Ok(rows);
        }
        let all = g31_bifrost::afbc_tiled_layout(size, texel).map_err(io::Error::other)?;
        Ok(all.total_bytes)
    }

    pub(super) fn disjoint_from_color(
        self,
        dst: ColorAttachment<'_>,
        color_offset: u32,
    ) -> io::Result<bool> {
        if self.buffer.handle() != dst.buffer.handle() && !self.buffer.shares_image(dst.buffer) {
            return Ok(true);
        }
        // Suballocated color and depth in one linear BO (e.g. VMA) are valid
        // when their byte ranges are strictly disjoint.
        if dst.buffer.storage_layout() != crate::StorageLayout::Linear
            || self.buffer.storage_layout() != crate::StorageLayout::Linear
        {
            return Ok(false);
        }
        let c_start = u64::from(color_offset);
        let c_end = c_start
            + u64::from(plane_bytes(
                dst.size,
                dst.stride,
                dst.buffer.target_format().bytes_per_pixel(),
            )?);
        let d_start = u64::from(self.offset);
        let d_end = d_start + u64::from(plane_bytes(dst.size, self.stride, self.format.bytes())?);
        Ok(c_end <= d_start || d_end <= c_start)
    }
}

impl<'a> ColorAttachment<'a> {
    /// An image with eight bits for each channel. Its buffer can have other images
    /// as well, and knows the format of the last one only.
    pub fn of_bytes(buffer: &'a Buffer, size: [u32; 2], stride: u32, bgra: bool) -> Self {
        buffer.set_target_format(crate::TargetFormat::Rgba8);
        Self {
            buffer,
            size,
            stride,
            bgra,
        }
    }
}

impl ColorAttachment<'_> {
    pub(super) fn validate(self, device: &Device, offset: u32) -> io::Result<()> {
        let texel = self.buffer.target_format().bytes_per_pixel();
        self.validate_texels(device, offset, texel)
    }
    /// Width, and the rows that the image has memory for: whole tiles if it has some.
    pub(super) fn stored(self) -> [u32; 2] {
        let [width, height] = self.size;
        match self.buffer.storage_layout() {
            crate::StorageLayout::UTiled => [width, height.next_multiple_of(16)],
            _ => [width, height],
        }
    }

    /// As `validate` for an image with texels of this size. The buffer knows
    /// the format of only one of its images.
    pub(super) fn validate_texels(
        self,
        device: &Device,
        offset: u32,
        texel: u32,
    ) -> io::Result<()> {
        let bytes = plane_bytes(self.stored(), self.stride, texel)?;
        if self.buffer.file_id() != device.id()
            || self.buffer.is_heap()
            || !offset.is_multiple_of(64)
            || self.buffer.size() < u64::from(offset) + u64::from(bytes)
        {
            return Err(invalid("invalid linear render target"));
        }
        Ok(())
    }

    /// Make a texture view of rendered storage. No CPU readback, pixel
    /// conversion or texel upload. Invoke the next draw with the producer's
    /// completion fence as an input on the same device.
    pub fn sample(&self, device: &Device, sampler: Sampler) -> io::Result<SampledImage> {
        self.sample_at(device, 0, sampler)
    }
    pub fn sample_at(
        &self,
        device: &Device,
        offset: u32,
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        let format = if self.bgra { *b"AR24" } else { *b"AB24" };
        self.sample_at_format(device, offset, format, sampler)
    }
    pub fn sample_at_format(
        &self,
        device: &Device,
        offset: u32,
        format: [u8; 4],
        sampler: Sampler,
    ) -> io::Result<SampledImage> {
        self.validate(device, offset)?;
        device.sample_linear_with_sampler(
            self.buffer,
            offset,
            self.size,
            self.stride,
            u32::from_le_bytes(format),
            sampler,
        )
    }

    // Includes the temporary copy of an aliased blit source. The owner
    // can already hold the destination's exclusive lease during this read.
    pub fn load_view(&self, device: &Device, offset: u32) -> io::Result<SampledImage> {
        self.load_view_target_format(device, offset, self.buffer.target_format())
    }
    /// As `load_view` for a four-byte plane, but every byte is read as it is
    /// stored: an sRGB plane is not decoded.
    fn stored_view(&self, device: &Device, offset: u32) -> io::Result<SampledImage> {
        self.load_view_target_format(device, offset, crate::TargetFormat::Rgba8)
    }
    pub(super) fn load_view_target_format(
        &self,
        device: &Device,
        offset: u32,
        format: crate::TargetFormat,
    ) -> io::Result<SampledImage> {
        let fourcc = super::raster::target_fourcc(format, self.bgra);
        self.validate_texels(device, offset, format.bytes_per_pixel())?;
        let mut view = device.sample_linear_with_sampler(
            self.buffer,
            offset,
            self.size,
            self.stride,
            u32::from_le_bytes(fourcc),
            Sampler::NEAREST,
        )?;
        view.attachment_load = true;
        Ok(view)
    }
}

impl RectClear {
    /// How the color gets into the channels of `mask` in one of the targets.
    pub(super) fn blend(&self, slot: usize, mask: u8) -> BlendMode {
        if mask == 15 || self.raw >> slot & 1 == 0 {
            BlendMode::Replace
        } else {
            BlendMode::Arithmetic(Arithmetic::REPLACE)
        }
    }
    pub fn state(self, zs: bool) -> io::Result<RasterState> {
        if self.color_mask > 15
            || self.scissor.is_some_and(|r| r[2] < 0 || r[3] < 0)
            || self.depth.is_some_and(|d| !(0.0..=1.0).contains(&d))
            || !zs && (self.depth.is_some() || self.stencil.is_some())
        {
            return Err(invalid("invalid masked clear or missing depth attachment"));
        }
        // Clear ignores the current user depth test, stencil test, blend
        // and viewport. The clear mask and scissor still apply.
        Ok(RasterState {
            scissor: self.scissor,
            blend: self.blend(0, self.color_mask),
            color_mask: self.color_mask,
            depth_range: self.depth.map_or([0., 1.], |d| [d, d]),
            depth: self.depth.map(|_| DepthTest {
                compare: Compare::Always,
                write: true,
            }),
            stencil: self.stencil.map(|(value, mask)| StencilTest {
                compare: Compare::Always,
                reference: value,
                write_mask: mask,
                compare_mask: 255,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
                pass: StencilOp::Replace,
            }),
            ..Default::default()
        })
    }
}

pub(super) fn clear_shader() -> io::Result<&'static Program> {
    static CLEAR: OnceLock<Program> = OnceLock::new();
    if let Some(p) = CLEAR.get() {
        return Ok(p);
    }
    let vs=super::compile_shader(ShaderStage::Vertex,
        "#version 300 es\nlayout(location=0) in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}"
    ).map_err(io::Error::other)?;
    let fs=super::compile_shader(ShaderStage::Fragment,
        "#version 300 es\nprecision highp float;uniform vec4 fill;out vec4 result;void main(){result=fill;}"
    ).map_err(io::Error::other)?;
    let program = super::link(&vs, &fs).map_err(io::Error::other)?;
    Ok(CLEAR.get_or_init(|| program))
}

/// Shaders that write a constant to the output `color`, and
pub(super) const CLEAR_VERTEX: &str = "#version 300 es
layout(location = 0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
pub(super) const CLEAR_FRAGMENT: &str = "#version 300 es
precision highp float;
uniform vec4 fill;
out vec4 color;
void main() { color = fill; }";
/// shaders that write a texture to it.
pub(super) const COPY_VERTEX: &str = "#version 300 es
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 coords;
out vec2 uv;
void main() { uv = coords; gl_Position = vec4(position, 0.0, 1.0); }";
pub(super) const COPY_FRAGMENT: &str = "#version 300 es
precision highp float;
in vec2 uv;
uniform highp sampler2D source;
out vec4 color;
void main() { color = texture(source, uv); }";

/// A program that brings what an image has into one of the targets, for formats
/// that need all 32 bits of the registers.
pub(super) fn raw_copy(slot: usize, class: crate::TexelClass) -> io::Result<&'static Program> {
    use crate::TexelClass::{Float, Sint, Uint};
    static PROGRAMS: [[OnceLock<Program>; 8]; 3] = [const { [const { OnceLock::new() }; 8] }; 3];
    let (number, kind, vector) = match class {
        Float => (0, "", "vec4"),
        Sint => (1, "i", "ivec4"),
        Uint => (2, "u", "uvec4"),
    };
    let cell = &PROGRAMS[number][slot];
    if let Some(program) = cell.get() {
        return Ok(program);
    }
    let source = format!(
        "#version 300 es
        precision highp float;
        precision highp int;
        uniform highp {kind}sampler2D source;
        out highp {vector} color;
        void main() {{ color = texelFetch(source, ivec2(gl_FragCoord.xy), 0); }}"
    );
    let compile = g31_compiler::graphics::compile_general_shader;
    let mut vertex = compile(ShaderStage::Vertex, CLEAR_VERTEX).map_err(io::Error::other)?;
    let mut fragment = compile(ShaderStage::Fragment, &source).map_err(io::Error::other)?;
    fragment.require_fp32_blend();
    vertex.enable_fast_opt();
    fragment.enable_fast_opt();
    let targets = [("color", slot as u32)];
    let program = g31_compiler::graphics::link_with_targets(&vertex, &fragment, 0, &targets)
        .map_err(io::Error::other)?;
    Ok(cell.get_or_init(|| program))
}

pub(super) fn clear_uv_shader() -> io::Result<&'static Program> {
    static CLEAR_UV: OnceLock<Program> = OnceLock::new();
    if let Some(p) = CLEAR_UV.get() {
        return Ok(p);
    }
    let mut vs = g31_compiler::graphics::compile_general_shader(ShaderStage::Vertex, CLEAR_VERTEX)
        .map_err(io::Error::other)?;
    let mut fs =
        g31_compiler::graphics::compile_general_shader(ShaderStage::Fragment, CLEAR_FRAGMENT)
            .map_err(io::Error::other)?;
    if !super::batch::strict_audit() {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let program = super::link(&vs, &fs).map_err(io::Error::other)?;
    Ok(CLEAR_UV.get_or_init(|| program))
}

fn copy_shader() -> io::Result<&'static Program> {
    static COPY: OnceLock<Program> = OnceLock::new();
    if let Some(p) = COPY.get() {
        return Ok(p);
    }
    let program = super::sampled::program()?;
    Ok(COPY.get_or_init(|| program))
}

pub(super) fn copy_uv_shader() -> io::Result<&'static Program> {
    static COPY_UV: OnceLock<Program> = OnceLock::new();
    if let Some(p) = COPY_UV.get() {
        return Ok(p);
    }
    let mut vs =
        g31_compiler::graphics::compile_uv_vertex(COPY_VERTEX).map_err(io::Error::other)?;
    let mut fs = g31_compiler::graphics::compile_sampled_fragment(COPY_FRAGMENT)
        .map_err(io::Error::other)?;
    if !super::batch::strict_audit() {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let program = super::link(&vs, &fs).map_err(io::Error::other)?;
    Ok(COPY_UV.get_or_init(|| program))
}

pub(super) fn restore_shader() -> io::Result<&'static Program> {
    static RESTORE: OnceLock<Program> = OnceLock::new();
    if let Some(p) = RESTORE.get() {
        return Ok(p);
    }
    let program = g31_compiler::graphics::depth_restore().map_err(io::Error::other)?;
    Ok(RESTORE.get_or_init(|| program))
}

pub(super) fn restore_uv_shader() -> io::Result<&'static Program> {
    static RESTORE_UV: OnceLock<Program> = OnceLock::new();
    if let Some(p) = RESTORE_UV.get() {
        return Ok(p);
    }
    let program = g31_compiler::graphics::depth_restore_uv().map_err(io::Error::other)?;
    Ok(RESTORE_UV.get_or_init(|| program))
}

fn depth_only_restore_shader() -> io::Result<&'static Program> {
    static RESTORE_DEPTH: OnceLock<Program> = OnceLock::new();
    if let Some(p) = RESTORE_DEPTH.get() {
        return Ok(p);
    }
    let program = g31_compiler::graphics::depth_only_restore().map_err(io::Error::other)?;
    Ok(RESTORE_DEPTH.get_or_init(|| program))
}

pub(super) fn depth_only_restore_uv_shader() -> io::Result<&'static Program> {
    static RESTORE_DEPTH_UV: OnceLock<Program> = OnceLock::new();
    if let Some(p) = RESTORE_DEPTH_UV.get() {
        return Ok(p);
    }
    let program = g31_compiler::graphics::depth_only_restore_uv().map_err(io::Error::other)?;
    Ok(RESTORE_DEPTH_UV.get_or_init(|| program))
}

pub(super) fn quad<'a>(
    dst: ColorAttachment<'_>,
    initial: ClearColor,
    program: &'a Program,
    uniforms: &'a [f32],
    texture: Option<&'a SampledImage>,
    state: RasterState,
) -> [RasterDraw<'a>; 2] {
    super::sampled::quad(program).map(|base| RasterDraw {
        extra: None,
        occlusion: None,
        draw: BatchDraw {
            program,
            uniforms,
            triangle: Triangle {
                size: dst.size,
                stride: dst.stride,
                clear: initial,
                points: base.triangle.points,
                color: [0; 4],
            },
        },
        state,
        texture,
    })
}

impl RenderOp<'_> {
    fn triangles(&self, depth: bool) -> io::Result<usize> {
        Ok(match self {
            RenderOp::Draw(r) => {
                if !super::raster::pair::matches_views(
                    r.draw.program,
                    r.texture.map_or(0, |image| image.view_count()),
                ) {
                    return Err(invalid("incompatible texture pair"));
                }
                super::batch::vertex_bindings(r.draw.program, &r.state)?;
                if r.draw.program.output_mask() & !1 != 0 {
                    return Err(invalid("multiple shader outputs require MRT routing"));
                }
                r.state
                    .validate_raster(r.draw.triangle.size, depth)
                    .map_err(|_| invalid("invalid raster state"))?;
                super::batch::blends::validate(
                    r.draw.program,
                    &super::batch::blends::single(&r.state),
                    1,
                )?;
                1
            }
            RenderOp::Clear(c) => {
                c.state(depth)?;
                2
            }
        })
    }
}

fn pass_count(ops: &[RenderOp<'_>], seed: bool, depth: bool) -> io::Result<usize> {
    let mut n = if seed { 2 } else { 0 };
    for op in ops {
        n += op.triangles(depth)?;
        if n > MAX_BATCH_DRAWS {
            return Err(invalid(
                "pass exceeds triangle limit including seed and clear primitives",
            ));
        }
    }
    Ok(n)
}

fn color_layout(size: [u32; 2]) -> io::Result<(u32, u32)> {
    color_layout_bpp(size, 4)
}

fn color_layout_bpp(size: [u32; 2], cpp: u32) -> io::Result<(u32, u32)> {
    let pitch = size[0]
        .checked_mul(cpp)
        .and_then(|n| n.checked_next_multiple_of(64))
        .ok_or_else(|| invalid("invalid color extent"))?;
    Ok((plane_bytes(size, pitch, cpp)?, pitch))
}

impl Device {
    /// Allocate a renderable, naturally pitched RGBA8 or BGRA8 plane.
    pub fn allocate_color(&self, size: [u32; 2]) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout(size)?;
        Ok((self.allocate(bytes, MemoryKind::Data)?, stride))
    }

    /// Allocate a renderable plane using the exact byte stride for `format`.
    pub fn allocate_color_format(
        &self,
        size: [u32; 2],
        format: crate::TargetFormat,
    ) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout_bpp(size, format.bytes_per_pixel())?;
        let buffer = self.allocate(bytes, MemoryKind::Data)?;
        buffer.set_target_format(format);
        Ok((buffer, stride))
    }

    /// Allocate rows for texels of so many bytes, with a plane for each of `samples`.
    pub fn allocate_rows(
        &self,
        size: [u32; 2],
        texel: u32,
        samples: u32,
    ) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout_bpp(size, texel)?;
        let bytes = bytes
            .checked_mul(samples.max(1))
            .ok_or_else(|| invalid("an image exceeds the GPU address space"))?;
        Ok((self.allocate(bytes, MemoryKind::Data)?, stride))
    }

    /// The color of passes that have no image for one, such as those for
    /// shadows. The tiles need a place for it. Nobody stores it, and it takes
    /// no memory.
    pub fn allocate_unseen_color(&self, size: [u32; 2], samples: u32) -> io::Result<(Buffer, u32)> {
        // The audited way describes a whole pass once more, and stores it.
        if cfg!(any(test, debug_assertions)) || super::batch::strict_audit() {
            return self.allocate_rows(size, 4, samples);
        }
        let (bytes, stride) = color_layout(size)?;
        let bytes = bytes
            .checked_mul(samples.max(1))
            .ok_or_else(|| invalid("an image exceeds the GPU address space"))?;
        Ok((self.allocate(bytes, MemoryKind::Unseen)?, stride))
    }

    /// Allocate a private single-sample 32-bit plane backed by Bifrost v7 AFBC Tiled storage.
    pub fn allocate_color_afbc(&self, size: [u32; 2], ytr: bool) -> io::Result<(Buffer, u32)> {
        if !self.info().has_afbc() {
            return Err(crate::unsupported("GPU does not support AFBC"));
        }
        let (_, stride) = color_layout(size)?;
        let afbc = g31_bifrost::afbc_tiled_layout(size, 4).map_err(io::Error::other)?;
        let buffer = self.allocate(afbc.total_bytes, MemoryKind::Data)?;
        buffer.set_storage_layout(if ytr {
            crate::StorageLayout::AfbcColor
        } else {
            crate::StorageLayout::AfbcDepth
        });
        Ok((buffer, stride))
    }

    /// Reserve the physical backing against the GL share group's texture
    /// budget before allocation. The charge follows the BO through retirement.
    pub fn allocate_texture_color(
        &self,
        size: [u32; 2],
        budget: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
    ) -> io::Result<(Buffer, u32)> {
        let format = crate::TargetFormat::Rgba8;
        self.allocate_texture_color_format(size, format, budget, limit, Contents::Zero)
    }

    /// Reserve texture-budgeted backing for a renderable target format at its
    /// native bytes per pixel (`R8`: 1, `RG8`: 2, `RGBA8`/`SRGB8_ALPHA8`: 4, `RGBA16F`: 8).
    pub fn allocate_texture_color_format(
        &self,
        size: [u32; 2],
        format: crate::TargetFormat,
        budget: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
        contents: Contents,
    ) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout_bpp(size, format.bytes_per_pixel())?;
        let charge = crate::TextureCharge::reserve(budget, limit, bytes, self.info().page_size)?;
        let mut buffer = match contents {
            Contents::Zero => self.allocate(bytes, MemoryKind::Data)?,
            Contents::Any => self.allocate_unzeroed(bytes)?,
        };
        buffer.set_target_format(format);
        buffer.charge_texture(&charge, None)?;
        Ok((buffer, stride))
    }

    /// Reserve texture-budgeted backing for a complete linear mip pyramid
    /// (`0..levels`) inside a single BO so FBO rendering, in-place GPU
    /// mipmap generation, and multi-level `sample_mips` share one allocation.
    pub fn allocate_texture_mip_chain(
        &self,
        size: [u32; 2],
        levels: usize,
        format: crate::TargetFormat,
        budget: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
    ) -> io::Result<(Buffer, Vec<crate::LinearMip>)> {
        if !(1..=g31_bifrost::texture::MAX_MIPS).contains(&levels) || size.contains(&0) {
            return Err(invalid("invalid mip pyramid dimensions"));
        }
        let cpp = format.bytes_per_pixel();
        let mut cursor = 0u32;
        let mut mips = Vec::with_capacity(levels);
        for i in 0..levels {
            let mw = (size[0] >> i).max(1);
            let mh = (size[1] >> i).max(1);
            let (plane_bytes, stride) = color_layout_bpp([mw, mh], cpp)?;
            let offset = cursor
                .checked_next_multiple_of(64)
                .ok_or_else(|| invalid("mip pyramid offset overflow"))?;
            cursor = offset
                .checked_add(plane_bytes)
                .ok_or_else(|| invalid("mip pyramid size overflow"))?;
            mips.push(crate::LinearMip {
                offset,
                row_pitch: stride,
            });
        }
        let charge = crate::TextureCharge::reserve(budget, limit, cursor, self.info().page_size)?;
        let mut buffer = self.allocate(cursor, MemoryKind::Data)?;
        buffer.set_target_format(format);
        buffer.charge_texture(&charge, None)?;
        Ok((buffer, mips))
    }

    /// Allocate a texture-budgeted private RGBA8 render target in AFBC Tiled layout.
    pub fn allocate_texture_color_afbc(
        &self,
        size: [u32; 2],
        budget: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
    ) -> io::Result<(Buffer, u32)> {
        if !self.info().has_afbc() {
            return Err(crate::unsupported("GPU does not support AFBC"));
        }
        let (_, stride) = color_layout(size)?;
        let afbc = g31_bifrost::afbc_tiled_layout(size, 4).map_err(io::Error::other)?;
        let charge =
            crate::TextureCharge::reserve(budget, limit, afbc.total_bytes, self.info().page_size)?;
        let mut buffer = self.allocate(afbc.total_bytes, MemoryKind::Data)?;
        buffer.set_storage_layout(crate::StorageLayout::AfbcColor);
        buffer.charge_texture(&charge, None)?;
        Ok((buffer, stride))
    }

    /// Decode an AFBC (or tiled) color attachment into a fresh linear BO via
    /// the GPU's hardware AFBC texture sampler for lossless CPU readback.
    pub fn linearize_plane(
        &self,
        src: ColorAttachment<'_>,
        offset: u32,
    ) -> io::Result<(Buffer, u32)> {
        let view = src.stored_view(self, offset)?;
        let (buffer, stride) = self.allocate_color(src.size)?;
        let dst = ColorAttachment {
            buffer: &buffer,
            size: src.size,
            stride,
            bgra: src.bgra,
        };
        let copy = quad(
            dst,
            ClearColor::default(),
            copy_shader()?,
            &[],
            Some(&view),
            RasterState::default(),
        );
        let fence = self.draw_raster_batch(&copy, &buffer, src.bgra, None, &[])?;
        fence.wait(std::time::Duration::from_secs(5))?;
        Ok((buffer, stride))
    }

    /// Decode only a clipped sub-rectangle `[x, y, w, h]` of an AFBC (or tiled)
    /// color attachment into a pooled scratch linear BO and return the linear
    /// bytes plus row stride. Uses `self`'s `BatchPool` and reuses a persistent
    /// scratch BO to eliminate full-frame decode and per-readback BO churn.
    pub fn linearize_rect(
        &self,
        src: ColorAttachment<'_>,
        offset: u32,
        rect: [u32; 4],
    ) -> io::Result<(Vec<u8>, u32)> {
        let [rx, ry, rw, rh] = rect;
        if rw == 0
            || rh == 0
            || rx.checked_add(rw).is_none_or(|e| e > src.size[0])
            || ry.checked_add(rh).is_none_or(|e| e > src.size[1])
        {
            return Err(invalid("invalid linearize_rect sub-rectangle"));
        }
        let view = src.stored_view(self, offset)?;
        let dst_size = [rw, rh];
        let (bytes, stride) = color_layout(dst_size)?;
        let scratch_kind = if self.info().drm_version[1] >= 6 {
            MemoryKind::Cached
        } else {
            MemoryKind::Data
        };
        let cached = self
            .0
            .linear_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let buffer = match cached {
            Some(bo) if bo.size() >= u64::from(bytes) => bo,
            _ => self.allocate(bytes, scratch_kind)?,
        };
        let program = copy_uv_shader()?;
        let w = src.size[0] as f32;
        let h = src.size[1] as f32;
        let u0 = rx as f32 / w;
        let u1 = (rx + rw) as f32 / w;
        let v0 = ry as f32 / h;
        let v1 = (ry + rh) as f32 / h;
        let tri_points = [
            [[-1., -1.], [1., -1.], [-1., 1.]],
            [[1., -1.], [1., 1.], [-1., 1.]],
        ];
        let tri_uvs = [
            [[u0, v0], [u1, v0], [u0, v1]],
            [[u1, v0], [u1, v1], [u0, v1]],
        ];
        let draws = [0, 1].map(|i| RasterDraw {
            extra: None,
            occlusion: None,
            draw: BatchDraw {
                program,
                uniforms: &[],
                triangle: Triangle {
                    size: dst_size,
                    stride,
                    clear: ClearColor::default(),
                    points: tri_points[i],
                    color: [0; 4],
                },
            },
            state: RasterState {
                uv: Some(tri_uvs[i]),
                ..Default::default()
            },
            texture: Some(&view),
        });
        let fence = self
            .linear_device()
            .draw_raster_batch(&draws, &buffer, src.bgra, None, &[])?;
        fence.wait(std::time::Duration::from_secs(5))?;
        let mut out = vec![0u8; bytes as usize];
        buffer.read(0, &mut out)?;
        const MAX_SCRATCH_BYTES: u64 = 16 << 20;
        if buffer.size() <= MAX_SCRATCH_BYTES {
            let mut slot = self
                .0
                .linear_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|b| buffer.size() > b.size()) {
                *slot = Some(buffer);
            }
        }
        Ok((out, stride))
    }

    /// Copy a currently readable, single-sample texture to a new private
    /// color plane before a partial upload. The source is sampled as `format`
    /// and the target stores the result in its own format. This is an external
    /// sample: a timeout must not let another context overwrite the source.
    pub fn snapshot_color(
        &self,
        src: ColorAttachment<'_>,
        offset: u32,
        format: [u8; 4],
        dst: ColorAttachment<'_>,
    ) -> io::Result<Fence> {
        src.validate(self, offset)?;
        dst.validate(self, 0)?;
        if src.size != dst.size
            || src.buffer.shares_image(dst.buffer)
            || src.buffer.handle() == dst.buffer.handle()
        {
            return Err(invalid("texture snapshot needs a distinct matching plane"));
        }
        // Bridge descriptor construction to the batch's own read lease.
        let _read = src.buffer.image_read()?;
        let view = src.sample_at_format(self, offset, format, Sampler::NEAREST)?;
        let copy = quad(
            dst,
            ClearColor::default(),
            copy_shader()?,
            &[],
            Some(&view),
            RasterState::default(),
        );
        self.draw_raster_batch(&copy, dst.buffer, dst.bgra, None, &[])
    }

    /// Submit a complete linear-color pass. The destination's dimensions
    /// and pitch are authoritative. Depth is initialized from DepthStencil
    /// on entry, and remains live through all operations in this pass.
    /// Only color has a cross-pass load operation here.
    pub fn render_pass(
        &self,
        dst: ColorAttachment<'_>,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_at(dst, 0, load, ops, depth, inputs)
    }
    /// As render_pass, but the color plane starts at an aligned byte
    /// offset. Keep uses exactly this range for both the initial source
    /// read and the final write. Depth/stencil storage is independent.
    pub fn render_pass_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_at_chained(dst, offset, load, ops, depth, inputs, &[], &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_pass_at_chained(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.issue_pass_chained(
            dst,
            offset,
            load,
            ops,
            depth,
            inputs,
            None,
            SampleMode::Single,
            Work::Ordinary,
            fs_waits,
            owned_writes,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "A direct GPU vertex stream adds a write reservation to the existing render pass"
    )]
    pub(super) fn render_pass_inner(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<super::vertices::External<'_>>,
        mode: SampleMode,
    ) -> io::Result<Fence> {
        self.issue_pass(
            dst,
            offset,
            load,
            ops,
            depth,
            inputs,
            external,
            mode,
            Work::Ordinary,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Pass kind selects the additional fragment-work proof"
    )]
    pub(super) fn issue_pass(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<super::vertices::External<'_>>,
        mode: SampleMode,
        work: Work,
    ) -> io::Result<Fence> {
        self.issue_pass_chained(
            dst,
            offset,
            load,
            ops,
            depth,
            inputs,
            external,
            mode,
            work,
            &[],
            &[],
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Pass kind selects the additional fragment-work proof"
    )]
    pub(super) fn issue_pass_chained(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<super::vertices::External<'_>>,
        mode: SampleMode,
        work: Work,
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.issue_pass_opts(
            dst,
            offset,
            load,
            ops,
            depth,
            inputs,
            external,
            mode,
            work,
            fs_waits,
            owned_writes,
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Pass kind and ZS writeback flag extend the chained render pass"
    )]
    fn issue_pass_opts(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<super::vertices::External<'_>>,
        mode: SampleMode,
        work: Work,
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
        store_zs: bool,
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || !(0.0..=1.0).contains(&d.clear_depth)
                || !d.fits(dst.size)?
                || !d.disjoint_from_color(dst, offset)?)
        {
            return Err(invalid("invalid depth pass attachment"));
        }
        let count = pass_count(ops, !matches!(load, ColorLoad::Clear(_)), depth.is_some())?;
        let initial = match load {
            ColorLoad::Clear(c) => c,
            _ => ClearColor::default(),
        };
        if count == 0
            && depth.is_none()
            && offset == 0
            && external.is_none()
            && mode == SampleMode::Single
            && fs_waits.is_empty()
            && dst.buffer.storage_layout() == crate::StorageLayout::Linear
            && dst.buffer.target_format() == crate::TargetFormat::Rgba8
        {
            let mut bytes = initial.to_unorm();
            if dst.bgra {
                bytes.swap(0, 2);
            }
            return self.clear_rgba8(dst.buffer, dst.size, dst.stride, bytes, inputs);
        }
        let mut colors = Vec::new();
        colors
            .try_reserve_exact(ops.len())
            .map_err(io::Error::other)?;
        for op in ops {
            colors.push(match op {
                RenderOp::Draw(r) => {
                    r.check_query(self)?;
                    if r.draw.triangle.size != dst.size || r.draw.triangle.stride != dst.stride {
                        return Err(invalid("draw extent differs from its pass"));
                    }
                    [0.; 4]
                }
                RenderOp::Clear(c) => c.color.to_floats(),
            });
        }
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(count.max(2))
            .map_err(io::Error::other)?;
        let copied;
        let wait;
        let texture;
        let dependencies = match load {
            ColorLoad::Clear(_) => inputs,
            ColorLoad::From(src) | ColorLoad::FromAt(src, _) => {
                let src_offset = if let ColorLoad::FromAt(_, at) = load {
                    at
                } else {
                    0
                };
                src.validate(self, src_offset)?;
                if src.size != dst.size
                    || src.buffer.handle() == dst.buffer.handle()
                    || depth.is_some_and(|d| d.buffer.handle() == src.buffer.handle())
                {
                    return Err(invalid("invalid color load source or feedback"));
                }
                texture = src.load_view(self, src_offset)?;
                draws.extend(quad(
                    dst,
                    initial,
                    copy_shader()?,
                    &[],
                    Some(&texture),
                    RasterState::default(),
                ));
                inputs
            }
            ColorLoad::Keep => {
                if mode == SampleMode::Single && !super::batch::strict_audit() {
                    // On Mali-G31 TBDR, each 16x16 tile finishes executing the
                    // 1:1 NEAREST preload quad before writing that tile back to
                    // its fixed Linear, U-tiled, or AFBC-Tiled slot in DRAM.
                    texture = dst.load_view(self, offset)?;
                    draws.extend(quad(
                        dst,
                        initial,
                        copy_shader()?,
                        &[],
                        Some(&texture),
                        RasterState::default(),
                    ));
                    inputs
                } else {
                    // The destination is read only by the snapshot pass, then
                    // written only by the final pass. Its last writer is an
                    // explicit predecessor of the sample, even across JM slots.
                    let previous = dst.load_view(self, offset)?;
                    let (buffer, stride) = if dst.buffer.is_afbc() {
                        self.allocate_color_afbc(dst.size, dst.buffer.storage_layout().ytr())?
                    } else {
                        let (b, s) =
                            self.allocate_color_format(dst.size, dst.buffer.target_format())?;
                        b.set_storage_layout(dst.buffer.storage_layout());
                        (b, s)
                    };
                    let scratch = ColorAttachment {
                        buffer: &buffer,
                        size: dst.size,
                        stride,
                        bgra: false,
                    };
                    let copy = copy_shader()?;
                    let seed = quad(
                        scratch,
                        ClearColor::default(),
                        copy,
                        &[],
                        Some(&previous),
                        RasterState::default(),
                    );
                    texture = scratch.load_view(self, 0)?;
                    let mut copy_inputs: Vec<&Fence> =
                        Vec::with_capacity(inputs.len() + fs_waits.len());
                    copy_inputs.extend_from_slice(inputs);
                    copy_inputs.extend_from_slice(fs_waits);
                    copied = self.draw_raster_batch(&seed, &buffer, false, None, &copy_inputs)?;
                    draws.extend(quad(
                        dst,
                        initial,
                        copy,
                        &[],
                        Some(&texture),
                        RasterState::default(),
                    ));
                    wait = [&copied];
                    &wait[..]
                }
            }
        };
        let mut forward =
            super::batch::forward::Policy::new(self.1.forward_pixels && external.is_none());
        forward.bound_work = !matches!(work, Work::Ordinary);
        if let Work::Bands(budget) = work {
            forward.bands = Some(budget);
        }
        forward.clip_budget = forward.bound_work && self.1.clip_budget;
        forward.corner_budget = forward.clip_budget && self.1.corner_budget;
        for (op, color) in ops.iter().zip(&colors) {
            match op {
                RenderOp::Draw(d) => {
                    let mut record = *d;
                    record.draw.triangle.clear = initial;
                    draws.push(record);
                }
                RenderOp::Clear(c) => {
                    forward.clear_pair(draws.len())?;
                    draws.extend(quad(
                        dst,
                        initial,
                        clear_shader()?,
                        color,
                        None,
                        c.state(depth.is_some())?,
                    ));
                }
            }
        }
        if draws.is_empty() {
            // Depth initialization and reserved clear-only submissions need
            // a full frame. Only the native attachment clear writes color.
            draws.extend(quad(
                dst,
                initial,
                clear_shader()?,
                &[0.; 4],
                None,
                RasterState {
                    color_mask: 0,
                    ..Default::default()
                },
            ));
        }
        let pass_fs_waits: &[&Fence] = if matches!(load, ColorLoad::Keep)
            && (mode != SampleMode::Single || super::batch::strict_audit())
        {
            &[]
        } else {
            fs_waits
        };
        self.submit_raster_at_opts(
            &draws,
            dst.buffer,
            offset,
            dst.bgra,
            depth,
            dependencies,
            external,
            mode,
            None,
            forward,
            pass_fs_waits,
            owned_writes,
            store_zs,
        )
        .map(|batch| batch.finish)
    }
}

impl Device {
    /// Continue a pass with the previous depth plane. The caller
    /// must supply the previous writer as a fence or have waited for it.
    /// Color is controlled independently by load. Old Z and S override
    /// DepthStencil's initial values. Use RectClear for selective updates.
    ///
    /// The D16 path snapshots the exact plane on JS1 and restores Z16 with
    /// a late depth write. Packed D24S8 restores both aspects together.
    pub fn render_pass_keep_depth(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: DepthStencil<'_>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_keep_depth_chained(dst, offset, load, ops, depth, inputs, &[], &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_pass_keep_depth_chained(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: DepthStencil<'_>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        if depth.format != crate::DepthFormat::D24S8 {
            let quads = 2 * depths::loads(depth.format);
            if !depth.disjoint_from_color(dst, offset)?
                || pass_count(ops, !matches!(load, ColorLoad::Clear(_)), true)?
                    > MAX_BATCH_DRAWS - quads
            {
                return Err(invalid(
                    "overlapping depth or insufficient restore job space",
                ));
            }
            let mut restored = Vec::new();
            restored
                .try_reserve_exact(ops.len() + quads)
                .map_err(io::Error::other)?;
            let waits = [inputs, fs_waits].concat();
            let (loads, ready) = depths::restore(self, depth, dst.size, &waits)?;
            for load in &loads {
                let clear = ClearColor::default();
                let image = Some(&load.image);
                let draws = quad(dst, clear, load.program, &[], image, load.state);
                restored.extend(draws.map(RenderOp::Draw));
            }
            restored.extend_from_slice(ops);
            return self.render_pass_at_chained(
                dst,
                offset,
                load,
                &restored,
                Some(depth),
                &[&ready],
                &[],
                owned_writes,
            );
        }
        let raw = ColorAttachment {
            buffer: depth.buffer,
            size: dst.size,
            stride: depth.stride,
            bgra: false,
        };
        raw.validate(self, depth.offset)?;
        if !depth.disjoint_from_color(dst, offset)?
            || pass_count(ops, !matches!(load, ColorLoad::Clear(_)), true)? > MAX_BATCH_DRAWS - 2
        {
            return Err(invalid(
                "overlapping depth or insufficient restore job space",
            ));
        }
        let shader = restore_shader()?;
        if !super::batch::strict_audit() {
            let mut reads_depth = false;
            let mut writes_zs = false;
            let mut reads_stencil = false;
            for op in ops {
                match op {
                    RenderOp::Clear(c) => {
                        if c.depth.is_some() || c.stencil.is_some_and(|(_, m)| m != 0) {
                            writes_zs = true;
                        }
                    }
                    RenderOp::Draw(d) => {
                        if d.draw.program.restores_depth() {
                            writes_zs = true;
                        }
                        if let Some(dt) = d.state.depth {
                            if dt.compare != Compare::Always {
                                reads_depth = true;
                            }
                            if dt.write {
                                writes_zs = true;
                            }
                        }
                        if let Some(st) = d.state.stencil {
                            reads_stencil = true;
                            if st.write_mask != 0 {
                                writes_zs = true;
                            }
                        }
                        if let Some(st) = d.state.stencil_back {
                            reads_stencil = true;
                            if st.write_mask != 0 {
                                writes_zs = true;
                            }
                        }
                    }
                }
            }
            if !reads_depth && !writes_zs && !reads_stencil {
                return self.render_pass_at_chained(
                    dst,
                    offset,
                    load,
                    ops,
                    None,
                    inputs,
                    fs_waits,
                    owned_writes,
                );
            }
            let depth_only = !writes_zs && !reads_stencil;
            let restore_prog = if depth_only {
                depth_only_restore_shader()?
            } else {
                shader
            };
            let restore_state = if depth_only {
                RasterState::depth_only_restore()
            } else {
                RasterState::depth_restore()
            };
            let snapshot = self.depth_pair(depth.buffer, depth.offset, dst.size, depth.stride)?;
            let mut restored = Vec::new();
            restored
                .try_reserve_exact(ops.len() + 2)
                .map_err(io::Error::other)?;
            restored.extend(
                quad(
                    dst,
                    ClearColor::default(),
                    restore_prog,
                    &[],
                    Some(&snapshot),
                    restore_state,
                )
                .map(RenderOp::Draw),
            );
            restored.extend_from_slice(ops);
            let initialized = DepthStencil {
                clear_depth: 1.,
                clear_stencil: 0,
                ..depth
            };
            return self.issue_pass_opts(
                dst,
                offset,
                load,
                &restored,
                Some(initialized),
                inputs,
                None,
                SampleMode::Single,
                Work::Ordinary,
                fs_waits,
                owned_writes,
                !depth_only,
            );
        }
        let (buffer, stride) = self.allocate_color(dst.size)?;
        if depth.buffer.is_utiled() {
            buffer.set_utiled(true);
        }
        let scratch = ColorAttachment {
            buffer: &buffer,
            size: dst.size,
            stride,
            bgra: false,
        };
        let snapshot = self.depth_pair(&buffer, 0, dst.size, stride)?;
        let mut restored = Vec::new();
        restored
            .try_reserve_exact(ops.len() + 2)
            .map_err(io::Error::other)?;
        restored.extend(
            quad(
                dst,
                ClearColor::default(),
                shader,
                &[],
                Some(&snapshot),
                RasterState::depth_restore(),
            )
            .map(RenderOp::Draw),
        );
        restored.extend_from_slice(ops);
        let mut copy_inputs: Vec<&Fence> = Vec::with_capacity(inputs.len() + fs_waits.len());
        copy_inputs.extend_from_slice(inputs);
        copy_inputs.extend_from_slice(fs_waits);
        let copied = self.render_pass(
            scratch,
            ColorLoad::FromAt(raw, depth.offset),
            &[],
            None,
            &copy_inputs,
        )?;
        let initialized = DepthStencil {
            clear_depth: 1.,
            clear_stencil: 0,
            ..depth
        };
        self.render_pass_at_chained(
            dst,
            offset,
            load,
            &restored,
            Some(initialized),
            &[&copied],
            &[],
            owned_writes,
        )
    }
}
