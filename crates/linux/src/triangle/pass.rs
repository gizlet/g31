//! Ordered linear-color render passes. A load from an existing image is
//! implemented by drawing a sampled full-screen quad before user geometry.
//! A same-image load snapshots through a separate GPU BO first, so no pass
//! ever samples its own writeback target.
pub(super) mod msaa;
pub use msaa::ResolveRegion;
mod probe;
#[cfg(test)]
mod snapshot_tests;
pub(in crate::triangle) mod stream;
use super::{Buffer, Device, Fence, MemoryKind, Program, ShaderStage, invalid};
use crate::{
    BatchDraw, Compare, DepthStencil, DepthTest, MAX_BATCH_DRAWS, RasterDraw, RasterState,
    SampledImage, Sampler, StencilOp, StencilTest, Triangle,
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
    Clear([u8; 4]),
    /// Snapshot the destination before writing to it.
    Keep,
    /// A separate image with the same extent, for example another FBO.
    From(ColorAttachment<'a>),
    /// Load an aligned subresource in a separate single-plane BO.
    FromAt(ColorAttachment<'a>, u32),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RectClear {
    /// Logical RGBA independent of memory order. Set bits 0..3 to
    /// select channels. The default mask writes no color channels.
    pub color: [u8; 4],
    pub color_mask: u8,
    /// Storage-space [x,y,width,height]. None covers the whole target.
    pub scissor: Option<[i32; 4]>,
    pub depth: Option<f32>,
    /// Reference and write mask. Unmasked bits are retained.
    pub stencil: Option<(u8, u8)>,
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
    if size.iter().any(|n| !(1..=16384).contains(n))
        || !stride.is_multiple_of(64)
        || stride < size[0] * 4
    {
        return Err(invalid("invalid linear attachment size or pitch"));
    }
    stride
        .checked_mul(size[1])
        .ok_or(invalid("attachment byte size overflow"))
}

impl ColorAttachment<'_> {
    pub(super) fn validate(self, device: &Device, offset: u32) -> io::Result<()> {
        if self.buffer.file_id() != device.id()
            || self.buffer.is_heap()
            || !offset.is_multiple_of(64)
            || self.buffer.size()
                < u64::from(offset) + u64::from(footprint(self.size, self.stride)?)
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
        self.validate(device, offset)?;
        let format = if self.bgra { *b"AR24" } else { *b"AB24" };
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
    pub(super) fn load_view(&self, device: &Device, offset: u32) -> io::Result<SampledImage> {
        let mut view = self.sample_at(device, offset, Sampler::NEAREST)?;
        view.attachment_load = true;
        Ok(view)
    }
}

impl RectClear {
    pub(super) fn state(self, zs: bool) -> io::Result<RasterState> {
        if self.color_mask > 15
            || self.scissor.is_some_and(|r| r[2] < 0 || r[3] < 0)
            || self.depth.is_some_and(|d| !(0.0..=1.0).contains(&d))
            || !zs && (self.depth.is_some() || self.stencil.is_some())
        {
            return Err(invalid("invalid masked clear or missing D24S8 attachment"));
        }
        // Clear ignores the current user depth test, stencil test, blend
        // and viewport. The clear mask and scissor still apply.
        Ok(RasterState {
            scissor: self.scissor,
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

fn copy_shader() -> io::Result<&'static Program> {
    static COPY: OnceLock<Program> = OnceLock::new();
    if let Some(p) = COPY.get() {
        return Ok(p);
    }
    let program = super::sampled::program()?;
    Ok(COPY.get_or_init(|| program))
}

pub(super) fn restore_shader() -> io::Result<&'static Program> {
    static RESTORE: OnceLock<Program> = OnceLock::new();
    if let Some(p) = RESTORE.get() {
        return Ok(p);
    }
    let program = g31_compiler::graphics::depth_restore().map_err(io::Error::other)?;
    Ok(RESTORE.get_or_init(|| program))
}

pub(super) fn quad<'a>(
    dst: ColorAttachment<'_>,
    initial: [u8; 4],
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
                if !super::raster::pair::matches(
                    r.draw.program,
                    r.texture.is_some_and(|image| image.second.is_some()),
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
    let pitch = size[0]
        .checked_mul(4)
        .and_then(|n| n.checked_next_multiple_of(64))
        .ok_or(invalid("invalid color extent"))?;
    Ok((footprint(size, pitch)?, pitch))
}

impl Device {
    /// Allocate a renderable, naturally pitched RGBA8 or BGRA8 plane.
    pub fn allocate_color(&self, size: [u32; 2]) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout(size)?;
        Ok((self.allocate(bytes, MemoryKind::Data)?, stride))
    }

    /// Reserve the physical backing against the GL share group's texture
    /// budget before allocation. The charge follows the BO through retirement.
    pub fn allocate_texture_color(
        &self,
        size: [u32; 2],
        budget: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
        limit: usize,
    ) -> io::Result<(Buffer, u32)> {
        let (bytes, stride) = color_layout(size)?;
        let charge = crate::TextureCharge::reserve(budget, limit, bytes, self.info().page_size)?;
        let mut buffer = self.allocate(bytes, MemoryKind::Data)?;
        buffer.charge_texture(&charge, None)?;
        Ok((buffer, stride))
    }

    /// Copy a currently readable, single-sample texture to a new private
    /// color plane before a partial upload. This is an external sample:
    /// a timeout must not let another context overwrite the source.
    pub fn snapshot_color(
        &self,
        src: ColorAttachment<'_>,
        offset: u32,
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
        let view = src.sample_at(self, offset, Sampler::NEAREST)?;
        let copy = quad(
            dst,
            [0; 4],
            copy_shader()?,
            &[],
            Some(&view),
            RasterState::default(),
        );
        self.draw_raster_batch(&copy, dst.buffer, dst.bgra, None, &[])
    }

    /// Submit a complete linear-color pass. The destination's dimensions
    /// and pitch are authoritative. D24S8 is initialized from DepthStencil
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
        self.render_pass_inner(
            dst,
            offset,
            load,
            ops,
            depth,
            inputs,
            None,
            SampleMode::Single,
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
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || !(0.0..=1.0).contains(&d.clear_depth)
                || d.buffer.size() < u64::from(footprint(dst.size, d.stride)?))
        {
            return Err(invalid("invalid D24S8 pass attachment"));
        }
        let count = pass_count(ops, !matches!(load, ColorLoad::Clear(_)), depth.is_some())?;
        let initial = match load {
            ColorLoad::Clear(c) => c,
            _ => [0; 4],
        };
        if count == 0
            && depth.is_none()
            && offset == 0
            && external.is_none()
            && mode == SampleMode::Single
        {
            let mut bytes = initial;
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
                RenderOp::Clear(c) => c.color.map(|v| f32::from(v) / 255.0),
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
                // The destination is read only by the snapshot pass, then
                // written only by the final pass. Its last writer is an
                // explicit predecessor of the sample, even across JM slots.
                let previous = dst.load_view(self, offset)?;
                let (buffer, stride) = self.allocate_color(dst.size)?;
                let scratch = ColorAttachment {
                    buffer: &buffer,
                    size: dst.size,
                    stride,
                    bgra: false,
                };
                let copy = copy_shader()?;
                let seed = quad(
                    scratch,
                    [0; 4],
                    copy,
                    &[],
                    Some(&previous),
                    RasterState::default(),
                );
                texture = scratch.load_view(self, 0)?;
                copied = self.draw_raster_batch(&seed, &buffer, false, None, inputs)?;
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
        };
        let mut forward = super::batch::forward::Policy::new(
            self.1.forward_pixels && matches!(load, ColorLoad::Clear(_)) && external.is_none(),
        );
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
        self.submit_raster_at(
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
        )
        .map(|batch| batch.finish)
    }
}

impl Device {
    /// Continue a pass with the previous packed D24S8 plane. The caller
    /// must supply the previous writer as a fence or have waited for it.
    /// Color is controlled independently by load. Old Z and S override
    /// DepthStencil's initial values. Use RectClear for selective updates.
    ///
    /// A native fullscreen copy preserves the raw four bytes of each pixel
    /// away from the active writeback. A late ZS_EMIT shader restores both
    /// channels before any caller draw, without a CPU map or shadow image.
    pub fn render_pass_keep_depth(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: DepthStencil<'_>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        let raw = ColorAttachment {
            buffer: depth.buffer,
            size: dst.size,
            stride: depth.stride,
            bgra: false,
        };
        raw.validate(self, 0)?;
        if dst.buffer.handle() == raw.buffer.handle()
            || pass_count(ops, !matches!(load, ColorLoad::Clear(_)), true)? > MAX_BATCH_DRAWS - 2
        {
            return Err(invalid(
                "overlapping depth or insufficient restore job space",
            ));
        }
        let shader = restore_shader()?;
        let (buffer, stride) = self.allocate_color(dst.size)?;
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
                [0; 4],
                shader,
                &[],
                Some(&snapshot),
                RasterState::depth_restore(),
            )
            .map(RenderOp::Draw),
        );
        restored.extend_from_slice(ops);
        let copied = self.render_pass(scratch, ColorLoad::From(raw), &[], None, inputs)?;
        let initialized = DepthStencil {
            clear_depth: 1.,
            clear_stencil: 0,
            ..depth
        };
        self.render_pass_at(dst, offset, load, &restored, Some(initialized), &[&copied])
    }
}
