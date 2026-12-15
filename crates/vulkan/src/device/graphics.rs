//! The Vulkan vertex and fragment stages go to the core as SPIR-V. Every
//! draw snapshots its dynamic state, buffer offsets and attachment identity.
//! Only accepted submissions hold strong references to device allocations.
mod compile;
use super::*;
use crate::queue::Render;
use g31_abi::{Graphics, GraphicsDraw, GraphicsRegion, GraphicsTarget, Handle as Token};
use g31_execution::{Access, Mode, Stage};
use std::sync::Weak;

pub(crate) fn table(render: &Render) -> Option<&'static Graphics> {
    let api = render.api;
    if !api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::GRAPHICS | g31_abi::GRAPHICS_MSAA4 | g31_abi::GRAPHICS_RESOLVE_REGIONS,
    ) {
        return None;
    }
    // SAFETY: a matching core retains its immutable ABI for process life.
    unsafe { (api.graphics)().as_ref() }
}

pub(super) struct Pipeline {
    pub(super) device: vk::Device,
    abi: &'static Graphics,
    raw: Token,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    mask: u32,
    alpha_to_coverage: bool,
    dynamic: bool,
    stride: u32,
    offset: u32,
    viewport: Option<[u32; 2]>,
    scissor: Option<[u32; 2]>,
}
// SAFETY: raw is an immutable core executable and is released only after
// every invocation that retained the associated Arc has retired.
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}
impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { (self.abi.destroy)(self.raw) }
    }
}

#[derive(Default)]
pub(super) struct State {
    pipeline: Weak<Pipeline>,
    input: Option<Input>,
    viewport: Option<[u32; 2]>,
    scissor: Option<[u32; 2]>,
}
impl State {
    pub(super) fn bind(&mut self, pipeline: &Arc<Pipeline>) {
        self.pipeline = Arc::downgrade(pipeline);
        if pipeline.viewport.is_some() {
            self.viewport = None
        }
        if pipeline.scissor.is_some() {
            self.scissor = None
        }
    }
}
struct Input {
    binding: Weak<memory::Backing>,
    offset: u64,
    end: u64,
}
struct Vertices<M, P> {
    buffer: M,
    pipeline: P,
    offset: u64,
    count: u32,
}
// Render-pass attachments depend on views, but explicit resolve commands
// refer directly to images. Neither kind pins its allocation until admission.
enum Reference {
    Attachment(rendering::Target),
    Image(Weak<image::Binding>),
}
impl Reference {
    fn resolve(&self) -> std::result::Result<Arc<image::Binding>, Error> {
        match self {
            Self::Attachment(t) => t.resolve(),
            Self::Image(i) => i.upgrade().filter(|b| b.live()).ok_or(Error::StaleObject),
        }
    }
}
pub(crate) struct Recorded {
    target: Reference,
    resolve_src: Option<Reference>,
    region: Option<GraphicsRegion>,
    clear: Option<u32>,
    vertices: Option<Vertices<Weak<memory::Backing>, Weak<Pipeline>>>,
}
pub(crate) struct Invocation {
    target: Arc<image::Binding>,
    resolve_src: Option<Arc<image::Binding>>,
    region: Option<GraphicsRegion>,
    clear: Option<u32>,
    vertices: Option<Vertices<Arc<memory::Allocation>, Arc<Pipeline>>>,
}
/// Check the same suballocation and format contract at recording and
/// admission. A full resolve uses views. A transfer may use distinct
/// image dimensions but has to fit at both independent origins.
pub(super) fn resolve_fits(
    read: &image::Binding,
    target: &image::Binding,
    region: Option<GraphicsRegion>,
) -> bool {
    use vk::{ImageUsageFlags as Usage, SampleCountFlags as Samples};
    if read.samples != Samples::TYPE_4
        || target.samples != Samples::TYPE_1
        || read.format != target.format
    {
        return false;
    }
    if Arc::ptr_eq(&read.backing.memory, &target.backing.memory) {
        let a = read.range();
        let b = target.range();
        if a.start < b.end && b.start < a.end {
            return false;
        }
    }
    match region {
        None => {
            read.size == target.size
                && read.usage.contains(Usage::COLOR_ATTACHMENT)
                && target.usage.contains(Usage::COLOR_ATTACHMENT)
        }
        Some(r) => {
            read.usage.contains(Usage::TRANSFER_SRC)
                && target.usage.contains(Usage::TRANSFER_DST)
                && (0..2).all(|axis| {
                    r.extent[axis] != 0
                        && r.src[axis]
                            .checked_add(r.extent[axis])
                            .is_some_and(|end| end <= read.size[axis])
                        && r.dst[axis]
                            .checked_add(r.extent[axis])
                            .is_some_and(|end| end <= target.size[axis])
                })
        }
    }
}
impl Recorded {
    pub(super) fn finish(scope: &rendering::Scope) -> Self {
        Self {
            target: Reference::Attachment(scope.capture()),
            resolve_src: None,
            region: None,
            clear: scope.clear,
            vertices: None,
        }
    }
    pub(super) fn resolve_color(source: rendering::Target, target: rendering::Target) -> Self {
        Self {
            target: Reference::Attachment(target),
            resolve_src: Some(Reference::Attachment(source)),
            region: None,
            clear: None,
            vertices: None,
        }
    }
    pub(super) fn explicit_resolve(
        source: &Arc<image::Binding>,
        target: &Arc<image::Binding>,
        region: GraphicsRegion,
    ) -> Self {
        Self {
            target: Reference::Image(Arc::downgrade(target)),
            resolve_src: Some(Reference::Image(Arc::downgrade(source))),
            region: Some(region),
            clear: None,
            vertices: None,
        }
    }
    pub(crate) fn resolve(&self) -> std::result::Result<Option<Invocation>, Error> {
        let target = self.target.resolve()?;
        if let Some(source) = &self.resolve_src {
            let read = source.resolve()?;
            if !resolve_fits(&read, &target, self.region) {
                return Err(Error::InvalidRange);
            }
            return Ok(Some(Invocation {
                target,
                resolve_src: Some(read),
                region: self.region,
                clear: None,
                vertices: None,
            }));
        }
        let vertices = match &self.vertices {
            Some(v) => {
                let binding = v
                    .buffer
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                let pipeline = v.pipeline.upgrade().ok_or(Error::StaleObject)?;
                // The v7 draw path requires separate vertex and framebuffer BOs.
                if Arc::ptr_eq(&binding.memory, &target.backing.memory) {
                    return Err(Error::InvalidRange);
                }
                Some(Vertices {
                    buffer: binding.memory.clone(),
                    pipeline,
                    offset: v.offset,
                    count: v.count,
                })
            }
            None if self.clear.is_none() => return Ok(None),
            None => None,
        };
        Ok(Some(Invocation {
            target,
            resolve_src: None,
            region: None,
            vertices,
            clear: self.clear,
        }))
    }
}

impl Invocation {
    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let same = |memory: &memory::Allocation| {
            memory
                .render
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, render))
        };
        same(&self.target.backing.memory)
            && self.vertices.as_ref().is_none_or(|v| same(&v.buffer))
            && self
                .resolve_src
                .as_ref()
                .is_none_or(|r| same(&r.backing.memory))
    }
    pub(crate) fn accesses(&self) -> (Option<Access>, Access) {
        let access = |memory: &Arc<memory::Allocation>, bytes, stage, mode| {
            let id = Arc::as_ptr(memory) as u64;
            Access {
                allocation: id,
                reservation: id,
                bytes,
                image: None,
                stage,
                mode,
                owner: Some(0),
            }
        };
        let stage = if self.region.is_some() {
            Stage::Transfer
        } else {
            Stage::ColorOutput
        };
        let src = self
            .vertices
            .as_ref()
            .map(|v| {
                let end = v.offset + u64::from(v.count - 1) * u64::from(v.pipeline.stride) + 8;
                access(&v.buffer, v.offset..end, Stage::Vertex, Mode::Read)
            })
            .or_else(|| {
                self.resolve_src
                    .as_ref()
                    .map(|r| access(&r.backing.memory, r.range(), stage, Mode::Read))
            });
        let b = &self.target.backing;
        let written = match self.region {
            Some(r) => {
                let start =
                    b.offset + u64::from(r.dst[1]) * self.target.stride + u64::from(r.dst[0]) * 4;
                let len =
                    u64::from(r.extent[1] - 1) * self.target.stride + u64::from(r.extent[0]) * 4;
                start..start + len
            }
            None => self.target.range(),
        };
        (
            src,
            access(
                &b.memory,
                written,
                stage,
                if self.clear.is_some() || self.resolve_src.is_some() {
                    Mode::Write
                } else {
                    Mode::ReadWrite
                },
            ),
        )
    }
    pub(crate) fn start(&self) -> std::result::Result<(&'static g31_abi::Api, Token), Error> {
        let image = &self.target;
        let device = image
            .backing
            .memory
            .render
            .as_ref()
            .ok_or(Error::DeviceLost)?;
        if !self.belongs_to(device) {
            return Err(Error::ForeignFile);
        }
        let ops = table(device).ok_or(Error::DeviceLost)?;
        if let Some(source) = &self.resolve_src {
            let desc = |i: &image::Binding| GraphicsTarget {
                target: i.backing.memory.bo,
                target_offset: i.backing.offset,
                row_pitch: i.stride as u32,
                width: i.size[0],
                height: i.size[1],
                bgra: u32::from(i.format == vk::Format::B8G8R8A8_UNORM),
            };
            // SAFETY: both checked image bindings are held from submission
            // through the final fence. The temporary records are copied now.
            let fence = unsafe {
                match &self.region {
                    Some(r) => (ops.resolve_region4)(device.device, &desc(source), &desc(image), r),
                    None => (ops.resolve4)(device.device, &desc(source), &desc(image)),
                }
            };
            return if fence.is_null() {
                Err(Error::DeviceLost)
            } else {
                Ok((device.api, fence))
            };
        }
        let clear = self.clear.map(u32::to_le_bytes);
        let mut info = GraphicsDraw {
            vertices: ptr::null_mut(),
            vertex_offset: 0,
            vertex_stride: 0,
            vertex_count: 0,
            target: image.backing.memory.bo,
            target_offset: image.backing.offset,
            row_pitch: image.stride as u32,
            width: image.size[0],
            height: image.size[1],
            bgra: u32::from(image.format == vk::Format::B8G8R8A8_UNORM),
            clear: clear.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
        };
        let mut program = ptr::null_mut();
        if let Some(v) = &self.vertices {
            info.vertices = v.buffer.bo;
            info.vertex_count = v.count;
            info.vertex_offset = v.offset;
            info.vertex_stride = v.pipeline.stride;
            program = v.pipeline.raw;
        }
        // SAFETY: handles and immutable program stay live through retirement.
        // The optional clear array is borrowed only for this call.
        let fence = unsafe {
            if image.samples == vk::SampleCountFlags::TYPE_4 {
                let (mask, alpha) = self.vertices.as_ref().map_or((15, 0), |v| {
                    (v.pipeline.mask, u32::from(v.pipeline.alpha_to_coverage))
                });
                (ops.submit4)(device.device, program, &info, mask, alpha)
            } else {
                (ops.submit)(device.device, program, &info)
            }
        };
        if fence.is_null() {
            return Err(Error::DeviceLost);
        }
        Ok((device.api, fence))
    }
}

fn viewport(v: &vk::Viewport) -> Result<[u32; 2]> {
    if v.x != 0.
        || v.y != 0.
        || v.min_depth != 0.
        || v.max_depth != 1.
        || [v.width, v.height]
            .iter()
            .any(|x| !(1.0..=16384.0).contains(x) || x.fract() != 0.)
    {
        return Err(UNSUPPORTED);
    }
    Ok([v.width as u32, v.height as u32])
}
fn scissor(r: &vk::Rect2D) -> Result<[u32; 2]> {
    if r.offset.x != 0 || r.offset.y != 0 {
        return Err(UNSUPPORTED);
    }
    Ok([r.extent.width, r.extent.height])
}
unsafe extern "system" fn set_viewport(
    cmd: vk::CommandBuffer,
    first: u32,
    count: u32,
    values: *const vk::Viewport,
) {
    unsafe {
        command::record_graphics(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            s.viewport = Some(viewport(&items(values, 1)?[0])?);
            Ok(())
        })
    }
}
unsafe extern "system" fn set_scissor(
    cmd: vk::CommandBuffer,
    first: u32,
    count: u32,
    values: *const vk::Rect2D,
) {
    unsafe {
        command::record_graphics(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            s.scissor = Some(scissor(&items(values, 1)?[0])?);
            Ok(())
        })
    }
}
unsafe extern "system" fn bind(
    cmd: vk::CommandBuffer,
    first: u32,
    n: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
) {
    unsafe {
        command::record_graphics(cmd, |_, state, _| {
            if first != 0 || n != 1 {
                return Err(UNSUPPORTED);
            }
            let buf = items(buffers, 1)?[0].get()?;
            let start = items(offsets, 1)?[0];
            let b = buf.backing(cmd.get()?.device, vk::BufferUsageFlags::VERTEX_BUFFER)?;
            if start >= buf.size {
                return Err(INVALID);
            }
            state.input = Some(Input {
                binding: Arc::downgrade(b),
                offset: b.offset + start,
                end: b.offset + buf.size,
            });
            Ok(())
        })
    }
}
unsafe extern "system" fn draw(
    cmd: vk::CommandBuffer,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    unsafe {
        command::record_graphics(cmd, |stream, state, scope| {
            let scope = scope.ok_or(INVALID)?;
            let p = state.pipeline.upgrade().ok_or(INVALID)?;
            if p.dynamic != scope.dynamic
                || p.format != scope.target.format
                || p.samples != scope.target.samples
            {
                return Err(INVALID);
            }
            if p.viewport.or(state.viewport) != Some(scope.target.size)
                || p.scissor.or(state.scissor) != Some(scope.target.size)
            {
                return Err(UNSUPPORTED);
            }
            if instances == 0 || count < 3 {
                return Ok(());
            }
            if instances != 1 || first_instance != 0 {
                return Err(UNSUPPORTED);
            }
            let input = state.input.as_ref().ok_or(INVALID)?;
            let count = count / 3 * 3;
            let stride = u64::from(p.stride);
            let mut at = input.offset + u64::from(p.offset) + u64::from(first) * stride;
            if !at.is_multiple_of(4) || at + u64::from(count - 1) * stride + 8 > input.end {
                return Err(INVALID);
            }
            // The simple vertex shader has no side effects. If no sample is
            // writable the load clear still belongs to the scope's next draw.
            if p.mask == 0 {
                return Ok(());
            }
            // Each preserved sample needs two internal restore triangles.
            let per_batch = 3 * (1024 - 2 * p.samples.as_raw());
            if count.div_ceil(per_batch) as usize > queue::MAX_OPS {
                return Err(OOM);
            }
            let mut left = count;
            while left > 0 {
                let n = left.min(per_batch);
                let vertices = Vertices {
                    buffer: input.binding.clone(),
                    pipeline: state.pipeline.clone(),
                    offset: at,
                    count: n,
                };
                stream
                    .graphics(Recorded {
                        target: Reference::Attachment(scope.capture()),
                        resolve_src: None,
                        region: None,
                        clear: scope.clear.take(),
                        vertices: Some(vertices),
                    })
                    .map_err(error)?;
                at += u64::from(n) * stride;
                left -= n;
            }
            Ok(())
        })
    }
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateGraphicsPipelines" => {
            entry!(compile::create_graphics, vk::PFN_vkCreateGraphicsPipelines)
        }
        b"vkCmdBindVertexBuffers" => entry!(bind, vk::PFN_vkCmdBindVertexBuffers),
        b"vkCmdSetViewport" => entry!(set_viewport, vk::PFN_vkCmdSetViewport),
        b"vkCmdSetScissor" => entry!(set_scissor, vk::PFN_vkCmdSetScissor),
        b"vkCmdDraw" => entry!(draw, vk::PFN_vkCmdDraw),
        _ => None,
    }
}
