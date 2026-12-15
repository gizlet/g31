//! The Vulkan vertex and fragment stages go to the core as SPIR-V. Every
//! draw snapshots its dynamic state, buffer offsets and attachment identity.
//! Only accepted submissions hold strong references to device allocations.
mod compile;
use super::*;
use crate::queue::Render;
use g31_abi::{Graphics, GraphicsDraw, Handle as Token};
use g31_execution::{Access, Mode, Stage};
use std::sync::Weak;

pub(crate) fn table(render: &Render) -> Option<&'static Graphics> {
    let api = render.api;
    if !api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::GRAPHICS,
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
pub(crate) struct Recorded {
    target: rendering::Target,
    clear: Option<u32>,
    vertices: Option<Vertices<Weak<memory::Backing>, Weak<Pipeline>>>,
}
pub(crate) struct Invocation {
    target: Arc<image::Binding>,
    clear: Option<u32>,
    vertices: Option<Vertices<Arc<memory::Allocation>, Arc<Pipeline>>>,
}
impl Recorded {
    pub(super) fn finish(scope: &rendering::Scope) -> Self {
        Self {
            target: scope.capture(),
            clear: scope.clear,
            vertices: None,
        }
    }
    pub(crate) fn resolve(&self) -> std::result::Result<Option<Invocation>, Error> {
        let target = self.target.resolve()?;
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
        same(&self.target.backing.memory) && self.vertices.as_ref().is_none_or(|v| same(&v.buffer))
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
        let src = self.vertices.as_ref().map(|v| {
            let end = v.offset + u64::from(v.count - 1) * u64::from(v.pipeline.stride) + 8;
            access(&v.buffer, v.offset..end, Stage::Vertex, Mode::Read)
        });
        let b = &self.target.backing;
        let end = b.offset + self.target.stride * u64::from(self.target.size[1]);
        (
            src,
            access(
                &b.memory,
                b.offset..end,
                Stage::ColorOutput,
                if self.clear.is_some() {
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
        let fence = unsafe { (ops.submit)(device.device, program, &info) };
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
            if p.dynamic != scope.dynamic || p.format != scope.target.format {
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
            // Reserve two internal triangles to restore the previous attachment
            // whenever another draw or batch follows. Never reapply a load clear.
            const PER_BATCH: u32 = 3 * 1022;
            if count.div_ceil(PER_BATCH) as usize > queue::MAX_OPS {
                return Err(OOM);
            }
            let mut left = count;
            while left > 0 {
                let n = left.min(PER_BATCH);
                let vertices = Vertices {
                    buffer: input.binding.clone(),
                    pipeline: state.pipeline.clone(),
                    offset: at,
                    count: n,
                };
                stream
                    .graphics(Recorded {
                        target: scope.capture(),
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
