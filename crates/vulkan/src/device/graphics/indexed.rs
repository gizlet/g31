//! Replay a typed, bounded gather on the same queue. Only consecutive
//! instances of one recorded draw may share the private XY stream.
//! The application index and position BOs stay on the device.
use super::*;
use g31_abi::{GATHER_BYTES, GATHER_OFFSET, VertexGather};
use std::ops::Range;

pub(super) unsafe extern "system" fn bind(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    ty: vk::IndexType,
) {
    unsafe {
        command::record_graphics(cmd, |_, state, _| {
            let width = match ty {
                vk::IndexType::UINT16 => 2u32,
                vk::IndexType::UINT32 => 4,
                _ => return Err(UNSUPPORTED),
            };
            let device = cmd.get()?.device;
            let buf = buffer.get()?;
            let b = buf.backing(device, vk::BufferUsageFlags::INDEX_BUFFER)?;
            let render = b.memory.render.as_ref().ok_or(UNSUPPORTED)?;
            if render.api.graphics_indexed().is_none() {
                return Err(UNSUPPORTED);
            }
            if offset >= buf.size || !(b.offset + offset).is_multiple_of(u64::from(width)) {
                return Err(INVALID);
            }
            state.index = Some((
                Input {
                    binding: Arc::downgrade(b),
                    offset: b.offset + offset,
                    end: b.offset + buf.size,
                },
                width,
            ));
            Ok(())
        });
    }
}

pub(super) struct Source<M> {
    pub buffer: M,
    pub request: VertexGather,
    pub repeat: bool,
}

impl<M> Source<M> {
    fn indices(&self) -> Range<u64> {
        let r = self.request;
        r.index_offset..r.index_offset + u64::from(r.count) * u64::from(r.width)
    }
}
impl Source<Weak<memory::Backing>> {
    pub(super) fn resolve(
        &self,
        target: &image::Binding,
        level: image::Level,
    ) -> std::result::Result<Source<Arc<memory::Allocation>>, Error> {
        let binding = self
            .buffer
            .upgrade()
            .filter(|b| b.memory.live())
            .ok_or(Error::StaleObject)?;
        let range = self.indices();
        let at = target.backing.offset + level.offset;
        if range.end > binding.memory.size
            || (Arc::ptr_eq(&binding.memory, &target.backing.memory)
                && range.start < at + level.bytes
                && at < range.end)
        {
            return Err(Error::InvalidRange);
        }
        Ok(Source {
            buffer: binding.memory.clone(),
            request: self.request,
            repeat: self.repeat,
        })
    }
}

pub(crate) struct Gather {
    input: Source<Arc<memory::Allocation>>,
    positions: Arc<memory::Allocation>,
    scratch: Arc<memory::Allocation>,
}
impl Invocation {
    pub(crate) fn index_access(&self) -> Option<Access> {
        let indices = self.vertices.as_ref()?.indices.as_ref()?;
        if indices.request.vertex_bytes == 0 {
            // Admission still resolves both handles. The zero triangle
            // has neither an index load nor a vertex load.
            return None;
        }
        let id = Arc::as_ptr(&indices.buffer) as u64;
        Some(Access {
            allocation: id,
            reservation: id,
            bytes: indices.indices(),
            image: None,
            stage: Stage::Vertex,
            mode: Mode::Read,
            owner: Some(0),
        })
    }
    pub(crate) fn prepare_indices(
        &mut self,
        scratch: &mut VertexScratch,
    ) -> std::result::Result<Option<Gather>, Error> {
        let Some(v) = &mut self.vertices else {
            return Ok(None);
        };
        let Some(mut input) = v.indices.take() else {
            return Ok(None);
        };
        if input.request.vertex_bytes == 0 {
            // No index can yield a complete attribute. Both bindings were
            // already revalidated. Use the same private degenerate triangle
            // as an empty direct draw, never widen a zero-sized binding.
            if input.request.robust != 1 {
                return Err(Error::InvalidRange);
            }
            v.fetch = Fetch::Boundary(0);
            v.offset = 0;
            v.count = 3;
            return Ok(None);
        }
        let render = v.buffer.render.as_ref().ok_or(Error::DeviceLost)?;
        // SAFETY: the source allocation pins this render file and table.
        if unsafe { render.api.graphics_indexed() }.is_none() {
            return Err(Error::DeviceLost);
        }
        // Keep aliases on the original path even if the individual
        // byte ranges validated as disjoint during admission.
        let target = &self.target.backing.memory;
        input.repeat &= !Arc::ptr_eq(&v.buffer, target) && !Arc::ptr_eq(&input.buffer, target);
        let dst = scratch.stream(v.pipeline.device, render, GATHER_BYTES)?;
        let work = Gather {
            input,
            positions: v.buffer.clone(),
            scratch: dst.clone(),
        };
        if !work.belongs_to(render) {
            return Err(Error::ForeignFile);
        }
        v.buffer = dst.clone();
        v.fetch = Fetch::Prepared;
        v.offset = GATHER_OFFSET;
        Ok(Some(work))
    }
}
impl Gather {
    pub(crate) fn repeats(&self, previous: &Self) -> bool {
        self.input.repeat
            && self.input.request == previous.input.request
            && Arc::ptr_eq(&self.input.buffer, &previous.input.buffer)
            && Arc::ptr_eq(&self.positions, &previous.positions)
            && Arc::ptr_eq(&self.scratch, &previous.scratch)
    }
    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        [&self.input.buffer, &self.positions, &self.scratch]
            .into_iter()
            .all(|m| {
                !m.bo.is_null()
                    && m.device == self.scratch.device
                    && m.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render))
            })
    }
    pub(crate) fn start(&self) -> std::result::Result<(&'static g31_abi::Api, Token), Error> {
        let render = self.scratch.render.as_ref().ok_or(Error::DeviceLost)?;
        // SAFETY: queue admission pins the three BOs and checks the file.
        // The core borrows the descriptor only until it returns a fence.
        let fence = unsafe {
            let api = render.api.graphics_indexed().ok_or(Error::DeviceLost)?;
            (api.gather)(
                render.device,
                self.input.buffer.bo,
                self.positions.bo,
                self.scratch.bo,
                &self.input.request,
            )
        };
        Ok((render.api, fence))
    }
}
