//! Robust vertex input for the current one-attribute RG32F triangle list.
//! No shader in this dialect can observe vertex IDs or have vertex side
//! effects. Keep complete triangles on the original stream and assemble at
//! most one boundary triangle from whole vec2 reads on the GPU.
use super::*;
#[cfg(test)]
mod tests;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fetch {
    Direct,
    // Count of valid attributes in a triangle completed with zeroes.
    Boundary(u8),
    Prepared,
}

// Stride and attribute offset are validated during pipeline creation.
// Subtract before dividing so firstVertex past the binding, a truncated
// last attribute, stride zero and overlapping attributes are unambiguous.
pub(super) fn split(
    first: u64,
    end: u64,
    stride: u32,
    count: u32,
    enabled: bool,
) -> Result<(u32, Option<u8>)> {
    if !first.is_multiple_of(4) {
        return Err(INVALID);
    }
    let bytes = end.saturating_sub(first);
    let live = if bytes < 8 {
        0
    } else if stride == 0 {
        count
    } else {
        u64::from(count).min(1 + (bytes - 8) / u64::from(stride)) as u32
    };
    if !enabled && live != count {
        return Err(INVALID);
    }
    let tail = (live % 3) as u8;
    // Preserve the draw, its load clear and object validation even if all
    // vertices are missing. More all-zero triangles are degenerate under
    // the only supported topology and rasterization mode.
    Ok((
        live - u32::from(tail),
        (tail != 0 || live == 0).then_some(tail),
    ))
}

impl<M, P> Vertices<M, P> {
    pub(super) fn range(&self) -> Option<Range<u64>> {
        if let Some(batch) = &self.indirect {
            return (batch.vertex_bytes != 0)
                .then_some(self.offset..self.offset + batch.vertex_bytes);
        }
        if let Some(s) = &self.indices {
            // Indices are device data, so account for the whole binding.
            return (s.request.vertex_bytes != 0)
                .then_some(self.offset..self.offset + s.request.vertex_bytes);
        }
        let (n, stride) = match self.fetch {
            Fetch::Direct => (self.count, self.stride),
            Fetch::Boundary(0) => return None,
            Fetch::Boundary(n) => (u32::from(n), self.stride),
            Fetch::Prepared => (self.count, 8),
        };
        Some(self.offset..self.offset + u64::from(n - 1) * u64::from(stride) + 8)
    }
}

impl Recorded {
    pub(crate) fn preparation_ops(&self) -> usize {
        if self.vertices.as_ref().is_some_and(|v| v.indices.is_some()) {
            return 1;
        }
        match self.vertices.as_ref().map(|v| v.fetch) {
            Some(Fetch::Boundary(n)) => 1 + usize::from(n),
            _ => 0,
        }
    }
}

// One private allocation per queue admission, never stored in the command
// buffer. This queue starts the next job only after the prior fence retires.
#[derive(Default)]
pub(crate) struct VertexScratch(Option<Arc<memory::Allocation>>);

impl VertexScratch {
    // Previously admitted draws retain their own allocation on growth.
    pub(super) fn stream(
        &mut self,
        device: vk::Device,
        render: &Arc<Render>,
        size: u64,
    ) -> std::result::Result<&Arc<memory::Allocation>, Error> {
        if self.0.as_ref().is_none_or(|a| a.size < size) {
            // SAFETY: allocation and transfer use the owning render file.
            // The private owner releases a failed preparation on rollback.
            let bo = unsafe { (render.api.create)(render.device, size as u32) };
            if bo.is_null() {
                return Err(Error::OutOfMemory);
            }
            self.0 = Some(memory::Allocation::presentation(device, render, bo, size));
        }
        let dst = self.0.as_ref().ok_or(Error::OutOfMemory)?;
        if !dst.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render)) || dst.device != device {
            return Err(Error::ForeignFile);
        }
        Ok(dst)
    }
}

impl Invocation {
    pub(crate) fn prepare_vertices(
        &mut self,
        scratch: &mut VertexScratch,
    ) -> std::result::Result<[Option<transfer::Invocation>; 3], Error> {
        let Some(v) = self.vertices.as_mut() else {
            return Ok([None, None, None]);
        };
        let Fetch::Boundary(n) = v.fetch else {
            return Ok([None, None, None]);
        };
        let render = v.buffer.render.as_ref().ok_or(Error::DeviceLost)?;
        if !render.api.header.supports(
            g31_abi::MAJOR,
            g31_abi::MINOR,
            g31_abi::API_BYTES,
            g31_abi::BUFFER_TRANSFER,
        ) || v.buffer.bo.is_null()
        {
            return Err(Error::DeviceLost);
        }
        let dst = scratch.stream(v.pipeline.device, render, 24)?;
        let ops = transfer::Invocation::pad_vertices(&v.buffer, v.offset, v.stride, n, dst)?;
        v.buffer = dst.clone();
        v.offset = 0;
        v.fetch = Fetch::Prepared;
        Ok(ops)
    }
}
