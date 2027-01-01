//! Authorize each GPU read and write using exact binding spans, including
//! zero-fill aliases. Rebuild the helper image from immutable metadata.
use super::*;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct View {
    bo: Mapping,
    offset: u64,
    bytes: u64,
}
impl View {
    fn span(self) -> io::Result<Span> {
        if self
            .offset
            .checked_add(self.bytes)
            .is_none_or(|end| end > self.bo.size)
        {
            return Err(invalid("indirect binding exceeds allocation"));
        }
        Ok(Span {
            va: self
                .bo
                .gpu_va
                .checked_add(self.offset)
                .ok_or_else(|| invalid("indirect address overflow"))?,
            bytes: self.bytes,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Inputs {
    command: View,
    count: Option<View>,
    vertices: View,
    indices: Option<View>,
}

#[derive(Clone, Copy)]
pub(super) struct Private {
    pub job: Mapping,
    pub code: Mapping,
    pub geometry: Mapping,
    pub scratch: Mapping,
}

fn alias(a: Mapping, b: Mapping) -> bool {
    a.handle == b.handle || a.reservation == b.reservation
}

impl Inputs {
    pub(super) fn new(r: &IndirectBatch<'_>) -> Self {
        Self {
            command: View {
                bo: r.command.mapping(),
                offset: r.command_offset,
                bytes: if r.indices.is_some() { 20 } else { 16 },
            },
            count: r.count_buffer.map(|(b, offset)| View {
                bo: b.mapping(),
                offset,
                bytes: 4,
            }),
            vertices: View {
                bo: r.vertices.mapping(),
                offset: r.vertex_offset,
                bytes: r.vertex_bytes,
            },
            indices: r.indices.map(|(b, offset, bytes, _)| View {
                bo: b.mapping(),
                offset,
                bytes,
            }),
        }
    }
    fn views(self) -> impl Iterator<Item = View> {
        [
            Some(self.command),
            self.count,
            Some(self.vertices),
            self.indices,
        ]
        .into_iter()
        .flatten()
    }
    pub(super) fn validate(
        self,
        dst: Mapping,
        output: Range<u64>,
        attribute: u32,
    ) -> io::Result<()> {
        if output.start >= output.end
            || output.end > dst.size
            || !self.command.offset.is_multiple_of(4)
            || self
                .count
                .is_some_and(|c| c.bytes != 4 || !c.offset.is_multiple_of(4))
            || self.vertices.bytes != 0
                && self
                    .vertices
                    .offset
                    .checked_add(u64::from(attribute))
                    .is_none_or(|start| !start.is_multiple_of(4))
        {
            return Err(invalid("invalid indirect binding alignment or target"));
        }
        for v in self.views() {
            v.span()?;
            if v.bo.file != dst.file
                || alias(v.bo, dst)
                    && (v.bo != dst
                        || v.bytes != 0
                            && v.offset < output.end
                            && output.start < v.offset + v.bytes)
            {
                return Err(invalid(
                    "indirect draw source overlaps target or stale alias",
                ));
            }
        }
        Ok(())
    }
    pub(super) fn prepare(self, plan: Plan, p: Private) -> io::Result<Prepared> {
        let private = [p.job, p.code, p.geometry, p.scratch];
        let mut space = AddressSpace::new(p.job.file);
        for (i, &m) in private.iter().enumerate() {
            if m.bda || m.generation == 0 || private[..i].iter().any(|&b| alias(m, b)) {
                return Err(invalid("shared or stale private indirect allocation"));
            }
            space.insert(m).map_err(io::Error::other)?;
        }
        for v in self.views() {
            if v.bo.generation == 0 || private.iter().any(|&b| alias(b, v.bo)) {
                return Err(invalid("indirect source aliases private storage"));
            }
            space.insert(v.bo).map_err(io::Error::other)?;
        }
        let bytes = plan.code_bytes().map_err(io::Error::other)?;
        p.code
            .executable(0, bytes as u64)
            .map_err(io::Error::other)?;
        if p.scratch.size < SCRATCH_BYTES
            || p.job.size < COMPUTE_BYTES as u64
            || p.geometry.size < u64::from(plan.restore + plan.triangles) * GEOMETRY_BYTES as u64
            || self.command.bytes != if plan.width == 0 { 16 } else { 20 }
            || self
                .count
                .is_some_and(|c| c.bytes != 4 || !c.offset.is_multiple_of(4))
            || self
                .indices
                .is_some_and(|i| !i.offset.is_multiple_of(u64::from(plan.width.max(1))))
        {
            return Err(invalid(
                "truncated indirect arena or invalid index alignment",
            ));
        }
        plan.prepare(Addresses {
            job: p.job.gpu_va,
            code: p.code.gpu_va,
            geometry: p.geometry.gpu_va,
            scratch: p.scratch.gpu_va,
            command: self.command.span()?.va,
            count: self.count.map(View::span).transpose()?.map(|s| s.va),
            vertices: self.vertices.span()?,
            indices: self.indices.map(View::span).transpose()?,
        })
        .map_err(io::Error::other)
    }
    pub(super) fn graph(
        self,
        plan: Plan,
        p: Private,
        image: &Prepared,
    ) -> io::Result<(AddressSpace, Chain)> {
        if self.prepare(plan, p)? != *image {
            return Err(invalid("stale indirect command image"));
        }
        let mut space = AddressSpace::new(p.job.file);
        for m in [p.job, p.code, p.geometry, p.scratch, self.command.bo] {
            space.insert(m).map_err(io::Error::other)?;
        }
        let ptr = |at: usize| u64::from_le_bytes(image.job()[at..at + 8].try_into().unwrap());
        let root = Address::new(p.job.bo(), 0, 192);
        let push = Address::new(p.job.bo(), 320, 256);
        let rsd = Address::new(p.job.bo(), 192, 64);
        let mut chain = Chain::new(root);
        chain.reference(root, push, ptr(112));
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, Address::new(p.job.bo(), 256, 32), ptr(176));
        chain.reference(
            rsd,
            Address::new(p.code.bo(), 0, image.code().len() as u64),
            ptr(192),
        );
        let mut link = |at, m: Mapping, s: Span| -> io::Result<()> {
            let off =
                s.va.checked_sub(m.gpu_va)
                    .ok_or_else(|| invalid("invalid indirect pointer"))?;
            let bo = space.insert(m).map_err(io::Error::other)?;
            chain.reference(push, Address::new(bo, off, s.bytes), ptr(at));
            Ok(())
        };
        let zero = Span {
            va: p.scratch.gpu_va,
            bytes: 8,
        };
        link(320, p.scratch, image.stream())?;
        link(328, self.command.bo, self.command.span()?)?;
        if let Some(count) = self.count {
            link(480, count.bo, count.span()?)?;
            link(
                488,
                p.job,
                image
                    .empty_command()
                    .ok_or_else(|| invalid("missing private draw command"))?,
            )?;
        }
        if let (Some(idx), Some(span)) = (self.indices, image.indices()) {
            link(336, idx.bo, span)?;
        } else {
            link(336, p.scratch, zero)?;
        }
        link(344, p.scratch, zero)?;
        if let Some(span) = image.vertices() {
            link(352, self.vertices.bo, span)?;
        } else {
            link(352, p.scratch, zero)?;
        }
        link(360, p.geometry, image.geometry())?;
        link(368, p.scratch, image.status())?;
        Ok((space, chain))
    }
}
