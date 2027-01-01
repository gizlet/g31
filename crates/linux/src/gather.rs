//! Expand a checked RG32F indexed batch on JS1. Only immutable ranges go
//! into the template. The CPU never reads either input or the resulting
//! vertex stream. The next draw may consume scratch after fence success.
use crate::{
    Buffer, Device, Fence, MemoryKind, Stage, invalid,
    submit::{ImageUse, RenderWrite, SampleReads},
};
use g31_bifrost::{
    COMPUTE_BYTES,
    gather::{Addresses, CODE_BYTES, Plan, Prepared, SCRATCH_BYTES, STREAM_OFFSET, Span},
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub struct VertexGather {
    /// Index byte offset after firstIndex and the batch's skipped indices.
    pub index_offset: u64,
    /// Bound range before the per-attribute displacement.
    pub vertex_offset: u64,
    pub vertex_bytes: u64,
    /// Element size in bytes, either 2 or 4.
    pub width: u32,
    /// Complete triangles in this batch.
    pub count: u32,
    pub base: i32,
    pub attribute: u32,
    pub stride: u32,
    pub robust: bool,
}

#[derive(Clone, Copy)]
struct Buffers {
    indices: Mapping,
    vertices: Mapping,
    scratch: Mapping,
}

fn span(m: Mapping, offset: u64, bytes: u64) -> io::Result<Span> {
    if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > m.size) {
        return Err(invalid("gather input exceeds binding"));
    }
    Ok(Span {
        va: m
            .gpu_va
            .checked_add(offset)
            .ok_or_else(|| invalid("gather address overflow"))?,
        bytes,
    })
}

fn conflicts(a: Mapping, b: Mapping) -> bool {
    a.handle == b.handle || a.reservation == b.reservation
}

impl Buffers {
    fn prepare(self, r: VertexGather, job: Mapping, code: Mapping) -> io::Result<Prepared> {
        let all = [self.indices, self.vertices, self.scratch, job, code];
        for (i, &m) in all.iter().enumerate() {
            if m.file != job.file
                || m.generation == 0
                || m.handle == 0
                || (i >= 2 && (m.bda || all[..i].iter().any(|&prev| conflicts(m, prev))))
            {
                return Err(invalid("invalid or aliased gather allocation"));
            }
        }
        if self.indices.handle == self.vertices.handle && self.indices != self.vertices
            || self.scratch.size < SCRATCH_BYTES
            || job.size < COMPUTE_BYTES as u64
        {
            return Err(invalid("stale or truncated gather allocation"));
        }
        code.executable(0, CODE_BYTES as u64)
            .map_err(io::Error::other)?;
        let plan = Plan::new(r.width, r.count, r.base, r.attribute, r.stride, r.robust)
            .map_err(io::Error::other)?;
        plan.prepare(Addresses {
            job: job.gpu_va,
            code: code.gpu_va,
            scratch: self.scratch.gpu_va,
            indices: span(
                self.indices,
                r.index_offset,
                u64::from(r.width) * u64::from(r.count),
            )?,
            vertices: span(self.vertices, r.vertex_offset, r.vertex_bytes)?,
        })
        .map_err(io::Error::other)
    }

    fn graph(
        self,
        r: VertexGather,
        job: Mapping,
        code: Mapping,
        p: &Prepared,
    ) -> io::Result<(AddressSpace, Chain)> {
        // Rebuild from the retained mappings so stale uniforms, program
        // choices and even reserved bits cannot authorize a different job.
        if &self.prepare(r, job, code)? != p {
            return Err(invalid("gather binding or robustness policy changed"));
        }
        let mut space = AddressSpace::new(job.file);
        for m in [job, code, self.scratch, self.indices] {
            space.insert(m).map_err(io::Error::other)?;
        }
        if p.vertices().is_some() {
            space.insert(self.vertices).map_err(io::Error::other)?;
        }
        let pointer = |at: usize| u64::from_le_bytes(p.job()[at..at + 8].try_into().unwrap());
        let root = Address::new(job.bo(), 0, 192);
        let push = Address::new(job.bo(), 320, 256);
        let rsd = Address::new(job.bo(), 192, 64);
        let mut chain = Chain::new(root);
        chain.reference(root, push, pointer(112));
        chain.reference(root, rsd, pointer(120));
        chain.reference(root, Address::new(job.bo(), 256, 32), pointer(176));
        chain.reference(
            rsd,
            Address::new(code.bo(), 0, CODE_BYTES as u64),
            pointer(192),
        );
        let mut link = |at, m: Mapping, s: Span| -> io::Result<()> {
            let offset =
                s.va.checked_sub(m.gpu_va)
                    .ok_or_else(|| invalid("invalid gather pointer"))?;
            chain.reference(push, Address::new(m.bo(), offset, s.bytes), pointer(at));
            Ok(())
        };
        let zero = Span {
            va: self.scratch.gpu_va,
            bytes: 8,
        };
        link(320, self.scratch, p.stream())?;
        link(328, self.indices, p.indices())?;
        link(336, self.scratch, zero)?;
        if let Some(window) = p.vertices() {
            link(360, self.vertices, window)?;
        } else {
            link(360, self.scratch, zero)?;
        }
        link(376, self.scratch, p.status())?;
        Ok((space, chain))
    }
}

fn verify(
    p: &Prepared,
    arena: &mut [u8],
    read_job: impl FnOnce(&mut [u8]) -> io::Result<()>,
    mut read_scratch: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    if arena.len() != SCRATCH_BYTES as usize {
        return Err(invalid("invalid gather postflight storage"));
    }
    let mut job = [0; COMPUTE_BYTES];
    read_job(&mut job)?;
    let after = STREAM_OFFSET + p.stream().bytes;
    let (prefix, rest) = arena.split_at_mut(STREAM_OFFSET as usize);
    let suffix = &mut rest[p.stream().bytes as usize..];
    read_scratch(0, prefix)?;
    read_scratch(after, suffix)?;
    p.completed_parts(&job, prefix, suffix)
        .map_err(io::Error::other)
}

impl Device {
    /// Gather one batch after its producers have retired. The caller must
    /// provide private native scratch of at least SCRATCH_BYTES. Positions
    /// begin at STREAM_OFFSET and have byte stride 8. Reuse is allowed only
    /// when the draw consuming this stream has also retired.
    pub fn gather_vertices(
        &self,
        indices: &Buffer,
        vertices: &Buffer,
        scratch: &Buffer,
        r: VertexGather,
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if [indices, vertices, scratch]
            .iter()
            .any(|b| b.file_id() != self.id() || !b.address_data())
            || scratch.is_imported()
            || scratch.shares_image(indices)
            || scratch.shares_image(vertices)
        {
            return Err(invalid("invalid gather sources or scratch"));
        }
        let buffers = Buffers {
            indices: indices.mapping(),
            vertices: vertices.mapping(),
            scratch: scratch.mapping(),
        };
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(CODE_BYTES as u32, MemoryKind::Code)?;
        let prepared = buffers.prepare(r, job.mapping(), code.mapping())?;
        let (space, chain) = buffers.graph(r, job.mapping(), code.mapping(), &prepared)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        let mut arena = Vec::new();
        arena
            .try_reserve_exact(SCRATCH_BYTES as usize)
            .map_err(io::Error::other)?;
        arena.resize(SCRATCH_BYTES as usize, 0);
        prepared.initialize(&mut arena).map_err(io::Error::other)?;
        let used = prepared.vertices().is_some();
        let inputs = [indices, vertices];
        let reads = SampleReads::acquire(
            &inputs[..1 + usize::from(used && !vertices.shares_image(indices))],
        )?;
        let writer = RenderWrite::reserve(scratch)?;
        scratch.write_with(0, &arena, Some(writer.guard()?))?;
        job.write(0, prepared.job())?;
        code.write(0, prepared.code())?;
        let verify_job = job.clone();
        let verify_scratch = scratch.clone();
        let pin = writer.clone();
        let mut read = crate::timing::job_reader(self);
        let check = Box::new(move || {
            verify(
                &prepared,
                &mut arena,
                |header| read(&verify_job, header),
                |at, out| verify_scratch.read_with(at, out, Some(pin.guard()?)),
            )
        });
        let bos = [&job, &code, scratch, indices, vertices];
        let n = 4 + usize::from(used && indices.handle() != vertices.handle());
        self.submit_checked(
            &checked,
            &bos[..n],
            &[],
            Stage::VertexTiler,
            ImageUse::Gather(reads, writer),
            None,
            Some(check),
        )
    }
}
