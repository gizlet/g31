//! JS1 compute transfers. The GPU reads both storage operands directly.
//! vkCmdUpdateBuffer alone needs a private, immutable upload snapshot.
mod rows;
use crate::submit::RenderWrite;
use crate::{Buffer, Device, Fence, MemoryKind, invalid};
use g31_bifrost::{
    COMPUTE_BYTES, JobHeader, JobType,
    blit::{Blit, CODE_BYTES, Source},
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
pub(super) use rows::Rows;
use std::{io, sync::Arc};

enum Access {
    Transfer,
    RenderSnapshot(Option<Arc<RenderWrite>>),
}

#[derive(Clone, Copy, Debug)]
pub enum BufferTransfer<'a> {
    Copy { buffer: &'a Buffer, offset: u64 },
    Fill(u32),
    Update(&'a [u8]),
}

/// One 4-byte-aligned GPU buffer-to-buffer copy in a batched JS1 submission.
#[derive(Clone, Copy, Debug)]
pub struct BatchCopy<'a> {
    pub src: &'a Buffer,
    pub src_offset: u64,
    pub dst: &'a Buffer,
    pub dst_offset: u64,
    pub bytes: u64,
}

fn address(m: Mapping, offset: u64, bytes: u64) -> io::Result<u64> {
    if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > m.size) {
        return Err(invalid("buffer transfer outside allocation"));
    }
    m.gpu_va
        .checked_add(offset)
        .ok_or_else(|| invalid("invalid buffer address"))
}

struct Plan {
    work: Blit,
    dst: (Mapping, u64),
    src: Option<(Mapping, u64)>,
    pattern: u32,
}

// Reconstruct the invocation count from the actual packed JM shifts.
// A stale stride or group count would let the shader escape a checked
// pointer even when the base VA and descriptor graph are correct.
fn check_dispatch(g: &[u8; COMPUTE_BYTES], width: u64, bytes: u64) -> io::Result<()> {
    let word = |i: usize| u32::from_le_bytes(g[i..i + 4].try_into().unwrap());
    let packed = word(32);
    let shifts = word(36);
    let x = (shifts >> 10) & 63;
    let y = (shifts >> 16) & 63;
    if x > 6
        || !(x..=22).contains(&y)
        || shifts & 31 != x
        || (shifts >> 5) & 31 != x
        || (shifts >> 22) & 63 != y
        || shifts >> 28 != x
        || packed >> y != 0
    {
        return Err(invalid("invalid transfer invocation shifts"));
    }
    let local = (packed & ((1 << x) - 1)) + 1;
    let groups = (packed >> x) + 1;
    if groups > 65535
        || u64::from(local) * u64::from(groups) * width != bytes
        || word(40) != (local.ilog2() + 3) << 26
        || word(64) != 3
        || word(208) != 0x2000
        || word(240) != 0x19000
        || word(260) != 31
        || u64::from(word(336)) != width
        || word(340) != 0
    {
        return Err(invalid("invalid transfer invocation extent"));
    }
    Ok(())
}

impl Plan {
    fn new(
        dst: (Mapping, u64),
        src: Option<(Mapping, u64)>,
        pattern: u32,
        bytes: u64,
    ) -> io::Result<Self> {
        let to = address(dst.0, dst.1, bytes)?;
        let from = match src {
            Some((m, at)) => {
                if m.file != dst.0.file || (m.handle == dst.0.handle && m != dst.0) {
                    return Err(invalid("foreign or stale copy source"));
                }
                Source::Copy(address(m, at, bytes)?)
            }
            None => Source::Fill(pattern),
        };
        let work = Blit::new(from, to, bytes).map_err(io::Error::other)?;
        Ok(Self {
            work,
            dst,
            src,
            pattern,
        })
    }

    fn graph(
        &self,
        job: Mapping,
        code: Mapping,
        image: &[[u8; COMPUTE_BYTES]],
    ) -> io::Result<(AddressSpace, Chain)> {
        Self::chain(std::slice::from_ref(self), job, code, image)
    }

    // A strided copy chains multiple disjoint row blits. Validate every
    // invocation extent and pointer against its own row, including tails.
    fn chain(
        plans: &[Plan],
        job: Mapping,
        code: Mapping,
        image: &[[u8; COMPUTE_BYTES]],
    ) -> io::Result<(AddressSpace, Chain)> {
        let first = plans
            .first()
            .ok_or_else(|| invalid("missing transfer run"))?;
        let chunks = || {
            plans
                .iter()
                .flat_map(|p| p.work.chunks().map(move |c| (p, c)))
        };
        if image.len() > u16::MAX as usize || image.len() != chunks().count() {
            return Err(invalid("wrong transfer chain length"));
        }
        code.executable(0, CODE_BYTES as u64)
            .map_err(io::Error::other)?;
        let mut space = AddressSpace::new(job.file);
        let jobs = space.insert(job).map_err(io::Error::other)?;
        let shader = space.insert(code).map_err(io::Error::other)?;
        let dst = space.insert(first.dst.0).map_err(io::Error::other)?;
        let src = first
            .src
            .map(|(m, _)| space.insert(m))
            .transpose()
            .map_err(io::Error::other)?;
        let mut chain = Chain::new(Address::new(jobs, 0, 192));
        for (i, (g, (plan, chunk))) in image.iter().zip(chunks()).enumerate() {
            if plan.dst.0 != first.dst.0
                || plan.src.map(|s| s.0) != first.src.map(|s| s.0)
                || plan.work.element_bytes() != first.work.element_bytes()
            {
                return Err(invalid("mixed transfer chain resources"));
            }
            check_dispatch(g, plan.work.element_bytes(), chunk.bytes)?;
            let header = JobHeader::decode(g).map_err(io::Error::other)?;
            if header.kind != JobType::Compute
                || !header.barrier
                || !crate::probe::fresh(header)
                || header.index as usize != i + 1
                || header.dependencies != [i as u16, 0]
            {
                return Err(invalid("invalid transfer compute header"));
            }
            let at = |off, len| Address::new(jobs, (i * COMPUTE_BYTES) as u64 + off, len);
            let root = at(0, 192);
            let rsd = at(192, 64);
            let push = at(320, 24);
            let ptr = |n: usize| u64::from_le_bytes(g[n..n + 8].try_into().unwrap());
            if i + 1 < image.len() {
                chain.reference(root, at(COMPUTE_BYTES as u64, 192), header.next);
            } else if header.next != 0 {
                return Err(invalid("unterminated transfer chain"));
            }
            chain.reference(root, push, ptr(112));
            chain.reference(root, rsd, ptr(120));
            chain.reference(root, at(256, 32), ptr(176));
            chain.reference(rsd, Address::new(shader, 0, CODE_BYTES as u64), ptr(192));
            chain.reference(
                push,
                Address::new(dst, plan.dst.1 + chunk.offset, chunk.bytes),
                ptr(320),
            );
            if let (Some(bo), Some((_, start))) = (src, plan.src) {
                chain.reference(
                    push,
                    Address::new(bo, start + chunk.offset, chunk.bytes),
                    ptr(328),
                );
            } else if ptr(328) != u64::from(plan.pattern) {
                return Err(invalid("incorrect transfer fill pattern"));
            }
        }
        Ok((space, chain))
    }
}

impl Device {
    /// Submit one JS1 chain and publish its fence. Copies are byte
    /// addressable. Fill and update require 32-bit alignment. Update data
    /// is borrowed only until return. The retirement service owns staging.
    pub fn transfer_buffer(
        &self,
        source: BufferTransfer<'_>,
        dst: &Buffer,
        offset: u64,
        bytes: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.blit(source, dst, offset, bytes, deps, Access::Transfer)
    }

    /// Coalesce multiple independent 4-byte-aligned buffer copies into a
    /// single JS1 compute submission (1 ioctl, 1 sync_file, 1 IRQ).
    pub fn transfer_buffers_batch(
        &self,
        copies: &[BatchCopy<'_>],
        deps: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        if copies.is_empty() {
            return Err(invalid("empty batch buffer transfer"));
        }
        if crate::triangle::batch::strict_audit() || self.1.trace.is_some() {
            return Err(crate::unsupported(
                "batched transfer bypassed under strict audit/trace",
            ));
        }
        if copies.len() == 1 && owned_writes.is_empty() {
            let c = copies[0];
            return self.transfer_buffer(
                BufferTransfer::Copy {
                    buffer: c.src,
                    offset: c.src_offset,
                },
                c.dst,
                c.dst_offset,
                c.bytes,
                deps,
            );
        }
        let mut plans = Vec::with_capacity(copies.len());
        let mut total_chunks = 0usize;
        let mut writers: Vec<&Buffer> = Vec::with_capacity(copies.len());
        let mut readers: Vec<&Buffer> = Vec::with_capacity(copies.len());
        for c in copies {
            if c.src.file_id() != self.id()
                || c.dst.file_id() != self.id()
                || !c.src.transfer_data()
                || !c.dst.transfer_data()
                || c.src.handle() == c.dst.handle()
                || !(c.src_offset | c.dst_offset | c.bytes).is_multiple_of(4)
            {
                return Err(invalid("invalid batched copy operand"));
            }
            let plan = Plan::new(
                (c.dst.mapping(), c.dst_offset),
                Some((c.src.mapping(), c.src_offset)),
                0,
                c.bytes,
            )?;
            if plan.work.element_bytes() != 4 {
                return Err(invalid("batched copy requires 4-byte alignment"));
            }
            total_chunks += plan.work.chunks().count();
            plans.push(plan);
            if !writers.iter().any(|b| b.handle() == c.dst.handle()) {
                writers.push(c.dst);
            }
            if !readers.iter().any(|b| b.handle() == c.src.handle()) {
                readers.push(c.src);
            }
        }
        // Reject a copy batch where one copy writes a BO that another reads.
        if writers
            .iter()
            .any(|w| readers.iter().any(|r| w.shares_image(r)))
        {
            return Err(invalid("batched copy has overlapping read/write BOs"));
        }
        if total_chunks > u16::MAX as usize {
            return Err(invalid("batched copy chain too long"));
        }
        let job_bytes = (total_chunks * COMPUTE_BYTES) as u32;
        let code = {
            let mut guard = self.0.copy4_code.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bo) = guard.as_ref() {
                bo.clone()
            } else {
                let code_bytes = plans[0].work.code();
                let bo = self.allocate(CODE_BYTES as u32, MemoryKind::Code)?;
                bo.write(0, &code_bytes)?;
                *guard = Some(bo.clone());
                bo
            }
        };
        let job = match self
            .1
            .pool
            .as_ref()
            .and_then(|p| p.take_data_buffer(self, job_bytes))
        {
            Some(bo) => bo,
            None => self.allocate(job_bytes, MemoryKind::Data)?,
        };
        let encode_into = |image: &mut [[u8; COMPUTE_BYTES]]| -> io::Result<()> {
            let mut cursor = 0usize;
            for plan in &plans {
                let n = plan.work.chunks().count();
                let sub_va = job.gpu_va() + (cursor * COMPUTE_BYTES) as u64;
                plan.work
                    .encode(sub_va, code.gpu_va(), &mut image[cursor..cursor + n])
                    .map_err(io::Error::other)?;
                // Re-index job headers across the combined chain; independent copies
                // clear barrier + dep so Mali-G31 MP2 runs them concurrently.
                for k in 0..n {
                    let idx = cursor + k;
                    let rec = &mut image[idx];
                    let flags = if k == 0 { 0x009u32 } else { 0x109u32 };
                    rec[16..20].copy_from_slice(&(((idx as u32 + 1) << 16) | flags).to_le_bytes());
                    let dep = if k == 0 { 0u32 } else { idx as u32 };
                    rec[20..24].copy_from_slice(&dep.to_le_bytes());
                    let next_va = if idx + 1 < total_chunks {
                        job.gpu_va() + ((idx + 1) * COMPUTE_BYTES) as u64
                    } else {
                        0
                    };
                    rec[24..32].copy_from_slice(&next_va.to_le_bytes());
                }
                cursor += n;
            }
            Ok(())
        };
        if total_chunks <= 16 {
            let mut stack = [[0u8; COMPUTE_BYTES]; 16];
            let slice = &mut stack[..total_chunks];
            encode_into(slice)?;
            job.write(0, slice.as_flattened())?;
        } else {
            let mut image = vec![[0u8; COMPUTE_BYTES]; total_chunks];
            encode_into(&mut image)?;
            job.write(0, image.as_flattened())?;
        }
        let fence = self.submit_compute_batch_fast(
            job.gpu_va(),
            (&[], vec![job.clone(), code]),
            &writers,
            crate::submit::Readers {
                images: &readers,
                beside_others: false,
            },
            owned_writes,
            deps,
        )?;
        if let Some(pool) = self.1.pool.as_ref() {
            pool.retire_data_buffer(job, &fence);
        }
        Ok(fence)
    }

    /// The render pass owns the source exclusively from load to final
    /// writeback. Copy its exact bytes into a private BO, including the
    /// packed depth/stencil bits. JS1 retains both BOs through retirement.
    pub(super) fn snapshot_writeback(
        &self,
        buffer: &Buffer,
        offset: u32,
        bytes: u32,
        deps: &[&Fence],
        pin: Option<Arc<RenderWrite>>,
    ) -> io::Result<(Buffer, Fence)> {
        let target = self.allocate(bytes, MemoryKind::Data)?;
        target.set_storage_layout(buffer.storage_layout());
        let copied = self.blit(
            BufferTransfer::Copy {
                buffer,
                offset: u64::from(offset),
            },
            &target,
            0,
            u64::from(bytes),
            deps,
            Access::RenderSnapshot(pin),
        )?;
        Ok((target, copied))
    }

    fn blit(
        &self,
        source: BufferTransfer<'_>,
        dst: &Buffer,
        offset: u64,
        bytes: u64,
        deps: &[&Fence],
        access: Access,
    ) -> io::Result<Fence> {
        if dst.file_id() != self.id() || !dst.transfer_data() {
            return Err(invalid("invalid buffer transfer destination"));
        }
        address(dst.mapping(), offset, bytes)?;
        let staging;
        let (src, pattern) = match source {
            BufferTransfer::Copy { buffer, offset } => {
                if buffer.file_id() != self.id() || !buffer.transfer_data() {
                    return Err(invalid("invalid buffer transfer source"));
                }
                (Some((buffer, offset)), 0)
            }
            BufferTransfer::Fill(value) => (None, value),
            BufferTransfer::Update(data) => {
                update_range(offset, bytes, data.len())?;
                staging = self.allocate(bytes as u32, MemoryKind::Data)?;
                staging.write(0, data)?;
                (Some((&staging, 0)), 0)
            }
        };
        let plan = Plan::new(
            (dst.mapping(), offset),
            src.map(|(b, at)| (b.mapping(), at)),
            pattern,
            bytes,
        )?;
        let count = plan.work.chunks().count();
        let job_bytes = (count * COMPUTE_BYTES) as u32;
        let code_bytes = plan.work.code();
        let (pooled_job, pooled_code) = self.1.pool.as_ref().map_or((None, None), |p| {
            p.take_transfer_buffers(self, job_bytes, &code_bytes)
        });
        let job = match pooled_job {
            Some(bo) => bo,
            None => self.allocate(job_bytes, MemoryKind::Data)?,
        };
        let (code, code_hit) = match pooled_code {
            Some((bo, hit)) => (bo, hit),
            None => (self.allocate(CODE_BYTES as u32, MemoryKind::Code)?, false),
        };
        let fast_transfer = matches!(access, Access::Transfer)
            && !crate::triangle::batch::strict_audit()
            && self.1.trace.is_none();
        let source = src.map(|(b, _)| b).filter(|b| b.handle() != dst.handle());
        let fence = if fast_transfer {
            if count == 1 {
                let mut single = [[0u8; COMPUTE_BYTES]; 1];
                plan.work
                    .encode(job.gpu_va(), code.gpu_va(), &mut single)
                    .map_err(io::Error::other)?;
                if !code_hit {
                    code.write(0, &code_bytes)?;
                }
                job.write(0, &single[0])?;
            } else {
                let mut image = Vec::new();
                image.try_reserve_exact(count).map_err(io::Error::other)?;
                image.resize(count, [0; COMPUTE_BYTES]);
                plan.work
                    .encode(job.gpu_va(), code.gpu_va(), &mut image)
                    .map_err(io::Error::other)?;
                if !code_hit {
                    code.write(0, &code_bytes)?;
                }
                job.write(0, image.as_flattened())?;
            }
            let readers = crate::submit::Readers {
                images: source.as_slice(),
                beside_others: false,
            };
            let kept = (&[][..], vec![job.clone(), code.clone()]);
            self.submit_compute_batch_fast(job.gpu_va(), kept, &[dst], readers, &[], deps)?
        } else {
            let mut image = Vec::new();
            image.try_reserve_exact(count).map_err(io::Error::other)?;
            image.resize(count, [0; COMPUTE_BYTES]);
            plan.work
                .encode(job.gpu_va(), code.gpu_va(), &mut image)
                .map_err(io::Error::other)?;
            let (space, chain) = plan.graph(job.mapping(), code.mapping(), &image)?;
            let checked = space.check(&chain).map_err(io::Error::other)?;
            if !code_hit {
                code.write(0, &code_bytes)?;
            }
            job.write(0, image.as_flattened())?;
            match access {
                Access::Transfer => {
                    self.submit_transfer(&checked, &job, &code, dst, source, deps)?
                }
                Access::RenderSnapshot(pin) => {
                    // The source already belongs to this render pass, so taking a
                    // new image_read here would conflict with its own writer.
                    let src = source.ok_or_else(|| invalid("missing render snapshot source"))?;
                    self.submit_inner(
                        &checked,
                        &[&job, &code, dst, src],
                        deps,
                        crate::Stage::VertexTiler,
                        crate::submit::ImageUse::Snapshot(dst, pin),
                    )?
                }
            }
        };
        if let Some(pool) = self.1.pool.as_ref() {
            pool.retire_transfer_buffers(job, code, &code_bytes, &fence);
        }
        Ok(fence)
    }
}

fn update_range(offset: u64, bytes: u64, len: usize) -> io::Result<()> {
    if len as u64 != bytes || !(4..=65536).contains(&bytes) || !(bytes | offset).is_multiple_of(4) {
        return Err(invalid("invalid buffer update"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapping(id: u32) -> Mapping {
        Mapping {
            file: 7,
            handle: id,
            generation: u64::from(id),
            gpu_va: u64::from(id + 1) << 24,
            size: 4096,
            reservation: u64::from(id),
            bda: false,
        }
    }
    fn records(plan: &Plan) -> Vec<[u8; COMPUTE_BYTES]> {
        let mut out = vec![[0; COMPUTE_BYTES]; plan.work.chunks().count()];
        plan.work
            .encode(mapping(1).gpu_va, mapping(2).gpu_va, &mut out)
            .unwrap();
        out
    }
    fn valid(plan: &Plan, out: &[[u8; COMPUTE_BYTES]]) -> bool {
        plan.graph(mapping(1), mapping(2), out)
            .is_ok_and(|(s, chain)| s.check(&chain).is_ok())
    }
    #[test]
    fn both_copy_jobs_are_covered_by_exact_immutable_ranges() {
        let p = Plan::new((mapping(3), 4096 - 513), Some((mapping(4), 1)), 0, 513).unwrap();
        let mut out = records(&p);
        assert_eq!(out.len(), 2);
        let (s, c) = p.graph(mapping(1), mapping(2), &out).unwrap();
        assert_eq!(s.check(&c).unwrap().handles(), &[1, 2, 3, 4]);
        for i in 0..2 {
            for at in [
                0, 16, 17, 18, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 260, 320, 324,
                328, 332, 336, 340,
            ] {
                out[i][at] ^= 1;
                assert!(!valid(&p, &out), "mutation in job {i}, offset {at}");
                out[i][at] ^= 1;
            }
        }
        assert!(!valid(&p, &out[..1]));
        assert!(valid(&p, &out));
        for job in [
            Mapping {
                file: 8,
                ..mapping(1)
            },
            Mapping {
                size: 576 + 343,
                ..mapping(1)
            },
        ] {
            assert!(
                !p.graph(job, mapping(2), &out)
                    .is_ok_and(|(s, c)| s.check(&c).is_ok())
            );
        }
    }

    #[test]
    fn fill_and_disjoint_copy_share_one_data_handle() {
        for src in [None, Some((mapping(3), 1024))] {
            let p = Plan::new((mapping(3), 0), src, 0x7f0023e4, 1024).unwrap();
            let mut out = records(&p);
            let (s, c) = p.graph(mapping(1), mapping(2), &out).unwrap();
            assert_eq!(s.check(&c).unwrap().handles(), &[1, 2, 3]);
            out[0][328] ^= 4;
            assert!(!valid(&p, &out));
        }
    }

    #[test]
    fn reject_mixed_generations_aliases_and_truncated_buffers() {
        for (src, offset) in [
            (mapping(3), 1023),
            (
                Mapping {
                    file: 8,
                    ..mapping(4)
                },
                0,
            ),
            (
                Mapping {
                    generation: 17,
                    ..mapping(3)
                },
                1024,
            ),
            (mapping(4), 3073),
            (mapping(4), u64::MAX),
        ] {
            assert!(Plan::new((mapping(3), 0), Some((src, offset)), 0, 1024).is_err());
        }
        for (offset, bytes) in [
            (0, 0),
            (0, 4097),
            (1, 4),
            (0, 3),
            (u64::MAX, 4),
            (8, u64::MAX),
        ] {
            assert!(Plan::new((mapping(3), offset), None, 1, bytes).is_err());
        }
        assert!(update_range(4, 65536, 65536).is_ok());
        for (at, n, len) in [
            (1, 4, 4),
            (0, 3, 3),
            (0, 0, 0),
            (0, 65540, 65540),
            (4, 16, 15),
        ] {
            assert!(update_range(at, n, len).is_err());
        }
    }
}
