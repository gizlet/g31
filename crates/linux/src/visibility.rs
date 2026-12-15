//! Device-scope storage visibility across separately submitted JS1 jobs.
//! Linux v7.1.2 drivers/gpu/drm/panfrost/panfrost_job.c:235-249 requests
//! START/END_FLUSH_CLEAN_INVALIDATE per job, including the G31 flush-ID
//! optimization. A link between descriptors within a single job would not
//! cross that boundary. panfrost_drv.c:268-277 consumes the explicit fence.
use crate::{
    Buffer, Device, Dispatch1D, Fence, MemoryKind, Stage, invalid, probe,
    submit::{self, ImageUse, RenderWrite},
};
use g31_bifrost::{COMPUTE_BYTES, JobHeader, JobType, isa::PREFETCH_PADDING, visibility::Step};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Phase {
    First,
    Final,
}

#[derive(Clone, Copy)]
struct Launch {
    grid: Dispatch1D,
    offset: u64,
    params: [u32; 3],
}
impl Launch {
    fn span(self, target: Mapping) -> io::Result<(u64, u64)> {
        let bytes = self.grid.output_bytes() * 4;
        let base = target
            .gpu_va
            .checked_add(self.offset)
            .ok_or(invalid("visibility base overflow"))?;
        if !self.offset.is_multiple_of(4)
            || !base.is_multiple_of(4)
            || self
                .offset
                .checked_add(bytes)
                .is_none_or(|end| end > target.size)
            || base.checked_add(bytes).is_none_or(|end| end > 1 << 32)
        {
            return Err(invalid("incomplete visibility SSBO span"));
        }
        Ok((base, bytes))
    }

    fn graph(
        self,
        step: Step,
        job: Mapping,
        code: Mapping,
        target: Mapping,
        shader: &[u8],
        image: &[u8; COMPUTE_BYTES],
    ) -> io::Result<(AddressSpace, Chain)> {
        let (base, bytes) = self.span(target)?;
        if job.bda
            || code.bda
            || job.handle == code.handle
            || target.handle == code.handle
            || target.handle == job.handle
            || [job, code, target].iter().any(|m| m.generation == 0)
            || job.size < COMPUTE_BYTES as u64
            || shader.len() <= PREFETCH_PADDING
            || !shader.len().is_multiple_of(16)
            || shader != step.code()
        {
            return Err(invalid("invalid visibility storage or executable"));
        }
        code.executable(0, shader.len() as u64)
            .map_err(io::Error::other)?;
        let word = |i: usize| u32::from_le_bytes(image[i..i + 4].try_into().unwrap());
        let pointer = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        let header = JobHeader::decode(image).map_err(io::Error::other)?;
        let (groups, local) = self.grid.dimensions();
        let x = local.next_power_of_two().ilog2();
        let y = x + groups.next_power_of_two().ilog2();
        if header.kind != JobType::Compute
            || !probe::fresh(header)
            || !header.barrier
            || header.next != 0
            || header.index != 1
            || header.dependencies != [0, 0]
            || word(32) != ((local - 1) | ((groups - 1) << x))
            || word(36) != (x | x << 5 | x << 10 | y << 16 | y << 22 | x << 28)
            || word(40) != ((local.ilog2() + 3) << 26)
            || word(64) != 3
            || word(208) != 2 << 12
            || word(240) != 0x19000
            || word(260) != 31
            || [word(328), word(332), word(336)] != self.params
            || *image
                != step
                    .job(job.gpu_va, code.gpu_va, self.grid, base, self.params)
                    .map_err(io::Error::other)?
        {
            return Err(invalid("visibility command image changed"));
        }
        let mut space = AddressSpace::new(job.file);
        let control = space.insert(job).map_err(io::Error::other)?;
        let executable = space.insert(code).map_err(io::Error::other)?;
        let ssbo = space.insert(target).map_err(io::Error::other)?;
        let root = Address::new(control, 0, 192);
        let rsd = Address::new(control, 192, 64);
        let push = Address::new(control, 320, 256);
        let mut chain = Chain::new(root);
        chain.reference(root, push, pointer(112));
        chain.reference(root, rsd, pointer(120));
        chain.reference(root, Address::new(control, 256, 32), pointer(176));
        chain.reference(
            rsd,
            Address::new(executable, 0, shader.len() as u64),
            pointer(192),
        );
        chain.reference(push, Address::new(ssbo, self.offset, bytes), pointer(320));
        Ok((space, chain))
    }

    fn prepare(self, d: &Device, step: Step, target: Mapping) -> io::Result<Prepared> {
        let (base, _) = self.span(target)?;
        let binary = step.code();
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let size = binary
            .len()
            .try_into()
            .map_err(|_| invalid("oversized visibility shader"))?;
        let code = d.allocate(size, MemoryKind::Code)?;
        let image = step
            .job(job.gpu_va(), code.gpu_va(), self.grid, base, self.params)
            .map_err(io::Error::other)?;
        let (space, chain) =
            self.graph(step, job.mapping(), code.mapping(), target, &binary, &image)?;
        code.write(0, &binary)?;
        job.write(0, &image)?;
        Ok(Prepared {
            job,
            code,
            space,
            chain,
        })
    }
}

struct Prepared {
    job: Buffer,
    code: Buffer,
    space: AddressSpace,
    chain: Chain,
}

fn steps(producer: bool) -> [Step; 2] {
    if producer {
        [Step::Payload, Step::Release]
    } else {
        [Step::Acquire, Step::Observe]
    }
}

// The second ioctl depends on the exact first fence. Its observer combines
// that predecessor's software status with its own before publishing success.
pub(super) fn sequence(
    buffer: &Buffer,
    deps: &[&Fence],
    mut submit: impl FnMut(Phase, &[&Fence], ImageUse<'_>) -> io::Result<Fence>,
) -> io::Result<Fence> {
    let writer = RenderWrite::reserve(buffer)?;
    let head = submit(
        Phase::First,
        deps,
        ImageUse::Visibility(writer.clone(), Phase::First),
    )?;
    submit(
        Phase::Final,
        &[&head],
        ImageUse::Visibility(writer, Phase::Final),
    )
}

impl Device {
    /// Each invocation owns one 16-byte [data, flag, observed, seen] record.
    /// A producer publishes the payload before incrementing the flag. A
    /// consumer samples the flag atomically before observing the payload.
    /// A prior writer to this BO must retire before this call. Listing its
    /// fence in `deps` does not transfer the exclusive write lease.
    pub fn dispatch_visibility(
        &self,
        producer: bool,
        grid: Dispatch1D,
        buffer: &Buffer,
        offset: u64,
        params: [u32; 3],
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if buffer.file_id() != self.id() || !buffer.address_data() {
            return Err(invalid("invalid or foreign visibility buffer"));
        }
        let launch = Launch {
            grid,
            offset,
            params,
        };
        let target = buffer.mapping();
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        launch.span(target)?;
        let mut reservations = self.reserve_visibility()?.into_iter();
        let [head, tail] = steps(producer);
        // Preflight both chains before submitting either. Allocation, shader
        // validation or upload failure cannot leave an accepted prefix.
        let first = launch.prepare(self, head, target)?;
        let last = launch.prepare(self, tail, target)?;
        let a = first.space.check(&first.chain).map_err(io::Error::other)?;
        let b = last.space.check(&last.chain).map_err(io::Error::other)?;
        sequence(buffer, deps, |phase, waits, usage| {
            let (job, chain) = match phase {
                Phase::First => (&first, &a),
                Phase::Final => (&last, &b),
            };
            self.submit_reserved(
                chain,
                &[&job.job, &job.code, buffer],
                waits,
                Stage::VertexTiler,
                usage,
                reservations.next(),
            )
        })
    }
}
