//! Device-scope storage visibility across separately submitted JS1 jobs.
//! Linux v7.1.2 drivers/gpu/drm/panfrost/panfrost_job.c:235-249 requests
//! START/END_FLUSH_CLEAN_INVALIDATE per job, including the G31 flush-ID
//! optimization. A link between descriptors within a single job would not
//! cross that boundary. panfrost_drv.c:268-277 consumes the explicit fence.
use crate::{
    Buffer, Device, Dispatch1D, Fence, invalid,
    records::{Launch, Prepared, Program},
    submit::{self, ImageUse, RenderWrite},
};
use g31_bifrost::visibility::Step;
use std::io;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Phase {
    First,
    Final,
}

pub(super) fn steps(producer: bool) -> [Step; 2] {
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
        let [head, tail] = steps(producer).map(|step| Launch {
            grid,
            offset,
            program: Program::Visibility(step, params),
        });
        let target = buffer.mapping();
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        head.span(target)?;
        self.submit_visibility_pair(buffer, deps, || {
            Ok([head.prepare(self, target)?, tail.prepare(self, target)?])
        })
    }

    pub(super) fn submit_visibility_pair(
        &self,
        buffer: &Buffer,
        deps: &[&Fence],
        prepare: impl FnOnce() -> io::Result<[Prepared; 2]>,
    ) -> io::Result<Fence> {
        let mut reservations = self.reserve_visibility()?.into_iter();
        // Preflight both chains before submitting either. Allocation, shader
        // validation or upload failure cannot leave an accepted prefix.
        let [first, last] = prepare()?;
        let a = first.space.check(&first.chain).map_err(io::Error::other)?;
        let b = last.space.check(&last.chain).map_err(io::Error::other)?;
        sequence(buffer, deps, |phase, waits, usage| {
            let (job, chain) = match phase {
                Phase::First => (&first, &a),
                Phase::Final => (&last, &b),
            };
            job.submit(self, chain, buffer, waits, usage, reservations.next())
        })
    }
}
