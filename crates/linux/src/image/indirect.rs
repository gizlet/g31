//! The only live grid is generated on JS1. Check the helper and its
//! consumer before attaching any result to a successful software fence.
use crate::{records::indirect::HelperGraph, submit};
use g31_bifrost::image::indirect::{self as v7, ARGUMENT_BYTES, Job, Plan};

use super::*;
use std::sync::{Arc, OnceLock};

pub struct IndirectImageResult {
    fence: Fence,
    executed: Arc<OnceLock<bool>>,
}

impl IndirectImageResult {
    pub(crate) fn new(fence: &Fence, executed: Arc<OnceLock<bool>>) -> Self {
        Self {
            fence: fence.clone(),
            executed,
        }
    }

    /// Query after the associated fence. Zero-work launches have no
    /// output and must leave the destination's generation unchanged.
    pub fn executed(&self) -> io::Result<bool> {
        self.fence.status().result()?;
        self.executed
            .get()
            .copied()
            .ok_or_else(|| io::Error::other("missing indirect image completion"))
    }
}
impl Device {
    /// Dispatch against an immutable source and a private destination.
    /// Initialize the latter first, since the GPU may write only a prefix.
    /// The argument reader consumes three GPU words at a byte offset.
    #[allow(
        clippy::too_many_arguments,
        reason = "Independent source, target, GPU command and dependencies"
    )]
    pub fn dispatch_image_indirect(
        &self,
        kernel: &ImageStoreKernel,
        local: [u32; 2],
        words: &[u32],
        src: Option<ImageStoreSource<'_>>,
        dst: &Buffer,
        offset: u64,
        size: [u32; 2],
        stride: u32,
        args: &Buffer,
        args_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<(Fence, IndirectImageResult)> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let plan = Plan::new(local, size).map_err(invalid_image)?;
        let launch =
            self.image_launch(kernel, plan.grid(), words, src, dst, offset, size, stride)?;
        if args.file_id() != self.id() || !args.transfer_data() || args.shares_image(dst) {
            return Err(invalid("invalid indirect image command buffer"));
        }
        arguments(args.mapping(), args_offset)?;
        let patch_code = v7::kernel().map_err(invalid_image)?;
        let Storage {
            job,
            code,
            scratch,
            maps,
        } = launch.allocate(self, dst)?;
        let helper = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let patch = self.allocate(
            u32::try_from(patch_code.len())
                .map_err(|_| invalid("indirect image helper too large"))?,
            MemoryKind::Code,
        )?;
        let pair = Pair {
            helper: helper.mapping(),
            patch: patch.mapping(),
            args: args.mapping(),
            args_offset,
        };
        let direct = launch.prepare(maps)?;
        let prepared = plan
            .prepare(pair.addresses(maps)?, &direct)
            .map_err(invalid_image)?;
        let (space, chain) = pair.graph(
            launch,
            maps,
            Images {
                helper: prepared.helper(),
                consumer: prepared.consumer(),
                patch: patch_code,
                shader: direct.code(),
            },
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        patch.write(0, patch_code)?;
        helper.write(0, prepared.helper())?;
        code.write(0, direct.code())?;
        job.write(0, prepared.consumer())?;

        let source = src.map(|s| s.buffer);
        // Exact handle closure. Shared read domains with distinct
        // handles still pin both physical objects through retirement.
        let mut bos = [&helper, &patch, &job, &code, dst, dst, args, args];
        let mut n = 5;
        if let Some(s) = scratch.as_ref() {
            bos[n] = s;
            n += 1;
        }
        let outputs = n;
        bos[n] = args;
        n += 1;
        if let Some(s) = source
            && s.handle() != args.handle()
        {
            bos[n] = s;
            n += 1;
        }
        let usage = ImageUse::IndirectImage {
            outputs: &bos[4..outputs],
            args,
            source,
        };
        let executed = Arc::new(OnceLock::new());
        let check = completion(self, prepared, &helper, &job, executed.clone());
        let fence = self.submit_checked(
            &checked,
            &bos[..n],
            deps,
            Stage::VertexTiler,
            usage,
            None,
            Some(check),
        )?;
        let outcome = IndirectImageResult::new(&fence, executed);
        Ok((fence, outcome))
    }
}

#[derive(Clone, Copy)]
struct Pair {
    helper: Mapping,
    patch: Mapping,
    args: Mapping,
    args_offset: u64,
}
struct Images<'a> {
    helper: &'a Job,
    consumer: &'a Job,
    patch: &'a [u8],
    shader: &'a [u8],
}

fn arguments(args: Mapping, offset: u64) -> io::Result<u64> {
    if !offset.is_multiple_of(4)
        || offset
            .checked_add(ARGUMENT_BYTES)
            .is_none_or(|end| end > args.size)
    {
        return Err(invalid("image command exceeds its buffer"));
    }
    args.gpu_va
        .checked_add(offset)
        .ok_or_else(|| invalid("image command address overflow"))
}

impl Pair {
    fn addresses(self, m: Maps) -> io::Result<v7::Addresses> {
        Ok(v7::Addresses {
            helper: self.helper.gpu_va,
            helper_code: self.patch.gpu_va,
            consumer: m.job.gpu_va,
            arguments: arguments(self.args, self.args_offset)?,
        })
    }

    fn graph(
        self,
        launch: Launch<'_>,
        m: Maps,
        raw: Images<'_>,
    ) -> io::Result<(AddressSpace, Chain)> {
        // Rebuild against the current mappings and uniform bytes. This
        // catches old jobs for otherwise valid, still reachable images.
        let plan = Plan::new(launch.grid.dimensions().1, launch.size).map_err(invalid_image)?;
        let direct = launch.prepare(m)?;
        if plan.grid() != launch.grid || direct.code() != raw.shader {
            return Err(invalid("invalid indirect image template"));
        }
        let pair = plan
            .prepare(self.addresses(m)?, &direct)
            .map_err(invalid_image)?;
        pair.validate(raw.helper, raw.consumer, raw.patch)
            .map_err(invalid_image)?;

        // HelperGraph and attach reject aliases within each half. No
        // cross-half writable or executable alias is permitted either.
        let controls = [self.helper, self.patch];
        let conflicts =
            |a: Mapping, b: Mapping| a.handle == b.handle || a.reservation == b.reservation;
        for data in [Some(m.code), Some(m.dst), m.scratch].into_iter().flatten() {
            if conflicts(data, self.args) || controls.iter().any(|&c| conflicts(c, data)) {
                return Err(invalid("aliased indirect image storage"));
            }
        }
        if m.code.bda
            || m.scratch.is_some_and(|bo| bo.bda)
            || launch
                .source
                .is_some_and(|s| controls.iter().any(|&c| conflicts(c, s.bo)))
        {
            return Err(invalid("invalid indirect image private allocation"));
        }
        let mut space = AddressSpace::new(m.job.file);
        let mut chain = HelperGraph {
            helper: self.helper,
            patch: self.patch,
            args: self.args,
            arg_offset: self.args_offset,
            consumer: m.job,
        }
        .chain(&mut space, raw.helper, raw.patch.len() as u64)?;
        launch.attach(m, &direct, raw.consumer, &mut space, &mut chain)?;
        Ok((space, chain))
    }
}

// Inspect only the private JM records, never image or argument data.
// The observer retains both reader leases and every writer until this
// callback returns. A late failure overrides any provisional result.
fn completion(
    device: &Device,
    prepared: v7::Prepared,
    helper: &Buffer,
    consumer: &Buffer,
    executed: Arc<OnceLock<bool>>,
) -> submit::CompletionCheck {
    let jobs = [helper.clone(), consumer.clone()];
    let mut read = crate::timing::job_reader(device);
    Box::new(move || audit(&prepared, &executed, |i, out| read(&jobs[i], out)))
}

fn audit(
    prepared: &v7::Prepared,
    executed: &OnceLock<bool>,
    mut read: impl FnMut(usize, &mut Job) -> io::Result<()>,
) -> io::Result<()> {
    let mut helper = [0; COMPUTE_BYTES];
    let mut consumer = [0; COMPUTE_BYTES];
    read(0, &mut helper)?;
    read(1, &mut consumer)?;
    let result = prepared
        .completed(&helper, &consumer)
        .map_err(io::Error::other)?;
    executed
        .set(matches!(result, v7::Completion::Executed(_)))
        .map_err(|_| invalid("image completion already recorded"))
}

#[cfg(test)]
mod tests;
