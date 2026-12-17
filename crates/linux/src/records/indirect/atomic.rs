//! One initialized SSBO. Every invocation modifies the same first
//! word. Only the optional old values have a per-invocation footprint.
use super::*;
use crate::{AtomicOperation, AtomicProgram};
use g31_bifrost::atomic::Guarded;

fn validate(program: AtomicProgram) -> io::Result<()> {
    if program.op != AtomicOperation::CompSwap && program.compare != 0 {
        return Err(invalid("unexpected atomic comparison operand"));
    }
    Ok(())
}

fn span(program: AtomicProgram, output: Output) -> io::Result<(u64, u64)> {
    validate(program)?;
    let base = output.base()?;
    let bytes = program.output_bytes(output.grid);
    if bytes > output.range {
        return Err(invalid("incomplete atomic result storage"));
    }
    Ok((base, bytes))
}

#[cfg(test)]
fn graph(
    program: AtomicProgram,
    output: Output,
    job: Mapping,
    shader: Mapping,
    image: &Job,
    code: &[u8],
) -> io::Result<(AddressSpace, Chain)> {
    graph_sink(program, output, job, shader, image, code, None)
}

fn graph_sink(
    program: AtomicProgram,
    output: Output,
    job: Mapping,
    shader: Mapping,
    image: &Job,
    code: &[u8],
    sink: Option<Mapping>,
) -> io::Result<(AddressSpace, Chain)> {
    let (bytes, expected, binary) = if let Some(sink) = sink {
        let guard = Guarded::new(output.grid, output.range).map_err(io::Error::other)?;
        if sink.bda
            || sink.size < guard.sink_bytes()
            || sink.generation == 0
            || guard.output_bytes() != output.range & !3
            || guard.output_bytes() + guard.sink_bytes() != program.output_bytes(output.grid)
        {
            return Err(invalid("invalid atomic scratch"));
        }
        (
            guard.output_bytes(),
            guard.job(
                program,
                job.gpu_va,
                shader.gpu_va,
                output.base()?,
                sink.gpu_va,
            ),
            guard.code(program).map_err(io::Error::other)?,
        )
    } else {
        let (base, bytes) = span(program, output)?;
        (
            bytes,
            program.job(job.gpu_va, shader.gpu_va, output.grid, base),
            program.code(),
        )
    };
    if job.size < COMPUTE_BYTES as u64
        || job.bda
        || shader.bda
        || image != &expected.map_err(io::Error::other)?
        || code != binary
    {
        return Err(invalid("invalid atomic job or shader"));
    }
    let mut space = AddressSpace::new(job.file);
    let roles = [job, shader, output.target];
    for (i, &bo) in roles.iter().enumerate() {
        if bo.generation == 0
            || roles[..i]
                .iter()
                .any(|other| bo.handle == other.handle || bo.reservation == other.reservation)
        {
            return Err(invalid(
                "atomic control and output storage must be distinct",
            ));
        }
        space.insert(bo).map_err(io::Error::other)?;
    }
    let mut chain = Chain::new(Address::new(job.bo(), 0, 192));
    graph::descriptor(&mut chain, job, shader, code.len() as u64, image)?;
    chain.reference(
        Address::new(job.bo(), 320, 256),
        Address::new(output.target.bo(), output.offset, bytes),
        graph::load(image, 320),
    );
    if let Some(sink) = sink {
        if roles
            .iter()
            .any(|bo| bo.handle == sink.handle || bo.reservation == sink.reservation)
        {
            return Err(invalid("aliased atomic scratch"));
        }
        space.insert(sink).map_err(io::Error::other)?;
        chain.reference(
            Address::new(job.bo(), 320, 256),
            Address::new(sink.bo(), 0, program.output_bytes(output.grid) - bytes),
            graph::load(image, 344),
        );
    }
    Ok((space, chain))
}

// After the Linux header audit, only the JM status can differ.
// Never inspect or reapply the user's atomic result.
pub(super) fn check_direct(expected: &Job, actual: &Job) -> io::Result<()> {
    if actual[0] != 1 || actual[1..] != expected[1..] {
        return Err(invalid("incomplete or corrupted compute job"));
    }
    Ok(())
}

pub(super) fn validate_indirect(
    program: AtomicProgram,
    b: Bindings,
    plan: Plan,
    refs: &v7::References,
    image: &Job,
) -> io::Result<()> {
    validate(program)?;
    let (groups, local) = plan.grid().dimensions();
    if plan.is_atomic_unbound() && (b.range != 4 || b.offset != 0 || b.dest.bda) {
        return Err(invalid("invalid private atomic placeholder"));
    }
    let expected = if let Some(robust) = plan.atomic_robust() {
        let logical = if plan.is_atomic_unbound() { 1 } else { b.range };
        Plan::atomic_vk(local, logical, program.return_values, robust)
    } else if plan.is_atomic_unbound() {
        Plan::atomic_unbound(local, program.return_values)
    } else {
        Plan::atomic(local, b.range, program.return_values)
    }
    .map_err(io::Error::other)?;
    let per_group = 4 * u64::from(local);
    let robust = plan.atomic_robust() == Some(true);
    let limit = if robust {
        65535
    } else if plan.is_atomic_unbound() {
        0
    } else if program.return_values {
        (b.range.saturating_sub(4) / per_group).min(65535)
    } else {
        65535
    };
    let total = if program.return_values {
        4 + per_group * limit
    } else {
        4
    };
    let bytes = total.min(b.range & !3);
    let scratch = total - bytes;
    let operands = u64::from(program.step) | (u64::from(program.compare) << 32);
    // A zero limit admits NULL only. Its descriptor has one placeholder group.
    if plan != expected
        || u64::from(groups) != limit.max(1)
        || graph::load(image, 328) != operands
        || refs.output_bytes != bytes
        || refs.sink_bytes != scratch
        || scratch != 0
            && (graph::load(image, 344) != refs.addresses.sink
                || graph::load(image, 352) != bytes / 4 - 1)
        || !refs.sink_refs.is_empty()
        || b.dest.handle == b.args.handle
        || b.dest.reservation == b.args.reservation
    {
        return Err(invalid("invalid indirect atomic footprint"));
    }
    Ok(())
}

impl Device {
    /// The caller supplies a private destination seeded with the current
    /// buffer contents. The fence includes the private JM writeback check.
    pub fn dispatch_atomic(
        &self,
        program: AtomicProgram,
        grid: Dispatch1D,
        dest: &Buffer,
        offset: u64,
        range: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_atomic_vk(program, grid, dest, offset, range, false, deps)
    }

    fn submit_atomic(
        &self,
        program: AtomicProgram,
        output: Output,
        dest: &Buffer,
        guard: Option<Guarded>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let (base, code, sink) = if let Some(guard) = guard {
            (
                output.base()?,
                guard.code(program).map_err(io::Error::other)?,
                Some(self.allocate(guard.sink_bytes() as u32, MemoryKind::Data)?),
            )
        } else {
            (span(program, output)?.0, program.code(), None)
        };
        let shader = self.allocate(
            u32::try_from(code.len()).map_err(|_| invalid("oversized atomic shader"))?,
            MemoryKind::Code,
        )?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let image = match (guard, sink.as_ref()) {
            (Some(g), Some(s)) => g.job(program, job.gpu_va(), shader.gpu_va(), base, s.gpu_va()),
            (None, None) => program.job(job.gpu_va(), shader.gpu_va(), output.grid, base),
            _ => return Err(invalid("inconsistent atomic scratch")),
        }
        .map_err(io::Error::other)?;
        let (space, chain) = graph_sink(
            program,
            output,
            job.mapping(),
            shader.mapping(),
            &image,
            &code,
            sink.as_ref().map(Buffer::mapping),
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        job.write(0, &image)?;
        shader.write(0, &code)?;
        let audit = job.clone();
        let mut read = crate::timing::job_reader(self);
        let check = Box::new(move || {
            let mut actual = [0; COMPUTE_BYTES];
            read(&audit, &mut actual)?;
            check_direct(&image, &actual)
        });
        let buffers = [&job, &shader, dest, sink.as_ref().unwrap_or(dest)];
        self.submit_checked(
            &checked,
            &buffers[..3 + usize::from(sink.is_some())],
            deps,
            Stage::VertexTiler,
            ImageUse::Transfer(dest, None),
            None,
            Some(check),
        )
    }

    /// Load the command on JS1. Every nonempty dispatch executes its full
    /// requested grid or fails. A NULL launch leaves the seed unchanged.
    /// With a zero logical range, supply a private four-byte placeholder
    /// at offset zero. Only a valid empty command can succeed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Separate output and GPU command windows"
    )]
    pub fn dispatch_atomic_indirect(
        &self,
        program: AtomicProgram,
        local: u32,
        dest: &Buffer,
        offset: u64,
        range: u64,
        args: &Buffer,
        args_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let bytes = if range == 0 { 4 } else { range };
        let bindings = Bindings::new(self, dest, offset, bytes, args, args_offset)?;
        validate(program)?;
        if args.shares_image(dest) {
            return Err(invalid("atomic output aliases its command"));
        }
        let plan = if range == 0 {
            if offset != 0 {
                return Err(invalid("private atomic placeholder requires zero offset"));
            }
            Plan::atomic_unbound(local, program.return_values)
        } else {
            Plan::atomic(local, range, program.return_values)
        }
        .map_err(|_| invalid("invalid atomic grid or counter range"))?;
        self.launch_indirect(
            Consumer::Atomic(program),
            None,
            plan,
            bindings,
            dest,
            args,
            deps,
        )
    }
}

#[cfg(test)]
mod tests;
mod vulkan;
