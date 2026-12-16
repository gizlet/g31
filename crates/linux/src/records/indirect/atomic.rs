//! One private, seeded SSBO. Every invocation modifies the same first
//! word. Only the optional old values have a per-invocation footprint.
use super::*;
use crate::{AtomicOperation, AtomicProgram};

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

fn graph(
    program: AtomicProgram,
    output: Output,
    job: Mapping,
    shader: Mapping,
    image: &Job,
    code: &[u8],
) -> io::Result<(AddressSpace, Chain)> {
    let (base, bytes) = span(program, output)?;
    if job.size < COMPUTE_BYTES as u64
        || job.bda
        || shader.bda
        || image
            != &program
                .job(job.gpu_va, shader.gpu_va, output.grid, base)
                .map_err(io::Error::other)?
        || code != program.code()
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
    Ok((space, chain))
}

// The JM status is the only mutable field of a direct atomic job.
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
    let expected = if plan.is_atomic_unbound() {
        if b.range != 4 || b.offset != 0 {
            return Err(invalid("invalid private atomic placeholder"));
        }
        Plan::atomic_unbound(local, program.return_values)
    } else {
        Plan::atomic(local, b.range, program.return_values)
    }
    .map_err(io::Error::other)?;
    // Derive the physical closure independently from the effective
    // binding. A counter by itself never limits the number of groups.
    let per_group = 4 * u64::from(local);
    let limit = if plan.is_atomic_unbound() {
        0
    } else if program.return_values {
        ((b.range - 4) / per_group).min(65535)
    } else {
        65535
    };
    let bytes = if program.return_values {
        4 + per_group * limit
    } else {
        4
    };
    let operands = u64::from(program.step) | (u64::from(program.compare) << 32);
    // A zero limit admits NULL only. Its descriptor has one placeholder group.
    if plan != expected
        || u64::from(groups) != limit.max(1)
        || graph::load(image, 328) != operands
        || refs.output_bytes != bytes
        || refs.sink_bytes != 0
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
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if dest.file_id() != self.id() || !dest.address_data() {
            return Err(invalid("invalid atomic output buffer"));
        }
        let output = Output {
            grid,
            target: dest.mapping(),
            offset,
            range,
        };
        let (base, _) = span(program, output)?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let code = program.code();
        let shader = self.allocate(
            u32::try_from(code.len()).map_err(|_| invalid("oversized atomic shader"))?,
            MemoryKind::Code,
        )?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let image = program
            .job(job.gpu_va(), shader.gpu_va(), grid, base)
            .map_err(io::Error::other)?;
        let (space, chain) = graph(
            program,
            output,
            job.mapping(),
            shader.mapping(),
            &image,
            &code,
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        job.write(0, &image)?;
        shader.write(0, &code)?;
        let audit = job.clone();
        let check = Box::new(move || {
            let mut actual = [0; COMPUTE_BYTES];
            audit.read(0, &mut actual)?;
            check_direct(&image, &actual)
        });
        self.submit_checked(
            &checked,
            &[&job, &shader, dest],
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
