//! Bounded dispatches for the closed, X-only SSBO programs. No program here
//! observes NumWorkgroups or communicates between workgroups. Only groups
//! whose entire output lies past the descriptor may be omitted.
use super::*;
use crate::visibility;
use g31_bifrost::robust::Plan;
use g31_compiler::ScalarKernel;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub enum RobustProgram<'a> {
    Scalar(&'a ScalarKernel, &'a [u32]),
    Indexed(&'a ScalarKernel, &'a [u32]),
    Visibility(bool, [u32; 3]),
    Subgroup,
    Ballot(BallotOperation, [u32; 2]),
    Dot(DotShape, &'a [u32]),
}

#[derive(Clone, Copy)]
pub(super) enum Kernel<'a> {
    Word(&'a ScalarKernel, &'a [u32]),
    Record(Program<'a>),
}

impl<'a> RobustProgram<'a> {
    pub(super) fn kernels(self, grid: Dispatch1D) -> io::Result<(Kernel<'a>, Option<Kernel<'a>>)> {
        let one = match self {
            Self::Scalar(kernel, values) | Self::Indexed(kernel, values) => {
                if kernel.indexed() != matches!(self, Self::Indexed(..))
                    || !kernel.indexed() && grid.dimensions() != (1, 1)
                    || values.len() != usize::from(kernel.stats().input_words)
                {
                    return Err(invalid("invalid robust scalar compute invocation"));
                }
                Kernel::Word(kernel, values)
            }
            Self::Visibility(producer, params) => {
                let [head, tail] = visibility::steps(producer)
                    .map(|step| Kernel::Record(Program::Visibility(step, params)));
                return Ok((head, Some(tail)));
            }
            Self::Subgroup => Kernel::Record(Program::Subgroup),
            Self::Ballot(op, params) => Kernel::Record(Program::Ballot(op, params)),
            Self::Dot(shape, params) => Kernel::Record(Program::Dot(shape, params)),
        };
        Ok((one, None))
    }
}

impl Kernel<'_> {
    pub(super) fn stride(self) -> io::Result<u64> {
        match self {
            Self::Word(..) => Ok(4),
            Self::Record(p) => p.stride(),
        }
    }

    // Independently require every EC0 protection point. Consecutive stores
    // advance the selected address, so only the first incomplete field
    // after real words needs another selection. Visibility computes each
    // address independently, including both sides of a returning atomic.
    pub(super) fn fields(self, plan: Plan) -> (u64, Option<u64>) {
        let words = match self {
            Self::Word(..) => 1,
            Self::Record(Program::Visibility(step, _)) => {
                return match step {
                    Step::Payload => (0, None),
                    Step::Release => (4, None),
                    Step::Acquire => (4, Some(12)),
                    Step::Observe => (0, Some(8)),
                };
            }
            Self::Record(Program::Subgroup) => 5,
            Self::Record(Program::Dot(..)) => 6,
            Self::Record(Program::Ballot(BallotOperation::Packed { .. }, _)) => 8,
            Self::Record(Program::Ballot(BallotOperation::Ballot { .. }, _)) => 19,
        };
        let first_short = plan.range() % plan.stride() / 4;
        (
            0,
            (1..words).contains(&first_short).then_some(4 * first_short),
        )
    }

    pub(super) fn code(self, plan: Plan) -> io::Result<Vec<u8>> {
        match self {
            Self::Word(k, _) => k.robust_code(plan).map_err(io::Error::other),
            Self::Record(p) => match p {
                Program::Visibility(step, _) => step.robust_code(plan),
                Program::Subgroup => subgroup::robust_code(plan),
                Program::Ballot(op, _) => op.robust_code(plan),
                Program::Dot(shape, _) => shape.robust_code(plan),
            }
            .map_err(io::Error::other),
        }
    }

    pub(super) fn image(
        self,
        job: u64,
        code: u64,
        base: u64,
        plan: Plan,
    ) -> io::Result<[u8; COMPUTE_BYTES]> {
        match self {
            Self::Word(k, values) => k
                .robust_job(job, code, base, plan, values)
                .map_err(io::Error::other),
            Self::Record(p) => match p {
                Program::Visibility(step, params) => step.robust_job(job, code, base, plan, params),
                Program::Subgroup => subgroup::robust_job(job, code, base, plan),
                Program::Ballot(op, params) => op.robust_job(job, code, base, plan, params),
                Program::Dot(shape, params) => shape.robust_job(job, code, base, plan, params),
            }
            .map_err(io::Error::other),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Output {
    pub grid: Dispatch1D,
    pub target: Mapping,
    pub offset: u64,
    pub range: u64,
}

impl Output {
    pub(super) fn base(self) -> io::Result<u64> {
        let base = self
            .target
            .gpu_va
            .checked_add(self.offset)
            .ok_or_else(|| invalid("SSBO offset overflow"))?;
        if self.range == 0
            || !self.offset.is_multiple_of(4)
            || !base.is_multiple_of(4)
            || self
                .offset
                .checked_add(self.range)
                .is_none_or(|end| end > self.target.size)
            || base.checked_add(self.range).is_none_or(|end| end > 1 << 32)
        {
            return Err(invalid("invalid robust descriptor span"));
        }
        Ok(base)
    }

    fn plan(self, kernel: Kernel<'_>, scratch: Mapping) -> io::Result<Plan> {
        self.guard(kernel.stride()?, scratch)
    }

    pub(super) fn guard(self, stride: u64, scratch: Mapping) -> io::Result<Plan> {
        let plan =
            Plan::new(self.grid, stride, self.range, scratch.gpu_va).map_err(io::Error::other)?;
        let (groups, local) = self.grid.dimensions();
        let live = self.range.div_ceil(stride * u64::from(local));
        if scratch.bda
            || scratch.generation == 0
            || scratch.size < 64 * stride
            || plan.scratch_bytes() != 64 * stride
            || live > u64::from(groups)
            || plan.grid().dimensions() != (live as u32, local)
        {
            return Err(invalid("invalid protected grid or private scratch"));
        }
        Ok(plan)
    }

    fn graph(
        self,
        kernel: Kernel<'_>,
        job: Mapping,
        code: Mapping,
        scratch: Mapping,
        shader: &[u8],
        image: &[u8; COMPUTE_BYTES],
    ) -> io::Result<(AddressSpace, Chain)> {
        let base = self.base()?;
        let plan = self.plan(kernel, scratch)?;
        let mappings = [job, code, self.target, scratch];
        if mappings.iter().enumerate().any(|(i, m)| {
            mappings[..i]
                .iter()
                .any(|n| m.handle == n.handle || m.reservation == n.reservation)
        }) {
            return Err(invalid("overlapping protected compute allocations"));
        }
        let (preload, params, literals) = match &kernel {
            Kernel::Word(k, values) => {
                let literals = usize::from(k.stats().literal_words);
                let pairs = 1 + (values.len() + literals).div_ceil(2) as u32;
                // Scalar guards use global X too, even for the (1,1) grid.
                ((pairs << 15) | (1 << 12), *values, literals)
            }
            Kernel::Record(p) => {
                let (preload, params) = p.registers();
                (preload, params, 0)
            }
        };
        // Re-encode from the requested descriptor and actual allocations.
        // Never admit a patched or cached copy of an earlier scratch VA.
        let (mut space, mut chain) = Command {
            grid: plan.grid(),
            job,
            code,
            target: self.target,
            offset: self.offset,
            bytes: self.range,
            preload,
            params,
            literals,
            wls: None,
        }
        .graph(shader, &kernel.code(plan)?, image, || {
            kernel.image(job.gpu_va, code.gpu_va, base, plan)
        })?;
        Self::attach(
            &mut space,
            &mut chain,
            code,
            scratch,
            shader,
            plan,
            kernel.fields(plan),
        )?;
        Ok((space, chain))
    }

    pub(super) fn attach(
        space: &mut AddressSpace,
        chain: &mut Chain,
        code: Mapping,
        scratch: Mapping,
        shader: &[u8],
        plan: Plan,
        fields: (u64, Option<u64>),
    ) -> io::Result<()> {
        let sink = space.insert(scratch).map_err(io::Error::other)?;
        let binary = Address::new(code.bo(), 0, shader.len() as u64);
        let refs = plan.scratch_refs(shader).map_err(io::Error::other)?;
        let (start, boundary) = fields;
        if refs
            .iter()
            .map(|&(k, _)| k)
            .ne(std::iter::once(start).chain(boundary))
        {
            return Err(invalid("incomplete protected compute guards"));
        }
        for (k, va) in refs {
            chain.reference(binary, Address::new(sink, k, plan.scratch_bytes() - k), va);
        }
        Ok(())
    }

    fn prepare(self, d: &Device, kernel: Kernel<'_>) -> io::Result<Prepared> {
        let base = self.base()?;
        let bytes = 64 * kernel.stride()?;
        // At most 64 consecutive lanes can require redirection. No live
        // operation can observe scratch belonging to another phase or job.
        static ZERO: [u8; 64 * 128] = [0; 64 * 128];
        let zero = ZERO
            .get(..bytes as usize)
            .ok_or_else(|| invalid("invalid robust stride"))?;
        let scratch = d.allocate(bytes as u32, MemoryKind::Data)?;
        let plan = self.plan(kernel, scratch.mapping())?;
        let binary = kernel.code(plan)?;
        let size =
            u32::try_from(binary.len()).map_err(|_| invalid("oversized protected shader"))?;
        let code = d.allocate(size, MemoryKind::Code)?;
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let image = kernel.image(job.gpu_va(), code.gpu_va(), base, plan)?;
        let (space, chain) = self.graph(
            kernel,
            job.mapping(),
            code.mapping(),
            scratch.mapping(),
            &binary,
            &image,
        )?;
        scratch.write(0, zero)?;
        code.write(0, &binary)?;
        job.write(0, &image)?;
        Ok(Prepared {
            space,
            chain,
            job,
            code,
            scratch: Some(scratch),
        })
    }
}

impl Device {
    /// Dispatch over an exact descriptor byte range. Full spans reuse the
    /// ordinary paths. A short span (even 1..3 bytes) selects a private,
    /// freshly zeroed sink per job for every incomplete 32-bit access.
    /// Earlier writers on this BO must already have retired.
    pub fn dispatch_robust(
        &self,
        program: RobustProgram<'_>,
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
            return Err(invalid("invalid or foreign robust compute buffer"));
        }
        let output = Output {
            grid,
            target: dest.mapping(),
            offset,
            range,
        };
        output.base()?;
        let (first, last) = program.kernels(grid)?;
        if range >= grid.output_bytes() / 4 * first.stride()? {
            return match program {
                RobustProgram::Scalar(k, v) => self.dispatch_scalar_at(k, v, dest, offset, deps),
                RobustProgram::Indexed(k, v) => {
                    let (groups, local) = grid.dimensions();
                    self.dispatch_1d_at(k, v, dest, offset, groups, local, deps)
                }
                RobustProgram::Visibility(producer, params) => {
                    self.dispatch_visibility(producer, grid, dest, offset, params, deps)
                }
                RobustProgram::Subgroup => self.dispatch_subgroup(grid, dest, offset, deps),
                RobustProgram::Ballot(op, params) => {
                    self.dispatch_ballot(op, grid, dest, offset, params, deps)
                }
                RobustProgram::Dot(shape, params) => {
                    self.dispatch_dot(shape, grid, dest, offset, params, deps)
                }
            };
        }
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        if let Some(last) = last {
            return self.submit_visibility_pair(dest, deps, || {
                Ok([output.prepare(self, first)?, output.prepare(self, last)?])
            });
        }
        let job = output.prepare(self, first)?;
        let chain = job.space.check(&job.chain).map_err(io::Error::other)?;
        job.submit(
            self,
            &chain,
            dest,
            deps,
            submit::ImageUse::Transfer(dest, None),
            None,
        )
    }
}
