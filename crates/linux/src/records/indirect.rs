//! GPU-consumed DispatchIndirect arguments. The descriptor bounds select
//! an upper-bound template. Only JS1 ever sees the command words.
use super::{
    robust::{Kernel, Output, RobustProgram},
    *,
};
use crate::{
    Stage,
    submit::{ImageUse, RenderWrite},
    visibility,
};
use g31_bifrost::indirect::{
    self as v7, ARGUMENT_BYTES, Job, PATCH_BYTES, PATCH_OFFSET, Plan, Record,
};

mod atomic;
mod graph;
mod scatter;
mod word;
use graph::Private;
pub(crate) use graph::{HelperGraph, helper_chain};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Bindings {
    args: Mapping,
    arg_offset: u64,
    dest: Mapping,
    offset: u64,
    range: u64,
}

impl Bindings {
    fn new(
        device: &Device,
        dest: &Buffer,
        offset: u64,
        range: u64,
        args: &Buffer,
        arg_offset: u64,
    ) -> io::Result<Self> {
        if device.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if [dest, args]
            .iter()
            .any(|b| b.file_id() != device.id() || !b.address_data())
        {
            return Err(invalid("invalid or foreign indirect dispatch buffer"));
        }
        Ok(Self {
            args: args.mapping(),
            arg_offset,
            dest: dest.mapping(),
            offset,
            range,
        })
    }
    // A binding can cover the command without the actual dispatch ever
    // writing it. Classify this only after validating both complete spans.
    // None requires a GPU snapshot before arming the consumer.
    fn direct_addresses(self, grid: Dispatch1D) -> io::Result<Option<(u64, u64)>> {
        let output = Output {
            grid,
            target: self.dest,
            offset: self.offset,
            range: self.range,
        }
        .base()?;
        let input = Output {
            grid,
            target: self.args,
            offset: self.arg_offset,
            range: ARGUMENT_BYTES,
        }
        .base()?;
        if self.args.file != self.dest.file
            || self.args.generation == 0
            || self.dest.generation == 0
            || (self.args.handle == self.dest.handle
                || self.args.reservation == self.dest.reservation)
                && self.args != self.dest
        {
            return Err(invalid("foreign or stale indirect arguments"));
        }
        if input < output + self.range && output < input + ARGUMENT_BYTES {
            if self.args != self.dest {
                return Err(invalid("overlapping indirect allocations"));
            }
            return Ok(None);
        }
        Ok(Some((input, output)))
    }

    fn needs_snapshot(self, grid: Dispatch1D, consumer: Consumer<'_>) -> io::Result<bool> {
        // Atomic graphs require an independent command even for a
        // disjoint subrange of the same writable allocation.
        Ok(self.direct_addresses(grid)?.is_none()
            || self.args == self.dest && matches!(consumer, Consumer::Atomic(_)))
    }

    fn addresses(self, grid: Dispatch1D) -> io::Result<(u64, u64)> {
        self.direct_addresses(grid)?
            .ok_or_else(|| invalid("indirect arguments require a private snapshot"))
    }

    fn with_snapshot(self, snapshot: Mapping) -> io::Result<Self> {
        if snapshot.bda
            || snapshot.file != self.dest.file
            || snapshot.size < ARGUMENT_BYTES
            || snapshot.generation == 0
            || [self.args, self.dest]
                .iter()
                .any(|m| snapshot.handle == m.handle || snapshot.reservation == m.reservation)
        {
            return Err(invalid("invalid indirect argument snapshot"));
        }
        Ok(Self {
            args: snapshot,
            arg_offset: 0,
            ..self
        })
    }
}

impl<'a> Kernel<'a> {
    fn binary(self, plan: Plan, sink: u64) -> io::Result<Cow<'a, [u8]>> {
        if let Some(g) = plan.guard(sink).map_err(io::Error::other)? {
            return self.code(g).map(Cow::Owned);
        }
        Ok(match self {
            Self::Word(kernel, _) => Cow::Borrowed(kernel.code()),
            Self::Record(program) => TEMPLATES.get(Launch {
                program,
                grid: plan.grid(),
                offset: 0,
            }),
        })
    }

    fn arm(self, plan: Plan, a: v7::Addresses, code: &[u8]) -> io::Result<v7::Prepared> {
        let (job, shader, base) = (a.consumer, a.consumer_code, a.output);
        let grid = plan.grid();
        let direct = if let Some(g) = plan.guard(a.sink).map_err(io::Error::other)? {
            self.image(job, shader, base, g)?
        } else {
            match self {
                Self::Word(k, params) if !k.indexed() => {
                    k.job(job, shader, base, params).map_err(io::Error::other)?
                }
                Self::Word(k, params) => {
                    let (groups, local) = grid.dimensions();
                    k.job_1d(job, shader, base, params, groups, local)
                        .map_err(io::Error::other)?
                }
                Self::Record(program) => Launch {
                    program,
                    grid,
                    offset: 0,
                }
                .image(job, shader, base)?,
            }
        };
        match self {
            Self::Word(..) => plan.prepare(a, &direct, code),
            Self::Record(kind) => plan.prepare_record(
                a,
                &direct,
                code,
                match kind {
                    Program::Visibility(step, p) => Record::Visibility(step, p),
                    Program::Subgroup => Record::Subgroup,
                    Program::Ballot(op, p) => Record::Ballot(op, p),
                    Program::Dot(shape, p) => Record::Dot(shape, p),
                },
            ),
        }
        .map_err(io::Error::other)
    }
}

#[derive(Clone, Copy)]
enum Consumer<'a> {
    Standard(Kernel<'a>),
    Atomic(crate::AtomicProgram),
    Workgroup {
        limits: workgroup::Limits,
        bias: u32,
    },
}

impl Consumer<'_> {
    fn local(self, plan: Plan, sink: u64) -> io::Result<Option<workgroup::Config>> {
        match self {
            Self::Standard(_) | Self::Atomic(_) => Ok(None),
            Self::Workgroup { limits, .. } => {
                let guard = plan.guard(sink).map_err(io::Error::other)?;
                limits.configure(plan.grid(), guard).map(Some)
            }
        }
    }
    fn arm(
        self,
        plan: Plan,
        a: v7::Addresses,
        code: &[u8],
        wls: Option<(Mapping, workgroup::Config)>,
    ) -> io::Result<v7::Prepared> {
        match (self, wls) {
            (Self::Standard(k), None) => k.arm(plan, a, code),
            (Self::Atomic(program), None) => plan
                .prepare_atomic(a, program, code)
                .map_err(io::Error::other),
            (Self::Workgroup { bias, .. }, Some((mapping, config))) => {
                let wls = mapping.gpu_va;
                let image = config.image(a.consumer, a.consumer_code, a.output, bias, wls)?;
                plan.prepare_record(
                    a,
                    &image,
                    code,
                    Record::Workgroup {
                        bias,
                        wls,
                        storage: config.storage,
                    },
                )
                .map_err(io::Error::other)
            }
            _ => Err(invalid("missing or unexpected indirect WLS binding")),
        }
    }
}

struct Dispatch {
    space: AddressSpace,
    chain: Chain,
    prepared: v7::Prepared,
    helper: Buffer,
    consumer: Buffer,
    patch: Buffer,
    shader: Buffer,
    sink: Option<Buffer>,
    wls: Option<Buffer>,
}
impl Dispatch {
    fn prepare(
        device: &Device,
        bindings: Bindings,
        plan: Plan,
        kernel: Consumer<'_>,
    ) -> io::Result<Self> {
        let sink = if plan.sink_bytes() > 0 {
            let scratch = device.allocate(plan.sink_bytes() as u32, MemoryKind::Data)?;
            static ZERO: [u8; 64 * 128] = [0; 64 * 128];
            // The atomic sink receives only STORE messages. Its rows are
            // unique even across groups and no lane reads the scratch.
            if plan.atomic_guard().is_none() {
                scratch.write(0, &ZERO[..plan.sink_bytes() as usize])?;
            }
            Some(scratch)
        } else {
            None
        };
        let sink_va = sink.as_ref().map_or(0, Buffer::gpu_va);
        let local = kernel.local(plan, sink_va)?;
        let wls = local
            .map(|c| device.allocate(c.storage.sizes()[1], MemoryKind::Data))
            .transpose()?;
        let code = match (kernel, local) {
            (Consumer::Standard(k), None) => k.binary(plan, sink_va)?,
            (Consumer::Atomic(program), None) => Cow::Owned(match plan.atomic_guard() {
                Some(guard) => guard.code(program).map_err(io::Error::other)?,
                None => program.code(),
            }),
            (Consumer::Workgroup { .. }, Some(config)) => Cow::Owned(config.code()?),
            _ => return Err(invalid("inconsistent indirect WLS configuration")),
        };
        let patch_code = v7::kernel().map_err(io::Error::other)?.code();
        let shader = device.allocate(
            u32::try_from(code.len()).map_err(|_| invalid("oversized indirect program"))?,
            MemoryKind::Code,
        )?;
        let patch = device.allocate(patch_code.len() as u32, MemoryKind::Code)?;
        let helper = device.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let consumer = device.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let storage = Private {
            helper: helper.mapping(),
            consumer: consumer.mapping(),
            patch: patch.mapping(),
            shader: shader.mapping(),
            sink: sink.as_ref().map(Buffer::mapping),
            wls: wls.as_ref().map(Buffer::mapping).zip(local),
        };
        let prepared = kernel.arm(plan, storage.addresses(bindings, plan)?, &code, storage.wls)?;
        let (space, chain) = storage.graph(bindings, plan, kernel, &prepared)?;
        // Validate both phases before either may execute.
        space.check(&chain).map_err(io::Error::other)?;
        helper.write(0, prepared.helper())?;
        consumer.write(0, prepared.consumer())?;
        shader.write(0, &code)?;
        patch.write(0, patch_code)?;
        Ok(Self {
            space,
            chain,
            prepared,
            helper,
            consumer,
            patch,
            shader,
            sink,
            wls,
        })
    }
    fn submit(
        self,
        device: &Device,
        dest: &Buffer,
        args: &Buffer,
        deps: &[&Fence],
        usage: ImageUse<'_>,
        reservation: Option<submit::Reservation>,
    ) -> io::Result<Fence> {
        let chain = self.space.check(&self.chain).map_err(io::Error::other)?;
        let mut bos = vec![
            &self.helper,
            &self.consumer,
            &self.patch,
            &self.shader,
            dest,
        ];
        if args.handle() != dest.handle() {
            bos.push(args);
        }
        if let Some(b) = &self.sink {
            bos.push(b);
        }
        if let Some(b) = &self.wls {
            bos.push(b);
        }
        let check = completion(device, self.prepared, &self.helper, &self.consumer);
        device.submit_checked(
            &chain,
            &bos,
            deps,
            Stage::VertexTiler,
            usage,
            reservation,
            Some(check),
        )
    }
}

/// The observer reads only the two private job BOs. They carry no user
/// image write lease. Buffer::read checks WAIT_BO and CPU coherency after
/// fence success. Neither dispatch input nor destination is CPU-mapped.
pub(crate) fn completion(
    device: &Device,
    prepared: v7::Prepared,
    helper: &Buffer,
    consumer: &Buffer,
) -> submit::CompletionCheck {
    let jobs = [helper.clone(), consumer.clone()];
    let mut read = crate::timing::job_reader(device);
    Box::new(move || check_jobs(&prepared, |i, out| read(&jobs[i], out)))
}

fn check_jobs(
    prepared: &v7::Prepared,
    read: impl FnMut(usize, &mut Job) -> io::Result<()>,
) -> io::Result<()> {
    observe_jobs(prepared, read).map(|_| ())
}

fn observe_jobs(
    prepared: &v7::Prepared,
    mut read: impl FnMut(usize, &mut Job) -> io::Result<()>,
) -> io::Result<v7::Completion> {
    let mut helper = [0; COMPUTE_BYTES];
    let mut consumer = [0; COMPUTE_BYTES];
    read(0, &mut helper)?;
    read(1, &mut consumer)?;
    prepared
        .completed(&helper, &consumer)
        .map_err(io::Error::other)
}

enum StorageProfile {
    Device { robust: bool },
    Gles,
}

impl Device {
    /// Submit a private GPU argument reader immediately before its terminal
    /// consumer. The returned software fence includes the writeback audit.
    /// Both input and output must be free of any prior exclusive writer.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserve separate effective SSBO and argument ranges"
    )]
    pub fn dispatch_indirect(
        &self,
        program: RobustProgram<'_>,
        local_x: u32,
        dest: &Buffer,
        offset: u64,
        range: u64,
        robust: bool,
        args: &Buffer,
        arg_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let bindings = Bindings::new(self, dest, offset, range, args, arg_offset)?;
        self.dispatch_storage_indirect(
            program,
            local_x,
            bindings,
            dest,
            args,
            deps,
            StorageProfile::Device { robust },
        )
    }

    /// GLES advertises a wider Y axis for image work. Zero X or Z
    /// suppresses a storage dispatch for every valid Y, including Y > 1.
    #[allow(
        clippy::too_many_arguments,
        reason = "Separate effective output and command windows"
    )]
    pub fn dispatch_gles_indirect(
        &self,
        program: RobustProgram<'_>,
        local_x: u32,
        dest: &Buffer,
        offset: u64,
        range: u64,
        args: &Buffer,
        arg_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let bindings = Bindings::new(self, dest, offset, range, args, arg_offset)?;
        self.dispatch_storage_indirect(
            program,
            local_x,
            bindings,
            dest,
            args,
            deps,
            StorageProfile::Gles,
        )
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "Validated address metadata accompanies the pinned buffers"
    )]
    fn dispatch_storage_indirect(
        &self,
        program: RobustProgram<'_>,
        local_x: u32,
        bindings: Bindings,
        dest: &Buffer,
        args: &Buffer,
        deps: &[&Fence],
        profile: StorageProfile,
    ) -> io::Result<Fence> {
        let grid = Dispatch1D::new(1, local_x).map_err(io::Error::other)?;
        let (first, last) = program.kernels(grid)?;
        let range = bindings.range;
        let robust = matches!(profile, StorageProfile::Device { robust: true });
        let plan = if matches!(program, RobustProgram::Scalar(..)) {
            Plan::scalar(range, robust)
        } else {
            Plan::new(local_x, first.stride()?, range, robust)
        }
        .map_err(io::Error::other)?;
        let plan = match profile {
            StorageProfile::Gles => plan.with_gles_limits(),
            StorageProfile::Device { .. } => plan,
        };
        self.launch_indirect(
            Consumer::Standard(first),
            last,
            plan,
            bindings,
            dest,
            args,
            deps,
        )
    }

    /// Preserve every lane and allocate workgroup storage for the largest
    /// grid the patch kernel is permitted to launch, including sparse cores.
    #[allow(
        clippy::too_many_arguments,
        reason = "Separate output span, bias and immutable argument binding"
    )]
    pub fn dispatch_workgroup_indirect(
        &self,
        local_x: u32,
        dest: &Buffer,
        offset: u64,
        range: u64,
        robust: bool,
        bias: u32,
        args: &Buffer,
        arg_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let bindings = Bindings::new(self, dest, offset, range, args, arg_offset)?;
        let plan = Plan::new(local_x, g31_bifrost::workgroup::STRIDE, range, robust)
            .map_err(io::Error::other)?;
        let limits = self
            .0
            .workgroup
            .ok_or_else(|| crate::unsupported("workgroup limits not available"))?;
        self.launch_indirect(
            Consumer::Workgroup { limits, bias },
            None,
            plan,
            bindings,
            dest,
            args,
            deps,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Bound GPU resources remain borrowed through submission"
    )]
    fn launch_indirect(
        &self,
        first: Consumer<'_>,
        last: Option<Kernel<'_>>,
        plan: Plan,
        bindings: Bindings,
        dest: &Buffer,
        args: &Buffer,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let snapshot = bindings.needs_snapshot(plan.grid(), first)?;
        let alias = dest.shares_image(args);
        if alias != (bindings.args == bindings.dest) {
            return Err(invalid("ambiguous indirect storage alias"));
        }
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        if !snapshot && last.is_none() {
            let job = Dispatch::prepare(self, bindings, plan, first)?;
            let usage = ImageUse::Transfer(dest, (!alias).then_some(args));
            return job.submit(self, dest, args, deps, usage, None);
        }

        // Both visibility phases must consume the same triplet. A single
        // phase can also require a snapshot for an aliased command.
        // Reserve every consumer before the copy.
        let (prefix, tail) = if let Some(next) = last {
            let [head, tail] = self.reserve_visibility()?;
            (Some((next, head)), tail)
        } else {
            (None, self.reserve_job()?)
        };
        let writer = RenderWrite::resolve(args, dest, alias)?;
        let at = u32::try_from(bindings.arg_offset)
            .map_err(|_| invalid("indirect argument offset overflow"))?;
        let (snapshot, ready) =
            self.snapshot_writeback(args, at, ARGUMENT_BYTES as u32, deps, Some(writer.clone()))?;
        let bindings = bindings.with_snapshot(snapshot.mapping())?;
        let first = Dispatch::prepare(self, bindings, plan, first)?;
        let (job, predecessor) = if let Some((next, head)) = prefix {
            let last = Dispatch::prepare(self, bindings, plan, Consumer::Standard(next))?;
            let done = first.submit(
                self,
                dest,
                &snapshot,
                &[&ready],
                ImageUse::Visibility(writer.clone(), visibility::Phase::First),
                Some(head),
            )?;
            (last, done)
        } else {
            (first, ready)
        };
        // Only an accepted consumer can invalidate the user's destination.
        // On earlier failure the accepted copy retains the exclusive lease
        // until it stops, then returns the original contents unchanged.
        job.submit(
            self,
            dest,
            &snapshot,
            &[&predecessor],
            ImageUse::Visibility(writer, visibility::Phase::Final),
            Some(tail),
        )
    }
}
