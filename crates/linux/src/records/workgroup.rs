//! Submit one barrier-using workgroup job. Per-group WLS and the optional
//! sink for incomplete SSBO words are different private BOs. The shader
//! initializes each reused WLS instance before its first peer load.
use super::{robust::Output, *};
use crate::{DeviceInfo, Stage, unsupported};
#[cfg(test)]
mod tests;
use g31_bifrost::{
    robust::Plan,
    workgroup::{Program as Shader, STRIDE, Storage},
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    present: u64,
    threads: u32,
    tasks: u32,
    local: u32,
    registers: u32,
}

impl Limits {
    pub(crate) fn query(info: &DeviceInfo, get: impl Fn(u32) -> io::Result<u64>) -> Option<Self> {
        let present = info.shader_present;
        crate::require_g31(info.gpu_id.into(), info.js_present, present).ok()?;
        // panfrost_drm.h: THREAD_FEATURES, THREAD_MAX_WORKGROUP_SZ,
        // THREAD_MAX_BARRIER_SZ. A failed ioctl isn't a zero register.
        let features = u32::try_from(get(13).ok()?).ok()?;
        let max_group = u32::try_from(get(15).ok()?).ok()?;
        let max_barrier = u32::try_from(get(16).ok()?).ok()?;
        let threads = u32::try_from(info.max_threads).ok()?;
        // Mesa 26.2.8 panfrost_kmod.c panfrost_dev_query_thread_props:
        // conservative v7 sizing when a property register reads zero.
        let threads = if threads == 0 { 768 } else { threads };
        let tasks = (features >> 24).max(1);
        let registers = features & 0xffff;
        let wg = if max_group == 0 { threads } else { max_group };
        // Arm kbase mali_kbase_gpuprops.c THREAD_MBS_DEFAULT.
        let barriers = if max_barrier == 0 { 256 } else { max_barrier };
        let registers = if registers == 0 {
            threads.checked_mul(32)?
        } else {
            registers
        };
        let local = 64u32.min(wg).min(barriers).min(threads).min(registers / 32);
        if local == 0 || tasks > threads {
            return None;
        }
        let limits = Self {
            present,
            threads,
            tasks,
            local,
            registers,
        };
        // Ensure even the maximum instance count is encodable.
        limits.resident(1).ok()?.checked_next_power_of_two()?;
        Some(limits)
    }

    // The general vector path uses all 64 registers per invocation. Its
    // cooperative barriers require room for the entire group at once.
    pub(crate) fn vector_residency(self, local: u32) -> io::Result<u32> {
        if local > self.registers / 64 {
            return Err(unsupported("workgroup exceeds full-register limit"));
        }
        self.resident(local)
    }

    fn resident(self, local: u32) -> io::Result<u32> {
        // Mesa pan_desc.h pan_calc_workgroups_per_task and
        // pan_calc_wls_instances. THREAD_TLS_ALLOC is unrelated to WLS.
        if local == 0 || local > self.local {
            return Err(unsupported("workgroup exceeds barrier or thread limit"));
        }
        (self.threads / self.tasks)
            .div_ceil(local)
            .checked_mul(self.tasks)
            .ok_or_else(|| invalid("workgroup residency overflow"))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Local {
    pub mapping: Mapping,
    pub bytes: u32,
    pub control: u32,
}

#[derive(Clone, Copy)]
struct Dispatch {
    output: Output,
    limits: Limits,
    bias: u32,
}
#[derive(Clone, Copy)]
pub(super) struct Config {
    shader: Shader,
    pub(super) storage: Storage,
    pub(super) control: u32,
    guard: Option<Plan>,
}

impl Config {
    pub(super) fn code(self) -> io::Result<Vec<u8>> {
        match self.guard {
            Some(plan) => self.shader.robust_code(plan).map_err(io::Error::other),
            None => Ok(self.shader.code()),
        }
    }

    pub(super) fn image(
        self,
        job: u64,
        code: u64,
        base: u64,
        bias: u32,
        wls: u64,
    ) -> io::Result<[u8; COMPUTE_BYTES]> {
        match self.guard {
            Some(plan) => self
                .shader
                .robust_job(job, code, base, plan, bias, wls, self.storage),
            None => self.shader.job(
                job,
                code,
                base,
                self.storage.grid(),
                bias,
                wls,
                self.storage,
            ),
        }
        .map_err(io::Error::other)
    }
}

impl Dispatch {
    fn bytes(self) -> u64 {
        self.output.grid.output_bytes() / 4 * STRIDE
    }

    fn configure(self, sink: Option<Mapping>) -> io::Result<Config> {
        self.output.base()?;
        if sink.is_some() != (self.output.range < self.bytes()) {
            return Err(invalid("incorrect WLS protection mode"));
        }
        let guard = sink.map(|m| self.output.guard(STRIDE, m)).transpose()?;
        let grid = guard.map_or(self.output.grid, Plan::grid);
        self.limits.configure(grid, guard)
    }
}

impl Limits {
    /// The encoded grid bounds the instance count even if an indirect
    /// dispatch later reduces the number of active groups.
    pub(super) fn configure(self, grid: Dispatch1D, guard: Option<Plan>) -> io::Result<Config> {
        let (groups, local) = grid.dimensions();
        let resident = self.resident(local)?;
        let shader = Shader::new(local).map_err(io::Error::other)?;
        let storage = shader
            .scratch(grid, self.present, resident)
            .map_err(io::Error::other)?;
        // Check the descriptor independently of the encoder. Physical
        // core indices include holes, and even one uint consumes 128 B.
        let cores = 64 - self.present.leading_zeros();
        let bytes = (local * 4).max(128).next_power_of_two();
        let instances = resident.min(groups).next_power_of_two();
        let total = bytes
            .checked_mul(instances)
            .and_then(|n| n.checked_mul(cores))
            .ok_or_else(|| invalid("WLS allocation overflow"))?;
        if storage.sizes() != [0, total] || storage.grid() != grid || total == 0 {
            return Err(invalid("invalid WLS layout"));
        }
        let control = instances.ilog2() | ((bytes.ilog2() + 1) << 8);
        Ok(Config {
            shader,
            storage,
            control,
            guard,
        })
    }
}

impl Dispatch {
    fn graph(
        self,
        [job, code, wls]: [Mapping; 3],
        sink: Option<Mapping>,
        binary: &[u8],
        image: &[u8; COMPUTE_BYTES],
    ) -> io::Result<(AddressSpace, Chain)> {
        let config = self.configure(sink)?;
        let allocations = [job, code, self.output.target, wls, sink.unwrap_or(wls)];
        let n = 4 + usize::from(sink.is_some());
        let mappings = &allocations[..n];
        if mappings.iter().enumerate().any(|(i, m)| {
            mappings[..i]
                .iter()
                .any(|a| a.handle == m.handle || a.reservation == m.reservation)
        }) {
            return Err(invalid("aliased WLS compute allocations"));
        }
        let [_, bytes] = config.storage.sizes();
        if wls.bda
            || wls.generation == 0
            || !wls.gpu_va.is_multiple_of(4096)
            || wls.size < u64::from(bytes)
            || image[256..260] != [0; 4]
            || image[264..272] != [0; 8]
            || image[280..288] != [0; 8]
        {
            return Err(invalid("invalid workgroup-local storage"));
        }
        let (mut space, mut chain) = Command {
            grid: config.storage.grid(),
            job,
            code,
            target: self.output.target,
            offset: self.output.offset,
            bytes: self.bytes().min(self.output.range),
            preload: 0x11080,
            params: &[self.bias],
            literals: 0,
            wls: Some(Local {
                mapping: wls,
                bytes,
                control: config.control,
            }),
        }
        .graph(binary, &config.code()?, image, || {
            config.image(
                job.gpu_va,
                code.gpu_va,
                self.output.base()?,
                self.bias,
                wls.gpu_va,
            )
        })?;
        if let (Some(plan), Some(scratch)) = (config.guard, sink) {
            let second = (self.output.range % STRIDE >= 4).then_some(4);
            Output::attach(
                &mut space,
                &mut chain,
                code,
                scratch,
                binary,
                plan,
                (0, second),
            )?;
        }
        Ok((space, chain))
    }
}

impl Device {
    /// Maximum full-register group supported by the queried hardware.
    pub fn vector_limit(&self) -> u32 {
        if self.is_lost() {
            return 0;
        }
        self.0
            .workgroup
            .map_or(0, |limits| limits.local.min(limits.registers / 64))
    }

    /// Maximum local X handled by this device's barrier-using WLS path.
    /// An unavailable capability query disables only this path.
    pub fn workgroup_limit(&self) -> u32 {
        if self.is_lost() {
            0
        } else {
            self.0.workgroup.map_or(0, |limits| limits.local)
        }
    }

    /// Two 32-bit output fields per invocation. A short positive range
    /// requests word-level protection. Keep every lane of each retained
    /// group for the three WLS barriers. The prior writer must be retired.
    pub fn dispatch_workgroup(
        &self,
        grid: Dispatch1D,
        dest: &Buffer,
        offset: u64,
        range: u64,
        bias: u32,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if dest.file_id() != self.id() || !dest.address_data() {
            return Err(invalid("invalid or foreign workgroup output buffer"));
        }
        let output = Output {
            grid,
            target: dest.mapping(),
            offset,
            range,
        };
        let base = output.base()?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let limits = self
            .0
            .workgroup
            .ok_or_else(|| unsupported("workgroup properties unavailable"))?;
        limits.resident(grid.dimensions().1)?;
        let dispatch = Dispatch {
            output,
            limits,
            bias,
        };
        let sink = (range < dispatch.bytes())
            .then(|| self.allocate((64 * STRIDE) as u32, MemoryKind::Data))
            .transpose()?;
        let sink_map = sink.as_ref().map(Buffer::mapping);
        let config = dispatch.configure(sink_map)?;
        let wls = self.allocate(config.storage.sizes()[1], MemoryKind::Data)?;
        let binary = config.code()?;
        let size =
            u32::try_from(binary.len()).map_err(|_| invalid("workgroup shader too large"))?;
        let code = self.allocate(size, MemoryKind::Code)?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let image = config.image(job.gpu_va(), code.gpu_va(), base, bias, wls.gpu_va())?;
        let (space, chain) = dispatch.graph(
            [&job, &code, &wls].map(Buffer::mapping),
            sink_map,
            &binary,
            &image,
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        if let Some(b) = &sink {
            b.write(0, &[0; (64 * STRIDE) as usize])?;
        }
        code.write(0, &binary)?;
        job.write(0, &image)?;
        // Both private buffers are retained by the actual JS1 Pending.
        // Neither can race another dispatch using a recycled slot.
        let buffers = [&job, &code, dest, &wls, sink.as_ref().unwrap_or(dest)];
        self.submit_inner(
            &checked,
            &buffers[..4 + usize::from(sink.is_some())],
            deps,
            Stage::VertexTiler,
            submit::ImageUse::Transfer(dest, None),
        )
    }
}
