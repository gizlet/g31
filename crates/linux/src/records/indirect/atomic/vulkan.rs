//! A short old-value stream never reduces the counter's grid.
use super::*;

fn effective(mut program: AtomicProgram, range: u64, robust: bool) -> io::Result<AtomicProgram> {
    validate(program)?;
    if range == 0 {
        return Err(invalid("empty atomic descriptor"));
    }
    if robust && range < 8 {
        // No in-bounds old-value store. Keep the counter RMW.
        program.return_values = false;
    }
    Ok(program)
}

impl Device {
    fn atomic_placeholder(&self) -> io::Result<Buffer> {
        let counter = self.allocate(4, MemoryKind::Data)?;
        counter.write(0, &[0; 4])?;
        Ok(counter)
    }

    /// Execute in-place on the effective descriptor. No CPU access to
    /// application data is needed, including when the counter is short.
    #[allow(
        clippy::too_many_arguments,
        reason = "Separate live descriptor and grid arguments"
    )]
    pub fn dispatch_atomic_vk(
        &self,
        program: AtomicProgram,
        grid: Dispatch1D,
        dest: &Buffer,
        offset: u64,
        range: u64,
        robust: bool,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if dest.file_id() != self.id() || !dest.address_data() {
            return Err(invalid("invalid atomic output buffer"));
        }
        let program = effective(program, range, robust)?;
        let mut output = Output {
            grid,
            target: dest.mapping(),
            offset,
            range,
        };
        output.base()?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let private;
        let target = if robust && range < 4 {
            private = self.atomic_placeholder()?;
            output = Output {
                grid,
                target: private.mapping(),
                offset: 0,
                range: 4,
            };
            &private
        } else {
            dest
        };
        let guard = if robust && program.output_bytes(grid) > output.range {
            Some(Guarded::new(grid, output.range).map_err(io::Error::other)?)
        } else {
            None
        };
        self.submit_atomic(program, output, target, guard, deps)
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "Separate live descriptor and grid arguments"
    )]
    pub fn dispatch_atomic_indirect_vk(
        &self,
        program: AtomicProgram,
        local: u32,
        dest: &Buffer,
        offset: u64,
        range: u64,
        robust: bool,
        args: &Buffer,
        args_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let mut bindings = Bindings::new(self, dest, offset, range, args, args_offset)?;
        let program = effective(program, range, robust)?;
        let plan = Plan::atomic_vk(local, range, program.return_values, robust)
            .map_err(|_| invalid("invalid Vulkan atomic dispatch"))?;
        // Keep a checked helper even for 1..3 bytes. Ordinary access
        // permits only NULL. Robust access uses a private counter.
        let private;
        let target = if plan.is_atomic_unbound() {
            bindings.direct_addresses(plan.grid())?;
            if !deps.is_empty() {
                submit::dependencies(self.id(), deps)?;
            }
            private = self.atomic_placeholder()?;
            bindings = Bindings::new(self, &private, 0, 4, args, args_offset)?;
            &private
        } else {
            dest
        };
        self.launch_indirect(
            Consumer::Atomic(program),
            None,
            plan,
            bindings,
            target,
            args,
            deps,
        )
    }
}

#[test]
fn only_robust_descriptors_may_drop_a_completely_inaccessible_stream() {
    for return_values in [false, true] {
        let program = AtomicProgram {
            op: crate::AtomicOperation::Add,
            step: 17,
            compare: 0,
            return_values,
        };
        for robust in [false, true] {
            assert!(effective(program, 0, robust).is_err());
            for bytes in 1..=11 {
                let p = effective(program, bytes, robust).unwrap();
                assert_eq!(p.return_values, return_values && (!robust || bytes >= 8));
                let plan = Plan::atomic_vk(7, bytes, p.return_values, robust).unwrap();
                assert_eq!(plan.is_atomic_unbound(), bytes < 4);
            }
        }
    }
}
