//! Direct JS1 producer of sparse command words in one SSBO. The user
//! buffer is exclusively reserved for the whole read-modify-write job.
//! Only immutable push words and private allocations cross the CPU.
use super::*;
use g31_bifrost::scatter::{Launch as RecordLaunch, Program as Scatter};

const GUARD: usize = 64;
const PREFIX: [u8; GUARD] = [0x3c; GUARD];
const SUFFIX: [u8; GUARD] = [0xc3; GUARD];

#[derive(Clone, Copy)]
struct Invocation<'a> {
    program: &'a Scatter,
    inputs: &'a [u32],
    output: Output,
}

#[derive(Clone, Copy)]
struct PrivateBuffers {
    job: Mapping,
    shader: Mapping,
    scratch: Mapping,
}

impl<'a> Invocation<'a> {
    fn storage(self) -> io::Result<u64> {
        let bytes = self.program.required_bytes();
        if self.output.grid.dimensions() != (1, 1)
            || self.inputs.len().checked_mul(4) != Some(self.program.push_bytes() as usize)
            || bytes == 0
            || !bytes.is_multiple_of(4)
            || u64::from(bytes) > self.output.range
            || self.program.stores().is_empty()
        {
            return Err(invalid("invalid scatter binding or push constants"));
        }
        self.output.base()
    }

    fn allocation(self) -> io::Result<u32> {
        let bytes = self.program.scratch_bytes();
        if bytes < 8 || !bytes.is_multiple_of(4) {
            return Err(invalid("invalid scatter temporaries or missing sink"));
        }
        bytes
            .checked_add(2 * GUARD as u32)
            .ok_or_else(|| invalid("oversized scatter scratch"))
    }

    fn launch(self, b: PrivateBuffers) -> io::Result<RecordLaunch<'a>> {
        if b.job.size < COMPUTE_BYTES as u64 || b.scratch.size < u64::from(self.allocation()?) {
            return Err(invalid("short scatter job or scratch"));
        }
        Ok(RecordLaunch {
            job: b.job.gpu_va,
            code: b.shader.gpu_va,
            storage: self.storage()?,
            scratch: b
                .scratch
                .gpu_va
                .checked_add(GUARD as u64)
                .ok_or_else(|| invalid("scatter scratch address overflow"))?,
            push: self.inputs,
        })
    }

    fn graph(
        self,
        b: PrivateBuffers,
        image: &Job,
        code: &[u8],
    ) -> io::Result<(AddressSpace, Chain)> {
        let target = self.output.target;
        let mut space = AddressSpace::new(target.file);
        let roles = [target, b.job, b.shader, b.scratch];
        for (i, &bo) in roles.iter().enumerate() {
            if bo.generation == 0
                || bo.reservation == 0
                || bo.bda
                || roles[..i]
                    .iter()
                    .any(|m| m.handle == bo.handle || m.reservation == bo.reservation)
            {
                return Err(invalid("aliased or invalid scatter buffer"));
            }
            space.insert(bo).map_err(io::Error::other)?;
        }

        self.program
            .validate(self.launch(b)?, image)
            .map_err(io::Error::other)?;
        if code != self.program.code() {
            return Err(invalid("inconsistent scatter code"));
        }
        let mut chain = Chain::new(Address::new(b.job.bo(), 0, 192));
        graph::descriptor(&mut chain, b.job, b.shader, code.len() as u64, image)?;
        let push = Address::new(b.job.bo(), 320, 256);
        // All SSA spill slots and the conditional store sink occupy the
        // interior only. Never include either guard in the writable range.
        chain.reference(
            push,
            Address::new(
                b.scratch.bo(),
                GUARD as u64,
                u64::from(self.program.scratch_bytes()),
            ),
            graph::load(image, 328),
        );
        // Each read and every potential write is rooted at the very same
        // encoded pointer. Inactive writes still need a valid destination.
        let base = graph::load(image, 320);
        for word in self
            .program
            .reads()
            .chain(self.program.stores().iter().map(|s| s.word))
        {
            let delta = u64::from(word) * 4;
            if delta + 4 > u64::from(self.program.required_bytes()) {
                return Err(invalid("scatter access exceeds descriptor"));
            }
            chain.reference(
                push,
                Address::new(target.bo(), self.output.offset + delta, 4),
                base.checked_add(delta)
                    .ok_or_else(|| invalid("scatter address overflow"))?,
            );
        }
        Ok((space, chain))
    }
}

fn audit(expected: &Job, actual: &Job, before: &[u8], after: &[u8]) -> io::Result<()> {
    atomic::check_direct(expected, actual)?;
    if before != PREFIX || after != SUFFIX {
        return Err(invalid("scatter scratch guard overwritten"));
    }
    Ok(())
}

impl Device {
    /// Execute one invocation against the original bounded SSBO. Inputs
    /// contain only push constants. The fence includes the JM and scratch
    /// postflight, but never reads back any application word.
    pub fn dispatch_scatter(
        &self,
        program: &Scatter,
        inputs: &[u32],
        dest: &Buffer,
        offset: u64,
        range: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if dest.file_id() != self.id() || !dest.address_data() {
            return Err(invalid("invalid scatter SSBO"));
        }
        let op = Invocation {
            program,
            inputs,
            output: Output {
                grid: Dispatch1D::new(1, 1).map_err(io::Error::other)?,
                target: dest.mapping(),
                offset,
                range,
            },
        };
        op.storage()?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let length = op.allocation()?;
        let code = program.code();
        let shader = self.allocate(
            u32::try_from(code.len()).map_err(|_| invalid("oversized scatter code"))?,
            MemoryKind::Code,
        )?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let mut scratch = self.allocate(length, MemoryKind::Data)?;
        let buffers = PrivateBuffers {
            job: job.mapping(),
            shader: shader.mapping(),
            scratch: scratch.mapping(),
        };
        let image = program
            .encode(op.launch(buffers)?)
            .map_err(io::Error::other)?;
        let (space, chain) = op.graph(buffers, &image, code)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        let tail = length as usize - GUARD;
        scratch.initialize_data(length, |bytes| {
            bytes[..GUARD].copy_from_slice(&PREFIX);
            bytes[tail..].copy_from_slice(&SUFFIX);
        })?;
        job.write(0, &image)?;
        shader.write(0, code)?;
        let record = job.clone();
        let guards = scratch.clone();
        let mut read = crate::timing::job_reader(self);
        let check = Box::new(move || {
            let mut actual = [0; COMPUTE_BYTES];
            let mut before = [0; GUARD];
            let mut after = [0; GUARD];
            read(&record, &mut actual)?;
            guards.read(0, &mut before)?;
            guards.read(tail as u64, &mut after)?;
            audit(&image, &actual, &before, &after)
        });
        self.submit_checked(
            &checked,
            &[&job, &shader, &scratch, dest],
            deps,
            Stage::VertexTiler,
            ImageUse::Transfer(dest, None),
            None,
            Some(check),
        )
    }
}

#[cfg(test)]
mod tests;
