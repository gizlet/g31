//! Common single-target Bifrost compute job validation. These shaders use
//! different register preloads and row layouts but share the same private
//! control BOs, checked VA graph and byte-for-byte verification.
use crate::{
    BallotOperation, Buffer, Device, Dispatch1D, Fence, MemoryKind, invalid, probe, submit,
};
use g31_bifrost::{
    COMPUTE_BYTES, JobHeader, JobType, isa::PREFETCH_PADDING, subgroup, visibility::Step,
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{borrow::Cow, io, sync::OnceLock};

#[cfg(test)]
mod tests;

const _: () = assert!(
    subgroup::SIZE == g31_abi::SUBGROUP_SIZE && subgroup::STRIDE == g31_abi::SUBGROUP_STRIDE
);

#[derive(Clone, Copy)]
pub(super) enum Program {
    Visibility(Step, [u32; 3]),
    Subgroup,
    Ballot(BallotOperation, [u32; 2]),
}

#[derive(Clone, Copy)]
pub(super) struct Launch {
    pub grid: Dispatch1D,
    pub offset: u64,
    pub program: Program,
}

// Only immutable instruction bytes, including the prefetch tail. Each
// dispatch still gets private GPU allocations and an independently checked
// command image. The ballot shader instead embeds caller-selected literals.
const SUBGROUP_SLOTS: usize = 64u32.div_ceil(subgroup::SIZE) as usize;
const STAGING_BYTES: usize = 512;
struct Templates {
    subgroups: [OnceLock<Box<[u8]>>; SUBGROUP_SLOTS],
    visibility: [OnceLock<Box<[u8]>>; 4],
}
impl Templates {
    const fn new() -> Self {
        Self {
            subgroups: [const { OnceLock::new() }; SUBGROUP_SLOTS],
            visibility: [const { OnceLock::new() }; 4],
        }
    }
    fn get(&self, launch: Launch) -> Cow<'_, [u8]> {
        match launch.program {
            Program::Subgroup => {
                // The only local-size-dependent immediate is NumSubgroups.
                // Group count and the exact local X belong to the job.
                let (_, local) = launch.grid.dimensions();
                let index = (local.div_ceil(subgroup::SIZE) - 1) as usize;
                Cow::Borrowed(
                    self.subgroups[index]
                        .get_or_init(|| subgroup::code(launch.grid).into_boxed_slice()),
                )
            }
            Program::Visibility(step, _) => {
                let slot = match step {
                    Step::Payload => 0,
                    Step::Release => 1,
                    Step::Acquire => 2,
                    Step::Observe => 3,
                };
                Cow::Borrowed(self.visibility[slot].get_or_init(|| step.code().into_boxed_slice()))
            }
            Program::Ballot(op, _) => Cow::Owned(op.code()),
        }
    }
}
static TEMPLATES: Templates = Templates::new();

impl Launch {
    fn stage(self, scratch: &mut [u8]) -> Cow<'_, [u8]> {
        let code = TEMPLATES.get(self);
        if let Cow::Borrowed(bytes) = code
            && let Some(staged) = scratch.get_mut(..bytes.len())
        {
            staged.copy_from_slice(bytes);
            return Cow::Borrowed(staged);
        }
        // Move the dynamic ballot Vec intact. If a future fixed shader
        // outgrows the stack space it still gets a full independent copy.
        Cow::Owned(code.into_owned())
    }

    fn image(self, job: u64, code: u64, base: u64) -> io::Result<[u8; COMPUTE_BYTES]> {
        match self.program {
            Program::Visibility(step, params) => step.job(job, code, self.grid, base, params),
            Program::Subgroup => subgroup::job(job, code, self.grid, base),
            Program::Ballot(op, params) => op.job(job, code, self.grid, base, params),
        }
        .map_err(io::Error::other)
    }

    pub(super) fn span(self, target: Mapping) -> io::Result<(u64, u64)> {
        let stride = match self.program {
            Program::Visibility(..) => 16,
            Program::Subgroup => subgroup::STRIDE,
            Program::Ballot(op, [source, predicate]) => {
                if source >= subgroup::SIZE
                    || matches!(op, BallotOperation::Packed { .. }) && predicate != 0
                {
                    return Err(invalid("invalid ballot parameters"));
                }
                op.stride()
            }
        };
        let (groups, local) = self.grid.dimensions();
        let bytes = u64::from(groups) * u64::from(local) * stride;
        let base = target
            .gpu_va
            .checked_add(self.offset)
            .ok_or(invalid("compute record base overflow"))?;
        if !self.offset.is_multiple_of(4)
            || !base.is_multiple_of(4)
            || self
                .offset
                .checked_add(bytes)
                .is_none_or(|end| end > target.size)
            || base.checked_add(bytes).is_none_or(|end| end > 1 << 32)
        {
            return Err(invalid("incomplete compute record SSBO span"));
        }
        Ok((base, bytes))
    }

    pub(super) fn graph(
        self,
        job: Mapping,
        code: Mapping,
        target: Mapping,
        shader: &[u8],
        image: &[u8; COMPUTE_BYTES],
    ) -> io::Result<(AddressSpace, Chain)> {
        self.checked_graph(job, code, target, shader, image, &TEMPLATES.get(self))
    }

    fn checked_graph(
        self,
        job: Mapping,
        code: Mapping,
        target: Mapping,
        shader: &[u8],
        image: &[u8; COMPUTE_BYTES],
        expected: &[u8],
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
            || shader != expected
        {
            return Err(invalid("invalid compute record storage or executable"));
        }
        code.executable(0, shader.len() as u64)
            .map_err(io::Error::other)?;
        let word = |i: usize| u32::from_le_bytes(image[i..i + 4].try_into().unwrap());
        let pointer = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        let header = JobHeader::decode(image).map_err(io::Error::other)?;
        let (groups, local) = self.grid.dimensions();
        let x = local.next_power_of_two().ilog2();
        let y = x + groups.next_power_of_two().ilog2();
        let (preload, params) = match self.program {
            Program::Visibility(_, params) => (0x19000, params),
            // One FAU pair (output VA), local XY in r55, global X in r60.
            Program::Subgroup => (0x9080, [0; 3]),
            // u0 = SSBO address, u1 = source lane and predicate. Only
            // global X is preloaded. Hardware lane IDs come from FAU 1.
            Program::Ballot(_, [source, predicate]) => (0x11000, [source, predicate, 0]),
        };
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
            || word(240) != preload
            || word(260) != 31
            || [word(328), word(332), word(336)] != params
            || image[340..].iter().any(|&b| b != 0)
            || *image != self.image(job.gpu_va, code.gpu_va, base)?
        {
            return Err(invalid("compute record command image changed"));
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

    pub(super) fn prepare(self, d: &Device, target: Mapping) -> io::Result<Prepared> {
        let (base, _) = self.span(target)?;
        let mut scratch = [0; STAGING_BYTES];
        let binary = self.stage(&mut scratch);
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let size = binary
            .len()
            .try_into()
            .map_err(|_| invalid("oversized compute record shader"))?;
        let code = d.allocate(size, MemoryKind::Code)?;
        let image = self.image(job.gpu_va(), code.gpu_va(), base)?;
        let (space, chain) = self.graph(job.mapping(), code.mapping(), target, &binary, &image)?;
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

pub(super) struct Prepared {
    pub job: Buffer,
    pub code: Buffer,
    pub space: AddressSpace,
    pub chain: Chain,
}

impl Device {
    /// Write one 32-byte row per invocation. Only the first five words of
    /// each row are modified. The exclusive output reservation requires any
    /// prior writer to have retired, even if its fence is in `deps`.
    pub fn dispatch_subgroup(
        &self,
        grid: Dispatch1D,
        buffer: &Buffer,
        offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_records(
            Launch {
                grid,
                offset,
                program: Program::Subgroup,
            },
            buffer,
            deps,
        )
    }

    /// Issue one JS1 ballot or packed broadcast over caller-owned records.
    /// Params are [source lane, predicate bits]. A lane in 0..4 may be
    /// inactive in a partial subgroup, affecting only its broadcast result.
    pub fn dispatch_ballot(
        &self,
        op: BallotOperation,
        grid: Dispatch1D,
        buffer: &Buffer,
        offset: u64,
        params: [u32; 2],
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_records(
            Launch {
                grid,
                offset,
                program: Program::Ballot(op, params),
            },
            buffer,
            deps,
        )
    }

    fn dispatch_records(
        &self,
        launch: Launch,
        buffer: &Buffer,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if buffer.file_id() != self.id() || !buffer.address_data() {
            return Err(invalid("invalid or foreign subgroup buffer"));
        }
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let prepared = launch.prepare(self, buffer.mapping())?;
        let chain = prepared
            .space
            .check(&prepared.chain)
            .map_err(io::Error::other)?;
        self.submit_transfer(&chain, &prepared.job, &prepared.code, buffer, None, deps)
    }
}
