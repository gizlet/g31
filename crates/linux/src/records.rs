//! Common single-target Bifrost compute job validation. These shaders use
//! different register preloads and row layouts but share the same private
//! control BOs, checked VA graph and byte-for-byte verification.
use crate::{
    BallotOperation, Buffer, Device, Dispatch1D, DotShape, Fence, MemoryKind, invalid, probe,
    submit,
};
use g31_bifrost::{
    COMPUTE_BYTES, JobHeader, JobType, dot, isa::PREFETCH_PADDING, subgroup, visibility::Step,
};
use g31_execution::{Address, AddressSpace, Chain, CheckedChain, Mapping};
use std::{borrow::Cow, io, sync::OnceLock};

pub(crate) mod indirect;
pub(super) mod robust;
pub(super) mod workgroup;

#[cfg(test)]
mod tests;

const _: () = assert!(
    subgroup::SIZE == g31_abi::SUBGROUP_SIZE && subgroup::STRIDE == g31_abi::SUBGROUP_STRIDE
);

#[derive(Clone, Copy)]
pub(super) enum Program<'a> {
    Visibility(Step, [u32; 3]),
    Subgroup,
    Ballot(BallotOperation, [u32; 2]),
    Dot(DotShape, &'a [u32]),
}

impl Program<'_> {
    fn stride(self) -> io::Result<u64> {
        Ok(match self {
            Self::Visibility(..) => 16,
            Self::Subgroup => subgroup::STRIDE,
            Self::Dot(shape, params) => {
                if params.len() != shape.push_words() {
                    return Err(invalid("invalid dot product operands"));
                }
                dot::STRIDE
            }
            Self::Ballot(op, [source, predicate]) => {
                if source >= subgroup::SIZE
                    || matches!(op, BallotOperation::Packed { .. }) && predicate != 0
                {
                    return Err(invalid("invalid ballot parameters"));
                }
                op.stride()
            }
        })
    }

    fn registers(&self) -> (u32, &[u32]) {
        match self {
            Self::Visibility(_, params) => (0x19000, params),
            // One FAU pair (output VA), local XY in r55, global X in r60.
            Self::Subgroup => (0x9080, &[]),
            // u0 = SSBO address, u1 = source lane and predicate. Only
            // global X is preloaded. Hardware lane IDs come from FAU 1.
            Self::Ballot(_, params) => (0x11000, params),
            Self::Dot(shape, params) => {
                let pairs = 1 + shape.push_words().div_ceil(2) as u32;
                ((pairs << 15) | (1 << 12), params)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Launch<'a> {
    pub grid: Dispatch1D,
    pub offset: u64,
    pub program: Program<'a>,
}

// Only immutable instruction bytes, including the prefetch tail. Each
// dispatch still gets private GPU allocations and an independently checked
// command image. The ballot shader instead embeds caller-selected literals.
const SUBGROUP_SLOTS: usize = 64u32.div_ceil(subgroup::SIZE) as usize;
const STAGING_BYTES: usize = 512;
const DOT_STAGING_BYTES: usize = 1088; // 4x16 plus the prefetch window
struct Templates {
    subgroups: [OnceLock<Box<[u8]>>; SUBGROUP_SLOTS],
    visibility: [OnceLock<Box<[u8]>>; 4],
    dots: [OnceLock<Box<[u8]>>; 9],
}
impl Templates {
    const fn new() -> Self {
        Self {
            subgroups: [const { OnceLock::new() }; SUBGROUP_SLOTS],
            visibility: [const { OnceLock::new() }; 4],
            dots: [const { OnceLock::new() }; 9],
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
            Program::Dot(shape, _) => {
                // Shape admits exactly three widths and three lengths.
                // No grid, push data or GPU addresses enter this cache.
                let index = (shape.width().ilog2() - 3) * 3 + shape.components() - 2;
                Cow::Borrowed(
                    self.dots[index as usize].get_or_init(|| shape.code().into_boxed_slice()),
                )
            }
        }
    }
}
static TEMPLATES: Templates = Templates::new();

impl Launch<'_> {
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
            Program::Dot(shape, params) => shape.job(job, code, self.grid, base, params),
        }
        .map_err(io::Error::other)
    }

    pub(super) fn span(self, target: Mapping) -> io::Result<(u64, u64)> {
        let stride = self.program.stride()?;
        let (groups, local) = self.grid.dimensions();
        let bytes = u64::from(groups) * u64::from(local) * stride;
        let base = target
            .gpu_va
            .checked_add(self.offset)
            .ok_or_else(|| invalid("compute record base overflow"))?;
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
        let (preload, params) = self.program.registers();
        Command {
            grid: self.grid,
            job,
            code,
            target,
            offset: self.offset,
            bytes,
            preload,
            params,
            literals: 0,
            wls: None,
        }
        .graph(shader, expected, image, || {
            self.image(job.gpu_va, code.gpu_va, base)
        })
    }
}

/// The grid actually encoded in JM and the byte range the shader may
/// address are distinct for a protected last group.
struct Command<'a> {
    grid: Dispatch1D,
    job: Mapping,
    code: Mapping,
    target: Mapping,
    offset: u64,
    bytes: u64,
    preload: u32,
    params: &'a [u32],
    literals: usize,
    wls: Option<workgroup::Local>,
}

impl Command<'_> {
    fn graph(
        self,
        shader: &[u8],
        expected: &[u8],
        image: &[u8; COMPUTE_BYTES],
        encode: impl FnOnce() -> io::Result<[u8; COMPUTE_BYTES]>,
    ) -> io::Result<(AddressSpace, Chain)> {
        let Self {
            job,
            code,
            target,
            grid,
            offset,
            bytes,
            preload,
            params,
            literals,
            wls,
        } = self;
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
        let (groups, local) = grid.dimensions();
        let x = local.next_power_of_two().ilog2();
        let y = x + groups.next_power_of_two().ilog2();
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
            || word(208) != (2 << 12 | (u32::from(wls.is_some()) << 11))
            || word(240) != preload
            || word(260) != wls.map_or(31, |w| w.control)
            || params.len() + literals > (COMPUTE_BYTES - 328) / 4
            || params
                .iter()
                .enumerate()
                .any(|(i, &p)| word(328 + i * 4) != p)
            || image[328 + 4 * (params.len() + literals)..]
                .iter()
                .any(|&b| b != 0)
            || *image != encode()?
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
        let local_storage = Address::new(control, 256, 32);
        chain.reference(root, local_storage, pointer(176));
        if let Some(w) = wls {
            let local = space.insert(w.mapping).map_err(io::Error::other)?;
            chain.reference(
                local_storage,
                Address::new(local, 0, u64::from(w.bytes)),
                pointer(272),
            );
        }
        chain.reference(
            rsd,
            Address::new(executable, 0, shader.len() as u64),
            pointer(192),
        );
        chain.reference(push, Address::new(ssbo, offset, bytes), pointer(320));
        Ok((space, chain))
    }
}

impl Launch<'_> {
    pub(super) fn prepare(self, d: &Device, target: Mapping) -> io::Result<Prepared> {
        if matches!(self.program, Program::Dot(..)) {
            self.prepare_staged(d, target, &mut [0; DOT_STAGING_BYTES])
        } else {
            self.prepare_staged(d, target, &mut [0; STAGING_BYTES])
        }
    }

    fn prepare_staged(
        self,
        d: &Device,
        target: Mapping,
        scratch: &mut [u8],
    ) -> io::Result<Prepared> {
        let (base, _) = self.span(target)?;
        let binary = self.stage(scratch);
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
            scratch: None,
        })
    }
}

pub(super) struct Prepared {
    job: Buffer,
    code: Buffer,
    pub space: AddressSpace,
    pub chain: Chain,
    scratch: Option<Buffer>,
}

impl Prepared {
    pub(super) fn submit(
        &self,
        d: &Device,
        chain: &CheckedChain<'_>,
        buffer: &Buffer,
        deps: &[&Fence],
        usage: submit::ImageUse<'_>,
        reservation: Option<submit::Reservation>,
    ) -> io::Result<Fence> {
        let buffers = [
            &self.job,
            &self.code,
            buffer,
            self.scratch.as_ref().unwrap_or(buffer),
        ];
        d.submit_reserved(
            chain,
            &buffers[..3 + usize::from(self.scratch.is_some())],
            deps,
            crate::Stage::VertexTiler,
            usage,
            reservation,
        )
    }
}

impl Device {
    /// Submit six 32-bit dot product results per invocation. The two
    /// vectors and accumulator are copied into private job storage. The
    /// output lease covers all rows through completion of the JS1 fence.
    pub fn dispatch_dot(
        &self,
        shape: DotShape,
        grid: Dispatch1D,
        buffer: &Buffer,
        offset: u64,
        params: &[u32],
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_records(
            Launch {
                grid,
                offset,
                program: Program::Dot(shape, params),
            },
            buffer,
            deps,
        )
    }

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
            return Err(invalid("invalid or foreign compute output buffer"));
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
