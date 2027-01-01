//! One physical-storage launch owns an exact command image, executable
//! and a snapshot of every reachable address-enabled allocation on the
//! calling logical device. No host mapping of a GPU table is needed.
use crate::{
    AddressOperation as Op, Buffer, Device, Dispatch1D, Fence, MemoryKind, Stage, invalid,
    memory::Storage,
    probe,
    submit::{self, ImageUse},
};
use g31_bifrost::{COMPUTE_BYTES, JobHeader, JobType, isa::PREFETCH_PADDING};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{
    collections::{HashMap, HashSet},
    io,
    sync::{Arc, Weak},
};

pub const MAX_ADDRESS_BUFFERS: usize = 4096;

mod indirect;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Pointer {
    allocation: usize,
    address: Address,
}

impl Pointer {
    fn overlaps(self, rhs: Self) -> bool {
        self.address.offset < rhs.address.offset + rhs.address.bytes
            && rhs.address.offset < self.address.offset + self.address.bytes
    }
}

#[derive(Clone, Copy)]
enum Access {
    Publish(Pointer, Pointer, Pointer),
    Direct(Pointer, Pointer),
    Indirect(Pointer),
}

impl Access {
    // Distinct GEM objects sharing a write domain still need separate
    // mappings and kernel handles. Deduplicate their image leases only.
    fn usage<'a>(
        self,
        bos: &[&'a Buffer],
        writers: &'a mut Vec<&'a Buffer>,
    ) -> io::Result<ImageUse<'a>> {
        match self {
            // The pointer values remain graph edges even when they name
            // the table itself. Only the two table writes access memory.
            Self::Publish(table, ..) => Ok(ImageUse::Transfer(bos[table.allocation], None)),
            Self::Direct(src, dst) => {
                let read = bos[src.allocation];
                let write = bos[dst.allocation];
                let alias = write.shares_image(read);
                if alias && src.overlaps(dst) && src.address.offset != dst.address.offset {
                    return Err(invalid("partially overlapping physical storage ranges"));
                }
                Ok(ImageUse::Transfer(write, (!alias).then_some(read)))
            }
            Self::Indirect(_) => {
                let mut seen = HashSet::new();
                seen.try_reserve(bos.len()).map_err(io::Error::other)?;
                writers
                    .try_reserve_exact(bos.len())
                    .map_err(io::Error::other)?;
                for &b in bos {
                    if seen.insert(b.image_identity()) {
                        writers.push(b);
                    }
                }
                writers.sort_unstable_by_key(|b| b.handle());
                Ok(ImageUse::Address(writers))
            }
        }
    }
}

struct Plan<'a> {
    space: AddressSpace,
    mappings: &'a [Mapping],
    op: Op,
    grid: Dispatch1D,
    push: &'a [u8],
    access: Access,
}

fn wide(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().unwrap())
}

impl<'a> Plan<'a> {
    // This step precedes private BO allocation. Explicit pointers can only
    // name the supplied data mappings, never a job or executable.
    fn new(
        file: u64,
        op: Op,
        grid: Dispatch1D,
        push: &'a [u8],
        mappings: &'a [Mapping],
    ) -> io::Result<Self> {
        if !(1..=MAX_ADDRESS_BUFFERS).contains(&mappings.len())
            || push.len() != op.push_bytes()
            || op == Op::Publish && grid.dimensions() != (1, 1)
        {
            return Err(invalid("unsupported physical-storage launch"));
        }
        let mut space = AddressSpace::new(file);
        let mut handles = HashSet::new();
        handles
            .try_reserve(mappings.len())
            .map_err(io::Error::other)?;
        for &m in mappings {
            if !m.bda || m.generation == 0 || !handles.insert(m.handle) {
                return Err(invalid("duplicate or invalid BDA candidate"));
            }
            space.insert(m).map_err(io::Error::other)?;
        }
        let pointer = |at, bytes, alignment| {
            let va = wide(push, at);
            if !va.is_multiple_of(alignment) {
                return Err(invalid("misaligned device address"));
            }
            mappings
                .iter()
                .enumerate()
                .find_map(|(allocation, m)| {
                    let offset = va.checked_sub(m.gpu_va)?;
                    if offset.checked_add(bytes)? > m.size {
                        return None;
                    }
                    Some(Pointer {
                        allocation,
                        address: Address::new(m.bo(), offset, bytes),
                    })
                })
                .ok_or_else(|| invalid("uncovered device address"))
        };
        let bytes = grid.output_bytes();
        let access = match op {
            Op::Publish => {
                Access::Publish(pointer(0, 16, 8)?, pointer(8, 4, 4)?, pointer(16, 4, 4)?)
            }
            Op::Direct => Access::Direct(pointer(0, bytes, 4)?, pointer(8, bytes, 4)?),
            Op::Indirect => {
                if mappings.iter().all(|m| m.size < bytes) {
                    return Err(invalid("no BDA candidate can cover this grid"));
                }
                Access::Indirect(pointer(0, 16, 8)?)
            }
        };
        Ok(Self {
            space,
            mappings,
            op,
            grid,
            push,
            access,
        })
    }

    fn graph(
        self,
        job: Mapping,
        code: Mapping,
        binary: &[u8],
        image: &[u8; COMPUTE_BYTES],
    ) -> io::Result<(AddressSpace, Chain)> {
        self.graph_with(job, code, binary, image, None)
    }
    fn graph_with(
        mut self,
        job: Mapping,
        code: Mapping,
        binary: &[u8],
        image: &[u8; COMPUTE_BYTES],
        patch: Option<indirect::Patch<'_>>,
    ) -> io::Result<(AddressSpace, Chain)> {
        if job.bda
            || code.bda
            || job.generation == 0
            || code.generation == 0
            || job.handle == code.handle
            || job.size < COMPUTE_BYTES as u64
            || binary.len() <= PREFETCH_PADDING
            || !binary.len().is_multiple_of(16)
            || binary != self.op.code()
        {
            return Err(invalid("invalid BDA control or shader image"));
        }
        code.executable(0, binary.len() as u64)
            .map_err(io::Error::other)?;
        let header = JobHeader::decode(image).map_err(io::Error::other)?;
        let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        let (groups, local) = self.grid.dimensions();
        let x = local.next_power_of_two().ilog2();
        let y = x + groups.next_power_of_two().ilog2();
        let preload = ((self.push.len() as u32 / 8) << 15) | (1 << 12);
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
            || &image[320..320 + self.push.len()] != self.push
            || *image
                != self
                    .op
                    .job(job.gpu_va, code.gpu_va, self.grid, self.push)
                    .map_err(io::Error::other)?
        {
            return Err(invalid("physical-storage command image changed"));
        }
        let descriptor = self.space.insert(job).map_err(io::Error::other)?;
        let executable = self.space.insert(code).map_err(io::Error::other)?;
        let root = Address::new(descriptor, 0, 192);
        let rsd = Address::new(descriptor, 192, 64);
        let uniforms = Address::new(descriptor, 320, 256);
        // The normal image above is the verified immutable template.
        // Only the private header and Invocation fields may differ in
        // the armed consumer. Its pointer graph remains identical.
        let mut chain = if let Some(patch) = patch {
            if patch.expected.grid() != self.grid {
                return Err(invalid("address patch grid mismatch"));
            }
            let first = match self.access {
                Access::Direct(p, _) | Access::Publish(p, _, _) | Access::Indirect(p) => {
                    p.address.bytes
                }
            };
            patch.attach(&mut self.space, job, code, image, binary, first)?
        } else {
            Chain::new(root)
        };
        chain.uses_bda = true;
        chain.reference(root, uniforms, wide(image, 112));
        chain.reference(root, rsd, wide(image, 120));
        chain.reference(root, Address::new(descriptor, 256, 32), wide(image, 176));
        chain.reference(
            rsd,
            Address::new(executable, 0, binary.len() as u64),
            wide(image, 192),
        );
        let mut bind = |p: Pointer, offset: usize| {
            chain.reference(uniforms, p.address, wide(image, 320 + offset))
        };
        let source = match self.access {
            Access::Publish(table, src, dst) => {
                bind(table, 0);
                bind(src, 8);
                bind(dst, 16);
                uniforms
            }
            Access::Direct(src, dst) => {
                bind(src, 0);
                bind(dst, 8);
                uniforms
            }
            Access::Indirect(table) => {
                bind(table, 0);
                table.address
            }
        };
        // Pin the supplied generations as graph edges too. Removing or
        // recycling even an indirect-only candidate must invalidate it.
        for m in self.mappings {
            chain.indirect(source, Address::new(m.bo(), 0, m.size));
        }
        Ok((self.space, chain))
    }
}

impl Device {
    fn address_mapping(
        &self,
        b: &Buffer,
        registry: &HashMap<u32, Weak<Storage>>,
    ) -> io::Result<Mapping> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if b.file_id() != self.id()
            || !b.address_data()
            || !registry
                .get(&b.handle())
                .is_some_and(|registered| registered.as_ptr() == Arc::as_ptr(&b.0))
        {
            return Err(invalid("invalid or foreign BDA allocation"));
        }
        Ok(Mapping {
            bda: true,
            ..b.mapping()
        })
    }

    /// Return the base VA of a live, data-only allocation on this render
    /// file. The caller separately checks the logical device and subrange.
    pub fn buffer_address(&self, b: &Buffer) -> io::Result<u64> {
        let registry = self
            .0
            .buffers
            .lock()
            .map_err(|_| io::Error::other("poisoned GEM table"))?;
        Ok(self.address_mapping(b, &registry)?.gpu_va)
    }

    /// Submit a single JS1 operation. The caller must supply a complete,
    /// unique snapshot of all reachable allocations on this logical device.
    /// For Indirect, valid GPU table entries must designate aligned spans
    /// within this snapshot. Its contents are never inspected on the CPU.
    pub fn dispatch_address(
        &self,
        op: Op,
        grid: Dispatch1D,
        push: &[u8],
        buffers: &[&Buffer],
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if !(1..=MAX_ADDRESS_BUFFERS).contains(&buffers.len()) {
            return Err(invalid("invalid BDA snapshot size"));
        }
        let mut mappings = Vec::new();
        mappings
            .try_reserve_exact(buffers.len())
            .map_err(io::Error::other)?;
        {
            let registry = self
                .0
                .buffers
                .lock()
                .map_err(|_| io::Error::other("poisoned GEM table"))?;
            for &b in buffers {
                mappings.push(self.address_mapping(b, &registry)?);
            }
        }
        let plan = Plan::new(self.id(), op, grid, push, &mappings)?;
        let mut writers = Vec::new();
        let usage = plan.access.usage(buffers, &mut writers)?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let binary = op.code();
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(
            binary
                .len()
                .try_into()
                .map_err(|_| invalid("oversized address shader"))?,
            MemoryKind::Code,
        )?;
        let image = op
            .job(job.gpu_va(), code.gpu_va(), grid, push)
            .map_err(io::Error::other)?;
        let (space, chain) = plan.graph(job.mapping(), code.mapping(), &binary, &image)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        let mut bos = Vec::new();
        bos.try_reserve_exact(buffers.len() + 2)
            .map_err(io::Error::other)?;
        bos.extend_from_slice(buffers);
        bos.extend([&job, &code]);
        code.write(0, &binary)?;
        job.write(0, &image)?;
        self.submit_inner(&checked, &bos, deps, Stage::VertexTiler, usage)
    }
}
