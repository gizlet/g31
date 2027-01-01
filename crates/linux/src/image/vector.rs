//! Direct v7 compute. One SSBO, optionally a distinct linear RGBA8 plane,
//! and private workgroup memory. Every GPU address is reachable from the
//! same checked job and every allocation is retained by the submission.
use super::{
    Address, AddressSpace, Buffer, COMPUTE_BYTES, Chain, Device, Fence, ImageStoreGrid,
    ImageStoreSource, ImageUse, Mapping, MemoryKind, Plane, Stage, invalid, io,
};
use crate::{submit, unsupported};
mod cache;
pub use cache::VectorKernel;
use g31_bifrost::{
    image::Span,
    vector::{Launch, Plan},
};

#[derive(Clone, Copy)]
struct Dispatch<'a> {
    plan: Plan<'a>,
    words: &'a [u32],
    storage: Mapping,
    offset: u64,
    range: u64,
    image: Option<Plane>,
}
#[derive(Clone, Copy)]
struct Maps {
    job: Mapping,
    code: Mapping,
    wls: Option<Mapping>,
}
impl Dispatch<'_> {
    fn encode(self, m: Maps) -> io::Result<[u8; COMPUTE_BYTES]> {
        if self
            .offset
            .checked_add(self.range)
            .is_none_or(|end| end > self.storage.size)
            || m.job.size < COMPUTE_BYTES as u64
            || m.wls.is_some() != (self.plan.wls_bytes() > 0)
            || m.wls
                .is_some_and(|w| w.bda || w.size < u64::from(self.plan.wls_bytes()))
        {
            return Err(invalid("invalid vector compute storage"));
        }
        m.code
            .executable(0, self.plan.code().len() as u64)
            .map_err(io::Error::other)?;
        self.plan
            .encode(Launch {
                job: m.job.gpu_va,
                code: m.code.gpu_va,
                storage: Span {
                    va: self
                        .storage
                        .gpu_va
                        .checked_add(self.offset)
                        .ok_or_else(|| invalid("SSBO address overflow"))?,
                    bytes: self.range,
                },
                image: self.image.map(Plane::target).transpose()?,
                words: self.words,
                wls: m.wls.map_or(0, |w| w.gpu_va),
            })
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }
    fn graph(
        self,
        m: Maps,
        job: &[u8; COMPUTE_BYTES],
        code: &[u8],
    ) -> io::Result<(AddressSpace, Chain)> {
        if job != &self.encode(m)? || code != self.plan.code() {
            return Err(invalid("stale vector job or executable"));
        }
        let mut space = AddressSpace::new(m.job.file);
        let roles = [
            Some(m.job),
            Some(m.code),
            Some(self.storage),
            self.image.map(|v| v.bo),
            m.wls,
        ];
        for (i, role) in roles.iter().enumerate() {
            let Some(bo) = role else { continue };
            if bo.generation == 0
                || roles[..i]
                    .iter()
                    .flatten()
                    .any(|p| p.handle == bo.handle || p.reservation == bo.reservation)
            {
                return Err(invalid("aliased vector compute allocations"));
            }
            space.insert(*bo).map_err(io::Error::other)?;
        }
        let ptr = |at: usize| u64::from_le_bytes(job[at..at + 8].try_into().unwrap());
        let part = |at, bytes| Address::new(m.job.bo(), at, bytes);
        let (root, rsd, local, push) = (part(0, 192), part(192, 64), part(256, 32), part(320, 256));
        let mut chain = Chain::new(root);
        chain.reference(root, push, ptr(112));
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, local, ptr(176));
        chain.reference(
            rsd,
            Address::new(m.code.bo(), 0, code.len() as u64),
            ptr(192),
        );
        chain.reference(
            push,
            Address::new(self.storage.bo(), self.offset, self.plan.storage_bytes()),
            ptr(320),
        );
        if let Some(img) = self.image {
            let [w, h] = img.size;
            let len = u64::from(h - 1) * u64::from(img.stride) + 4 * u64::from(w);
            chain.reference(push, Address::new(img.bo.bo(), img.offset, len), ptr(328));
        }
        if let Some(w) = m.wls {
            chain.reference(
                local,
                Address::new(w.bo(), 0, self.plan.wls_bytes().into()),
                ptr(272),
            );
        }
        Ok((space, chain))
    }
}

impl Device {
    /// Dispatch a compiled 2D SSBO program. An image destination turns the
    /// SSBO into a shared read lease. A prior writer must be retired first.
    pub fn dispatch_vector(
        &self,
        kernel: &VectorKernel,
        grid: ImageStoreGrid,
        words: &[u32],
        storage: (&Buffer, u64, u64),
        image: Option<ImageStoreSource<'_>>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.vector(kernel, grid, words, storage, image, None, deps)
    }

    /// As `dispatch_vector` with an image destination, but the caller
    /// already holds that plane's exclusive write lease and keeps it until
    /// this job's fence (and any GPU consumer chained on it) completes.
    #[allow(
        clippy::too_many_arguments,
        reason = "dispatch_vector's bindings plus the caller-owned write lease"
    )]
    pub fn dispatch_vector_owned(
        &self,
        kernel: &VectorKernel,
        grid: ImageStoreGrid,
        words: &[u32],
        storage: (&Buffer, u64, u64),
        image: ImageStoreSource<'_>,
        owner: &crate::ImageWrite,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if !owner.owns(image.buffer) {
            return Err(invalid("image write lease does not own the destination"));
        }
        // The next pass with tile checksums may run under this lease.
        image.buffer.invalidate_crc();
        self.vector(kernel, grid, words, storage, Some(image), Some(owner), deps)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "One shared body for the owned and the leased destination"
    )]
    fn vector(
        &self,
        kernel: &VectorKernel,
        grid: ImageStoreGrid,
        words: &[u32],
        storage: (&Buffer, u64, u64),
        image: Option<ImageStoreSource<'_>>,
        owner: Option<&crate::ImageWrite>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let (ssbo, offset, range) = storage;
        if ssbo.file_id() != self.id()
            || !ssbo.address_data()
            || image.is_some() != kernel.writes_image()
            || words.len() != kernel.input_words()
            || offset
                .checked_add(range)
                .is_none_or(|end| end > ssbo.size())
        {
            return Err(invalid("invalid vector compute bindings"));
        }
        if let Some(dst) = image {
            dst.validate(self)?;
            if dst.buffer.shares_image(ssbo) || grid.written(dst.size) != grid.covered() {
                return Err(invalid("invalid vector image target"));
            }
        }
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let limits = self
            .0
            .workgroup
            .ok_or_else(|| unsupported("workgroup limits unavailable"))?;
        let [x, y] = kernel.local();
        let resident = limits.vector_residency(x * y)?;
        let plan = kernel
            .plan(grid, self.info().shader_present, resident)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        if range < plan.storage_bytes() || !offset.is_multiple_of(16) {
            return Err(invalid("invalid vec4 buffer span"));
        }
        let dispatch = Dispatch {
            plan,
            words,
            storage: ssbo.mapping(),
            offset,
            range,
            image: image.map(|v| Plane {
                bo: v.buffer.mapping(),
                offset: v.offset,
                size: v.size,
                stride: v.stride,
            }),
        };
        let resources = kernel.acquire(self, plan, |bytes, kind| self.allocate(bytes, kind))?;
        let cache::Resources { job, code, wls, .. } = &resources;
        let m = Maps {
            job: job.mapping(),
            code: code.mapping(),
            wls: wls.as_ref().map(Buffer::mapping),
        };
        let bytes = dispatch.encode(m)?;
        let (space, chain) = dispatch.graph(m, &bytes, plan.code())?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        if resources.upload {
            code.write(0, plan.code())?;
        }
        job.write(0, &bytes)?;
        let mut bos = [job, code, ssbo, ssbo, ssbo];
        let mut count = 3;
        let usage = if let Some(dst) = image {
            bos[count] = dst.buffer;
            count += 1;
            if owner.is_some() {
                ImageUse::OwnedTransfer(ssbo)
            } else {
                ImageUse::Transfer(dst.buffer, Some(ssbo))
            }
        } else {
            ImageUse::Transfer(ssbo, None)
        };
        if let Some(w) = wls {
            bos[count] = w;
            count += 1;
        }
        let fence = self.submit_inner(&checked, &bos[..count], deps, Stage::VertexTiler, usage)?;
        kernel.publish(resources, &fence);
        Ok(fence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_bifrost::vector::{Op::*, Space::*};
    fn mapping(handle: u32) -> Mapping {
        Mapping {
            file: 1,
            handle,
            generation: handle.into(),
            reservation: handle.into(),
            gpu_va: u64::from(handle + 1) << 24,
            size: 4096,
            bda: false,
        }
    }
    #[test]
    fn checked_graph_retains_storage_plane_and_workgroup_memory() {
        let k = g31_bifrost::vector::Kernel::new(
            [4, 2],
            8,
            &[
                X,
                Load(Storage, 0, 2),
                LocalX,
                Store(Shared, 2, [1; 4]),
                Barrier,
                Load(Shared, 2, 0),
                Image([5; 4]),
            ],
        )
        .unwrap();
        let plan = k
            .plan(ImageStoreGrid::new([2, 1], k.local()).unwrap(), 1, 2)
            .unwrap();
        let maps = Maps {
            job: mapping(1),
            code: mapping(2),
            wls: Some(mapping(5)),
        };
        let image = Plane {
            bo: mapping(4),
            offset: 16,
            size: [8, 2],
            stride: 64,
        };
        let launch = Dispatch {
            plan,
            words: &[],
            storage: mapping(3),
            offset: 64,
            range: 128,
            image: Some(image),
        };
        let job = launch.encode(maps).unwrap();
        let (space, chain) = launch.graph(maps, &job, k.code()).unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), &[1, 2, 3, 4, 5]);
        for i in [
            32, 40, 112, 120, 176, 192, 208, 240, 260, 272, 320, 328, 336,
        ] {
            let mut stale = job;
            stale[i] ^= 1;
            assert!(launch.graph(maps, &stale, k.code()).is_err());
        }
        let mut code = k.code().to_vec();
        code[1] ^= 0x20;
        assert!(launch.graph(maps, &job, &code).is_err());
        let mut alias = launch;
        alias.storage.reservation = image.bo.reservation;
        assert!(alias.graph(maps, &job, k.code()).is_err());
        assert!(
            Dispatch {
                range: 127,
                ..launch
            }
            .encode(maps)
            .is_err()
        );
        assert!(
            Dispatch {
                offset: 4080,
                ..launch
            }
            .encode(maps)
            .is_err()
        );
        assert!(launch.encode(Maps { wls: None, ..maps }).is_err());
    }
}
