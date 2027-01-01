//! One JS1 job for linear RGBA8 images. The exact coverage of the
//! readonly source, destination and edge sink is checked before submission.
use crate::{
    Buffer, Device, Fence, ImageStoreGrid, ImageStoreKernel, MemoryKind, Stage, invalid,
    require_g31, submit::ImageUse,
};
use g31_bifrost::{
    COMPUTE_BYTES,
    image::{Addresses, OUTPUT_OFFSET, Prepared, SCRATCH_OFFSET, SOURCE_OFFSET, Target},
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

pub(super) mod indirect;
#[cfg(test)]
mod tests;
mod vector;
pub use vector::VectorKernel;

/// One linear four-byte-per-pixel view. The first byte and row pitch
/// are byte counts. Each command chooses shared read or exclusive write
/// access according to the role of the view.
#[derive(Clone, Copy)]
pub struct ImageStoreSource<'a> {
    pub buffer: &'a Buffer,
    pub offset: u64,
    pub size: [u32; 2],
    pub stride: u32,
}

impl ImageStoreSource<'_> {
    pub(crate) fn validate(self, device: &Device) -> io::Result<()> {
        if self.buffer.file_id() != device.id() || !self.buffer.transfer_data() {
            return Err(invalid("invalid image storage"));
        }
        Plane {
            bo: self.buffer.mapping(),
            offset: self.offset,
            size: self.size,
            stride: self.stride,
        }
        .target()
        .map(|_| ())
    }
}

#[derive(Clone, Copy)]
struct Plane {
    bo: Mapping,
    offset: u64,
    size: [u32; 2],
    stride: u32,
}

#[derive(Clone, Copy)]
struct Launch<'a> {
    kernel: &'a ImageStoreKernel,
    grid: ImageStoreGrid,
    words: &'a [u32],
    source: Option<Plane>,
    offset: u64,
    size: [u32; 2],
    stride: u32,
}
#[derive(Clone, Copy)]
struct Maps {
    job: Mapping,
    code: Mapping,
    dst: Mapping,
    scratch: Option<Mapping>,
}

impl Plane {
    fn target(self) -> io::Result<Target> {
        let [width, height] = self.size;
        if !self.size.into_iter().all(|n| (1..=4096).contains(&n))
            || self.stride < 4 * width
            || !self.stride.is_multiple_of(4)
            || !self.offset.is_multiple_of(4)
        {
            return Err(invalid("invalid image layout"));
        }
        let bytes = self
            .bo
            .size
            .checked_sub(self.offset)
            .ok_or_else(|| invalid("image offset exceeds storage"))?;
        let last = u64::from(height - 1) * u64::from(self.stride) + u64::from(4 * width);
        if last > bytes {
            return Err(invalid("image span exceeds storage"));
        }
        let gpu = self
            .bo
            .gpu_va
            .checked_add(self.offset)
            .ok_or_else(|| invalid("image address overflow"))?;
        Ok(Target {
            gpu,
            bytes,
            size: self.size,
            stride: self.stride,
        })
    }
}

impl Launch<'_> {
    fn validate(self, dst: Mapping) -> io::Result<(Target, Option<Target>, u64)> {
        if self.words.len() != self.kernel.input_words()
            || (self.source.is_some() && !self.kernel.reads_image())
        {
            return Err(invalid("unexpected image source or uniforms"));
        }
        let output = Plane {
            bo: dst,
            offset: self.offset,
            size: self.size,
            stride: self.stride,
        }
        .target()?;
        let input = self.source.map(Plane::target).transpose()?;
        let sink = self.grid.scratch_bytes(self.size).map_err(invalid_image)?;
        Ok((output, input, sink))
    }

    fn prepare(self, m: Maps) -> io::Result<Prepared> {
        let (target, source, bytes) = self.validate(m.dst)?;
        if m.job.size < COMPUTE_BYTES as u64
            || m.scratch.is_some() != (bytes != 0)
            || m.scratch.is_some_and(|s| s.size < bytes)
        {
            return Err(invalid("image store allocation does not cover the job"));
        }
        m.code
            .executable(
                0,
                self.kernel.code_for_source(source.is_some()).len() as u64,
            )
            .map_err(io::Error::other)?;
        let a = Addresses {
            job: m.job.gpu_va,
            code: m.code.gpu_va,
            scratch: m.scratch.map(|s| s.gpu_va),
        };
        self.kernel
            .prepare_with_source(self.grid, source, target, a, self.words)
            .map_err(invalid_image)
    }

    fn graph(self, m: Maps, image: &[u8], code: &[u8]) -> io::Result<(AddressSpace, Chain)> {
        // Regenerate against authoritative mappings. An otherwise valid
        // job for another rectangle or grid must fail even with valid VAs.
        let expected = self.prepare(m)?;
        expected.validate(image, code).map_err(invalid_image)?;
        let mut space = AddressSpace::new(m.job.file);
        let mut chain = Chain::new(Address::new(m.job.bo(), 0, 192));
        self.attach(m, &expected, expected.job(), &mut space, &mut chain)?;
        Ok((space, chain))
    }

    // The typed validator checks the entire direct or armed job first.
    // Reach every pointer from the actual consumer descriptor. For an
    // indirect grid these spans cover every possible smaller launch.
    fn attach(
        self,
        m: Maps,
        expected: &Prepared,
        image: &[u8; COMPUTE_BYTES],
        space: &mut AddressSpace,
        chain: &mut Chain,
    ) -> io::Result<()> {
        let refs = expected.refs();
        let roles = [
            Some(m.job),
            Some(m.code),
            Some(m.dst),
            m.scratch,
            self.source.map(|s| s.bo),
        ];
        for (i, role) in roles.iter().enumerate() {
            let Some(bo) = role else {
                continue;
            };
            if bo.generation == 0
                || roles[..i]
                    .iter()
                    .flatten()
                    .any(|other| bo.handle == other.handle || bo.reservation == other.reservation)
            {
                return Err(invalid("image store roles must be distinct"));
            }
            space.insert(*bo).map_err(io::Error::other)?;
        }
        let job = |at, len| Address::new(m.job.bo(), at, len);
        let root = job(0, 192);
        let rsd = job(192, 64);
        let push = job(320, 256);
        let ptr = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, job(256, 32), ptr(176));
        chain.reference(root, push, ptr(112));
        chain.reference(
            rsd,
            Address::new(m.code.bo(), 0, expected.code().len() as u64),
            ptr(192),
        );
        let [w, h] = self.grid.written(self.size);
        let bytes = u64::from(h - 1) * u64::from(self.stride) + 4 * u64::from(w);
        if refs.output.bytes != bytes || refs.output.va != ptr(OUTPUT_OFFSET) {
            return Err(invalid("incorrect image write span"));
        }
        chain.reference(
            push,
            Address::new(m.dst.bo(), self.offset, bytes),
            ptr(OUTPUT_OFFSET),
        );
        match (m.scratch, refs.scratch) {
            (Some(s), Some(span)) if span.va == ptr(SCRATCH_OFFSET) => {
                chain.reference(
                    push,
                    Address::new(s.bo(), 0, span.bytes),
                    ptr(SCRATCH_OFFSET),
                );
            }
            (None, None) if ptr(SCRATCH_OFFSET) == 0 => (),
            _ => return Err(invalid("stale image edge storage")),
        }
        match (self.source, refs.source) {
            (Some(src), Some(span)) => {
                let [w, h] = self.grid.written(src.size);
                let bytes = u64::from(h - 1) * u64::from(src.stride) + 4 * u64::from(w);
                if span.va != ptr(SOURCE_OFFSET) || span.bytes != bytes {
                    return Err(invalid("incorrect image read span"));
                }
                chain.reference(
                    push,
                    Address::new(src.bo.bo(), src.offset, bytes),
                    ptr(SOURCE_OFFSET),
                );
            }
            // Pure stores may use the same FAU pair for scalar uniforms.
            (None, None) => (),
            _ => return Err(invalid("unexpected image read reference")),
        }
        Ok(())
    }
}
fn invalid_image(e: g31_bifrost::Error) -> io::Error {
    if e == g31_bifrost::Error::InvalidScratch {
        io::ErrorKind::OutOfMemory.into()
    } else {
        io::Error::new(io::ErrorKind::InvalidInput, e)
    }
}

impl Device {
    /// The destination starts at a byte offset in this device's BO. Pitch
    /// is in bytes. Clipping the dispatch never changes the row pitch.
    #[allow(
        clippy::too_many_arguments,
        reason = "The grid, pixel extent, row pitch and dependencies belong to the same image dispatch"
    )]
    pub fn dispatch_image(
        &self,
        kernel: &ImageStoreKernel,
        grid: ImageStoreGrid,
        words: &[u32],
        dst: &Buffer,
        offset: u64,
        size: [u32; 2],
        stride: u32,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_image_with_source(kernel, grid, words, None, dst, offset, size, stride, deps)
    }

    /// Bind a distinct readonly BO for the lifetime of the job. An unbound
    /// image returns zero and does not add a BO or a LOAD to the dispatch.
    #[allow(
        clippy::too_many_arguments,
        reason = "The optional read view accompanies the original image dispatch arguments"
    )]
    pub fn dispatch_image_with_source(
        &self,
        kernel: &ImageStoreKernel,
        grid: ImageStoreGrid,
        words: &[u32],
        src: Option<ImageStoreSource<'_>>,
        dst: &Buffer,
        offset: u64,
        size: [u32; 2],
        stride: u32,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let reader = src.map(|s| s.buffer);
        let launch = self.image_launch(kernel, grid, words, src, dst, offset, size, stride)?;
        let Storage {
            job,
            code,
            scratch,
            maps,
        } = launch.allocate(self, dst)?;
        let p = launch.prepare(maps)?;
        let (space, chain) = launch.graph(maps, p.job(), p.code())?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        code.write(0, p.code())?;
        job.write(0, p.job())?;
        let mut bos = [&job, &code, dst, dst, dst];
        let mut count = 3;
        if let Some(sink) = &scratch {
            bos[count] = sink;
            count += 1;
        }
        let outputs = count;
        if let Some(source) = reader {
            bos[count] = source;
            count += 1;
        }
        // Use the same atomic writer set with an additional shared read.
        // Pending owns all leases even if the caller drops the fence.
        let writers = &bos[2..outputs];
        let usage = match reader {
            Some(source) => ImageUse::AddressWithReader(writers, source),
            None => ImageUse::Feedback(writers),
        };
        self.submit_inner(&checked, &bos[..count], deps, Stage::VertexTiler, usage)
    }
}

struct Storage {
    job: Buffer,
    code: Buffer,
    scratch: Option<Buffer>,
    maps: Maps,
}

impl Launch<'_> {
    fn allocate(self, device: &Device, dst: &Buffer) -> io::Result<Storage> {
        let (_, _, edge) = self.validate(dst.mapping())?;
        // Reserve before any GEM allocation. A rejected job drops this
        // BO and its token; an accepted job transfers both to Pending.
        let scratch = dst
            .image_scratch_charge(edge)?
            .map(|(pages, charge)| {
                let mut buffer = device.allocate(pages, MemoryKind::Data)?;
                buffer.charge_texture(&charge, None)?;
                Ok::<_, io::Error>(buffer)
            })
            .transpose()?;
        let job = device.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = device.allocate(
            u32::try_from(self.kernel.code_for_source(self.source.is_some()).len())
                .map_err(|_| invalid("oversized image shader"))?,
            MemoryKind::Code,
        )?;
        let maps = Maps {
            job: job.mapping(),
            code: code.mapping(),
            dst: dst.mapping(),
            scratch: scratch.as_ref().map(Buffer::mapping),
        };
        Ok(Storage {
            job,
            code,
            scratch,
            maps,
        })
    }
}

impl Device {
    #[allow(
        clippy::too_many_arguments,
        reason = "Image layout and read view are independent"
    )]
    fn image_launch<'a>(
        &self,
        kernel: &'a ImageStoreKernel,
        grid: ImageStoreGrid,
        words: &'a [u32],
        src: Option<ImageStoreSource<'_>>,
        dst: &Buffer,
        offset: u64,
        size: [u32; 2],
        stride: u32,
    ) -> io::Result<Launch<'a>> {
        let info = self.info();
        require_g31(info.gpu_id.into(), info.js_present, info.shader_present)?;
        if dst.file_id() != self.id() || !dst.transfer_data() {
            return Err(invalid("invalid image store destination"));
        }
        let reader = src.map(|s| s.buffer);
        if reader
            .is_some_and(|b| b.file_id() != self.id() || !b.transfer_data() || b.shares_image(dst))
        {
            return Err(invalid("invalid image load source"));
        }
        Ok(Launch {
            kernel,
            grid,
            words,
            source: src.map(|s| Plane {
                bo: s.buffer.mapping(),
                offset: s.offset,
                size: s.size,
                stride: s.stride,
            }),
            offset,
            size,
            stride,
        })
    }
}
