//! One JS1 job for a write-only linear RGBA8 image. The exact coverage
//! and any redirected edge words are checked before either BO is writable.
use crate::{
    Buffer, Device, Fence, ImageStoreGrid, ImageStoreKernel, MemoryKind, Stage, invalid,
    require_g31, submit::ImageUse,
};
use g31_bifrost::{
    COMPUTE_BYTES,
    image::{Addresses, OUTPUT_OFFSET, Prepared, SCRATCH_OFFSET, Target},
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Launch<'a> {
    kernel: &'a ImageStoreKernel,
    grid: ImageStoreGrid,
    words: &'a [u32],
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

impl Launch<'_> {
    fn validate(self, dst: Mapping) -> io::Result<(Target, u64)> {
        let sink = self.grid.scratch_bytes(self.size).map_err(invalid_image)?;
        let [width, height] = self.size;
        if self.words.len() != self.kernel.input_words()
            || self.stride < 4 * width
            || !self.stride.is_multiple_of(4)
            || !self.offset.is_multiple_of(4)
        {
            return Err(invalid("invalid image store layout or uniforms"));
        }
        let bytes = dst
            .size
            .checked_sub(self.offset)
            .ok_or(invalid("image offset exceeds storage"))?;
        let last = u64::from(height - 1) * u64::from(self.stride) + u64::from(4 * width);
        if last > bytes {
            return Err(invalid("image span exceeds storage"));
        }
        let gpu = dst
            .gpu_va
            .checked_add(self.offset)
            .ok_or(invalid("image address overflow"))?;
        Ok((
            Target {
                gpu,
                bytes,
                size: self.size,
                stride: self.stride,
            },
            sink,
        ))
    }

    fn prepare(self, m: Maps) -> io::Result<Prepared> {
        let (target, bytes) = self.validate(m.dst)?;
        if m.job.size < COMPUTE_BYTES as u64
            || m.scratch.is_some() != (bytes != 0)
            || m.scratch.is_some_and(|s| s.size < bytes)
        {
            return Err(invalid("image store allocation does not cover the job"));
        }
        m.code
            .executable(0, self.kernel.code().len() as u64)
            .map_err(io::Error::other)?;
        let a = Addresses {
            job: m.job.gpu_va,
            code: m.code.gpu_va,
            scratch: m.scratch.map(|s| s.gpu_va),
        };
        self.kernel
            .prepare(self.grid, target, a, self.words)
            .map_err(invalid_image)
    }

    fn graph(self, m: Maps, image: &[u8], code: &[u8]) -> io::Result<(AddressSpace, Chain)> {
        // Regenerate against authoritative mappings. An otherwise valid
        // job for another rectangle or grid must fail even with valid VAs.
        let expected = self.prepare(m)?;
        expected.validate(image, code).map_err(invalid_image)?;
        let refs = expected.refs();
        let mut space = AddressSpace::new(m.job.file);
        let roles = [m.job, m.code, m.dst, m.scratch.unwrap_or(m.dst)];
        for (i, bo) in roles[..3 + usize::from(m.scratch.is_some())]
            .iter()
            .enumerate()
        {
            if bo.generation == 0
                || roles[..i]
                    .iter()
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
        let mut chain = Chain::new(root);
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, job(256, 32), ptr(176));
        chain.reference(root, push, ptr(112));
        chain.reference(
            rsd,
            Address::new(m.code.bo(), 0, code.len() as u64),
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
        Ok((space, chain))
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
        let info = self.info();
        require_g31(info.gpu_id.into(), info.js_present, info.shader_present)?;
        if dst.file_id() != self.id() || !dst.transfer_data() {
            return Err(invalid("invalid image store destination"));
        }
        let launch = Launch {
            kernel,
            grid,
            words,
            offset,
            size,
            stride,
        };
        let (_, edge) = launch.validate(dst.mapping())?;
        // Reserve before any GEM allocation. A rejected job drops this
        // BO and its token; an accepted job transfers both to Pending.
        let scratch = dst
            .image_scratch_charge(edge)?
            .map(|(pages, charge)| {
                let mut buffer = self.allocate(pages, MemoryKind::Data)?;
                buffer.charge_texture(&charge, None)?;
                Ok::<_, io::Error>(buffer)
            })
            .transpose()?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(
            u32::try_from(kernel.code().len()).map_err(|_| invalid("oversized image shader"))?,
            MemoryKind::Code,
        )?;
        let maps = Maps {
            job: job.mapping(),
            code: code.mapping(),
            dst: dst.mapping(),
            scratch: scratch.as_ref().map(Buffer::mapping),
        };
        let p = launch.prepare(maps)?;
        let (space, chain) = launch.graph(maps, p.job(), p.code())?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        code.write(0, p.code())?;
        job.write(0, p.job())?;
        let bos = [&job, &code, dst, scratch.as_ref().unwrap_or(dst)];
        let active = &bos[..3 + usize::from(scratch.is_some())];
        // The feedback reservation already handles multiple write-only
        // outputs atomically. Pending retains both sink and image plus
        // control BOs even if the application drops its fence.
        self.submit_inner(
            &checked,
            active,
            deps,
            Stage::VertexTiler,
            ImageUse::Feedback(&active[2..]),
        )
    }
}
