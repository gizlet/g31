//! A rectangular four-byte texel transfer is one checked JS1 chain, even with
//! padding on both sides. Nothing reads or rewrites destination guards.
use super::*;
#[cfg(test)]
mod clamp;
use crate::{
    ColorAttachment, ImageStoreSource, ResolveRegion, Stage, WordConversion, submit::ImageUse,
};

struct Runs(Vec<Plan>);
impl Runs {
    fn new(
        (src, from, src_pitch): (Mapping, u64, u32),
        (dst, to, dst_pitch): (Mapping, u64, u32),
        [width, height]: [u32; 2],
    ) -> io::Result<Self> {
        if !(1..=16384).contains(&width)
            || !(1..=16384).contains(&height)
            || src.handle == dst.handle
            || src.reservation == dst.reservation
            || !from.is_multiple_of(4)
            || !to.is_multiple_of(4)
            || [src_pitch, dst_pitch]
                .iter()
                .any(|p| !p.is_multiple_of(4) || *p < width * 4)
        {
            return Err(invalid("invalid source or destination rows"));
        }
        let bytes = u64::from(width) * 4;
        let tight = bytes == u64::from(src_pitch) && src_pitch == dst_pitch;
        let count = if tight { 1 } else { height };
        let len = if tight {
            bytes * u64::from(height)
        } else {
            bytes
        };
        let mut runs = Vec::new();
        runs.try_reserve_exact(count as usize)
            .map_err(io::Error::other)?;
        for i in 0..count {
            let at = |base: u64, pitch: u32| {
                base.checked_add(u64::from(i) * u64::from(pitch))
                    .ok_or(invalid("row address overflow"))
            };
            runs.push(Plan::new(
                (dst, at(to, dst_pitch)?),
                Some((src, at(from, src_pitch)?)),
                0,
                len,
            )?);
        }
        Ok(Self(runs))
    }
    fn count(&self) -> usize {
        self.0.iter().map(|p| p.work.chunks().count()).sum()
    }
    fn clamped(mut self, conversion: WordConversion) -> io::Result<Self> {
        for plan in &mut self.0 {
            plan.work = plan.work.clamped(conversion).map_err(io::Error::other)?;
        }
        Ok(self)
    }
    fn graph(
        &self,
        job: Mapping,
        code: Mapping,
        image: &[[u8; COMPUTE_BYTES]],
        binary: &[u8],
    ) -> io::Result<(AddressSpace, Chain)> {
        let first = self
            .0
            .first()
            .ok_or(invalid("missing image transfer run"))?;
        if binary != first.work.code() {
            return Err(invalid("wrong image transfer program"));
        }
        Plan::chain(&self.0, job, code, image)
    }
    fn encode(&self, job: Mapping, code: Mapping) -> io::Result<Vec<[u8; COMPUTE_BYTES]>> {
        let n = self.count();
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(invalid("too many row jobs"));
        }
        address(job, 0, (n * COMPUTE_BYTES) as u64)?;
        let mut image = Vec::new();
        image.try_reserve_exact(n).map_err(io::Error::other)?;
        image.resize(n, [0; COMPUTE_BYTES]);
        let mut start = 0;
        for plan in &self.0 {
            let end = start + plan.work.chunks().count();
            let at = job.gpu_va + (start * COMPUTE_BYTES) as u64;
            plan.work
                .encode(at, code.gpu_va, &mut image[start..end])
                .map_err(io::Error::other)?;
            start = end;
        }
        // Rebase each independently encoded row's indices and connect its
        // last job to the next row. The address graph checks these fields.
        for (i, g) in image.iter_mut().enumerate() {
            g[18..20].copy_from_slice(&((i + 1) as u16).to_le_bytes());
            g[20..22].copy_from_slice(&(i as u16).to_le_bytes());
            if i + 1 < n {
                let next = job.gpu_va + ((i + 1) * COMPUTE_BYTES) as u64;
                g[24..32].copy_from_slice(&next.to_le_bytes());
            }
        }
        Ok(image)
    }
}

pub(crate) struct Rows<'a> {
    job: Buffer,
    code: Buffer,
    src: &'a Buffer,
    dst: &'a Buffer,
    space: AddressSpace,
    chain: Chain,
}

impl<'a> Rows<'a> {
    /// Encode the entire copy before submitting the resolve.
    pub fn prepare(
        device: &Device,
        src: ColorAttachment<'a>,
        dst: ColorAttachment<'a>,
        dst_offset: u32,
        region: ResolveRegion,
    ) -> io::Result<Self> {
        let runs = Runs::new(
            (
                src.buffer.mapping(),
                pixel(0, src.stride, region.src),
                src.stride,
            ),
            (
                dst.buffer.mapping(),
                pixel(dst_offset, dst.stride, region.dst),
                dst.stride,
            ),
            region.extent,
        )?;
        Self::build(device, src.buffer, dst.buffer, runs)
    }

    fn build(device: &Device, src: &'a Buffer, dst: &'a Buffer, runs: Runs) -> io::Result<Self> {
        let bytes = u32::try_from(runs.count() * COMPUTE_BYTES).map_err(io::Error::other)?;
        let job = device.allocate(bytes, MemoryKind::Data)?;
        let code = device.allocate(CODE_BYTES as u32, MemoryKind::Code)?;
        let image = runs.encode(job.mapping(), code.mapping())?;
        let binary = runs.0[0].work.code();
        let (space, chain) = runs.graph(job.mapping(), code.mapping(), &image, &binary)?;
        space.check(&chain).map_err(io::Error::other)?;
        code.write(0, &binary)?;
        job.write(0, image.as_flattened())?;
        Ok(Self {
            job,
            code,
            src,
            dst,
            space,
            chain,
        })
    }
    pub fn submit(
        self,
        device: &Device,
        target: Arc<RenderWrite>,
        resolve: impl FnOnce() -> io::Result<Fence>,
    ) -> io::Result<Fence> {
        let checked = self.space.check(&self.chain).map_err(io::Error::other)?;
        let ready = resolve()?;
        device.submit_inner(
            &checked,
            &[&self.job, &self.code, self.src, self.dst],
            &[&ready],
            Stage::VertexTiler,
            ImageUse::Target(&mut Some(target)),
        )
    }
}

impl Device {
    /// Copy raw 32-bit texels without colour conversion or sampling.
    /// The two plane offsets and pitches are independent. No row padding
    /// is read or overwritten. The fence owns both image leases.
    pub fn copy_image_words(
        &self,
        src: ImageStoreSource<'_>,
        dst: ImageStoreSource<'_>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.transfer_image_words(src, dst, None, deps)
    }

    /// A fixed signed/unsigned conversion on JS1, with the same exact
    /// row windows and leases as a raw integer image copy.
    pub fn copy_image_words_clamped(
        &self,
        src: ImageStoreSource<'_>,
        dst: ImageStoreSource<'_>,
        conversion: WordConversion,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.transfer_image_words(src, dst, Some(conversion), deps)
    }

    fn transfer_image_words(
        &self,
        src: ImageStoreSource<'_>,
        dst: ImageStoreSource<'_>,
        conversion: Option<WordConversion>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        // The compute image grid is limited to 4096 per axis. Raw copies
        // instead use Runs::new's 16384 limit and validate each individual
        // row against its live mapping, including the last active byte.
        if [src.buffer, dst.buffer]
            .iter()
            .any(|b| b.file_id() != self.id() || !b.transfer_data())
            || src.size != dst.size
            || src.buffer.shares_image(dst.buffer)
        {
            return Err(invalid("expected distinct equal-size image planes"));
        }
        let runs = Runs::new(
            (src.buffer.mapping(), src.offset, src.stride),
            (dst.buffer.mapping(), dst.offset, dst.stride),
            src.size,
        )?;
        let runs = match conversion {
            Some(op) => runs.clamped(op)?,
            None => runs,
        };
        let rows = Rows::build(self, src.buffer, dst.buffer, runs)?;
        let checked = rows.space.check(&rows.chain).map_err(io::Error::other)?;
        self.submit_transfer(
            &checked,
            &rows.job,
            &rows.code,
            rows.dst,
            Some(rows.src),
            deps,
        )
    }
}

// The enclosing image and region checks restrict both coordinates to 16383.
fn pixel(offset: u32, stride: u32, [x, y]: [u32; 2]) -> u64 {
    u64::from(offset) + u64::from(stride) * u64::from(y) + u64::from(x) * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapping(handle: u32, size: u64) -> Mapping {
        Mapping {
            file: 7,
            handle,
            generation: u64::from(handle),
            reservation: u64::from(handle),
            size,
            gpu_va: u64::from(handle + 1) << 24,
            bda: false,
        }
    }
    fn ptr(g: &[u8; COMPUTE_BYTES], at: usize) -> u64 {
        u64::from_le_bytes(g[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn padded_region_chain_uses_exact_row_spans_and_partial_workgroups() {
        let job = mapping(1, 4096);
        let code = mapping(2, 4096);
        // Three rows of 65 pixels use 64 invocations followed by one.
        // Both images have an offset and a different padded pitch.
        let from = pixel(128, 384, [7, 1]);
        let to = pixel(192, 448, [11, 2]);
        let src = mapping(3, from + 2 * 384 + 260);
        let dst = mapping(4, to + 2 * 448 + 260);
        let runs = Runs::new((src, from, 384), (dst, to, 448), [65, 3]).unwrap();
        let mut data = runs.encode(job, code).unwrap();
        assert_eq!(data.len(), 6);
        let valid = |packets: &[[u8; COMPUTE_BYTES]]| {
            Plan::chain(&runs.0, job, code, packets).is_ok_and(|(space, chain)| {
                space
                    .check(&chain)
                    .is_ok_and(|c| c.handles() == [1, 2, 3, 4])
            })
        };
        assert!(valid(&data));
        let mut touched = vec![false; dst.size as usize];
        for (i, g) in data.iter().enumerate() {
            let row = (i / 2) as u64;
            let step = (i % 2) as u64 * 256;
            let n = if step == 0 { 256 } else { 4 };
            let h = JobHeader::decode(g).unwrap();
            assert_eq!(h.index as usize, i + 1);
            assert_eq!(h.dependencies, [i as u16, 0]);
            assert_eq!(
                h.next,
                if i == 5 {
                    0
                } else {
                    job.gpu_va + ((i + 1) * COMPUTE_BYTES) as u64
                }
            );
            assert_eq!(ptr(g, 328), src.gpu_va + from + row * 384 + step);
            assert_eq!(ptr(g, 320), dst.gpu_va + to + row * 448 + step);
            check_dispatch(g, 4, n).unwrap();
            let offset = (ptr(g, 320) - dst.gpu_va) as usize;
            for flag in &mut touched[offset..offset + n as usize] {
                assert!(!*flag);
                *flag = true;
            }
        }
        for (index, hit) in touched.iter().enumerate() {
            let index = index as u64;
            assert_eq!(*hit, index >= to && (index - to) % 448 < 260);
        }
        for i in 0..data.len() {
            for at in [18, 20, 24, 32, 112, 192, 320, 328, 336] {
                data[i][at] ^= 4;
                assert!(!valid(&data), "job {i} byte {at}");
                data[i][at] ^= 4;
            }
        }
        assert!(!valid(&data[..5]));
        for (a, b) in [
            (
                Mapping {
                    size: src.size - 1,
                    ..src
                },
                dst,
            ),
            (
                src,
                Mapping {
                    size: dst.size - 1,
                    ..dst
                },
            ),
        ] {
            assert!(Runs::new((a, from, 384), (b, to, 448), [65, 3]).is_err());
        }
    }

    #[test]
    fn contiguous_rows_coalesce_and_invalid_pitches_never_enter_a_chain() {
        let src = mapping(1, 4096);
        let dst = mapping(2, 4096);
        let tight = Runs::new((src, 0, 64), (dst, 0, 64), [16, 16]).unwrap();
        assert_eq!(tight.0.len(), 1);
        assert_eq!(tight.count(), 1);
        for (from, pitch, size) in [
            (1, 64, [16, 16]),
            (u64::MAX - 3, 64, [16, 16]),
            (0, 60, [16, 16]),
            (0, 64, [0, 1]),
            (0, 64, [16, 0]),
            (0, 64, [16, 16385]),
            (0, 64, [17, 1]),
        ] {
            assert!(Runs::new((src, from, pitch), (dst, 0, 64), size).is_err());
        }
        assert!(Runs::new((src, 0, 64), (src, 1024, 64), [16, 16]).is_err());
        assert!(Runs::new((src, 0, 64), (Mapping { file: 8, ..dst }, 0, 64), [16, 16]).is_err());
    }
}

#[cfg(test)]
mod words {
    use super::*;
    use crate::submit::faults::fixture;

    #[test]
    fn seed_reads_visible_words_only_even_with_a_nonzero_mip_offset() {
        let d = fixture();
        let m = |h| Buffer::retirement_fixture_at(&d, h).mapping();
        let (source, dest) = (m(1), m(2));
        for (sp, dp, n) in [(24, 24, 1), (64, 128, 3), (24, 64, 3)] {
            let runs = Runs::new((source, 128, sp), (dest, 192, dp), [6, 3]).unwrap();
            let jobs = runs.encode(m(3), m(4)).unwrap();
            assert_eq!(jobs.len(), n);
            let (space, chain) = Plan::chain(&runs.0, m(3), m(4), &jobs).unwrap();
            assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3, 4]);
            for (i, job) in jobs.iter().enumerate() {
                let va = |at| u64::from_le_bytes(job[at..at + 8].try_into().unwrap());
                assert_eq!(va(328), source.gpu_va + 128 + i as u64 * u64::from(sp));
                assert_eq!(va(320), dest.gpu_va + 192 + i as u64 * u64::from(dp));
                check_dispatch(job, 4, if n == 1 { 72 } else { 24 }).unwrap();
            }
        }
    }

    #[test]
    fn raw_integer_rows_keep_every_bit_and_never_touch_padding() {
        let d = fixture();
        let bo = |i| Buffer::retirement_fixture_at(&d, i).mapping();
        let (src, dst, job, code) = (bo(1), bo(2), bo(3), bo(4));
        let (from, to) = (192, 396);
        let runs = Runs::new((src, from, 64), (dst, to, 128), [5, 3]).unwrap();
        let jobs = runs.encode(job, code).unwrap();
        let (space, chain) = Plan::chain(&runs.0, job, code, &jobs).unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3, 4]);
        let values = [
            0x8000_0000u32,
            0x7fff_ffff,
            0x7fc1_2345,
            0xff00_0081,
            0x0100_0001,
        ];
        let mut input = [0x79; 768];
        let mut output = [0xa5; 768];
        let mut want = output;
        for row in 0..3 {
            for (x, &v) in values.iter().enumerate() {
                let a = from as usize + row * 64 + 4 * x;
                let b = to as usize + row * 128 + 4 * x;
                let raw = (v ^ row as u32).to_le_bytes();
                input[a..a + 4].copy_from_slice(&raw);
                want[b..b + 4].copy_from_slice(&raw);
            }
        }
        for g in jobs {
            let ptr = |at| u64::from_le_bytes(g[at..at + 8].try_into().unwrap());
            let packed = u32::from_le_bytes(g[32..36].try_into().unwrap());
            let shift = (u32::from_le_bytes(g[36..40].try_into().unwrap()) >> 10) & 63;
            let n = ((packed & ((1 << shift) - 1)) + 1) * ((packed >> shift) + 1);
            assert_eq!(ptr(336), 4);
            for i in 0..n as usize {
                let a = (ptr(328) - src.gpu_va) as usize + 4 * i;
                let b = (ptr(320) - dst.gpu_va) as usize + 4 * i;
                output[b..b + 4].copy_from_slice(&input[a..a + 4]);
            }
        }
        assert_eq!(output, want);
    }

    #[test]
    fn raw_copy_limit_is_independent_of_compute_image_extents() {
        let d = fixture();
        let m = |h| Buffer::retirement_fixture_at(&d, h).mapping();
        let large = |h| Mapping {
            size: 65536,
            ..m(h)
        };
        let (src, dst) = (large(1), large(17));
        for size in [[16384, 1], [1, 16384]] {
            let stride = 4 * size[0];
            let runs = Runs::new((src, 0, stride), (dst, 0, stride), size).unwrap();
            let jobs = runs.encode(m(33), m(34)).unwrap();
            let (space, chain) = Plan::chain(&runs.0, m(33), m(34), &jobs).unwrap();
            space.check(&chain).unwrap();
            let short = Mapping { size: 65535, ..src };
            assert!(Runs::new((short, 0, stride), (dst, 0, stride), size).is_err());
        }
        assert!(Runs::new((src, 0, 65540), (dst, 0, 65540), [16385, 1]).is_err());
    }
}
