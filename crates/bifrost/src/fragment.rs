//! Inclusive v7 fragment bounds in 16×16 units. A partition never
//! changes the pixel-space framebuffer or the shared tiler context.
use crate::{CLEAR_BYTES, Error, JobType, double, end, single, word};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    size: [u32; 2],
    rows: u32,
}
impl Rows {
    pub fn new(size: [u32; 2], rows: u32) -> Result<Self, Error> {
        if size.into_iter().any(|v| !(1..=65536).contains(&v))
            || rows == 0
            || rows > size[1].div_ceil(16)
        {
            return Err(Error::InvalidExtent);
        }
        Ok(Self { size, rows })
    }
    pub fn jobs(self) -> u32 {
        self.size[1].div_ceil(16).div_ceil(self.rows)
    }
    /// Keep the same target and never exceed the admitted row count.
    pub fn limited(self, maximum: std::num::NonZeroU32) -> Self {
        Self {
            rows: self.rows.min(maximum.get()),
            ..self
        }
    }
    fn bounds(self, i: u32) -> Result<[u32; 2], Error> {
        if i >= self.jobs() {
            return Err(Error::InvalidExtent);
        }
        let first = i * self.rows;
        let last = (first + self.rows).min(self.size[1].div_ceil(16)) - 1;
        Ok([first << 16, ((self.size[0] - 1) >> 4) | (last << 16)])
    }
    /// The independent record must already contain an ordinary, complete,
    /// freshly encoded single-target pass, optionally with packed Z/S.
    pub fn bind(self, i: u32, gpu: u64, job: &mut [u8]) -> Result<(), Error> {
        self.bind_at(i, gpu, gpu, job)
    }

    /// Turn a copy of a full-frame job into one disjoint tile range.
    /// Validate the source before relocating its two internal pointers.
    /// The shared tiler context and external attachment addresses stay fixed.
    pub fn bind_at(self, i: u32, source: u64, gpu: u64, job: &mut [u8]) -> Result<(), Error> {
        let full = Self::new(self.size, self.size[1].div_ceil(16))?;
        full.validate(0, source, job)?;
        let [lo, hi] = self.bounds(i)?;
        let limit = end(gpu, job.len() as u64, 64)?;
        let tag = 1 | (u64::from(job.len() != CLEAR_BYTES) << 1);
        word(job, 32, lo);
        word(job, 36, hi);
        double(job, 40, (gpu + 64) | tag);
        double(job, 80, limit - 256);
        Ok(())
    }
    pub fn validate(self, i: u32, gpu: u64, job: &[u8]) -> Result<(), Error> {
        let zs = match job.len() {
            CLEAR_BYTES => false,
            n if n == CLEAR_BYTES + 64 => true,
            _ => return Err(Error::InvalidJob),
        };
        end(gpu, job.len() as u64, 64)?;
        let mut header = [0; 32];
        single(JobType::Fragment, &mut header);
        let word = |at: usize| u32::from_le_bytes(job[at..at + 4].try_into().unwrap());
        let ptr = |at: usize| u64::from_le_bytes(job[at..at + 8].try_into().unwrap());
        let extent = (self.size[0] - 1) | ((self.size[1] - 1) << 16);
        if job[..32] != header
            || [word(32), word(36)] != self.bounds(i)?
            || job[48..64] != [0; 16]
            || ptr(40) != ((gpu + 64) | 1 | (u64::from(zs) << 1))
            || ptr(80) != gpu + job.len() as u64 - 256
            || word(96) != extent
            || word(100) != 0
            || word(104) != extent
            || word(108) & 0x0038_003f != 0
            || ptr(120) == 0
        {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{double, word};
    const GPU: u64 = 0x04000000;
    fn job([w, h]: [u32; 2]) -> [u8; CLEAR_BYTES] {
        let mut j = [0; CLEAR_BYTES];
        single(JobType::Fragment, &mut j);
        word(&mut j, 36, ((w - 1) >> 4) | (((h - 1) >> 4) << 16));
        double(&mut j, 40, (GPU + 64) | 1);
        double(&mut j, 80, GPU + 256);
        for i in [96, 104] {
            word(&mut j, i, (w - 1) | ((h - 1) << 16));
        }
        double(&mut j, 120, 0x03000000);
        j
    }
    #[test]
    fn each_tile_appears_exactly_once_even_at_nonaligned_extent() {
        for size in [
            [1, 1],
            [15, 17],
            [16, 16],
            [17, 31],
            [641, 479],
            [1007, 769],
            [65536, 65536],
        ] {
            let [nx, ny] = size.map(|v: u32| v.div_ceil(16));
            let base = job(size);
            for group in [1, 2, 3, 7, 31, ny].into_iter().filter(|n| *n <= ny) {
                let rows = Rows::new(size, group).unwrap();
                let mut expected = 0;
                for id in 0..rows.jobs() {
                    let mut copy = base;
                    rows.bind(id, GPU, &mut copy).unwrap();
                    rows.validate(id, GPU, &copy).unwrap();
                    assert_eq!(copy[..32], base[..32]);
                    assert_eq!(copy[40..], base[40..]);
                    let field =
                        |at: usize| u16::from_le_bytes(copy[at..at + 2].try_into().unwrap()) as u32;
                    assert_eq!(field(32), 0);
                    assert_eq!(field(36), nx - 1);
                    assert_eq!(field(34), expected);
                    assert_eq!(field(38) + 1, (expected + group).min(ny));
                    expected = field(38) + 1;
                }
                assert_eq!(expected, ny);
            }
        }
    }
    #[test]
    fn relocation_requires_a_fresh_record_and_preserves_all_external_addresses() {
        let size = [641, 481];
        let rows = Rows::new(size, 3).unwrap();
        let input = job(size);
        let dst = (1u64 << 32) - CLEAR_BYTES as u64;
        let mut copy = input;
        rows.bind_at(10, GPU, dst, &mut copy).unwrap();
        rows.validate(10, dst, &copy).unwrap();
        assert_eq!(copy[..32], input[..32]);
        assert_eq!(copy[48..80], input[48..80]);
        assert_eq!(copy[88..], input[88..]);
        for address in [dst - 1, dst + 64, u64::MAX - 63] {
            let mut rejected = input;
            assert!(rows.bind_at(10, GPU, address, &mut rejected).is_err());
            assert_eq!(input, rejected);
        }
        for word in [40, 80] {
            let mut bad = input;
            bad[word] ^= 64;
            assert!(rows.bind_at(10, GPU, dst, &mut bad).is_err());
        }
        assert!(rows.bind_at(0, dst, GPU, &mut copy).is_err());
    }
    #[test]
    fn reject_partial_replay_out_of_frame_bounds_and_enable_maps() {
        let size = [640, 481];
        let rows = Rows::new(size, 3).unwrap();
        let mut frame = job(size);
        rows.bind(10, GPU, &mut frame).unwrap();
        assert!(rows.validate(9, GPU, &frame).is_err());
        assert!(rows.validate(10, GPU + 4096, &frame).is_err());
        assert!(rows.bind(1, GPU, &mut frame).is_err());
        assert!(rows.bind(11, GPU, &mut job(size)).is_err());
        for byte in (0..64).chain(80..88).chain(96..108) {
            frame[byte] ^= 0x80;
            assert!(rows.validate(10, GPU, &frame).is_err(), "byte {byte}");
            frame[byte] ^= 0x80;
        }
        assert!(rows.validate(10, GPU, &frame[..511]).is_err());
        for (size, n) in [([0, 1], 1), ([65537, 1], 1), (size, 0), (size, 32)] {
            assert!(Rows::new(size, n).is_err());
        }
    }
}
