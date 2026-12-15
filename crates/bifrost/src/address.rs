//! Vulkan physical-storage-buffer access for a small set of v7 programs.
//! All pointers in the push record and the GPU table are little-endian
//! u64 values. The command builder never reads an indirect table.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::compute_record,
    end,
    isa::{self, ADD_NOP, FMA_NOP},
};
use std::ops::Range;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// One lane publishes src and dst to two consecutive u64 fields.
    Publish = 1,
    /// Read and write base addresses are the first two push pairs.
    Direct = 2,
    /// The first push pair points to the two addresses in GPU memory.
    Indirect = 3,
}

impl Operation {
    pub const fn push_bytes(self) -> usize {
        match self {
            Self::Publish | Self::Direct => 24,
            Self::Indirect => 16,
        }
    }

    /// Includes the complete shader prefetch window after the last store.
    fn code_bytes(self) -> usize {
        let quads = match self {
            Self::Publish => 9,
            Self::Direct => 8,
            Self::Indirect => 17,
        };
        16 * quads + isa::PREFETCH_PADDING
    }

    pub fn code(self) -> Vec<u8> {
        let mut shader = Shader {
            bytes: Vec::with_capacity(self.code_bytes()),
            last: 0,
        };
        match self {
            Self::Publish => {
                for i in 0..4 {
                    shader.mov(i, 2 + i);
                }
                shader.second_field();
                // Two aligned 64-bit messages. The table need not have
                // the alignment a single 128-bit store would require.
                shader.memory(STORE64, 0, Address::Table, false);
                shader.memory(STORE64, 2, Address::Second, true);
            }
            Self::Direct | Self::Indirect => {
                let indirect = self == Self::Indirect;
                if indirect {
                    shader.second_field();
                    shader.memory(LOAD64, 0, Address::Table, false);
                    shader.memory(LOAD64, 2, Address::Second, false);
                }
                // r4 = global_x << 2. Dispatch1D caps X below 2^22.
                let (r, s) = isa::full_ports(4, &[60], false).unwrap();
                shader.append(isa::extended(
                    r,
                    0x317000 | s | (3 << 3) | (4 << 6),
                    ADD_NOP,
                    NEXT,
                    2,
                ));
                let (src, dst, factors) = if indirect {
                    shader.add64(0);
                    shader.add64(2);
                    (Address::Pair(0), Address::Pair(2), 1)
                } else {
                    // Both complete ranges were checked by job(). No carry.
                    shader.add_uniform(0, 4, 0);
                    shader.add_uniform(2, 4, 2);
                    (Address::Direct(0, 0), Address::Direct(2, 1), 2)
                };
                shader.memory(LOAD32, 5, src, false);
                // IMUL and IADD are deliberately nonsaturating.
                let (r, s) = isa::full_ports(5, &[5], false).unwrap();
                shader.ordinary(
                    r | u128::from(0x80 + factors),
                    0x73c0c0 | s | (4 << 3),
                    ADD_NOP,
                );
                shader.add_uniform(5, 5, 2 * factors + 1);
                shader.memory(STORE32, 5, dst, true);
            }
        }
        debug_assert_eq!(
            shader.bytes.len() + isa::PREFETCH_PADDING,
            self.code_bytes()
        );
        shader.bytes.resize(self.code_bytes(), 0);
        shader.bytes
    }

    /// Check all statically visible ranges against the 32-bit Panfrost VA
    /// aperture. Publication only knows the first word of each data range.
    /// A valid indirect dispatch requires the application to provide a
    /// resident, aligned pair of addresses covering the full dispatch.
    pub fn job(
        self,
        job_gpu: u64,
        code_gpu: u64,
        grid: Dispatch1D,
        push: &[u8],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if push.len() != self.push_bytes() {
            return Err(Error::InvalidUniform);
        }
        if self == Self::Publish && grid.dimensions() != (1, 1) {
            return Err(Error::InvalidExtent);
        }
        let job = job_gpu..end(job_gpu, COMPUTE_BYTES as u64, 64)?;
        let code = code_gpu..end(code_gpu, self.code_bytes() as u64, 16)?;
        if code_gpu >> 24 != (code.end - 1) >> 24 {
            return Err(Error::InvalidAddress);
        }
        if overlaps(&job, &code) {
            return Err(Error::Overlap);
        }
        let pointer = |i: usize| u64::from_le_bytes(push[i..i + 8].try_into().unwrap());
        let span = |base: u64, len: u64, align: u64| {
            let range = base..end(base, len, align)?;
            if overlaps(&range, &job) || overlaps(&range, &code) {
                return Err(Error::Overlap);
            }
            Ok(range)
        };
        match self {
            Self::Direct => {
                let src = span(pointer(0), grid.output_bytes(), 4)?;
                let dst = span(pointer(8), grid.output_bytes(), 4)?;
                if src != dst && overlaps(&src, &dst) {
                    return Err(Error::Overlap);
                }
            }
            Self::Publish | Self::Indirect => {
                span(pointer(0), 16, 8)?;
                if self == Self::Publish {
                    // Publication stores pointer values. It never reads
                    // through either pointer, including a self-reference.
                    for off in [8, 16] {
                        span(pointer(off), 4, 4)?;
                    }
                }
            }
        }
        let mut tail = [0; 4];
        let words = push[8..].as_chunks::<4>().0;
        for (dst, &bytes) in tail.iter_mut().zip(words) {
            *dst = u32::from_le_bytes(bytes);
        }
        let mut image = compute_record(job_gpu, code_gpu, pointer(0), &tail[..words.len()]);
        grid.apply(&mut image);
        Ok(image)
    }
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD32: u32 = 0x60c00;
const LOAD64: u32 = 0x60e00;
const STORE32: u32 = 0x62c00;
const STORE64: u32 = 0x62e00;
enum Address {
    Table,
    Second,
    Direct(u8, u8),
    Pair(u8),
}
struct Shader {
    bytes: Vec<u8>,
    last: usize,
}
impl Shader {
    fn append<const N: usize>(&mut self, clause: [u8; N]) {
        self.last = self.bytes.len();
        self.bytes.extend(clause);
    }
    fn ordinary(&mut self, ports: u128, fma: u32, add: u32) {
        self.append(isa::clause(ports, fma, add, NEXT));
    }
    fn mov(&mut self, dst: u8, word: u8) {
        let (r, _) = isa::full_ports(dst, &[], false).unwrap();
        self.ordinary(
            r | u128::from(0x80 + word / 2),
            0x70196c | u32::from(word & 1),
            ADD_NOP,
        );
    }
    fn add_uniform(&mut self, dst: u8, src: u8, word: u8) {
        let (r, s) = isa::full_ports(dst, &[src], true).unwrap();
        self.ordinary(
            r | u128::from(0x80 + word / 2),
            FMA_NOP,
            0xbc600 | s | ((4 + u32::from(word & 1)) << 3),
        );
    }
    fn second_field(&mut self) {
        // r4 = table.lo + 8. The CPU checked all 16 bytes, so the
        // unchanged high word in u0.w1 is valid for both table fields.
        self.mov(4, 0);
        let (r, s) = isa::full_ports(4, &[4], true).unwrap();
        self.append(isa::extended(r, FMA_NOP, 0xbc620 | s, NEXT, 8));
    }
    fn add64(&mut self, lo: u8) {
        // low += byte offset. Unsigned offset > sum is precisely the
        // carry into the high half. Use r5 as a temporary before LOAD.
        for (dst, x, y, op) in [
            (lo, lo, 4, 0xbc600),
            (5, 4, lo, 0x7b280),
            (lo + 1, lo + 1, 5, 0xbc600),
        ] {
            let (r, s) = isa::full_ports(dst, &[x, y], true).unwrap();
            self.ordinary(r, FMA_NOP, op | s);
        }
    }
    fn memory(&mut self, op: u32, stage: u8, address: Address, last: bool) {
        let store = matches!(op, STORE32 | STORE64);
        let kind = if store { 6 } else { 5 };
        let (ports, selectors) = match address {
            Address::Table => ((34 << 25) | 0x80, 4 | (5 << 3)),
            Address::Second => ((32 << 25) | (4 << 20) | 0x80, 5 << 3),
            Address::Direct(lo, pair) => (
                (32 << 25) | (u128::from(lo) << 20) | u128::from(0x80 + pair),
                5 << 3,
            ),
            Address::Pair(lo) => (
                (8 << 31) | (u128::from(lo + 1) << 25) | (u128::from(lo) << 20),
                1 << 3,
            ),
        };
        // The preceding clause announces its successor in header bits
        // 44:40. EC0, when present, follows that clause's first quadword.
        self.bytes[self.last + 15] |= kind << 3;
        let mut h = (u128::from(kind) << 35) | (u128::from(stage) << 18);
        if !last {
            // Serialize all messages on slot 0, including table reads
            // and the following dependent data load. Protect staged stores.
            h |= NEXT | (1 << 24) | (u128::from(store) << 17);
        }
        self.append(isa::clause(ports, FMA_NOP, op | 0x40 | selectors, h));
    }
}
