//! Private pair of v7 JS1 jobs for indirect RGBA8 image dispatch.
//! The consumer's only side effect is a pixel store at global XY.
//! Dropping entire groups outside that rectangle cannot affect its output.
//! All strides, address bounds and private edge words retain the upper
//! rectangle's layout, even when the GPU selects a smaller subgrid.
use super::{Error, Grid, bits, size_ok};
pub use crate::indirect::{ARGUMENT_BYTES, Job, PATCH_BYTES, PATCH_OFFSET};
use crate::{COMPUTE_BYTES, compute::checked_record, double, end, word};
mod program;
pub use program::kernel;

// JOB_HEADER +16. Suppress successor prefetch on the patcher. The
// consumer is dependent on job 1 and initially has no runnable type.
const HELPER: u32 = 0x0001_0909;
const NOT_STARTED: u32 = 0x0002_0101;
const NULL: u32 = NOT_STARTED | 1 << 1;
const COMPUTE: u32 = NOT_STARTED | 4 << 1;
// Only examined for NULL. No valid packed invocation needs bit 31.
const FAULT: u32 = 1 << 31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    grid: Grid,
    size: [u32; 2],
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Addresses {
    pub helper: u64,
    pub helper_code: u64,
    pub arguments: u64,
    pub consumer: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    Zero,
    Executed(Grid),
}
#[derive(Debug)]
pub struct Prepared {
    helper: Job,
    consumer: Job,
    plan: Plan,
    addresses: Addresses,
}

impl Plan {
    pub fn new(local: [u32; 2], size: [u32; 2]) -> Result<Self, Error> {
        size_ok(size)?;
        Grid::new([1, 1], local)?;
        let groups = std::array::from_fn(|i| size[i].div_ceil(local[i]));
        let grid = Grid::new(groups, local)?;
        Ok(Self { grid, size })
    }

    /// No invocation beyond this rectangle can issue a visible write.
    pub fn grid(self) -> Grid {
        self.grid
    }

    /// Accept only the typed, unmodified direct consumer prepared for
    /// this maximum rectangle. The caller checks both BO identities and
    /// the direct consumer's existing executable and memory references.
    pub fn prepare(self, a: Addresses, direct: &super::Prepared) -> Result<Prepared, Error> {
        let shader = kernel()?;
        self.check(a, direct, shader.len() as u64)?;
        let mut helper = checked_record(
            a.helper,
            a.helper_code,
            shader.len() as u64,
            a.consumer + PATCH_OFFSET,
            &self.params(a.arguments),
            PATCH_BYTES,
        )?;
        word(&mut helper, 16, HELPER);
        double(&mut helper, 24, a.consumer);
        let mut consumer = *direct.job();
        word(&mut consumer, 16, NOT_STARTED);
        word(&mut consumer, 20, 1);
        consumer[32..40].fill(0);
        Ok(Prepared {
            helper,
            consumer,
            plan: self,
            addresses: a,
        })
    }

    fn check(self, a: Addresses, direct: &super::Prepared, shader: u64) -> Result<(), Error> {
        end(a.consumer, COMPUTE_BYTES as u64, 64)?;
        let pointer = |i| u64::from_le_bytes(direct.job[i..i + 8].try_into().unwrap());
        if self.grid != direct.grid
            || self.size != direct.target.size
            || pointer(112) != a.consumer + 320
        {
            return Err(Error::InvalidJob);
        }
        let controls = [
            (a.helper, COMPUTE_BYTES as u64, 64),
            (a.helper_code, shader, 16),
            (a.arguments, ARGUMENT_BYTES, 4),
        ];
        let occupied = [
            (a.consumer, COMPUTE_BYTES as u64),
            (pointer(192), direct.code().len() as u64),
            (direct.target.gpu, direct.target.bytes),
            direct.refs.scratch.map_or((0, 0), |s| (s.va, s.bytes)),
        ];
        for (i, &(va, bytes, align)) in controls.iter().enumerate() {
            let limit = end(va, bytes, align)?;
            let overlaps = |base, n| va < base + n && base < limit;
            // Only the command and source are both read-only data.
            let aliases_source =
                va != a.arguments && direct.input.is_some_and(|s| overlaps(s.gpu, s.bytes));
            if aliases_source
                || controls[..i].iter().any(|&(b, n, _)| overlaps(b, n))
                || occupied.iter().any(|&(b, n)| overlaps(b, n))
            {
                return Err(Error::Overlap);
            }
        }
        Ok(())
    }

    // u1 holds the command VA, u2 the positive group caps, u3..u6
    // controls and constants, u7 the fixed local fields and u8 the
    // bit positions of the two dynamic shift fields.
    fn params(self, arguments: u64) -> [u32; 16] {
        let ([mx, my], [lx, ly]) = self.grid.dimensions();
        let sy = bits(lx - 1);
        let g = sy + bits(ly - 1);
        [
            arguments as u32,
            0,
            mx,
            my,
            65535,
            1,
            4,
            FAULT,
            COMPUTE,
            NULL,
            g,
            32,
            (lx - 1) | ((ly - 1) << sy),
            sy | g << 5 | g << 10 | g << 28,
            16,
            22,
        ]
    }
}

fn field(job: &Job, i: usize) -> u32 {
    u32::from_le_bytes(job[i..i + 4].try_into().unwrap())
}

fn done(bytes: &[u8]) -> Result<Job, Error> {
    let mut job: Job = bytes.try_into().map_err(|_| Error::InvalidJob)?;
    if field(&job, 0) != 1 || job[4..16] != [0; 12] {
        return Err(Error::InvalidJob);
    }
    word(&mut job, 0, 0);
    Ok(job)
}

impl Prepared {
    pub fn helper(&self) -> &Job {
        &self.helper
    }
    pub fn consumer(&self) -> &Job {
        &self.consumer
    }
    pub fn validate(
        &self,
        helper: &[u8],
        consumer: &[u8],
        patch_code: &[u8],
    ) -> Result<&Addresses, Error> {
        if helper != self.helper || consumer != self.consumer || patch_code != kernel()? {
            return Err(Error::InvalidJob);
        }
        Ok(&self.addresses)
    }
    /// Audit only after successful terminal retirement. No command
    /// buffer or workgroup count is read by the CPU to drive the chain.
    pub fn completed(&self, helper: &[u8], consumer: &[u8]) -> Result<Completion, Error> {
        if done(helper)? != self.helper {
            return Err(Error::InvalidJob);
        }
        let actual = done(consumer)?;
        let mut expected = self.consumer;
        let packed = field(&actual, 32);
        match field(&actual, 16) {
            NULL => {
                word(&mut expected, 16, NULL);
                word(&mut expected, 32, packed);
                if actual != expected {
                    return Err(Error::InvalidJob);
                }
                match packed {
                    0 => Ok(Completion::Zero),
                    FAULT => Err(Error::InvalidExtent),
                    _ => Err(Error::InvalidJob),
                }
            }
            COMPUTE => {
                let ([max_x, max_y], local) = self.plan.grid.dimensions();
                let start = bits(local[0] - 1) + bits(local[1] - 1);
                let wy = field(&actual, 36) >> 16 & 63;
                if !(start..=start + bits(max_x - 1)).contains(&wy) {
                    return Err(Error::InvalidJob);
                }
                let x = (packed >> start) & ((1 << (wy - start)) - 1);
                let y = packed >> wy;
                if x >= max_x || y >= max_y {
                    return Err(Error::InvalidExtent);
                }
                let grid = Grid::new([x + 1, y + 1], local)?;
                word(&mut expected, 16, COMPUTE);
                grid.encode(&mut expected);
                if actual != expected {
                    return Err(Error::InvalidJob);
                }
                Ok(Completion::Executed(grid))
            }
            _ => Err(Error::InvalidJob),
        }
    }
}
