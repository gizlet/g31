//! Bounded one-dimensional v7 JS1 dispatch. Two fresh private jobs form
//! one chain. The first computes the second's invocation descriptor from
//! three GPU-resident words. Only the helper executable is shareable here.
//!
//! The caller supplies producer visibility, a verified code/descriptor
//! pair and all BO leases. Generic JobHeader decoding deliberately rejects
//! the special suppress-prefetch and NOT_STARTED/NULL forms used here.
//! See Mesa 26.2.8 libpan/indirect_dispatch.cl, pan_jm.c and v7.xml.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error, double, end, isa,
    polygon::{Kernel, Launch},
    robust, word,
};

mod address;
mod atomic;
mod helper;
mod program;
mod word_image;
pub use helper::kernel;
pub use program::Record;

pub type Job = [u8; COMPUTE_BYTES];
pub const ARGUMENT_BYTES: u64 = 12;
pub const PATCH_OFFSET: u64 = 16;
pub const PATCH_BYTES: u64 = 24;
const GROUP_MAX: u32 = 65535;
// v7.xml JOB_HEADER +16. Helper index 1, 64b, barrier and suppress
// prefetch. Terminal index 2, 64b, barrier, NOT_STARTED until patched.
const HELPER: u32 = 0x0001_0909;
const NOT_STARTED: u32 = 0x0002_0101;
const NULL: u32 = NOT_STARTED | 1 << 1;
const COMPUTE: u32 = NOT_STARTED | 4 << 1;
// An invalid request also issues NULL. Distinguish it after completion
// with a diagnostic outside the largest legal 22-bit invocation word.
const FAULT: u32 = 1 << 23;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Storage,
    Scalar,
    Address,
    Atomic {
        return_values: bool,
        unbound: bool,
        vk_robust: Option<bool>,
    },
    Word(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    kind: Kind,
    grid: Dispatch1D,
    limit: u32,
    stride: u64,
    range: u64,
    guarded: bool,
    empty_y_limit: u32,
}

/// All addresses include their per-allocation offsets. The argument and
/// destination spans may be disjoint subranges of one BO. The submitter
/// validates GEM identities, generation, permissions and true allocation
/// extents. Neither indirect argument words nor host pointers belong here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Addresses {
    pub helper: u64,
    pub helper_code: u64,
    pub arguments: u64,
    pub consumer: u64,
    pub consumer_code: u64,
    pub output: u64,
    /// Zero for an unguarded shader. Otherwise a fresh private sink.
    pub sink: u64,
}

#[derive(Debug)]
pub struct References {
    pub addresses: Addresses,
    pub helper_code_bytes: u64,
    pub consumer_code_bytes: u64,
    pub output_bytes: u64,
    pub sink_bytes: u64,
    /// Workgroup-local allocation bound at consumer +272, VA and bytes.
    pub wls: Option<(u64, u64)>,
    /// EC0 offsets and corresponding encoded VAs in the guarded shader.
    pub sink_refs: Vec<(u64, u64)>,
}

#[derive(Debug)]
pub struct Prepared {
    plan: Plan,
    atomic_program: Option<crate::atomic::Program>,
    word_program: Option<(crate::word::Program, Option<u64>)>,
    helper: Job,
    consumer: Job,
    refs: References,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Zero,
    /// The grid actually executed, after any whole-group reduction.
    Executed(Dispatch1D),
}

impl Plan {
    /// Indexed SSBO programs only. No buffer device addresses,
    /// NumWorkgroups reads or side effects outside the indexed output.
    pub fn new(local: u32, stride: u64, range: u64, robust: bool) -> Result<Self, Error> {
        Dispatch1D::new(1, local)?;
        if !matches!(stride, 4 | 8 | 16 | 32 | 64 | 128) {
            return Err(Error::InvalidStride);
        }
        if !(1..=u64::from(u32::MAX)).contains(&range) {
            return Err(Error::InvalidExtent);
        }
        let bytes = stride * u64::from(local);
        let maximum = u64::from(GROUP_MAX);
        let limit = if robust {
            GROUP_MAX
        } else {
            (range / bytes).min(maximum) as u32
        };
        // Even the never-executed one-group template must fit the
        // binding at the end of the GPU address space. Protect its
        // partial group without raising the ordinary launch limit.
        let guarded = limit == 0 || (robust && range < maximum * bytes);
        let groups = if guarded {
            range.div_ceil(bytes) as u32
        } else {
            limit
        };
        Ok(Self {
            kind: Kind::Storage,
            grid: Dispatch1D::new(groups, local)?,
            limit,
            stride,
            range,
            guarded,
            empty_y_limit: 1,
        })
    }

    /// One non-indexed STORE can execute at most once. Short ordinary
    /// bindings permit empty dispatches only. Guarded stores use the
    /// existing single-invocation protected suffix and a private sink.
    pub fn scalar(range: u64, robust: bool) -> Result<Self, Error> {
        let mut plan = Self::new(1, 4, range, robust)?;
        plan.kind = Kind::Scalar;
        plan.grid = Dispatch1D::new(1, 1)?;
        plan.limit = plan.limit.min(1);
        plan.guarded = range < 4;
        Ok(plan)
    }

    /// GLES advertises two workgroup axes. A one-dimensional consumer
    /// can still accept any legal Y when X or Z is zero. Nonempty grids
    /// require Y == 1. Address plans retain their Vulkan-only limits.
    pub fn with_gles_limits(mut self) -> Self {
        if matches!(self.kind, Kind::Storage | Kind::Scalar) {
            self.empty_y_limit = GROUP_MAX;
        }
        self
    }

    /// Build the direct consumer template for this upper bound, then
    /// pass it to prepare. Its dimensions never reach the waiting job.
    pub fn grid(self) -> Dispatch1D {
        self.grid
    }

    pub fn sink_bytes(self) -> u64 {
        if let Some(atomic) = self.atomic_guard() {
            atomic.sink_bytes()
        } else if self.guarded {
            64 * self.stride
        } else {
            0
        }
    }

    pub fn guard(self, sink: u64) -> Result<Option<robust::Plan>, Error> {
        if !self.guarded {
            return if sink == 0 {
                Ok(None)
            } else {
                Err(Error::InvalidScratch)
            };
        }
        if matches!(self.kind, Kind::Atomic { .. }) {
            return Err(Error::InvalidJob);
        }
        let max = if self.kind == Kind::Scalar {
            self.grid
        } else {
            Dispatch1D::new(GROUP_MAX, self.grid.dimensions().1)?
        };
        robust::Plan::new(max, self.stride, self.range, sink).map(Some)
    }

    /// Validate the scalar or indexed compiler's direct descriptor and
    /// its exact terminal address calculation and single STORE.
    pub fn prepare(self, a: Addresses, direct: &Job, code: &[u8]) -> Result<Prepared, Error> {
        self.prepare_inner(a, direct, code, None)
    }

    /// A parameterized record shader must agree with its complete
    /// executable and original typed parameters, not just its stride.
    pub fn prepare_record(
        self,
        a: Addresses,
        direct: &Job,
        code: &[u8],
        record: Record<'_>,
    ) -> Result<Prepared, Error> {
        self.prepare_inner(a, direct, code, Some(record))
    }

    fn prepare_inner(
        self,
        a: Addresses,
        direct: &Job,
        code: &[u8],
        record: Option<Record<'_>>,
    ) -> Result<Prepared, Error> {
        if matches!(
            self.kind,
            Kind::Address | Kind::Atomic { .. } | Kind::Word(_)
        ) || self.kind == Kind::Scalar && record.is_some()
        {
            return Err(Error::InvalidJob);
        }
        let wls = match record {
            Some(Record::Workgroup { wls, storage, .. }) => {
                Some((wls, u64::from(storage.sizes()[1])))
            }
            _ => None,
        };
        let guard = self.guard(a.sink)?;
        let expected = match record {
            Some(kind) => kind.template(self, a, code, guard)?,
            None => program::scalar_or_indexed(self, a, direct, code, guard)?,
        };
        if expected != *direct {
            return Err(Error::InvalidJob);
        }
        let sink_refs = match guard {
            Some(p) => p.scratch_refs(code)?,
            None => Vec::new(),
        };
        self.arm(
            expected,
            References {
                addresses: a,
                helper_code_bytes: kernel()?.code().len() as u64,
                consumer_code_bytes: code.len() as u64,
                output_bytes: self.range.min(self.grid.output_bytes() / 4 * self.stride),
                sink_bytes: self.sink_bytes(),
                sink_refs,
                wls,
            },
        )
    }

    fn arm(self, expected: Job, refs: References) -> Result<Prepared, Error> {
        let a = refs.addresses;
        let patch = kernel()?;
        let (wls, wls_bytes) = refs.wls.unwrap_or_default();
        let spans = [
            (a.helper, COMPUTE_BYTES as u64, 64),
            (a.helper_code, refs.helper_code_bytes, 16),
            (a.arguments, ARGUMENT_BYTES, 4),
            (a.consumer, COMPUTE_BYTES as u64, 64),
            (a.consumer_code, refs.consumer_code_bytes, 16),
            // Address roots were already checked against every private
            // span. Their input bytes may alias the argument data.
            if self.kind == Kind::Address {
                (0, 0, 4)
            } else {
                (a.output, self.range, 4)
            },
            (a.sink, refs.sink_bytes, 4),
            (wls, wls_bytes, 4096),
        ];
        for (index, &(base, len, align)) in spans.iter().enumerate() {
            if len == 0 && base == 0 {
                continue;
            }
            let last = end(base, len, align)?;
            if align == 16 && (base >> 24 != (last - 1) >> 24 || !len.is_multiple_of(16)) {
                return Err(Error::InvalidAddress);
            }
            if spans[..index]
                .iter()
                .any(|&(b, n, _)| base < b + n && b < last)
            {
                return Err(Error::Overlap);
            }
        }
        // One lane and no TLS or WLS. Physical core properties therefore
        // cannot change the helper's storage descriptor.
        let mut helper = patch.encode(Launch {
            job: a.helper,
            code: a.helper_code,
            input: a.arguments,
            output: a.consumer + PATCH_OFFSET,
            tls: 0,
            groups: 1,
            uniforms: &self.params(),
            shader_present: 1,
            threads_per_core: 1,
        })?;
        word(&mut helper, 16, HELPER);
        double(&mut helper, 24, a.consumer);
        let mut consumer = expected;
        word(&mut consumer, 16, NOT_STARTED);
        word(&mut consumer, 20, 1);
        consumer[32..40].fill(0);
        Ok(Prepared {
            plan: self,
            atomic_program: None,
            word_program: None,
            helper,
            consumer,
            refs,
        })
    }
}

fn field(job: &Job, at: usize) -> u32 {
    u32::from_le_bytes(job[at..at + 4].try_into().unwrap())
}

impl Prepared {
    pub fn word_program(&self) -> Option<(crate::word::Program, Option<u64>)> {
        self.word_program
    }
    /// A matching push layout alone cannot distinguish two atomic
    /// operations. Keep the typed identity verified against the ISA.
    pub fn atomic_program(&self) -> Option<crate::atomic::Program> {
        self.atomic_program
    }
    /// The exact contract used to encode the GPU patcher. The consumer
    /// template alone cannot distinguish a zero limit from a one-group cap.
    pub fn plan(&self) -> Plan {
        self.plan
    }

    pub fn helper(&self) -> &Job {
        &self.helper
    }
    pub fn consumer(&self) -> &Job {
        &self.consumer
    }

    /// Check the final fresh bytes immediately before building the Linux
    /// graph. Each job has the usual +112,+120,+176,+192 links. Helper +24
    /// links the terminal job. Push +320 points at consumer+16 (24 bytes),
    /// +328 at arguments (12 bytes). Consumer +320 points at the output.
    pub fn validate(
        &self,
        helper: &[u8],
        consumer: &[u8],
        patch_code: &[u8],
    ) -> Result<&References, Error> {
        if helper != self.helper || consumer != self.consumer || patch_code != kernel()?.code() {
            return Err(Error::InvalidJob);
        }
        Ok(&self.refs)
    }

    /// Inspect both mappings after the submitting fence and all producer
    /// dependencies succeeded. Never use the result to drive the launch.
    /// Require an actual successful JM header even for a NULL consumer.
    pub fn completed(&self, helper: &[u8], consumer: &[u8]) -> Result<Completion, Error> {
        let done = |job: &[u8]| -> Result<Job, Error> {
            let mut bytes: Job = job.try_into().map_err(|_| Error::InvalidJob)?;
            if field(&bytes, 0) != 1 || bytes[4..16] != [0; 12] {
                return Err(Error::InvalidJob);
            }
            word(&mut bytes, 0, 0);
            Ok(bytes)
        };
        let actual = done(consumer)?;
        if done(helper)? != self.helper
            || actual[20..32] != self.consumer[20..32]
            || actual[40..] != self.consumer[40..]
        {
            return Err(Error::InvalidJob);
        }
        let packed = field(&actual, 32);
        match field(&actual, 16) {
            NULL if field(&actual, 36) == 0 => match packed {
                0 => Ok(Completion::Zero),
                FAULT => Err(Error::InvalidExtent),
                _ => Err(Error::InvalidJob),
            },
            COMPUTE => {
                let (max, local) = self.plan.grid.dimensions();
                let groups = (packed >> local.next_power_of_two().ilog2())
                    .checked_add(1)
                    .ok_or(Error::InvalidExtent)?;
                if groups > max || groups > self.plan.limit {
                    return Err(Error::InvalidExtent);
                }
                let grid = Dispatch1D::new(groups, local)?;
                let mut expected = self.consumer;
                word(&mut expected, 16, COMPUTE);
                grid.apply(&mut expected);
                // Scalar consumers do not preload global X. Only compare the
                // patched range here. All other bytes were checked above.
                if actual[16..40] != expected[16..40] {
                    return Err(Error::InvalidJob);
                }
                Ok(Completion::Executed(grid))
            }
            _ => Err(Error::InvalidJob),
        }
    }
}
