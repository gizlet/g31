//! Per-submission tiler state, thread scratch and workgroup storage. BO
//! allocation, kernel flags and reservation lifetime belong to the DRM layer.

use crate::{Error, Samples, double, end, word};

const HEAP_GRANULE: u64 = 2 << 20;
pub const TILER_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiler {
    pub extent: [u32; 2],
    pub samples: Samples,
    /// From DRM_PANFROST_PARAM_TILER_FEATURES, including the maximum
    /// number of concurrent hierarchy levels in bits [11:8].
    pub features: u64,
    pub heap_gpu: u64,
    pub heap_bytes: u32,
}

fn bins(extent: [u32; 2], mask: u32) -> u32 {
    // One 64-bit pointer per enabled bin, rounded to cache lines.
    let mut total = 0;
    for level in 0..13 {
        if mask & (1 << level) != 0 {
            let span = 16 << level;
            total += extent[0].div_ceil(span) * extent[1].div_ceil(span);
        }
    }
    (total * 8).next_multiple_of(64)
}

impl Tiler {
    /// Choose a spread of hierarchy levels matching Bifrost v7 best practice
    /// (e.g. 0x82 = 32x32 + 2048x2048 on 2-level Mali-G31) while covering the
    /// complete image. Drop fine bins first under heap memory pressure.
    pub fn hierarchy(&self) -> Result<(u32, u32), Error> {
        if self.extent.iter().any(|n| !(1..=65536).contains(n)) {
            return Err(Error::InvalidExtent);
        }
        let levels = ((self.features >> 8) & 15) as u32;
        if !(2..=13).contains(&levels) {
            return Err(Error::InvalidTiler);
        }
        const DEFAULT_MASK: [u32; 8] = [0, 0x80, 0x82, 0xa2, 0xaa, 0xea, 0xee, 0xfe];
        let (mut mask, span_bits) = if levels < 8 {
            (DEFAULT_MASK[levels as usize], 8u32)
        } else {
            ((1u32 << levels) - 1, levels)
        };
        let tiles = self.extent[0].max(self.extent[1]).div_ceil(16);
        let last_bit = 32 - tiles.leading_zeros();
        if last_bit > span_bits {
            mask <<= last_bit - span_bits;
        }
        let mut size = bins(self.extent, mask);
        while mask != 0 && size >= self.heap_bytes {
            mask &= mask - 1;
            size = bins(self.extent, mask);
        }
        if mask == 0 {
            return Err(Error::InvalidTiler);
        }
        Ok((mask, size))
    }

    /// The context starts at descriptor_gpu; its heap descriptor is at
    /// +192. Hardware owns both writable cursors and the initial zero
    /// polygon-list pointer until the corresponding fragment work retires.
    /// Use a unique HEAP | NOEXEC allocation for in-flight writers.
    pub fn encode(&self, descriptor_gpu: u64) -> Result<[u8; TILER_BYTES], Error> {
        let desc_end = end(descriptor_gpu, TILER_BYTES as u64, 64)?;
        let size = u64::from(self.heap_bytes);
        if !size.is_multiple_of(HEAP_GRANULE) {
            return Err(Error::InvalidTiler);
        }
        let top = end(self.heap_gpu, size, HEAP_GRANULE)?;
        if self.heap_gpu < desc_end && descriptor_gpu < top {
            return Err(Error::Overlap);
        }
        let (mask, _) = self.hierarchy()?;
        let mut b = [0; TILER_BYTES];
        word(&mut b, 8, mask | (self.samples.pattern() << 13));
        word(
            &mut b,
            12,
            (self.extent[0] - 1) | ((self.extent[1] - 1) << 16),
        );
        double(&mut b, 24, descriptor_gpu + 192);
        word(&mut b, 196, self.heap_bytes);
        double(&mut b, 200, self.heap_gpu);
        double(&mut b, 208, self.heap_gpu);
        double(&mut b, 216, top);
        Ok(b)
    }
}

/// Leave the tiler only a part of its heap, as passes do that share one. `context` is what
/// [`Tiler::encode`] has made with the whole heap.
pub fn use_part_of_heap(context: &mut [u8], start: u64, bytes: u32) -> Result<(), Error> {
    const PAGE: u64 = 4096;
    let context = context.get_mut(..TILER_BYTES).ok_or(Error::Truncated)?;
    if !u64::from(bytes).is_multiple_of(PAGE) {
        return Err(Error::InvalidTiler);
    }
    let top = end(start, bytes.into(), PAGE)?;
    word(context, 196, bytes);
    double(context, 200, start);
    double(context, 208, start);
    double(context, 216, top);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scratch {
    tls_bytes: u32,
    wls_bytes: u32,
    tls_control: u32,
    wls_control: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workgroups {
    pub bytes_per_group: u32,
    /// Number of simultaneously resident groups per core. Limits
    /// allocation even when the dispatch contains many more workgroups.
    pub resident_per_core: u32,
    /// None if the group counts are supplied by an indirect dispatch.
    pub counts: Option<[u32; 3]>,
}

impl Scratch {
    /// Use the maximum core index plus one for physical addressing. Holes
    /// in the mask still need storage. threads_per_core is THREAD_TLS_ALLOC
    /// or MAX_THREADS when the former is zero.
    pub fn plan(
        shader_present: u64,
        threads_per_core: u32,
        tls_per_thread: u32,
        workgroups: Option<Workgroups>,
    ) -> Result<Self, Error> {
        if shader_present == 0 || threads_per_core == 0 {
            return Err(Error::InvalidScratch);
        }
        let cores = 64 - shader_present.leading_zeros();
        let round = |bytes: u32| {
            bytes
                .checked_next_power_of_two()
                .ok_or(Error::InvalidScratch)
        };
        let total = |bytes: u32, count: u32| {
            bytes
                .checked_mul(count)
                .and_then(|n| n.checked_mul(cores))
                .ok_or(Error::InvalidScratch)
        };
        let mut plan = Self {
            tls_bytes: 0,
            wls_bytes: 0,
            tls_control: 0,
            wls_control: 31,
        };
        if tls_per_thread != 0 {
            let bytes = round(tls_per_thread.max(16))?;
            plan.tls_control = bytes.ilog2() - 4;
            plan.tls_bytes = total(bytes, threads_per_core)?;
        }
        if let Some(groups) = workgroups {
            if groups.resident_per_core == 0 || groups.bytes_per_group == 0 {
                return Err(Error::InvalidScratch);
            }
            let bytes = round(groups.bytes_per_group.max(128))?;
            let mut instances = round(groups.resident_per_core)?;
            if let Some(dims) = groups.counts {
                if dims.contains(&0) {
                    return Err(Error::InvalidScratch);
                }
                // These dimensions are rounded separately. Saturation here
                // is harmless because we clamp to the resident limit next.
                let count = dims
                    .into_iter()
                    .map(|v| v.checked_next_power_of_two().unwrap_or(u32::MAX))
                    .fold(1u32, u32::saturating_mul);
                instances = instances.min(count);
            }
            let scale = bytes.ilog2() + 1;
            if scale > 31 || instances.ilog2() >= 31 {
                return Err(Error::InvalidScratch);
            }
            plan.wls_bytes = total(bytes, instances)?;
            plan.wls_control = instances.ilog2() | scale << 8;
        }
        Ok(plan)
    }

    /// Required allocation sizes in bytes, TLS followed by WLS.
    pub fn sizes(&self) -> [u32; 2] {
        [self.tls_bytes, self.wls_bytes]
    }

    /// Zero addresses for absent ranges are mandatory. Both allocations
    /// are private to one execution and must remain live until retirement.
    pub fn encode(&self, tls_gpu: u64, wls_gpu: u64) -> Result<[u8; 32], Error> {
        let region = |gpu: u64, bytes: u32| match (gpu, bytes) {
            (0, 0) => Ok(0),
            (_, 0) => Err(Error::InvalidScratch),
            _ => end(gpu, u64::from(bytes), 4096),
        };
        let tls_end = region(tls_gpu, self.tls_bytes)?;
        let wls_end = region(wls_gpu, self.wls_bytes)?;
        if tls_gpu < wls_end && wls_gpu < tls_end {
            return Err(Error::Overlap);
        }
        let mut b = [0; 32];
        word(&mut b, 0, self.tls_control);
        word(&mut b, 4, self.wls_control);
        double(&mut b, 8, tls_gpu);
        double(&mut b, 16, wls_gpu);
        Ok(b)
    }
}
