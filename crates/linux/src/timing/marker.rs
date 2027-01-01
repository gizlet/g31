//! JS1 WRITE_VALUE clock samples. Kernel reads bracket and validate the
//! GPU value, but only the GPU-written ticks may reach the application.
use crate::{
    Buffer, Device, DeviceInfo, Fence, MemoryKind, Stage, Status, invalid, probe, unsupported,
};
use g31_abi::TimestampInfo;
use g31_bifrost::{WriteJob, WriteValue, encode_write_value};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

#[cfg(test)]
mod tests;

// G31 v7.xml WRITE_VALUE/System Timestamp writes a 64-bit sample of
// the system counter, not the DVFS-dependent cycle counter. Panfrost
// GET_PARAM 41 reads this clock and 42 returns arch_timer_get_cntfrq().
// Arm DDI 0487G.a D11.1.2 guarantees at least 56 system-counter bits
// (Linux drivers/clocksource/arm_arch_timer.c, arch_counter_get_width).
// Keep the narrower Vulkan ticks separate from the system-counter domain.
const VALID_BITS: u32 = 36;
/// Minimum implemented width of the G31 system counter. This is a tick
/// width, independent of the Vulkan queue width or GL nanosecond width.
pub const SYSTEM_TIMESTAMP_BITS: u32 = 56;
pub(super) const DOMAIN_MASK: u64 = (1 << SYSTEM_TIMESTAMP_BITS) - 1;
pub(super) const HALF_DOMAIN: u64 = 1 << (SYSTEM_TIMESTAMP_BITS - 1);
const OFFSET: usize = 24;
const SIZE: usize = 64;
type Bytes = [u8; SIZE];

pub(super) fn elapsed(start: u64, end: u64) -> u64 {
    end.wrapping_sub(start) & DOMAIN_MASK
}

/// Probe once while opening a render file. A successful frequency request
/// alone does not establish that this GPU sees a running system counter.
pub(crate) fn clock(
    info: &DeviceInfo,
    mut now: impl FnMut() -> io::Result<u64>,
) -> Option<TimestampInfo> {
    crate::require_g31(info.gpu_id.into(), info.js_present, info.shader_present).ok()?;
    let hz = info.timestamp_frequency?;
    if info.drm_version[0] != 1
        || info.drm_version[1] < 3
        || !(1..=u64::from(u32::MAX)).contains(&hz)
    {
        return None;
    }
    let delta = elapsed(now().ok()?, now().ok()?);
    (1..HALF_DOMAIN).contains(&delta).then_some(TimestampInfo {
        frequency_hz: hz,
        valid_bits: VALID_BITS,
        reserved: 0,
    })
}

fn initial(start: u64) -> Bytes {
    let mut bytes = [0xa5; SIZE];
    bytes[OFFSET + 8..].fill(0x5a);
    // Place the untouched value outside the admissible interval for
    // this submission. Neither zero nor all ones is globally reserved.
    bytes[OFFSET..OFFSET + 8].copy_from_slice(&(start ^ HALF_DOMAIN).to_le_bytes());
    bytes
}

fn graph(job: Mapping, slot: Mapping, encoded: &Bytes) -> io::Result<(AddressSpace, Chain)> {
    let op = WriteJob::decode(encoded).map_err(io::Error::other)?;
    if !probe::fresh(op.header)
        || op.value != WriteValue::SystemTimestamp
        || job.handle == slot.handle
        || job.reservation == slot.reservation
        || [job, slot]
            .iter()
            .any(|m| m.bda || m.generation == 0 || m.size < SIZE as u64)
    {
        return Err(invalid("invalid system timestamp job"));
    }
    let mut space = AddressSpace::new(job.file);
    let root = Address::new(space.insert(job).map_err(io::Error::other)?, 0, SIZE as u64);
    let dst = Address::new(
        space.insert(slot).map_err(io::Error::other)?,
        OFFSET as u64,
        8,
    );
    let mut chain = Chain::new(root);
    chain.reference(root, dst, op.destination);
    chain.writes_timestamp = true;
    chain.cycle_count = op.value.needs_cycle_count();
    Ok((space, chain))
}

fn ticks(start: u64, end: u64, gpu: u64, job: &Bytes, bytes: &Bytes) -> io::Result<u64> {
    let op = WriteJob::decode(job).map_err(io::Error::other)?;
    let guards = initial(start);
    if op.header.exception_status != 1
        || op.header.first_incomplete_task != 0
        || op.value != WriteValue::SystemTimestamp
        || op.destination != gpu
        || bytes[..OFFSET] != guards[..OFFSET]
        || bytes[OFFSET + 8..] != guards[OFFSET + 8..]
    {
        return Err(invalid("invalid completed timestamp or overwritten guard"));
    }
    let raw = u64::from_le_bytes(bytes[OFFSET..OFFSET + 8].try_into().unwrap());
    let span = elapsed(start, end);
    if span >= HALF_DOMAIN || elapsed(start, raw) > span {
        return Err(invalid("timestamp outside the observed GPU clock domain"));
    }
    // The first 16 bytes of a JM header are device-owned after submission.
    // On G31 we observed COMPLETE WRITE_VALUE jobs with a nonzero word at
    // +8 falling just after the sampled tick. Do not treat it as a timestamp
    // source. Only accept zero or a full-width value inside the remaining
    // observation interval. Reject impossible high bits even if the low
    // timestamp bits would alias a valid sample.
    let writeback = op.header.fault_pointer;
    if writeback != 0
        && (!bounded_writeback(start, raw, end) || !bounded_writeback(raw, writeback, end))
    {
        return Err(invalid("unexpected completed timestamp header writeback"));
    }
    Ok(raw & DOMAIN_MASK)
}

fn bounded_writeback(sample: u64, value: u64, end: u64) -> bool {
    let remaining = elapsed(sample, end);
    if sample <= end {
        return end - sample == remaining && (sample..=end).contains(&value);
    }
    // The enclosing window is shorter than half of 2^56. Only one
    // hardware wrap is possible. Recover its modulus from the two
    // full readings and the known low-bit distance, including 2^64.
    let modulus = u128::from(sample - end) + u128::from(remaining);
    modulus.is_power_of_two()
        && u128::from(sample.max(value)) < modulus
        && (value >= sample || value <= end)
}

/// The client may drop the token and its fence in either order. The submit
/// service retains both BOs independently through GPU retirement.
#[derive(Debug)]
pub struct Timestamp {
    device: Device,
    start: u64,
    job: Buffer,
    slot: Buffer,
    fence: Fence,
}

impl Device {
    pub fn timestamp_info(&self) -> Option<TimestampInfo> {
        self.0.timestamp
    }

    /// Synchronous server-side observation, independent of pending queue
    /// work. Use a submitted marker for framebuffer-complete semantics.
    pub fn system_timestamp(&self) -> io::Result<u64> {
        self.system_counter().map(|v| v & DOMAIN_MASK)
    }

    // Retain the upper bits only for validating a completed JM header.
    fn system_counter(&self) -> io::Result<u64> {
        self.system_with(|| self.timestamp(), || crate::param(&self.0.fd, 42))
    }

    fn system_with(
        &self,
        now: impl FnOnce() -> io::Result<u64>,
        frequency: impl FnOnce() -> io::Result<u64>,
    ) -> io::Result<u64> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let expected = self
            .timestamp_info()
            .ok_or_else(|| unsupported("system timestamp unavailable"))?;
        let sample = now()?;
        if frequency()? != expected.frequency_hz {
            return Err(invalid("system timestamp frequency changed"));
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        Ok(sample)
    }

    pub fn write_timestamp(&self, inputs: &[&Fence]) -> io::Result<Timestamp> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        self.timestamp_info()
            .ok_or_else(|| unsupported("system timestamp unavailable"))?;
        let job = self.allocate(SIZE as u32, MemoryKind::Data)?;
        let slot = self.allocate(SIZE as u32, MemoryKind::Data)?;
        let encoded =
            encode_write_value(slot.gpu_va() + OFFSET as u64, WriteValue::SystemTimestamp)
                .map_err(io::Error::other)?;
        let (space, chain) = graph(job.mapping(), slot.mapping(), &encoded)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        let start = self.system_counter()?;
        slot.write(0, &initial(start))?;
        job.write(0, &encoded)?;
        let fence = self.submit(&checked, &[&job, &slot], inputs, Stage::VertexTiler)?;
        Ok(Timestamp {
            device: self.clone(),
            start,
            job,
            slot,
            fence,
        })
    }
}

impl Timestamp {
    pub fn fence(&self) -> &Fence {
        &self.fence
    }

    /// Nonblocking. Buffer::read also checks implicit BO readiness and
    /// performs CPU access synchronization around both mappings.
    pub fn read(&self) -> io::Result<u64> {
        self.read_system().map(vulkan_ticks)
    }

    /// Read the completed GPU sample before narrowing to the Vulkan
    /// queue's exposed width. The system clock only bounds the sample.
    pub fn read_system(&self) -> io::Result<u64> {
        self.read_with(
            |bo, bytes| bo.read(0, bytes),
            || self.device.system_counter(),
        )
    }

    fn read_with(
        &self,
        mut copy: impl FnMut(&Buffer, &mut Bytes) -> io::Result<()>,
        now: impl FnOnce() -> io::Result<u64>,
    ) -> io::Result<u64> {
        if self.fence.status() != Status::Success || self.device.is_lost() {
            return Err(io::Error::other("timestamp did not complete successfully"));
        }
        let mut job = [0; SIZE];
        let mut bytes = [0; SIZE];
        copy(&self.job, &mut job)?;
        copy(&self.slot, &mut bytes)?;
        let end = now()?;
        if self.device.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        ticks(
            self.start,
            end,
            self.slot.gpu_va() + OFFSET as u64,
            &job,
            &bytes,
        )
    }
}

fn vulkan_ticks(raw: u64) -> u64 {
    raw & ((1u64 << VALID_BITS) - 1)
}
