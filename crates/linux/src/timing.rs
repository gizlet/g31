//! Calibrate ordered SYSTEM_TIMESTAMP writes in a single active render
//! session. Raw ticks always remain separate from the CPU observation bound.
use super::{Buffer, Device, Fence, MemoryKind, Stage, invalid, param, probe, unsupported};
use g31_bifrost::{
    CLEAR_BYTES, JobHeader, Transfer, WriteValue, decode_transfers, encode_clear_rgba8,
    encode_transfers, ticks_to_ns,
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

mod marker;
mod writeback;
pub(crate) use marker::clock;
pub use marker::{SYSTEM_TIMESTAMP_BITS, Timestamp};
pub(crate) use writeback::job_reader;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClockReport {
    pub frequency_hz: u64,
    pub empty_ticks: [u64; 2],
    pub fragment_ticks: [u64; 2],
    pub empty_ns: u64,
    /// JS1 timestamp -> JS0 work -> JS1 timestamp. Includes object dependencies
    /// and inter-slot scheduling, never claimed as exclusive shader runtime.
    pub fragment_ns: u64,
    pub submissions: [u64; 4],
}

#[derive(Clone, Copy, Debug)]
struct Host {
    before: u64,
    boot: u64,
    after: u64,
    raw: u64,
}

impl Host {
    #[cfg(target_os = "linux")]
    fn capture() -> io::Result<Self> {
        fn ns(id: libc::clockid_t) -> io::Result<u64> {
            let mut t = std::mem::MaybeUninit::<libc::timespec>::uninit();
            // SAFETY: clock_gettime initializes the output only on success.
            if unsafe { libc::clock_gettime(id, t.as_mut_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let t = unsafe { t.assume_init() };
            let nanos = i128::from(t.tv_sec) * 1_000_000_000 + i128::from(t.tv_nsec);
            nanos.try_into().map_err(|_| invalid("invalid host clock"))
        }
        Ok(Self {
            before: ns(libc::CLOCK_MONOTONIC)?,
            boot: ns(libc::CLOCK_BOOTTIME)?,
            after: ns(libc::CLOCK_MONOTONIC)?,
            raw: ns(libc::CLOCK_MONOTONIC_RAW)?,
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn capture() -> io::Result<Self> {
        Err(unsupported("CLOCK_BOOTTIME requires Linux"))
    }

    fn elapsed_bound(self, end: Self, frequency: u64) -> io::Result<u64> {
        // A suspend changes BOOTTIME minus MONOTONIC. Bracket the boot-time
        // sample on both sides rather than guessing a scheduling tolerance.
        let range = |t: Self| {
            (
                i128::from(t.boot) - i128::from(t.after),
                i128::from(t.boot) - i128::from(t.before),
            )
        };
        let (a, b) = range(self);
        let (c, d) = range(end);
        if frequency == 0 || self.after > end.before || a > b || c > d || a > d || c > b {
            return Err(invalid("suspend or clock discontinuity"));
        }
        // The raw clock is not slewed by wall-clock adjustments. It only
        // bounds the sample interval and is never a query result.
        end.raw
            .checked_sub(self.raw)
            .ok_or_else(|| invalid("backwards raw clock"))?
            .checked_add(1_000_000_000u64.div_ceil(frequency))
            .ok_or_else(|| invalid("clock bound overflow"))
    }
}

/// Bounds a pair of hardware marker samples without publishing a host
/// duration. Capture before submitting the first marker.
#[derive(Clone, Copy, Debug)]
pub struct TimestampGuard {
    start: Host,
    frequency_hz: u64,
}

impl Device {
    pub fn timestamp_guard(&self) -> io::Result<TimestampGuard> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let clock = self
            .timestamp_info()
            .ok_or_else(|| unsupported("system timestamp unavailable"))?;
        Ok(TimestampGuard {
            start: Host::capture()?,
            frequency_hz: clock.frequency_hz,
        })
    }
}

impl TimestampGuard {
    /// Supply the modular difference of two successful read_system()
    /// samples on this device, after the second GPU write is visible.
    pub fn validate(&self, ticks: u64) -> io::Result<()> {
        self.validate_at(ticks, Host::capture()?)
    }

    fn validate_at(&self, ticks: u64, end: Host) -> io::Result<()> {
        self.duration_at(ticks, end).map(|_| ())
    }

    fn duration_at(&self, ticks: u64, end: Host) -> io::Result<u64> {
        if ticks >= marker::HALF_DOMAIN {
            return Err(invalid("ambiguous system timestamp interval"));
        }
        let upper = self.start.elapsed_bound(end, self.frequency_hz)?;
        ticks_to_ns(
            0,
            ticks,
            SYSTEM_TIMESTAMP_BITS as u8,
            self.frequency_hz,
            upper,
        )
        .map_err(io::Error::other)
    }

    pub(crate) fn intervals(&self, ticks: [u64; 3]) -> io::Result<([u64; 2], [u64; 2])> {
        self.intervals_at(ticks, Host::capture()?)
    }

    fn intervals_at(&self, [a, b, c]: [u64; 3], end: Host) -> io::Result<([u64; 2], [u64; 2])> {
        if (a | b | c) & !marker::DOMAIN_MASK != 0 {
            return Err(invalid("invalid system timestamp width"));
        }
        let x = marker::elapsed(a, b);
        let y = marker::elapsed(b, c);
        // Two 56-bit deltas fit in u64. Validate the *sum* before conversion,
        // so two separately plausible spans cannot exceed the common window.
        self.validate_at(x + y, end)?;
        Ok((
            [x, y],
            [self.duration_at(x, end)?, self.duration_at(y, end)?],
        ))
    }
}

fn report(
    host: [Host; 2],
    frequency: [u64; 2],
    ticks: [u64; 6],
    submissions: [u64; 4],
) -> io::Result<ClockReport> {
    if frequency[0] != frequency[1] {
        return Err(invalid("timestamp frequency changed"));
    }
    let frequency_hz = frequency[0];
    let upper = host[0].elapsed_bound(host[1], frequency_hz)?;
    let ticks = ticks.map(|v| v & marker::DOMAIN_MASK);
    let [before, e0, e1, w0, w1, after] = ticks;
    // Every GPU marker must be in the same domain as GET_PARAM, and the
    // sequence must be ordered even across the confirmed 56-bit wrap.
    let delta = |start, end| {
        ticks_to_ns(start, end, SYSTEM_TIMESTAMP_BITS as u8, frequency_hz, upper)
            .map_err(io::Error::other)
    };
    let span = marker::elapsed(before, after);
    if !(1..marker::HALF_DOMAIN).contains(&span)
        || ticks
            .windows(2)
            .any(|w| marker::elapsed(before, w[0]) > marker::elapsed(before, w[1]))
    {
        return Err(invalid("unattributable GPU clock sequence"));
    }
    delta(before, after)?;
    Ok(ClockReport {
        frequency_hz,
        empty_ticks: [e0, e1],
        fragment_ticks: [w0, w1],
        empty_ns: delta(e0, e1)?,
        fragment_ns: delta(w0, w1)?,
        submissions,
    })
}

fn empty_chain(
    job: Mapping,
    dst: Mapping,
    encoded: &[u8; 128],
) -> io::Result<(AddressSpace, Chain)> {
    let mut space = AddressSpace::new(job.file);
    let root = space.insert(job).map_err(io::Error::other)?;
    let slot = space.insert(dst).map_err(io::Error::other)?;
    let a = Address::new(root, 0, 64);
    let b = Address::new(root, 64, 64);
    let mut chain = Chain::new(a);
    let mut decoded = [Transfer::CacheFlush; 2];
    let mut slots = decoded.iter_mut();
    chain.cycle_count = decode_transfers(job.gpu_va, encoded, |op| {
        if let Some(slot) = slots.next() {
            *slot = op
        }
    })
    .map_err(io::Error::other)?;
    chain.writes_timestamp = true;
    chain.reference(
        a,
        b,
        JobHeader::decode(encoded).map_err(io::Error::other)?.next,
    );
    for (i, op) in decoded.iter().enumerate() {
        let Transfer::Write {
            gpu,
            value: WriteValue::SystemTimestamp,
        } = op
        else {
            return Err(invalid("expected system timestamps"));
        };
        chain.reference([a, b][i], Address::new(slot, 8 * i as u64, 8), *gpu);
    }
    Ok((space, chain))
}

fn sentinel(before: u64) -> [u8; 24] {
    let word = (before ^ marker::HALF_DOMAIN).to_le_bytes();
    std::array::from_fn(|i| word[i % 8])
}

fn marker<const N: usize>(bo: &Buffer, before: u64) -> io::Result<[u64; N]> {
    let mut out = [0; 24];
    bo.read(0, &mut out)?;
    decode_markers(&out, before)
}

fn decode_markers<const N: usize>(out: &[u8; 24], before: u64) -> io::Result<[u64; N]> {
    if !matches!(N, 1 | 2) || out[8 * N..] != sentinel(before)[8 * N..] {
        return Err(invalid("timestamp slot guard overwritten"));
    }
    Ok(std::array::from_fn(|i| {
        u64::from_le_bytes(out[i * 8..i * 8 + 8].try_into().unwrap())
    }))
}

impl Device {
    fn empty_markers(&self, job: &Buffer, dst: &Buffer) -> io::Result<Fence> {
        let stamp = |gpu| Transfer::Write {
            gpu,
            value: WriteValue::SystemTimestamp,
        };
        let mut image = [0; 128];
        let ops = [stamp(dst.gpu_va()), stamp(dst.gpu_va() + 8)];
        encode_transfers(job.gpu_va(), &ops, &mut image).map_err(io::Error::other)?;
        let (space, chain) = empty_chain(job.mapping(), dst.mapping(), &image)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        job.write(0, &image)?;
        self.submit(&checked, &[job, dst], &[], Stage::VertexTiler)
    }

    /// Validate an empty marker pair and a cross-slot clear against the
    /// kernel clock. The same API must be re-probed after suspend or reset.
    pub fn probe_clock(&self, timeout: Duration) -> io::Result<ClockReport> {
        let clock = self
            .timestamp_info()
            .ok_or_else(|| unsupported("GPU timestamp unavailable"))?;
        const ROW: u32 = 1024;
        const COLOR: [u8; 4] = [101, 11, 42, 255];
        let alloc = |size| self.allocate(size, MemoryKind::Data);
        let pair = alloc(24)?;
        let begin = alloc(24)?;
        let end = alloc(24)?;
        let pixels = alloc(ROW * 256)?;
        let pair_job = alloc(128)?;
        let clear_job = alloc(CLEAR_BYTES as u32)?;
        let first_job = alloc(64)?;
        let last_job = alloc(64)?;
        let fragment =
            encode_clear_rgba8(clear_job.gpu_va(), pixels.gpu_va(), 256, 256, ROW, COLOR)
                .map_err(io::Error::other)?;
        let stamp = |buffer: &Buffer| {
            g31_bifrost::encode_write_value(buffer.gpu_va(), WriteValue::SystemTimestamp)
                .map_err(io::Error::other)
        };
        let first = stamp(&begin)?;
        let last = stamp(&end)?;
        let hz0 = param(&self.0.fd, 42)?;
        if hz0 != clock.frequency_hz {
            return Err(invalid("timestamp frequency changed"));
        }
        let t0 = Host::capture()?;
        let before = self.timestamp()?;
        // All ones can be a valid tick immediately before wrap. Pick a
        // sentinel outside this probe's admissible half-domain instead.
        for slot in [&pair, &begin, &end] {
            slot.write(0, &sentinel(before))?;
        }
        let empty = self.empty_markers(&pair_job, &pair)?;
        let start = self.issue(&first_job, &begin, &first, Stage::VertexTiler, &[&empty])?;
        let clear = self.issue(&clear_job, &pixels, &fragment, Stage::Fragment, &[&start])?;
        let finish = self.issue(&last_job, &end, &last, Stage::VertexTiler, &[&clear])?;
        finish.wait(timeout)?;
        let after = self.timestamp()?;
        let t1 = Host::capture()?;
        let hz1 = param(&self.0.fd, 42)?;
        for job in [&pair_job, &first_job, &clear_job, &last_job] {
            probe::completed(job)?;
        }
        let mut second = [0; 32];
        pair_job.read(64, &mut second)?;
        if JobHeader::decode(&second)
            .map_err(io::Error::other)?
            .exception_status
            != 1
        {
            return Err(io::Error::other("second clock marker did not complete"));
        }
        let mut image = Vec::new();
        let len = (ROW * 256) as usize;
        image.try_reserve_exact(len).map_err(io::Error::other)?;
        image.resize(len, 0);
        pixels.read(0, &mut image)?;
        if image.as_chunks::<4>().0.iter().any(|p| *p != COLOR) {
            return Err(io::Error::other("timestamp fixture clear mismatch"));
        }
        let [a, b] = marker(&pair, before)?;
        let [w0] = marker(&begin, before)?;
        let [w1] = marker(&end, before)?;
        let ticks = [before, a, b, w0, w1, after];
        report(
            [t0, t1],
            [hz0, hz1],
            ticks,
            [empty.id(), start.id(), clear.id(), finish.id()],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    mod domain;
    #[test]
    fn consume_only_ordered_gpu_ticks_in_an_unbroken_clock_domain() {
        let a = Host {
            before: 100,
            boot: 500,
            after: 110,
            raw: 300,
        };
        let b = Host {
            before: 1100,
            boot: 1500,
            after: 1110,
            raw: 1300,
        };
        let freq = [24_000_000; 2];
        let ids = [1, 2, 3, 4];
        let ticks = [10, 11, 11, 13, 25, 30];
        let r = report([a, b], freq, ticks, ids).unwrap();
        assert_eq!((r.empty_ns, r.fragment_ns), (0, 500));
        assert!(report([a, Host { boot: 1700, ..b }], freq, ticks, ids).is_err());
        assert!(report([a, b], [24_000_000, 25_000_000], ticks, ids).is_err());
        assert!(report([a, b], freq, [0, 0, 0, 0, 0, 0], ids).is_err());
        assert!(report([a, b], freq, [10, 11, 12, 25, 13, 30], ids).is_err());
        assert!(report([a, b], freq, [10, 11, 12, 25, 30, 301], ids).is_err());
        let wrapped = [u64::MAX - 3, u64::MAX - 2, u64::MAX - 1, 0, 3, 5];
        assert_eq!(report([a, b], freq, wrapped, ids).unwrap().fragment_ns, 125);
    }

    #[test]
    fn both_marker_storage_slots_are_checked_before_execution() {
        let job = Mapping {
            file: 1,
            handle: 1,
            generation: 1,
            gpu_va: 0x2000000,
            size: 4096,
            reservation: 1,
            bda: false,
        };
        let dst = Mapping {
            handle: 2,
            gpu_va: 0x3000000,
            ..job
        };
        let ops = [dst.gpu_va, dst.gpu_va + 8].map(|gpu| Transfer::Write {
            gpu,
            value: WriteValue::SystemTimestamp,
        });
        let mut image = [0; 128];
        encode_transfers(job.gpu_va, &ops, &mut image).unwrap();
        let (space, chain) = empty_chain(job, dst, &image).unwrap();
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.handles(), &[1, 2]);
        assert!(checked.cycle_count());
        let (space, chain) = empty_chain(job, Mapping { size: 8, ..dst }, &image).unwrap();
        assert!(space.check(&chain).is_err());
        image[64 + 40] = 1; // replace a timestamp with a cycle counter
        assert!(empty_chain(job, dst, &image).is_err());
    }
}
