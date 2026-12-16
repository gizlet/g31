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
pub use marker::Timestamp;
pub(crate) use marker::clock;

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

#[derive(Clone, Copy)]
struct Host {
    before: u64,
    boot: u64,
    after: u64,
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
        (end.after - self.before)
            .checked_add(1_000_000_000u64.div_ceil(frequency))
            .ok_or_else(|| invalid("clock bound overflow"))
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
    let [before, e0, e1, w0, w1, after] = ticks;
    // Every GPU marker must be in the same domain as GET_PARAM, and the
    // sequence must be ordered even if a physical 64-bit wrap intervenes.
    let delta =
        |start, end| ticks_to_ns(start, end, 64, frequency_hz, upper).map_err(io::Error::other);
    let span = after.wrapping_sub(before);
    if span == 0
        || ticks
            .windows(2)
            .any(|w| w[0].wrapping_sub(before) > w[1].wrapping_sub(before))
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

fn marker(bo: &Buffer, offset: u64) -> io::Result<u64> {
    let mut out = [0; 8];
    bo.read(offset, &mut out)?;
    Ok(u64::from_le_bytes(out))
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
        if self.info().timestamp_frequency.is_none() {
            return Err(unsupported("GPU timestamp unavailable"));
        }
        const ROW: u32 = 1024;
        const COLOR: [u8; 4] = [101, 11, 42, 255];
        let alloc = |size| self.allocate(size, MemoryKind::Data);
        let pair = alloc(16)?;
        let begin = alloc(16)?;
        let end = alloc(16)?;
        let pixels = alloc(ROW * 256)?;
        let pair_job = alloc(128)?;
        let clear_job = alloc(CLEAR_BYTES as u32)?;
        let first_job = alloc(64)?;
        let last_job = alloc(64)?;
        for slot in [&pair, &begin, &end] {
            slot.write(0, &[0xff; 16])?;
        }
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
        let t0 = Host::capture()?;
        let before = self.timestamp()?;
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
        let ticks = [
            before,
            marker(&pair, 0)?,
            marker(&pair, 8)?,
            marker(&begin, 0)?,
            marker(&end, 0)?,
            after,
        ];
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
    #[test]
    fn consume_only_ordered_gpu_ticks_in_an_unbroken_clock_domain() {
        let a = Host {
            before: 100,
            boot: 500,
            after: 110,
        };
        let b = Host {
            before: 1100,
            boot: 1500,
            after: 1110,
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
