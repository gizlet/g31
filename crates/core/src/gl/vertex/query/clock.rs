//! GL 3.3 timer queries. EGL and GLX complete the prior framebuffer pass
//! before issuing a marker. A single pending result per context keeps
//! timer order independent of JS0/JS1 scheduling and of name deletion.
use super::*;
use g31_linux::SYSTEM_TIMESTAMP_BITS;
mod driver;
use driver::{Clock, Guard, Marker};
#[cfg(test)]
mod tests;

pub(in crate::gl) const TIMESTAMP: u32 = 0x8e28;
pub(super) const TIME_ELAPSED: u32 = 0x88bf;
pub(super) const ELAPSED: usize = 2;
const STAMP: usize = 4;
const LOST: u32 = 0x0507;
const TICK_MASK: u64 = (1 << SYSTEM_TIMESTAMP_BITS) - 1;
const HALF: u64 = 1 << (SYSTEM_TIMESTAMP_BITS - 1);
const NS: u128 = 1_000_000_000;

#[derive(Clone, Copy)]
struct Domain {
    hz: u64,
    bits: u32,
}
impl Domain {
    fn new(info: g31_abi::TimestampInfo) -> Option<Self> {
        let hz = info.frequency_hz;
        if !(1..=u64::from(u32::MAX)).contains(&hz)
            || info.reserved != 0
            || !(36..=64).contains(&info.valid_bits)
        {
            return None;
        }
        // Query widths describe nanoseconds, not Vulkan's tick count.
        // Guarantee every reported interval fits inside half the raw
        // counter domain, without claiming additional hardware bits.
        let bits = (u128::from(HALF) * NS / u128::from(hz))
            .ilog2()
            .min(SYSTEM_TIMESTAMP_BITS);
        (bits >= 30).then_some(Self { hz, bits })
    }
    fn max(self) -> u64 {
        (1 << self.bits) - 1
    }
    fn nanos(self, ticks: u64) -> u128 {
        u128::from(ticks) * NS / u128::from(self.hz)
    }
    fn timestamp(self, origin: u64, raw: u64) -> u64 {
        // Keep the first raw sample as an epoch. A physical wrap at
        // 2^56 ticks need not coincide with a nanosecond rollover.
        let ticks = origin + (raw.wrapping_sub(origin) & TICK_MASK);
        self.nanos(ticks) as u64 & self.max()
    }
    fn elapsed(self, first: u64, last: u64, guard: &Guard) -> Result<u64> {
        let ticks = last.wrapping_sub(first) & TICK_MASK;
        if ticks >= HALF {
            return Err(LOST);
        }
        guard.validate(ticks)?;
        Ok(self.nanos(ticks).min(u128::from(self.max())) as u64)
    }
}

struct Start {
    ticks: u64,
    guard: Guard,
}
struct Pending {
    id: u32,
    marker: Marker,
    domain: Domain,
    start: Option<Start>,
}
#[derive(Default)]
pub(in crate::gl::vertex) struct Timers {
    origin: Option<u64>,
    start: Option<Start>,
    pending: Option<Pending>,
    #[cfg(test)]
    simulation: Option<tests::Simulation>,
}
impl Timers {
    pub(super) fn forget(&mut self, id: u32) {
        // Keep the audit alive for glFinish, without letting a discarded
        // sample target an object that acquired the same name later.
        if let Some(pending) = &mut self.pending
            && pending.id == id
        {
            pending.id = 0;
        }
    }
}

impl Queries {
    fn retire(&mut self, wait: bool) -> Result<bool> {
        let Some(p) = self.timers.pending.as_ref() else {
            return Ok(true);
        };
        let Some(raw) = p.marker.sample(wait)? else {
            return Ok(false);
        };
        let value = if let Some(start) = &p.start {
            p.domain.elapsed(start.ticks, raw, &start.guard)?
        } else {
            p.domain.timestamp(self.timers.origin.ok_or(LOST)?, raw)
        };
        if let Some(Some(query)) = self.objects.get_mut(&p.id) {
            query.count = value;
        }
        self.timers.pending = None;
        Ok(true)
    }
    pub(in crate::gl::vertex) fn poll_timers(&mut self) -> Result<bool> {
        self.retire(false)
    }
    #[inline]
    pub(in crate::gl::vertex) fn finish_timers(&mut self) -> Result<()> {
        if self.timers.pending.is_none() {
            return Ok(());
        }
        if self.retire(true)? {
            Ok(())
        } else {
            Err(LOST)
        }
    }
}

fn desktop(c: &Binding) -> bool {
    c.client == Client::Desktop && !c.compatibility
}

pub(super) fn state(c: &Binding, mode: u32, key: u32) -> Result<i32> {
    if !desktop(c) {
        return Err(INVALID_ENUM);
    }
    match key {
        BITS => Ok(Clock::source(c)?.map_or(0, |(_, domain)| domain.bits as i32)),
        CURRENT if mode == TIME_ELAPSED => Ok(c.inputs.queries.active[ELAPSED] as i32),
        CURRENT => Ok(0),
        _ => Err(INVALID_ENUM),
    }
}

pub(in crate::gl) fn server_time(c: &mut Binding) -> Result<u64> {
    if !desktop(c) {
        return Err(INVALID_ENUM);
    }
    // This synchronous getter observes the GL server itself. In particular
    // it does not retire a pending counter or close an active interval.
    let mut sample = || -> Result<u64> {
        let Some((clock, domain)) = Clock::source(c)? else {
            return Ok(0);
        };
        let raw = clock.now()?;
        let origin = *c.inputs.queries.timers.origin.get_or_insert(raw);
        Ok(domain.timestamp(origin, raw))
    };
    sample().inspect_err(|&e| {
        if e == LOST {
            lose(c)
        }
    })
}

pub(super) fn ready(c: &mut Binding, id: u32, wait: bool) -> Result<bool> {
    Clock::check(c)?;
    let q = &mut c.inputs.queries;
    if q.timers.pending.as_ref().is_some_and(|p| p.id == id) {
        q.retire(wait)
    } else {
        Ok(true)
    }
}

fn boundary(c: &mut Binding) -> Result<Option<(Clock, Domain)>> {
    let clock = Clock::source(c)?;
    if clock.is_some() {
        // Never time an unsubmitted default framebuffer. Surface ownership
        // belongs to the GLX/EGL vendor wrapper, not the core GL dispatch.
        if has_work(c) {
            return Err(INVALID_OPERATION);
        }
        storage::progress(c, true)?;
    }
    Ok(clock)
}

pub(super) fn elapsed(c: &mut Binding, id: Option<u32>) -> Result<()> {
    if !desktop(c) {
        return Err(INVALID_ENUM);
    }
    if let Some(id) = id {
        c.inputs.queries.validate(ELAPSED, id)?;
        let start = if let Some((clock, _)) = boundary(c)? {
            let guard = clock.guard()?;
            // Subsequent feedback can launch on JS1 immediately. Do not
            // let it race ahead of the measured interval's first tick.
            let ticks = clock.issue()?.sample(true)?.ok_or(LOST)?;
            Some(Start { ticks, guard })
        } else {
            None
        };
        c.inputs.queries.start(ELAPSED, id)?;
        c.inputs.queries.timers.start = start;
    } else {
        let id = c.inputs.queries.active[ELAPSED];
        if id == 0 {
            return Err(INVALID_OPERATION);
        }
        if let Some((clock, domain)) = boundary(c)? {
            let marker = clock.issue()?;
            let q = &mut c.inputs.queries;
            let start = q.timers.start.take().ok_or(LOST)?;
            q.timers.pending = Some(Pending {
                id,
                domain,
                marker,
                start: Some(start),
            });
        }
        c.inputs.queries.stop(ELAPSED, 0)?;
    }
    Ok(())
}

pub(super) extern "C" fn counter(id: u32, target: u32) {
    command(|c| {
        if !desktop(c) {
            return Err(INVALID_OPERATION);
        }
        if target != TIMESTAMP {
            return Err(INVALID_ENUM);
        }
        c.inputs.queries.validate(STAMP, id)?;
        let pending = if let Some((clock, domain)) = boundary(c)? {
            if c.inputs.queries.timers.origin.is_none() {
                c.inputs.queries.timers.origin = Some(clock.now()?);
            }
            Some(Pending {
                id,
                domain,
                marker: clock.issue()?,
                start: None,
            })
        } else {
            None
        };
        c.inputs.queries.start(STAMP, id)?;
        c.inputs.queries.timers.pending = pending;
        Ok(())
    })
}
