//! A hardware counter belongs to one Begin/End generation. It follows
//! application draws across framebuffer changes and batch boundaries.
use super::*;
use std::io::ErrorKind;
use std::sync::{OnceLock, atomic::AtomicBool};
use std::time::{Duration, Instant};

const SAMPLES: u32 = 0x8914;
const ANY: u32 = 0x8c2f;
const CONSERVATIVE: u32 = 0x8d6a;
const LOST: u32 = 0x0507;
pub(super) const SLOT: usize = 3;
/// For how long somebody may wait for a result.
const LONGEST: Duration = Duration::from_secs(5);

pub(super) fn target(mode: u32) -> bool {
    matches!(mode, SAMPLES | ANY | CONSERVATIVE)
}
pub(super) fn check(c: &Binding, mode: u32) -> Result<()> {
    let supported = match mode {
        SAMPLES => c.client == Client::Desktop,
        ANY => !c.compatibility,
        CONSERVATIVE => c.client == Client::Es,
        _ => false,
    };
    if supported { Ok(()) } else { Err(INVALID_ENUM) }
}

#[derive(Clone, Debug, Default)]
pub(in crate::gl) struct Occlusion(Arc<Generation>);
#[derive(Debug, Default)]
struct Generation {
    report: OnceLock<g31_linux::Occlusion>,
    failed: AtomicBool,
}
impl Occlusion {
    pub(in crate::gl) fn mark_failed(&self) {
        self.0.failed.store(true, Ordering::Release);
    }
    fn check(&self) -> Result<()> {
        if self.0.failed.load(Ordering::Acquire) {
            Err(LOST)
        } else {
            Ok(())
        }
    }
    pub(in crate::gl) fn report(&self, device: &g31_linux::Device) -> Result<g31_linux::Occlusion> {
        self.check()?;
        if let Some(counter) = self.0.report.get() {
            return Ok(counter.clone());
        }
        // Binding serializes command recording and submission. Failed
        // allocations leave the original generation eligible for retry.
        let report = device.occlusion().map_err(|_| {
            if device.is_lost() {
                self.mark_failed();
                LOST
            } else {
                OUT_OF_MEMORY
            }
        })?;
        Ok(self.0.report.get_or_init(|| report).clone())
    }
    // Read only after report() for this generation succeeded. Keeping
    // the counter in the generation avoids a parallel per-triangle array.
    pub(in crate::gl) fn allocated(&self) -> Result<&g31_linux::Occlusion> {
        self.0.report.get().ok_or(LOST)
    }
    /// Where the GPU counts, or zero before `report` succeeds.
    pub(in crate::gl) fn address(&self) -> u64 {
        self.0.report.get().map_or(0, g31_linux::Occlusion::address)
    }
    pub(in crate::gl) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    fn unsubmitted(&self) -> bool {
        // Only the context queue and its pending application packets own
        // these handles. Submitted jobs hold Linux report clones instead.
        Arc::strong_count(&self.0) > 1
    }
    fn read(&self, wait: bool) -> Result<Option<u64>> {
        self.check()?;
        if self.unsubmitted() {
            // The vendor must submit a deferred default surface. A direct
            // Core client cannot obtain a plausible zero from pending work.
            return if wait {
                Err(INVALID_OPERATION)
            } else {
                Ok(None)
            };
        }
        let Some(report) = self.0.report.get() else {
            return Ok(Some(0));
        };
        let start = Instant::now();
        loop {
            self.check()?;
            match report.read() {
                Ok(n) => return Ok(Some(n)),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if !wait {
                        return Ok(None);
                    }
                    let left = LONGEST.saturating_sub(start.elapsed());
                    if left.is_zero() {
                        self.mark_failed();
                        return Err(LOST);
                    }
                    if report.wait(left).is_err() {
                        // It is changing at this moment.
                        std::thread::yield_now();
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Some(0)),
                Err(_) => {
                    self.mark_failed();
                    return Err(LOST);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Visibility {
    active: Option<Occlusion>,
    // Separate Boolean and precise streams. An empty query cannot
    // overtake an older, nonempty generation of the same kind.
    queues: [Ended; 2],
}

/// Queries that have ended and whose results nobody has taken yet, in this order.
#[derive(Default)]
struct Ended {
    /// None in the place of a query that has begun anew or is gone.
    list: VecDeque<Option<(u32, Occlusion)>>,
    /// How many have left the list at its front.
    left: usize,
    /// The number of each query, counted from the first one ever.
    numbers: HashMap<u32, usize>,
}

impl Ended {
    /// Have room for one more.
    fn reserve(&mut self) -> Result<()> {
        self.list.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        self.numbers.try_reserve(1).map_err(|_| OUT_OF_MEMORY)
    }

    fn push(&mut self, name: u32, generation: Occlusion) {
        self.numbers.insert(name, self.left + self.list.len());
        self.list.push_back(Some((name, generation)));
    }

    /// The place of a query in the list.
    fn place(&self, name: u32) -> Option<usize> {
        self.numbers.get(&name).map(|number| number - self.left)
    }

    fn forget(&mut self, name: u32) {
        /// Empty places that are too few to matter.
        const FEW: usize = 64;
        let Some(place) = self.place(name) else {
            return;
        };
        self.numbers.remove(&name);
        self.list[place] = None;
        while let Some(None) = self.list.front() {
            self.pop();
        }
        if self.list.len() > 2 * self.numbers.len() + FEW {
            self.list.retain(Option::is_some);
            self.left = 0;
            let names = self.list.iter().flatten().map(|(name, _)| *name);
            self.numbers = names.enumerate().map(|(i, name)| (name, i)).collect();
        }
    }

    fn pop(&mut self) {
        if let Some(first) = self.list.pop_front() {
            self.left += 1;
            if let Some((name, _)) = first {
                self.numbers.remove(&name);
            }
        }
    }
}
fn class(mode: u32) -> usize {
    usize::from(mode == SAMPLES)
}

impl Queries {
    pub(in crate::gl) fn occlusion(&self) -> Option<Occlusion> {
        self.visibility.active.clone()
    }
    pub(super) fn visible_id(&self, mode: u32) -> u32 {
        let id = self.active[SLOT];
        if matches!(self.objects.get(&id), Some(Some(q)) if q.mode == mode) {
            id
        } else {
            0
        }
    }
    pub(super) fn forget_occlusion(&mut self, id: u32) {
        if id != 0 && self.active[SLOT] == id {
            self.active[SLOT] = 0;
            self.visibility.active = None;
        }
        if let Some(Some(q)) = self.objects.get(&id)
            && q.index == SLOT
        {
            self.visibility.queues[class(q.mode)].forget(id);
        }
    }
    pub(super) fn visibility(&mut self, mode: u32, id: Option<u32>) -> Result<()> {
        if let Some(id) = id {
            self.validate(SLOT, id)?;
            // ES permits either Boolean target for a completed Boolean
            // object. It still forbids a nested Begin and mismatched End.
            if let Some(Some(old)) = self.objects.get(&id)
                && class(old.mode) != class(mode)
            {
                return Err(INVALID_OPERATION);
            }
            self.forget_occlusion(id);
            self.start(SLOT, id)?;
            self.objects
                .get_mut(&id)
                .and_then(Option::as_mut)
                .ok_or(LOST)?
                .mode = mode;
            self.visibility.active = Some(Occlusion::default());
        } else {
            let name = self.visible_id(mode);
            if name == 0 {
                return Err(INVALID_OPERATION);
            }
            self.visibility.queues[class(mode)].reserve()?;
            self.stop(SLOT, 0)?;
            let result = self.visibility.active.take().ok_or(LOST)?;
            self.visibility.queues[class(mode)].push(name, result);
        }
        Ok(())
    }
    pub(super) fn occlusion_ready(&mut self, id: u32, mode: u32, wait: bool) -> Result<bool> {
        self.retire_visibility(id, mode, |handle| handle.read(wait))
    }
    fn retire_visibility(
        &mut self,
        id: u32,
        mode: u32,
        mut read: impl FnMut(&Occlusion) -> Result<Option<u64>>,
    ) -> Result<bool> {
        let queue = &mut self.visibility.queues[class(mode)];
        let Some(place) = queue.place(id) else {
            return Ok(true);
        };
        for _ in 0..=place {
            let Some((name, handle)) = queue.list.front().ok_or(LOST)? else {
                queue.pop();
                continue;
            };
            let Some(n) = read(handle)? else {
                return Ok(false);
            };
            let query = self
                .objects
                .get_mut(name)
                .and_then(Option::as_mut)
                .ok_or(LOST)?;
            query.count = if mode == SAMPLES {
                n
            } else {
                u64::from(n != 0)
            };
            queue.pop();
        }
        Ok(true)
    }
    fn occlusion_pending(&self, id: u32) -> bool {
        let Ok(query) = self.completed(id) else {
            return false;
        };
        if query.index != SLOT {
            return false;
        }
        let queue = &self.visibility.queues[class(query.mode)];
        let Some(place) = queue.place(id) else {
            return false;
        };
        let mut required = false;
        for (_, g) in queue.list.iter().take(place + 1).flatten() {
            if g.check().is_err() {
                return false;
            }
            required |= g.unsubmitted();
        }
        required
    }
}

pub(in crate::gl) extern "C" fn occlusion_pending(id: u32, desktop: bool, long: bool) -> bool {
    current(|c| {
        Ok(!lost(c)
            && !c.legacy.in_begin()
            && (!(desktop || long) || c.client == Client::Desktop)
            && (!long || !c.compatibility)
            && c.inputs.queries.occlusion_pending(id))
    })
}

pub(super) fn state(c: &Binding, mode: u32, key: u32) -> Result<i32> {
    check(c, mode)?;
    match key {
        CURRENT => Ok(c.inputs.queries.visible_id(mode) as i32),
        BITS if c.client == Client::Desktop => Ok(if mode == SAMPLES { 64 } else { 1 }),
        _ => Err(INVALID_ENUM),
    }
}

#[cfg(test)]
mod tests;
