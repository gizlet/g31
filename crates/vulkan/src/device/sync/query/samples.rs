//! Queries that count samples. The draws between the begin and the end of one
//! add to a counter on the GPU. A submission makes a new counter for each
//! begin, so that no command waits until the last use of the query is over.
//!
//! The queue goes through resets and ends in the order of the commands, while
//! it hands the passes to the GPU. After an end the query has the counter, which
//! knows by itself when the passes are done.
use super::*;
use crate::device::graphics::vk_fast::{Counter, Session};
use std::sync::Condvar;

/// Something that knows how many samples have passed.
pub(crate) trait Samples: Send + Sync {
    /// None while passes that count are on their way.
    fn read(&self) -> Execution<Option<u64>>;
}

#[derive(Clone, Default)]
enum Slot {
    /// Reset, or never used.
    #[default]
    Empty,
    Ended(Arc<dyn Samples>),
    Known(u64),
}

/// The queries of a pool.
pub(crate) struct Counts {
    slots: Mutex<Vec<Slot>>,
    changed: Condvar,
}

impl Counts {
    pub(super) fn new(count: usize) -> Result<Arc<Self>> {
        let mut slots = Vec::new();
        slots.try_reserve_exact(count).map_err(|_| OOM)?;
        slots.resize_with(count, Slot::default);
        Ok(Arc::new(Self {
            slots: Mutex::new(slots),
            changed: Condvar::new(),
        }))
    }

    pub(super) fn reset(&self, range: Range<usize>) {
        self.slots.lock().unwrap()[range].fill(Slot::Empty);
    }

    fn end(&self, slot: usize, samples: Arc<dyn Samples>) {
        self.slots.lock().unwrap()[slot] = Slot::Ended(samples);
        self.changed.notify_all();
    }

    /// What the queries have counted, or None for those without a result.
    fn known(&self, range: Range<usize>) -> Execution<Vec<Option<u64>>> {
        let mut slots = self.slots.lock().unwrap();
        let mut values = Vec::new();
        values
            .try_reserve_exact(range.len())
            .map_err(|_| Error::OutOfMemory)?;
        for slot in &mut slots[range] {
            if let Slot::Ended(samples) = slot
                && let Some(count) = samples.read()?
            {
                *slot = Slot::Known(count);
            }
            values.push(match slot {
                Slot::Known(count) => Some(*count),
                _ => None,
            });
        }
        Ok(values)
    }

    /// The same for the application, which can wait for all results.
    pub(super) fn snapshot(
        &self,
        range: Range<usize>,
        wait: bool,
        live: impl Fn() -> Result,
    ) -> Result<Vec<Option<u64>>> {
        loop {
            // The device can be lost in work that has nothing to do with this.
            live()?;
            let values = self.known(range.clone()).map_err(error)?;
            if !wait || values.iter().all(Option::is_some) {
                return Ok(values);
            }
            // An end wakes this up, the end of a pass does not.
            let slots = self.slots.lock().unwrap();
            let pause = Duration::from_micros(500);
            drop(self.changed.wait_timeout(slots, pause).unwrap());
        }
    }
}

/// A query from its begin to its end in one recording.
pub(crate) struct Begun {
    pool: Weak<Pool>,
    slot: usize,
}

impl Begun {
    fn counts(&self) -> Execution<Arc<Counts>> {
        let pool = self.pool.upgrade().ok_or(Error::StaleObject)?;
        match &pool.kind {
            Kind::Samples(counts) => Ok(counts.clone()),
            Kind::Timestamps { .. } => Err(Error::InvalidSync),
        }
    }
    pub(crate) fn live(&self) -> bool {
        self.pool.strong_count() != 0
    }
}

/// The query that the draws of a recording count for.
#[derive(Clone)]
pub(crate) struct Active {
    pub(crate) begun: Arc<Begun>,
    /// It ends in the subpass in which it has begun.
    pub(crate) in_pass: bool,
}

/// The counters that one submission of a command buffer uses.
pub(crate) struct Uses {
    session: Option<Arc<Session>>,
    counters: Vec<(Arc<Begun>, Arc<Counter>)>,
}

impl Uses {
    pub(crate) fn new(session: Option<&Arc<Session>>) -> Self {
        Self {
            session: session.cloned(),
            counters: Vec::new(),
        }
    }

    pub(crate) fn counter(&mut self, begun: &Arc<Begun>) -> Execution<Arc<Counter>> {
        // Mostly the draw before belongs to the same query.
        let mut known = self.counters.iter().rev();
        if let Some((_, counter)) = known.find(|(b, _)| Arc::ptr_eq(b, begun)) {
            return Ok(counter.clone());
        }
        let session = self.session.as_ref().ok_or(Error::InvalidSync)?;
        let counter = Arc::new(session.counter()?);
        self.counters.push((begun.clone(), counter.clone()));
        Ok(counter)
    }

    pub(crate) fn end(&mut self, begun: &Arc<Begun>) -> Execution<Step> {
        let samples = self.counter(begun)?;
        Ok(Step::End(begun.counts()?, begun.slot, samples))
    }
}

/// A command on queries, recorded outside of the passes.
pub(crate) enum Command {
    Reset(Weak<Pool>, Range<usize>),
    End(Arc<Begun>),
    Copy(Weak<Pool>, Range<usize>, Rows<Weak<memory::Backing>>),
}

/// Where results go.
pub(crate) struct Rows<T> {
    pub(super) memory: T,
    pub(super) offset: u64,
    pub(super) layout: Layout,
}

impl Command {
    pub(crate) fn live(&self) -> bool {
        match self {
            Self::Reset(pool, _) => pool.strong_count() != 0,
            Self::End(begun) => begun.live(),
            Self::Copy(pool, _, to) => {
                pool.strong_count() != 0 && to.memory.upgrade().is_some_and(|m| m.memory.live())
            }
        }
    }

    pub(crate) fn resolve(&self, uses: &mut Uses) -> Execution<Step> {
        let counts = |pool: &Weak<Pool>| {
            Begun {
                pool: pool.clone(),
                slot: 0,
            }
            .counts()
        };
        Ok(match self {
            Self::Reset(pool, range) => Step::Reset(counts(pool)?, range.clone()),
            Self::End(begun) => uses.end(begun)?,
            Self::Copy(pool, range, to) => {
                let memory = to.memory.upgrade().filter(|b| b.memory.live());
                let to = Rows {
                    memory: memory.ok_or(Error::StaleObject)?.memory.clone(),
                    offset: to.offset,
                    layout: to.layout,
                };
                Step::Copy(counts(pool)?, range.clone(), to)
            }
        })
    }
}

/// The same, with all that it needs.
pub(crate) enum Step {
    Reset(Arc<Counts>, Range<usize>),
    End(Arc<Counts>, usize, Arc<dyn Samples>),
    Copy(Arc<Counts>, Range<usize>, Rows<Arc<memory::Allocation>>),
}

impl Step {
    /// Whether everything before it has to be done.
    pub(crate) fn waits(&self) -> bool {
        matches!(self, Self::Copy(..))
    }

    pub(crate) fn belongs_to(&self, render: &Arc<queue::Render>) -> bool {
        match self {
            Self::Copy(_, _, to) => {
                let owner = to.memory.render.as_ref();
                owner.is_some_and(|r| Arc::ptr_eq(render, r))
            }
            _ => true,
        }
    }

    pub(crate) fn run(&self) -> Execution<()> {
        match self {
            Self::Reset(counts, range) => counts.reset(range.clone()),
            Self::End(counts, slot, samples) => counts.end(*slot, samples.clone()),
            Self::Copy(counts, range, to) => {
                let values = counts.known(range.clone())?;
                to.layout.write(&values, |offset, bytes| {
                    to.memory.write(to.offset + offset, bytes)
                })?;
            }
        }
        Ok(())
    }
}

unsafe extern "system" fn begin(
    cmd: vk::CommandBuffer,
    h: vk::QueryPool,
    index: u32,
    flags: vk::QueryControlFlags,
) {
    unsafe {
        command::record_graphics(cmd, |_, state, scope| {
            let dev = cmd.get()?.device.get()?;
            let pool = h.get()?.on(&dev.queue)?;
            let slot = pool.range(index, 1)?.start;
            if !matches!(pool.kind, Kind::Samples(_))
                || !vk::QueryControlFlags::PRECISE.contains(flags)
                || state.query.is_some()
            {
                return Err(INVALID);
            }
            if scope.as_ref().is_some_and(|scope| scope.vk.is_none()) {
                return Err(UNSUPPORTED);
            }
            state.query = Some(Active {
                begun: Arc::new(Begun {
                    pool: Arc::downgrade(pool),
                    slot,
                }),
                in_pass: scope.is_some(),
            });
            Ok(())
        })
    }
}

unsafe extern "system" fn end(cmd: vk::CommandBuffer, h: vk::QueryPool, index: u32) {
    unsafe {
        command::record_graphics(cmd, |stream, state, scope| {
            let dev = cmd.get()?.device.get()?;
            let pool = h.get()?.on(&dev.queue)?;
            let Active { begun, in_pass } = state.query.take().ok_or(INVALID)?;
            if begun.pool.as_ptr() != Arc::as_ptr(pool)
                || begun.slot != pool.range(index, 1)?.start
                || in_pass != scope.is_some()
            {
                return Err(INVALID);
            }
            match scope {
                Some(scope) => scope.vk.as_mut().ok_or(UNSUPPORTED)?.end_query(begun),
                None => stream.samples(Command::End(begun), &[]).map_err(error)?,
            }
            Ok(())
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCmdBeginQuery" => entry!(begin, vk::PFN_vkCmdBeginQuery),
        b"vkCmdEndQuery" => entry!(end, vk::PFN_vkCmdEndQuery),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
