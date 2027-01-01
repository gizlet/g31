//! Memory for the counters. A buffer has room for many of them, because the
//! kernel takes longer to make one than the GPU for what a query mostly counts.
//!
//! Jobs that count for other reports can use the same buffer at any time, and
//! nobody waits for them. Each counter has lines of the GPU's cache to itself,
//! and the CPU touches it only before its first job and after its last one.
use super::State;
use crate::{Buffer, Fence, Status, invalid};
use std::{
    collections::VecDeque,
    io,
    sync::{Mutex, MutexGuard},
};

/// A line of the GPU's cache.
const LINE: u64 = 64;
/// Bytes of the first buffer. Each one after it has twice as many, up to
/// `LARGEST`.
const FIRST: u32 = 4 << 10;
const LARGEST: u32 = 64 << 10;

/// Where a report counts.
#[derive(Clone, Debug)]
pub(crate) struct Place {
    pub slab: Buffer,
    pub offset: u64,
}

impl Place {
    pub fn gpu(&self) -> u64 {
        self.slab.gpu_va() + self.offset
    }

    pub fn write(&self, bytes: &[u8]) -> io::Result<()> {
        self.slab.write_slab(self.offset, bytes)
    }

    pub fn read(&self, bytes: &mut [u8]) -> io::Result<()> {
        self.slab.read_slab(self.offset, bytes)
    }
}

/// The places of a device that no report has at the moment.
#[derive(Debug, Default)]
pub(crate) struct Places(Mutex<Pool>);

#[derive(Debug, Default)]
struct Pool {
    free: Vec<Place>,
    /// Their reports are gone, but not the last jobs that count there.
    busy: VecDeque<(Fence, Place)>,
    /// Bytes of the last buffer.
    slab: u32,
}

impl Places {
    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A place for a counter of this device, which has `bytes`.
    pub fn take(
        &self,
        bytes: u64,
        allocate: impl FnOnce(u32) -> io::Result<Buffer>,
    ) -> io::Result<Place> {
        let mut pool = self.pool();
        while let Some((fence, _)) = pool.busy.front() {
            let status = fence.status();
            if status == Status::Active {
                break;
            }
            let place = pool.busy.pop_front();
            pool.settle(place.map(|(_, place)| place), status);
        }
        if pool.free.is_empty() {
            let size = pool.slab.saturating_mul(2).clamp(FIRST, LARGEST);
            let slab = allocate(size)?;
            if !slab.set_client_ordered() {
                return Err(invalid("counters need private memory"));
            }
            let step = bytes.next_multiple_of(LINE);
            let places = (0..slab.size() / step).rev().map(|i| Place {
                slab: slab.clone(),
                offset: i * step,
            });
            pool.free.extend(places);
            pool.slab = size;
        }
        pool.free
            .pop()
            .ok_or_else(|| invalid("a counter with too many cores"))
    }

    /// Takes back the place of a report that nobody has any more.
    pub(super) fn give(&self, place: Place, last: State) {
        let mut pool = self.pool();
        match last {
            State::Empty => pool.free.push(place),
            State::Submitted(fence) => match fence.status() {
                Status::Active => pool.busy.push_back((fence, place)),
                status => pool.settle(Some(place), status),
            },
            // A job without a fence may still count there.
            State::Failed => (),
        }
    }
}

impl Pool {
    fn settle(&mut self, place: Option<Place>, last: Status) {
        if last != Status::Unknown {
            self.free.extend(place);
        }
    }
}

#[cfg(test)]
mod tests;
