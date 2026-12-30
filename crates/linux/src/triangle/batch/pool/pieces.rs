//! Memory for what the vertex shaders of large passes store. All threads that
//! submit have it in common, since a program goes on with another one of them
//! when it draws more or less than before.
use super::*;
use std::time::Duration;

/// A pass makes that many new ones. If it needs more, it rather waits for the
/// passes before it. The kernel takes up to 15 ms for each while the program is
/// busy.
const NEW: usize = 2;

#[derive(Default)]
pub(super) struct Pieces(Mutex<(Vec<RetiredBo>, u64)>);

impl Pieces {
    fn lock(&self) -> std::sync::MutexGuard<'_, (Vec<RetiredBo>, u64)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, device: &Device, bytes: u32) -> Option<Buffer> {
        let most = bytes.saturating_mul(4);
        let mut found = {
            let (list, total) = &mut *self.lock();
            FastCache::pop_bo(list, total, device, bytes, most, bytes)?
        };
        let usable = found.finish.belongs_to(device)
            && !device.is_lost()
            && found
                .bo
                .private_batch_storage_at_least(device, bytes, most, MemoryKind::Data);
        usable.then(|| {
            found.bo.mark_retired();
            found.bo
        })
    }

    /// Whether the first pass to be done with such a piece is done with it.
    fn wait(&self, device: &Device, bytes: u32) -> bool {
        let sizes = u64::from(bytes)..=u64::from(bytes.saturating_mul(4));
        let first = {
            let (list, _) = &*self.lock();
            let busy = list.iter().filter(|e| {
                e.file_id == device.id()
                    && sizes.contains(&e.size)
                    && e.finish.status() == Status::Active
            });
            busy.min_by_key(|e| e.finish.id()).map(|e| e.finish.clone())
        };
        first.is_some_and(|fence| fence.wait(Duration::from_millis(50)).is_ok())
    }

    fn put(&self, bo: Buffer, finish: &Fence) {
        let mut dropped = Vec::new();
        {
            let (list, total) = &mut *self.lock();
            let (slots, budget) = (FAST_DATA_SLOTS, FAST_DATA_BUDGET);
            FastCache::push_data(list, total, bo, finish.clone(), slots, budget, &mut dropped);
        }
        drop(dropped);
    }

    pub(super) fn purge(&self) -> bool {
        let old = std::mem::take(&mut *self.lock());
        !old.0.is_empty()
    }
}

impl Device {
    /// Buffers with room for `used` bytes each, which only the GPU writes and
    /// reads.
    pub(in crate::triangle::batch) fn take_pieces(
        &self,
        used: &[usize],
    ) -> io::Result<Vec<Buffer>> {
        self.take_pieces_with(used, |bytes| self.allocate_unzeroed(bytes))
    }

    pub(super) fn take_pieces_with(
        &self,
        used: &[usize],
        mut allocate: impl FnMut(u32) -> io::Result<Buffer>,
    ) -> io::Result<Vec<Buffer>> {
        let pool = self.1.pool.as_ref();
        let kept = pool.and_then(|pool| pool.pieces.as_deref());
        let mut new = 0;
        let mut one = |&bytes: &usize| {
            let bytes = u32::try_from(bytes).map_err(|_| invalid("too many outputs"))?;
            let bytes = size_class(bytes.max(direct::PIECE as u32));
            let mut found = kept.and_then(|kept| kept.take(self, bytes));
            if found.is_none() && new >= NEW {
                let kept = kept.filter(|kept| kept.wait(self, bytes));
                found = kept.and_then(|kept| kept.take(self, bytes));
            }
            if let Some(found) = found {
                return Ok(found);
            }
            new += 1;
            match allocate(bytes) {
                Err(e)
                    if crate::out_of_memory(&e)
                        && !self.is_lost()
                        && pool.is_some_and(BatchPool::purge) =>
                {
                    allocate(bytes)
                }
                other => other,
            }
        };
        used.iter().map(&mut one).collect()
    }

    /// After the pass was submitted.
    pub(in crate::triangle::batch) fn retire_pieces(&self, pieces: Vec<Buffer>, finish: &Fence) {
        let pool = self.1.pool.as_ref();
        if let Some(kept) = pool.and_then(|pool| pool.pieces.as_deref()) {
            for piece in pieces {
                kept.put(piece, finish);
            }
        }
    }
}
