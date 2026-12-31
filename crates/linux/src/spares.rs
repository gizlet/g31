//! Memory for the next result of the GPU.
//!
//! To get new memory and to give it back takes longer than many small jobs, so
//! that a program which moves its vertices in every frame would spend most of
//! its time on that.
use crate::{Buffer, Device, MemoryKind};
use std::sync::Mutex;

/// Buffers with results that nothing needs any more, the oldest first.
#[derive(Debug, Default)]
pub struct Spares(Mutex<Vec<Buffer>>);

impl Spares {
    const MOST: usize = 16;
    const MOST_BYTES: u64 = 8 << 20;

    fn list(&self) -> std::sync::MutexGuard<'_, Vec<Buffer>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Jobs can still read it.
    pub fn give(&self, buffer: Buffer) {
        let mut list = self.list();
        list.push(buffer);
        let mut bytes: u64 = list.iter().map(Buffer::size).sum();
        let mut old = 0;
        while list.len() - old > Self::MOST || bytes > Self::MOST_BYTES {
            bytes -= list[old].size();
            old += 1;
        }
        let old: Vec<_> = list.drain(..old).collect();
        // To give memory back takes a while.
        drop(list);
        drop(old);
    }

    /// A buffer with at least that many bytes, whatever is in them. No job, no
    /// draw and no mapping has it.
    pub fn take(&self, device: &Device, bytes: u32, kind: MemoryKind) -> Option<Buffer> {
        let most = bytes.max(device.info().page_size).saturating_mul(2);
        let mut list = self.list();
        let at = list.iter_mut().position(|b| {
            b.is_unshared() && b.private_batch_storage_at_least(device, bytes, most, kind)
        })?;
        Some(list.remove(at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_comes_back_once_nothing_has_it() {
        let device = crate::submit::faults::fixture();
        let mut handle = 0;
        let mut buffer = |bytes| {
            handle += 1;
            Buffer::batch_fixture(&device, handle, MemoryKind::Data, bytes)
        };
        let spares = Spares::default();
        let take = |bytes| spares.take(&device, bytes, MemoryKind::Data);
        assert!(take(4096).is_none());
        let first = buffer(4096);
        let (job, handle) = (first.clone(), first.handle());
        spares.give(first);
        assert!(take(4096).is_none(), "a job still has it");
        drop(job);
        assert!(take(4097).is_none(), "too small");
        let cached = spares.take(&device, 100, MemoryKind::Cached);
        assert!(cached.is_none(), "another kind of memory");
        assert_eq!(take(100).unwrap().handle(), handle);
        spares.give(buffer(1 << 20));
        assert!(take(4096).is_none(), "far too large");
        for _ in 0..40 {
            spares.give(buffer(1 << 19));
        }
        let bytes: u64 = spares.list().iter().map(Buffer::size).sum();
        assert_eq!((spares.list().len(), bytes), (16, 8 << 20));
    }
}
