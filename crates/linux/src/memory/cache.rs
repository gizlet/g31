//! Buffer objects that nobody uses any more, for the next ones of their size.
//!
//! To make one the kernel clears its memory and changes the page tables of the
//! GPU, and to free it the other way round. On an RK3326 each of them can take
//! a millisecond while the GPU draws. Programs that make textures or change
//! them in every frame need many of the same size.
use super::Mapping;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

/// Larger ones are rare, and take long to fill anyway.
pub(super) const MAX_SIZE: u32 = 4 << 20;
const MAX_BYTES: usize = 32 << 20;
const MAX_COUNT: usize = 1024;
/// What has waited longer goes when the next one comes.
const MAX_AGE: Duration = Duration::from_secs(2);

/// Memory that the GPU can reach and nobody refers to.
#[derive(Debug)]
pub(super) struct Idle {
    pub handle: u32,
    pub size: u32,
    pub va: u64,
    pub map: Option<Mapping>,
}

#[derive(Debug, Default)]
pub(crate) struct Cache {
    /// The oldest first.
    list: VecDeque<(Instant, Idle)>,
    bytes: usize,
}

impl Cache {
    /// The last one of that size, whose memory is the most likely to be in
    /// the caches of the CPU.
    pub(super) fn take(&mut self, size: u32) -> Option<Idle> {
        let at = self.list.iter().rposition(|(_, idle)| idle.size == size)?;
        let (_, idle) = self.list.remove(at)?;
        self.bytes -= size as usize;
        Some(idle)
    }

    /// Keeps one and returns those that have to go.
    #[must_use]
    pub(super) fn put(&mut self, idle: Idle, now: Instant) -> Vec<Idle> {
        self.bytes += idle.size as usize;
        self.list.push_back((now, idle));
        let mut gone = Vec::new();
        while let Some((since, oldest)) = self.list.front()
            && (self.bytes > MAX_BYTES
                || self.list.len() > MAX_COUNT
                || now.duration_since(*since) > MAX_AGE)
        {
            self.bytes -= oldest.size as usize;
            gone.extend(self.list.pop_front().map(|(_, idle)| idle));
        }
        gone
    }

    pub(super) fn empty(&mut self) -> Vec<Idle> {
        self.bytes = 0;
        self.list.drain(..).map(|(_, idle)| idle).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle(handle: u32, size: u32) -> Idle {
        Idle {
            handle,
            size,
            va: 0,
            map: None,
        }
    }

    #[test]
    fn the_last_one_of_a_size_comes_back_first() {
        let mut cache = Cache::default();
        let now = Instant::now();
        for (handle, size) in [(1, 4096), (2, 8192), (3, 4096), (4, 8192)] {
            assert!(cache.put(idle(handle, size), now).is_empty());
        }
        let mut take = |size| cache.take(size).map(|i| i.handle);
        assert_eq!(
            [take(4096), take(4096), take(4096)],
            [Some(3), Some(1), None]
        );
        assert_eq!(
            [take(8192), take(8192), take(8192)],
            [Some(4), Some(2), None]
        );
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn old_and_too_many_ones_go() {
        let mut cache = Cache::default();
        let start = Instant::now();
        for handle in 0..8 {
            assert!(cache.put(idle(handle, MAX_SIZE), start).is_empty());
        }
        let gone = cache.put(idle(8, 4096), start);
        assert_eq!(gone.iter().map(|i| i.handle).collect::<Vec<_>>(), [0]);
        let gone = cache.put(idle(9, 4096), start + MAX_AGE);
        assert!(gone.is_empty());
        let gone = cache.put(idle(10, 4096), start + MAX_AGE + Duration::from_millis(1));
        assert_eq!(gone.len(), 8);
        assert_eq!(cache.bytes, 2 * 4096);
        for handle in 0..2 * MAX_COUNT as u32 {
            let _ = cache.put(idle(handle, 4096), start + MAX_AGE);
        }
        assert_eq!(cache.list.len(), MAX_COUNT);
        assert_eq!(cache.empty().len(), MAX_COUNT);
        assert!(cache.take(4096).is_none());
    }
}
