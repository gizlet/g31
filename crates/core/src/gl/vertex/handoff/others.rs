//! Order between contexts that share images.
//!
//! The kernel runs jobs that use the same buffer in the order in which they
//! were submitted. A pass that still waits in the queue of a worker could be
//! overtaken by a pass of another context, though. Passes of contexts with
//! shared objects are therefore listed here until they have reached the
//! kernel. A context that uses the same images waits for that, not for the
//! GPU. Its own passes are chained to each other and need none of this.
use super::*;
use std::sync::{
    Weak,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

/// Longer than any submission takes, so only a stuck worker reaches this.
const LIMIT: Duration = Duration::from_secs(1);

/// Tells contexts apart, also after one of them is gone.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gl) struct Owner(u64);
impl Owner {
    pub(in crate::gl) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

struct Entry {
    owner: Owner,
    pass: Weak<WorkerSlot>,
    reads: SmallIds,
    writes: SmallIds,
}
impl Entry {
    fn conflicts(&self, reads: &[u64], writes: &[u64]) -> bool {
        let shared = |a: &[u64], b: &[u64]| a.iter().any(|id| b.contains(id));
        shared(&self.writes, reads) || shared(&self.writes, writes) || shared(&self.reads, writes)
    }
}

struct Waiting {
    /// The length of the list, so that most programs never take the lock.
    len: AtomicUsize,
    list: Mutex<Vec<Entry>>,
}
static WAITING: Waiting = Waiting::new();

impl Waiting {
    const fn new() -> Self {
        Self {
            len: AtomicUsize::new(0),
            list: Mutex::new(Vec::new()),
        }
    }
    /// Change the list, without the passes that need no entry any more.
    fn update<T>(&self, change: impl FnOnce(&mut Vec<Entry>) -> T) -> T {
        let mut list = lock(&self.list);
        list.retain(|e| e.pass.upgrade().is_some_and(|pass| pass.is_building()));
        let result = change(&mut list);
        self.len.store(list.len(), Ordering::Release);
        result
    }
    fn add(&self, owner: Owner, pass: &Arc<WorkerSlot>, reads: SmallIds, writes: SmallIds) {
        self.update(|list| {
            list.push(Entry {
                owner,
                pass: Arc::downgrade(pass),
                reads,
                writes,
            });
        });
    }
    fn conflicts(
        &self,
        owner: Option<Owner>,
        reads: &[u64],
        writes: &[u64],
    ) -> Vec<Arc<WorkerSlot>> {
        self.update(|list| {
            list.iter()
                .filter(|e| Some(e.owner) != owner && e.conflicts(reads, writes))
                .filter_map(|e| e.pass.upgrade())
                .collect()
        })
    }
}

/// Whether any pass is listed.
#[inline]
pub(in crate::gl) fn listed() -> bool {
    WAITING.len.load(Ordering::Acquire) != 0
}

/// Before `owner` submits a job with these images: wait until the passes of
/// other contexts that it must not overtake have been submitted. A caller
/// that has none of its own in flight need not name itself.
pub(in crate::gl) fn settle(owner: Option<Owner>, reads: &[u64], writes: &[u64]) {
    if listed() {
        for pass in WAITING.conflicts(owner, reads, writes) {
            let _ = pass.wait_submitted_timeout(LIMIT);
        }
    }
}

/// List a pass that a worker is about to submit.
pub(super) fn list(c: &Binding, pass: &Arc<WorkerSlot>, reads: &[u64], writes: SmallIds) {
    // The context and its session hold one reference each.
    if Arc::strong_count(&c.objects) > 2 {
        let mut ids = SmallIds::new();
        ids.extend_from_slice(reads);
        WAITING.add(c.owner, pass, ids, writes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(list: &[u64]) -> SmallIds {
        let mut ids = SmallIds::new();
        ids.extend_from_slice(list);
        ids
    }

    #[test]
    fn only_conflicting_passes_of_other_contexts_are_waited_for() {
        let waiting = Waiting::new();
        let [a, b] = [Owner::new(), Owner::new()];
        assert!(a != b);
        let pass = WorkerSlot::new();
        waiting.add(a, &pass, ids(&[1, 2]), ids(&[3]));
        let found = |owner, reads: &[u64], writes: &[u64]| {
            waiting.conflicts(Some(owner), reads, writes).len()
        };
        assert_eq!(found(b, &[3], &[]), 1, "reads what the pass draws");
        assert_eq!(found(b, &[], &[3]), 1, "draws to the same image");
        assert_eq!(found(b, &[], &[2]), 1, "draws what the pass reads");
        assert_eq!(found(b, &[1, 2], &[4]), 0, "two readers");
        assert_eq!(found(a, &[3], &[1, 3]), 0, "its own pass");
        assert_eq!(waiting.conflicts(None, &[3], &[]).len(), 1);
    }

    #[test]
    fn a_pass_leaves_the_list_when_it_is_submitted_or_gone() {
        let waiting = Waiting::new();
        let [a, b] = [Owner::new(), Owner::new()];
        let [failed, dropped] = [WorkerSlot::new(), WorkerSlot::new()];
        waiting.add(a, &failed, ids(&[]), ids(&[1]));
        waiting.add(a, &dropped, ids(&[]), ids(&[1]));
        assert_eq!(waiting.len.load(Ordering::Acquire), 2);
        failed.finish(WorkerState::Failed);
        assert_eq!(waiting.conflicts(Some(b), &[1], &[]).len(), 1);
        drop(dropped);
        assert!(waiting.conflicts(Some(b), &[1], &[]).is_empty());
        assert_eq!(waiting.len.load(Ordering::Acquire), 0);
    }
}
