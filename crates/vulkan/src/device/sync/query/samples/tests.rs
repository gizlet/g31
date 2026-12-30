use super::*;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

/// Zero stands for passes on their way.
struct Fake(AtomicU64);
impl Samples for Fake {
    fn read(&self) -> Execution<Option<u64>> {
        Ok(Some(self.0.load(SeqCst)).filter(|&n| n != 0))
    }
}

#[test]
fn a_result_stays_until_the_next_reset() {
    let counts = Counts::new(3).unwrap();
    let fake = Arc::new(Fake(AtomicU64::new(0)));
    let known = || counts.snapshot(0..3, false, || Ok(())).unwrap();
    counts.end(1, fake.clone());
    assert_eq!(known(), [None; 3]);
    fake.0.store(5, SeqCst);
    assert_eq!(known(), [None, Some(5), None]);
    // The counter has done its work.
    assert_eq!(Arc::strong_count(&fake), 1);
    fake.0.store(6, SeqCst);
    assert_eq!(known(), [None, Some(5), None]);
    counts.reset(0..2);
    assert_eq!(known(), [None; 3]);
    counts.end(1, fake.clone());
    assert_eq!(known(), [None, Some(6), None]);
}

#[test]
fn the_application_can_wait_for_a_query_that_has_not_begun() {
    let counts = Counts::new(1).unwrap();
    let fake = Arc::new(Fake(AtomicU64::new(0)));
    std::thread::scope(|scope| {
        let waits = scope.spawn(|| counts.snapshot(0..1, true, || Ok(())));
        std::thread::sleep(Duration::from_millis(2));
        counts.end(0, fake.clone());
        std::thread::sleep(Duration::from_millis(2));
        assert!(!waits.is_finished());
        fake.0.store(9, SeqCst);
        assert_eq!(waits.join().unwrap().unwrap(), [Some(9)]);
    });
    // It does not wait for a device that is lost.
    counts.reset(0..1);
    assert!(counts.snapshot(0..1, true, || Err(LOST)).is_err());
}
