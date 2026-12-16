use super::*;
use Action::{Copy, Reset, Write};

fn visible(s: &Storage) -> Vec<Option<u64>> {
    s.snapshot(0..2, false, || Ok(())).unwrap()
}

#[test]
fn queued_generations_do_not_leak_through_a_pending_reset_or_copy() {
    let state = Storage::new(2).unwrap();
    assert!(matches!(
        state.reserve(0..1, Write),
        Err(Error::InvalidSync)
    ));
    assert!(matches!(state.reserve(0..1, Copy), Err(Error::InvalidSync)));
    state.reset(0..2).unwrap();
    state
        .reserve(0..1, Write)
        .unwrap()
        .complete(Some(5))
        .unwrap();
    let mut read = state.reserve(0..1, Copy).unwrap();
    let mut reset = state.reserve(0..2, Reset).unwrap();
    let mut first = state.reserve(0..1, Write).unwrap();
    let mut second = state.reserve(1..2, Write).unwrap();
    let mut after = state.reserve(0..1, Copy).unwrap();
    assert_eq!(state.reset(0..2), Err(INVALID));
    assert_eq!(after.copy_value(), Err(Error::DeviceLost));
    assert_eq!(visible(&state), [Some(5), None]);
    assert_eq!(read.copy_value().unwrap(), 5);
    read.complete(None).unwrap();
    assert_eq!(visible(&state), [Some(5), None]);
    reset.complete(None).unwrap();
    assert_eq!(visible(&state), [None, None]);
    first.complete(Some(0)).unwrap();
    assert_eq!(visible(&state), [Some(0), None]);
    second.complete(Some(u64::MAX)).unwrap();
    assert_eq!(after.copy_value().unwrap(), 0);
    state.reset(1..2).unwrap();
    assert_eq!(state.reset(0..1), Err(INVALID));
    after.complete(None).unwrap();
    state.reset(0..1).unwrap();
    assert_eq!(visible(&state), [None, None]);
}

#[test]
fn all_short_sequences_follow_the_reset_write_copy_state_machine() {
    for path in 0..3usize.pow(7) {
        let s = Storage::new(2).unwrap();
        let mut actions = path;
        let mut ready = false;
        let mut initialized = false;
        let mut steps = Vec::new();
        for _ in 0..7 {
            let action = [Reset, Write, Copy][actions % 3];
            actions /= 3;
            let ok = match action {
                Reset => true,
                Write => initialized && !ready,
                Copy => ready,
            };
            let result = s.reserve(0..1, action);
            assert_eq!(result.is_ok(), ok, "path {path}");
            if let Ok(item) = result {
                ready = action != Reset;
                initialized = true;
                steps.push((item, action));
            }
            assert_eq!(visible(&s), [None, None]);
        }
        let mut value = None;
        for (i, (mut reservation, action)) in steps.into_iter().enumerate() {
            match action {
                Reset => value = None,
                Write => value = Some(i as u64),
                Copy => assert_eq!(Some(reservation.copy_value().unwrap()), value),
            }
            reservation
                .complete((action == Write).then_some(i as u64))
                .unwrap();
            assert_eq!(visible(&s), [value, None]);
            assert!(reservation.complete(None).is_err());
        }
        assert_eq!(s.state.lock().unwrap().reserved, 0);
    }
}

#[test]
fn cancellation_and_overflow_never_publish_a_partial_generation() {
    let s = Storage::new(2).unwrap();
    s.reset(0..2).unwrap();
    for i in 0..2 {
        s.reserve(i..i + 1, Write)
            .unwrap()
            .complete(Some(42))
            .unwrap();
    }
    let read = s.reserve(1..2, Copy).unwrap();
    let mut both = s.reserve(0..2, Reset).unwrap();
    let mut next = s.reserve(0..1, Write).unwrap();
    drop(read);
    assert_eq!(both.complete(None), Err(Error::DeviceLost));
    drop(both);
    assert_eq!(next.complete(Some(0)), Err(Error::DeviceLost));
    drop(next);
    assert_eq!(visible(&s), [Some(42); 2]);
    s.state.lock().unwrap().serial = u64::MAX;
    assert_eq!(s.reset(0..2), Err(OOM));
    assert!(matches!(s.reserve(0..2, Reset), Err(Error::OutOfMemory)));
    assert_eq!(s.state.lock().unwrap().reserved, 0);
    assert_eq!(visible(&s), [Some(42); 2]);
}

#[test]
fn reservation_budget_is_reusable_after_rejected_oversubscription() {
    let s = Storage::new(queue::MAX_OPS).unwrap();
    let all = s.reserve(0..queue::MAX_OPS, Reset).unwrap();
    assert!(matches!(s.reserve(0..1, Write), Err(Error::BudgetExceeded)));
    drop(all);
    assert_eq!(s.state.lock().unwrap().reserved, 0);
    assert!(matches!(s.reserve(0..1, Write), Err(Error::InvalidSync)));
    s.reset(0..1).unwrap();
    assert!(s.reserve(0..1, Write).is_ok());
}
