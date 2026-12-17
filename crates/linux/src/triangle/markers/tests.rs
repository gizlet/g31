use super::*;
use crate::{
    Status,
    submit::faults::{fixture, test_fence},
};
use std::cell::RefCell;

#[test]
fn five_submissions_keep_their_predecessors_and_never_retry_partial_work() {
    let d = fixture();
    let [left, right, start, vertex, middle, fragment, end] =
        std::array::from_fn(|_| test_fence(&d, Status::Active));
    // Fence stand-ins remain active. Scheduling must never wait or
    // inspect the storage represented by any marker.
    let want = [
        ("clock", vec![left.id(), right.id()]),
        ("vertex", vec![start.id()]),
        ("clock", vec![vertex.id()]),
        ("fragment", vec![vertex.id(), middle.id()]),
        ("clock", vec![fragment.id()]),
    ];
    let all = [&start, &vertex, &middle, &fragment, &end];
    for reject in 0..=5 {
        let attempts = RefCell::new(Vec::new());
        let record = |name, deps: &[&Fence]| {
            let mut seen = attempts.borrow_mut();
            let index = seen.len();
            seen.push((name, deps.iter().map(|f| f.id()).collect::<Vec<_>>()));
            if index == reject {
                return Err(io::Error::from_raw_os_error(libc::ENOMEM));
            }
            Ok(all[index].clone())
        };
        let result = schedule(
            &[&left, &right],
            |deps| record("clock", deps),
            |f| f,
            |deps| record("vertex", deps),
            |deps| record("fragment", deps),
        );
        assert_eq!(attempts.into_inner(), want[..(reject + 1).min(want.len())]);
        if reject < 5 {
            assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::ENOMEM));
        } else {
            let ([a, b, c], [v, f]) = result.unwrap();
            assert_eq!([&a, &v, &b, &f, &c].map(Fence::id), all.map(Fence::id));
        }
    }
}

#[test]
fn every_id_and_every_terminal_status_are_required_before_reading() {
    let d = fixture();
    let ok: [_; 5] = std::array::from_fn(|_| test_fence(&d, Status::Success));
    let good = ok.each_ref();
    assert_eq!(completed(good).unwrap(), good.map(Fence::id));
    for i in 0..5 {
        let mut bad = good;
        bad[i] = good[(i + 1) % 5];
        assert!(completed(bad).is_err());
        for status in [Status::Active, Status::Failed(libc::EIO), Status::Unknown] {
            let fault = test_fence(&d, status);
            let mut fences = good;
            fences[i] = &fault;
            let e = completed(fences).unwrap_err();
            assert_eq!(
                e.kind() == io::ErrorKind::WouldBlock,
                status == Status::Active
            );
            if let Status::Failed(errno) = status {
                assert_eq!(e.raw_os_error(), Some(errno));
            }
        }
    }
}

#[test]
fn missing_clock_cannot_be_replaced_by_an_unmarked_draw() {
    let d = fixture();
    let dst = Buffer::retirement_fixture(&d);
    assert_eq!(
        d.draw_triangle_marked(super::super::INPUT, &dst, &[], None)
            .unwrap_err()
            .kind(),
        io::ErrorKind::Unsupported
    );
}

#[test]
fn concurrent_readers_publish_once_only_after_a_complete_validation() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let result = ResultSlot::default();
    let calls = AtomicUsize::new(0);
    let expected = TriangleTiming {
        submit_ids: [8, 11, 14, 17, 20],
        frequency_hz: 24_000_000,
        ticks: [7, 10, 16],
        delta_ticks: [3, 6],
        elapsed_ns: [125, 250],
    };
    assert!(
        result
            .read(|| Err(io::ErrorKind::WouldBlock.into()))
            .is_err()
    );
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let got = result.read(|| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(expected)
                });
                assert_eq!(got.unwrap(), expected);
            });
        }
    });
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(result.read(|| unreachable!()).unwrap(), expected);
}
