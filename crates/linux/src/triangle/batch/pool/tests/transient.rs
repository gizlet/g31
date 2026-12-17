//! Exercise the real retirement state machine on inert render files.
use super::*;

const LARGE: Lengths = Lengths {
    geometry: 501_184,
    heap: 48 << 20,
    separate_heap: true,
    ..NORMAL
};

#[test]
fn heap_drops_with_the_last_job_while_the_remaining_set_requires_both_successes() {
    for (vt, fs) in [
        (Status::Success, Status::Success),
        (Status::Failed(libc::EINVAL), Status::Success),
        (Status::Success, Status::Failed(libc::EINVAL)),
        (Status::Success, Status::Unknown),
    ] {
        let pool = BatchPool::with_transient_heaps();
        let d = fixture().with_batch_pool(&pool);
        let job = reserve(&d, 8, LARGE, PROGRAM);
        let heap = Arc::downgrade(&job.heap.0);
        let (ready, start) = batch_retirement(&d, &[&job.geometry, &job.code, &job.heap], vec![]);
        let (f, stop) = batch_retirement(&d, &pins(&job), vec![ready]);
        store(job, &f);
        assert!(pool.take(&d, LARGE, PROGRAM).is_none());
        assert!(heap.upgrade().is_some());
        start(vt);
        assert_eq!(f.status(), Status::Active);
        assert!(heap.upgrade().is_some());
        assert!(pool.take(&d, LARGE, PROGRAM).is_none());
        stop(fs);
        assert!(heap.upgrade().is_none());
        let accepted = pool.take(&d, LARGE, PROGRAM);
        assert_eq!(
            accepted.is_some(),
            vt == Status::Success && fs == Status::Success
        );
        if let Some(entry) = accepted {
            assert!(entry.heap.is_none());
            assert_eq!(d.0.buffers.lock().unwrap().len(), 3);
        }
        assert!(d.0.buffers.lock().unwrap().is_empty());
    }
}

#[test]
fn a_checked_out_trio_cannot_reappear_after_partial_initialization_or_submit() {
    let pool = BatchPool::with_transient_heaps();
    let d = fixture().with_batch_pool(&pool);
    retired(&d, reserve(&d, 8, LARGE, PROGRAM));
    assert!(pool.take(&fixture(), LARGE, PROGRAM).is_none());
    assert!(
        pool.take(
            &d,
            Lengths {
                heap: 34 << 20,
                ..LARGE
            },
            PROGRAM
        )
        .is_none()
    );
    assert!(pool.take(&d, LARGE, b"different executable").is_none());
    let job = reserve(&d, 16, LARGE, PROGRAM);
    assert!(job.cache.hit());
    assert_eq!(job.heap.handle(), 16);
    // JS1 accepted, JS0 rejected. No cache publication.
    let (_, retire) = batch_retirement(&d, &[&job.geometry, &job.code, &job.heap], vec![]);
    drop(job);
    assert_eq!(d.0.buffers.lock().unwrap().len(), 3);
    assert!(pool.take(&d, LARGE, PROGRAM).is_none());
    retire(Status::Success);
    assert!(d.0.buffers.lock().unwrap().is_empty());

    for i in 0..3 {
        let job = reserve(&d, 24, LARGE, PROGRAM);
        let input = pins(&job)[i];
        let weak = Arc::downgrade(&input.0);
        retired(&d, job);
        assert!(pool.take(&d, LARGE, PROGRAM).is_none());
        assert!(weak.upgrade().is_none());
    }
}

#[test]
fn only_pressure_can_retry_a_new_heap_and_only_before_encoding() {
    for (err, fail_retry) in [
        (libc::ENOMEM, false),
        (libc::ENOSPC, true),
        (libc::EIO, false),
    ] {
        let p = BatchPool::with_transient_heaps();
        let d = fixture().with_batch_pool(&p);
        retired(&d, reserve(&d, 8, LARGE, PROGRAM));
        retired(&d, reserve(&d, 16, NORMAL, b"other"));
        let mut calls = Vec::new();
        let result = checkout(&d, LARGE, PROGRAM, true, |bytes, kind| {
            calls.push((bytes, kind));
            if calls.len() == 1 {
                assert_eq!((bytes, kind), (LARGE.heap, MemoryKind::TilerHeap));
                return Err(io::Error::from_raw_os_error(err));
            }
            if calls.len() == 2 {
                assert!(d.0.buffers.lock().unwrap().is_empty());
                if fail_retry {
                    return Err(io::ErrorKind::OutOfMemory.into());
                }
            }
            Ok(Buffer::batch_fixture(
                &d,
                24 + calls.len() as u32,
                kind,
                bytes,
            ))
        });
        if err == libc::EIO {
            assert_eq!(calls.len(), 1);
            assert_eq!(result.err().unwrap().raw_os_error(), Some(err));
            assert!(p.take(&d, NORMAL, b"other").is_some());
        } else if fail_retry {
            assert_eq!(calls.len(), 2);
            assert_eq!(result.err().unwrap().kind(), io::ErrorKind::OutOfMemory);
        } else {
            let retry = result.unwrap();
            assert!(!retry.cache.hit());
            assert_eq!(calls.len(), 5);
            assert_eq!(retry.heap.size(), u64::from(LARGE.heap));
        }
        assert!(d.0.buffers.lock().unwrap().is_empty());
    }
}

#[test]
fn transient_heap_selection_does_not_extend_the_pool_budget_or_change_small_hits() {
    let pool = BatchPool::with_transient_heaps();
    let d = fixture().with_batch_pool(&pool);
    let small = reserve(&d, 8, NORMAL, PROGRAM);
    let all = ids(&small);
    retired(&d, small);
    let hot = reserve(&d, 16, NORMAL, PROGRAM);
    assert_eq!(ids(&hot), all);
    retired(&d, hot);
    let big = Lengths {
        geometry: 4 << 20,
        ..LARGE
    };
    retired(&d, reserve(&d, 24, big, b"one"));
    retired(&d, reserve(&d, 32, big, b"two"));
    let bytes = || {
        pool.slots
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .map(Entry::bytes)
            .sum::<u64>()
    };
    // Retain the earlier small set when a second large set would not fit.
    assert!(bytes() > 6 << 20 && bytes() <= LIMIT);
    assert_eq!(d.0.buffers.lock().unwrap().len(), 7);
    assert!(pool.take(&d, NORMAL, PROGRAM).is_some());
    assert_eq!(d.0.buffers.lock().unwrap().len(), 3);
    let oversized = reserve(
        &d,
        40,
        Lengths {
            geometry: 8 << 20,
            ..LARGE
        },
        PROGRAM,
    );
    assert!(oversized.cache.pool.is_none());
    retired(&d, oversized);
    assert!(pool.take(&d, big, b"one").is_none());
    assert!(pool.take(&d, big, b"two").is_some());
    assert_eq!(bytes(), 0);
}

#[test]
fn retained_heap_must_be_unique_successful_and_same_device() {
    for (v, f) in [
        (Status::Failed(libc::EINVAL), Status::Success),
        (Status::Success, Status::Unknown),
        (Status::Success, Status::Success),
    ] {
        let p = BatchPool::with_retained_heaps();
        let d = fixture().with_batch_pool(&p);
        let job = reserve(&d, 8, LARGE, PROGRAM);
        let expected = ids(&job);
        let (vt, first) = batch_retirement(&d, &[&job.geometry, &job.code, &job.heap], vec![]);
        let (js0, last) = batch_retirement(&d, &pins(&job), vec![vt]);
        store(job, &js0);
        assert!(p.take(&d, LARGE, PROGRAM).is_none());
        let new = reserve(&d, 16, LARGE, PROGRAM);
        assert!(!new.cache.hit());
        assert_ne!(ids(&new)[3], expected[3]);
        drop(new);
        first(v);
        assert!(p.take(&d, LARGE, PROGRAM).is_none());
        last(f);
        assert!(p.take(&fixture(), LARGE, PROGRAM).is_none());
        assert!(
            p.take(
                &d,
                Lengths {
                    heap: 34 << 20,
                    ..LARGE
                },
                PROGRAM
            )
            .is_none()
        );
        assert!(p.take(&d, LARGE, b"other").is_none());
        if v == Status::Success && f == Status::Success {
            let hot = checkout(&d, LARGE, PROGRAM, true, |_, _| {
                panic!("should reuse all four")
            })
            .unwrap();
            assert_eq!(ids(&hot), expected);
            let weak = Arc::downgrade(&hot.heap.0);
            retired(&d, hot);
            assert!(p.take(&d, LARGE, PROGRAM).is_none());
            assert!(weak.upgrade().is_none());
        } else {
            assert!(p.take(&d, LARGE, PROGRAM).is_none());
        }
        assert!(d.0.buffers.lock().unwrap().is_empty());
    }
}
#[test]
fn retained_heaps_are_fully_charged_and_pressure_evicts_only_cache_refs() {
    let p = BatchPool::with_retained_heaps();
    let d = fixture().with_batch_pool(&p);
    let a = reserve(&d, 8, LARGE, b"frame-A");
    let (f, end) = batch_retirement(&d, &pins(&a), vec![]);
    store(a, &f);
    retired(&d, reserve(&d, 16, LARGE, b"frame-B"));
    {
        let slots = p.slots.lock().unwrap();
        assert_eq!(
            slots.iter().flatten().map(Entry::heap_charge).sum::<u64>(),
            96 << 20
        );
        assert!(slots.iter().flatten().map(Entry::bytes).sum::<u64>() <= 8 << 20);
    }
    let mut calls = 0;
    let fail = checkout(&d, LARGE, b"frame-C", true, |_, _| {
        calls += 1;
        if calls == 2 {
            assert_eq!(d.0.buffers.lock().unwrap().len(), 4);
            assert_eq!(f.status(), Status::Active);
        }
        Err(io::Error::from_raw_os_error(libc::ENOSPC))
    });
    assert!(fail.is_err());
    assert_eq!(calls, 2);
    assert!(!p.purge());
    end(Status::Success);
    assert!(d.0.buffers.lock().unwrap().is_empty());
    let over = Lengths {
        heap: 50 << 20,
        ..LARGE
    };
    retired(&d, reserve(&d, 24, over, PROGRAM));
    let mut counter = 0;
    let job = checkout(&d, over, PROGRAM, true, |size, kind| {
        counter += 1;
        assert_eq!((size, kind), (over.heap, MemoryKind::TilerHeap));
        Ok(Buffer::batch_fixture(&d, 32, kind, size))
    })
    .unwrap();
    assert!(job.cache.hit());
    assert_eq!(counter, 1);
    assert_eq!(job.heap.size(), 50 << 20);
}
