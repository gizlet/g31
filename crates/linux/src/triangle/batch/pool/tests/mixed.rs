//! Use actual pool selection and fence retirement. All submissions in a
//! group remain active until both sets have been published.
use super::*;

const A: Lengths = Lengths {
    geometry: 10 * GEOMETRY_BYTES as u32,
    ordered: true,
    ..NORMAL
};
const B: Lengths = Lengths {
    geometry: 2816,
    ..NORMAL
};
const C: Lengths = Lengths {
    geometry: 6 * GEOMETRY_BYTES as u32,
    ..A
};

fn replay(mixed: bool, groups: &[&[Lengths]], rounds: usize) -> Vec<bool> {
    let pool = if mixed {
        BatchPool::new().with_mixed_retention()
    } else {
        BatchPool::new()
    };
    let d = fixture().with_batch_pool(&pool);
    let mut hits = Vec::new();
    let mut next = 8;
    for batch in groups.iter().cycle().take(rounds * groups.len()) {
        let mut pending = Vec::new();
        for &sizes in *batch {
            let job = reserve(&d, next, sizes, PROGRAM);
            if !job.cache.hit() {
                next += 4;
            }
            hits.push(job.cache.hit());
            let bo = job.geometry.mapping();
            let (f, done) = batch_retirement(&d, &pins(&job), vec![]);
            store(job, &f);
            assert!(pending.iter().all(|(old, _, _)| *old != bo));
            pending.push((bo, f, done));
            let slots = pool.slots.lock().unwrap();
            assert!(slots.iter().flatten().map(Entry::bytes).sum::<u64>() <= LIMIT);
            assert!(slots.iter().flatten().map(Entry::heap_charge).sum::<u64>() <= LARGE_LIMIT);
        }
        for (_, f, done) in pending {
            assert_eq!(f.status(), Status::Active);
            done(Status::Success);
            assert_eq!(f.status(), Status::Success);
        }
    }
    hits
}

#[test]
fn a_short_burst_does_not_displace_both_other_slots() {
    let aa = &[A, A][..];
    let bb = &[B, B][..];
    for batches in [[aa, bb], [bb, aa]] {
        assert_eq!(replay(false, &batches, 7), [false; 28]);
        let hits = replay(true, &batches, 7);
        assert_eq!(&hits[..4], &[false; 4]);
        assert_eq!(&hits[4..], [true, false].repeat(12));
    }
    for batches in [[aa, &[B][..]], [bb, &[A][..]]] {
        let hits = replay(true, &batches, 7);
        assert_eq!(&hits[..3], &[false; 3]);
        assert_eq!(&hits[3..], [true, false, true].repeat(6));
        assert_eq!(
            &replay(false, &batches, 7)[3..],
            [true, false, false].repeat(6)
        );
    }
    // Two ordered shapes are distinct keys. A different-length job
    // can compete for a slot but cannot borrow a peer's storage.
    let unequal = [aa, &[C, B][..]];
    assert_eq!(replay(true, &unequal, 7), [false; 28]);
    assert_eq!(replay(false, &unequal, 7), [false; 28]);
    let reversed = [bb, &[C, A][..]];
    let hits = replay(true, &reversed, 7);
    assert_eq!(&hits[..4], &[false; 4]);
    assert_eq!(&hits[4..], [true, false, false, false].repeat(6));
}

#[test]
fn one_layout_cannot_permanently_occupy_a_slot_in_another_layouts_workload() {
    for batch in [[A, A], [B, B], [A, B], [B, A]] {
        let hits = replay(true, &[&batch], 8);
        assert_eq!(hits, replay(false, &[&batch], 8));
        assert_eq!(&hits[2..], &[true; 14]);
    }
    for (one, pair) in [([A], [B, B]), ([B], [A, A])] {
        let mut groups = vec![one.as_slice()];
        groups.extend([pair.as_slice(); 8]);
        let hits = replay(true, &groups, 1);
        assert_eq!(&hits[..5], &[false, false, false, true, false]);
        assert_eq!(&hits[5..], &[true; 12]);
    }
}

#[test]
fn retained_competitor_still_requires_exact_retired_exclusive_bo_identity() {
    let pool = BatchPool::new().with_mixed_retention();
    let d = fixture().with_batch_pool(&pool);
    for status in [
        Status::Success,
        Status::Unknown,
        Status::Failed(libc::ECANCELED),
    ] {
        pool.purge();
        let job = reserve(&d, 8, A, PROGRAM);
        let old = ids(&job);
        let (f, done) = batch_retirement(&d, &pins(&job), vec![]);
        store(job, &f);
        let first = reserve(&d, 16, B, PROGRAM);
        let second = reserve(&d, 24, B, PROGRAM);
        retired(&d, first);
        retired(&d, second);
        assert!(pool.take(&d, A, PROGRAM).is_none());
        assert!(pool.take(&d, C, PROGRAM).is_none());
        assert!(pool.take(&d, A, b"other").is_none());
        done(status);
        let next = reserve(&d, 32, A, PROGRAM);
        assert_eq!(next.cache.hit(), status == Status::Success);
        assert_eq!(ids(&next) == old, status == Status::Success);
        assert!(pool.take(&d, A, PROGRAM).is_none());
    }
    pool.purge();
    let held = reserve(&d, 8, A, PROGRAM);
    let copy = held.geometry.clone();
    let a = reserve(&d, 16, B, PROGRAM);
    let b = reserve(&d, 24, B, PROGRAM);
    retired(&d, held);
    retired(&d, a);
    retired(&d, b);
    assert!(pool.take(&d, A, PROGRAM).is_none());
    drop(copy);
    assert!(pool.take(&d, A, PROGRAM).is_none());
}

#[test]
fn another_render_file_or_an_over_budget_competitor_cannot_evict_a_fitting_peer() {
    for foreign in [true, false] {
        let pool = BatchPool::new().with_mixed_retention();
        let d = fixture().with_batch_pool(&pool);
        let other = fixture().with_batch_pool(&pool);
        let old = if foreign { &other } else { &d };
        let old_shape = if foreign {
            A
        } else {
            Lengths {
                geometry: 3 << 20,
                ..A
            }
        };
        let large = Lengths {
            geometry: 2 << 20,
            ..B
        };
        let newest = reserve(&d, 24, large, PROGRAM);
        let second = reserve(&d, 16, B, PROGRAM);
        retired(old, reserve(old, 8, old_shape, PROGRAM));
        retired(&d, second);
        retired(&d, newest);
        assert!(pool.take(old, old_shape, PROGRAM).is_none());
        assert_eq!(pool.take(&d, B, PROGRAM).unwrap().geometry.handle(), 16);
        assert_eq!(pool.take(&d, large, PROGRAM).unwrap().geometry.handle(), 24);
    }
}

#[test]
fn a_single_cold_insertion_does_not_evict_both_established_peers() {
    for (one, pair) in [([A], [B, B]), ([B], [A, A])] {
        let mut groups = vec![pair.as_slice(); 8];
        groups.push(one.as_slice());
        let hits = replay(true, &groups, 4);
        assert_eq!(hits, replay(false, &groups, 4));
        let (runs, tail) = hits.as_chunks::<17>();
        assert!(tail.is_empty());
        assert_eq!(runs.len(), 4);
        for run in &runs[1..] {
            assert!(run[0] && !run[1]);
            assert!(run[2..16].iter().all(|&hit| hit));
            assert!(!run[16]);
        }
    }
}
