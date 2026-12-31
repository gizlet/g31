//! Private UnixStream render files. The only injected parts are allocation,
//! submit acceptance and the kernel's observed sync_file status.
use super::*;
use crate::submit::faults::{batch_retirement, fixture, test_fence};
use std::sync::{Barrier, atomic::Ordering};

const NORMAL: Lengths = Lengths {
    geometry: 2 * GEOMETRY_BYTES as u32,
    fragment: CLEAR_BYTES as u32,
    heap: HEAP_BYTES,
    separate_heap: false,
    ordered: false,
};
const PROGRAM: &[u8] = b"shader with embedded\0bytes";
fn reserve<'a>(d: &'a Device, base: u32, sizes: Lengths, code: &[u8]) -> Scratch<'a> {
    let mut handle = base;
    checkout(d, sizes, code, true, |bytes, kind| {
        let b = Buffer::batch_fixture(d, handle, kind, bytes);
        handle += 1;
        Ok(b)
    })
    .unwrap()
}
fn pins<'a>(job: &'a Scratch<'_>) -> [&'a Buffer; 4] {
    [&job.geometry, &job.fragment, &job.code, &job.heap]
}
fn store(job: Scratch<'_>, f: &Fence) {
    job.cache
        .publish(&job.geometry, &job.fragment, job.code, job.heap, f);
}
fn ids(job: &Scratch<'_>) -> [Mapping; 4] {
    pins(job).map(Buffer::mapping)
}
fn retired(d: &Device, job: Scratch<'_>) {
    store(job, &test_fence(d, Status::Success));
}

#[test]
fn reuse_requires_exact_executable_bytes_sizes_device_and_context() {
    let original = fixture();
    let p = BatchPool::new();
    let d = original.with_batch_pool(&p);
    let cold = reserve(&d, 8, NORMAL, PROGRAM);
    assert!(!cold.cache.hit());
    let expected = ids(&cold);
    retired(&d, cold);
    assert!(original.1.pool.is_none());
    assert!(BatchPool::new().take(&d, NORMAL, PROGRAM).is_none());
    assert!(p.take(&fixture(), NORMAL, PROGRAM).is_none());
    let mut changed = PROGRAM.to_vec();
    *changed.last_mut().unwrap() ^= 1;
    for (sizes, source) in [
        (NORMAL, changed.as_slice()),
        (
            Lengths {
                heap: 2 * HEAP_BYTES,
                ..NORMAL
            },
            PROGRAM,
        ),
        (NORMAL, &PROGRAM[..PROGRAM.len() - 1]),
        (
            Lengths {
                geometry: NORMAL.geometry - 4,
                ..NORMAL
            },
            PROGRAM,
        ),
        (
            Lengths {
                fragment: NORMAL.fragment + 64,
                ..NORMAL
            },
            PROGRAM,
        ),
    ] {
        assert!(p.take(&d, sizes, source).is_none());
    }
    for _ in 0..3 {
        let reused = checkout(&d, NORMAL, PROGRAM, true, |_, _| {
            panic!("allocating on hit")
        })
        .unwrap();
        assert!(reused.cache.hit());
        assert_eq!(ids(&reused), expected);
        retired(&d, reused);
    }
    let active = reserve(&d, 16, NORMAL, PROGRAM);
    drop(active); // e.g. an interrupted encode or failed private upload.
    assert!(p.take(&d, NORMAL, PROGRAM).is_none());
    assert!(d.0.buffers.lock().unwrap().is_empty());
}

#[test]
fn older_ready_frame_survives_newer_in_flight_and_the_reverse() {
    for newest_busy in [true, false] {
        let p = BatchPool::new();
        let d = fixture().with_batch_pool(&p);
        let ready = reserve(&d, 8, NORMAL, PROGRAM);
        let busy = reserve(&d, 16, NORMAL, PROGRAM);
        let expected = ids(&busy);
        let (f, complete) = batch_retirement(&d, &pins(&busy), vec![]);
        if newest_busy {
            retired(&d, ready);
            store(busy, &f);
        } else {
            store(busy, &f);
            retired(&d, ready);
        }
        assert_eq!(p.take(&d, NORMAL, PROGRAM).unwrap().geometry.handle(), 8);
        assert!(p.take(&d, NORMAL, PROGRAM).is_none());
        assert_eq!(f.status(), Status::Active);
        complete(Status::Success);
        let next = reserve(&d, 24, NORMAL, PROGRAM);
        assert_eq!(ids(&next), expected);
        assert!(next.cache.hit());
    }
}

#[test]
fn partition_storage_waits_for_the_last_job_and_every_predecessor() {
    // The program, geometry and heap stay pinned across all 15 JS0 jobs.
    let bands = Lengths {
        fragment: 15 * (CLEAR_BYTES as u32 + 64),
        ..NORMAL
    };
    for failed in [None, Some(0), Some(7), Some(14)] {
        let pool = BatchPool::default();
        let d = fixture().with_batch_pool(&pool);
        let batch = reserve(&d, 8, bands, PROGRAM);
        let expected = ids(&batch);
        let mut tail = test_fence(&d, Status::Success);
        let mut completions = Vec::new();
        for _ in 0..15 {
            let (next, complete) = batch_retirement(&d, &pins(&batch), vec![tail]);
            completions.push(complete);
            tail = next;
        }
        store(batch, &tail);
        for (i, complete) in completions.into_iter().enumerate() {
            assert!(pool.take(&d, bands, PROGRAM).is_none());
            complete(if failed == Some(i) && i == 7 {
                Status::Failed(libc::EIO)
            } else if failed == Some(i) {
                Status::Failed(libc::ENOMEM)
            } else {
                Status::Success
            });
        }
        assert!(pool.take(&d, NORMAL, PROGRAM).is_none());
        assert_eq!(tail.status() == Status::Success, failed.is_none());
        assert_eq!(d.is_lost(), failed == Some(7));
        if d.is_lost() {
            assert!(pool.take(&d, bands, PROGRAM).is_none());
            assert!(d.0.buffers.lock().unwrap().is_empty());
        } else {
            let next = reserve(&d, 16, bands, PROGRAM);
            assert_eq!(next.cache.hit(), failed.is_none());
            assert_eq!(ids(&next) == expected, failed.is_none());
        }
    }
}

#[test]
fn failed_dependency_ambiguous_completion_and_lost_files_never_recycle() {
    for (parent, status) in [
        (Status::Success, Status::Failed(libc::EINVAL)),
        (Status::Failed(libc::ENOMEM), Status::Success),
        (Status::Success, Status::Unknown),
    ] {
        let p = BatchPool::default();
        let d = fixture().with_batch_pool(&p);
        let job = reserve(&d, 8, NORMAL, PROGRAM);
        let (f, finish) = batch_retirement(&d, &pins(&job), vec![test_fence(&d, parent)]);
        store(job, &f);
        finish(status);
        assert_ne!(f.status(), Status::Success);
        assert!(p.take(&d, NORMAL, PROGRAM).is_none());
        assert!(d.0.buffers.lock().unwrap().is_empty());
    }
    let p = BatchPool::new();
    let d = fixture().with_batch_pool(&p);
    retired(&d, reserve(&d, 8, NORMAL, PROGRAM));
    d.0.lost.store(true, Ordering::Release);
    let err = checkout(&d, NORMAL, PROGRAM, true, |_, _| {
        panic!("allocation after loss")
    })
    .err()
    .unwrap();
    assert_eq!(err.raw_os_error(), Some(libc::ENODEV));
    assert!(d.0.buffers.lock().unwrap().is_empty());
}

#[test]
fn private_ownership_requires_all_strong_weak_and_image_pins_to_leave() {
    for i in 0..4 {
        let p = BatchPool::default();
        let d = fixture().with_batch_pool(&p);
        let job = reserve(&d, 8, NORMAL, PROGRAM);
        let caller = pins(&job)[i].clone();
        retired(&d, job);
        assert!(p.take(&d, NORMAL, PROGRAM).is_none());
        let mut caller = caller;
        assert_eq!(d.0.buffers.lock().unwrap().len(), 1);
        let kind = [
            MemoryKind::Data,
            MemoryKind::Data,
            MemoryKind::Code,
            MemoryKind::TilerHeap,
        ][i];
        let len = caller.size() as u32;
        let weak = Arc::downgrade(&caller.0);
        assert!(!caller.private_batch_storage(&d, len, kind));
        assert!(Arc::ptr_eq(&weak.upgrade().unwrap(), &caller.0));
        drop(weak);
        let pin = caller.image_read().unwrap();
        assert!(!caller.private_batch_storage(&d, len, kind));
        drop(pin);
        assert!(caller.private_batch_storage(&d, len, kind));
        drop(caller.begin_image_write(None).unwrap());
        assert!(!caller.private_batch_storage(&d, len, kind));
        assert!(
            d.0.buffers
                .lock()
                .unwrap()
                .get(&caller.handle())
                .unwrap()
                .upgrade()
                .is_some()
        );
    }
}

#[test]
fn clearing_or_dropping_pool_does_not_release_an_unfinished_submit() {
    let p = BatchPool::new();
    let d = fixture().with_batch_pool(&p);
    let file = Arc::downgrade(&d.0);
    // JS1 was accepted but JS0 was not. Never call publish for this job.
    let first = reserve(&d, 8, NORMAL, PROGRAM);
    let vertex = [&first.geometry, &first.code, &first.heap];
    let (f, finish) = batch_retirement(&d, &vertex, vec![]);
    drop(first);
    assert!(p.take(&d, NORMAL, PROGRAM).is_none());
    assert_eq!(d.0.buffers.lock().unwrap().len(), 3);
    finish(Status::Success);
    drop(f);
    assert!(d.0.buffers.lock().unwrap().is_empty());

    let job = reserve(&d, 16, NORMAL, PROGRAM);
    let (f, finish) = batch_retirement(&d, &pins(&job), vec![]);
    store(job, &f);
    drop(f);
    drop(d);
    drop(p);
    assert_eq!(file.upgrade().unwrap().buffers.lock().unwrap().len(), 4);
    finish(Status::Success);
    assert!(file.upgrade().is_none());
}

#[test]
fn bounded_eviction_and_allocation_failure_do_not_replay_a_submit() {
    let p = BatchPool::new();
    let d = fixture().with_batch_pool(&p);
    for n in 0..3 {
        retired(&d, reserve(&d, 8 + 4 * n, NORMAL, &[n as u8]));
    }
    assert_eq!(d.0.buffers.lock().unwrap().len(), 8);
    assert!(p.take(&d, NORMAL, &[0]).is_none());
    let large = Lengths {
        geometry: 5 << 20,
        ..NORMAL
    };
    retired(&d, reserve(&d, 20, large, PROGRAM));
    assert_eq!(d.0.buffers.lock().unwrap().len(), 4);
    let oversized = reserve(
        &d,
        24,
        Lengths {
            geometry: 7 << 20,
            ..NORMAL
        },
        PROGRAM,
    );
    assert!(oversized.cache.pool.is_none());
    retired(&d, oversized);
    assert_eq!(d.0.buffers.lock().unwrap().len(), 4);
    let mut calls = 0;
    let job = checkout(&d, NORMAL, PROGRAM, true, |bytes, kind| {
        calls += 1;
        if calls == 3 {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        if calls == 4 {
            assert!(d.0.buffers.lock().unwrap().is_empty());
        }
        Ok(Buffer::batch_fixture(&d, 32 + calls, kind, bytes))
    })
    .unwrap();
    assert_eq!(calls, 7);
    assert!(!job.cache.hit());
    retired(&d, job);
    let mut failed = 0;
    assert!(
        checkout(&d, NORMAL, b"changed", true, |_, _| {
            failed += 1;
            Err(io::Error::from_raw_os_error(libc::EIO))
        })
        .is_err()
    );
    assert_eq!(failed, 1);
    assert!(p.purge());
}

#[test]
fn only_one_concurrent_view_can_consume_a_completed_set() {
    let p = BatchPool::new();
    let d = fixture().with_batch_pool(&p);
    retired(&d, reserve(&d, 8, NORMAL, PROGRAM));
    let go = Barrier::new(4);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    go.wait();
                    p.take(&d, NORMAL, PROGRAM).is_some()
                })
            })
            .collect();
        let hits = workers
            .into_iter()
            .map(|w| w.join().unwrap())
            .filter(|v| *v)
            .count();
        assert_eq!(hits, 1);
    });
}
#[test]
fn disabled_or_segmented_paths_do_not_consume_or_refill_the_pool() {
    let base = fixture();
    let p = BatchPool::new();
    let d = base.with_batch_pool(&p);
    let program = crate::triangle::sampled::program().unwrap();
    let draws = crate::triangle::sampled::quad(&program);
    let mut plan = Plan::new(&draws).unwrap();
    let f = test_fence(&d, Status::Success);
    assert!(!eligible(&plan, false, &[], false));
    let lists = |trace| packed::Lists {
        trace,
        scissored: false,
        blocks: vec![],
        data: vec![],
        shared: None,
        external_meshes: Vec::new(),
        inline_meshes: Vec::new(),
    };
    let (markers, ordinary) = (lists(true), lists(false));
    plan.packed = Some(&markers);
    assert!(!eligible(&plan, false, &[], false));
    plan.packed = Some(&ordinary);
    assert!(eligible(&plan, false, &[], false));
    assert!(!eligible(&plan, false, &[&f], false));
    assert!(!eligible(&plan, true, &[], false));
    plan.mode = SampleMode::Resolve4;
    assert!(!eligible(&plan, false, &[], false));
    plan.mode = SampleMode::Single;
    plan.suballocated = true;
    assert!(!eligible(&plan, false, &[], false));
    retired(&d, reserve(&d, 8, NORMAL, PROGRAM));
    for (device, enabled) in [(&base, true), (&d, false)] {
        let mut h = 15;
        let job = checkout(device, NORMAL, PROGRAM, enabled, |bytes, kind| {
            h += 1;
            Ok(Buffer::batch_fixture(device, h, kind, bytes))
        })
        .unwrap();
        assert!(job.cache.pool.is_none());
        assert!(!job.cache.hit());
        retired(device, job);
    }
    assert_eq!(d.0.buffers.lock().unwrap().len(), 4);
    assert_eq!(p.take(&d, NORMAL, PROGRAM).unwrap().geometry.handle(), 8);
}

#[test]
fn a_warm_submission_rebuilds_both_address_graphs_and_rewinds_the_tiler() {
    use crate::triangle::{INPUT, gradient, ptr};
    let pool = BatchPool::new();
    let device = fixture().with_batch_pool(&pool);
    let program = gradient().unwrap();
    let mut last = None;
    for (n, handle) in [24, 28].into_iter().enumerate() {
        let values = [1., 1., n as f32, 1., 1., 1.];
        let mut next = INPUT;
        next.points[0][0] += 0.5 * n as f32;
        next.clear = ClearColor::unorm([n as u8, 19, 27, 255]);
        let draws = [BatchDraw {
            program: &program,
            uniforms: &values,
            triangle: next,
        }; 2];
        let mut plan = Plan::new(&draws).unwrap();
        plan.link_blends().unwrap();
        let storage = reserve(&device, 8, NORMAL, &plan.code);
        assert_eq!(storage.cache.hit(), n == 1);
        let dst = Buffer::batch_fixture(&device, handle, MemoryKind::Data, 64 * 64 * 4);
        let [g, f, c, h] = ids(&storage);
        let packet = plan
            .encode(
                Addresses {
                    geometry: g.gpu_va,
                    fragment: f.gpu_va,
                    code: c.gpu_va,
                    heap: h.gpu_va,
                    target: dst.gpu_va(),
                },
                0x809,
            )
            .unwrap();
        let (space, js1, js0) = plan.graph(&packet, [g, f, c, h, dst.mapping()]).unwrap();
        assert_eq!(space.check(&js1).unwrap().handles(), [8, 10, 11]);
        assert_eq!(space.check(&js0).unwrap().handles(), [8, 9, 10, 11, handle]);
        let bytes = &packet.draws[0];
        assert_eq!(ptr(bytes, 1088), 0);
        assert_eq!(ptr(bytes, 1288), h.gpu_va);
        assert_eq!(ptr(bytes, 1296), h.gpu_va);
        assert_eq!(ptr(bytes, 1304), h.gpu_va + u64::from(HEAP_BYTES));
        for header in [&bytes[..], &bytes[192..], &packet.fragment[..]] {
            assert_eq!(&header[..16], &[0; 16]);
        }
        if let Some((old_data, old_target, old_push)) = last {
            assert_ne!(old_data, ptr(bytes, 960));
            assert_ne!(old_target, ptr(&packet.fragment, 224));
            assert_ne!(
                old_push,
                &bytes[triangle::FS_PUSH..triangle::VARYING_BUFFERS]
            );
        }
        last = Some((
            ptr(bytes, 960),
            ptr(&packet.fragment, 224),
            bytes[triangle::FS_PUSH..triangle::VARYING_BUFFERS].to_vec(),
        ));
        retired(&device, storage);
    }
}

mod mixed;
mod transient;

#[test]
fn ordered_tile_hits_require_the_exact_job_count_and_no_interrupted_checkout() {
    use crate::triangle::{INPUT, gradient};
    let pool = BatchPool {
        ordered: true,
        ..BatchPool::new()
    };
    let device = fixture().with_batch_pool(&pool);
    let p = gradient().unwrap();
    let draws = [BatchDraw {
        program: &p,
        uniforms: &[1.; 6],
        triangle: INPUT,
    }; 4];
    let mut plan = Plan::new(&draws).unwrap();
    plan.link_blends().unwrap();
    let stride = plan.fragment_bytes() as u32;
    let sizes = Lengths {
        ordered: true,
        geometry: (4 * GEOMETRY_BYTES) as u32,
        fragment: 3 * stride,
        ..NORMAL
    };
    let old = reserve(&device, 12, sizes, &plan.code);
    let expected = ids(&old);
    retired(&device, old);
    for other in [
        Lengths {
            fragment: 2 * stride,
            ..sizes
        },
        Lengths {
            ordered: false,
            ..sizes
        },
    ] {
        assert!(pool.take(&device, other, &plan.code).is_none());
    }
    for accepted in [true, false] {
        let hot = acquire_tiled(&device, &plan, 3, true).unwrap();
        assert!(hot.cache.hit());
        assert_eq!(ids(&hot), expected);
        if accepted {
            retired(&device, hot);
        }
        // A rejected JS0 drops this warm checkout without publication.
    }
    assert!(pool.take(&device, sizes, &plan.code).is_none());
    assert!(device.0.buffers.lock().unwrap().is_empty());
}

#[test]
fn multisample_fast_pool_only_reuses_private_storage_after_success() {
    let d = fixture().with_batch_pool(&BatchPool::new().with_fast_cache());
    let program = crate::triangle::sampled::program().unwrap();
    let draws = crate::triangle::sampled::quad(&program);
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = SampleMode::Layered4;
    assert!(!eligible_fast(&plan, true, &[]));
    let mut id = 16;
    let mut alloc = |bytes, kind| {
        id += 1;
        Ok(Buffer::batch_fixture(&d, id, kind, bytes))
    };
    let a = acquire(&d, &plan, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    let first = ids(&a);
    let (f, complete) = batch_retirement(&d, &pins(&a), vec![]);
    store(a, &f);
    plan.mode = SampleMode::Resolve4;
    let b = acquire(&d, &plan, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    for i in [0, 1, 3] {
        assert_ne!(ids(&b)[i], first[i]);
    }
    complete(Status::Success);
    let c = acquire(&d, &plan, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert_eq!(ids(&c)[3], first[3]);
    assert!(c.cache.hit());
}

#[test]
fn fast_pool_keeps_alternating_programs_cached_without_thrashing() {
    use crate::triangle::{INPUT, gradient};
    let pool = BatchPool::new().with_fast_cache();
    let d = fixture().with_batch_pool(&pool);
    let p_a = crate::triangle::sampled::program().unwrap();
    let p_b = gradient().unwrap();
    assert_ne!(p_a.id(), p_b.id());
    let draws_a = crate::triangle::sampled::quad(&p_a);
    let draws_b = [BatchDraw {
        program: &p_b,
        uniforms: &[1.; 6],
        triangle: INPUT,
    }; 4];
    let plan_a = Plan::new(&draws_a).unwrap();
    let plan_b = Plan::new(&draws_b).unwrap();
    let mut id = 100;
    let mut alloc = |bytes, kind| {
        id += 1;
        Ok(Buffer::batch_fixture(&d, id, kind, bytes))
    };
    // Warm both programs and retire each before acquiring the next.
    let s1 = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert!(!s1.cache.code_hit());
    let code_a = s1.code.handle();
    let (f1, done1) = batch_retirement(&d, &pins(&s1), vec![]);
    store(s1, &f1);
    done1(Status::Success);

    let s2 = acquire(&d, &plan_b, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert!(!s2.cache.code_hit());
    let code_b = s2.code.handle();
    assert_ne!(
        code_a, code_b,
        "second program must not steal first code BO"
    );
    let (f2, done2) = batch_retirement(&d, &pins(&s2), vec![]);
    store(s2, &f2);
    done2(Status::Success);

    // Alternating passes must hit both cached code BOs every time.
    for _ in 0..4 {
        let sa = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
        assert!(sa.cache.code_hit());
        assert_eq!(sa.code.handle(), code_a);
        let (fa, da) = batch_retirement(&d, &pins(&sa), vec![]);
        store(sa, &fa);
        da(Status::Success);

        let sb = acquire(&d, &plan_b, NORMAL.geometry, false, &[], &mut alloc).unwrap();
        assert!(sb.cache.code_hit());
        assert_eq!(sb.code.handle(), code_b);
        let (fb, db) = batch_retirement(&d, &pins(&sb), vec![]);
        store(sb, &fb);
        db(Status::Success);
    }
    let fast = pool.fast.as_ref().unwrap().lock().unwrap();
    assert_eq!(
        fast.data_bytes,
        fast.data.iter().map(|e| e.bo.size()).sum::<u64>()
    );
    assert_eq!(
        fast.code_bytes,
        fast.code.iter().map(|e| e.bo.size()).sum::<u64>()
    );
    drop(fast);
    let sh = pool.shared_heaps.as_ref().unwrap().lock().unwrap();
    assert_eq!(sh.bytes, sh.heaps.iter().map(|e| e.bo.size()).sum::<u64>());
    drop(sh);
    assert!(pool.purge());
    let fast = pool.fast.as_ref().unwrap().lock().unwrap();
    assert_eq!(
        (fast.data_bytes, fast.heap_bytes, fast.code_bytes),
        (0, 0, 0)
    );
    drop(fast);
    let sh = pool.shared_heaps.as_ref().unwrap().lock().unwrap();
    assert_eq!((sh.bytes, sh.heaps.len()), (0, 0));
}

#[test]
fn sibling_pools_share_warm_heaps() {
    let root = BatchPool::new().with_fast_cache();
    let lane_a = root.fork_sibling();
    let lane_b = root.fork_sibling();
    let d_base = fixture();
    let d_a = d_base.with_batch_pool(&lane_a);
    let d_b = d_base.with_batch_pool(&lane_b);
    let program = crate::triangle::sampled::program().unwrap();
    let draws = crate::triangle::sampled::quad(&program);
    let plan = Plan::new(&draws).unwrap();
    let mut id = 200;
    let mut alloc = |bytes, kind| {
        id += 1;
        Ok(Buffer::batch_fixture(&d_a, id, kind, bytes))
    };
    let s1 = acquire(&d_a, &plan, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    let heap_a = s1.heap.handle();
    let (f1, done1) = batch_retirement(&d_a, &pins(&s1), vec![]);
    store(s1, &f1);
    done1(Status::Success);

    // Sibling lane B must immediately reuse lane A's retired heap BO.
    let s2 = acquire(&d_b, &plan, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert_eq!(s2.heap.handle(), heap_a);
}

#[test]
fn a_pass_takes_the_smallest_idle_heap_with_enough_room() {
    use crate::triangle::{INPUT, gradient};
    let d = fixture().with_batch_pool(&BatchPool::new().with_fast_cache());
    let program = gradient().unwrap();
    let mut triangle = INPUT;
    triangle.size = [1024, 768];
    triangle.stride = 4096;
    let draw = BatchDraw {
        program: &program,
        uniforms: &[1.; 6],
        triangle,
    };
    let mut id = 500;
    // The size in steps of 2 MiB of the heap for `n` triangles, and whether
    // it is a new one.
    let mut take = |n: usize| {
        let draws = vec![draw; n];
        let plan = Plan::new(&draws).unwrap();
        let mut new = false;
        let job = acquire(&d, &plan, NORMAL.geometry, false, &[], |bytes, kind| {
            id += 1;
            new |= kind == MemoryKind::TilerHeap;
            Ok(Buffer::batch_fixture(&d, id, kind, bytes))
        })
        .unwrap();
        let steps = job.heap.size() / u64::from(HEAP_BYTES);
        (job, steps, new)
    };
    let jobs = [1000, 4, 200, 400].map(&mut take);
    assert_eq!(
        jobs.each_ref().map(|j| (j.1, j.2)),
        [(8, true), (1, true), (2, true), (4, true)]
    );
    let give = |job: Scratch<'_>| {
        let (fence, done) = batch_retirement(&d, &pins(&job), vec![]);
        store(job, &fence);
        done(Status::Success);
    };
    for (job, ..) in jobs {
        give(job);
    }
    let jobs = [4, 4, 400, 4].map(&mut take);
    assert_eq!(
        jobs.each_ref().map(|j| (j.1, j.2)),
        [(1, false), (2, false), (4, false), (8, false)]
    );
    // The other heaps are all in use.
    let (job, steps, new) = take(200);
    assert_eq!((steps, new), (2, true));
    drop((job, jobs));
}

#[test]
fn memory_of_recent_passes_is_kept_for_the_next_ones() {
    const HALF: u32 = (FAST_DATA_BUDGET / 2) as u32;
    let d = fixture();
    let (mut list, mut bytes) = (Vec::new(), 0);
    let mut dropped = Vec::new();
    let mut push = |list: &mut _, id: u32, size| {
        let bo = Buffer::batch_fixture(&d, 700 + id, MemoryKind::Data, size);
        let (fence, done) = batch_retirement(&d, &[&bo], vec![]);
        FastCache::push_data(
            list,
            &mut bytes,
            bo,
            fence,
            8,
            FAST_DATA_BUDGET,
            &mut dropped,
        );
        let gone = dropped.drain(..).map(|b: Buffer| b.handle() - 700);
        (done, gone.collect::<Vec<_>>())
    };
    let mut jobs: Vec<_> = (0..4).map(|id| push(&mut list, id, HALF)).collect();
    assert!(jobs.iter().all(|(_, gone)| gone.is_empty()));
    // Two of them are done. More than twice the budget is too much, but else
    // the memory only goes when it has not been used for some time.
    for (done, _) in jobs.drain(1..3) {
        done(Status::Success);
    }
    jobs.push(push(&mut list, 4, 4096));
    assert_eq!(jobs.last().unwrap().1, [1]);
    jobs.push(push(&mut list, 5, 4096));
    assert!(jobs.last().unwrap().1.is_empty());
    for old in &mut list {
        old.since -= 2 * RECENT;
    }
    jobs.push(push(&mut list, 6, 4096));
    assert_eq!(jobs.last().unwrap().1, [2]);
    // There is only room for so many, whether they are done or not.
    jobs.extend((7..11).map(|id| push(&mut list, id, 4096)));
    let gone: Vec<_> = jobs[5..].iter().flat_map(|(_, gone)| gone).collect();
    assert_eq!(gone, [&0]);
    for (done, _) in jobs {
        done(Status::Success);
    }
}

#[test]
fn sizes_of_passes_have_few_classes() {
    let sizes = [4096, 4097, 1 << 20, (1 << 20) + 1, 5 << 20, 33 << 20];
    assert_eq!(
        sizes.map(size_class),
        [4096, 8192, 1 << 20, 5 << 18, 5 << 20, 40 << 20]
    );
    assert_eq!(size_class(u32::MAX), u32::MAX);
}

#[test]
fn a_pass_with_many_outputs_makes_few_new_pieces_while_others_are_in_use() {
    const PIECE: usize = direct::PIECE;
    let pool = BatchPool::new().with_fast_cache();
    let d = fixture().with_batch_pool(&pool);
    // Another thread that submits.
    let sibling = d.with_batch_pool(&pool.fork_sibling());
    let count = std::cell::Cell::new(700);
    let new = |bytes: u32| {
        count.set(count.get() + 1);
        Ok(Buffer::batch_fixture(
            &d,
            count.get(),
            MemoryKind::Data,
            bytes,
        ))
    };
    let handles = |list: &[Buffer]| -> Vec<u32> { list.iter().map(Buffer::handle).collect() };

    // Nobody else has any. A draw with more than fits gets a larger one.
    let sizes = [PIECE, 5, 3 * PIECE, PIECE];
    let first = d.take_pieces_with(&sizes, new).unwrap();
    assert_eq!(handles(&first), [701, 702, 703, 704]);
    let bytes: Vec<u64> = first.iter().map(Buffer::size).collect();
    let mib = |n: u64| n << 20;
    assert_eq!(bytes, [mib(2), mib(2), mib(6), mib(2)]);
    let (fence, done) = batch_retirement(&d, &[&first[0]], vec![]);
    d.retire_pieces(first, &fence);

    // Those are in use, so there are two new ones, and then it waits.
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(5));
        done(Status::Success);
    });
    let second = sibling.take_pieces_with(&[PIECE; 5], new).unwrap();
    releaser.join().unwrap();
    assert_eq!(count.get(), 706);
    let mut found = handles(&second);
    found.sort_unstable();
    assert_eq!(found, [701, 702, 704, 705, 706]);
    // The large one has to do when all others are in use.
    assert_eq!(d.take_pieces_with(&[PIECE], new).unwrap()[0].handle(), 703);

    let (fence, done) = batch_retirement(&d, &[&second[0]], vec![]);
    sibling.retire_pieces(second, &fence);
    done(Status::Success);
    assert!(pool.purge());
    assert!(!pool.purge());
}

#[test]
fn shared_heaps_waits_for_oldest_fence_after_swap_remove() {
    let d = fixture();
    let shared = Mutex::new(SharedHeaps::default());
    let mut dones = Vec::new();
    let mut handles = Vec::new();
    for i in 0..=MAX_SHARED_WARM_HEAPS {
        let bo = Buffer::batch_fixture(&d, 400 + i as u32, MemoryKind::TilerHeap, HEAP_BYTES);
        bo.mark_heap_warm();
        handles.push(bo.handle());
        let (f, done) = batch_retirement(&d, &[&bo], vec![]);
        SharedHeaps::insert(&shared, bo, f);
        dones.push(Some(done));
    }
    // Complete and pop slot 0 so `FastCache::pop_bo`'s `swap_remove(0)` moves
    // the newest active heap (`MAX_SHARED_WARM_HEAPS`) into index 0, leaving
    // `MAX_SHARED_WARM_HEAPS` active warm heaps with true oldest at index 1.
    dones[0].take().unwrap()(Status::Success);
    let popped0 = SharedHeaps::pop_or_wait(&shared, &d, HEAP_BYTES, HEAP_BYTES * 2, HEAP_BYTES)
        .expect("completed heap 0 must pop");
    assert_eq!(popped0.bo.handle(), handles[0]);
    drop(popped0);

    // Complete ONLY the true oldest active heap (index 1) while keeping index 0
    // (the newest heap) active; `pop_or_wait` must wait on index 1 and return it
    // without blocking on index 0.
    let done_oldest = dones[1].take().unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(5));
        done_oldest(Status::Success);
    });
    let popped1 = SharedHeaps::pop_or_wait(&shared, &d, HEAP_BYTES, HEAP_BYTES * 2, HEAP_BYTES)
        .expect("pop_or_wait must wake on true oldest active fence");
    assert_eq!(popped1.bo.handle(), handles[1]);
    releaser.join().unwrap();
    for done in dones.into_iter().flatten() {
        done(Status::Success);
    }
}

#[test]
fn fast_pool_uses_distinct_code_bos_across_overlapping_passes() {
    use crate::triangle::{INPUT, gradient};
    let pool = BatchPool::new().with_fast_cache();
    let d = fixture().with_batch_pool(&pool);
    let prog_a = crate::triangle::sampled::program().unwrap();
    let prog_b = gradient().unwrap();
    let draws_a = crate::triangle::sampled::quad(&prog_a);
    let draws_b = [BatchDraw {
        program: &prog_b,
        uniforms: &[1.; 6],
        triangle: INPUT,
    }; 4];
    let plan_a = Plan::new(&draws_a).unwrap();
    let plan_b = Plan::new(&draws_b).unwrap();
    let mut id = 300;
    let mut alloc = |bytes, kind| {
        id += 1;
        Ok(Buffer::batch_fixture(&d, id, kind, bytes))
    };

    // Consecutive overlapping passes of the same program ping-pong across 2
    // distinct code BOs (c1 <-> c2) so Panfrost's DMA_RESV_USAGE_WRITE never
    // serializes VT(i+1) on JS1 behind FS(i) on JS0.
    let s1 = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    let c1 = s1.code.handle();
    let (f1, done1) = batch_retirement(&d, &pins(&s1), vec![]);
    store(s1, &f1);

    let s2 = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    let c2 = s2.code.handle();
    assert_ne!(c2, c1);
    let (f2, done2) = batch_retirement(&d, &pins(&s2), vec![]);
    store(s2, &f2);

    // A 3rd consecutive overlapping pass reuses c1 (distinct from previous c2)
    // without allocating a 3rd copy.
    let s3 = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert!(s3.cache.code_hit());
    assert_eq!(s3.code.handle(), c1);
    let (f3, done3) = batch_retirement(&d, &pins(&s3), vec![]);
    store(s3, &f3);

    // Alternating overlapping shaders (B then A then B) reuse 1 L1I-hot BO for B
    // without duplicating it, because the preceding pass used a different handle.
    let sb1 = acquire(&d, &plan_b, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    let cb1 = sb1.code.handle();
    let (fb1, doneb1) = batch_retirement(&d, &pins(&sb1), vec![]);
    store(sb1, &fb1);

    let sa4 = acquire(&d, &plan_a, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert!(sa4.cache.code_hit());
    let (fa4, donea4) = batch_retirement(&d, &pins(&sa4), vec![]);
    store(sa4, &fa4);

    let sb2 = acquire(&d, &plan_b, NORMAL.geometry, false, &[], &mut alloc).unwrap();
    assert!(sb2.cache.code_hit());
    assert_eq!(sb2.code.handle(), cb1);
    let (fb2, doneb2) = batch_retirement(&d, &pins(&sb2), vec![]);
    store(sb2, &fb2);

    done1(Status::Success);
    done2(Status::Success);
    done3(Status::Success);
    doneb1(Status::Success);
    donea4(Status::Success);
    doneb2(Status::Success);
}

#[test]
fn fork_sibling_isolates_fast_cache_while_fork_sibling_shared_shares_it() {
    let base = BatchPool::new().with_fast_cache();
    let iso = base.fork_sibling();
    let shared = base.fork_sibling_shared();
    assert!(!Arc::ptr_eq(&base.slots, &iso.slots));
    assert!(!Arc::ptr_eq(&base.slots, &shared.slots));
    assert!(!Arc::ptr_eq(
        base.fast.as_ref().unwrap(),
        iso.fast.as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(
        base.fast.as_ref().unwrap(),
        shared.fast.as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(&base.tls_ring, &iso.tls_ring));
    assert!(Arc::ptr_eq(&base.tls_ring, &shared.tls_ring));
    assert!(Arc::ptr_eq(
        base.shared_heaps.as_ref().unwrap(),
        iso.shared_heaps.as_ref().unwrap()
    ));
    assert!(Arc::ptr_eq(
        base.shared_heaps.as_ref().unwrap(),
        shared.shared_heaps.as_ref().unwrap()
    ));
}

const ADDRESSES: Addresses = Addresses {
    geometry: 0x0200_0000,
    fragment: 0x0300_0000,
    code: 0x0400_0000,
    heap: 0x0500_0000,
    target: 0x0a00_0000,
};

#[test]
fn a_pooled_frame_writes_the_format_of_its_target() {
    use crate::TargetFormat as F;
    let d = fixture();
    let color = Buffer::batch_fixture(&d, 10, MemoryKind::Data, 32 * 32 * 8);
    let depth = Buffer::batch_fixture(&d, 11, MemoryKind::Data, 32 * 32 * 4);
    let zs = DepthStencil {
        format: crate::DepthFormat::D24S8,
        buffer: &depth,
        offset: 0,
        stride: 128,
        clear_depth: 1.,
        clear_stencil: 0,
    };
    // Internal format, writeback format and sRGB bit.
    for (format, internal, memory, srgb) in [
        (F::Rgba8, 1, 19, 0),
        (F::R8, 1, 16, 0),
        (F::Rg8, 1, 17, 0),
        (F::Rgb565, 5, 21, 0),
        (F::Srgb8Alpha8, 1, 19, 1 << 14),
        (F::Rg16Float, 34, 3, 0),
        (F::Rgba16Float, 35, 5, 0),
    ] {
        color.set_target_format(format);
        let dst = crate::ColorAttachment {
            buffer: &color,
            size: [32; 2],
            stride: (32 * format.bytes_per_pixel()).next_multiple_of(64),
            bgra: false,
        };
        for (depth, at) in [(None, 192), (Some(zs), 256)] {
            let mut frame = [0; CLEAR_BYTES + 64];
            let bytes = CLEAR_BYTES + at - 192;
            encode_frame(
                dst,
                depth,
                [10, 20, 30, 255].into(),
                ADDRESSES,
                &mut frame[..bytes],
            )
            .unwrap();
            let word = |at: usize| u32::from_le_bytes(frame[at..at + 4].try_into().unwrap());
            let writeback = 1 << 15 | srgb | 2 << 8 | memory << 3 | 1;
            assert_eq!(word(at), internal << 26, "{format:?}");
            assert_eq!(word(at + 4) & 0xffff, writeback, "{format:?}");
        }
    }
}

#[test]
fn a_pooled_record_is_the_same_for_every_row_pitch() {
    use crate::triangle::{INPUT, gradient};
    let p = gradient().unwrap();
    let push = |stage| p.push(stage, [32; 2], &[1.; 6]).unwrap();
    let (vs, fs) = (push(ShaderStage::Vertex), push(ShaderStage::Fragment));
    let stages = || triangle::Stages {
        code: p.code(),
        fragment_entry: p.fragment_entry(),
        vertex_push: &vs,
        fragment_push: &fs,
        varying: true,
    };
    let draw = |stride| Triangle {
        size: [32; 2],
        stride,
        ..INPUT
    };
    let mode = SampleMode::Single;
    let complete = draw(128)
        .encode_linked_with_heap(
            ADDRESSES,
            0x809,
            stages(),
            StoreOrder::Rgba,
            mode,
            HEAP_BYTES,
        )
        .unwrap();
    // One, four and eight bytes per pixel.
    for stride in [64, 128, 256] {
        let record = encode_record(&draw(stride), ADDRESSES, 0x809, stages(), HEAP_BYTES).unwrap();
        assert!(record == complete.geometry, "stride {stride}");
    }
}

#[test]
fn a_recorded_draw_is_replayed_only_in_the_format_it_was_recorded_for() {
    use crate::TargetFormat as F;
    let d = fixture();
    let mesh: Arc<[u8]> = vec![0; 64].into();
    let key = BakedKey {
        program_id: 1,
        mesh_ptr: mesh.as_ptr() as usize,
        mesh_len: mesh.len(),
        size: [32; 2],
        stride: 128,
        target_format: F::Rgba8,
        has_depth: false,
        fpk: false,
        idvs: false,
        state: RasterState::default(),
    };
    let bo = |handle, kind, bytes| Buffer::batch_fixture(&d, handle, kind, bytes);
    let cache = Mutex::new(FastCache::default());
    FastCache::insert_baked(
        &cache,
        BakedIndexed {
            key,
            mesh_keep: Arc::downgrade(&mesh),
            geometry: bo(20, MemoryKind::Data, GEOMETRY_BYTES as u32),
            fragment: bo(21, MemoryKind::Data, CLEAR_BYTES as u32),
            code: bo(22, MemoryKind::Code, 4096),
            heap: bo(23, MemoryKind::TilerHeap, HEAP_BYTES),
            finish: test_fence(&d, Status::Success),
            clean_hdr0: [0; 32],
            clean_hdr1: [0; 32],
            clean_ctx: [0; 256],
            vs_push_words: 0,
            fs_push_words: 0,
            fragment_bytes: CLEAR_BYTES,
            geometry_min: GEOMETRY_BYTES as u32,
            vt_handles: [0; 3],
            vt_len: 0,
        },
    );
    // Both have the size and row pitch of the recorded target.
    for target_format in [F::Srgb8Alpha8, F::Rg16Float] {
        let other = BakedKey {
            target_format,
            ..key
        };
        assert!(FastCache::take_baked(&cache, &d, &other).is_none());
    }
    assert!(FastCache::take_baked(&cache, &d, &key).is_some());
}

#[test]
fn a_pooled_pass_without_checksums_drops_the_old_ones() {
    let d = fixture();
    let [color, depth] =
        [10, 11].map(|i| Buffer::batch_fixture(&d, i, MemoryKind::Data, 32 * 32 * 4));
    let dst = crate::ColorAttachment {
        buffer: &color,
        size: [32; 2],
        stride: 128,
        bgra: false,
    };
    let zs = DepthStencil {
        format: crate::DepthFormat::D24S8,
        buffer: &depth,
        offset: 0,
        stride: 128,
        clear_depth: 1.,
        clear_stencil: 0,
    };
    for image in [&color, &depth] {
        image.mark_crc_submitted(&test_fence(&d, Status::Success));
        assert!(image.has_valid_crc());
    }
    let mut frame = [0; CLEAR_BYTES + 64];
    let bound = bind_checksums(&d, dst, 0, [0; 4].into(), Some(zs), &mut frame).unwrap();
    assert!(bound.is_none());
    assert!(!color.has_valid_crc() && !depth.has_valid_crc());
}
