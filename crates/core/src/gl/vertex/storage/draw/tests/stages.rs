//! Observe the real lock boundary using ordinary CPU-only GL stores.
//! Replace the fresh allocation and the device phase, never the GL locks.
use super::*;

fn sources(alias: bool) {
    // SAFETY: the enclosing context retains all names and copied bytes.
    unsafe {
        array();
        let mut names = [0; 3];
        generate(3, names.as_mut_ptr());
        store(DRAW, names[0], 96);
        if alias {
            bind_buffer(ARRAY, names[0]);
            bind_buffer(ELEMENT, names[0]);
        } else {
            store(ARRAY, names[1], 64);
            store(ELEMENT, names[2], 23);
        }
        position(4, 12);
    }
}

#[test]
fn all_stores_unlock_before_any_producer_wait_and_orphans_cannot_change_the_snapshot() {
    for alias in [false, true] {
        context(|_| {
            sources(alias);
            let charged = budget();
            let groups = if alias { 1 } else { 3 };
            let mut copied = 0;
            let mut waits = 0;
            let inputs = current(|c| {
                let vao = c.inputs.vaos.active()?;
                let stores = [
                    c.inputs.storage.draw.as_ref().unwrap(),
                    vao.attrs[0].buffer.as_ref().unwrap(),
                    vao.element.as_ref().unwrap(),
                ];
                let result = upload::prepare(
                    c,
                    12,
                    1,
                    |w| {
                        for store in stores {
                            assert!(matches!(
                                store.try_lock(),
                                Err(std::sync::TryLockError::WouldBlock)
                            ));
                        }
                        copied += 1;
                        // A non-Clone stand-in for an owned, private upload.
                        let buffer = w.store.data[w.span.clone()].to_vec();
                        Ok(Frozen {
                            offset: 0,
                            bytes: buffer.len() as u64,
                            buffer,
                            _charge: Arc::new(Charge::reserve(&w.store.gpu_budget, 4096)?),
                        })
                    },
                    |source| {
                        waits += 1;
                        assert_eq!(charged.load(Ordering::Acquire), groups * 4096);
                        // A peer must be able to acquire *every* store during
                        // the very first wait. try_lock makes failure bounded.
                        std::thread::scope(|scope| {
                            scope
                                .spawn(|| {
                                    for store in stores {
                                        let mut b = store
                                            .try_lock()
                                            .expect("GPU work retained a GL store lock");
                                        b.resize(1).unwrap();
                                        b.data.fill(0x35);
                                    }
                                })
                                .join()
                                .unwrap();
                        });
                        assert_eq!(source.buffer.len() as u64, source.bytes);
                        assert!(source.buffer.iter().all(|&v| v == 0xff));
                        Ok(waits)
                    },
                )?;
                Ok(Some(result))
            })
            .unwrap();
            assert_eq!((copied, waits), (groups, groups));
            assert_eq!(inputs.command.bytes, 20);
            assert_eq!(inputs.vertices.bytes, if alias { 92 } else { 60 });
            assert_eq!(
                inputs.indices.as_ref().unwrap().0.bytes,
                if alias { 96 } else { 23 }
            );
            assert_eq!(inspect(12, 1).unwrap_err(), INVALID_OPERATION);
            drop(inputs);
            assert_eq!(charged.load(Ordering::Acquire), 0);
        });
    }
}

#[test]
fn failed_stage_or_transfer_aborts_remaining_work_and_releases_every_charge() {
    context(|_| {
        sources(false);
        let charged = budget();
        for stage_error in [false, true] {
            for stop in 1..=3 {
                let mut stages = 0;
                let mut launched = 0;
                let result = current(|c| {
                    Ok(Some(upload::prepare(
                        c,
                        4,
                        2,
                        |w| {
                            let v = allocate(w, &mut stages)?;
                            if stage_error && stages == stop {
                                return Err(OUT_OF_MEMORY);
                            }
                            Ok(v)
                        },
                        |v| {
                            launched += 1;
                            if !stage_error && launched == stop {
                                return Err(CONTEXT_LOST);
                            }
                            Ok(v.buffer)
                        },
                    )))
                })
                .unwrap();
                assert_eq!(
                    result.unwrap_err(),
                    if stage_error {
                        OUT_OF_MEMORY
                    } else {
                        CONTEXT_LOST
                    }
                );
                assert_eq!(
                    (stages, launched),
                    if stage_error { (stop, 0) } else { (3, stop) }
                );
                assert_eq!(charged.load(Ordering::Acquire), 0);
            }
        }
    });
}

#[test]
fn pinned_history_survives_store_replacement_and_preserves_overlapping_byte_order() {
    let wanted = 4..24;
    let ranges = [0..4, 4..20, 7..11, 8..9, 9..9, 22..30, 24..48];
    let mut history = ranges
        .clone()
        .map(Arc::new)
        .into_iter()
        .collect::<VecDeque<_>>();
    let refs = history.iter().map(Arc::downgrade).collect::<Vec<_>>();
    let pending = upload::pinned(&wanted, &history, |s| s).unwrap();
    history.clear();
    let mut owners = [None; 20];
    for (n, write) in pending.iter().enumerate() {
        let original = [1, 2, 3, 5][n];
        assert!(Arc::ptr_eq(write, &refs[original].upgrade().unwrap()));
        indirect::pieces(&wanted, write, None, |from, to, count| {
            for i in 0..count {
                owners[to + i] = Some((original, from + i));
            }
            Ok(())
        })
        .unwrap();
    }
    for (i, pos) in wanted.enumerate() {
        let expected = ranges
            .iter()
            .rposition(|s| s.contains(&pos))
            .map(|id| (id, pos - ranges[id].start));
        assert_eq!(owners[i], expected);
    }
    for (i, r) in refs.iter().enumerate() {
        assert_eq!(r.strong_count(), usize::from([1, 2, 3, 5].contains(&i)));
    }
    drop(pending);
    assert!(refs.iter().all(|r| r.strong_count() == 0));
}
