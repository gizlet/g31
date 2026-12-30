//! Observe the real lock boundary using ordinary CPU-only GL stores.
//! Replace the fresh allocation and the device phase, never the GL locks.
use super::*;
use crate::gl::dispatch::table;
use std::ptr::null_mut;

macro_rules! entry {
    ($name:literal,$sig:ty) => {{
        let p = ((*table()).get_proc)($name.as_ptr());
        assert!(!p.is_null());
        std::mem::transmute::<*const c_void, $sig>(p)
    }};
}

fn context(run: impl FnOnce(Handle)) {
    // SAFETY: the CPU-only context is retained until the last unbind.
    unsafe {
        let api = &*table();
        let ctx = (api.create)(0x30a0, null_mut());
        assert!(!ctx.is_null() && (api.bind)(ctx));
        run(ctx);
        assert_eq!(entry!(c"glGetError", extern "C" fn() -> u32)(), 0);
        assert!((api.unbind)(ctx));
        (api.destroy)(ctx);
    }
}

#[test]
fn only_a_complete_latest_linear_write_can_supply_command_or_index_addresses() {
    let mut cases = 0;
    for len in [1, 3, 16, 20] {
        for at in (0..=128 - len).step_by(4) {
            let wanted = at..at + len;
            for last in (0..128).step_by(3) {
                let writes = [0..128, last..(last + 7).min(128)];
                let mut owner = vec![None; len];
                for (i, span) in writes.iter().enumerate() {
                    indirect::pieces(&wanted, span, None, |src, dst, n| {
                        for j in 0..n {
                            owner[dst + j] = Some((i, src + j));
                        }
                        Ok(())
                    })
                    .unwrap();
                }
                for (j, src) in owner.into_iter().enumerate() {
                    let n = usize::from(writes[1].contains(&(at + j)));
                    assert_eq!(src, Some((n, at + j - writes[n].start)));
                }
                let direct = indirect::existing(&wanted, writes.iter().map(|r| (r, false)));
                let overlaps = writes[1].start < wanted.end && wanted.start < writes[1].end;
                let expected = if !overlaps {
                    Some((0, at as u64))
                } else if last <= at && wanted.end <= writes[1].end && (at - last).is_multiple_of(4)
                {
                    Some((1, (at - last) as u64))
                } else {
                    None
                };
                assert_eq!(direct, expected);
                cases += 1;
            }
            assert_eq!(
                indirect::existing(&wanted, std::iter::once((&wanted, true))),
                None
            );
        }
    }
    assert_eq!(cases, 5203);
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
#[test]
fn image_dispatch_freezes_only_the_requested_words_and_keeps_the_charge() {
    context(|_| {
        let mut name = 0;
        // SAFETY: a single writable name followed by a 64-byte copy.
        unsafe {
            generate(1, &mut name);
            bind_buffer(INDIRECT, name);
            let words = std::array::from_fn::<_, 16, _>(|i| i as u32);
            data(INDIRECT, 64, words.as_ptr().cast(), 0x88e8);
        }
        let (store, span) = current(|c| arguments(c, 52).map(Some)).unwrap();
        assert_eq!(span, 52..64);
        let charged = lock(&store).gpu_budget.clone();
        let source = upload::stage_command(&store, span.clone(), |w| {
            assert!(matches!(
                store.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ));
            assert_eq!(w.span, 52..64);
            Ok(Frozen {
                buffer: w.store.data[w.span.clone()].to_vec(),
                offset: 0,
                bytes: 12,
                _charge: Arc::new(Charge::reserve(&w.store.gpu_budget, 4096)?),
            })
        })
        .unwrap();
        // No store lock may remain while waiting or copying prior writes.
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let mut peer = store.try_lock().expect("GL lock held across completion");
                    peer.resize(63).unwrap();
                    peer.data.fill(0x77);
                })
                .join()
                .unwrap();
        });
        assert_eq!(
            source.buffer,
            [13u32, 14, 15].map(u32::to_le_bytes).as_flattened()
        );
        assert_eq!(charged.load(Ordering::Acquire), 4096);
        assert_eq!(
            upload::stage_command(&store, span, |_| -> Result<()> {
                panic!("truncated before staging")
            }),
            Err(INVALID_OPERATION)
        );
        drop(source);
        assert_eq!(charged.load(Ordering::Acquire), 0);
        // SAFETY: entry signatures match the corresponding GL calls.
        unsafe {
            let map = entry!(
                c"glMapBufferRange",
                extern "C" fn(u32, isize, isize, u32) -> Handle
            );
            let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
            assert!(!map(INDIRECT, 0, 4, 1).is_null());
            assert_eq!(
                upload::stage_command(&store, 4..16, |_| -> Result<()> {
                    panic!("mapped command")
                }),
                Err(INVALID_OPERATION)
            );
            assert_eq!(unmap(INDIRECT), 1);
        }
        let failed = upload::stage_command(&store, 4..16, |w| -> Result<()> {
            let _charge = Charge::reserve(&w.store.gpu_budget, 4096)?;
            Err(OUT_OF_MEMORY)
        });
        assert_eq!(failed, Err(OUT_OF_MEMORY));
        assert_eq!(charged.load(Ordering::Acquire), 0);
    });
}
