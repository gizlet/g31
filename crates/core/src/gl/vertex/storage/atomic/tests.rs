use super::*;
use g31_linux::AtomicOperation;

fn make(keep: bool) -> Operand<'static> {
    AtomicProgram {
        op: AtomicOperation::Add,
        step: u32::MAX,
        compare: 0,
        return_values: keep,
    }
    .into()
}
fn direct(groups: u32, width: u32) -> Launch {
    Launch::Direct(Dispatch1D::new(groups, width).unwrap())
}

#[test]
fn capacity_includes_exactly_one_counter_and_whole_groups() {
    for width in 1..=64u32 {
        for n in [0, 1, 2, 13, 65534, 65535] {
            let span = 4 + 4 * width as usize * n as usize;
            let indirect = Launch::Indirect(width);
            for tail in [0, 1, 2, 3] {
                for (binding, capacity) in [
                    (68..68 + span + tail, usize::MAX),
                    (68..usize::MAX, 68 + span + tail),
                ] {
                    assert_eq!(
                        indirect.range(make(true), &binding, capacity),
                        Ok(68..68 + span)
                    );
                    assert_eq!(indirect.range(make(false), &binding, capacity), Ok(68..72));
                    if n > 0 {
                        let grid = direct(n, width);
                        assert_eq!(
                            grid.range(make(true), &binding, capacity),
                            Ok(68..68 + span)
                        );
                        assert_eq!(
                            grid.range(make(true), &binding, 68 + span - 1),
                            Err(INVALID_OPERATION)
                        );
                        assert_eq!(grid.range(make(false), &binding, 72), Ok(68..72));
                    }
                }
            }
        }
        for len in 0..4 {
            for keep in [false, true] {
                assert_eq!(
                    direct(1, width).range(make(keep), &(16..16 + len), 1024),
                    Err(INVALID_OPERATION)
                );
                assert_eq!(
                    Launch::Indirect(width).range(make(keep), &(16..16 + len), 1024),
                    Ok(0..0)
                );
                assert_eq!(
                    Launch::Indirect(width).range(make(keep), &(16..usize::MAX), 8),
                    Ok(0..0)
                );
            }
        }
    }
}

#[test]
fn merged_history_preserves_guard_bytes_and_rebases_the_counter() {
    let history = vec![12..24; MAX_PENDING];
    let template = direct(3, 7);
    let span = template.range(make(true), &(64..2048), 1024).unwrap();
    let expanded = template.windows(span.clone(), history.iter());
    assert_eq!(expanded.bound, 64..152);
    assert_eq!(expanded.target, 12..152);
    assert_eq!(expanded.seed, 12..152);
    assert_eq!(expanded.bound.start - expanded.target.start, 52);
    let compact = template.windows(span.clone(), history[..31].iter());
    assert_eq!(compact.target, span);
    assert_eq!(compact.seed, 64..68);
    let indirect = Launch::Indirect(7);
    assert_eq!(
        indirect.windows(span.clone(), history[..31].iter()).seed,
        span
    );
    assert!(indirect.windows(0..0, history.iter()).target.is_empty());
}

#[test]
fn uploaded_holes_never_clobber_a_byte_of_a_prior_gpu_write() {
    let mut seed = 0x020f_0a94_u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as usize
    };
    for n in 0..=MAX_PENDING {
        for _ in 0..128 {
            let span = 33..199;
            let mut old = Vec::new();
            let mut expected = [false; 256];
            expected[span.clone()].fill(true);
            for _ in 0..n {
                let (x, y) = (draw(), draw());
                let extent = x.min(y)..x.max(y);
                expected[extent.clone()].fill(false);
                old.push(extent);
            }
            let mut actual = [false; 256];
            holes(&span, old.iter(), |part| {
                assert!(!part.is_empty() && covered(&part, &span));
                assert!(actual[part.clone()].iter().all(|v| !*v));
                actual[part].fill(true);
                Ok(())
            })
            .unwrap();
            assert_eq!(actual, expected);
        }
    }
    let mut issued = Vec::new();
    assert_eq!(
        holes(&(8..28), [12..16, 20..24].iter(), |part| {
            issued.push(part);
            Err(CONTEXT_LOST)
        }),
        Err(CONTEXT_LOST)
    );
    assert_eq!(issued.len(), 1);
    assert_eq!(issued[0], 8..12);
}

#[test]
fn revalidation_detects_order_and_equal_span_replacement() {
    let a = Arc::new(12..20);
    let b = Arc::new(16..64);
    let old = [a.clone(), b.clone()];
    assert!(same_writes(&old, [a.clone(), b.clone()].iter()));
    assert!(!same_writes(&old, [b.clone(), a.clone()].iter()));
    assert!(!same_writes(&old, [a.clone(), Arc::new(16..64)].iter()));
    assert!(!same_writes(&old, [a].iter()));
    assert!(!same_writes(
        &old,
        [old[0].clone(), old[1].clone(), b].iter()
    ));
}

#[test]
fn empty_command_reserves_one_private_page_and_rolls_back_on_failure() {
    let mut b = Bytes {
        texels: Default::default(),
        mapping: None,
        writes: VecDeque::new(),
        vector_spare: None,
        gpu_budget: Arc::default(),
        name: 1,
        usage: 0x88e4,
        version: 0,
        data: Vec::new(),
        overlays: Vec::new(),
        overlay_bytes: 0,
        direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
        wc_gpu_readbacks: 0,
        avoid_gpu_overlay: false,
        gpu_cache: None,
        index_ranges: Vec::new(),
        cached_staging: Vec::new(),
        budget: Arc::default(),
    };
    let l = Launch::Indirect(7);
    let capture = |b: &Bytes| {
        l.layout(make(false), &(0..4), b)
            .and_then(|s| Snapshot::pin(s, b, 4096))
    };
    let hold = capture(&b).unwrap();
    assert!(hold.layout.seed.is_empty());
    let counter = || b.gpu_budget.load(Ordering::Acquire);
    assert_eq!(counter(), 4096);
    let remaining = Charge::reserve(&b.gpu_budget, LIMIT - 4096).unwrap();
    assert_eq!(capture(&b).err(), Some(OUT_OF_MEMORY));
    assert_eq!(counter(), LIMIT);
    drop(remaining);
    drop(hold);
    assert_eq!(counter(), 0);
    let initial = capture(&b).unwrap();
    b.resize(4).unwrap();
    assert!(!initial.current(&b, &l.layout(make(false), &(0..4), &b).unwrap()));
    drop(initial);
    assert_eq!(b.gpu_budget.load(Ordering::Acquire), 0);
}
#[test]
fn word_stream_index_zero_is_a_result_not_a_counter() {
    let image = Operand::Image {
        program: g31_linux::ImageWord::Load,
        image: None,
        xy: [-1, 2],
    };
    for local in 1..=64u32 {
        let stride = local as usize * 4;
        for groups in [1, 3, 65535] {
            let bytes = groups as usize * stride;
            let d = direct(groups, local);
            let upper = Launch::Indirect(local);
            let span = 64..64 + bytes;
            assert_eq!(d.range(image, &span, span.end), Ok(span.clone()));
            assert_eq!(d.range(image, &span, span.end - 1), Err(INVALID_OPERATION));
            assert_eq!(upper.range(image, &span, span.end), Ok(span.clone()));
            let before = upper.range(image, &span, span.end - 1).unwrap();
            assert_eq!(before.len(), bytes - stride);
            assert!(d.range(make(true), &span, span.end).is_err());
        }
    }
    let mut b = Bytes {
        texels: Default::default(),
        mapping: None,
        writes: VecDeque::new(),
        vector_spare: None,
        gpu_budget: Arc::default(),
        name: 1,
        usage: 0x88e4,
        version: 0,
        data: Vec::new(),
        overlays: Vec::new(),
        overlay_bytes: 0,
        direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
        wc_gpu_readbacks: 0,
        avoid_gpu_overlay: false,
        gpu_cache: None,
        index_ranges: Vec::new(),
        cached_staging: Vec::new(),
        budget: Arc::default(),
    };
    b.resize(320).unwrap();
    let direct = direct(9, 7).layout(image, &(64..316), &b).unwrap();
    assert_eq!(direct.target, 64..316);
    assert!(direct.seed.is_empty());
    let indirect = Launch::Indirect(7).layout(image, &(64..316), &b).unwrap();
    assert_eq!(indirect.seed, 64..316);
    let missing = Launch::Indirect(7).layout(image, &(64..91), &b).unwrap();
    assert!(missing.target.is_empty() && missing.seed.is_empty());
}
#[test]
fn only_wholly_superseded_spans_can_skip_copy_and_no_failure_can_be_hidden() {
    let seed = 12..24;
    let history = [(0, 4..16), (1, 12..16), (2, 14..21), (3, 20..30)];
    for enabled in [false, true] {
        let mut waits = Vec::new();
        let mut copies = Vec::new();
        overlays(
            &seed,
            &history,
            enabled,
            |w| &w.1,
            |w| {
                waits.push(w.0);
                Ok(())
            },
            |w| {
                copies.push(w.0);
                Ok(())
            },
        )
        .unwrap();
        if enabled {
            assert_eq!(waits, [0]);
            assert_eq!(copies, [1, 2, 3]);
        } else {
            assert!(waits.is_empty());
            assert_eq!(copies, [0, 1, 2, 3]);
        }
    }
    assert_eq!(
        overlays(
            &seed,
            &history,
            true,
            |w| &w.1,
            |_| Err(CONTEXT_LOST),
            |_| panic!("continued after a failed producer")
        ),
        Err(CONTEXT_LOST)
    );
}

#[test]
fn pruned_intervals_have_the_same_last_writer_per_byte() {
    let spans = (0..8)
        .flat_map(|i| (i + 1..=8).map(move |j| i..j))
        .collect::<Vec<_>>();
    let mut skipped = 0;
    for a in &spans {
        for b in &spans {
            for c in &spans {
                let writes = [(1, a.clone()), (2, b.clone()), (3, c.clone())];
                for seed in &spans {
                    let mut actual = [0; 8];
                    let mut expected = [0; 8];
                    for (i, r) in &writes {
                        for x in r.clone() {
                            if seed.contains(&x) {
                                expected[x] = *i;
                            }
                        }
                    }
                    overlays(
                        seed,
                        &writes,
                        true,
                        |w| &w.1,
                        |_| {
                            skipped += 1;
                            Ok(())
                        },
                        |(i, r)| {
                            for x in r.clone() {
                                if seed.contains(&x) {
                                    actual[x] = *i;
                                }
                            }
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(actual, expected);
                }
            }
        }
    }
    assert!(skipped > 0);
}

#[test]
fn only_the_newest_exactly_superseded_write_becomes_the_spare() {
    let mut writes: VecDeque<Arc<Range<usize>>> = VecDeque::new();
    let id = |r: &Range<usize>| r.clone();
    let push = |w: &mut VecDeque<Arc<Range<usize>>>, r: Range<usize>| {
        supersede_in(w, Arc::new(r), |r| r, |_| true)
    };
    assert!(push(&mut writes, 0..64).is_none());
    // A partial overlap is retained in history and never reusable.
    assert!(push(&mut writes, 32..96).is_none());
    assert_eq!(
        writes.iter().map(|w| id(w)).collect::<Vec<_>>(),
        [0..64, 32..96]
    );
    // A wider write covers both; only an exact span may be reused later.
    let wide = push(&mut writes, 0..128);
    assert!(wide.is_none());
    assert_eq!(writes.len(), 1);
    let first = writes[0].clone();
    let spare = push(&mut writes, 0..128).unwrap();
    assert!(Arc::ptr_eq(&spare, &first));
    assert_eq!(writes.len(), 1);
    assert!(!Arc::ptr_eq(&writes[0], &spare));
    // An ineligible (projected) write is dropped, never kept as a spare.
    assert!(supersede_in(&mut writes, Arc::new(0..128), |r| r, |_| false).is_none());
}
