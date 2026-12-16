use super::*;
use g31_linux::AtomicOperation;

fn make(keep: bool) -> AtomicProgram {
    AtomicProgram {
        op: AtomicOperation::Add,
        step: u32::MAX,
        compare: 0,
        return_values: keep,
    }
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
        gpu_budget: Arc::default(),
        name: 1,
        usage: 0x88e4,
        data: Vec::new(),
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
