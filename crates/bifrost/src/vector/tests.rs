use super::{Op::*, Space::*, *};
use crate::{JobHeader, JobType};

fn launch<'a>() -> Launch<'a> {
    Launch {
        job: 0x3000000,
        code: 0x4000000,
        storage: Span {
            va: 0x5000000,
            bytes: 4096,
        },
        image: None,
        wls: 0,
        words: &[],
    }
}
fn consumer() -> Kernel {
    Kernel::new(
        [4, 2],
        8,
        &[
            X,
            Y,
            Literal(12),
            Mul(1, 2),
            Add(0, 3),
            Load(Storage, 4, 0),
            Load(Storage, 4, 1),
            Load(Storage, 4, 2),
            Load(Storage, 4, 3),
            LocalX,
            LocalY,
            Literal(4),
            Mul(10, 11),
            Add(9, 12),
            Store(Shared, 13, [5, 6, 7, 8]),
            Barrier,
            Literal(3),
            Xor(13, 16),
            Load(Shared, 17, 1),
            FAdd(5, 18),
            Image([19, 6, 7, 8]),
        ],
    )
    .unwrap()
}
fn image() -> Target {
    Target {
        gpu: 0x6000000,
        bytes: 6 * 64,
        stride: 64,
        size: [12, 6],
    }
}
fn u32at(job: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(job[i..i + 4].try_into().unwrap())
}
fn headers(k: &Kernel) -> Vec<(u32, u128)> {
    let bytes = k.code();
    let mut ops = vec![];
    let mut i = 0;
    while i < bytes.len() - isa::PREFETCH_PADDING {
        let bits = u128::from_le_bytes(bytes[i..i + 16].try_into().unwrap());
        let add = (((bits >> 66) & 0x1ffff) | ((bits & 7) << 17)) as u32;
        ops.push((add, bits >> 83));
        // Format 7 has a fixed 110xxxxx tag and formats 5/10 carry
        // upper tuple bits. Other terminating quads set Z at bit six.
        loop {
            let tag = bytes[i];
            i += 16;
            if tag & 0xc0 == 0x40 && tag & 0xf8 != 0x60 {
                break;
            }
        }
    }
    assert_eq!(bytes[i..], [0; isa::PREFETCH_PADDING]);
    for pair in ops.windows(2) {
        assert_eq!(pair[0].1 >> 40, (pair[1].1 >> 35) & 31);
    }
    assert_eq!(ops.last().unwrap().1 >> 35, 6);
    assert_eq!(ops.last().unwrap().1 & (0x3f << 11), 0);
    ops
}

#[test]
fn two_dimensional_vector_store_preserves_uniform_and_proves_range() {
    let k = Kernel::new(
        [8, 8],
        0,
        &[
            X,
            Y,
            Literal(24),
            Mul(1, 2),
            Add(3, 0),
            ToFloat(0),
            Input(2),
            FMul(5, 6),
            Store(Storage, 4, [7, 6, 5, 5]),
        ],
    )
    .unwrap();
    let grid = Grid::new([3, 2], [8, 8]).unwrap();
    let plan = k.plan(grid, 3, 8).unwrap();
    assert_eq!(plan.storage_bytes(), 24 * 16 * 16);
    assert_eq!(plan.wls_bytes(), 0);
    assert!(!k.reads_storage());
    let mut a = launch();
    assert!(plan.encode(a).is_err());
    let words = [0, 0, 1f32.to_bits()];
    a.words = &words;
    assert_eq!(plan.encode(a), Err(Error::InvalidAddress));
    a.storage.bytes = plan.storage_bytes();
    let job = plan.encode(a).unwrap();
    assert_eq!(JobHeader::decode(&job).unwrap().kind, JobType::Compute);
    assert_eq!(u32at(&job, 32), 7 | 7 << 3 | 2 << 6 | 1 << 8);
    assert_eq!(u32at(&job, 240), 5 << 15 | 0x3080);
    assert_eq!(u32at(&job, 260), 31);
    assert_eq!(u32at(&job, 320), a.storage.va as u32);
    assert_eq!(u32at(&job, 328 + 4 * 6), 1f32.to_bits());
    assert_eq!(headers(&k).last().unwrap().0, 0x61268);
    a.storage.bytes -= 1;
    assert_eq!(plan.encode(a), Err(Error::InvalidAddress));
}

#[test]
fn shared_exchange_uses_physical_cores_and_waits_for_slot_seven() {
    let k = consumer();
    let plan = k
        .plan(Grid::new([3, 3], [4, 2]).unwrap(), 0b101, 5)
        .unwrap();
    assert_eq!(plan.storage_bytes(), 12 * 6 * 16);
    assert_eq!(plan.wls_bytes(), 3 * 8 * 128);
    let a = Launch {
        image: Some(image()),
        wls: 0x7000000,
        ..launch()
    };
    let job = plan.encode(a).unwrap();
    assert_eq!(u32at(&job, 208), 1 << 11);
    assert_eq!(u32at(&job, 260), 3 | 8 << 8);
    assert_eq!(u32at(&job, 272), a.wls as u32);
    assert_eq!(u32at(&job, 328), image().gpu as u32);
    assert_eq!(u32at(&job, 336), 64);
    let ops = headers(&k);
    let mut messages = vec![];
    for (i, &(add, h)) in ops.iter().enumerate() {
        if (h >> 35) & 31 == 0 {
            continue;
        }
        messages.push(add);
        if add == 0xd7874 {
            assert_eq!(ops[i - 1].1 >> 24 & 255, 0x3f);
            assert_eq!(h >> 32 & 7, 7);
            assert_eq!(h >> 24 & 255, 0x80);
        }
    }
    assert_eq!(messages, [0x61068, 0x612a0, 0xd7874, 0x610a0, 0x62c68]);
    for bad in [
        Launch {
            wls: a.storage.va,
            ..a
        },
        Launch { wls: a.job, ..a },
        Launch { wls: 1, ..a },
        Launch { image: None, ..a },
        Launch {
            image: Some(Target {
                gpu: a.wls,
                ..image()
            }),
            ..a
        },
        Launch {
            image: Some(Target {
                size: [11, 6],
                ..image()
            }),
            ..a
        },
        Launch {
            image: Some(Target {
                stride: 44,
                ..image()
            }),
            ..a
        },
        Launch {
            image: Some(Target {
                bytes: 5 * 64 + 47,
                ..image()
            }),
            ..a
        },
        Launch {
            code: 0x4fffff0,
            ..a
        },
        Launch {
            storage: Span {
                va: a.job,
                bytes: 4096,
            },
            ..a
        },
    ] {
        assert!(plan.encode(bad).is_err());
    }
}

#[test]
fn unbounded_addresses_and_invalid_dependencies_fail_closed() {
    for ops in [
        &[X, Add(0, 1), Store(Storage, 0, [1; 4])][..],
        &[X, Rem(0, 0), Store(Storage, 1, [0; 4])],
        &[X, Load(Storage, 0, 4), Image([1; 4])],
        &[X, Barrier, Store(Storage, 0, [1; 4])],
        &[X, Store(Storage, 0, [0; 4]), Y],
        &[X, Store(Shared, 0, [0; 4]), Store(Storage, 0, [0; 4])],
    ] {
        assert!(Kernel::new([1; 2], 0, ops).is_err());
    }
    let g = Grid::new([2; 2], [2; 2]).unwrap();
    let k = Kernel::new([2; 2], 0, &[Input(0), Store(Storage, 0, [0; 4])]).unwrap();
    assert_eq!(k.storage_bytes(g), Err(Error::InvalidAddress));
    let k = Kernel::new(
        [2; 2],
        0,
        &[Input(0), Rem(0, 37), Store(Storage, 1, [0; 4])],
    )
    .unwrap();
    assert_eq!(k.storage_bytes(g), Ok(37 * 16));
    let k = Kernel::new(
        [2; 2],
        2,
        &[X, Load(Shared, 0, 2), Store(Storage, 0, [1; 4])],
    )
    .unwrap();
    assert_eq!(k.storage_bytes(g), Err(Error::InvalidScratch));
}

#[test]
fn short_remainder_requires_an_exact_unsigned_numerator_bound() {
    let k = Kernel::new(
        [1, 1],
        0,
        &[
            X,
            Literal(5),
            Add(0, 1),
            Rem(2, 13),
            Store(Storage, 3, [0; 4]),
        ],
    )
    .unwrap();
    let grid = |x| Grid::new([x, 1], k.local()).unwrap();
    // At x=20 the largest numerator is 25, one less than 2*13.
    let fast = k.plan(grid(21), 1, 1).unwrap();
    let general = k.plan(grid(22), 1, 1).unwrap();
    assert!(fast.code().len() < general.code().len());
    assert_eq!(general.code(), k.code());
    assert_eq!(fast.storage_bytes(), 13 * 16);
    let raw = Kernel::new(
        [1, 1],
        0,
        &[Input(0), Rem(0, 13), Store(Storage, 1, [0; 4])],
    )
    .unwrap();
    assert_eq!(raw.plan(grid(1), 1, 1).unwrap().code(), raw.code());
}
#[test]
fn dense_write_proof_rejects_gaps_aliases_reads_and_early_peer_access() {
    let grid = Grid::new([3, 2], [4, 2]).unwrap();
    for stride in [11, 12, 13] {
        let k = Kernel::new(
            [4, 2],
            0,
            &[
                Y,
                Literal(stride),
                Mul(0, 1),
                X,
                Add(2, 3),
                Store(Storage, 4, [0; 4]),
            ],
        )
        .unwrap();
        assert_eq!(k.overwrites_storage(grid), stride == 12);
    }
    let rw = Kernel::new(
        [4, 2],
        0,
        &[
            Y,
            Literal(12),
            Mul(0, 1),
            X,
            Add(2, 3),
            Load(Storage, 4, 0),
            Store(Storage, 4, [5; 4]),
        ],
    )
    .unwrap();
    assert!(!rw.overwrites_storage(grid));
    let partial = Kernel::new(
        [4, 2],
        8,
        &[
            LocalX,
            Literal(0),
            Store(Shared, 0, [1; 4]),
            Barrier,
            Load(Shared, 0, 1),
            X,
            Store(Storage, 5, [4; 4]),
        ],
    )
    .unwrap();
    assert_eq!(
        headers(&partial)
            .iter()
            .filter(|(op, _)| *op == 0xd7874)
            .count(),
        2
    );
    let early = Kernel::new(
        [4, 2],
        8,
        &[
            LocalX,
            LocalY,
            Literal(4),
            Mul(1, 2),
            Add(0, 3),
            Load(Shared, 4, 2),
            Store(Shared, 4, [5; 4]),
            Barrier,
            X,
            Store(Storage, 8, [5; 4]),
        ],
    )
    .unwrap();
    assert_eq!(
        headers(&early)
            .iter()
            .filter(|(op, _)| *op == 0xd7874)
            .count(),
        2
    );
}

#[test]
fn scheduled_constant_runs_relocate_only_the_last_successor_header() {
    let mut ops = vec![X, Load(Storage, 0, 0), Literal(0.25f32.to_bits())];
    for _ in 0..48 {
        let prev = ops.len() - 1;
        ops.push(FMul(prev, 1));
        ops.push(FAdd(prev, prev + 1));
    }
    let result = ops.len() - 1;
    ops.push(Store(Storage, 0, [result; 4]));
    let k = Kernel::new([4, 1], 0, &ops).unwrap();
    let clauses = headers(&k);
    assert!(clauses.len() < 48);
    assert_eq!(
        clauses
            .iter()
            .filter(|(_, h)| h >> 35 & 31 != 0)
            .map(|(op, _)| *op)
            .collect::<Vec<_>>(),
        [0x61068, 0x61268]
    );
}

#[test]
fn independent_vec4_reads_overlap_but_stores_and_barriers_retire_every_slot() {
    let mut ops = vec![X];
    let mut roots = Vec::new();
    for offset in 0..8 {
        let n = ops.len();
        ops.extend([Literal(offset), Add(0, n)]);
        roots.push(ops.len());
        for lane in 0..4 {
            ops.push(Load(Storage, n + 1, lane));
        }
    }
    let mut sum = roots[0];
    for &src in &roots[1..] {
        ops.push(FAdd(sum, src));
        sum = ops.len() - 1;
    }
    ops.push(Store(Storage, 0, [sum; 4]));
    let k = Kernel::new([4, 1], 0, &ops).unwrap();
    let code = headers(&k);
    let mut inflight = [0u64; 6];
    let mut max = 0;
    let mut messages = 0;
    for (op, h) in code {
        let stage = (h >> 18) & 63;
        if op == 0x61068 {
            assert_eq!(stage % 4, 0);
            assert!((4..=48).contains(&stage) || stage == 56);
            let slot = (h >> 32 & 7) as usize;
            assert_eq!(inflight[slot], 0);
            assert!(
                inflight
                    .iter()
                    .all(|pending| pending & (15u64 << stage) == 0)
            );
            inflight[slot] = 15u64 << stage;
            messages += 1;
            max = max.max(inflight.iter().filter(|&&x| x != 0).count());
        } else if op == 0x61268 {
            assert_eq!(inflight, [0; 6]);
        }
        for (slot, w) in inflight.iter_mut().enumerate() {
            if h & (1 << (24 + slot)) != 0 {
                *w = 0;
            }
        }
    }
    assert_eq!((max, messages), (6, 8));
}

#[test]
fn same_address_peer_values_preserve_distinct_generations() {
    let mut ops = vec![LocalX, X];
    for lane in 0..4 {
        ops.push(Load(Shared, 0, lane));
    }
    ops.extend([Store(Shared, 0, [1; 4]), Barrier]);
    for lane in 0..4 {
        ops.push(Load(Shared, 0, lane));
    }
    ops.push(FAdd(8, 9));
    // Keep both old and new data live until the final store.
    ops.push(Store(Storage, 1, [2, 3, 4, 12]));
    let k = Kernel::new([4, 1], 4, &ops).unwrap();
    let h = headers(&k);
    let loads = h
        .iter()
        .filter(|(op, _)| *op == 0x610a0)
        .collect::<Vec<_>>();
    assert_eq!(loads.len(), 2);
    assert_ne!(loads[0].1 >> 18 & 63, loads[1].1 >> 18 & 63);
    assert_eq!(h.last().unwrap().1 >> 18 & 63, 4);
}

#[test]
fn narrow_kernels_encode_32_regs_and_wide_kernels_fall_back_to_64_regs() {
    let grid = Grid::new([1, 1], [4, 1]).unwrap();
    // Narrow kernel: small live set fits in r0..15 | r48..63 -> 32-reg split file (2 << 12).
    let narrow = Kernel::new(
        [4, 1],
        0,
        &[
            X,
            Load(Storage, 0, 0),
            Load(Storage, 0, 1),
            Load(Storage, 0, 2),
            Load(Storage, 0, 3),
            FAdd(1, 2),
            Store(Storage, 0, [5, 2, 3, 4]),
        ],
    )
    .unwrap();
    let job = narrow.plan(grid, 1, 1).unwrap().encode(launch()).unwrap();
    assert_eq!(u32at(&job, 208), 2 << 12);
    let _ = headers(&narrow);

    // Wide kernel: 24 simultaneously live scalar values exceed the 21 narrow
    // work registers and must fall back cleanly to 64-register mode (0 << 12).
    let mut ops = vec![X];
    let mut roots = Vec::new();
    for offset in 0..8 {
        let n = ops.len();
        ops.extend([Literal(offset), Add(0, n)]);
        let base = ops.len();
        for lane in 0..4 {
            ops.push(Load(Storage, n + 1, lane));
        }
        // Keep 3 lanes live per load -> 24 live scalars simultaneously.
        roots.extend([base, base + 1, base + 2]);
    }
    let mut sum = roots[0];
    for &src in &roots[1..] {
        ops.push(FAdd(sum, src));
        sum = ops.len() - 1;
    }
    ops.push(Store(Storage, 0, [sum; 4]));
    let wide = Kernel::new([4, 1], 0, &ops).unwrap();
    let job = wide.plan(grid, 1, 1).unwrap().encode(launch()).unwrap();
    assert_eq!(u32at(&job, 208), 0);
    let _ = headers(&wide);
}
