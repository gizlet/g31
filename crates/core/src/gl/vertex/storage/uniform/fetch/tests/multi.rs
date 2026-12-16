use super::*;

const PAIR: [UniformRead<'static>; 2] = [
    UniformRead {
        binding: 0,
        size: 16,
        offsets: &[0],
        lanes: &[0],
    },
    UniformRead {
        binding: 1,
        size: 16,
        offsets: &[4],
        lanes: &[1],
    },
];

fn pair() -> (Binding, [Store; 2]) {
    let mut c = Binding::new(Client::Es, Group::default());
    let stores = std::array::from_fn(|i| {
        bind(&mut c, i as u32, 31 - i as u32, None).unwrap();
        let store = c.inputs.uniform.generic.clone().unwrap();
        lock(&store).resize(16).unwrap();
        store
    });
    (c, stores)
}

#[test]
fn overlapping_blocks_coalesce_by_store_and_physical_word() {
    let mut c = Binding::new(Client::Es, Group::default());
    bind(&mut c, 0, 11, Some((16, 32))).unwrap();
    bind(&mut c, 1, 11, Some((32, 32))).unwrap();
    let store = c.inputs.uniform.generic.clone().unwrap();
    {
        let mut data = lock(&store);
        data.resize(64).unwrap();
        for at in [16, 32, 36] {
            data.data[at..at + 4].copy_from_slice(&(at as u32).to_ne_bytes());
        }
    }
    let inputs = [
        UniformRead {
            binding: 0,
            size: 32,
            offsets: &[16, 0, 16],
            lanes: &[2, 0, 3],
        },
        UniformRead {
            binding: 1,
            size: 32,
            offsets: &[4, 0],
            lanes: &[1, 2],
        },
        UniformRead::default(),
    ];
    let mut dst = [-1.; 5];
    let mut captures = 0;
    gather_with(&c, &inputs, &mut dst, |s, start| {
        captures += 1;
        assert_eq!(s.addresses, [16, 32, 36]);
        assert_eq!(s.values, [16, 32, 36]);
        lock(&store).data.fill(0);
        s.resolve(start)
    })
    .unwrap();
    assert_eq!(captures, 1);
    assert_eq!(dst.map(f32::to_bits), [16, 36, 32, 32, (-1f32).to_bits()]);

    // Keep the second logical block in bounds even when all its selected
    // words are also reachable through a shorter alias of the same store.
    lock(&store).resize(48).unwrap();
    let before = dst;
    assert_eq!(
        gather_uniforms(&c, &inputs, &mut dst),
        Err(INVALID_OPERATION)
    );
    assert_eq!(dst, before);
}

#[test]
fn invalid_second_input_prevents_wait_and_keeps_the_entire_result() {
    let (c, stores) = pair();
    let second = PAIR[1];
    let mut dst = [-9.; 2];
    let mut check = |read, err| {
        assert_eq!(
            gather_with(&c, &[PAIR[0], read], &mut dst, |_, _| panic!(
                "wait before validation"
            )),
            Err(err)
        );
        assert_eq!(dst, [-9.; 2]);
        assert!(stores.iter().all(|store| store.try_lock().is_ok()));
    };
    check(
        UniformRead {
            binding: 72,
            ..second
        },
        INVALID_VALUE,
    );
    for bad in [
        UniformRead {
            binding: 2,
            ..second
        },
        UniformRead { size: 17, ..second },
        UniformRead {
            offsets: &[2],
            ..second
        },
        UniformRead {
            offsets: &[16],
            ..second
        },
        UniformRead {
            lanes: &[],
            ..second
        },
        UniformRead {
            lanes: &[0],
            ..second
        },
        UniformRead {
            lanes: &[2],
            ..second
        },
    ] {
        check(bad, INVALID_OPERATION);
    }
    lock(&stores[1]).resize(8).unwrap();
    check(second, INVALID_OPERATION);
}

#[test]
fn two_stores_share_a_deadline_and_publish_only_after_the_last_result() {
    for error in [None, Some(OUT_OF_MEMORY), Some(CONTEXT_LOST)] {
        let (c, stores) = pair();
        lock(&stores[0]).data[..4].copy_from_slice(&2.5f32.to_ne_bytes());
        lock(&stores[1]).data[4..8].copy_from_slice(&(-3.25f32).to_ne_bytes());
        let mut first = None;
        let mut second = false;
        let mut dst = [-1.; 2];
        let outcome = gather_with(&c, &PAIR, &mut dst, |s, start| {
            assert!(c.objects.try_lock().is_ok());
            if let Some(begin) = first {
                assert_eq!(begin, start);
                second = true;
                match error {
                    Some(CONTEXT_LOST) => c.inputs.storage.failed.store(true, Ordering::Release),
                    Some(e) => return Err(e),
                    None => (),
                }
            } else {
                first = Some(start);
                // Both captures must already be complete before the first wait.
                for store in &stores {
                    store.try_lock().unwrap().data.fill(0);
                }
            }
            s.resolve(start)
        });
        assert!(second);
        assert_eq!(outcome, error.map_or(Ok(()), Err));
        assert_eq!(
            dst,
            if error.is_some() {
                [-1.; 2]
            } else {
                [2.5, -3.25]
            }
        );
        assert_eq!(
            c.inputs.storage.failed.load(Ordering::Acquire),
            error == Some(CONTEXT_LOST)
        );
    }
}

#[test]
fn concurrent_paired_updates_cannot_split_the_snapshot() {
    let (c, mut stores) = pair();
    let mut inputs = PAIR;
    // The same address order as glCopyBufferSubData, independent of names.
    stores.sort_unstable_by_key(Arc::as_ptr);
    let ready = Arc::new(std::sync::Barrier::new(2));
    let go = ready.clone();
    let writer = std::thread::spawn(move || {
        go.wait();
        for n in 1..=256u32 {
            let mut a = lock(&stores[0]);
            let mut b = lock(&stores[1]);
            a.data.as_chunks_mut::<4>().0.fill(n.to_ne_bytes());
            std::thread::yield_now();
            b.data.as_chunks_mut::<4>().0.fill(n.to_ne_bytes());
        }
    });
    ready.wait();
    let mut dst = [-1.; 2];
    for _ in 0..256 {
        inputs.swap(0, 1);
        gather_uniforms(&c, &inputs, &mut dst).unwrap();
        assert_eq!(dst[0].to_bits(), dst[1].to_bits());
    }
    writer.join().unwrap();
    gather_uniforms(&c, &inputs, &mut dst).unwrap();
    assert_eq!(dst.map(f32::to_bits), [256, 256]);
}
