use g31_execution::{Address, AddressSpace, Chain, Error, Mapping};

fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 4,
        handle,
        generation: 12,
        gpu_va: (32 << 20) + 4096 * u64::from(handle),
        size: 4096,
        reservation: 1,
        bda: false,
    }
}

#[test]
fn bo_life_each_chain_covers_transitive_private_and_indirect_targets() {
    let mut space = AddressSpace::new(4);
    let mut add =
        |i, bda| Address::new(space.insert(Mapping { bda, ..mapping(i) }).unwrap(), 0, 64);
    let tiler = add(4, false);
    let fragment = add(5, false);
    let scratch = add(3, false);
    let shader = add(8, false);
    let _unbound = add(6, true);
    let table = add(7, true);
    let mut first = Chain::new(tiler);
    first.reference(tiler, shader, space.resolve(shader).unwrap());
    first.indirect(shader, scratch);
    first.indirect(tiler, scratch);
    first.indirect(scratch, shader);
    let checked = space.check(&first).unwrap();
    assert_eq!(checked.handles(), [3, 4, 8]);
    assert_eq!(checked.generations(), [12; 3]);
    assert_eq!(checked.sizes(), [4096; 3]);
    assert_eq!(checked.gpu_vas()[1], checked.jc());
    assert_eq!(checked.reservations().collect::<Vec<_>>(), [1; 3]);
    assert_eq!(checked.verify_handles(4, &[]), Err(Error::UncoveredAddress));
    assert_eq!(
        checked.verify_handles(4, &[4, 8]),
        Err(Error::UncoveredAddress)
    );
    assert_eq!(
        checked.verify_handles(4, &[4, 8, 8]),
        Err(Error::UncoveredAddress)
    );
    assert_eq!(
        checked.verify_handles(5, &[4, 8, 3]),
        Err(Error::ForeignFile)
    );
    checked.verify_handles(4, &[4, 8, 3]).unwrap();
    let mut last = Chain::new(fragment);
    last.uses_bda = true;
    last.indirect(table, scratch);
    let checked = space.check(&last).unwrap();
    assert_eq!(checked.handles(), [3, 5, 6, 7]);
    assert_eq!(
        checked.verify_handles(4, &[3, 5, 7]),
        Err(Error::UncoveredAddress)
    );
}

#[test]
fn stale_handle_domain_generation_and_relocation_rejected() {
    let mut space = AddressSpace::new(4);
    let key = space.insert(mapping(1)).unwrap();
    let root = Address::new(key, 0, 64);
    let candidate = mapping(2);
    let dst = Address::new(space.insert(candidate).unwrap(), 8, 40);
    let mut chain = Chain::new(root);
    chain.reference(root, dst, candidate.gpu_va);
    assert_eq!(space.check(&chain).unwrap_err(), Error::UncoveredAddress);
    let mut orphan = Chain::new(root);
    orphan.indirect(dst, root);
    assert_eq!(space.check(&orphan).unwrap_err(), Error::UnreachableAddress);
    let mut stale = Chain::new(root);
    stale.indirect(root, dst);
    space.remove(dst.bo).unwrap();
    space
        .insert(Mapping {
            generation: 13,
            ..candidate
        })
        .unwrap();
    assert_eq!(space.check(&stale).unwrap_err(), Error::StaleObject);
    assert_eq!(space.remove(dst.bo), Err(Error::StaleObject));
    assert_eq!(
        space.insert(Mapping {
            file: 2,
            ..candidate
        }),
        Err(Error::ForeignFile)
    );
    assert_eq!(
        space.insert(Mapping {
            handle: 3,
            ..candidate
        }),
        Err(Error::MappingConflict)
    );
    assert_eq!(
        space.resolve(Address::new(key, 10, u64::MAX)),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        space
            .check(&Chain::new(Address::new(key, 1, 64)))
            .unwrap_err(),
        Error::InvalidAlignment
    );
}

#[test]
fn clock_23_timestamp_requires_cycle_count() {
    let mut space = AddressSpace::new(4);
    let mut chain = Chain::new(Address::new(space.insert(mapping(1)).unwrap(), 0, 64));
    chain.writes_timestamp = true;
    assert_eq!(space.check(&chain).unwrap_err(), Error::MissingCycleCounter);
    chain.cycle_count = true;
    assert!(space.check(&chain).unwrap().cycle_count());
}

#[test]
fn mem_16_code_range_checks_start_end_and_pc_limits() {
    let m = Mapping {
        gpu_va: (1 << 32) - 4096,
        ..mapping(2)
    };
    assert_eq!(m.executable(4095, 1), Ok((1 << 32) - 1));
    assert_eq!(m.executable(4095, 2), Err(Error::InvalidRange));
    assert_eq!(m.executable(0, 0), Err(Error::InvalidRange));
    for gpu_va in [24 << 20, (48 << 20) - 16, 1 << 32, u64::MAX - 4095] {
        assert_eq!(
            Mapping { gpu_va, ..m }.executable(0, 4096),
            Err(Error::InvalidRange)
        );
    }
    assert_eq!(
        Mapping {
            gpu_va: 32 << 20,
            size: 16 << 20,
            ..m
        }
        .executable(0, 4096),
        Err(Error::InvalidRange)
    );
}

#[test]
fn data_mapping_must_fit_the_render_address_space() {
    let mut space = AddressSpace::new(4);
    for gpu_va in [0, (32 << 20) - 1, (1 << 32) - 4095, u64::MAX] {
        assert_eq!(
            space.insert(Mapping {
                gpu_va,
                ..mapping(1)
            }),
            Err(Error::InvalidRange)
        );
    }
    space
        .insert(Mapping {
            gpu_va: (1 << 32) - 4096,
            ..mapping(1)
        })
        .unwrap();
}
