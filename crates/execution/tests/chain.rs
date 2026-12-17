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
fn descriptor_index_preserves_collisions_cycles_implicit_roots_and_error_order() {
    let mut space = AddressSpace::new(4);
    let a = space.insert(mapping(1)).unwrap();
    let b = space
        .insert(Mapping {
            bda: true,
            ..mapping(2)
        })
        .unwrap();
    let c = space.insert(mapping(3)).unwrap();
    let root = Address::new(a, 0, 64);
    let narrow = Address::new(a, 0, 32);
    let inside = Address::new(a, 4, 4);
    let outside = Address::new(a, 4092, 4);
    let dynamic = Address::new(b, 64, 64);
    let leaf = Address::new(c, 8, 8);
    let stale = Address::new(
        g31_execution::Bo {
            generation: a.generation + 1,
            ..a
        },
        0,
        64,
    );
    for region in [
        None,
        Some(root),
        Some(Address::new(b, 0, 128)),
        Some(Address::new(b, 1, 127)),
        Some(Address::new(a, 8, 0)),
    ] {
        let new = || match region {
            None => Chain::new(root),
            Some(r) => Chain::with_descriptors(root, r, 1, 1).unwrap(),
        };
        let mut chain = new();
        chain.indirect(root, narrow);
        chain.indirect(narrow, inside);
        chain.indirect(inside, root);
        chain.indirect(root, outside);
        chain.indirect(dynamic, leaf);
        assert_eq!(space.check(&chain).unwrap_err(), Error::UnreachableAddress);
        chain.uses_bda = true;
        assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3]);
        chain.reference(inside, leaf, space.resolve(leaf).unwrap() + 1);
        assert_eq!(space.check(&chain).unwrap_err(), Error::UncoveredAddress);
        let mut two_errors = new();
        two_errors.reference(root, narrow, 0);
        two_errors.indirect(root, stale);
        assert_eq!(
            space.check(&two_errors).unwrap_err(),
            Error::UncoveredAddress
        );
        let mut stale_root = new();
        stale_root.indirect(root, stale);
        assert_eq!(space.check(&stale_root).unwrap_err(), Error::StaleObject);
        let mut implicit = new();
        implicit.uses_bda = true;
        implicit.indirect(Address::new(b, 4094, 4), leaf);
        assert_eq!(space.check(&implicit).unwrap_err(), Error::InvalidRange);
        // Implicit roots go onto the traversal stack in address order,
        // regardless of insertion order or which ones had a dense slot.
        let mut broken = new();
        broken.uses_bda = true;
        broken.indirect(dynamic, stale);
        broken.reference(Address::new(b, 0, 64), leaf, 0);
        assert_eq!(space.check(&broken).unwrap_err(), Error::StaleObject);
        let mut not_a_synonym = new();
        not_a_synonym.indirect(root, inside);
        not_a_synonym.indirect(narrow, leaf);
        assert_eq!(
            space.check(&not_a_synonym).unwrap_err(),
            Error::UnreachableAddress
        );
    }
}

#[test]
fn shared_proofs_only_pin_the_original_mapping_set_through_retirement() {
    use std::sync::Arc;
    let mut space = AddressSpace::new(4);
    let head = Address::new(space.insert(mapping(1)).unwrap(), 0, 64);
    let source = Address::new(space.insert(mapping(2)).unwrap(), 64, 128);
    space
        .insert(Mapping {
            bda: true,
            ..mapping(3)
        })
        .unwrap();
    let mut space = Arc::new(space);
    let mut vt = Chain::new(head);
    let mut fs = Chain::new(source);
    let va = space.resolve(source).unwrap();
    vt.reference(head, source, va);
    fs.uses_bda = true;
    let a = space.check_shared(&vt).unwrap();
    let b = space.check_shared(&fs).unwrap();
    assert!(Arc::get_mut(&mut space).is_none());
    // A later faulty graph must not acquire the proof of the first one.
    vt.reference(head, source, va + 4);
    assert_eq!(
        space.check_shared(&vt).unwrap_err(),
        Error::UncoveredAddress
    );
    drop(space);
    drop(vt);
    drop(fs);
    let (a, b) = std::thread::spawn(move || (a, b)).join().unwrap();
    assert_eq!(a.handles(), [1, 2]);
    assert_eq!(b.handles(), [2, 3]);
    assert_eq!(a.gpu_vas(), [mapping(1).gpu_va, mapping(2).gpu_va]);
    assert_eq!(a.generations(), [12, 12]);
    assert_eq!(b.sizes(), [4096, 4096]);
    assert_eq!(b.jc(), va);
    assert!(a.verify_handles(4, b.handles()).is_err());
    assert!(b.verify_handles(7, b.handles()).is_err());
    drop(a);
    assert_eq!(b.reservations().collect::<Vec<_>>(), [1, 1]);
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
fn physical_coverage_matches_fixed_point_with_cycles_holes_and_stale_edges() {
    // Compute reachability independently of both the work list and GEM order.
    // Every mask also leaves private, unrelated memory outside the result.
    for mask in 0..256u32 {
        let mut space = AddressSpace::new(4);
        let mut wanted = [false; 16];
        let mut nodes = [Address::new(mapping(1).bo(), 0, 64); 16];
        for i in (0..16).rev() {
            let bda = i < 8 && mask & (1 << i) != 0;
            let m = Mapping {
                bda,
                ..mapping(i as u32 + 1)
            };
            nodes[i] = Address::new(space.insert(m).unwrap(), 0, 64);
            wanted[i] = bda;
        }
        let mut chain = Chain::new(nodes[8]);
        chain.uses_bda = true;
        wanted[8] = true;
        let mut edges = vec![(8, 10), (10, 8)];
        for (i, &required) in wanted.iter().take(8).enumerate() {
            if required {
                edges.push((i, 9 + ((i + mask as usize) % 6)));
            }
        }
        for &(i, j) in &edges {
            chain.reference(nodes[i], nodes[j], space.resolve(nodes[j]).unwrap());
            chain.indirect(nodes[j], nodes[i]);
        }
        loop {
            let before = wanted;
            for &(i, j) in &edges {
                if before[i] || before[j] {
                    wanted[i] = true;
                    wanted[j] = true
                }
            }
            if before == wanted {
                break;
            }
        }
        let expect: Vec<_> = (0..16)
            .filter(|&i| wanted[i])
            .map(|i| nodes[i].bo.handle)
            .collect();
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.handles(), expect);
        for i in 0..expect.len() {
            let mut incomplete = expect.clone();
            incomplete.swap_remove(i);
            assert_eq!(
                checked.verify_handles(4, &incomplete),
                Err(Error::UncoveredAddress)
            );
        }
        if let Some(i) = (0..8).find(|&i| wanted[i]) {
            let leaf = nodes[i];
            chain.indirect(nodes[8], Address::new(leaf.bo, 4095, 2));
            assert_eq!(space.check(&chain).unwrap_err(), Error::InvalidRange);
            let mut wrong = Chain::new(nodes[8]);
            wrong.uses_bda = true;
            wrong.reference(nodes[8], leaf, space.resolve(leaf).unwrap() + 4);
            assert_eq!(space.check(&wrong).unwrap_err(), Error::UncoveredAddress);
            space.remove(leaf.bo).unwrap();
            space
                .insert(Mapping {
                    bda: true,
                    generation: 13,
                    ..mapping(i as u32 + 1)
                })
                .unwrap();
            assert_eq!(space.check(&wrong).unwrap_err(), Error::StaleObject);
        }
    }
}

#[test]
fn expanded_primitives_check_every_attribute_and_aligned_prefix() {
    let table = Address::new(mapping(1).bo(), 320, 32);
    for (n, gs) in [(1, false), (2, false), (1, true), (2, true), (3, true)] {
        for lanes in 1..=4 {
            let stride = lanes as u64 * 16;
            let first = 3 * n;
            let at = u64::from(first) * stride;
            let size = at + u64::from(n) * stride;
            let data = Mapping { size, ..mapping(2) };
            let mut space = AddressSpace::new(table.bo.file);
            space.insert(mapping(1)).unwrap();
            space.insert(data).unwrap();
            let attrs = (0..lanes)
                .map(|i| (191 << 22) | (1 << 9) | (((at & 63) + 16 * i as u64) << 32))
                .collect::<Vec<_>>();
            let words = [
                (data.gpu_va + (at & !63)) | 1,
                stride | (((at & 63) + stride * u64::from(n)) << 32),
            ];
            let check = |bo, base, count, desc, attrs: &[u64]| {
                let mut chain = Chain::new(table);
                if gs {
                    chain.geometry_stream(table, bo, base, count, desc, attrs)?;
                } else {
                    chain.polygon_stream(table, bo, base, count, desc, attrs)?;
                }
                Ok::<_, Error>(chain)
            };
            if gs && lanes != 3 {
                assert!(check(data, first, n, words, &attrs).is_err());
                continue;
            }
            if n == 3 {
                assert!(
                    Chain::new(table)
                        .polygon_stream(table, data, first, n, words, &attrs)
                        .is_err()
                );
            }
            let chain = check(data, first, n, words, &attrs).unwrap();
            assert_eq!(space.check(&chain).unwrap().handles(), [1, 2]);
            for count in [0, 4, u32::MAX] {
                assert!(check(data, first, count, words, &attrs).is_err());
            }
            assert!(check(data, first - 1, n, words, &attrs).is_err());
            assert!(
                check(
                    Mapping {
                        size: size - 1,
                        ..data
                    },
                    first,
                    n,
                    words,
                    &attrs
                )
                .is_err()
            );
            assert!(check(data, first, n, words, &[]).is_err());
            assert!(check(data, first, n, words, &[0; 5]).is_err());
            for i in 0..lanes {
                for bit in [0, 9, 22, 32, 36, 63] {
                    let mut bad = attrs.clone();
                    bad[i] ^= 1 << bit;
                    assert!(check(data, first, n, words, &bad).is_err());
                }
            }
            space.remove(data.bo()).unwrap();
            space
                .insert(Mapping {
                    generation: 45,
                    ..data
                })
                .unwrap();
            assert!(space.check(&chain).is_err());
        }
    }
}

#[test]
fn vertex_stream_tracks_prefix_stride_and_final_vertex_range() {
    let input = Mapping {
        size: 172,
        ..mapping(2)
    };
    let mut space = AddressSpace::new(input.file);
    let table = Address::new(space.insert(mapping(1)).unwrap(), 320, 32);
    let id = space.insert(input).unwrap();
    let words = [(input.gpu_va + 64) | 1, 4 | (108u64 << 32)];
    let make = |buffer: Mapping, first, count, stride, desc| {
        let mut chain = Chain::new(table);
        chain.vertex_stream(table, buffer, first, count, stride, desc)?;
        Ok::<_, Error>(chain)
    };
    let valid = make(input, 17, 26, 4, words).unwrap();
    assert_eq!(space.check(&valid).unwrap().handles(), [1, 2]);
    for (first, count, stride) in [
        (17, 0, 4),
        (17, 27, 4),
        (16, 26, 4),
        (17, 26, 0),
        (17, 26, 2),
        (u32::MAX, 26, 4),
        (17, 65536, 4),
    ] {
        assert!(make(input, first, count, stride, words).is_err());
    }
    for bit in [0, 1, 6, 7, 32, 34, 63] {
        for field in 0..2 {
            let mut bad = words;
            bad[field] ^= 1 << bit;
            assert!(make(input, 17, 26, 4, bad).is_err());
        }
    }
    assert!(make(Mapping { size: 171, ..input }, 17, 26, 4, words).is_err());
    assert!(make(Mapping { file: 9, ..input }, 17, 26, 4, words).is_err());
    assert!(make(Mapping { handle: 1, ..input }, 17, 26, 4, words).is_err());
    space.remove(id).unwrap();
    space
        .insert(Mapping {
            generation: input.generation + 1,
            ..input
        })
        .unwrap();
    assert_eq!(space.check(&valid).unwrap_err(), Error::StaleObject);
}

#[test]
fn primitive_streams_use_only_the_inclusive_vertex_count_and_their_own_stride() {
    for count in 1usize..=3 {
        for stride in [2u32, 16, 32, 48] {
            let bytes = count as u64 * u64::from(stride);
            let storage = Mapping {
                size: 1856 + bytes,
                ..mapping(1)
            };
            let mut space = AddressSpace::new(storage.file);
            let bo = space.insert(storage).unwrap();
            let table = Address::new(bo, 768, 32);
            let data = Address::new(bo, 1856, bytes);
            let descriptor = [
                (storage.gpu_va + 1856) | 1,
                (bytes << 32) | u64::from(stride),
            ];
            let root = Address::new(bo, 0, 192);
            let mut chain = Chain::new(root);
            chain.indirect(root, table);
            chain
                .primitive_stream(table, data, count, stride, descriptor)
                .unwrap();
            assert!(space.check(&chain).is_ok());
            space.remove(bo).unwrap();
            space
                .insert(Mapping {
                    size: storage.size - 1,
                    ..storage
                })
                .unwrap();
            assert_eq!(space.check(&chain).unwrap_err(), Error::InvalidRange);
            for (addr, n, pitch, words) in [
                (
                    Address {
                        offset: 833,
                        ..data
                    },
                    count,
                    stride,
                    descriptor,
                ),
                (
                    Address {
                        offset: 768,
                        ..data
                    },
                    count,
                    stride,
                    descriptor,
                ),
                (
                    Address {
                        bytes: bytes + 1,
                        ..data
                    },
                    count,
                    stride,
                    descriptor,
                ),
                (
                    Address {
                        bo: mapping(2).bo(),
                        ..data
                    },
                    count,
                    stride,
                    descriptor,
                ),
                (data, count + 1, stride, descriptor),
                (data, count, stride + 1, descriptor),
                (data, count, stride, [descriptor[0] ^ 2, descriptor[1]]),
                (
                    data,
                    count,
                    stride,
                    [descriptor[0], descriptor[1] ^ (1 << 32)],
                ),
            ] {
                assert!(
                    chain
                        .primitive_stream(table, addr, n, pitch, words)
                        .is_err()
                );
            }
        }
    }
}

#[test]
fn blend_pc_and_return_cover_the_exact_fragment_tail_and_blend_executable() {
    let code = Mapping {
        gpu_va: (1 << 32) - 4096,
        ..mapping(7)
    };
    let mut space = AddressSpace::new(code.file);
    let shader = space.insert(code).unwrap();
    let rsd = Address::new(space.insert(mapping(1)).unwrap(), 512, 192);
    let fs = Address::new(shader, 256, 176);
    let blend = Address::new(shader, 4096 - 128, 128);
    let pc = code.gpu_va + blend.offset;
    let ret = fs.offset + 48;
    let packed = pc << 32 | (code.gpu_va + ret);
    for (tail, words) in [(Some(ret), packed), (None, pc << 32)] {
        let mut chain = Chain::new(rsd);
        chain
            .blend_shader(rsd, code, fs, blend, tail, words)
            .unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), [1, 7]);
    }
    let check = |bo, fragment, program, tail, words| {
        let mut chain = Chain::new(rsd);
        let result = chain.blend_shader(rsd, bo, fragment, program, tail, words);
        if result.is_err() {
            // Validation is atomic. A bad return cannot leave an extra edge.
            assert_eq!(space.check(&chain).unwrap().handles(), [1]);
        }
        result
    };
    for bad in [1, 4, 8, 16, 1 << 32, 8 << 32, 16 << 32, 1 << 63] {
        assert!(check(code, fs, blend, Some(ret), packed ^ bad).is_err());
    }
    for off in [
        fs.offset - 16,
        fs.offset,
        ret + 8,
        ret + 16,
        fs.offset + fs.bytes,
        blend.offset,
    ] {
        assert!(check(code, fs, blend, Some(off), pc << 32 | (code.gpu_va + off)).is_err());
    }
    assert!(check(code, fs, blend, None, packed).is_err());
    assert!(check(code, fs, blend, Some(ret), pc << 32).is_err());
    for shader in [
        Address {
            offset: fs.offset,
            ..blend
        },
        Address {
            bytes: 112,
            ..blend
        },
        Address {
            bytes: 144,
            ..blend
        },
        Address {
            offset: blend.offset + 8,
            ..blend
        },
        Address {
            bo: mapping(8).bo(),
            ..blend
        },
    ] {
        assert!(check(code, fs, shader, Some(ret), packed).is_err());
    }
    for bad in [
        Mapping {
            gpu_va: code.gpu_va + (1 << 32),
            ..code
        },
        Mapping {
            generation: 13,
            ..code
        },
        Mapping {
            gpu_va: code.gpu_va + 16,
            ..code
        },
        Mapping {
            size: 1 << 24,
            ..code
        },
    ] {
        assert!(check(bad, fs, blend, Some(ret), packed).is_err());
    }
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

#[test]
fn coincident_ranges_and_shared_inputs_retain_each_source_and_every_edge() {
    let mut space = AddressSpace::new(4);
    let root = Address::new(space.insert(mapping(1)).unwrap(), 0, 64);
    let bo = space.insert(mapping(3)).unwrap();
    let short = Address::new(bo, 64, 32);
    let long = Address::new(bo, 64, 128);
    let overlapping = Address::new(bo, 80, 32);
    let last = Address::new(space.insert(mapping(7)).unwrap(), 4092, 4);
    let direct = |c: &mut Chain, src, dst| c.reference(src, dst, space.resolve(dst).unwrap());
    let mut c = Chain::new(root);
    // Insertion order differs from address order. A shared start or
    // overlapping byte span must not imply reachability of another source.
    c.indirect(overlapping, last);
    direct(&mut c, long, last);
    c.indirect(short, root);
    direct(&mut c, root, short);
    assert_eq!(space.check(&c).unwrap_err(), Error::UnreachableAddress);
    direct(&mut c, root, long);
    assert_eq!(space.check(&c).unwrap_err(), Error::UnreachableAddress);
    c.indirect(long, overlapping);
    c.indirect(overlapping, short);
    direct(&mut c, short, last);
    assert_eq!(space.check(&c).unwrap().handles(), [1, 3, 7]);
    // Rechecking a graph must include edges appended after a successful
    // proof, even if another input already reached this same leaf.
    c.reference(short, last, space.resolve(last).unwrap() - 4);
    assert_eq!(space.check(&c).unwrap_err(), Error::UncoveredAddress);
}
