//! Real glslang raw and optimized SPIR-V and an assembled pre-1.5
//! specialization. Non-uniform broadcasts are compiler negatives only.
use g31_compiler::ballot::{self, Error, Features, Module, Operation, Source};
fn words(name: &str, env: &str, mode: &str) -> Vec<u32> {
    let src = std::fs::read(format!(
        "{}/tests/shaders/ballot/{name}-vulkan{env}-{mode}.spv",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    assert!(src.len().is_multiple_of(4));
    src.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn all() -> Features {
    Features {
        basic: true,
        ballot: true,
        dynamic_id: true,
        extended_types: true,
        int8: true,
        int16: true,
        int64: true,
        float16: true,
        maintenance4: true,
    }
}
fn expected(name: &str) -> Module {
    let types = name == "types";
    let dynamic = name != "fixed";
    Module {
        set: 0,
        binding: 0,
        local_x: 8,
        stride: if types { 64 } else { 128 },
        push_bytes: if types { 4 } else { 8 },
        declared_push_mask: if types {
            1
        } else if dynamic {
            3
        } else {
            2
        },
        source: if dynamic {
            Source::Push { offset: 0 }
        } else {
            Source::Constant(1)
        },
        operation: if types {
            Operation::Packed {
                xor: [0xff00807f, 0x9876ffff, 0x80007e01, 0x80000000, 0x60000007],
            }
        } else {
            Operation::Ballot { xor: 0xabcd0000 }
        },
        requires: Features {
            basic: true,
            ballot: true,
            dynamic_id: dynamic,
            extended_types: types,
            int8: types,
            int16: types,
            float16: types,
            int64: types,
            maintenance4: false,
        },
    }
}

fn fixed(mode: &str) -> Module {
    Module {
        declared_push_mask: if mode == "raw" { 3 } else { 2 },
        ..expected("fixed")
    }
}

#[test]
fn verified_modules() {
    let mut entries = 0;
    for name in ["ballot", "types", "fixed", "nonuniform"] {
        for env in ["1.1", "1.2", "1.3"] {
            if env == "1.1" && name != "fixed" {
                continue;
            }
            for mode in ["opt", "raw"] {
                let w = words(name, env, mode);
                let result = ballot::compile(&w, "main", &[], all());
                assert_eq!(
                    result,
                    if name == "nonuniform" {
                        Err(Error::NonUniformId)
                    } else if name == "fixed" {
                        Ok(fixed(mode))
                    } else {
                        Ok(expected(name))
                    }
                );
                entries += 1;
            }
        }
    }
    assert_eq!(entries, 18);
}

fn ops(w: &[u32], op: u16) -> impl Iterator<Item = usize> + '_ {
    let mut i = 5;
    std::iter::from_fn(move || {
        while i < w.len() {
            let at = i;
            i += (w[i] >> 16) as usize;
            if w[at] as u16 == op {
                return Some(at);
            }
        }
        None
    })
}
fn first(w: &[u32], op: u16) -> usize {
    ops(w, op).next().unwrap()
}
fn bad(w: &[u32], at: usize, value: u32) {
    let mut changed = w.to_vec();
    assert_ne!(changed[at], value);
    changed[at] = value;
    assert!(
        ballot::compile(&changed, "main", &[], all()).is_err(),
        "word {at} value {value}"
    );
}

#[test]
fn enabled_features_are_independent_of_supported_spirv_grammar() {
    let fixed = words("fixed", "1.1", "opt");
    let dynamic = words("ballot", "1.2", "opt");
    let packed = words("types", "1.2", "opt");
    let base = Features {
        basic: true,
        ballot: true,
        ..Default::default()
    };
    assert_eq!(
        ballot::compile(&fixed, "main", &[], base).unwrap(),
        expected("fixed")
    );
    assert_eq!(
        ballot::compile(&dynamic, "main", &[], base),
        Err(Error::Missing("subgroupBroadcastDynamicId"))
    );
    for (field, f) in [
        (
            "VK_SUBGROUP_FEATURE_BASIC_BIT",
            Features {
                basic: false,
                ..all()
            },
        ),
        (
            "VK_SUBGROUP_FEATURE_BALLOT_BIT",
            Features {
                ballot: false,
                ..all()
            },
        ),
        (
            "subgroupBroadcastDynamicId",
            Features {
                dynamic_id: false,
                ..all()
            },
        ),
        (
            "shaderSubgroupExtendedTypes",
            Features {
                extended_types: false,
                ..all()
            },
        ),
        (
            "shaderInt8",
            Features {
                int8: false,
                ..all()
            },
        ),
        (
            "shaderInt16",
            Features {
                int16: false,
                ..all()
            },
        ),
        (
            "shaderFloat16",
            Features {
                float16: false,
                ..all()
            },
        ),
        (
            "shaderInt64",
            Features {
                int64: false,
                ..all()
            },
        ),
    ] {
        assert_eq!(
            ballot::compile(&packed, "main", &[], f),
            Err(Error::Missing(field))
        );
        assert_eq!(
            expected("types").check_features(f),
            Err(Error::Missing(field))
        );
    }
    let mut v14 = dynamic;
    v14[1] = 0x10400; // same full interface, but the ID must be a constant
    assert_eq!(
        ballot::compile(&v14, "main", &[], all()),
        Err(Error::DynamicIdBeforeSpirv15)
    );
}

#[test]
fn aliases_are_evaluated_at_their_actual_load_with_nonuniform_mutations_rejected() {
    for mode in ["opt", "raw"] {
        let w = words("ballot", "1.2", mode);
        let broadcast = first(&w, 337);
        let from = w[broadcast + 5];
        let ty = w[broadcast + 1];
        let lane = w[ops(&w, 61).nth(1).unwrap() + 2];
        let mut renamed = w.clone();
        renamed[3] += 1;
        renamed[broadcast + 5] = w[3];
        renamed.splice(broadcast..broadcast, [4 << 16 | 83, ty, w[3], from]);
        assert_eq!(
            ballot::reflect(&renamed, "main", &[]).unwrap(),
            expected("ballot")
        );
        renamed[broadcast + 3] = lane;
        assert_eq!(
            ballot::reflect(&renamed, "main", &[]),
            Err(Error::NonUniformId)
        );
        if mode == "raw" {
            let load = ops(&w, 61).find(|&i| w[i + 2] == from).unwrap();
            let local = w[load + 3];
            for before in [true, false] {
                let mut reassigned = w.clone();
                let at = if before { load } else { load + 4 };
                reassigned.splice(at..at, [3 << 16 | 62, local, lane]);
                // The extract argument is independently loaded later. A
                // redefinition after broadcast cannot alter the previous
                // SSA value but cannot smuggle in a new extract index either.
                assert_eq!(
                    ballot::reflect(&reassigned, "main", &[]),
                    Err(if before {
                        Error::NonUniformId
                    } else {
                        Error::UnsupportedSource
                    })
                );
            }
        }
    }
}

#[test]
fn masks_counts_and_record_layout_are_proved_before_selecting_an_operation() {
    let w = words("ballot", "1.3", "opt");
    for capability in ops(&w, 17) {
        let mut missing = w.clone();
        missing.drain(capability..capability + 2);
        assert!(ballot::reflect(&missing, "main", &[]).is_err());
    }
    for field in ops(&w, 72).filter(|&i| w[i + 3] == 35) {
        bad(&w, field + 4, w[field + 4] + 4);
    }
    for array in ops(&w, 71).filter(|&i| w[i + 2] == 6) {
        bad(&w, array + 3, w[array + 3] + 4);
    }
    for code in 337..=344 {
        for at in ops(&w, code) {
            bad(&w, at + 3, w[first(&w, 61) + 2]);
        }
    }
    for at in ops(&w, 342) {
        bad(&w, at + 4, (w[at + 4] + 1) % 3);
        bad(&w, at + 4, 3);
    }
    let first = first(&w, 62);
    let second = ops(&w, 62).nth(1).unwrap();
    bad(&w, second + 1, w[first + 1]);
    bad(&w, second + 2, w[first + 2]);
    let broken = ops(&w, 65).find(|&i| w[i] >> 16 == 8).unwrap();
    bad(&w, broken + 7, w[broken + 6]);
    let mut extra = w.clone();
    extra.splice(first..first, w[first..first + 3].iter().copied());
    assert!(ballot::reflect(&extra, "main", &[]).is_err());
}

#[test]
fn packed_broadcast_preserves_type_shape_64_bit_order_and_payload_parameters() {
    let w = words("types", "1.2", "opt");
    for i in ops(&w, 17) {
        let mut missing = w.clone();
        missing.drain(i..i + 2);
        assert!(ballot::reflect(&missing, "main", &[]).is_err());
    }
    let broadcasts = ops(&w, 337).collect::<Vec<_>>();
    assert_eq!(broadcasts.len(), 4);
    bad(&w, broadcasts[0] + 1, w[broadcasts[1] + 1]);
    bad(&w, broadcasts[2] + 4, w[broadcasts[1] + 4]);
    bad(&w, broadcasts[3] + 5, w[first(&w, 61) + 2]);
    let lo = first(&w, 81);
    bad(&w, lo + 4, 1);
    let mut modified = w;
    let pair = first(&modified, 80);
    modified.swap(pair + 3, pair + 4);
    let swapped = ballot::reflect(&modified, "main", &[]).unwrap();
    let Operation::Packed { xor } = swapped.operation else {
        panic!()
    };
    assert_eq!((xor[3], xor[4]), (0x6000_0007, 0x8000_0000));
    let tag = ops(&modified, 43)
        .find(|&i| modified[i + 3] == 0xff00807f)
        .unwrap();
    modified[tag + 3] = 0x12345678;
    let Operation::Packed { xor } = ballot::reflect(&modified, "main", &[]).unwrap().operation
    else {
        panic!()
    };
    assert_eq!(xor[0], 0x12345678);
}

#[test]
fn source_lane_is_validated_per_instance_and_never_wrapped() {
    for mask in 1..16 {
        for source in [0, 1, 2, 3, 4, 7, u32::MAX] {
            for name in ["ballot", "fixed", "types"] {
                let program = expected(name);
                let lane = if name == "fixed" { 1 } else { source };
                let want = if lane < 4 && mask & (1 << lane) != 0 {
                    Ok(lane)
                } else {
                    Err(Error::InactiveOrOutOfBoundsLane)
                };
                assert_eq!(program.source_lane(&[source, 5], mask), want);
            }
        }
    }
    assert!(expected("types").source_lane(&[], 15).is_err());
    assert!(expected("fixed").source_lane(&[], 16).is_err());
}

#[test]
fn all_truncations_and_extreme_words_are_bounded() {
    for name in ["fixed", "ballot", "types", "nonuniform"] {
        for mode in ["raw", "opt"] {
            let mut w = words(name, "1.2", mode);
            for n in 0..w.len() {
                assert!(ballot::reflect(&w[..n], "main", &[]).is_err());
            }
            for i in 0..w.len() {
                let original = w[i];
                for v in [0, u32::MAX] {
                    w[i] = v;
                    if let Ok(m) = ballot::reflect(&w, "main", &[]) {
                        assert!((1..=64).contains(&m.local_x));
                        assert!(matches!(m.stride, 64 | 128));
                        assert!(matches!(m.push_bytes, 4 | 8));
                    }
                }
                w[i] = original;
            }
        }
    }
}

#[test]
fn specialization_of_an_immediate_and_of_the_workgroup_do_not_change_uniformity() {
    let old = words("assembly", "1.1", "opt");
    for lane in 0..4 {
        let mut plan = expected("fixed");
        plan.source = Source::Constant(lane);
        let enabled = Features {
            basic: true,
            ballot: true,
            ..Default::default()
        };
        assert_eq!(
            ballot::compile(&old, "main", &[[29, lane]], enabled),
            Ok(plan)
        );
    }
    assert_eq!(
        ballot::reflect(&old, "main", &[[29, 4]]),
        Err(Error::InactiveOrOutOfBoundsLane)
    );
    for mode in ["raw", "opt"] {
        let dynamic = words("specialized", "1.3", mode);
        for width in 1..=64 {
            let mut plan = expected("ballot");
            plan.local_x = width;
            plan.requires.maintenance4 = true;
            assert_eq!(
                ballot::compile(&dynamic, "main", &[[5, width]], all()),
                Ok(plan)
            );
        }
        let disabled = Features {
            maintenance4: false,
            ..all()
        };
        assert_eq!(
            ballot::compile(&dynamic, "main", &[], disabled),
            Err(Error::Missing("maintenance4"))
        );
        for invalid in [&[[5, 0]][..], &[[5, 65]], &[[5, 4], [5, 4]], &[[0, 1]]] {
            assert!(ballot::reflect(&dynamic, "main", invalid).is_err());
        }
    }
}

#[test]
fn ids_reaching_broadcast_via_ssa_and_direct_specialization_have_distinct_gates() {
    let base = Features {
        basic: true,
        ballot: true,
        ..Default::default()
    };
    for mode in ["raw", "opt"] {
        let explicit = words("static-spec", "1.2", mode);
        assert_eq!(
            ballot::compile(&explicit, "main", &[], base),
            Ok(fixed(mode))
        );
        for lane in 0..4 {
            let mut plan = fixed(mode);
            plan.source = Source::Constant(lane);
            assert_eq!(
                ballot::compile(&explicit, "main", &[[29, lane]], base),
                Ok(plan)
            );
        }
        assert_eq!(
            ballot::reflect(&explicit, "main", &[[29, 4]]),
            Err(Error::InactiveOrOutOfBoundsLane)
        );
        assert!(ballot::reflect(&explicit, "main", &[[29, 1], [29, 2]]).is_err());

        // glslang's optimizer folds the Function load to a constant.
        // Both compute lane one. Only the actual operand controls the gate.
        let runtime = words("runtime-constant", "1.2", mode);
        let mut expected = fixed(mode);
        expected.requires.dynamic_id = mode == "raw";
        assert_eq!(ballot::compile(&runtime, "main", &[], all()), Ok(expected));
        assert_eq!(
            ballot::compile(&runtime, "main", &[], base).is_ok(),
            mode == "opt"
        );
        assert_eq!(expected.source_id(&[]), Ok(1));
    }

    for env in ["1.1", "1.2"] {
        let mut w = words("fixed", env, "opt");
        let at = first(&w, 337);
        let alias = w[3];
        let args = [4 << 16 | 83, w[at + 1], alias, w[at + 5]];
        w[3] += 1;
        w[at + 5] = alias;
        w.splice(at..at, args);
        if env == "1.1" {
            assert_eq!(
                ballot::reflect(&w, "main", &[]),
                Err(Error::DynamicIdBeforeSpirv15)
            );
        } else {
            assert_eq!(
                ballot::compile(&w, "main", &[], base),
                Err(Error::Missing("subgroupBroadcastDynamicId"))
            );
            let m = ballot::compile(&w, "main", &[], all()).unwrap();
            assert_eq!(m.source, Source::Constant(1));
            assert!(m.requires.dynamic_id);
        }
    }
}

#[test]
fn the_bit_extract_index_is_not_itself_a_broadcast_id() {
    let mut w = words("fixed", "1.1", "opt");
    let at = first(&w, 341);
    let alias = w[3];
    let args = [4 << 16 | 83, w[first(&w, 337) + 1], alias, w[at + 5]];
    w[3] += 1;
    w[at + 5] = alias;
    w.splice(at..at, args);
    let m = expected("fixed");
    assert_eq!(ballot::compile(&w, "main", &[], m.requires), Ok(m));
}

#[test]
fn every_specialized_width_has_the_same_abi_and_a_checked_native_record_span() {
    for target in ["1.2", "1.3"] {
        for mode in ["raw", "opt"] {
            let w = words("specialized", target, mode);
            for x in 1..=64 {
                let mut expected = expected("ballot");
                expected.local_x = x;
                expected.requires.maintenance4 = target == "1.3";
                let m = ballot::compile(&w, "main", &[[5, x]], expected.requires).unwrap();
                assert_eq!(m, expected);
                let grid = g31_bifrost::Dispatch1D::new(3, x).unwrap();
                let bytes = 3 * u64::from(x) * m.operation.stride();
                let base = (1u64 << 32) - bytes;
                let record = m
                    .operation
                    .job(0x0200_0000, 0x0300_0000, grid, base, [2, 5])
                    .unwrap();
                assert_eq!(&record[320..328], &base.to_le_bytes());
                assert_eq!(&record[328..336], &[2, 0, 0, 0, 5, 0, 0, 0]);
                assert!(
                    m.operation
                        .job(0x0200_0000, 0x0300_0000, grid, base + 4, [2, 5])
                        .is_err()
                );
            }
            for n in [0, 65, u32::MAX] {
                assert!(ballot::reflect(&w, "main", &[[5, n]]).is_err());
            }
        }
    }
    for name in ["ballot", "types"] {
        let m = expected(name);
        assert_eq!(m.source_id(&[]), Err(Error::UnsupportedSource));
        for n in 0..4 {
            assert_eq!(m.source_id(&[n]), Ok(n));
            assert_eq!(
                m.source_lane(&[n], 15 ^ (1 << n)),
                Err(Error::InactiveOrOutOfBoundsLane)
            );
        }
        for n in [4, 8, u32::MAX] {
            assert_eq!(m.source_id(&[n]), Err(Error::InactiveOrOutOfBoundsLane));
        }
        for offset in [1, m.push_bytes, u32::MAX - 3] {
            let malformed = Module {
                source: Source::Push { offset },
                ..m
            };
            assert_eq!(
                malformed.source_id(&[1, 2, 3]),
                Err(Error::UnsupportedSource)
            );
        }
    }
}

#[test]
fn guard_fields_and_resource_limits_remain_inaccessible() {
    for name in ["ballot", "types"] {
        let w = words(name, "1.2", "opt");
        bad(&w, 3, g31_compiler::MAX_NODES as u32 + 1);
        let mut padded = w.clone();
        padded.resize(32769, 0);
        assert!(ballot::reflect(&padded, "main", &[]).is_err());
        assert!(ballot::reflect(&w, "main", &[[1, 0]; 63]).is_err());
        let output = ops(&w, 65).find(|&i| w[i] >> 16 == 8).unwrap();
        let field = output + 6;
        let word = output + 7;
        let member_type = |id| w[ops(&w, 43).find(|&i| w[i + 2] == id).unwrap() + 1];
        for (at, value) in [
            (field, if name == "ballot" { 16 } else { 1 }),
            (word, if name == "ballot" { 4 } else { 8 }),
            (field, u32::MAX),
            (word, u32::MAX),
        ] {
            let mut bad = w.clone();
            bad[at] = w[3];
            bad[3] += 1;
            let f = first(&w, 54);
            bad.splice(f..f, [4 << 16 | 43, member_type(w[at]), w[3], value]);
            assert!(ballot::reflect(&bad, "main", &[]).is_err());
        }
        let registers = ops(&w, 61).collect::<Vec<_>>();
        let global = w[registers[0] + 2];
        let src = first(&w, 337) + 5;
        let mut divergent = w;
        divergent[src] = global;
        assert_eq!(
            ballot::reflect(&divergent, "main", &[]),
            Err(Error::NonUniformId)
        );
    }
}

#[test]
fn declaration_coverage_is_independent_of_source_propagation() {
    for name in ["fixed", "static-spec", "runtime-constant"] {
        let raw = ballot::reflect(&words(name, "1.2", "raw"), "main", &[]).unwrap();
        let opt = ballot::reflect(&words(name, "1.2", "opt"), "main", &[]).unwrap();
        assert_eq!((raw.declared_push_mask, opt.declared_push_mask), (3, 2));
        assert_eq!((raw.push_bytes, opt.push_bytes), (8, 8));
        assert_eq!(raw.source, Source::Constant(1));
        assert_eq!(opt.source, raw.source);
        assert_eq!(raw.requires.dynamic_id, name == "runtime-constant");
        assert!(!opt.requires.dynamic_id);
    }
}

#[test]
fn folding_payload_xor_zero_preserves_lane_and_index_proofs() {
    for (name, operation, xors) in [
        ("ballot", Operation::Ballot { xor: 0 }, 1),
        ("types", Operation::Packed { xor: [0; 5] }, 5),
    ] {
        for mode in ["raw", "opt"] {
            let w = words(&format!("{name}-zero"), "1.2", mode);
            assert_eq!(ops(&w, 198).count(), if mode == "raw" { xors } else { 0 });
            let mut plan = expected(name);
            plan.operation = operation;
            assert_eq!(ballot::compile(&w, "main", &[], all()), Ok(plan));
        }
    }

    // Either half of a packed u64 can fold independently. Reject an
    // unrelated u32 source even when the other half is proven.
    let original = words("types", "1.2", "opt");
    let origin = original[first(&original, 198) + 3];
    let source = original[first(&original, 337) + 5];
    let pair = first(&original, 80);
    for (part, expected) in [(3, (0, 0x60000007)), (4, (0x80000000, 0))] {
        let mut w = original.clone();
        w[pair + part] = origin;
        let Operation::Packed { xor } = ballot::reflect(&w, "main", &[]).unwrap().operation else {
            panic!()
        };
        assert_eq!((xor[3], xor[4]), expected);
        bad(&w, pair + part, source);
    }

    let w = words("ballot-zero", "1.2", "opt");
    let broadcast = first(&w, 337);
    let origin = w[broadcast + 4];
    let source = w[broadcast + 5];
    bad(&w, broadcast + 4, source);
    bad(&w, broadcast + 5, origin);
    let ssbo = ops(&w, 65).find(|&i| w[i] >> 16 >= 7).unwrap();
    bad(&w, ssbo + 5, source);
}
