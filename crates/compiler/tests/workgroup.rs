//! Compile the real glslang fixtures, then mutate individual typed operands.
//! No shader launch or device is required.
use g31_compiler::workgroup::{Module, Program, compile};

fn fixture(name: &str, version: &str, optimization: &str) -> Vec<u32> {
    let path = format!(
        "{}/tests/shaders/workgroup/{name}-vulkan{version}-{optimization}.spv",
        env!("CARGO_MANIFEST_DIR")
    );
    let bytes = std::fs::read(path).unwrap();
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}
fn expected(local_x: u32, maintenance4: bool) -> Module {
    Module {
        set: 0,
        binding: 0,
        local_x,
        maintenance4,
        program: Program::new(local_x).unwrap(),
    }
}

#[test]
fn raw_and_optimized_modules_link_the_same_exchange_for_every_specialized_size() {
    for version in ["1.1", "1.2", "1.3"] {
        for mode in ["opt", "raw"] {
            let fixed = fixture("wls", version, mode);
            assert_eq!(
                compile(&fixed, "main", &[]),
                Ok(expected(7, false)),
                "{version} {mode}"
            );
            assert!(compile(&fixed, "main", &[[5, 7]]).is_err());
            let special = fixture("specialized", version, mode);
            let size_id = version == "1.3";
            assert_eq!(
                compile(&special, "main", &[]),
                Ok(expected(7, size_id)),
                "{version} {mode}"
            );
            for x in 1..=64 {
                let result = compile(&special, "main", &[[5, x]]);
                assert_eq!(
                    result,
                    Ok(expected(x, size_id)),
                    "{version} {mode} local {x}"
                );
                assert_eq!(
                    result.unwrap().program.code(),
                    Program::new(x).unwrap().code()
                );
            }
            for spec in [
                &[[5, 0]][..],
                &[[5, 65]],
                &[[5, u32::MAX]],
                &[[5, 1], [5, 1]],
                &[[4, 7]],
            ] {
                assert!(compile(&special, "main", spec).is_err());
            }
        }
    }
}

// Locate operands by instruction rather than by generator-specific IDs.
fn ops(w: &[u32], op: u16) -> impl Iterator<Item = usize> + '_ {
    let mut pc = 5;
    std::iter::from_fn(move || {
        while pc < w.len() {
            let at = pc;
            let len = (w[pc] >> 16) as usize;
            assert!(len > 0 && len <= w.len() - pc);
            pc += len;
            if w[at] as u16 == op {
                return Some(at);
            }
        }
        None
    })
}
fn find(w: &[u32], op: u16) -> usize {
    ops(w, op).next().unwrap()
}
fn shared(w: &[u32]) -> usize {
    ops(w, 59).find(|&i| w[i + 3] == 4).unwrap()
}
fn change(w: &[u32], at: usize, value: u32) {
    let mut m = w.to_vec();
    assert_ne!(value, m[at]);
    m[at] = value;
    assert!(
        compile(&m, "main", &[]).is_err(),
        "word {at}, new value {value}"
    );
}

#[test]
fn initializer_has_to_be_a_null_constant_of_the_exact_workgroup_type() {
    for mode in ["raw", "opt"] {
        let w = fixture("wls", "1.1", mode);
        let var = shared(&w);
        let arr = find(&w, 28);
        let null = find(&w, 46);
        assert_eq!(w[var] >> 16, 5);
        assert_eq!(w[var + 4], w[null + 2]);
        let mut absent = w.clone();
        absent[var] = 4 << 16 | 59;
        absent.remove(var + 4);
        assert!(compile(&absent, "main", &[]).is_err());
        change(&w, var + 4, w[arr + 3]); // A uint length is not the array initializer.
        change(&w, var + 4, 0);
        change(&w, var + 3, 12);
        change(&w, null + 1, w[arr + 2]); // scalar null
        change(&w, null, 3 << 16 | 45); // OpUndef
        // Same element and number of lanes, different aggregate type ID.
        let mut alias = w.clone();
        let other = alias[3];
        alias[3] += 1;
        alias[null + 1] = other;
        alias.splice(null..null, [4 << 16 | 28, other, w[arr + 2], w[arr + 3]]);
        assert!(compile(&alias, "main", &[]).is_err());
        let mut twice = w.clone();
        let extra = twice[3];
        twice[3] += 1;
        twice.splice(
            var + 5..var + 5,
            [5 << 16 | 59, w[var + 1], extra, 4, w[var + 4]],
        );
        assert!(compile(&twice, "main", &[]).is_err());
        let length = ops(&w, 43).find(|&i| w[i + 2] == w[arr + 3]).unwrap() + 3;
        for bad in [0, 1, 6, 8, 65, u32::MAX] {
            change(&w, length, bad);
        }
    }
}

#[test]
fn both_control_barriers_must_order_the_matching_shared_accesses() {
    for mode in ["raw", "opt"] {
        let w = fixture("wls", "1.3", mode);
        let barriers: Vec<_> = ops(&w, 224).collect();
        assert_eq!(barriers.len(), 2);
        for &at in &barriers {
            for operand in 1..=3 {
                let wrong = if operand == 3 { w[at + 1] } else { w[at + 3] };
                change(&w, at + operand, wrong);
            }
            let mut missing = w.clone();
            missing.drain(at..at + 4);
            assert!(compile(&missing, "main", &[]).is_err());
            let mut memory = w.clone();
            memory.splice(at..at + 4, [3 << 16 | 225, w[at + 2], w[at + 3]]);
            assert!(compile(&memory, "main", &[]).is_err());
            let mut extra = w.clone();
            extra.splice(at..at, w[at..at + 4].iter().copied());
            assert!(compile(&extra, "main", &[]).is_err());
        }
        let flags = ops(&w, 43)
            .find(|&i| w[i + 2] == w[barriers[0] + 3])
            .unwrap();
        for bad in [0, 8, 256, 258, 260, 0x148] {
            change(&w, flags + 3, bad);
        }
        // Both this subgroup-only barrier and zero semantics pass
        // spirv-val. Neither orders a write read by a different subgroup.
        let scope = ops(&w, 43)
            .find(|&i| w[i + 2] == w[barriers[0] + 1])
            .unwrap();
        change(&w, scope + 3, 3);
        let mut moved = w.clone();
        let at = barriers[1];
        let prior = ops(&w, 62).filter(|&i| i < at).last().unwrap();
        let b: Vec<_> = moved.drain(at..at + 4).collect();
        moved.splice(prior..prior, b);
        assert!(compile(&moved, "main", &[]).is_err());
    }
}

#[test]
fn vector_loads_do_not_confuse_local_and_global_invocation_indices() {
    let opt = fixture("vectors", "1.3", "opt");
    let raw = fixture("vectors", "1.3", "raw");
    for words in [&opt, &raw] {
        for x in 1..=64 {
            assert_eq!(compile(words, "main", &[[5, x]]), Ok(expected(x, true)));
        }
        // The same scalar component cannot be loaded from a vector pointer.
        let uint = words[find(words, 21) + 1];
        change(words, find(words, 61) + 1, uint);
    }
    let extracts = ops(&opt, 81).collect::<Vec<_>>();
    assert_eq!(extracts.len(), 2);
    for &at in &extracts {
        change(&opt, at + 4, 1);
        change(&opt, at + 4, 3);
        change(&opt, at + 1, opt[find(&opt, 61) + 1]);
    }
    change(&opt, extracts[1] + 3, opt[extracts[0] + 3]);

    // A local component pointer may outlive a reassignment to its vector.
    // Write gl_GlobalInvocationID to the local-ID variable after taking
    // the address of its X component but before dereferencing it.
    let access = ops(&raw, 65).nth(1).unwrap();
    let base = raw[access + 3];
    let store = ops(&raw, 62).find(|&i| raw[i + 1] == base).unwrap();
    let at = access + 5;
    for (value, ok) in [(raw[store + 2], true), (raw[find(&raw, 61) + 2], false)] {
        let mut modified = raw.clone();
        modified.splice(at..at, [3 << 16 | 62, base, value]);
        assert_eq!(compile(&modified, "main", &[[5, 8]]).is_ok(), ok);
    }
    let mut missing = raw.clone();
    missing.drain(store..store + 3);
    assert!(compile(&missing, "main", &[]).is_err());
}

#[test]
fn storage_classes_and_pointee_types_cannot_be_reinterpreted() {
    let w = fixture("wls", "1.3", "opt");
    let shared_id = w[shared(&w) + 2];
    let peer = ops(&w, 65).find(|&i| w[i + 3] == shared_id).unwrap();
    let input = find(&w, 65);
    let output = ops(&w, 65).last().unwrap();
    let row = find(&w, 80);
    let read = ops(&w, 61).find(|&i| w[i + 3] == w[peer + 2]).unwrap();
    change(&w, peer + 1, w[input + 1]); // Input and Workgroup both point at uint
    change(&w, input + 1, w[peer + 1]);
    change(&w, peer + 1, w[shared(&w) + 1]); // array instead of element
    change(&w, read + 1, w[row + 1]);
    change(&w, output + 1, w[peer + 1]);
    change(&w, output + 3, shared_id);
    // The same established indices are valid for OpInBoundsAccessChain.
    let mut bounded = w.clone();
    for at in ops(&w, 65) {
        bounded[at] += 1;
    }
    assert_eq!(compile(&bounded, "main", &[]), Ok(expected(7, false)));
}

#[test]
fn peer_and_storage_indices_and_both_read_results_are_distinct() {
    let w = fixture("wls", "1.2", "opt");
    let base = w[shared(&w) + 2];
    let chains: Vec<_> = ops(&w, 65).filter(|&i| w[i + 3] == base).collect();
    let peer = chains[0];
    let own = chains[1];
    let global = w[find(&w, 61) + 2];
    let local = w[own + 4];
    let reverse = w[peer + 4];
    let minus = find(&w, 130);
    let array = find(&w, 28);
    change(&w, minus + 3, w[array + 3]); // local size minus X, out of bounds at zero
    change(&w, minus + 4, global);
    change(&w, peer + 4, local);
    change(&w, peer + 4, global);
    change(&w, own + 4, reverse);
    let out = ops(&w, 65).last().unwrap();
    change(&w, out + 5, local);
    change(&w, out + 5, reverse);
    let row = find(&w, 80);
    change(&w, row + 3, w[row + 4]);
    change(&w, row + 4, w[row + 3]);
    let mut swapped = w.clone();
    swapped.swap(row + 3, row + 4);
    assert!(compile(&swapped, "main", &[]).is_err());
    let write = find(&w, 62);
    change(&w, write + 2, local);
    let sum = find(&w, 128);
    change(&w, sum + 3, local);
    // A commuted integer add has exactly the same meaning.
    let mut commuted = w.clone();
    commuted.swap(sum + 3, sum + 4);
    assert_eq!(compile(&commuted, "main", &[]), Ok(expected(7, false)));
}

#[test]
fn descriptor_relocation_is_reflected_but_stride_and_push_layout_are_fixed() {
    let mut w = fixture("wls", "1.3", "opt");
    for (decoration, value) in [(34, 3), (33, 9)] {
        let at = ops(&w, 71).find(|&i| w[i + 2] == decoration).unwrap();
        w[at + 3] = value;
    }
    assert_eq!(
        compile(&w, "main", &[]),
        Ok(Module {
            set: 3,
            binding: 9,
            ..expected(7, false)
        })
    );
    let stride = ops(&w, 71).find(|&i| w[i + 2] == 6).unwrap();
    for value in [0, 4, 16, u32::MAX] {
        change(&w, stride + 3, value);
    }
    for member in ops(&w, 72).filter(|&i| w[i + 3] == 35) {
        change(&w, member + 4, 4);
    }
    for input in ops(&w, 71).filter(|&i| w[i + 2] == 11 && matches!(w[i + 3], 27 | 28)) {
        change(&w, input + 3, 26);
    }
    let entry = find(&w, 15);
    let last = entry + (w[entry] >> 16) as usize - 1;
    change(&w, last, w[last - 1]); // duplicated entry interface
    let raw = fixture("wls", "1.1", "raw");
    let function_local = ops(&raw, 59).find(|&i| raw[i + 3] == 7).unwrap();
    let mut uninitialized = raw.clone();
    let first_store = ops(&raw, 62)
        .find(|&i| raw[i + 1] == raw[function_local + 2])
        .unwrap();
    uninitialized.drain(first_store..first_store + 3);
    assert!(compile(&uninitialized, "main", &[]).is_err());
}

#[test]
fn reject_branching_unproven_specializations_and_truncated_input() {
    let w = fixture("specialized", "1.3", "opt");
    let entry = find(&w, 331);
    let spec_ops: Vec<_> = ops(&w, 52).collect();
    let one = w[entry + 4];
    change(&w, entry + 3, one);
    change(&w, entry + 4, w[entry + 3]);
    change(&w, spec_ops[0] + 5, 1);
    change(&w, spec_ops[1] + 3, 128);
    change(&w, spec_ops[2] + 5, 2);
    // Multiple OpSpecConstants with SpecId 5 must specialize together.
    let spec = ops(&w, 71).filter(|&i| w[i + 2] == 1).nth(1).unwrap();
    let mut divergent = w.clone();
    divergent[spec + 3] = 9;
    assert!(compile(&divergent, "main", &[[5, 8]]).is_err());
    let label = find(&w, 248);
    let mut branch = w.clone();
    let extra = branch[3];
    branch[3] += 1;
    branch.splice(
        label + 2..label + 2,
        [2 << 16 | 249, extra, 2 << 16 | 248, extra],
    );
    assert!(compile(&branch, "main", &[]).is_err());
    for n in 0..w.len() {
        assert!(compile(&w[..n], "main", &[]).is_err());
    }
    assert!(compile(&w, "notMain", &[]).is_err());
    for code in [
        include_bytes!("shaders/indexed-vk.spv").as_slice(),
        include_bytes!("shaders/subgroup-8.spv").as_slice(),
    ] {
        let words: Vec<_> = code
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        assert!(compile(&words, "main", &[]).is_err());
    }
}
