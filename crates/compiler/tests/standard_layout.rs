//! Real glslang modules checked with spirv-val's default, standard and
//! scalar switches. See shaders/standard-layout/README.md for reproduction.
use g31_compiler::spirv::{Module, UniformBlock, UniformWord, compile_spirv};

fn fixture(case: &str, env: &str, mode: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/shaders/standard-layout/{case}-vulkan{env}-{mode}.spv",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn slot(offset: u32) -> UniformWord {
    UniformWord {
        set: 0,
        binding: 3,
        offset,
    }
}

fn block(set: u32, binding: u32, bytes: u32) -> UniformBlock {
    UniformBlock {
        set,
        binding,
        bytes,
    }
}

#[test]
fn raw_and_optimized_declarations_match_vulkan_layout_requirements() {
    let control = compile_spirv(include_bytes!("shaders/uniform-vk.spv"), "main", &[]).unwrap();
    assert!(!control.standard_layout);
    let mut totals = [0; 3];
    for env in ["1.1", "1.2", "1.3"] {
        for mode in ["raw", "opt"] {
            for (name, compact, extended) in [
                ("uint4", [4, 12], [16, 48]),
                ("uvec2", [12, 16], [20, 32]),
                ("nested", [8, 12], [32, 36]),
                ("rows", [12, 16], [20, 32]),
                ("tail", [4, 8], [4, 16]),
                ("aligned", [4, 28], [4, 28]),
                ("scalar", [0, 4], [0, 4]),
                ("latent", [0, 4], [0, 4]),
                ("straddle", [20, 24], [52, 64]),
            ] {
                for (layout, expected) in [("std430", compact), ("std140", extended)] {
                    let case = format!("{name}-{layout}");
                    let bytes = fixture(&case, env, mode);
                    let m = compile_spirv(&bytes, "main", &[])
                        .unwrap_or_else(|e| panic!("{case} {env} {mode}: {e}"));
                    let required = layout == "std430"
                        && match name {
                            "aligned" | "scalar" => false,
                            "latent" => mode == "raw",
                            _ => true,
                        };
                    assert_eq!(m.standard_layout, required, "{case} {env} {mode}");
                    assert_eq!(m.uniforms, expected.map(slot));
                    // End of the last declared component, measured from
                    // the block start. glslang removes unused fields in
                    // two fixtures without moving the surviving fields.
                    let sizes = match (name, mode) {
                        ("uint4", _) => [16, 52],
                        ("uvec2" | "rows", _) => [24, 40],
                        ("nested", "raw") | ("latent", "raw") => [24, 68],
                        ("nested", "opt") => [16, 40],
                        ("tail", _) => [12, 20],
                        ("aligned", _) => [32, 32],
                        ("scalar" | "latent", _) => [8, 8],
                        ("straddle", _) => [32, 72],
                        _ => unreachable!(),
                    };
                    let size = sizes[usize::from(layout == "std140")];
                    assert_eq!(m.uniform_blocks, [block(0, 3, size)], "{case} {env} {mode}");
                    assert_eq!(
                        (m.set, m.binding, m.push_bytes, m.local_size),
                        (0, 0, 0, [7, 1, 1])
                    );
                    assert!(m.kernel.indexed());
                    assert_eq!(m.kernel.stats().input_words, 2);
                    // The same scalar program consumes two packed FAU words
                    // for all layouts. Padding and unused members stay out.
                    assert_eq!(m.kernel.code(), control.kernel.code());
                    totals[usize::from(required)] += 1;
                }
            }
            let bytes = fixture("straddle-scalar", env, mode);
            assert!(compile_spirv(&bytes, "main", &[]).is_err());
            totals[2] += 1;
        }
    }
    assert_eq!(totals, [69, 39, 6]);
}

fn words(name: &str) -> Vec<u32> {
    fixture(name, "1.2", "opt")
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

fn compile(w: &[u32]) -> Option<Module> {
    let bytes: Vec<_> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    compile_spirv(&bytes, "main", &[]).ok()
}

fn ops(w: &[u32], op: u16) -> impl Iterator<Item = usize> + '_ {
    let mut i = 5;
    std::iter::from_fn(move || {
        while i < w.len() {
            let at = i;
            let len = (w[i] >> 16) as usize;
            assert!(len > 0 && len <= w.len() - i);
            i += len;
            if w[at] as u16 == op {
                return Some(at);
            }
        }
        None
    })
}

fn nth(w: &[u32], op: u16, n: usize) -> usize {
    ops(w, op).nth(n).unwrap()
}
fn stride(w: &[u32]) -> usize {
    let array = w[nth(w, 28, 0) + 1];
    ops(w, 71)
        .find(|&i| w[i + 1] == array && w[i + 2] == 6)
        .unwrap()
        + 3
}
fn field(w: &[u32], record: u32, n: u32) -> usize {
    ops(w, 72)
        .find(|&i| w[i + 1] == record && w[i + 2] == n && w[i + 3] == 35)
        .unwrap()
        + 4
}
fn bad(w: &[u32], at: usize, value: u32) {
    let mut m = w.to_vec();
    assert_ne!(m[at], value);
    m[at] = value;
    assert!(compile(&m).is_none(), "word {at} changed to {value}");
}

#[test]
fn strides_element_sizes_and_bounds_are_checked_before_use() {
    let w = words("uvec2-std430");
    let s = stride(&w);
    for malformed in [0, 1, 4, 12, u32::MAX - 3, u32::MAX] {
        bad(&w, s, malformed);
    }
    let mut no_stride = w.clone();
    no_stride.drain(s - 3..=s);
    assert!(compile(&no_stride).is_none());
    let mut twice = w.clone();
    twice.splice(s + 1..s + 1, w[s - 3..=s].iter().copied());
    assert!(compile(&twice).is_none());
    let mut padded = w.clone();
    padded[s] = 32;
    let m = compile(&padded).unwrap();
    assert_eq!(m.uniforms, [slot(36), slot(64)]);
    assert_eq!(m.uniform_blocks, [block(0, 3, 72)]);
    assert!(!m.standard_layout);
    // The storage output remains a single, exactly contiguous u32 stream.
    let ssbo = ops(&w, 71)
        .find(|&i| w[i + 2] == 6 && w[i + 1] != w[s - 2])
        .unwrap();
    bad(&w, ssbo + 3, 16);
    let ty = nth(&w, 28, 0);
    let len = ops(&w, 43).find(|&i| w[i + 2] == w[ty + 3]).unwrap();
    for malformed in [0, 1, 2, 0x2000_0000, u32::MAX] {
        bad(&w, len + 3, malformed);
    }
    bad(&w, len, 4 << 16 | 50); // array length must be an ordinary constant
    let access = nth(&w, 65, 1);
    let second = nth(&w, 65, 2);
    let global_x = w[nth(&w, 61, 0) + 2];
    bad(&w, access + 5, w[ty + 3]); // exactly one past the last element
    bad(&w, access + 5, global_x);
    bad(&w, access + 6, w[second + 5]); // vector component two
    bad(&w, access + 6, global_x);
    bad(&w, access + 1, w[nth(&w, 65, 0) + 1]); // input pointer to a uniform word
    bad(&w, ty + 2, w[ty + 1]); // self-reference
    bad(&w, ty + 2, w[nth(&w, 29, 0) + 1]); // runtime arrays cannot be nested
}

#[test]
fn nested_members_respect_real_extents_and_containing_block_class() {
    let mut w = words("nested-std430");
    let inner = w[nth(&w, 30, 1) + 1];
    let middle = w[nth(&w, 30, 2) + 1];
    let outer = w[nth(&w, 30, 3) + 1];
    let left = field(&w, inner, 0);
    let right = field(&w, inner, 1);
    let a = field(&w, middle, 0);
    let b = field(&w, outer, 0);
    bad(&w, b, u32::MAX - 7);
    bad(&w, right, u32::MAX - 7);
    bad(&w, right, 0);
    bad(&w, a, 2);
    bad(&w, nth(&w, 30, 3) + 2, w[nth(&w, 30, 0) + 1]); // embedded Block
    let block = ops(&w, 71)
        .find(|&i| w[i + 1] == outer && w[i + 2] == 2)
        .unwrap();
    bad(&w, block + 1, inner);
    bad(&w, block + 2, 3);
    w.swap(left, right);
    w[a] = 16;
    w[b] = 32;
    let m = compile(&w).unwrap();
    assert_eq!(m.uniforms, [slot(52), slot(48)]);
    assert!(!m.standard_layout);

    let w = words("rows-std430");
    bad(&w, stride(&w), 4); // shorter than one struct, even though aligned
    let tail = words("tail-std430");
    let outer = tail[nth(&tail, 30, 2) + 1];
    let b = field(&tail, outer, 1);
    bad(&tail, b, 4); // earlier member occupies the entire [0,8) interval
    let mut padded = tail;
    padded[b] = 16;
    assert!(!compile(&padded).unwrap().standard_layout);
}

#[test]
fn split_access_chains_preserve_pointer_type_and_exact_offsets() {
    let mut w = words("uint4-std430");
    let ty = w[nth(&w, 28, 0) + 1];
    let ptr = w[3];
    let temp = ptr + 1;
    w[3] += 2;
    let function = nth(&w, 54, 0);
    w.splice(function..function, [4 << 16 | 32, ptr, 2, ty]); // Uniform pointer to uint[4]
    let at = nth(&w, 65, 1);
    let [result_ty, id, base, field, index] = w[at + 1..at + 6] else {
        panic!()
    };
    w.splice(
        at..at + 6,
        [
            5 << 16 | 65,
            ptr,
            temp,
            base,
            field,
            5 << 16 | 66,
            result_ty,
            id,
            temp,
            index,
        ],
    );
    let m = compile(&w).unwrap();
    assert_eq!(m.uniforms, [slot(4), slot(12)]);
    assert!(m.standard_layout);
    bad(&w, at + 1, result_ty);
    bad(&w, at + 6, ptr);
    bad(&w, at + 8, base);
}

#[test]
fn a_padded_array_ends_at_its_last_element_rounded_to_alignment() {
    let mut w = words("uint4-std140");
    // The array's last element ends at byte 52. At standard alignment a
    // scalar can start there. Extended alignment pads the array through 64.
    let record = nth(&w, 30, 1);
    let ty = w[record + 1];
    let scalar = w[nth(&w, 28, 0) + 2];
    w[record] = 4 << 16 | 30;
    w.insert(record + 3, scalar);
    let member = field(&w, ty, 0) + 1;
    w.splice(member..member, [5 << 16 | 72, ty, 1, 35, 52]);
    assert!(compile(&w).unwrap().standard_layout);
    bad(&w, member + 4, 48);
    w[member + 4] = 64;
    assert!(!compile(&w).unwrap().standard_layout);
}

#[test]
fn relaxed_vectors_cannot_straddle_inside_nested_records_or_later_array_elements() {
    let mut w = words("uvec2-std430");
    // Replace the vector array with an array of records whose sole
    // vector starts at byte four in each record.
    let elem = w[3];
    w[3] += 1;
    let root = w[nth(&w, 30, 1) + 1];
    for n in [2, 1] {
        let at = nth(&w, 65, n);
        let zero = w[at + 4];
        w[at] += 1 << 16;
        w.insert(at + 6, zero);
    }
    let array = nth(&w, 28, 0);
    let vector = w[array + 2];
    w[array + 2] = elem;
    w.splice(array..array, [3 << 16 | 30, elem, vector]);
    let before = nth(&w, 19, 0);
    w.splice(before..before, [5 << 16 | 72, elem, 0, 35, 4]);
    let size = stride(&w);
    w[size] = 16;
    let m = compile(&w).unwrap();
    assert!(!m.standard_layout);
    assert_eq!(m.uniforms, [slot(24), slot(36)]);
    // Each record has a uvec2 at offset 4. End at 32 + 4 + 8,
    // independently of the required alignment of the enclosing record.
    assert_eq!(m.uniform_blocks, [block(0, 3, 44)]);
    // At stride 24 the second vector crosses byte 32. Moving the root
    // to offset 8 instead causes the first one to cross byte 16.
    bad(&w, size, 24);
    bad(&w, field(&w, root, 0), 8);
    bad(&w, size, 8);
}

#[test]
fn truncated_and_extreme_layout_declarations_never_allocate_by_element_count() {
    for name in ["uint4-std430", "nested-std140", "rows-std430"] {
        let mut w = words(name);
        for n in 0..w.len() {
            assert!(compile(&w[..n]).is_none());
        }
        for i in 0..w.len() {
            let original = w[i];
            for v in [0, u32::MAX] {
                w[i] = v;
                if let Some(m) = compile(&w) {
                    assert!(
                        m.uniforms
                            .iter()
                            .all(|u| u.offset.checked_add(4).is_some() && u.offset % 4 == 0)
                    );
                }
            }
            w[i] = original;
        }
    }
    let mut w = words("uint4-std430");
    let array = nth(&w, 28, 0);
    let count = ops(&w, 43).find(|&i| w[i + 2] == w[array + 3]).unwrap();
    // A very large legal declaration still reflects only two accesses.
    w[count + 3] = u32::MAX / 4;
    let module = compile(&w).unwrap();
    assert_eq!(module.uniforms, [slot(4), slot(12)]);
    assert_eq!(module.uniform_blocks, [block(0, 3, u32::MAX - 3)]);
    bad(&w, count + 3, u32::MAX / 4 + 1);
}

#[test]
fn unused_tail_can_cross_either_device_limit_without_adding_any_active_word() {
    let bytes = fixture("latent-std430", "1.2", "raw");
    let mut w: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let array = nth(&w, 28, 0);
    let count = ops(&w, 43).find(|&i| w[i + 2] == w[array + 3]).unwrap() + 3;
    // Two uint reads followed by a statically unused array at offset 8.
    for size in [252, 256, 260, 16380, 16384, 16388, u32::MAX - 3] {
        w[count] = (size - 8) / 4;
        let module = compile(&w).unwrap();
        assert_eq!(module.uniforms, [slot(0), slot(4)]);
        assert_eq!(module.uniform_blocks, [block(0, 3, size)]);
        assert_eq!(module.kernel.stats().input_words, 2);
    }
    bad(&w, count, w[count] + 1);
}

#[test]
fn block_spans_preserve_sets_bindings_and_exclude_push_and_storage() {
    let mixed = compile_spirv(include_bytes!("shaders/uniform-vk-mixed.spv"), "main", &[]).unwrap();
    let mut declarations = mixed.uniform_blocks;
    declarations.sort_by_key(|b| (b.set, b.binding));
    assert_eq!(
        declarations,
        [block(0, 3, 256), block(0, 4, 16384), block(1, 3, 20)]
    );
    let wide = compile_spirv(include_bytes!("shaders/uniform-vk-float.spv"), "main", &[]).unwrap();
    assert_eq!(wide.uniform_blocks, [block(1, 2, 16388)]);
    let none = compile_spirv(include_bytes!("shaders/indexed-vk-1.0.spv"), "main", &[]).unwrap();
    assert!(none.uniform_blocks.is_empty());
}

#[test]
fn an_unread_uniform_variable_still_has_its_own_declaration() {
    let bytes = fixture("uint4-std430", "1.1", "opt");
    let mut w: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let fresh = w[3];
    w[3] += 1;
    // Reuse the first uniform's type for a completely unused second
    // variable. In SPIR-V 1.3 Uniform is absent from OpEntryPoint.
    let var = ops(&w, 59).find(|&i| w[i + 3] == 2).unwrap();
    let ty = w[var + 1];
    let fun = nth(&w, 54, 0);
    w.splice(fun..fun, [4 << 16 | 59, ty, fresh, 2]);
    let ann = nth(&w, 71, 0);
    w.splice(
        ann..ann,
        [4 << 16 | 71, fresh, 34, 1, 4 << 16 | 71, fresh, 33, 7],
    );
    let m = compile(&w).unwrap();
    assert_eq!(m.uniforms, [slot(4), slot(12)]);
    assert_eq!(m.uniform_blocks, [block(0, 3, 16), block(1, 7, 16)]);
}
