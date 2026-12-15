//! Malformed SPIR-V is only passed to the compiler. Tests never execute
//! a mutated module on a GPU or depend on external compiler tools.
use g31_compiler::graphics::{Stage, link_spirv};

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}
fn pair() -> (Vec<u32>, Vec<u32>) {
    (
        words(include_bytes!("shaders/vulkan.vert.spv")),
        words(include_bytes!("shaders/vulkan.frag.spv")),
    )
}

fn sampled() -> (Vec<u32>, Vec<u32>) {
    (
        words(include_bytes!("shaders/vulkan-sampled.vert.spv")),
        words(include_bytes!("shaders/vulkan-sampled.frag.spv")),
    )
}

// Locate operations in the pristine module by opcode and occurrence.
// Numeric result IDs and instruction order are assigned by glslang.
fn at(words: &[u32], opcode: u16, mut occurrence: usize) -> usize {
    let mut i = 5;
    while i < words.len() {
        if words[i] as u16 == opcode {
            if occurrence == 0 {
                return i;
            }
            occurrence -= 1;
        }
        i += (words[i] >> 16) as usize;
    }
    panic!("missing fixture opcode {opcode}")
}

#[test]
fn location_links_without_debug_names_and_standalone_position_matches_block() {
    let (mut vs, fs) = pair();
    let flat = words(include_bytes!("shaders/vulkan-flat.frag.spv"));
    let direct = words(include_bytes!("shaders/vulkan-position.spv"));
    let reference = link_spirv(&vs, "main", &fs, "main").unwrap();
    let name = at(&vs, 5, 3);
    vs[name + 2] = u32::from_le_bytes(*b"xyzw");
    let entry = at(&vs, 15, 0);
    vs[entry + 3] = u32::from_le_bytes(*b"draw");
    let renamed = link_spirv(&vs, "draw", &fs, "main").unwrap();
    assert_eq!(renamed.code(), reference.code());
    assert!(link_spirv(&vs, "main", &fs, "main").is_err());
    let standalone = link_spirv(&direct, "position", &flat, "main").unwrap();
    let block = link_spirv(&vs, "draw", &flat, "main").unwrap();
    assert_eq!(standalone.code(), block.code());
    assert_eq!(
        standalone.push(Stage::Vertex, [64; 2], &[]).unwrap(),
        block.push(Stage::Vertex, [64; 2], &[]).unwrap()
    );

    let constant = at(&vs, 43, 5);
    assert_eq!(vs[constant + 3], 0.25f32.to_bits());
    vs[constant + 3] = 0.75f32.to_bits();
    let changed = link_spirv(&vs, "draw", &fs, "main").unwrap();
    assert_ne!(
        renamed.push(Stage::Vertex, [64; 2], &[]).unwrap(),
        changed.push(Stage::Vertex, [64; 2], &[]).unwrap()
    );
}

#[test]
fn entry_stage_layout_and_all_result_ids_are_checked_before_emission() {
    let (vs, fs) = pair();
    for name in ["", "Main", "main\0", "main.other"] {
        assert!(link_spirv(&vs, name, &fs, "main").is_err());
        assert!(link_spirv(&vs, "main", &fs, name).is_err());
    }
    assert!(link_spirv(&fs, "main", &vs, "main").is_err());
    let compute = words(include_bytes!("shaders/mad.spv"));
    assert!(link_spirv(&compute, "main", &fs, "main").is_err());

    let input = vs[at(&vs, 59, 1) + 2];
    let float = vs[at(&vs, 22, 0) + 1];
    let int = vs[at(&vs, 21, 0) + 1];
    let constant = vs[at(&vs, 43, 2) + 2];
    let entry = vs[at(&vs, 15, 0) + 2];
    for (opcode, n, arg, replacement) in [
        (17, 0, 1, 0), // Shader capability is mandatory
        (14, 0, 1, 2), // no physical addressing
        (15, 0, 1, 4),
        (15, 0, 2, 0),
        (15, 0, 5, input),
        (5, 0, 1, vs[3]),
        (6, 0, 2, 9),
        (71, 1, 3, 1),
        (72, 0, 2, 8),
        (72, 0, 4, 1), // bad Position member index / duplicate builtin
        (22, 0, 2, 64),
        (23, 0, 2, int),
        (23, 1, 3, 3),
        (28, 0, 3, float),
        (30, 0, 2, float),
        (32, 0, 2, 1),
        (54, 0, 2, 0),
        (54, 0, 3, 1),
        (248, 0, 1, entry),
        (59, 0, 3, 1),
        (61, 0, 1, float),
        (61, 0, 2, input),
        (61, 0, 3, constant),
        (65, 0, 4, constant), // float index
        (62, 0, 1, input),
        (62, 0, 2, constant),
        (80, 0, 3, int),
        (81, 0, 4, 2),
        (129, 0, 4, constant),
        (142, 0, 4, input),
    ] {
        let mut bad = vs.clone();
        let i = at(&bad, opcode, n);
        assert!(arg < (bad[i] >> 16) as usize);
        assert_ne!(bad[i + arg], replacement);
        bad[i + arg] = replacement;
        assert!(
            link_spirv(&bad, "main", &fs, "main").is_err(),
            "opcode={opcode} argument={arg}"
        );
    }
    for (opcode, arg, replacement) in [
        (15, 1, 0),
        (16, 2, 8),
        (71, 3, 1),
        (61, 2, 0),
        (62, 2, fs[3]),
    ] {
        let mut bad = fs.clone();
        let i = at(&bad, opcode, 0);
        bad[i + arg] = replacement;
        let d = link_spirv(&vs, "main", &bad, "main").unwrap_err();
        assert_eq!(d.line, i);
    }
    let mut bad = vs.clone();
    let i = at(&bad, 129, 0);
    bad[i] = (bad[i] & 0xffff_0000) | 128; // OpIAdd cannot silently become floating point
    let d = link_spirv(&bad, "main", &fs, "main").unwrap_err();
    assert_eq!(d.line, i);
    assert!(d.reason.contains("unsupported"));
}

#[test]
fn invalid_local_loads_shuffles_and_extension_instructions_are_rejected() {
    let vs = words(include_bytes!("shaders/vulkan-named.vert.spv"));
    let fs = words(include_bytes!("shaders/vulkan-named.frag.spv"));
    let mut uninitialized = vs.clone();
    let i = at(&vs, 62, 0);
    uninitialized.drain(i..i + (vs[i] >> 16) as usize);
    assert!(link_spirv(&uninitialized, "draw", &fs, "paint").is_err());
    for (opcode, arg, replacement) in [
        (79, 5, 8),
        (79, 6, u32::MAX),
        (12, 3, 0),
        (12, 4, 1),
        (12, 6, 0),
    ] {
        let mut bad = fs.clone();
        let i = at(&bad, opcode, 0);
        bad[i + arg] = replacement;
        let d = link_spirv(&vs, "draw", &bad, "paint").unwrap_err();
        assert_eq!(d.line, i);
    }
}

#[test]
fn combined_sampler_interface_tracks_spirv_version_and_ignores_debug_names() {
    let (vs, fs) = sampled();
    let old = link_spirv(&vs, "main", &fs, "main").unwrap();
    let mut renamed = fs.clone();
    let binding = at(&fs, 71, 1);
    let set = at(&fs, 71, 2);
    assert_eq!((fs[binding + 2], fs[set + 2]), (33, 34));
    renamed[binding + 3] = 11;
    renamed[set + 3] = 4;
    let name = at(&fs, 5, 2);
    renamed[name + 2] = u32::from_le_bytes(*b"test");
    let p = link_spirv(&vs, "main", &renamed, "main").unwrap();
    assert_eq!(p.sampled_binding(), Some((4, 11)));
    assert_eq!(p.code(), old.code());
    for i in [binding, set] {
        let mut missing = fs.clone();
        missing.drain(i..i + 4);
        assert!(link_spirv(&vs, "main", &missing, "main").is_err());
        let mut repeat = fs.clone();
        repeat.splice(i..i, fs[i..i + 4].iter().copied());
        assert!(link_spirv(&vs, "main", &repeat, "main").is_err());
        let mut foreign = fs.clone();
        foreign[i + 1] = fs[at(&fs, 59, 2) + 2];
        assert!(link_spirv(&vs, "main", &foreign, "main").is_err());
    }
    let mut missing = fs.clone();
    missing[1] = 0x10400;
    assert!(link_spirv(&vs, "main", &missing, "main").is_err());
    let mut listed = words(include_bytes!("shaders/vulkan-binding.frag.spv"));
    listed[1] = 0x10300;
    assert!(link_spirv(&vs, "main", &listed, "main").is_err());
    let (color_vs, color_fs) = pair();
    assert_eq!(
        link_spirv(&color_vs, "main", &color_fs, "main")
            .unwrap()
            .sampled_binding(),
        None
    );
    // Maintenance4 permits a vec2 consumer to read the vec4 producer's
    // XY prefix, but does not supply missing components in reverse.
    let prefix = link_spirv(&color_vs, "main", &fs, "main").unwrap();
    assert_eq!(prefix.sampled_binding(), Some((0, 0)));
    assert_eq!(prefix.interpolator_count(), 1);
    assert!(link_spirv(&vs, "main", &color_fs, "main").is_err());
}

#[test]
fn image_shape_storage_inputs_and_lookup_type_are_checked_before_emission() {
    let (vs, fs) = sampled();
    let float = fs[at(&fs, 22, 0) + 1];
    let vec2 = fs[at(&fs, 23, 1) + 1];
    let image = fs[at(&fs, 25, 0) + 1];
    let sampler = fs[at(&fs, 59, 1) + 2];
    let sample = at(&fs, 87, 0);
    let sampled_image = fs[sample + 3];
    let coordinates = fs[sample + 4];
    for (opcode, n, arg, replacement) in [
        (25, 0, 2, vec2),
        (25, 0, 3, 3),
        (25, 0, 4, 1),
        (25, 0, 5, 1),
        (25, 0, 6, 1),
        (25, 0, 7, 0),
        (25, 0, 7, 2),
        (25, 0, 8, 1),
        (27, 0, 2, float),
        (32, 1, 3, image),
        (59, 1, 3, 1),
        (61, 0, 1, image),
        (87, 0, 1, vec2),
        (87, 0, 2, coordinates),
        (87, 0, 3, sampler),
        (87, 0, 3, coordinates),
        (87, 0, 4, sampled_image),
    ] {
        let mut bad = fs.clone();
        let i = at(&bad, opcode, n);
        assert_ne!(bad[i + arg], replacement);
        bad[i + arg] = replacement;
        let error = link_spirv(&vs, "main", &bad, "main").unwrap_err();
        assert_eq!(error.line, i, "{opcode} operand {arg}");
    }
    let mut bias = fs.clone();
    bias[sample] += 2 << 16;
    bias.splice(sample + 5..sample + 5, [1, coordinates]);
    assert!(link_spirv(&vs, "main", &bias, "main").is_err());
    let mut duplicate = fs.clone();
    let mut second = fs[sample..sample + 5].to_vec();
    second[2] = fs[3];
    duplicate[3] += 1;
    duplicate.splice(sample + 5..sample + 5, second);
    assert!(link_spirv(&vs, "main", &duplicate, "main").is_err());
}

#[test]
fn reject_changed_coordinates_and_live_uv_after_texture_message() {
    let (vs, fs) = sampled();
    let sample = at(&fs, 87, 0);
    let output = at(&fs, 62, 0);
    let uv = fs[sample + 4];
    let vec2 = fs[at(&fs, 23, 1) + 1];
    let vec4 = fs[sample + 1];
    let next = fs[3];
    let mut swapped = fs.clone();
    swapped[3] += 1;
    swapped[sample + 4] = next;
    // OpVectorShuffle uv.yx changes the coordinates before the lookup.
    swapped.splice(sample..sample, [(7 << 16) | 79, vec2, next, uv, uv, 1, 0]);
    assert!(link_spirv(&vs, "main", &swapped, "main").is_err());
    for mixed in [false, true] {
        let mut bad = fs.clone();
        // vec4(uv,uv) or texture(s,uv)+vec4(uv,uv). The latter must
        // not read sampled RG in place of the still-live coordinates.
        let mut ops = vec![(5 << 16) | 80, vec4, next, uv, uv];
        if mixed {
            ops.extend([(5 << 16) | 129, vec4, next + 1, fs[sample + 2], next]);
        }
        bad[3] += 1 + u32::from(mixed);
        bad[output + 2] = next + u32::from(mixed);
        bad.splice(output..output, ops);
        assert!(link_spirv(&vs, "main", &bad, "main").is_err());
    }
}

#[test]
fn truncated_modules_invalid_lengths_and_mutations_are_bounded() {
    let (vs, fs) = pair();
    for end in 0..vs.len() {
        assert!(link_spirv(&vs[..end], "main", &fs, "main").is_err());
    }
    for end in 0..fs.len() {
        assert!(link_spirv(&vs, "main", &fs[..end], "main").is_err());
    }
    for (index, value) in [
        (0, 0),
        (1, 0x10700),
        (1, 0x10001),
        (3, 0),
        (3, u32::MAX),
        (4, 1),
        (5, 17),
        (5, u32::MAX),
    ] {
        let mut bad = vs.clone();
        bad[index] = value;
        assert!(link_spirv(&bad, "main", &fs, "main").is_err());
    }
    let mut bad = vs.clone();
    bad.resize(32769, 0);
    assert!(link_spirv(&bad, "main", &fs, "main").is_err());
    for module in [&vs, &fs] {
        let mut mutated = module.clone();
        for i in 5..module.len() {
            for replacement in [0, u32::MAX, module[3]] {
                mutated[i] = replacement;
                let result = if std::ptr::eq(module, &vs) {
                    link_spirv(&mutated, "main", &fs, "main")
                } else {
                    link_spirv(&vs, "main", &mutated, "main")
                };
                if let Ok(program) = result {
                    assert_eq!(program.position_components(), 2);
                    assert_eq!(program.uniform_words(), 0);
                    assert_eq!(program.attribute_locations(), [Some(0), None, None]);
                    assert!(program.code().len().is_multiple_of(16));
                }
            }
            mutated[i] = module[i];
        }
    }
}
