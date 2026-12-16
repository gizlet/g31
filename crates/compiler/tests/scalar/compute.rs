//! Execute the generated clauses, including the r60 preload and the
//! indexed address calculation, independently of the expression graph.
use super::*;
use glsl::compile_compute;

const SCALE: &str = include_str!("../shaders/indexed-es.comp");
const FMA: &str = include_str!("../shaders/indexed-fma-es.comp");
const LOCAL: &str = include_str!("../shaders/indexed-local-es.comp");

fn outputs(module: &glsl::Module<'_>, groups: u32, words: &[u32]) -> Vec<u32> {
    let [local, 1, 1] = module.local_size else {
        panic!("unexpected grid")
    };
    let k = &module.kernel;
    assert!(module.indexed && k.indexed());
    assert!(k.job(JOB, CODE, OUT, words).is_err());
    let b = k.job_1d(JOB, CODE, OUT, words, groups, local).unwrap();
    let shape = load(&b, 32);
    let shifts = load(&b, 36);
    let x = (shifts >> 10) & 63;
    assert_eq!((shape & ((1 << x) - 1)) + 1, local);
    assert_eq!((shape >> x) + 1, groups);
    (0..groups * local)
        .map(|i| execute(k, &b, Some(i)))
        .collect()
}

#[test]
fn indexed_gain_and_bias_keep_sparse_input_words_and_typed_output() {
    let m = compile_compute(SCALE).unwrap();
    assert_eq!((m.version, m.local_size, m.binding), (310, [32, 1, 1], 2));
    assert_eq!(
        (m.block, m.member, m.instance, m.member_type),
        ("Output", "value", Some("dst"), U32)
    );
    assert_eq!(m.kernel.stats().input_words, 5);
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.ty, u.location))
            .collect::<Vec<_>>(),
        [("factor", U32, 1), ("bias", U32, 4)]
    );
    for (factor, bias) in [(31u32, 7u32), (0xffff_fffe, 0xffff_fffd)] {
        let values = outputs(&m, 3, &[0x1234, factor, 0xaaaa, 0xbbbb, bias]);
        assert_eq!(values.len(), 96);
        for (i, v) in values.into_iter().enumerate() {
            assert_eq!(v, (i as u32).wrapping_mul(factor).wrapping_add(bias));
        }
    }
    assert!(m.kernel.job_1d(JOB, CODE, OUT, &[31, 7], 3, 32).is_err());
}

#[test]
fn named_and_implicit_blocks_and_indices_bind_by_semantics() {
    let s = LOCAL
        .replace(
            "uint index = gl_GlobalInvocationID.x;",
            "highp uint lane = (gl_GlobalInvocationID.x); uint index = lane;",
        )
        .replace("layout(local_size_x = 7) in;", "")
        .replace(
            "void main()",
            "layout(local_size_z=1,local_size_x=7) in; void main(void)",
        );
    let m = compile_compute(&s).unwrap();
    assert_eq!(
        (m.block, m.instance, m.member, m.binding),
        ("Tiles", None, "cells", 0)
    );
    assert_eq!(m.local_size, [7, 1, 1]);
    assert_eq!(m.kernel.stats().input_words, 0);
    assert!(m.uniforms.is_empty());
    let values = outputs(&m, 5, &[]);
    for (i, n) in values.into_iter().enumerate() {
        assert_eq!(n, (7 * i as u32).wrapping_sub(2));
    }
    let renamed = s
        .replace("Tiles", "Bank")
        .replace("cells", "words")
        .replace("};", "} destination;")
        .replace("words[index]", "destination.words[index]");
    let other = compile_compute(&renamed).unwrap();
    assert_eq!(other.instance, Some("destination"));
    assert_eq!(m.kernel.code(), other.kernel.code());
}

#[test]
fn float_array_uses_per_dispatch_uniforms_and_global_store_without_id_on_rhs() {
    let m = compile_compute(FMA).unwrap();
    assert_eq!(
        (m.version, m.instance, m.member_type, m.local_size),
        (320, None, F32, [64, 1, 1])
    );
    assert_eq!(m.kernel.stats().input_words, 4);
    let inputs = [0.5f32, f32::NAN, 3.5, -2.].map(f32::to_bits);
    assert_eq!(outputs(&m, 2, &inputs), vec![(-6.5f32).to_bits(); 128]);
    let s = FMA
        .replace("location = 2", "location = 0")
        .replace(
            "uniform float bias;",
            "uniform highp uint unused; uniform float bias;",
        )
        .replace(
            "void main",
            "layout(location=61) uniform float dead; void main",
        )
        .replace("uint lane =", "uint x2 = unused; uint lane =");
    let m = compile_compute(&s).unwrap();
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.location))
            .collect::<Vec<_>>(),
        [("bias", 1), ("x", 0), ("y", 3)]
    );
    assert_eq!(m.kernel.stats().input_words, 4);
    assert_eq!(
        outputs(&m, 1, &[1.5f32, 2.0, f32::NAN, 3.0].map(f32::to_bits)),
        vec![6.5f32.to_bits(); 64]
    );
}

#[test]
fn every_supported_local_size_is_encoded_and_scalar_dispatch_stays_distinct() {
    for width in 1..=64 {
        let source = LOCAL.replace("local_size_x = 7", &format!("local_size_x={width}"));
        let m = compile_compute(&source).unwrap();
        assert_eq!(m.local_size, [width, 1, 1]);
        assert_eq!(outputs(&m, 2, &[]).len(), width as usize * 2);
    }
    let m = compile_compute(ADDITIVE_ES).unwrap();
    assert_eq!(m.local_size, [1; 3]);
    assert!(!m.indexed && !m.kernel.indexed());
    assert_eq!(m.member_type, U32);
    assert_eq!(m.instance, Some("result"));
    assert!(m.kernel.job_1d(JOB, CODE, OUT, &[1, 2, 3], 1, 1).is_err());
    let s = ADDITIVE_ES
        .replace("highp ", "")
        .replace("} result;", "};")
        .replace("result.word", "word")
        .replace("layout(location = 0) ", "");
    let m = compile_compute(&s).unwrap();
    assert_eq!(m.instance, None);
    assert_eq!(run(&m.kernel, &[5, 6, 7]), 37);
}

#[test]
fn unsupported_subscripts_and_racy_scalar_stores_fail_on_the_source_line() {
    for (before, after, line) in [
        ("310 es", "330 core", 1),
        ("precision highp int", "precision lowp int", 2),
        ("local_size_x = 32", "local_size_x = 0", 3),
        ("local_size_x = 32", "local_size_x = 65", 3),
        ("local_size_x = 32", "local_size_x = 4294967296", 3),
        ("local_size_x = 32", "local_size_x = 1,local_size_x = 1", 3),
        ("local_size_y = 1", "local_size_y = 2", 3),
        ("local_size_z = 1", "local_size_z = 2", 3),
        ("location = 4", "location = 1", 5),
        ("location = 4", "location = 62", 5),
        ("location = 4", "location = 4294967295", 5),
        ("uint bias;", "uint factor;", 5),
        ("binding = 2", "binding = 2,binding = 3", 6),
        ("std430", "std140", 6),
        ("writeonly buffer", "readonly buffer", 6),
        ("uint value[]", "uint value[32]", 7),
        ("uint value[]", "uint value[]; uint other", 7),
        ("} dst;", "} out;", 8),
        ("dst.value[", "dst.other[", 10),
        ("[gl_GlobalInvocationID.x]", "[0u]", 10),
        (
            "[gl_GlobalInvocationID.x]",
            "[gl_GlobalInvocationID.x + 1u]",
            10,
        ),
        ("[gl_GlobalInvocationID.x]", "[factor]", 10),
        ("gl_GlobalInvocationID.x", "gl_GlobalInvocationID.y", 10),
        ("gl_GlobalInvocationID.x", "gl_LocalInvocationID.x", 10),
        ("gl_GlobalInvocationID.x", "gl_GlobalInvocationID", 10),
        (" = gl_GlobalInvocationID.x *", " = 1.0 *", 10),
        (" + bias;", " + bias; dst.value[0u] = 0u;", 10),
    ] {
        let source = SCALE.replace(before, after);
        let diagnostic = compile_compute(&source).unwrap_err();
        assert_eq!(diagnostic.line, line, "{before} -> {after}: {diagnostic}");
    }
    for source in [
        ADDITIVE_ES.replace("local_size_x = 1", "local_size_x = 2"),
        ADDITIVE_ES.replace("product + c", "gl_GlobalInvocationID.x"),
        LOCAL.replace("cells[index]", "cells"),
        LOCAL.replace("uint index", "float index"),
        LOCAL.replace("uint offset", "uint cells"),
        LOCAL.replace("local_size_x = 7", "local_size_y = 2"),
        FMA.replace("fma(x, y, bias)", "fma(x, lane, bias)"),
        FMA.replace("float pixels", "uint pixels"),
    ] {
        assert!(compile_compute(&source).is_err(), "{source}");
    }
}

#[test]
fn omitted_axes_can_still_describe_a_single_lane_storage_kernel() {
    // ESSL 3.10 §4.4.1. Only a non-unit Y or Z needs a different store path.
    for axis in ["local_size_y = 1", "local_size_z = 1"] {
        let source = LOCAL.replace("local_size_x = 7", axis);
        let m = compile_compute(&source).unwrap();
        assert_eq!(m.local_size, [1, 1, 1]);
        assert!(m.indexed);
    }
}

#[test]
fn active_implicit_uniforms_avoid_later_explicit_locations_without_aliasing_dead_inputs() {
    let s = "#version 310 es
uniform uint inactive;
uniform float first;
uniform float other;
layout(location=1) uniform float explicitOne;
layout(location=0) uniform uint reserved;
layout(local_size_x=3) in;
layout(std430) buffer Block { float values[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    values[i] = first * other + explicitOne;
}";
    let module = compile_compute(s).unwrap();
    assert_eq!(module.binding, 0);
    assert_eq!(
        module
            .uniforms
            .iter()
            .map(|u| (u.name, u.location))
            .collect::<Vec<_>>(),
        [("first", 2), ("other", 3), ("explicitOne", 1)]
    );
    assert_eq!(module.kernel.stats().input_words, 4);
    let values = [f32::NAN, -1., 2., 3.].map(f32::to_bits);
    assert_eq!(outputs(&module, 2, &values), vec![5f32.to_bits(); 6]);
    // All slots are legal separately; the first excess declaration fails
    // before assigning any placeholder wider than the backend input range.
    let declarations = (0..62)
        .map(|i| format!("uniform uint u{i};\n"))
        .collect::<String>();
    let at_limit = LOCAL.replace("void main", &format!("{declarations}void main"));
    assert!(compile_compute(&at_limit).unwrap().uniforms.is_empty());
    let overflow = at_limit.replace("void main", "uniform uint extra; void main");
    assert!(compile_compute(&overflow).is_err());
}

#[test]
fn malformed_arrays_and_large_expressions_remain_bounded() {
    for source in [SCALE, FMA, LOCAL] {
        for (end, _) in source.trim_end().char_indices() {
            assert!(compile_compute(&source[..end]).is_err());
        }
    }
    let too_deep = format!(
        "{}gl_GlobalInvocationID.x{}",
        "(".repeat(70),
        ")".repeat(70)
    );
    let too_many = "gl_GlobalInvocationID.x + ".repeat(4200) + "1u";
    for text in [
        too_deep,
        too_many,
        "1u + ".repeat(4200) + "1u",
        "u".repeat(130),
    ] {
        let source = SCALE.replace("gl_GlobalInvocationID.x * factor + bias", &text);
        let err = compile_compute(&source).unwrap_err();
        assert!((1..=source.lines().count()).contains(&err.line));
    }
}
