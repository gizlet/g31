//! Observe actual linked G31 clauses and their stage-local FAU values.
use super::{
    Program, Stage, compile_sampled_fragment, compile_shader, link, link_with_clip_distances,
    model, pair,
};
use g31_compiler::graphics::{
    blocks::Scalar, compile_compat_fragment, compile_compat_vertex, link_with_feedback,
};

const SCENE: &str =
    "layout(std140) uniform Scene {mat2 basis; vec2 shift; float scale; vec4 tint[2];} scene;";
const VS: &str = "layout(location=0) in vec2 position;
void main(){
    gl_Position=vec4((scene.basis[0]*position.x+scene.basis[1]*position.y)*scene.scale+scene.shift,0.0,1.0);
}";
const FS: &str = "uniform vec4 bias; layout(location=0) out vec4 result;
void main(){result=scene.tint[1]+bias;}";

fn pack(p: &Program, default: &[f32], data: &[&[f32]]) -> Vec<f32> {
    let mut result = default.to_vec();
    for word in &p.blocks().words {
        assert_eq!(word.scalar, Scalar::Float);
        assert_eq!(word.offset % 4, 0);
        result.push(data[word.block][word.offset as usize / 4]);
    }
    assert_eq!(result.len(), p.uniform_words());
    result
}

fn offsets(p: &Program) -> Vec<u32> {
    p.blocks().words.iter().map(|w| w.offset).collect()
}

#[test]
fn sampler_and_default_uniform_indices_do_not_alias_block_entries() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    let f = compile_sampled_fragment(
        "#version 300 es
        precision highp float;in vec2 uv;uniform highp sampler2D tex;
        layout(std140) uniform Filter {float unused;vec4 scale;} filterBlock;
        uniform float intensity;out vec4 c;
        void main(){c=texture(tex,uv)*filterBlock.scale*intensity;}",
    )
    .unwrap();
    let p = link(&v, &f).unwrap();
    assert_eq!(p.sampler(), Some("tex"));
    assert_eq!(p.uniforms().len(), 1);
    assert_eq!(p.uniforms()[0].name, "intensity");
    assert!(p.uses_uniform(Stage::Fragment, 0));
    assert!(p.uses_uniform(Stage::Fragment, 1));
    assert!(!p.uses_uniform(Stage::Fragment, 2));
    assert!(!p.uses_uniform(Stage::Vertex, 1));
    assert_eq!(offsets(&p), [16, 20, 24, 28]);
    let data = pack(&p, &[0.5], &[&[0., 0., 0., 0., 1., 0.5, 0.25, 1.]]);
    let push = p.push(Stage::Fragment, [64; 2], &data).unwrap();
    assert_eq!(
        model(&p.code()[p.fragment_entry()..], &push, [0.25, 0.5, 0., 1.])[0],
        Some([0.125, 0.125, 0.09375, 0.25])
    );
}

#[test]
fn a_packed_block_has_its_members_where_a_shared_one_has_them() {
    let stage = |stage, layout: &str| {
        let block = format!("layout({layout}) uniform Numbers {{ float a; vec3 b; mat2 c; }};");
        let main = match stage {
            Stage::Vertex => "in vec4 at; void main() { gl_Position = at + vec4(b, a); }",
            _ => "out vec4 color; void main() { color = vec4(b, c[1].x); }",
        };
        format!("#version 300 es\nprecision highp float;\n{block}\n{main}")
    };
    let program = |vertex, fragment| {
        let sources = [(Stage::Vertex, vertex), (Stage::Fragment, fragment)];
        let [vertex, fragment] = sources.map(|(kind, layout)| stage(kind, layout));
        let vertex = compile_shader(Stage::Vertex, &vertex).unwrap();
        link(
            &vertex,
            &compile_shader(Stage::Fragment, &fragment).unwrap(),
        )
    };
    let packed = offsets(&program("packed", "packed").unwrap());
    assert_eq!(packed, offsets(&program("shared", "shared").unwrap()));
    assert_eq!(packed, [16, 20, 24, 0, 48]);
    program("packed", "shared").map(drop).unwrap_err();
}

#[test]
fn malformed_inputs_matrices_and_non_float_reads_fail_before_codegen() {
    for (fields, expr) in [
        ("mat2 m;", "b.m"),
        ("mat2 m;", "vec4(b.m)"),
        ("mat2 m;", "b.m + vec4(1.0)"),
        ("mat2 m;", "b.m.xyzw"),
        ("mat2 m;", "b.m * vec4(1.0)"),
        ("mat2 m;", "b.m[2]"),
        ("mat2 m;", "vec4(b.m[0][2])"),
        ("mat2 m;", "vec4(b.m[0].w)"),
        ("ivec4 x;", "b.x"),
        ("uint x;", "vec4(b.x)"),
        ("bool x;", "vec4(b.x)"),
        ("vec4 x[2];", "b.x[p.x]"),
        ("vec4 x[2];", "b.x[4294967295]"),
        ("vec4 x[2];", "b.x"),
        ("vec4 x;", "B.x"),
        ("vec4 x;", "x"),
    ] {
        let v = format!(
            "#version 330 core\nin vec2 p;uniform B {{{fields}}} b;
            void main(){{gl_Position={expr};}}"
        );
        assert!(compile_shader(Stage::Vertex, &v).is_err(), "{v}");
        let f = format!(
            "#version 330 core\nout vec4 c;uniform B {{{fields}}} b;
            void main(){{c={expr};}}"
        );
        assert!(compile_shader(Stage::Fragment, &f).is_err(), "{f}");
    }
}

#[test]
fn block_signatures_and_global_names_checked_even_when_unused() {
    let source = |declaration: &str| {
        format!(
            "#version 330 core\nin vec2 p;{declaration}
        void main(){{gl_Position=vec4(p,0.0,1.0);}}"
        )
    };
    for duplicate in [
        "uniform B {float p;};",
        "uniform B {float y;} p;",
        "uniform B {float u;};uniform float u;",
        "uniform float u;uniform B {float u;};",
        "uniform B {float u;};uniform B {float v;};",
        "struct S {float u;};struct S {float v;};",
    ] {
        assert!(
            compile_shader(Stage::Vertex, &source(duplicate)).is_err(),
            "{duplicate}"
        );
    }
    let vertex_source =
        source("struct S {vec3 a; float b;};layout(std140) uniform U {S data[2];};");
    let v = compile_shader(Stage::Vertex, &vertex_source).unwrap();
    for mismatch in [
        "uniform vec4 data;",
        "layout(std140) uniform Other {vec4 data;};",
        "struct S {vec3 a; int b;};layout(std140) uniform U {S data[2];};",
        "struct S {vec3 a; float b;};layout(std140) uniform U {S data[1];};",
        "struct S {vec3 a; float b;};layout(std140) uniform U {S data[2];} b;",
    ] {
        let f = format!("#version 330 core\n{mismatch}out vec4 c;void main(){{c=vec4(1.0);}}");
        assert!(
            link(&v, &compile_shader(Stage::Fragment, &f).unwrap()).is_err(),
            "{f}"
        );
    }
}

#[test]
fn linked_and_stage_push_limits_include_block_words_without_wrapping() {
    let sum = |n| {
        (0..n)
            .map(|i| format!("a[{i}]"))
            .collect::<Vec<_>>()
            .join("+")
    };
    let vertex = |n| {
        format!(
            "#version 330 core\nin vec2 p;uniform V {{vec4 a[17];}} v;
         void main(){{gl_Position={};}}",
            sum(n).replace("a[", "v.a[")
        )
    };
    let fragment = |n| {
        format!(
            "#version 330 core\nout vec4 c;uniform F {{vec4 a[17];}} f;
         void main(){{c={};}}",
            sum(n).replace("a[", "f.a[")
        )
    };
    let link_n = |nv, nf| {
        link(
            &compile_shader(Stage::Vertex, &vertex(nv)).unwrap(),
            &compile_shader(Stage::Fragment, &fragment(nf)).unwrap(),
        )
    };
    let p = link_n(12, 16).unwrap();
    assert_eq!(p.uniform_words(), 112);
    let values = vec![0.03125; 112];
    let push = p.push(Stage::Fragment, [32; 2], &values).unwrap();
    assert_eq!(push.len(), 64);
    assert_eq!(
        model(&p.code()[p.fragment_entry()..], &push, [0.; 4])[0],
        Some([0.5; 4])
    );
    assert!(link_n(13, 16).is_err());
    assert!(link_n(1, 17).is_err());
    assert!(link_n(15, 1).is_err());
}

#[test]
fn scene_reference_executes_the_same_std140_bytes_in_five_languages() {
    for version in ["140", "330 core", "300 es", "310 es", "320 es"] {
        for expression in [
            "scene.basis[0]*position.x+scene.basis[1]*position.y",
            "scene.basis*position",
        ] {
            let source = |tail: &str| {
                let prefix = if version.ends_with(" es") {
                    "precision highp float;\n"
                } else {
                    ""
                };
                let src = format!("#version {version}\n{prefix}{SCENE}\n{tail}");
                if version == "140" {
                    src.replace("} scene;", "};")
                        .replace("scene.", "")
                        .replace("layout(location=0) ", "")
                } else {
                    src
                }
            };
            let vs = source(&VS.replace(
                "scene.basis[0]*position.x+scene.basis[1]*position.y",
                expression,
            ));
            let fs = source(FS);
            let p = if version == "140" {
                link(
                    &compile_compat_vertex(&vs).unwrap(),
                    &compile_compat_fragment(&fs).unwrap(),
                )
                .unwrap()
            } else {
                pair(&vs, &fs)
            };
            assert_eq!(p.uniforms().len(), 1);
            assert_eq!(p.uniforms()[0].name, "bias");
            assert_eq!(p.uniforms()[0].word, 0);
            assert!(!p.uses_uniform(Stage::Vertex, 0));
            assert!(p.uses_uniform(Stage::Fragment, 0));
            assert_eq!(p.uniform_words(), 15);
            let i = p.blocks();
            assert_eq!(i.blocks.len(), 1);
            let b = &i.blocks[0];
            assert_eq!((b.name.as_str(), b.size, b.binding), ("Scene", 80, 0));
            assert!(b.vertex && b.fragment);
            assert_eq!(b.members, 0..4);
            assert_eq!(
                i.uniforms[3].name,
                if version == "140" {
                    "tint[0]"
                } else {
                    "Scene.tint[0]"
                }
            );
            assert_eq!(i.uniforms[3].array_stride, 16);
            assert_eq!(i.uniforms[0].matrix_stride, 16);
            assert_eq!(offsets(&p), [0, 4, 16, 20, 40, 32, 36, 64, 68, 72, 76]);
            let mut scene = [f32::NAN; 20];
            scene[..2].copy_from_slice(&[2., 1.]);
            scene[4..6].copy_from_slice(&[-1., 2.]);
            scene[8..11].copy_from_slice(&[0.125, 0.25, 0.5]);
            scene[16..].copy_from_slice(&[0.25, 0.5, 0.75, 1.]);
            let values = pack(&p, &[0.125, -0.25, 0.25, 0.], &[&scene]);
            assert!(p.push(Stage::Vertex, [64, 32], &values[1..]).is_err());
            let (v, f) = p.code().split_at(p.fragment_entry());
            let vp = p.push(Stage::Vertex, [64, 32], &values).unwrap();
            let fp = p.push(Stage::Fragment, [64, 32], &values).unwrap();
            assert_eq!(
                model(v, &vp, [0.25, -0.5, 0., 1.])[0],
                Some([52., 14., 0.5, 1.])
            );
            assert_eq!(model(f, &fp, [0.; 4])[0], Some([0.375, 0.25, 1., 1.]));
        }
    }
}

#[test]
fn row_major_nested_structs_share_only_live_words_across_stages() {
    let header = "#version 320 es\nprecision highp float;
        struct Shape { mat2x3 transform; vec4 color; };
        layout(std140,row_major,binding=5) uniform B {Shape s[2];} ";
    let v = format!(
        "{header}vs[2];
        layout(location=0) in vec2 pos;
        void main(){{vec3 xyz=vs[1].s[1].transform*pos;gl_Position=vec4(xyz,vs[1].s[1].color.a);}}"
    );
    let f = format!(
        "{header}fs[2];out vec4 result;
        void main(){{result=vec4(fs[1].s[1].color.aarg);}}"
    );
    let p = pair(&v, &f);
    assert_eq!(p.blocks().blocks.len(), 2);
    assert_eq!(p.blocks().blocks[1].binding, 6);
    assert!(p.blocks().blocks[1].vertex && p.blocks().blocks[1].fragment);
    assert!(!p.blocks().blocks[0].vertex && !p.blocks().blocks[0].fragment);
    assert_eq!(offsets(&p), [64, 80, 96, 68, 84, 100, 124, 112, 116]);
    assert_eq!(p.blocks().slots(Stage::Fragment), [6, 7, 8]);
    let mut b = [f32::NAN; 32];
    b[16..18].copy_from_slice(&[1., 2.]);
    b[20..22].copy_from_slice(&[2., -1.]);
    b[24..26].copy_from_slice(&[1., -2.]);
    b[28..].copy_from_slice(&[0.25, 0.5, 0.75, 1.]);
    let values = pack(&p, &[], &[&[], &b]);
    let (v, f) = p.code().split_at(p.fragment_entry());
    let vp = p.push(Stage::Vertex, [32; 2], &values).unwrap();
    let fp = p.push(Stage::Fragment, [32; 2], &values).unwrap();
    assert_eq!(
        model(v, &vp, [0.25, 0.125, 0., 1.])[0],
        Some([24., 22., 0.5, 1.])
    );
    assert_eq!(model(f, &fp, [0.; 4])[0], Some([1., 1., 0.25, 0.5]));
}

#[test]
fn feedback_only_uniforms_precede_the_union_of_capture_and_raster_block_words() {
    let v = compile_shader(
        Stage::Vertex,
        "#version 330 core
      in vec2 p;out vec4 data;uniform vec4 factor;
      layout(std140) uniform Bank {vec4 offset;vec4 custom;float limit;};
      void main(){gl_Position=vec4(p,0.0,1.0)+offset;data=custom*factor;gl_ClipDistance[0]=limit;}",
    )
    .unwrap();
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
      layout(std140) uniform Bank {vec4 offset;vec4 custom;float limit;};
      uniform vec4 bias;out vec4 c;void main(){c=offset+bias;}",
    )
    .unwrap();
    let link = |f, clip| link_with_feedback(&v, f, clip, &[], 1, &["data"], true).unwrap();
    let p = link(Some(&f), 0);
    assert_eq!(p.uniforms()[0].name, "bias");
    assert_eq!(p.uniforms()[1].name, "factor");
    assert_eq!(p.blocks(), link(Some(&f), 1).blocks());
    assert_eq!(offsets(&p), [0, 4, 8, 12, 16, 20, 24, 28, 32]);
    let data = [0.25, 0., 0., 0., 0.25, 0.5, 0.125, 1., 0.5];
    let values = pack(&p, &[0.5, 0.25, 0.125, 1., 2., 0.5, 4., 1.], &[&data]);
    let capture = p.feedback().unwrap();
    let raw = capture.push(&values).unwrap();
    assert_eq!(
        model(capture.code(), &raw, [0.; 4])[0],
        Some([0.5, 0.25, 0.5, 1.])
    );
    let (vcode, fcode) = p.code().split_at(p.fragment_entry());
    let vertex = p.push(Stage::Vertex, [16; 2], &values).unwrap();
    let fragment = p.push(Stage::Fragment, [16; 2], &values).unwrap();
    assert_eq!(model(vcode, &vertex, [0.; 4])[0], Some([10., 8., 0.5, 1.]));
    assert_eq!(
        model(fcode, &fragment, [0.; 4])[0],
        Some([0.75, 0.25, 0.125, 1.])
    );
    let poly = p.polygon().unwrap();
    assert_eq!(poly.capture().blocks(), p.blocks());
    assert_eq!(poly.raster().blocks(), p.blocks());
    assert_eq!(
        poly.raster()
            .push(Stage::Fragment, [16; 2], &values)
            .unwrap(),
        fragment
    );
    let only = link(None, 0);
    assert_eq!(only.uniforms()[0].name, "factor");
    assert_eq!(offsets(&only), [16, 20, 24, 28]);
    assert!(only.blocks().blocks[0].vertex && !only.blocks().blocks[0].fragment);
    let values = pack(&only, &[2., 0.5, 4., 1.], &[&data]);
    let raw = only.push(Stage::Vertex, [16; 2], &values).unwrap();
    assert_eq!(
        model(only.code(), &raw, [0.; 4])[0],
        Some([0.5, 0.25, 0.5, 1.])
    );
}

#[test]
fn dead_large_arrays_and_unwritten_varyings_keep_reflection_without_fau_pressure() {
    let mut v = String::from(
        "#version 330 core\nin vec2 p;
        layout(std140) uniform Big { mat4 elements[255]; vec4 last[4]; } b;
        out vec4 ignored;void main(){",
    );
    for i in 0..22 {
        v.push_str(&format!("mat4 dead{i}=b.elements[{i}];"));
    }
    v.push_str("ignored=b.last[1];gl_Position=vec4(p,b.last[3].xy);}");
    let f =
        "#version 330 core\nlayout(std140) uniform Big {mat4 elements[255];vec4 last[4];} other;
            layout(std140) uniform Unused {int value;};out vec4 c;void main(){c=vec4(1.0);}";
    let p = pair(&v, f);
    assert_eq!(p.blocks().blocks[0].size, 16384);
    assert_eq!(p.blocks().uniforms.len(), 3);
    assert_eq!(offsets(&p), [16368, 16372]);
    assert_eq!(p.uniform_words(), 2);
    assert!(p.blocks().blocks[0].vertex && !p.blocks().blocks[0].fragment);
    assert!(!p.blocks().blocks[1].vertex && !p.blocks().blocks[1].fragment);
    assert_eq!(p.blocks().uniforms[2].shape.scalar, Scalar::Int);
    assert_eq!(
        p.blocks(),
        link_with_clip_distances(
            &compile_shader(Stage::Vertex, &v).unwrap(),
            &compile_shader(Stage::Fragment, f).unwrap(),
            0
        )
        .unwrap()
        .blocks()
    );
}
