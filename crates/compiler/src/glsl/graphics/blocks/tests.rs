use super::*;

fn es(stage: Stage, source: &str) -> Declarations {
    Declarations::parse(
        stage,
        &format!("#version 320 es\nprecision highp float; precision highp int;\n{source}"),
    )
    .unwrap()
}

fn link(v: &Declarations) -> Interface {
    Interface::link(v, &es(Stage::Fragment, "")).unwrap()
}

fn offsets(d: &mut Declarations, expr: &str) -> Vec<u32> {
    d.select(expr)
        .unwrap()
        .slots
        .iter()
        .map(|&i| d.words[i].offset)
        .collect()
}

#[test]
fn precision_matching_follows_the_uniform_block_column_for_each_language() {
    for version in [300, 310, 320] {
        let v = Declarations::parse(
            Stage::Vertex,
            &format!("#version {version} es\nuniform A {{highp float x;}};"),
        )
        .unwrap();
        let f = Declarations::parse(
            Stage::Fragment,
            &format!("#version {version} es\nuniform A {{mediump float x;}};"),
        )
        .unwrap();
        assert_eq!(Interface::link(&v, &f).is_ok(), version != 300);
    }
    let mut v = es(Stage::Vertex, "uniform B {vec2 y;};");
    assert!(v.default_uniform("y", 3).is_err());
    v.default_uniform("x", 3).unwrap();
    let f = es(Stage::Fragment, "uniform A {float x;};");
    assert!(Interface::link(&v, &f).is_err());
    let f = es(Stage::Fragment, "uniform A {float x;} qualified;");
    assert!(Interface::link(&v, &f).is_ok());
}

#[test]
fn context_limit_applies_to_all_elements_and_independent_of_source_version() {
    let src = "#version 310 es\nlayout(binding=70) uniform L {uint i;} lamp[2];";
    for (limit, want) in [(0, false), (36, false), (71, false), (72, true)] {
        assert_eq!(
            Declarations::parse_with_bindings(Stage::Vertex, src, limit).is_ok(),
            want
        );
    }
}

#[test]
fn vec3_scalar_padding_and_matrix_array_stride() {
    let mut v = es(
        Stage::Vertex,
        "layout(std140) uniform B { vec3 a; float b; float c[3]; mat2x3 d[2];
          layout(row_major) mat2x3 e[2]; bool f; };",
    );
    assert_eq!(offsets(&mut v, "b"), [12]);
    assert_eq!(offsets(&mut v, "c[2]"), [48]);
    assert_eq!(offsets(&mut v, "d[1]"), [96, 100, 104, 112, 116, 120]);
    assert_eq!(offsets(&mut v, "e[1]"), [176, 192, 208, 180, 196, 212]);
    assert_eq!(offsets(&mut v, "e[1][1][2]"), [212]);
    assert_eq!(v.select("f").unwrap().shape.scalar, Scalar::Bool);
    let api = link(&v);
    assert_eq!(api.blocks[0].size, 240);
    assert_eq!(
        api.uniforms
            .iter()
            .map(|u| (
                u.name.as_str(),
                u.offset,
                u.array_size,
                u.array_stride,
                u.matrix_stride,
                u.row_major
            ))
            .collect::<Vec<_>>(),
        [
            ("a", 0, 1, 0, 0, false),
            ("b", 12, 1, 0, 0, false),
            ("c[0]", 16, 3, 16, 0, false),
            ("d[0]", 64, 2, 32, 16, false),
            ("e[0]", 128, 2, 48, 16, true),
            ("f", 224, 1, 0, 0, false),
        ]
    );
}

#[test]
fn nested_structs_inherit_matrix_order_through_arrays() {
    let mut v = es(
        Stage::Vertex,
        "struct Material { vec3 rgb; float opacity; mat2x3 basis; };
         struct Light { Material m[2]; vec2 uv; };
         layout(std140,row_major) uniform;
         uniform Scene { Light lamps[2]; layout(column_major) Material sky; } scene;",
    );
    assert_eq!(
        offsets(&mut v, "scene.lamps[1].m[0].basis[1].zyx"),
        [196, 180, 164]
    );
    assert_eq!(offsets(&mut v, "scene.lamps[1].m[1].opacity"), [220]);
    assert_eq!(offsets(&mut v, "scene.sky.basis[1]"), [320, 324, 328]);
    let api = link(&v);
    assert_eq!(api.blocks[0].size, 336);
    assert_eq!(api.uniforms.len(), 17);
    assert_eq!(api.uniforms[9].name, "Scene.lamps[1].m[0].basis");
    assert_eq!(api.uniforms[9].offset, 160);
    assert!(api.uniforms[9].row_major);
    assert!(!api.uniforms[16].row_major);
}

#[test]
fn all_matrix_shapes_and_both_orders() {
    for c in 2..=4u32 {
        for r in 2..=4u32 {
            for row in [false, true] {
                let order = if row { "row_major" } else { "column_major" };
                let mut v = es(
                    Stage::Vertex,
                    &format!("layout(std140,{order}) uniform T {{mat{c}x{r} m;}};"),
                );
                let size = 16 * if row { r } else { c };
                assert_eq!(link(&v).blocks[0].size, size);
                let all = offsets(&mut v, "m");
                for col in 0..c {
                    for lane in 0..r {
                        let want = if row {
                            lane * 16 + col * 4
                        } else {
                            col * 16 + lane * 4
                        };
                        assert_eq!(all[(col * r + lane) as usize], want);
                        assert_eq!(offsets(&mut v, &format!("m[{col}][{lane}]")), [want]);
                    }
                }
                assert_eq!(link(&v).words.len(), (r * c) as usize);
            }
        }
    }
}

#[test]
fn block_arrays_share_members_but_not_bindings_or_data() {
    let mut v = es(
        Stage::Vertex,
        "layout(std140,binding=9) uniform L {uvec2 x[2][3];} lamp[2][2];",
    );
    assert_eq!(offsets(&mut v, "lamp[1][0].x[1][2].yxy"), [84, 80, 84]);
    assert_eq!(offsets(&mut v, "lamp[0][0].x[1][2].y"), [84]);
    let api = link(&v);
    assert_eq!(api.blocks.len(), 4);
    assert_eq!(api.blocks[2].name, "L[1][0]");
    for (index, b) in api.blocks.iter().enumerate() {
        assert_eq!(b.binding, index as u32 + 9);
        assert_eq!(b.members, 0..2);
        assert_eq!(b.size, 96);
    }
    assert_eq!(api.uniforms[1].name, "L.x[1][0]");
    assert_eq!(api.uniforms[1].block, 0);
    assert_eq!(api.uniforms[1].array_stride, 16);
    assert_eq!(api.uniforms[1].array_size, 3);
    assert_eq!(
        api.words.iter().map(|w| w.block).collect::<Vec<_>>(),
        [2, 2, 0]
    );
    assert_eq!(api.words[0].scalar, Scalar::Uint);
}

#[test]
fn link_reorders_local_slots_and_keeps_distinct_blocks_on_same_binding() {
    let mut v = es(
        Stage::Vertex,
        "uniform A {vec4 x;} a; uniform B {vec4 x;} b[2];",
    );
    let mut f = es(
        Stage::Fragment,
        "uniform B {vec4 x;} bs[2]; uniform A {vec4 x;} alpha; uniform C {ivec2 y;};",
    );
    assert_eq!(v.select("a.x.rbbr").unwrap().slots, [0, 1, 1, 0]);
    assert_eq!(v.select("b[1].x.r").unwrap().slots, [2]);
    assert_eq!(f.select("bs[1].x.r").unwrap().slots, [0]);
    assert_eq!(f.select("alpha.x.zw").unwrap().slots, [1, 2]);
    assert_eq!(f.select("y.x").unwrap().slots, [3]);
    let api = Interface::link(&v, &f).unwrap();
    assert_eq!(api.slots(Stage::Vertex), [0, 1, 2]);
    assert_eq!(api.slots(Stage::Fragment), [2, 1, 3, 4]);
    assert_eq!(api.words.len(), 5);
    assert_eq!(api.uniforms.len(), 3);
    assert_eq!(api.words[4].scalar, Scalar::Int);
    assert!(api.blocks.iter().all(|b| b.binding == 0 && b.fragment));
    assert!(api.blocks[0].vertex && !api.blocks[3].vertex);
}

#[test]
fn same_size_and_unused_members_do_not_mask_type_mismatches() {
    for (a, b) in [
        ("uniform A {float x;};", "uniform A {int x;};"),
        ("uniform A {vec2 x;};", "uniform A {float x,y;};"),
        ("uniform A {vec2 x;};", "uniform A {vec2 x[1];};"),
        ("uniform A {float x,y;};", "uniform A {float y,x;};"),
        ("uniform A {vec2 x;};", "uniform A {vec2 x;} z;"),
        (
            "uniform A {mat4 x;};",
            "uniform A {layout(row_major) mat4 x;};",
        ),
        (
            "uniform A {float x;};",
            "layout(binding=2) uniform A {float x;};",
        ),
        ("uniform A {float x;};", "uniform B {float x;};"),
        ("uniform A {float x;} a[1];", "uniform A {float x;} a[2];"),
        (
            "uniform A {float x;};",
            "layout(std140) uniform A {float x;};",
        ),
        (
            "layout(binding=1) uniform A {float x;};",
            "layout(binding=2) uniform A {float x;};",
        ),
        (
            "struct S {float x;}; uniform A {S a;};",
            "struct T {float x;}; uniform A {T a;};",
        ),
        (
            "struct S {float x;}; uniform A {S a;};",
            "struct S {float y;}; uniform A {S a;};",
        ),
    ] {
        assert!(
            Interface::link(&es(Stage::Vertex, a), &es(Stage::Fragment, b)).is_err(),
            "{a} / {b}"
        );
    }
}

#[test]
fn large_reflected_arrays_do_not_consume_live_words() {
    let mut v = es(
        Stage::Vertex,
        "struct S {mat2x4 value[511];}; uniform Box {S big; vec4 tail[2];};",
    );
    let api = link(&v);
    assert_eq!(api.blocks[0].size, 16384);
    assert_eq!(api.uniforms.len(), 2);
    assert!(api.words.is_empty());
    assert_eq!(offsets(&mut v, "tail[1].w"), [16380]);
    assert_eq!(link(&v).words.len(), 1);
    assert!(
        Declarations::parse(
            Stage::Vertex,
            "#version 330 core\n
        struct S {mat2x4 value[511];}; layout(row_major) uniform Box {S big;};"
        )
        .is_err()
    );
}

#[test]
fn failed_selections_do_not_allocate_input_slots() {
    let mut v = es(Stage::Vertex, "uniform A {vec2 c[3];mat2 m;} x[2];");
    for bad in [
        "",
        "x",
        "x.c",
        "x[2].m",
        "x[-1].m",
        "x[i].c",
        "x[0].c[3]",
        "x[0].c[1].z",
        "x[0].c[1].xr",
        "x[0].c[1].xyzwx",
        "x[0].m.xy",
        "x[0].m[0][2]",
        "x[0].m[0][0][1]",
        "x[0].m[0].x[0]",
        "x[0].c[1] + 1",
        "x[0].z",
        "A.m",
    ] {
        assert!(v.select(bad).is_err(), "{bad}");
        assert!(v.words.is_empty(), "{bad}");
    }
}

#[test]
fn desktop_and_es_language_gates_and_shared_precision_preprocessor() {
    let body = "layout(std140) uniform B {float f;};";
    for (version, pass) in [
        ("100", false),
        ("110", false),
        ("120", false),
        ("130", false),
        ("140", true),
        ("150 core", true),
        ("330 core", true),
        ("300 es", true),
        ("310 es", true),
        ("320 es", true),
    ] {
        let source = format!("#version {version}\n{body}");
        assert_eq!(
            Declarations::parse(Stage::Vertex, &source).is_ok(),
            pass,
            "{source}"
        );
    }
    let mut f = Declarations::parse(
        Stage::Fragment,
        "#version 300 es
        #ifdef GL_FRAGMENT_PRECISION_HIGH
        precision highp float;
        #else
        invalid;
        #endif
        /* ignored */ uniform B { float x; } b;",
    )
    .unwrap();
    assert_eq!(offsets(&mut f, "b /* ignored */ . x"), [0]);
    assert!(
        Declarations::parse(Stage::Fragment, "#version 300 es\nuniform B {float x;};").is_err()
    );
    for src in [
        "140\nuniform B {float x;} instance;",
        "330 core\nlayout(binding=0) uniform B {float x;};",
        "300 es\nlayout(binding=1) uniform B {float x;};",
        "300 es\nuniform B {vec3 x[1][2];};",
        "330 core\nuniform B {float x[1][2];};",
    ] {
        assert!(
            Declarations::parse(Stage::Vertex, &format!("#version {src}")).is_err(),
            "{src}"
        );
    }
}

#[test]
fn packed_blocks_have_the_places_of_shared_ones() {
    let body = "uniform B { float a; mat3 b; vec3 c[2]; } b;";
    for global in [false, true] {
        let of = |layout: &str| {
            let source = match global {
                true => format!("layout({layout}) uniform; {body}"),
                false => format!("layout({layout}) {body}"),
            };
            let source = format!("#version 300 es\n{source}");
            let mut declarations = Declarations::parse(Stage::Vertex, &source).unwrap();
            ["b.a", "b.b", "b.c[1]"].map(|name| offsets(&mut declarations, name))
        };
        assert_eq!(of("packed"), of("shared"));
    }
}

#[test]
fn invalid_declarations_are_bounded_and_report_source_lines() {
    for bad in [
        "uniform A {};",
        "uniform A {mat3 x,x;};",
        "uniform A {vec3 x;}; uniform B {vec3 x;};",
        "uniform A {float x;} b; uniform B {int b;};",
        "struct X {X x;};",
        "struct X {float a;}; struct X {float a;};",
        "uniform A {sampler2D s;};",
        "uniform A {struct S {vec4 v;} x;};",
        "uniform A {vec4 gl_bad;};",
        "uniform A {highp bool b;};",
        "uniform A {float x[];};",
        "uniform A {float x[0];};",
        "uniform A {float x[1025];};",
        "uniform A {float x[4294967295];};",
        "uniform A {float x[2][4294967295];};",
        "uniform A {int x;} b[13];",
        "uniform A {int x;} b[4294967295][4294967295];",
        "layout(binding=71) uniform A {int x;} b[2];",
        "layout(binding=4294967295) uniform A {int x;};",
        "layout(binding=0) uniform;",
        "layout(std430) uniform A {float x;};",
        "uniform A {layout(offset=16) float x;};",
        "uniform A {layout(binding=1) int x;};",
    ] {
        let result = Declarations::parse(Stage::Vertex, &format!("#version 320 es\n\n{bad}"));
        assert_eq!(result.err().map(|e| e.line), Some(3), "{bad}");
    }
}

#[test]
fn reader_hooks_preserve_unrelated_tokens_and_static_operand_boundaries() {
    let (mut p, lang, _) = preamble(
        Stage::Vertex,
        "#version 330 core\n
      layout(std140) uniform View {mat4 proj;} b;
      layout(location=0) in vec2 pos; uniform vec4 x;
      b.proj[1].x + x",
        false,
    )
    .unwrap();
    let mut v = Declarations::new(Stage::Vertex, lang, 36);
    assert!(v.declaration(&mut p).unwrap());
    let pos = p.at;
    assert!(!v.declaration(&mut p).unwrap());
    assert_eq!(p.at, pos);
    while !p.eat(";") {
        p.take().unwrap();
    }
    assert!(!v.declaration(&mut p).unwrap());
    while !p.eat(";") {
        p.take().unwrap();
    }
    assert!(v.global("b", 8).is_err());
    let selected = v.operand(&mut p).unwrap().unwrap();
    assert_eq!(selected.slots, [0]);
    p.expect("+").unwrap();
    assert!(v.operand(&mut p).unwrap().is_none());
    assert_eq!(p.current().text, "x");
}
