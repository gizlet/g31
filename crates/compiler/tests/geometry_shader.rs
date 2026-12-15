//! Independent interpretation of the emitted v7 tuples. The test never
//! substitutes host execution for an application shader or render node.
#[path = "../../bifrost/tests/polygon/decode.rs"]
mod decode;
use g31_compiler::glsl::geometry::{Shader, compile};

fn run(s: &Shader, input: &[f32], base: u32, instance: u32) -> Vec<f32> {
    assert_eq!(s.kernel.uniform_words(), 2);
    assert_eq!(s.kernel.local(), s.invocations);
    assert_eq!(s.kernel.input_stride(), 16 * s.input_vertices);
    assert_eq!(
        s.kernel.output_stride(),
        16 + 48 * s.max_primitives * s.output_vertices
    );
    decode::run(&s.kernel, input, &[base as f32, instance as f32])
}
const DEAD: [f32; 12] = [0., 0., 2., 1., 0., 0., 0., 0., 1., 0., 0., 0.];

#[test]
fn per_instance_ids_and_invocation_dependent_point_counts() {
    let src = "#version 320 es
    precision highp float; precision highp int;
    layout(points,invocations=3) in;
    layout(max_vertices=3,points) out;
    flat out highp vec4 rgba;
    void main(){
        if(gl_PrimitiveIDIn==0 && gl_InvocationID==1) return;
        for(int i=0;i<3;++i){
            if(i<=gl_InvocationID){
                gl_Position=gl_in[0].gl_Position+vec4(float(i),0.0,0.0,0.0);
                gl_PrimitiveID=gl_PrimitiveIDIn+1;
                rgba=vec4(float(gl_PrimitiveIDIn),float(gl_InvocationID),float(i),1.0);
                EmitVertex();
            }
        }
    }";
    let s = compile(src).unwrap();
    assert!(s.flat && !s.writes_point_size && s.writes_primitive_id);
    assert_eq!(s.varying, "rgba");
    assert_eq!(
        (s.version, s.max_vertices, s.max_primitives, s.invocations),
        (320, 3, 3, 3)
    );
    let input: Vec<_> = (0..7).flat_map(|x| [x as f32, 2., 3., 1.]).collect();
    let out = run(&s, &input, 1_048_583, 3);
    for (index, record) in out.as_chunks::<40>().0.iter().copied().enumerate() {
        let group = index / 3;
        let id = (group + 1_048_583) % 3;
        let lane = index % 3;
        let n = if id == 0 && lane == 1 { 0 } else { lane + 1 };
        assert_eq!(record[..4], [n as f32, n as f32, id as f32, lane as f32]);
        for (i, v) in record[4..].as_chunks::<12>().0.iter().copied().enumerate() {
            if i >= n {
                assert_eq!(v, DEAD);
                continue;
            }
            assert_eq!(
                v,
                [
                    group as f32 + i as f32,
                    2.,
                    3.,
                    1.,
                    id as f32,
                    lane as f32,
                    i as f32,
                    1.,
                    1.,
                    id as f32 + 1.,
                    0.,
                    0.
                ]
            );
        }
    }
}

#[test]
fn conditional_end_does_not_connect_independent_strips() {
    let source = "#version 330 core
    layout(lines) in;layout(line_strip,max_vertices=6) out;
    out vec4 tint;
    void main(){
        EndPrimitive();
        for(int i=0;i<6;i++){
            if(i==1 || (i==3 && gl_in[0].gl_Position.x>0.0)){
                EndPrimitive(); EndPrimitive();
            }
            vec4 p=gl_in[1].gl_Position;
            gl_Position=p;
            float k=float(i);
            if(gl_PrimitiveIDIn%2==1){k+=10.0;}else{k-=1.0;}
            tint=vec4(k);
            gl_PointSize=k+2.0;
            EmitVertex();
        }
    }";
    let s = compile(source).unwrap();
    assert!(s.writes_point_size && !s.writes_primitive_id);
    assert_eq!(
        (
            s.version,
            s.input_vertices,
            s.output_vertices,
            s.max_primitives
        ),
        (330, 2, 2, 5)
    );
    let out = run(
        &s,
        &[
            1., 2., 3., 1., 4., 5., 6., 1., -1., 2., 3., 1., 7., 8., 9., 1.,
        ],
        0,
        2,
    );
    for (i, row) in out.as_chunks::<124>().0.iter().copied().enumerate() {
        let order: &[usize] = if i == 0 {
            &[1, 2, 3, 4, 4, 5]
        } else {
            &[1, 2, 2, 3, 3, 4, 4, 5]
        };
        assert_eq!(row[..4], [6., (order.len() / 2) as f32, i as f32, 0.]);
        for (j, v) in row[4..].as_chunks::<12>().0.iter().copied().enumerate() {
            let Some(&index) = order.get(j) else {
                assert_eq!(v, DEAD);
                continue;
            };
            let x = index as f32 + if i == 0 { -1. } else { 10. };
            assert_eq!(v[0], if i == 0 { 4. } else { 7. });
            assert_eq!(v[4..8], [x; 4]);
            assert_eq!(v[8..], [x + 2., i as f32, 0., 0.]);
        }
    }
}

#[test]
fn partial_strips_reset_triangle_winding_and_preserve_each_vertex() {
    let s = compile(
        "#version 330 core
    layout(triangles) in;layout(triangle_strip,max_vertices=7) out;
    out vec4 color;
    void main(){
        for(int i=0;i<7;++i){
            gl_Position=gl_in[i%3].gl_Position;
            color=vec4(float(i));
            EmitVertex();
            if(i==0||i==4)EndPrimitive();
        }
    }",
    )
    .unwrap();
    let output = run(&s, &[0., 0., 0., 1., 1., 0., 0., 1., 2., 0., 0., 1.], 0, 1);
    assert_eq!(output[..4], [7., 2., 0., 0.]);
    for (row, i) in output[4..]
        .as_chunks::<12>()
        .0
        .iter()
        .copied()
        .zip([1, 2, 3, 3, 2, 4])
    {
        assert_eq!(row[0], (i % 3) as f32);
        assert_eq!(row[4..8], [i as f32; 4]);
    }
    assert!(
        output[4 + 12 * 6..]
            .as_chunks::<12>()
            .0
            .iter()
            .copied()
            .all(|v| v == DEAD)
    );
}

#[test]
fn zero_output_and_incomplete_primitives_still_write_the_whole_segment() {
    for (body, n) in [
        ("", 0.),
        (
            "gl_Position=gl_in[0].gl_Position;shade=vec4(1.0);EmitVertex();EndPrimitive();",
            1.,
        ),
    ] {
        let source = format!(
            "#version 330 core\nlayout(points) in;layout(triangle_strip,max_vertices=1) out;out vec4 shade;void main(){{{body}}}"
        );
        let shader = compile(&source).unwrap();
        assert_eq!(shader.max_primitives, 1);
        let output = run(&shader, &[1., 2., 3., 1.], 0, 1);
        assert_eq!(output[..4], [n, 0., 0., 0.]);
        assert!(
            output[4..]
                .as_chunks::<12>()
                .0
                .iter()
                .copied()
                .all(|v| v == DEAD)
        );
    }
}

const COUNTER: &str = "#version 320 es
precision highp float;
precision highp int;
layout(points) in;
layout(invocations=2) in;
layout(points,max_vertices=1) out;
layout(std430,binding=0) buffer Counters { uint calls; };
out vec4 shade;
void main(){
    atomicAdd(calls,1u);
    if(gl_InvocationID==0 || gl_PrimitiveIDIn==0)return;
    gl_Position=gl_in[0].gl_Position;
    shade=vec4(float(gl_PrimitiveIDIn));
    EmitVertex();
}";
#[test]
fn one_atomic_per_invocation_before_any_early_return() {
    let s = compile(COUNTER).unwrap();
    assert!(s.kernel.uses_counter());
    assert_eq!(s.kernel.uniform_words(), 2);
    let mut n = u32::MAX - 3;
    let out = decode::run_with_counter(&s.kernel, &[0., 0., 0., 1.].repeat(3), &[0., 3.], &mut n);
    assert_eq!(n, 2);
    for (i, r) in out.as_chunks::<16>().0.iter().enumerate() {
        let expected = if i == 3 || i == 5 { 1. } else { 0. };
        assert_eq!(r[..4], [expected, expected, (i / 2) as f32, (i % 2) as f32]);
        if expected == 0. {
            assert_eq!(r[4..], DEAD)
        }
    }
    for bad in [
        "if(true) atomicAdd(calls,1u);",
        "return; atomicAdd(calls,1u);",
        "atomicAdd(calls,1u); atomicAdd(calls,1u);",
        "atomicAdd(calls,2u);",
        "atomicAdd(other,1u);",
        "atomicAdd(calls,1);",
    ] {
        assert!(
            compile(&COUNTER.replace("atomicAdd(calls,1u);", bad)).is_err(),
            "{bad}"
        );
    }
    for (a, b) in [
        ("binding=0", "binding=1"),
        ("std430", "std140"),
        ("uint calls", "int calls"),
        ("calls;", "calls[4];"),
    ] {
        assert!(compile(&COUNTER.replace(a, b)).is_err());
    }
}

#[test]
fn profile_limits_branch_join_and_reads_are_checked_before_encoding() {
    let valid = "#version 320 es
layout(lines,invocations=2) in;
layout(points,max_vertices=1) out;
out vec4 outputColor;
void main(){
    vec4 p=gl_in[gl_InvocationID].gl_Position;
    if(p.y<0.0){outputColor=p.wzyx;}else{outputColor=p;}
    gl_Position=p;
    EmitVertex();
}";
    let s = compile(valid).unwrap();
    let got = run(&s, &[1., -2., 3., 1., 4., 5., 6., 1.], 0, 1);
    assert_eq!(got[8..12], [1., 3., -2., 1.]);
    assert_eq!(got[24..28], [4., 5., 6., 1.]);
    for (a, b) in [
        ("320 es", "310 es"),
        ("320 es", "330 core"),
        ("invocations=2", "invocations=0"),
        ("invocations=2", "invocations=3"),
        ("max_vertices=1", "max_vertices=65"),
        ("max_vertices=1", "max_vertices=0"),
        ("layout(points,", "layout(lines,"),
        ("gl_in[gl_InvocationID]", "gl_in[2]"),
        ("gl_in[gl_InvocationID]", "gl_in[-1]"),
        ("gl_in[gl_InvocationID]", "gl_in[0.0]"),
        ("p.wzyx", "p.zzzzx"),
        ("else{outputColor=p;}", ""),
        ("gl_Position=p;", "gl_Position=p.xyz;"),
        ("EmitVertex();", "EmitVertex();EmitVertex();"),
        ("EmitVertex();", "gl_PointSize=4.0;EmitVertex();"),
    ] {
        assert!(compile(&valid.replace(a, b)).is_err(), "{a} => {b}");
    }
    let declared = valid
        .replace(
            "320 es",
            "320 es\n#extension GL_EXT_geometry_point_size : require",
        )
        .replace("EmitVertex();", "gl_PointSize=4.0;EmitVertex();");
    assert!(compile(&declared).unwrap().writes_point_size);
    let bad = valid.replace("p.wzyx", "p.zywq");
    assert_eq!(compile(&bad).unwrap_err().line, 7);
    for i in 0..valid.len() {
        assert!(compile(&valid[..i]).is_err(), "{i}")
    }
    let nested = format!("{}0.0{}", "(".repeat(128), ")".repeat(128));
    assert!(compile(&valid.replace("p.y", &nested)).is_err());
}

const APP: &str = include_str!("../../egl/tests/geometry.c");

fn literal(name: &str) -> String {
    let marker = format!("static const char {name}[] =");
    APP.split_once(&marker)
        .unwrap_or_else(|| panic!("absent fixture {name}"))
        .1
        .split_once("\";")
        .unwrap()
        .0
        .lines()
        .map(|line| line.trim().trim_matches('"').replace("\\n", "\n"))
        .collect()
}
fn vertices(name: &str) -> Vec<f32> {
    let marker = format!("static const Corner {name}[] = {{");
    APP.split_once(&marker)
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split([',', '{', '}'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('f').parse().unwrap())
        .collect()
}

fn expected(width: usize, group: usize, lane: usize, empty: bool) -> (usize, Vec<[i32; 2]>) {
    if empty {
        return (0, vec![]);
    }
    let y = 8 + 16 * lane as i32;
    match (width, group) {
        (1, 0) => (2, vec![[8, y], [16, y]]),
        (1, 1) => (0, vec![]),
        (1, 2) => (1, vec![[40, y]]),
        // The first emitted line endpoint is an incomplete primitive.
        (2, 0) => (4, vec![[8, 20], [24, 20], [24, 20], [24, 36]]),
        (2, 1) => (3, vec![[36, 20], [52, 20]]),
        // The final two vertices of each invocation start a fresh strip.
        (3, 0) => (
            6,
            vec![[8, 8], [24, 8], [8, 24], [8, 24], [24, 8], [24, 24]],
        ),
        (3, 1) => (5, vec![[36, 8], [52, 8], [36, 24]]),
        _ => unreachable!(),
    }
}

fn compare_capture(s: &Shader, mut input: Vec<f32>, empty: bool) {
    let width = s.output_vertices as usize;
    let invocations = s.invocations as usize;
    let groups = input.len() / (width * 4);
    assert_eq!(groups, if width == 1 { 3 } else { 2 });
    for v in input.as_chunks_mut::<4>().0 {
        assert!(v[0] > v[3], "fixture must enter GS before clipping");
        if empty {
            v[2] = -0.5
        }
    }
    let mut counter = 37;
    let output = decode::run_with_counter(&s.kernel, &input, &[0., groups as f32], &mut counter);
    assert_eq!(
        counter,
        37 + if s.version == 320 {
            groups as u32 * s.invocations
        } else {
            0
        }
    );
    let stride = s.kernel.output_stride() as usize / 4;
    assert_eq!(output.len(), groups * invocations * stride);
    for (key, record) in output.chunks_exact(stride).enumerate() {
        let (group, lane) = (key / invocations, key % invocations);
        let (emitted, points) = expected(width, group, lane, empty);
        let count = points.len() / width;
        assert_eq!(
            record[..4],
            [emitted as f32, count as f32, group as f32, lane as f32]
        );
        for (j, row) in record[4..].as_chunks::<12>().0.iter().enumerate() {
            if let Some([x, y]) = points.get(j) {
                let (green, blue) = if width == 1 {
                    (0.25 + lane as f32 * 0.5, j as f32)
                } else {
                    (0.75, 0.25)
                };
                assert_eq!(
                    row[..4],
                    [
                        (*x as f32 + 0.5) / 32. - 1.,
                        (*y as f32 + 0.5) / 32. - 1.,
                        0.,
                        1.
                    ]
                );
                assert_eq!(row[4..8], [0.25 + group as f32 * 0.25, green, blue, 1.]);
                assert_eq!(row[8..], [1., group as f32, 0., 0.]);
            } else {
                assert_eq!(*row, DEAD)
            }
        }
    }
}

#[test]
fn application_sources_link_and_decode_for_all_profiles_and_topologies() {
    use g31_compiler::graphics::{Stage, compile_shader, link_geometry};
    let mut versions = APP
        .split_once("const char *version = es ?")
        .unwrap()
        .1
        .split('"');
    let es = versions.nth(1).unwrap().replace("\\n", "\n");
    let desktop = versions.nth(1).unwrap().replace("\\n", "\n");
    for (es, version) in [(false, desktop), (true, es)] {
        let vs = version.clone() + &literal("vertex");
        let fs = version.clone() + &literal("fragment");
        let vertex = compile_shader(Stage::Vertex, &vs).unwrap();
        let fragment = compile_shader(Stage::Fragment, &fs).unwrap();
        for (width, name) in [(1, "point"), (2, "line"), (3, "triangle")] {
            let multi = es && width == 1;
            let mut text = version.clone() + &literal(&format!("{name}_layout"));
            if multi {
                text += &literal("multiple")
            }
            if es {
                text += &literal("counter_block")
            }
            text += &literal("entry");
            if es {
                text += &literal("count_call")
            }
            text += &literal(if multi { "multi_lane" } else { "single_lane" });
            text += &literal(&format!("{name}_body"));
            let gs = compile(&text).unwrap_or_else(|e| panic!("{text}\n{e}"));
            assert_eq!(
                (gs.input_vertices, gs.output_vertices, gs.max_vertices),
                (width, width, width * 2)
            );
            assert_eq!(gs.invocations, if multi { 2 } else { 1 });
            assert_eq!(gs.kernel.uses_counter(), es);
            let (raw, api) =
                link_geometry(&vertex, &gs, &fragment, &[], &["gl_Position", "tint"], true)
                    .unwrap();
            assert_eq!(raw.feedback().unwrap().strides(), [16]);
            assert_eq!(api.feedback().unwrap().strides(), [32]);
            assert_eq!(api.polygon().unwrap().raster_stride(), 48);
            assert_eq!(api.active_attribute(), Some("p"));
            assert_eq!(api.uniform_words(), 0);
            let input = vertices(&format!("{name}s"));
            compare_capture(&gs, input.clone(), false);
            compare_capture(&gs, input, true);
        }
    }
}
