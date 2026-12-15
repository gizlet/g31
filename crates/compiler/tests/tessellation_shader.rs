//! Exercise independent v7 clause decoding for both tessellation stages.
//! The application inputs and coordinates are never evaluated by the compiler.
#[path = "../../bifrost/tests/polygon/decode.rs"]
mod decode;
use g31_bifrost::polygon::{Builder, Kernel};
use g31_compiler::glsl::{
    geometry,
    tessellation::{Domain, Evaluation, Mode, Spacing, control, evaluation},
};

const CONTROL: &str = "#version 320 es
precision highp float;
layout(vertices=3) out;
layout(std430,binding=0) buffer Counters { uint calls; };
void main(){
    atomicAdd(calls,1u);
    vec4 point=gl_in[gl_InvocationID].gl_Position;
    gl_out[gl_InvocationID].gl_Position=vec4(point.xyz,1.0);
    if(gl_InvocationID==0){
        float n=clamp(point.w,0.0,4.0);
        gl_TessLevelOuter[0]=n;
        gl_TessLevelOuter[1]=n;
        gl_TessLevelOuter[2]=n;
        gl_TessLevelInner[0]=n;
    }
}";
const EVALUATION: &str = "#version 320 es
layout(triangles,equal_spacing,ccw) in;
out vec4 tint;
void main(){
    gl_Position=gl_TessCoord.x*gl_in[0].gl_Position
       + gl_TessCoord.y*gl_in[1].gl_Position
       + gl_TessCoord.z*gl_in[2].gl_Position;
    tint=vec4(float(gl_PrimitiveID),gl_TessLevelOuter[0],gl_TessLevelInner[0],gl_TessCoord.z);
}";
fn eval_kernel(e: &Evaluation, n: u32, coords: &[[f32; 3]]) -> Kernel {
    let b = Builder::new(n * 48, coords.len() as u32 * 48, 1).unwrap();
    for (i, uvw) in coords.iter().enumerate() {
        let output = e.emit(&b, n, uvw.map(|v| b.literal(v))).unwrap();
        for (j, row) in output.into_iter().enumerate() {
            b.store4((3 * i + j) as u32 * 16, row)
        }
    }
    b.finish().unwrap()
}

#[test]
fn dynamic_levels_counter_and_patch_id_reset_run_before_evaluation() {
    let t = control(CONTROL).unwrap();
    assert_eq!((t.vertices, t.level_limit), (3, 4));
    let c = t.counter.as_ref().unwrap();
    assert_eq!(
        (c.block.as_str(), c.name.as_str(), c.binding),
        ("Counters", "calls", 0)
    );
    let k = t.kernel(3).unwrap();
    assert!(k.uses_counter());
    assert_eq!(
        (
            k.input_stride(),
            k.output_stride(),
            k.local(),
            k.uniform_words()
        ),
        (48, 48, 3, 2)
    );
    let input: Vec<_> = [2., 7., -1.]
        .into_iter()
        .flat_map(|w| [0., 0., 0., w, 1., 0., 0., 9., 0., 1., 0., 9.])
        .collect();
    let mut count = 17;
    let data = decode::run_with_counter(&k, &input, &[9., 2.], &mut count);
    assert_eq!(count, 26);
    for (i, record) in data.as_chunks::<12>().0.iter().enumerate() {
        let lane = i % 3;
        let group = i / 3;
        let n = [2., 4., 0.][group];
        assert_eq!(
            record[..4],
            [f32::from(lane == 1), f32::from(lane == 2), 0., 1.]
        );
        if lane == 0 {
            assert_eq!(record[4..10], [n, n, n, 1., n, 1.]);
        } else {
            assert_eq!(record[4..10], [0.; 6])
        }
        assert_eq!(record[10..], [((group + 1) % 2) as f32, 0.]);
    }
    let tes = evaluation(EVALUATION).unwrap();
    assert_eq!(
        tes.mode,
        Mode {
            domain: Domain::Triangles,
            spacing: Spacing::Equal,
            clockwise: false,
            points: false
        }
    );
    assert_eq!(tes.varying.as_deref(), Some("tint"));
    let k = eval_kernel(&tes, 3, &[[0.25, 0.5, 0.25], [0.25, 0., 0.75]]);
    let raster = decode::run(&k, &data, &[]);
    for (i, out) in raster.as_chunks::<12>().0.iter().enumerate() {
        let id = ((i / 2 + 1) % 2) as f32;
        let level = [2., 4., 0.][i / 2];
        let (u, v) = if i % 2 == 0 { (0.5, 0.25) } else { (0., 0.75) };
        assert_eq!(out[..4], [u, v, 0., 1.]);
        assert_eq!(out[4..8], [id, level, level, v]);
        assert_eq!(out[8..], [1., id, 0., 0.]);
    }
}

#[test]
fn evaluation_reuses_patch_layout_and_preserves_optional_stage_outputs() {
    let tes = evaluation(
        "#version 320 es
    #extension GL_EXT_tessellation_point_size : require
    layout(quads,fractional_even_spacing,cw,point_mode) in;
    flat out vec4 shade;
    void main(){
        vec4 a=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x);
        vec4 b=mix(gl_in[3].gl_Position,gl_in[2].gl_Position,gl_TessCoord.x);
        gl_Position=mix(a,b,gl_TessCoord.y);
        shade=vec4(gl_TessCoord,1.0);
        gl_PointSize=float(gl_PatchVerticesIn)+gl_TessLevelInner[1];
    }",
    )
    .unwrap();
    assert_eq!(
        tes.mode,
        Mode {
            domain: Domain::Quads,
            spacing: Spacing::Even,
            clockwise: true,
            points: true
        }
    );
    assert!(tes.flat && tes.writes_point_size);
    let b = Builder::new(144, 48, 1).unwrap();
    assert!(tes.emit(&b, 3, [b.literal(1.); 3]).is_err());
    let mut data = Vec::new();
    for (x, y) in [(0., 0.), (2., 0.), (2., 4.), (0., 4.)] {
        data.extend([x, y, 0., 1., 1., 1., 1., 1., 2., 3., 5., 0.]);
    }
    let k = eval_kernel(&tes, 4, &[[0.5, 0.25, 0.]]);
    assert_eq!(
        decode::run(&k, &data, &[]),
        [1., 1., 0., 1., 0.5, 0.25, 0., 1., 7., 5., 0., 0.]
    );
    let plain = evaluation(
        "#version 320 es
        layout(isolines,fractional_odd_spacing) in;
        void main(){gl_Position=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x);}",
    )
    .unwrap();
    assert!(plain.varying.is_none() && !plain.writes_point_size && !plain.flat);
    assert_eq!(plain.mode.domain, Domain::Isolines);
    assert_eq!(plain.mode.spacing, Spacing::Odd);
    let k = eval_kernel(&plain, 2, &[[0.25, 0.5, 0.]]);
    assert_eq!(
        decode::run(&k, &data[..24], &[]),
        [0.5, 0., 0., 1., 0., 0., 0., 0., 1., 5., 0., 0.]
    );
}

#[test]
fn levels_use_a_proven_shader_bound_and_preserve_dynamic_values() {
    for (expr, max) in [
        ("point.w", 64),
        ("min(point.w,5.25)", 6),
        ("point.w>1.0?3.5:1.0", 4),
        ("2.0*2.0-0.125", 4),
        ("max(point.w,6.0)", 64),
        ("0.0", 1),
        ("65.0", 64),
    ] {
        let source = CONTROL.replace("clamp(point.w,0.0,4.0)", expr);
        assert_eq!(control(&source).unwrap().level_limit, max, "{expr}");
    }
    let bad = control(CONTROL).unwrap();
    for n in [0, 1, 2, 33, u32::MAX] {
        assert!(bad.kernel(n).is_err());
    }
    for (from, to) in [
        ("vertices=3", "vertices=33"),
        ("vertices=3", "vertices=0"),
        ("320 es", "310 es"),
        ("gl_out[gl_InvocationID]", "gl_out[0]"),
        ("gl_InvocationID==0", "gl_InvocationID==1"),
        ("gl_TessLevelOuter[0]", "gl_TessLevelOuter[4]"),
        ("gl_TessLevelOuter[1]", "gl_TessLevelOuter[0]"),
        ("atomicAdd", "if(true)atomicAdd"),
        ("gl_in[gl_InvocationID]", "gl_in[-1]"),
    ] {
        assert!(
            control(&CONTROL.replace(from, to)).is_err(),
            "{from} => {to}"
        )
    }
    for (from, to) in [
        ("ccw", "ccw,cw"),
        ("equal_spacing", "nonsense"),
        ("triangles", "vertices=3"),
        ("gl_TessCoord.z", "gl_TessCoord.w"),
        ("gl_TessLevelInner[0]", "gl_TessLevelInner[2]"),
        ("gl_Position=", "gl_PointSize=2.0;gl_Position="),
        ("float(gl_PrimitiveID)", "float(gl_InvocationID)"),
    ] {
        assert!(
            evaluation(&EVALUATION.replace(from, to)).is_err(),
            "{from} => {to}"
        );
    }
    for i in 0..CONTROL.len() {
        assert!(control(&CONTROL[..i]).is_err());
    }
    for i in 0..EVALUATION.len() {
        assert!(evaluation(&EVALUATION[..i]).is_err());
    }
}

#[test]
fn invalid_generated_slots_skip_the_geometry_side_effect_and_all_outputs() {
    let shader = geometry::compile(
        "#version 320 es
      layout(lines,invocations=2) in;layout(points,max_vertices=1) out;
      layout(std430,binding=0) buffer Group{uint seen;};
      out vec4 tint;
      void main(){
        atomicAdd(seen,1u);
        gl_Position=gl_in[gl_InvocationID].gl_Position;
        tint=vec4(float(gl_PrimitiveIDIn)); EmitVertex();
      }",
    )
    .unwrap();
    let kernel = shader.tessellated_kernel().unwrap();
    assert_eq!(
        (
            kernel.input_stride(),
            kernel.output_stride(),
            kernel.local(),
            kernel.uniform_words()
        ),
        (112, 64, 2, 0)
    );
    let input: Vec<f32> = [0., 1., 0., 1.]
        .into_iter()
        .enumerate()
        .flat_map(|(i, live)| {
            let mut data = vec![live, 10. + i as f32, 0., 0.];
            for j in 0..2 {
                data.extend([
                    i as f32, j as f32, 0., 1., 99., 99., 99., 99., 2., 7., 0., 0.,
                ]);
            }
            data
        })
        .collect();
    let mut count = 4;
    let out = decode::run_with_counter(&kernel, &input, &[], &mut count);
    assert_eq!(count, 8);
    for (index, v) in out.as_chunks::<16>().0.iter().enumerate() {
        let p = index / 2;
        let id = 10. + p as f32;
        let live = (p % 2) as f32;
        assert_eq!(v[..4], [live, live, id, (index % 2) as f32]);
        if live == 0. {
            assert_eq!(v[4..], [0., 0., 2., 1., 0., 0., 0., 0., 1., 0., 0., 0.]);
        } else {
            assert_eq!(v[4..8], [p as f32, (index % 2) as f32, 0., 1.]);
            assert_eq!(v[8..12], [id; 4]);
            assert_eq!(v[12..], [1., id, 0., 0.]);
        }
    }
}

const APP: &str = include_str!("../../egl/tests/tessellation.c");
fn literal(name: &str) -> String {
    APP.split_once(&format!("static const char {name}[] ="))
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0
        .lines()
        .map(|line| line.trim().trim_matches('"').replace("\\n", "\n"))
        .collect()
}
fn points(name: &str) -> Vec<f32> {
    APP.split_once(&format!("static const Corner {name}[] = {{"))
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split([',', '{', '}'])
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| x.trim_end_matches('f').parse().unwrap())
        .collect()
}

use g31_compiler::{geometry::Arena, tessellation::Pipeline};
use std::collections::BTreeMap;
fn replay(plan: &Pipeline, input: Vec<f32>, primitives: u32) -> Vec<f32> {
    let mut arenas: BTreeMap<_, _> = plan
        .arenas()
        .map(|(key, size)| (key, vec![f32::NAN; size as usize / 4]))
        .collect();
    assert_eq!(arenas[&Arena::Input].len(), input.len());
    arenas.insert(Arena::Input, input);
    let mut counter = 19;
    for stage in plan.stages(0, 2).unwrap() {
        let (src, dst) = (stage.input, stage.output);
        let first = (src.offset / 4) as usize;
        let words = &arenas[&src.arena][first..first + (src.bytes / 4) as usize];
        assert!(words.iter().all(|v| v.is_finite()));
        assert_eq!(stage.kernel.input_bytes(stage.groups).unwrap(), src.bytes);
        let result = decode::run_with_counter(stage.kernel, words, &stage.uniforms, &mut counter);
        assert_eq!(result.len(), (dst.bytes / 4) as usize);
        let at = (dst.offset / 4) as usize;
        arenas.get_mut(&dst.arena).unwrap()[at..at + result.len()].copy_from_slice(&result);
    }
    assert_eq!(counter, 19 + plan.control_vertices() * plan.patches());
    let indirect: Vec<_> = arenas[&Arena::Indirect]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let n = primitives * plan.output_vertices();
    assert_eq!(indirect[..4], [n, 1, 0, 0]);
    assert_eq!(indirect[5..7], [primitives, n]);
    let out = arenas.remove(&Arena::Vertices).unwrap();
    assert!(out.iter().all(|x| x.is_finite()));
    out[..(n as usize * 12)].to_vec()
}

#[test]
fn application_replays_every_stage_through_the_actual_compacted_indirect_draw() {
    use g31_compiler::graphics::{Stage, compile_shader, link_evaluation, link_geometry};
    let header = literal("version");
    let vs = header.clone() + &literal("vertex");
    let fs = header.clone() + &literal("fragment");
    let vertex = compile_shader(Stage::Vertex, &vs).unwrap();
    let fragment = compile_shader(Stage::Fragment, &fs).unwrap();
    for (domain, mode, width, counts, with_gs) in [
        ("quad", "quad", 4, [12, 32], false),
        ("quad", "point", 4, [20, 36], false),
        ("triangle", "triangle", 3, [6, 24], false),
        ("triangle", "cw", 3, [6, 24], false),
        ("line", "line", 2, [4, 16], false),
        ("triangle", "triangle", 3, [6, 24], true),
    ] {
        let tc = control(&(header.clone() + &literal(&format!("{domain}_control")))).unwrap();
        let mut source = header.clone() + &literal(&format!("{mode}_mode"));
        if !with_gs {
            source += &literal("varying");
        }
        source += &literal(&format!("{domain}_eval"));
        source += &literal(if with_gs { "finish" } else { "shade" });
        let te = evaluation(&source).unwrap();
        assert_eq!((tc.vertices, tc.level_limit), (width, 4));
        let gs =
            with_gs.then(|| geometry::compile(&(header.clone() + &literal("geometry"))).unwrap());
        let names = ["gl_Position", "tint"];
        let (raw, linked) = if let Some(shader) = &gs {
            link_geometry(&vertex, shader, &fragment, &[], &names, true)
        } else {
            link_evaluation(&vertex, &te, &fragment, &[], &names, true)
        }
        .unwrap();
        assert_eq!(raw.feedback().unwrap().strides(), [16]);
        assert_eq!(linked.feedback().unwrap().strides(), [32]);
        let input = points(&format!("{domain}s"));
        let plan = Pipeline::new(&tc, &te, gs.as_ref(), width, 2).unwrap();
        let plan = plan.resized(4).unwrap();
        let per_instance = counts[0] + counts[1];
        let output = replay(&plan, input.repeat(2), 2 * per_instance);
        for (i, primitive) in output
            .chunks_exact(12 * plan.output_vertices() as usize)
            .enumerate()
        {
            let id = i as u32 % per_instance;
            let side = f32::from(id >= counts[0]);
            for v in primitive.as_chunks::<12>().0 {
                let rgba = if with_gs {
                    [id as f32 / 32., 0.5, 0., 1.]
                } else {
                    [1. - side, side, 0., 1.]
                };
                assert_eq!(v[4..8], rgba, "{domain} {mode} id={id}");
                assert!(v[0] >= -0.7501 + 0.75 * side && v[0] <= 0.0001 + 0.75 * side);
                assert!(v[1].abs() <= 0.7501 && v[2] == 0. && (v[3] - 1.).abs() < 0.0001);
            }
            if plan.output_vertices() == 3 {
                let [a, b, c] = primitive.as_chunks::<12>().0.first_chunk::<3>().unwrap();
                let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
                assert!(
                    if te.mode.clockwise {
                        area < 0.
                    } else {
                        area > 0.
                    },
                    "{mode} {area}"
                );
            }
        }
        if mode == "quad" {
            let plan = plan.resized(2).unwrap();
            let mut changed = input;
            changed[3] = 0.;
            let out = replay(&plan, changed.clone(), counts[1]);
            assert!(out.as_chunks::<12>().0.iter().all(|v| v[5] == 1.));
            changed[width as usize * 4 + 3] = 0.;
            assert!(replay(&plan, changed, 0).is_empty());
        }
    }
}
