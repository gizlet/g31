//! Decode both post-vertex stages without executing on a device. Raw
//! outputs are taken from actual Bifrost clauses, not a GLSL evaluator.
use super::*;
use g31_bifrost::feedback::{Job, Stream, Varying};
use g31_compiler::graphics::{PolygonProgram, link_with_feedback};
use std::ptr;

fn verify_raw(p: &PolygonProgram, values: &[f32], attributes: u8) {
    let capture = p.capture();
    assert!(capture.vertex_only());
    let f = capture.feedback().unwrap();
    let streams = [Stream {
        gpu: 0x0600_0000,
        bytes: u64::from(p.raw_stride()) * 3,
        stride: p.raw_stride(),
    }];
    let outputs = f
        .outputs()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            assert_eq!((v.buffer, v.components, v.offset), (0, 4, i as u32 * 16));
            Varying {
                buffer: v.buffer,
                components: v.components,
                offset: v.offset,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(f.strides(), [p.raw_stride()]);
    let push = f.push(values).unwrap();
    let job = Job {
        vertices: 3,
        attributes,
        input: 0x0500_0000,
        code: 0x0300_0000,
        code_bytes: f.code().len() as u64,
        push: &push,
        streams: &streams,
        varyings: &outputs,
    };
    job.validate_shader(f.code()).unwrap();
    job.encode(0x0400_0000).unwrap();
}

fn parameters(p: &Program, assign: impl Fn(&str) -> Vec<f32>) -> Vec<f32> {
    let mut out = vec![0.; p.uniform_words()];
    for u in p.uniforms() {
        let values = assign(&u.name);
        assert_eq!(values.len(), u.components as usize);
        let base = u.word as usize;
        out[base..base + values.len()].copy_from_slice(&values);
    }
    out
}

#[test]
fn capture_preserves_vertex_math_and_exports_unmodified_inputs() {
    let program = pair(
        "#version 330 core
        in vec2 v;out vec2 uv;
        void main(){
            vec2 z=floor(v);
            z/=sqrt(4.0);
            uv=v;
            gl_Position=vec4(clamp(z,-1.0,1.0),0.0,1.0);
        }",
        "#version 330 core
        in vec2 uv;out vec4 color;void main(){color=vec4(uv,0.0,1.0);}",
    );
    let pair = program.polygon().unwrap();
    verify_raw(pair, &[], 1);
    let capture = pair.capture();
    let values = capture.feedback().unwrap().push(&[]).unwrap();
    let raw = model_outputs(capture.code(), &values, [[-0.75, 4.5, 0., 1.]; 3]).0;
    assert_eq!(raw[0], Some([-0.5, 1., 0., 1.]));
    assert_eq!(raw[1].unwrap()[..2], [-0.75, 4.5]);
}

#[test]
fn clip_records_and_raw_point_sizes_are_private_and_relink_no_user_feedback() {
    let vertex = compile_shader(
        Stage::Vertex,
        "#version 330 core
        in vec4 p;uniform float size; uniform float gain; uniform float xfbOnly;
        out float extra; flat out vec4 tint; out float gl_ClipDistance[8];
        void main(){
            extra=p.z+xfbOnly; tint=p*gain;
            gl_ClipDistance[0]=p.x;gl_ClipDistance[1]=p.y;
            gl_ClipDistance[2]=p.z;gl_ClipDistance[3]=p.w;
            gl_ClipDistance[4]=4.0;gl_ClipDistance[6]=6.0;gl_ClipDistance[7]=7.0;
            gl_Position=p; gl_PointSize=size*p.w;
        }",
    )
    .unwrap();
    let fragment = compile_shader(
        Stage::Fragment,
        "#version 330 core
        flat in vec4 tint;uniform vec4 bias;out vec4 a;out vec4 b;
        void main(){ a=tint+bias; b=tint.wzyx; }",
    )
    .unwrap();
    let p = link_with_feedback(
        &vertex,
        Some(&fragment),
        0xdd,
        &[("b", 7, 0)],
        1,
        &["extra", "gl_PointSize"],
        false,
    )
    .unwrap();
    let user = p.feedback().unwrap();
    let user_code = user.code().to_vec();
    let values = parameters(&p, |name| match name {
        "size" => vec![3000.],
        "gain" => vec![0.5],
        "bias" => vec![1.; 4],
        "xfbOnly" => vec![11.],
        _ => panic!(),
    });
    let poly = p.polygon().unwrap();
    assert!(ptr::eq(poly, p.polygon().unwrap()));
    assert_eq!(
        (poly.varyings(), poly.flat_mask(), poly.clip_mask()),
        (1, 1, 0xdd)
    );
    assert!(poly.point_size() && !poly.primitive_id());
    assert_eq!((poly.raw_stride(), poly.raster_stride()), (80, 48));
    verify_raw(poly, &values, 1);
    let capture = poly.capture();
    let raster = poly.raster();
    assert!(capture.polygon().is_none() && raster.polygon().is_none());
    assert!(!p.polygon_input() && !capture.polygon_input() && raster.polygon_input());
    assert_eq!(capture.uniforms(), p.uniforms());
    assert_eq!(raster.uniforms(), p.uniforms());
    assert_eq!(raster.clip_distance_mask(), 0);
    assert!(raster.feedback().is_none());
    assert!(p.indexed_targets().eq(raster.indexed_targets()));
    assert_eq!(raster.output_mask(), 129);
    assert_eq!(raster.flat_mask(), 1);
    let input = [1., -0.5, 0.25, 2.];
    let raw_push = capture.push(Stage::Vertex, [0; 2], &values).unwrap();
    let raw = model_outputs(capture.code(), &raw_push, [input; 3]).0;
    let color = input.map(|v| v * 0.5);
    assert_eq!(raw[0], Some(input));
    assert_eq!(raw[1], Some(color));
    assert_eq!(raw[2], Some([6000.; 4]));
    assert_eq!(raw[3], Some([1., 0.25, 2., 4.]));
    assert_eq!(raw[4], Some([6., 7., 6., 6.]));
    // The user program still emits its two separate scalars. The size
    // limit belongs solely to the final R16F point-size store.
    assert!(ptr::eq(user, p.feedback().unwrap()));
    assert_eq!(user.code(), user_code);
    assert_eq!(user.strides(), [4, 4]);
    assert_eq!(
        model(user.code(), &user.push(&values).unwrap(), input).map(|v| v.unwrap()[0]),
        [11.25, 6000.]
    );
    let (vs, fs) = raster.code().split_at(raster.fragment_entry());
    let out = model_all(
        vs,
        &raster.push(Stage::Vertex, [16; 2], &values).unwrap(),
        [input, color, raw[2].unwrap()],
    );
    assert_eq!(out[0], Some([12., 6., 0.5625, 0.5]));
    assert_eq!(out[1], Some(color));
    assert_eq!(out[2].unwrap()[0], 4094.);
    let frag_push = raster.push(Stage::Fragment, [16; 2], &values).unwrap();
    assert_eq!(
        frag_push,
        p.push(Stage::Fragment, [16; 2], &values).unwrap()
    );
    let out = model_outputs(fs, &frag_push, [color; 3]).0;
    assert_eq!(out[0], Some(color.map(|x| x + 1.)));
    assert_eq!(out[7], Some([1., 0.125, -0.25, 0.5]));
    let plain = link_with_feedback(
        &vertex,
        Some(&fragment),
        0,
        &[("b", 7, 0)],
        1,
        &["extra", "gl_PointSize"],
        false,
    )
    .unwrap();
    assert_eq!(fs, &plain.code()[plain.fragment_entry()..]);
    assert_eq!(raster.blend_return_offset(0), plain.blend_return_offset(0));
    assert!(raster.blend_return(0) > raster.fragment_entry());
    assert_eq!(raster.blend_return(7), 0);
}

const LEGACY: &str = include_str!("../../../core/src/gl/legacy_draw.rs");
fn legacy_source(name: &str) -> &'static str {
    LEGACY
        .split_once(name)
        .unwrap()
        .1
        .split_once("r#\"")
        .unwrap()
        .1
        .split_once("\"#;")
        .unwrap()
        .0
}

#[test]
fn legacy_mvp_and_texture_programs_execute_only_before_expansion() {
    for textured in [false, true] {
        let (v, f) = if textured {
            (
                legacy_source("const TEXTURE_VS"),
                "#version 330 core\nin vec2 uv;in vec4 smoothColor;uniform sampler2D image;out vec4 c;void main(){c=texture(image,uv)*smoothColor;}",
            )
        } else {
            (
                legacy_source("const SOLID_VS"),
                "#version 330 core\nin vec4 tint;out vec4 c;void main(){c=tint;}",
            )
        };
        let p = if textured {
            colored_pair(v, f)
        } else {
            pair(v, f)
        };
        let poly = p.polygon().unwrap();
        let values = parameters(&p, |key| match key {
            "mvp" => vec![
                2., 0., 0., 0., 0., 3., 0., 0., 0., 0., 1., 0., -1., 2., 0., 1.,
            ],
            "a" => vec![1., 1., 0.5, 2.],
            "b" | "c" => vec![2.; 4],
            "ca" => vec![0.75, 0.5, 0.25, 1.],
            "cb" | "cc" => vec![0.; 4],
            _ => panic!(),
        });
        verify_raw(poly, &values, if textured { 3 } else { 1 });
        let c = poly.capture();
        let r = poly.raster();
        let uv = [0.125, 0.25, 0., 1.];
        let color = [0.75, 0.5, 0.25, 1.];
        let raw = model_all(
            c.code(),
            &c.push(Stage::Vertex, [32; 2], &values).unwrap(),
            [[1., 0., 0., 1.], uv, color],
        );
        assert_eq!(raw[0], Some([0., 7., 0.5, 2.]));
        assert_eq!(raw[1], Some(if textured { uv } else { color }));
        if textured {
            assert_eq!(raw[2], Some(color));
        }
        assert_eq!(r.sampler(), p.sampler());
        assert_eq!(r.interpolator_count(), p.interpolator_count());
        assert_eq!(r.uniform_words(), values.len());
        // Supply a different, already clipped position. No second MVP
        // multiplication or basis selection may take place here.
        let out = model_all(
            &r.code()[..r.fragment_entry()],
            &r.push(Stage::Vertex, [32; 2], &values).unwrap(),
            [[-0.25, 0.25, 0., 0.5], raw[1].unwrap(), color],
        );
        assert_eq!(out[0], Some([8., 24., 0.5, 2.]));
        assert_eq!(out[1], raw[1]);
        assert_eq!(out[2], raw[2]);
        assert_eq!(
            &r.code()[r.fragment_entry()..],
            &p.code()[p.fragment_entry()..]
        );
    }
}

#[test]
fn four_input_passthrough_exports_two_varyings_and_a_size_without_reentry() {
    let (v, f) = colored_sources("330");
    let v = v.replace(
        "gl_Position =",
        "gl_PointSize = vertexPosition.z * 2.0; gl_Position =",
    );
    let p = colored_pair(&v, &f);
    let poly = p.polygon().unwrap();
    let values = vec![1.; p.uniform_words()];
    verify_raw(poly, &values, 3);
    assert_eq!((poly.raw_stride(), poly.raster_stride()), (64, 64));
    let r = poly.raster();
    let lanes = [
        [0., 0., 0., 1.],
        [0.25, 0.75, 0., 1.],
        [1., 0.5, 0., 1.],
        [5., 99., 99., 99.],
    ];
    let out = model_exports(
        &r.code()[..r.fragment_entry()],
        &r.push(Stage::Vertex, [16; 2], &values).unwrap(),
        lanes,
        |_, _| {},
    )
    .0;
    assert_eq!(out[0], Some([8., 8., 0.5, 1.]));
    assert_eq!(out[1], Some(lanes[1]));
    assert_eq!(out[2], Some(lanes[2]));
    assert_eq!(out[3].unwrap()[0], 5.);
    assert!(
        g31_compiler::graphics::depth_restore()
            .unwrap()
            .polygon()
            .is_none()
    );
}

#[test]
fn concurrent_contexts_share_one_private_binary_and_capture_only_has_no_second_stage() {
    let v = compile_shader(Stage::Vertex, DVS).unwrap();
    let p = link_with_feedback(&v, None, 0, &[], 1, &["gl_Position"], true).unwrap();
    assert!(p.polygon().is_none());
    let p = pair(DVS, DFS);
    let ready = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        let callers: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    ready.wait();
                    let poly = p.polygon().unwrap();
                    assert_eq!((poly.varyings(), poly.raw_stride()), (0, 16));
                    (
                        poly.capture().code().as_ptr() as usize,
                        poly.raster().code().as_ptr() as usize,
                    )
                })
            })
            .collect();
        let addresses: Vec<_> = callers.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(addresses.iter().all(|pair| pair == &addresses[0]));
    });
}

#[test]
fn original_primitive_ids_are_stage_local_push_words_and_survive_expansion() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let vs = format!(
            "{header}layout(location=0) in vec2 p;uniform vec2 shift;
            flat out vec2 tint;
            void main(){{tint=p.yx;gl_Position=vec4(p+shift,0.0,1.0);}}"
        );
        let fs = format!(
            "{header}flat in vec2 tint;uniform float bias;
            layout(location=0) out vec4 color;
            layout(location=1) out vec4 secondary;
            void main(){{float index=float(gl_PrimitiveID);
                color=vec4(index,bias,tint);
                secondary=vec4(float(gl_PrimitiveID),1.0-index,0.0,1.0);}}"
        );
        let v = compile_shader(Stage::Vertex, &vs).unwrap();
        let f = compile_shader(Stage::Fragment, &fs).unwrap();
        let p = link_with_feedback(&v, Some(&f), 0, &[], 1, &["tint"], true).unwrap();
        let values = parameters(&p, |name| match name {
            "shift" => vec![1., 2.],
            "bias" => vec![0.125],
            _ => panic!("unexpected reflected name {name}"),
        });
        let poly = p.polygon().unwrap();
        assert!(
            p.reads_primitive_id() && poly.primitive_id() && poly.raster().reads_primitive_id()
        );
        assert!(!poly.capture().reads_primitive_id() && !p.reads_point_coord());
        assert_eq!(
            (poly.varyings(), poly.raw_stride(), poly.raster_stride()),
            (1, 32, 32)
        );
        assert_eq!(p.feedback().unwrap().strides(), [8]);
        let view = [64, 64];
        for q in [&p, poly.raster()] {
            let code = &q.code()[q.fragment_entry()..];
            let vertex = q.push(Stage::Vertex, view, &values).unwrap();
            let default = q.push(Stage::Fragment, view, &values).unwrap();
            assert_eq!(default[1], 0);
            assert_eq!(q.uniform_words(), 3);
            for id in [0, 1, 17, 65535] {
                assert_eq!(
                    q.push_for_primitive(Stage::Vertex, view, &values, id)
                        .unwrap(),
                    vertex
                );
                let words = q
                    .push_for_primitive(Stage::Fragment, view, &values, id)
                    .unwrap();
                assert_eq!(words.len(), default.len());
                assert_eq!(words[0], 0.125f32.to_bits());
                assert_eq!(words[1], (id as f32).to_bits());
                assert_eq!(words[2..], default[2..]);
                let result = model(code, &words, [0.25, 0.5, 0., 0.]);
                assert_eq!(
                    result,
                    [
                        Some([id as f32, 0.125, 0.25, 0.5]),
                        Some([id as f32, 1. - id as f32, 0., 1.])
                    ]
                );
            }
        }
    }
}

#[test]
fn ids_do_not_alias_point_coordinates_or_unconverted_integer_inputs() {
    let fs = "#version 330 core\nout vec4 color;
        void main(){color=vec4(gl_PointCoord,float(gl_PrimitiveID),1.0);}";
    let p = pair(DVS, fs);
    assert!(p.reads_primitive_id() && p.reads_point_coord());
    let push = p
        .push_for_primitive(Stage::Fragment, [16; 2], &[0., 0.], 11)
        .unwrap();
    let result = model(&p.code()[p.fragment_entry()..], &push, [0.; 4]);
    assert_eq!(result[0], Some([0.25, 0.75, 11., 1.]));
    let dead = pair(
        DVS,
        "#version 330 core\nout vec4 color;
        void main(){float unused=float(gl_PrimitiveID);color=vec4(1.0);}",
    );
    assert!(!dead.reads_primitive_id());
    for bad in [
        "gl_PrimitiveID",
        "float(gl_PrimitiveID+1)",
        "float(gl_PrimitiveID,1.0)",
        "float(gl_VertexID)",
    ] {
        let source = fs.replace("float(gl_PrimitiveID)", bad);
        assert!(compile_shader(Stage::Fragment, &source).is_err(), "{bad}");
    }
    for version in ["140", "300 es", "310 es"] {
        let source = fs.replace("330 core", &format!("{version}\nprecision highp float;"));
        assert!(
            compile_shader(Stage::Fragment, &source).is_err(),
            "{version}"
        );
    }
    let vs =
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,float(gl_PrimitiveID),1.0);}";
    assert!(compile_shader(Stage::Vertex, vs).is_err());
}

#[test]
fn legacy_unit_w_stream_matches_basis_for_all_three_lanes_and_current_matrix() {
    let fs = "#version 330 core\nin vec2 uv;in vec4 smoothColor;uniform sampler2D image;out vec4 c;void main(){c=texture(image,uv)*smoothColor;}";
    let legacy = colored_pair(legacy_source("const TEXTURE_VS"), fs);
    let grouped = colored_pair(legacy_source("const STREAM_VS"), fs);
    assert_eq!(
        &legacy.code()[legacy.fragment_entry()..],
        &grouped.code()[grouped.fragment_entry()..]
    );
    for k in -6..=6 {
        let shift = k as f32 / 8.;
        let xyz = [
            [-0.25, -0.5, 0.75, 1.],
            [0.25, -0.25, 0.5, 1.],
            [0.125, 0.5, -0.5, 1.],
        ];
        let convert = |p: &Program, vertex: [f32; 4]| {
            let values = parameters(p, |name| match name {
                "mvp" => vec![
                    1., 0., 0., 0., 0., 0.5, 0., 0., 0., 0., 1., 0.25, shift, -shift, 0., 1.,
                ],
                "a" => xyz[0].to_vec(),
                "b" => xyz[1].to_vec(),
                "c" => xyz[2].to_vec(),
                _ => panic!(),
            });
            model_all(
                &p.code()[..p.fragment_entry()],
                &p.push(Stage::Vertex, [640, 480], &values).unwrap(),
                [vertex, [0.5, 0.75, 0., 1.], [0., 1., 0.75, 1.]],
            )
        };
        let selectors = [[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 0., 1.]];
        for (legacy_input, stream_input) in selectors.into_iter().zip(xyz) {
            assert_eq!(
                convert(&legacy, legacy_input),
                convert(&grouped, stream_input)
            );
        }
    }
}
