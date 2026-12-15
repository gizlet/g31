use super::*;
use g31_bifrost::{JobHeader, JobType};
use g31_compiler::graphics::{self, Stage as Shader};

fn feedback_program() -> Program {
    let v=graphics::compile_shader(Shader::Vertex,
        "#version 330 core\nlayout(location=0) in vec2 pos;uniform float gain;out vec2 value;void main(){value=pos*gain;gl_Position=vec4(pos,0.0,1.0);}").unwrap();
    graphics::link_with_feedback(&v, None, 0, &[], 1, &["gl_Position", "value"], true).unwrap()
}
fn clip(names: &[&str], interleaved: bool) -> Program {
    let v = graphics::compile_shader(
        Shader::Vertex,
        include_str!("../../../compiler/tests/shaders/clip.vert"),
    )
    .unwrap();
    graphics::link_with_feedback(&v, None, 0, &[], 1, names, interleaved).unwrap()
}

fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        size,
        bda: false,
        gpu_va: u64::from(handle) << 26,
    }
}
fn outputs(p: &Plan<'_>) -> Vec<Mapping> {
    p.strides
        .iter()
        .enumerate()
        .map(|(i, &s)| mapping(i as u32 + 4, u64::from(p.count) * u64::from(s)))
        .collect()
}
fn storage<'a>(p: &Plan<'_>, targets: &'a [Mapping]) -> Storage<'a> {
    Storage {
        jobs: mapping(1, u64::from(p.slices()) * JOB_BYTES as u64),
        code: mapping(2, (p.code.len().next_power_of_two().max(4096)) as u64),
        input: mapping(3, u64::from(p.count) * u64::from(p.format.stride())),
        targets,
    }
}
fn valid(p: &Plan<'_>, s: Storage<'_>, data: &[Record]) -> bool {
    p.graph(s, data)
        .is_ok_and(|(space, chain)| space.check(&chain).is_ok())
}
fn wide(g: &Record, at: usize) -> u64 {
    u64::from_le_bytes(g[at..at + 8].try_into().unwrap())
}
fn word(g: &Record, at: usize) -> u32 {
    u32::from_le_bytes(g[at..at + 4].try_into().unwrap())
}

#[test]
fn polygon_capture_records_real_vs_outputs_including_size_and_sparse_clip_groups() {
    let src = include_str!("../../../compiler/tests/shaders/clip.vert")
        .replace("tint =", "gl_PointSize=position.y+1.; tint =");
    let vs = graphics::compile_shader(Shader::Vertex, &src).unwrap();
    let fs = graphics::compile_shader(
        Shader::Fragment,
        include_str!("../../../compiler/tests/shaders/clip.frag"),
    )
    .unwrap();
    for mask in [0, 0x81, 0xf8, 0xffu8] {
        let p = graphics::link_with_clip_distances(&vs, &fs, mask).unwrap();
        let stages = p.polygon().unwrap();
        let stride = 16 * (3 + mask.count_ones().div_ceil(4));
        assert_eq!(stages.raw_stride(), stride);
        assert_eq!(stages.raster_stride(), 48);
        let plan = Plan::new(stages.capture(), &[0.2, 0.9], 3 * 65535).unwrap();
        assert_eq!(plan.strides, [stride]);
        let out = outputs(&plan);
        let storage = storage(&plan, &out);
        let records = plan.encode(storage).unwrap();
        assert!(valid(&plan, storage, &records));
        assert_eq!(records.len(), 4);
        assert_eq!(out[0].size, u64::from(stride) * 3 * 65535);
        let mut short = out[0];
        short.size -= 1;
        assert!(!valid(
            &plan,
            Storage {
                targets: &[short],
                ..storage
            },
            &records
        ));
    }
}

#[test]
fn input_attribute_upload_has_no_viewport_clipping_or_perspective_division() {
    let v = Vertex {
        position: [-3., 5., 8., -2.],
        uv: [0.25, 0.75],
        color: [0.5, 0., 1., 0.375],
    };
    let packed = |width, uv, color| {
        Format::new(width, uv, color)
            .unwrap()
            .pack(&[v])
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>()
    };
    assert_eq!(packed(2, false, false), [-3., 5., 0., 1.]);
    assert_eq!(packed(2, true, false), [-3., 5., 0.25, 0.75]);
    assert_eq!(packed(3, false, false), [-3., 5., 8., 1.]);
    assert_eq!(packed(4, false, false), v.position);
    assert_eq!(
        packed(3, true, true),
        [-3., 5., 8., 1., 0.25, 0.75, 0., 1., 0.5, 0., 1., 0.375]
    );
    assert_eq!(
        packed(4, true, true),
        [-3., 5., 8., -2., 0.25, 0.75, 0., 1., 0.5, 0., 1., 0.375]
    );
    assert!(Format::new(2, true, true).is_err());
    let raw = Vertex {
        position: [f32::from_bits(0x7fc0_1245), -0., 1., 2.],
        ..Default::default()
    };
    let upload = Format::new(4, false, false)
        .unwrap()
        .pack(&[raw, v])
        .unwrap();
    assert_eq!(upload[0..4], 0x7fc0_1245u32.to_le_bytes());
    assert_eq!(upload[4..8], (-0f32).to_le_bytes());
    assert_eq!(upload[16..20], (-3f32).to_le_bytes());
}

#[test]
fn one_chain_rebases_four_streams_for_points_lines_and_triangles() {
    let program = clip(
        &[
            "gl_Position",
            "gl_ClipDistance[0]",
            "gl_ClipDistance[7]",
            "tint",
        ],
        false,
    );
    for (n, jobs) in [
        (1, 1),
        (2, 1),
        (3, 1),
        (65535, 1),
        (65536, 2),
        (131055, 2),
        (131056, 3),
        (196608, 4),
    ] {
        let plan = Plan::new(&program, &[0.25, 0.5], n).unwrap();
        assert_eq!(plan.strides, [16, 4, 4, 16]);
        let dst = outputs(&plan);
        let s = storage(&plan, &dst);
        let records = plan.encode(s).unwrap();
        assert_eq!(records.len(), jobs);
        let (mut space, chain) = plan.graph(s, &records).unwrap();
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.handles(), [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(checked.jc(), s.jobs.gpu_va);
        let mut start = 0;
        for (i, g) in records.iter().enumerate() {
            let h = JobHeader::decode(g).unwrap();
            assert_eq!(h.kind, JobType::Vertex);
            assert_eq!(h.index, i as u16 + 1);
            assert_eq!(h.dependencies, [i as u16, 0]);
            assert_eq!(
                h.next,
                if i + 1 == jobs {
                    0
                } else {
                    s.jobs.gpu_va + ((i + 1) * JOB_BYTES) as u64
                }
            );
            let count = word(g, 32) + 1;
            if i + 1 < jobs {
                assert_eq!(count, 65520);
            }
            assert_eq!(start % 48, 0);
            assert_eq!(wide(g, 320), s.input.gpu_va + u64::from(start) * 16 + 1);
            assert_eq!(word(g, 332), count * 16);
            for (slot, &stride) in plan.strides.iter().enumerate() {
                let table = 384 + slot * 16;
                assert_eq!(
                    wide(g, table),
                    dst[slot].gpu_va + u64::from(start) * u64::from(stride) + 1
                );
                assert_eq!(word(g, table + 8), stride);
                assert_eq!(word(g, table + 12), count * stride);
                assert_eq!(word(g, 480 + slot * 8) & 255, slot as u32);
                assert_eq!(word(g, 484 + slot * 8), 0);
            }
            assert_eq!(&g[448..464], &[0; 16]);
            start += count;
        }
        assert_eq!(start as usize, n);
        for output in &dst {
            space.remove(output.bo()).unwrap();
            assert!(space.check(&chain).is_err());
            space.insert(*output).unwrap();
        }
        for i in 0..4 {
            let mut short = dst.clone();
            short[i].size -= 1;
            assert!(!valid(
                &plan,
                Storage {
                    targets: &short,
                    ..s
                },
                &records
            ));
        }
    }
}

#[test]
fn output_ownership_and_control_allocations_are_checked_before_publication() {
    let program = clip(&["gl_Position", "gl_ClipDistance[0]"], false);
    let plan = Plan::new(&program, &[0.25, 0.5], 2048).unwrap();
    let targets = outputs(&plan);
    let s = storage(&plan, &targets);
    let data = plan.encode(s).unwrap();
    assert!(valid(&plan, s, &data));
    assert!(!valid(
        &plan,
        Storage {
            targets: &targets[..1],
            ..s
        },
        &data
    ));
    let t = targets[0];
    for first in [
        targets[1],
        s.jobs,
        s.input,
        s.code,
        Mapping { file: 2, ..t },
        Mapping {
            size: t.size - 1,
            ..t
        },
        Mapping {
            gpu_va: t.gpu_va + 4,
            ..t
        },
        Mapping {
            gpu_va: s.input.gpu_va,
            ..t
        },
        Mapping {
            gpu_va: (1 << 32) - 64,
            ..t
        },
        Mapping {
            reservation: targets[1].reservation,
            ..t
        },
        Mapping {
            reservation: s.input.reservation,
            ..t
        },
    ] {
        let list = [first, targets[1]];
        let bad = Storage {
            targets: &list,
            ..s
        };
        assert!(plan.encode(bad).is_err());
        assert!(!valid(&plan, bad, &data));
    }
    for bad in [
        Storage {
            jobs: Mapping {
                size: s.jobs.size - 1,
                ..s.jobs
            },
            ..s
        },
        Storage {
            input: Mapping {
                size: s.input.size - 1,
                ..s.input
            },
            ..s
        },
        Storage {
            code: Mapping {
                gpu_va: s.code.gpu_va + 64,
                ..s.code
            },
            ..s
        },
        Storage {
            code: Mapping {
                size: 1 << 24,
                ..s.code
            },
            ..s
        },
    ] {
        assert!(!valid(&plan, bad, &data));
    }
}

#[test]
fn color_and_coordinate_exports_use_separate_attributes_and_one_rebased_output() {
    let v =
        graphics::compile_uv_vertex(include_str!("../../../compiler/tests/shaders/colored.vert"))
            .unwrap();
    let p = graphics::link_with_feedback(
        &v,
        None,
        0,
        &[],
        1,
        &["fragColor", "gl_Position", "fragTexCoord"],
        true,
    )
    .unwrap();
    let plan = Plan::new(&p, &[1.; 16], 65538).unwrap();
    assert_eq!(plan.strides, [40]);
    assert_eq!(plan.format.attributes(), 3);
    let dst = outputs(&plan);
    let s = storage(&plan, &dst);
    let data = plan.encode(s).unwrap();
    assert!(valid(&plan, s, &data));
    assert_eq!(
        wide(&data[1], 320),
        s.input.gpu_va + u64::from(STEP) * 48 + 1
    );
    assert_eq!(
        wide(&data[1], 384),
        dst[0].gpu_va + u64::from(STEP) * 40 + 1
    );
    assert_eq!(word(&data[1], 396), 18 * 40);
    for g in &data {
        assert_eq!(word(g, 204), 3 | (3 << 16));
        assert_eq!([word(g, 356), word(g, 364), word(g, 372)], [0, 16, 32]);
        assert_eq!([word(g, 484), word(g, 492), word(g, 500)], [0, 16, 32]);
    }
}

#[test]
fn point_and_line_capture_write_only_the_raw_f32_size_per_real_vertex() {
    let v=graphics::compile_shader(Shader::Vertex,
        "#version 330 core\nlayout(location=0)in vec3 p; uniform float scale; void main(){gl_Position=vec4(p.xy,0.0,1.0); gl_PointSize=p.z*scale+1.0;}").unwrap();
    let f=graphics::compile_shader(Shader::Fragment,
        "#version 330 core\nlayout(location=0)out vec4 result;void main(){result=vec4(gl_PointCoord,0.0,1.0);}").unwrap();
    let p = graphics::link_with_feedback(&v, Some(&f), 0, &[], 1, &["gl_PointSize"], true).unwrap();
    assert!(p.writes_point_size());
    for count in [1, 2, 3, 65_536] {
        let plan = Plan::new(&p, &[-2.], count).unwrap();
        assert_eq!(plan.strides, [4]);
        let target = outputs(&plan);
        let bindings = storage(&plan, &target);
        let jobs = plan.encode(bindings).unwrap();
        assert!(valid(&plan, bindings, &jobs));
        let mut total = 0;
        for g in &jobs {
            assert_eq!(word(g, 480) >> 22, 167); // Generic R32F, never R16F.
            assert_eq!(word(g, 392), 4);
            assert_eq!(word(g, 396), 4 * (word(g, 32) + 1));
            total += word(g, 396);
        }
        assert_eq!(total as usize, 4 * count);
        let short = [Mapping {
            size: target[0].size - 1,
            ..target[0]
        }];
        assert!(!valid(
            &plan,
            Storage {
                targets: &short,
                ..bindings
            },
            &jobs
        ));
    }
}

#[test]
fn combined_program_submits_only_the_stream_out_code_and_its_live_push_words() {
    let vs = graphics::compile_shader(
        Shader::Vertex,
        include_str!("../../../compiler/tests/shaders/gradient.vert"),
    )
    .unwrap();
    let fs = graphics::compile_shader(
        Shader::Fragment,
        include_str!("../../../compiler/tests/shaders/gradient.frag"),
    )
    .unwrap();
    let p =
        graphics::link_with_feedback(&vs, Some(&fs), 0, &[], 1, &["tint", "gl_Position"], false)
            .unwrap();
    assert!(!p.vertex_only());
    let values = [0.73, 0.82, 0.93, 0.64, 0.57, 0.31];
    let plan = Plan::new(&p, &values, 6).unwrap();
    assert_eq!(plan.strides, [16, 16]);
    assert_ne!(plan.code, p.code());
    assert_eq!(plan.code, p.feedback().unwrap().code());
    for v in &values[..2] {
        assert!(plan.push.contains(&v.to_bits()));
    }
    for v in &values[2..] {
        assert!(!plan.push.contains(&v.to_bits()));
    }
    let targets = outputs(&plan);
    let s = storage(&plan, &targets);
    let records = plan.encode(s).unwrap();
    assert!(valid(&plan, s, &records));
    let raster = Plan {
        code: p.code(),
        ..plan
    };
    assert!(!valid(&raster, s, &records));
}

#[test]
fn interleaved_outputs_reject_bad_abi_shapes_and_tampered_jobs() {
    let p = feedback_program();
    assert!(p.vertex_only());
    assert!(Plan::new(&p, &[], 4).is_err());
    assert!(Plan::new(&p, &[2.], 0).is_err());
    assert!(Plan::new(&p, &[2.], MAX_FEEDBACK_VERTICES + 1).is_err());
    assert!(Plan::new(&graphics::clear_target(0).unwrap(), &[0.; 4], 3).is_err());
    let plan = Plan::new(&p, &[2.], 65_538).unwrap();
    assert_eq!(plan.strides, [24]);
    let targets = outputs(&plan);
    let s = storage(&plan, &targets);
    let mut chain = plan.encode(s).unwrap();
    assert!(valid(&plan, s, &chain));
    assert_eq!(word(&chain[1], 492), 16);
    assert_eq!(
        wide(&chain[1], 384),
        targets[0].gpu_va + u64::from(STEP) * 24 + 1
    );
    assert!(plan.push.contains(&2f32.to_bits()));
    for i in 0..chain.len() {
        for at in [
            0, 12, 16, 18, 20, 24, 32, 36, 40, 64, 112, 120, 128, 136, 144, 152, 176, 192, 204,
            208, 240, 260, 320, 328, 332, 336, 352, 384, 392, 396, 400, 480, 484, 488, 492, 640,
            895,
        ] {
            chain[i][at] ^= 4;
            assert!(!valid(&plan, s, &chain), "record {i} offset {at}");
            chain[i][at] ^= 4;
        }
    }
    assert!(!valid(&plan, s, &chain[..1]));
    let mut altered = plan.code.to_vec();
    altered[0] ^= 1;
    assert!(!valid(
        &Plan {
            code: &altered,
            ..plan
        },
        s,
        &chain
    ));
}
