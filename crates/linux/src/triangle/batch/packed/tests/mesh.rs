//! Native list coverage with instance-major attribute snapshots.
use super::*;
use g31_compiler::graphics::{Stage, compile_shader};

fn pair(vs: &str, fs: &str) -> Program {
    link(
        &compile_shader(Stage::Vertex, vs).unwrap(),
        &compile_shader(Stage::Fragment, fs).unwrap(),
    )
    .unwrap()
}
fn four() -> Program {
    pair(
        include_str!("../../../../../../compiler/tests/shaders/four.vert"),
        include_str!("../../../../../../compiler/tests/shaders/four.frag"),
    )
}
type Attributes = [[[f32; 4]; 3]; 3];

fn instances<'a>(
    p: &'a Program,
    u: &'a [f32],
    attributes: &'a [Attributes],
    per: usize,
) -> Vec<RenderOp<'a>> {
    attributes
        .iter()
        .enumerate()
        .map(|(i, a)| {
            RenderOp::Draw(RasterDraw {
                extra: Some(a),
                occlusion: None,
                texture: None,
                draw: BatchDraw {
                    program: p,
                    uniforms: u,
                    triangle: INPUT,
                },
                state: RasterState {
                    position_z: Some([0., 0.5, 1.]),
                    primitive_id: (i % per) as u32,
                    instance_id: (i / per) as u32,
                    ..Default::default()
                },
            })
        })
        .collect()
}

#[test]
fn instance_lists_split_only_between_complete_primitives_and_keep_both_chains() {
    let p = four();
    let u = vec![1.; p.uniform_words()];
    let n = 352 * 68;
    let attributes: Vec<Attributes> = (0..n)
        .map(|i| {
            [
                [[1., 2., 3., 1.]; 3],
                [[i as f32, 20., 30., 40.]; 3],
                [[0., (i / 352) as f32, 1., 1.]; 3],
            ]
        })
        .collect();
    let mut ops = instances(&p, &u, &attributes, 352);
    for op in &mut ops {
        let t = &mut item(op).draw.triangle;
        t.size = [640, 480];
        t.stride = 2560;
    }
    let (draws, lists) = capture([640, 480], 2560, INPUT.clear, &ops, &[n], true)
        .unwrap()
        .unwrap();
    let xy = vec![INPUT.points; n];
    let z = vec![[0., 0.5, 1.]; n];
    let compact = TriangleArrays {
        program: &p,
        uniforms: &u,
        texture: None,
        state: RasterState::default().into(),
        per_instance: 352,
        points: &xy,
        z: Some(&z),
        uv: None,
        colors: None,
        extra: Some(&attributes),
    };
    let prepare = |columns: &TriangleArrays<'_>| {
        PreparedLists::prepare(
            [640, 480],
            2560,
            INPUT.clear,
            std::slice::from_ref(columns),
            true,
        )
        .map(|b| b.map(|v| v.lists.data))
    };
    assert!(prepare(&compact).unwrap().unwrap() == lists.data);
    let mut invalid = compact;
    invalid.z = Some(&z[..n - 1]);
    assert!(prepare(&invalid).is_err());
    invalid.z = Some(&z);
    let mut tail = attributes.clone();
    tail[n - 1][2][2][3] = f32::NAN;
    invalid.extra = Some(&tail);
    assert!(prepare(&invalid).is_err());
    let mut tail = attributes.clone();
    tail[n - 1][0][2][3] = 0.5;
    invalid.extra = Some(&tail);
    assert!(prepare(&invalid).unwrap().is_none());
    invalid.extra = Some(&attributes);
    invalid.per_instance = 0;
    assert!(prepare(&invalid).is_err());
    assert_eq!(draws.len(), 24);
    assert_eq!(lists.blocks.len(), 24);
    let headers = GEOMETRY_BYTES * draws.len();
    let mut assembled = 0;
    for block in &lists.blocks {
        assert!((6..=3072).contains(&block.vertices));
        let mut first = block.start - headers;
        for _ in 0..block.vertices / 3 {
            for (j, [x, y]) in INPUT.points.into_iter().enumerate() {
                let expected = [
                    [x, y, j as f32 * 0.5, 1.],
                    attributes[assembled][0][j],
                    attributes[assembled][1][j],
                    attributes[assembled][2][j],
                ];
                for (index, val) in expected.into_iter().flatten().enumerate() {
                    let k = first + 4 * index;
                    assert_eq!(lists.data[k..k + 4], val.to_le_bytes());
                }
                first += 64;
            }
            assembled += 1;
        }
    }
    assert_eq!(assembled, n);
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    plan.extra = draws.iter().map(|r| r.extra).collect();
    for (s, d) in plan.states.iter_mut().zip(&draws) {
        *s = d.state;
    }
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: mapping(8, 2560 * 480),
        stride: 2560,
        depth: 1.,
        stencil: 0,
    });
    plan.link_blends().unwrap();
    let va = Addresses {
        heap: 0x1000_0000,
        ..VA
    };
    let mut packet = plan.encode(va, 0x209).unwrap();
    let bytes = headers + lists.data.len();
    assert!(bytes < 7 * 1024 * 1024);
    assert_eq!(plan.heap_bytes().unwrap(), 48 << 20);
    let mut maps = [
        mapping(1, bytes as u64),
        mapping(2, 4096),
        mapping(3, 65536),
        Mapping {
            gpu_va: va.heap,
            ..mapping(4, 48 << 20)
        },
        mapping(5, 2560 * 480),
    ];
    assert_eq!(
        check(&plan, &packet, maps).unwrap(),
        [vec![1, 3, 4], vec![1, 2, 3, 4, 5, 8]]
    );
    maps[3].size -= 1;
    assert!(check(&plan, &packet, maps).is_err());
    maps[3].size += 1;
    for (record, at) in [
        (0, 1284),
        (0, 1304),
        (7, 768),
        (23, 776),
        (23, 32),
        (23, 224),
        (23, 244),
    ] {
        packet.draws[record][at] ^= 1;
        assert!(check(&plan, &packet, maps).is_err(), "{record} at {at}");
        packet.draws[record][at] ^= 1;
    }
}

#[test]
fn malformed_instance_tail_cannot_hide_in_the_next_list() {
    let p = four();
    let u = vec![1.; p.uniform_words()];
    let good = [[[1., 2., 3., 1.]; 3]; 3];
    let mut bad = good;
    bad[2][2][3] = f32::NAN;
    let attrs = vec![good; 1025];
    let mut ops = instances(&p, &u, &attrs, 205);
    let sizes = [1025];
    let (reps, lists) = collect(&ops, &sizes).unwrap().unwrap();
    assert_eq!(reps.len(), 2);
    assert_eq!(
        [lists.blocks[0].vertices, lists.blocks[1].vertices],
        [513 * 3, 512 * 3]
    );
    let last = ops[1024];
    item(&mut ops[1024]).state.instance_id = 0;
    assert!(collect(&ops, &sizes).unwrap().is_none());
    ops[1024] = last;
    item(&mut ops[1024]).state.primitive_id = 1;
    assert!(collect(&ops, &sizes).unwrap().is_none());
    ops[1024] = last;
    item(&mut ops[1024]).extra = Some(&bad);
    assert!(collect(&ops, &sizes).is_err());
    item(&mut ops[1024]).extra = None;
    assert!(collect(&ops, &sizes).is_err());
}

#[test]
fn mixed_positions_instances_and_textured_lists_preserve_draw_boundaries() {
    let terrain = pair(
        "#version 300 es\nin vec3 p;out vec2 q;void main(){q=p.xz;gl_Position=vec4(p,1.0);}",
        "#version 300 es\nprecision highp float;in vec2 q;out vec4 c;void main(){c=vec4(q,0.0,1.0);}",
    );
    let p = four();
    let u = vec![1.; p.uniform_words()];
    let q = shader(true);
    let image = image(6);
    let attrs = vec![[[[1., 2., 3., 1.]; 3]; 3]; 252 * 64];
    let mut ops: Vec<_> = (0..2)
        .map(|index| {
            RenderOp::Draw(RasterDraw {
                extra: None,
                texture: None,
                occlusion: None,
                state: RasterState {
                    position_z: Some([0., 1., 0.]),
                    primitive_id: index,
                    ..Default::default()
                },
                draw: BatchDraw {
                    program: &terrain,
                    uniforms: &[],
                    triangle: INPUT,
                },
            })
        })
        .collect();
    ops.extend(instances(&p, &u, &attrs, 252));
    ops.extend(group(&q, &image, &u, 640));
    ops.extend(group(&q, &image, &u, 24));
    ops.extend(group(&q, &image, &u, 46));
    let (reps, lists) = collect(&ops, &[2, 252 * 64, 640, 24, 46]).unwrap().unwrap();
    let xy = vec![INPUT.points; attrs.len()];
    let altitude = vec![[0., 0.5, 1.]; attrs.len()];
    let ground_z = [[0., 1., 0.]; 2];
    let uv: Vec<_> = (0..640)
        .map(|i| [[0., 0.], [1., 0.], [i as f32, 1.]])
        .collect();
    let colors: Vec<_> = (0..640)
        .map(|i| [[i as f32 / 64., 0., 1., 1.]; 3])
        .collect();
    let flat = TriangleArrays {
        program: &terrain,
        uniforms: &[],
        texture: None,
        state: Default::default(),
        per_instance: 2,
        points: &xy[..2],
        z: Some(&ground_z),
        uv: None,
        colors: None,
        extra: None,
    };
    let mesh = TriangleArrays {
        program: &p,
        uniforms: &u,
        texture: None,
        state: Default::default(),
        per_instance: 252,
        points: &xy,
        z: Some(&altitude),
        uv: None,
        colors: None,
        extra: Some(&attrs),
    };
    let colored_z = vec![[0., 0.5, 0.75]; 640];
    let colored = |n| TriangleArrays {
        program: &q,
        uniforms: &u[..q.uniform_words()],
        texture: Some(&image),
        state: (RasterState {
            blend: BlendMode::SrcAlpha,
            ..Default::default()
        })
        .into(),
        per_instance: n,
        points: &xy[..n],
        z: Some(&colored_z[..n]),
        uv: Some(&uv[..n]),
        colors: Some(&colors[..n]),
        extra: None,
    };
    let compact = PreparedLists::prepare(
        INPUT.size,
        INPUT.stride,
        [1, 2, 3, 4].into(),
        &[flat, mesh, colored(640), colored(24), colored(46)],
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(compact.lists.data.len(), lists.data.len());
    assert_eq!(
        compact
            .lists
            .data
            .iter()
            .zip(&lists.data)
            .position(|(a, b)| a != b),
        None
    );
    assert_eq!(compact.draws.len(), reps.len());
    for (left, right) in compact.draws.iter().zip(&reps) {
        assert_eq!(left.state, right.state);
        assert_eq!(left.extra, right.extra);
        assert_eq!(left.draw.triangle.points, right.draw.triangle.points);
        assert!(std::ptr::eq(left.draw.program, right.draw.program));
        assert!(std::ptr::eq(left.draw.uniforms, right.draw.uniforms));
        assert!(
            matches!((left.texture, right.texture), (None, None))
                || matches!((left.texture,right.texture),(Some(a),Some(b)) if std::ptr::eq(a,b))
        );
    }
    assert_eq!(reps.len(), 20);
    assert_eq!(lists.blocks[0].inputs, Inputs::Position);
    assert_eq!(lists.blocks[16].inputs, Inputs::Four);
    assert_eq!(lists.blocks[17].inputs, Inputs::Color);
    let commands: Vec<_> = reps.iter().map(|r| r.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    plan.extra = reps.iter().map(|r| r.extra).collect();
    for (i, r) in reps.iter().enumerate() {
        plan.states[i] = r.state;
        if let Some(t) = r.texture {
            plan.bind_texture(i, t).unwrap();
        }
    }
    plan.link_blends().unwrap();
    let va = Addresses {
        heap: 0x1000_0000,
        ..VA
    };
    let packet = plan.encode(va, 0x209).unwrap();
    let maps = [
        mapping(1, (lists.data.len() + reps.len() * GEOMETRY_BYTES) as u64),
        mapping(2, 4096),
        mapping(3, 65536),
        Mapping {
            gpu_va: va.heap,
            ..mapping(4, 34 << 20)
        },
        mapping(5, 16384),
    ];
    assert_eq!(
        check(&plan, &packet, maps).unwrap(),
        [vec![1, 3, 4, 6], vec![1, 2, 3, 4, 5, 6]]
    );
}

// Keep the inputs, program, framebuffer, heap, dependency graph verifier
// and both slot checks identical. Only the packed half pays capture cost.
// There is no DRM submission, device upload, CPU GL recording or GPU time.
#[test]
#[ignore = "offline release timing of the ordinary and packed JM paths"]
fn mesh_command_profile() {
    use std::{hint::black_box, time::Instant};

    let p = four();
    let uniforms = vec![1.; p.uniform_words()];
    let attributes: Vec<_> = (0..1024)
        .map(|i| {
            [
                [[0., 0., 1., 1.]; 3],
                [[i as f32, 0., 0., 1.]; 3],
                [[0.1, 0.2, 0.3, 0.4]; 3],
            ]
        })
        .collect();
    for (n, per) in [(352, 352), (1024, 256)] {
        let mut ops = instances(&p, &uniforms, &attributes[..n], per);
        for op in &mut ops {
            let t = &mut item(op).draw.triangle;
            t.size = [640, 480];
            t.stride = 2560;
        }
        let xy = vec![INPUT.points; n];
        let z = vec![[0., 0.5, 1.]; n];
        let compact = [TriangleArrays {
            program: &p,
            uniforms: &uniforms,
            texture: None,
            state: Default::default(),
            per_instance: per,
            points: &xy,
            z: Some(&z),
            uv: None,
            colors: None,
            extra: Some(&attributes[..n]),
        }];
        let measure = |variant: usize| {
            let start = Instant::now();
            let (draws, lists) = if variant == 2 {
                let ready = PreparedLists::prepare(
                    [640, 480],
                    2560,
                    INPUT.clear,
                    black_box(&compact),
                    true,
                )
                .unwrap()
                .unwrap();
                (ready.draws, Some(ready.lists))
            } else if variant == 1 {
                let (draws, lists) =
                    capture([640, 480], 2560, INPUT.clear, black_box(&ops), &[n], true)
                        .unwrap()
                        .unwrap();
                (draws, Some(lists))
            } else {
                let draws = black_box(&ops)
                    .iter()
                    .map(|op| {
                        let RenderOp::Draw(r) = op else {
                            unreachable!()
                        };
                        *r
                    })
                    .collect();
                (draws, None)
            };
            let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
            let mut plan = Plan::new(&commands).unwrap();
            plan.packed = lists.as_ref();
            plan.extra = draws.iter().map(|r| r.extra).collect();
            for (state, draw) in plan.states.iter_mut().zip(&draws) {
                draw.validate_extra().unwrap();
                *state = draw.state;
            }
            plan.depth = Some(DepthInfo {
                format: crate::DepthFormat::D24S8,
                offset: 0,
                layout: crate::StorageLayout::Linear,
                mapping: mapping(8, 2560 * 480),
                stride: 2560,
                depth: 1.,
                stencil: 0,
            });
            plan.link_blends().unwrap();
            let image = plan.encode(VA, 0x209).unwrap();
            black_box(&image);
            let bytes = draws.len() * GEOMETRY_BYTES
                + lists.as_ref().map_or(0, |l| black_box(&l.data).len());
            let maps = [
                mapping(1, bytes as u64),
                mapping(2, 4096),
                mapping(3, 65536),
                mapping(4, 2 << 20),
                mapping(5, 2560 * 480),
            ];
            let pins = check(&plan, &image, maps).unwrap();
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(pins, [vec![1, 3, 4], vec![1, 2, 3, 4, 5, 8]]);
            assert_eq!(image.draws.len(), if variant == 0 { n } else { 1 });
            (elapsed, bytes)
        };
        let mut samples = [vec![], vec![], vec![]];
        let mut upload = [0; 3];
        for step in 0..18 {
            for slot in 0..3 {
                let i = (slot + step) % 3;
                let (ns, bytes) = measure(i);
                if step >= 3 {
                    samples[i].push(ns);
                    upload[i] = bytes;
                }
            }
        }
        for sample in &mut samples {
            sample.sort_unstable();
        }
        assert_eq!(upload[1], upload[2]);
        eprintln!(
            "mesh_commands triangles={n} n=15 ordinary_ns={} list_ns={} compact_ns={} ordinary_bytes={} list_bytes={}",
            samples[0][7], samples[1][7], samples[2][7], upload[0], upload[1]
        );
    }
}
mod indexed;
