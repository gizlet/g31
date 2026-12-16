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
        let measure = |packed: bool| {
            let start = Instant::now();
            let (draws, lists) = if packed {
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
            assert_eq!(image.draws.len(), if packed { 1 } else { n });
            (elapsed, bytes)
        };
        let mut samples = [vec![], vec![]];
        let mut upload = [0; 2];
        for step in 0..18 {
            for packed in [step % 2 == 0, step % 2 != 0] {
                let i = usize::from(packed);
                let (ns, bytes) = measure(packed);
                if step >= 3 {
                    samples[i].push(ns);
                    upload[i] = bytes;
                }
            }
        }
        for sample in &mut samples {
            sample.sort_unstable();
        }
        eprintln!(
            "mesh_commands triangles={n} n=15 ordinary_ns={} list_ns={} ordinary_bytes={} list_bytes={}",
            samples[0][7], samples[1][7], upload[0], upload[1]
        );
    }
}
