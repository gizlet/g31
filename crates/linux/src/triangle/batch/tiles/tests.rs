use super::*;
use crate::triangle::{INPUT, gradient};
fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: u64::from(handle),
        gpu_va: (u64::from(handle) + 1) << 24,
        size,
        reservation: handle.into(),
        bda: false,
    }
}

#[test]
fn every_row_has_its_own_checked_job_and_the_same_polygon_list() {
    let p = gradient().unwrap();
    for zs in [false, true] {
        let size = [640, 480];
        let commands = [BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: Triangle {
                size,
                stride: 2560,
                ..INPUT
            },
        }; 2];
        let ops = commands.map(|draw| {
            RenderOp::Draw(RasterDraw {
                extra: None,
                occlusion: None,
                texture: None,
                draw,
                state: RasterState {
                    blend: crate::BlendMode::SrcAlpha,
                    ..Default::default()
                },
            })
        });
        assert!(schedule(size, &ops, false).unwrap().is_none());
        let rows = schedule(size, &ops, true).unwrap().unwrap();
        assert_eq!(rows.jobs(), 30);
        assert_eq!(divide(size, 2 * 4007).unwrap().unwrap().jobs(), 30);
        let mut plan = Plan::new(&commands).unwrap();
        plan.states
            .iter_mut()
            .for_each(|s| s.blend = crate::BlendMode::SrcAlpha);
        if zs {
            plan.depth = Some(DepthInfo {
                format: crate::DepthFormat::D24S8,
                offset: 0,
                layout: crate::StorageLayout::Linear,
                mapping: mapping(6, 2560 * 480),
                stride: 2560,
                depth: 1.,
                stencil: 5,
            });
        }
        plan.link_blends().unwrap();
        for height in [1, 2, 4, 11, 29] {
            compare_partition(&plan, Rows::new(size, height).unwrap(), zs);
        }
        let mut before = None;
        for i in 0..rows.jobs() {
            let id = 8 + i;
            let [g, f, c, h, d] = [
                mapping(1, 8192),
                mapping(id, 4096),
                mapping(3, 65536),
                mapping(4, 2 << 20),
                mapping(5, 2560 * 480),
            ];
            let mut packet = plan
                .encode(
                    Addresses {
                        geometry: g.gpu_va,
                        fragment: f.gpu_va,
                        code: c.gpu_va,
                        heap: h.gpu_va,
                        target: d.gpu_va,
                    },
                    0x809,
                )
                .unwrap();
            let fragment = &mut packet.fragment[..plan.fragment_bytes()];
            rows.bind(i, f.gpu_va, fragment).unwrap();
            rows.validate(i, f.gpu_va, fragment).unwrap();
            let word = |p: usize| u32::from_le_bytes(fragment[p..p + 4].try_into().unwrap());
            assert_eq!(word(32), i << 16);
            assert_eq!(word(36), 39 | (i << 16));
            assert_eq!(crate::triangle::ptr(fragment, 120), g.gpu_va + 1088);
            let (space, first, last) = plan.graph(&packet, [g, f, c, h, d]).unwrap();
            let js1 = space.check(&first).unwrap();
            let js0 = space.check(&last).unwrap();
            assert_eq!(js1.handles(), [1, 3, 4]);
            assert_eq!(js0.jc(), f.gpu_va);
            assert_eq!(
                js0.handles(),
                if zs {
                    vec![1, 3, 4, 5, 6, id]
                } else {
                    vec![1, 3, 4, 5, id]
                }
            );
            if let Some(base) = &before {
                assert_eq!(base, &packet.draws);
            }
            before = Some(packet.draws.clone());
        }
    }
}

// Compare against a complete independent encode at every actual GPU
// address, including the last partial band and records crossing pages.
fn compare_partition(plan: &Plan<'_>, rows: Rows, zs: bool) {
    let stride = plan.fragment_bytes();
    let bytes = rows.jobs() as usize * stride;
    let maps = [
        mapping(1, 8192),
        mapping(2, bytes as u64),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 2560 * 480),
    ];
    let packed = partition(plan, rows, maps, 0x809).unwrap();
    assert_eq!(packed.jobs.len(), rows.jobs() as usize);
    assert_eq!(packed.fragments.len(), bytes);
    assert_eq!(packed.vertex.handles(), [1, 3, 4]);
    for (i, proof) in packed.jobs.iter().enumerate() {
        let offset = i * stride;
        let gpu = maps[1].gpu_va + offset as u64;
        let mut expected = plan
            .encode(
                Addresses {
                    geometry: maps[0].gpu_va,
                    fragment: gpu,
                    code: maps[2].gpu_va,
                    heap: maps[3].gpu_va,
                    target: maps[4].gpu_va,
                },
                0x809,
            )
            .unwrap();
        rows.bind(i as u32, gpu, &mut expected.fragment[..stride])
            .unwrap();
        let record = &packed.fragments[offset..offset + stride];
        assert_eq!(record, &expected.fragment[..stride]);
        assert_eq!(packed.draws, expected.draws);
        assert_eq!(proof.jc(), gpu);
        assert_eq!(proof.handles(), &[1, 2, 3, 4, 5, 6][..5 + usize::from(zs)]);
        assert_eq!(proof.gpu_vas()[1], maps[1].gpu_va);
        assert_eq!(proof.sizes()[1], bytes as u64);
        assert_eq!(proof.generations()[1], maps[1].generation);
        // A pointer into a neighbouring job is in bounds for the BO,
        // but it must not validate against this particular root.
        let other = (i + 1) % packed.jobs.len() * stride;
        for field in [40, 80] {
            let mut wrong = record.to_vec();
            wrong[field..field + 8]
                .copy_from_slice(&packed.fragments[other + field..other + field + 8]);
            assert!(rows.validate(i as u32, gpu, &wrong).is_err());
            let (space, _, fs) = plan
                .graph_at(&expected, maps, offset as u32, &wrong)
                .unwrap();
            assert!(space.check(&fs).is_err());
        }
        assert!(
            plan.graph_at(&expected, maps, offset as u32 + 64, record)
                .is_err()
        );
    }
    let mut short = maps;
    short[1].size -= 1;
    assert!(partition(plan, rows, short, 0x809).is_err());
}

#[test]
fn diagnostic_limit_never_admits_a_larger_region_or_an_unbounded_chain() {
    use std::num::NonZeroU32;
    let standard = divide([640, 480], 2 * 1215).unwrap().unwrap();
    assert_eq!(standard.jobs(), 6);
    for (rows, expected) in [
        (0, 6),
        (1, 30),
        (2, 15),
        (3, 10),
        (4, 8),
        (5, 6),
        (6, 6),
        (u32::MAX, 6),
    ] {
        assert_eq!(limit_rows(standard, NonZeroU32::new(rows)).jobs(), expected);
    }
    let tall = divide([640, 1024], 2 * 1215).unwrap().unwrap();
    assert_eq!(limit_rows(tall, NonZeroU32::new(1)).jobs(), tall.jobs());
    assert_eq!(limit_rows(tall, NonZeroU32::new(2)).jobs(), 32);
}

#[test]
fn cost_and_admission_are_bounded_before_a_submit() {
    assert!(divide([128, 128], 8014).unwrap().is_none());
    assert_eq!(divide([640, 480], 8014).unwrap().unwrap().jobs(), 30);
    assert_eq!(divide([640, 512], 8014).unwrap().unwrap().jobs(), 32);
    assert!(divide([640, 513], 8014).is_err());
    assert!(divide([16384, 512], 8014).is_err());
    assert!(divide([640, 480], 0).is_err());
    let program = gradient().unwrap();
    let mut draw = RasterDraw {
        extra: None,
        occlusion: None,
        texture: None,
        state: Default::default(),
        draw: BatchDraw {
            triangle: INPUT,
            program: &program,
            uniforms: &[1.; 6],
        },
    };
    let d = crate::submit::faults::fixture();
    let dst = Buffer::retirement_fixture(&d);
    let target = ColorAttachment {
        buffer: &dst,
        size: [640, 480],
        stride: 2560,
        bgra: false,
    };
    let ops = [RenderOp::Draw(draw)];
    let clear = ColorLoad::Clear([0; 4].into());
    let busy = crate::submit::faults::test_fence(&d, crate::Status::Active);
    for (restore, load, prior) in [
        (true, clear, false),
        (false, ColorLoad::Keep, false),
        (false, clear, true),
    ] {
        let deps = [&busy];
        assert!(
            d.try_render_tiled(
                target,
                0,
                load,
                &ops,
                None,
                restore,
                &deps[..usize::from(prior)],
                true
            )
            .unwrap()
            .is_none()
        );
    }
    assert!(
        d.try_render_tiled(target, 0, clear, &ops, None, false, &[], true)
            .is_err()
    );
    draw.state.primitive = crate::Primitive::Lines;
    assert!(
        schedule([640, 480], &[RenderOp::Draw(draw)], true)
            .unwrap()
            .is_none()
    );
    assert!(
        schedule([640, 480], &[RenderOp::Clear(Default::default())], true)
            .unwrap()
            .is_none()
    );
}

#[test]
fn automatic_partition_agrees_with_the_planner_for_real_fragment_code() {
    use g31_compiler::graphics::{Stage, compile_shader, link};

    let vs = compile_shader(
        Stage::Vertex,
        "#version 300 es
        layout(location=0) in vec2 p;
        out vec2 uv;
        void main() { uv=p; gl_Position=vec4(p,0.0,1.0); }",
    )
    .unwrap();
    let fs = compile_shader(
        Stage::Fragment,
        "#version 300 es
        precision highp float;
        in vec2 uv;
        out vec4 color;
        void main() {
            vec2 a = uv;
            for (int i=0; i<24; i++) {
                a += sin(a + float(i));
            }
            color = vec4(a,0.0,1.0);
        }",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    let size = [640, 480];
    let light = gradient().unwrap();
    assert!(!Device::needs_fragment_bands(
        size,
        [(&light, 2)].into_iter()
    ));
    assert!(!Device::needs_fragment_bands(
        [64, 64],
        [(&p, 2)].into_iter()
    ));
    // The many triangles of a mesh share those pixels.
    assert!(!Device::needs_fragment_bands(
        [64, 64],
        [(&p, 4096)].into_iter()
    ));
    assert!(Device::needs_fragment_bands(size, [(&p, 2)].into_iter()));
    assert!(!Device::needs_scissored_fragment_bands(
        size,
        false,
        [(&p, 2, Some([0, 128, 640, 16]))].into_iter()
    ));
    assert!(Device::needs_scissored_fragment_bands(
        size,
        false,
        (0..30).map(|row| (&p, 2, Some([0, row * 16, 640, 16])))
    ));
    let ops = [RenderOp::Draw(RasterDraw {
        extra: None,
        occlusion: None,
        texture: None,
        state: Default::default(),
        draw: BatchDraw {
            triangle: Triangle {
                size,
                stride: 2560,
                ..INPUT
            },
            program: &p,
            uniforms: &[],
        },
    }); 2];
    let rows = schedule(size, &ops, false).unwrap().unwrap();
    assert!((2..=32).contains(&rows.jobs()));
}

#[test]
fn sample_shortening_keeps_full_tile_cost_and_admission() {
    use g31_compiler::graphics::{SampleAlu, compile_sampled_fragment, compile_uv_vertex, link};
    let vs=compile_uv_vertex("#version 300 es\nin vec2 p;in vec2 t;out vec2 uv;void main(){uv=t;gl_Position=vec4(p,0.,1.);}").unwrap();
    let mut fs=compile_sampled_fragment("#version 300 es\nprecision highp float;in vec2 uv;uniform sampler2D img;uniform vec4 k;out vec4 color;
    void main(){vec2 q=uv*k.xy;vec4 c=texture(img,q+k.zw)+texture(img,q+k.wz);color=vec4(c.rgb*0.5,1.);}").unwrap();
    let old = link(&vs, &fs).unwrap();
    for (reuse, direct_export) in [(true, false), (false, true), (true, true)] {
        fs.set_sample_alu(SampleAlu {
            reuse,
            direct_export,
        });
        let p = link(&vs, &fs).unwrap();
        crate::triangle::interface::validate(&p).unwrap();
        assert!(p.saved_sample_words() > 0);
        assert_eq!(
            p.fragment_tuples() + p.saved_sample_words(),
            old.fragment_tuples()
        );
        assert_eq!(fragment_cost(&p), fragment_cost(&old));
        let size = [640, 480];
        let fits = |p: &Program, n| Device::fits_clear_batch(size, [(p, n)].into_iter(), 0);
        let limit = (1..100).find(|&n| !fits(&old, n)).unwrap();
        assert!(fits(&p, limit - 1));
        assert!(!fits(&p, limit));
    }
}

#[test]
fn scheduling_across_1024_quadwords_keeps_original_limits_and_band_count() {
    use g31_compiler::graphics::{FragmentAlu, Stage, compile_shader, link};
    let vertex=compile_shader(Stage::Vertex,"#version 300 es\nlayout(location=0) in vec2 p;out vec2 uv;void main(){uv=p;gl_Position=vec4(p,0.0,1.0);}").unwrap();
    let mut fragment = compile_shader(
        Stage::Fragment,
        "#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform vec4 params;
void main() {
    vec2 grad=vec2(0.0);
    float sum=0.0;
    for(int i=1;i<27;i++){
        float x=float(i);
        vec2 axis=vec2(sin(0.7*x),cos(0.7*x));
        float angle=dot(uv,axis)*x+params.x*(x*0.05)+0.3*x;
        sum+=sin(angle)*(0.1*x);
        grad+=cos(angle)*axis;
    }
    color=vec4(grad,sum,1.0);
}",
    )
    .unwrap();
    // Distinct synthetic table values force inline constants in both runs.
    fragment.set_trig_table(Some(std::sync::Arc::new(std::array::from_fn(|i| {
        let x = i as f32 / 64.;
        [x, 1. - x].map(f32::to_bits)
    }))));
    let mut program = |port_schedule, reuse_literals, port_constants| {
        fragment.set_fragment_alu(FragmentAlu {
            dual_alu: true,
            uniform_alu: true,
            const_fold: true,
            fau_pairs: true,
            port_schedule,
            reuse_literals,
            port_constants,
            ..Default::default()
        });
        link(&vertex, &fragment).unwrap()
    };
    let before = program(false, false, false);
    let after = program(true, false, false);
    let reused = program(false, true, false);
    let both = program(true, true, false);
    let extended = program(true, true, true);
    let unchanged = program(false, true, true);
    let size = [640, 480];
    let physical = |p: &Program| {
        (p.code().len() - p.fragment_entry() - g31_bifrost::isa::PREFETCH_PADDING) / 16
    };
    assert!(physical(&before) >= 1024 && physical(&after) < 1024);
    assert_eq!(
        after.fragment_tuples() + after.fragment_schedule().saved_tuples,
        before.fragment_tuples()
    );
    assert_eq!(
        after.fragment_schedule().saved_words(),
        physical(&before) - physical(&after)
    );
    assert_eq!(fragment_cost(&after), fragment_cost(&before));
    let check = |p: &Program| {
        crate::triangle::interface::validate(p).unwrap();
        assert!(Device::needs_fragment_bands(size, [(p, 2)].into_iter()));
        assert!(!Device::fits_clear_batch(size, [(p, 2)].into_iter(), 0));
        divide(size, fragment_cost(p) as u64 * 2)
            .unwrap()
            .unwrap()
            .jobs()
    };
    assert_eq!(check(&before), check(&after));
    assert!(reused.reused_literals() > 0);
    assert_eq!(reused.reused_literals(), both.reused_literals());
    assert!(both.fragment_schedule().saved_writes > 0);
    assert_eq!(unchanged.code(), reused.code());
    assert!(extended.fragment_schedule().payloads > 0);
    for program in [&reused, &both, &extended] {
        assert_eq!(
            physical(program)
                + program.reused_literals()
                + program.fragment_schedule().saved_words(),
            physical(&before)
        );
        assert_eq!(fragment_cost(program), fragment_cost(&before));
        assert_eq!(check(program), check(&before));
    }
}

#[test]
fn all_32_roots_fit_next_to_the_va_limit_with_and_without_depth() {
    let p = gradient().unwrap();
    let size = [640, 512];
    let draws = [BatchDraw {
        program: &p,
        uniforms: &[1.; 6],
        triangle: Triangle {
            size,
            stride: 2560,
            ..INPUT
        },
    }; 2];
    let rows = Rows::new(size, 1).unwrap();
    assert_eq!(rows.jobs(), MAX_JOBS);
    for zs in [false, true] {
        let mut plan = Plan::new(&draws).unwrap();
        if zs {
            plan.depth = Some(DepthInfo {
                format: crate::DepthFormat::D24S8,
                offset: 0,
                layout: crate::StorageLayout::Linear,
                mapping: mapping(6, 2560 * 512),
                stride: 2560,
                depth: 1.,
                stencil: 9,
            });
        }
        plan.link_blends().unwrap();
        let stride = plan.fragment_bytes() as u64;
        let bytes = stride * u64::from(rows.jobs());
        let mut maps = [
            mapping(1, 8192),
            mapping(2, bytes),
            mapping(3, 65536),
            mapping(4, 2 << 20),
            mapping(5, 2560 * 512),
        ];
        // Exact logical lengths, even if a real allocation rounds up a page.
        maps[1].gpu_va = (1u64 << 32) - bytes;
        let jobs = partition(&plan, rows, maps, 0x809).unwrap();
        assert_eq!(jobs.jobs.len(), MAX_JOBS as usize);
        assert_eq!(jobs.fragments.len() as u64, bytes);
        for (i, job) in jobs.jobs.iter().enumerate() {
            let gpu = maps[1].gpu_va + i as u64 * stride;
            assert_eq!(job.jc(), gpu);
            assert_eq!(job.sizes()[1], bytes);
            let begin = i * stride as usize;
            rows.validate(
                i as u32,
                gpu,
                &jobs.fragments[begin..begin + stride as usize],
            )
            .unwrap();
        }
        assert_eq!(jobs.jobs.last().unwrap().jc() + stride, 1u64 << 32);
        for size in [bytes - 1, bytes + 1] {
            let mut bad = maps;
            bad[1].size = size;
            assert!(partition(&plan, rows, bad, 0x809).is_err());
        }
        maps[1].gpu_va += 64;
        assert!(partition(&plan, rows, maps, 0x809).is_err());
    }
}

mod bands;

#[test]
fn split_fragment_jobs_retain_tls_and_extra_attributes() {
    let program = super::super::tests::spill::pressure_program(true);
    let mut extra = [[[0.0; 4]; 3]; 3];
    extra[0][1][0] = 1.0;
    extra[0][2][1] = 1.0;
    let size = [640, 480];
    let commands = [BatchDraw {
        program: &program,
        uniforms: &[],
        triangle: Triangle {
            size,
            stride: 2560,
            ..INPUT
        },
    }; 2];
    let ops = commands.map(|draw| {
        RenderOp::Draw(RasterDraw {
            draw,
            extra: Some(&extra),
            state: Default::default(),
            occlusion: None,
            texture: None,
        })
    });
    let rows = schedule(size, &ops, true).unwrap().unwrap();
    let mut plan = Plan::new(&commands).unwrap();
    plan.extra = vec![Some(&extra); 2];
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 1;
    info.thread_tls_alloc = 256;
    plan.prepare_tls(&info).unwrap();
    let maps = [
        mapping(1, plan.tls.unwrap().allocation().into()),
        mapping(2, plan.fragment_bytes() as u64 * u64::from(rows.jobs())),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 2560 * 480),
    ];
    let image = partition(&plan, rows, maps, 0x809).unwrap();
    assert_eq!(image.jobs.len(), rows.jobs() as usize);
    assert_eq!(
        crate::triangle::ptr(&image.draws[0], triangle::TLS + 8),
        maps[0].gpu_va + 8192
    );
    assert!(
        image
            .jobs
            .iter()
            .all(|job| job.handles() == [1, 2, 3, 4, 5])
    );
}

#[test]
fn scissor_cost_counts_partial_tiles_and_storage_orientation() {
    let size = [641, 481];
    assert_eq!(scissor_tiles(size, false, None), 41 * 31);
    assert_eq!(scissor_tiles(size, false, Some([0, 16, 640, 32])), 40 * 2);
    assert_eq!(scissor_tiles(size, true, Some([0, 16, 640, 32])), 40 * 3);
    assert_eq!(scissor_tiles(size, false, Some([15, 15, 2, 2])), 4);
    assert_eq!(scissor_tiles(size, false, Some([-100, -100, 101, 101])), 1);
    assert_eq!(
        scissor_tiles(size, false, Some([640, 480, i32::MAX, i32::MAX])),
        1
    );
    assert_eq!(scissor_tiles(size, true, Some([0, i32::MIN, 100, 25])), 0);
    assert_eq!(scissor_tiles(size, false, Some([17, 25, 0, 1])), 0);
}

#[test]
fn row_bands_drop_the_checksums_of_both_images() {
    use crate::submit::faults::{fixture, test_fence};
    let d = fixture();
    let p = gradient().unwrap();
    let draws = [BatchDraw {
        program: &p,
        uniforms: &[1.; 6],
        triangle: INPUT,
    }];
    let plan = Plan::new(&draws).unwrap();
    let rows = divide([640, 480], 2 * 4007).unwrap().unwrap();
    let [color, depth] =
        [10, 11].map(|i| Buffer::batch_fixture(&d, i, MemoryKind::Data, 64 * 64 * 4));
    for image in [&color, &depth] {
        image.mark_crc_submitted(&test_fence(&d, crate::Status::Success));
        assert!(image.has_valid_crc());
    }
    // The inert device has no memory for the pass itself.
    assert!(d.submit_tiled(&plan, rows, &color, Some(&depth)).is_err());
    assert!(!color.has_valid_crc() && !depth.has_valid_crc());
}
