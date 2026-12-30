use super::*;
use crate::{
    BlendMode, RectClear,
    triangle::{INPUT, ptr},
};
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};
const SIZE: [u32; 2] = [640, 480];

fn link_xy(position: &str) -> Program {
    let source = format!(
        "#version 300 es\nprecision highp float; in vec2 p; in vec2 u; out vec2 uv; void main(){{uv=u;gl_Position={position};}}"
    );
    let vs = compile_uv_vertex(&source).unwrap();
    let fs=compile_sampled_fragment("#version 300 es\nprecision highp float; in vec2 uv;uniform sampler2D a;uniform sampler2D b;uniform vec4 s;uniform vec4 t;uniform vec4 f;out vec4 color;
    void main(){vec2 x=uv*s.xy;vec2 y=uv*s.zw;vec4 c=texture(a,x+t.xy)+texture(a,x+t.zw)+texture(b,y+f.xy)+texture(b,y+f.zw);color=vec4(c.rgb*0.25,1.0);}").unwrap();
    link(&vs, &fs).unwrap()
}

const DIRECT: &str = "vec4(p,0.0,1.0)";
const TRI: [[[f32; 2]; 3]; 2] = [
    [[-1., -1.], [1., -1.], [1., 1.]],
    [[-1., -1.], [1., 1.], [-1., 1.]],
];

#[test]
fn clip_proof_uses_one_corner_per_triangle_and_keeps_the_clear_cost() {
    let p = link_xy(DIRECT);
    let fallback = tile_bound(SIZE).unwrap();
    let small = clipped_tiles(SIZE, &TRI[0], fallback);
    assert_eq!(small, 733);
    assert_eq!(small, clipped_tiles(SIZE, &TRI[1], fallback));
    assert_eq!(clipped_tiles(SIZE, &[[0., 0.]; 3], fallback), small);
    assert_eq!(clipped_tiles(SIZE, &[[1., 1.]; 3], fallback), 600);
    let side = [[-1., -1.], [-1., 1.], [1., 0.]];
    assert_eq!(clipped_tiles(SIZE, &side, fallback), fallback);
    for size in [[641, 480], [640, 479], [1, 1], [0, 0]] {
        assert_eq!(clipped_tiles(size, &TRI[0], fallback), fallback);
    }
    for x in [f32::INFINITY, f32::NAN, -1.001, 1.001] {
        assert_eq!(clipped_tiles(SIZE, &[[x, 1.]; 3], fallback), fallback);
    }
    let fresh = || {
        let mut b = OpaqueBudget::new(SIZE, 4).unwrap();
        b.clip_to_framebuffer();
        b
    };
    let mut b = fresh();
    let clear = pass::clear_shader().unwrap();
    assert_eq!(
        b.work,
        8 * fallback * (fragment_cost(clear) + g31_bifrost::isa::PREFETCH_PADDING / 16) as u64
    );
    for _ in 0..5 {
        assert!(b.include(&p, &RasterState::default(), &TRI));
    }
    assert!(!b.include(&p, &RasterState::default(), &TRI));
    for viewport in [[0, 0, 639, 480], [1, 0, 639, 480], [0, 1, 640, 479]] {
        let state = RasterState {
            viewport: Some(viewport),
            ..Default::default()
        };
        let mut b = fresh();
        assert!(!(0..5).all(|_| b.include(&p, &state, &TRI)));
    }
}

#[test]
fn repeated_work_limit_accounts_for_the_first_load_and_rejects_unknown_boundaries() {
    let p = link_xy(DIRECT);
    let s = RasterState::default();
    for size in [SIZE, [320, 240], [641, 481], [16, 16], [1, 1]] {
        for clipped in [false, true] {
            let mut budget = OpaqueBudget::new(size, 1).unwrap();
            assert!(budget.repeat_estimate().is_none());
            if clipped {
                budget.clip_to_framebuffer();
            }
            assert!(budget.include(&p, &s, &TRI));
            let (unit, limit) = budget.repeat_estimate().unwrap();
            assert!(unit > 0 && limit >= 2);
            for n in 2..=64 {
                let fits = OpaqueBudget::new(size, n - 1).is_some_and(|mut actual| {
                    if clipped {
                        actual.clip_to_framebuffer();
                    }
                    if n > 2 {
                        assert!(actual.repeat_estimate().is_none())
                    }
                    (0..n).all(|_| actual.include(&p, &s, &TRI))
                });
                assert_eq!(fits, n <= limit, "{size:?} clip={clipped} n={n}");
            }
        }
    }
}

#[test]
fn direct_in_clip_only_and_all_actual_clear_words_are_charged() {
    let p = link_xy(DIRECT);
    let mut state = RasterState::default();
    let fits = |p: &Program, s: &RasterState, pts: &[[[f32; 2]; 3]], n: usize| {
        let mut budget = OpaqueBudget::new(SIZE, n - 1).unwrap();
        (0..n).all(|_| budget.include(p, s, pts))
    };
    assert_eq!(tile_bound(SIZE), Some(896));
    assert!(p.direct_clip_xy());
    assert!(Device::fits_clear_batch(SIZE, [(&p, 6)].into_iter(), 2));
    assert!(!Device::fits_clear_batch(SIZE, [(&p, 8)].into_iter(), 3));
    assert!(fits(&p, &state, &TRI, 4));
    assert!(!fits(&p, &state, &TRI, 5));
    for expr in [
        "vec4(p.yx,0.0,1.0)",
        "vec4(p*2.0,0.0,1.0)",
        "vec4(p,0.0,0.5)",
        "vec4(p,0.1,1.0)",
    ] {
        let alt = link_xy(expr);
        assert!(!alt.direct_clip_xy(), "{expr}");
        assert!(!fits(&alt, &state, &TRI, 2));
    }
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1f32.to_bits() + 1),
        -1.0001,
    ] {
        let mut pts = TRI;
        pts[1][2][1] = value;
        assert!(!fits(&p, &state, &pts, 2));
    }
    state.scissor = Some([2, 6, 1, 2]);
    for bad in [
        [-1, 0, 640, 480],
        [0, 1, 640, 480],
        [0, 0, 640, 0],
        [0, 0, 641, 480],
        [1, 0, i32::MAX, 1],
    ] {
        state.viewport = Some(bad);
        assert!(!fits(&p, &state, &TRI, 2));
    }
    for flip_y in [false, true] {
        state.flip_y = flip_y;
        state.viewport = Some([1, 1, 637, 477]);
        assert!(fits(&p, &state, &TRI, 4));
        assert!(!fits(&p, &state, &TRI, 5));
    }
    for bad in [
        RasterState {
            color_mask: 7,
            ..state
        },
        RasterState {
            blend: BlendMode::SrcAlpha,
            ..state
        },
        RasterState {
            position_z: Some([0.; 3]),
            ..state
        },
        RasterState {
            position_w: Some([1.; 3]),
            ..state
        },
        RasterState {
            sample_mask: 1,
            ..state
        },
        RasterState {
            alpha_to_coverage: true,
            ..state
        },
        RasterState {
            primitive: crate::Primitive::Lines,
            ..state
        },
        RectClear {
            depth: Some(0.5),
            color_mask: 15,
            ..Default::default()
        }
        .state(true)
        .unwrap(),
        RectClear {
            stencil: Some((1, 255)),
            color_mask: 15,
            ..Default::default()
        }
        .state(true)
        .unwrap(),
    ] {
        assert!(!fits(&p, &bad, &TRI, 2));
    }
    for size in [[0, 8], [8, 0], [65536, 1], [1, 16385], [u32::MAX, u32::MAX]] {
        assert!(OpaqueBudget::new(size, 1).is_none());
    }
    for clears in [0, 64, usize::MAX] {
        assert!(OpaqueBudget::new(SIZE, clears).is_none());
    }
}

fn mapping(id: u32) -> Mapping {
    Mapping {
        file: 1,
        handle: id,
        generation: id.into(),
        reservation: id.into(),
        gpu_va: (u64::from(id) + 1) << 24,
        size: 2 << 20,
        bda: false,
    }
}

#[test]
fn expanded_records_recompute_the_bound_and_keep_both_physical_graphs() {
    let p = link_xy(DIRECT);
    let clear = pass::clear_shader().unwrap();
    let primary = TextureInfo::probe(mapping(7));
    let second = TextureInfo::probe(mapping(8));
    let uniforms = vec![0.25; p.uniform_words()];
    let triangle = Triangle {
        size: SIZE,
        stride: 2560,
        ..INPUT
    };
    let buffers = [1, 2, 3, 4, 5].map(mapping);
    let va = Addresses {
        geometry: buffers[0].gpu_va,
        fragment: buffers[1].gpu_va,
        code: buffers[2].gpu_va,
        heap: buffers[3].gpu_va,
        target: buffers[4].gpu_va,
    };
    use crate::TargetFormat as F;
    for (n, depth, clip, corners, format) in [
        (4, true, false, false, F::Rgba8),
        (4, false, false, false, F::Rg16Float),
        (5, true, false, false, F::Rgba8),
        (5, true, true, false, F::Srgb8Alpha8),
        (5, false, true, false, F::Rgba8),
        (6, true, true, false, F::Rgba8),
        (6, true, true, true, F::Rg16Float),
        (6, false, true, true, F::Srgb8Alpha8),
        (7, true, true, true, F::Rgba8),
    ] {
        // Exercise the same closed arithmetic with real 11-level
        // U-interleaved texture descriptors as well as the linear probe.
        let view = |mut t: TextureInfo| {
            if corners && !depth {
                t.size = [1024, 1024];
                t.levels = 11;
                t.mapping.size = u64::from(
                    crate::utiled_texture_bytes(t.size, 11, crate::Packing::RGBA8).unwrap(),
                );
                t.source =
                    crate::triangle::raster::TextureSource::UTiled(None, crate::Packing::RGBA8);
                t.sampler = crate::Sampler {
                    min: crate::Filter::Linear,
                    mag: crate::Filter::Linear,
                    mip: Some(crate::Filter::Linear),
                    wrap: [crate::Wrap::Repeat; 2],
                };
            }
            t
        };
        let (primary, second) = (view(primary), view(second));
        let mut draws = Vec::new();
        let mut policy = forward::Policy::new(true);
        for i in 0..n {
            if i != 0 {
                policy.clear_pair(draws.len()).unwrap();
                for d in sampled::quad(clear) {
                    draws.push(BatchDraw {
                        program: clear,
                        triangle: Triangle {
                            points: d.triangle.points,
                            ..triangle
                        },
                        uniforms: &[0., 1., 0., 1.],
                    });
                }
            }
            for points in TRI {
                draws.push(BatchDraw {
                    program: &p,
                    triangle: Triangle { points, ..triangle },
                    uniforms: &uniforms,
                });
            }
        }
        let mut plan = Plan::new(&draws).unwrap();
        plan.forward = policy;
        plan.output_offset = 64;
        plan.target_formats[0] = format;
        plan.depth = depth.then_some(DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
            mapping: mapping(6),
            stride: 2560,
            depth: 1.,
            stencil: 0,
        });
        plan.secondary = vec![None; draws.len()];
        for i in 0..draws.len() {
            if plan.forward.clear(i) {
                plan.states[i] = RectClear {
                    color_mask: 15,
                    depth: depth.then_some(0.75),
                    stencil: depth.then_some((47, 255)),
                    ..Default::default()
                }
                .state(depth)
                .unwrap();
            } else {
                plan.textures[i] = Some(primary);
                plan.secondary[i] = Some(&second);
                plan.states[i].uv = Some([[0., 0.], [0., 1.], [1., 1.]]);
                plan.states[i].viewport = Some([0, 0, 640, 480]);
                plan.states[i].flip_y = i % 2 == 1;
            }
        }
        plan.link_blends().unwrap();
        let before = plan.encode(va, 0x209).unwrap();
        plan.forward.bound_work = true;
        plan.forward.clip_budget = clip;
        plan.forward.corner_budget = corners;
        let mut packet = plan.encode(va, 0x209).unwrap();
        assert_eq!(packet.draws.len(), 4 * n - 2);
        assert!(before.draws == packet.draws && before.fragment == packet.fragment);
        if corners && n == 6 {
            // The same numerical viewport would encode the same corners,
            // but only an internal clear with its default state qualifies.
            assert!(plan.forward.clear(2));
            assert!(plan.states[2].viewport.is_none());
            plan.states[2].viewport = Some([0, 0, SIZE[0] as i32, SIZE[1] as i32]);
            assert!(plan.graph(&packet, buffers).is_err());
            plan.states[2].viewport = None;
            plan.forward.corner_budget = false;
            assert!(plan.graph(&packet, buffers).is_err());
            plan.forward.corner_budget = true;
        }
        let verify = |packet: &Packet| -> io::Result<()> {
            let (space, a, b) = plan.graph(packet, buffers)?;
            assert_eq!(space.check(&a).unwrap().handles(), [1, 3, 4, 7, 8]);
            let handles = if depth {
                &[1, 2, 3, 4, 5, 6, 7, 8][..]
            } else {
                &[1, 2, 3, 4, 5, 7, 8][..]
            };
            assert_eq!(space.check(&b).unwrap().handles(), handles);
            Ok(())
        };
        if n > if corners {
            6
        } else if clip {
            5
        } else {
            4
        } {
            assert!(verify(&packet).is_err());
            continue;
        }
        verify(&packet).unwrap();
        for i in 0..plan.fragment_bytes() {
            packet.fragment[i] ^= 1;
            assert!(verify(&packet).is_err(), "fragment byte {i}");
            packet.fragment[i] ^= 1;
        }
        for i in 0..packet.draws.len() {
            let g = &packet.draws[i];
            assert_eq!(
                ptr(g, 528) as u32,
                if plan.forward.clear(i) {
                    0x82200
                } else {
                    0x182a00
                }
            );
            let words = (ptr(g, 496) >> 15 & 127) as usize * 2;
            // Require the exact Renderer Properties word. In particular
            // reject dropping bit 11 on a filtered draw or inventing it
            // on the immediately adjacent constant-color clear.
            if corners {
                for bit in 0..32 {
                    let byte = 528 + bit / 8;
                    packet.draws[i][byte] ^= 1 << (bit % 8);
                    assert!(verify(&packet).is_err(), "draw={i} renderer bit={bit}");
                    packet.draws[i][byte] ^= 1 << (bit % 8);
                }
            }
            for j in 6..words {
                let byte = triangle::VS_PUSH + 4 * j;
                packet.draws[i][byte] ^= 1;
                assert!(verify(&packet).is_err(), "record={i} literal={j}");
                packet.draws[i][byte] ^= 1;
            }
            for byte in [
                17, 32, 44, 80, 88, 96, 104, 160, 184, 209, 224, 244, 272, 320, 332, 344, 440, 456,
                464, 468, 496, 500, 528, 560, 564, 544, 548, 552, 556, 592, 640, 644, 648, 704,
                708, 712, 716, 732, 736, 768, 832, 960, 964, 976, 980, 992, 996, 1344, 1348, 1352,
                1356, 1360, 1364,
            ] {
                packet.draws[i][byte] ^= 1;
                assert!(verify(&packet).is_err(), "record={i} byte={byte}");
                packet.draws[i][byte] ^= 1;
            }
        }
        verify(&packet).unwrap();
    }
}

mod banded;
mod edges;

// One ULP at a quantized support boundary changes the decision for the
// final pair. Reflect both triangles so they have equal cost either way.
#[test]
fn support_rounding_at_the_last_admissible_pair_survives_y_reflection() {
    let p = link_xy(DIRECT);
    let limit = -1582.0f32 / 2048.0;
    for size in [[640, 480], [480, 640]] {
        for flip_y in [false, true] {
            let state = RasterState {
                flip_y,
                viewport: Some([0, 0, size[0] as i32, size[1] as i32]),
                ..Default::default()
            };
            for (y, expected) in [
                (limit.next_down(), true),
                (limit, false),
                (limit.next_up(), false),
            ] {
                let t = [[-1., y], [1., -1.], [1., 1.]];
                let pair = [t, t.map(|[x, y]| [-x, -y])];
                let mut budget = OpaqueBudget::new(size, 4).unwrap();
                budget.clip_to_framebuffer();
                for _ in 0..4 {
                    assert!(budget.include(&p, &state, &pair));
                }
                assert_eq!(budget.include(&p, &state, &pair), expected);
                assert_eq!(budget.work, if expected { 524134 } else { 524644 });
            }
        }
    }
}

#[test]
fn one_late_non_corner_restores_original_accounting_including_every_clear() {
    let p = link_xy(DIRECT);
    for size in [SIZE, [480, 640]] {
        for flip_y in [false, true] {
            let state = RasterState {
                flip_y,
                ..Default::default()
            };
            let mut exact = OpaqueBudget::with_corner_tiles(size, 5).unwrap();
            for _ in 0..6 {
                assert!(exact.include(&p, &state, &TRI));
            }
            assert_eq!(exact.totals().0, 523110);
            assert!(exact.work > ROW_BUDGET);
            assert!(!exact.include(&p, &state, &TRI));
            let forecast = |points: &[[[f32; 2]; 3]]| {
                let mut trial = OpaqueBudget::with_corner_tiles(size, 1).unwrap();
                assert!(trial.include(&p, &state, points));
                trial.repeat_estimate().unwrap().1
            };
            assert_eq!(forecast(&TRI), 6);
            let mut alternate = TRI;
            alternate[1][2][0] = (-1f32).next_up();
            assert_eq!(forecast(&alternate), 5);
            let mut fallback = OpaqueBudget::with_corner_tiles(size, 5).unwrap();
            for _ in 0..5 {
                assert!(fallback.include(&p, &state, &TRI));
            }
            assert!(!fallback.include(&p, &state, &alternate));
            assert_eq!(fallback.totals().0, fallback.work);
            assert!(fallback.work > ROW_BUDGET);
            let mut limited = OpaqueBudget::with_corner_tiles(size, 1).unwrap();
            assert!(limited.include(
                &p,
                &RasterState {
                    viewport: Some([1, 1, size[0] as i32 - 1, size[1] as i32 - 1]),
                    ..state
                },
                &TRI
            ));
            assert!(limited.corners.is_none());
        }
    }
}
