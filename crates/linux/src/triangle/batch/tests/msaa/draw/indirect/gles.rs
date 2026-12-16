//! Check resolved storage-space coordinates on real linked GLES programs.
//! No presentation system, application memory or graphics device is used.
use super::*;

fn shader() -> Program {
    use g31_compiler::graphics::{Stage, compile_shader, link};
    let vs = compile_shader(
        Stage::Vertex,
        "#version 300 es\nlayout(location=0) in vec2 p;void main(){gl_Position=vec4(p,0.,1.);}",
    )
    .unwrap();
    let fs=compile_shader(Stage::Fragment,
        "#version 300 es\nprecision highp float;out vec4 color;void main(){color=vec4(1.,0.,0.,1.);}"
    ).unwrap();
    let p = link(&vs, &fs).unwrap();
    crate::triangle::vertices::validate_shader(&p).unwrap();
    p
}

fn request<'a>(program: &'a Program, bo: &'a Buffer) -> IndirectBatch<'a> {
    IndirectBatch {
        program,
        command: bo,
        command_offset: 4,
        vertices: bo,
        vertex_offset: 64,
        vertex_bytes: 128,
        stride: 8,
        attribute: 0,
        indices: Some((bo, 27, 6, 1)),
        draw_index: 0,
        robust: true,
        first_instance: false,
        first_lane: 0,
        count: 6,
        instance: 0,
        max_instances: 4,
        max_vertices: 3072,
        count_buffer: None,
    }
}

#[test]
fn gles_only_allows_the_resolved_single_target_triangle_profile() {
    let d = crate::submit::faults::fixture();
    let bo = Buffer::retirement_fixture(&d);
    let p = shader();
    let draw = request(&p, &bo);
    let dst = crate::ColorAttachment {
        buffer: &bo,
        size: [16, 8],
        stride: 64,
        bgra: false,
    };
    let state = RasterState::default();
    crate::validate_gles_indirect(&p, dst.size, false, state).unwrap();
    for unsupported in [
        program(false),
        sampled::program().unwrap(),
        gradient().unwrap(),
    ] {
        assert!(crate::validate_gles_indirect(&unsupported, dst.size, false, state).is_err());
    }
    for invalid in [
        RasterState {
            first_provoking: true,
            ..state
        },
        RasterState {
            primitive: crate::Primitive::Lines,
            ..state
        },
        RasterState {
            viewport: Some([0, 0, -1, 1]),
            ..state
        },
        RasterState {
            scissor: Some([0, 0, 1, -1]),
            ..state
        },
        RasterState {
            color_mask: 3,
            ..state
        },
        RasterState {
            alpha_to_coverage: true,
            ..state
        },
        RasterState {
            sample_mask: 0,
            ..state
        },
    ] {
        let err = d
            .render_indirect_state_at(dst, 2048, None, draw, false, &[], invalid)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
    for invalid in [
        IndirectBatch {
            count_buffer: Some((&bo, 0)),
            ..draw
        },
        IndirectBatch {
            first_instance: true,
            ..draw
        },
        IndirectBatch {
            draw_index: 1,
            ..draw
        },
    ] {
        assert!(
            invalid
                .validate_gles(dst.size, SampleMode::Single, state)
                .is_err()
        );
    }
}

#[test]
fn gles_window_and_last_provoking_vertex_survive_helper_arming_and_restore() {
    let d = crate::submit::faults::fixture();
    let bo = Buffer::retirement_fixture(&d);
    let p = shader();
    let draw = request(&p, &bo);
    let restore = sampled::program().unwrap();
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let four = mode == SampleMode::Layered4;
        for flip_y in [false, true] {
            // GL viewport y=7,h=24 and scissor y=9,h=10 on a 64x64 surface.
            let (vy, sy, scale) = if flip_y {
                (33, 45, -12f32)
            } else {
                (7, 9, 12f32)
            };
            let state = RasterState {
                viewport: Some([4, vy, 40, 24]),
                scissor: Some([6, sy, 12, 10]),
                flip_y,
                front_ccw: flip_y,
                sample_mask: if four { 10 } else { u16::MAX },
                alpha_to_coverage: four,
                ..Default::default()
            };
            draw.validate_gles(INPUT.size, mode, state).unwrap();
            let mut draws = sampled::quad(&restore).repeat(mode.color_planes() as usize);
            let first = draws.len();
            draws.extend([item(&p); 2]);
            let mut maps = mappings(mode.color_planes());
            maps[2].size = 65536;
            let scratch = mapping(6, SCRATCH_BYTES);
            let mut plan = Plan::new(&draws).unwrap();
            plan.order = if flip_y {
                StoreOrder::Bgra
            } else {
                StoreOrder::Rgba
            };
            plan.mode = mode;
            plan.suballocated = true;
            plan.output_offset = OFFSET;
            if four {
                configure(&mut plan, false);
            } else {
                plan.textures[..first].fill(Some(view(0, false)));
            }
            plan.stream =
                Some(Stream::with_mode(scratch, maps[4], STREAM_OFFSET, 8, 6, true, mode).unwrap());
            plan.states[first..].fill(state);
            let mut image = plan.encode(BASE, 0x809).unwrap();
            let (space, vt, fs) = plan.graph(&image, maps).unwrap();
            assert!(space.check(&vt).unwrap().handles().contains(&6));
            assert!(!space.check(&fs).unwrap().handles().contains(&6));
            let helper = Helper {
                counted: false,
                width: 1,
                triangles: 2,
                first_lane: 0,
                restore: first as u32,
                instance: 0,
                max_instances: 4,
                max_vertices: 3072,
                stride: 8,
                attribute: 0,
                robust: true,
                first_instance: false,
                draw_index: 0,
                draw_slots: p.draw_slots(),
            }
            .prepare(Addresses {
                job: 0x2000_0000,
                code: 0x2100_0000,
                command: 0x2200_0004,
                count: None,
                indices: Some(Span {
                    va: 0x2300_0001,
                    bytes: 6,
                }),
                vertices: Span {
                    va: 0x2400_0000,
                    bytes: 128,
                },
                scratch: scratch.gpu_va,
                geometry: BASE.geometry,
            })
            .unwrap();
            let prior = image.draws[..first].to_vec();
            helper.arm(&mut image.draws).unwrap();
            assert!(image.draws[..first] == prior);
            for rec in &image.draws[first..] {
                assert_eq!(word(rec, 232) & (1 << 15), 0);
                assert_eq!(word(rec, 320) & (1 << 5), u32::from(flip_y) << 5);
                assert_eq!(word(rec, triangle::VS_PUSH + 8), scale.to_bits());
                assert_eq!(
                    word(rec, triangle::VS_PUSH + 12),
                    (vy as f32 + 12.).to_bits()
                );
                assert_eq!(word(rec, 728), 6 | ((sy as u32) << 16));
                assert_eq!(word(rec, 732), 17 | (((sy + 9) as u32) << 16));
                state.validate_samples(rec, mode).unwrap();
            }
        }
    }
}
