//! Arm the actual SPIR-V program and the graphics graphs used by a
//! continuation. Preserve the restore descriptors and every pointer byte.
use super::*;
use g31_bifrost::draw_indirect::{Addresses, Plan as Helper, SCRATCH_BYTES, STREAM_OFFSET, Span};
use g31_bifrost::triangle::TILER_JOB;

mod gles;

#[test]
fn indirect_entry_validates_the_actual_binding_and_reserves_restoration_capacity() {
    let d = crate::submit::faults::fixture();
    let other = crate::submit::faults::fixture();
    let bo = Buffer::retirement_fixture(&d);
    let foreign = Buffer::retirement_fixture(&other);
    let plain = plain_vulkan_program();
    let sampled = program(true);
    // All three bindings are disjoint from the last half of the target.
    // A zero-sized binding can be placed exactly at the end of the BO.
    let request = IndirectBatch {
        count_buffer: None,
        program: &plain,
        command: &bo,
        command_offset: 4,
        vertices: &bo,
        vertex_offset: bo.size(),
        vertex_bytes: 0,
        stride: 8,
        attribute: 0,
        indices: Some((&bo, 26, 15, 2)),
        draw_index: 9,
        robust: false,
        first_instance: false,
        first_lane: 0,
        count: 3066,
        instance: 0,
        max_instances: 4,
        max_vertices: 3072,
    };
    let check = |r: IndirectBatch<'_>, keep, mode| r.validate(&d, &bo, 2048..4096, keep, mode);
    let byte = IndirectBatch {
        indices: Some((&bo, 2045, 3, 1)),
        ..request
    };
    check(byte, true, SampleMode::Single).unwrap();
    for bad in [
        IndirectBatch {
            indices: Some((&bo, 2045, 4, 1)),
            ..request
        },
        IndirectBatch {
            indices: Some((&bo, 2045, 3, 2)),
            ..request
        },
        IndirectBatch {
            indices: Some((&bo, 2045, 3, 3)),
            ..request
        },
        IndirectBatch {
            count_buffer: Some((&bo, 0)),
            ..byte
        },
    ] {
        assert!(check(bad, true, SampleMode::Single).is_err());
    }
    check(request, true, SampleMode::Single).unwrap();
    let with_count = |buffer, offset| IndirectBatch {
        count_buffer: Some((buffer, offset)),
        ..request
    };
    for offset in [4, 2044] {
        check(with_count(&bo, offset), true, SampleMode::Single).unwrap();
    }
    for bad in [
        with_count(&bo, 2),
        with_count(&bo, 2048),
        with_count(&bo, 4096),
        with_count(&bo, u64::MAX - 3),
        with_count(&foreign, 0),
    ] {
        assert!(check(bad, true, SampleMode::Single).is_err());
    }
    check(request, false, SampleMode::Layered4).unwrap();
    assert!(check(request, true, SampleMode::Layered4).is_err());
    check(
        IndirectBatch {
            count: 3048,
            ..request
        },
        true,
        SampleMode::Layered4,
    )
    .unwrap();
    check(
        IndirectBatch {
            count: 24,
            first_lane: 3048,
            indices: None,
            instance: 3,
            ..request
        },
        true,
        SampleMode::Layered4,
    )
    .unwrap();
    for bad in [
        IndirectBatch {
            count: 2,
            ..request
        },
        IndirectBatch {
            count: 0,
            ..request
        },
        IndirectBatch {
            first_lane: 9,
            ..request
        },
        IndirectBatch {
            instance: 4,
            ..request
        },
        IndirectBatch {
            indices: Some((&bo, 26, 16, 4)),
            ..request
        },
        IndirectBatch {
            indices: Some((&bo, 26, 16, 0)),
            ..request
        },
        IndirectBatch {
            indices: Some((&bo, 2040, 9, 2)),
            ..request
        },
        IndirectBatch {
            vertex_bytes: 1,
            ..request
        },
        IndirectBatch {
            vertices: &foreign,
            ..request
        },
        IndirectBatch {
            command_offset: 2032,
            ..request
        },
        IndirectBatch {
            command_offset: u64::MAX - 3,
            ..request
        },
        IndirectBatch {
            program: &sampled,
            ..request
        },
    ] {
        assert!(check(bad, true, SampleMode::Single).is_err());
    }
    // Rejection occurs before allocating private memory or reserving BOs.
    let dst = crate::ColorAttachment {
        buffer: &bo,
        size: [16, 8],
        stride: 64,
        bgra: true,
    };
    let error = d
        .render_indirect_at(dst, 2048, None, byte, None, &[])
        .unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    let error = d
        .render_indirect_at(dst, 2048, None, request, Some((15, false)), &[])
        .unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    bo.begin_image_write(None).unwrap().complete();
    d.0.lost.store(true, std::sync::atomic::Ordering::Release);
    let error = d
        .render_indirect_at(dst, 2048, None, request, None, &[])
        .unwrap_err();
    assert_eq!(error.raw_os_error(), Some(libc::ENODEV));
}

#[test]
fn indirect_arming_touches_only_live_type_fields_after_the_last_restore() {
    let restore = sampled::program().unwrap();
    for shader in [program(false), plain_vulkan_program()] {
        for mode in [SampleMode::Single, SampleMode::Layered4] {
            for keep in [true, false] {
                let mut maps = mappings(mode.color_planes());
                maps[0].size = 4 << 20;
                maps[2].size = 1 << 16;
                let mut draws = if keep {
                    sampled::quad(&restore).repeat(mode.color_planes() as usize)
                } else {
                    vec![]
                };
                let first = draws.len();
                draws.extend([item(&shader); 3]);
                let mut plan = Plan::new(&draws).unwrap();
                plan.mode = mode;
                plan.output_offset = OFFSET;
                plan.suballocated = true;
                if keep {
                    if mode == SampleMode::Layered4 {
                        configure(&mut plan, false);
                    } else {
                        plan.textures[..first].fill(Some(view(0, false)));
                    }
                }
                let scratch = mapping(6, SCRATCH_BYTES);
                let mut stream =
                    Stream::with_mode(scratch, maps[4], STREAM_OFFSET, 8, 9, keep, mode).unwrap();
                let draw_index = u32::MAX - 1;
                stream.draw = Some(DrawParameters {
                    base_vertex: 0,
                    base_instance: 0,
                    draw_index,
                });
                plan.stream = Some(stream);
                for state in &mut plan.states[first..] {
                    state.first_provoking = true;
                    if mode == SampleMode::Layered4 {
                        state.sample_mask = 0b1101;
                        state.alpha_to_coverage = true;
                    }
                }
                for order in [StoreOrder::Bgra, StoreOrder::Rgba] {
                    plan.order = order;
                    let mut image = plan.encode(BASE, 0x809).unwrap();
                    let (space, vt, fs) = plan.graph(&image, maps).unwrap();
                    let vt = space.check(&vt).unwrap();
                    let fs = space.check(&fs).unwrap();
                    assert!(vt.handles().contains(&6));
                    assert!(!fs.handles().contains(&6));
                    let helper = Helper {
                        counted: false,
                        width: 4,
                        triangles: 3,
                        first_lane: 3063,
                        restore: first as u32,
                        instance: 3,
                        max_instances: 4,
                        max_vertices: 3072,
                        stride: 12,
                        attribute: 4,
                        robust: true,
                        first_instance: true,
                        draw_index,
                        draw_slots: shader.draw_slots(),
                    }
                    .prepare(Addresses {
                        count: None,
                        job: 0x2000_0000,
                        code: 0x2100_0000,
                        command: 0x2200_0004,
                        indices: Some(Span {
                            va: 0x2300_0008,
                            bytes: 3072 * 4,
                        }),
                        vertices: Span {
                            va: 0x2400_0040,
                            bytes: 8192,
                        },
                        scratch: scratch.gpu_va,
                        geometry: BASE.geometry,
                    })
                    .unwrap();
                    assert_eq!(
                        helper.geometry().va,
                        BASE.geometry + first as u64 * GEOMETRY_BYTES as u64 + 16
                    );
                    let mut expected = image.draws.clone();
                    for rec in &mut expected[first..] {
                        rec[16] = 1;
                        rec[TILER_JOB + 16] = 1;
                    }
                    let mut bad = image.draws.clone();
                    bad[first + 1][TILER_JOB + 24] ^= 64;
                    let prior = bad.clone();
                    assert!(helper.arm(&mut bad).is_err());
                    assert_eq!(bad, prior);
                    helper.arm(&mut image.draws).unwrap();
                    assert_eq!(image.draws, expected);
                    assert!(helper.arm(&mut image.draws).is_err());
                    assert_eq!(vt.jc(), BASE.geometry);
                    assert_eq!(fs.jc(), BASE.fragment);
                }
            }
        }
    }
}
