//! A Vulkan draw may span several vertex records. Attachment restores
//! are private draws. Only the application records inherit the system values.
use super::*;
use g31_compiler::graphics::{DrawParameters, link_spirv_with_draw_parameters};

mod indirect;

const FIRST: DrawParameters = DrawParameters {
    base_vertex: (-15i32) as u32,
    base_instance: 0xfffc_0009,
    draw_index: 3,
};
const SECOND: DrawParameters = DrawParameters {
    base_vertex: 11,
    base_instance: 67,
    draw_index: 4,
};

fn program(sampled: bool) -> Program {
    let words = |bytes: &[u8]| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../../compiler/tests/shaders/draw/params-vulkan1.3-opt.spv"
    ));
    let fs = words(if sampled {
        include_bytes!("../../../../../../compiler/tests/shaders/vulkan-sampled.frag.spv")
    } else {
        include_bytes!("../../../../../../compiler/tests/shaders/vulkan.frag.spv")
    });
    link_spirv_with_draw_parameters(&vs, "main", &fs, "main").unwrap()
}

fn item(p: &Program) -> BatchDraw<'_> {
    BatchDraw {
        program: p,
        triangle: INPUT,
        uniforms: &[],
    }
}

fn check_values(job: &[u8], params: DrawParameters, sampled: bool) {
    let at = triangle::VS_PUSH + 24;
    assert_eq!(word(job, at), params.base_vertex);
    assert_eq!(word(job, at + 4), params.base_instance);
    if !sampled {
        assert_eq!(word(job, at + 8), params.draw_index);
    }
}

#[test]
fn draw_values_survive_keep_and_sampling_but_never_reach_restore_triangles() {
    let restore = sampled::program().unwrap();
    for sampled in [false, true] {
        // maintenance4 can link the first two components to a vec2 sampler
        // input. In that case the third vertex system value is dead.
        let shader = program(sampled);
        assert_eq!(
            shader.draw_slots(),
            [Some(6), Some(7), (!sampled).then_some(8)]
        );
        for mode in [SampleMode::Single, SampleMode::Layered4] {
            let maps = mappings(mode.color_planes());
            for keep in [false, true] {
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
                if keep {
                    if mode == SampleMode::Layered4 {
                        configure(&mut plan, false);
                    } else {
                        plan.textures[..first].fill(Some(view(0, false)));
                    }
                }
                if sampled {
                    plan.textures[first..].fill(Some(TextureInfo::probe(mapping(7, 4096))));
                }
                let mut input =
                    Stream::with_mode(mapping(6, 256), maps[4], 60, 20, 9, keep, mode).unwrap();
                for order in [StoreOrder::Rgba, StoreOrder::Bgra] {
                    plan.order = order;
                    input.draw = None;
                    plan.stream = Some(input);
                    assert!(plan.encode(BASE, 0x809).is_err());
                    input.draw = Some(FIRST);
                    plan.stream = Some(input);
                    let packet = plan.encode(BASE, 0x809).unwrap();
                    let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
                    let vt = space.check(&vt).unwrap();
                    let fs = space.check(&fs).unwrap();
                    assert!(vt.handles().contains(&6));
                    assert!(!fs.handles().contains(&6));
                    assert_eq!(vt.handles().contains(&7), sampled);
                    assert_eq!(fs.handles().contains(&7), sampled);
                    assert_eq!(ptr(&packet.fragment, 224), BASE.target + u64::from(OFFSET));

                    input.draw = Some(SECOND);
                    plan.stream = Some(input);
                    assert!(!valid(&plan, &packet, maps));
                    let next = plan.encode(BASE, 0x809).unwrap();
                    assert!(valid(&plan, &next, maps));
                    assert_eq!(packet.draws[..first], next.draws[..first]);
                    for (i, g) in packet.draws.iter().enumerate() {
                        assert_eq!(
                            ptr(g, 112),
                            BASE.geometry + (i * GEOMETRY_BYTES + triangle::VS_PUSH) as u64
                        );
                        if i >= first {
                            check_values(g, FIRST, sampled);
                            check_values(&next.draws[i], SECOND, sampled);
                            let attribute = (ptr(g, 768) & !63) + u64::from(word(g, 836));
                            assert_eq!(
                                attribute,
                                mapping(6, 256).gpu_va + 60 + 60 * (i - first) as u64
                            );
                            assert_eq!(ptr(g, 448), ptr(&next.draws[i], 448));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn altered_preload_count_bank_pointer_and_system_words_fail_final_validation() {
    let shader = program(false);
    let items = [item(&shader); 2];
    let maps = mappings(1);
    let mut plan = Plan::new(&items).unwrap();
    let mut input = Stream::new(mapping(6, 256), maps[4], 0, 8, 6, false).unwrap();
    input.draw = Some(FIRST);
    plan.stream = Some(input);
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &packet, maps));
    let original = packet.draws[1];
    for at in [112, 120] {
        let address = ptr(&packet.draws[0], at);
        packet.draws[1][at..at + 8].copy_from_slice(&address.to_le_bytes());
        assert!(!valid(&plan, &packet, maps));
        packet.draws[1] = original;
    }
    // A different legal preload count is still wrong for this executable.
    packet.draws[1][497] ^= 0x80;
    assert!(!valid(&plan, &packet, maps));
    packet.draws[1] = original;
    for at in 24..36 {
        packet.draws[1][triangle::VS_PUSH + at] ^= 1;
        assert!(!valid(&plan, &packet, maps));
        packet.draws[1] = original;
    }
    assert!(valid(&plan, &packet, maps));
}

#[test]
fn unused_parameters_leave_a_legacy_draw_and_its_job_graph_unchanged() {
    let plain = plain_vulkan_program();
    let items = [item(&plain); 2];
    let maps = mappings(1);
    let mut plan = Plan::new(&items).unwrap();
    let mut input = Stream::new(mapping(6, 256), maps[4], 60, 20, 6, false).unwrap();
    plan.stream = Some(input);
    let old = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &old, maps));
    input.draw = Some(FIRST);
    plan.stream = Some(input);
    let same = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &same, maps));
    assert_eq!(old.draws, same.draws);
    assert_eq!(old.fragment, same.fragment);
}

#[test]
fn split_application_draw_keeps_original_values_through_the_short_vertex_tail() {
    // Vulkan reserves eight records for 4x load restores. Exercise a full
    // batch, a continuation with an advanced VBO address, then a robust
    // boundary triangle supplied by the ICD's private 24-byte buffer.
    let shader = program(false);
    let restore = sampled::program().unwrap();
    let per_batch = input::MAX_BATCH_DRAWS - 8;
    let vertex = mapping(6, 64 << 10);
    let tail = mapping(7, 24);
    let base = 12u64;
    let stride = 12u32;
    let next = base + u64::from(stride) * 3 * per_batch as u64;
    let mut maps = mappings(4);
    maps[0].size = input::MAX_BATCH_DRAWS as u64 * GEOMETRY_BYTES as u64;
    for (source, offset, step, count) in [
        (vertex, base, stride, per_batch),
        (vertex, next, stride, 2),
        (tail, 0, 8, 1),
    ] {
        let mut draws = sampled::quad(&restore).repeat(4);
        let first = draws.len();
        draws.extend(vec![item(&shader); count]);
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = SampleMode::Layered4;
        configure(&mut plan, false);
        let mut input = Stream::with_mode(
            source,
            maps[4],
            offset,
            step,
            count as u32 * 3,
            true,
            plan.mode,
        )
        .unwrap();
        input.draw = Some(SECOND);
        plan.stream = Some(input);
        let packet = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
        assert!(space.check(&vt).unwrap().handles().contains(&source.handle));
        assert!(!space.check(&fs).unwrap().handles().contains(&source.handle));
        for (i, record) in packet.draws[first..].iter().enumerate() {
            check_values(record, SECOND, false);
            assert_eq!(
                ptr(record, 112),
                BASE.geometry + ((first + i) * GEOMETRY_BYTES + triangle::VS_PUSH) as u64
            );
            let at = (ptr(record, 768) & !63) + u64::from(word(record, 836));
            assert_eq!(at, source.gpu_va + offset + 3 * i as u64 * u64::from(step));
        }
    }
}
