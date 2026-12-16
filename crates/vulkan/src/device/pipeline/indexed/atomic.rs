//! Atomic operands can use one push word without touching earlier bytes.
use super::*;

const ADD: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/atomic/uint-add-return.spv");
const UNUSED: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/atomic/uint-add-unused.spv");

// The same glslang module with layout(offset=at) on its only push
// member differs by exactly one OpMemberDecorate operand. Find it by
// following the PushConstant pointer, leaving the SSBO offset alone.
fn shifted(at: u32) -> Vec<u8> {
    let mut words: Vec<u32> = ADD
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut types = Vec::new();
    let mut offsets = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        assert_ne!(n, 0);
        match (words[i] as u16, &words[i + 1..i + n]) {
            (32, [_, 9, target]) => types.push(*target),
            (72, [ty, 0, 35, 0]) => offsets.push((*ty, i + 4)),
            _ => (),
        }
        i += n;
    }
    offsets.retain(|(ty, _)| types.contains(ty));
    assert_eq!(offsets.len(), 1);
    words[offsets[0].1] = at;
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[test]
fn atomic_push_ignores_holes_but_still_needs_the_active_word() {
    for maintenance in [false, true] {
        for (code, at) in [
            (UNUSED.to_vec(), 4u32),
            (shifted(4), 4),
            (shifted(16), 16),
            (shifted(244), 244),
        ] {
            let c = Case::with_device(
                creation::tests::host(true, maintenance),
                false,
                false,
                128,
                &code,
                at + 4,
            );
            c.write(0, 128);
            let step = 0x8100_0001u32.to_ne_bytes();
            for poison in [false, true] {
                // SAFETY: the layout covers all submitted bytes, the
                // command copies each borrowed slice synchronously.
                c.record(&[], |d, cmd| unsafe {
                    if poison {
                        d.cmd_push_constants(cmd, c.layout, SHADER, 0, &[0xff; 4]);
                    }
                    d.cmd_push_constants(cmd, c.layout, SHADER, at, &step);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                })
                .unwrap();
                let records = c.inspect().unwrap();
                assert_eq!(records.len(), 1);
                let call = &records[0];
                assert_eq!(call.kernel.push_mask(), 1u64 << (at / 4));
                assert_eq!(call.push.len(), at as usize + 4);
                assert!(call.push[..at as usize].iter().all(|&v| v == 0));
                assert_eq!(call.push[at as usize..], step);
            }
            let missing = c.record(&[], |d, cmd| unsafe {
                d.cmd_push_constants(cmd, c.layout, SHADER, 0, &step);
                d.cmd_dispatch(cmd, 1, 1, 1);
            });
            if maintenance {
                missing.unwrap();
                assert_eq!(c.inspect().unwrap()[0].push, vec![0; at as usize + 4]);
            } else {
                assert_eq!(missing, Err(INVALID));
            }
        }
    }
}

#[test]
fn atomic_cache_hits_recheck_the_nonzero_push_range() {
    for maintenance in [false, true] {
        let c = Case::with_device(
            creation::tests::host(true, maintenance),
            false,
            false,
            128,
            &shifted(16),
            20,
        );
        let d = &c.api;
        // SAFETY: the device owns all objects. Stage and range arrays
        // outlive the corresponding creation calls.
        unsafe {
            let module = creation::tests::shader(d, &shifted(16));
            let cache = d.create_pipeline_cache(&Default::default(), None).unwrap();
            for offset in [16, 12, 16] {
                let ranges = [vk::PushConstantRange::default()
                    .stage_flags(SHADER)
                    .offset(offset)
                    .size(4)];
                let schemas = [c.schema];
                let layout = d
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&schemas)
                            .push_constant_ranges(&ranges),
                        None,
                    )
                    .unwrap();
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .module(module)
                    .name(c"main")
                    .stage(SHADER);
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout);
                let result = d.create_compute_pipelines(cache, &[info], None);
                if offset == 16 {
                    d.destroy_pipeline(result.unwrap()[0], None);
                } else {
                    assert!(matches!(result, Err((_, INVALID))));
                }
                d.destroy_pipeline_layout(layout, None);
            }
            d.destroy_pipeline_cache(cache, None);
            d.destroy_shader_module(module, None);
        }
    }
}
