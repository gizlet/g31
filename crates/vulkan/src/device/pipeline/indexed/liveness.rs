use super::*;
use queue::State::{Executable, Invalid};

fn state(cmd: vk::CommandBuffer) -> queue::State {
    // SAFETY: Case owns the command pool for the duration of each check.
    unsafe { cmd.get().unwrap().stream.state() }
}

#[test]
fn a_late_descriptor_can_be_repaired_until_the_set_is_retired() {
    let case = Case::new(false, true, 64);
    case.dispatch(&[], [1; 3]).unwrap();
    // Neither an absent nor an undersized late binding invalidates the
    // command buffer. Admission still checks the full 7-word output.
    assert_eq!(state(case.cmd), Executable);
    case.write(0, 24);
    assert!(case.inspect().is_err());
    assert_eq!(state(case.cmd), Executable);
    case.write(0, 28);
    let accepted = case.inspect().unwrap();
    // SAFETY: inspection only takes a snapshot. No device work is pending.
    unsafe {
        case.api
            .reset_descriptor_pool(case.pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
    }
    assert_eq!(state(case.cmd), Invalid);
    assert_eq!(accepted[0].output.range, 28);
}

#[test]
fn a_fixed_descriptor_revision_invalidates_the_old_stream() {
    let case = Case::new(false, false, 64);
    case.write(0, 28);
    case.dispatch(&[], [1; 3]).unwrap();
    assert_eq!(state(case.cmd), Executable);
    case.write(4, 28);
    assert_eq!(state(case.cmd), Invalid);
}

#[test]
fn primary_observes_stale_indirect_arguments_in_a_shared_secondary() {
    let case = Case::new(false, true, 64);
    let d = &case.api;
    // SAFETY: the recorder owns all handles through end_command_buffer.
    // Destroy only the input binding, keeping its allocation alive through
    // the distinct storage binding. The primary is queried before the child.
    unsafe {
        let args = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(16)
                    .usage(vk::BufferUsageFlags::INDIRECT_BUFFER),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(args, case.memory, 0).unwrap();
        let child = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(case.commands)
                    .level(vk::CommandBufferLevel::SECONDARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(
            child,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                .inheritance_info(&vk::CommandBufferInheritanceInfo::default()),
        )
        .unwrap();
        let point = vk::PipelineBindPoint::COMPUTE;
        d.cmd_bind_pipeline(child, point, case.pipeline);
        d.cmd_bind_descriptor_sets(child, point, case.layout, 0, &[case.set], &[]);
        d.cmd_push_constants(child, case.layout, SHADER, 0, &[0; 8]);
        d.cmd_dispatch_indirect(child, args, 4);
        d.end_command_buffer(child).unwrap();
        d.begin_command_buffer(case.cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        d.cmd_execute_commands(case.cmd, &[child, child]);
        d.end_command_buffer(case.cmd).unwrap();
        assert_eq!(state(case.cmd), Executable);
        case.write(0, 64);
        let accepted = case.inspect().unwrap();
        assert_eq!(accepted.len(), 2);
        d.destroy_buffer(args, None);
        assert_eq!(state(case.cmd), Invalid);
        assert_eq!(state(child), Invalid);
        assert!(case.inspect().is_err());
        assert_eq!(accepted[0].indirect.as_ref().unwrap().1, 4);
    }
}

#[test]
fn late_scatter_rejects_indirect_at_recording_and_resolves_direct_at_admission() {
    const DRAW: &[u8] =
        include_bytes!("../../../../../compiler/tests/shaders/draw/indirect.comp.spv");
    for robust in [false, true] {
        let api = creation::tests::fixture(true, false, |logical, _| {
            logical.update_after_bind = true;
            logical.robust = robust;
        });
        let case = Case::with_device(api, false, true, 320, DRAW, 8);
        // UPDATE_AFTER_BIND defers the range check. Even in robust mode
        // the direct producer needs all 73 words when resolving a replay.
        case.dispatch(&[], [1; 3]).unwrap();
        case.write(16, 291);
        assert!(case.inspect().is_err());
        assert_eq!(state(case.cmd), Executable);
        case.write(16, 292);
        let direct = case.inspect().unwrap();
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].groups_x, 1);
        assert!(direct[0].indirect.is_none());
        assert_eq!(
            (direct[0].output.offset, direct[0].output.range),
            (BASE + 16, 292)
        );

        // SAFETY: the indirect argument occupies the exact 12-byte tail
        // of the free prefix before the storage buffer. No work is submitted.
        unsafe {
            let args = case
                .api
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(BASE)
                        .usage(vk::BufferUsageFlags::INDIRECT_BUFFER),
                    None,
                )
                .unwrap();
            case.api.bind_buffer_memory(args, case.memory, 0).unwrap();
            // Profile restrictions cannot be deferred to descriptor resolution.
            assert_eq!(case.indirect(args, 4), Err(UNSUPPORTED));
            assert_eq!(state(case.cmd), Invalid);
            case.api.destroy_buffer(args, None);
        }
    }
}
