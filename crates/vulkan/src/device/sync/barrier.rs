//! A single compute/transfer queue completes each operation before starting
//! its successor. A supported dependency can therefore use the existing
//! execution and memory ordering, without retaining any VkDependencyInfo.
use super::*;
use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};

pub(super) fn queue_stages(stages: Stage) -> Result {
    let supported = Stage::TOP_OF_PIPE
        | Stage::BOTTOM_OF_PIPE
        | Stage::DRAW_INDIRECT
        | Stage::COMPUTE_SHADER
        | Stage::VERTEX_INPUT
        | Stage::INDEX_INPUT
        | Stage::VERTEX_ATTRIBUTE_INPUT
        | Stage::VERTEX_SHADER
        | Stage::EARLY_FRAGMENT_TESTS
        | Stage::FRAGMENT_SHADER
        | Stage::LATE_FRAGMENT_TESTS
        | Stage::COLOR_ATTACHMENT_OUTPUT
        | Stage::ALL_GRAPHICS
        | Stage::PRE_RASTERIZATION_SHADERS
        | Stage::ALL_TRANSFER
        | Stage::COPY
        | Stage::RESOLVE
        | Stage::BLIT
        | Stage::CLEAR
        | Stage::ALL_COMMANDS;
    if !supported.contains(stages) {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

pub(in crate::device) fn barrier_scope(stage: Stage, access: Access) -> Result {
    queue_stages(stage & !Stage::HOST)?;
    let all = stage.contains(Stage::ALL_COMMANDS);
    let mut valid = Access::empty();
    if all || stage.contains(Stage::DRAW_INDIRECT) {
        valid |= Access::INDIRECT_COMMAND_READ;
    }
    let graphics = all || stage.contains(Stage::ALL_GRAPHICS);
    if graphics || stage.intersects(Stage::VERTEX_INPUT | Stage::INDEX_INPUT) {
        valid |= Access::INDEX_READ;
    }
    if graphics || stage.intersects(Stage::VERTEX_INPUT | Stage::VERTEX_ATTRIBUTE_INPUT) {
        valid |= Access::VERTEX_ATTRIBUTE_READ;
    }
    if graphics || stage.contains(Stage::FRAGMENT_SHADER) {
        valid |= Access::INPUT_ATTACHMENT_READ;
    }
    if graphics || stage.contains(Stage::COLOR_ATTACHMENT_OUTPUT) {
        valid |= Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE;
    }
    if graphics || stage.intersects(Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS) {
        valid |= Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if graphics
        || stage.intersects(
            Stage::VERTEX_SHADER
                | Stage::FRAGMENT_SHADER
                | Stage::PRE_RASTERIZATION_SHADERS
                | Stage::COMPUTE_SHADER,
        )
    {
        valid |= Access::SHADER_READ
            | Access::SHADER_WRITE
            | Access::UNIFORM_READ
            | Access::SHADER_SAMPLED_READ
            | Access::SHADER_STORAGE_READ
            | Access::SHADER_STORAGE_WRITE;
    }
    if all || stage.intersects(Stage::ALL_TRANSFER | Stage::COPY | Stage::RESOLVE | Stage::BLIT) {
        valid |= Access::TRANSFER_READ | Access::TRANSFER_WRITE;
    }
    if stage.contains(Stage::CLEAR) {
        valid |= Access::TRANSFER_WRITE;
    }
    if stage.contains(Stage::HOST) {
        valid |= Access::HOST_READ | Access::HOST_WRITE;
    }
    if !valid.is_empty() {
        valid |= Access::MEMORY_READ | Access::MEMORY_WRITE;
    }
    if !valid.contains(access) {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

pub(in crate::device) fn family(src: u32, dst: u32) -> Result {
    if src != dst || !matches!(src, 0 | vk::QUEUE_FAMILY_IGNORED) {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

pub(super) unsafe fn validate(device: vk::Device, info: &vk::DependencyInfo<'_>) -> Result {
    if info.s_type != vk::StructureType::DEPENDENCY_INFO {
        return Err(INVALID);
    }
    if !info.p_next.is_null() || !vk::DependencyFlags::BY_REGION.contains(info.dependency_flags) {
        return Err(UNSUPPORTED);
    }
    // SAFETY: the caller supplies valid arrays and public object handles
    // until the recording call returns. No pointer escapes this validation.
    for m in unsafe { items(info.p_memory_barriers, info.memory_barrier_count)? } {
        if m.s_type != vk::StructureType::MEMORY_BARRIER_2 || !m.p_next.is_null() {
            return Err(INVALID);
        }
        barrier_scope(m.src_stage_mask, m.src_access_mask)?;
        barrier_scope(m.dst_stage_mask, m.dst_access_mask)?;
    }
    for b in unsafe {
        items(
            info.p_buffer_memory_barriers,
            info.buffer_memory_barrier_count,
        )?
    } {
        if b.s_type != vk::StructureType::BUFFER_MEMORY_BARRIER_2 || !b.p_next.is_null() {
            return Err(INVALID);
        }
        barrier_scope(b.src_stage_mask, b.src_access_mask)?;
        barrier_scope(b.dst_stage_mask, b.dst_access_mask)?;
        family(b.src_queue_family_index, b.dst_queue_family_index)?;
        let buf = unsafe { b.buffer.get()? };
        if buf.device != device {
            return Err(INVALID);
        }
        buf.validate_barrier(b.offset, b.size)?;
    }
    for m in unsafe {
        items(
            info.p_image_memory_barriers,
            info.image_memory_barrier_count,
        )?
    } {
        if m.s_type != vk::StructureType::IMAGE_MEMORY_BARRIER_2 || !m.p_next.is_null() {
            return Err(INVALID);
        }
        barrier_scope(m.src_stage_mask, m.src_access_mask)?;
        barrier_scope(m.dst_stage_mask, m.dst_access_mask)?;
        family(m.src_queue_family_index, m.dst_queue_family_index)?;
    }
    Ok(())
}

pub(super) unsafe extern "system" fn record(
    cmd: vk::CommandBuffer,
    info: *const vk::DependencyInfo<'_>,
) {
    // SAFETY: command recording borrows the dependency description only
    // here. Recording errors surface at vkEndCommandBuffer.
    unsafe {
        command::record_op(cmd, |stream, sync2| {
            if !sync2 {
                return Err(UNSUPPORTED);
            }
            if !stream.is_recording() {
                return Err(INVALID);
            }
            let device = cmd.get()?.device;
            let info = &items(info, 1)?[0];
            validate(device, info)?;
            for m in items(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count,
            )? {
                image_ops::transition(
                    stream,
                    device,
                    m.image,
                    m.subresource_range,
                    m.old_layout,
                    m.new_layout,
                    true,
                )?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_fetch_has_its_own_stage_and_the_shared_vertex_input_scope() {
        for stage in [
            Stage::INDEX_INPUT,
            Stage::VERTEX_INPUT,
            Stage::ALL_GRAPHICS,
            Stage::ALL_COMMANDS,
        ] {
            barrier_scope(stage, Access::INDEX_READ).unwrap();
        }
        for stage in [
            Stage::COPY,
            Stage::VERTEX_ATTRIBUTE_INPUT,
            Stage::VERTEX_SHADER,
            Stage::DRAW_INDIRECT,
        ] {
            assert!(barrier_scope(stage, Access::INDEX_READ).is_err());
        }
        assert!(barrier_scope(Stage::INDEX_INPUT, Access::VERTEX_ATTRIBUTE_READ).is_err());
        barrier_scope(
            Stage::VERTEX_INPUT,
            Access::INDEX_READ | Access::VERTEX_ATTRIBUTE_READ,
        )
        .unwrap();
    }

    #[test]
    fn resolve_and_blit_are_transfer_scopes_but_sampling_is_a_shader_access() {
        let reads = Access::TRANSFER_READ;
        let writes = Access::TRANSFER_WRITE;
        for s in [
            Stage::RESOLVE,
            Stage::BLIT,
            Stage::ALL_TRANSFER,
            Stage::ALL_COMMANDS,
        ] {
            queue_stages(s).unwrap();
            barrier_scope(s, reads | writes).unwrap();
        }
        assert!(barrier_scope(Stage::RESOLVE, Access::SHADER_READ).is_err());
        assert!(barrier_scope(Stage::RESOLVE, Access::COLOR_ATTACHMENT_WRITE).is_err());
        assert!(barrier_scope(Stage::CLEAR, reads).is_err());
        assert!(barrier_scope(Stage::BLIT, Access::SHADER_SAMPLED_READ).is_err());
        barrier_scope(Stage::FRAGMENT_SHADER, Access::SHADER_SAMPLED_READ).unwrap();
        assert!(barrier_scope(Stage::FRAGMENT_SHADER, writes).is_err());
    }
}
