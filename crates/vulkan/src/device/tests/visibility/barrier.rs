use super::*;

// Only the flag has an API memory dependency between the dispatches.
// The producer's ordinary data store and the consumer's data load rely
// on release/make-available and acquire/make-visible in the shader.
pub(super) fn flags(d: &ash::Device, cmd: vk::CommandBuffer, s: &Storage<'_>, sync2: bool) {
    let mut masks = Vec::new();
    for i in 0..s.size / 16 {
        masks.push(buffer(
            s.buffer,
            s.offset + i * 16 + 4,
            4,
            Access::SHADER_WRITE,
            Access::SHADER_READ | Access::SHADER_WRITE,
        ))
    }
    dependency(
        d,
        cmd,
        &masks,
        Stage::COMPUTE_SHADER,
        Stage::COMPUTE_SHADER,
        sync2,
    );
}

fn buffer(
    b: vk::Buffer,
    offset: u64,
    size: u64,
    source: Access,
    target: Access,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .buffer(b)
        .offset(offset)
        .size(size)
        .src_access_mask(source)
        .dst_access_mask(target)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
}

fn dependency(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    barriers: &[vk::BufferMemoryBarrier<'_>],
    src: Stage,
    dst: Stage,
    sync2: bool,
) {
    // Both forms use the same storage ranges, stages and accesses.
    unsafe {
        if sync2 {
            let list: Vec<_> = barriers
                .iter()
                .map(|b| {
                    vk::BufferMemoryBarrier2::default()
                        .buffer(b.buffer)
                        .offset(b.offset)
                        .size(b.size)
                        .src_queue_family_index(b.src_queue_family_index)
                        .dst_queue_family_index(b.dst_queue_family_index)
                        .src_access_mask(vk::AccessFlags2::from_raw(u64::from(
                            b.src_access_mask.as_raw(),
                        )))
                        .dst_access_mask(vk::AccessFlags2::from_raw(u64::from(
                            b.dst_access_mask.as_raw(),
                        )))
                        .src_stage_mask(vk::PipelineStageFlags2::from_raw(u64::from(src.as_raw())))
                        .dst_stage_mask(vk::PipelineStageFlags2::from_raw(u64::from(dst.as_raw())))
                })
                .collect();
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&list),
            );
        } else {
            d.cmd_pipeline_barrier(
                cmd,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &[],
                barriers,
                &[],
            );
        }
    }
}

pub(super) fn readback(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    s: &Storage<'_>,
    copy: &Storage<'_>,
    sync2: bool,
) {
    let visible = [buffer(
        s.buffer,
        s.offset,
        s.size,
        Access::SHADER_WRITE,
        Access::TRANSFER_READ | Access::HOST_READ,
    )];
    dependency(
        d,
        cmd,
        &visible,
        Stage::COMPUTE_SHADER,
        Stage::TRANSFER | Stage::HOST,
        sync2,
    );
    unsafe {
        if sync2 {
            let region = [vk::BufferCopy2::default()
                .src_offset(s.offset)
                .dst_offset(copy.offset)
                .size(s.size)];
            d.cmd_copy_buffer2(
                cmd,
                &vk::CopyBufferInfo2::default()
                    .src_buffer(s.buffer)
                    .dst_buffer(copy.buffer)
                    .regions(&region),
            )
        } else {
            d.cmd_copy_buffer(
                cmd,
                s.buffer,
                copy.buffer,
                &[vk::BufferCopy {
                    src_offset: s.offset,
                    dst_offset: copy.offset,
                    size: s.size,
                }],
            );
        }
    }
    let copied = [buffer(
        copy.buffer,
        copy.offset,
        copy.size,
        Access::TRANSFER_WRITE,
        Access::HOST_READ,
    )];
    dependency(d, cmd, &copied, Stage::TRANSFER, Stage::HOST, sync2);
}
