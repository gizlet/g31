//! vkCmdSetEvent provides a stage mask only. The one barrier list on
//! vkCmdWaitEvents becomes a single ordered operation, even for multiple
//! host and device signals. It never borrows a client pointer after return.
use super::*;

pub(super) unsafe fn copy(
    device: vk::Device,
    sync2: bool,
    src: Stages,
    dst: Stages,
    memory: &[vk::MemoryBarrier<'_>],
    buffers: &[vk::BufferMemoryBarrier<'_>],
    images: &[vk::ImageMemoryBarrier<'_>],
) -> Result<Dependency> {
    // SAFETY: all arrays and handles live throughout command recording.
    unsafe {
        command::validate_legacy(device, sync2, src, dst, memory, buffers, images)?;
    }
    let mut scopes = Vec::new();
    scopes
        .try_reserve_exact(memory.len() + buffers.len() + images.len())
        .map_err(|_| OOM)?;
    let mut push = |read: vk::AccessFlags, write: vk::AccessFlags, resource| {
        scopes.push(Scope {
            src: wide(src),
            read: vk::AccessFlags2::from_raw(read.as_raw().into()),
            dst: wide(dst),
            write: vk::AccessFlags2::from_raw(write.as_raw().into()),
            resource,
        })
    };
    for b in memory {
        push(b.src_access_mask, b.dst_access_mask, Barrier::Memory);
    }
    for b in buffers {
        let buffer = unsafe { b.buffer.get()? }.backing(device, vk::BufferUsageFlags::empty())?;
        push(
            b.src_access_mask,
            b.dst_access_mask,
            Barrier::Buffer(
                Resource(Arc::downgrade(buffer)),
                b.offset,
                b.size,
                b.src_queue_family_index,
                b.dst_queue_family_index,
            ),
        );
    }
    let mut remaining = queue::MAX_OPS - 1;
    let mut seen = images::Overlaps::default();
    for b in images {
        // Convert only image identity and layout fields. Equal layouts are
        // memory-only when synchronization2 was actually enabled.
        let desc = vk::ImageMemoryBarrier2::default()
            .image(b.image)
            .subresource_range(b.subresource_range)
            .old_layout(b.old_layout)
            .new_layout(b.new_layout)
            .src_queue_family_index(b.src_queue_family_index)
            .dst_queue_family_index(b.dst_queue_family_index);
        let image = unsafe { images::ImageScope::copy(device, &desc, sync2)? };
        remaining = remaining.checked_sub(image.levels()).ok_or(OOM)?;
        seen.unique(&image).map_err(error)?;
        push(b.src_access_mask, b.dst_access_mask, Barrier::Image(image));
    }
    Ok(Dependency(scopes))
}
