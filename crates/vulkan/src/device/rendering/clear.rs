//! One UNORM color or native D16 attachment, bounded area, layer zero. Rectangles
//! stay in framebuffer coordinates and ignore pipeline scissor/write masks.
use super::*;
use g31_abi::AttachmentClear;

fn rectangle(r: &vk::ClearRect, area: [u32; 4]) -> Result<[u32; 4]> {
    if r.base_array_layer != 0 || r.layer_count != 1 {
        return Err(UNSUPPORTED);
    }
    let vk::Rect2D { offset, extent } = r.rect;
    let rect = [
        u32::try_from(offset.x).map_err(|_| INVALID)?,
        u32::try_from(offset.y).map_err(|_| INVALID)?,
        extent.width,
        extent.height,
    ];
    let end = [
        area[0].checked_add(area[2]).ok_or(INVALID)?,
        area[1].checked_add(area[3]).ok_or(INVALID)?,
    ];
    if rect[0] < area[0] || rect[1] < area[1] || !g31_abi::rect_fits(rect, end) {
        return Err(INVALID);
    }
    Ok(rect)
}

fn operation(
    a: &vk::ClearAttachment,
    r: &vk::ClearRect,
    area: [u32; 4],
    samples: u32,
) -> Result<AttachmentClear> {
    if a.aspect_mask != vk::ImageAspectFlags::COLOR
        || a.color_attachment != 0
        || !matches!(samples, 1 | 4)
    {
        return Err(UNSUPPORTED);
    }
    Ok(AttachmentClear {
        samples,
        color: clear_word(a.clear_value)?.to_le_bytes(),
        rect: rectangle(r, area)?,
    })
}

pub(super) unsafe extern "system" fn record(
    cmd: vk::CommandBuffer,
    count: u32,
    attachments: *const vk::ClearAttachment,
    n: u32,
    rects: *const vk::ClearRect,
) {
    // SAFETY: all caller arrays are borrowed for this recording call only.
    // The stream copies each validated value and retains the view identity.
    unsafe {
        command::record_graphics(cmd, |stream, _, scope| {
            let scope = scope.ok_or(INVALID)?;
            if count != 1 || n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let attachment = &items(attachments, count)?[0];
            let regions = items(rects, n)?;
            let area = scope.area;
            if attachment.aspect_mask == vk::ImageAspectFlags::DEPTH {
                let batch = scope.vk.as_mut().ok_or(UNSUPPORTED)?;
                let depth = attachment.clear_value.depth_stencil.depth;
                let mut checked = Vec::new();
                checked.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
                for r in regions {
                    checked.push(rectangle(r, area)?);
                }
                return batch.clear_depth(&checked, depth);
            }
            // A separate clear job cannot be inserted into a pending native
            // batch or target storage that requires the native path.
            if !scope.target.usage.contains(U::COLOR_ATTACHMENT)
                || scope.vk.as_ref().is_some_and(|v| {
                    v.slot.split()
                        || (scope.partial() || scope.target.samples == Samples::TYPE_4)
                            && v.should_emit()
                })
            {
                return Err(UNSUPPORTED);
            }
            if scope.target.samples == Samples::TYPE_4 {
                scope.vk = None;
            }
            let logical = cmd.get()?.device.get()?;
            if !logical
                .queue
                .backend
                .render
                .as_ref()
                .is_some_and(|r| r.api.graphics_clear().is_some())
            {
                return Err(UNSUPPORTED);
            }
            let samples = scope.target.samples.as_raw();
            // Validate the complete list before consuming the load clear.
            for rect in regions {
                operation(attachment, rect, area, samples)?;
            }
            scope.flush_load(stream)?;
            for rect in regions {
                let clear = operation(attachment, rect, area, samples)?;
                stream
                    .graphics(graphics::Recorded::attachment_clear(scope, clear))
                    .map_err(error)?;
            }
            Ok(())
        });
    }
}
