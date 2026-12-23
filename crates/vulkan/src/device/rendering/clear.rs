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
            if count == 0 || count > 9 || n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let atts = items(attachments, count)?;
            let regions = items(rects, n)?;
            let area = scope.area;
            let mut checked = Vec::new();
            checked.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            for r in regions {
                checked.push(rectangle(r, area)?);
            }
            // Fast path: D16 single depth-only clear uses the dedicated DepthClear ABI.
            if count == 1
                && atts[0].aspect_mask == vk::ImageAspectFlags::DEPTH
                && scope.vk.as_ref().and_then(|v| v.depth_format()) == Some(vk::Format::D16_UNORM)
            {
                let batch = scope.vk.as_mut().ok_or(UNSUPPORTED)?;
                let depth = atts[0].clear_value.depth_stencil.depth;
                return batch.clear_depth(&checked, depth);
            }
            // Legacy single-UNORM color clear path when native vk_fast is not active.
            let vk_active = scope
                .vk
                .as_ref()
                .is_some_and(|v| v.required || v.should_emit());
            let logical = cmd.get()?.device.get()?;
            let legacy_clear_ok = logical
                .queue
                .backend
                .render
                .as_ref()
                .is_some_and(|r| r.api.graphics_clear().is_some());
            if count == 1
                && atts[0].aspect_mask == vk::ImageAspectFlags::COLOR
                && !vk_active
                && scope.target.usage.contains(U::COLOR_ATTACHMENT)
                && (legacy_clear_ok || scope.vk.is_none())
            {
                if !legacy_clear_ok {
                    return Err(UNSUPPORTED);
                }
                if scope.target.samples == Samples::TYPE_4 {
                    scope.vk = None;
                }
                let samples = scope.target.samples.as_raw();
                for rect in regions {
                    operation(&atts[0], rect, area, samples)?;
                }
                scope.flush_load(stream)?;
                for rect in regions {
                    let clear = operation(&atts[0], rect, area, samples)?;
                    stream
                        .graphics(graphics::Recorded::attachment_clear(scope, clear))
                        .map_err(error)?;
                }
                return Ok(());
            }
            // General vk_fast inline clear path (color, depth, stencil, or combined).
            let batch = scope.vk.as_mut().ok_or(UNSUPPORTED)?;
            let ds_bits = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            let mut color_clears: Vec<(u32, [u8; 4])> = Vec::new();
            let mut clear_depth: Option<f32> = None;
            let mut clear_stencil: Option<u8> = None;
            for a in atts {
                let mask = a.aspect_mask;
                if mask.is_empty() {
                    return Err(INVALID);
                }
                if mask == vk::ImageAspectFlags::COLOR {
                    if a.color_attachment as usize >= batch.color_count() {
                        return Err(UNSUPPORTED);
                    }
                    let rgba = clear_word(a.clear_value)?.to_le_bytes();
                    color_clears.push((a.color_attachment, rgba));
                } else if ds_bits.contains(mask) {
                    let fmt = batch.depth_format().ok_or(UNSUPPORTED)?;
                    let ds = a.clear_value.depth_stencil;
                    if mask.contains(vk::ImageAspectFlags::DEPTH) {
                        if !(0.0..=1.0).contains(&ds.depth) {
                            return Err(INVALID);
                        }
                        clear_depth = Some(ds.depth);
                    }
                    if mask.contains(vk::ImageAspectFlags::STENCIL) {
                        if fmt != vk::Format::D24_UNORM_S8_UINT {
                            return Err(UNSUPPORTED);
                        }
                        clear_stencil = Some(ds.stencil as u8);
                    }
                } else {
                    return Err(UNSUPPORTED);
                }
            }
            for &rect in &checked {
                if color_clears.is_empty() {
                    batch.clear_inline(graphics::vk_fast::InlineClear {
                        rect,
                        color: None,
                        depth: clear_depth,
                        stencil: clear_stencil,
                    })?;
                } else {
                    for (i, &(idx, rgba)) in color_clears.iter().enumerate() {
                        batch.clear_inline(graphics::vk_fast::InlineClear {
                            rect,
                            color: Some((idx, rgba)),
                            depth: if i == 0 { clear_depth } else { None },
                            stencil: if i == 0 { clear_stencil } else { None },
                        })?;
                    }
                }
            }
            Ok(())
        });
    }
}
