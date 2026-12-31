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

/// Clears between the draws of a pass.
fn between(inside: &mut Inside, atts: &[vk::ClearAttachment], rects: &[[u32; 4]]) -> Result {
    // A depth of 16 bits alone has an ABI of its own.
    if let [depth] = atts
        && depth.aspect_mask == vk::ImageAspectFlags::DEPTH
        && inside.depth_format() == Some(vk::Format::D16_UNORM)
    {
        // SAFETY: the aspect says which member has a value.
        let depth = unsafe { depth.clear_value.depth_stencil.depth };
        return inside.clear_depth(rects, depth);
    }
    let ds_bits = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let mut color_clears: Vec<(u32, [u32; 4])> = Vec::new();
    let mut clear_depth: Option<f32> = None;
    let mut clear_stencil: Option<u8> = None;
    for a in atts {
        let mask = a.aspect_mask;
        if mask.is_empty() {
            return Err(INVALID);
        }
        if mask == vk::ImageAspectFlags::COLOR {
            if a.color_attachment as usize >= inside.color_count() {
                return Err(UNSUPPORTED);
            }
            color_clears.push((a.color_attachment, clear_words(a.clear_value)));
        } else if ds_bits.contains(mask) {
            let fmt = inside.depth_format().ok_or(UNSUPPORTED)?;
            // SAFETY: the aspect says which member has a value.
            let ds = unsafe { a.clear_value.depth_stencil };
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
    for &rect in rects {
        if color_clears.is_empty() {
            inside.clear_inline(graphics::vk_fast::InlineClear {
                rect,
                color: None,
                depth: clear_depth,
                stencil: clear_stencil,
            })?;
        } else {
            for (i, &color) in color_clears.iter().enumerate() {
                inside.clear_inline(graphics::vk_fast::InlineClear {
                    rect,
                    color: Some(color),
                    depth: if i == 0 { clear_depth } else { None },
                    stencil: if i == 0 { clear_stencil } else { None },
                })?;
            }
        }
    }
    Ok(())
}

/// The other path clears a color of eight bits and one or four samples.
unsafe fn alone(
    cmd: vk::CommandBuffer,
    stream: &queue::Buffer,
    scope: &mut Scope,
    a: &vk::ClearAttachment,
    regions: &[vk::ClearRect],
) -> Result<bool> {
    let vk_active = scope
        .vk
        .as_ref()
        .is_some_and(|v| v.required || v.should_emit());
    let logical = unsafe { cmd.get()?.device.get()? };
    let render = logical.queue.backend.render.as_ref();
    // SAFETY: the render connection retains the root ABI table.
    let supported = render.is_some_and(|r| unsafe { r.api.graphics_clear() }.is_some());
    if a.aspect_mask != vk::ImageAspectFlags::COLOR
        || vk_active
        || !scope.target.usage.contains(U::COLOR_ATTACHMENT)
        || !supported && scope.vk.is_some()
    {
        return Ok(false);
    }
    if !supported {
        return Err(UNSUPPORTED);
    }
    if scope.target.samples == Samples::TYPE_4 {
        scope.vk = None;
    }
    let area = scope.area;
    let samples = scope.target.samples.as_raw();
    for rect in regions {
        operation(a, rect, area, samples)?;
    }
    scope.flush_load(stream)?;
    for rect in regions {
        let clear = operation(a, rect, area, samples)?;
        stream
            .graphics(graphics::Recorded::attachment_clear(scope, clear))
            .map_err(error)?;
    }
    Ok(true)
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
        command::record_graphics(cmd, |stream, _, place| {
            let mut place = place.ok_or(INVALID)?;
            if count == 0 || count > 9 || n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let atts = items(attachments, count)?;
            let regions = items(rects, n)?;
            if let Place::Pass(scope) = &mut place
                && let [a] = atts
                && alone(cmd, stream, scope, a, regions)?
            {
                return Ok(());
            }
            let (inside, area) = place.open()?;
            let mut checked = Vec::new();
            checked.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            for r in regions {
                checked.push(rectangle(r, area)?);
            }
            between(inside, atts, &checked)
        });
    }
}
