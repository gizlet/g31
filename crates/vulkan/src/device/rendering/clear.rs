//! Clears between the draws of a pass. Rectangles stay in framebuffer coordinates and
//! ignore pipeline scissor/write masks.
use super::*;
use g31_abi::AttachmentClear;

/// A rectangle inside of `area` and the layers that it is in.
fn rectangle(r: &vk::ClearRect, area: [u32; 4]) -> Result<([u32; 4], std::ops::Range<u32>)> {
    let layers = r.base_array_layer.checked_add(r.layer_count);
    let end = layers.filter(|&end| r.layer_count != 0 && end <= MAX_LAYERS);
    let layers = r.base_array_layer..end.ok_or(INVALID)?;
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
    Ok((rect, layers))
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
    let (rect, layers) = rectangle(r, area)?;
    if layers != (0..1) {
        return Err(UNSUPPORTED);
    }
    Ok(AttachmentClear {
        samples,
        color: clear_word(a.clear_value).to_le_bytes(),
        rect,
    })
}

/// What to clear, as one operation for each color. An attachment that the pass does not
/// have needs nothing.
fn operations(
    inside: &Inside,
    attachments: &[vk::ClearAttachment],
) -> Result<Vec<graphics::vk_fast::InlineClear>> {
    use graphics::vk_fast::InlineClear;
    use vk::ImageAspectFlags as Aspect;
    let mut colors = Vec::new();
    let (mut depth, mut stencil) = (None, None);
    for a in attachments {
        let mask = a.aspect_mask;
        if mask == Aspect::COLOR {
            if a.color_attachment == vk::ATTACHMENT_UNUSED {
                continue;
            }
            if a.color_attachment as usize >= inside.color_count() {
                return Err(INVALID);
            }
            colors.push(Some((a.color_attachment, clear_words(a.clear_value))));
        } else if !mask.is_empty() && (Aspect::DEPTH | Aspect::STENCIL).contains(mask) {
            let Some(format) = inside.depth_format() else {
                continue;
            };
            // SAFETY: the aspect says which member has a value.
            let value = unsafe { a.clear_value.depth_stencil };
            if mask.contains(Aspect::DEPTH) {
                if !(0.0..=1.0).contains(&value.depth) {
                    return Err(INVALID);
                }
                depth = Some(value.depth);
            }
            if mask.contains(Aspect::STENCIL) {
                if !image::aspects(format).contains(Aspect::STENCIL) {
                    return Err(INVALID);
                }
                stencil = Some(value.stencil as u8);
            }
        } else {
            return Err(INVALID);
        }
    }
    if colors.is_empty() && (depth.is_some() || stencil.is_some()) {
        colors.push(None);
    }
    let clears = colors.into_iter().map(|color| InlineClear {
        rect: [0; 4],
        color,
        // The first one takes care of both.
        depth: depth.take(),
        stencil: stencil.take(),
    });
    Ok(clears.collect())
}

/// Without a list of what is in the pass, a clear is an operation of its own.
/// The color has eight bits then.
unsafe fn alone(
    cmd: vk::CommandBuffer,
    stream: &queue::Buffer,
    scope: &mut Scope,
    a: &vk::ClearAttachment,
    regions: &[vk::ClearRect],
) -> Result<bool> {
    if scope.vk.is_some()
        || a.aspect_mask != vk::ImageAspectFlags::COLOR
        || !scope.image()?.usage.contains(U::COLOR_ATTACHMENT)
    {
        return Ok(false);
    }
    let logical = unsafe { cmd.get()?.device.get()? };
    let render = logical.queue.backend.render.as_ref();
    // SAFETY: the render connection retains the root ABI table.
    if render.is_none_or(|r| unsafe { r.api.graphics_clear() }.is_none()) {
        return Err(UNSUPPORTED);
    }
    let area = scope.area;
    let samples = scope.samples.as_raw();
    for rect in regions {
        operation(a, rect, area, samples)?;
    }
    scope.flush_load(stream)?;
    for rect in regions {
        let clear = operation(a, rect, area, samples)?;
        stream
            .graphics(graphics::Recorded::attachment_clear(scope, clear)?)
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
            let clears = operations(inside, atts)?;
            for region in regions {
                let (rect, layers) = rectangle(region, area)?;
                for layer in layers {
                    for &clear in &clears {
                        inside
                            .clear_layer(layer, graphics::vk_fast::InlineClear { rect, ..clear })?;
                    }
                }
            }
            Ok(())
        });
    }
}
