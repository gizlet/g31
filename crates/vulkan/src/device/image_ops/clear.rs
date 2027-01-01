//! Clears of images outside of passes. The GPU does it with a pass that has no
//! draws if it can. That does not wait for the commands before, and such an
//! image can be compressed. Other images get their texels like a buffer.
use super::*;
use crate::device::graphics::vk_fast::{ClearTo, RecordedClear};
use image::pack::{encoded, texels};

/// Eight bits for each channel, in the order of their names.
fn unorm8(format: vk::Format, v: [f32; 4]) -> [u8; 4] {
    let mut c = v.map(|x| x.clamp(0., 1.));
    if matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
    ) {
        for c in &mut c[..3] {
            *c = encoded(*c);
        }
    }
    c.map(|x| (x * 255.).round_ties_even() as u8)
}

/// A format of the same texels that a pass clears to exactly these bytes.
fn drawn_as(image: &Binding) -> Option<vk::Format> {
    use vk::Format as F;
    if !image.vk_fast
        || image.samples != vk::SampleCountFlags::TYPE_1
        || image.volume_depth.is_some()
    {
        return None;
    }
    match image.format {
        F::R8_UNORM
        | F::R8G8_UNORM
        | F::R5G6B5_UNORM_PACK16
        | F::R8G8B8A8_UNORM
        | F::B8G8R8A8_UNORM
        | F::A8B8G8R8_UNORM_PACK32 => Some(image.format),
        // The bytes are encoded already.
        F::R8G8B8A8_SRGB => Some(F::R8G8B8A8_UNORM),
        F::B8G8R8A8_SRGB => Some(F::B8G8R8A8_UNORM),
        _ => None,
    }
}

/// The levels and layers of a range.
fn parts(
    image: &Binding,
    r: vk::ImageSubresourceRange,
) -> Result<impl Iterator<Item = (u32, u32)>> {
    let (levels, layers) = range(image, r)?;
    Ok(layers.flat_map(move |layer| levels.clone().map(move |level| (level, layer))))
}

pub(super) unsafe extern "system" fn color(
    cmd: vk::CommandBuffer,
    image: vk::Image,
    _layout: L,
    value: *const vk::ClearColorValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let dst = image.get()?.binding(cmd.get()?.device, U::TRANSFER_DST)?;
            let ranges = items(ranges, n)?;
            let value = items(value, 1)?[0];
            // VkCmdClearColorImage does not accept a compressed format.
            let (texels, bpp) = texels(dst.format, value).ok_or(UNSUPPORTED)?;
            for r in ranges {
                for (mip, layer) in parts(dst, *r)? {
                    if let Some(format) = drawn_as(dst) {
                        let color = unorm8(dst.format, value.float32);
                        let color = color.map(|v| (f32::from(v) / 255.).to_bits());
                        let to = ClearTo::Color(format, color);
                        let clear = RecordedClear::new(dst, dst.level(mip)?, layer, to);
                        stream.vk_clear(clear).map_err(error)?;
                    } else {
                        fill_level(stream, dst, mip, layer, texels, bpp)?;
                    }
                }
            }
            Ok(())
        })
    }
}

fn fill_level(
    stream: &queue::Buffer,
    dst: &Arc<Binding>,
    mip: u32,
    layer: u32,
    texels: [u8; 16],
    bpp: u64,
) -> Result {
    let level = dst.level(mip)?;
    let bytes = bpp * u64::from(level.size[0]);
    let rows = u64::from(level.size[1]) * u64::from(dst.samples.as_raw()) * u64::from(level.depth);
    let offset = dst.backing.offset + dst.offset_of(level, layer);
    if bytes == level.stride && (bytes * rows).is_multiple_of(4) {
        transfer::fill_span(
            stream,
            &dst.backing,
            offset,
            bytes * rows,
            texels,
            Some(dst),
        )
    } else if bytes.is_multiple_of(4) {
        if rows >= queue::MAX_OPS as u64 {
            return Err(OOM);
        }
        for y in 0..rows {
            transfer::fill_span(
                stream,
                &dst.backing,
                offset + y * level.stride,
                bytes,
                texels,
                (y + 1 == rows).then_some(dst),
            )?;
        }
        Ok(())
    } else {
        // Rows that are no multiple of four bytes are filled with their padding.
        let bytes = level.stride * rows;
        transfer::fill_span(stream, &dst.backing, offset, bytes, texels, Some(dst))
    }
}

pub(super) unsafe extern "system" fn depth_stencil(
    cmd: vk::CommandBuffer,
    image: vk::Image,
    _layout: L,
    value: *const vk::ClearDepthStencilValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let dst = image.get()?.binding(cmd.get()?.device, U::TRANSFER_DST)?;
            let value = items(value, 1)?[0];
            let drawn = dst.format == vk::Format::D16_UNORM || image::packs_depth(dst.format);
            if !drawn || !(0.0..=1.0).contains(&value.depth) {
                return Err(INVALID);
            }
            // The driver has no such images with more samples.
            if !dst.vk_fast || dst.samples != vk::SampleCountFlags::TYPE_1 {
                return Err(UNSUPPORTED);
            }
            let ranges = items(ranges, n)?;
            for r in ranges {
                let has = |aspect| r.aspect_mask.contains(aspect);
                let to = ClearTo::Depth {
                    depth: has(vk::ImageAspectFlags::DEPTH).then_some(value.depth),
                    stencil: has(vk::ImageAspectFlags::STENCIL).then_some(value.stencil as u8),
                };
                for (mip, layer) in parts(dst, *r)? {
                    let clear = RecordedClear::new(dst, dst.level(mip)?, layer, to);
                    stream.vk_clear(clear).map_err(error)?;
                }
            }
            Ok(())
        })
    }
}
