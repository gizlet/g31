//! Mip-aware block and pixel transfers. Four-sample images store four equally
//! pitched planes. Resolve regions stay in texels and run as GPU jobs.
use super::*;
use g31_abi::GraphicsRegion;
use image::{Binding, Block, Parts};
use std::sync::Weak;
use vk::{
    BufferUsageFlags as B, ImageLayout as L, ImageUsageFlags as U, SampleCountFlags as Samples,
};

mod clear;
#[cfg(test)]
mod tests;

// Collect the parts independently so a many-region command never records
// duplicate layout assertions per row.
fn range(image: &Binding, r: vk::ImageSubresourceRange) -> Result<Parts> {
    let end = match r.level_count {
        vk::REMAINING_MIP_LEVELS => image.levels(),
        count => r.base_mip_level.checked_add(count).ok_or(INVALID)?,
    };
    let is_depth = image.format == vk::Format::D24_UNORM_S8_UINT;
    let aspect_ok = if image.vk_fast && image.format == vk::Format::D16_UNORM {
        r.aspect_mask == vk::ImageAspectFlags::DEPTH
    } else if is_depth && image.vk_fast {
        let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        !r.aspect_mask.is_empty() && ds.contains(r.aspect_mask)
    } else {
        r.aspect_mask == vk::ImageAspectFlags::COLOR
    };
    let layer_end = match r.layer_count {
        vk::REMAINING_ARRAY_LAYERS => image.array_layers,
        count => r.base_array_layer.checked_add(count).ok_or(INVALID)?,
    };
    if !aspect_ok
        || r.base_array_layer >= layer_end
        || layer_end > image.array_layers
        || r.base_mip_level >= end
        || end > image.levels()
    {
        return Err(INVALID);
    }
    Ok(image.parts_of(r.base_mip_level..end, r.base_array_layer..layer_end))
}

/// The image and the level that a region with one layer means.
fn planes(image: &Arc<Binding>, r: vk::ImageSubresourceLayers) -> Result<(Arc<Binding>, u32)> {
    image.plane(r.mip_level, r.base_array_layer)
}

/// The parts of a region. The caller has checked that the image has them.
fn layers(image: &Binding, r: vk::ImageSubresourceLayers) -> Parts {
    let layers = r.base_array_layer..r.base_array_layer + r.layer_count;
    image.parts_of(r.mip_level..r.mip_level + 1, layers)
}

fn usage(layout: L, vk_fast: bool) -> Result<U> {
    match layout {
        L::GENERAL | L::PRESENT_SRC_KHR => Ok(U::empty()),
        L::SHADER_READ_ONLY_OPTIMAL | L::READ_ONLY_OPTIMAL => Ok(U::SAMPLED),
        L::TRANSFER_SRC_OPTIMAL => Ok(U::TRANSFER_SRC),
        L::TRANSFER_DST_OPTIMAL => Ok(U::TRANSFER_DST),
        L::COLOR_ATTACHMENT_OPTIMAL | L::ATTACHMENT_OPTIMAL => Ok(U::COLOR_ATTACHMENT),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_READ_ONLY_OPTIMAL if vk_fast => {
            Ok(U::DEPTH_STENCIL_ATTACHMENT)
        }
        _ => Err(UNSUPPORTED),
    }
}
pub(super) unsafe fn transition(
    stream: &queue::Buffer,
    device: vk::Device,
    handle: vk::Image,
    r: vk::ImageSubresourceRange,
    old: L,
    new: L,
    sync2: bool,
) -> Result {
    let barrier = unsafe { validate_transition(device, handle, r, old, new, sync2)? };
    for part in barrier.parts.iter() {
        stream
            .image_layout_at(&barrier.image, part, barrier.before, barrier.after)
            .map_err(error)?;
    }
    Ok(())
}

pub(super) struct Transition {
    pub(super) image: Arc<Binding>,
    pub(super) parts: Parts,
    pub(super) before: Option<L>,
    pub(super) after: Option<L>,
}

pub(super) unsafe fn validate_transition(
    device: vk::Device,
    handle: vk::Image,
    r: vk::ImageSubresourceRange,
    old: L,
    new: L,
    sync2: bool,
) -> Result<Transition> {
    let image = unsafe { handle.get()? };
    let vk_fast = unsafe { device.get()? }.vk_fast;
    if !sync2
        && [old, new]
            .iter()
            .any(|&l| matches!(l, L::ATTACHMENT_OPTIMAL | L::READ_ONLY_OPTIMAL))
    {
        return Err(UNSUPPORTED);
    }
    // With synchronization2, equal layout values express a pure memory
    // dependency. In particular, UNDEFINED -> UNDEFINED discards nothing.
    let (mut flags, before, after) = if sync2 && old == new {
        (U::empty(), None, None)
    } else {
        // Synchronization2's generic attachment layout follows the selected
        // aspect. The binding and range checks below still verify its format.
        let required = |layout| {
            if vk_fast
                && layout == L::ATTACHMENT_OPTIMAL
                && r.aspect_mask
                    .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            {
                Ok(U::DEPTH_STENCIL_ATTACHMENT)
            } else {
                usage(layout, vk_fast)
            }
        };
        let mut flags = required(new)?;
        if !matches!(old, L::UNDEFINED | L::PREINITIALIZED) {
            flags |= required(old)?;
        }
        (flags, (old != L::UNDEFINED).then_some(old), Some(new))
    };
    // Shader-read layouts permit either sampled images or input attachments.
    if flags.contains(U::SAMPLED)
        && image
            .binding(device, U::empty())?
            .usage
            .contains(U::INPUT_ATTACHMENT)
    {
        flags &= !U::SAMPLED;
    }
    let image = image.binding(device, flags)?;
    Ok(Transition {
        parts: range(image, r)?,
        image: image.clone(),
        before,
        after,
    })
}

fn require(d: vk::Device, im: &image::Image, layout: L, access: U) -> Result<&Arc<Binding>> {
    let vk_fast = unsafe { d.get()? }.vk_fast;
    if layout != L::GENERAL && usage(layout, vk_fast)? != access {
        return Err(INVALID);
    }
    im.binding(d, access)
}

fn expect_layout(
    stream: &queue::Buffer,
    binding: &Arc<Binding>,
    parts: Parts,
    layout: L,
) -> Result {
    for part in parts.iter() {
        stream
            .image_layout_at(binding, part, Some(layout), None)
            .map_err(error)?;
    }
    Ok(())
}

type Spans = Vec<(u64, u64, u64)>;
#[derive(Clone, Copy)]
struct Plane {
    start: u64,
    pitch: u64,
}

impl Plane {
    fn sample(self, image: &Binding, index: u32) -> Self {
        // Image creation checked the padded span of every sample. Use
        // the complete source/destination heights, not the copy extent.
        Self {
            start: self.start + u64::from(index) * u64::from(image.size[1]) * image.stride,
            ..self
        }
    }
    fn image(
        i: &Binding,
        layers: vk::ImageSubresourceLayers,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
    ) -> Result<Self> {
        let aspect_ok = if i.vk_fast && i.format == vk::Format::D16_UNORM {
            layers.aspect_mask == vk::ImageAspectFlags::DEPTH
        } else if i.vk_fast && i.format == vk::Format::D24_UNORM_S8_UINT {
            let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            !layers.aspect_mask.is_empty() && ds.contains(layers.aspect_mask)
        } else {
            layers.aspect_mask == vk::ImageAspectFlags::COLOR
        };
        if !aspect_ok
            || layers.base_array_layer >= i.array_layers
            || layers.layer_count != 1
            || offset.z != 0
            || extent.depth != 1
            || extent.width == 0
            || extent.height == 0
        {
            return Err(INVALID);
        }
        let level = i.level(layers.mip_level)?;
        let block = if i.vk_fast {
            Block::of_vk(i.format)?
        } else {
            Block::of(i.format)?
        };
        let axis = |start: i32, length: u32, limit: u32, unit: u32| -> Result<u64> {
            let start = u32::try_from(start).map_err(|_| INVALID)?;
            let end = start.checked_add(length).ok_or(INVALID)?;
            if !start.is_multiple_of(unit)
                || end > limit
                || end != limit && !length.is_multiple_of(unit)
            {
                return Err(INVALID);
            }
            Ok(u64::from(start / unit))
        };
        let x = axis(offset.x, extent.width, level.size[0], block.width)?;
        let y = axis(offset.y, extent.height, level.size[1], block.height)?;
        let layer = u64::from(layers.base_array_layer) * i.layer_stride;
        let start = i.backing.offset + layer + level.offset;
        Ok(Self {
            start: start + y * level.stride + x * block.bytes,
            pitch: level.stride,
        })
    }
    fn buffer(base: u64, size: u64, r: &vk::BufferImageCopy, block: Block) -> Result<Self> {
        let e = r.image_extent;
        let row = if r.buffer_row_length == 0 {
            e.width
        } else {
            r.buffer_row_length
        };
        if row < e.width
            || !r.buffer_row_length.is_multiple_of(block.width)
            || !r.buffer_image_height.is_multiple_of(block.height)
            || (r.buffer_image_height != 0 && r.buffer_image_height < e.height)
            || !r.buffer_offset.is_multiple_of(block.bytes)
            || e.height == 0
            || e.width == 0
        {
            return Err(INVALID);
        }
        let pitch = block.row_bytes(row);
        // VUID-...-bufferRowLength-09108 also applies to a single row,
        // where the last addressed byte alone cannot detect a bad pitch.
        if pitch > i32::MAX as u64 {
            return Err(INVALID);
        }
        // Include all layers or Z slices. Only the last active row is
        // required in the final slice. The padding may be absent there.
        let slices = u64::from(r.image_subresource.layer_count)
            .checked_mul(u64::from(e.depth))
            .and_then(|v| v.checked_sub(1))
            .ok_or(INVALID)?;
        let image_rows = r.buffer_image_height.max(e.height).div_ceil(block.height);
        let last = slices
            .checked_mul(u64::from(image_rows))
            .and_then(|n| n.checked_add(u64::from(e.height.div_ceil(block.height) - 1)))
            .and_then(|n| n.checked_mul(pitch))
            .and_then(|n| n.checked_add(block.row_bytes(e.width)))
            .and_then(|n| n.checked_add(r.buffer_offset))
            .ok_or(INVALID)?;
        if last > size {
            return Err(INVALID);
        }
        Ok(Self {
            start: base + r.buffer_offset,
            pitch,
        })
    }
    fn rows(self, dst: Self, e: vk::Extent3D, block: Block, list: &mut Spans) -> Result {
        let width = block.row_bytes(e.width);
        let height = e.height.div_ceil(block.height) as usize;
        let (count, len) = if self.pitch == width && dst.pitch == width {
            (1, width * height as u64)
        } else {
            (height, width)
        };
        if count > queue::MAX_OPS - list.len() {
            return Err(OOM);
        }
        list.try_reserve(count).map_err(|_| OOM)?;
        for y in 0..count as u64 {
            list.push((self.start + y * self.pitch, dst.start + y * dst.pitch, len));
        }
        Ok(())
    }
}

unsafe fn buffer_copy<const UPLOAD: bool>(
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    img: vk::Image,
    layout: L,
    regions: impl ExactSizeIterator<Item = Result<vk::BufferImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let d = cmd.get()?.device;
            let i = require(
                d,
                img.get()?,
                layout,
                if UPLOAD {
                    U::TRANSFER_DST
                } else {
                    U::TRANSFER_SRC
                },
            )?;
            if i.samples != Samples::TYPE_1 {
                return Err(INVALID);
            }
            let buffer = b.get()?;
            let binding = buffer.backing(
                d,
                if UPLOAD {
                    B::TRANSFER_SRC
                } else {
                    B::TRANSFER_DST
                },
            )?;
            let block = if i.vk_fast {
                Block::of_vk(i.format)?
            } else {
                Block::of(i.format)?
            };
            if i.vk_fast && block.width == 1 && block.height == 1 {
                let mut parts = Parts::default();
                let mut ops = Vec::with_capacity(regions.len());
                for r in regions {
                    let r = r?;
                    let sub = r.image_subresource;
                    let (aspect_ok, buf_block, copy_bpp) = if i.format == vk::Format::D16_UNORM {
                        (
                            sub.aspect_mask == vk::ImageAspectFlags::DEPTH,
                            block,
                            block.bytes as u32,
                        )
                    } else if i.format == vk::Format::D24_UNORM_S8_UINT {
                        if UPLOAD {
                            // Packed D24S8 uploads need an aspect-preserving read-modify-write.
                            return Err(UNSUPPORTED);
                        }
                        if sub.aspect_mask == vk::ImageAspectFlags::DEPTH {
                            (true, block, 4u32)
                        } else if sub.aspect_mask == vk::ImageAspectFlags::STENCIL {
                            (
                                true,
                                Block {
                                    width: 1,
                                    height: 1,
                                    bytes: 1,
                                },
                                1u32,
                            )
                        } else {
                            (false, block, 4u32)
                        }
                    } else {
                        (
                            sub.aspect_mask == vk::ImageAspectFlags::COLOR,
                            block,
                            block.bytes as u32,
                        )
                    };
                    if !aspect_ok
                        || sub.layer_count == 0
                        || sub
                            .base_array_layer
                            .checked_add(sub.layer_count)
                            .is_none_or(|e| e > i.array_layers)
                        || r.image_extent.depth == 0
                        || u32::try_from(r.image_offset.z)
                            .ok()
                            .and_then(|z| z.checked_add(r.image_extent.depth))
                            .is_none_or(|end| end > i.volume_depth.unwrap_or(1))
                        || r.image_extent.width == 0
                        || r.image_extent.height == 0
                    {
                        return Err(INVALID);
                    }
                    let level = i.level(sub.mip_level)?;
                    let buf = Plane::buffer(binding.offset, buffer.size, &r, buf_block)?;
                    let x = u32::try_from(r.image_offset.x).map_err(|_| INVALID)?;
                    let y = u32::try_from(r.image_offset.y).map_err(|_| INVALID)?;
                    if x.checked_add(r.image_extent.width)
                        .is_none_or(|e| e > level.size[0])
                        || y.checked_add(r.image_extent.height)
                            .is_none_or(|e| e > level.size[1])
                    {
                        return Err(INVALID);
                    }
                    let img_h = if r.buffer_image_height == 0 {
                        r.image_extent.height
                    } else {
                        r.buffer_image_height
                    };
                    let buf_layer_bytes = buf.pitch * u64::from(img_h);
                    let (first, count) = if i.volume_depth.is_some() {
                        (r.image_offset.z as u32, r.image_extent.depth)
                    } else {
                        (sub.base_array_layer, sub.layer_count)
                    };
                    if ops.len().saturating_add(count as usize) > queue::MAX_OPS {
                        return Err(INVALID);
                    }
                    parts.add(layers(i, sub));
                    for li in 0..count {
                        ops.push(graphics::vk_fast::RecordedCopy {
                            upload: UPLOAD,
                            bpp: copy_bpp,
                            buffer: Arc::downgrade(binding),
                            buffer_offset: buf.start + u64::from(li) * buf_layer_bytes,
                            buffer_row_pitch: buf.pitch as u32,
                            image: Arc::downgrade(i),
                            image_offset: i.backing.offset
                                + level.offset
                                + u64::from(first + li) * i.layer_stride,
                            image_row_pitch: level.stride as u32,
                            image_size: level.size,
                            x,
                            y,
                            width: r.image_extent.width,
                            height: r.image_extent.height,
                            format: i.format.as_raw() as u32,
                        });
                    }
                }
                expect_layout(stream, i, parts, layout)?;
                for op in ops {
                    stream.vk_copy(op).map_err(error)?;
                }
                return Ok(());
            }
            let mut list = Vec::new();
            let mut parts = Parts::default();
            for r in regions {
                let r = r?;
                let image = Plane::image(i, r.image_subresource, r.image_offset, r.image_extent)?;
                let buf = Plane::buffer(binding.offset, buffer.size, &r, block)?;
                parts.add(layers(i, r.image_subresource));
                let (src, dst) = if UPLOAD { (buf, image) } else { (image, buf) };
                src.rows(dst, r.image_extent, block, &mut list)?;
            }
            let (src, dst) = if UPLOAD {
                (binding, &i.backing)
            } else {
                (&i.backing, binding)
            };
            expect_layout(stream, i, parts, layout)?;
            transfer::copy_spans(stream, src, dst, list, UPLOAD.then_some(i))
        })
    }
}

// Sweep the half-open destination rectangles. A source may be read more
// than once, but no two writes may address the same texel in one command.
// End events sort before start events at a shared edge.
fn disjoint(regions: &[(u32, GraphicsRegion)]) -> Result {
    if regions.len() < 2 {
        return Ok(());
    }
    let mut edges = Vec::new();
    edges
        .try_reserve_exact(2 * regions.len())
        .map_err(|_| OOM)?;
    for &(mip, r) in regions {
        let [x, y] = r.dst;
        let [w, h] = r.extent;
        // Plane::image validated both endpoints before this step.
        edges.push((mip, y, true, x, x + w));
        edges.push((mip, y + h, false, x, x + w));
    }
    edges.sort_unstable();
    let mut active = std::collections::BTreeMap::new();
    for (_, _, start, left, right) in edges {
        if start {
            if active
                .range(..right)
                .next_back()
                .is_some_and(|(_, &x)| x > left)
            {
                return Err(INVALID);
            }
            active.insert(left, right);
        } else {
            active.remove(&left);
        }
    }
    Ok(())
}

/// The regions of a copy, with one layer each.
fn each_layer(
    regions: impl ExactSizeIterator<Item = Result<vk::ImageCopy>>,
) -> Result<Vec<vk::ImageCopy>> {
    let mut all = Vec::new();
    for r in regions {
        let r = r?;
        let count = r.src_subresource.layer_count;
        if count == 0
            || count != r.dst_subresource.layer_count
            || count as usize > queue::MAX_OPS - all.len()
        {
            return Err(INVALID);
        }
        all.try_reserve(count as usize).map_err(|_| OOM)?;
        for layer in 0..count {
            let one = |sub: vk::ImageSubresourceLayers| -> Result<_> {
                let layer = sub.base_array_layer.checked_add(layer).ok_or(INVALID)?;
                Ok(sub.base_array_layer(layer).layer_count(1))
            };
            all.push(vk::ImageCopy {
                src_subresource: one(r.src_subresource)?,
                dst_subresource: one(r.dst_subresource)?,
                ..r
            });
        }
    }
    Ok(all)
}

unsafe fn image_copy<const RESOLVE: bool>(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    old: L,
    b: vk::Image,
    new: L,
    regions: impl ExactSizeIterator<Item = Result<vk::ImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let regions = each_layer(regions)?;
            let d = cmd.get()?.device;
            let a = require(d, a.get()?, old, U::TRANSFER_SRC)?;
            let b = require(d, b.get()?, new, U::TRANSFER_DST)?;
            if !RESOLVE && a.samples != b.samples {
                return Err(INVALID);
            }
            let from = if a.vk_fast {
                Block::of_vk(a.format)?
            } else {
                Block::of(a.format)?
            };
            let to = if b.vk_fast {
                Block::of_vk(b.format)?
            } else {
                Block::of(b.format)?
            };
            // VUID 01548 requires size compatibility. VUID 09247 also
            // requires matching compressed block extents. All uncompressed
            // formats in this driver are 4-byte texels, compressed blocks
            // are 8 or 16 bytes, so no mixed pair is size-compatible.
            if from != to {
                return Err(INVALID);
            }
            let block = from;
            let use_afbc_blit = !RESOLVE
                && (a.afbc || b.afbc || (a.vk_fast && b.vk_fast && a.format == b.format))
                && a.samples == Samples::TYPE_1
                && matches!(
                    a.format,
                    vk::Format::R8G8B8A8_UNORM
                        | vk::Format::B8G8R8A8_UNORM
                        | vk::Format::A8B8G8R8_UNORM_PACK32
                )
                && matches!(
                    b.format,
                    vk::Format::R8G8B8A8_UNORM
                        | vk::Format::B8G8R8A8_UNORM
                        | vk::Format::A8B8G8R8_UNORM_PACK32
                );
            if !RESOLVE && use_afbc_blit && regions.len() == 1 {
                let r = regions[0];
                let _src = Plane::image(a, r.src_subresource, r.src_offset, r.extent)?;
                let (src, src_mip) = planes(a, r.src_subresource)?;
                let (dst, dst_mip) = planes(b, r.dst_subresource)?;
                let extent = r.extent;
                let _dst = Plane::image(b, r.dst_subresource, r.dst_offset, extent)?;
                let read = layers(a, r.src_subresource);
                let mut written = layers(b, r.dst_subresource);
                if Arc::ptr_eq(a, b) && read.meets(written) {
                    if old != L::GENERAL || new != L::GENERAL {
                        return Err(INVALID);
                    }
                    written.remove(read);
                }
                expect_layout(stream, a, read, old)?;
                expect_layout(stream, b, written, new)?;
                let srect = [
                    r.src_offset.x,
                    r.src_offset.y,
                    r.src_offset.x + extent.width as i32,
                    r.src_offset.y + extent.height as i32,
                ];
                let drect = [
                    r.dst_offset.x,
                    r.dst_offset.y,
                    r.dst_offset.x + extent.width as i32,
                    r.dst_offset.y + extent.height as i32,
                ];
                return stream
                    .vk_blit(graphics::vk_fast::RecordedBlit {
                        src: Arc::downgrade(&src),
                        src_mip,
                        src_layout: old,
                        dst: Arc::downgrade(&dst),
                        dst_mip,
                        src_rect: srect,
                        dst_rect: drect,
                        extra_rects: Vec::new(),
                        filter: 0,
                    })
                    .map_err(error);
            }
            let mut read = Parts::default();
            let mut written = Parts::default();
            let mut list = Vec::new();
            let mut rects = Vec::new();
            let mut places = Vec::new();
            rects.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            places.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            for region in regions {
                let r = region;
                let src = Plane::image(a, r.src_subresource, r.src_offset, r.extent)?;
                let extent = r.extent;
                let dst = Plane::image(b, r.dst_subresource, r.dst_offset, extent)?;
                let from = planes(a, r.src_subresource)?;
                let to = planes(b, r.dst_subresource)?;
                read.add(layers(a, r.src_subresource));
                written.add(layers(b, r.dst_subresource));
                let region = GraphicsRegion {
                    src: [r.src_offset.x as u32, r.src_offset.y as u32],
                    dst: [r.dst_offset.x as u32, r.dst_offset.y as u32],
                    extent: [extent.width, extent.height],
                };
                if RESOLVE && !graphics::resolve_fits_mip(a, &to.0, Some(region), to.1) {
                    return Err(INVALID);
                }
                let sub = r.dst_subresource;
                rects.push((b.part(sub.mip_level, sub.base_array_layer), region));
                places.push((from, to));
                if !RESOLVE && !use_afbc_blit {
                    for sample in 0..a.samples.as_raw() {
                        src.sample(a, sample).rows(
                            dst.sample(b, sample),
                            r.extent,
                            block,
                            &mut list,
                        )?;
                    }
                }
            }
            disjoint(&rects)?;
            if Arc::ptr_eq(a, b) && read.meets(written) {
                if old != L::GENERAL || new != L::GENERAL {
                    return Err(INVALID);
                }
                written.remove(read);
            }
            expect_layout(stream, a, read, old)?;
            expect_layout(stream, b, written, new)?;
            if RESOLVE {
                for ((_, r), (_, (dst, mip))) in rects.into_iter().zip(places) {
                    stream
                        .graphics(graphics::Recorded::explicit_resolve_mip(a, &dst, r, mip))
                        .map_err(error)?;
                }
                Ok(())
            } else if use_afbc_blit {
                let mut batch: Option<graphics::vk_fast::RecordedBlit> = None;
                for ((_, r), ((src, src_mip), (dst, dst_mip))) in rects.into_iter().zip(places) {
                    let srect = [
                        r.src[0] as i32,
                        r.src[1] as i32,
                        (r.src[0] + r.extent[0]) as i32,
                        (r.src[1] + r.extent[1]) as i32,
                    ];
                    let drect = [
                        r.dst[0] as i32,
                        r.dst[1] as i32,
                        (r.dst[0] + r.extent[0]) as i32,
                        (r.dst[1] + r.extent[1]) as i32,
                    ];
                    let same = |a: &Weak<Binding>, b| std::ptr::eq(a.as_ptr(), Arc::as_ptr(b));
                    if let Some(cur) = batch.as_mut()
                        && cur.src_mip == src_mip
                        && cur.dst_mip == dst_mip
                        && same(&cur.src, &src)
                        && same(&cur.dst, &dst)
                    {
                        cur.extra_rects.push(g31_abi::vk::BlitRect {
                            src_rect: srect,
                            dst_rect: drect,
                        });
                        continue;
                    }
                    if let Some(prev) = batch.take() {
                        stream.vk_blit(prev).map_err(error)?;
                    }
                    batch = Some(graphics::vk_fast::RecordedBlit {
                        src: Arc::downgrade(&src),
                        src_mip,
                        src_layout: old,
                        dst: Arc::downgrade(&dst),
                        dst_mip,
                        src_rect: srect,
                        dst_rect: drect,
                        extra_rects: Vec::new(),
                        filter: 0,
                    });
                }
                if let Some(prev) = batch {
                    stream.vk_blit(prev).map_err(error)?;
                }
                Ok(())
            } else {
                transfer::copy_spans(stream, &a.backing, &b.backing, list, Some(b))
            }
        })
    }
}

unsafe fn input<'a, T>(cmd: vk::CommandBuffer, p: *const T, n: u32) -> Option<&'a [T]> {
    if n as usize <= queue::MAX_OPS
        && let Ok(data) = unsafe { items(p, n) }
    {
        return Some(data);
    }
    unsafe { command::record_op(cmd, |_, _| Err(INVALID)) };
    None
}
unsafe extern "system" fn upload(
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    i: vk::Image,
    l: L,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<true>(cmd, b, i, l, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn download(
    cmd: vk::CommandBuffer,
    i: vk::Image,
    l: L,
    b: vk::Buffer,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<false>(cmd, b, i, l, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn copy(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    old: L,
    b: vk::Image,
    new: L,
    n: u32,
    p: *const vk::ImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            image_copy::<false>(cmd, a, old, b, new, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn resolve(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    old: L,
    b: vk::Image,
    new: L,
    n: u32,
    p: *const vk::ImageResolve,
) {
    // SAFETY: only owned coordinates and subresource values escape the call.
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            image_copy::<true>(
                cmd,
                a,
                old,
                b,
                new,
                data.iter().map(|r| {
                    Ok(vk::ImageCopy {
                        src_subresource: r.src_subresource,
                        src_offset: r.src_offset,
                        dst_subresource: r.dst_subresource,
                        dst_offset: r.dst_offset,
                        extent: r.extent,
                    })
                }),
            );
        }
    }
}
fn row(r: &vk::BufferImageCopy2<'_>) -> Result<vk::BufferImageCopy> {
    if r.s_type != vk::StructureType::BUFFER_IMAGE_COPY_2 || !r.p_next.is_null() {
        return Err(INVALID);
    }
    Ok(vk::BufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: r.image_subresource,
        image_offset: r.image_offset,
        image_extent: r.image_extent,
    })
}
fn rect(r: &vk::ImageCopy2<'_>) -> Result<vk::ImageCopy> {
    if r.s_type != vk::StructureType::IMAGE_COPY_2 || !r.p_next.is_null() {
        return Err(INVALID);
    }
    Ok(vk::ImageCopy {
        src_subresource: r.src_subresource,
        src_offset: r.src_offset,
        dst_subresource: r.dst_subresource,
        dst_offset: r.dst_offset,
        extent: r.extent,
    })
}
macro_rules! info {
    ($cmd:expr,$p:expr,$kind:ident) => {{
        let Some(record) = input($cmd, $p, 1) else {
            return;
        };
        let info = &record[0];
        if info.s_type != vk::StructureType::$kind || !info.p_next.is_null() {
            return command::record_op($cmd, |_, _| Err(INVALID));
        }
        let Some(data) = input($cmd, info.p_regions, info.region_count) else {
            return;
        };
        (info, data)
    }};
}
unsafe extern "system" fn upload2(
    cmd: vk::CommandBuffer,
    p: *const vk::CopyBufferToImageInfo2<'_>,
) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_BUFFER_TO_IMAGE_INFO_2);
        buffer_copy::<true>(
            cmd,
            i.src_buffer,
            i.dst_image,
            i.dst_image_layout,
            data.iter().map(row),
        )
    }
}
unsafe extern "system" fn download2(
    cmd: vk::CommandBuffer,
    p: *const vk::CopyImageToBufferInfo2<'_>,
) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_TO_BUFFER_INFO_2);
        buffer_copy::<false>(
            cmd,
            i.dst_buffer,
            i.src_image,
            i.src_image_layout,
            data.iter().map(row),
        )
    }
}
unsafe extern "system" fn copy2(cmd: vk::CommandBuffer, p: *const vk::CopyImageInfo2<'_>) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_INFO_2);
        image_copy::<false>(
            cmd,
            i.src_image,
            i.src_image_layout,
            i.dst_image,
            i.dst_image_layout,
            data.iter().map(rect),
        )
    }
}
unsafe extern "system" fn resolve2(cmd: vk::CommandBuffer, p: *const vk::ResolveImageInfo2<'_>) {
    // SAFETY: validate the typed outer record and every region before
    // emitting any operation from this call, including layout assertions.
    unsafe {
        let (i, data) = info!(cmd, p, RESOLVE_IMAGE_INFO_2);
        image_copy::<true>(
            cmd,
            i.src_image,
            i.src_image_layout,
            i.dst_image,
            i.dst_image_layout,
            data.iter().map(|r| {
                if r.s_type != vk::StructureType::IMAGE_RESOLVE_2 || !r.p_next.is_null() {
                    return Err(INVALID);
                }
                Ok(vk::ImageCopy {
                    src_subresource: r.src_subresource,
                    src_offset: r.src_offset,
                    dst_subresource: r.dst_subresource,
                    dst_offset: r.dst_offset,
                    extent: r.extent,
                })
            }),
        );
    }
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCmdClearColorImage" => entry!(clear::color, vk::PFN_vkCmdClearColorImage),
        b"vkCmdClearDepthStencilImage" => {
            entry!(clear::depth_stencil, vk::PFN_vkCmdClearDepthStencilImage)
        }
        b"vkCmdCopyBufferToImage" => entry!(upload, vk::PFN_vkCmdCopyBufferToImage),
        b"vkCmdCopyImageToBuffer" => entry!(download, vk::PFN_vkCmdCopyImageToBuffer),
        b"vkCmdCopyImage" => entry!(copy, vk::PFN_vkCmdCopyImage),
        b"vkCmdCopyBufferToImage2" => entry!(upload2, vk::PFN_vkCmdCopyBufferToImage2),
        b"vkCmdCopyImageToBuffer2" => entry!(download2, vk::PFN_vkCmdCopyImageToBuffer2),
        b"vkCmdCopyImage2" => entry!(copy2, vk::PFN_vkCmdCopyImage2),
        b"vkCmdResolveImage" => entry!(resolve, vk::PFN_vkCmdResolveImage),
        b"vkCmdResolveImage2" => entry!(resolve2, vk::PFN_vkCmdResolveImage2),
        _ => None,
    }
}
