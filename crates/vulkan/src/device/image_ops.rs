//! Mip-aware block and pixel transfers. Four-sample images store four equally
//! pitched planes. Resolve regions stay in texels and run as GPU jobs.
use super::*;
use g31_abi::GraphicsRegion;
use image::{Binding, Block};
use std::{ops::Range, sync::Weak};
use vk::{
    BufferUsageFlags as B, ImageLayout as L, ImageUsageFlags as U, SampleCountFlags as Samples,
};

mod clear;
#[cfg(test)]
mod tests;

/// Whether the image has all of these aspects.
fn known_aspects(image: &Binding, wanted: vk::ImageAspectFlags) -> bool {
    let all = match image.vk_fast {
        true => image::aspects(image.format),
        false => vk::ImageAspectFlags::COLOR,
    };
    !wanted.is_empty() && all.contains(wanted)
}

/// The levels and the layers of a range.
fn range(image: &Binding, r: vk::ImageSubresourceRange) -> Result<(Range<u32>, Range<u32>)> {
    let end = match r.level_count {
        vk::REMAINING_MIP_LEVELS => image.levels(),
        count => r.base_mip_level.checked_add(count).ok_or(INVALID)?,
    };
    let aspect_ok = known_aspects(image, r.aspect_mask);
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
    Ok((r.base_mip_level..end, r.base_array_layer..layer_end))
}

/// The image and the level that a region with one layer means.
fn planes(image: &Arc<Binding>, r: vk::ImageSubresourceLayers) -> Result<(Arc<Binding>, u32)> {
    image.plane(r.mip_level, r.base_array_layer)
}

type Spans = Vec<(u64, u64, u64)>;
#[derive(Clone, Copy)]
struct Plane {
    start: u64,
    pitch: u64,
}

fn block(image: &Binding) -> Result<Block> {
    match image.vk_fast {
        true => Block::of_vk(image.format),
        false => Block::of(image.format),
    }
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
    /// So many blocks from a place in a layer.
    fn image(
        i: &Binding,
        layers: vk::ImageSubresourceLayers,
        offset: vk::Offset3D,
        [width, height]: [u32; 2],
    ) -> Result<Self> {
        let level = i.level(layers.mip_level)?;
        if !known_aspects(i, layers.aspect_mask)
            || layers.base_array_layer >= i.layers_at(level)
            || layers.layer_count != 1
            || offset.z != 0
            || width == 0
            || height == 0
        {
            return Err(INVALID);
        }
        let block = block(i)?;
        // The last block of a row or column can have texels behind the edge.
        let axis = |start: i32, count: u32, limit: u32, unit: u32| -> Result<u64> {
            let start = u32::try_from(start).map_err(|_| INVALID)?;
            let first = start / unit;
            let end = first.checked_add(count).ok_or(INVALID)?;
            if !start.is_multiple_of(unit) || end > limit.div_ceil(unit) {
                return Err(INVALID);
            }
            Ok(u64::from(first))
        };
        let x = axis(offset.x, width, level.size[0], block.width)?;
        let y = axis(offset.y, height, level.size[1], block.height)?;
        let start = i.backing.offset + i.offset_of(level, layers.base_array_layer);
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
    /// Copies so many blocks.
    fn rows(self, dst: Self, [w, h]: [u32; 2], bytes: u64, list: &mut Spans) -> Result {
        let width = u64::from(w) * bytes;
        let height = h as usize;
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

/// The first block and the number of blocks that have some texels of a row or a column.
fn blocks(start: i32, texels: u32, size: u32, unit: u32) -> Result<[u32; 2]> {
    let start = u32::try_from(start).map_err(|_| INVALID)?;
    let [first, count] = [start / unit, texels.div_ceil(unit)];
    // The last block can have texels behind the edge.
    let end = first.checked_add(count).ok_or(INVALID)?;
    if count == 0 || !start.is_multiple_of(unit) || end > size.div_ceil(unit) {
        return Err(INVALID);
    }
    Ok([first, count])
}

unsafe fn buffer_copy<const UPLOAD: bool>(
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    img: vk::Image,
    regions: impl ExactSizeIterator<Item = Result<vk::BufferImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let d = cmd.get()?.device;
            let i = img.get()?.binding(
                d,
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
            let block = block(i)?;
            if i.vk_fast {
                let mut ops = Vec::with_capacity(regions.len());
                for r in regions {
                    let r = r?;
                    let sub = r.image_subresource;
                    let (aspect_ok, buf_block, copy_bpp) =
                        if i.format == vk::Format::D24_UNORM_S8_UINT {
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
                                sub.aspect_mask == image::aspects(i.format),
                                block,
                                block.bytes as u32,
                            )
                        };
                    let level = i.level(sub.mip_level)?;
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
                            .is_none_or(|end| end > level.depth)
                        || r.image_extent.width == 0
                        || r.image_extent.height == 0
                    {
                        return Err(INVALID);
                    }
                    let buf = Plane::buffer(binding.offset, buffer.size, &r, buf_block)?;
                    let extent = r.image_extent;
                    let [x, width] =
                        blocks(r.image_offset.x, extent.width, level.size[0], block.width)?;
                    let [y, height] =
                        blocks(r.image_offset.y, extent.height, level.size[1], block.height)?;
                    let rows = r.buffer_image_height.max(extent.height);
                    let buf_layer_bytes = buf.pitch * u64::from(rows.div_ceil(block.height));
                    let (first, count) = if i.volume_depth.is_some() {
                        (r.image_offset.z as u32, r.image_extent.depth)
                    } else {
                        (sub.base_array_layer, sub.layer_count)
                    };
                    if ops.len().saturating_add(count as usize) > queue::MAX_OPS {
                        return Err(INVALID);
                    }
                    for li in 0..count {
                        ops.push(Box::new(graphics::vk_fast::RecordedCopy {
                            upload: UPLOAD,
                            bpp: copy_bpp,
                            buffer: Arc::downgrade(binding),
                            buffer_offset: buf.start + u64::from(li) * buf_layer_bytes,
                            buffer_row_pitch: buf.pitch as u32,
                            image: Arc::downgrade(i),
                            image_offset: i.backing.offset + i.offset_of(level, first + li),
                            image_row_pitch: level.stride as u32,
                            image_size: [
                                level.size[0].div_ceil(block.width),
                                level.size[1].div_ceil(block.height),
                            ],
                            x,
                            y,
                            width,
                            height,
                            format: i.format.as_raw() as u32,
                        }));
                    }
                }
                for op in ops {
                    stream.vk_copy(op).map_err(error)?;
                }
                return Ok(());
            }
            let mut list = Vec::new();
            for r in regions {
                let r = r?;
                if r.image_extent.depth != 1 {
                    return Err(INVALID);
                }
                let count = block.cover(r.image_extent);
                let image = Plane::image(i, r.image_subresource, r.image_offset, count)?;
                let buf = Plane::buffer(binding.offset, buffer.size, &r, block)?;
                let (src, dst) = if UPLOAD { (buf, image) } else { (image, buf) };
                src.rows(dst, count, block.bytes, &mut list)?;
            }
            let (src, dst) = if UPLOAD {
                (binding, &i.backing)
            } else {
                (&i.backing, binding)
            };
            transfer::copy_spans(stream, src, dst, list, UPLOAD.then_some(i))
        })
    }
}

// Sweep the half-open destination rectangles. A source may be read more
// than once, but no two writes may address the same texel in one command.
// End events sort before start events at a shared edge.
fn disjoint(regions: &[((u32, u32, u32), GraphicsRegion)]) -> Result {
    if regions.len() < 2 {
        return Ok(());
    }
    let mut edges = Vec::new();
    edges
        .try_reserve_exact(2 * regions.len())
        .map_err(|_| OOM)?;
    for &(part, r) in regions {
        let [x, y] = r.dst;
        let [w, h] = r.extent;
        // Plane::image validated both endpoints before this step.
        edges.push((part, y, true, x, x + w));
        edges.push((part, y + h, false, x, x + w));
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

/// What a copy of these aspects leaves as it is, for `BlitDesc::filter`. Depths
/// have the first three bytes of a texel with both, and stencils the last.
fn kept(image: &Binding, aspects: vk::ImageAspectFlags) -> u32 {
    let without = |aspect, bytes| match aspects.contains(aspect) {
        true => 0,
        false => bytes,
    };
    let bytes = match image.format {
        vk::Format::D24_UNORM_S8_UINT => {
            without(vk::ImageAspectFlags::DEPTH, 0b0111)
                | without(vk::ImageAspectFlags::STENCIL, 0b1000)
        }
        _ => 0,
    };
    bytes << g31_abi::vk::BLIT_KEEPS
}

/// The regions of a copy, with one layer each. For a volume these are its slices,
/// which other images can have as layers.
fn each_layer(
    [from, to]: [&Binding; 2],
    regions: impl ExactSizeIterator<Item = Result<vk::ImageCopy>>,
) -> Result<Vec<vk::ImageCopy>> {
    let mut all = Vec::new();
    for r in regions {
        let r = r?;
        // The first one, and their number.
        let of = |image: &Binding, sub: vk::ImageSubresourceLayers, offset: vk::Offset3D| {
            if image.volume_depth.is_none() {
                let flat = offset.z == 0;
                return flat.then_some((sub.base_array_layer, sub.layer_count));
            }
            let whole = (sub.base_array_layer, sub.layer_count) == (0, 1);
            let first = u32::try_from(offset.z).ok().filter(|_| whole)?;
            Some((first, r.extent.depth))
        };
        let (a, count) = of(from, r.src_subresource, r.src_offset).ok_or(INVALID)?;
        let (b, same) = of(to, r.dst_subresource, r.dst_offset).ok_or(INVALID)?;
        let flat = from.volume_depth.is_none() && to.volume_depth.is_none();
        if count == 0
            || count != same
            || flat && r.extent.depth != 1
            || count as usize > queue::MAX_OPS - all.len()
        {
            return Err(INVALID);
        }
        all.try_reserve(count as usize).map_err(|_| OOM)?;
        for layer in 0..count {
            let one = |sub: vk::ImageSubresourceLayers, first: u32| -> Result<_> {
                let layer = first.checked_add(layer).ok_or(INVALID)?;
                Ok(sub.base_array_layer(layer).layer_count(1))
            };
            all.push(vk::ImageCopy {
                src_subresource: one(r.src_subresource, a)?,
                src_offset: vk::Offset3D {
                    z: 0,
                    ..r.src_offset
                },
                dst_subresource: one(r.dst_subresource, b)?,
                dst_offset: vk::Offset3D {
                    z: 0,
                    ..r.dst_offset
                },
                extent: vk::Extent3D {
                    depth: 1,
                    ..r.extent
                },
            });
        }
    }
    Ok(all)
}

unsafe fn image_copy<const RESOLVE: bool>(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    b: vk::Image,
    regions: impl ExactSizeIterator<Item = Result<vk::ImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let d = cmd.get()?.device;
            let a = a.get()?.binding(d, U::TRANSFER_SRC)?;
            let b = b.get()?.binding(d, U::TRANSFER_DST)?;
            let regions = each_layer([a, b], regions)?;
            let samples = match RESOLVE {
                true => [Samples::TYPE_4, Samples::TYPE_1],
                false => [a.samples; 2],
            };
            if [a.samples, b.samples] != samples || RESOLVE && a.format != b.format {
                return Err(INVALID);
            }
            // Extents count texels of the source. Each of its blocks becomes one of the
            // other image, which can be a single texel there.
            let (block, other) = (block(a)?, block(b)?);
            if block.bytes != other.bytes {
                return Err(INVALID);
            }
            let colors = |image: &Binding| {
                matches!(
                    image.format,
                    vk::Format::R8G8B8A8_UNORM
                        | vk::Format::B8G8R8A8_UNORM
                        | vk::Format::A8B8G8R8_UNORM_PACK32
                )
            };
            let packed = |image: &Binding| image::packs_depth(image.format);
            if (packed(a) || packed(b)) && a.format != b.format {
                return Err(INVALID);
            }
            let one = a.samples == Samples::TYPE_1;
            let use_afbc_blit = !RESOLVE
                && (a.afbc() || b.afbc() || (a.vk_fast && b.vk_fast && a.format == b.format))
                && (one && colors(a) && colors(b) || packed(a));
            if !RESOLVE && !use_afbc_blit {
                // The copy takes bytes as they are, which compressed planes do not allow.
                for image in [a, b] {
                    image.keep_in_rows(&d.get()?.queue.backend)?;
                }
            }
            if !RESOLVE && use_afbc_blit && one && regions.len() == 1 {
                let r = regions[0];
                let extent = r.extent;
                let _src = Plane::image(a, r.src_subresource, r.src_offset, block.cover(extent))?;
                let (src, src_mip) = planes(a, r.src_subresource)?;
                let (dst, dst_mip) = planes(b, r.dst_subresource)?;
                let _dst = Plane::image(b, r.dst_subresource, r.dst_offset, block.cover(extent))?;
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
                        mix: None,
                        src: Arc::downgrade(&src),
                        src_mip,
                        dst: Arc::downgrade(&dst),
                        dst_mip,
                        src_rect: srect,
                        dst_rect: drect,
                        extra_rects: Vec::new(),
                        filter: kept(a, r.src_subresource.aspect_mask),
                    })
                    .map_err(error);
            }
            let mut list = Vec::new();
            let mut rects = Vec::new();
            let mut places = Vec::new();
            rects.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            places.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
            for region in regions {
                let r = region;
                let count = block.cover(r.extent);
                let src = Plane::image(a, r.src_subresource, r.src_offset, count)?;
                let dst = Plane::image(b, r.dst_subresource, r.dst_offset, count)?;
                let from = planes(a, r.src_subresource)?;
                let to = planes(b, r.dst_subresource)?;
                let place = |offset: vk::Offset3D, block: Block| {
                    [
                        offset.x as u32 / block.width,
                        offset.y as u32 / block.height,
                    ]
                };
                let region = GraphicsRegion {
                    src: place(r.src_offset, block),
                    dst: place(r.dst_offset, other),
                    extent: count,
                };
                if RESOLVE
                    && !a.vk_fast
                    && !graphics::resolve_fits_mip(a, &to.0, Some(region), to.1)
                {
                    return Err(INVALID);
                }
                let sub = r.dst_subresource;
                // Regions of different aspects can have the same place.
                let place = (
                    sub.mip_level,
                    sub.base_array_layer,
                    sub.aspect_mask.as_raw(),
                );
                rects.push((place, region));
                places.push((from, to, kept(a, r.src_subresource.aspect_mask)));
                if !RESOLVE && !use_afbc_blit {
                    for sample in 0..a.samples.as_raw() {
                        let (src, dst) = (src.sample(a, sample), dst.sample(b, sample));
                        src.rows(dst, count, block.bytes, &mut list)?;
                    }
                }
            }
            disjoint(&rects)?;
            if RESOLVE && a.vk_fast {
                for ((_, r), ((src, src_mip), (dst, dst_mip), _)) in rects.into_iter().zip(places) {
                    let rect = |[x, y]: [u32; 2]| {
                        let end = [x + r.extent[0], y + r.extent[1]];
                        [x, y, end[0], end[1]].map(|n| n as i32)
                    };
                    let resolve = graphics::vk_fast::RecordedBlit {
                        mix: Some(graphics::vk_fast::Mix::Samples),
                        src: Arc::downgrade(&src),
                        src_mip,
                        dst: Arc::downgrade(&dst),
                        dst_mip,
                        src_rect: rect(r.src),
                        dst_rect: rect(r.dst),
                        extra_rects: Vec::new(),
                        filter: 0,
                    };
                    stream.vk_blit(resolve).map_err(error)?;
                }
                Ok(())
            } else if RESOLVE {
                for ((_, r), (_, (dst, mip), _)) in rects.into_iter().zip(places) {
                    stream
                        .graphics(graphics::Recorded::explicit_resolve_mip(a, &dst, r, mip))
                        .map_err(error)?;
                }
                Ok(())
            } else if use_afbc_blit {
                let mut batch: Option<graphics::vk_fast::RecordedBlit> = None;
                // Each sample is an image of its own here.
                let mut all = Vec::new();
                for ((_, r), ((src, src_mip), (dst, dst_mip), filter)) in
                    rects.into_iter().zip(places)
                {
                    if one {
                        all.push((r, (src, src_mip), (dst, dst_mip), filter));
                        continue;
                    }
                    for index in 0..a.samples.as_raw() {
                        let (src, dst) = (src.sample(index)?, dst.sample(index)?);
                        all.push((r, (src, 0), (dst, 0), filter));
                    }
                }
                for (r, (src, src_mip), (dst, dst_mip), filter) in all {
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
                        && cur.filter == filter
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
                        mix: None,
                        src: Arc::downgrade(&src),
                        src_mip,
                        dst: Arc::downgrade(&dst),
                        dst_mip,
                        src_rect: srect,
                        dst_rect: drect,
                        extra_rects: Vec::new(),
                        filter,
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
    _: L,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<true>(cmd, b, i, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn download(
    cmd: vk::CommandBuffer,
    i: vk::Image,
    _: L,
    b: vk::Buffer,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<false>(cmd, b, i, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn copy(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    _: L,
    b: vk::Image,
    _: L,
    n: u32,
    p: *const vk::ImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            image_copy::<false>(cmd, a, b, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn resolve(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    _: L,
    b: vk::Image,
    _: L,
    n: u32,
    p: *const vk::ImageResolve,
) {
    // SAFETY: only owned coordinates and subresource values escape the call.
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            image_copy::<true>(
                cmd,
                a,
                b,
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
    if r.s_type != vk::StructureType::BUFFER_IMAGE_COPY_2 {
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
    if r.s_type != vk::StructureType::IMAGE_COPY_2 {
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
        if info.s_type != vk::StructureType::$kind {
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
        buffer_copy::<true>(cmd, i.src_buffer, i.dst_image, data.iter().map(row))
    }
}
unsafe extern "system" fn download2(
    cmd: vk::CommandBuffer,
    p: *const vk::CopyImageToBufferInfo2<'_>,
) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_TO_BUFFER_INFO_2);
        buffer_copy::<false>(cmd, i.dst_buffer, i.src_image, data.iter().map(row))
    }
}
unsafe extern "system" fn copy2(cmd: vk::CommandBuffer, p: *const vk::CopyImageInfo2<'_>) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_INFO_2);
        image_copy::<false>(cmd, i.src_image, i.dst_image, data.iter().map(rect))
    }
}
unsafe extern "system" fn resolve2(cmd: vk::CommandBuffer, p: *const vk::ResolveImageInfo2<'_>) {
    // SAFETY: validate the typed outer record and every region before
    // emitting any operation from this call.
    unsafe {
        let (i, data) = info!(cmd, p, RESOLVE_IMAGE_INFO_2);
        image_copy::<true>(
            cmd,
            i.src_image,
            i.dst_image,
            data.iter().map(|r| {
                if r.s_type != vk::StructureType::IMAGE_RESOLVE_2 {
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
