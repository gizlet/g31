//! Filtered two-dimensional transfers use the same sampled source path as
//! vkCmdDraw. Endpoints stay signed and ordered to preserve both flips.
use super::*;
use vk::{Format as F, ImageLayout as L, ImageUsageFlags as U};

fn corners(
    image: &image::Binding,
    sub: vk::ImageSubresourceLayers,
    ends: [vk::Offset3D; 2],
    destination: bool,
) -> Result<[i32; 4]> {
    let level = image.level(sub.mip_level)?;
    if sub.aspect_mask != vk::ImageAspectFlags::COLOR
        || sub.base_array_layer >= image.layers_at(level)
        || ends[0].z != 0
        || ends[1].z != 1
        || destination && (ends[0].x == ends[1].x || ends[0].y == ends[1].y)
    {
        return Err(INVALID);
    }
    let [w, h] = level.size;
    if ends
        .iter()
        .any(|p| p.x < 0 || p.y < 0 || p.x as u32 > w || p.y as u32 > h)
    {
        return Err(INVALID);
    }
    Ok([ends[0].x, ends[0].y, ends[1].x, ends[1].y])
}

/// Whether the bytes that the regions read and write have some in common. The
/// legacy path takes whole levels, whatever the regions are.
fn levels_overlap(
    source: &image::Binding,
    target: &image::Binding,
    regions: impl Iterator<Item = vk::ImageBlit>,
) -> Result<bool> {
    let range = |image: &image::Binding, sub: vk::ImageSubresourceLayers| {
        let level = image.level(sub.mip_level)?;
        if sub.base_array_layer >= image.layers_at(level) {
            return Err(INVALID);
        }
        let start = image.backing.offset + image.offset_of(level, sub.base_array_layer);
        Ok(start..start + level.bytes)
    };
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    for r in regions {
        reads.push(range(source, r.src_subresource)?);
        writes.push(range(target, r.dst_subresource)?);
    }
    // Two levels of one image are the same or have nothing in common.
    for list in [&mut reads, &mut writes] {
        list.sort_unstable_by_key(|r| r.start);
        list.dedup();
    }
    let (mut reads, mut writes) = (reads.iter().peekable(), writes.iter().peekable());
    while let (Some(read), Some(write)) = (reads.peek(), writes.peek()) {
        if read.end <= write.start {
            reads.next();
        } else if write.end <= read.start {
            writes.next();
        } else {
            return Ok(true);
        }
    }
    Ok(false)
}

/// One region for each layer. The slices of a volume count as such, as long as
/// they are not scaled.
fn each_layer(
    source: &image::Binding,
    target: &image::Binding,
    regions: impl Iterator<Item = vk::ImageBlit>,
) -> Result<Vec<vk::ImageBlit>> {
    let slices = |image: &image::Binding, sub: vk::ImageSubresourceLayers, z: [i32; 2]| {
        if image.volume_depth.is_none() {
            let flat = z == [0, 1];
            return flat
                .then_some((sub.base_array_layer, sub.layer_count))
                .ok_or(INVALID);
        }
        let first = u32::try_from(z[0]).map_err(|_| INVALID)?;
        let count = z[1].checked_sub(z[0]).and_then(|n| u32::try_from(n).ok());
        Ok((first, count.ok_or(UNSUPPORTED)?))
    };
    let mut all = Vec::new();
    for r in regions {
        let z = |ends: [vk::Offset3D; 2]| ends.map(|p| p.z);
        let (from, count) = slices(source, r.src_subresource, z(r.src_offsets))?;
        let (to, same) = slices(target, r.dst_subresource, z(r.dst_offsets))?;
        if count != same {
            return Err(UNSUPPORTED);
        }
        if count == 0 || count as usize > queue::MAX_OPS - all.len() {
            return Err(INVALID);
        }
        all.try_reserve(count as usize).map_err(|_| OOM)?;
        for i in 0..count {
            let one = |sub: vk::ImageSubresourceLayers, first: u32| {
                let layer = first.saturating_add(i);
                sub.base_array_layer(layer).layer_count(1)
            };
            let flat = |[a, b]: [vk::Offset3D; 2]| {
                [vk::Offset3D { z: 0, ..a }, vk::Offset3D { z: 1, ..b }]
            };
            all.push(vk::ImageBlit {
                src_subresource: one(r.src_subresource, from),
                src_offsets: flat(r.src_offsets),
                dst_subresource: one(r.dst_subresource, to),
                dst_offsets: flat(r.dst_offsets),
            });
        }
    }
    Ok(all)
}

struct Op {
    src: vk::Image,
    dst: vk::Image,
    filter: vk::Filter,
}
impl Op {
    unsafe fn record(
        &self,
        cmd: vk::CommandBuffer,
        stream: &queue::Buffer,
        regions: impl Iterator<Item = vk::ImageBlit>,
    ) -> Result {
        let d = unsafe { cmd.get()?.device };
        let logical = unsafe { d.get()? };
        if !logical.sampled || !matches!(self.filter, vk::Filter::NEAREST | vk::Filter::LINEAR) {
            return Err(UNSUPPORTED);
        }
        let source = unsafe { self.src.get()?.binding(d, U::TRANSFER_SRC)? };
        let target = unsafe { self.dst.get()?.binding(d, U::TRANSFER_DST)? };
        let regions = each_layer(source, target, regions)?;
        if regions.is_empty() {
            return Err(INVALID);
        }
        let src_ok = if logical.vk_fast {
            image::sampled_vk(source.format)
        } else {
            image::sampled(source.format)
        };
        let dst_ok = if logical.vk_fast {
            matches!(
                target.format,
                F::R8_UNORM
                    | F::R8G8_UNORM
                    | F::R5G6B5_UNORM_PACK16
                    | F::R8G8B8A8_UNORM
                    | F::R8G8B8A8_SRGB
                    | F::B8G8R8A8_UNORM
                    | F::A8B8G8R8_UNORM_PACK32
                    | F::R16G16_SFLOAT
            )
        } else {
            matches!(target.format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM)
        };
        if !src_ok
            || !dst_ok
            || source.samples != vk::SampleCountFlags::TYPE_1
            || target.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(UNSUPPORTED);
        }
        let use_vk = logical.vk_fast
            && matches!(
                source.format,
                F::R8_UNORM
                    | F::R8G8_UNORM
                    | F::R5G6B5_UNORM_PACK16
                    | F::R8G8B8A8_UNORM
                    | F::R8G8B8A8_SRGB
                    | F::B8G8R8A8_UNORM
                    | F::A8B8G8R8_UNORM_PACK32
                    | F::R16G16_SFLOAT
            );
        if !use_vk
            && Arc::ptr_eq(&source.backing.memory, &target.backing.memory)
            && levels_overlap(source, target, regions.iter().copied())?
        {
            return Err(UNSUPPORTED);
        }
        for region in regions {
            let src = corners(source, region.src_subresource, region.src_offsets, false)?;
            let dst = corners(target, region.dst_subresource, region.dst_offsets, true)?;
            let place = |image: &Arc<image::Binding>, sub: vk::ImageSubresourceLayers| {
                image.plane(sub.mip_level, sub.base_array_layer)
            };
            let (source, source_mip) = &place(source, region.src_subresource)?;
            let (target, target_mip) = place(target, region.dst_subresource)?;
            let target = &target;
            if use_vk {
                stream
                    .vk_blit(vk_fast::RecordedBlit {
                        src: Arc::downgrade(source),
                        src_mip: *source_mip,
                        dst: Arc::downgrade(target),
                        dst_mip: target_mip,
                        src_rect: src,
                        dst_rect: dst,
                        extra_rects: Vec::new(),
                        filter: u32::from(self.filter == vk::Filter::LINEAR),
                    })
                    .map_err(error)?;
            } else {
                stream
                    .graphics(Recorded {
                        target: Reference::Image(Arc::downgrade(target)),
                        target_mip,
                        resolve_src: None,
                        region: None,
                        clear: None,
                        vertices: None,
                        texture: Some(Texture::Blit {
                            source: Arc::downgrade(source),
                            mip: region.src_subresource.mip_level,
                            filter: self.filter,
                            region: g31_abi::GraphicsBlit { src, dst },
                        }),
                    })
                    .map_err(error)?;
            }
        }
        Ok(())
    }
}

unsafe extern "system" fn blit(
    cmd: vk::CommandBuffer,
    src: vk::Image,
    _: L,
    dst: vk::Image,
    _: L,
    count: u32,
    regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if count == 0 || count as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            Op { src, dst, filter }.record(cmd, stream, items(regions, count)?.iter().copied())
        })
    }
}
unsafe extern "system" fn blit2(cmd: vk::CommandBuffer, ptr: *const vk::BlitImageInfo2<'_>) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let info = &items(ptr, 1)?[0];
            if info.s_type != vk::StructureType::BLIT_IMAGE_INFO_2
                || !info.p_next.is_null()
                || info.region_count == 0
                || info.region_count as usize > queue::MAX_OPS
            {
                return Err(INVALID);
            }
            let regions = items(info.p_regions, info.region_count)?;
            if regions
                .iter()
                .any(|r| !r.p_next.is_null() || r.s_type != vk::StructureType::IMAGE_BLIT_2)
            {
                return Err(UNSUPPORTED);
            }
            let op = Op {
                src: info.src_image,
                dst: info.dst_image,
                filter: info.filter,
            };
            op.record(
                cmd,
                stream,
                regions.iter().map(|r| vk::ImageBlit {
                    src_subresource: r.src_subresource,
                    src_offsets: r.src_offsets,
                    dst_subresource: r.dst_subresource,
                    dst_offsets: r.dst_offsets,
                }),
            )
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCmdBlitImage" => entry!(blit, vk::PFN_vkCmdBlitImage),
        b"vkCmdBlitImage2" => entry!(blit2, vk::PFN_vkCmdBlitImage2),
        _ => None,
    }
}
