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
    if sub.aspect_mask != vk::ImageAspectFlags::COLOR
        || sub.base_array_layer >= image.array_layers
        || ends[0].z != 0
        || ends[1].z != 1
        || destination && (ends[0].x == ends[1].x || ends[0].y == ends[1].y)
    {
        return Err(INVALID);
    }
    let [w, h] = image.level(sub.mip_level)?.size;
    if ends
        .iter()
        .any(|p| p.x < 0 || p.y < 0 || p.x as u32 > w || p.y as u32 > h)
    {
        return Err(INVALID);
    }
    Ok([ends[0].x, ends[0].y, ends[1].x, ends[1].y])
}

// The sampled path may fetch the entire source level and write back
// complete tiles. Check the union across the command, even when a level
// is read by one region and written by a different region. The parts
// are ordered within both images but their memory bindings can differ.
fn disjoint_levels(
    source: &image::Binding,
    target: &image::Binding,
    regions: impl Iterator<Item = vk::ImageBlit>,
) -> Result {
    let (mut reads, mut writes) = (image::Parts::default(), image::Parts::default());
    for r in regions {
        let part = |image: &image::Binding, sub: vk::ImageSubresourceLayers| {
            let exists =
                sub.mip_level < image.levels() && sub.base_array_layer < image.array_layers;
            exists.then(|| image.part(sub.mip_level, sub.base_array_layer))
        };
        reads.insert(part(source, r.src_subresource).ok_or(INVALID)?);
        writes.insert(part(target, r.dst_subresource).ok_or(INVALID)?);
    }
    let range = |image: &image::Binding, part| -> Result<_> {
        let bytes = image.offset_of(part)?;
        let at = image.backing.offset;
        Ok(at + bytes.start..at + bytes.end)
    };
    let (mut reads, mut writes) = (reads.iter().peekable(), writes.iter().peekable());
    while let (Some(&read), Some(&write)) = (reads.peek(), writes.peek()) {
        let (src, dst) = (range(source, read)?, range(target, write)?);
        if src.end <= dst.start {
            reads.next();
        } else if dst.end <= src.start {
            writes.next();
        } else {
            return Err(INVALID);
        }
    }
    Ok(())
}

struct Op {
    src: vk::Image,
    dst: vk::Image,
    read: L,
    write: L,
    filter: vk::Filter,
}
impl Op {
    unsafe fn record(
        &self,
        cmd: vk::CommandBuffer,
        stream: &queue::Buffer,
        regions: impl Iterator<Item = vk::ImageBlit> + Clone,
    ) -> Result {
        // One region for each layer.
        let regions = regions.flat_map(|r| {
            let count = |sub: vk::ImageSubresourceLayers| sub.layer_count;
            let layers = if count(r.src_subresource) == count(r.dst_subresource) {
                count(r.src_subresource).min(u32::from(u8::MAX))
            } else {
                0
            };
            (0..layers).map(move |layer| {
                let one = |sub: vk::ImageSubresourceLayers| {
                    let base = sub.base_array_layer.saturating_add(layer);
                    sub.base_array_layer(base).layer_count(1)
                };
                let (src, dst) = (one(r.src_subresource), one(r.dst_subresource));
                r.src_subresource(src).dst_subresource(dst)
            })
        });
        let d = unsafe { cmd.get()?.device };
        let logical = unsafe { d.get()? };
        if regions.clone().next().is_none() {
            return Err(INVALID);
        }
        if !logical.sampled
            || !matches!(self.filter, vk::Filter::NEAREST | vk::Filter::LINEAR)
            || !matches!(self.read, L::GENERAL | L::TRANSFER_SRC_OPTIMAL)
            || !matches!(self.write, L::GENERAL | L::TRANSFER_DST_OPTIMAL)
        {
            return Err(UNSUPPORTED);
        }
        let source = unsafe { self.src.get()?.binding(d, U::TRANSFER_SRC)? };
        let target = unsafe { self.dst.get()?.binding(d, U::TRANSFER_DST)? };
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
        if Arc::ptr_eq(&source.backing.memory, &target.backing.memory) {
            disjoint_levels(source, target, regions.clone())?;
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
        for region in regions {
            let src = corners(source, region.src_subresource, region.src_offsets, false)?;
            let dst = corners(target, region.dst_subresource, region.dst_offsets, true)?;
            let place = |image: &Arc<image::Binding>, sub: vk::ImageSubresourceLayers| {
                image.plane(sub.mip_level, sub.base_array_layer)
            };
            let (source, source_mip) = &place(source, region.src_subresource)?;
            let (target, target_mip) = place(target, region.dst_subresource)?;
            let target = &target;
            stream
                .image_layout_at(target, target_mip, Some(self.write), None)
                .map_err(error)?;
            if use_vk {
                stream
                    .vk_blit(vk_fast::RecordedBlit {
                        src: Arc::downgrade(source),
                        src_mip: *source_mip,
                        src_layout: self.read,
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
                            layout: self.read,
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
    read: L,
    dst: vk::Image,
    write: L,
    count: u32,
    regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if count == 0 || count as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            Op {
                src,
                dst,
                read,
                write,
                filter,
            }
            .record(cmd, stream, items(regions, count)?.iter().copied())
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
                read: info.src_image_layout,
                write: info.dst_image_layout,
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
