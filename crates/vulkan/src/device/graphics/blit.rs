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

/// A region with one layer in each image. The slices of a volume count as such.
struct Part {
    region: vk::ImageBlit,
    /// The place in a volume if it is not in the middle of a slice, in slices.
    between: Option<f32>,
}

/// The slices that a blit begins and ends with. A plain image is the only one.
fn slices(
    image: &image::Binding,
    sub: vk::ImageSubresourceLayers,
    ends: [vk::Offset3D; 2],
) -> Result<[i32; 2]> {
    let depth = match image.volume_depth {
        Some(_) => image.level(sub.mip_level)?.depth as i32,
        None => 1,
    };
    let [first, end] = ends.map(|p| p.z);
    let inside = |z| (0..=depth).contains(&z);
    let valid = first != end && inside(first) && inside(end);
    valid.then_some([first, end]).ok_or(INVALID)
}

fn each_layer(
    source: &image::Binding,
    target: &image::Binding,
    regions: impl Iterator<Item = vk::ImageBlit>,
    linear: bool,
) -> Result<Vec<Part>> {
    let mut all = Vec::new();
    for r in regions {
        let (from, to) = (r.src_subresource, r.dst_subresource);
        let [s0, s1] = slices(source, from, r.src_offsets)?;
        let [d0, d1] = slices(target, to, r.dst_offsets)?;
        let volume = source.volume_depth.is_some() || target.volume_depth.is_some();
        let count = match volume {
            true => d0.abs_diff(d1),
            false => from.layer_count,
        };
        if count == 0
            || !volume && count != to.layer_count
            || count as usize > queue::MAX_OPS - all.len()
        {
            return Err(INVALID);
        }
        all.try_reserve(count as usize).map_err(|_| OOM)?;
        let step = (s1 - s0) as f32 / (d1 - d0) as f32;
        for i in 0..count {
            let slice = d0.min(d1) + i as i32;
            // As for the pixels: from the middle of a slice to a place in the source.
            let at = ((slice - d0) as f32 + 0.5) * step + s0 as f32;
            let layer = |image: &image::Binding, sub: vk::ImageSubresourceLayers, slice: u32| {
                let own = match image.volume_depth {
                    Some(_) => slice,
                    None if volume => sub.base_array_layer,
                    None => sub.base_array_layer.saturating_add(i),
                };
                sub.base_array_layer(own).layer_count(1)
            };
            let flat = |[a, b]: [vk::Offset3D; 2]| {
                [vk::Offset3D { z: 0, ..a }, vk::Offset3D { z: 1, ..b }]
            };
            let last = s0.max(s1) - 1;
            all.push(Part {
                region: vk::ImageBlit {
                    src_subresource: layer(source, from, (at as i32).min(last) as u32),
                    src_offsets: flat(r.src_offsets),
                    dst_subresource: layer(target, to, slice as u32),
                    dst_offsets: flat(r.dst_offsets),
                },
                between: (linear && source.volume_depth.is_some() && at.fract() != 0.5)
                    .then_some(at),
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
        let linear = self.filter == vk::Filter::LINEAR;
        let regions = each_layer(source, target, regions, linear)?;
        if regions.is_empty() {
            return Err(INVALID);
        }
        let use_vk = logical.vk_fast;
        let fits = match use_vk {
            true => image::sampled_vk(source.format) && image::drawn_vk(target.format),
            false => {
                image::sampled(source.format)
                    && matches!(target.format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM)
            }
        };
        if !fits
            || source.samples != vk::SampleCountFlags::TYPE_1
            || target.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(UNSUPPORTED);
        }
        if !use_vk
            && Arc::ptr_eq(&source.backing.memory, &target.backing.memory)
            && levels_overlap(source, target, regions.iter().map(|part| part.region))?
        {
            return Err(UNSUPPORTED);
        }
        for Part { region, between } in regions {
            let src = corners(source, region.src_subresource, region.src_offsets, false)?;
            let dst = corners(target, region.dst_subresource, region.dst_offsets, true)?;
            let place = |image: &Arc<image::Binding>, sub: vk::ImageSubresourceLayers| {
                image.plane(sub.mip_level, sub.base_array_layer)
            };
            let (source, source_mip) = &match between {
                Some(_) => (source.clone(), region.src_subresource.mip_level),
                None => place(source, region.src_subresource)?,
            };
            let (target, target_mip) = place(target, region.dst_subresource)?;
            let target = &target;
            if use_vk {
                stream
                    .vk_blit(vk_fast::RecordedBlit {
                        mix: between.map(vk_fast::Mix::Slices),
                        src: Arc::downgrade(source),
                        src_mip: *source_mip,
                        dst: Arc::downgrade(target),
                        dst_mip: target_mip,
                        src_rect: src,
                        dst_rect: dst,
                        extra_rects: Vec::new(),
                        filter: u32::from(linear),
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
                || info.region_count == 0
                || info.region_count as usize > queue::MAX_OPS
            {
                return Err(INVALID);
            }
            let regions = items(info.p_regions, info.region_count)?;
            if regions
                .iter()
                .any(|r| r.s_type != vk::StructureType::IMAGE_BLIT_2)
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
