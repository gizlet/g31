use super::*;

struct Buffer {
    raw: vk::Buffer,
    mem: vk::DeviceMemory,
    offset: u64,
    bytes: u64,
}
impl Buffer {
    unsafe fn new(
        d: &ash::Device,
        coherent: u32,
        input: Option<&[u8; pattern::SIZE]>,
        indexed: bool,
    ) -> Self {
        // SAFETY: a host-coherent allocation with a nonzero binding offset
        // and host guards on both sides of the VkBuffer.
        unsafe {
            let usage = if input.is_some() {
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | if indexed {
                        vk::BufferUsageFlags::INDEX_BUFFER
                    } else {
                        vk::BufferUsageFlags::empty()
                    }
            } else {
                vk::BufferUsageFlags::TRANSFER_DST
            };
            let raw = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(pattern::SIZE as u64)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let (offset, bytes, info) =
                allocation(d.get_buffer_memory_requirements(raw), 64, 64, coherent);
            let mem = d.allocate_memory(&info, None).unwrap();
            d.bind_buffer_memory(raw, mem, offset).unwrap();
            let p = d
                .map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>();
            p.write_bytes(pattern::GUARD, bytes as usize);
            if let Some(source) = input {
                ptr::copy_nonoverlapping(source.as_ptr(), p.add(offset as usize), source.len());
            }
            d.unmap_memory(mem);
            Self {
                raw,
                mem,
                offset,
                bytes,
            }
        }
    }
    unsafe fn indices(&self, d: &ash::Device, data: &mut [u8; pattern::SIZE], narrow: bool) {
        let r = pattern::change_indices(data, narrow);
        // SAFETY: the buffer was created from this whole input, with a
        // coherent binding. Every prior submission has retired.
        unsafe {
            let p = d
                .map_memory(self.mem, 0, self.bytes, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>();
            ptr::copy_nonoverlapping(
                data[r.clone()].as_ptr(),
                p.add(self.offset as usize + r.start),
                r.len(),
            );
            d.unmap_memory(self.mem);
        }
    }
    unsafe fn check(&self, d: &ash::Device, verify: impl FnOnce(&[u8])) {
        // SAFETY: fence retirement precedes the coherent host read.
        unsafe {
            let p = d
                .map_memory(self.mem, 0, self.bytes, vk::MemoryMapFlags::empty())
                .unwrap();
            let data = std::slice::from_raw_parts(p.cast::<u8>(), self.bytes as usize);
            let off = self.offset as usize;
            let end = off + pattern::SIZE;
            assert!(
                data[..off]
                    .iter()
                    .chain(&data[end..])
                    .all(|&b| b == pattern::GUARD)
            );
            verify(&data[off..end]);
            d.unmap_memory(self.mem);
        }
    }
    unsafe fn destroy(self, d: &ash::Device) {
        // SAFETY: no commands remain pending.
        unsafe {
            d.destroy_buffer(self.raw, None);
            d.free_memory(self.mem, None);
        }
    }
}

struct Image {
    raw: vk::Image,
    mem: vk::DeviceMemory,
    levels: u32,
    vertices: Option<vk::Buffer>,
}
impl Image {
    unsafe fn new(
        d: &ash::Device,
        format: F,
        size: [u32; 2],
        levels: u32,
        usage: Usage,
        shared: Option<(&[u8], u32)>,
    ) -> Self {
        // SAFETY: the driver supplies the compatible memory type and size.
        unsafe {
            let raw = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: size[0],
                            height: size[1],
                            depth: 1,
                        })
                        .array_layers(1)
                        .mip_levels(levels)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let need = d.get_image_memory_requirements(raw);
            let (offset, _, mut info) = allocation(need, 64 * u64::from(levels), 64, u32::MAX);
            // The recorder's G31 physical device has 64-byte buffer/image
            // granularity. Keep the target and VBO on separate granules
            // in one allocation, with the usual absolute vertex address.
            let start = 64 + pattern::VERTEX;
            let vertices = shared.map(|(data, coherent)| {
                let buffer = d
                    .create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(data.len() as u64)
                            .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                        None,
                    )
                    .unwrap();
                let require = d.get_buffer_memory_requirements(buffer);
                assert!(start.is_multiple_of(require.alignment));
                assert!((offset + need.size).next_multiple_of(64) <= start);
                let types = need.memory_type_bits & require.memory_type_bits & coherent;
                assert_ne!(types, 0);
                info = info
                    .memory_type_index(types.trailing_zeros())
                    .allocation_size(start + require.size + 64);
                buffer
            });
            let mem = d.allocate_memory(&info, None).unwrap();
            d.bind_image_memory(raw, mem, offset).unwrap();
            if let (Some(buffer), Some((data, _))) = (vertices, shared) {
                d.bind_buffer_memory(buffer, mem, start).unwrap();
                let store = d
                    .map_memory(mem, 0, info.allocation_size, vk::MemoryMapFlags::empty())
                    .unwrap()
                    .cast::<u8>();
                ptr::copy_nonoverlapping(data.as_ptr(), store.add(start as usize), data.len());
                d.unmap_memory(mem);
            }
            Self {
                raw,
                mem,
                levels,
                vertices,
            }
        }
    }
    unsafe fn transition(&self, d: &ash::Device, cmd: vk::CommandBuffer, old: L, new: L) {
        let access = |layout| match layout {
            L::UNDEFINED => (Stage::TOP_OF_PIPE, Access::empty()),
            L::COLOR_ATTACHMENT_OPTIMAL => (
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Access::COLOR_ATTACHMENT_WRITE,
            ),
            L::SHADER_READ_ONLY_OPTIMAL => (Stage::FRAGMENT_SHADER, Access::SHADER_SAMPLED_READ),
            L::TRANSFER_DST_OPTIMAL => (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE),
            L::TRANSFER_SRC_OPTIMAL => (Stage::ALL_TRANSFER, Access::TRANSFER_READ),
            _ => unreachable!(),
        };
        let (src, reads) = access(old);
        let (dst, writes) = access(new);
        let barrier = [vk::ImageMemoryBarrier2::default()
            .image(self.raw)
            .subresource_range(range().level_count(self.levels))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(src)
            .dst_stage_mask(dst)
            .src_access_mask(reads)
            .dst_access_mask(writes)
            .old_layout(old)
            .new_layout(new)];
        // SAFETY: all levels are transitioned together before their next use.
        unsafe {
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            )
        }
    }
    unsafe fn destroy(self, d: &ash::Device) {
        // SAFETY: views and commands are already retired.
        unsafe {
            if let Some(vertices) = self.vertices {
                d.destroy_buffer(vertices, None);
            }
            d.destroy_image(self.raw, None);
            d.free_memory(self.mem, None);
        }
    }
}

unsafe fn flip(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    src: vk::Image,
    dst: vk::Image,
    dynamic: bool,
) {
    let corner = |x, y, z| vk::Offset3D { x, y, z };
    let a = [corner(9, 0, 0), corner(0, 5, 1)];
    let b = [corner(1, 7, 0), corner(15, 1, 1)];
    let from = L::TRANSFER_SRC_OPTIMAL;
    let to = L::TRANSFER_DST_OPTIMAL;
    // SAFETY: the full source is sampled into a strict subrectangle of
    // the destination, leaving an initialized, one-texel border.
    unsafe {
        if dynamic {
            let rect = [vk::ImageBlit2::default()
                .src_subresource(layer(0))
                .dst_subresource(layer(0))
                .src_offsets(a)
                .dst_offsets(b)];
            d.cmd_blit_image2(
                cmd,
                &vk::BlitImageInfo2::default()
                    .src_image(src)
                    .dst_image(dst)
                    .src_image_layout(from)
                    .dst_image_layout(to)
                    .regions(&rect)
                    .filter(vk::Filter::NEAREST),
            );
        } else {
            let rect = [vk::ImageBlit::default()
                .src_subresource(layer(0))
                .dst_subresource(layer(0))
                .src_offsets(a)
                .dst_offsets(b)];
            d.cmd_blit_image(cmd, src, from, dst, to, &rect, vk::Filter::NEAREST);
        }
    }
}

pub(super) fn submit(
    d: &ash::Device,
    dynamic: bool,
    source: &pattern::Source,
    op: Operation,
    readback: bool,
    coherent: u32,
) {
    // SAFETY: data, descriptor sets and allocations remain live through
    // successful fence wait. The host recorder executes identical PFNs and
    // only skips checking memory that no driver has written.
    unsafe {
        let blit = op == Operation::Blit;
        let late = op == Operation::UpdateAfterBind;
        let f = source.format;
        let partial = op == Operation::Partial;
        let mut data = source.upload(blit);
        if partial {
            pattern::triangles(&mut data);
        }
        let upload = Buffer::new(d, coherent, Some(&data), partial);
        let output = Buffer::new(d, coherent, None, false);
        let transfer = Usage::TRANSFER_SRC | Usage::TRANSFER_DST;
        let tex = Image::new(d, f, pattern::BASE, 2, transfer | Usage::SAMPLED, None);
        let targets: Vec<_> = (0..if blit { 1 } else { 2 })
            .map(|i| {
                Image::new(
                    d,
                    F::R8G8B8A8_UNORM,
                    [16, 8],
                    1,
                    if blit {
                        transfer
                    } else if partial {
                        transfer | Usage::COLOR_ATTACHMENT
                    } else {
                        Usage::COLOR_ATTACHMENT | Usage::TRANSFER_SRC
                    },
                    (late && i == 0).then_some((&data[pattern::VERTEX as usize..][..24], coherent)),
                )
            })
            .collect();
        let draw = (!blit).then(|| {
            pipeline::Draw::new(
                d,
                f,
                tex.raw,
                [targets[0].raw, targets[1].raw],
                dynamic,
                &op,
            )
        });
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let to = L::TRANSFER_DST_OPTIMAL;
        let from = L::TRANSFER_SRC_OPTIMAL;
        let sampled = L::SHADER_READ_ONLY_OPTIMAL;
        let color = L::COLOR_ATTACHMENT_OPTIMAL;
        tex.transition(d, cmd, L::UNDEFINED, to);
        d.cmd_copy_buffer_to_image(cmd, upload.raw, tex.raw, to, &source.levels);
        if let Some(ref pipeline) = draw {
            tex.transition(d, cmd, to, sampled);
            let vertices = targets[0]
                .vertices
                .map_or((upload.raw, pattern::VERTEX), |v| (v, 0));
            for (i, image) in targets.iter().enumerate() {
                if partial {
                    image.transition(d, cmd, L::UNDEFINED, to);
                    // Seed both borders from a guarded part of the upload.
                    d.cmd_copy_buffer_to_image(
                        cmd,
                        upload.raw,
                        image.raw,
                        to,
                        &[pattern::dst_region(1)],
                    );
                    image.transition(d, cmd, to, color);
                } else {
                    image.transition(d, cmd, L::UNDEFINED, color);
                }
                pipeline.record(d, cmd, vertices, i);
                image.transition(d, cmd, color, from);
            }
            tex.transition(d, cmd, sampled, from);
        } else {
            let target = &targets[0];
            target.transition(d, cmd, L::UNDEFINED, to);
            d.cmd_copy_buffer_to_image(cmd, upload.raw, target.raw, to, &[pattern::dst_region(0)]);
            target.transition(d, cmd, to, to);
            tex.transition(d, cmd, to, from);
            flip(d, cmd, tex.raw, target.raw, dynamic);
            target.transition(d, cmd, to, from);
        }
        d.cmd_copy_image_to_buffer(cmd, tex.raw, from, output.raw, &source.levels);
        for (i, image) in targets.iter().enumerate() {
            d.cmd_copy_image_to_buffer(cmd, image.raw, from, output.raw, &[pattern::dst_region(i)]);
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::ALL_TRANSFER)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ)];
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        );
        d.end_command_buffer(cmd).unwrap();
        if late {
            draw.as_ref().unwrap().write(d, false);
        }
        let sequence: &[bool] = if partial {
            &[false, true, false]
        } else {
            &[false]
        };
        for &narrow in sequence {
            if partial {
                upload.indices(d, &mut data, narrow);
            }
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            d.queue_submit(
                d.get_device_queue(0, 0),
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            if readback {
                output.check(d, |bytes| {
                    pattern::verify(source, blit, bytes, partial.then_some((dynamic, narrow)))
                });
            }
            if readback || partial {
                upload.check(d, |bytes| assert_eq!(bytes, data));
            }
            d.destroy_fence(fence, None);
        }
        d.destroy_command_pool(pool, None);
        if let Some(draw) = draw {
            draw.destroy(d);
        }
        for image in targets {
            image.destroy(d);
        }
        tex.destroy(d);
        upload.destroy(d);
        output.destroy(d);
    }
}
