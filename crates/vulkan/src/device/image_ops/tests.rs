//! Drive the resident PFNs without a render file. The normal queue
//! preflight exposes the same GPU access spans it would submit.
use super::*;
use g31_execution::{Mode, Stage, Submit};
use vk::Format as F;

const FOUR: Samples = Samples::TYPE_4;
const ONE: Samples = Samples::TYPE_1;
const RGBA: F = F::R8G8B8A8_UNORM;
const BGRA: F = F::B8G8R8A8_UNORM;
const READ: L = L::TRANSFER_SRC_OPTIMAL;
const WRITE: L = L::TRANSFER_DST_OPTIMAL;

fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}
fn whole() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
fn extent(w: u32, h: u32) -> vk::Extent3D {
    vk::Extent3D {
        width: w,
        height: h,
        depth: 1,
    }
}
fn xy(x: i32, y: i32) -> vk::Offset3D {
    vk::Offset3D { x, y, z: 0 }
}
fn rect() -> vk::ImageResolve {
    vk::ImageResolve::default()
        .src_subresource(layers())
        .dst_subresource(layers())
        .src_offset(xy(2, 1))
        .dst_offset(xy(1, 2))
        .extent(extent(5, 2))
}
fn modern(r: vk::ImageResolve) -> vk::ImageResolve2<'static> {
    vk::ImageResolve2::default()
        .src_subresource(r.src_subresource)
        .dst_subresource(r.dst_subresource)
        .src_offset(r.src_offset)
        .dst_offset(r.dst_offset)
        .extent(r.extent)
}

struct Client {
    api: ash::Device,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    allocation: vk::DeviceMemory,
    images: Vec<vk::Image>,
}
impl Client {
    fn new() -> Self {
        // SAFETY: this CPU-only device exposes the real driver entry points.
        unsafe {
            let abi = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut logical = Logical::new(queue::host_fixture(), &*(abi.compute)(), false, false);
            logical.sampled = true;
            logical.synchronization2 = true;
            logical.queue.synchronization2 = true;
            let device = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let api = ash::Device::load_with(
                |n| proc_addr(device, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                device,
            );
            let pool = api
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = api
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            Self {
                api,
                pool,
                cmd,
                allocation: memory::fixture(8192),
                images: Vec::new(),
            }
        }
    }
    fn image(
        &mut self,
        samples: Samples,
        format: F,
        size: [u32; 2],
        usage: U,
        offset: Option<u64>,
    ) -> vk::Image {
        self.levels(samples, format, size, usage, offset, 1)
    }
    fn levels(
        &mut self,
        samples: Samples,
        format: F,
        size: [u32; 2],
        usage: U,
        offset: Option<u64>,
        levels: u32,
    ) -> vk::Image {
        let desc = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent(size[0], size[1]))
            .mip_levels(levels)
            .array_layers(1)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        // SAFETY: each image uses the same allocation at its own offset.
        unsafe {
            let image = self.api.create_image(&desc, None).unwrap();
            self.images.push(image);
            if let Some(at) = offset {
                self.api
                    .bind_image_memory(image, self.allocation, at)
                    .unwrap();
            }
            image
        }
    }
    fn pair(&mut self, format: F, samples: Samples) -> (vk::Image, vk::Image) {
        // Source [64,1600) has a 128-byte pitch, 384-byte sample stride.
        // Destination starts exactly at 1600 and has a 64-byte pitch.
        (
            self.image(FOUR, format, [17, 3], U::TRANSFER_SRC, Some(64)),
            self.image(samples, format, [8, 5], U::TRANSFER_DST, Some(1600)),
        )
    }
    fn record(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result {
        unsafe {
            self.api
                .begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())?;
            f(&self.api, self.cmd);
            self.api.end_command_buffer(self.cmd)
        }
    }
    fn stream(&self) -> Arc<queue::Buffer> {
        unsafe { self.cmd.get().unwrap().stream.clone() }
    }
    fn transition(&self, image: vk::Image, to: L) {
        let barriers = [vk::ImageMemoryBarrier::default()
            .old_layout(L::UNDEFINED)
            .new_layout(to)
            .image(image)
            .subresource_range(whole())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
        unsafe {
            self.api.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
    }
    fn resolve(&self, src: vk::Image, dst: vk::Image, second: bool, regions: &[vk::ImageResolve]) {
        // SAFETY: both commands must capture every coordinate before return.
        unsafe {
            if second {
                let mut entries: Vec<_> = regions.iter().copied().map(modern).collect();
                self.api.cmd_resolve_image2(
                    self.cmd,
                    &vk::ResolveImageInfo2::default()
                        .src_image(src)
                        .src_image_layout(READ)
                        .dst_image(dst)
                        .dst_image_layout(WRITE)
                        .regions(&entries),
                );
                entries.fill(vk::ImageResolve2::default());
            } else {
                self.api
                    .cmd_resolve_image(self.cmd, src, READ, dst, WRITE, regions);
            }
        }
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        unsafe {
            self.api.destroy_command_pool(self.pool, None);
            for image in self.images.drain(..) {
                self.api.destroy_image(image, None);
            }
            self.api.free_memory(self.allocation, None);
            self.api.destroy_device(None);
        }
    }
}

#[test]
fn independent_resolve_regions_retain_pitches_offsets_and_transfer_stages() {
    for (second, format) in [(false, RGBA), (true, BGRA)] {
        let mut c = Client::new();
        let (src, dst) = c.pair(format, ONE);
        let mut regions = [
            rect(),
            rect().dst_offset(xy(6, 2)).extent(extent(2, 2)),
            rect().dst_offset(xy(1, 4)).extent(extent(5, 1)),
        ];
        c.record(|_, _| {
            c.transition(src, READ);
            c.transition(dst, WRITE);
            c.resolve(src, dst, second, &regions);
        })
        .unwrap();
        regions.fill(vk::ImageResolve::default());
        let stream = c.stream();
        let jobs = queue::inspect_graphics(&stream).unwrap();
        assert_eq!(jobs.len(), 3);
        for (job, expected) in jobs.iter().zip([1732..1816, 1752..1824, 1860..1880]) {
            let (read, write) = job.accesses();
            let read = read.unwrap();
            assert_eq!((read.mode, read.stage), (Mode::Read, Stage::Transfer));
            assert_eq!((write.mode, write.stage), (Mode::Write, Stage::Transfer));
            assert_eq!(read.allocation, write.allocation);
            assert_eq!(read.bytes, 64..1600);
            assert_eq!(write.bytes, expected);
        }
        // Retain the accepted snapshot. It owns storage but cannot make
        // this stream reusable after destruction of either public image.
        let dead = c.images.swap_remove(usize::from(second));
        unsafe {
            c.api.destroy_image(dead, None);
        }
        assert!(queue::inspect_graphics(&stream).is_err());
        assert_eq!(stream.state(), queue::State::Invalid);
        assert_eq!(jobs[0].accesses().0.unwrap().bytes, 64..1600);
        assert_eq!(jobs[1].accesses().1.bytes, 1752..1824);
    }
}

#[test]
fn resolves_reject_invalid_shapes_aliases_and_a_late_bad_region() {
    let mut c = Client::new();
    let (src, dst) = c.pair(RGBA, ONE);
    let single = c.image(ONE, RGBA, [17, 3], U::TRANSFER_SRC, Some(64));
    let multi = c.image(FOUR, RGBA, [8, 5], U::TRANSFER_DST, Some(1600));
    let alias = c.image(ONE, RGBA, [8, 5], U::TRANSFER_DST, Some(1536));
    let wrong = c.image(ONE, BGRA, [8, 5], U::TRANSFER_DST, Some(1600));
    let missing = c.image(FOUR, RGBA, [17, 3], U::TRANSFER_SRC, None);
    let read_only = c.image(ONE, RGBA, [8, 5], U::TRANSFER_SRC, Some(1600));
    let write_only = c.image(FOUR, RGBA, [17, 3], U::TRANSFER_DST, Some(64));
    let mut foreign = Client::new();
    let other = foreign.image(FOUR, RGBA, [17, 3], U::TRANSFER_SRC, Some(64));
    for second in [false, true] {
        for (s, d) in [
            (single, dst),
            (src, multi),
            (src, alias),
            (src, wrong),
            (missing, dst),
            (other, dst),
            (src, read_only),
            (write_only, dst),
            (vk::Image::null(), dst),
            (src, vk::Image::null()),
        ] {
            assert!(c.record(|_, _| c.resolve(s, d, second, &[rect()])).is_err());
        }
        assert!(c.record(|_, _| c.resolve(src, dst, second, &[])).is_err());
        for invalid in [
            rect().src_offset(xy(-1, 0)),
            rect().src_offset(xy(13, 1)),
            rect().dst_offset(xy(4, 2)),
            rect().dst_offset(xy(0, i32::MAX)),
            rect().src_offset(vk::Offset3D { z: 1, ..xy(0, 0) }),
            rect().extent(extent(0, 1)),
            rect().extent(extent(1, u32::MAX)),
            rect().extent(vk::Extent3D {
                depth: 2,
                ..extent(1, 1)
            }),
            rect().src_subresource(layers().mip_level(1)),
            rect().dst_subresource(layers().base_array_layer(1)),
            rect().src_subresource(layers().layer_count(2)),
            rect().dst_subresource(layers().aspect_mask(vk::ImageAspectFlags::DEPTH)),
            rect().dst_offset(xy(5, 3)).extent(extent(2, 2)), // last column/row overlap
        ] {
            assert!(
                c.record(|_, _| {
                    c.transition(src, READ);
                    c.transition(dst, WRITE);
                    c.resolve(src, dst, second, &[rect(), invalid]);
                })
                .is_err()
            );
            assert_eq!(c.stream().state(), queue::State::Invalid);
        }
    }
    unsafe {
        assert!(
            c.record(|api, cmd| api.cmd_resolve_image(cmd, src, WRITE, dst, WRITE, &[rect()]))
                .is_err()
        );
        let invalid = vk::ImageResolve2 {
            s_type: vk::StructureType::IMAGE_COPY_2,
            ..modern(rect())
        };
        let entries = [modern(rect()), invalid];
        let base = vk::ResolveImageInfo2::default()
            .src_image(src)
            .src_image_layout(READ)
            .dst_image(dst)
            .dst_image_layout(WRITE)
            .regions(&entries);
        assert!(
            c.record(|api, cmd| api.cmd_resolve_image2(cmd, &base))
                .is_err()
        );
        let bad = vk::ResolveImageInfo2 {
            s_type: vk::StructureType::COPY_IMAGE_INFO_2,
            ..base
        };
        assert!(
            c.record(|api, cmd| api.cmd_resolve_image2(cmd, &bad))
                .is_err()
        );
    }
    // The command pool can be reused after all of the failed recordings.
    c.record(|_, _| {
        c.transition(src, READ);
        c.transition(dst, WRITE);
        c.resolve(src, dst, true, &[rect()]);
    })
    .unwrap();
    assert_eq!(queue::inspect_graphics(&c.stream()).unwrap().len(), 1);
}

#[test]
fn projected_layouts_and_allocation_pins_belong_to_the_accepted_execution() {
    let mut c = Client::new();
    let (src, dst) = c.pair(BGRA, ONE);
    let stream = c.stream();
    // SAFETY: the host queue can admit the command but cannot start it
    // behind the unsignaled gate. Explicitly retire it before teardown.
    unsafe {
        let q = &c.api.handle().get().unwrap().queue.backend;
        let gate = q.sync().timeline(0);
        let submit = || {
            q.submit(
                std::slice::from_ref(&stream),
                Submit {
                    waits: vec![gate.at(1)],
                    ..Default::default()
                },
            )
        };
        let layout = |image: vk::Image| {
            let b = image
                .get()
                .unwrap()
                .binding(c.api.handle(), U::empty())
                .unwrap();
            *b.layout.lock().unwrap()
        };
        for (one, layout_value) in [(src, READ), (dst, WRITE)] {
            c.record(|_, _| {
                c.transition(one, layout_value);
                c.resolve(src, dst, false, &[rect()]);
            })
            .unwrap();
            assert!(matches!(submit(), Err(Error::InvalidSync)));
            assert!(layout(src) == L::UNDEFINED && layout(dst) == L::UNDEFINED);
        }
        c.record(|_, _| {
            c.transition(src, READ);
            c.transition(dst, WRITE);
            c.resolve(src, dst, false, &[rect()]);
        })
        .unwrap();
        let jobs = queue::inspect_graphics(&stream).unwrap();
        let ticket = submit().unwrap();
        assert_eq!(stream.state(), queue::State::Pending);
        assert!(layout(src) == READ && layout(dst) == WRITE);
        q.sync().lose();
        assert_eq!(ticket.status(), Some(Err(Error::DeviceLost)));
        let memory = std::mem::replace(&mut c.allocation, vk::DeviceMemory::null());
        c.api.free_memory(memory, None);
        assert_eq!(jobs[0].accesses().1.bytes, 1732..1816);
        assert_eq!(stream.state(), queue::State::Invalid);
    }
}

#[test]
fn color_clear_covers_each_sample_without_overwriting_row_padding() {
    let mut c = Client::new();
    let padded = c.image(FOUR, BGRA, [17, 3], U::TRANSFER_DST, Some(64));
    let packed = c.image(FOUR, RGBA, [16, 2], U::TRANSFER_DST, Some(1600));
    for image in [padded, packed] {
        c.record(|api, cmd| unsafe {
            c.transition(image, WRITE);
            api.cmd_clear_color_image(
                cmd,
                image,
                WRITE,
                &vk::ClearColorValue {
                    float32: [1., 0.5, 0.25, 1.],
                },
                &[whole()],
            );
        })
        .unwrap();
        let jobs = queue::inspect_transfers(&c.stream()).unwrap();
        if image == padded {
            assert_eq!(jobs.len(), 12);
            for (i, job) in jobs.iter().enumerate() {
                let (read, write) = job.accesses();
                let start = 64 + i as u64 * 128;
                assert!(read.is_none());
                assert_eq!(write.bytes, start..start + 68);
            }
        } else {
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].accesses().1.bytes, 1600..2112);
        }
    }
}

#[test]
fn both_image_copy_apis_preserve_sample_indices_and_independent_pitches() {
    let mut c = Client::new();
    let (src, dst) = c.pair(RGBA, FOUR);
    let single = c.image(ONE, RGBA, [8, 5], U::TRANSFER_DST, Some(1600));
    let alias = c.image(FOUR, RGBA, [8, 5], U::TRANSFER_DST, Some(1216));
    for second in [false, true] {
        let copy = |to| {
            c.record(|api, cmd| unsafe {
                c.transition(src, READ);
                c.transition(to, WRITE);
                if second {
                    let r = vk::ImageCopy2::default()
                        .src_subresource(layers())
                        .src_offset(xy(2, 1))
                        .dst_subresource(layers())
                        .dst_offset(xy(1, 2))
                        .extent(extent(5, 2));
                    api.cmd_copy_image2(
                        cmd,
                        &vk::CopyImageInfo2::default()
                            .src_image(src)
                            .src_image_layout(READ)
                            .dst_image(to)
                            .dst_image_layout(WRITE)
                            .regions(&[r]),
                    );
                } else {
                    let r = vk::ImageCopy::default()
                        .src_subresource(layers())
                        .src_offset(xy(2, 1))
                        .dst_subresource(layers())
                        .dst_offset(xy(1, 2))
                        .extent(extent(5, 2));
                    api.cmd_copy_image(cmd, src, READ, to, WRITE, &[r]);
                }
            })
        };
        assert!(copy(single).is_err());
        // Destination sample zero overlaps the last source sample.
        assert!(copy(alias).is_err());
        copy(dst).unwrap();
        let jobs = queue::inspect_transfers(&c.stream()).unwrap();
        assert_eq!(jobs.len(), 8);
        for (i, job) in jobs.iter().enumerate() {
            let (read, write) = job.accesses();
            let layer = i as u64 / 2;
            let y = i as u64 % 2;
            let from = 200 + layer * 384 + y * 128;
            let to = 1732 + layer * 320 + y * 64;
            assert_eq!(read.unwrap().bytes, from..from + 20);
            assert_eq!(write.bytes, to..to + 20);
        }
    }
}

#[test]
fn same_image_copy_requires_general_and_checks_the_union_of_all_regions() {
    let mut c = Client::new();
    let image = c.image(
        FOUR,
        RGBA,
        [8, 4],
        U::TRANSFER_SRC | U::TRANSFER_DST,
        Some(64),
    );
    let first = vk::ImageCopy::default()
        .src_subresource(layers())
        .dst_subresource(layers())
        .src_offset(xy(0, 0))
        .dst_offset(xy(4, 0))
        .extent(extent(2, 1));
    let second = first.src_offset(xy(4, 1)).dst_offset(xy(6, 0));
    let copy = |read, write, last| {
        c.record(|api, cmd| unsafe {
            c.transition(image, L::GENERAL);
            api.cmd_copy_image(cmd, image, read, image, write, &[first, last]);
        })
    };
    for (read, write) in [(READ, WRITE), (READ, L::GENERAL), (L::GENERAL, WRITE)] {
        assert!(copy(read, write, second).is_err());
    }
    // The second source touches a prior destination, then the two
    // destination rectangles touch the same column. Neither is legal.
    assert!(copy(L::GENERAL, L::GENERAL, second.src_offset(xy(4, 0))).is_err());
    assert!(copy(L::GENERAL, L::GENERAL, second.dst_offset(xy(5, 0))).is_err());
    copy(L::GENERAL, L::GENERAL, second).unwrap();
    let jobs = queue::inspect_transfers(&c.stream()).unwrap();
    assert_eq!(jobs.len(), 8);
    for (i, job) in jobs.iter().enumerate() {
        let base = 64 + 256 * (i as u64 % 4);
        let (read, write) = job.accesses();
        let read = read.unwrap();
        assert_eq!(read.allocation, write.allocation);
        let (from, to) = if i < 4 {
            (base, base + 16)
        } else {
            (base + 80, base + 24)
        };
        assert_eq!(read.bytes, from..from + 8);
        assert_eq!(write.bytes, to..to + 8);
    }
}

#[test]
fn neither_buffer_image_direction_can_address_a_multisample_image() {
    let mut c = Client::new();
    let img = c.image(
        FOUR,
        RGBA,
        [17, 3],
        U::TRANSFER_SRC | U::TRANSFER_DST,
        Some(64),
    );
    // SAFETY: live buffer binding, image and caller region arrays.
    unsafe {
        let b = c
            .api
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(256)
                    .usage(B::TRANSFER_SRC | B::TRANSFER_DST),
                None,
            )
            .unwrap();
        c.api.bind_buffer_memory(b, c.allocation, 4096).unwrap();
        let r = vk::BufferImageCopy::default()
            .image_extent(extent(1, 1))
            .image_subresource(layers());
        let r2 = vk::BufferImageCopy2::default()
            .image_extent(extent(1, 1))
            .image_subresource(layers());
        assert!(
            c.record(|a, k| a.cmd_copy_buffer_to_image(k, b, img, WRITE, &[r]))
                .is_err()
        );
        assert!(
            c.record(|a, k| a.cmd_copy_image_to_buffer(k, img, READ, b, &[r]))
                .is_err()
        );
        assert!(
            c.record(|a, k| a.cmd_copy_buffer_to_image2(
                k,
                &vk::CopyBufferToImageInfo2::default()
                    .src_buffer(b)
                    .dst_image(img)
                    .dst_image_layout(WRITE)
                    .regions(&[r2])
            ))
            .is_err()
        );
        assert!(
            c.record(|a, k| a.cmd_copy_image_to_buffer2(
                k,
                &vk::CopyImageToBufferInfo2::default()
                    .src_image(img)
                    .src_image_layout(READ)
                    .dst_buffer(b)
                    .regions(&[r2])
            ))
            .is_err()
        );
        c.api.destroy_buffer(b, None);
    }
}

#[test]
fn resolve_uses_per_level_range_pitch_and_destination_overlap_checks() {
    let mut c = Client::new();
    let src = c.image(FOUR, RGBA, [17, 3], U::TRANSFER_SRC, Some(64));
    let dst = c.levels(ONE, RGBA, [17, 5], U::TRANSFER_DST, Some(1600), 3);
    let first = rect()
        .dst_subresource(layers().mip_level(1))
        .dst_offset(xy(0, 0))
        .extent(extent(4, 1));
    let second = first.dst_subresource(layers().mip_level(2));
    for modern in [false, true] {
        for bad in [
            first,
            second.dst_offset(xy(1, 0)),
            second.dst_offset(xy(0, 1)),
            second.dst_subresource(layers().mip_level(3)),
        ] {
            assert!(
                c.record(|_, _| c.resolve(src, dst, modern, &[first, bad]))
                    .is_err()
            );
        }
        let barriers = [vk::ImageMemoryBarrier::default()
            .old_layout(L::UNDEFINED)
            .new_layout(WRITE)
            .image(dst)
            .subresource_range(whole().base_mip_level(1).level_count(2))];
        c.record(|a, k| {
            c.transition(src, READ);
            unsafe {
                a.cmd_pipeline_barrier(
                    k,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
            c.resolve(src, dst, modern, &[first, second]);
        })
        .unwrap();
        let jobs = queue::inspect_graphics(&c.stream()).unwrap();
        assert_eq!(jobs.len(), 2);
        // Mip 0 has five padded 128-byte rows, mip 1 has two 64-byte rows.
        for (job, range) in jobs.iter().zip([2240..2256, 2368..2384]) {
            let (read, write) = job.accesses();
            assert_eq!(read.unwrap().bytes, 64..1600);
            assert_eq!(write.bytes, range);
        }
    }
}

#[test]
fn volume_copy_span_includes_z_pitch_without_padding_the_final_row() {
    let mut r = vk::BufferImageCopy::default()
        .image_subresource(layers())
        .image_extent(vk::Extent3D {
            width: 5,
            height: 2,
            depth: 16,
        })
        .buffer_offset(8)
        .buffer_row_length(8)
        .buffer_image_height(3);
    let block = Block::of_vk(RGBA).unwrap();
    let exact = 8 + (15 * 3 + 1) * 32 + 20;
    let good = Plane::buffer(64, exact, &r, block).unwrap();
    assert_eq!((good.start, good.pitch), (72, 32));
    assert!(Plane::buffer(64, exact - 1, &r, block).is_err());
    r.image_extent.depth = 1;
    r.image_subresource.layer_count = 16;
    assert!(Plane::buffer(64, exact, &r, block).is_ok());
    assert!(Plane::buffer(64, exact - 1, &r, block).is_err());
    r.image_extent.depth = u32::MAX;
    r.buffer_image_height = u32::MAX;
    assert!(Plane::buffer(64, u64::MAX, &r, block).is_err());
}

#[test]
fn gpu_blit_destinations_bypass_staging_without_reclassifying_static_uploads() {
    let mut client = Client::new();
    let usage = U::TRANSFER_DST | U::SAMPLED;
    let images = [64, 1024].map(|at| client.image(ONE, RGBA, [17, 5], usage, Some(at)));
    // Two identical descriptions share a BO but live at different offsets.
    // Only the image actually written by a GPU blit changes its sample path.
    let [copy, upload] = images.map(|im| unsafe {
        im.get()
            .unwrap()
            .binding(client.api.handle(), usage)
            .unwrap()
            .clone()
    });
    assert!(!copy.sample_in_place() && !upload.sample_in_place());
    for generation in 1..=3 {
        copy.blit_submitted();
        assert_eq!(
            copy.generation.load(std::sync::atomic::Ordering::Acquire),
            generation
        );
        assert!(copy.sample_in_place());
        assert!(!upload.sample_in_place());
        assert_eq!(
            (copy.backing.offset, copy.level(0).unwrap().stride),
            (64, 128)
        );
    }
}
