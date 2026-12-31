//! Commands that name one level of one layer. Nothing is drawn. The tests
//! look at the memory and the layouts that the recorded work would use.
use super::*;

const LEVELS: u32 = 3;
const LAYERS: u32 = 4;
const TEXELS: [vk::Extent2D; 3] = [extent(20, 12), extent(10, 6), extent(5, 3)];
/// Rows of 128, 64 and 64 bytes.
const LEVEL: [u64; 3] = [0, 1536, 1920];
const LAYER: u64 = 2112;
const START: u64 = 64;

const fn extent(width: u32, height: u32) -> vk::Extent2D {
    vk::Extent2D { width, height }
}
fn place(level: u32, layer: u32) -> u64 {
    START + LEVEL[level as usize] + u64::from(layer) * LAYER
}

/// Two images of three levels and four layers each.
struct Arrays {
    app: App,
    images: [vk::Image; 2],
    memory: [vk::DeviceMemory; 2],
}
impl Arrays {
    fn new() -> Self {
        let app = subpass::recorder();
        let info = image(RGBA)
            .extent(vk::Extent3D {
                width: TEXELS[0].width,
                height: TEXELS[0].height,
                depth: 1,
            })
            .mip_levels(LEVELS)
            .array_layers(LAYERS)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED);
        let memory = [(); 2].map(|()| memory::fixture(16384));
        let images = memory.map(|memory| unsafe {
            let image = app.api.create_image(&info, None).unwrap();
            app.api.bind_image_memory(image, memory, START).unwrap();
            image
        });
        Self {
            app,
            images,
            memory,
        }
    }
    fn stream(&self) -> Arc<queue::Buffer> {
        // SAFETY: the command buffer lives as long as the app.
        unsafe { self.app.cmd.get().unwrap().stream.clone() }
    }
    fn barrier(&self, image: usize, range: vk::ImageSubresourceRange, old: L, new: L) {
        let barrier = [vk::ImageMemoryBarrier::default()
            .image(self.images[image])
            .subresource_range(range)
            .old_layout(old)
            .new_layout(new)];
        unsafe {
            self.app.api.cmd_pipeline_barrier(
                self.app.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
    }
    /// All levels and layers of both images.
    fn prepare(&self, layouts: [L; 2]) {
        for (image, layout) in layouts.into_iter().enumerate() {
            self.barrier(image, range(0..LEVELS, 0..LAYERS), L::UNDEFINED, layout);
        }
    }
    /// What the recorded blits read and write.
    fn blits(&self) -> std::result::Result<Vec<[u64; 2]>, Error> {
        let place = |image: &image::Binding, level| {
            image.backing.offset + image.level(level).unwrap().offset
        };
        let blits = queue::inspect_vk_blits(&self.stream())?;
        let blits = blits
            .iter()
            .map(|b| [place(&b.src, b.src_mip), place(&b.dst, b.dst_mip)]);
        Ok(blits.collect())
    }
}
impl Drop for Arrays {
    fn drop(&mut self) {
        for (image, memory) in self.images.into_iter().zip(self.memory) {
            unsafe {
                self.app.api.destroy_image(image, None);
                self.app.api.free_memory(memory, None);
            }
        }
    }
}

fn range(levels: std::ops::Range<u32>, layers: std::ops::Range<u32>) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(levels.start)
        .level_count(levels.end - levels.start)
        .base_array_layer(layers.start)
        .layer_count(layers.end - layers.start)
}

fn layers(level: u32, layers: std::ops::Range<u32>) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(level)
        .base_array_layer(layers.start)
        .layer_count(layers.end - layers.start)
}

#[test]
fn a_pass_draws_into_the_level_and_the_layer_of_its_view() {
    let a = Arrays::new();
    let api = &a.app.api;
    unsafe {
        let of = |levels, layers| {
            let range = range(levels, layers);
            let info = view(a.images[0], RGBA).subresource_range(range);
            let ty = if range.layer_count == 1 {
                vk::ImageViewType::TYPE_2D
            } else {
                vk::ImageViewType::TYPE_2D_ARRAY
            };
            api.create_image_view(&info.view_type(ty), None).unwrap()
        };
        let frame = |view, size: vk::Extent2D| {
            let views = [view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(a.app.pass)
                .attachments(&views)
                .width(size.width)
                .height(size.height)
                .layers(1);
            api.create_framebuffer(&info, None)
        };
        for (level, layer) in [(0, 0), (1, 2), (0, 3), (2, 1)] {
            let view = of(level..level + 1, layer..layer + 1);
            let size = TEXELS[level as usize];
            assert!(frame(view, extent(size.width + 1, size.height)).is_err());
            let fb = frame(view, size).unwrap();
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: size,
            };
            let pass = |used: bool| {
                api.cmd_begin_render_pass(
                    a.app.cmd,
                    &a.app
                        .begin()
                        .framebuffer(fb)
                        .render_area(area)
                        .clear_values(&[COLOR]),
                    vk::SubpassContents::INLINE,
                );
                if used {
                    // An older command would do a single one.
                    let (clear, rect) = clear::input();
                    api.cmd_clear_attachments(a.app.cmd, &[clear; 2], &[rect.rect(area)]);
                }
                api.cmd_end_render_pass(a.app.cmd);
            };
            // Only what the pass drew into has its final layout.
            let at = place(level, layer);
            for (other, fits) in [((level, layer), true), ((level, (layer + 1) % 4), false)] {
                let record = |used| {
                    let after = || {
                        pass(used);
                        let range = range(other.0..other.0 + 1, other.1..other.1 + 1);
                        a.barrier(0, range, L::TRANSFER_SRC_OPTIMAL, L::GENERAL);
                    };
                    a.app.record(after).unwrap();
                    a.stream()
                };
                let work = queue::inspect_vk_passes(&record(true));
                assert_eq!(work.is_ok(), fits);
                for work in work.iter().flatten() {
                    assert_eq!(work.targets(), [(at, [size.width, size.height])]);
                }
                // The same command clears if there is nothing else to do.
                let work = queue::inspect_graphics(&record(false));
                assert_eq!(work.is_ok(), fits);
                for work in work.iter().flatten() {
                    let bytes = [1536, 384, 192][level as usize];
                    assert_eq!(work.accesses().1.bytes, at..at + bytes);
                }
            }
            a.app.record(|| pass(true)).unwrap();
            api.destroy_framebuffer(fb, None);
            api.destroy_image_view(view, None);
            assert!(queue::inspect_vk_passes(&a.stream()).is_err());
        }
        // A pass has one level and one layer.
        for (levels, layers) in [(0..2, 0..1), (0..1, 1..3)] {
            let view = of(levels, layers);
            assert!(frame(view, TEXELS[0]).is_err());
            api.destroy_image_view(view, None);
        }
    }
}

#[test]
fn each_layer_of_a_level_has_a_layout() {
    let a = Arrays::new();
    let copy = |layer| {
        let region = vk::ImageCopy::default()
            .src_subresource(layers(1, layer..layer + 1))
            .dst_subresource(layers(1, 0..1))
            .extent(vk::Extent3D {
                width: 10,
                height: 6,
                depth: 1,
            });
        let [from, to] = a.images;
        let (read, write) = (L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL);
        unsafe {
            a.app
                .api
                .cmd_copy_image(a.app.cmd, from, read, to, write, &[region]);
        }
    };
    let read = L::TRANSFER_SRC_OPTIMAL;
    for (layer, fits) in [(0, false), (1, true), (2, true), (3, false)] {
        a.app
            .record(|| {
                a.prepare([L::GENERAL, L::TRANSFER_DST_OPTIMAL]);
                a.barrier(0, range(1..2, 1..3), L::GENERAL, read);
                copy(layer);
            })
            .unwrap();
        assert_eq!(a.blits().is_ok(), fits, "layer {layer}");
    }
    // The other levels of the layers stay as they were.
    for (level, fits) in [(0, true), (1, false), (2, true)] {
        a.app
            .record(|| {
                a.prepare([L::GENERAL, L::GENERAL]);
                a.barrier(0, range(1..2, 1..3), L::GENERAL, read);
                a.barrier(0, range(level..level + 1, 0..LAYERS), L::GENERAL, read);
            })
            .unwrap();
        assert_eq!(a.blits().is_ok(), fits, "level {level}");
    }
}

#[test]
fn copies_and_blits_of_several_layers_go_from_layer_to_layer() {
    let a = Arrays::new();
    let [from, to] = a.images;
    let (read, write) = (L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL);
    let region = vk::ImageCopy::default()
        .src_subresource(layers(1, 0..2))
        .dst_subresource(layers(0, 2..4))
        .extent(vk::Extent3D {
            width: 10,
            height: 6,
            depth: 1,
        });
    let copy = |region| {
        a.app.record(|| unsafe {
            a.prepare([read, write]);
            let (api, cmd) = (&a.app.api, a.app.cmd);
            api.cmd_copy_image(cmd, from, read, to, write, &[region]);
        })
    };
    let moved = [
        [place(1, 0), place(0, 2)], //
        [place(1, 1), place(0, 3)],
    ];
    copy(region).unwrap();
    assert_eq!(a.blits().unwrap(), moved);
    for bad in [
        region.dst_subresource(layers(0, 2..3)),
        region.dst_subresource(layers(0, 3..5)),
        region.src_subresource(layers(1, 3..5)),
        region.src_subresource(layers(3, 0..2)),
        region
            .src_subresource(layers(1, 0..0))
            .dst_subresource(layers(0, 0..0)),
        region
            .src_subresource(layers(1, 0..1).layer_count(u32::MAX))
            .dst_subresource(layers(0, 0..1).layer_count(u32::MAX)),
    ] {
        assert!(copy(bad).is_err());
    }

    // The next level of all layers at once, inside one image.
    let end = |size: vk::Extent2D| vk::Offset3D {
        x: size.width as i32,
        y: size.height as i32,
        z: 1,
    };
    let half = |level: u32| vk::ImageBlit {
        src_subresource: layers(level, 0..LAYERS),
        src_offsets: [vk::Offset3D::default(), end(TEXELS[level as usize])],
        dst_subresource: layers(level + 1, 0..LAYERS),
        dst_offsets: [vk::Offset3D::default(), end(TEXELS[level as usize + 1])],
    };
    let blit = |region: vk::ImageBlit| {
        a.app.record(|| unsafe {
            a.prepare([read, L::GENERAL]);
            let level = region.dst_subresource.mip_level;
            a.barrier(0, range(level..level + 1, 0..LAYERS), read, write);
            let (api, cmd) = (&a.app.api, a.app.cmd);
            api.cmd_blit_image(cmd, from, read, from, write, &[region], vk::Filter::LINEAR);
        })
    };
    for level in 0..2 {
        blit(half(level)).unwrap();
        let moved: Vec<_> = (0..LAYERS)
            .map(|layer| [place(level, layer), place(level + 1, layer)])
            .collect();
        assert_eq!(a.blits().unwrap(), moved);
    }
    let sub = |region: vk::ImageBlit, src, dst| vk::ImageBlit {
        src_subresource: src,
        dst_subresource: dst,
        ..region
    };
    for bad in [
        sub(half(0), layers(0, 0..2), layers(1, 0..3)),
        sub(half(0), layers(0, 0..0), layers(1, 0..0)),
        sub(half(0), layers(0, 0..2), layers(1, 3..5)),
        // Layers 1 and 2 are read and written.
        vk::ImageBlit {
            src_subresource: layers(0, 0..3),
            dst_subresource: layers(0, 1..4),
            dst_offsets: half(0).src_offsets,
            ..half(0)
        },
    ] {
        assert!(blit(bad).is_err());
    }
}

#[test]
fn a_part_shares_its_layout_and_its_writes_with_the_image() {
    let a = Arrays::new();
    let whole = unsafe {
        let image = a.images[0].get().unwrap();
        let d = a.app.api.handle();
        image.binding(d, U::SAMPLED).unwrap().clone()
    };
    assert_eq!(whole.parts(), LEVELS * LAYERS);
    let part = whole.single(1, 2).unwrap();
    assert!(Arc::ptr_eq(&part, &whole.single(1, 2).unwrap()));
    assert!(whole.single(3, 0).is_err() && whole.single(0, 4).is_err());
    assert_eq!((part.size, part.stride), ([10, 6], 64));
    assert_eq!(part.backing.offset, place(1, 2));
    assert_eq!(part.range(), place(1, 2)..place(1, 2) + 384);
    assert_eq!((part.parts(), part.levels()), (1, 1));
    assert!(Arc::ptr_eq(&part, &part.single(0, 0).unwrap()));
    let (image, at) = part.place(0);
    assert!(Arc::ptr_eq(&image, &whole));
    assert_eq!(at, whole.part(1, 2));

    // Whoever samples either of them sees that the other one was written.
    let seen = |i: &image::Binding, last: &mut u64| {
        let new = i.writes() > *last;
        *last = i.writes();
        new
    };
    let mut last = [0; 2];
    for writer in [&whole, &part] {
        writer.written();
        assert!(seen(&whole, &mut last[0]) && seen(&part, &mut last[1]));
        assert!(!seen(&whole, &mut last[0]) && !seen(&part, &mut last[1]));
    }
    assert!(part.live());
    unsafe { a.app.api.destroy_image(a.images[0], None) };
    assert!(!part.live());
    let mut a = a;
    a.images[0] = vk::Image::null();
}
