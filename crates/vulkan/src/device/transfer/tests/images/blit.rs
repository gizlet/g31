//! Blits reach the Vulkan graphics entry point with test BO tokens. No
//! submission callback in this table can reach the resident core.
use super::*;
use g31_abi::{
    Graphics, GraphicsBlit, GraphicsDraw, GraphicsMip, GraphicsRegion, GraphicsSampling,
    GraphicsTarget,
};
use vk::{Filter, ImageBlit};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) struct Call {
    src: usize,
    dst: usize,
    input: GraphicsMip,
    source: [u32; 3],
    output: (u64, u32, [u32; 2], u32),
    filter: u32,
    region: GraphicsBlit,
}

unsafe extern "C" fn blit(
    device: Token,
    source: *const GraphicsSampling,
    target: *const GraphicsTarget,
    region: *const GraphicsBlit,
) -> Token {
    // SAFETY: Vulkan holds these records and the fixture's token through
    // this call. Copy all observed fields before returning a test fence.
    let (s, d, region, log) = unsafe { (&*source, &*target, *region, &*device.cast::<Log>()) };
    if s.level_count != 1
        || s.levels.is_null()
        || !s.levels.is_aligned()
        || s.source.is_null()
        || d.target.is_null()
        || s.min_filter != s.mag_filter
        || s.address_mode_u != 2
        || s.address_mode_v != 2
        || s.mipmap_mode != 0
        || s.min_lod != 0.
        || s.max_lod != 0.
        || s.mip_lod_bias != 0.
        || s.samples != 1
        || s.sample_mask != 1
        || s.alpha_to_coverage != 0
    {
        return ptr::null_mut();
    }
    let mut trace = log.lock().unwrap();
    trace.blits.push(Call {
        src: s.source.addr(),
        dst: d.target.addr(),
        input: unsafe { *s.levels },
        source: [s.width, s.height, s.format],
        output: (d.target_offset, d.row_pitch, [d.width, d.height], d.bgra),
        filter: s.min_filter,
        region,
    });
    trace.overlap |= std::mem::replace(&mut trace.active, true);
    trace.fences += 1;
    token(log.clone())
}

pub(in super::super) extern "C" fn table() -> *const Graphics {
    unsafe extern "C" fn draw(_: Token, _: Token, _: *const GraphicsDraw) -> Token {
        ptr::null_mut()
    }
    unsafe extern "C" fn draw4(
        _: Token,
        _: Token,
        _: *const GraphicsDraw,
        _: u32,
        _: u32,
    ) -> Token {
        ptr::null_mut()
    }
    unsafe extern "C" fn sample(
        _: Token,
        _: Token,
        _: *const GraphicsDraw,
        _: *const GraphicsSampling,
    ) -> Token {
        ptr::null_mut()
    }
    unsafe extern "C" fn resolve(
        _: Token,
        _: *const GraphicsTarget,
        _: *const GraphicsTarget,
    ) -> Token {
        ptr::null_mut()
    }
    unsafe extern "C" fn region(
        _: Token,
        _: *const GraphicsTarget,
        _: *const GraphicsTarget,
        _: *const GraphicsRegion,
    ) -> Token {
        ptr::null_mut()
    }
    static TABLE: OnceLock<Graphics> = OnceLock::new();
    // The compiler uses actual program handles only. Every operation that
    // accepts device or memory handles is intercepted above.
    let Some(original) = (unsafe {
        g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_TABLE_FEATURES)
            .and_then(|api| (api.graphics)().as_ref())
    }) else {
        return ptr::null();
    };
    TABLE.get_or_init(|| Graphics {
        compile: original.compile,
        destroy: original.destroy,
        sampled_binding: original.sampled_binding,
        submit: draw,
        submit4: draw4,
        submit_sampled: sample,
        resolve4: resolve,
        resolve_region4: region,
        blit_sampled: blit,
        gpu_revision: crate::device::graphics::fixture_gpu_revision,
    })
}

fn chain(f: F) -> vk::ImageCreateInfo<'static> {
    desc(f, 37, 19)
        .tiling(vk::ImageTiling::OPTIMAL)
        .mip_levels(4)
}
fn corners([x, y, u, v]: [i32; 4]) -> [vk::Offset3D; 2] {
    [offset(x, y), vk::Offset3D { x: u, y: v, z: 1 }]
}
fn region(a: u32, b: u32, src: [i32; 4], dst: [i32; 4]) -> ImageBlit {
    ImageBlit::default()
        .src_subresource(layers().mip_level(a))
        .dst_subresource(layers().mip_level(b))
        .src_offsets(corners(src))
        .dst_offsets(corners(dst))
}
fn transition(c: &Client, img: vk::Image, mip: u32, old: L, new: L) {
    let barriers = [vk::ImageMemoryBarrier::default()
        .image(img)
        .subresource_range(range().base_mip_level(mip))
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(if old == L::UNDEFINED {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ
        })
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
    unsafe {
        c.api.cmd_pipeline_barrier(
            c.cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }
}
fn encode(c: &Client, modern: bool, img: vk::Image, regions: &[ImageBlit], filter: Filter) {
    unsafe {
        if modern {
            let mut entries: Vec<_> = regions
                .iter()
                .map(|r| {
                    vk::ImageBlit2::default()
                        .src_subresource(r.src_subresource)
                        .dst_subresource(r.dst_subresource)
                        .src_offsets(r.src_offsets)
                        .dst_offsets(r.dst_offsets)
                })
                .collect();
            c.api.cmd_blit_image2(
                c.cmd,
                &vk::BlitImageInfo2::default()
                    .src_image(img)
                    .src_image_layout(READ)
                    .dst_image(img)
                    .dst_image_layout(WRITE)
                    .regions(&entries)
                    .filter(filter),
            );
            entries.fill(vk::ImageBlit2::default());
            let _ = std::hint::black_box(entries);
        } else {
            c.api
                .cmd_blit_image(c.cmd, img, READ, img, WRITE, regions, filter);
        }
    }
}

#[test]
fn both_blit_commands_capture_and_replay_disjoint_mips_flips_and_filter_state() {
    for modern in [false, true] {
        let mut c = Client::new(true);
        let img = c.image(chain(F::B8G8R8A8_UNORM), 128);
        let src = [35, 2, 3, 17];
        let dst = [1, 9, 16, 1];
        let mut first = [region(0, 1, src, dst)];
        c.begin();
        transition(&c, img, 0, L::UNDEFINED, READ);
        transition(&c, img, 1, L::UNDEFINED, WRITE);
        encode(&c, modern, img, &first, Filter::LINEAR);
        first.fill(ImageBlit::default());
        let _ = std::hint::black_box(first);
        transition(&c, img, 1, WRITE, READ);
        transition(&c, img, 2, L::UNDEFINED, WRITE);
        // Equal source x selects a single column, which is legal for blits.
        encode(
            &c,
            !modern,
            img,
            &[region(1, 2, [10, 9, 10, 0], [9, 0, 0, 4])],
            Filter::NEAREST,
        );
        c.finish();
        assert!(c.trace().blits.is_empty());
        c.run();
        c.run();
        let trace = c.trace();
        assert!(!trace.overlap && trace.events.is_empty());
        assert_eq!(trace.blits.len(), 4);
        let id = trace.blits[0].src;
        assert_ne!(id, 0);
        // Mip 0 has 19 rows of 192 B, mip 1 has 9 rows of 128 B.
        let a = Call {
            src: id,
            dst: id,
            input: GraphicsMip {
                offset: 128,
                row_pitch: 192,
                reserved: 0,
            },
            source: [37, 19, 44],
            output: (3776, 128, [18, 9], 1),
            filter: 1,
            region: GraphicsBlit { src, dst },
        };
        let b = Call {
            src: id,
            dst: id,
            input: GraphicsMip {
                offset: 3776,
                row_pitch: 128,
                reserved: 0,
            },
            source: [18, 9, 44],
            output: (4928, 64, [9, 4], 1),
            filter: 0,
            region: GraphicsBlit {
                src: [10, 9, 10, 0],
                dst: [9, 0, 0, 4],
            },
        };
        assert_eq!(trace.blits, [a.clone(), b.clone(), a, b]);
    }
}

#[test]
fn blit_layout_failure_rolls_back_every_transition_before_any_callback() {
    let mut c = Client::new(true);
    let img = c.image(chain(RGBA), 64);
    let r = region(0, 1, [1, 0, 36, 19], [0, 0, 18, 9]);
    c.begin();
    transition(&c, img, 0, L::UNDEFINED, WRITE);
    transition(&c, img, 1, L::UNDEFINED, READ);
    c.finish();
    c.run();
    for missing_source in [true, false] {
        c.begin();
        if missing_source {
            transition(&c, img, 1, READ, WRITE);
        } else {
            transition(&c, img, 0, WRITE, READ);
        }
        encode(&c, missing_source, img, &[r], Filter::LINEAR);
        c.finish();
        assert!(c.submit().is_err());
        assert!(c.trace().blits.is_empty());
    }
    // Both old layouts must remain unchanged after rejected submissions.
    c.begin();
    transition(&c, img, 0, WRITE, READ);
    transition(&c, img, 1, READ, WRITE);
    encode(&c, false, img, &[r], Filter::LINEAR);
    c.finish();
    c.run();
    assert_eq!(c.trace().blits.len(), 1);
    unsafe {
        c.api.destroy_image(c.images.pop().unwrap(), None);
    }
    assert!(c.submit().is_err());
    assert_eq!(c.trace().blits.len(), 1);
}

#[test]
fn blit_checks_the_full_level_union_in_either_order_and_rejects_bad_corners() {
    let mut c = Client::new(true);
    let img = c.image(chain(RGBA), 64);
    let compressed = c.image(chain(F::BC3_UNORM_BLOCK), 128);
    let srgb = c.image(chain(F::R8G8B8A8_SRGB), 128);
    let invalid = c.image(chain(RGBA).usage(ImageUsage::TRANSFER_SRC), 128);
    let first = region(0, 1, [0, 0, 8, 8], [0, 0, 4, 4]);
    let second = region(1, 2, [0, 0, 8, 8], [1, 1, 4, 4]);
    for modern in [false, true] {
        for entries in [[first, second], [second, first]] {
            c.reject(|_, _| encode(&c, modern, img, &entries, Filter::LINEAR));
        }
        for bad in [
            first.src_offsets(corners([-1, 0, 2, 4])),
            first.src_offsets(corners([0, 0, 38, 19])),
            first.dst_offsets(corners([0, 0, 4, 10])),
            first.dst_offsets(corners([1, 1, 1, 4])),
            first.dst_offsets(corners([2, 2, 5, 2])),
            first.dst_subresource(layers().mip_level(4)),
            first.src_subresource(layers().mip_level(u32::MAX)),
            first.dst_subresource(layers().mip_level(1).layer_count(2)),
            first.src_subresource(layers().aspect_mask(vk::ImageAspectFlags::DEPTH)),
            first.src_offsets([offset(0, 0), offset(8, 8)]),
        ] {
            c.reject(|_, _| encode(&c, modern, img, &[bad], Filter::LINEAR));
        }
        c.reject(|_, _| encode(&c, modern, img, &[], Filter::NEAREST));
        c.reject(|_, _| encode(&c, modern, img, &[first], Filter::from_raw(9)));
    }
    for dst in [compressed, srgb, invalid] {
        c.reject(|api, cmd| unsafe {
            api.cmd_blit_image(cmd, img, READ, dst, WRITE, &[first], Filter::LINEAR)
        });
    }
    c.reject(|api, cmd| unsafe {
        api.cmd_blit_image(cmd, img, WRITE, img, WRITE, &[first], Filter::NEAREST)
    });
    assert!(c.trace().blits.is_empty());
    // Independent targets in one command are legal even in reverse order.
    c.begin();
    transition(&c, img, 0, L::UNDEFINED, READ);
    transition(&c, img, 1, L::UNDEFINED, WRITE);
    transition(&c, img, 2, L::UNDEFINED, WRITE);
    encode(
        &c,
        true,
        img,
        &[first.dst_subresource(layers().mip_level(2)), first],
        Filter::NEAREST,
    );
    c.finish();
    c.run();
    let log = c.trace();
    assert_eq!(log.blits.len(), 2);
    assert_eq!(log.blits[0].output, (4864, 64, [9, 4], 0));
    assert_eq!(log.blits[1].output, (3712, 128, [18, 9], 0));
}
