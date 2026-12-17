//! Capture the last ABI boundary, without producing surrogate pixels.
use super::*;
use g31_abi::{GraphicsBlit, GraphicsMip, GraphicsSampling};
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Capture {
    pub source: usize,
    pub image: Image,
    pub format: u32,
    pub extent: [u32; 2],
    pub levels: Vec<GraphicsMip>,
    pub filters: [u32; 3],
    pub wrap: [u32; 2],
    pub lod: [u32; 3],
    pub vertex: Option<(u64, u32, u32, usize)>,
    pub blit: Option<GraphicsBlit>,
}

fn check(c: &Capture, format: vk::Format, base: u64, mip: u64, linear: bool) {
    assert_ne!(c.source, 0);
    assert_ne!(c.image.token, 0);
    assert_ne!(c.source, c.image.token);
    assert_eq!(c.format, format.as_raw() as u32);
    assert_eq!(c.image, expected(false, c.image.token, 64));
    let f = u32::from(linear);
    assert_eq!(c.filters, [f, f, 0]);
    assert_eq!(c.wrap, [2, 2]);
    assert_eq!(c.lod, [0; 3]);
    let level = |offset| GraphicsMip {
        offset,
        row_pitch: 64,
        reserved: 0,
    };
    if linear {
        assert_eq!(c.extent, [4, 2]);
        assert_eq!(c.levels, [level(mip)]);
    } else {
        assert_eq!(c.extent, [9, 5]);
        if c.blit.is_some() {
            assert_eq!(c.levels, [level(base)]);
        } else {
            assert_eq!(c.levels, [level(base), level(mip)]);
        }
    }
}

pub(super) fn exercise(d: &ash::Device, dynamic: bool) {
    use super::super::super::draw::sampled as workload;
    use super::super::transfer;
    // transfer::exercise has already inspected the compute fixture's log.
    transfer::discard_checked();
    let mut formats = 0;
    for token in [37, 43, 44, 50]
        .into_iter()
        .chain(131..=142)
        .chain(147..=184)
    {
        let f = vk::Format::from_raw(token);
        let (bw, bh, size) = match token {
            37 | 43 | 44 | 50 => (1u64, 1u64, 4u64),
            131..=134 | 139 | 140 | 147..=150 | 153 | 154 => (4, 4, 8),
            157..=184 => {
                let (x, y) = [
                    (4, 4),
                    (5, 4),
                    (5, 5),
                    (6, 5),
                    (6, 6),
                    (8, 5),
                    (8, 6),
                    (8, 8),
                    (10, 5),
                    (10, 6),
                    (10, 8),
                    (10, 10),
                    (12, 10),
                    (12, 12),
                ][(token - 157) as usize / 2];
                (x, y, 16)
            }
            _ => (4, 4, 16),
        };
        let base = 128;
        let mip = base + 5u64.div_ceil(bh) * 64;
        for (blit, late) in [(false, false), (true, false), (false, true)] {
            if late {
                if f != vk::Format::R8G8B8A8_UNORM {
                    continue;
                }
                // SAFETY: this loader device enables sampled-image update-after-bind,
                // and its single memory type provides coherent host access.
                unsafe { workload::late(d, dynamic, 1) };
            } else if blit {
                workload::blit(d, dynamic, f, false, 1);
            } else {
                workload::exercise(d, dynamic, f, false, 1);
            }
            let got = std::mem::take(&mut *LOGGED.lock().unwrap());
            if blit {
                let [Event::Sample(c)] = got.as_slice() else {
                    panic!("blit {token} {got:?}")
                };
                check(c, f, base, mip, false);
                assert_eq!(c.vertex, None);
                assert_eq!(
                    c.blit,
                    Some(GraphicsBlit {
                        src: [9, 0, 0, 5],
                        dst: [1, 7, 15, 1]
                    })
                );
            } else {
                let [Event::Sample(first), Event::Sample(second)] = got.as_slice() else {
                    panic!("draw {token} {got:?}")
                };
                assert_eq!(first.source, second.source);
                let vertices = first.vertex.unwrap().3;
                assert_ne!(vertices, 0);
                assert_ne!(first.image.token, second.image.token);
                for (draw, linear) in [(first, false), (second, true)] {
                    check(draw, f, base, mip, linear);
                    assert_eq!(draw.vertex, Some((1088, 8, 3, vertices)));
                    assert_eq!(draw.image.token == vertices, late && !linear);
                    assert!(draw.blit.is_none());
                }
            }
            let copies = transfer::take_copies();
            for (w, h, offset, origin) in [(9u64, 5u64, base, 128), (4, 2, mip, 448)] {
                let active = w.div_ceil(bw) * size;
                for row in 0..h.div_ceil(bh) {
                    let src = origin + row * (active + size);
                    let dst = offset + row * 64;
                    assert!(
                        copies.contains(&(src, dst, active)),
                        "upload {token} {copies:?}"
                    );
                    assert!(
                        copies.contains(&(dst, src, active)),
                        "download {token} {copies:?}"
                    );
                }
            }
        }
        formats += 1;
    }
    assert_eq!(formats, 54);
    eprintln!("loader dynamic={dynamic}, sampled update after recording verified");
    eprintln!(
        "loader dynamic={dynamic}, sampled views, transfers and blits verified for {formats} formats"
    );
}
unsafe fn record(
    s: &GraphicsSampling,
    image: Image,
    vertex: Option<(u64, u32, u32, usize)>,
    blit: Option<GraphicsBlit>,
) -> Token {
    if s.source.is_null() || s.levels.is_null() || !(1..=15).contains(&s.level_count) {
        return ptr::null_mut();
    }
    // SAFETY: these mip records are borrowed through the ABI call.
    let levels = unsafe { std::slice::from_raw_parts(s.levels, s.level_count as usize) }.to_vec();
    log(Event::Sample(Capture {
        source: s.source.addr(),
        image,
        format: s.format,
        extent: [s.width, s.height],
        levels,
        filters: [s.min_filter, s.mag_filter, s.mipmap_mode],
        wrap: [s.address_mode_u, s.address_mode_v],
        lod: [s.min_lod, s.max_lod, s.mip_lod_bias].map(f32::to_bits),
        vertex,
        blit,
    }))
}
pub(super) unsafe extern "C" fn submit(
    _: Token,
    pipeline: Token,
    draw: *const GraphicsDraw,
    src: *const GraphicsSampling,
) -> Token {
    let (Some(d), Some(s)) = (unsafe { draw.as_ref() }, unsafe { src.as_ref() }) else {
        return ptr::null_mut();
    };
    if pipeline.is_null() || d.vertices.is_null() || d.target.is_null() {
        return ptr::null_mut();
    }
    let target = Image {
        token: d.target.addr(),
        offset: d.target_offset,
        pitch: d.row_pitch,
        extent: [d.width, d.height],
        bgra: d.bgra,
    };
    unsafe {
        record(
            s,
            target,
            Some((
                d.vertex_offset,
                d.vertex_stride,
                d.vertex_count,
                d.vertices.addr(),
            )),
            None,
        )
    }
}
pub(super) unsafe extern "C" fn blit(
    _: Token,
    src: *const GraphicsSampling,
    dst: *const GraphicsTarget,
    region: *const GraphicsBlit,
) -> Token {
    let (Some(src), Some(dst), Some(region)) =
        (unsafe { src.as_ref() }, unsafe { dst.as_ref() }, unsafe {
            region.as_ref()
        })
    else {
        return ptr::null_mut();
    };
    unsafe { record(src, Image::capture(dst), None, Some(*region)) }
}

pub(super) unsafe fn scissored(
    program: Token,
    info: *const GraphicsDraw,
    clip: g31_abi::ScissoredDraw,
    src: *const GraphicsSampling,
) -> Token {
    // SAFETY: the queue owns the draw and the sampler for the duration of this call.
    let (Some(d), Some(s)) = (unsafe { info.as_ref() }, unsafe { src.as_ref() }) else {
        return ptr::null_mut();
    };
    if d.vertices.is_null()
        || !d.clear.is_null()
        || (d.vertex_offset, d.vertex_stride, d.vertex_count) != (64, 8, 3)
        || (s.samples, s.sample_mask, s.alpha_to_coverage) != (1, 1, 0)
    {
        return ptr::null_mut();
    }
    // SAFETY: the recorder owns this scratch vector, filled by the preceding gather.
    let vbo = unsafe { &*d.vertices.cast::<Vec<u8>>() };
    let Some(bytes) = vbo.get(64..88) else {
        return ptr::null_mut();
    };
    let points = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let at = i * 8 + j * 4;
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
        })
    });
    LOGGED.lock().unwrap().push(Event::Partial(clip, points));
    unsafe { submit(ptr::null_mut(), program, info, src) }
}

pub(super) fn partial(d: &ash::Device, dynamic: bool) {
    use super::super::super::draw::sampled as workload;
    for (format, label) in [
        (vk::Format::R8G8B8A8_UNORM, "RGBA8"),
        (vk::Format::B8G8R8A8_UNORM, "BGRA8"),
    ] {
        direct::indexed::sampled_pass(|| workload::partial(d, dynamic, format, false, 1));
        let log = std::mem::take(&mut *LOGGED.lock().unwrap());
        assert_eq!(log.len(), 24);
        let mut targets = [0usize; 2];
        for (i, step) in log.as_chunks::<4>().0.iter().enumerate() {
            let [
                Event::Rect(image, clear),
                Event::Gather(data, scratch, g),
                Event::Partial(clip, vertices),
                Event::Sample(sample),
            ] = step
            else {
                panic!("wrong sampled order {step:?}")
            };
            let mip = i % 2;
            let (at, base, instance) = [(1266, -2, 1), (1272, 1, 2)][mip];
            if i < 2 {
                targets[mip] = image.token;
            }
            assert_eq!(targets[mip], image.token);
            assert_eq!(*image, sample.image);
            assert_eq!(
                *clear,
                g31_abi::AttachmentClear {
                    rect: [2, 1, 12, 6],
                    color: [0, 255, 0, 255],
                    samples: 1
                }
            );
            assert_eq!(
                *g,
                g31_abi::VertexGather {
                    index_offset: at,
                    vertex_offset: 1088,
                    vertex_bytes: 1024,
                    width: 2,
                    count: 3,
                    base,
                    attribute: 0,
                    stride: 8,
                    robust: 0
                }
            );
            assert_ne!(data, scratch);
            assert_ne!(*scratch, image.token);
            assert_eq!(
                clip.rect,
                if dynamic { [3, 2, 10, 4] } else { [4, 2, 8, 4] }
            );
            assert_eq!(
                clip.values,
                g31_abi::DrawValues {
                    base_vertex: base as u32,
                    base_instance: instance,
                    draw_index: 0,
                    samples: 1,
                    sample_mask: 1,
                    alpha_to_coverage: 0
                }
            );
            let x = if i / 2 == 1 { 0f32 } else { -1f32 };
            assert_eq!(
                *vertices,
                [[x, -1.], [x + 4., -1.], [x, 3.]].map(|v| v.map(f32::to_bits))
            );
            check(sample, format, 128, 448, mip == 1);
            assert_eq!(sample.vertex, Some((64, 8, 3, *scratch)));
            assert!(sample.blit.is_none());
        }
        assert_ne!(targets[0], targets[1]);
        let transfers = super::super::transfer::take_copies();
        assert_eq!(transfers.len(), 3 * (7 + 16 + 7 + 16));
        eprintln!(
            "loader partial indexed sampler dynamic={dynamic}, format={label}, A/B/A gathers and callbacks verified"
        );
    }
}
