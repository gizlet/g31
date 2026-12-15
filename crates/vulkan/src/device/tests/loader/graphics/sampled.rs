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
