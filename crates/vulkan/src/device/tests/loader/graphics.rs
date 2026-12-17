//! Capture at the last private ABI call, after the real shader compiler has
//! linked both SPIR-V stages. Never produce pixels or read mock BOs as DRM.
use super::*;
pub(super) mod direct;
pub(super) mod imageless;
pub(super) mod indirect;
pub(super) mod robust;
mod sampled;
use g31_abi::{Graphics, GraphicsDraw, GraphicsRegion, GraphicsTarget};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct Image {
    token: usize,
    offset: u64,
    pitch: u32,
    extent: [u32; 2],
    bgra: u32,
}
impl Image {
    fn capture(t: &GraphicsTarget) -> Self {
        Self {
            token: t.target.addr(),
            offset: t.target_offset,
            pitch: t.row_pitch,
            extent: [t.width, t.height],
            bgra: t.bgra,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Clear(Image, [u8; 4]),
    Clear4(Image, [u8; 4]),
    Rect(Image, g31_abi::AttachmentClear),
    Sample(sampled::Capture),
    Draw {
        vertex: u64,
        stride: u32,
        count: u32,
        coords: [[u32; 2]; 3],
        image: Image,
        load: Option<[u8; 4]>,
        coverage: Option<(u32, u32)>,
    },
    Resolve(Image, Image),
    Region(Image, Image, GraphicsRegion),
}
static LOGGED: Mutex<Vec<Event>> = Mutex::new(Vec::new());

fn log(event: Event) -> Token {
    LOGGED.lock().unwrap().push(event);
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

unsafe fn draw(program: Token, info: *const GraphicsDraw, coverage: Option<(u32, u32)>) -> Token {
    let Some(info) = (unsafe { info.as_ref() }) else {
        return ptr::null_mut();
    };
    if !info.target.is_null()
        && program.is_null()
        && info.vertices.is_null()
        && info.vertex_count == 0
        && matches!(coverage, None | Some((15, 0)))
        && let Some(color) = unsafe { info.clear.cast::<[u8; 4]>().as_ref() }
    {
        let clear = if coverage.is_some() {
            Event::Clear4
        } else {
            Event::Clear
        };
        return log(clear(
            Image {
                token: info.target.addr(),
                offset: info.target_offset,
                pitch: info.row_pitch,
                extent: [info.width, info.height],
                bgra: info.bgra,
            },
            *color,
        ));
    }
    if info.target.is_null()
        || info.vertices == info.target
        || program.is_null()
        || info.vertices.is_null()
        || info.vertex_count != 3
    {
        return ptr::null_mut();
    }
    // SAFETY: only this loader fixture installs these callbacks. create_bo
    // returns a boxed Vec, and no host mapping remains live during the draw.
    let vbo = unsafe { &*info.vertices.cast::<Vec<u8>>() };
    let mut coords = [[0; 2]; 3];
    for (i, xy) in coords.iter_mut().enumerate() {
        let Some(bytes) = (info.vertex_offset as usize)
            .checked_add(i * info.vertex_stride as usize)
            .and_then(|at| vbo.get(at..))
            .and_then(|bytes| bytes.first_chunk::<8>())
        else {
            return ptr::null_mut();
        };
        for (out, word) in xy.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *out = u32::from_ne_bytes(*word);
        }
    }
    robust::vertex(info.vertices);
    let image = Image {
        token: info.target.addr(),
        offset: info.target_offset,
        pitch: info.row_pitch,
        extent: [info.width, info.height],
        bgra: info.bgra,
    };
    log(Event::Draw {
        vertex: info.vertex_offset,
        stride: info.vertex_stride,
        count: info.vertex_count,
        coords,
        image,
        load: unsafe { info.clear.cast::<[u8; 4]>().as_ref() }.copied(),
        coverage,
    })
}

unsafe extern "C" fn submit(_: Token, program: Token, info: *const GraphicsDraw) -> Token {
    unsafe { draw(program, info, None) }
}

unsafe extern "C" fn submit4(
    _: Token,
    program: Token,
    info: *const GraphicsDraw,
    mask: u32,
    alpha: u32,
) -> Token {
    unsafe { draw(program, info, Some((mask, alpha))) }
}

unsafe extern "C" fn resolve4(
    _: Token,
    src: *const GraphicsTarget,
    dst: *const GraphicsTarget,
) -> Token {
    // SAFETY: the queue retains both target records and their allocations
    // through this call. Keep only the opaque identities and copied fields.
    let (Some(src), Some(dst)) = (unsafe { src.as_ref() }, unsafe { dst.as_ref() }) else {
        return ptr::null_mut();
    };
    if src.target.is_null() || dst.target.is_null() || src.target == dst.target {
        return ptr::null_mut();
    }
    log(Event::Resolve(Image::capture(src), Image::capture(dst)))
}

unsafe extern "C" fn resolve_region4(
    _: Token,
    src: *const GraphicsTarget,
    dst: *const GraphicsTarget,
    region: *const GraphicsRegion,
) -> Token {
    // SAFETY: the invocation retains both images and a copied rectangle.
    let (Some(src), Some(dst), Some(region)) =
        (unsafe { src.as_ref() }, unsafe { dst.as_ref() }, unsafe {
            region.as_ref()
        })
    else {
        return ptr::null_mut();
    };
    if src.target.is_null() || dst.target.is_null() || src.target == dst.target {
        return ptr::null_mut();
    }
    log(Event::Region(
        Image::capture(src),
        Image::capture(dst),
        *region,
    ))
}

unsafe extern "C" fn clear_attachment(
    _: Token,
    target: *const GraphicsTarget,
    op: *const g31_abi::AttachmentClear,
) -> Token {
    // SAFETY: the work item owns both inputs through this call.
    let (Some(target), Some(op)) = (unsafe { target.as_ref() }, unsafe { op.as_ref() }) else {
        return ptr::null_mut();
    };
    log(Event::Rect(Image::capture(target), *op))
}

pub(super) extern "C" fn table() -> *const Graphics {
    static GRAPHICS: OnceLock<g31_abi::GraphicsClear> = OnceLock::new();
    // SAFETY: negotiate the extended table before borrowing its compiler.
    let Some(api) = (unsafe {
        g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_COUNT_FEATURES)
            .and_then(|root| root.graphics_count())
    }) else {
        return ptr::null();
    };
    let api = &api.base.base.base;
    ptr::from_ref(GRAPHICS.get_or_init(|| g31_abi::GraphicsClear {
        clear_attachment,
        base: g31_abi::GraphicsCount {
            submit_count: indirect::submit_count,
            base: g31_abi::GraphicsIndirect {
                submit_indirect: indirect::submit,
                base: g31_abi::GraphicsIndexed {
                    gather: direct::indexed::gather,
                    base: g31_abi::GraphicsParameters {
                        compile_draw: direct::compile,
                        submit_draw: direct::submit,
                        base: Graphics {
                            compile: api.base.compile,
                            destroy: direct::destroy,
                            submit,
                            submit4,
                            resolve4,
                            resolve_region4,
                            sampled_binding: api.base.sampled_binding,
                            submit_sampled: sampled::submit,
                            blit_sampled: sampled::blit,
                            gpu_revision: crate::device::graphics::fixture_gpu_revision,
                        },
                    },
                },
            },
        },
    }))
    .cast()
}

fn expected(bgra: bool, token: usize, offset: u64) -> Image {
    assert_ne!(token, 0);
    Image {
        token,
        offset,
        pitch: 64,
        extent: [16, 8],
        bgra: bgra.into(),
    }
}
fn triangle(image: Image, coverage: Option<(u32, bool)>) -> Event {
    Event::Draw {
        // Nonzero memory and vertex binding offsets, firstVertex and
        // attribute offset must all be included exactly once.
        vertex: 32 + 8 + 12 + 4,
        stride: 12,
        count: 3,
        coords: [[-0.75f32, -0.75], [0.75, -0.75], [0., 0.625]].map(|v| v.map(f32::to_bits)),
        image,
        load: Some([0, 255, 0, 255]),
        coverage: coverage.map(|(mask, alpha)| (mask, alpha.into())),
    }
}

pub(super) fn event_count() -> usize {
    LOGGED.lock().unwrap().len()
}
pub(super) fn timed(dynamic: bool) {
    let events = std::mem::take(&mut *LOGGED.lock().unwrap());
    let [Event::Clear(c, clear), Event::Draw { image, .. }] = events.as_slice() else {
        panic!("expected one clear followed by a draw: {events:?}")
    };
    assert_eq!(c, image);
    assert_eq!(*clear, [0, 255, 0, 255]);
    let mut expected = triangle(expected(dynamic, image.token, 64), None);
    let Event::Draw { load, .. } = &mut expected else {
        unreachable!()
    };
    *load = None;
    assert_eq!(events[1], expected);
}
pub(super) fn promoted() {
    let events = std::mem::take(&mut *LOGGED.lock().unwrap());
    assert_eq!(events.len(), 2);
    for (event, dynamic) in events.into_iter().zip([false, true]) {
        let Event::Draw { image, .. } = event else {
            panic!("missing cached draw")
        };
        assert_eq!(event, triangle(expected(dynamic, image.token, 64), None));
    }
}

pub(super) unsafe fn exercise(device: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr, dynamic: bool) {
    for name in [
        c"vkCreateGraphicsPipelines",
        c"vkCmdBindVertexBuffers",
        c"vkCmdDraw",
        c"vkCmdClearAttachments",
        c"vkCmdBeginRendering",
        c"vkCmdEndRendering",
        c"vkCmdBeginRenderPass",
        c"vkCmdEndRenderPass",
        c"vkCmdResolveImage",
        c"vkCmdResolveImage2",
    ] {
        assert!(
            unsafe { gpa(device, name.as_ptr()) }.is_some(),
            "missing {name:?}"
        );
    }
    let api = unsafe {
        ash::Device::load_with(
            |n| gpa(device, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    };
    super::super::draw::exercise(&api, dynamic, false, 1);
    let got = std::mem::take(&mut *LOGGED.lock().unwrap());
    let [Event::Draw { image, .. }] = got.as_slice() else {
        panic!("single-sample calls {got:?}")
    };
    assert_eq!(got, [triangle(expected(dynamic, image.token, 64), None)]);
    use super::super::draw::msaa;
    for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
        msaa::exercise(&api, dynamic, format, msaa::Mode::Attachment, false, 1);
        let bgra = format == vk::Format::B8G8R8A8_UNORM;
        let got = std::mem::take(&mut *LOGGED.lock().unwrap());
        let [_, Event::Resolve(src, first), _, Event::Resolve(_, second)] = got.as_slice() else {
            panic!("four-sample calls {got:?}")
        };
        assert_ne!(first.token, second.token);
        let source = expected(bgra, src.token, 128);
        assert_eq!(
            got,
            [
                triangle(source, Some(msaa::PASSES[0])),
                Event::Resolve(source, expected(bgra, first.token, 64)),
                triangle(source, Some(msaa::PASSES[1])),
                Event::Resolve(source, expected(bgra, second.token, 64)),
            ]
        );
        msaa::exercise(&api, dynamic, format, msaa::Mode::Regions, false, 1);
        let got = std::mem::take(&mut *LOGGED.lock().unwrap());
        let [_, Event::Region(src, dst, _), _] = got.as_slice() else {
            panic!("region resolve calls {got:?}");
        };
        let source = expected(bgra, src.token, 128);
        let destination = Image {
            pitch: 128,
            extent: [23, 13],
            ..expected(bgra, dst.token, 64)
        };
        let [a, b] = msaa::REGIONS.map(|r| {
            Event::Region(
                source,
                destination,
                GraphicsRegion {
                    src: r.src,
                    dst: r.dst,
                    extent: r.extent,
                },
            )
        });
        assert_eq!(got, [triangle(source, Some(msaa::PASSES[0])), a, b]);
        for multi in [false, true] {
            msaa::exercise_attachments(&api, dynamic, format, multi, false, 1);
            check_clear_replay(multi, bgra);
        }
        let label = if bgra { "BGRA8" } else { "RGBA8" };
        eprintln!(
            "loader vkCmdClearAttachments dynamic={dynamic}, format={label}, 1x and 4x A/B/A callbacks verified"
        );
    }
    sampled::exercise(&api, dynamic);
    unsafe { api.destroy_device(None) };
    eprintln!("loader dynamic={dynamic}, 4x draw and resolve callbacks verified");
    let command = if dynamic {
        "vkCmdResolveImage2"
    } else {
        "vkCmdResolveImage"
    };
    eprintln!("loader command={command}, 4x region callbacks verified");
}

fn check_clear_replay(multi: bool, bgra: bool) {
    let got = std::mem::take(&mut *LOGGED.lock().unwrap());
    let Event::Rect(target, _) = got[1] else {
        panic!("missing first rectangle")
    };
    let image = expected(bgra, target.token, if multi { 128 } else { 64 });
    let mut want = Vec::new();
    for value in [0, 255, 0] {
        let clear = if multi { Event::Clear4 } else { Event::Clear };
        let rect = |rect, color| {
            Event::Rect(
                image,
                g31_abi::AttachmentClear {
                    rect,
                    color,
                    samples: if multi { 4 } else { 1 },
                },
            )
        };
        let mut draw = triangle(image, multi.then_some((5, false)));
        let Event::Draw { load, .. } = &mut draw else {
            unreachable!()
        };
        *load = None;
        want.extend([
            clear(image, [0, 255, 0, 255]),
            rect([4, 1, 6, 5], [255, 0, value, 255]),
            draw,
            rect([5, 2, 2, 3], [0, value, 255, 255]),
            rect([15, 7, 1, 1], [0, value, 255, 255]),
        ]);
        if multi {
            let Event::Resolve(_, dst) = got[5] else {
                panic!("missing resolve")
            };
            want.push(Event::Resolve(image, expected(bgra, dst.token, 64)));
        }
    }
    assert_eq!(got, want);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
}
