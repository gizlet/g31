//! Diagnostic Vulkan graphics. Compiled programs stay in this DSO. Only
//! immutable command fields and live buffer tokens cross the private ABI.
use g31_abi::{Graphics, GraphicsDraw, GraphicsRegion, GraphicsTarget, Handle, allocate, release};
use g31_compiler::graphics::{
    DrawParameters, Program, link_spirv, link_spirv_with_draw_parameters,
};
use g31_linux::{Buffer, ColorAttachment, Device, MemoryKind, ResolveRegion, VertexBatch};
use std::{
    ffi::{CStr, c_char},
    ptr::null_mut,
};
mod indexed;
mod indirect;
mod sampling;
mod vk_fast;

const TABLE: Graphics = Graphics {
    compile: compile_program::<false>,
    destroy,
    submit,
    submit4,
    resolve4,
    resolve_region4,
    sampled_binding: sampling::sampled_binding,
    submit_sampled: sampling::submit_sampled,
    blit_sampled: sampling::blit_sampled,
    gpu_revision,
};
const INDEXED: g31_abi::GraphicsIndexed = g31_abi::GraphicsIndexed {
    base: g31_abi::GraphicsParameters {
        base: TABLE,
        compile_draw: compile_program::<true>,
        submit_draw,
    },
    gather: indexed::gather,
};
const INDIRECT: g31_abi::GraphicsIndirect = g31_abi::GraphicsIndirect {
    base: INDEXED,
    submit_indirect: indirect::submit,
};
const COUNT: g31_abi::GraphicsCount = g31_abi::GraphicsCount {
    base: INDIRECT,
    submit_count: indirect::submit_count,
};
const CLEAR: g31_abi::GraphicsClear = g31_abi::GraphicsClear {
    base: COUNT,
    clear_attachment,
};
const SCISSOR: g31_abi::GraphicsScissor = g31_abi::GraphicsScissor {
    base: CLEAR,
    submit_scissored,
};
const VK: g31_abi::GraphicsVk = g31_abi::GraphicsVk {
    base: SCISSOR,
    compile_vk: vk_fast::compile_vk,
    destroy_vk_program: vk_fast::destroy_vk_program,
    program_vk_info: vk_fast::program_vk_info,
    create_vk_session: vk_fast::create_vk_session,
    destroy_vk_session: vk_fast::destroy_vk_session,
    wait_vk_session: vk_fast::wait_vk_session,
    submit_vk_pass: vk_fast::submit_vk_pass,
    blit_vk_image: vk_fast::blit_vk_image,
    copy_vk_image_buffer: vk_fast::copy_vk_image_buffer,
    afbc_bytes: vk_fast::afbc_bytes,
    mark_image_afbc: vk_fast::mark_image_afbc,
};
const VK_MSAA: g31_abi::GraphicsVkMsaa = g31_abi::GraphicsVkMsaa {
    base: VK,
    submit_vk_pass_msaa4: vk_fast::submit_vk_pass_msaa4,
};
const VK_TILE_RESOLVE: g31_abi::GraphicsVkTileResolve = g31_abi::GraphicsVkTileResolve {
    base: VK_MSAA,
    submit_vk_tile_resolve4: vk_fast::submit_vk_tile_resolve4,
};
const VK_DEPTH_CLEAR: g31_abi::GraphicsVkDepthClear = g31_abi::GraphicsVkDepthClear {
    base: VK_TILE_RESOLVE,
    submit_vk_depth_clears: vk_fast::submit_vk_depth_clears,
};
const VK_MARK: g31_abi::GraphicsVkMark = g31_abi::GraphicsVkMark {
    base: VK_DEPTH_CLEAR,
    mark_vk_session: vk_fast::mark_vk_session,
    poll_vk_mark: vk_fast::poll_vk_mark,
    destroy_vk_mark: vk_fast::destroy_vk_mark,
};
const VK_COUNT: g31_abi::GraphicsVkCount = g31_abi::GraphicsVkCount {
    base: VK_MARK,
    create_vk_counter: vk_fast::create_vk_counter,
    submit_vk_counted_pass: vk_fast::submit_vk_counted_pass,
    read_vk_counter: vk_fast::read_vk_counter,
    destroy_vk_counter: vk_fast::destroy_vk_counter,
};
const VK_CLEAR_WORDS: g31_abi::GraphicsVkClearWords = g31_abi::GraphicsVkClearWords {
    base: VK_COUNT,
    set_vk_clear_words: vk_fast::set_vk_clear_words,
};
const VK_KERNELS: g31_abi::GraphicsVkKernels = g31_abi::GraphicsVkKernels {
    base: VK_CLEAR_WORDS,
    compile_vk_kernel: vk_fast::compile_vk_kernel,
    vk_kernel_info: vk_fast::vk_kernel_info,
    destroy_vk_kernel: vk_fast::destroy_vk_kernel,
    dispatch_vk: vk_fast::dispatch_vk,
    read_vk_buffer: vk_fast::read_vk_buffer,
};
static VK_STEPS: g31_abi::GraphicsVkSteps = g31_abi::GraphicsVkSteps {
    base: VK_KERNELS,
    submit_vk_steps: vk_fast::submit_vk_steps,
    transfer_vk: vk_fast::transfer_vk,
    image_to_rows: vk_fast::image_to_rows,
    vk_program_buffers: vk_fast::vk_program_buffers,
    mix_vk_image: vk_fast::mix_vk_image,
    own_vk_jobs,
    collect_vk_passes: vk_fast::collect_vk_passes,
    compressed_depths: vk_fast::compressed_depths,
    mark_compressed_depths: vk_fast::mark_compressed_depths,
    has_cached_memory,
    create_cached,
    sync_cached,
};

extern "C" fn own_vk_jobs(begin: bool) {
    g31_linux::OwnJobs::set(begin);
}

unsafe extern "C" fn has_cached_memory(device: Handle) -> bool {
    // SAFETY: the caller lends its device.
    unsafe { device.cast::<Device>().as_ref() }.is_some_and(Device::has_cached_memory)
}

unsafe extern "C" fn create_cached(device: Handle, bytes: u32) -> Handle {
    // SAFETY: the caller lends its device.
    let Some(device) = (unsafe { device.cast::<Device>().as_ref() }) else {
        return null_mut();
    };
    let memory = device.allocate(bytes, MemoryKind::Cached);
    memory.map_or(null_mut(), |bo| allocate(bo).cast())
}

unsafe extern "C" fn sync_cached(memory: Handle, offset: u64, bytes: u64, again: bool) -> i32 {
    // SAFETY: the caller lends a buffer.
    let memory = unsafe { memory.cast::<Buffer>().as_ref() };
    match memory.map(|bo| bo.sync_client(offset, bytes, again)) {
        Some(Ok(())) => 0,
        _ => -1,
    }
}

pub extern "C" fn table() -> *const Graphics {
    std::ptr::from_ref(&VK_STEPS).cast()
}

unsafe extern "C" fn clear_attachment(
    device: Handle,
    target: *const GraphicsTarget,
    op: *const g31_abi::AttachmentClear,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || target.is_null()
        || !target.is_aligned()
        || op.is_null()
        || !op.is_aligned()
    {
        return null_mut();
    }
    // SAFETY: the caller retains the immutable input records and both
    // tokens through the call. The GPU jobs take their own buffer leases.
    let (dst, op) = unsafe { (&*target, *op) };
    let size = [dst.width, dst.height];
    if !op.fits(size) || end(dst, op.samples).is_none() || !dst.target.cast::<Buffer>().is_aligned()
    {
        return null_mut();
    }
    let (device, buffer) = unsafe { (&*device.cast::<Device>(), &*dst.target.cast::<Buffer>()) };
    let target = ColorAttachment::of_bytes(buffer, size, dst.row_pitch, dst.bgra != 0);
    crate::fence::issue(|| device.clear_attachment_at(target, dst.target_offset as u32, op, &[]))
}

unsafe extern "C" fn gpu_revision(device: Handle) -> u32 {
    if device.is_null() || !device.cast::<Device>().is_aligned() {
        return 0;
    }
    // SAFETY: callers retain the opened device through this query. Its
    // immutable DeviceInfo was read once during positive identification.
    unsafe { (&*device.cast::<Device>()).info().gpu_revision }
}

unsafe extern "C" fn compile_program<const DRAW: bool>(
    vs: *const u32,
    vwords: usize,
    ventry: *const c_char,
    fs: *const u32,
    fwords: usize,
    fentry: *const c_char,
) -> Handle {
    if vs.is_null()
        || fs.is_null()
        || !vs.is_aligned()
        || !fs.is_aligned()
        || !(5..=32768).contains(&vwords)
        || !(5..=32768).contains(&fwords)
        || ventry.is_null()
        || fentry.is_null()
    {
        return null_mut();
    }
    // SAFETY: the ICD borrows aligned SPIR-V arrays and NUL-terminated
    // UTF-8 entry names for the duration of this call only.
    let (Ok(vertex), Ok(fragment)) = (unsafe {
        (
            CStr::from_ptr(ventry).to_str(),
            CStr::from_ptr(fentry).to_str(),
        )
    }) else {
        return null_mut();
    };
    let vs = unsafe { std::slice::from_raw_parts(vs, vwords) };
    let fs = unsafe { std::slice::from_raw_parts(fs, fwords) };
    let link = if DRAW {
        link_spirv_with_draw_parameters
    } else {
        link_spirv
    };
    match link(vs, vertex, fs, fragment) {
        Ok(program) => allocate(program).cast(),
        Err(_) => null_mut(),
    }
}

unsafe extern "C" fn destroy(pipeline: Handle) {
    // SAFETY: this is the last owner of a successful compile, or NULL.
    unsafe { release(pipeline.cast::<Program>()) }
}

fn end(target: &GraphicsTarget, layers: u32) -> Option<u64> {
    if target.target.is_null()
        || target.bgra > 1
        || !target.target_offset.is_multiple_of(64)
        || !(1..=16384).contains(&target.width)
        || !(1..=16384).contains(&target.height)
        || !target.row_pitch.is_multiple_of(64)
        || target.row_pitch < target.width * 4
    {
        return None;
    }
    let bytes = target
        .row_pitch
        .checked_mul(target.height)?
        .checked_mul(layers)?;
    target
        .target_offset
        .checked_add(u64::from(bytes))
        .filter(|n| *n <= u64::from(u32::MAX))
}

fn valid(draw: &GraphicsDraw, pipeline: bool, layers: u32) -> bool {
    let target = GraphicsTarget {
        target: draw.target,
        target_offset: draw.target_offset,
        row_pitch: draw.row_pitch,
        width: draw.width,
        height: draw.height,
        bgra: draw.bgra,
    };
    if !matches!(layers, 1 | 4) {
        return false;
    }
    let Some(write_end) = end(&target, layers) else {
        return false;
    };
    if !pipeline {
        return !draw.clear.is_null()
            && draw.vertices.is_null()
            && draw.vertex_count == 0
            && draw.vertex_stride == 0
            && draw.vertex_offset == 0;
    }
    let seed = if draw.clear.is_null() {
        2 * layers as usize
    } else {
        0
    };
    !draw.vertices.is_null()
        && draw.vertex_count > 0
        && draw.vertex_count.is_multiple_of(3)
        && draw.vertex_count as usize / 3 <= g31_linux::MAX_BATCH_DRAWS - seed
        && draw.vertex_offset.is_multiple_of(4)
        && draw.vertex_stride.is_multiple_of(4)
        && draw.vertex_stride <= 2048
        && draw
            .vertex_offset
            .checked_add(u64::from(draw.vertex_count - 1) * u64::from(draw.vertex_stride) + 8)
            .is_some_and(|end| {
                // Sampled and plain draws share one target lease across
                // JS1 and JS0. All sample planes, including pitch padding,
                // must be disjoint from the complete RG32F input stream.
                end <= u64::from(u32::MAX)
                    && (draw.vertices != draw.target
                        || end <= draw.target_offset
                        || draw.vertex_offset >= write_end)
            })
}

unsafe extern "C" fn submit(device: Handle, pipeline: Handle, draw: *const GraphicsDraw) -> Handle {
    // SAFETY: forward the borrowed record and tokens unchanged.
    unsafe { draw_pass(device, pipeline, draw, None, None, None) }
}

unsafe extern "C" fn submit4(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    sample_mask: u32,
    alpha_to_coverage: u32,
) -> Handle {
    if alpha_to_coverage > 1 {
        return null_mut();
    }
    // SAFETY: same token lifetime as the single-sample command.
    unsafe {
        draw_pass(
            device,
            pipeline,
            draw,
            Some(((sample_mask & 15) as u16, alpha_to_coverage != 0)),
            None,
            None,
        )
    }
}

unsafe extern "C" fn submit_draw(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    values: *const g31_abi::DrawValues,
    source: *const g31_abi::GraphicsSampling,
) -> Handle {
    // SAFETY: the immutable descriptors are borrowed through return.
    unsafe { submit_values(device, pipeline, draw, values, source, None) }
}

unsafe extern "C" fn submit_scissored(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    clip: *const g31_abi::ScissoredDraw,
    source: *const g31_abi::GraphicsSampling,
) -> Handle {
    if draw.is_null() || !draw.is_aligned() || clip.is_null() || !clip.is_aligned() {
        return null_mut();
    }
    // SAFETY: the ICD retains both immutable descriptors through return.
    let (info, clip) = unsafe { (&*draw, &*clip) };
    if !g31_abi::rect_fits(clip.rect, [info.width, info.height]) {
        return null_mut();
    }
    unsafe {
        submit_values(
            device,
            pipeline,
            draw,
            &clip.values,
            source,
            Some(clip.rect),
        )
    }
}

unsafe fn submit_values(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    values: *const g31_abi::DrawValues,
    source: *const g31_abi::GraphicsSampling,
    rect: Option<[u32; 4]>,
) -> Handle {
    if values.is_null() || !values.is_aligned() || pipeline.is_null() || !source.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller retains the two immutable descriptors throughout
    // the callback. Only scalar values enter the Linux vertex batch.
    let v = unsafe { *values };
    let coverage = match (v.samples, v.sample_mask, v.alpha_to_coverage) {
        (1, 1, 0) => None,
        (4, mask @ 1..=15, alpha @ 0..=1) => Some((mask as u16, alpha != 0)),
        _ => return null_mut(),
    };
    let parameters = Some(DrawParameters {
        base_vertex: v.base_vertex,
        base_instance: v.base_instance,
        draw_index: v.draw_index,
    });
    if let Some(s) = unsafe { source.as_ref() } {
        if (s.samples, s.sample_mask, s.alpha_to_coverage)
            != (v.samples, v.sample_mask, v.alpha_to_coverage)
        {
            return null_mut();
        }
        unsafe { sampling::draw_sampled(device, pipeline, draw, source, parameters, rect) }
    } else {
        unsafe { draw_pass(device, pipeline, draw, coverage, parameters, rect) }
    }
}

unsafe fn draw_pass(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    coverage: Option<(u16, bool)>,
    parameters: Option<DrawParameters>,
    rect: Option<[u32; 4]>,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || draw.is_null()
        || !draw.is_aligned()
    {
        return null_mut();
    }
    // SAFETY: the caller holds the input record and all opaque core
    // handles through return. The queue owns the fence after acceptance.
    let draw = unsafe { &*draw };
    if !valid(
        draw,
        !pipeline.is_null(),
        if coverage.is_some() { 4 } else { 1 },
    ) || !draw.target.cast::<Buffer>().is_aligned()
        || !draw.vertices.cast::<Buffer>().is_aligned()
        || !pipeline.cast::<Program>().is_aligned()
    {
        return null_mut();
    }
    let device = unsafe { &*device.cast::<Device>() };
    let target = unsafe { &*draw.target.cast::<Buffer>() };
    let size = [draw.width, draw.height];
    let dst = ColorAttachment::of_bytes(target, size, draw.row_pitch, draw.bgra != 0);
    let vertices = if pipeline.is_null() {
        None
    } else {
        Some(VertexBatch {
            draw: parameters,
            program: unsafe { &*pipeline.cast::<Program>() },
            buffer: unsafe { &*draw.vertices.cast::<Buffer>() },
            offset: draw.vertex_offset,
            stride: draw.vertex_stride,
            count: draw.vertex_count,
        })
    };
    // SAFETY: clear is NULL or points at four borrowed color bytes.
    let color = unsafe { draw.clear.cast::<[u8; 4]>().as_ref() }.copied();
    if let (Some(rect), Some(vertices)) = (rect, vertices) {
        return crate::fence::issue(|| {
            device.render_scissored_at(
                dst,
                draw.target_offset as u32,
                color,
                vertices,
                None,
                coverage,
                rect,
            )
        });
    }
    crate::fence::issue(|| match coverage {
        Some((mask, alpha)) => device.render_vertices_msaa4_at(
            dst,
            draw.target_offset as u32,
            color,
            vertices,
            mask,
            alpha,
            &[],
        ),
        None => device.render_vertices_at(dst, draw.target_offset as u32, color, vertices, &[]),
    })
}

fn compatible(src: &GraphicsTarget, dst: &GraphicsTarget, region: Option<ResolveRegion>) -> bool {
    let (Some(a), Some(b)) = (end(src, 4), end(dst, 1)) else {
        return false;
    };
    let input = [src.width, src.height];
    let output = [dst.width, dst.height];
    region.map_or(input == output, |r| r.fits(input, output))
        && src.bgra == dst.bgra
        && (src.target != dst.target || a <= dst.target_offset || b <= src.target_offset)
}

unsafe extern "C" fn resolve4(
    device: Handle,
    src: *const GraphicsTarget,
    dst: *const GraphicsTarget,
) -> Handle {
    // SAFETY: borrow the same target records and handles as the caller.
    unsafe { resolve(device, src, dst, None) }
}

unsafe extern "C" fn resolve_region4(
    device: Handle,
    src: *const GraphicsTarget,
    dst: *const GraphicsTarget,
    region: *const GraphicsRegion,
) -> Handle {
    if region.is_null() || !region.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller keeps all three descriptors alive through return.
    let GraphicsRegion {
        src: from,
        dst: to,
        extent,
    } = unsafe { region.read() };
    unsafe {
        resolve(
            device,
            src,
            dst,
            Some(ResolveRegion {
                src: from,
                dst: to,
                extent,
            }),
        )
    }
}

unsafe fn resolve(
    device: Handle,
    src: *const GraphicsTarget,
    dst: *const GraphicsTarget,
    region: Option<ResolveRegion>,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || src.is_null()
        || dst.is_null()
        || !src.is_aligned()
        || !dst.is_aligned()
    {
        return null_mut();
    }
    // SAFETY: the ICD retains the requests and core tokens through return.
    let (src, dst) = unsafe { (&*src, &*dst) };
    if !compatible(src, dst, region)
        || !src.target.cast::<Buffer>().is_aligned()
        || !dst.target.cast::<Buffer>().is_aligned()
    {
        return null_mut();
    }
    let device = unsafe { &*device.cast::<Device>() };
    let target = |t: &GraphicsTarget| {
        let buffer = unsafe { &*t.target.cast::<Buffer>() };
        ColorAttachment::of_bytes(buffer, [t.width, t.height], t.row_pitch, t.bgra != 0)
    };
    crate::fence::issue(|| match region {
        Some(r) => device.resolve_msaa4_region_owned(
            target(src),
            src.target_offset,
            target(dst),
            dst.target_offset,
            r,
            &[],
        ),
        None => device.resolve_msaa4_owned(
            target(src),
            src.target_offset,
            target(dst),
            dst.target_offset,
            &[],
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn parameterized_vertex_link_requires_the_entire_negotiated_tail() {
        use g31_abi as abi;
        use std::sync::atomic::{AtomicBool, Ordering};
        static CALLED: AtomicBool = AtomicBool::new(false);
        extern "C" fn short() -> *const Graphics {
            CALLED.store(true, Ordering::Relaxed);
            ptr::null()
        }
        // SAFETY: the complete process-resident graphics table is used only
        // after negotiation. No fake device or buffer goes to a driver.
        unsafe {
            let root =
                abi::resolve(crate::g31_get_api_v1, abi::GRAPHICS_PARAMETERS_FEATURES).unwrap();
            let table = root.graphics_parameters().unwrap();
            assert!(ptr::eq(&table.base, (root.graphics)()));
            let mut prefix = abi::Api { ..*root };
            prefix.graphics = short;
            let mut required = abi::GRAPHICS_PARAMETERS_FEATURES;
            while required != 0 {
                prefix.header.features =
                    root.header.features & !(1_u64 << required.trailing_zeros());
                assert!(prefix.graphics_parameters().is_none());
                required &= required - 1;
            }
            assert!(!CALLED.load(Ordering::Relaxed));
            let words = |b: &[u8]| {
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect::<Vec<_>>()
            };
            let mut vs = words(include_bytes!(
                "../../compiler/tests/shaders/draw/params-vulkan1.0-raw.spv"
            ));
            let mut fs = words(include_bytes!(
                "../../compiler/tests/shaders/vulkan.frag.spv"
            ));
            let compile = |extended: bool, n, entry: &CStr| {
                let f = if extended {
                    table.compile_draw
                } else {
                    table.base.compile
                };
                f(
                    vs.as_ptr(),
                    n,
                    entry.as_ptr(),
                    fs.as_ptr(),
                    fs.len(),
                    c"main".as_ptr(),
                )
            };
            assert!(compile(false, vs.len(), c"main").is_null());
            assert!(compile(true, vs.len() - 1, c"main").is_null());
            assert!(compile(true, vs.len(), c"absent").is_null());
            let token = compile(true, vs.len(), c"main");
            assert!(!token.is_null());
            vs.fill(0);
            fs.fill(0);
            let program = &*token.cast::<Program>();
            assert_eq!(program.draw_slots(), [Some(6), Some(7), Some(8)]);
            for base_instance in [0, 31, 0x8000_0000, u32::MAX] {
                let draw = DrawParameters {
                    base_vertex: (-15_i32) as u32,
                    base_instance,
                    draw_index: 17,
                };
                assert_eq!(
                    &program.push_for_draw([16, 8], draw).unwrap()[6..9],
                    &[draw.base_vertex, base_instance, 17]
                );
            }
            (table.base.destroy)(token);
        }
    }

    #[test]
    fn typed_spirv_callbacks_pin_program_but_borrow_module_bytes_only_for_compile() {
        let words = |bytes: &[u8]| {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        };
        let mut vs = words(include_bytes!(
            "../../compiler/tests/shaders/vulkan-named.vert.spv"
        ));
        let mut fs = words(include_bytes!(
            "../../compiler/tests/shaders/vulkan-named.frag.spv"
        ));
        // SAFETY: use only the core's real static table. The two vectors
        // supply complete modules and all entry strings are NUL terminated.
        unsafe {
            let api =
                g31_abi::resolve(crate::g31_get_api_v1, g31_abi::GRAPHICS_TABLE_FEATURES).unwrap();
            assert!(ptr::eq(
                &api.header,
                crate::g31_get_api_v1(1, 0, 152, g31_abi::BUFFER_TRANSFER)
            ));
            let g = (api.graphics)().as_ref().unwrap();
            assert_eq!((g.gpu_revision)(null_mut()), 0);
            let build = |name: &CStr, entry: &CStr| {
                (g.compile)(
                    vs.as_ptr(),
                    vs.len(),
                    name.as_ptr(),
                    fs.as_ptr(),
                    fs.len(),
                    entry.as_ptr(),
                )
            };
            assert!(build(c"main", c"paint").is_null());
            assert!(build(c"draw", c"main").is_null());
            assert!(
                (g.compile)(
                    vs.as_ptr(),
                    4,
                    c"draw".as_ptr(),
                    fs.as_ptr(),
                    fs.len(),
                    c"paint".as_ptr()
                )
                .is_null()
            );
            let pipeline = build(c"draw", c"paint");
            assert!(!pipeline.is_null());
            vs.fill(0);
            fs.fill(0);
            let p = &*pipeline.cast::<Program>();
            let (mut set, mut binding) = (7, 13);
            assert_eq!((g.sampled_binding)(pipeline, &mut set, &mut binding), 0);
            assert_eq!((set, binding), (7, 13));
            assert_eq!(p.position_components(), 2);
            assert_eq!(p.attribute_locations(), [Some(0), None, None]);
            assert_eq!(p.interpolator_count(), 1);
            assert!(!p.code().is_empty());
            assert!((g.submit)(null_mut(), pipeline, ptr::null()).is_null());
            (g.destroy)(pipeline);
            (g.destroy)(null_mut());
        }
    }

    #[test]
    fn plain_vertex_suballocations_must_clear_the_entire_writeback() {
        // Compare handle identity only. Nothing here is submitted.
        let sample = [7u8; 4];
        let handle = ptr::from_ref(&sample).cast_mut().cast();
        for clear in [ptr::null(), sample.as_ptr()] {
            let draw = GraphicsDraw {
                target: handle,
                target_offset: 4096,
                row_pitch: 128,
                width: 18,
                height: 9,
                bgra: 0,
                clear,
                vertices: handle,
                vertex_count: 3,
                vertex_stride: 8,
                vertex_offset: 4096 - 24,
            };
            for layers in [1, 4] {
                let end = 4096 + 128 * 9 * u64::from(layers);
                assert!(valid(&draw, true, layers));
                for (start, ok) in [
                    (4096 - 20, false),
                    (4096, false),
                    (end - 4, false),
                    (end, true),
                ] {
                    assert_eq!(
                        valid(
                            &GraphicsDraw {
                                vertex_offset: start,
                                ..draw
                            },
                            true,
                            layers
                        ),
                        ok
                    );
                }
                let repeat = GraphicsDraw {
                    vertex_stride: 0,
                    vertex_offset: 4096 - 8,
                    ..draw
                };
                assert!(valid(&repeat, true, layers));
                assert!(!valid(
                    &GraphicsDraw {
                        vertex_offset: 4096 - 4,
                        ..repeat
                    },
                    true,
                    layers
                ));
            }
        }
    }

    #[test]
    fn four_sample_limits_apply_to_all_layers_and_only_draws_consume_vertex_slots() {
        let color = [5, 16, 28, 128];
        let mut draw = GraphicsDraw {
            target: ptr::dangling_mut::<u64>().cast(),
            target_offset: 128,
            row_pitch: 128,
            width: 19,
            height: 11,
            bgra: 1,
            clear: color.as_ptr(),
            vertices: null_mut(),
            vertex_offset: 0,
            vertex_stride: 0,
            vertex_count: 0,
        };
        assert!(valid(&draw, false, 4));
        draw.vertices = ptr::dangling_mut::<u32>().cast();
        draw.vertex_stride = 8;
        draw.vertex_count = 3072;
        assert!(valid(&draw, true, 4));
        draw.clear = ptr::null();
        assert!(!valid(&draw, true, 4));
        draw.vertex_count = 3051;
        assert!(!valid(&draw, true, 4));
        assert!(valid(&draw, true, 1));
        draw.vertex_count = 3048;
        assert!(valid(&draw, true, 4));
        draw.target_offset = (1 << 32) - 128 * 11;
        assert!(!valid(&draw, true, 4));
        draw.target_offset = (1 << 32) - 128 * 11 - 64;
        assert!(valid(&draw, true, 1));
        assert!(!valid(&draw, true, 4));
        // SAFETY: malformed flags or null input are rejected before reading handles.
        unsafe {
            assert!((TABLE.submit4)(null_mut(), null_mut(), ptr::null(), 0, 0).is_null());
            assert!((TABLE.submit4)(null_mut(), null_mut(), &draw, 5, 2).is_null());
        }
    }

    #[test]
    fn region_callbacks_accept_unequal_sizes_but_never_overlapping_or_outside_images() {
        let src = GraphicsTarget {
            target: ptr::dangling_mut::<u64>().cast(),
            target_offset: 64,
            width: 37,
            height: 19,
            row_pitch: 192,
            bgra: 1,
        };
        let dst = GraphicsTarget {
            target_offset: 64 + 4 * 192 * 19,
            width: 23,
            height: 25,
            row_pitch: 128,
            ..src
        };
        let region = ResolveRegion {
            src: [17, 1],
            dst: [3, 7],
            extent: [20, 18],
        };
        assert!(!compatible(&src, &dst, None));
        assert!(compatible(&src, &dst, Some(region)));
        for bad in [
            GraphicsTarget { bgra: 0, ..dst },
            GraphicsTarget {
                target_offset: dst.target_offset - 64,
                ..dst
            },
            GraphicsTarget { width: 22, ..dst },
            GraphicsTarget { height: 24, ..dst },
        ] {
            assert!(!compatible(&src, &bad, Some(region)));
        }
        for bad in [
            ResolveRegion {
                src: [18, 1],
                ..region
            },
            ResolveRegion {
                dst: [3, 8],
                ..region
            },
            ResolveRegion {
                extent: [0, 18],
                ..region
            },
            ResolveRegion {
                extent: [20, u32::MAX],
                ..region
            },
        ] {
            assert!(!compatible(&src, &dst, Some(bad)));
        }
        let rect = GraphicsRegion {
            src: region.src,
            dst: region.dst,
            extent: region.extent,
        };
        // SAFETY: all three records are initialized. Null device and
        // null region failures occur before borrowing the image tokens.
        unsafe {
            assert!((TABLE.resolve_region4)(null_mut(), &src, &dst, &rect).is_null());
            assert!((TABLE.resolve_region4)(null_mut(), &src, &dst, ptr::null()).is_null());
        }
    }

    #[test]
    fn resolve_requires_matching_format_and_disjoint_full_layer_ranges() {
        let compatible = |src: &GraphicsTarget, dst: &GraphicsTarget| compatible(src, dst, None);
        let src = GraphicsTarget {
            target: ptr::dangling_mut::<u64>().cast(),
            target_offset: 1024,
            row_pitch: 64,
            width: 16,
            height: 16,
            bgra: 0,
        };
        let dst = GraphicsTarget {
            target_offset: 5120,
            ..src
        };
        assert!(compatible(&src, &dst));
        assert!(compatible(
            &src,
            &GraphicsTarget {
                target_offset: 0,
                ..dst
            }
        ));
        assert!(compatible(
            &src,
            &GraphicsTarget {
                target: ptr::dangling_mut::<u32>().cast(),
                target_offset: 1024,
                ..dst
            }
        ));
        for bad in [
            GraphicsTarget {
                target_offset: 64,
                ..dst
            },
            GraphicsTarget {
                target_offset: 5120 - 64,
                ..dst
            },
            GraphicsTarget { bgra: 1, ..dst },
            GraphicsTarget { width: 15, ..dst },
            GraphicsTarget { height: 15, ..dst },
            GraphicsTarget {
                row_pitch: 63,
                ..dst
            },
            GraphicsTarget {
                target_offset: u64::MAX - 63,
                ..dst
            },
            GraphicsTarget {
                target: null_mut(),
                ..dst
            },
        ] {
            assert!(!compatible(&src, &bad));
        }
        // SAFETY: a null device never dereferences the image tokens.
        assert!(unsafe { (TABLE.resolve4)(null_mut(), &src, &dst) }.is_null());
    }

    #[test]
    fn clear_only_and_vertex_passes_have_distinct_contracts() {
        let valid = |draw: &GraphicsDraw, pipeline| valid(draw, pipeline, 1);
        // Only test record shapes. These pointer tokens never enter submit.
        let color = [13, 61, 4, 255];
        let clear = GraphicsDraw {
            target: ptr::dangling_mut::<u8>().cast(),
            target_offset: 128,
            row_pitch: 128,
            width: 19,
            height: 11,
            bgra: 1,
            clear: color.as_ptr(),
            vertices: null_mut(),
            vertex_offset: 0,
            vertex_stride: 0,
            vertex_count: 0,
        };
        assert!(valid(&clear, false));
        assert!(!valid(&clear, true));
        assert!(!valid(
            &GraphicsDraw {
                clear: ptr::null(),
                ..clear
            },
            false
        ));
        let draw = GraphicsDraw {
            vertices: ptr::dangling_mut::<u32>().cast(),
            vertex_offset: 60,
            vertex_stride: 20,
            vertex_count: 3072,
            ..clear
        };
        assert!(valid(&draw, true));
        assert!(!valid(&draw, false));
        let keep = GraphicsDraw {
            clear: ptr::null(),
            vertex_count: 3066,
            ..draw
        };
        assert!(valid(&keep, true));
        assert!(valid(
            &GraphicsDraw {
                vertex_stride: 0,
                ..keep
            },
            true
        ));
        for bad in [
            GraphicsDraw { bgra: 2, ..draw },
            GraphicsDraw {
                target_offset: 4,
                ..draw
            },
            GraphicsDraw {
                target_offset: 1 << 32,
                ..draw
            },
            GraphicsDraw {
                row_pitch: 64,
                ..draw
            },
            GraphicsDraw {
                row_pitch: u32::MAX - 63,
                ..draw
            },
            GraphicsDraw { width: 0, ..draw },
            GraphicsDraw {
                height: 16385,
                ..draw
            },
            GraphicsDraw {
                vertex_count: 1,
                ..draw
            },
            GraphicsDraw {
                vertex_count: 3069,
                ..keep
            },
            GraphicsDraw {
                vertex_offset: u64::MAX - 3,
                ..draw
            },
            GraphicsDraw {
                vertex_offset: 2,
                ..draw
            },
            GraphicsDraw {
                vertex_stride: 2052,
                ..draw
            },
            GraphicsDraw {
                vertices: draw.target,
                ..draw
            },
        ] {
            assert!(!valid(&bad, true));
        }
    }
}
