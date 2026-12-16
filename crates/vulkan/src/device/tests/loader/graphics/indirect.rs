//! The only reads of argument contents are here, at the final simulated
//! device boundary. No application pointer survives submission. No pixels
//! or shader writes are synthesized by this recorder.
use super::*;
use crate::device::tests::draw::direct::indexed::recorder::{self, ModeKind};
use g31_abi::{CountDraw, GraphicsSampling, IndirectDraw};

struct Slice {
    counter: Option<(usize, u64, u32)>,
    program: usize,
    vertex: usize,
    target: Image,
    clear: Option<u32>,
    args: usize,
    indices: usize,
    offset: u64,
    elements: [u32; 5],
    input: [u64; 3],
    params: [u32; 10],
}
static SLICES: Mutex<Vec<Slice>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn submit(
    _: Token,
    program: Token,
    draw: *const GraphicsDraw,
    record: *const IndirectDraw,
    sample: *const GraphicsSampling,
) -> Token {
    unsafe { capture(program, draw, record, sample, None) }
}

pub(super) unsafe extern "C" fn submit_count(
    _: Token,
    program: Token,
    draw: *const GraphicsDraw,
    request: *const CountDraw,
    sample: *const GraphicsSampling,
) -> Token {
    let Some(r) = (unsafe { request.as_ref() }) else {
        return ptr::null_mut();
    };
    if r.count_buffer.is_null() || !r.count_offset.is_multiple_of(4) || ENABLED.get() {
        return ptr::null_mut();
    }
    // SAFETY: only the final ABI callback sees these pinned fake BOs.
    // Read exactly one u32 at each execution, never when recording.
    let data = unsafe { &*r.count_buffer.cast::<Vec<u8>>() };
    let Some(word) = data
        .get(r.count_offset as usize..)
        .and_then(|b| b.first_chunk::<4>())
    else {
        return ptr::null_mut();
    };
    let counter = Some((
        r.count_buffer.addr(),
        r.count_offset,
        u32::from_le_bytes(*word),
    ));
    unsafe { capture(program, draw, &r.base, sample, counter) }
}

unsafe fn capture(
    program: Token,
    draw: *const GraphicsDraw,
    record: *const IndirectDraw,
    sample: *const GraphicsSampling,
    counter: Option<(usize, u64, u32)>,
) -> Token {
    let (Some(d), Some(r)) = (unsafe { draw.as_ref() }, unsafe { record.as_ref() }) else {
        return ptr::null_mut();
    };
    if program.is_null()
        || !sample.is_null()
        || d.target.is_null()
        || d.vertices.is_null()
        || r.arguments.is_null()
        || r.reserved != 0
        || d.vertex_count != 0
        || d.vertex_offset != 264
        || d.vertex_stride != 12
        || r.attribute != 4
        || !matches!(r.index_width, 0 | 2 | 4)
        || r.indices.is_null() != (r.index_width == 0)
    {
        return ptr::null_mut();
    }
    let mut elements = [0; 5];
    let n = if r.index_width == 0 { 4 } else { 5 };
    // SAFETY: the isolated loader owns the pinned Vec backing until the
    // command retires. Read exactly the 16 or 20 bytes of this record.
    let args = unsafe { &*r.arguments.cast::<Vec<u8>>() };
    let Some(payload) = args
        .get(r.argument_offset as usize..)
        .and_then(|a| a.get(..4 * n))
    else {
        return ptr::null_mut();
    };
    for (dst, src) in elements.iter_mut().zip(payload.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*src);
    }
    SLICES.lock().unwrap().push(Slice {
        counter,
        program: program.addr(),
        vertex: d.vertices.addr(),
        target: Image {
            token: d.target.addr(),
            offset: d.target_offset,
            pitch: d.row_pitch,
            extent: [d.width, d.height],
            bgra: d.bgra,
        },
        clear: (!d.clear.is_null()).then(|| unsafe { d.clear.cast::<u32>().read_unaligned() }),
        args: r.arguments.addr(),
        indices: r.indices.addr(),
        offset: r.argument_offset,
        elements,
        input: [r.index_offset, r.index_bytes, r.vertex_bytes],
        params: [
            r.index_width,
            r.draw_index,
            r.robust,
            r.first_instance,
            r.samples,
            r.sample_mask,
            r.alpha_to_coverage,
            r.first_lane,
            r.count,
            r.instance,
        ],
    });
    if jm::active() {
        return jm::draw();
    }
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

fn verify(mode: ModeKind, width: u32, msaa: bool) {
    let slices = std::mem::take(&mut *SLICES.lock().unwrap());
    let ordinary = std::mem::take(&mut *LOGGED.lock().unwrap());
    if matches!(mode, ModeKind::Empty) {
        assert!(slices.is_empty());
        let [Event::Clear(image, [0, 255, 0, 255])] = ordinary.as_slice() else {
            panic!("missing load clear {ordinary:?}")
        };
        assert_eq!(*image, expected(false, image.token, 64));
        return;
    }
    assert!(ordinary.is_empty());
    let counted = matches!(mode, ModeKind::Count);
    let multi = matches!(mode, ModeKind::Multi) || counted;
    let zero = matches!(mode, ModeKind::ZeroRange);
    assert_eq!(slices.len(), if multi { 96 } else { 8 });
    let first = &slices[0];
    let mut bo = vec![first.args, first.vertex, first.target.token];
    if width != 0 {
        bo.push(first.indices);
    }
    if counted {
        bo.push(first.counter.unwrap().0);
    }
    bo.sort_unstable();
    assert!(!bo.contains(&0) && bo.windows(2).all(|p| p[0] != p[1]));
    let format = expected(false, first.target.token, if msaa { 128 } else { 64 });
    let mut input = match width {
        0 => [0, 0, 37744],
        2 => [270, 6382, 768],
        4 => [272, 12684, 768],
        _ => unreachable!(),
    };
    if zero {
        input[2] = 0;
    }
    let (samples, mask, cap) = if msaa { (4, 5, 3048) } else { (1, 1, 3066) };
    for (n, s) in slices.iter().enumerate() {
        assert_eq!(
            (s.program, s.vertex, s.args, s.indices, s.target),
            (
                first.program,
                first.vertex,
                first.args,
                first.indices,
                format
            )
        );
        let step = n / 8;
        let record = if multi {
            step % 4
        } else if zero {
            0
        } else {
            3
        };
        let phase = step / 4 == 1;
        let word = if !counted {
            None
        } else if record == 3 {
            Some((first.args, 372, if phase { 0 } else { 5 }))
        } else {
            Some((first.counter.unwrap().0, 280, if phase { 2 } else { 0 }))
        };
        assert_eq!(s.counter, word);
        let first_lane = if n % 2 == 0 { 0 } else { cap };
        let count = if first_lane == 0 { cap } else { 3072 - cap };
        let index = if record == 3 { 0 } else { record as u32 };
        assert_eq!(s.clear, (n % 32 == 0).then_some(0xff00ff00));
        assert_eq!(s.offset, 268 + 28 * record as u64);
        assert_eq!(s.input, input);
        assert_eq!(
            s.params,
            [
                width,
                index,
                multi as u32,
                multi as u32,
                samples,
                mask,
                msaa as u32,
                first_lane,
                count,
                (n % 8 / 2) as u32
            ]
        );
        let first_instance = if multi {
            [17, 65, if phase { 147 } else { 0x0100_0003 }, 0xffff_fed7][record]
        } else {
            0
        };
        let vertices = [
            if phase { 6 } else { 0 },
            6,
            if phase { 5 } else { 3072 },
            6,
        ][record];
        let instances = if record == 1 {
            if phase { 3 } else { 0 }
        } else {
            1
        };
        let values = if width == 0 {
            [
                vertices,
                instances,
                [0, 11, 73, 49][record],
                first_instance,
                0,
            ]
        } else {
            [
                vertices,
                instances,
                [3, 14, 83, 51][record],
                [-15i32, 11, 23, 0][record] as u32,
                first_instance,
            ]
        };
        assert_eq!(s.elements, values);
    }
}

pub(in crate::device::tests::loader) fn exercise(
    p: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    for enabled in [false, true] {
        let base = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(enabled)
            .draw_indirect_first_instance(enabled)
            .robust_buffer_access(enabled);
        let mut params =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(enabled);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().draw_indirect_count(enabled);
        let mut render = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&base)
            .push_next(&mut params)
            .push_next(&mut v12)
            .push_next(&mut render);
        // SAFETY: only the private recorder is registered with this loader.
        unsafe {
            let mut device = vk::Device::null();
            assert_eq!(
                open(p, &info, ptr::null(), &mut device),
                vk::Result::SUCCESS
            );
            for name in [
                c"vkCmdDrawIndirect",
                c"vkCmdDrawIndexedIndirect",
                c"vkCmdDrawIndirectCount",
                c"vkCmdDrawIndexedIndirectCount",
                c"vkCmdBindVertexBuffers2",
            ] {
                assert!(gpa(device, name.as_ptr()).is_some());
            }
            let d = ash::Device::load_with(
                |name| gpa(device, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                device,
            );
            if enabled {
                for width in [0, 2, 4] {
                    recorder::run(&d, width, false, ModeKind::Count);
                    verify(ModeKind::Count, width, false);
                    eprintln!(
                        "loader indirect count width={width} records=12 slices=96 separate and shared counter replay verified"
                    );
                    for msaa in [false, true] {
                        recorder::run(&d, width, msaa, ModeKind::Multi);
                        verify(ModeKind::Multi, width, msaa);
                        let indexed = width != 0;
                        let samples = if msaa { 4 } else { 1 };
                        eprintln!(
                            "loader indirect draw indexed={indexed} width={width} samples={samples} records=12 slices=96 zero and replay verified"
                        );
                    }
                }
            } else {
                for mode in [ModeKind::Empty, ModeKind::Single, ModeKind::ZeroRange] {
                    recorder::run(&d, 0, false, mode);
                    verify(mode, 0, false);
                }
                eprintln!(
                    "loader indirect draw feature gates, zero ranges and empty command clear verified"
                );
            }
            d.destroy_device(None);
        }
        direct::released();
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    }
}

// The shared secondary alternates between the two image targets. Its
// compute producer supplies the same BO to both graphics entry points.
pub(in crate::device::tests::loader) fn verify_shared(buffers: [usize; 4], counted: bool) {
    let slices = std::mem::take(&mut *SLICES.lock().unwrap());
    assert_eq!(slices.len(), 48);
    assert!(LOGGED.lock().unwrap().is_empty());
    let first = &slices[0];
    let second = &slices[8];
    let mut ids = buffers.to_vec();
    ids.extend([
        first.vertex,
        second.indices,
        first.target.token,
        second.target.token,
    ]);
    ids.sort_unstable();
    assert!(!ids.contains(&0) && ids.windows(2).all(|p| p[0] != p[1]));
    for (i, s) in slices.iter().enumerate() {
        let indexed = i / 8 % 2 == 1;
        let active = matches!(i / 8, 0 | 3 | 4);
        assert_eq!(
            s.counter,
            counted.then_some((buffers[2], 512, u32::from(active)))
        );
        let width = if indexed { 2 } else { 0 };
        let elements = if active {
            [4, 3, 2, 1, 0]
        } else if counted {
            [3, 3, 3, 3, if indexed { 3 } else { 0 }]
        } else {
            [0; 5]
        };
        let image = if indexed { second.target } else { first.target };
        let (lane, count) = if i % 2 == 0 { (0, 3066) } else { (3066, 6) };
        assert_eq!((s.args, s.offset, s.elements), (buffers[3], 512, elements));
        assert_eq!((s.program, s.vertex), (first.program, first.vertex));
        assert_eq!(s.indices, if indexed { second.indices } else { 0 });
        assert_eq!(s.target, expected(false, image.token, 64));
        assert_eq!(s.input, if indexed { [268, 80, 160] } else { [0, 0, 160] });
        assert_eq!(
            s.params,
            [width, 0, 0, 1, 1, 1, 0, lane, count, (i % 8 / 2) as u32]
        );
        assert_eq!(s.clear, (i % 8 == 0).then_some(0xff00ff00));
    }
}
