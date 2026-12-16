//! Compile with the real core. Observe the final draw arguments and the
//! vertex stream selected on every replay without synthesizing any pixels.
use super::*;
pub(super) mod indexed;
use crate::device::tests::draw::direct as scene;
use g31_abi::{DrawValues, GraphicsSampling};

static PROGRAMS: Mutex<[Option<usize>; 8]> = Mutex::new([None; 8]);
static COMPILES: AtomicUsize = AtomicUsize::new(0);
static BATCHES: Mutex<Vec<Batch>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    vs: *const u32,
    n: usize,
    entry: *const c_char,
    fs: *const u32,
    m: usize,
    fragment: *const c_char,
) -> Token {
    COMPILES.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the ICD lends both modules and names for this call. The
    // real core checks the pointers and bounds before returning a token.
    unsafe {
        let Some(ops) = core().graphics_parameters() else {
            return ptr::null_mut();
        };
        let program = (ops.compile_draw)(vs, n, entry, fs, m, fragment);
        if !program.is_null()
            && CStr::from_ptr(entry) == c"main"
            && CStr::from_ptr(fragment) == c"main"
            && std::slice::from_raw_parts(fs.cast::<u8>(), m * 4) == scene::FRAGMENT
            && let Some(index) = scene::MODULES
                .iter()
                .position(|&module| module == std::slice::from_raw_parts(vs.cast::<u8>(), n * 4))
        {
            PROGRAMS.lock().unwrap()[index] = Some(program.addr());
        }
        program
    }
}

pub(super) unsafe extern "C" fn destroy(program: Token) {
    // This destructor also receives ordinary programs from the base ABI.
    let mut live = PROGRAMS.lock().unwrap();
    if let Some(id) = live.iter_mut().find(|p| **p == Some(program.addr())) {
        *id = None;
    }
    drop(live);
    // SAFETY: both compiler callbacks return tokens with this destructor.
    unsafe { ((*((core().graphics)())).destroy)(program) }
}

struct Batch {
    program: usize,
    vertex: usize,
    offset: u64,
    stride: u32,
    image: Image,
    clear: Option<[u8; 4]>,
    params: DrawValues,
    coords: Vec<[u32; 2]>,
}

pub(super) unsafe extern "C" fn submit(
    _: Token,
    program: Token,
    info: *const GraphicsDraw,
    params: *const DrawValues,
    sampled: *const GraphicsSampling,
) -> Token {
    let (Some(info), Some(&params)) = (unsafe { info.as_ref() }, unsafe { params.as_ref() }) else {
        return ptr::null_mut();
    };
    if program.is_null()
        || !sampled.is_null()
        || info.target.is_null()
        || info.vertices.is_null()
        || info.vertices == info.target
        || !matches!(
            (info.vertex_stride, info.vertex_count),
            (12 | 8, 6 | 3066 | 3)
        )
        || !PROGRAMS.lock().unwrap().contains(&Some(program.addr()))
    {
        return ptr::null_mut();
    }
    // SAFETY: only loader::create_bo supplies this vector. Host writes
    // completed before submission, and the command pins the BO.
    let vbo = unsafe { &*info.vertices.cast::<Vec<u8>>() };
    let mut coords = Vec::with_capacity(info.vertex_count as usize);
    for i in 0..info.vertex_count {
        let Some(bytes) = info
            .vertex_offset
            .checked_add(u64::from(i) * u64::from(info.vertex_stride))
            .and_then(|at| vbo.get(at as usize..))
            .and_then(|row| row.first_chunk::<8>())
        else {
            return ptr::null_mut();
        };
        coords.push([
            u32::from_ne_bytes(bytes[..4].try_into().unwrap()),
            u32::from_ne_bytes(bytes[4..].try_into().unwrap()),
        ]);
    }
    BATCHES.lock().unwrap().push(Batch {
        program: program.addr(),
        vertex: info.vertices.addr(),
        offset: info.vertex_offset,
        stride: info.vertex_stride,
        image: Image {
            token: info.target.addr(),
            offset: info.target_offset,
            pitch: info.row_pitch,
            extent: [info.width, info.height],
            bgra: info.bgra,
        },
        clear: unsafe { info.clear.cast::<[u8; 4]>().as_ref() }.copied(),
        params,
        coords,
    });
    fence()
}

fn fence() -> Token {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

#[derive(Debug, PartialEq, Eq)]
enum Transfer {
    Upload(usize, Vec<u8>),
    Fill(usize),
    Copy(usize, u64, usize, u64),
}
static TAIL: Mutex<Option<Vec<(usize, Transfer)>>> = Mutex::new(None);

pub(in crate::device::tests::loader) unsafe fn capture(
    src: Token,
    start: u64,
    dst: Token,
    offset: u64,
    bytes: u64,
    pattern: u32,
    data: *const u8,
) -> Option<Token> {
    if let Some(result) = unsafe { indexed::copy(src, start, dst, offset, bytes, data) } {
        return Some(result);
    }
    let mut trace = TAIL.lock().unwrap();
    let trace = trace.as_mut()?;
    // The caller has validated the destination and holds the inline
    // upload or source token for this call only.
    let op = match (src.is_null(), data.is_null(), bytes, pattern) {
        (true, false, 88, 0) if offset == 32 && start == 0 => Transfer::Upload(
            dst.addr(),
            unsafe { std::slice::from_raw_parts(data, 88) }.to_vec(),
        ),
        (true, true, 24, 0) if offset == 0 && start == 0 => Transfer::Fill(dst.addr()),
        (false, true, 8, 0)
            if start
                .checked_add(8)
                .is_some_and(|end| end <= unsafe { &*src.cast::<Vec<u8>>() }.len() as u64) =>
        {
            Transfer::Copy(src.addr(), start, dst.addr(), offset)
        }
        _ => return Some(ptr::null_mut()),
    };
    trace.push((BATCHES.lock().unwrap().len(), op));
    Some(fence())
}

fn verify_tail(d: &ash::Device) {
    use Transfer::*;
    *TAIL.lock().unwrap() = Some(Vec::new());
    scene::tail(d, 1, None);
    let ops = TAIL.lock().unwrap().take().unwrap();
    let draws = std::mem::take(&mut *BATCHES.lock().unwrap());
    assert_eq!(draws.len(), 4);
    let source = draws[0].vertex;
    let scratch = draws[1].vertex;
    assert_ne!(source, scratch);
    let (0, Upload(buffer, data)) = &ops[0] else {
        panic!("missing upload")
    };
    assert_eq!(*buffer, source);
    // The partial X is nonzero. Copying even four bytes from the last
    // attribute would violate the G31 whole-vec2 policy.
    assert_eq!(data[84..], 0.875f32.to_ne_bytes());
    for (i, draw) in draws.iter().enumerate() {
        assert_eq!(draw.image, expected(false, draws[0].image.token, 64));
        assert_eq!(Some(draw.program), PROGRAMS.lock().unwrap()[7]);
        assert_eq!(draw.clear, (i == 0).then_some([0, 255, 0, 255]));
        assert_eq!(
            draw.params,
            DrawValues {
                base_vertex: 1,
                base_instance: 65,
                draw_index: 0,
                samples: 1,
                sample_mask: 1,
                alpha_to_coverage: 0
            }
        );
        // The recorder captures transfers but never executes them.
        assert_eq!(draw.coords, [[0; 2]; 3]);
        assert_eq!(
            (draw.vertex, draw.offset, draw.stride),
            if i % 2 == 0 {
                (source, 56, 12)
            } else {
                (scratch, 0, 8)
            }
        );
    }
    let mut expected_ops = Vec::new();
    for after in [1, 3] {
        expected_ops.extend([
            (after, Fill(scratch)),
            (after, Copy(source, 92, scratch, 0)),
            (after, Copy(source, 104, scratch, 8)),
        ]);
    }
    assert_eq!(ops[1..], expected_ops);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    eprintln!("loader direct parameters robust tail, staged vertices and identity verified");
}

// Fetch origin, BaseVertex, BaseInstance, vertex count and occupied cell.
// Three no-op draws must produce no calls. Only the last draw is split.
const EXPECTED: [(u64, u32, u32, usize, usize); 8] = [
    (0, 0, 17, 6, 0),
    (11, 11, 65, 6, 1),
    (11, 11, 65, 6, 1),
    (11, 11, 65, 6, 1),
    (49, 49, 0xffff_fed7, 6, 4),
    (61, 61, 0x0100_0003, 6, 5),
    (73, 73, 143, 3066, 6),
    (3139, 73, 143, 6, 7),
];

fn verify(batches: Vec<Batch>, bgra: bool) {
    let programs = *PROGRAMS.lock().unwrap();
    for (i, token) in programs.iter().enumerate() {
        assert!(token.is_some() && !programs[..i].contains(token));
    }
    assert_eq!(batches.len(), 8 * 3 * EXPECTED.len());
    let vertices = batches[0].vertex;
    let image = expected(bgra, batches[0].image.token, 64);
    assert_ne!(vertices, image.token);
    for (frame, batch) in batches
        .as_chunks::<{ EXPECTED.len() }>()
        .0
        .iter()
        .enumerate()
    {
        let program = programs[frame / 3].unwrap();
        for (index, (b, (fetch, base, instance, n, cell))) in batch.iter().zip(EXPECTED).enumerate()
        {
            assert_eq!((b.program, b.vertex, b.image), (program, vertices, image));
            assert_eq!(b.clear, (index == 0).then_some([0, 255, 0, 255]));
            assert_eq!(b.offset, 256 + 8 + 4 + 12 * fetch);
            assert_eq!(b.stride, 12);
            assert_eq!(
                b.params,
                DrawValues {
                    base_vertex: base,
                    base_instance: instance,
                    draw_index: 0,
                    samples: 1,
                    sample_mask: 1,
                    alpha_to_coverage: 0
                }
            );
            assert_eq!(b.coords.len(), n);
            // Work in integer pixel coordinates to check all live XY words
            // independently of the vertex generator, including the split tail.
            let cell = if frame % 3 == 1 { 7 - cell } else { cell };
            for (i, got) in b.coords.iter().enumerate() {
                let xy = if i < 6 {
                    let x = 4 * (cell % 4 + usize::from(matches!(i, 1 | 4 | 5)));
                    let y = 4 * (cell / 4 + usize::from(matches!(i, 2 | 3 | 5)));
                    [x as f32 / 8. - 1., y as f32 / 4. - 1.]
                } else {
                    [-2., -2.]
                };
                assert_eq!(
                    *got,
                    xy.map(f32::to_bits),
                    "frame {frame} batch {index} vertex {i}"
                );
            }
        }
    }
}

unsafe fn load(handle: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr) -> ash::Device {
    unsafe {
        ash::Device::load_with(
            |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        )
    }
}

pub(in crate::device::tests::loader) unsafe fn disabled(
    handle: vk::Device,
    gpa: vk::PFN_vkGetDeviceProcAddr,
) {
    // SAFETY: this negative path is restricted to the diagnostic loader.
    // The independent software and hardware workloads never request a
    // pipeline for which they did not enable shaderDrawParameters.
    unsafe {
        let d = load(handle, gpa);
        let before = COMPILES.load(Ordering::SeqCst);
        scene::reject_disabled(&d);
        assert_eq!(COMPILES.load(Ordering::SeqCst), before);
        eprintln!("loader direct parameters disabled, 8 modules rejected");
    }
}

pub(in crate::device::tests::loader) unsafe fn exercise(
    handle: vk::Device,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    promoted: bool,
) {
    let d = unsafe { load(handle, gpa) };
    let before = COMPILES.load(Ordering::SeqCst);
    for dynamic in [false, true] {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            scene::exercise(&d, 1, format, dynamic, false);
            let batches = std::mem::take(&mut *BATCHES.lock().unwrap());
            verify(batches, format == vk::Format::B8G8R8A8_UNORM);
            indexed::exercise(&d, format, dynamic, promoted);
            assert!(LOGGED.lock().unwrap().is_empty());
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
            assert_eq!(COMPILES.load(Ordering::SeqCst) - before, 8);
            eprintln!(
                "loader direct parameters promoted={promoted} dynamic={dynamic} format={} modules=8 submissions=24 batches=192 split and resources verified",
                format.as_raw()
            );
        }
    }
    if promoted {
        verify_tail(&d);
        assert_eq!(COMPILES.load(Ordering::SeqCst) - before, 8);
    }
}

pub(in crate::device::tests::loader) fn released() {
    assert!(PROGRAMS.lock().unwrap().iter().all(Option::is_none));
    assert!(BATCHES.lock().unwrap().is_empty());
}
