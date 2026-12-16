//! Correlate the compiler-backed draw with exact transfer inputs. This
//! recorder never mutates mock BOs to imitate GPU execution.
use super::*;
use crate::device::tests::draw::robust::{self as workload, Case};

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Upload(usize, u64, Vec<u8>),
    Fill(usize, u64, u64, u32),
    Copy(usize, u64, usize, u64, u64),
    Draw(usize),
}
static TRACE: Mutex<Option<Vec<Call>>> = Mutex::new(None);

pub(in crate::device::tests::loader) unsafe fn observe(
    src: Token,
    start: u64,
    dst: Token,
    offset: u64,
    bytes: u64,
    pattern: u32,
    data: *const u8,
) {
    let mut trace = TRACE.lock().unwrap();
    let Some(ops) = trace.as_mut() else { return };
    if !data.is_null() {
        // SAFETY: the caller has just validated the retained update.
        let input = unsafe { std::slice::from_raw_parts(data, bytes as usize) };
        ops.push(Call::Upload(dst.addr(), offset, input.to_vec()));
    } else if src.is_null() {
        ops.push(Call::Fill(dst.addr(), offset, bytes, pattern));
    } else {
        ops.push(Call::Copy(src.addr(), start, dst.addr(), offset, bytes));
    }
}

pub(super) fn vertex(bo: Token) {
    if let Some(ops) = TRACE.lock().unwrap().as_mut() {
        ops.push(Call::Draw(bo.addr()));
    }
}

fn check(case: Case, dynamic: bool) {
    let ops = TRACE.lock().unwrap().take().unwrap();
    let Call::Upload(source, 32, ref update) = ops[0] else {
        panic!("bad update {ops:?}")
    };
    assert_ne!(source, 0);
    assert_eq!(update.len(), case.size());
    let mut expected_ops = Vec::new();
    let mut draws = Vec::new();
    if case != Case::Empty {
        expected_ops.push(Call::Draw(source));
        draws.push((56, 12));
    }
    if case != Case::Full {
        let Call::Fill(scratch, 0, 24, 0) = ops[1 + expected_ops.len()] else {
            panic!("bad fill {ops:?}")
        };
        assert_ne!(scratch, source);
        assert_ne!(scratch, 0);
        expected_ops.push(Call::Fill(scratch, 0, 24, 0));
        if case != Case::Empty {
            // Vertex binding 8, first vertex 1, attribute 4, memory
            // binding 32. The last two complete attributes are vertices
            // four and five, packed independently without stride holes.
            expected_ops.push(Call::Copy(source, 92, scratch, 0, 8));
            expected_ops.push(Call::Copy(source, 104, scratch, 8, 8));
        }
        expected_ops.push(Call::Draw(scratch));
        draws.push((0, 8));
    }
    let points = [
        [-0.75f32, -0.75],
        [0.75, -0.75],
        [0., 0.625],
        [-0.75, 0.75],
        [0.75, 0.75],
    ];
    let count = match case {
        Case::Full => 3,
        Case::Empty => 0,
        _ => 5,
    };
    for (i, p) in points.into_iter().take(count).enumerate() {
        let at = 24 + i * 12;
        assert_eq!(&update[at..at + 8], p.map(f32::to_ne_bytes).as_flattened());
    }
    assert_eq!(&ops[1..], expected_ops, "{case:?}");
    let events = std::mem::take(&mut *LOGGED.lock().unwrap());
    assert_eq!(events.len(), draws.len());
    let Event::Draw { image, .. } = events[0] else {
        panic!("expected draw")
    };
    for (i, ((vertex, stride), event)) in draws.into_iter().zip(events).enumerate() {
        assert_eq!(
            event,
            Event::Draw {
                vertex,
                stride,
                count: 3,
                // Transfer commands above are observed, never executed here.
                coords: [[0; 2]; 3],
                image: expected(dynamic, image.token, 64),
                load: (i == 0).then_some([0, 255, 0, 255]),
                coverage: None,
            }
        );
    }
    super::super::transfer::discard_checked();
}

pub(in crate::device::tests::loader) unsafe fn exercise(
    device: vk::Device,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    dynamic: bool,
) {
    let d = unsafe {
        ash::Device::load_with(
            |name| gpa(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    };
    for case in workload::CASES {
        *TRACE.lock().unwrap() = Some(Vec::new());
        workload::exercise(&d, dynamic, false, 1, case);
        check(case, dynamic);
    }
    eprintln!("loader dynamic={dynamic}, robust vertex transfer and draw captured");
}
