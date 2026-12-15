//! Observe the constants handed to the compute ABI. A transfer may supply
//! a uniform word. Consult the prior inline transfer log for that BO without
//! executing a shader or manufacturing output bytes.
use super::super::uniform::{self, Mode};
use super::*;

#[derive(Default)]
struct Trace {
    updates: Vec<(usize, u64, Vec<u8>)>,
    reads: Vec<(u64, u32)>,
}
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

pub(super) unsafe fn observe(dst: Token, offset: u64, src: *const u8, len: usize) {
    if let Some(log) = TRACE.lock().unwrap().as_mut() {
        // SAFETY: the transfer callback validates and borrows this span.
        let bytes = unsafe { std::slice::from_raw_parts(src, len) };
        log.updates.push((dst.addr(), offset, bytes.to_vec()));
    }
}
pub(super) fn read(buffer: Token, offset: u64, mapped: [u8; 4]) -> u32 {
    let mut slot = TRACE.lock().unwrap();
    let Some(log) = slot.as_mut() else {
        return u32::from_le_bytes(mapped);
    };
    let bytes = log
        .updates
        .iter()
        .rev()
        .find_map(|(bo, start, bytes)| {
            if *bo != buffer.addr() {
                return None;
            }
            bytes
                .get(offset.checked_sub(*start)? as usize..)?
                .first_chunk::<4>()
                .copied()
        })
        .unwrap_or(mapped);
    let value = u32::from_le_bytes(bytes);
    log.reads.push((offset, value));
    value
}

pub(super) unsafe fn exercise(device: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr) {
    let d = unsafe {
        ash::Device::load_with(
            |n| gpa(device, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    };
    for explicit_gaps in [false, true] {
        for mode in uniform::MODES {
            *TRACE.lock().unwrap() = Some(Trace::default());
            uniform::exercise(&d, 1, 4, 4, mode, true, explicit_gaps);
            let log = TRACE.lock().unwrap().take().unwrap();
            let indexed = std::mem::take(&mut *INDEXED.lock().unwrap());
            let output = if mode.late() { 448 } else { 320 };
            let expected = uniform::VALUES.map(|pair| {
                let bytes = pair.map(u32::to_le_bytes);
                (output, 3, 84, bytes.as_flattened().try_into().unwrap(), 7)
            });
            let repeats = if mode.late() { 2 } else { 1 };
            let expected: Vec<_> = expected
                .into_iter()
                .flat_map(|e| std::iter::repeat_n(e, repeats))
                .collect();
            assert_eq!(indexed, expected, "{mode:?}");
            let mut read = Vec::new();
            if !mode.inline() {
                for (i, [factor, bias]) in uniform::VALUES.into_iter().enumerate() {
                    let base = match mode {
                        Mode::UboDynamic => 448,
                        Mode::UboLate if i == 1 => 576,
                        _ => 320,
                    };
                    for _ in 0..repeats {
                        read.extend([(base + 4, factor), (base + 252, bias)]);
                    }
                }
            }
            assert_eq!(log.reads, read, "{mode:?}");
            if mode == Mode::Ubo {
                assert_eq!(log.updates.len(), 2);
                for (_, offset, bytes) in log.updates {
                    assert_eq!((offset, bytes.len()), (320, 256));
                }
            } else {
                assert!(log.updates.is_empty())
            }
            transfer::discard_checked();
            eprintln!(
                "loader {mode:?} explicit_gaps={explicit_gaps}, descriptor offsets and both submissions verified"
            );
        }
    }
    unsafe { d.destroy_device(None) }
}
