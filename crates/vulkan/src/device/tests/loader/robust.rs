//! Capture the selected ABI slot, not the SSBO data. The real compiler
//! handles the shader and the worker must reread each indirect command.
use super::super::compute_cases::{
    Target,
    robust::{self as work, Kernel},
};
use super::*;
#[derive(Debug, PartialEq, Eq)]
struct Call {
    slot: u8,
    words: Vec<u32>,
    offset: u64,
    groups: u32,
    range: u64,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());
static READS: Mutex<Option<Vec<u64>>> = Mutex::new(None);
pub(super) fn indirect_calls(slot: u8, words: &[u32], groups: [u32; 2], range: u64) {
    let calls = std::mem::take(&mut *CALLS.lock().unwrap());
    assert_eq!(
        calls,
        groups.map(|groups| Call {
            slot,
            words: words.to_vec(),
            offset: 324,
            groups,
            range
        })
    );
}
pub(super) fn uniform_read(offset: u64) {
    if let Some(reads) = READS.lock().unwrap().as_mut() {
        reads.push(offset);
    }
}

pub(super) unsafe extern "C" fn submit<const SLOT: u8>(
    _: Token,
    program: Token,
    data: *const u8,
    bytes: usize,
    bo: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    if program.is_null()
        || bo.is_null()
        || bytes > 62 * 4
        || !bytes.is_multiple_of(4)
        || data.is_null() && bytes != 0
        || !offset.is_multiple_of(4)
        || range == 0
        || !(1..=65535).contains(&groups)
        || offset
            .checked_add(range)
            .is_none_or(|n| n > unsafe { &*bo.cast::<Vec<u8>>() }.len() as u64)
    {
        return ptr::null_mut();
    }
    let words = if bytes == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, bytes) }
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    };
    CALLS.lock().unwrap().push(Call {
        slot: SLOT,
        words,
        offset,
        groups,
        range,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

fn verify(dynamic: bool, totals: &work::Counts) {
    let mut calls = std::mem::take(&mut *CALLS.lock().unwrap()).into_iter();
    let offset = if dynamic { 580 } else { 324 };
    let base = if dynamic { 1024 } else { 512 };
    let mut expected = Vec::new();
    for n in work::UBO_RANGES
        .into_iter()
        .chain(work::LATE.into_iter().filter(|_| !dynamic).map(|(n, _)| n))
    {
        if n >= 8 {
            expected.push(base + 4);
        }
        if n >= 256 {
            expected.push(base + 252);
        }
    }
    let reads = READS.lock().unwrap().take().unwrap();
    assert_eq!(reads, expected);
    for kernel in work::KERNELS {
        let slot = match kernel {
            Kernel::Scalar | Kernel::Indexed => 0,
            Kernel::Producer | Kernel::Consumer => 1,
            Kernel::Subgroup => 2,
            Kernel::Ballot | Kernel::Packed => 3,
            Kernel::Dot => 4,
        };
        for range in kernel.ranges() {
            assert_eq!(
                calls.next().unwrap(),
                Call {
                    slot,
                    words: kernel.push().to_vec(),
                    offset,
                    groups: kernel.groups(),
                    range
                }
            );
        }
    }
    for range in work::UBO_RANGES {
        assert_eq!(
            calls.next().unwrap(),
            Call {
                slot: 0,
                words: work::uniform_words(range).to_vec(),
                offset,
                groups: 3,
                range: 84
            }
        );
    }
    if !dynamic {
        for (range, output) in work::LATE {
            assert_eq!(
                calls.next().unwrap(),
                Call {
                    slot: 0,
                    words: work::uniform_words(range).to_vec(),
                    offset,
                    groups: 3,
                    range: output
                }
            );
        }
    }
    let reads = std::mem::take(&mut *COMMANDS.lock().unwrap());
    assert_eq!(reads, [268; 6]);
    for range in work::RANGES {
        for groups in [3, 4] {
            assert_eq!(
                calls.next().unwrap(),
                Call {
                    slot: 4,
                    words: Kernel::Dot.push().to_vec(),
                    offset,
                    groups,
                    range
                }
            );
        }
    }
    assert!(calls.next().is_none());
    eprintln!(
        "loader robust dynamic={dynamic} storage={} uniform={} indirect={} late={} ranges, zero fill and replay verified",
        totals.storage, totals.uniform, totals.indirect, totals.late
    );
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    legacy: vk::PFN_vkGetPhysicalDeviceFeatures,
    properties: vk::PFN_vkGetPhysicalDeviceProperties2,
) {
    let mut direct = vk::PhysicalDeviceFeatures::default();
    let mut f = vk::PhysicalDeviceFeatures2::default();
    let mut core = vk::PhysicalDeviceVulkan12Properties::default();
    let mut single = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    unsafe {
        legacy(physical, &mut direct);
        features(physical, &mut f);
        properties(
            physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut core),
        );
        properties(
            physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut single),
        );
    }
    assert_eq!(
        (direct.robust_buffer_access, f.features.robust_buffer_access),
        (1, 1)
    );
    assert_eq!(
        (
            core.robust_buffer_access_update_after_bind,
            single.robust_buffer_access_update_after_bind
        ),
        (1, 1)
    );
    work::modes(true, |dynamic, info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(
            open(physical, info, ptr::null(), &mut handle),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            handle,
        );
        *READS.lock().unwrap() = Some(Vec::new());
        let totals = work::exercise(Target::diagnostic(&d, true), dynamic, 4, true, true);
        verify(dynamic, &totals);
        d.destroy_device(None);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    });
}
