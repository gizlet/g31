//! Loader-level observation with real compilation. Track each successful
//! token until its own destructor. No callback writes a shader result.
use super::*;
use crate::device::tests::compute_cases::{Target, workgroup as test};
use g31_abi::WorkgroupInfo;

pub(super) static PROGRAMS: Mutex<Vec<(usize, WorkgroupInfo)>> = Mutex::new(Vec::new());
#[derive(Debug, PartialEq, Eq)]
struct Call {
    // Compare opaque identities after teardown without retaining the objects.
    resources: [usize; 2],
    program: WorkgroupInfo,
    offset: u64,
    groups: u32,
    range: u64,
    bias: u32,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    n: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut WorkgroupInfo,
) -> Token {
    // SAFETY: forward the ICD's borrowed arrays to the same linked core.
    let raw = unsafe {
        (core().compute_workgroup().unwrap().compile_workgroup)(code, n, entry, specs, count, out)
    };
    if !raw.is_null() {
        PROGRAMS.lock().unwrap().push((raw.addr(), unsafe { *out }));
    }
    raw
}

pub(super) unsafe extern "C" fn destroy(raw: Token) {
    PROGRAMS.lock().unwrap().retain(|(id, _)| *id != raw.addr());
    unsafe { (core().compute_workgroup().unwrap().destroy_workgroup)(raw) }
}

pub(super) unsafe extern "C" fn submit(
    _: Token,
    program: Token,
    bytes: *const u8,
    n: usize,
    bo: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    let Some(&(_, info)) = PROGRAMS
        .lock()
        .unwrap()
        .iter()
        .find(|(id, _)| *id == program.addr())
    else {
        return ptr::null_mut();
    };
    // SAFETY: only this loader fixture can supply the boxed vector backing.
    // A short but nonempty descriptor is expected in the robust mode.
    if bo.is_null()
        || bytes.is_null()
        || n != 4
        || range == 0
        || !offset.is_multiple_of(4)
        || offset
            .checked_add(range)
            .is_none_or(|end| end > unsafe { &*bo.cast::<Vec<u8>>() }.len() as u64)
    {
        return ptr::null_mut();
    }
    let bias = unsafe { bytes.cast::<u32>().read_unaligned() };
    CALLS.lock().unwrap().push(Call {
        resources: [program.addr(), bo.addr()],
        program: info,
        offset,
        groups,
        range,
        bias,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
) {
    // Query promoted and standalone forms separately.
    let mut core = vk::PhysicalDeviceVulkan13Features::default();
    let mut single = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
    unsafe {
        features(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut core),
        );
        features(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut single),
        );
    }
    assert_eq!(
        (
            core.shader_zero_initialize_workgroup_memory,
            single.shader_zero_initialize_workgroup_memory
        ),
        (1, 1)
    );
    test::modes(|robust, info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(
            open(physical, info, ptr::null(), &mut handle),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        );
        let (count, alternatives) = test::exercise(Target::diagnostic(&d, true), robust, true);
        assert_eq!(alternatives, 0);
        let log = std::mem::take(&mut *CALLS.lock().unwrap());
        assert_eq!(log.len(), count);
        let mut calls = log.into_iter().peekable();
        for case in test::cases() {
            // A case owns a single pipeline and output BO through its
            // re-recordings, replay and updates to the descriptor range.
            let resources = calls.peek().unwrap().resources;
            for run in case.runs(robust) {
                assert_eq!(
                    calls.next().unwrap(),
                    Call {
                        resources,
                        program: WorkgroupInfo {
                            set: 0,
                            binding: 0,
                            local_x: case.local,
                            maintenance4: case.maintenance4.into()
                        },
                        offset: if robust { 580 } else { 324 },
                        groups: test::GROUPS,
                        range: run.range,
                        bias: run.bias,
                    }
                );
            }
        }
        assert!(calls.next().is_none());
        d.destroy_device(None);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        assert!(PROGRAMS.lock().unwrap().is_empty());
        eprintln!(
            "loader workgroup robust={robust}, zero and peer dispatches captured, dispatches={count}"
        );
    })
}
