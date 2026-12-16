//! The system loader calls the real compiler. Record only the final ABI
//! boundary and leave shader results to independent reference processes.
use super::super::ballots as workload;
use super::*;
use g31_abi::BallotInfo;
pub(super) static PROGRAMS: Mutex<Vec<(usize, BallotInfo)>> = Mutex::new(Vec::new());
#[derive(PartialEq, Eq, Debug)]
struct Call {
    info: BallotInfo,
    offset: u64,
    groups: u32,
    range: u64,
    push: Vec<u8>,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    n: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut BallotInfo,
) -> Token {
    let ops = unsafe { core().compute_ballot().unwrap() };
    let program = unsafe { (ops.compile_ballot)(code, n, entry, specs, count, out) };
    if !program.is_null() {
        PROGRAMS
            .lock()
            .unwrap()
            .push((program.addr(), unsafe { *out }));
    }
    program
}

pub(super) unsafe extern "C" fn destroy(program: Token) {
    PROGRAMS
        .lock()
        .unwrap()
        .retain(|(id, _)| *id != program.addr());
    unsafe { (core().compute_ballot().unwrap().destroy_ballot)(program) }
}

pub(super) unsafe extern "C" fn submit(
    _: Token,
    program: Token,
    push: *const u8,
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
    if !matches!(n, 4 | 8)
        || n != info.push_bytes as usize
        || push.is_null()
        || bo.is_null()
        || offset
            .checked_add(range)
            .is_none_or(|end| end > unsafe { &*bo.cast::<Vec<u8>>() }.len() as u64)
    {
        return ptr::null_mut();
    }
    CALLS.lock().unwrap().push(Call {
        info,
        offset,
        groups,
        range,
        push: unsafe { std::slice::from_raw_parts(push, n) }.to_vec(),
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

fn trace(mode: workload::Mode, width: u32, n: usize) {
    let got = std::mem::take(&mut *CALLS.lock().unwrap());
    assert_eq!(got.len(), n);
    let mut calls = got.into_iter();
    for case in workload::cases(mode) {
        for (source, predicate) in case.inputs(width) {
            let words = case.words(source, predicate).map(u32::to_ne_bytes);
            assert_eq!(
                calls.next().unwrap(),
                Call {
                    info: BallotInfo {
                        set: 0,
                        binding: 0,
                        local_x: case.local,
                        stride: case.stride(),
                        push_bytes: case.push_bytes(),
                        requires: case.requires,
                        push_mask: case.push_mask(),
                        declared_push_mask: case.declared_push_mask()
                    },
                    offset: 324,
                    groups: case.groups(),
                    range: case.bytes(),
                    push: words.as_flattened()[..case.push_bytes() as usize].to_vec(),
                }
            );
        }
    }
    assert!(calls.next().is_none());
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    legacy: vk::PFN_vkGetPhysicalDeviceFeatures,
) {
    let width = g31_abi::SUBGROUP_SIZE;
    let mut core = vk::PhysicalDeviceVulkan12Features::default();
    let mut base = vk::PhysicalDeviceFeatures::default();
    let mut promoted = vk::PhysicalDeviceFeatures2::default().push_next(&mut core);
    let mut types = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut extended = vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures::default();
    unsafe {
        legacy(physical, &mut base);
        features(physical, &mut promoted);
        features(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut types)
                .push_next(&mut extended),
        );
    }
    for f in [promoted.features, base] {
        assert_eq!((f.shader_int16, f.shader_int64), (1, 1));
    }
    assert_eq!(
        (
            types.shader_int8,
            types.shader_float16,
            extended.shader_subgroup_extended_types
        ),
        (1, 1, 1)
    );
    assert_eq!(
        (
            core.shader_int8,
            core.shader_float16,
            core.shader_subgroup_extended_types,
            core.subgroup_broadcast_dynamic_id
        ),
        (1, 1, 1, 1)
    );
    workload::modes(|mode, info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(
            open(physical, info, ptr::null(), &mut handle),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            handle,
        );
        let n = workload::exercise(&d, mode, width, 1, 4, true);
        trace(mode, width, n);
        d.destroy_device(None);
        assert!(PROGRAMS.lock().unwrap().is_empty());
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        eprintln!(
            "loader width={width} ballot={mode:?} dispatches={n} features, push words and ranges verified"
        );
    });
}
