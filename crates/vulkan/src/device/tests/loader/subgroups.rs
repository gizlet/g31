//! Verify submission geometry and immutable core reflection through the
//! Vulkan loader. These callbacks never synthesize shader output.
use super::super::subgroups as workload;
use super::*;
use g31_abi::SubgroupInfo;
mod indirect;

pub(super) static PROGRAMS: Mutex<Vec<(usize, SubgroupInfo)>> = Mutex::new(Vec::new());
#[derive(PartialEq, Eq, Debug)]
struct Call {
    info: SubgroupInfo,
    offset: u64,
    groups: u32,
    range: u64,
}
static TRACE: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    n: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut SubgroupInfo,
) -> Token {
    let ops = unsafe { core().compute_subgroup().unwrap() };
    let token = unsafe { (ops.compile_subgroup)(code, n, entry, specs, count, out) };
    if !token.is_null() {
        PROGRAMS
            .lock()
            .unwrap()
            .push((token.addr(), unsafe { *out }));
    }
    token
}
pub(super) unsafe extern "C" fn destroy(token: Token) {
    PROGRAMS.lock().unwrap().retain(|(k, _)| *k != token.addr());
    unsafe { (core().compute_subgroup().unwrap().destroy_subgroup)(token) }
}
pub(super) unsafe extern "C" fn submit(
    _: Token,
    token: Token,
    bo: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    let Some(&(_, info)) = PROGRAMS
        .lock()
        .unwrap()
        .iter()
        .find(|(k, _)| *k == token.addr())
    else {
        return ptr::null_mut();
    };
    if bo.is_null()
        || offset
            .checked_add(range)
            .is_none_or(|n| n > unsafe { &*bo.cast::<Vec<u8>>() }.len() as u64)
    {
        return ptr::null_mut();
    }
    TRACE.lock().unwrap().push(Call {
        info,
        offset,
        groups,
        range,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    properties: vk::PFN_vkGetPhysicalDeviceProperties2,
) {
    let mut flags = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut basic = vk::PhysicalDeviceSubgroupProperties::default();
    let mut sizing = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut core = vk::PhysicalDeviceVulkan11Properties::default();
    let mut aggregate = vk::PhysicalDeviceVulkan13Properties::default();
    unsafe {
        features(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut flags),
        );
        properties(
            physical,
            &mut vk::PhysicalDeviceProperties2::default()
                .push_next(&mut basic)
                .push_next(&mut sizing),
        );
        properties(
            physical,
            &mut vk::PhysicalDeviceProperties2::default()
                .push_next(&mut core)
                .push_next(&mut aggregate),
        );
    }
    let width = basic.subgroup_size;
    assert_eq!(
        (flags.subgroup_size_control, flags.compute_full_subgroups),
        (1, 1)
    );
    assert_eq!((core.subgroup_size, width), (4, 4));
    for stages in [
        basic.supported_stages,
        core.subgroup_supported_stages,
        sizing.required_subgroup_size_stages,
        aggregate.required_subgroup_size_stages,
    ] {
        assert!(stages == vk::ShaderStageFlags::COMPUTE);
    }
    for ops in [
        basic.supported_operations,
        core.subgroup_supported_operations,
    ] {
        assert!(ops == vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT);
    }
    for (min, max, groups) in [
        (
            sizing.min_subgroup_size,
            sizing.max_subgroup_size,
            sizing.max_compute_workgroup_subgroups,
        ),
        (
            aggregate.min_subgroup_size,
            aggregate.max_subgroup_size,
            aggregate.max_compute_workgroup_subgroups,
        ),
    ] {
        assert_eq!((min, max, groups), (4, 4, 16));
    }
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
        let n = workload::exercise(&d, mode, width, 1, 4, workload::Readback::Recorder);
        let expected = workload::cases(mode, width);
        let trace = std::mem::take(&mut *TRACE.lock().unwrap());
        let indirect = std::mem::take(&mut *COMMANDS.lock().unwrap());
        assert_eq!(expected.len(), n);
        let reads = expected
            .iter()
            .filter(|case| case.indirect)
            .map(|case| case.submissions().count())
            .sum();
        assert_eq!(indirect, vec![268; reads]);
        let mut calls = trace.iter();
        for case in expected {
            for groups in case.submissions().filter(|n| *n != 0) {
                let call = calls.next().unwrap();
                assert_eq!(
                    *call,
                    Call {
                        info: SubgroupInfo {
                            set: 0,
                            binding: 0,
                            local_x: case.local
                        },
                        offset: 324,
                        groups,
                        range: case.bytes()
                    }
                );
            }
        }
        assert!(calls.next().is_none());
        d.destroy_device(None);
        assert!(PROGRAMS.lock().unwrap().is_empty());
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        eprintln!(
            "loader width={width} cases={n} control={} full={} subgroup dispatch and specialization verified",
            mode.control, mode.full
        );
    });
    indirect::exercise(physical, gpa, open);
}
