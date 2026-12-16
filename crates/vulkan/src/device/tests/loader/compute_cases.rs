//! Observe shader reflection and immutable dispatch arguments at the
//! core boundary. This recorder never writes a shader output.
use super::super::compute_cases::{Input, Target, dots, layouts, signed};
use super::*;
use g31_abi::DotInfo;
pub(super) mod specs;
pub(super) static PROGRAMS: Mutex<Vec<(usize, DotInfo)>> = Mutex::new(Vec::new());
#[derive(Debug, PartialEq, Eq)]
struct Call {
    info: DotInfo,
    offset: u64,
    groups: u32,
    range: u64,
    push: Vec<u32>,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    n: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut DotInfo,
) -> Token {
    let ops = unsafe { core().compute_dot().unwrap() };
    let token = unsafe { (ops.compile_dot)(code, n, entry, specs, count, out) };
    if !token.is_null() {
        PROGRAMS
            .lock()
            .unwrap()
            .push((token.addr(), unsafe { *out }));
    }
    token
}
pub(super) unsafe extern "C" fn destroy(token: Token) {
    PROGRAMS
        .lock()
        .unwrap()
        .retain(|(id, _)| *id != token.addr());
    unsafe { (core().compute_dot().unwrap().destroy_dot)(token) }
}
pub(super) unsafe extern "C" fn submit(
    _: Token,
    token: Token,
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
        .find(|(id, _)| *id == token.addr())
    else {
        return ptr::null_mut();
    };
    if bytes.is_null()
        || bo.is_null()
        || !matches!(n, 12 | 20 | 28 | 36)
        || offset
            .checked_add(range)
            .is_none_or(|end| end > unsafe { &*bo.cast::<Vec<u8>>() }.len() as u64)
        || u64::from(groups) * u64::from(info.local_x) * 32 > range
    {
        return ptr::null_mut();
    }
    let push = unsafe { std::slice::from_raw_parts(bytes, n) }
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    CALLS.lock().unwrap().push(Call {
        info,
        offset,
        groups,
        range,
        push,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

fn signed_trace(target: Target<'_>, input: Input) {
    let n = specs::capture(|| signed::exercise(target, input));
    let records = std::mem::take(&mut *INDEXED.lock().unwrap());
    assert_eq!(records.len(), n);
    let offset = if input == Input::Dynamic { 580 } else { 324 };
    let mut calls = records.into_iter();
    for (_, bias, [a, b]) in signed::CASES {
        for uniform in [a, b, a] {
            let words = [bias, uniform].map(i32::to_le_bytes);
            let push: [u8; 8] = words.as_flattened().try_into().unwrap();
            assert_eq!(
                calls.next(),
                Some((offset, signed::GROUPS, signed::RANGE, push, 7))
            );
        }
    }
    assert!(calls.next().is_none());
    eprintln!(
        "loader i32 input={input:?} specs=-7/3/-1 replay=A/B/A dispatches={n} uniform values and ranges verified"
    );
}

fn layout_trace(target: Target<'_>, profile: layouts::Profile, input: Input) {
    if profile == layouts::Profile::Extended && input != Input::Inline {
        signed_trace(target, input);
    }
    let n = layouts::exercise(target, profile, input);
    let records = std::mem::take(&mut *INDEXED.lock().unwrap());
    assert_eq!(records.len(), n);
    let mut calls = records.into_iter();
    for (index, case) in layouts::cases(profile).into_iter().enumerate() {
        for step in 0..2 {
            let words = case.pair(index, step).map(u32::to_le_bytes);
            let push: [u8; 8] = words.as_flattened().try_into().unwrap();
            assert_eq!(
                calls.next(),
                Some((324, layouts::GROUPS, layouts::OUTPUT, push, 7)),
                "{} {input:?} step={step}",
                case.name
            );
        }
    }
    assert!(calls.next().is_none());
    eprintln!(
        "loader layout={profile:?} input={input:?} dispatches={n} uniform values and ranges verified"
    );
}
fn dot_trace(target: Target<'_>, mode: dots::Mode) {
    let n = dots::exercise(target, mode);
    let records = std::mem::take(&mut *CALLS.lock().unwrap());
    assert_eq!(records.len(), n);
    let mut calls = records.into_iter();
    for case in dots::cases(mode) {
        for i in 0..dots::INPUTS {
            assert_eq!(
                calls.next().unwrap(),
                Call {
                    info: case.info,
                    offset: 324,
                    groups: case.groups(),
                    range: case.bytes(),
                    push: case.push(i)
                }
            );
        }
    }
    assert!(calls.next().is_none());
    eprintln!("loader dot={mode:?} dispatches={n} shapes, parameters and ranges verified");
}

fn queries(
    physical: vk::PhysicalDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    properties: vk::PFN_vkGetPhysicalDeviceProperties2,
) {
    let mut uniform = vk::PhysicalDeviceUniformBufferStandardLayoutFeatures::default();
    let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut separate = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let mut aggregate = vk::PhysicalDeviceVulkan13Properties::default();
    // Poison all thirty fields to detect unhandled output records and
    // compare the promoted and standalone property queries independently.
    macro_rules! flags {
        ($($field:ident),+ $(,)?) => {{
            $(separate.$field=1;aggregate.$field=1;)+
            unsafe{
                properties(physical,&mut vk::PhysicalDeviceProperties2::default().push_next(&mut separate));
                properties(physical,&mut vk::PhysicalDeviceProperties2::default().push_next(&mut aggregate));
            }
            assert_eq!([$(separate.$field,)+],[0;30]);
            assert_eq!([$(aggregate.$field,)+],[0;30]);
        }}
    }
    flags!(
        integer_dot_product8_bit_unsigned_accelerated,
        integer_dot_product8_bit_signed_accelerated,
        integer_dot_product8_bit_mixed_signedness_accelerated,
        integer_dot_product4x8_bit_packed_unsigned_accelerated,
        integer_dot_product4x8_bit_packed_signed_accelerated,
        integer_dot_product4x8_bit_packed_mixed_signedness_accelerated,
        integer_dot_product16_bit_unsigned_accelerated,
        integer_dot_product16_bit_signed_accelerated,
        integer_dot_product16_bit_mixed_signedness_accelerated,
        integer_dot_product32_bit_unsigned_accelerated,
        integer_dot_product32_bit_signed_accelerated,
        integer_dot_product32_bit_mixed_signedness_accelerated,
        integer_dot_product64_bit_unsigned_accelerated,
        integer_dot_product64_bit_signed_accelerated,
        integer_dot_product64_bit_mixed_signedness_accelerated,
        integer_dot_product_accumulating_saturating8_bit_unsigned_accelerated,
        integer_dot_product_accumulating_saturating8_bit_signed_accelerated,
        integer_dot_product_accumulating_saturating8_bit_mixed_signedness_accelerated,
        integer_dot_product_accumulating_saturating4x8_bit_packed_unsigned_accelerated,
        integer_dot_product_accumulating_saturating4x8_bit_packed_signed_accelerated,
        integer_dot_product_accumulating_saturating16_bit_unsigned_accelerated,
        integer_dot_product_accumulating_saturating16_bit_signed_accelerated,
        integer_dot_product_accumulating_saturating16_bit_mixed_signedness_accelerated,
        integer_dot_product_accumulating_saturating32_bit_unsigned_accelerated,
        integer_dot_product_accumulating_saturating32_bit_signed_accelerated,
        integer_dot_product_accumulating_saturating32_bit_mixed_signedness_accelerated,
        integer_dot_product_accumulating_saturating64_bit_unsigned_accelerated,
        integer_dot_product_accumulating_saturating64_bit_signed_accelerated,
        integer_dot_product_accumulating_saturating64_bit_mixed_signedness_accelerated,
        integer_dot_product8_bit_unsigned_accelerated
    );
    unsafe {
        features(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut uniform)
                .push_next(&mut dot),
        );
    }
    assert_eq!(
        (
            uniform.uniform_buffer_standard_layout,
            dot.shader_integer_dot_product
        ),
        (1, 1)
    );
    eprintln!("loader layout and dot features, 30 scalar acceleration flags verified");
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    properties: vk::PFN_vkGetPhysicalDeviceProperties2,
) {
    queries(physical, features, properties);
    let with = |info: &vk::DeviceCreateInfo<'_>, test: &dyn Fn(Target<'_>)| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(
            open(physical, info, ptr::null(), &mut handle),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            handle,
        );
        test(Target::diagnostic(&d, true));
        d.destroy_device(None);
        assert!(PROGRAMS.lock().unwrap().is_empty());
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    };
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    let create = vk::DeviceCreateInfo::default().queue_create_infos(&queue);
    with(&create, &super::atomic::exercise);
    assert!(super::atomic::retired());
    layouts::modes(false, |profile, input, info| {
        with(info, &|t| layout_trace(t, profile, input))
    });
    dots::modes(|mode, info| with(info, &|t| dot_trace(t, mode)));
}
