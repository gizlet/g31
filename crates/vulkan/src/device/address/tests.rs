//! CPU-only PFN fixture. Every logical device has a deliberately overlapping
//! synthetic VA namespace. No kernel submission or instruction execution.
use super::*;
use g31_abi::{Api, Compute, ComputeUniforms};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

mod execution;
type Trace = Arc<Mutex<Stats>>;
#[derive(Default)]
struct Stats {
    next: usize,
    free: Vec<u64>,
    calls: Vec<Vec<u64>>,
    dropped: Vec<u64>,
    stall: Arc<AtomicBool>,
}
struct Storage {
    trace: Trace,
    va: u64,
    bytes: Vec<u8>,
}
unsafe extern "C" fn make(device: Token, n: u32) -> Token {
    let trace = unsafe { &*device.cast::<Trace>() };
    let mut state = trace.lock().unwrap();
    let va = if let Some(va) = state.free.pop() {
        va
    } else {
        state.next += 1;
        0x3000000 + state.next as u64 * 65536
    };
    Box::into_raw(Box::new(Storage {
        va,
        bytes: vec![0; n as usize],
        trace: trace.clone(),
    }))
    .cast()
}
unsafe extern "C" fn destroy_bo(b: Token) {
    let bo = unsafe { Box::from_raw(b.cast::<Storage>()) };
    let mut state = bo.trace.lock().unwrap();
    state.dropped.push(bo.va);
    state.free.push(bo.va);
}
unsafe extern "C" fn close(d: Token) {
    unsafe { drop(Box::from_raw(d.cast::<Trace>())) }
}
unsafe extern "C" fn map(b: Token, offset: u64, count: usize) -> *mut u8 {
    let s = unsafe { &mut *b.cast::<Storage>() };
    let Some(end) = (offset as usize).checked_add(count) else {
        return ptr::null_mut();
    };
    s.bytes
        .get_mut(offset as usize..end)
        .map_or(ptr::null_mut(), |a| a.as_mut_ptr())
}
unsafe extern "C" fn unmap(_: Token) {}
unsafe extern "C" fn address(_: Token, b: Token) -> u64 {
    unsafe { (*b.cast::<Storage>()).va }
}
unsafe extern "C" fn indirect(_: Token, b: Token, offset: u64, out: *mut u32) -> bool {
    let s = unsafe { &*b.cast::<Storage>() };
    let Some(bytes) = s
        .bytes
        .get(offset as usize..)
        .and_then(|p| p.first_chunk::<12>())
    else {
        return false;
    };
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        unsafe { out.add(i).write(u32::from_le_bytes(*word)) }
    }
    true
}
unsafe extern "C" fn submit(
    d: Token,
    _: Token,
    _: *const u8,
    _: usize,
    _: u32,
    list: *const Token,
    n: usize,
) -> Token {
    let trace = unsafe { &*d.cast::<Trace>() };
    let mut values = Vec::new();
    for &b in unsafe { std::slice::from_raw_parts(list, n) } {
        let bo = unsafe { &*b.cast::<Storage>() };
        if !Arc::ptr_eq(&bo.trace, trace) {
            return ptr::null_mut();
        }
        values.push(bo.va);
    }
    values.sort_unstable();
    let mut state = trace.lock().unwrap();
    state.calls.push(values);
    Box::into_raw(Box::new(state.stall.clone())).cast()
}
unsafe extern "C" fn poll(f: Token) -> i32 {
    i32::from(!unsafe { &*f.cast::<Arc<AtomicBool>>() }.load(Ordering::Acquire))
}
unsafe extern "C" fn release(f: Token) {
    unsafe { drop(Box::from_raw(f.cast::<Arc<AtomicBool>>())) }
}
unsafe extern "C" fn no_submit(
    _: Token,
    _: Token,
    _: *const u8,
    _: usize,
    _: Token,
    _: u64,
) -> Token {
    ptr::null_mut()
}
unsafe extern "C" fn no_grid(
    _: Token,
    _: Token,
    _: *const u8,
    _: usize,
    _: Token,
    _: u64,
    _: u32,
    _: u64,
) -> Token {
    ptr::null_mut()
}
unsafe extern "C" fn no_read(_: Token, _: Token, _: u64, _: *mut u32) -> bool {
    false
}
fn core() -> &'static Api {
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::ADDRESS_FEATURES).unwrap() }
}
extern "C" fn table() -> *const Compute {
    static COMPUTE: OnceLock<ComputeAddress> = OnceLock::new();
    ptr::from_ref(COMPUTE.get_or_init(|| {
        let original = unsafe { core().compute_address().unwrap() };
        // SAFETY: these tables consist solely of immutable callbacks. The
        // compiler receives no render-device token. Replace memory operations.
        ComputeAddress {
            buffer_address: address,
            submit_address: submit,
            compile_address: original.compile_address,
            destroy_address: original.destroy_address,
            base: ComputeUniforms {
                uniforms: original.base.uniforms,
                read_uniform: no_read,
                base: Compute {
                    submit: no_submit,
                    submit_1d: no_grid,
                    map,
                    unmap,
                    read_dispatch: indirect,
                    ..unsafe { ptr::read(&original.base.base) }
                },
            },
        }
    }))
    .cast()
}

pub(super) fn fixture(enabled: bool) -> ash::Device {
    device(enabled, Trace::default())
}

fn device(enabled: bool, trace: Trace) -> ash::Device {
    static API: OnceLock<Api> = OnceLock::new();
    let api = API.get_or_init(|| Api {
        create: make,
        destroy: destroy_bo,
        compute: table,
        // This fixture deliberately implements only the address prefix.
        header: g31_abi::Header::new(
            core().header.features
                & !(g31_abi::COMPUTE_VISIBILITY
                    | g31_abi::COMPUTE_SUBGROUP
                    | g31_abi::COMPUTE_BALLOT
                    | g31_abi::COMPUTE_LAYOUT
                    | g31_abi::COMPUTE_DOT
                    | g31_abi::COMPUTE_ROBUST
                    | g31_abi::COMPUTE_WORKGROUP
                    | g31_abi::COMPUTE_TIMESTAMP),
        ),
        close,
        fence_status: poll,
        fence_destroy: release,
        ..unsafe { ptr::read(core()) }
    });
    let render = Arc::new(Render {
        api,
        device: Box::into_raw(Box::new(trace)).cast(),
    });
    let queue = queue::Queue::from_render(render.clone(), 8).unwrap();
    let mut logical = Logical::new(queue, render.compute(), false, true);
    logical.max_buffer_size = 65536;
    logical.cache_control = true;
    if enabled {
        logical.addresses = Some(Space::new(&render).unwrap())
    }
    let d = vk::Device::new_handle(
        logical,
        Allocator::default(),
        vk::SystemAllocationScope::DEVICE,
    )
    .unwrap();
    unsafe {
        ash::Device::load_with(
            |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            d,
        )
    }
}
