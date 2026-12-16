//! Deterministic clock injection at the final core ABI boundary. Track the
//! existing indexed dispatch recorder and the query transfer callback. Never
//! write a shader result or a copied query into application memory.
use super::*;
use crate::device::tests::{compute_cases::Target, timestamp as test};
use g31_abi::TimestampInfo;

const BITS: u32 = 36;
const HZ: u64 = 19_200_000;
const MASK: u64 = (1 << BITS) - 1;
const PAIRS: [[u64; 2]; 8] = [
    [0, 0],
    [(1 << 32) + 1, (1 << 32) + 4],
    [MASK - 1, MASK],
    [MASK, 2],
    [3, 7],
    [8, 8],
    [9, 12],
    [13, 19],
];

#[derive(Default)]
struct Trace {
    markers: Vec<Marker>,
    copies: Vec<(usize, u64, Vec<u8>)>,
}
struct Marker {
    fence: usize,
    dispatches: usize,
    draws: usize,
    complete: bool,
    read: bool,
    destroyed: bool,
}
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

pub(super) unsafe extern "C" fn info(_: Token, out: *mut TimestampInfo) -> bool {
    if out.is_null() || !out.is_aligned() {
        return false;
    }
    unsafe {
        out.write(TimestampInfo {
            frequency_hz: HZ,
            valid_bits: BITS,
            reserved: 0,
        })
    }
    true
}
fn fence() -> Token {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
pub(super) unsafe extern "C" fn write(_: Token, out: *mut Token) -> Token {
    if out.is_null() || !out.is_aligned() {
        return ptr::null_mut();
    }
    let mut trace = TRACE.lock().unwrap();
    let Some(trace) = trace.as_mut() else {
        return ptr::null_mut();
    };
    let id = trace.markers.len();
    if id >= 2 * PAIRS.len() {
        return ptr::null_mut();
    }
    let token = fence();
    trace.markers.push(Marker {
        fence: token.addr(),
        dispatches: INDEXED.lock().unwrap().len(),
        draws: graphics::event_count(),
        complete: false,
        read: false,
        destroyed: false,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    unsafe { out.write(Box::into_raw(Box::new(id)).cast()) };
    token
}

pub(super) fn completed(token: Token) {
    let mut trace = TRACE.lock().unwrap();
    if let Some(t) = trace.as_mut()
        && let Some(marker) = t.markers.last_mut()
        && marker.fence == token.addr()
    {
        marker.complete = true;
    }
}
pub(super) unsafe extern "C" fn read(slot: Token, out: *mut u64) -> bool {
    if slot.is_null() || out.is_null() || !out.is_aligned() {
        return false;
    }
    // SAFETY: the private marker is one live boxed index returned by write.
    let id = unsafe { *slot.cast::<usize>() };
    let mut trace = TRACE.lock().unwrap();
    let Some(marker) = trace.as_mut().and_then(|t| t.markers.get_mut(id)) else {
        return false;
    };
    if !marker.complete || marker.read {
        return false;
    }
    marker.read = true;
    // Fill every invalid high bit to detect implementations exposing raw
    // upper bits. Zero and all ones in the low bits are ordinary timestamps.
    unsafe {
        out.write(PAIRS[id / 2][id % 2] | !MASK);
    }
    true
}
pub(super) unsafe extern "C" fn destroy(slot: Token) {
    if slot.is_null() {
        return;
    }
    // SAFETY: the ICD returns ownership of this marker exactly once.
    let id = unsafe { Box::from_raw(slot.cast::<usize>()) };
    if let Some(marker) = TRACE
        .lock()
        .unwrap()
        .as_mut()
        .and_then(|t| t.markers.get_mut(*id))
    {
        marker.destroyed = true;
    }
    LIVE.fetch_sub(1, Ordering::SeqCst);
}

pub(super) unsafe fn capture(
    src: Token,
    dst: Token,
    offset: u64,
    bytes: u64,
    data: *const u8,
) -> Option<Token> {
    let mut trace = TRACE.lock().unwrap();
    let active = trace.as_mut()?;
    if !src.is_null() || dst.is_null() || data.is_null() || !matches!(bytes, 8 | 16) {
        return Some(ptr::null_mut());
    }
    // SAFETY: transfer::capture already checked the destination BO. The
    // core ABI supplies an inline byte array valid for the callback.
    let payload = unsafe { std::slice::from_raw_parts(data, bytes as usize) };
    active.copies.push((dst.addr(), offset, payload.to_vec()));
    Some(fence())
}

fn verify(trace: Trace, ticks: &[[u64; 2]], calls: &[Dispatch]) {
    assert_eq!(ticks, &PAIRS[..ticks.len()]);
    assert_eq!(trace.markers.len(), ticks.len() * 2);
    assert_eq!(trace.copies.len(), ticks.len() * 4);
    assert_eq!(calls.len(), ticks.len());
    for (index, m) in trace.markers.iter().enumerate() {
        assert!(m.complete && m.read && m.destroyed);
        assert_eq!(m.dispatches, index.div_ceil(2));
        assert_eq!(m.draws, 0);
    }
    let dst = trace.copies[0].0;
    for (i, pair) in ticks.iter().enumerate() {
        let params = if i < ticks.len() - 4 {
            test::HOST
        } else {
            test::QUEUED
        };
        let mut push = [0; 8];
        push.copy_from_slice(params.map(u32::to_ne_bytes).as_flattened());
        assert_eq!(
            calls[i],
            (324, test::GROUPS, u64::from(test::WORDS) * 4, push, 7)
        );
        for (row, &value) in pair.iter().enumerate() {
            let (bo, offset, data) = &trace.copies[4 * i + row];
            assert_eq!((*bo, *offset, data.len()), (dst, 320 + 32 * row as u64, 16));
            assert_eq!(data[..8], value.to_ne_bytes());
            assert_ne!(data[8..], [0; 8]);
            let (bo, offset, data) = &trace.copies[4 * i + 2 + row];
            assert_eq!((*bo, *offset, data.len()), (dst, 384 + 16 * row as u64, 8));
            assert_eq!(data[..4], (value as u32).to_ne_bytes());
            assert_ne!(data[4..], [0; 4]);
        }
    }
}

pub(super) fn exercise(
    p: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    props: vk::PFN_vkGetPhysicalDeviceProperties2,
    queues: vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties2,
) {
    let (bits, period) = test::capabilities(p, features, props, queues);
    assert_eq!(bits, BITS);
    assert!((period - 1e9_f32 / HZ as f32).abs() <= period * f32::EPSILON);
    test::modes(|mode, info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(open(p, info, ptr::null(), &mut handle), vk::Result::SUCCESS);
        let d = ash::Device::load_with(
            |n| gpa(handle, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        );
        assert!(INDEXED.lock().unwrap().is_empty());
        assert!(TRACE.lock().unwrap().replace(Trace::default()).is_none());
        let ticks = test::exercise(Target::diagnostic(&d, true), mode, bits, "loader");
        let trace = TRACE.lock().unwrap().take().unwrap();
        let calls = std::mem::take(&mut *INDEXED.lock().unwrap());
        verify(trace, &ticks, &calls);
        if mode == "queue-only" {
            for dynamic in [false, true] {
                assert!(TRACE.lock().unwrap().replace(Trace::default()).is_none());
                let ticks = super::super::draw::timed(&d, dynamic, false, 1, BITS);
                let trace = TRACE.lock().unwrap().take().unwrap();
                assert_eq!(ticks, [0, 0, (1 << 32) + 1, (1 << 32) + 4, MASK - 1, MASK]);
                assert_eq!(trace.markers.len(), 6);
                for (marker, count) in trace.markers.iter().zip([0, 1, 2, 2, 2, 2]) {
                    assert!(marker.complete && marker.read && marker.destroyed);
                    assert_eq!((marker.dispatches, marker.draws), (0, count));
                }
                assert!(trace.copies.is_empty());
                graphics::timed(dynamic);
                eprintln!(
                    "loader timestamp dynamic={dynamic}, HOST, clear and draw order captured"
                );
            }
        }
        d.destroy_device(None);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    });
}
