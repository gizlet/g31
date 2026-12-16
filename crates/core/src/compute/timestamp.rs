//! Reserve both client handles before submitting. The marker owns a clone
//! of the ordinary fence and retains its job and readback until destruction.
use super::{Device, Handle, allocate, null_mut, release};
use g31_abi::TimestampInfo;
use g31_linux::Timestamp;

type Slot = Option<Timestamp>;

pub(super) unsafe extern "C" fn info(device: Handle, out: *mut TimestampInfo) -> bool {
    if out.is_null() || !out.is_aligned() {
        return false;
    }
    // SAFETY: the caller retains the device and supplies a writable record.
    let value = if device.cast::<Device>().is_aligned() {
        unsafe { device.cast::<Device>().as_ref() }.and_then(Device::timestamp_info)
    } else {
        None
    };
    unsafe { out.write(value.unwrap_or_default()) };
    value.is_some()
}

pub(super) unsafe extern "C" fn write(device: Handle, out: *mut Handle) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    unsafe { out.write(null_mut()) };
    if device.is_null() || !device.cast::<Device>().is_aligned() {
        return null_mut();
    }
    let slot = allocate(Slot::None);
    if slot.is_null() {
        return null_mut();
    }
    let fence = crate::fence::issue(|| {
        // SAFETY: the device is borrowed through this call. The slot is
        // exclusively owned and remains unpublished until issue succeeds.
        let marker = unsafe { &*device.cast::<Device>() }.write_timestamp(&[])?;
        let fence = marker.fence().clone();
        unsafe { *slot = Some(marker) };
        Ok(fence)
    });
    if fence.is_null() {
        unsafe { release(slot) };
    } else {
        unsafe { out.write(slot.cast()) };
    }
    fence
}

pub(super) unsafe extern "C" fn read(token: Handle, out: *mut u64) -> bool {
    if token.is_null() || !token.cast::<Slot>().is_aligned() || out.is_null() || !out.is_aligned() {
        return false;
    }
    // SAFETY: the caller keeps the published token alive through this read.
    let Some(marker) = (unsafe { &*token.cast::<Slot>() }) else {
        return false;
    };
    let Ok(raw) = marker.read() else { return false };
    unsafe { out.write(raw) };
    true
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: null or the sole remaining owner of the published marker.
    unsafe { release(token.cast::<Slot>()) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_abi as abi;
    use std::{
        ptr,
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn timestamp_abi_requires_the_whole_prefix_before_following_the_table() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn absent() -> *const abi::Compute {
            CALLS.fetch_add(1, Ordering::Relaxed);
            ptr::null()
        }
        // SAFETY: immutable static table. The absent provider never
        // returns a pointer, even when all required bits are present.
        unsafe {
            let root = abi::resolve(crate::g31_get_api_v1, abi::TIMESTAMP_FEATURES).unwrap();
            let t = root.compute_timestamp().unwrap();
            let mut api = abi::Api { ..*root };
            api.header.features = abi::WORKGROUP_FEATURES;
            assert!(ptr::eq(&t.base, api.compute_workgroup().unwrap()));
            assert!(api.compute_timestamp().is_none());
            api.compute = absent;
            let mut bits = abi::TIMESTAMP_FEATURES;
            while bits != 0 {
                api.header.features = root.header.features & !(1 << bits.trailing_zeros());
                assert!(api.compute_timestamp().is_none());
                bits &= bits - 1;
            }
            api.header = root.header;
            api.header.bytes -= 1;
            assert!(api.compute_timestamp().is_none());
            assert_eq!(CALLS.load(Ordering::Relaxed), 0);
            api.header = root.header;
            assert!(api.compute_timestamp().is_none());
            assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn missing_inputs_do_not_publish_a_fence_marker_or_ticks() {
        // SAFETY: empty inputs exercise the negotiated failure paths.
        unsafe {
            let api = abi::resolve(crate::g31_get_api_v1, abi::TIMESTAMP_FEATURES).unwrap();
            let t = api.compute_timestamp().unwrap();
            let mut clock = TimestampInfo {
                frequency_hz: 1,
                valid_bits: 36,
                reserved: 1,
            };
            assert!(!(t.timestamp_info)(null_mut(), &mut clock));
            assert_eq!(clock, TimestampInfo::default());
            assert!(!(t.timestamp_info)(null_mut(), null_mut()));
            let mut token = ptr::dangling_mut();
            assert!((t.write_timestamp)(null_mut(), &mut token).is_null());
            assert!(token.is_null());
            assert!((t.write_timestamp)(null_mut(), null_mut()).is_null());
            let mut ticks = 0xcccc;
            assert!(!(t.read_timestamp)(token, &mut ticks));
            assert_eq!(ticks, 0xcccc);
            (t.destroy_timestamp)(token);
            let empty: Handle = allocate(Slot::None).cast();
            assert!(!empty.is_null());
            assert!(!(t.read_timestamp)(empty, &mut ticks));
            assert!(!(t.read_timestamp)(empty, null_mut()));
            assert_eq!(ticks, 0xcccc);
            (t.destroy_timestamp)(empty);
        }
    }
}
