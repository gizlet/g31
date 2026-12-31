//! Asynchronous work for clients with their own queue progress service.
//! The Linux retirement service holds all kernel resources independently
//! of the lifetime of this client-visible fence.

use g31_abi::{Handle, allocate, release};
use g31_linux::{Buffer, Device, Fence, Status};
use std::ptr::null_mut;

type Slot = Option<Fence>;

pub(crate) unsafe extern "C" fn clear_async(
    device: Handle,
    destination: Handle,
    width: u32,
    height: u32,
    stride: u32,
    rgba: u32,
) -> Handle {
    // SAFETY: both objects are borrowed for the duration of submission.
    let (Some(device), Some(buffer)) = (unsafe { device.cast::<Device>().as_ref() }, unsafe {
        destination.cast::<Buffer>().as_ref()
    }) else {
        return null_mut();
    };
    if buffer.file_id() != device.id() || u64::from(stride) * u64::from(height) > buffer.size() {
        return null_mut();
    }
    issue(|| device.clear_rgba8(buffer, [width, height], stride, rgba.to_le_bytes(), &[]))
}

pub(crate) fn issue(start: impl FnOnce() -> std::io::Result<Fence>) -> Handle {
    // Reserve before issuing work. A host allocation failure cannot turn an
    // accepted GPU submission into an unobservable result.
    let slot = allocate(Slot::None);
    if slot.is_null() {
        return null_mut();
    }
    match start() {
        Ok(fence) => {
            // SAFETY: exclusive initialized slot, published only below.
            unsafe { *slot = Some(fence) };
            slot.cast()
        }
        Err(e) => {
            g31_linux::report(format_args!("a job was left out: {e}"));
            // SAFETY: no caller can observe this slot.
            unsafe { release(slot) };
            null_mut()
        }
    }
}

fn status(value: Status) -> i32 {
    match value {
        Status::Active => 0,
        Status::Success => 1,
        Status::Failed(errno) if (1..=4095).contains(&errno) => -errno,
        _ => i32::MIN,
    }
}

pub(crate) unsafe extern "C" fn fence_status(handle: Handle) -> i32 {
    // SAFETY: concurrent readers retain their borrow until the call ends.
    match unsafe { handle.cast::<Slot>().as_ref() } {
        Some(Some(fence)) => status(fence.status()),
        _ => i32::MIN,
    }
}

pub(crate) unsafe extern "C" fn fence_destroy(handle: Handle) {
    // SAFETY: consumes the last external reference, or accepts null.
    unsafe { release(handle.cast::<Slot>()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_success_negative_and_unknown_stay_distinct() {
        assert_eq!(status(Status::Active), 0);
        assert_eq!(status(Status::Success), 1);
        assert_eq!(status(Status::Failed(5)), -5);
        assert_eq!(status(Status::Failed(0)), i32::MIN);
        assert_eq!(status(Status::Unknown), i32::MIN);
        // SAFETY: null handles exercise the error paths.
        unsafe {
            assert!(clear_async(null_mut(), null_mut(), 4, 4, 16, 0).is_null());
            assert_eq!(fence_status(null_mut()), i32::MIN);
            fence_destroy(null_mut());
        }
    }
}
