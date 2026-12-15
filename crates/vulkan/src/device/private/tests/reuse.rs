//! A single, fixed-address allocator forces reuse on every successful
//! allocation and returns OOM if a second object is requested while busy.
use super::*;
use std::cell::{Cell, UnsafeCell};

#[repr(C, align(64))]
struct Arena {
    bytes: UnsafeCell<[u8; 1024]>,
    busy: Cell<bool>,
    frees: Cell<u32>,
}

unsafe extern "system" fn allocate(
    user: *mut c_void,
    size: usize,
    align: usize,
    scope: vk::SystemAllocationScope,
) -> *mut c_void {
    // SAFETY: callbacks run on the test thread while Arena is live.
    let arena = unsafe { &*user.cast::<Arena>() };
    if size > 1024
        || align > 64
        || scope != vk::SystemAllocationScope::OBJECT
        || arena.busy.replace(true)
    {
        return ptr::null_mut();
    }
    arena.bytes.get().cast()
}

unsafe extern "system" fn reallocate(
    _: *mut c_void,
    _: *mut c_void,
    _: usize,
    _: usize,
    _: vk::SystemAllocationScope,
) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "system" fn free(user: *mut c_void, address: *mut c_void) {
    // SAFETY: same arena lifetime as allocate.
    let arena = unsafe { &*user.cast::<Arena>() };
    if address == arena.bytes.get().cast() && arena.busy.replace(false) {
        arena.frees.set(arena.frees.get() + 1);
    }
}

#[test]
fn callback_reuse_erases_both_rows_and_columns_and_oom_creates_nothing() {
    let d = host(true, [1, 0]);
    let common = slot(&d);
    let arena = Arena {
        bytes: UnsafeCell::new([0; 1024]),
        busy: Cell::new(false),
        frees: Cell::new(0),
    };
    let cb = vk::AllocationCallbacks::default()
        .user_data(ptr::from_ref(&arena).cast_mut().cast())
        .pfn_allocation(Some(allocate))
        .pfn_reallocation(Some(reallocate))
        .pfn_free(Some(free));
    // SAFETY: every application-allocated slot and buffer is destroyed
    // before the same address is made available again.
    unsafe {
        let info = vk::PrivateDataSlotCreateInfo::default();
        let first = d.create_private_data_slot(&info, Some(&cb)).unwrap();
        round_trip(&d, d.handle(), first, 101);
        round_trip(&d, first, common, 102);
        round_trip(&d, first, first, 103);
        assert_eq!(d.create_private_data_slot(&info, Some(&cb)), Err(OOM));
        assert_eq!(d.get_private_data(first, first), 103);
        d.destroy_private_data_slot(first, Some(&cb));
        assert_eq!(arena.frees.get(), 1);
        let second = d.create_private_data_slot(&info, Some(&cb)).unwrap();
        assert_eq!(second, first);
        round_trip(&d, d.handle(), second, 104);
        round_trip(&d, second, common, 105);
        round_trip(&d, second, second, 106);
        d.destroy_private_data_slot(second, Some(&cb));

        let buffer = vk::BufferCreateInfo::default()
            .size(16)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        for value in [201, 202] {
            let handle = d.create_buffer(&buffer, Some(&cb)).unwrap();
            assert_eq!(handle.as_raw(), first.as_raw());
            round_trip(&d, handle, common, value);
            assert_eq!(d.get_private_data(d.handle(), first), 0);
            assert_eq!(d.set_private_data(handle, first, 303), Err(INVALID));
            d.destroy_buffer(handle, Some(&cb));
        }
        assert_eq!(arena.frees.get(), 4);
        assert!(!arena.busy.get());
        d.destroy_private_data_slot(common, None);
        d.destroy_device(None);
    }
}
