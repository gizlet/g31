//! Fail the second user allocation in a multi-set request. Verify rollback
//! with existing live sets, and observe the lock during user callbacks.
use super::*;
use std::cell::Cell;

#[derive(Default)]
struct Probe {
    pool: Cell<vk::DescriptorPool>,
    calls: Cell<usize>,
    fail_at: Cell<usize>,
    outstanding: Cell<usize>,
    locked: Cell<bool>,
}
impl Probe {
    fn observe(&self) {
        let pool = self.pool.get();
        if !pool.is_null() {
            // SAFETY: the probe stores the fixture handle strictly between
            // pool creation and destruction. This never calls a Vulkan PFN.
            if !unsafe { pool.get() }.is_ok_and(|p| p.ledger_available()) {
                self.locked.set(true);
            }
        }
    }
}

unsafe extern "system" fn allocate(
    user: *mut c_void,
    size: usize,
    align: usize,
    _: vk::SystemAllocationScope,
) -> *mut c_void {
    // SAFETY: the single-threaded fixture owns this probe through cleanup.
    let probe = unsafe { &*user.cast::<Probe>() };
    probe.observe();
    probe.calls.set(probe.calls.get() + 1);
    if probe.calls.get() == probe.fail_at.get() || align > align_of::<libc::max_align_t>() {
        return ptr::null_mut();
    }
    let raw = unsafe { libc::malloc(size) };
    if !raw.is_null() {
        probe.outstanding.set(probe.outstanding.get() + 1);
    }
    raw
}

unsafe extern "system" fn realloc(
    _: *mut c_void,
    _: *mut c_void,
    _: usize,
    _: usize,
    _: vk::SystemAllocationScope,
) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "system" fn free(user: *mut c_void, raw: *mut c_void) {
    if !raw.is_null() {
        // SAFETY: every non-null block came from allocate() above.
        let probe = unsafe { &*user.cast::<Probe>() };
        probe.observe();
        probe
            .outstanding
            .set(probe.outstanding.get().wrapping_sub(1));
        unsafe { libc::free(raw) };
    }
}

#[test]
fn callback_failure_cleans_every_staged_set_and_preserves_published_state() {
    let mut h = Host::new(true, false);
    let schema = h
        .layout(&[bind(0, BLOCK, 8), bind(1, UBO, 2)], &[])
        .unwrap();
    let layout = h.pipeline(&[schema]).unwrap();
    let probe = Probe::default();
    let alloc = vk::AllocationCallbacks::default()
        .user_data(ptr::from_ref(&probe).cast_mut().cast())
        .pfn_allocation(Some(allocate))
        .pfn_reallocation(Some(realloc))
        .pfn_free(Some(free));
    let sizes = [(BLOCK, 32), (UBO, 8)]
        .map(|(ty, n)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
    let mut ext = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
        .max_inline_uniform_block_bindings(4);
    let desc = vk::DescriptorPoolCreateInfo::default()
        .max_sets(4)
        .pool_sizes(&sizes)
        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        .push_next(&mut ext);
    // SAFETY: callbacks and their state remain live until the final destroy.
    unsafe {
        let pool = h.api.create_descriptor_pool(&desc, Some(&alloc)).unwrap();
        probe.pool.set(pool);
        let live = h.sets(pool, &[schema]).unwrap()[0];
        h.inline(live, 0, 0, &[36; 4]);
        let bound = capture(live, &layout, 0, &[]).unwrap();
        assert_eq!(probe.outstanding.get(), 2);
        let defs = [schema; 3];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&defs);
        for fail in 1..=3 {
            probe.fail_at.set(probe.calls.get() + fail);
            let mut out = [live; 3];
            let status =
                (h.api.fp_v1_0().allocate_descriptor_sets)(h.api.handle(), &info, out.as_mut_ptr());
            assert_eq!(status, OOM);
            assert_eq!(out, [SetHandle::null(); 3]);
            assert_eq!(probe.outstanding.get(), 2);
            assert_eq!(bytes(&bound, 0, 0, 4).unwrap(), [36; 4]);
        }
        probe.fail_at.set(0);
        let fresh = h.sets(pool, &defs).unwrap();
        let calls = probe.calls.get();
        assert_eq!(
            h.sets(pool, &[schema]),
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
        );
        assert_eq!(probe.calls.get(), calls);
        h.api.free_descriptor_sets(pool, &fresh).unwrap();
        assert_eq!(probe.outstanding.get(), 2);
        h.api
            .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
        assert_eq!(probe.outstanding.get(), 1);
        assert!(bytes(&bound, 0, 0, 4).is_err());
        h.sets(pool, &[schema; 4]).unwrap();
        probe.pool.set(vk::DescriptorPool::null());
        h.api.destroy_descriptor_pool(pool, Some(&alloc));
    }
    assert_eq!(probe.outstanding.get(), 0);
    assert!(!probe.locked.get());
}
