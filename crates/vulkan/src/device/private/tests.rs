//! Exercise the ICD's public PFNs with a host-only queue. No submission
//! or render file is needed for private data, including on child handles.
use super::*;

mod reuse;

// On Linux the same workload runs through the public system loader.
#[cfg(not(target_os = "linux"))]
#[path = "../tests/objects.rs"]
mod objects;

#[cfg(not(target_os = "linux"))]
#[test]
fn public_workload_keeps_only_the_dispatch_device_and_queue() {
    let api = host(true, [1, 1]);
    objects::exercise(&api);
    // SAFETY: the workload returns the live device to its owner.
    unsafe {
        let state = &api.handle().get().unwrap().private;
        assert_eq!(state.table().unwrap().objects.len(), 2);
        api.destroy_device(None);
    }
}

fn host(enabled: bool, hints: [u32; 2]) -> ash::Device {
    // SAFETY: this fixture owns all chain nodes through creation and all
    // returned PFNs refer to code resident in the test binary.
    unsafe {
        let core = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(core.compute)(), true, true);
        let [mut a, mut b] = hints
            .map(|n| vk::DevicePrivateDataCreateInfo::default().private_data_slot_request_count(n));
        let info = vk::DeviceCreateInfo::default()
            .push_next(&mut a)
            .push_next(&mut b);
        logical.private = State::new(enabled, &info).unwrap();
        logical.sampled = true;
        let device = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            device,
        )
    }
}

fn slot(api: &ash::Device) -> Key {
    // SAFETY: the caller owns a live fixture device.
    unsafe {
        api.create_private_data_slot(&Default::default(), None)
            .unwrap()
    }
}

fn round_trip<T: Handle + Copy>(api: &ash::Device, object: T, slot: Key, value: u64) {
    // SAFETY: the owner keeps the object and slot alive through each call.
    unsafe {
        assert_eq!(api.get_private_data(object, slot), 0);
        api.set_private_data(object, slot, value).unwrap();
        assert_eq!(api.get_private_data(object, slot), value);
    }
}

#[test]
fn enabled_only_and_reservations_are_additive_hints() {
    // SAFETY: malformed flags and disabled queries are deliberate ICD
    // validation tests. All pointers and the dispatch device are valid.
    unsafe {
        let disabled = host(false, [3, 5]);
        assert_eq!(
            disabled.create_private_data_slot(&Default::default(), None),
            Err(UNSUPPORTED)
        );
        assert_eq!(
            disabled.set_private_data(disabled.handle(), Key::null(), 2),
            Err(UNSUPPORTED)
        );
        assert_eq!(disabled.get_private_data(disabled.handle(), Key::null()), 0);
        disabled.destroy_private_data_slot(Key::null(), None);
        disabled.destroy_device(None);

        let d = host(true, [3, 5]);
        let bad = vk::PrivateDataSlotCreateInfo::default()
            .flags(vk::PrivateDataSlotCreateFlags::from_raw(1));
        assert_eq!(d.create_private_data_slot(&bad, None), Err(UNSUPPORTED));
        let state = &d.handle().get().unwrap().private;
        assert!(state.table().unwrap().slots.capacity() >= 8);
        let keys: Vec<_> = (0..17).map(|_| slot(&d)).collect();
        for (i, &s) in keys.iter().enumerate() {
            round_trip(&d, d.handle(), s, u64::MAX - i as u64);
        }
        for (i, s) in keys.into_iter().enumerate() {
            assert_eq!(d.get_private_data(d.handle(), s), u64::MAX - i as u64);
            d.destroy_private_data_slot(s, None);
        }
        assert!(state.table().unwrap().slots.is_empty());
        let weak = Arc::downgrade(state.0.as_ref().unwrap());
        d.destroy_device(None);
        assert!(weak.upgrade().is_none());

        let huge = host(true, [u32::MAX, u32::MAX]);
        let s = slot(&huge);
        round_trip(&huge, huge.handle(), s, 1);
        huge.destroy_private_data_slot(s, None);
        huge.destroy_device(None);
    }
}

#[test]
fn checked_object_types_and_foreign_ownership_never_dereference_an_integer() {
    let a = host(true, [0, 0]);
    let b = host(true, [0, 0]);
    // SAFETY: use two live devices and deliberately wrong opaque object
    // keys on the ICD's checked path. They must not be treated as pointers.
    unsafe {
        let ka = slot(&a);
        let kb = slot(&b);
        let device = a.handle();
        let q = a.get_device_queue(0, 0);
        let fence = a.create_fence(&Default::default(), None).unwrap();
        let sem = a.create_semaphore(&Default::default(), None).unwrap();
        let event = a.create_event(&Default::default(), None).unwrap();
        let sampler = a.create_sampler(&Default::default(), None).unwrap();
        let cache = a.create_pipeline_cache(&Default::default(), None).unwrap();
        round_trip(&a, device, ka, 1);
        round_trip(&a, q, ka, 2);
        round_trip(&a, fence, ka, 3);
        round_trip(&a, sem, ka, 4);
        round_trip(&a, event, ka, 5);
        round_trip(&a, sampler, ka, 6);
        round_trip(&a, cache, ka, 7);
        round_trip(&a, ka, ka, 8);
        round_trip(&b, b.handle(), kb, 9);
        for obj in [
            vk::Buffer::null(),
            vk::Buffer::from_raw(u64::MAX),
            vk::Buffer::from_raw(fence.as_raw()),
        ] {
            assert_eq!(a.set_private_data(obj, ka, 55), Err(INVALID));
            assert_eq!(a.get_private_data(obj, ka), 0);
        }
        assert_eq!(a.set_private_data(device, kb, 55), Err(INVALID));
        assert_eq!(b.set_private_data(q, kb, 55), Err(INVALID));
        assert_eq!(b.set_private_data(fence, kb, 55), Err(INVALID));
        assert_eq!(b.set_private_data(sampler, kb, 55), Err(INVALID));
        assert_eq!(b.set_private_data(device, kb, 55), Err(INVALID));
        assert_eq!(b.get_private_data(q, ka), 0);
        b.destroy_private_data_slot(ka, None);
        assert_eq!(a.get_private_data(device, ka), 1);
        assert_eq!(
            a.get_private_data(a.get_device_queue2(&Default::default()), ka),
            2
        );
        assert_eq!(a.get_private_data(fence, ka), 3);
        assert_eq!(b.get_private_data(b.handle(), kb), 9);
        a.set_private_data(device, ka, 0).unwrap();
        assert_eq!(a.get_private_data(device, ka), 0);
        a.destroy_fence(fence, None);
        a.destroy_semaphore(sem, None);
        a.destroy_event(event, None);
        a.destroy_sampler(sampler, None);
        a.destroy_pipeline_cache(cache, None);
        a.destroy_private_data_slot(ka, None);
        b.destroy_private_data_slot(kb, None);
        a.destroy_device(None);
        b.destroy_device(None);
    }
}

#[test]
fn command_and_descriptor_pool_retirement_unregister_children() {
    let d = host(true, [1, 0]);
    let s = slot(&d);
    // SAFETY: the pool owns its children. After reset/destruction the test
    // inspects only the numeric registry, never the released handles.
    unsafe {
        let p = d.create_command_pool(&Default::default(), None).unwrap();
        let buffers = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(p)
                    .command_buffer_count(2),
            )
            .unwrap();
        let layout = d
            .create_descriptor_set_layout(&Default::default(), None)
            .unwrap();
        let pipeline = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout]),
                None,
            )
            .unwrap();
        let pool = d
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2), None)
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[layout; 2]),
            )
            .unwrap();
        round_trip(&d, p, s, 1);
        round_trip(&d, buffers[0], s, 2);
        round_trip(&d, buffers[1], s, 3);
        round_trip(&d, pool, s, 4);
        round_trip(&d, sets[0], s, 5);
        round_trip(&d, sets[1], s, 6);
        round_trip(&d, layout, s, 7);
        round_trip(&d, pipeline, s, 8);
        d.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
        d.free_command_buffers(p, &buffers[..1]);
        assert_eq!(d.get_private_data(buffers[1], s), 3);
        assert_eq!(d.get_private_data(pool, s), 4);
        let state = &d.handle().get().unwrap().private;
        assert_eq!(state.table().unwrap().slots[&s.as_raw()].len(), 5);
        d.destroy_command_pool(p, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(pipeline, None);
        d.destroy_descriptor_set_layout(layout, None);
        assert!(state.table().unwrap().slots[&s.as_raw()].is_empty());
        d.destroy_private_data_slot(s, None);
        assert_eq!(state.table().unwrap().objects.len(), 2);
        d.destroy_device(None);
    }
}

#[test]
fn concurrent_slots_do_not_tear_or_mix_values() {
    let d = host(true, [0, 0]);
    let shared = slot(&d);
    let barrier = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for i in 1..=6u32 {
            let d = &d;
            let barrier = &barrier;
            scope.spawn(move || {
                let local = slot(d);
                let handle = d.handle();
                barrier.wait();
                // SAFETY: each thread destroys only its own local slots.
                // The shared device and slot live until all threads join.
                unsafe {
                    for n in 0..128u32 {
                        let high = (i << 16) | n;
                        let word = (u64::from(high) << 32) | u64::from(!high);
                        d.set_private_data(handle, local, word).unwrap();
                        d.set_private_data(handle, shared, word).unwrap();
                        let got = d.get_private_data(handle, shared);
                        assert_eq!(got as u32, !((got >> 32) as u32));
                        assert_eq!(d.get_private_data(handle, local), word);
                        let tmp = slot(d);
                        round_trip(d, tmp, shared, word);
                        d.destroy_private_data_slot(tmp, None);
                    }
                    d.destroy_private_data_slot(local, None);
                }
            });
        }
    });
    // SAFETY: no other thread can access these handles now.
    unsafe {
        d.destroy_private_data_slot(shared, None);
        d.destroy_device(None);
    }
}
