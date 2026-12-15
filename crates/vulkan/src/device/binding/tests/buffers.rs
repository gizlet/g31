use super::*;

fn uniform(bound: &Bound, index: usize, slot: u32, offset: u32) -> Result<View> {
    match bound.uniform(&bound.layout, index, slot, offset, true)? {
        Some(Uniform::Buffer(view)) => Ok(view),
        _ => Err(INVALID),
    }
}

fn desc(b: vk::Buffer, offset: u64, range: u64) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo {
        buffer: b,
        offset,
        range,
    }
}

#[test]
fn offsets_follow_sparse_binding_and_array_order_with_storage_in_the_middle() {
    let mut h = Host::new(true, true);
    let schema = h
        .layout(
            &[
                bind(11, DYN, 1),
                bind(5, DYNAMIC_STORAGE, 1),
                bind(1, DYN, 2),
                bind(4, UBO, 1),
            ],
            &[],
        )
        .unwrap();
    let sorted = h
        .layout(
            &[
                bind(1, DYN, 2),
                bind(4, UBO, 1),
                bind(5, DYNAMIC_STORAGE, 1),
                bind(11, DYN, 1),
            ],
            &[],
        )
        .unwrap();
    let p = h.pipeline(&[sorted]).unwrap();
    let pool = h
        .pool(&[(DYN, 3), (UBO, 1), (DYNAMIC_STORAGE, 1)], None, false)
        .unwrap();
    let set = h.sets(pool, &[schema]).unwrap()[0];
    let b = h.buffer(Usage::UNIFORM_BUFFER | Usage::STORAGE_BUFFER, 128, 32);
    h.buffers(set, 1, DYN, &[desc(b, 4, 12), desc(b, 16, 8)]);
    h.buffers(set, 4, UBO, &[desc(b, 64, 4)]);
    h.buffers(set, 5, DYNAMIC_STORAGE, &[desc(b, 32, 8)]);
    h.buffers(set, 11, DYN, &[desc(b, 40, 16)]);
    assert!(capture(set, &p, 0, &[4, 8, 12]).is_err());
    assert!(capture(set, &p, 0, &[4, 10, 12, 16]).is_err());
    let mut offsets = [4, 8, 12, 16];
    let bound = capture(set, &p, 0, &offsets).unwrap();
    offsets.fill(0);
    assert_eq!(bound.resolve(&p, 0).unwrap().offset, 32 + 32 + 12);
    let first = uniform(&bound, 0, 1, 8).unwrap();
    assert_eq!((first.offset, first.range), (32 + 4 + 4 + 8, 4));
    assert!(uniform(&bound, 0, 1, 12).is_err());
    assert_eq!(uniform(&bound, 0, 4, 0).unwrap().offset, 32 + 64);
    assert_eq!(
        uniform(&bound, 0, 11, 12).unwrap().offset,
        32 + 40 + 16 + 12
    );
    let over = capture(set, &p, 0, &[0, 0, 0, 76]).unwrap();
    assert!(uniform(&over, 0, 11, 0).is_err());
    h.buffers(set, 11, DYN, &[desc(b, 0, vk::WHOLE_SIZE)]);
    let nonzero = capture(set, &p, 0, &[0, 0, 0, 4]).unwrap();
    assert!(uniform(&nonzero, 0, 11, 0).is_err());
}

#[test]
fn late_ubo_in_second_set_freezes_allocation_only_for_admitted_work() {
    let mut h = Host::new(true, true);
    let dest = h.layout(&[bind(0, DYNAMIC_STORAGE, 1)], &[]).unwrap();
    let src = h.layout(&[bind(3, UBO, 1)], &[LATE]).unwrap();
    let p = h.pipeline(&[dest, src]).unwrap();
    let pool = h
        .pool(&[(DYNAMIC_STORAGE, 1), (UBO, 2)], None, true)
        .unwrap();
    let sets = h.sets(pool, &[dest, src, src]).unwrap();
    let bound = capture(sets[1], &p, 1, &[]).unwrap();
    assert!(bound.uniform(&p, 1, 3, 0, false).unwrap().is_none());
    assert!(uniform(&bound, 1, 3, 0).is_err());
    let new = h.buffer(Usage::UNIFORM_BUFFER, 64, 64);
    let old = h.buffer(Usage::UNIFORM_BUFFER, 64, 8);
    h.buffers(sets[2], 3, UBO, &[desc(old, 4, 16)]);
    h.copy((sets[2], 3, 0), (sets[1], 3, 0), 1);
    let accepted = uniform(&bound, 1, 3, 8).unwrap();
    let weak = Arc::downgrade(&accepted.memory);
    assert_eq!(accepted.offset, 8 + 4 + 8);
    let (b, m) = h.storage.pop().unwrap();
    unsafe {
        h.api.destroy_buffer(b, None);
        h.api.free_memory(m, None);
    }
    assert!(uniform(&bound, 1, 3, 8).is_err());
    h.buffers(sets[1], 3, UBO, &[desc(new, 12, 12)]);
    let replay = uniform(&bound, 1, 3, 8).unwrap();
    assert_eq!(replay.offset, 64 + 12 + 8);
    assert!(!Arc::ptr_eq(&replay.memory, &accepted.memory));
    assert!(weak.upgrade().is_some());
    drop(accepted);
    assert!(weak.upgrade().is_none());
    unsafe {
        h.api
            .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
    }
    assert!(bound.uniform(&p, 1, 3, 8, false).is_err());
}

#[test]
fn uniform_range_usage_and_last_word_are_checked_before_recording() {
    let mut h = Host::new(true, true);
    let schema = h.layout(&[bind(2, UBO, 1), bind(3, UBO, 1)], &[]).unwrap();
    let p = h.pipeline(&[schema]).unwrap();
    let pool = h.pool(&[(UBO, 2)], None, false).unwrap();
    let set = h.sets(pool, &[schema]).unwrap()[0];
    let b = h.buffer(Usage::UNIFORM_BUFFER, UNIFORM_RANGE + 4, 12);
    let other = h.buffer(Usage::STORAGE_BUFFER, UNIFORM_RANGE, 0);
    for bad in [
        desc(other, 0, 4),
        desc(b, 1, 4),
        desc(b, 0, 0),
        desc(b, 0, UNIFORM_RANGE + 1),
        desc(b, 0, vk::WHOLE_SIZE),
        desc(b, 8, UNIFORM_RANGE),
        desc(b, u64::MAX - 3, 4),
    ] {
        h.buffers(set, 2, UBO, &[bad]);
        assert!(uniform(&capture(set, &p, 0, &[]).unwrap(), 0, 2, 0).is_err());
    }
    h.buffers(set, 2, UBO, &[desc(b, 4, vk::WHOLE_SIZE), desc(b, 8, 8)]);
    let bound = capture(set, &p, 0, &[]).unwrap();
    assert_eq!(uniform(&bound, 0, 2, 16380).unwrap().offset, 12 + 4 + 16380);
    assert_eq!(uniform(&bound, 0, 3, 4).unwrap().offset, 12 + 8 + 4);
    for at in [1, 16384, u32::MAX - 3] {
        assert!(uniform(&bound, 0, 2, at).is_err());
    }
    h.copy((set, 3, 0), (set, 2, 0), 1);
    assert!(uniform(&bound, 0, 2, 0).is_err());
    let next = capture(set, &p, 0, &[]).unwrap();
    assert_eq!(uniform(&next, 0, 2, 4).unwrap().offset, 12 + 8 + 4);
}
