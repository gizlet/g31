use super::*;

#[test]
fn bytes_and_binding_slots_are_separate_and_failed_batch_allocation_is_atomic() {
    let mut h = Host::new(true, true);
    let layout = h
        .layout(&[bind(0, BLOCK, 8), bind(7, BLOCK, 8)], &[])
        .unwrap();
    let p = h.pipeline(&[layout]).unwrap();
    assert!(h.pool(&[(BLOCK, 16)], None, false).is_err());
    assert!(h.pool(&[(BLOCK, 16)], Some(0), false).is_err());
    assert!(h.pool(&[(BLOCK, 17)], Some(2), false).is_err());
    for (bytes, slots) in [(32, 3), (28, 4)] {
        let pool = h.pool(&[(BLOCK, bytes)], Some(slots), false).unwrap();
        let full = vk::Result::ERROR_OUT_OF_POOL_MEMORY;
        assert_eq!(h.sets(pool, &[layout; 2]), Err(full));
        let set = h.sets(pool, &[layout]).unwrap()[0];
        assert_eq!(h.sets(pool, &[layout]), Err(full));
        h.inline(set, 0, 0, &[45; 8]);
        let snapshot = capture(set, &p, 0, &[]).unwrap();
        assert_eq!(super::bytes(&snapshot, 0, 0, 4).unwrap(), [45; 4]);
        unsafe {
            h.api.free_descriptor_sets(pool, &[set]).unwrap();
        }
        assert!(super::bytes(&snapshot, 0, 0, 4).is_err());
        let new = h.sets(pool, &[layout]).unwrap()[0];
        h.inline(new, 0, 0, &[12; 4]);
        let snapshot = capture(new, &p, 0, &[]).unwrap();
        unsafe {
            h.api
                .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                .unwrap();
        }
        assert!(super::bytes(&snapshot, 0, 0, 4).is_err());
        h.sets(pool, &[layout]).unwrap();
    }
}

#[test]
fn late_partial_inline_words_replay_without_invalidating_fixed_storage() {
    let mut h = Host::new(true, true);
    let layout = h
        .layout(&[bind(3, BLOCK, 256), bind(0, STORAGE, 1)], &[LATE, FIXED])
        .unwrap();
    let p = h.pipeline(&[layout]).unwrap();
    let pool = h
        .pool(&[(STORAGE, 1), (BLOCK, 128), (BLOCK, 128)], Some(1), true)
        .unwrap();
    let set = h.sets(pool, &[layout]).unwrap()[0];
    let b = h.buffer(Usage::STORAGE_BUFFER, 64, 16);
    let output = vk::DescriptorBufferInfo {
        buffer: b,
        offset: 8,
        range: 4,
    };
    h.buffers(set, 0, STORAGE, &[output]);
    let bound = capture(set, &p, 0, &[]).unwrap();
    assert!(bound.uniform(&p, 0, 3, 252, false).unwrap().is_none());
    assert_eq!(bytes(&bound, 3, 252, 4).unwrap(), [0; 4]);
    let mut client = [0x1b; 8];
    h.inline(set, 3, 248, &client);
    client.fill(0xfe);
    let first = bytes(&bound, 3, 248, 8).unwrap();
    assert_eq!(first, [0x1b; 8]);
    h.inline(set, 3, 252, &[0xdd; 4]);
    assert_eq!(bytes(&bound, 3, 248, 4).unwrap(), [0x1b; 4]);
    assert_eq!(bytes(&bound, 3, 252, 4).unwrap(), [0xdd; 4]);
    assert_eq!(
        bytes(&bound, 3, 244, 8).unwrap(),
        [0, 0, 0, 0, 0x1b, 0x1b, 0x1b, 0x1b]
    );
    assert_eq!(bound.resolve(&p, 0).unwrap().offset, 24);
    h.buffers(set, 0, STORAGE, &[output]);
    assert!(!bound.live(&p, 0));
    assert!(bytes(&bound, 3, 252, 4).is_err());
    let again = capture(set, &p, 0, &[]).unwrap();
    assert_eq!(bytes(&again, 3, 252, 4).unwrap(), [0xdd; 4]);
    assert_eq!(first, [0x1b; 8]);
}

#[test]
fn consecutive_sparse_inline_ranges_copy_only_touched_words() {
    let mut h = Host::new(true, true);
    let schema = h
        .layout(
            &[bind(9, BLOCK, 12), bind(2, BLOCK, 8), bind(4, BLOCK, 0)],
            &[],
        )
        .unwrap();
    let p = h.pipeline(&[schema]).unwrap();
    let layout = &p.sets[0];
    assert!(layout.accepts(2, 4, 16, BLOCK));
    for (at, count) in [(0, 0), (1, 4), (0, 2), (8, 4), (4, 20), (4, u32::MAX - 3)] {
        assert!(!layout.accepts(2, at, count, BLOCK));
    }
    let pool = h.pool(&[(BLOCK, 40)], Some(4), false).unwrap();
    let sets = h.sets(pool, &[schema; 2]).unwrap();
    let (a, b) = (sets[0], sets[1]);
    h.inline(
        a,
        2,
        4,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    );
    h.inline(b, 2, 0, &[17; 20]);
    h.copy((a, 2, 0), (b, 2, 0), 16);
    let before = capture(b, &p, 0, &[]).unwrap();
    assert_eq!(bytes(&before, 2, 0, 4).unwrap(), [0; 4]);
    assert_eq!(bytes(&before, 2, 4, 4).unwrap(), [1, 2, 3, 4]);
    assert_eq!(
        bytes(&before, 9, 0, 12).unwrap(),
        [5, 6, 7, 8, 9, 10, 11, 12, 17, 17, 17, 17]
    );
    h.copy((b, 2, 4), (b, 9, 8), 4);
    assert!(bytes(&before, 9, 0, 4).is_err());
    let after = capture(b, &p, 0, &[]).unwrap();
    assert_eq!(bytes(&after, 9, 8, 4).unwrap(), [1, 2, 3, 4]);
    // A malformed payload cannot trigger a longer read or publish stale data.
    let mut ext = vk::WriteDescriptorSetInlineUniformBlock::default().data(&[0; 4]);
    let bad = vk::WriteDescriptorSet::default()
        .dst_set(b)
        .dst_binding(9)
        .descriptor_type(BLOCK)
        .descriptor_count(8)
        .push_next(&mut ext);
    unsafe { h.api.update_descriptor_sets(&[bad], &[]) };
    let after = capture(b, &p, 0, &[]).unwrap();
    assert!(bytes(&after, 9, 0, 4).is_err());
    assert_eq!(bytes(&after, 2, 4, 4).unwrap(), [1, 2, 3, 4]);
    let flagged = h
        .layout(&[bind(0, BLOCK, 4), bind(1, BLOCK, 4)], &[LATE, FIXED])
        .unwrap();
    assert!(!h.pipeline(&[flagged]).unwrap().sets[0].accepts(0, 0, 8, BLOCK));
}
