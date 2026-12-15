//! Test command entry points from the public ash table.
use super::*;
use vk::{DescriptorUpdateTemplateCreateInfo as Info, DescriptorUpdateTemplateEntry as Entry};

#[test]
fn template_stride_binding_boundaries_and_inline_subspans_survive_source_destruction() {
    let mut h = Host::new(true, false);
    let desc = [
        bind(7, BLOCK, 8),
        bind(1, UBO, 1),
        bind(3, UBO, 1),
        bind(9, BLOCK, 8),
    ];
    let original = h.layout(&desc, &[]).unwrap();
    let mirror = h.layout(&desc, &[]).unwrap();
    let pool = h.pool(&[(BLOCK, 16), (UBO, 2)], Some(2), false).unwrap();
    let pipeline = h.pipeline(&[mirror]).unwrap();
    let set = h.sets(pool, &[mirror]).unwrap()[0];
    let buf = h.buffer(Usage::UNIFORM_BUFFER, 96, 32);
    let mut entries = [
        Entry::default()
            .dst_binding(1)
            .descriptor_type(UBO)
            .descriptor_count(2)
            .offset(3)
            .stride(29),
        Entry::default()
            .dst_binding(7)
            .descriptor_type(BLOCK)
            .dst_array_element(4)
            .descriptor_count(12)
            .offset(65)
            .stride(usize::MAX),
    ];
    // SAFETY: complete unaligned structures with padding, a contiguous
    // inline range and untouched sentinel words frame this source.
    unsafe {
        let info = Info::default()
            .descriptor_set_layout(original)
            .descriptor_update_entries(&entries);
        let template = h
            .api
            .create_descriptor_update_template(&info, None)
            .unwrap();
        h.api.destroy_descriptor_set_layout(original, None);
        h.schemas.retain(|s| *s != original);
        entries.fill(Entry::default());
        let mut data = [0xa5u8; 81];
        for (i, at) in [12u64, 56].into_iter().enumerate() {
            let value = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(at)
                .range(16);
            data.as_mut_ptr()
                .add(3 + 29 * i)
                .cast::<vk::DescriptorBufferInfo>()
                .write_unaligned(value);
        }
        data[65..77].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        h.api
            .update_descriptor_set_with_template(set, template, data.as_ptr().cast());
        h.api.destroy_descriptor_update_template(template, None);
        data.fill(0xcc);
        let _ = std::hint::black_box((entries, data));
    }
    let bound = capture(set, &pipeline, 0, &[]).unwrap();
    assert_eq!(bytes(&bound, 7, 4, 4).unwrap(), [1, 2, 3, 4]);
    assert_eq!(bytes(&bound, 9, 0, 8).unwrap(), [5, 6, 7, 8, 9, 10, 11, 12]);
    for (slot, expected) in [(1, 48), (3, 92)] {
        let Some(Uniform::Buffer(v)) = bound.uniform(&pipeline, 0, slot, 4, true).unwrap() else {
            panic!()
        };
        assert_eq!((v.offset, v.range), (expected, 4));
    }
}

#[test]
fn template_rejects_bad_extents_before_use_and_ignores_unsupported_inputs() {
    let mut h = Host::new(true, false);
    let schema = h
        .layout(&[bind(1, UBO, 2), bind(2, BLOCK, 16)], &[])
        .unwrap();
    let first = Entry::default()
        .dst_binding(1)
        .descriptor_type(UBO)
        .descriptor_count(2)
        .stride(24);
    let last = Entry::default()
        .dst_binding(2)
        .descriptor_type(BLOCK)
        .descriptor_count(8);
    for invalid in [
        first.offset(usize::MAX - 8),
        first.stride(usize::MAX),
        first.descriptor_count(3),
        first.descriptor_type(STORAGE),
        last.dst_array_element(2),
        last.descriptor_count(3),
        last.offset(isize::MAX as usize - 2),
        last.dst_binding(4),
        last.descriptor_count(0),
    ] {
        let entries = [first, invalid];
        let info = Info::default()
            .descriptor_set_layout(schema)
            .descriptor_update_entries(&entries);
        assert!(unsafe { h.api.create_descriptor_update_template(&info, None) }.is_err());
    }
}
