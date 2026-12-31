//! Views of buffers and the descriptors that hold them.
use super::*;
use g31_abi::vk as abi;
use vk::{DescriptorUpdateTemplateEntry as Entry, Format as F};

const TEXELS: Ty = Ty::UNIFORM_TEXEL_BUFFER;

fn host() -> Host {
    let h = Host::new(false, false);
    // SAFETY: nothing else looks at the new device yet.
    unsafe {
        let device: *const Logical = h.api.handle().get().unwrap();
        (*device.cast_mut()).vk_fast = true;
    }
    h
}

fn view(h: &Host, buffer: vk::Buffer, format: F, at: u64, range: u64) -> Result<vk::BufferView> {
    let info = vk::BufferViewCreateInfo::default()
        .buffer(buffer)
        .format(format)
        .offset(at)
        .range(range);
    // SAFETY: the buffer is live.
    unsafe { h.api.create_buffer_view(&info, None) }
}

#[test]
fn views_have_whole_texels_and_start_at_cache_lines() {
    let mut h = host();
    let buffer = h.buffer(Usage::UNIFORM_TEXEL_BUFFER, 1000, 128);
    // SAFETY: all handles are live.
    unsafe {
        let needs = h.api.get_buffer_memory_requirements(buffer);
        assert_eq!((needs.size, needs.alignment), (1000, 64));
    }
    for (format, at, range) in [
        (F::R8_UNORM, 0, 1000),
        (F::R32G32B32A32_SFLOAT, 64, 16),
        (F::R32G32B32A32_SFLOAT, 64, vk::WHOLE_SIZE),
        (F::R8G8B8A8_UINT, 960, 40),
    ] {
        let view = view(&h, buffer, format, at, range).unwrap();
        // SAFETY: nobody uses the view.
        unsafe { h.api.destroy_buffer_view(view, None) };
    }
    for (format, at, range) in [
        (F::R8_UNORM, 32, 8),
        (F::R8_UNORM, 0, 1001),
        (F::R8_UNORM, 0, 0),
        (F::R8_UNORM, 1024, vk::WHOLE_SIZE),
        (F::R32G32B32A32_SFLOAT, 0, 24),
        (F::R32G32B32_SFLOAT, 0, 24),
        (F::D16_UNORM, 0, 24),
    ] {
        assert!(view(&h, buffer, format, at, range).is_err());
    }
    let long = h.buffer(Usage::UNIFORM_TEXEL_BUFFER, 70_000, 0);
    assert!(view(&h, long, F::R8_UNORM, 0, 65_536).is_ok());
    assert!(view(&h, long, F::R8_UNORM, 0, 65_537).is_err());
    let other = h.buffer(Usage::UNIFORM_BUFFER, 256, 0);
    assert!(view(&h, other, F::R8_UNORM, 0, 256).is_err());
}

#[test]
fn draws_find_views_that_writes_copies_and_templates_have_set() {
    let mut h = host();
    let buffer = h.buffer(Usage::UNIFORM_TEXEL_BUFFER, 4096, 256);
    let rows = [(64, 48), (128, 4)].map(|(at, range)| {
        let view = view(&h, buffer, F::R16G16_SFLOAT, at, range);
        view.unwrap()
    });
    let stage = Stage::VERTEX | Stage::FRAGMENT;
    let slots = [2, 5].map(|slot| bind(slot, TEXELS, 1).stage_flags(stage));
    let schema = h.layout(&slots, &[]).unwrap();
    let pipeline = h.pipeline(&[schema]).unwrap();
    let pool = h.pool(&[(TEXELS, 6)], None, false).unwrap();
    let sets = h.sets(pool, &[schema; 3]).unwrap();
    assert!(h.sets(pool, &[schema]).is_err());
    let device = h.api.handle();
    let found = |set, slot| -> Result<(u64, [u32; 3])> {
        let bound = capture(set, &pipeline, 0, &[]).unwrap();
        let texels = bound.lock_for(&pipeline, 0)?.texels(slot, device)?;
        let bound = texels.describe();
        let row = [bound.width, bound.height, bound.mip_pitches[0]];
        assert_eq!(bound.view_type, abi::VIEW_TYPE_BUFFER);
        Ok((bound.mip_offsets[0], row))
    };
    let expected = [(256 + 64, [12, 1, 64]), (256 + 128, [1, 1, 64])];
    assert!(found(sets[0], 2).is_err());
    let write = vk::WriteDescriptorSet::default()
        .dst_set(sets[0])
        .dst_binding(2)
        .descriptor_type(TEXELS)
        .texel_buffer_view(&rows);
    // SAFETY: both views are live, and the data of the template hold them as
    // the entries say.
    unsafe {
        h.api.update_descriptor_sets(&[write], &[]);
        h.copy((sets[0], 2, 0), (sets[1], 2, 0), 2);
        let data = [rows[1].as_raw(), 0, rows[0].as_raw()];
        let entry = Entry::default()
            .dst_binding(2)
            .descriptor_type(TEXELS)
            .descriptor_count(2)
            .stride(16);
        let info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_set_layout(schema)
            .descriptor_update_entries(std::slice::from_ref(&entry));
        let template = h.api.create_descriptor_update_template(&info, None);
        let template = template.unwrap();
        let data = data.as_ptr().cast();
        h.api
            .update_descriptor_set_with_template(sets[2], template, data);
        h.api.destroy_descriptor_update_template(template, None);
    }
    for set in &sets[..2] {
        assert_eq!(found(*set, 2), Ok(expected[0]));
        assert_eq!(found(*set, 5), Ok(expected[1]));
    }
    assert_eq!(found(sets[2], 2), Ok(expected[1]));
    assert_eq!(found(sets[2], 5), Ok(expected[0]));
    // Without its view, a descriptor is not to be used any more.
    // SAFETY: no command uses the view.
    unsafe { h.api.destroy_buffer_view(rows[0], None) };
    assert!(found(sets[0], 2).is_err());
    assert_eq!(found(sets[0], 5), Ok(expected[1]));
    // SAFETY: as above.
    unsafe { h.api.destroy_buffer_view(rows[1], None) };
}

#[test]
fn templates_set_samplers_on_their_own() {
    let mut h = host();
    let slots = [4, 9].map(|slot| bind(slot, Ty::SAMPLER, 1).stage_flags(Stage::FRAGMENT));
    let schema = h.layout(&slots, &[]).unwrap();
    let pipeline = h.pipeline(&[schema]).unwrap();
    let pool = h.pool(&[(Ty::SAMPLER, 2)], None, false).unwrap();
    let set = h.sets(pool, &[schema]).unwrap()[0];
    let filters = [vk::Filter::LINEAR, vk::Filter::NEAREST];
    // SAFETY: the samplers live until the end. Their images are not initialized
    // and nobody may look at them.
    unsafe {
        let samplers = filters.map(|filter| {
            let info = vk::SamplerCreateInfo::default().min_filter(filter);
            h.api.create_sampler(&info, None).unwrap()
        });
        let mut data = [std::mem::MaybeUninit::<vk::DescriptorImageInfo>::uninit(); 2];
        for (info, sampler) in data.iter_mut().zip(samplers) {
            ptr::addr_of_mut!((*info.as_mut_ptr()).sampler).write(sampler);
        }
        let entry = Entry::default()
            .dst_binding(4)
            .descriptor_type(Ty::SAMPLER)
            .descriptor_count(2)
            .stride(size_of::<vk::DescriptorImageInfo>());
        let info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_set_layout(schema)
            .descriptor_update_entries(std::slice::from_ref(&entry));
        let template = h.api.create_descriptor_update_template(&info, None);
        let template = template.unwrap();
        let data = data.as_ptr().cast();
        h.api
            .update_descriptor_set_with_template(set, template, data);
        h.api.destroy_descriptor_update_template(template, None);
        let bound = capture(set, &pipeline, 0, &[]).unwrap();
        let locked = bound.lock_for(&pipeline, 0).unwrap();
        for (slot, filter) in [4, 9].into_iter().zip(filters) {
            let settings = locked.sampler_settings(slot, h.api.handle()).unwrap();
            assert!(settings.min == filter);
        }
        drop(locked);
        for sampler in samplers {
            h.api.destroy_sampler(sampler, None);
        }
    }
}
