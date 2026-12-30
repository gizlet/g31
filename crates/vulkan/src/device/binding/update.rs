//! vkUpdateDescriptorSets is infallible. All value slots and inline words
//! are reserved on set allocation. Preserve uninitialized inline values on
//! copy, and reject missing resources or malformed descriptor updates.
use super::*;
use std::ops::Range;

fn poison(dst: &Set, name: u32) {
    if let Some(s) = dst.layout.slot(name) {
        let mut data = dst.data.lock().unwrap();
        data.touch(s);
        if s.inline() {
            data.words[s.range()].fill(None);
        } else {
            data.values[s.range()].fill(None);
        }
    }
}

unsafe fn write(dst: &Set, w: &vk::WriteDescriptorSet<'_>) -> Result {
    let (s, span) = dst
        .layout
        .span(w.dst_binding, w.dst_array_element, w.descriptor_count)
        .ok_or(INVALID)?;
    if w.s_type != vk::StructureType::WRITE_DESCRIPTOR_SET || w.descriptor_type != s.ty {
        return Err(INVALID);
    }
    let d = dst.layout.device;
    let mut data = dst.data.lock().unwrap();
    // SAFETY: validate the binding type and bounded count before reading
    // the matching member. Inline writes ignore every descriptor pointer.
    unsafe {
        if s.inline() {
            let mut bytes = None;
            chain(w.p_next, |kind, p| {
                if kind == vk::StructureType::WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK {
                    let block = &*p.cast::<vk::WriteDescriptorSetInlineUniformBlock<'_>>();
                    if bytes.is_some() || block.data_size != w.descriptor_count {
                        return Err(INVALID);
                    }
                    bytes = Some(items(block.p_data.cast::<u8>(), block.data_size)?);
                }
                Ok(())
            })?;
            let words = bytes.ok_or(INVALID)?.as_chunks::<4>().0;
            for (dst, &word) in data.words[span].iter_mut().zip(words) {
                *dst = Some(word);
            }
        } else if !w.p_next.is_null() {
            return Err(UNSUPPORTED);
        } else if s.ty == Ty::COMBINED_IMAGE_SAMPLER {
            let info = w.p_image_info;
            if info.is_null() || !info.is_aligned() {
                return Err(INVALID);
            }
            // An immutable sampler makes the input sampler field ignored.
            // Do not construct a reference to a potentially uninitialized
            // VkDescriptorImageInfo on the application side of the ABI.
            for (index, slot) in data.values[span].iter_mut().enumerate() {
                let info = info.add(index);
                let mut image = vk::DescriptorImageInfo::default()
                    .image_view(ptr::addr_of!((*info).image_view).read())
                    .image_layout(ptr::addr_of!((*info).image_layout).read());
                if !dst.layout.immutable_sampler() {
                    image.sampler = ptr::addr_of!((*info).sampler).read();
                }
                *slot = Some(Value::Texture(sampling::Descriptor::read(
                    d,
                    &image,
                    dst.layout.immutable,
                )?));
            }
        } else if s.ty == Ty::STORAGE_IMAGE {
            let info = w.p_image_info;
            if info.is_null() || !info.is_aligned() {
                return Err(INVALID);
            }
            // Ignore the unused sampler field, which need not be initialized.
            for (index, slot) in data.values[span].iter_mut().enumerate() {
                let info = info.add(index);
                if ptr::addr_of!((*info).image_layout).read() != vk::ImageLayout::GENERAL {
                    return Err(INVALID);
                }
                let handle = ptr::addr_of!((*info).image_view).read();
                let view = handle.get()?;
                view.storage(d)?;
                *slot = Some(Value::StorageImage(Arc::downgrade(view)));
            }
        } else if matches!(s.ty, Ty::SAMPLED_IMAGE | Ty::INPUT_ATTACHMENT) {
            let info = w.p_image_info;
            if info.is_null() || !info.is_aligned() {
                return Err(INVALID);
            }
            // A single write can continue into consecutive compatible bindings.
            // Sampler fields are ignored for both descriptor types.
            for (index, slot) in data.values[span].iter_mut().enumerate() {
                let info = info.add(index);
                let image_view = ptr::addr_of!((*info).image_view).read();
                let image_layout = ptr::addr_of!((*info).image_layout).read();
                if !matches!(
                    image_layout,
                    vk::ImageLayout::GENERAL
                        | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        | vk::ImageLayout::READ_ONLY_OPTIMAL
                        | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                ) {
                    return Err(INVALID);
                }
                let view = image_view.get()?;
                if s.ty == Ty::INPUT_ATTACHMENT {
                    view.input_attachment(d)?;
                } else {
                    view.sample_vk(d)?;
                }
                *slot = Some(Value::SampledImage(Arc::downgrade(view), image_layout));
            }
        } else if s.ty == Ty::SAMPLER {
            let info = w.p_image_info;
            if info.is_null() || !info.is_aligned() {
                return Err(INVALID);
            }
            for (index, slot) in data.values[span].iter_mut().enumerate() {
                let info = info.add(index);
                let sampler_h = ptr::addr_of!((*info).sampler).read();
                let sampler = sampler_h.get()?;
                sampler.settings(d)?;
                *slot = Some(Value::Sampler(Arc::downgrade(sampler)));
            }
        } else if s.ty == Ty::UNIFORM_TEXEL_BUFFER {
            let views = items(w.p_texel_buffer_view, w.descriptor_count)?;
            for (slot, view) in data.values[span].iter_mut().zip(views) {
                let view = view.get()?;
                view.resolve(d)?;
                *slot = Some(Value::Texels(Arc::downgrade(view)));
            }
        } else {
            let descriptors = items(w.p_buffer_info, w.descriptor_count)?;
            for (out, info) in data.values[span].iter_mut().zip(descriptors) {
                let desc = if s.uniform() {
                    View::uniform(info)
                } else {
                    View::from_descriptor(info)
                };
                *out = desc.ok().filter(|v| v.device == d).map(Value::Buffer);
            }
        }
    }
    data.touch(s);
    Ok(())
}

fn copied(v: &Option<Value>, dst: &Layout) -> Option<Value> {
    match v.clone()? {
        Value::Texture(t) => Some(Value::Texture(t.copy_for(dst.immutable))),
        buffer => Some(buffer),
    }
}

fn between(
    src: &Contents,
    from: Range<usize>,
    dst: &mut Contents,
    to: Range<usize>,
    layout: &Layout,
    s: Slot,
) {
    if s.inline() {
        dst.words[to].copy_from_slice(&src.words[from]);
    } else {
        for (out, input) in dst.values[to].iter_mut().zip(&src.values[from]) {
            *out = copied(input, layout);
        }
    }
    dst.touch(s);
}

unsafe fn copy(dst: &Arc<Set>, c: &vk::CopyDescriptorSet<'_>) -> Result {
    let src = unsafe { c.src_set.get()? };
    if c.s_type != vk::StructureType::COPY_DESCRIPTOR_SET
        || !c.p_next.is_null()
        || src.layout.device != dst.layout.device
        || src.layout.update_pool != dst.layout.update_pool
        || src.pool_update != dst.pool_update
    {
        return Err(INVALID);
    }
    let (a, from) = src
        .layout
        .span(c.src_binding, c.src_array_element, c.descriptor_count)
        .ok_or(INVALID)?;
    let (b, to) = dst
        .layout
        .span(c.dst_binding, c.dst_array_element, c.descriptor_count)
        .ok_or(INVALID)?;
    if a.ty != b.ty {
        return Err(INVALID);
    }
    if Arc::ptr_eq(src, dst) {
        if from.start < to.end && to.start < from.end {
            return Err(INVALID);
        }
        let mut data = dst.data.lock().unwrap();
        if a.inline() {
            data.words.copy_within(from, to.start);
        } else {
            for (i, j) in from.zip(to) {
                data.values[j] = copied(&data.values[i], &dst.layout);
            }
        }
        data.touch(b);
    } else {
        // Keep both sets stable for a copy, including opposite-direction
        // updates to independent late bindings on different threads.
        let (source, mut target) = if Arc::as_ptr(src) < Arc::as_ptr(dst) {
            (src.data.lock().unwrap(), dst.data.lock().unwrap())
        } else {
            let target = dst.data.lock().unwrap();
            (src.data.lock().unwrap(), target)
        };
        between(&source, from, &mut target, to, &dst.layout, b);
    }
    Ok(())
}

pub(in crate::device) unsafe extern "system" fn update(
    device: vk::Device,
    n: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    m: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    // SAFETY: all input objects and arrays belong to the caller through
    // this call. Process writes first, then copies, each in caller order.
    unsafe {
        let (Ok(writes), Ok(copies)) = (items(writes, n), items(copies, m)) else {
            return;
        };
        for w in writes {
            if let Ok(dst) = w.dst_set.get()
                && dst.layout.device == device
                && write(dst, w).is_err()
            {
                poison(dst, w.dst_binding);
            }
        }
        for c in copies {
            if let Ok(dst) = c.dst_set.get()
                && dst.layout.device == device
                && copy(dst, c).is_err()
            {
                poison(dst, c.dst_binding);
            }
        }
    }
}
