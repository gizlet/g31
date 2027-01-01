//! Descriptor update templates retain entry values and a layout definition.
//! Caller data is borrowed only while applying a template. All source
//! structures can be unaligned and stride may contain application padding.
use super::*;
use vk::{
    DescriptorType as Ty, DescriptorUpdateTemplate as Template,
    DescriptorUpdateTemplateEntry as Entry,
};

pub(super) struct Plan {
    pub(super) device: vk::Device,
    layout: Arc<binding::Layout>,
    entries: Vec<Entry>,
}
impl Object for Template {
    type Data = Plan;
}

/// Descriptors that one entry can have, apart from bytes.
const MOST: usize = 16;

/// What the data of the application consist of.
enum Source {
    Bytes,
    Buffers,
    Images,
    Views,
}
impl Source {
    fn of(ty: Ty) -> Option<Self> {
        Some(match ty {
            Ty::INLINE_UNIFORM_BLOCK => Self::Bytes,
            Ty::STORAGE_BUFFER
            | Ty::STORAGE_BUFFER_DYNAMIC
            | Ty::UNIFORM_BUFFER
            | Ty::UNIFORM_BUFFER_DYNAMIC => Self::Buffers,
            Ty::COMBINED_IMAGE_SAMPLER
            | Ty::SAMPLED_IMAGE
            | Ty::SAMPLER
            | Ty::INPUT_ATTACHMENT
            | Ty::STORAGE_IMAGE => Self::Images,
            Ty::UNIFORM_TEXEL_BUFFER | Ty::STORAGE_TEXEL_BUFFER => Self::Views,
            _ => return None,
        })
    }
}

fn check(layout: &binding::Layout, e: &Entry) -> Result {
    if !layout.accepts(
        e.dst_binding,
        e.dst_array_element,
        e.descriptor_count,
        e.descriptor_type,
    ) {
        return Err(INVALID);
    }
    let n = e.descriptor_count as usize;
    let (stride, size) = match Source::of(e.descriptor_type) {
        Some(Source::Bytes) => (0, n),
        Some(_) if n > MOST => return Err(UNSUPPORTED),
        Some(Source::Buffers) => (e.stride, size_of::<vk::DescriptorBufferInfo>()),
        Some(Source::Images) => (e.stride, size_of::<vk::DescriptorImageInfo>()),
        Some(Source::Views) => (e.stride, size_of::<vk::BufferView>()),
        None => return Err(UNSUPPORTED),
    };
    (n - 1)
        .checked_mul(stride)
        .and_then(|v| e.offset.checked_add(v))
        .and_then(|v| v.checked_add(size))
        .filter(|&v| v <= isize::MAX as usize)
        .map(|_| ())
        .ok_or(INVALID)
}

unsafe extern "system" fn create_template(
    device: vk::Device,
    info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut Template,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(Template::null());
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO
            || info.descriptor_update_entry_count == 0
        {
            return Err(INVALID);
        }
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || info.template_type != vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET
        {
            return Err(UNSUPPORTED);
        }
        let layout = info.descriptor_set_layout.get()?.clone();
        if layout.device != device {
            return Err(INVALID);
        }
        let input = items(
            info.p_descriptor_update_entries,
            info.descriptor_update_entry_count,
        )?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(input.len()).map_err(|_| OOM)?;
        for e in input {
            check(&layout, e)?;
            entries.push(*e);
        }
        create(
            out,
            alloc,
            Plan {
                device,
                layout,
                entries,
            },
        )
    })
}

unsafe extern "system" fn apply(
    device: vk::Device,
    set: vk::DescriptorSet,
    template: Template,
    data: *const c_void,
) {
    // SAFETY: Vulkan requires a live template and set and enough application
    // bytes for the specified entries. check() has bounded address arithmetic.
    unsafe {
        let (Ok(plan), Ok(target)) = (template.get(), set.get()) else {
            return;
        };
        if data.is_null() || plan.device != device || plan.layout != target.layout {
            return;
        }
        for e in &plan.entries {
            let src = data.cast::<u8>().add(e.offset);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(e.dst_binding)
                .dst_array_element(e.dst_array_element)
                .descriptor_type(e.descriptor_type);
            let count = e.descriptor_count as usize;
            let mut buffers = [vk::DescriptorBufferInfo::default(); MOST];
            let mut images = [vk::DescriptorImageInfo::default(); MOST];
            let mut views = [vk::BufferView::null(); MOST];
            let mut inline = vk::WriteDescriptorSetInlineUniformBlock::default();
            let Some(source) = Source::of(e.descriptor_type) else {
                continue;
            };
            let update = match source {
                Source::Bytes => {
                    // Inline descriptors always consume contiguous bytes.
                    inline.data_size = e.descriptor_count;
                    inline.p_data = src.cast();
                    write
                        .descriptor_count(e.descriptor_count)
                        .push_next(&mut inline)
                }
                Source::Images => {
                    // Only the fields that such a descriptor has need to be
                    // initialized. An immutable sampler takes its place.
                    let ty = e.descriptor_type;
                    let sampler = matches!(ty, Ty::SAMPLER | Ty::COMBINED_IMAGE_SAMPLER)
                        && !plan.layout.has_samplers(e.dst_binding);
                    for (i, image) in images[..count].iter_mut().enumerate() {
                        let p = src.add(i * e.stride).cast::<vk::DescriptorImageInfo>();
                        if sampler {
                            image.sampler = ptr::addr_of!((*p).sampler).read_unaligned();
                        }
                        if ty != Ty::SAMPLER {
                            image.image_view = ptr::addr_of!((*p).image_view).read_unaligned();
                            image.image_layout = ptr::addr_of!((*p).image_layout).read_unaligned();
                        }
                    }
                    write.image_info(&images[..count])
                }
                Source::Buffers => {
                    for (i, slot) in buffers[..count].iter_mut().enumerate() {
                        let p = src.add(i * e.stride).cast::<vk::DescriptorBufferInfo>();
                        *slot = p.read_unaligned();
                    }
                    write.buffer_info(&buffers[..count])
                }
                Source::Views => {
                    for (i, view) in views[..count].iter_mut().enumerate() {
                        let p = src.add(i * e.stride).cast::<vk::BufferView>();
                        *view = p.read_unaligned();
                    }
                    write.texel_buffer_view(&views[..count])
                }
            };
            binding::update(device, 1, &update, 0, ptr::null());
        }
    }
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateDescriptorUpdateTemplate" => {
            entry!(create_template, vk::PFN_vkCreateDescriptorUpdateTemplate)
        }
        b"vkDestroyDescriptorUpdateTemplate" => entry!(
            destroy::<Template>,
            vk::PFN_vkDestroyDescriptorUpdateTemplate
        ),
        b"vkUpdateDescriptorSetWithTemplate" => {
            entry!(apply, vk::PFN_vkUpdateDescriptorSetWithTemplate)
        }
        _ => None,
    }
}
