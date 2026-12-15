//! Each compute kernel writes one storage descriptor. Empty intermediate sets
//! preserve the SPIR-V set number. Dynamic bindings cannot be update-after-bind.
use super::{
    memory::{Descriptor, View},
    pipeline::PipelineLayout,
    *,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    pub device: vk::Device,
    pub binding: Option<u32>,
    pub dynamic: bool,
    pub late: bool,
}
impl Layout {
    fn ty(self) -> vk::DescriptorType {
        if self.dynamic {
            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
        } else {
            vk::DescriptorType::STORAGE_BUFFER
        }
    }
}
impl Object for vk::DescriptorSetLayout {
    type Data = Layout;
}

struct Contents {
    live: bool,
    revision: u64,
    view: Option<Descriptor>,
}

pub(super) struct Set {
    layout: Layout,
    data: Mutex<Contents>,
}
impl Object for vk::DescriptorSet {
    type Data = Arc<Set>;
}

#[derive(Clone)]
pub(super) struct Bound {
    set: Arc<Set>,
    layout: Arc<PipelineLayout>,
    revision: u64,
    delta: u32,
}
impl Bound {
    pub(super) unsafe fn capture(
        handle: vk::DescriptorSet,
        pipeline: &Arc<PipelineLayout>,
        index: usize,
        dynamic: &mut &[u32],
    ) -> Result<Self> {
        let set = unsafe { handle.get()? };
        let layout = *pipeline.sets.get(index).ok_or(INVALID)?;
        if set.layout != layout {
            return Err(INVALID);
        }
        let delta = if layout.dynamic {
            dynamic.split_off_first().copied().ok_or(INVALID)?
        } else {
            0
        };
        if !delta.is_multiple_of(4) {
            return Err(INVALID);
        }
        let revision = set.data.lock().unwrap().revision;
        Ok(Self {
            set: set.clone(),
            layout: pipeline.clone(),
            revision,
            delta,
        })
    }

    fn contents(
        &self,
        pipeline: &PipelineLayout,
        index: usize,
    ) -> Result<std::sync::MutexGuard<'_, Contents>> {
        let expected = *pipeline.sets.get(index).ok_or(INVALID)?;
        if self.layout.device != pipeline.device
            || self.layout.push != pipeline.push
            || self.layout.sets.get(..=index) != pipeline.sets.get(..=index)
        {
            return Err(INVALID);
        }
        let data = self.set.data.lock().unwrap();
        if !data.live
            || expected != self.set.layout
            || (!expected.late && data.revision != self.revision)
        {
            return Err(INVALID);
        }
        Ok(data)
    }

    pub(super) fn live(&self, pipeline: &PipelineLayout, index: usize) -> bool {
        self.contents(pipeline, index).is_ok_and(|data| {
            // A late set must still exist, but its descriptor may be
            // missing or replaced right up to queue admission.
            self.set.layout.late
                || data
                    .view
                    .as_ref()
                    .is_some_and(|view| view.shifted(self.delta).is_ok())
        })
    }

    pub(super) fn resolve(&self, pipeline: &PipelineLayout, index: usize) -> Result<View> {
        self.contents(pipeline, index)?
            .view
            .as_ref()
            .ok_or(INVALID)?
            .shifted(self.delta)
    }
}

pub(super) struct Pool {
    device: vk::Device,
    allocator: Allocator,
    flags: vk::DescriptorPoolCreateFlags,
    limit: u32,
    sizes: [u32; 2],
    sets: Mutex<Vec<vk::DescriptorSet>>,
}
impl Object for vk::DescriptorPool {
    type Data = Pool;
}

unsafe fn retire(handle: vk::DescriptorSet) {
    unsafe {
        if let Ok(set) = handle.get() {
            let mut data = set.data.lock().unwrap();
            data.live = false;
            data.view = None;
        }
        handle.release();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for set in self.sets.get_mut().unwrap().drain(..) {
            unsafe { retire(set) }
        }
    }
}

unsafe extern "system" fn create_layout(
    device: vk::Device,
    info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let late_flag = vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        if info.binding_count > 1 || !late_flag.contains(info.flags) {
            return Err(UNSUPPORTED);
        }
        let mut layout = Layout {
            device,
            binding: None,
            dynamic: false,
            late: false,
        };
        if let Some(b) = items(info.p_bindings, info.binding_count)?.first() {
            layout.binding = Some(b.binding);
            layout.dynamic = b.descriptor_type == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC;
            if b.descriptor_type != layout.ty()
                || b.descriptor_count != 1
                || !b.stage_flags.contains(vk::ShaderStageFlags::COMPUTE)
            {
                return Err(UNSUPPORTED);
            }
        }
        chain(info.p_next, |kind, ptr| {
            if kind == vk::StructureType::DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO {
                let flags = &*ptr.cast::<vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>>();
                if flags.binding_count != 0 {
                    if flags.binding_count != info.binding_count {
                        return Err(INVALID);
                    }
                    let flag = *flags.p_binding_flags.as_ref().ok_or(INVALID)?;
                    let late = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
                    if !late.contains(flag) {
                        return Err(UNSUPPORTED);
                    }
                    layout.late = flag.contains(late);
                }
            }
            Ok(())
        })?;
        if layout.late
            && (!device.get()?.update_after_bind
                || !info.flags.contains(late_flag)
                || layout.dynamic)
        {
            return Err(UNSUPPORTED);
        }
        create(out, alloc, layout)
    })
}

unsafe extern "system" fn create_pool(
    device: vk::Device,
    info: *const vk::DescriptorPoolCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DescriptorPool,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let update = vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
        if !(update | vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET).contains(info.flags)
            || (info.flags.contains(update) && !device.get()?.update_after_bind)
        {
            return Err(UNSUPPORTED);
        }
        let mut sizes = [0u32; 2];
        for size in items(info.p_pool_sizes, info.pool_size_count)? {
            let index = match size.ty {
                vk::DescriptorType::STORAGE_BUFFER => 0,
                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => 1,
                _ => return Err(UNSUPPORTED),
            };
            sizes[index] = sizes[index].checked_add(size.descriptor_count).ok_or(OOM)?;
        }
        create(
            out,
            alloc,
            Pool {
                device,
                allocator: Allocator::copy(alloc)?,
                flags: info.flags,
                limit: info.max_sets,
                sizes,
                sets: Mutex::default(),
            },
        )
    })
}

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::DescriptorSetAllocateInfo<'_>,
    out: *mut vk::DescriptorSet,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let pool = info.descriptor_pool.get()?;
        if out.is_null() || !out.is_aligned() || pool.device != device {
            return Err(INVALID);
        }
        ptr::write_bytes(out, 0, info.descriptor_set_count as usize);
        let layouts = items(info.p_set_layouts, info.descriptor_set_count)?;
        let mut sets = pool.sets.lock().unwrap();
        let old = sets.len();
        let full = vk::Result::ERROR_OUT_OF_POOL_MEMORY;
        if old + layouts.len() > pool.limit as usize {
            return Err(full);
        }
        let mut remaining = pool.sizes;
        let mut charge = |layout: Layout| -> Result {
            if layout.device != device {
                return Err(INVALID);
            }
            if layout.late
                && !pool
                    .flags
                    .contains(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            {
                return Err(INVALID);
            }
            if layout.binding.is_some() {
                let amount = &mut remaining[usize::from(layout.dynamic)];
                *amount = amount.checked_sub(1).ok_or(full)?;
            }
            Ok(())
        };
        for handle in sets.iter() {
            charge(handle.get()?.layout)?;
        }
        for layout in layouts {
            charge(*layout.get()?)?;
        }
        sets.try_reserve(layouts.len()).map_err(|_| OOM)?;
        for handle in layouts {
            let set = Arc::new(Set {
                layout: *handle.get()?,
                data: Mutex::new(Contents {
                    revision: 0,
                    live: true,
                    view: None,
                }),
            });
            match vk::DescriptorSet::new_handle(
                set,
                pool.allocator,
                vk::SystemAllocationScope::OBJECT,
            ) {
                Ok(set) => sets.push(set),
                Err(e) => {
                    for s in sets.drain(old..) {
                        retire(s);
                    }
                    return Err(e);
                }
            }
        }
        ptr::copy_nonoverlapping(sets[old..].as_ptr(), out, layouts.len());
        Ok(())
    })
}

unsafe extern "system" fn free(
    device: vk::Device,
    pool: vk::DescriptorPool,
    n: u32,
    handles: *const vk::DescriptorSet,
) -> vk::Result {
    status(|| unsafe {
        let pool = pool.get()?;
        if pool.device != device {
            return Err(INVALID);
        }
        if !pool
            .flags
            .contains(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        {
            return Err(INVALID);
        }
        let mut sets = pool.sets.lock().unwrap();
        for &handle in items(handles, n)? {
            if handle == vk::DescriptorSet::null() {
                continue;
            }
            let i = sets.iter().position(|&s| s == handle).ok_or(INVALID)?;
            retire(sets.swap_remove(i));
        }
        Ok(())
    })
}

unsafe extern "system" fn reset(
    device: vk::Device,
    pool: vk::DescriptorPool,
    _: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    status(|| unsafe {
        let pool = pool.get()?;
        if pool.device != device {
            return Err(INVALID);
        }
        let mut sets = pool.sets.lock().unwrap();
        let owned = std::mem::take(&mut *sets);
        drop(sets);
        for s in owned {
            retire(s);
        }
        Ok(())
    })
}

unsafe fn replace(
    device: vk::Device,
    handle: vk::DescriptorSet,
    binding: u32,
    value: Option<Descriptor>,
) {
    if let Ok(set) = unsafe { handle.get() }
        && set.layout.device == device
    {
        let mut data = set.data.lock().unwrap();
        data.revision = data.revision.wrapping_add(1);
        data.view = value.filter(|v| set.layout.binding == Some(binding) && v.device == device);
    }
}

unsafe extern "system" fn update(
    device: vk::Device,
    n: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    m: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    unsafe {
        let (Ok(writes), Ok(copies)) = (items(writes, n), items(copies, m)) else {
            return;
        };
        for w in writes {
            let Ok(set) = w.dst_set.get() else {
                continue;
            };
            let view = if w.s_type == vk::StructureType::WRITE_DESCRIPTOR_SET
                && w.p_next.is_null()
                && w.dst_array_element == 0
                && w.descriptor_count == 1
                && w.descriptor_type == set.layout.ty()
            {
                items(w.p_buffer_info, 1)
                    .ok()
                    .and_then(|i| View::from_descriptor(&i[0]).ok())
            } else {
                None
            };
            replace(device, w.dst_set, w.dst_binding, view);
        }
        for c in copies {
            let Ok(dst) = c.dst_set.get() else {
                continue;
            };
            let view = c
                .src_set
                .get()
                .ok()
                .filter(|set| {
                    c.s_type == vk::StructureType::COPY_DESCRIPTOR_SET
                        && c.p_next.is_null()
                        && set.layout.device == device
                        && set.layout.ty() == dst.layout.ty()
                        && set.layout.binding == Some(c.src_binding)
                        && c.src_array_element == 0
                        && c.dst_array_element == 0
                        && c.descriptor_count == 1
                })
                .and_then(|set| set.data.lock().unwrap().view.clone());
            replace(device, c.dst_set, c.dst_binding, view);
        }
    }
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkCreateDescriptorSetLayout" => {
            entry!(create_layout, vk::PFN_vkCreateDescriptorSetLayout)
        }
        b"vkDestroyDescriptorSetLayout" => entry!(
            destroy::<vk::DescriptorSetLayout>,
            vk::PFN_vkDestroyDescriptorSetLayout
        ),
        b"vkCreateDescriptorPool" => entry!(create_pool, vk::PFN_vkCreateDescriptorPool),
        b"vkDestroyDescriptorPool" => entry!(
            destroy::<vk::DescriptorPool>,
            vk::PFN_vkDestroyDescriptorPool
        ),
        b"vkAllocateDescriptorSets" => entry!(allocate, vk::PFN_vkAllocateDescriptorSets),
        b"vkFreeDescriptorSets" => entry!(free, vk::PFN_vkFreeDescriptorSets),
        b"vkResetDescriptorPool" => entry!(reset, vk::PFN_vkResetDescriptorPool),
        b"vkUpdateDescriptorSets" => entry!(update, vk::PFN_vkUpdateDescriptorSets),
        _ => None,
    }
}
