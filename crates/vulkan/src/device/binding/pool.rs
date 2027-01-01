//! Incremental accounting per pool. Inline byte capacity and inline binding
//! count have independent quotas. User allocator calls run outside the lock.
use super::*;
use std::collections::HashSet;
use vk::DescriptorPoolCreateFlags as Flags;
const INLINE_BINDINGS: usize = 12;

fn bucket(ty: Ty) -> Result<usize> {
    Ok(match ty {
        Ty::STORAGE_BUFFER => 0,
        Ty::STORAGE_BUFFER_DYNAMIC => 1,
        Ty::COMBINED_IMAGE_SAMPLER => 2,
        Ty::UNIFORM_BUFFER => 3,
        Ty::UNIFORM_BUFFER_DYNAMIC => 4,
        Ty::INLINE_UNIFORM_BLOCK => 5,
        Ty::SAMPLED_IMAGE => 6,
        Ty::SAMPLER => 7,
        Ty::INPUT_ATTACHMENT => 8,
        Ty::STORAGE_IMAGE => 9,
        Ty::UNIFORM_TEXEL_BUFFER => 10,
        Ty::STORAGE_TEXEL_BUFFER => 11,
        _ => return Err(UNSUPPORTED),
    })
}

const FULL: vk::Result = vk::Result::ERROR_OUT_OF_POOL_MEMORY;
pub(super) type Counts = [u32; INLINE_BINDINGS + 1];

// Layouts are immutable. Account for their bindings once, independent
// of the number of sets that share this description.
pub(super) fn charge(layout: &Layout) -> Result<Counts> {
    let mut counts = Counts::default();
    for &s in layout.slots() {
        counts[bucket(s.ty)?] += u32::from(s.count);
        if s.inline() && s.count != 0 {
            counts[INLINE_BINDINGS] += 1;
        }
    }
    Ok(counts)
}

struct Ledger {
    remaining: Counts,
    live: HashSet<vk::DescriptorSet>,
}
impl Ledger {
    fn after(&self, limit: u32, count: usize, cost: Counts) -> Result<Counts> {
        if count > (limit as usize).saturating_sub(self.live.len()) {
            return Err(FULL);
        }
        let mut remaining = self.remaining;
        for (amount, n) in remaining.iter_mut().zip(cost) {
            *amount = amount.checked_sub(n).ok_or(FULL)?;
        }
        Ok(remaining)
    }

    fn remove(&mut self, handles: &[vk::DescriptorSet]) -> Result {
        // Removing keys before reading any handles detects both duplicates
        // and unknown objects. On failure all earlier handles stay live.
        for (i, h) in handles.iter().enumerate() {
            if !h.is_null() && !self.live.remove(h) {
                for &prev in &handles[..i] {
                    if !prev.is_null() {
                        self.live.insert(prev);
                    }
                }
                return Err(INVALID);
            }
        }
        for h in handles {
            if !h.is_null() {
                // SAFETY: the registry above confirmed ownership of these
                // still-live objects. Retire them only after dropping the lock.
                let set = unsafe { h.get()? };
                for (amount, n) in self.remaining.iter_mut().zip(set.layout.charge) {
                    *amount += n;
                }
            }
        }
        Ok(())
    }
}

pub(in crate::device) struct Pool {
    pub(in crate::device) device: vk::Device,
    allocator: Allocator,
    flags: vk::DescriptorPoolCreateFlags,
    limit: u32,
    sizes: Counts,
    ledger: Mutex<Ledger>,
}
impl Object for vk::DescriptorPool {
    type Data = Pool;
}

#[cfg(test)]
impl Pool {
    pub(super) fn ledger_available(&self) -> bool {
        self.ledger.try_lock().is_ok()
    }
}

unsafe fn retire(handle: vk::DescriptorSet) {
    unsafe {
        if let Ok(set) = handle.get() {
            let mut data = set.data.lock().unwrap();
            data.live = false;
            data.values = Vec::new();
            data.words = Vec::new();
        }
        handle.release();
    }
}

// Own handles until the entire batch can be published. An allocator failure
// may occur after any prefix, including while registering private data.
struct Pending<'a>(&'a mut [vk::DescriptorSet]);
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        for h in self.0.iter_mut() {
            if !h.is_null() {
                unsafe { retire(std::mem::take(h)) };
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for set in self.ledger.get_mut().unwrap().live.drain() {
            unsafe { retire(set) }
        }
    }
}

pub(super) unsafe extern "system" fn create_pool(
    device: vk::Device,
    info: *const vk::DescriptorPoolCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DescriptorPool,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::DESCRIPTOR_POOL_CREATE_INFO || info.max_sets == 0 {
            return Err(INVALID);
        }
        let d = device.get()?;
        let update = Flags::UPDATE_AFTER_BIND;
        if !(update | Flags::FREE_DESCRIPTOR_SET).contains(info.flags)
            || (info.flags.contains(update)
                && !(d.update_after_bind
                    || d.sampled_update
                    || d.inline_update
                    || d.uniform_update))
        {
            return Err(UNSUPPORTED);
        }
        let mut sizes = [0u32; INLINE_BINDINGS + 1];
        let mut seen = false;
        chain(info.p_next, |kind, p| {
            if kind == vk::StructureType::DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO {
                if std::mem::replace(&mut seen, true) {
                    return Err(INVALID);
                }
                let next = &*p.cast::<vk::DescriptorPoolInlineUniformBlockCreateInfo<'_>>();
                sizes[INLINE_BINDINGS] = next.max_inline_uniform_block_bindings;
            }
            Ok(())
        })?;
        for size in items(info.p_pool_sizes, info.pool_size_count)? {
            if size.descriptor_count == 0 {
                return Err(INVALID);
            }
            if size.ty == Ty::INLINE_UNIFORM_BLOCK {
                if !d.inline {
                    return Err(UNSUPPORTED);
                }
                if !size.descriptor_count.is_multiple_of(4) || sizes[INLINE_BINDINGS] == 0 {
                    return Err(INVALID);
                }
            }
            let image = d.kernels.is_some() || d.vector_ops().is_some();
            if size.ty == Ty::STORAGE_IMAGE && !image
                || size.ty == Ty::STORAGE_TEXEL_BUFFER && d.kernels.is_none()
            {
                return Err(UNSUPPORTED);
            }
            if size.ty == Ty::COMBINED_IMAGE_SAMPLER && !d.sampled {
                return Err(UNSUPPORTED);
            }
            if matches!(
                size.ty,
                Ty::SAMPLED_IMAGE | Ty::SAMPLER | Ty::UNIFORM_TEXEL_BUFFER
            ) && !d.vk_fast
            {
                return Err(UNSUPPORTED);
            }
            if size.ty == Ty::INPUT_ATTACHMENT && !d.input_attachments {
                return Err(UNSUPPORTED);
            }
            let amount = &mut sizes[bucket(size.ty)?];
            *amount = amount.checked_add(size.descriptor_count).ok_or(OOM)?;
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
                ledger: Mutex::new(Ledger {
                    remaining: sizes,
                    live: HashSet::new(),
                }),
            },
        )
    })
}

pub(super) unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::DescriptorSetAllocateInfo<'_>,
    out: *mut vk::DescriptorSet,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        let pool = info.descriptor_pool.get()?;
        if info.s_type != vk::StructureType::DESCRIPTOR_SET_ALLOCATE_INFO
            || out.is_null()
            || !out.is_aligned()
            || pool.device != device
        {
            return Err(INVALID);
        }
        let layouts = items(info.p_set_layouts, info.descriptor_set_count)?;
        ptr::write_bytes(out, 0, layouts.len());
        if layouts.len() > pool.limit as usize {
            return Err(FULL);
        }
        let pool_update = pool.flags.contains(Flags::UPDATE_AFTER_BIND);
        let mut cost = Counts::default();
        for h in layouts {
            let layout = h.get()?;
            if layout.device != device || layout.update_pool && !pool_update {
                return Err(INVALID);
            }
            for (total, n) in cost.iter_mut().zip(layout.charge) {
                *total = total.checked_add(n).ok_or(FULL)?;
            }
        }
        pool.ledger
            .lock()
            .unwrap()
            .after(pool.limit, layouts.len(), cost)?;
        // The API already supplies an initialized, zeroed output slice.
        // Until commit its contents are owned by this rollback guard.
        let batch = Pending(std::slice::from_raw_parts_mut(out, layouts.len()));
        for (h, output) in layouts.iter().zip(batch.0.iter_mut()) {
            let layout = h.get()?;
            let data = Mutex::new(Contents::new(layout)?);
            let set = Arc::new(Set {
                layout: layout.clone(),
                pool_update,
                data,
            });
            *output = vk::DescriptorSet::new_handle(
                set,
                pool.allocator,
                vk::SystemAllocationScope::OBJECT,
            )?;
        }

        // Recheck after the allocator calls. There is no fallible work after
        // try_reserve. On failure this guard drops before Pending rolls back.
        let mut ledger = pool.ledger.lock().unwrap();
        let remaining = ledger.after(pool.limit, layouts.len(), cost)?;
        ledger.live.try_reserve(layouts.len()).map_err(|_| OOM)?;
        for &h in batch.0.iter() {
            ledger.live.insert(h);
        }
        ledger.remaining = remaining;
        std::mem::forget(batch);
        Ok(())
    })
}

pub(super) unsafe extern "system" fn free(
    device: vk::Device,
    pool: vk::DescriptorPool,
    n: u32,
    handles: *const vk::DescriptorSet,
) -> vk::Result {
    status(|| unsafe {
        let pool = pool.get()?;
        if pool.device != device || !pool.flags.contains(Flags::FREE_DESCRIPTOR_SET) {
            return Err(INVALID);
        }
        let handles = items(handles, n)?;
        pool.ledger.lock().unwrap().remove(handles)?;
        for &handle in handles {
            if !handle.is_null() {
                retire(handle);
            }
        }
        Ok(())
    })
}

pub(super) unsafe extern "system" fn reset(
    device: vk::Device,
    pool: vk::DescriptorPool,
    _: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    status(|| unsafe {
        let pool = pool.get()?;
        if pool.device != device {
            return Err(INVALID);
        }
        let released = {
            let mut ledger = pool.ledger.lock().unwrap();
            ledger.remaining = pool.sizes;
            std::mem::take(&mut ledger.live)
        };
        for h in released {
            retire(h);
        }
        Ok(())
    })
}
