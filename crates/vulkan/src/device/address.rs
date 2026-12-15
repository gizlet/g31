//! One physical-address namespace per logical device. Every GPU-visible
//! address allocation participates, including allocations that have never
//! been queried and those with no current buffer descriptor.
use super::*;
use crate::queue::Render;
use g31_abi::{ComputeAddress, Handle as Token};
use memory::{Allocation, Backing};
use std::sync::Weak;
use vk::{BufferUsageFlags as Usage, MemoryAllocateFlags as Flags};

pub(crate) const LIMIT: u32 = 4096;
const BAD: vk::Result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
const LAST: u64 = 1 << 32;
mod dispatch;
#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod tests;
pub(super) use dispatch::Kernel;
pub(crate) use dispatch::{Invocation, Recorded, Snapshot};

#[derive(Default)]
struct Registry {
    // Sorted, disjoint GPU intervals. Only aliases of the matching
    // allocation are examined during command recording and replay.
    allocations: Vec<Region>,
}
struct Region {
    va: u64,
    end: u64,
    memory: Weak<Allocation>,
    bindings: Vec<(Weak<Backing>, u64)>,
}
pub(super) struct Space {
    render: Arc<Render>,
    pub(super) ops: &'static ComputeAddress,
    entries: Mutex<Registry>,
}

impl Space {
    pub(super) fn new(render: &Arc<Render>) -> Result<Arc<Self>> {
        // SAFETY: only the root API negotiates the extended prefix.
        let ops = unsafe { render.api.compute_address() }.ok_or(UNSUPPORTED)?;
        Ok(Arc::new(Self {
            render: render.clone(),
            ops,
            entries: Mutex::default(),
        }))
    }
    pub(super) fn allocate(&self, memory: &mut Arc<Allocation>) -> Result {
        let m = Arc::get_mut(memory).ok_or(INVALID)?;
        if !m
            .render
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &self.render))
        {
            return Err(INVALID);
        }
        let mut entries = self.entries.lock().unwrap();
        // SAFETY: the allocation owns a fresh handle on this render file.
        let va = unsafe { (self.ops.buffer_address)(self.render.device, m.bo) };
        if va == 0 || !va.is_multiple_of(4) || va.checked_add(m.size).is_none_or(|end| end > LAST) {
            return Err(BAD);
        }
        m.address = va;
        let live = &mut entries.allocations;
        let end = va + m.size;
        let mut pos = live.partition_point(|r| r.end <= va);
        if live.len() == live.capacity()
            || live.len() >= LIMIT as usize
            || live.get(pos).is_some_and(|r| r.va < end)
        {
            live.retain(|r| r.memory.strong_count() != 0);
            pos = live.partition_point(|r| r.end <= va);
        }
        if live.len() >= LIMIT as usize {
            return Err(vk::Result::ERROR_TOO_MANY_OBJECTS);
        }
        if live.get(pos).is_some_and(|r| r.va < end) {
            return Err(BAD);
        }
        live.try_reserve(1).map_err(|_| OOM)?;
        live.insert(
            pos,
            Region {
                va,
                end,
                memory: Arc::downgrade(memory),
                bindings: Vec::new(),
            },
        );
        Ok(())
    }

    // Publish all successfully preflighted address bindings at once. Weak
    // references keep numeric address reuse distinct from object lifetime.
    pub(super) fn register(&self, bindings: &[(&memory::Buffer, Arc<Backing>)]) -> Result {
        let mut entries = self.entries.lock().unwrap();
        for (b, storage) in bindings {
            if !b.addressable() {
                continue;
            }
            let regions = &mut entries.allocations;
            let index = regions
                .binary_search_by_key(&storage.memory.address, |r| r.va)
                .map_err(|_| INVALID)?;
            let entry = &mut regions[index];
            if entry.memory.as_ptr() != Arc::as_ptr(&storage.memory) {
                return Err(INVALID);
            }
            let ranges = &mut entry.bindings;
            if ranges.capacity() == ranges.len() {
                ranges.retain(|(b, _)| b.strong_count() != 0);
            }
            ranges.try_reserve(1).map_err(|_| OOM)?;
            ranges.push((Arc::downgrade(storage), b.size));
        }
        Ok(())
    }
}

pub(super) unsafe fn allocation_flags(
    d: &Logical,
    info: &vk::MemoryAllocateInfo<'_>,
) -> Result<bool> {
    let mut seen = false;
    let mut address = false;
    unsafe {
        chain(info.p_next, |kind, p| {
            if kind == vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO {
                if std::mem::replace(&mut seen, true) {
                    return Err(INVALID);
                }
                let flags = &*p.cast::<vk::MemoryAllocateFlagsInfo>();
                if !(Flags::DEVICE_MASK | Flags::DEVICE_ADDRESS).contains(flags.flags) {
                    return Err(UNSUPPORTED);
                }
                if flags.flags.contains(Flags::DEVICE_MASK) && flags.device_mask != 1 {
                    return Err(UNSUPPORTED);
                }
                address = flags.flags.contains(Flags::DEVICE_ADDRESS);
                if address && d.addresses.is_none() {
                    return Err(UNSUPPORTED);
                }
            } else if kind == vk::StructureType::MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO
                && (*p.cast::<vk::MemoryOpaqueCaptureAddressAllocateInfo>()).opaque_capture_address
                    != 0
            {
                return Err(UNSUPPORTED);
            }
            Ok(())
        })?;
    }
    Ok(address)
}

unsafe extern "system" fn query(
    d: vk::Device,
    info: *const vk::BufferDeviceAddressInfo<'_>,
) -> u64 {
    let resolve = || unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::BUFFER_DEVICE_ADDRESS_INFO
            || !info.p_next.is_null()
            || d.get()?.addresses.is_none()
        {
            return Err(INVALID);
        }
        let backing = info
            .buffer
            .get()?
            .backing(d, Usage::SHADER_DEVICE_ADDRESS)?;
        let base = backing.memory.address;
        if base == 0 {
            return Err(INVALID);
        }
        base.checked_add(backing.offset).ok_or(INVALID)
    };
    resolve().unwrap_or(0)
}
pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkGetBufferDeviceAddress" => entry!(query, vk::PFN_vkGetBufferDeviceAddress),
        _ => None,
    }
}
