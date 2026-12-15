use super::*;
use crate::queue::Render;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

pub(crate) struct Allocation {
    pub(crate) render: Option<Arc<Render>>,
    pub(crate) bo: g31_abi::Handle,
    size: u64,
    mapped: AtomicBool,
}

// SAFETY: the core owns every BO. Mutable client accesses require Vulkan
// external synchronization. The mapping flag enforces a single live mapping.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(render) = &self.render {
            unsafe {
                if *self.mapped.get_mut() {
                    (render.compute().unmap)(self.bo);
                }
                (render.api.destroy)(self.bo);
            }
        }
    }
}

impl Object for vk::DeviceMemory {
    type Data = Arc<Allocation>;
}

pub(super) struct Buffer {
    size: u64,
    binding: OnceLock<(Arc<Allocation>, u64)>,
}
impl Object for vk::Buffer {
    type Data = Buffer;
}

#[derive(Clone)]
pub(super) struct View {
    pub memory: Arc<Allocation>,
    pub offset: u64,
    available: u64,
    range: u64,
}

impl View {
    pub(super) unsafe fn from_descriptor(info: &vk::DescriptorBufferInfo) -> Result<Self> {
        let buffer = unsafe { info.buffer.get()? };
        let (allocation, start) = buffer.binding.get().ok_or(INVALID)?;
        let available = buffer.size.checked_sub(info.offset).ok_or(INVALID)?;
        let range = if info.range == vk::WHOLE_SIZE {
            available
        } else {
            info.range
        };
        if !info.offset.is_multiple_of(4) || range < 4 || range > available {
            return Err(INVALID);
        }
        Ok(Self {
            memory: allocation.clone(),
            offset: start + info.offset,
            available,
            range,
        })
    }

    pub(super) fn shifted(mut self, delta: u32) -> Result<Self> {
        if !delta.is_multiple_of(4) || u64::from(delta) > self.available - self.range {
            return Err(INVALID);
        }
        self.offset += u64::from(delta);
        Ok(self)
    }
}

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if info.memory_type_index != 0 || !(1..=u64::from(u32::MAX)).contains(&info.allocation_size)
        {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        let render = device
            .get()?
            .queue
            .backend
            .render
            .as_ref()
            .ok_or(LOST)?
            .clone();
        let bo = (render.api.create)(render.device, info.allocation_size as u32);
        if bo.is_null() {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        create(
            out,
            alloc,
            Arc::new(Allocation {
                render: Some(render),
                bo,
                size: info.allocation_size,
                mapped: AtomicBool::new(false),
            }),
        )
    })
}

unsafe extern "system" fn bind(
    _: vk::Device,
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
    offset: u64,
) -> vk::Result {
    status(|| unsafe {
        let buf = buffer.get()?;
        let allocation = mem.get()?;
        if !offset.is_multiple_of(4)
            || offset
                .checked_add(buf.size)
                .is_none_or(|end| end > allocation.size)
        {
            return Err(INVALID);
        }
        buf.binding
            .set((allocation.clone(), offset))
            .map_err(|_| INVALID)
    })
}

unsafe extern "system" fn create_buffer(
    _: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if info.size == 0
            || info.size > u32::MAX as u64
            || info.usage != vk::BufferUsageFlags::STORAGE_BUFFER
            || !info.flags.is_empty()
            || info.sharing_mode != vk::SharingMode::EXCLUSIVE
        {
            return Err(UNSUPPORTED);
        }
        create(
            out,
            alloc,
            Buffer {
                size: info.size,
                binding: OnceLock::new(),
            },
        )
    })
}

unsafe extern "system" fn requirements(
    _: vk::Device,
    buffer: vk::Buffer,
    out: *mut vk::MemoryRequirements,
) {
    unsafe {
        if let (Ok(b), Some(output)) = (buffer.get(), out.as_mut()) {
            *output = vk::MemoryRequirements {
                size: b.size,
                alignment: 4,
                memory_type_bits: 1,
            };
        }
    }
}

unsafe extern "system" fn map(
    _: vk::Device,
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    flags: vk::MemoryMapFlags,
    out: *mut *mut c_void,
) -> vk::Result {
    status(|| unsafe {
        let mem = memory.get()?;
        let render = mem.render.as_ref().ok_or(LOST)?;
        let remaining = mem.size.checked_sub(offset).ok_or(INVALID)?;
        let len = if size == vk::WHOLE_SIZE {
            remaining
        } else {
            size
        };
        if out.is_null()
            || len == 0
            || len > remaining
            || !flags.is_empty()
            || mem.mapped.swap(true, Ordering::AcqRel)
        {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        let ptr = (render.compute().map)(mem.bo, offset, len as usize);
        if ptr.is_null() {
            mem.mapped.store(false, Ordering::Release);
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        out.write(ptr.cast());
        Ok(())
    })
}

unsafe extern "system" fn unmap(_: vk::Device, memory: vk::DeviceMemory) {
    unsafe {
        if let Ok(mem) = memory.get()
            && let Some(render) = &mem.render
            && mem.mapped.load(Ordering::Acquire)
        {
            (render.compute().unmap)(mem.bo);
            mem.mapped.store(false, Ordering::Release);
        }
    }
}

unsafe extern "system" fn coherent(
    _: vk::Device,
    n: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    status(|| unsafe {
        for range in items(ranges, n)? {
            let mem = range.memory.get()?;
            if !mem.mapped.load(Ordering::Acquire)
                || range.offset >= mem.size
                || (range.size != vk::WHOLE_SIZE
                    && (range.size == 0 || range.size > mem.size - range.offset))
            {
                return Err(INVALID);
            }
        }
        // Only coherent WC buffers can be created on this path. GPU execution
        // ordering is enforced separately by the queue and its completion.
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(())
    })
}

#[cfg(test)]
pub(super) fn fixture(size: u64) -> vk::DeviceMemory {
    // Recorder-only backing for bounds tests. It has no API and cannot submit.
    vk::DeviceMemory::new_handle(
        Arc::new(Allocation {
            render: None,
            bo: ptr::null_mut(),
            size,
            mapped: AtomicBool::new(false),
        }),
        Allocator::default(),
        vk::SystemAllocationScope::OBJECT,
    )
    .unwrap()
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkCreateBuffer" => entry!(create_buffer, vk::PFN_vkCreateBuffer),
        b"vkDestroyBuffer" => entry!(destroy::<vk::Buffer>, vk::PFN_vkDestroyBuffer),
        b"vkGetBufferMemoryRequirements" => {
            entry!(requirements, vk::PFN_vkGetBufferMemoryRequirements)
        }
        b"vkBindBufferMemory" => entry!(bind, vk::PFN_vkBindBufferMemory),
        b"vkAllocateMemory" => entry!(allocate, vk::PFN_vkAllocateMemory),
        b"vkFreeMemory" => entry!(destroy::<vk::DeviceMemory>, vk::PFN_vkFreeMemory),
        b"vkMapMemory" => entry!(map, vk::PFN_vkMapMemory),
        b"vkUnmapMemory" => entry!(unmap, vk::PFN_vkUnmapMemory),
        b"vkFlushMappedMemoryRanges" => entry!(coherent, vk::PFN_vkFlushMappedMemoryRanges),
        b"vkInvalidateMappedMemoryRanges" => {
            entry!(coherent, vk::PFN_vkInvalidateMappedMemoryRanges)
        }
        _ => None,
    }
}
