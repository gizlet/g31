use super::*;
use crate::queue::Render;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

pub(crate) struct Allocation {
    pub(super) device: vk::Device,
    live: AtomicBool,
    pub(crate) render: Option<Arc<Render>>,
    pub(crate) bo: g31_abi::Handle,
    pub(super) size: u64,
    pub(super) address: u64,
    mapped: AtomicBool,
    /// Whether the CPU reads it through its caches, which the application looks after.
    cached: bool,
}

/// The type of such memory.
const CACHED: u32 = 1;

/// The types of memory for everything that the CPU may look at, a bit for each of them.
pub(super) fn types(device: &Logical) -> u32 {
    1 | u32::from(device.cached.is_some()) << CACHED
}

// SAFETY: the core owns every BO. Mutable client accesses require Vulkan
// external synchronization. The mapping flag enforces a single live mapping.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    /// Take ownership of one core allocation, including a KMS-imported
    /// dma-buf. A swapchain image never exposes this as a DeviceMemory handle.
    pub(super) fn presentation(
        device: vk::Device,
        render: &Arc<Render>,
        bo: g31_abi::Handle,
        size: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            device,
            live: AtomicBool::new(true),
            render: Some(render.clone()),
            bo,
            size,
            address: 0,
            mapped: AtomicBool::new(false),
            cached: false,
        })
    }
    pub(crate) fn live(&self) -> bool {
        self.live.load(Ordering::Acquire)
    }

    /// Copy out what the memory holds now.
    #[cfg(test)]
    pub(super) fn read(&self, offset: u64, out: &mut [u8]) -> std::result::Result<(), Error> {
        let render = self.render.as_ref().ok_or(Error::DeviceLost)?;
        // SAFETY: the allocation owns the BO, and the core checks the range.
        let status =
            unsafe { (render.api.transfer)(self.bo, offset, out.as_mut_ptr(), out.len(), false) };
        if status == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }
}

impl Allocation {
    /// Change what the memory holds. No job may use it at the moment.
    pub(super) fn write(&self, offset: u64, bytes: &[u8]) -> std::result::Result<(), Error> {
        let render = self.render.as_ref().ok_or(Error::DeviceLost)?;
        let data = bytes.as_ptr().cast_mut();
        // SAFETY: the allocation owns the BO, and the core checks the range. It
        // only reads the bytes.
        let status = unsafe { (render.api.transfer)(self.bo, offset, data, bytes.len(), true) };
        if status == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }
}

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

// Only the buffer owns its binding. Executable commands hold Weak references
// to it. Accepted jobs pin allocations independently through fence retirement.
pub(crate) struct Backing {
    pub(crate) memory: Arc<Allocation>,
    pub(crate) offset: u64,
}

impl Backing {
    /// What starts `offset` bytes further.
    pub(super) fn at(&self, offset: u64) -> Arc<Self> {
        Arc::new(Self {
            memory: self.memory.clone(),
            offset: self.offset + offset,
        })
    }

    pub(super) fn bind(
        device: vk::Device,
        allocation: &Arc<Allocation>,
        offset: u64,
        requirements: vk::MemoryRequirements,
    ) -> Result<Arc<Self>> {
        if (!allocation.device.is_null() && allocation.device != device)
            || !allocation.live()
            || !offset.is_multiple_of(requirements.alignment)
            || offset
                .checked_add(requirements.size)
                .is_none_or(|end| end > allocation.size)
        {
            return Err(INVALID);
        }
        Ok(Arc::new(Self {
            memory: allocation.clone(),
            offset,
        }))
    }
}

pub(super) struct Buffer {
    pub(super) device: vk::Device,
    pub(super) size: u64,
    pub(super) usage: vk::BufferUsageFlags,
    /// Where its memory can start.
    alignment: u64,
    types: u32,
    binding: OnceLock<Arc<Backing>>,
}
impl Buffer {
    pub(super) fn backing(
        &self,
        device: vk::Device,
        usage: vk::BufferUsageFlags,
    ) -> Result<&Arc<Backing>> {
        let backing = self.binding.get().ok_or(INVALID)?;
        if self.device != device || !self.usage.contains(usage) || !backing.memory.live() {
            return Err(INVALID);
        }
        Ok(backing)
    }

    pub(super) fn validate_barrier(&self, offset: u64, size: u64) -> Result {
        if self.binding.get().is_none_or(|b| !b.memory.live())
            || offset >= self.size
            || size == 0
            || (size != vk::WHOLE_SIZE && size > self.size - offset)
        {
            return Err(INVALID);
        }
        Ok(())
    }
}

impl Object for vk::Buffer {
    type Data = Buffer;
}

/// A descriptor stores a weak buffer identity. A resolved dispatch holds
/// the allocation through completion even when later descriptors change.
#[derive(Clone)]
pub(super) struct Descriptor {
    binding: std::sync::Weak<Backing>,
    pub(super) device: vk::Device,
    relative: u64,
    available: u64,
    range: u64,
}

pub(super) struct View {
    pub memory: Arc<Allocation>,
    pub offset: u64,
    pub range: u64,
}

impl View {
    pub(super) unsafe fn from_descriptor(info: &vk::DescriptorBufferInfo) -> Result<Descriptor> {
        unsafe { Self::descriptor(info, vk::BufferUsageFlags::STORAGE_BUFFER) }
    }

    pub(super) unsafe fn uniform(info: &vk::DescriptorBufferInfo) -> Result<Descriptor> {
        let desc = unsafe { Self::descriptor(info, vk::BufferUsageFlags::UNIFORM_BUFFER)? };
        if desc.range > super::binding::UNIFORM_RANGE {
            return Err(INVALID);
        }
        Ok(desc)
    }

    unsafe fn descriptor(
        info: &vk::DescriptorBufferInfo,
        usage: vk::BufferUsageFlags,
    ) -> Result<Descriptor> {
        let buffer = unsafe { info.buffer.get()? };
        let binding = buffer.backing(buffer.device, usage)?;
        let available = buffer.size.checked_sub(info.offset).ok_or(INVALID)?;
        let range = if info.range == vk::WHOLE_SIZE {
            available
        } else {
            info.range
        };
        if !info.offset.is_multiple_of(4) || range == 0 || range > available {
            return Err(INVALID);
        }
        Ok(Descriptor {
            binding: Arc::downgrade(binding),
            device: buffer.device,
            relative: info.offset,
            available,
            range,
        })
    }
}

impl Descriptor {
    pub(super) fn shifted(&self, delta: u32) -> Result<View> {
        // WHOLE_SIZE resolves to the original tail, so a nonzero dynamic
        // offset cannot shorten it or escape the declared VkBuffer span.
        if !delta.is_multiple_of(4) || u64::from(delta) > self.available - self.range {
            return Err(INVALID);
        }
        let buffer = self
            .binding
            .upgrade()
            .filter(|b| b.memory.live())
            .ok_or(INVALID)?;
        let offset = buffer
            .offset
            .checked_add(self.relative)
            .and_then(|base| base.checked_add(u64::from(delta)))
            .ok_or(INVALID)?;
        if offset
            .checked_add(self.range)
            .is_none_or(|end| end > buffer.memory.size)
        {
            return Err(INVALID);
        }
        Ok(View {
            memory: buffer.memory.clone(),
            offset,
            range: self.range,
        })
    }
}

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        if out.is_null()
            || !out.is_aligned()
            || info.s_type != vk::StructureType::MEMORY_ALLOCATE_INFO
        {
            return Err(INVALID);
        }
        out.write(vk::DeviceMemory::null());
        let logical = device.get()?;
        let address = address::allocation_flags(logical, info)?;
        if !(1..=u64::from(u32::MAX)).contains(&info.allocation_size)
            || info.allocation_size > device.get()?.max_buffer_size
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
        let bytes = info.allocation_size as u32;
        let cached = info.memory_type_index == CACHED;
        let bo = if cached {
            (logical.cached.ok_or(INVALID)?.create_cached)(render.device, bytes)
        } else if info.memory_type_index == 0 {
            (render.api.create)(render.device, bytes)
        } else {
            return Err(INVALID);
        };
        if bo.is_null() {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        let mut allocation = Arc::new(Allocation {
            device,
            live: AtomicBool::new(true),
            render: Some(render),
            bo,
            size: info.allocation_size,
            mapped: AtomicBool::new(false),
            address: 0,
            cached,
        });
        if address {
            logical
                .addresses
                .as_ref()
                .ok_or(UNSUPPORTED)?
                .allocate(&mut allocation)?;
        }
        create(out, alloc, allocation)
    })
}

unsafe extern "system" fn free_memory(device: vk::Device, memory: vk::DeviceMemory, _: Alloc<'_>) {
    unsafe {
        if let Ok(mem) = memory.get()
            && (mem.device == device || mem.device.is_null())
        {
            mem.live.store(false, Ordering::Release);
            memory.release();
        }
    }
}

impl Buffer {
    pub(super) fn addressable(&self) -> bool {
        self.usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
    }
    fn prepare(
        &self,
        device: vk::Device,
        allocation: &Arc<Allocation>,
        offset: u64,
    ) -> Result<Arc<Backing>> {
        if self.device != device
            || self.binding.get().is_some()
            || self.addressable() && allocation.address == 0
        {
            return Err(INVALID);
        }
        Backing::bind(device, allocation, offset, self.requirements())
    }

    pub(super) fn requirements(&self) -> vk::MemoryRequirements {
        vk::MemoryRequirements {
            size: self.size,
            alignment: self.alignment,
            memory_type_bits: self.types,
        }
    }
}

unsafe extern "system" fn bind(
    device: vk::Device,
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
    offset: u64,
) -> vk::Result {
    status(|| unsafe {
        let buf = buffer.get()?;
        let backing = buf.prepare(device, mem.get()?, offset)?;
        if buf.addressable() {
            device
                .get()?
                .addresses
                .as_ref()
                .ok_or(UNSUPPORTED)?
                .register(&[(buf, backing.clone())])?;
        }
        buf.binding.set(backing).map_err(|_| INVALID)
    })
}

unsafe extern "system" fn bind_many(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    status(|| unsafe {
        if count == 0 {
            return Err(INVALID);
        }
        let infos = items(infos, count)?;
        let mut names = std::collections::HashSet::new();
        let mut pending = Vec::new();
        names.try_reserve(infos.len()).map_err(|_| OOM)?;
        pending.try_reserve_exact(infos.len()).map_err(|_| OOM)?;
        // Preflight the whole call. The caller externally synchronizes the
        // named buffers, so an invalid later entry cannot bind a prefix.
        for info in infos {
            if info.s_type != vk::StructureType::BIND_BUFFER_MEMORY_INFO
                || !names.insert(info.buffer)
            {
                return Err(INVALID);
            }
            let buffer = info.buffer.get()?;
            let backing = buffer.prepare(device, info.memory.get()?, info.memory_offset)?;
            pending.push((buffer, backing));
        }
        if pending.iter().any(|(b, _)| b.addressable()) {
            device
                .get()?
                .addresses
                .as_ref()
                .ok_or(UNSUPPORTED)?
                .register(&pending)?;
        }
        for (buffer, backing) in pending {
            buffer.binding.set(backing).map_err(|_| INVALID)?;
        }
        Ok(())
    })
}

impl Buffer {
    /// Validate the create description without allocating a Vulkan handle,
    /// retaining a caller pointer, or touching the memory allocator.
    pub(super) unsafe fn describe(
        device: vk::Device,
        info: &vk::BufferCreateInfo<'_>,
    ) -> Result<Self> {
        let mut supported = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let logical = unsafe { device.get()? };
        if logical.addresses.is_some() {
            supported |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        if logical.vk_fast {
            supported |= vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER;
        }
        if logical.kernels.is_some() {
            supported |= vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        }
        if info.s_type != vk::StructureType::BUFFER_CREATE_INFO {
            return Err(INVALID);
        }
        if info.size == 0
            || info.size > u32::MAX as u64
            || info.usage.is_empty()
            || !supported.contains(info.usage)
            || !info.flags.is_empty()
            || info.sharing_mode != vk::SharingMode::EXCLUSIVE
            || info.size > logical.max_buffer_size
        {
            return Err(UNSUPPORTED);
        }
        use vk::BufferUsageFlags as Usage;
        let blocks = Usage::STORAGE_BUFFER | Usage::UNIFORM_BUFFER;
        let texels = Usage::UNIFORM_TEXEL_BUFFER | Usage::STORAGE_TEXEL_BUFFER;
        let alignment = if info.usage.intersects(texels) {
            super::texels::ALIGNMENT
        } else if logical.kernels.is_some() && info.usage.intersects(blocks) {
            g31_abi::vk::KERNEL_ALIGNMENT
        } else {
            4
        };
        Ok(Self {
            device,
            usage: info.usage,
            alignment,
            types: types(logical),
            size: info.size,
            binding: OnceLock::new(),
        })
    }
}

unsafe extern "system" fn create_buffer(
    device: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::Buffer::null());
        let object = Buffer::describe(device, &items(info, 1)?[0])?;
        create(out, alloc, object)
    })
}

unsafe extern "system" fn requirements(
    device: vk::Device,
    buffer: vk::Buffer,
    out: *mut vk::MemoryRequirements,
) {
    unsafe {
        if !out.is_null()
            && out.is_aligned()
            && let Ok(b) = buffer.get()
            && b.device == device
        {
            out.write(b.requirements());
        }
    }
}

unsafe extern "system" fn requirements2(
    device: vk::Device,
    info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    unsafe {
        if info.is_aligned()
            && let Some(info) = info.as_ref()
            && info.s_type == vk::StructureType::BUFFER_MEMORY_REQUIREMENTS_INFO_2
            && let Ok(b) = info.buffer.get()
            && b.device == device
        {
            write_requirements(out, b.requirements());
        }
    }
}

/// The output payload may be uninitialized. Read only sType and pNext,
/// write results in place, and leave unknown extension records untouched.
pub(super) unsafe fn write_requirements(
    out: *mut vk::MemoryRequirements2<'_>,
    requirements: vk::MemoryRequirements,
) {
    unsafe { write_requirements_dedicated(out, requirements, false) }
}

pub(super) unsafe fn write_requirements_dedicated(
    out: *mut vk::MemoryRequirements2<'_>,
    requirements: vk::MemoryRequirements,
    prefers_dedicated: bool,
) {
    unsafe {
        if out.is_null()
            || !out.is_aligned()
            || (*out).s_type != vk::StructureType::MEMORY_REQUIREMENTS_2
        {
            return;
        }
        ptr::addr_of_mut!((*out).memory_requirements).write(requirements);
        let mut next = (*out).p_next.cast::<vk::BaseOutStructure<'_>>();
        for _ in 0..256 {
            if next.is_null() || !next.is_aligned() {
                break;
            }
            if (*next).s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS {
                let dedicated = next.cast::<vk::MemoryDedicatedRequirements<'_>>();
                ptr::addr_of_mut!((*dedicated).prefers_dedicated_allocation).write(
                    if prefers_dedicated {
                        vk::TRUE
                    } else {
                        vk::FALSE
                    },
                );
                ptr::addr_of_mut!((*dedicated).requires_dedicated_allocation).write(vk::FALSE);
            }
            next = (*next).p_next;
        }
    }
}

unsafe extern "system" fn map(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    flags: vk::MemoryMapFlags,
    out: *mut *mut c_void,
) -> vk::Result {
    status(|| unsafe {
        let mem = memory.get()?;
        if !mem.device.is_null() && mem.device != device {
            return Err(INVALID);
        }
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

unsafe extern "system" fn unmap(device: vk::Device, memory: vk::DeviceMemory) {
    unsafe {
        if let Ok(mem) = memory.get()
            && (mem.device == device || mem.device.is_null())
            && let Some(render) = &mem.render
            && mem.mapped.load(Ordering::Acquire)
        {
            (render.compute().unmap)(mem.bo);
            mem.mapped.store(false, Ordering::Release);
        }
    }
}

/// No memory waits for its first use to get pages, so all of it counts.
unsafe extern "system" fn commitment(
    device: vk::Device,
    memory: vk::DeviceMemory,
    out: *mut vk::DeviceSize,
) {
    if out.is_null() || !out.is_aligned() {
        return;
    }
    // SAFETY: the application provides the memory and room for one number.
    unsafe {
        let memory = memory.get().ok();
        let memory = memory.filter(|m| m.device.is_null() || m.device == device);
        out.write(memory.map_or(0, |m| m.size));
    }
}

unsafe extern "system" fn flush(
    device: vk::Device,
    n: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    unsafe { agree(device, n, ranges, false) }
}

unsafe extern "system" fn invalidate(
    device: vk::Device,
    n: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    unsafe { agree(device, n, ranges, true) }
}

/// Have the caches of the CPU agree with the memory. `again` is for what it reads next.
unsafe fn agree(
    device: vk::Device,
    n: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
    again: bool,
) -> vk::Result {
    status(|| unsafe {
        let ranges = items(ranges, n)?;
        for range in ranges {
            let mem = range.memory.get()?;
            if (!mem.device.is_null() && mem.device != device)
                || !mem.mapped.load(Ordering::Acquire)
                || range.offset >= mem.size
                || (range.size != vk::WHOLE_SIZE
                    && (range.size == 0 || range.size > mem.size - range.offset))
            {
                return Err(INVALID);
            }
        }
        for range in ranges {
            let memory = range.memory.get()?;
            if memory.cached {
                let ops = device.get()?.cached.ok_or(LOST)?;
                let bytes = range.size.min(memory.size - range.offset);
                if (ops.sync_cached)(memory.bo, range.offset, bytes, again) != 0 {
                    return Err(OOM);
                }
            }
        }
        // All other memory has nothing in the caches. The queue puts the GPU in order.
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(())
    })
}

#[cfg(test)]
pub(super) fn fixture(size: u64) -> vk::DeviceMemory {
    // Recorder-only backing for bounds tests. It has no API and cannot submit.
    fixture_of(None, ptr::null_mut(), size)
}
/// Memory of a provider that the test makes up.
#[cfg(test)]
pub(super) fn fixture_of(
    render: Option<Arc<Render>>,
    bo: g31_abi::Handle,
    size: u64,
) -> vk::DeviceMemory {
    vk::DeviceMemory::new_handle(
        Arc::new(Allocation {
            device: vk::Device::null(),
            live: AtomicBool::new(true),
            render,
            bo,
            size,
            address: 0,
            mapped: AtomicBool::new(false),
            cached: false,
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
        b"vkGetBufferMemoryRequirements2" => {
            entry!(requirements2, vk::PFN_vkGetBufferMemoryRequirements2)
        }
        b"vkBindBufferMemory2" => {
            entry!(bind_many, vk::PFN_vkBindBufferMemory2)
        }
        b"vkBindBufferMemory" => entry!(bind, vk::PFN_vkBindBufferMemory),
        b"vkAllocateMemory" => entry!(allocate, vk::PFN_vkAllocateMemory),
        b"vkFreeMemory" => entry!(free_memory, vk::PFN_vkFreeMemory),
        b"vkMapMemory" => entry!(map, vk::PFN_vkMapMemory),
        b"vkUnmapMemory" => entry!(unmap, vk::PFN_vkUnmapMemory),
        b"vkGetDeviceMemoryCommitment" => entry!(commitment, vk::PFN_vkGetDeviceMemoryCommitment),
        b"vkFlushMappedMemoryRanges" => entry!(flush, vk::PFN_vkFlushMappedMemoryRanges),
        b"vkInvalidateMappedMemoryRanges" => {
            entry!(invalidate, vk::PFN_vkInvalidateMappedMemoryRanges)
        }
        _ => None,
    }
}
