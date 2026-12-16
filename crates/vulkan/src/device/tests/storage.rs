//! Host coherent storage with independent binding and descriptor offsets.
//! Verify untouched bytes on both sides of each shader-visible interval.
use ash::vk::{self, BufferUsageFlags as Usage};

pub(super) const GUARD: u32 = 0xc36a_9425;

pub(super) struct Storage<'a> {
    d: &'a ash::Device,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    memory: vk::DeviceMemory,
    base: u64,
    bytes: u64,
    bound: u64,
}
impl<'a> Storage<'a> {
    pub fn new(d: &'a ash::Device, coherent: u32, offset: u64, size: u64, usage: Usage) -> Self {
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size + offset + 64)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let req = d.get_buffer_memory_requirements(buffer);
            let base = 256u64.next_multiple_of(req.alignment);
            let bytes = base + req.size + 64;
            let choices = coherent & req.memory_type_bits;
            assert_ne!(choices, 0);
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(bytes)
                        .memory_type_index(choices.trailing_zeros()),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buffer, memory, base).unwrap();
            Self {
                d,
                buffer,
                memory,
                base,
                offset,
                size,
                bytes,
                bound: req.size,
            }
        }
    }

    fn words(&self, init: bool, f: impl FnOnce(*mut u32, usize)) {
        // SAFETY: all data is mapped exclusively for this call. Both
        // allocations are host-coherent and no device work is in flight.
        unsafe {
            let ptr = self
                .d
                .map_memory(self.memory, 0, self.bytes, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u32>();
            let region = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .size(vk::WHOLE_SIZE)];
            if !init {
                self.d.invalidate_mapped_memory_ranges(&region).unwrap();
            }
            f(ptr, (self.bytes / 4) as usize);
            if init {
                self.d.flush_mapped_memory_ranges(&region).unwrap();
            }
            self.d.unmap_memory(self.memory);
        }
    }
    pub fn initialize(&self, records: &[[u32; 4]]) {
        let start = ((self.offset + self.base) / 4) as usize;
        assert!(records.len() * 16 <= self.size as usize);
        self.words(true, |p, n| unsafe {
            for i in 0..n {
                p.add(i).write(GUARD)
            }
            p.add(start)
                .copy_from_nonoverlapping(records.as_flattened().as_ptr(), records.len() * 4);
        })
    }
    pub fn inspect(&self, f: impl FnOnce(&[u32])) {
        self.readback(true, f)
    }
    // RBA1 permits an independent reference driver to redirect an
    // out-of-range store anywhere in the bound memory. Only check the
    // unbound parts of the allocation unconditionally in that case.
    pub fn readback(&self, strict: bool, f: impl FnOnce(&[u32])) {
        let start = ((self.offset + self.base) / 4) as usize;
        let end = start + self.size as usize / 4;
        self.words(false, |p, n| {
            let all = unsafe { std::slice::from_raw_parts(p, n) };
            for (i, &got) in all.iter().enumerate() {
                let protected = if strict {
                    start..end
                } else {
                    (self.base / 4) as usize..((self.base + self.bound) / 4) as usize
                };
                if !protected.contains(&i) {
                    assert_eq!(
                        got, GUARD,
                        "storage guard at word {i}, payload {start}..{end}"
                    );
                }
            }
            f(&all[start..end])
        })
    }
    pub fn verify(&self, records: &[[u32; 4]]) {
        self.inspect(|data| assert_eq!(data, records.as_flattened()))
    }
}
impl Drop for Storage<'_> {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_buffer(self.buffer, None);
            self.d.free_memory(self.memory, None)
        }
    }
}
