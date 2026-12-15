use super::{GROUPS, LOCAL, vk};

const WORDS: usize = 512;
const SIZE: u64 = (WORDS * 4) as u64;
const GUARD: u32 = 0x9c5e_4ad3;
type Area = [u32; WORDS];
#[derive(Clone, Copy)]
pub(super) struct Buffer {
    pub index: usize,
    pub handle: vk::Buffer,
    offset: u64,
}
impl Buffer {
    pub fn word(self, relative: u64) -> usize {
        ((self.offset + relative) / 4) as usize
    }
}
pub(super) struct Memory<'a> {
    d: &'a ash::Device,
    coherent: u32,
    allocations: Vec<(vk::DeviceMemory, u32)>,
    buffers: Vec<Buffer>,
}
fn input(i: u32) -> u32 {
    0xf17e_3a00u32.wrapping_add(i.wrapping_mul(0x1234_abc7))
}

impl<'a> Memory<'a> {
    pub fn new(d: &'a ash::Device, coherent: u32) -> Self {
        Self {
            d,
            coherent,
            allocations: vec![],
            buffers: vec![],
        }
    }
    fn allocate(&mut self, types: u32, address: bool) -> usize {
        let choices = types & self.coherent;
        assert_ne!(choices, 0);
        let ty = choices.trailing_zeros();
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(SIZE)
            .memory_type_index(ty);
        if address {
            info = info.push_next(&mut flags);
        }
        let memory = unsafe { self.d.allocate_memory(&info, None) }.unwrap();
        self.allocations.push((memory, ty));
        self.allocations.len() - 1
    }
    pub fn unbound(&mut self, like: Buffer) {
        self.allocate(1 << self.allocations[like.index].1, true);
    }
    pub fn add(&mut self, size: u64, at: u64, address: bool, share: Option<Buffer>) -> Buffer {
        use vk::BufferUsageFlags as B;
        let usage = if address {
            B::STORAGE_BUFFER | B::SHADER_DEVICE_ADDRESS
        } else {
            B::TRANSFER_DST | B::INDIRECT_BUFFER
        };
        let handle = unsafe {
            self.d.create_buffer(
                &vk::BufferCreateInfo::default().usage(usage).size(size),
                None,
            )
        }
        .unwrap();
        let req = unsafe { self.d.get_buffer_memory_requirements(handle) };
        let offset = at.next_multiple_of(req.alignment);
        assert!(offset > 0 && offset + req.size <= SIZE);
        let index = if let Some(buffer) = share {
            let (memory, ty) = self.allocations[buffer.index];
            assert_ne!(memory, vk::DeviceMemory::null());
            assert_ne!(req.memory_type_bits & (1 << ty), 0);
            let previous = unsafe { self.d.get_buffer_memory_requirements(buffer.handle) };
            // Permit a short alias at the exact base or an independent
            // range after the first binding. No partial overlap is intended.
            assert!(
                buffer.offset + previous.size <= offset
                    || buffer.offset == offset && req.size <= previous.size
            );
            buffer.index
        } else {
            self.allocate(req.memory_type_bits, address)
        };
        let result = Buffer {
            index,
            handle,
            offset,
        };
        self.buffers.push(result);
        result
    }
    pub fn bind(&self) {
        let records: Vec<_> = self
            .buffers
            .iter()
            .map(|b| {
                vk::BindBufferMemoryInfo::default()
                    .buffer(b.handle)
                    .memory(self.allocations[b.index].0)
                    .memory_offset(b.offset)
            })
            .collect();
        unsafe { self.d.bind_buffer_memory2(&records) }.unwrap();
    }
    pub fn destroy(&mut self, buffer: Buffer) {
        let i = self
            .buffers
            .iter()
            .position(|b| b.handle == buffer.handle)
            .unwrap();
        let old = self.buffers.swap_remove(i);
        unsafe {
            self.d.destroy_buffer(old.handle, None);
        }
    }
    pub fn address(&self, b: Buffer, relative: u64) -> u64 {
        let address = unsafe {
            self.d
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.handle))
        };
        assert_ne!(address, 0);
        address.checked_add(relative).unwrap()
    }
    pub fn initial(&self, src: Buffer) -> Vec<Area> {
        let mut data = vec![[GUARD; WORDS]; self.allocations.len()];
        for x in 0..GROUPS * LOCAL {
            data[src.index][src.word(12) + x as usize] = input(x);
        }
        data
    }
    pub fn result(data: &mut [Area], dst: Buffer, [factor, bias]: [u32; 2]) {
        for x in 0..GROUPS * LOCAL {
            let v = input(x).wrapping_mul(factor).wrapping_add(bias);
            assert_ne!(v, GUARD);
            data[dst.index][dst.word(28) + x as usize] = v;
        }
    }
    fn mapped(&self, f: impl Fn(usize, *mut u32)) {
        for (i, &(memory, _)) in self.allocations.iter().enumerate() {
            // SAFETY: host-coherent transfers take place outside both
            // submissions, before submit or after the final fence wait.
            unsafe {
                let p = self
                    .d
                    .map_memory(memory, 0, SIZE, vk::MemoryMapFlags::empty())
                    .unwrap();
                f(i, p.cast());
                self.d.unmap_memory(memory);
            }
        }
    }
    pub fn write(&self, expected: &[Area]) {
        self.mapped(|i, p| unsafe {
            p.copy_from_nonoverlapping(expected[i].as_ptr(), WORDS);
        });
    }
    pub fn verify(&self, expected: &[Area]) {
        // Compare the complete allocation, including gaps outside buffers,
        // guards on both sides of every subrange and the untouched candidates.
        self.mapped(|i, p| {
            for (at, &want) in expected[i].iter().enumerate() {
                let got = unsafe { p.add(at).read() };
                assert_eq!(got, want, "allocation {i} word {at}");
            }
        });
    }
}
impl Drop for Memory<'_> {
    fn drop(&mut self) {
        unsafe {
            for b in self.buffers.drain(..) {
                self.d.destroy_buffer(b.handle, None);
            }
            for (m, _) in self.allocations.drain(..) {
                self.d.free_memory(m, None);
            }
        }
    }
}
