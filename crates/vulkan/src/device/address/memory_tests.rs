//! Use the normal allocation, binding and address PFNs on a private host
//! fixture. No shader is submitted. Every non-null handle belongs to a live
//! fixture, including the deliberate cross-device rejection cases.
use super::{Flags, Usage, tests::fixture};
use ash::vk;
use std::ptr;

const ADDRESS: Usage = Usage::SHADER_DEVICE_ADDRESS;
const VA: Flags = Flags::DEVICE_ADDRESS;

struct Host {
    api: ash::Device,
    buffers: Vec<vk::Buffer>,
    memory: Vec<vk::DeviceMemory>,
}

impl Host {
    fn new(enabled: bool) -> Self {
        Self {
            api: fixture(enabled),
            buffers: vec![],
            memory: vec![],
        }
    }
    fn create(&mut self, info: &vk::BufferCreateInfo<'_>) -> Result<vk::Buffer, vk::Result> {
        // SAFETY: the input and extension structs live through creation.
        let buffer = unsafe { self.api.create_buffer(info, None)? };
        self.buffers.push(buffer);
        Ok(buffer)
    }
    fn buffer(&mut self, bytes: u64, usage: Usage) -> vk::Buffer {
        self.create(&vk::BufferCreateInfo::default().size(bytes).usage(usage))
            .unwrap()
    }
    fn allocate(
        &mut self,
        info: &vk::MemoryAllocateInfo<'_>,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        // SAFETY: the caller owns all pNext storage during this call.
        let memory = unsafe { self.api.allocate_memory(info, None)? };
        self.memory.push(memory);
        Ok(memory)
    }
    fn memory(&mut self, bytes: u64, flags: Flags) -> vk::DeviceMemory {
        let mut extra = vk::MemoryAllocateFlagsInfo::default().flags(flags);
        self.allocate(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(bytes)
                .push_next(&mut extra),
        )
        .unwrap()
    }
    fn address(&self, buffer: vk::Buffer) -> u64 {
        // SAFETY: negative keys are null or belong to another live fixture.
        unsafe {
            self.api
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: all operations are synchronous and no memory remains mapped.
        unsafe {
            for buffer in self.buffers.drain(..) {
                self.api.destroy_buffer(buffer, None);
            }
            for memory in self.memory.drain(..) {
                self.api.free_memory(memory, None);
            }
            self.api.destroy_device(None);
        }
    }
}

#[test]
fn allocation_flags_single_device_mask_and_capture_replay() {
    let mut h = Host::new(true);
    let base = vk::MemoryAllocateInfo::default().allocation_size(4096);
    for (flags, mask) in [
        (VA | Flags::DEVICE_MASK, 0),
        (VA | Flags::DEVICE_MASK, 2),
        (VA | Flags::DEVICE_ADDRESS_CAPTURE_REPLAY, 0),
        (Flags::DEVICE_ADDRESS_CAPTURE_REPLAY, 0),
        (Flags::from_raw(1 << 31), 0),
    ] {
        let mut extra = vk::MemoryAllocateFlagsInfo::default()
            .flags(flags)
            .device_mask(mask);
        assert!(h.allocate(&base.push_next(&mut extra)).is_err());
    }
    let mut first = vk::MemoryAllocateFlagsInfo::default().flags(VA);
    let mut second = vk::MemoryAllocateFlagsInfo::default()
        .flags(Flags::DEVICE_MASK)
        .device_mask(1);
    assert!(
        h.allocate(&base.push_next(&mut first).push_next(&mut second))
            .is_err()
    );

    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(VA);
    let mut capture =
        vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(0x1000_0000);
    assert!(
        h.allocate(&base.push_next(&mut flags).push_next(&mut capture))
            .is_err()
    );
    let buffer_info = vk::BufferCreateInfo::default().size(32).usage(ADDRESS);
    let mut next =
        vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(0x1000_0000);
    assert!(h.create(&buffer_info.push_next(&mut next)).is_err());
    assert!(
        h.create(&buffer_info.flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY))
            .is_err()
    );

    for size in [0, 65537, u64::MAX] {
        let mut f = vk::MemoryAllocateFlagsInfo::default().flags(VA);
        assert!(
            h.allocate(&base.allocation_size(size).push_next(&mut f))
                .is_err()
        );
    }
    assert!(h.create(&buffer_info.size(65537)).is_err());
    let mut valid = vk::MemoryAllocateFlagsInfo::default()
        .flags(VA | Flags::DEVICE_MASK)
        .device_mask(1);
    let m = h.allocate(&base.push_next(&mut valid)).unwrap();
    let b = h.buffer(32, ADDRESS);
    unsafe {
        h.api.bind_buffer_memory(b, m, 0).unwrap();
    }
    assert_ne!(h.address(b), 0);
}

#[test]
fn feature_usage_and_allocation_capability_are_separate() {
    let mut no = Host::new(false);
    let mut flag = vk::MemoryAllocateFlagsInfo::default().flags(VA);
    assert!(
        no.allocate(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(256)
                .push_next(&mut flag)
        )
        .is_err()
    );
    assert!(
        no.create(
            &vk::BufferCreateInfo::default()
                .size(16)
                .usage(ADDRESS | Usage::TRANSFER_SRC)
        )
        .is_err()
    );
    let ordinary = no.buffer(16, Usage::TRANSFER_SRC);
    let normal = no.memory(64, Flags::empty());
    unsafe {
        no.api.bind_buffer_memory(ordinary, normal, 4).unwrap();
    }
    assert_eq!(no.address(ordinary), 0);

    let mut d = Host::new(true);
    let addressable = d.buffer(16, ADDRESS | Usage::STORAGE_BUFFER);
    let other = d.buffer(16, Usage::STORAGE_BUFFER);
    let no_flags = d
        .allocate(&vk::MemoryAllocateInfo::default().allocation_size(256))
        .unwrap();
    let with_flags = d.memory(256, VA);
    assert_eq!(d.address(addressable), 0);
    unsafe {
        assert!(d.api.bind_buffer_memory(addressable, no_flags, 0).is_err());
        d.api.bind_buffer_memory(other, with_flags, 64).unwrap();
        d.api
            .bind_buffer_memory(addressable, with_flags, 16)
            .unwrap();
    }
    assert_ne!(d.address(addressable), 0);
    assert_eq!(d.address(other), 0);
    assert_eq!(no.address(addressable), 0);
}

#[test]
fn even_unqueried_allocations_count_until_released_on_their_own_device() {
    let mut h = Host::new(true);
    let mut second = Host::new(true);
    for _ in 0..super::LIMIT {
        h.memory(4, VA);
    }
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(VA);
    let next = vk::MemoryAllocateInfo::default()
        .allocation_size(4)
        .push_next(&mut flags);
    assert_eq!(h.allocate(&next), Err(vk::Result::ERROR_TOO_MANY_OBJECTS));
    let other = second.allocate(&next).unwrap();
    let live = second.buffer(4, ADDRESS);
    // SAFETY: the rejected request allocated no handle. Retire one unbound
    // allocation while the independent device keeps its own live range.
    unsafe {
        second.api.bind_buffer_memory(live, other, 0).unwrap();
        h.api.free_memory(h.memory.pop().unwrap(), None);
    }
    let restored = h.allocate(&next).unwrap();
    let buffer = h.buffer(4, ADDRESS);
    unsafe { h.api.bind_buffer_memory(buffer, restored, 0).unwrap() };
    assert_ne!(h.address(buffer), 0);
    assert_ne!(second.address(live), 0);
    assert_eq!(h.allocate(&next), Err(vk::Result::ERROR_TOO_MANY_OBJECTS));
}

#[test]
fn aliases_report_exact_byte_offsets_while_mapped_and_stop_after_free() {
    let mut h = Host::new(true);
    let base = h.buffer(4, ADDRESS);
    let at = h.buffer(64, ADDRESS | Usage::TRANSFER_DST);
    let alias = h.buffer(16, ADDRESS);
    let tail = h.buffer(4, ADDRESS);
    let mem = h.memory(65536, VA);
    // SAFETY: all resources belong to this device. A free retires the
    // allocation while the remaining buffer handles keep valid identities.
    unsafe {
        h.api.bind_buffer_memory(base, mem, 0).unwrap();
        h.api.bind_buffer_memory(at, mem, 12).unwrap();
        h.api.bind_buffer_memory(alias, mem, 12).unwrap();
        h.api.bind_buffer_memory(tail, mem, 65532).unwrap();
        let start = h.address(base);
        assert_ne!(start, 0);
        assert!(start.is_multiple_of(256));
        assert_eq!(h.address(at), start + 12);
        assert_eq!(h.address(alias), start + 12);
        assert_eq!(h.address(tail), start + 65532);
        let host = h
            .api
            .map_memory(mem, 12, 64, vk::MemoryMapFlags::empty())
            .unwrap();
        assert!(!host.is_null());
        assert_eq!(h.address(at), start + 12);
        h.api.unmap_memory(mem);
        assert!(h.api.bind_buffer_memory(at, mem, 24).is_err());
        assert_eq!(h.address(at), start + 12);
        h.api.free_memory(h.memory.pop().unwrap(), None);
        for b in [base, at, alias, tail] {
            assert_eq!(h.address(b), 0);
        }
    }
}

fn bind(
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: u64,
) -> vk::BindBufferMemoryInfo<'static> {
    vk::BindBufferMemoryInfo::default()
        .buffer(buffer)
        .memory(memory)
        .memory_offset(offset)
}

#[test]
fn multi_bind_preflights_all_entries_before_publishing_any_address() {
    let mut a = Host::new(true);
    let mut b = Host::new(true);
    let x = a.buffer(64, ADDRESS);
    let y = a.buffer(64, ADDRESS);
    let z = b.buffer(64, ADDRESS);
    let valid = a.memory(256, VA);
    let regular = a.memory(256, Flags::empty());
    let foreign = b.memory(256, VA);
    let first = bind(x, valid, 32);
    // SAFETY: exercise malformed batches solely on live host objects. No
    // successful first binding may be visible after a rejected second one.
    unsafe {
        for bad in [
            bind(y, valid, 194),
            bind(y, valid, 196),
            bind(y, valid, u64::MAX - 3),
            bind(y, regular, 0),
            bind(y, foreign, 0),
            bind(z, foreign, 0),
            bind(x, valid, 128),
        ] {
            assert!(a.api.bind_buffer_memory2(&[first, bad]).is_err());
            assert_eq!((a.address(x), a.address(y), b.address(z)), (0, 0, 0));
        }
        a.api
            .bind_buffer_memory2(&[first, bind(y, valid, 192)])
            .unwrap();
        assert_ne!(a.address(x), 0);
        assert_eq!(a.address(y), a.address(x) + 160);
        b.api.bind_buffer_memory(z, foreign, 0).unwrap();
        assert_ne!(b.address(z), 0);
        assert_eq!((a.address(z), b.address(x)), (0, 0));
        assert_eq!(a.address(vk::Buffer::null()), 0);
        let mut query = vk::BufferDeviceAddressInfo::default().buffer(x);
        let unsupported = vk::MemoryAllocateFlagsInfo::default();
        query.p_next = ptr::from_ref(&unsupported).cast();
        assert_eq!(a.api.get_buffer_device_address(&query), 0);
        query.p_next = ptr::null();
        query.s_type = vk::StructureType::BUFFER_CREATE_INFO;
        assert_eq!(a.api.get_buffer_device_address(&query), 0);
        assert_eq!(
            (a.api.fp_v1_2().get_buffer_device_address)(a.api.handle(), ptr::null()),
            0
        );
    }
    drop(b);
    assert_eq!(a.address(y), a.address(x) + 160);
}

#[test]
fn equal_virtual_addresses_do_not_authorize_a_foreign_map_or_unmap() {
    let mut a = Host::new(true);
    let mut b = Host::new(true);
    let ma = a.memory(128, VA);
    let mb = b.memory(128, VA);
    let x = a.buffer(128, ADDRESS);
    let y = b.buffer(128, ADDRESS);
    let range = |memory| {
        vk::MappedMemoryRange::default()
            .memory(memory)
            .size(vk::WHOLE_SIZE)
    };
    let flags = vk::MemoryMapFlags::empty();
    // SAFETY: both logical devices own their own live allocation, and each
    // fixture hands out a distinct byte store despite overlapping GPU VAs.
    unsafe {
        a.api.bind_buffer_memory(x, ma, 0).unwrap();
        b.api.bind_buffer_memory(y, mb, 0).unwrap();
        assert_ne!(a.address(x), 0);
        assert_eq!(a.address(x), b.address(y));
        assert_eq!(a.address(y), 0);
        assert_eq!(b.address(x), 0);
        assert!(b.api.map_memory(ma, 0, 128, flags).is_err());
        let pa = a.api.map_memory(ma, 0, 128, flags).unwrap().cast::<u8>();
        let pb = b.api.map_memory(mb, 0, 128, flags).unwrap().cast::<u8>();
        pa.write(41);
        pb.write(73);
        a.api.flush_mapped_memory_ranges(&[range(ma)]).unwrap();
        b.api.invalidate_mapped_memory_ranges(&[range(mb)]).unwrap();
        for ranges in [&[range(ma)][..], &[range(mb), range(ma)]] {
            assert!(b.api.flush_mapped_memory_ranges(ranges).is_err());
            assert!(b.api.invalidate_mapped_memory_ranges(ranges).is_err());
        }
        b.api.unmap_memory(ma);
        assert!(a.api.map_memory(ma, 0, 128, flags).is_err());
        a.api.invalidate_mapped_memory_ranges(&[range(ma)]).unwrap();
        assert_eq!((pa.read(), pb.read()), (41, 73));
        a.api.unmap_memory(ma);
        b.api.unmap_memory(mb);
        assert!(a.api.flush_mapped_memory_ranges(&[range(ma)]).is_err());
    }
}
