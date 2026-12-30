//! V7 draw.thread_storage points at a 32-byte Local Storage descriptor.
//! Keep its writable backing in a page-aligned tail of the private geometry
//! BO, beyond all draw, stream, texture and uniform data. Both JM slots
//! already retain that BO through retirement, including split tile jobs.
use super::{Chain, GEOMETRY_BYTES, Mapping, Packet, Plan, invalid, io, triangle};
use crate::{Buffer, Device, DeviceInfo, MemoryKind, triangle::ptr};
use g31_bifrost::Scratch;
use g31_execution::Address;
use std::sync::Mutex;

/// Smallest per-thread fragment TLS stride. On Mali-G31 a 256 B stride
/// made spill-heavy strips 30-45% slower than a 512 B stride, while a
/// 1024 B stride was again slower; the cost is 256 B more per thread slot.
pub(super) const MIN_FRAGMENT_STRIDE: u32 = 512;

/// Largest per-batch TLS region served by the shared context TLS ring.
/// Larger allocations fall back to the geometry BO tail.
pub(super) const MAX_RING_SLOT_BYTES: u32 = 256 * 1024;

/// Maximum byte size of the lazy per-context fragment TLS ring BO.
pub(super) const RING_MAX_BYTES: u32 = 8 << 20;

/// Number of rotating slots in the fragment TLS ring (30 × 256 KiB = 7.5 MiB).
/// Spreading successive spilling batches across 30 regions avoids getting
/// pinned to a slow DRAM/L2 placement on Mali-G31 without bloating every
/// geometry BO in `FastCache`.
pub(super) const RING_SLOTS: u32 = 30;

pub(super) struct Ring {
    bos: Vec<Buffer>,
    slot_bytes: u32,
    slots: u32,
    next: u32,
}

impl Ring {
    /// Lazily grow a per-context ring of dedicated private fragment TLS BOs
    /// (one `tls_bytes` BO per slot, up to `RING_SLOTS` / `RING_MAX_BYTES`)
    /// and return `(bo, 0)` for the next rotating slot. Returns `None` if
    /// `tls_bytes` exceeds the ring limit, belongs to another device, or the
    /// initial allocation fails — callers then fall back to the geometry tail.
    pub(super) fn acquire(
        cell: &Mutex<Option<Self>>,
        device: &Device,
        tls_bytes: u32,
    ) -> Option<(Buffer, u32)> {
        Self::acquire_with(cell, device, tls_bytes, |bytes| {
            device.allocate(bytes, MemoryKind::Data)
        })
    }

    pub(super) fn acquire_with(
        cell: &Mutex<Option<Self>>,
        device: &Device,
        tls_bytes: u32,
        allocate: impl FnOnce(u32) -> io::Result<Buffer>,
    ) -> Option<(Buffer, u32)> {
        if tls_bytes == 0
            || tls_bytes > MAX_RING_SLOT_BYTES
            || !tls_bytes.is_multiple_of(4096)
            || device.is_lost()
        {
            return None;
        }
        let slots = (RING_MAX_BYTES / tls_bytes).min(RING_SLOTS);
        if slots < 2 {
            return None;
        }
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ring) = guard.as_mut() {
            if let Some(first) = ring.bos.first()
                && first.file_id() != device.id()
            {
                return None;
            }
            if ring.slot_bytes == tls_bytes && ring.slots == slots {
                if (ring.bos.len() as u32) < ring.slots {
                    if let Ok(bo) = allocate(tls_bytes)
                        && !bo.is_imported()
                        && bo.file_id() == device.id()
                        && bo.size() >= u64::from(tls_bytes)
                    {
                        let out = bo.clone();
                        ring.bos.push(bo);
                        return Some((out, 0));
                    }
                    if ring.bos.is_empty() {
                        return None;
                    }
                }
                let idx = (ring.next as usize) % ring.bos.len();
                ring.next = ring.next.wrapping_add(1);
                return Some((ring.bos[idx].clone(), 0));
            }
        }
        let bo = allocate(tls_bytes).ok()?;
        if bo.is_imported() || bo.file_id() != device.id() || bo.size() < u64::from(tls_bytes) {
            return None;
        }
        let out = bo.clone();
        let mut bos = Vec::with_capacity(slots as usize);
        bos.push(bo);
        *guard = Some(Self {
            bos,
            slot_bytes: tls_bytes,
            slots,
            next: 0,
        });
        Some((out, 0))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    scratch: Scratch,
    offset: u32,
    size: u32,
    descriptor: usize,
}

impl Layout {
    pub(super) fn new(
        info: &DeviceInfo,
        per_thread: u32,
        used: usize,
        mrt: bool,
    ) -> io::Result<Self> {
        let threads = u32::try_from(if info.thread_tls_alloc == 0 {
            info.max_threads
        } else {
            info.thread_tls_alloc
        })
        .map_err(io::Error::other)?;
        let per_thread = per_thread.max(MIN_FRAGMENT_STRIDE);
        let scratch = Scratch::plan(info.shader_present, threads, per_thread, None)
            .map_err(io::Error::other)?;
        let offset = u32::try_from(used)
            .ok()
            .and_then(|n| n.checked_next_multiple_of(4096))
            .ok_or_else(|| invalid("fragment TLS alignment overflow"))?;
        let size = offset
            .checked_add(scratch.sizes()[0])
            .ok_or_else(|| invalid("fragment TLS allocation overflow"))?;
        let descriptor = if mrt {
            triangle::MRT_TLS
        } else {
            triangle::TLS
        };
        Ok(Self {
            scratch,
            offset,
            size,
            descriptor,
        })
    }

    pub(super) fn allocation(self) -> u32 {
        self.size
    }

    pub(super) fn tls_bytes(self) -> u32 {
        self.scratch.sizes()[0]
    }

    fn base(self, geometry: Mapping) -> io::Result<u64> {
        if geometry.size < u64::from(self.size) || geometry.bda {
            return Err(invalid("short or non-private fragment TLS mapping"));
        }
        geometry
            .gpu_va
            .checked_add(u64::from(self.offset))
            .ok_or_else(|| invalid("fragment TLS address overflow"))
    }

    fn descriptor(self, geometry: Mapping) -> io::Result<[u8; 32]> {
        self.scratch
            .encode(self.base(geometry)?, 0)
            .map_err(io::Error::other)
    }

    pub(super) fn encode_direct(
        self,
        geometry: Mapping,
        external: Option<(Mapping, u32)>,
    ) -> io::Result<(usize, [u8; 32])> {
        let encoded = match external {
            Some((backing, offset)) => {
                if backing.bda
                    || u64::from(offset)
                        .checked_add(u64::from(self.tls_bytes()))
                        .is_none_or(|end| end > backing.size)
                {
                    return Err(invalid(
                        "short or non-private external fragment TLS mapping",
                    ));
                }
                let base = backing
                    .gpu_va
                    .checked_add(u64::from(offset))
                    .ok_or_else(|| invalid("external fragment TLS address overflow"))?;
                self.scratch.encode(base, 0).map_err(io::Error::other)?
            }
            None => self.descriptor(geometry)?,
        };
        Ok((self.descriptor, encoded))
    }
}

impl Plan<'_> {
    pub(super) fn prepare_tls(&mut self, info: &DeviceInfo) -> io::Result<()> {
        // As in panfrost_batch_adjust_stack_size, use one stride for the whole
        // job. Different thread strides would alias simultaneous invocations.
        let per_thread = self
            .code_programs
            .iter()
            .map(|p| p.fragment_config().tls_per_thread)
            .max()
            .unwrap_or(0);
        if per_thread == 0 {
            return Ok(());
        }
        let base = match self.packed {
            Some(lists) => lists.validate(self.draws.len())?,
            None => self.draws.len() * GEOMETRY_BYTES,
        };
        let used = base
            .checked_add(self.aux_bytes(base))
            .ok_or_else(|| invalid("fragment TLS geometry overflow"))?;
        self.tls = Some(Layout::new(info, per_thread, used, self.mrt.is_some())?);
        Ok(())
    }

    pub(super) fn bind_tls(&self, packet: &mut Packet, geometry: Mapping) -> io::Result<()> {
        let Some(layout) = self.tls else {
            return Ok(());
        };
        if packet.draws.len() != self.draws.len()
            || packet.aux_base < packet.draws.len() * GEOMETRY_BYTES
            || packet
                .aux_base
                .checked_add(packet.aux.len())
                .is_none_or(|end| end > layout.offset as usize)
        {
            return Err(invalid("fragment TLS overlaps draw data"));
        }
        let encoded = layout.descriptor(geometry)?;
        self.write_tls_descriptors(packet, geometry, layout, &encoded)
    }

    /// Bind fragment TLS descriptors to a slot in a dedicated private ring BO
    /// instead of the geometry BO tail. The caller must pin `backing` on the
    /// fragment job (`fs_buffers` / `fs_handles`).
    pub(super) fn bind_tls_external(
        &self,
        packet: &mut Packet,
        geometry: Mapping,
        backing: Mapping,
        offset: u32,
    ) -> io::Result<()> {
        let Some(layout) = self.tls else {
            return Ok(());
        };
        if packet.draws.len() != self.draws.len()
            || packet.aux_base < packet.draws.len() * GEOMETRY_BYTES
        {
            return Err(invalid("fragment TLS draw layout mismatch"));
        }
        if backing.bda
            || u64::from(offset)
                .checked_add(u64::from(layout.tls_bytes()))
                .is_none_or(|end| end > backing.size)
        {
            return Err(invalid(
                "short or non-private external fragment TLS mapping",
            ));
        }
        let base = backing
            .gpu_va
            .checked_add(u64::from(offset))
            .ok_or_else(|| invalid("external fragment TLS address overflow"))?;
        let encoded = layout.scratch.encode(base, 0).map_err(io::Error::other)?;
        self.write_tls_descriptors(packet, geometry, layout, &encoded)
    }

    fn write_tls_descriptors(
        &self,
        packet: &mut Packet,
        geometry: Mapping,
        layout: Layout,
        encoded: &[u8; 32],
    ) -> io::Result<()> {
        let mut empty = [0u8; 32];
        empty[4] = 31;
        let at = layout.descriptor;
        for (i, (draw, bytes)) in self.draws.iter().zip(&mut packet.draws).enumerate() {
            if draw.program.fragment_config().tls_per_thread == 0 {
                continue;
            }
            let expected = geometry
                .gpu_va
                .checked_add((i * GEOMETRY_BYTES + at) as u64)
                .ok_or_else(|| invalid("fragment TLS descriptor address overflow"))?;
            // Both regular v7 DRAW records use word 28. A spill draw never
            // uses a relocated indexed-vertex or shared-template descriptor.
            if ptr(bytes, 176) != expected
                || ptr(bytes, 432) != expected
                || bytes[at..at + 32] != empty
            {
                return Err(invalid("invalid fragment TLS descriptor placement"));
            }
            bytes[at..at + 32].copy_from_slice(encoded);
        }
        Ok(())
    }

    pub(super) fn tls_for(
        &self,
        i: usize,
        geometry: Mapping,
    ) -> io::Result<Option<(Scratch, u64)>> {
        if self.draws[i].program.fragment_config().tls_per_thread == 0 {
            return Ok(None);
        }
        let layout = self
            .tls
            .ok_or_else(|| invalid("missing fragment TLS allocation"))?;
        Ok(Some((layout.scratch, layout.base(geometry)?)))
    }

    pub(super) fn reference_tls(
        &self,
        image: &Packet,
        geometry: Mapping,
        vertex: &mut Chain,
        fragment: &mut Chain,
    ) -> io::Result<()> {
        for (i, bytes) in image.draws.iter().enumerate() {
            let Some((scratch, base)) = self.tls_for(i, geometry)? else {
                continue;
            };
            let at = if self.mrt.is_some() {
                triangle::MRT_TLS
            } else {
                triangle::TLS
            };
            if bytes[at..at + 32] != scratch.encode(base, 0).map_err(io::Error::other)? {
                return Err(invalid("stale fragment TLS descriptor"));
            }
            let descriptor = Address::new(geometry.bo(), (i * GEOMETRY_BYTES + at) as u64, 32);
            let backing = Address::new(
                geometry.bo(),
                base - geometry.gpu_va,
                scratch.sizes()[0].into(),
            );
            vertex.reference(descriptor, backing, ptr(bytes, at + 8));
            fragment.reference(descriptor, backing, ptr(bytes, at + 8));
        }
        Ok(())
    }
}
