//! V7 draw.thread_storage points at a 32-byte Local Storage descriptor.
//! Keep its writable backing in a page-aligned tail of the private geometry
//! BO, beyond all draw, stream, texture and uniform data. Both JM slots
//! already retain that BO through retirement, including split tile jobs.
use super::{Chain, GEOMETRY_BYTES, Mapping, Packet, Plan, invalid, io, triangle};
use crate::{DeviceInfo, triangle::ptr};
use g31_bifrost::Scratch;
use g31_execution::Address;

#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    scratch: Scratch,
    offset: u32,
    size: u32,
    descriptor: usize,
}

impl Layout {
    fn new(info: &DeviceInfo, per_thread: u32, used: usize, mrt: bool) -> io::Result<Self> {
        let threads = u32::try_from(if info.thread_tls_alloc == 0 {
            info.max_threads
        } else {
            info.thread_tls_alloc
        })
        .map_err(io::Error::other)?;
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
            bytes[at..at + 32].copy_from_slice(&encoded);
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
