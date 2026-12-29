//! Offline single-target diagnostic. Use the regular v7 batch encoder and
//! both address proofs. No device, backing storage or queue is involved.
use super::*;

const BASE: Addresses = Addresses {
    geometry: 0x0200_0000,
    fragment: 0x0300_0000,
    code: 0x0400_0000,
    heap: 0x0500_0000,
    target: 0x0600_0000,
};

/// Host-only preflight for untextured XY triangle lists. Synthetic
/// addresses are private to the diagnostic and cannot be submitted.
pub struct HostBatch<'a> {
    plan: Plan<'a>,
    packet: Packet,
}

impl<'a> HostBatch<'a> {
    pub fn encode(draws: &'a [BatchDraw<'a>], states: &[RasterState]) -> io::Result<Self> {
        if states.len() != draws.len() {
            return Err(invalid("missing host draw state"));
        }
        let mut plan = Plan::new(draws)?;
        for (draw, state) in draws.iter().zip(states) {
            let p = draw.program;
            if p.position_components() != 2
                || p.needs_sampled_image()
                || p.four_attributes().is_some()
                || state.primitive != crate::Primitive::Triangles
            {
                return Err(invalid("expected untextured XY triangles"));
            }
            state
                .validate_raster(draw.triangle.size, false)
                .map_err(io::Error::other)?;
            vertex_bindings(p, state)?;
        }
        plan.states.copy_from_slice(states);
        plan.link_blends()?;
        // The graph check decodes the linked code. Release builds copy it
        // straight into the buffer of a submission, and there is none here.
        plan.materialize_code()?;
        let packet = plan.encode(BASE, 0x809)?;
        Ok(Self { plan, packet })
    }

    /// Inspect the encoded draw images after timing.
    pub fn geometry(&self) -> &[[u8; GEOMETRY_BYTES]] {
        &self.packet.draws
    }

    /// Build the same final graphs checked before a direct submission.
    pub fn check(&self) -> io::Result<()> {
        let addresses = [
            BASE.geometry,
            BASE.fragment,
            BASE.code,
            BASE.heap,
            BASE.target,
        ];
        let bytes = [
            self.packet.draws.len() as u64 * GEOMETRY_BYTES as u64,
            4096,
            self.plan.code.len().max(4096).next_power_of_two() as u64,
            u64::from(self.plan.heap_bytes()?),
            self.plan.output_bytes,
        ];
        let mappings = std::array::from_fn(|i| Mapping {
            file: 1,
            handle: i as u32 + 1,
            generation: i as u64 + 1,
            reservation: i as u64 + 1,
            gpu_va: addresses[i],
            size: bytes[i],
            bda: false,
        });
        let (space, geometry, fragment) = self.plan.graph(&self.packet, mappings)?;
        let vt = space.check(&geometry).map_err(io::Error::other)?;
        let fs = space.check(&fragment).map_err(io::Error::other)?;
        if vt.handles() != [1, 3, 4] || fs.handles() != [1, 2, 3, 4, 5] {
            return Err(invalid("incomplete diagnostic batch references"));
        }
        Ok(())
    }
}
