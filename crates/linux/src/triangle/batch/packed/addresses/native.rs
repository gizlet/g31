//! Independent JM graph edges for compact, zero-based vertex and instance
//! streams. The descriptor table itself is in the per-draw job header.
use super::*;
use crate::triangle::ptr;
use g31_bifrost::triangle::native::{Layout as Native, TABLE};
use g31_execution::Address;

const MASK: u64 = ((1u64 << 56) - 1) & !63;

#[derive(Clone, Copy)]
pub(in crate::triangle) struct Fetch {
    layout: Native,
    instances: Address,
    indices: Address,
}

impl Block {
    pub(super) fn indexed(
        self,
        layout: Native,
        geom: Mapping,
        next: &mut usize,
    ) -> io::Result<Streams> {
        // Recompute offsets and lengths from the immutable row counts.
        let size = self.bytes()?;
        let make =
            |offset: usize, bytes: usize| Address::new(geom.bo(), offset as u64, bytes as u64);
        let after = |a: Address| (a.offset + a.bytes.next_multiple_of(64)) as usize;
        let input = make(self.start, 32 * layout.vertices());
        let instances = make(after(input), 32 * layout.instances());
        let indices = make(after(instances), 2 * layout.indices());
        let vertices = layout.padded_vertices() * layout.instances();
        let positions = make(after(indices), 16 * vertices);
        let varying = make(after(positions), 16 * vertices);
        let end = after(varying);
        if self.start > LIMIT
            || end > LIMIT
            || end as u64 > geom.size
            || end - self.start != size
            || self.start + layout.instance_offset() != after(input)
            || self.start + layout.index_offset() != after(instances)
            || self.start + layout.position_offset() != after(indices)
            || self.start + layout.varying_offset() != after(positions)
        {
            return Err(invalid("overlapping or truncated indexed arena"));
        }
        *next = end;
        Ok(Streams {
            input,
            positions,
            vertices,
            varyings: 1,
            native: Some(Fetch {
                layout,
                instances,
                indices,
            }),
        })
    }
}

impl Fetch {
    pub(in crate::triangle) fn table(self, job: Address) -> Address {
        Address::new(job.bo, job.offset + TABLE as u64, 80)
    }

    /// Validate launch counts and both instance strides independently of
    /// the patched template. Neither the padding nor the element count
    /// contributes to the vertex invocation count.
    pub(in crate::triangle) fn launch(
        self,
        g: &[u8; GEOMETRY_BYTES],
        program: &Program,
    ) -> io::Result<()> {
        let n = self.layout.vertices() as u32;
        let count = self.layout.instances() as u32;
        let shift = if count == 1 {
            32
        } else {
            u32::BITS - (n - 1).leading_zeros()
        };
        let groups = u64::from(n - 1) | (u64::from(count - 1) << shift);
        let word = |at: usize| u32::from_le_bytes(g[at..at + 4].try_into().unwrap());
        let stride = if count == 1 {
            1
        } else {
            self.layout.padded_vertices()
        };
        let decoded = (2 * usize::from(g[66] >> 5) + 1) << (g[66] & 31);
        if groups > u64::from(u32::MAX)
            || u64::from(word(32)) != groups
            || word(36) != (2 << 28 | shift << 22)
            || ptr(g, 224) != ptr(g, 32)
            || word(244) as usize + 1 != self.layout.indices()
            || word(232) & !(1 << 15) != (8 | 2 << 8 | 3 << 16 | 6 << 26)
            || word(64) & !0x00ff0000 != 3
            || g[66] != g[322]
            || decoded != stride
            || ptr(g, 236) != 0
            || ptr(g, 68) != 0
            || ptr(g, 324) != 0
            || word(40) != 5 << 26
            || word(456) != 0
            || word(460) != 0x0002_0004
        {
            return Err(invalid(
                "invalid indexed invocation, format or instance stride",
            ));
        }
        // Indexed VS reads r61/r62 for vertex and instance addressing.
        // Single-sample FS needs only coverage. Neither stage can issue
        // a secondary shader or read past its private 256-byte push bank.
        let vs = program.vertex_push_pairs();
        let fs = program.fragment_push_pairs();
        if !(3..=32).contains(&vs)
            || fs > 32
            || word(496) != (3 << 13) | (vs << 15)
            || word(560) != (1 << 7) | (fs << 15)
            || g[500..512] != [0; 12]
            || g[564..576] != [0; 12]
        {
            return Err(invalid("invalid indexed shader preload"));
        }
        // Both stages use push data exclusively. The VS has no position
        // input pointer, sampler tables, viewport or occlusion buffer.
        if !matches!(word(464), 0 | 0x2000)
            || word(528) & 0xff != 0
            || g[80..112] != [0; 32]
            || g[160..176] != [0; 16]
            || ptr(g, 344) != 0
        {
            return Err(invalid("invalid indexed shader properties or bindings"));
        }
        // Restore only the verified instance stride bits for the generic
        // query decoder. Keep every counter and draw flag under validation.
        let mut draw = *g;
        draw[66] = 0;
        draw[322] = 0;
        g31_bifrost::occlusion::validate(&draw, None).map_err(io::Error::other)
    }

    pub(in crate::triangle) fn bind(
        self,
        chain: &mut Chain,
        vertex: Address,
        tiler: Address,
        input: Address,
        g: &[u8; GEOMETRY_BYTES],
    ) -> io::Result<()> {
        let table = self.table(vertex);
        let attr = triangle::EXTENDED_INPUT;
        for i in 0..4 {
            let entry =
                (191u64 << 22) | (1 << 9) | ((i & 2) as u64) | (((i & 1) as u64 * 16) << 32);
            if ptr(g, attr + 8 * i) != entry {
                return Err(invalid("incorrect indexed attribute lane"));
            }
        }
        if g[TABLE + 16..TABLE + 32] != [0; 16] || g[TABLE + 64..TABLE + 80] != [0; 16] {
            return Err(invalid("nonzero indexed descriptor padding"));
        }
        let v = ptr(g, TABLE);
        let inst = ptr(g, TABLE + 32);
        let multi = self.layout.instances() > 1;
        let stride = self.layout.padded_vertices();
        let kind = if !multi {
            1
        } else if stride.is_power_of_two() {
            2
        } else {
            4
        };
        if (v & 63) != if multi { 3 } else { 1 }
            || (v >> 56) != u64::from(g[66])
            || inst & 63 != kind
            || ptr(g, TABLE + 8) != (input.bytes << 32) | 32
            || ptr(g, TABLE + 40) != (self.instances.bytes << 32) | if multi { 32 } else { 0 }
        {
            return Err(invalid("indexed attribute descriptor mismatch"));
        }
        let re = inst >> 56;
        let continuation = &g[TABLE + 48..TABLE + 64];
        if kind == 4 {
            let r = stride.ilog2();
            let d = stride as u64;
            let unit = 1u64 << (32 + r);
            let rounded = (unit + d / 2) / d;
            let e = u64::from(rounded * d < unit);
            if re != u64::from(r) | (e << 5)
                || ptr(continuation, 0) != ((rounded - (1 << 31)) << 32) | 32
                || ptr(continuation, 8) != 1u64 << 32
            {
                return Err(invalid("incorrect NPOT instance divisor"));
            }
        } else if continuation != [0; 16]
            || re
                != if multi {
                    u64::from(stride.trailing_zeros())
                } else {
                    0
                }
        {
            return Err(invalid("invalid single or POT instance divisor"));
        }
        chain.reference(table, input, v & MASK);
        chain.reference(table, self.instances, inst & MASK);
        chain.reference(tiler, self.indices, ptr(g, 248));
        Ok(())
    }
}
