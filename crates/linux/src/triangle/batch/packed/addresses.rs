//! Exact subranges within the private geometry BO. Reconstruct every span
//! from the linked interface and draw order, not from the encoded pointers.
use super::*;
use g31_execution::Address;
mod native;

#[derive(Clone, Copy)]
pub(in crate::triangle) struct Streams {
    pub(in crate::triangle) vertices: usize,
    pub(in crate::triangle) input: Address,
    pub(in crate::triangle) native: Option<native::Fetch>,
    pub(in crate::triangle) positions: Address,
    varyings: usize,
}

impl Block {
    pub(in crate::triangle) fn streams(
        self,
        record: &Record<'_>,
        geom: Mapping,
        next: &mut usize,
    ) -> io::Result<Streams> {
        let p = record
            .program
            .ok_or_else(|| invalid("missing packed shader"))?;
        if !compatible(p)
            || Inputs::for_program(p) != Some(self.inputs)
            || self.inputs.streams() != p.interpolator_count()
            || record.vertices != 3
            || record.programmable
            || record.texture.is_some() != p.needs_sampled_image()
            || record.counter.is_some()
            || record.fetch.is_some()
            || record.polygon.is_some()
            || record.indirect.is_some()
            || record.blends.iter().any(Option::is_some)
            || *next != self.start
            || !self.start.is_multiple_of(64)
        {
            return Err(invalid("invalid packed draw or overlapping storage"));
        }
        if let Some(layout) = self.native {
            return self.indexed(layout, geom, next);
        }
        let layout = self.layout()?;
        let length = 16 * self.vertices;
        let attributes = if p.is_general() {
            p.general_attributes().len()
        } else if p.four_attributes().is_some() {
            4
        } else if p.position_components() == 2 {
            1
        } else {
            1 + usize::from(p.uv_attribute().is_some()) + usize::from(p.color_attribute().is_some())
        };
        let input_bytes = length * attributes;
        let position = self
            .start
            .checked_add(input_bytes.next_multiple_of(64))
            .ok_or_else(|| invalid("packed input overflow"))?;
        let end = position
            .checked_add((1 + p.interpolator_count()) * length.next_multiple_of(64))
            .filter(|end| *end <= LIMIT && *end as u64 <= geom.size)
            .ok_or_else(|| invalid("truncated packed geometry"))?;
        if end - self.start != layout.bytes() {
            return Err(invalid("packed draw layout mismatch"));
        }
        *next = end;
        Ok(Streams {
            vertices: self.vertices,
            native: None,
            input: Address::new(geom.bo(), self.start as u64, input_bytes as u64),
            positions: Address::new(geom.bo(), position as u64, length as u64),
            varyings: p.interpolator_count(),
        })
    }
}
impl Streams {
    pub(in crate::triangle) fn varying(self, index: usize) -> io::Result<Address> {
        if index >= self.varyings {
            return Err(invalid("packed varying index out of bounds"));
        }
        let p = self.positions;
        Ok(Address::new(
            p.bo,
            p.offset + (1 + index as u64) * p.bytes.next_multiple_of(64),
            p.bytes,
        ))
    }

    // Keep Chain::primitive_stream restricted to the original single primitive.
    // Larger lists must point to their canonical slot after ALL job headers.
    pub(in crate::triangle) fn reference(
        self,
        chain: &mut Chain,
        table: Address,
        data: Address,
        stride: u32,
        words: [u64; 2],
    ) -> io::Result<()> {
        if table.bo != data.bo
            || table.bo != self.input.bo
            || table.bytes < 32
            || !table.offset.is_multiple_of(16)
            || !table.bytes.is_multiple_of(16)
            || table
                .offset
                .checked_add(table.bytes)
                .is_none_or(|end| end > self.input.offset)
            || !data.offset.is_multiple_of(64)
            || !matches!(stride, 16 | 32 | 48 | 64)
            || data.bytes != self.vertices as u64 * u64::from(stride)
            || words[0] & 63 != 1
            || words[1] != (data.bytes << 32) | u64::from(stride)
        {
            return Err(invalid("invalid packed stream descriptor"));
        }
        chain.reference(table, data, words[0] & !63);
        Ok(())
    }
}
