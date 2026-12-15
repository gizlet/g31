//! Scan only the four counters. Vertex payloads are never moved by the
//! reduction passes. The final prefix table is adjacent to the segments.
use g31_bifrost::{
    Error,
    polygon::{Builder, Kernel, Value},
};

use super::{HEADER, INDIRECT, VERTEX};

/// [raw EmitVertex calls, complete primitives, list vertices, invocations].
pub(super) fn counts(stride: u32, width: u32) -> Result<Kernel, Error> {
    let b = Builder::new(stride, HEADER, 1)?;
    let emits = b.load(0);
    let primitives = b.load(4);
    let vertices = b.mul(primitives, b.literal(width as f32));
    b.store4(0, [emits, primitives, vertices, b.literal(1.)]);
    b.finish()
}

/// Hillis-Steele inclusive scan with a separate destination per pass.
/// Threads to the left of the lookback distance copy their own record.
pub(super) fn scan() -> Result<Kernel, Error> {
    let b = Builder::new(HEADER, HEADER, 1)?;
    let previous = b.sub(b.group_x(), b.uniform(0));
    let zero = b.literal(0.);
    let current = b.load4(0);
    let sums = std::array::from_fn(|i| {
        let other = b.gather(previous, 4 * i as u32);
        b.add(current[i], b.ge(previous, zero, other, zero))
    });
    b.store4(0, sums);
    b.finish()
}

struct Table<'a> {
    b: &'a Builder,
    /// Word offset of the first inclusive prefix record.
    base: Value,
    segments: u32,
    words: u32,
}
impl Table<'_> {
    fn count(&self, i: Value) -> Value {
        let b = self.b;
        let component = b.add(self.base, b.literal(2.));
        b.gather_word(b.fma(i, b.literal(4.), component))
    }

    /// Find the first prefix strictly greater than the destination
    /// vertex ordinal. Repeated prefixes are empty GS invocations. The
    /// condition excludes the last index, so even the unused suffix has
    /// a well-defined source. All arithmetic is exact within the arena cap.
    fn source(&self, vertex: Value) -> Value {
        let b = self.b;
        let zero = b.literal(0.);
        let one = b.literal(1.);
        let last = b.literal((self.segments - 1) as f32);
        let mut first = zero;
        let mut skipped = zero;
        let mut step = self.segments.next_power_of_two() / 2;
        while step != 0 {
            let next = b.min(last, b.add(first, b.literal(step as f32)));
            let count = self.count(b.sub(next, one));
            let advance = b.ge(vertex, count, one, zero);
            first = b.gt(advance, zero, next, first);
            skipped = b.gt(advance, zero, count, skipped);
            step >>= 1;
        }
        let offset = b.sub(vertex, skipped);
        let base = b.fma(
            first,
            b.literal(self.words as f32),
            b.literal((HEADER / 4) as f32),
        );
        b.fma(offset, b.literal((VERTEX / 4) as f32), base)
    }
}

pub(super) fn compact(stride: u32, capacity: u32, segments: u32) -> Result<Kernel, Error> {
    let lanes = capacity.min(64);
    let per_lane = capacity.div_ceil(lanes);
    let b = Builder::new(stride + HEADER, VERTEX * per_lane, lanes)?;
    let table = Table {
        b: &b,
        base: b.literal((segments * (stride / 4)) as f32),
        segments,
        words: stride / 4,
    };
    let total = table.count(b.literal((segments - 1) as f32));
    let first = b.mul(b.global_x(), b.literal(per_lane as f32));
    let zero = b.literal(0.);
    for j in 0..per_lane {
        let index = b.add(first, b.literal(j as f32));
        // Padded output threads must not derive a range beyond the final
        // payload even when the whole draw emits zero complete primitives.
        let src = table.source(b.gt(total, index, index, zero));
        let src = b.gt(total, index, src, b.literal((HEADER / 4) as f32));
        for (slot, fill) in [[2., 0., 0., 1.], [0.; 4], [1., 0., 0., 0.]]
            .into_iter()
            .enumerate()
        {
            let record = std::array::from_fn(|field| {
                let word = b.add(src, b.literal((4 * slot + field) as f32));
                b.gt(total, index, b.gather_word(word), b.literal(fill[field]))
            });
            b.store4(VERTEX * j + HEADER * slot as u32, record);
        }
    }
    b.finish()
}

/// A DrawArraysIndirectCommand followed by four exact unsigned counters.
/// The last command word stays zero, including on ES. No host observation
/// of the output size or execution of the user program is needed here.
pub(super) fn indirect(segments: u32) -> Result<Kernel, Error> {
    let b = Builder::new(HEADER * segments, INDIRECT, 1)?;
    let summary = b.load4(HEADER * (segments - 1)).map(|v| b.bits_u32(v));
    let zero = b.bits_u32(b.literal(0.));
    b.store4(0, [summary[2], b.bits_u32(b.literal(1.)), zero, zero]);
    b.store4(HEADER, summary);
    b.finish()
}
