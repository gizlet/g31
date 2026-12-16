//! A texture result owns r0..3 until the next TEX message. Schedule
//! independent UV expressions just before each lookup and keep only the
//! scalar values used by a later lookup phase or the final export.
use super::super::lookups::UV;
use super::*;
use crate::Type;

// r8..11 are the interpolation staging registers. Save cross-sample
// values only in r4..7 and r12..15.
const CARRY: u16 = 0xf0f0;

fn table<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    let mut items = reserve(n).map_err(|_| error(1, "out of memory"))?;
    items.resize(n, value);
    Ok(items)
}

impl Emitter<'_> {
    pub(super) fn sample_sequence(&mut self, colors: Slots) -> Result<()> {
        let s = self.shader;
        let root = colors.primary[0]
            .and_then(|id| s.outputs.entries[id].value)
            .filter(|v| v.len == 4 && colors.mask() == 1 && colors.secondary.is_none())
            .ok_or(error(
                1,
                "texture expressions require one color at location zero",
            ))?;
        let n = s.nodes.len();
        // A node becomes available when all of its samples have run.
        // The last required phase is the latest of its immediate users.
        let mut ready = table(n, 0u8)?;
        let mut until = table(n, 0u8)?;
        let mut binding = table(n, None::<u8>)?;
        for (i, node) in s.nodes.iter().enumerate() {
            if let Some(p) = s.lookups.iter().position(|tex| tex.result(i).is_some()) {
                ready[i] = (p + 1) as u8;
            } else {
                ready[i] = node.sources().map(|dep| ready[dep]).max().unwrap_or(0);
            }
            if let Expr::Input(Type::F32, slot @ UV..=87) = *node {
                binding[i] = Some(8 + slot - UV);
            }
        }
        for &i in &root.idx[..4] {
            until[i] = u8::MAX;
        }
        for (i, node) in s.nodes.iter().enumerate().rev() {
            if until[i] == 0 {
                continue;
            }
            for dep in node.sources() {
                until[dep] = until[dep].max(ready[i]);
            }
        }

        let mut available = CARRY;
        for (p, tex) in s.lookups.iter().enumerate() {
            let phase = p as u8 + 1;
            self.emit(
                if s.input
                    .is_some_and(|v| v.interpolation == Interpolation::Flat)
                {
                    Op::InterpolateFlat(0)
                } else {
                    Op::Interpolate
                },
            )?;
            // Both coordinates must see the original interpolated pair.
            for (lane, &id) in tex.uv.iter().enumerate() {
                self.scalar_bound(id, lane as u8, available | 0x0c0c, &binding)?;
            }
            self.emit(Op::Move { dst: 8, src: 0 })?;
            self.emit(Op::Move { dst: 9, src: 1 })?;
            self.emit(Op::Sample2DAt(tex.unit))?;
            for lane in 0..4 {
                binding[tex.first + lane] = Some(lane as u8);
            }
            for i in 0..n {
                if ready[i] != phase || until[i] <= phase {
                    continue;
                }
                if available == 0 {
                    return Err(error(tex.line, "too many live sampled components"));
                }
                let dst = available.trailing_zeros() as u8;
                available &= !(1u16 << dst);
                self.scalar_bound(i, dst, available | 0x0f00, &binding)?;
                binding[i] = Some(dst);
            }
            // Drop values after the last use, not when their producer
            // happens to be visited in the next scalar's expression.
            for i in 0..n {
                if ready[i] != 0
                    && until[i] <= phase
                    && let Some(reg) = binding[i].take()
                {
                    available |= (1u16 << reg) & CARRY;
                }
            }
        }
        for (lane, &id) in root.idx[..4].iter().enumerate() {
            self.scalar_bound(id, lane as u8, available | 0x0f00, &binding)?;
        }
        self.emit(Op::AlphaTest)?;
        self.emit(Op::BlendTarget(0))
    }
}
