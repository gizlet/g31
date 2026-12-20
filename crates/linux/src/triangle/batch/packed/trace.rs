//! Optional ordered GPU timestamp intervals. The three marker submissions
//! and final wait deliberately perturb scheduling. They cannot establish
//! hardware occupancy or isolate a kernel scheduler delay.
use super::*;
use crate::{SYSTEM_TIMESTAMP_BITS, Timestamp, TimestampGuard};
use std::{io::Write, time::Duration};

impl PreparedLists<'_> {
    /// Capture ordered JS1 and JS0 intervals for a separate diagnostic run.
    /// An enabled trace requests an additional terminal wait.
    pub fn trace_timestamps(&mut self) {
        self.lists.trace = true;
    }
}

pub(in crate::triangle::batch) struct Markers<'a> {
    lists: &'a Lists,
    guard: TimestampGuard,
    pub start: Timestamp,
    frequency: u64,
}
impl<'a> Markers<'a> {
    pub fn begin(device: &Device, lists: &'a Lists, inputs: &[&Fence]) -> io::Result<Self> {
        let frequency = device
            .timestamp_info()
            .ok_or(io::ErrorKind::Unsupported)?
            .frequency_hz;
        let guard = device.timestamp_guard()?;
        let start = device.write_timestamp(inputs)?;
        Ok(Self {
            lists,
            guard,
            start,
            frequency,
        })
    }

    pub fn finish(
        self,
        device: &Device,
        ready: &Fence,
        split: Timestamp,
        finish: &Fence,
    ) -> io::Result<()> {
        let end = device.write_timestamp(&[finish])?;
        end.fence().wait(Duration::from_secs(5))?;
        let ticks = [
            self.start.read_system()?,
            split.read_system()?,
            end.read_system()?,
        ];
        let [vt, fs] = intervals(ticks)?;
        self.guard.validate(vt + fs)?;
        let mut triangles = 0;
        let mut primitives = 0;
        let mut indexed = 0;
        let mut vertices = 0;
        for b in &self.lists.blocks {
            let count = b.primitive_count()?;
            primitives += count;
            if b.verts_per_prim == 3 {
                triangles += count;
            }
            if let Some(layout) = b.general_mesh {
                if layout.indices > 0 {
                    indexed += 1;
                }
                vertices += layout.vertices;
            } else if let Some(layout) = b.native {
                indexed += 1;
                vertices += layout.instances() * layout.vertices();
            } else {
                vertices += b.vertices;
            }
        }
        let ranges = self.lists.upload_ranges()?;
        let headers = self.lists.blocks.len() * GEOMETRY_BYTES;
        let payload: usize = ranges.spans[..ranges.count].iter().map(|span| span.2).sum();
        let ids = [
            self.start.fence().id(),
            ready.id(),
            split.fence().id(),
            finish.id(),
            end.fence().id(),
        ];
        let _ = writeln!(
            std::io::stderr().lock(),
            "G31_LIST_TRACE draws={} indexed={indexed} triangles={triangles} vertex_invocations={vertices} headers={headers} payload={payload} geometry={} hz={} vt_ticks={vt} fs_ticks={fs} ticks={ticks:?} ids={ids:?} primitives={primitives}",
            self.lists.blocks.len(),
            self.lists.validate(self.lists.blocks.len())?,
            self.frequency
        );
        Ok(())
    }
}

fn intervals([a, b, c]: [u64; 3]) -> io::Result<[u64; 2]> {
    let mask = (1u64 << SYSTEM_TIMESTAMP_BITS) - 1;
    let delta = [b.wrapping_sub(a) & mask, c.wrapping_sub(b) & mask];
    if (a | b | c) & !mask != 0 || delta[0] + delta[1] > mask / 2 {
        return Err(invalid("ambiguous packed job timestamp interval"));
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clocks_must_progress_in_chain_order_and_allow_equal_ticks() {
        let top = 1u64 << SYSTEM_TIMESTAMP_BITS;
        assert_eq!(intervals([100; 3]).unwrap(), [0, 0]);
        assert_eq!(intervals([top - 4, 1, 9]).unwrap(), [5, 8]);
        for invalid in [
            [0, 2, 1],
            [0, 1, top / 2],
            [0, top / 2, 0],
            [top, 1, 2],
            [2, 1, 3],
        ] {
            assert!(intervals(invalid).is_err());
        }
    }
}
