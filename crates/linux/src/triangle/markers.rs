//! Explicit, perturbing clock experiment for a single native draw.
//! The five real submissions share the device view's trace label.
use super::{Buffer, Device, Fence, Triangle, TriangleCode, invalid};
use crate::{Timestamp, TimestampGuard};
use std::{io, sync::Mutex};

/// Samples are taken by JS1 WRITE_VALUE jobs. Each elapsed interval
/// includes scheduling, waits and marker overhead. Neither is a count
/// of active GPU cycles. Nanoseconds are rounded down independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriangleTiming {
    /// Start marker, VS/tiler, middle marker, fragment, end marker.
    pub submit_ids: [u64; 5],
    pub frequency_hz: u64,
    /// Raw GPU samples in the SYSTEM_TIMESTAMP_BITS clock domain.
    pub ticks: [u64; 3],
    /// First to middle and middle to last, including a possible wrap.
    pub delta_ticks: [u64; 2],
    pub elapsed_ns: [u64; 2],
}

#[derive(Debug)]
pub struct MarkedTriangle {
    guard: TimestampGuard,
    frequency_hz: u64,
    markers: [Timestamp; 3],
    jobs: [Fence; 2],
    result: ResultSlot,
}

// Keep the fragment's own geometry fence as well as the marker. An
// error can follow an accepted prefix. Never retry that prefix or use
// host clock values in place of an absent marker.
fn schedule<M>(
    inputs: &[&Fence],
    mut write: impl FnMut(&[&Fence]) -> io::Result<M>,
    fence: impl Fn(&M) -> &Fence,
    vertex: impl FnOnce(&[&Fence]) -> io::Result<Fence>,
    fragment: impl FnOnce(&[&Fence]) -> io::Result<Fence>,
) -> io::Result<([M; 3], [Fence; 2])> {
    let start = write(inputs)?;
    let vt = vertex(&[fence(&start)])?;
    let middle = write(&[&vt])?;
    let fs = fragment(&[&vt, fence(&middle)])?;
    let end = write(&[&fs])?;
    Ok(([start, middle, end], [vt, fs]))
}

impl Device {
    /// Submit the fixed triangle bracketed by three ordered GPU markers.
    /// No waits or readback occur here. A failure may leave an accepted
    /// prefix, whose resources stay pinned by the submission service.
    pub fn draw_triangle_marked(
        &self,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
        retained: Option<&TriangleCode>,
    ) -> io::Result<MarkedTriangle> {
        let frequency_hz = self
            .timestamp_info()
            .ok_or(io::ErrorKind::Unsupported)?
            .frequency_hz;
        self.with_triangle(None, retained, draw, dst, |pair| {
            let guard = self.timestamp_guard()?;
            let (markers, jobs) = schedule(
                inputs,
                |deps| self.write_timestamp(deps),
                Timestamp::fence,
                |deps| pair.vertex(deps),
                |deps| pair.fragment(deps),
            )?;
            Ok(MarkedTriangle {
                guard,
                frequency_hz,
                markers,
                jobs,
                result: ResultSlot::default(),
            })
        })
        .map(|draw| draw.finish)
    }
}

impl MarkedTriangle {
    /// The last marker depends on the fragment job and all earlier work.
    pub fn fence(&self) -> &Fence {
        self.markers[2].fence()
    }

    fn fences(&self) -> [&Fence; 5] {
        [
            self.markers[0].fence(),
            &self.jobs[0],
            self.markers[1].fence(),
            &self.jobs[1],
            self.fence(),
        ]
    }

    /// In dependency order. The fourth entry is the draw's JS0 fence.
    pub fn submit_ids(&self) -> [u64; 5] {
        self.fences().map(Fence::id)
    }

    /// Call promptly after the terminal fence succeeds. An outstanding
    /// job yields WouldBlock. Read all guarded slots before publishing any
    /// sample. Successful rereads return the original validated interval.
    pub fn read(&self) -> io::Result<TriangleTiming> {
        self.result.read(|| {
            let submit_ids = completed(self.fences())?;
            let [a, b, c] = &self.markers;
            let ticks = [a.read_system()?, b.read_system()?, c.read_system()?];
            let (delta_ticks, elapsed_ns) = self.guard.intervals(ticks)?;
            Ok(TriangleTiming {
                submit_ids,
                frequency_hz: self.frequency_hz,
                ticks,
                delta_ticks,
                elapsed_ns,
            })
        })
    }
}

#[derive(Debug, Default)]
struct ResultSlot(Mutex<Option<TriangleTiming>>);

impl ResultSlot {
    fn read(
        &self,
        load: impl FnOnce() -> io::Result<TriangleTiming>,
    ) -> io::Result<TriangleTiming> {
        let mut cached = self
            .0
            .lock()
            .map_err(|_| invalid("poisoned marker result"))?;
        if let Some(result) = *cached {
            return Ok(result);
        }
        let result = load()?;
        *cached = Some(result);
        Ok(result)
    }
}

fn completed(fences: [&Fence; 5]) -> io::Result<[u64; 5]> {
    let ids = fences.map(Fence::id);
    for (i, fence) in fences.into_iter().enumerate().rev() {
        fence.status().result()?;
        if ids[i] == 0 || ids[..i].contains(&ids[i]) {
            return Err(invalid("invalid marker submission identity"));
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests;
