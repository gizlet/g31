//! One native draw per batch. Change only the admission depth, never
//! the target rotation, visible work or number of submitted frames.
use g31_linux::{Buffer, Device, Fence, MemoryKind, Triangle, TriangleCode, TriangleTiming};
use serde_json::{Value, json};
use std::{io, time::Duration};

const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const BYTES: usize = WIDTH * HEIGHT * 4;
const STORAGE: usize = BYTES + 64;
const POISON: u8 = 0x39;
const TIMEOUT: Duration = Duration::from_secs(5);
const WARMUP: usize = 4;
const MAX_FRAMES: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Code {
    Fresh,
    Shared,
    Split,
}

impl Code {
    pub(super) fn name(self) -> &'static str {
        match self {
            Code::Fresh => "fresh",
            Code::Shared => "shared",
            Code::Split => "split",
        }
    }
}

fn clock(id: libc::clockid_t) -> io::Result<u64> {
    let mut t = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: the call initializes one timespec on success.
    let t = unsafe {
        if libc::clock_gettime(id, t.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        t.assume_init()
    };
    if t.tv_sec < 0 || !(0..1_000_000_000).contains(&t.tv_nsec) {
        return Err(io::Error::other("invalid clock sample"));
    }
    (t.tv_sec as u64)
        .checked_mul(1_000_000_000)
        .and_then(|n| n.checked_add(t.tv_nsec as u64))
        .ok_or_else(|| io::Error::other("clock overflow"))
}

fn now() -> io::Result<u64> {
    clock(libc::CLOCK_MONOTONIC)
}

fn triangle(id: u64) -> Triangle {
    // Both the clear and the triangle identify the frame independently.
    let [lo, hi, ..] = id.to_le_bytes();
    Triangle {
        size: [WIDTH as u32, HEIGHT as u32],
        stride: (WIDTH * 4) as u32,
        points: [[-0.75, -0.75], [0.75, -0.75], [-0.75, 0.25]],
        color: [lo, hi, 211, 255],
        clear: [!lo, !hi, 37, 255].into(),
    }
}

fn check(bytes: &[u8], id: u64) -> io::Result<usize> {
    if bytes.len() != STORAGE || bytes[BYTES..] != [POISON; 64] {
        return Err(io::Error::other("bad RGBA8 readback length or guard"));
    }
    let draw = triangle(id);
    let mut covered = 0;
    for (i, &pixel) in bytes[..BYTES].as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i % WIDTH, i / WIDTH);
        // Screen corners (80,60), (560,60), (80,300). No half-integer
        // sample center lies on the diagonal X + 2Y = 680.
        let expected = if x >= 80 && y >= 60 && (2 * x + 1) + 2 * (2 * y + 1) < 1360 {
            covered += 1;
            draw.color
        } else {
            draw.clear.to_unorm()
        };
        if pixel != expected {
            return Err(io::Error::other(format!(
                "frame {id} ({x},{y}) got {pixel:?}, expected {expected:?}"
            )));
        }
    }
    Ok(covered)
}

#[derive(Default)]
struct Frame {
    id: u64,
    image: u64,
    submit: u64,
    record: u64,
    enter: u64,
    returned: u64,
    wait: u64,
    seen: u64,
    marker_read_end: Option<u64>,
}

impl Frame {
    fn end(&self) -> u64 {
        self.marker_read_end.unwrap_or(self.seen)
    }
}

// On an error, also drain any other accepted frame. If observation
// fails the submission service still owns its BO pins. Never read back,
// reuse storage or retry a partially accepted draw on these paths.
#[derive(Default)]
struct Slot(Option<Fence>);
impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            let _ = f.wait(TIMEOUT);
        }
    }
}

fn play(
    targets: &[Buffer; 2],
    code: &[TriangleCode],
    rows: &mut [Frame],
    depth: usize,
    first: u64,
    mut timings: Option<&mut Vec<TriangleTiming>>,
    mut mark: impl FnMut(u64, u64, u64) -> Device,
) -> io::Result<u64> {
    if timings.is_some() && depth != 1 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut stamped: Option<g31_linux::MarkedTriangle> = None;
    let mut slots = [Slot::default(), Slot::default()];
    let cpu = clock(libc::CLOCK_THREAD_CPUTIME_ID)?;
    for i in 0..rows.len() + depth {
        let slot = &mut slots[i % depth];
        if let Some(old) = i.checked_sub(depth) {
            let row = &mut rows[old];
            row.wait = now()?;
            let f = slot
                .0
                .take()
                .ok_or_else(|| io::Error::other("missing draw fence"))?;
            f.wait(TIMEOUT)?;
            row.seen = now()?;
            if let Some(samples) = timings.as_mut() {
                let submitted = stamped
                    .take()
                    .ok_or_else(|| io::Error::other("missing GPU markers"))?;
                let sample = submitted.read()?;
                if sample.submit_ids[4] != f.id() {
                    return Err(io::Error::other("unrelated marker completion"));
                }
                samples.push(sample);
                drop(submitted);
                row.marker_read_end = Some(now()?);
            }
        }
        if let Some(row) = rows.get_mut(i) {
            row.record = now()?;
            row.id = first + i as u64;
            let output = &targets[i % 2];
            row.image = output.mapping().generation;
            let draw = triangle(row.id);
            let view = mark(row.id, row.id, row.image);
            row.enter = now()?;
            let program = (!code.is_empty()).then(|| &code[i % code.len()]);
            let f = if timings.is_some() {
                let tagged = view.draw_triangle_marked(draw, output, &[], program)?;
                let fence = tagged.fence().clone();
                stamped = Some(tagged);
                fence
            } else if let Some(program) = program {
                program.draw(&view, draw, output, &[])?
            } else {
                view.draw_triangle(draw, output, &[])?
            };
            row.submit = f.id();
            slot.0 = Some(f);
            row.returned = now()?;
        }
    }
    clock(libc::CLOCK_THREAD_CPUTIME_ID)?
        .checked_sub(cpu)
        .ok_or_else(|| io::Error::other("thread clock moved backwards"))
}

fn latest(rows: &[Frame], target: usize) -> Option<&Frame> {
    rows.iter().skip(target).step_by(2).next_back()
}

fn report(rows: &[Frame], depth: usize, cpu: u64) -> io::Result<Value> {
    let first = rows.first().ok_or_else(|| io::Error::other("empty run"))?;
    let last = rows.last().unwrap();
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(rows.len())
        .map_err(io::Error::other)?;
    let mut prior = 0;
    for (i, r) in rows.iter().enumerate() {
        if r.id != i as u64 + 1
            || r.image == 0
            || r.submit == 0
            || r.record < prior
            || r.record > r.enter
            || r.enter > r.returned
            || rows[(i + depth - 1).min(rows.len() - 1)].returned > r.wait
            || r.wait > r.seen
            || r.seen > r.end()
            || r.marker_read_end.is_some() != first.marker_read_end.is_some()
            || (r.marker_read_end.is_some() && depth != 1)
            || (i >= depth && r.record < rows[i - depth].end())
            || (i > 0 && r.wait < rows[i - 1].end())
        {
            return Err(io::Error::other("invalid frame timeline"));
        }
        prior = r.returned;
        frames.push(json!({
            "frame_id":r.id, "batch_id":r.id, "image_id":r.image, "submit_id":r.submit,
            "record_start_ns":r.record, "draw_enter_ns":r.enter, "draw_return_ns":r.returned,
            "wait_enter_ns":r.wait, "fence_seen_ns":r.seen, "wait_ns":r.seen-r.wait,
            "marker_read_end_ns":r.marker_read_end
        }));
    }
    if last.end() <= first.record {
        return Err(io::Error::other("nonpositive draw interval"));
    }
    Ok(json!({
        "scene":"native-triangle", "size":[WIDTH,HEIGHT], "format":"RGBA8",
        "depth":depth, "warmup_frames":WARMUP, "frame_count":rows.len(),
        "clock":"CLOCK_MONOTONIC", "caller_thread_cpu_ns":cpu,
        "start_ns":first.record, "end_ns":last.end(), "elapsed_ns":last.end()-first.record,
        "drain_ns":last.seen-last.returned, "frames":frames
    }))
}

pub(super) fn run(
    d: &Device,
    frames: u32,
    depth: u32,
    mode: Code,
    mut timings: Option<&mut Vec<TriangleTiming>>,
    mut mark: impl FnMut(u64, u64, u64) -> Device,
) -> io::Result<Value> {
    if !(1..=MAX_FRAMES).contains(&frames)
        || !matches!(depth, 1 | 2)
        || timings.is_some() && (depth != 1 || frames > 1638)
    {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let depth = depth as usize;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(STORAGE)
        .map_err(io::Error::other)?;
    pixels.resize(STORAGE, POISON);
    let allocate = || -> io::Result<Buffer> {
        let output = d.allocate(STORAGE as u32, MemoryKind::Data)?;
        output.write(0, &pixels)?;
        Ok(output)
    };
    let targets = [allocate()?, allocate()?];
    if targets[0].shares_image(&targets[1]) || targets[0].generation() == targets[1].generation() {
        return Err(io::Error::other("aliased draw targets"));
    }
    // Warm both copies before measuring. No code upload or validation
    // of application memory is added to just one side of the comparison.
    let code = match mode {
        Code::Fresh => vec![],
        Code::Shared => vec![d.triangle_code()?],
        Code::Split => vec![d.triangle_code()?, d.triangle_code()?],
    };
    if let [a, b] = code.as_slice()
        && (a.generation() == b.generation() || a.reservation() == b.reservation())
    {
        return Err(io::Error::other("split shader allocations alias"));
    }
    let mut warmup: [Frame; WARMUP] = std::array::from_fn(|_| Frame::default());
    if let Some(samples) = timings.as_mut() {
        samples
            .try_reserve_exact(WARMUP.max(frames as usize))
            .map_err(io::Error::other)?;
    }
    play(
        &targets,
        &code,
        &mut warmup,
        depth,
        u64::from(MAX_FRAMES) + 1,
        timings.as_deref_mut(),
        |_, _, _| d.clone(),
    )?;
    if let Some(samples) = timings.as_mut() {
        samples.clear();
    }

    let mut rows = Vec::new();
    rows.try_reserve_exact(frames as usize)
        .map_err(io::Error::other)?;
    rows.resize_with(frames as usize, Frame::default);
    let cpu = play(&targets, &code, &mut rows, depth, 1, timings, &mut mark)?;
    let mut value = report(&rows, depth, cpu)?;
    value["code_mode"] = json!(mode.name());
    value["retained_code"] = Value::Array(code.iter().map(|v| json!({
        "generation":v.generation(), "reservation":v.reservation(), "allocation_bytes":v.bytes()
    })).collect());
    let mut verified = Vec::new();
    for (i, output) in targets.iter().enumerate() {
        let image = output.generation();
        // A single timed draw leaves the other warm target unchanged.
        let timed = latest(&rows, i);
        let row = timed
            .or_else(|| latest(&warmup, i))
            .filter(|r| r.image == image)
            .ok_or_else(|| io::Error::other("draw target mismatch"))?;
        output.read(0, &mut pixels)?;
        let inside = check(&pixels, row.id)?;
        if timed.is_none() {
            continue;
        }
        verified.push(json!({
            "image_id":image, "frame_id":row.id, "submit_id":row.submit,
            "inside":inside, "outside":WIDTH*HEIGHT-inside, "guard_bytes":STORAGE-BYTES
        }));
    }
    value["verified_targets"] = Value::Array(verified);
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanlines_verify_boundary_clear_frame_and_guard() {
        let mut bytes = vec![POISON; STORAGE];
        // Construct horizontal spans of 479,477,...,1 pixels independently
        // of the edge equation and use both bytes of the frame number.
        for (y, row) in bytes[..BYTES]
            .as_chunks_mut::<{ 4 * WIDTH }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let pixels = row.as_chunks_mut::<4>().0;
            pixels.fill([254, 253, 37, 255]);
            if (60..300).contains(&y) {
                pixels[80..80 + 2 * (300 - y) - 1].fill([1, 2, 211, 255]);
            }
        }
        assert_eq!(check(&bytes, 513).unwrap(), 57_600);
        assert!(check(&bytes, 257).is_err());
        for i in [
            0,
            4 * (60 * WIDTH + 558),
            4 * (60 * WIDTH + 559),
            BYTES - 1,
            BYTES,
        ] {
            bytes[i] ^= 1;
            assert!(check(&bytes, 513).is_err());
            bytes[i] ^= 1;
        }
    }

    #[test]
    fn elapsed_includes_the_last_fence_and_never_adds_overlapping_intervals() {
        let mut rows = [
            Frame {
                id: 1,
                image: 2,
                submit: 7,
                record: 10,
                enter: 11,
                returned: 20,
                wait: 31,
                seen: 50,
                marker_read_end: None,
            },
            Frame {
                id: 2,
                image: 3,
                submit: 9,
                record: 21,
                enter: 22,
                returned: 30,
                wait: 51,
                seen: 60,
                marker_read_end: None,
            },
            Frame {
                id: 3,
                image: 2,
                submit: 12,
                record: 50,
                enter: 50,
                returned: 51,
                wait: 61,
                seen: 75,
                marker_read_end: None,
            },
        ];
        for (n, expected) in [
            (1, [Some(1), None]),
            (2, [Some(1), Some(2)]),
            (3, [Some(3), Some(2)]),
        ] {
            assert_eq!(
                [0, 1].map(|i| latest(&rows[..n], i).map(|r| r.id)),
                expected
            );
        }
        let value = report(&rows, 2, 15).unwrap();
        assert_eq!(value["elapsed_ns"], 65);
        assert_eq!(value["drain_ns"], 24);
        assert_eq!(value["frames"][1]["wait_ns"], 9);
        assert_eq!(value["frames"][2]["image_id"], 2);
        rows[0].marker_read_end = Some(54);
        let tagged = report(&rows[..1], 1, 15).unwrap();
        assert_eq!(tagged["end_ns"], 54);
        assert_eq!(tagged["elapsed_ns"], 44);
        assert_eq!(tagged["drain_ns"], 30);
        assert_eq!(tagged["frames"][0]["fence_seen_ns"], 50);
        assert_eq!(tagged["frames"][0]["marker_read_end_ns"], 54);
        rows[0].marker_read_end = Some(49);
        assert!(report(&rows[..1], 1, 15).is_err());
        rows[0].marker_read_end = None;
        assert!(report(&rows, 1, 15).is_err());
        rows[2].record -= 1;
        assert!(report(&rows, 2, 15).is_err());
        rows[2].record += 1;
        rows[0].wait = rows[1].returned - 1;
        assert!(report(&rows, 2, 15).is_err());
    }
}
