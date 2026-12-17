//! Attribute the normal two-slot draw path without inserting timestamp
//! jobs or waiting for either slot ahead of the selected queue depth.
use super::{Device, Path, Value, io, json, metadata, scene};
use g31_linux::{
    Stage, Status,
    trace::{Allocation, Capture, Label, Submission},
};
use std::collections::HashSet;

pub(super) struct Config {
    frames: u32,
    depth: u32,
    trace: bool,
}

impl Config {
    pub(super) fn parse(mode: &str, frames: &str, depth: &str) -> Option<Self> {
        let frames = frames.parse().ok().filter(|n| (1..=4096).contains(n))?;
        let depth = depth.parse().ok().filter(|n| (1..=2).contains(n))?;
        let trace = match mode {
            "--timeline" => true,
            "--untraced" => false,
            _ => return None,
        };
        Some(Self {
            frames,
            depth,
            trace,
        })
    }
}

fn invalid() -> io::Error {
    io::Error::other("inconsistent frame, physical submission or retirement evidence")
}

fn number(frame: &Value, key: &str) -> io::Result<u64> {
    frame[key].as_u64().ok_or_else(invalid)
}

fn shared(a: &[Allocation], b: &[Allocation]) -> Vec<u64> {
    let mut ids = Vec::new();
    for bo in a {
        if !ids.contains(&bo.reservation) && b.iter().any(|v| v.reservation == bo.reservation) {
            ids.push(bo.reservation);
        }
    }
    ids
}

fn chain(row: &Submission<'_>) -> io::Result<Value> {
    let j = row.attempt;
    let read = row.observed.ok_or_else(invalid)?;
    let published = row.published.ok_or_else(invalid)?;
    if j.errno != 0
        || j.file_id == 0
        || j.submit_id == 0
        || read.status != Status::Success
        || published.status != Status::Success
        || j.submit_enter_ns > j.submit_return_ns
        || j.submit_return_ns > read.ns
        || read.ns > published.ns
        || j.buffers.iter().enumerate().any(|(i, b)| {
            b.generation == 0
                || b.reservation == 0
                || b.bytes == 0
                || j.buffers[..i].iter().any(|x| x.generation == b.generation)
        })
    {
        return Err(invalid());
    }
    let buffers = j
        .buffers
        .iter()
        .map(|b| {
            json!({
                "generation":b.generation,"reservation":b.reservation,"allocation_bytes":b.bytes
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "submit_id":j.submit_id, "file_id":j.file_id,
        "slot":match j.stage { Stage::Fragment => "JS0", Stage::VertexTiler => "JS1" },
        "requirements":j.requirements, "predecessors":j.predecessors, "buffers":buffers,
        "submit_enter_ns":j.submit_enter_ns, "submit_return_ns":j.submit_return_ns,
        "submit_thread_cpu_ns":j.submit_thread_cpu_ns, "sync_file_seen_ns":read.ns,
        "published_ns":published.ns, "status":"success"
    }))
}

fn attach(output: &mut Value, records: &[Submission<'_>]) -> io::Result<()> {
    let rows = output["frames"].as_array_mut().ok_or_else(invalid)?;
    let (pairs, tail) = records.as_chunks::<2>();
    if !tail.is_empty() || rows.is_empty() || rows.len() != pairs.len() {
        return Err(invalid());
    }
    let mut seen = HashSet::new();
    let mut prior = None;
    for (frame, [vt, fs]) in rows.iter_mut().zip(pairs) {
        let (a, b) = (vt.attempt, fs.attempt);
        let image = number(frame, "image_id")?;
        let label = Label {
            frame_id: number(frame, "frame_id")?,
            batch_id: number(frame, "batch_id")?,
            image_id: image,
        };
        if a.label != label
            || b.label != label
            || a.file_id != b.file_id
            || a.file_id != records[0].attempt.file_id
            || !seen.insert(a.submit_id)
            || !seen.insert(b.submit_id)
            || a.stage != Stage::VertexTiler
            || b.stage != Stage::Fragment
            || a.requirements != 0
            || b.requirements != 1
            || !a.predecessors.is_empty()
            || b.predecessors != [a.submit_id]
            || b.submit_id != number(frame, "submit_id")?
            || a.submit_enter_ns < number(frame, "draw_enter_ns")?
            || a.submit_return_ns > b.submit_enter_ns
            || b.submit_return_ns > number(frame, "draw_return_ns")?
            || fs.published.ok_or_else(invalid)?.ns > number(frame, "fence_seen_ns")?
            || vt.published.ok_or_else(invalid)?.ns > fs.published.ok_or_else(invalid)?.ns
            || a.buffers.len() != 3
            || b.buffers.len() != 5
            || a.buffers
                .iter()
                .any(|x| x.generation == image || !b.buffers.contains(x))
            || !b.buffers.iter().any(|x| x.generation == image)
        {
            return Err(invalid());
        }
        frame["submit_ids"] = json!([a.submit_id, b.submit_id]);
        frame["submits"] = Value::Array(vec![chain(vt)?, chain(fs)?]);
        frame["shared_reservations"] = json!(shared(&a.buffers, &b.buffers));
        frame["prior_js0_to_js1_shared_reservations"] = prior
            .map_or(Value::Null, |last: &[Allocation]| {
                json!(shared(last, &a.buffers))
            });
        prior = Some(b.buffers.as_slice());
    }
    output["physical_submits"] = json!(records.len());
    Ok(())
}

pub(super) fn run(path: &Path, config: Config) -> io::Result<Value> {
    let d = Device::open(path)?;
    let mut report = metadata(
        path,
        &std::fs::read_to_string("/proc/sys/kernel/osrelease")?,
        d.info(),
    );
    let capture = config
        .trace
        .then(|| Capture::new(&d, config.frames as usize * 2))
        .transpose()?;
    let mut data = scene::run(
        &d,
        config.frames,
        config.depth,
        |frame_id, batch_id, image_id| {
            capture.as_ref().map_or_else(
                || d.clone(),
                |c| {
                    c.view(Label {
                        frame_id,
                        batch_id,
                        image_id,
                    })
                },
            )
        },
    )?;
    if let Some(c) = capture {
        attach(&mut data, &c.snapshot()?)?;
    }
    data["capture_enabled"] = json!(config.trace);
    data["gpu_intervals"] = Value::Null;
    data["gpu_intervals_unavailable"] = json!("No hardware markers are inserted into this run");
    report["timeline"] = data;
    Ok(report)
}
