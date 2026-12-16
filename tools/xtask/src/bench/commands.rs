//! Single-threaded CPU recording through the production recorder and
//! v7 encoder. Stop at checked submission graphs. No render file opens.
use super::*;
use scene::Scene;
#[cfg(feature = "bench-alloc")]
mod allocations;
mod scene;

const PHASES: [&str; 5] = [
    "record",
    "seal_resolve",
    "expand",
    "encode",
    "submission_graph",
];
const SAMPLES: usize = 36;
const TARGET_NS: u64 = 2_000_000;
const DRAW_LIMIT: usize = 4096;

#[derive(Clone, Copy)]
struct Stamp {
    wall: Instant,
    cpu: u64,
}

impl Stamp {
    fn now() -> Result<Self> {
        let mut t = std::mem::MaybeUninit::<libc::timespec>::uninit();
        // SAFETY: the clock writes the complete timespec on success.
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, t.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error()).context("thread CPU clock");
        }
        // SAFETY: clock_gettime succeeded.
        let t = unsafe { t.assume_init() };
        let cpu = u64::try_from(t.tv_sec)?
            .checked_mul(1_000_000_000)
            .and_then(|s| s.checked_add(t.tv_nsec as u64))
            .context("thread CPU time overflow")?;
        Ok(Self {
            wall: Instant::now(),
            cpu,
        })
    }
    fn since(self, prior: Self) -> Result<Span> {
        Ok(Span {
            wall: u64::try_from(
                self.wall
                    .checked_duration_since(prior.wall)
                    .context("wall clock reversed")?
                    .as_nanos(),
            )?,
            cpu: self
                .cpu
                .checked_sub(prior.cpu)
                .context("thread CPU clock reversed")?,
        })
    }
}

#[derive(Clone, Copy)]
struct Span {
    wall: u64,
    cpu: u64,
}
struct Sample {
    phases: Vec<Span>,
    total: Span,
    empty: Span,
}
fn sample(scene: &Scene, frames: usize) -> Result<Sample> {
    let blank = Stamp::now()?;
    for i in 0..frames * scene.draws {
        black_box(i);
    }
    let empty = Stamp::now()?.since(blank)?;
    let mut stamps = Vec::with_capacity(PHASES.len() + 1);
    scene.batch(frames, || {
        stamps.push(Stamp::now()?);
        Ok(())
    })?;
    ensure!(stamps.len() == PHASES.len() + 1, "incomplete timing data");
    let total = stamps[PHASES.len()].since(stamps[0])?;
    ensure!(total.wall > 0, "host clock has insufficient resolution");
    let phases = stamps
        .windows(2)
        .map(|pair| pair[1].since(pair[0]))
        .collect::<Result<_>>()?;
    Ok(Sample {
        phases,
        total,
        empty,
    })
}

fn timings(samples: &[Sample], n: usize, select: impl Fn(&Sample) -> Span) -> Result<Value> {
    let wall = samples
        .iter()
        .map(|s| select(s).wall as f64)
        .collect::<Vec<_>>();
    let cpu = samples
        .iter()
        .map(|s| select(s).cpu as f64)
        .collect::<Vec<_>>();
    let rate = |v: &[f64]| distribution(&v.iter().map(|&x| x / n as f64).collect::<Vec<_>>());
    Ok(json!({
        "batch_wall_ns":distribution(&wall)?,
        "batch_thread_cpu_ns":distribution(&cpu)?,
        "wall_ns_per_draw":rate(&wall)?,
        "thread_cpu_ns_per_draw":rate(&cpu)?,
    }))
}

fn rows(draws: usize, samples: usize) -> Result<Vec<Value>> {
    let scenes = [
        Scene::new(draws, 0)?,
        Scene::new(draws, 25)?,
        Scene::new(draws, 100)?,
    ];
    // Every timed batch contains an integral number of state cycles.
    // Calibrate all three rates together, retaining identical work per
    // sample and bounding the number of live diagnostic job images.
    let mut frames = if draws == 1 { 8 } else { 1 };
    let mut pilots = [Vec::new(), Vec::new(), Vec::new()];
    loop {
        let mut ready = true;
        for (scene, history) in scenes.iter().zip(&mut pilots) {
            let trial = sample(scene, frames)?;
            history.push(json!({"frames":frames,"wall_ns":trial.total.wall}));
            ready &= trial.total.wall >= TARGET_NS;
        }
        if ready || frames * draws >= DRAW_LIMIT {
            break;
        }
        frames *= 2;
    }
    let mut runs: [Vec<Sample>; 3] = std::array::from_fn(|_| Vec::with_capacity(samples));
    for round in 0..samples {
        for step in 0..3 {
            let i = (round + step) % 3;
            runs[i].push(sample(&scenes[i], frames)?);
        }
    }
    scenes
        .into_iter()
        .zip(pilots)
        .zip(runs)
        .map(|((scene, pilots), runs)| row(scene, frames, pilots, runs))
        .collect()
}

fn row(scene: Scene, frames: usize, pilots: Vec<Value>, runs: Vec<Sample>) -> Result<Value> {
    let samples = runs.len();
    let n = frames * scene.draws;
    let mut phases = serde_json::Map::new();
    for (i, key) in PHASES.iter().enumerate() {
        phases.insert((*key).to_owned(), timings(&runs, n, |s| s.phases[i])?);
    }
    #[cfg(feature = "bench-alloc")]
    let counts = allocations::measure(&scene, frames)?;
    #[cfg(not(feature = "bench-alloc"))]
    let counts = Value::Null;
    let vertices = scene.vertex_bytes().len();
    let code = scene.program.code();
    Ok(json!({
        "draws_per_frame":scene.draws,"state_change_percent":scene.percent,
        "frames_per_batch":frames,"draws_per_batch":n,"state_changes_per_batch":n*scene.percent/100,
        "samples":samples,"calibration":pilots,
        "vertex_sha256":crate::build::digest(scene.vertex_bytes()),
        "shader_sha256":crate::build::digest(code),
        "verified_draws":n*samples,
        "encoded_jobs_per_frame":{"vertex":scene.draws,"tiler":scene.draws,"fragment":1},
        "geometry_bytes_per_frame":scene.draws*g31_bifrost::triangle::GEOMETRY_BYTES,
        "vertex_payload_bytes_per_frame":vertices,
        "program_copy_bytes_per_frame":code.len(),
        "payload_copy_bytes_per_1000_draws":(vertices+code.len()) as f64*1000./scene.draws as f64,
        "allocations":counts,
        "empty_loop":timings(&runs,n,|s|s.empty)?,
        "total":timings(&runs,n,|s|s.total)?,"stages":phases,
    }))
}

pub(super) fn measure() -> Result<Value> {
    let mut matrix = Vec::with_capacity(9);
    for draws in [1, 64, 1024] {
        matrix.extend(rows(draws, SAMPLES)?);
    }
    Ok(json!({
        "workload":"recorder-v7-xy-scissor","size":scene::SIZE,"format":"RGBA8","samples_per_pixel":1,
        "cpu_only":true,"threads":1,"qualification":false,
        "thread_clock":"CLOCK_THREAD_CPUTIME_ID","wall_clock":"Instant",
        "calibration_target_ns":TARGET_NS,"calibration_draw_limit":DRAW_LIMIT,
        "order":"fixed frame size, rotate the first state rate among 0, 25 and 100 percent after each round",
        "empty_loop_subtracted":false,
        "recording":"Recorder captures immutable vertex ranges, scissor transitions and vertex/color access scopes",
        "validation":"CPU decode of each triangle, scissor, visible pixel center and fragment push words, plus both checked address graphs",
        "copy_scope":"logical vertex payload materialized once and linked code copied once per frame, excluding metadata, allocator moves and DMA",
        "allocation_instrumented_build":cfg!(feature="bench-alloc"),
        "allocation_feature":"xtask/bench-alloc",
        "allocation_command":"cargo run --release --offline --locked -p xtask --features bench-alloc -- bench --profile host --plan profiles/bench.toml",
        "kernel_submissions":0,"kernel_submit_ns":null,"gpu_ns":null,"kms_ns":null,
        "matrix":matrix,
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batches_keep_raw_samples_and_account_for_the_one_draw_case() {
        let rows = rows(1, 3).unwrap();
        let data = &rows[1];
        for row in &rows {
            for key in [
                "draws_per_batch",
                "frames_per_batch",
                "vertex_sha256",
                "shader_sha256",
                "verified_draws",
            ] {
                assert_eq!(data[key], row[key]);
            }
        }
        let n = data["draws_per_batch"].as_u64().unwrap();
        assert!(n.is_multiple_of(8));
        assert_eq!(data["state_changes_per_batch"], n / 4);
        assert_eq!(data["verified_draws"], n * 3);
        for name in PHASES {
            for key in [
                "batch_wall_ns",
                "batch_thread_cpu_ns",
                "wall_ns_per_draw",
                "thread_cpu_ns_per_draw",
            ] {
                let raw = data["stages"][name][key]["raw_ns"].as_array().unwrap();
                assert_eq!(raw.len(), 3);
                assert!(raw.iter().all(|x| x.as_f64().unwrap() >= 0.));
            }
        }
        assert_eq!(
            data["empty_loop"]["batch_wall_ns"]["raw_ns"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            data["allocations"].is_object(),
            cfg!(feature = "bench-alloc")
        );
        #[cfg(feature = "bench-alloc")]
        assert!(data["allocations"]["total"]["successes"].as_u64().unwrap() > 0);
    }
    #[test]
    fn real_batches_validate_every_cell_and_close_the_switch_pattern() {
        for n in [1, 64, 1024] {
            for percent in [0, 25, 100] {
                let s = Scene::new(n, percent).unwrap();
                let mut marks = 0;
                s.batch(if n == 1 { 8 } else { 1 }, || {
                    marks += 1;
                    Ok(())
                })
                .unwrap();
                assert_eq!(marks, 6);
            }
        }
    }
}
