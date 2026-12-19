//! Hand a submitted offscreen pass to the per-file completion service.
//! A binding can record more CPU packets, but never submits a dependent
//! pass or publishes a sync marker before the previous result is known.
use super::super::framebuffer::{Colors, Plane};
use super::*;
use g31_linux::Device;
use std::collections::VecDeque;
use std::time::Duration;
mod batch;
pub(super) use batch::OpenBatches;
pub(super) fn trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("G31_TRACE").is_some())
}
// TEMP B12 PPSSPP TRACE
pub(in crate::gl) fn trace_pp_sec() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs()
}
pub(in crate::gl) fn trace_dlen(c: &Binding) -> usize {
    c.inputs.detached.len()
}
pub(in crate::gl) fn trace_pp_win() -> bool {
    trace_on() && trace_pp_sec() == 25
}
static PP_CNT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
static PP_US: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
pub(in crate::gl) fn trace_pp_add(idx: usize, us: u64) {
    if trace_pp_win() && idx < 16 {
        PP_CNT[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PP_US[idx].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    }
}
pub(in crate::gl) fn trace_pp_maybe_dump() {
    if !trace_on() || trace_pp_sec() < 26 {
        return;
    }
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !DONE.swap(true, std::sync::atomic::Ordering::AcqRel) {
        let names = [
            "flush", "fl_w", "flb_w", "ho_w", "fin", "rdpx", "blit", "texcp", "de", "hos_w",
            "bdata", "bsub", "map", "unmap", "texup", "off",
        ];
        let mut s = String::from("PP_SUM[25]");
        for (i, nm) in names.iter().enumerate() {
            let c = PP_CNT[i].load(std::sync::atomic::Ordering::Relaxed);
            let u = PP_US[i].load(std::sync::atomic::Ordering::Relaxed);
            s.push_str(&format!(" {nm}={c}/{u}us"));
        }
        eprintln!("{s}");
    }
}

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_INFLIGHT: usize = 4;
/// Total detached passes allowed when earlier entries have already transferred
/// their write leases via GPU WAR/RAW `fs_wait` chaining (e.g. multi-pass bloom).
/// Same-FBO chains stay capped at `MAX_INFLIGHT` (4) to avoid Panfrost JS1 queue
/// starvation/timeouts on heavy geometry rings.
const MAX_CHAINED_INFLIGHT: usize = 16;

pub(super) struct LeaseSlot {
    pub(super) leases: Option<Vec<g31_linux::ImageWrite>>,
    retired_ok: Option<bool>,
}

pub(super) type WriteSlot = Arc<Mutex<LeaseSlot>>;

pub(super) fn take_write_slot(
    slot: &WriteSlot,
) -> (Option<Vec<g31_linux::ImageWrite>>, Option<bool>) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    (guard.leases.take(), guard.retired_ok)
}

pub(super) fn take_write_slot_ids(
    slot: &WriteSlot,
    ids: &[u64],
) -> (Option<Vec<g31_linux::ImageWrite>>, Option<bool>) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let retired = guard.retired_ok;
    let Some(leases) = guard.leases.as_mut() else {
        return (None, retired);
    };
    let mut matched = Vec::with_capacity(ids.len());
    let mut keep = Vec::with_capacity(leases.len());
    for w in leases.drain(..) {
        if w.reservation().is_some_and(|r| ids.contains(&r)) {
            matched.push(w);
        } else {
            keep.push(w);
        }
    }
    if keep.is_empty() {
        guard.leases = None;
    } else {
        *leases = keep;
    }
    ((!matched.is_empty()).then_some(matched), retired)
}

fn new_write_slot(leases: Option<Vec<g31_linux::ImageWrite>>) -> WriteSlot {
    Arc::new(Mutex::new(LeaseSlot {
        leases,
        retired_ok: None,
    }))
}

fn finish_leases(leases: Vec<g31_linux::ImageWrite>, ok: bool) {
    if ok {
        for lease in leases {
            lease.complete();
        }
    }
}

/// Drain and retire a `WriteSlot` while holding its mutex so a concurrent
/// `deferred_war` / `steal_war_chain` / `rollback` observer never sees `None`
/// before the underlying `ImageWrite` atomic state store (`0` or `FAILED`)
/// completes, and never puts leases back into an already-retired slot.
fn release_write_slot(slot: &WriteSlot, ok: bool) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    guard.retired_ok = Some(ok);
    if let Some(leases) = guard.leases.take() {
        finish_leases(leases, ok);
    }
}

/// Return temporarily taken leases to `slot`, or immediately retire them if
/// `on_complete` already fired while they were out of the slot.
pub(super) fn restore_write_slot(slot: &WriteSlot, leases: Vec<g31_linux::ImageWrite>) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ok) = guard.retired_ok {
        finish_leases(leases, ok);
    } else if let Some(existing) = guard.leases.as_mut() {
        existing.extend(leases);
    } else {
        guard.leases = Some(leases);
    }
}

enum WorkerState {
    Building,
    Submitted { fence: g31_linux::Fence },
    Failed,
}

pub(crate) struct WorkerSlot {
    state: Mutex<WorkerState>,
    wake: std::sync::Condvar,
}

impl WorkerSlot {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(WorkerState::Building),
            wake: std::sync::Condvar::new(),
        })
    }

    pub(super) fn wait_submitted(&self) -> Option<g31_linux::Fence> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while matches!(*state, WorkerState::Building) {
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        match &*state {
            WorkerState::Submitted { fence } => Some(fence.clone()),
            WorkerState::Failed | WorkerState::Building => None,
        }
    }

    pub(super) fn poll_submitted(&self) -> Option<Option<g31_linux::Fence>> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &*state {
            WorkerState::Building => None,
            WorkerState::Submitted { fence } => Some(Some(fence.clone())),
            WorkerState::Failed => Some(None),
        }
    }

    pub(super) fn wait_submitted_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Option<g31_linux::Fence>> {
        let start = std::time::Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while matches!(*state, WorkerState::Building) {
            let rem = timeout.saturating_sub(start.elapsed());
            if rem.is_zero() {
                return None;
            }
            state = self
                .wake
                .wait_timeout(state, rem)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        match &*state {
            WorkerState::Submitted { fence } => Some(Some(fence.clone())),
            WorkerState::Failed | WorkerState::Building => Some(None),
        }
    }

    fn finish(&self, next: WorkerState) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = next;
        self.wake.notify_all();
    }
}

struct FboWork {
    device: Device,
    pool: g31_linux::BatchPool,
    forward_pixels: bool,
    dst: Plane,
    depth: Option<Plane>,
    elide_zs: bool,
    keep_color: bool,
    depth_only_restore: bool,
    full_zs_restore: bool,
    clear_rgba: [u8; 4],
    clear_depth: f32,
    clear_stencil: u8,
    depth_publish: super::super::framebuffer::DepthPublish,
    layout: stream::Layout,
    rasters: Vec<g31_linux::RasterState>,
    pending: Vec<Packet>,
    clears: Vec<stream::Clear>,
    write_slot: WriteSlot,
    held_slot: Option<WriteSlot>,
    deferred_war: Option<(WriteSlot, [Option<g31_linux::Buffer>; 2])>,
    deferred_reads: Mutex<Vec<(WriteSlot, Vec<g31_linux::Buffer>, Vec<u64>)>>,
    deferred_skip_ids: Vec<u64>,
    deferred_read_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    fs_waits: Vec<WaitSource>,
    server_waits: Vec<g31_linux::Fence>,
    worker_slot: Arc<WorkerSlot>,
    done: Box<dyn FnOnce(bool) + Send>,
    caller_cpu: i32,
    lane: usize,
}

struct MrtWork {
    device: Device,
    pool: g31_linux::BatchPool,
    colors: Colors,
    count: usize,
    depth: Option<Plane>,
    elide_zs: bool,
    restore: bool,
    clear: Option<u32>,
    clear_depth: f32,
    clear_stencil: u8,
    depth_publish: super::super::framebuffer::DepthPublish,
    layout: stream::Layout,
    pending: Vec<Packet>,
    clears: Vec<stream::Clear>,
    write_slot: WriteSlot,
    held_slot: Option<WriteSlot>,
    deferred_war: Option<(WriteSlot, Vec<g31_linux::Buffer>)>,
    deferred_reads: Mutex<Vec<(WriteSlot, Vec<g31_linux::Buffer>, Vec<u64>)>>,
    deferred_skip_ids: Vec<u64>,
    deferred_read_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    fs_waits: Vec<WaitSource>,
    server_waits: Vec<g31_linux::Fence>,
    worker_slot: Arc<WorkerSlot>,
    done: Box<dyn FnOnce(bool) + Send>,
    caller_cpu: i32,
    lane: usize,
}

enum WorkerMsg {
    Submit(Box<FboWork>),
    SubmitMrt(Box<MrtWork>),
    DropPackets(Vec<Packet>),
}

#[cfg(target_os = "linux")]
pub(super) fn current_cpu() -> i32 {
    // SAFETY: standard glibc/Linux sched_getcpu syscall wrapper.
    unsafe { libc::sched_getcpu() }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn current_cpu() -> i32 {
    -1
}

static PENDING_POOL: std::sync::Mutex<Vec<Vec<Packet>>> = std::sync::Mutex::new(Vec::new());
static RASTERS_POOL: std::sync::Mutex<Vec<Vec<g31_linux::RasterState>>> =
    std::sync::Mutex::new(Vec::new());

fn take_pending_buf() -> Vec<Packet> {
    PENDING_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

fn put_pending_buf(mut v: Vec<Packet>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 128 {
        let mut pool = PENDING_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 8 {
            pool.push(v);
        }
    }
}

fn take_rasters_buf(needed: usize) -> Option<Vec<g31_linux::RasterState>> {
    let mut v = RASTERS_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default();
    v.clear();
    if v.capacity() < needed && v.try_reserve_exact(needed).is_err() {
        return None;
    }
    Some(v)
}

fn put_rasters_buf(mut v: Vec<g31_linux::RasterState>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 256 {
        let mut pool = RASTERS_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 8 {
            pool.push(v);
        }
    }
}

#[cfg(target_os = "linux")]
fn ensure_worker_off_cpu(avoid_cpu: i32, last_avoid: &mut i32, _lane: usize, allowed: &[usize]) {
    if avoid_cpu < 0 || allowed.len() < 2 {
        return;
    }
    let me = current_cpu();
    if avoid_cpu == *last_avoid && me != avoid_cpu {
        return;
    }
    // Allow all CPUs in `allowed` except the GL main thread's current CPU so
    // the scheduler keeps workers off the GL thread without starving a worker
    // behind another busy thread (e.g. an emulator thread) on a 1-CPU pin.
    // SAFETY: stack cpu_set_t populated from valid CPUs in initial affinity.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        let mut any = false;
        for &c in allowed {
            if c as i32 != avoid_cpu {
                libc::CPU_SET(c, &mut set);
                any = true;
            }
        }
        if any {
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            *last_avoid = avoid_cpu;
        }
    }
}

#[cfg(target_os = "linux")]
fn initial_allowed_cpus() -> Vec<usize> {
    let mut cpus = Vec::new();
    // SAFETY: standard Linux sched_getaffinity on stack cpu_set_t.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask) == 0 {
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &mask) {
                    cpus.push(cpu);
                }
            }
        }
    }
    cpus
}

#[cfg(not(target_os = "linux"))]
fn initial_allowed_cpus() -> Vec<usize> {
    Vec::new()
}

#[cfg(not(target_os = "linux"))]
fn ensure_worker_off_cpu(_avoid_cpu: i32, _last_avoid: &mut i32, _lane: usize, _allowed: &[usize]) {}

pub(super) fn offload_drop(pending: Vec<Packet>) {
    if let Some(workers) = fbo_workers() {
        let tx = &workers[3];
        let _ = tx.send(WorkerMsg::DropPackets(pending));
    }
}

fn execute_fbo_work(
    work: &FboWork,
) -> std::result::Result<
    (
        g31_linux::Fence,
        Vec<Option<super::super::texture::Prepared>>,
    ),
    (),
> {
    let mut held_guard = work
        .held_slot
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
    let owned_writes: &[g31_linux::ImageWrite] = held_guard
        .as_ref()
        .and_then(|g| g.leases.as_deref())
        .unwrap_or(&[]);
    let tr_on = trace_on();
    let wt0 = tr_on.then(std::time::Instant::now);
    let mut images: Vec<Option<super::super::texture::Prepared>> = Vec::new();
    if images.try_reserve_exact(work.pending.len()).is_err() {
        return Err(());
    }
    let mut last_host: Option<(&super::super::texture::Sample, usize)> = None;
    for packet in &work.pending {
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && let Some((prev_s, prev_idx)) = last_host
            && s.same_host_key(prev_s)
            && let Some(cloned) = images[prev_idx]
                .as_ref()
                .and_then(super::super::texture::Prepared::clone_host)
        {
            images.push(Some(cloned));
            continue;
        }
        let prep = packet
            .state
            .texture
            .as_ref()
            .map(|s| {
                s.prepare_draw_all_skip(
                    &work.device,
                    packet.state.second_texture.as_deref(),
                    &packet.state.extra_textures,
                    owned_writes,
                    &work.deferred_skip_ids,
                )
            })
            .transpose()
            .map_err(|_| ())?;
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && prep.is_some()
            && s.host_snapshot()
        {
            last_host = Some((s, images.len()));
        }
        images.push(prep);
    }
    let ds = if work.elide_zs {
        None
    } else {
        work.depth.as_ref().map(|p| g31_linux::DepthStencil {
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: work.clear_depth,
            clear_stencil: work.clear_stencil,
        })
    };
    let target = stream::color(&work.dst);
    let preload_color = if work.keep_color {
        Some(target.load_view(&work.device, work.dst.offset).map_err(|_| ())?)
    } else {
        None
    };
    let preload_depth = if work.depth_only_restore || work.full_zs_restore {
        let d = ds.as_ref().ok_or(())?;
        Some(
            work.device
                .depth_restore_view(d, work.dst.size)
                .map_err(|_| ())?,
        )
    } else {
        None
    };
    let prepared_clears = work
        .layout
        .prepare_clears(work.dst.size[1], &work.clears)
        .map_err(|_| ())?;
    let batch = work
        .layout
        .lists_with_preload(
            work.dst.size,
            work.dst.stride,
            work.clear_rgba,
            &work.pending,
            &prepared_clears,
            &images,
            Some(&work.rasters),
            stream::Preload {
                color: preload_color.as_ref(),
                depth_only: preload_depth.as_ref(),
                depth_full: work.full_zs_restore,
            },
        )
        .map_err(|_| ())?
        .ok_or(())?;
    let forward = work
        .forward_pixels
        .then(|| work.device.with_forward_pixel_kill());
    let dev = forward.as_ref().unwrap_or(&work.device);
    let pooled = dev.with_batch_pool(&work.pool);
    let mut ready_waits: Vec<&g31_linux::Fence> = Vec::with_capacity(work.fs_waits.len());
    let mut has_pending = false;
    for w in &work.fs_waits {
        if let Some(f) = w.as_ready() {
            ready_waits.push(f);
        } else {
            has_pending = true;
        }
    }
    let resolve_waits = || -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = Vec::new();
        for w in &work.fs_waits {
            if w.as_ready().is_none() {
                out.push(w.resolve()?);
            }
        }
        if let Some((src_slot, targets)) = &work.deferred_war {
            let mut acquired = Vec::with_capacity(2);
            {
                let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(leases) = guard.leases.as_mut() {
                    let mut keep = Vec::with_capacity(leases.len());
                    for w in leases.drain(..) {
                        if targets.iter().flatten().any(|b| w.owns(b)) {
                            acquired.push(w);
                        } else {
                            keep.push(w);
                        }
                    }
                    *leases = keep;
                }
            }
            for b in targets.iter().flatten() {
                if !acquired.iter().any(|w| w.owns(b)) {
                    match b.begin_image_write(None) {
                        Ok(lease) => acquired.push(lease),
                        Err(e) => {
                            restore_write_slot(src_slot, acquired);
                            return Err(e);
                        }
                    }
                }
            }
            work.write_slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .leases = Some(acquired);
        }
        let pending_reads = {
            let mut g = work
                .deferred_reads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        if !pending_reads.is_empty() {
            let mut owned = work
                .deferred_read_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (src_slot, bufs, ids) in pending_reads {
                let (taken, retired_ok) = take_write_slot_ids(&src_slot, &ids);
                if let Some(leases) = taken {
                    owned.extend(leases);
                } else if retired_ok == Some(true) {
                    for buf in bufs {
                        owned.push(buf.begin_image_write(None)?);
                    }
                } else {
                    return Err(std::io::Error::other("deferred fbo read lease unavailable"));
                }
            }
        }
        Ok(out)
    };
    let has_deferred_reads = !work.deferred_skip_ids.is_empty();
    let wait_fn: Option<&dyn Fn() -> std::io::Result<Vec<g31_linux::Fence>>> =
        (has_pending || work.deferred_war.is_some() || has_deferred_reads)
            .then_some(&resolve_waits as _);
    let wt1 = tr_on.then(std::time::Instant::now);
    let server_refs: Vec<&g31_linux::Fence> = work.server_waits.iter().collect();
    let submit_res = pooled.submit_lists_deferred_waits_opts(
        batch,
        target,
        u64::from(work.dst.offset),
        ds,
        &server_refs,
        &ready_waits,
        wait_fn,
        owned_writes,
        has_deferred_reads.then_some(&work.deferred_read_owned),
        g31_linux::ListSubmitOpts {
            store_zs: !work.depth_only_restore,
            allow_crc: !work.keep_color && !work.full_zs_restore && work.clears.is_empty(),
        },
    );
    if has_deferred_reads {
        let mut extra = work
            .deferred_read_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !extra.is_empty()
            && let Some(guard) = held_guard.as_mut()
        {
            match guard.leases.as_mut() {
                Some(existing) => existing.extend(extra.drain(..)),
                None => guard.leases = Some(std::mem::take(&mut *extra)),
            }
        }
    }
    let fence = submit_res.map_err(|_| ())?;
    if let (Some(a), Some(b)) = (wt0, wt1) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static WN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if (600..620).contains(&k) || (trace_pp_win() && WN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30) {
            eprintln!("TR_WRK lane={} cpu={} dr={} out={} tot={} prep+lst={} sub={}",
                work.lane, current_cpu(), work.pending.len(), work.dst.buffer.mapping().reservation,
                a.elapsed().as_micros(), (b-a).as_micros(), b.elapsed().as_micros());
        }
    }
    drop(held_guard);
    Ok((fence, images))
}

fn execute_mrt_work(
    work: &MrtWork,
) -> std::result::Result<
    (
        g31_linux::Fence,
        Vec<Option<super::super::texture::Prepared>>,
    ),
    (),
> {
    let mut held_guard = work
        .held_slot
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
    let owned_writes: &[g31_linux::ImageWrite] = held_guard
        .as_ref()
        .and_then(|g| g.leases.as_deref())
        .unwrap_or(&[]);
    let mut images: Vec<Option<super::super::texture::Prepared>> = Vec::new();
    if images.try_reserve_exact(work.pending.len()).is_err() {
        return Err(());
    }
    let mut last_host: Option<(&super::super::texture::Sample, usize)> = None;
    for packet in &work.pending {
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && let Some((prev_s, prev_idx)) = last_host
            && s.same_host_key(prev_s)
            && let Some(cloned) = images[prev_idx]
                .as_ref()
                .and_then(super::super::texture::Prepared::clone_host)
        {
            images.push(Some(cloned));
            continue;
        }
        let prep = packet
            .state
            .texture
            .as_ref()
            .map(|s| {
                s.prepare_draw_all_skip(
                    &work.device,
                    packet.state.second_texture.as_deref(),
                    &packet.state.extra_textures,
                    owned_writes,
                    &work.deferred_skip_ids,
                )
            })
            .transpose()
            .map_err(|_| ())?;
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && prep.is_some()
            && s.host_snapshot()
        {
            last_host = Some((s, images.len()));
        }
        images.push(prep);
    }
    let dst = work.colors.iter().flatten().next().ok_or(())?;
    let expanded = polygon::Prepared::default();
    let stream::Commands { mrt, .. } = work
        .layout
        .commands(dst, &work.pending, &work.clears, &images, &expanded)
        .map_err(|_| ())?;
    let ds = if work.elide_zs {
        None
    } else {
        work.depth.as_ref().map(|p| g31_linux::DepthStencil {
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: work.clear_depth,
            clear_stencil: work.clear_stencil,
        })
    };
    let load = work
        .clear
        .map_or(g31_linux::ColorLoad::Keep, |v| {
            g31_linux::ColorLoad::Clear(v.to_le_bytes())
        });
    let targets = work.colors.each_ref().map(|p| {
        p.as_ref().map(|plane| g31_linux::MrtColor {
            opaque: plane.opaque(),
            rg16f: plane.rg16f(),
            target: stream::color(plane),
            offset: u64::from(plane.offset),
            load,
        })
    });
    let pooled = work.device.with_batch_pool(&work.pool);
    let mut ready_waits: Vec<&g31_linux::Fence> = Vec::with_capacity(work.fs_waits.len());
    let mut has_pending = false;
    for w in &work.fs_waits {
        if let Some(f) = w.as_ready() {
            ready_waits.push(f);
        } else {
            has_pending = true;
        }
    }
    let resolve_waits = || -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = Vec::new();
        for w in &work.fs_waits {
            if w.as_ready().is_none() {
                out.push(w.resolve()?);
            }
        }
        if let Some((src_slot, targets)) = &work.deferred_war {
            let mut stolen = Vec::with_capacity(targets.len());
            {
                let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(leases) = guard.leases.as_mut() {
                    let mut keep = Vec::with_capacity(leases.len());
                    for w in leases.drain(..) {
                        if targets.iter().any(|b| w.owns(b)) {
                            stolen.push(w);
                        } else {
                            keep.push(w);
                        }
                    }
                    *leases = keep;
                }
            }
            let mut fresh = Vec::new();
            for b in targets {
                if !stolen.iter().any(|w| w.owns(b)) {
                    match b.begin_image_write(None) {
                        Ok(lease) => fresh.push(lease),
                        Err(e) => {
                            for l in fresh {
                                l.complete();
                            }
                            restore_write_slot(src_slot, stolen);
                            return Err(e);
                        }
                    }
                }
            }
            stolen.extend(fresh);
            work.write_slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .leases = Some(stolen);
        }
        let pending_reads = {
            let mut g = work
                .deferred_reads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        if !pending_reads.is_empty() {
            let mut owned = work
                .deferred_read_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (src_slot, bufs, ids) in pending_reads {
                let (taken, retired_ok) = take_write_slot_ids(&src_slot, &ids);
                if let Some(leases) = taken {
                    owned.extend(leases);
                } else if retired_ok == Some(true) {
                    for buf in bufs {
                        owned.push(buf.begin_image_write(None)?);
                    }
                } else {
                    return Err(std::io::Error::other("deferred mrt read lease unavailable"));
                }
            }
        }
        Ok(out)
    };
    let has_deferred_reads = !work.deferred_skip_ids.is_empty();
    let wait_fn: Option<&dyn Fn() -> std::io::Result<Vec<g31_linux::Fence>>> =
        (has_pending || work.deferred_war.is_some() || has_deferred_reads)
            .then_some(&resolve_waits as _);
    let server_refs: Vec<&g31_linux::Fence> = work.server_waits.iter().collect();
    let submit_res = pooled.render_pass_streamed_mrt_ordered_chained_deferred(
        &targets[..work.count],
        &mrt,
        ds,
        work.restore,
        dst.samples,
        &server_refs,
        &[],
        &ready_waits,
        wait_fn,
        owned_writes,
        has_deferred_reads.then_some(&work.deferred_read_owned),
    );
    if has_deferred_reads {
        let mut extra = work
            .deferred_read_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !extra.is_empty()
            && let Some(guard) = held_guard.as_mut()
        {
            match guard.leases.as_mut() {
                Some(existing) => existing.extend(extra.drain(..)),
                None => guard.leases = Some(std::mem::take(&mut *extra)),
            }
        }
    }
    let fence = submit_res.map_err(|_| ())?;
    drop(held_guard);
    Ok((fence, images))
}

fn spawn_fbo_worker(lane: usize) -> Option<std::sync::mpsc::Sender<WorkerMsg>> {
    let (tx, rx) = std::sync::mpsc::channel::<WorkerMsg>();
    let allowed = initial_allowed_cpus();
    let _init_avoid = current_cpu();
    let name = match lane {
        0 => "g31-submit",
        1 => "g31-submit-s1",
        2 => "g31-submit-s2",
        _ => "g31-submit-ind",
    };
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            #[cfg(target_os = "linux")]
            if allowed.len() >= 2 {
                // SAFETY: valid CPUs from initial process affinity mask.
                unsafe {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    libc::CPU_ZERO(&mut set);
                    let mut any = false;
                    for &c in &allowed {
                        if c as i32 != _init_avoid {
                            libc::CPU_SET(c, &mut set);
                            any = true;
                        }
                    }
                    if any {
                        let _ = libc::sched_setaffinity(
                            0,
                            std::mem::size_of::<libc::cpu_set_t>(),
                            &set,
                        );
                    }
                }
            }
            let mut last_avoid = _init_avoid;
            loop {
                let mut got = None;
                for _ in 0..128 {
                    match rx.try_recv() {
                        Ok(m) => {
                            got = Some(m);
                            break;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                    }
                }
                let msg = match got {
                    Some(m) => m,
                    None => match rx.recv() {
                        Ok(m) => m,
                        Err(_) => return,
                    },
                };
                let work = match msg {
                    WorkerMsg::DropPackets(packets) => {
                        put_pending_buf(packets);
                        continue;
                    }
                    WorkerMsg::SubmitMrt(work) => {
                        let work = *work;
                        ensure_worker_off_cpu(
                            work.caller_cpu,
                            &mut last_avoid,
                            work.lane,
                            &allowed,
                        );
                        match execute_mrt_work(&work) {
                            Ok((fence, reads)) => {
                                let MrtWork {
                                    depth,
                                    depth_publish,
                                    pending,
                                    write_slot,
                                    held_slot,
                                    worker_slot,
                                    done,
                                    ..
                                } = work;
                                let slot_cb = write_slot;
                                let held_cb = held_slot;
                                let pass_fence = fence.clone();
                                let initialized = depth.map(|p| p.initialized);
                                fence.on_complete(move |ok| {
                                    if ok && let Some(z) = initialized {
                                        z.publish(depth_publish);
                                    }
                                    release_write_slot(&slot_cb, ok);
                                    if let Some(s) = &held_cb {
                                        release_write_slot(s, ok);
                                    }
                                    drop(reads);
                                    done(ok);
                                });
                                worker_slot
                                    .finish(WorkerState::Submitted { fence: pass_fence });
                                put_pending_buf(pending);
                            }
                            Err(()) => {
                                let MrtWork {
                                    pending,
                                    write_slot,
                                    held_slot,
                                    worker_slot,
                                    done,
                                    ..
                                } = work;
                                release_write_slot(&write_slot, false);
                                if let Some(s) = &held_slot {
                                    release_write_slot(s, false);
                                }
                                worker_slot.finish(WorkerState::Failed);
                                done(false);
                                put_pending_buf(pending);
                            }
                        }
                        continue;
                    }
                    WorkerMsg::Submit(work) => *work,
                };
                ensure_worker_off_cpu(work.caller_cpu, &mut last_avoid, work.lane, &allowed);
                match execute_fbo_work(&work) {
                    Ok((fence, reads)) => {
                        let FboWork {
                            depth,
                            depth_publish,
                            pending,
                            rasters,
                            write_slot,
                            held_slot,
                            worker_slot,
                            done,
                            ..
                        } = work;
                        let slot_cb = write_slot;
                        let held_cb = held_slot;
                        let pass_fence = fence.clone();
                        let initialized = depth.map(|p| p.initialized);
                        fence.on_complete(move |ok| {
                            if ok && let Some(z) = initialized {
                                z.publish(depth_publish);
                            }
                            release_write_slot(&slot_cb, ok);
                            if let Some(s) = &held_cb {
                                release_write_slot(s, ok);
                            }
                            drop(reads);
                            done(ok);
                        });
                        worker_slot.finish(WorkerState::Submitted { fence: pass_fence });
                        put_pending_buf(pending);
                        put_rasters_buf(rasters);
                    }
                    Err(()) => {
                        let FboWork {
                            pending,
                            rasters,
                            write_slot,
                            held_slot,
                            worker_slot,
                            done,
                            ..
                        } = work;
                        release_write_slot(&write_slot, false);
                        if let Some(s) = &held_slot {
                            release_write_slot(s, false);
                        }
                        worker_slot.finish(WorkerState::Failed);
                        done(false);
                        put_pending_buf(pending);
                        put_rasters_buf(rasters);
                    }
                }
            }
        })
        .ok()?;
    Some(tx)
}

fn fbo_workers() -> Option<&'static [std::sync::mpsc::Sender<WorkerMsg>; 4]> {
    static WORKERS: std::sync::OnceLock<Option<[std::sync::mpsc::Sender<WorkerMsg>; 4]>> =
        std::sync::OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let w0 = spawn_fbo_worker(0)?;
            let w1 = spawn_fbo_worker(1)?;
            let w2 = spawn_fbo_worker(2)?;
            let w3 = spawn_fbo_worker(3)?;
            Some([w0, w1, w2, w3])
        })
        .as_ref()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) enum Mode {
    Off,
    Single,
    Pair,
    Batch,
}
impl Mode {
    pub(in crate::gl) fn select(diagnostic: bool, value: Option<&std::ffi::OsStr>) -> Self {
        match (diagnostic, value.and_then(|s| s.to_str())) {
            (true, Some("1")) => Self::Single,
            (true, Some("2")) => Self::Pair,
            (true, Some("batch")) => Self::Batch,
            _ => Self::Off,
        }
    }
}

// A reservation follows the allocation through PRIME aliases and is not
// recycled with a framebuffer name, texture level or GEM handle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Outputs {
    file: u64,
    color: u64,
    depth: Option<u64>,
}
impl Outputs {
    fn independent(self, other: Self) -> bool {
        self.file == other.file
            && self.color != other.color
            && self.depth != Some(other.color)
            && other.depth != Some(self.color)
            && (self.depth.is_none() || self.depth != other.depth)
    }
}

struct Pass {
    token: gpu_draw::Running,
    // None denotes a pass whose reads or writes need full serialization.
    outputs: Option<Outputs>,
    // Additional MRT color attachment reservation IDs beyond `outputs.color`.
    extra_outputs: Vec<u64>,
    fence: Option<g31_linux::Fence>,
    write_slot: Option<WriteSlot>,
    held_slot: Option<WriteSlot>,
    worker: Option<Arc<WorkerSlot>>,
    // Reservation IDs of producer planes whose ImageWrite leases were stolen
    // into this pass via GPU read-after-write chaining (`fs_wait`).
    extra_held: Vec<u64>,
    // Reservation IDs of non-host GPU planes this pass reads via ImageRead
    // (must finish before any subsequent pass acquires ImageWrite on them).
    reads: Vec<u64>,
    leases_transferred: bool,
    deferred_write: bool,
    held_deferred_steal: bool,
    superseded: bool,
}
impl Pass {
    fn wait_source(&self) -> Option<WaitSource> {
        if let Some(f) = &self.fence {
            Some(WaitSource::Ready(f.clone()))
        } else {
            self.worker
                .as_ref()
                .map(|slot| WaitSource::Pending(slot.clone()))
        }
    }
    fn outputs_contain(&self, id: u64) -> bool {
        self.outputs
            .is_some_and(|o| o.color == id || o.depth == Some(id))
            || self.extra_outputs.contains(&id)
    }
    fn outputs_independent(&self, next: Outputs, next_extra: &[u64]) -> bool {
        let Some(o) = self.outputs else {
            return false;
        };
        o.independent(next)
            && !self
                .extra_outputs
                .iter()
                .any(|&id| id == next.color || next.depth == Some(id) || next_extra.contains(&id))
            && !next_extra
                .iter()
                .any(|&id| o.color == id || o.depth == Some(id))
    }
    fn outputs_equal(&self, next: Outputs, next_extra: &[u64]) -> bool {
        self.outputs == Some(next) && self.extra_outputs.as_slice() == next_extra
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum DeferRead {
    None,
    All,
    DeferredWriteOnly,
}

#[allow(clippy::large_enum_variant)]
enum ReadChain {
    Chained(ChainedWrite, Vec<u64>),
    AllRetired,
    Cannot,
}

#[derive(Default)]
pub(super) struct Queue(VecDeque<Pass>);

impl Queue {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn push(&mut self, pass: Pass) {
        self.0.push_back(pass);
    }

    fn append(&mut self, mut other: Queue) {
        self.0.append(&mut other.0);
    }

    // Consume the shortest prefix that leaves a free slot and no conflict.
    #[cfg_attr(not(test), allow(dead_code))]
    fn prefix(&self, next: Option<Outputs>) -> usize {
        self.prefix_capped(next, 2)
    }

    fn prefix_capped(&self, next: Option<Outputs>, cap: usize) -> usize {
        self.prefix_capped_limit(next, &[], cap, MAX_CHAINED_INFLIGHT)
    }

    fn active_len(&self) -> usize {
        self.0.iter().filter(|p| !p.leases_transferred).count()
    }

    fn needs_drain(&self, active_cap: usize, total_cap: usize) -> bool {
        self.0.len() >= total_cap || self.active_len() >= active_cap
    }

    fn prefix_capped_mrt(&self, next: Option<Outputs>, next_extra: &[u64], cap: usize) -> usize {
        self.prefix_capped_limit(next, next_extra, cap, MAX_CHAINED_INFLIGHT)
    }

    fn prefix_capped_limit(
        &self,
        next: Option<Outputs>,
        next_extra: &[u64],
        cap: usize,
        chained_cap: usize,
    ) -> usize {
        let conflict = self.0.iter().rposition(|p| {
            !next.is_some_and(|b| p.outputs_independent(b, next_extra))
                || next.is_some_and(|n| {
                    p.extra_held.contains(&n.color)
                        || n.depth.is_some_and(|d| p.extra_held.contains(&d))
                        || next_extra.iter().any(|id| p.extra_held.contains(id))
                        || p.reads.contains(&n.color)
                        || n.depth.is_some_and(|d| p.reads.contains(&d))
                        || next_extra.iter().any(|id| p.reads.contains(id))
                })
        });
        let has_chained = self
            .0
            .iter()
            .any(|p| p.leases_transferred || !p.extra_held.is_empty());
        let total_cap = if cap >= MAX_INFLIGHT && has_chained {
            chained_cap.max(cap)
        } else {
            cap
        };
        let mut full = self.0.len().saturating_sub(total_cap.saturating_sub(1));
        let mut active_rem = self
            .0
            .iter()
            .skip(full)
            .filter(|p| !p.leases_transferred)
            .count();
        while active_rem >= cap && full < self.0.len() {
            if !self.0[full].leases_transferred {
                active_rem -= 1;
            }
            full += 1;
        }
        conflict.map_or(full, |i| (i + 1).max(full))
    }

    /// If one or more distinct in-flight passes produce the sampled GPU
    /// textures and own stealable `ImageWrite` + `Fence` (with no other active
    /// pass already holding any sampled texture in `extra_held`), steal their
    /// leases so the consumer can chain JS0 via `fs_waits` without stalling.
    fn steal_read_chain(&mut self, sampled: &[u64]) -> ReadChain {
        self.steal_read_chain_inner(sampled, DeferRead::None)
    }

    fn steal_read_chain_inner(&mut self, sampled: &[u64], defer_mode: DeferRead) -> ReadChain {
        if sampled.is_empty() {
            return ReadChain::AllRetired;
        }
        let mut match_idxs = [(0usize, false); 8];
        let mut match_len = 0usize;
        for (idx, p) in self.0.iter().enumerate() {
            let Some(out) = p.outputs else {
                return ReadChain::Cannot;
            };
            let touches_held = p.extra_held.iter().any(|id| sampled.contains(id));
            if touches_held {
                if p.held_slot.is_none()
                    || p.wait_source().is_none()
                    || match_len >= match_idxs.len()
                {
                    if trace_pp_win() {
                        eprintln!(
                            "TR_RD_WHY why=held hs={} hds={} ws={} ml={match_len} p_out={:?} eh={:?} samp={sampled:?}",
                            p.held_slot.is_some(), p.held_deferred_steal, p.wait_source().is_some(),
                            p.outputs.map(|o| (o.color, o.depth)), p.extra_held
                        );
                    }
                    return ReadChain::Cannot;
                }
                match_idxs[match_len] = (idx, true);
                match_len += 1;
            }
            if !p.leases_transferred && sampled.iter().any(|&id| p.outputs_contain(id)) {
                let produces_sampled = sampled.contains(&out.color)
                    || out.depth.is_some_and(|d| sampled.contains(&d))
                    || p.extra_outputs.iter().any(|id| sampled.contains(id));
                if !produces_sampled
                    || p.wait_source().is_none()
                    || p.write_slot.is_none()
                    || match_len >= match_idxs.len()
                {
                    if trace_pp_win() {
                        eprintln!(
                            "TR_RD_WHY why=prod ps={produces_sampled} ws={} wr={} ml={match_len} p_out={:?} samp={sampled:?}",
                            p.wait_source().is_some(), p.write_slot.is_some(),
                            p.outputs.map(|o| (o.color, o.depth))
                        );
                    }
                    return ReadChain::Cannot;
                }
                match_idxs[match_len] = (idx, false);
                match_len += 1;
            }
        }
        if match_len == 0 {
            return ReadChain::AllRetired;
        }
        let mut stolen: Vec<(usize, bool, Vec<g31_linux::ImageWrite>, WaitSource)> = Vec::new();
        let mut deferred: Vec<(usize, bool, WriteSlot, WaitSource)> = Vec::new();
        let mut retired: Vec<(usize, bool)> = Vec::new();
        for &(idx, from_held) in &match_idxs[..match_len] {
            let rollback = |passes: &std::collections::VecDeque<Pass>,
                            taken: Vec<(usize, bool, Vec<g31_linux::ImageWrite>, WaitSource)>| {
                for (si, was_held, leases, _) in taken {
                    let slot = if was_held {
                        passes[si].held_slot.as_ref().unwrap()
                    } else {
                        passes[si].write_slot.as_ref().unwrap()
                    };
                    restore_write_slot(slot, leases);
                }
            };
            let Some(slot_ref) = (if from_held {
                self.0[idx].held_slot.as_ref()
            } else {
                self.0[idx].write_slot.as_ref()
            }) else {
                rollback(&self.0, stolen);
                return ReadChain::Cannot;
            };
            let can_defer = match defer_mode {
                DeferRead::None => false,
                DeferRead::All => from_held || self.0[idx].deferred_write,
                DeferRead::DeferredWriteOnly => {
                    if from_held {
                        !self.0[idx].extra_held.is_empty()
                            && self.0[idx].extra_held.iter().all(|id| sampled.contains(id))
                    } else {
                        self.0[idx].deferred_write
                            && self.0[idx].outputs.is_some_and(|o| {
                                o.depth.is_none_or(|d| !sampled.contains(&d))
                                    && (self.0[idx].extra_outputs.is_empty()
                                        || (sampled.contains(&o.color)
                                            && self.0[idx]
                                                .extra_outputs
                                                .iter()
                                                .all(|id| sampled.contains(id))))
                            })
                    }
                }
            };
            if can_defer
                && self.0[idx].fence.is_none()
                && let Some(worker) = self.0[idx].worker.as_ref()
            {
                deferred.push((
                    idx,
                    from_held,
                    slot_ref.clone(),
                    WaitSource::Pending(worker.clone()),
                ));
                continue;
            }
            let wait_src = if from_held || self.0[idx].deferred_write {
                // Ensure a worker-offloaded pass has finished submitting (and
                // populating `write_slot` if deferred WAR) before taking its slot.
                let fence = match &self.0[idx].fence {
                    Some(f) => f.clone(),
                    None => {
                        let Some(f) = self.0[idx].worker.as_ref().and_then(|w| w.wait_submitted())
                        else {
                            rollback(&self.0, stolen);
                            return ReadChain::Cannot;
                        };
                        self.0[idx].fence = Some(f.clone());
                        f
                    }
                };
                WaitSource::Ready(fence)
            } else {
                let Some(ws) = self.0[idx].wait_source() else {
                    rollback(&self.0, stolen);
                    return ReadChain::Cannot;
                };
                ws
            };
            let slot = if from_held {
                self.0[idx].held_slot.as_ref().unwrap()
            } else {
                self.0[idx].write_slot.as_ref().unwrap()
            };
            let (taken, retired_ok) = if from_held && self.0[idx].held_deferred_steal {
                take_write_slot_ids(slot, &self.0[idx].extra_held)
            } else {
                take_write_slot(slot)
            };
            let Some(leases) = taken else {
                if retired_ok == Some(true) {
                    // Producer already completed and released its lease; skip without stalling.
                    retired.push((idx, from_held));
                    continue;
                }
                if trace_pp_win() {
                    eprintln!(
                        "TR_RD_WHY why=take_none from_held={from_held} ret={retired_ok:?} p_out={:?} samp={sampled:?}",
                        self.0[idx].outputs.map(|o| (o.color, o.depth))
                    );
                }
                rollback(&self.0, stolen);
                return ReadChain::Cannot;
            };
            stolen.push((idx, from_held, leases, wait_src));
        }
        for (idx, from_held) in retired {
            let prod = &mut self.0[idx];
            if from_held {
                prod.extra_held.clear();
            } else {
                prod.leases_transferred = true;
            }
        }
        if stolen.is_empty() && deferred.is_empty() {
            return ReadChain::AllRetired;
        }
        let mut all_leases = Vec::new();
        let mut all_waits = Vec::with_capacity(match_len);
        let mut held = Vec::new();
        for (idx, from_held, leases, wait_src) in stolen {
            let prod = &mut self.0[idx];
            prod.superseded = true;
            if from_held {
                all_leases.extend(leases);
                all_waits.push(wait_src);
                held.append(&mut prod.extra_held);
            } else {
                let out = prod.outputs.unwrap();
                prod.leases_transferred = true;
                all_leases.extend(leases);
                all_waits.push(wait_src);
                held.push(out.color);
                held.extend_from_slice(&prod.extra_outputs);
                if let Some(d) = out.depth {
                    held.push(d);
                }
            }
        }
        if deferred.is_empty() {
            let mut chain = ChainedWrite::new_read(all_leases, all_waits.remove(0));
            chain.fs_waits.extend(all_waits);
            return ReadChain::Chained(chain, held);
        }
        let mut def_list = Vec::with_capacity(deferred.len());
        for (idx, from_held, slot, wait_src) in deferred {
            let prod = &mut self.0[idx];
            prod.superseded = true;
            all_waits.push(wait_src);
            if from_held {
                let ids: Vec<u64> = std::mem::take(&mut prod.extra_held);
                prod.held_deferred_steal = true;
                def_list.push((slot, ids));
            } else {
                let out = prod.outputs.unwrap();
                prod.leases_transferred = true;
                let mut ids = Vec::with_capacity(
                    1 + prod.extra_outputs.len() + usize::from(out.depth.is_some()),
                );
                ids.push(out.color);
                ids.extend_from_slice(&prod.extra_outputs);
                if let Some(d) = out.depth {
                    ids.push(d);
                }
                def_list.push((slot, ids));
            }
        }
        ReadChain::Chained(
            ChainedWrite::new_read_deferred(all_leases, all_waits, def_list),
            held,
        )
    }

    /// True if every in-flight pass either is independent of `next` or writes
    /// the exact same local color/depth reservation(s) with a chainable lease.
    /// When `allow_add_depth` is true, also permits chaining onto a color-only
    /// pass whose depth attachment was absent (provided `next.depth` is idle).
    fn can_chain_same_fbo(&self, next: Outputs, next_extra: &[u64]) -> bool {
        self.can_chain_same_fbo_opts(next, next_extra, false)
    }

    fn can_chain_same_fbo_opts(
        &self,
        next: Outputs,
        next_extra: &[u64],
        allow_add_depth: bool,
    ) -> bool {
        let mut owner_idx = None;
        let mut depth_holder_idx = None;
        for (idx, p) in self.0.iter().enumerate() {
            if p.leases_transferred
                && owner_idx.is_none()
                && p.extra_held.is_empty()
                && p.reads.is_empty()
                && p.outputs.is_some_and(|o| o.file == next.file)
            {
                continue;
            }
            let color_or_read_conflict = p.extra_held.contains(&next.color)
                || next_extra.iter().any(|id| p.extra_held.contains(id))
                || p.reads.contains(&next.color)
                || next.depth.is_some_and(|d| p.reads.contains(&d))
                || next_extra.iter().any(|id| p.reads.contains(id));
            if color_or_read_conflict {
                return false;
            }
            if next.depth.is_some_and(|d| p.extra_held.contains(&d)) {
                if allow_add_depth
                    && next_extra.is_empty()
                    && depth_holder_idx.is_none()
                    && p.outputs.is_some_and(|o| o.file == next.file)
                    && p.held_slot.is_some()
                    && p.wait_source().is_some()
                {
                    depth_holder_idx = Some(idx);
                } else {
                    return false;
                }
            }
            if p.outputs_independent(next, next_extra) {
                continue;
            }
            if p.leases_transferred
                && owner_idx.is_none()
                && p.outputs.is_some_and(|o| o.file == next.file)
            {
                continue;
            }
            let same_or_add_depth = p.outputs_equal(next, next_extra)
                || (allow_add_depth
                    && next.depth.is_some()
                    && next_extra.is_empty()
                    && p.extra_outputs.is_empty()
                    && p.outputs.is_some_and(|o| {
                        o.file == next.file && o.color == next.color && o.depth.is_none()
                    }));
            if same_or_add_depth
                && !p.leases_transferred
                && owner_idx.is_none()
                && p.write_slot.is_some()
                && (p.fence.is_some() || p.worker.is_some())
            {
                owner_idx = Some(idx);
            } else {
                return false;
            }
        }
        let Some(oi) = owner_idx else {
            return false;
        };
        if depth_holder_idx.is_some()
            && !self.0[oi].outputs.is_some_and(|o| o.depth.is_none())
        {
            return false;
        }
        true
    }

    fn steal_chain(&mut self, next: Outputs, next_extra: &[u64]) -> Option<ChainedWrite> {
        self.steal_chain_with_depth(next, next_extra, None)
    }

    fn defer_same_fbo_chain(
        &mut self,
        next: Outputs,
        next_extra: &[u64],
    ) -> Option<(WriteSlot, WaitSource)> {
        let prev = self
            .0
            .iter_mut()
            .rev()
            .find(|p| !p.leases_transferred && p.outputs_equal(next, next_extra))?;
        if !prev.deferred_write || prev.fence.is_some() {
            return None;
        }
        let wait_src = prev.wait_source()?;
        let slot = prev.write_slot.clone()?;
        prev.leases_transferred = true;
        prev.superseded = true;
        Some((slot, wait_src))
    }

    fn steal_chain_with_depth(
        &mut self,
        next: Outputs,
        next_extra: &[u64],
        fresh_depth: Option<&g31_linux::Buffer>,
    ) -> Option<ChainedWrite> {
        let allow_add_depth =
            fresh_depth.is_some() && next.depth.is_some() && next_extra.is_empty();
        let prev_idx = self.0.iter().rposition(|p| {
            !p.leases_transferred
                && (p.outputs_equal(next, next_extra)
                    || (allow_add_depth
                        && p.extra_outputs.is_empty()
                        && p.outputs.is_some_and(|o| {
                            o.file == next.file && o.color == next.color && o.depth.is_none()
                        })))
        })?;
        let needs_depth =
            allow_add_depth && self.0[prev_idx].outputs.is_some_and(|o| o.depth.is_none());
        if needs_depth && fresh_depth.is_none() {
            return None;
        }
        let depth_holder_idx = if needs_depth {
            let d = next.depth.unwrap();
            self.0.iter().position(|p| p.extra_held.contains(&d))
        } else {
            None
        };
        let mut extra_depth_wait = None;
        if let Some(hi) = depth_holder_idx {
            let fence = match &self.0[hi].fence {
                Some(f) => f.clone(),
                None => {
                    let f = self.0[hi].worker.as_ref()?.wait_submitted()?;
                    self.0[hi].fence = Some(f.clone());
                    f
                }
            };
            extra_depth_wait = Some(WaitSource::Ready(fence));
        }
        if self.0[prev_idx].deferred_write && self.0[prev_idx].fence.is_none() {
            let f = self.0[prev_idx].worker.as_ref()?.wait_submitted()?;
            self.0[prev_idx].fence = Some(f);
        }
        let wait_src = self.0[prev_idx].wait_source()?;
        let prev_slot = self.0[prev_idx].write_slot.clone()?;
        let mut leases = {
            let mut g = prev_slot.lock().unwrap_or_else(|e| e.into_inner());
            let Some(l) = g.leases.take() else {
                if trace_pp_win() {
                    eprintln!(
                        "TR_HO_W site=steal_none out={} defw={}",
                        next.color, self.0[prev_idx].deferred_write
                    );
                }
                return None;
            };
            l
        };
        if needs_depth {
            let z = fresh_depth.unwrap();
            let depth_lease = if let Some(hi) = depth_holder_idx {
                let mut found = None;
                if let Some(hslot) = self.0[hi].held_slot.as_ref() {
                    let mut hg = hslot.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(hl) = hg.leases.as_mut() {
                        let mut keep = Vec::with_capacity(hl.len());
                        for w in hl.drain(..) {
                            if found.is_none() && w.owns(z) {
                                found = Some(w);
                            } else {
                                keep.push(w);
                            }
                        }
                        *hl = keep;
                    }
                }
                match found {
                    Some(dl) => Ok(dl),
                    None => z.begin_image_write(None),
                }
            } else {
                z.begin_image_write(None)
            };
            match depth_lease {
                Ok(dl) => {
                    leases.push(dl);
                    if let Some(hi) = depth_holder_idx {
                        let d = next.depth.unwrap();
                        self.0[hi].extra_held.retain(|&id| id != d);
                        self.0[hi].superseded = true;
                    }
                }
                Err(_) => {
                    restore_write_slot(&prev_slot, leases);
                    return None;
                }
            }
        }
        self.0[prev_idx].leases_transferred = true;
        self.0[prev_idx].superseded = true;
        let mut ch = ChainedWrite::new(leases, wait_src);
        if let Some(dw) = extra_depth_wait {
            ch.fs_waits.push(dw);
        }
        Some(ch)
    }

    /// True if a single downstream reader pass currently holds all of `next`'s
    /// color and depth leases in `extra_held`, with any earlier producer already
    /// chained into it, so the next write pass can chain JS0 (WAR) via `fs_wait`.
    fn can_chain_war(&self, next: Outputs, next_extra: &[u64]) -> bool {
        let mut holder_idx = None;
        for (idx, p) in self.0.iter().enumerate() {
            let Some(o) = p.outputs else {
                return false;
            };
            if o.file != next.file {
                return false;
            }
            if p.reads.contains(&next.color)
                || next.depth.is_some_and(|d| p.reads.contains(&d))
                || next_extra.iter().any(|id| p.reads.contains(id))
            {
                return false;
            }
            let holds_any = p.extra_held.contains(&next.color)
                || next.depth.is_some_and(|d| p.extra_held.contains(&d))
                || next_extra.iter().any(|id| p.extra_held.contains(id));
            if holds_any {
                if holder_idx.is_some()
                    || p.wait_source().is_none()
                    || p.held_slot.is_none()
                    || !p.outputs_independent(next, next_extra)
                {
                    return false;
                }
                holder_idx = Some(idx);
            }
        }
        let Some(h) = holder_idx else {
            return false;
        };
        for (idx, p) in self.0.iter().enumerate() {
            if idx == h || (idx < h && p.leases_transferred) {
                continue;
            }
            if !p.outputs_independent(next, next_extra) {
                return false;
            }
        }
        true
    }

    fn defer_war_chain(
        &mut self,
        next: Outputs,
        next_extra: &[u64],
    ) -> Option<(WriteSlot, WaitSource)> {
        if !self.can_chain_war(next, next_extra) {
            return None;
        }
        let holder = self.0.iter_mut().find(|p| {
            p.extra_held.contains(&next.color)
                || next.depth.is_some_and(|d| p.extra_held.contains(&d))
                || next_extra.iter().any(|id| p.extra_held.contains(id))
        })?;
        if holder.fence.is_some() {
            return None;
        }
        let wait_src = holder.wait_source()?;
        let slot = holder.held_slot.clone()?;
        holder
            .extra_held
            .retain(|&id| id != next.color && next.depth != Some(id) && !next_extra.contains(&id));
        holder.held_deferred_steal = true;
        holder.superseded = true;
        Some((slot, wait_src))
    }

    fn steal_war_chain(
        &mut self,
        next: Outputs,
        next_extra: &[u64],
        targets: &[&g31_linux::Buffer],
    ) -> Option<ChainedWrite> {
        if !self.can_chain_war(next, next_extra) {
            return None;
        }
        let holder = self.0.iter_mut().find(|p| {
            p.extra_held.contains(&next.color)
                || next.depth.is_some_and(|d| p.extra_held.contains(&d))
                || next_extra.iter().any(|id| p.extra_held.contains(id))
        })?;
        // Ensure a worker-offloaded reader has finished acquiring textures and
        // submitting its GPU ioctl before we take ownership of its held leases.
        let fence = match &holder.fence {
            Some(f) => f.clone(),
            None => {
                let f = holder.worker.as_ref()?.wait_submitted()?;
                holder.fence = Some(f.clone());
                f
            }
        };
        let wait_src = WaitSource::Ready(fence);
        let slot = holder.held_slot.as_ref()?;
        let want = targets.len();
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        let leases = guard.leases.as_mut()?;
        let mut stolen = Vec::with_capacity(want);
        let mut keep = Vec::with_capacity(leases.len());
        for w in leases.drain(..) {
            if targets.iter().any(|b| w.owns(b)) {
                stolen.push(w);
            } else {
                keep.push(w);
            }
        }
        let mut fresh = Vec::new();
        if stolen.len() < want {
            for &b in targets {
                if !stolen.iter().any(|w| w.owns(b)) {
                    match b.begin_image_write(None) {
                        Ok(lease) => fresh.push(lease),
                        Err(_) => {
                            for l in fresh {
                                l.complete();
                            }
                            keep.extend(stolen);
                            *leases = keep;
                            return None;
                        }
                    }
                }
            }
        }
        if stolen.len() + fresh.len() != want {
            for l in fresh {
                l.complete();
            }
            keep.extend(stolen);
            *leases = keep;
            return None;
        }
        *leases = keep;
        drop(guard);
        stolen.extend(fresh);
        holder
            .extra_held
            .retain(|&id| id != next.color && next.depth != Some(id) && !next_extra.contains(&id));
        holder.superseded = true;
        Some(ChainedWrite::new(stolen, wait_src))
    }

    fn wait(&self, count: usize) -> std::io::Result<()> {
        let start = std::time::Instant::now();
        let tr = trace_pp_win();
        for pass in self.0.iter().take(count) {
            pass.token.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
        }
        if tr && count > 0 {
            trace_pp_add(3, start.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    fn wait_all(&self) -> std::io::Result<()> {
        self.wait(self.0.len())
    }

    fn advance(&mut self, count: usize) -> std::io::Result<()> {
        if count > 0 {
            self.wait(count)?;
            self.0.drain(..count);
        }
        if self.0.is_empty() {
            return Ok(());
        }
        // Pop already-completed FIFO prefix in O(1), then scan the tail for
        // out-of-order completion or errors so a late failure never hides.
        let mut first_err = None;
        while let Some(front) = self.0.front() {
            match front.token.poll() {
                Ok(true) => {
                    self.0.pop_front();
                }
                Ok(false) => break,
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    break;
                }
            }
        }
        if self.0.len() > 1 && (count > 0 || gpu_draw::Running::any_failed() || self.active_len() >= MAX_INFLIGHT) {
            let mut any_tail_done = false;
            for pass in self.0.iter().skip(1) {
                match pass.token.poll() {
                    Ok(true) => any_tail_done = true,
                    Ok(false) => {}
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            }
            if any_tail_done {
                self.0.retain(|pass| match pass.token.poll() {
                    Ok(true) => false,
                    Ok(false) => true,
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        true
                    }
                });
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// These passes have left their framebuffers. They do not belong to the
/// current attachment's dirty mask or participate in its discard logic.
pub(in crate::gl) fn pending(c: &Binding) -> bool {
    c.inputs.open_batches.pending() || !c.inputs.detached.is_empty()
}

fn advance(c: &mut Binding, count: usize) -> Result<()> {
    if c.inputs.detached.advance(count).is_err() {
        lose(c);
        return Err(0x507);
    }
    Ok(())
}

pub(in crate::gl) fn ready(c: &mut Binding, wait: bool) -> Result<bool> {
    if wait {
        dispatch_batches(c)?;
    }
    if pending(c) {
        let count = if wait { c.inputs.detached.len() } else { 0 };
        advance(c, count)?;
    }
    Ok(!pending(c))
}
pub(in crate::gl) fn join(c: &mut Binding) -> Result<()> {
    ready(c, true).map(|_| ())
}

/// Texture selection can materialize a mip chain during draw recording,
/// before the next submission. Never wait while holding a texture lock.
pub(in crate::gl) fn before_sample(c: &Binding, unit: i32) -> Result<()> {
    if pending(c) && c.textures.needs_mip_sync(unit) {
        wait_mip_sync(c)?;
    }
    Ok(())
}

pub(in crate::gl) fn wait_mip_sync(c: &Binding) -> Result<()> {
    if lost(c) {
        return Err(0x507);
    }
    c.inputs.open_batches.finish()?;
    c.inputs.detached.wait_all().map_err(|_| 0x507u32)?;
    Ok(())
}

fn local_outputs(
    c: &Binding,
    device: &Device,
    color: &Plane,
    depth: Option<&Plane>,
) -> Option<Outputs> {
    if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || color.buffer.is_imported()
        || color.buffer.file_id() != device.id()
        || depth.is_some_and(|z| z.buffer.is_imported() || z.buffer.file_id() != device.id())
        || c.inputs.pending.iter().any(|p| {
            [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                .into_iter()
                .flatten()
                .chain(p.state.extra_textures.iter())
                .any(|s| !s.host_snapshot())
        })
    {
        return None;
    }
    Some(Outputs {
        file: device.id(),
        color: color.buffer.mapping().reservation,
        depth: depth.map(|z| z.buffer.mapping().reservation),
    })
}

fn local_outputs_all(
    c: &Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
    elide_zs: bool,
) -> Option<(Outputs, Vec<u64>)> {
    if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || depth.is_some_and(|z| z.buffer.is_imported() || z.buffer.file_id() != device.id())
    {
        return None;
    }
    let mut primary = None;
    let mut extra = Vec::new();
    for p in colors.iter().flatten() {
        if p.buffer.is_imported() || p.buffer.file_id() != device.id() {
            return None;
        }
        let id = p.buffer.mapping().reservation;
        if primary.is_none() {
            primary = Some(id);
        } else {
            extra.push(id);
        }
    }
    let color = primary?;
    Some((
        Outputs {
            file: device.id(),
            color,
            depth: (!elide_zs)
                .then_some(depth)
                .flatten()
                .map(|z| z.buffer.mapping().reservation),
        },
        extra,
    ))
}

pub(in crate::gl) fn eligible(c: &Binding) -> bool {
    let i = &c.inputs;
    let release = !cfg!(any(test, debug_assertions));
    let slots = written_slots(c);
    !lost(c)
        && i.flight.is_none()
        && !i.feedback_running()
        && i.queries.can_detach()
        && i.gpu_draw.is_none()
        && (i.clear.is_some() || release)
        && !i.pending.is_empty()
        && i.clears.is_empty()
        && i.barriers.is_empty()
        && (slots == 1 || (release && slots != 0))
        && i.pending.iter().all(|p| {
            p.occlusion.is_none()
                && p.generated.is_none()
                && !p.raster.expands()
                && (p.state.program.output_mask() == 1
                    || (release && p.state.program.output_mask() != 0))
        })
}

/// A decline precedes command construction. After a kernel submission
/// every failure is terminal and may not re-enter the ordered path.
pub(in crate::gl) fn submit(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> i32 {
    let release = !cfg!(any(test, debug_assertions));
    try_promote_leading_clear(c, colors, false, depth.is_some(), false);
    try_promote_fullscreen_clear(c, colors);
    let no_zs_use = release
        && depth.is_some_and(|p| !p.buffer.is_imported())
        && c.inputs.pending.iter().all(|p| !p.raster.uses_zs());
    let active_colors: usize = colors.iter().flatten().count();
    let multi_rt = colors[1..].iter().any(Option::is_some);
    let bad_color = active_colors == 0
        || (!release && multi_rt)
        || colors
            .iter()
            .flatten()
            .any(|p| p.samples != 0 || p.opaque() || p.bgra() || !valid_target(device, p));
    if bad_color || (!release && depth.is_some() && !c.inputs.reset_zs && !no_zs_use) {
        return g31_abi::FRAME_DECLINED;
    }
    let single_outputs = if !multi_rt && c.inputs.clear.is_some() {
        colors[0]
            .as_ref()
            .and_then(|color| local_outputs(c, device, color, depth))
    } else {
        None
    };
    if c.fbo_handoff == Mode::Batch
        && !multi_rt
        && c.inputs.server_waits.is_empty()
        && c.inputs.clear.is_some()
        && (depth.is_none() || c.inputs.reset_zs)
        && let (Some(key), Some(plane)) = (single_outputs, &colors[0])
    {
        match batch::append(c, device, key, plane, depth) {
            Ok(true) => return 0,
            Ok(false) => (),
            Err(OUT_OF_MEMORY) => return g31_abi::NO_MEMORY,
            Err(_) => {
                lose(c);
                return -1;
            }
        }
    }
    if dispatch_batches(c).is_err() {
        return -1;
    }
    if !multi_rt
        && colors[0].as_ref().is_some_and(|p| !p.rg16f())
        && let Some(code) = try_submit_offload(c, device, colors, depth)
    {
        return code;
    }
    if multi_rt
        && let Some(code) = try_submit_mrt_offload(c, device, colors, depth)
    {
        return code;
    }
    if !release && depth.is_some() && !c.inputs.reset_zs {
        return g31_abi::FRAME_DECLINED;
    }
    // Reap already-finished passes without stalling.
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return -1;
    }
    let cap = if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) {
        MAX_INFLIGHT
    } else {
        2
    };
    let elide_zs = release && depth.is_some() && no_zs_use;
    let eff_pair = if release {
        local_outputs_all(c, device, colors, depth, elide_zs)
    } else {
        single_outputs.map(|o| (o, Vec::new()))
    };
    let (outputs, extra_outputs) = match eff_pair {
        Some((o, extra)) => (Some(o), extra),
        None => (None, Vec::new()),
    };
    let mut sampled_ids = Vec::new();
    for p in &c.inputs.pending {
        for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
            .into_iter()
            .flatten()
            .chain(p.state.extra_textures.iter())
        {
            if let Some(id) = s.gpu_reservation()
                && !sampled_ids.contains(&id)
            {
                sampled_ids.push(id);
            }
        }
    }
    let feedback = outputs.is_some_and(|o| {
        sampled_ids.contains(&o.color)
            || o.depth.is_some_and(|d| sampled_ids.contains(&d))
            || extra_outputs.iter().any(|id| sampled_ids.contains(id))
    });
    let depth_chainable = depth.is_none()
        || c.inputs.reset_zs
        || elide_zs
        || (release && depth.is_some_and(|z| z.initialized.is_materialized()));
    let mut chained: Option<ChainedWrite> = None;
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        && !feedback
        && let Some(out) = outputs
        && (c.inputs.clear.is_some() || release)
        && depth_chainable
    {
        if c.inputs.detached.can_chain_same_fbo(out, &extra_outputs) {
            if c.inputs
                .detached
                .needs_drain(cap, MAX_CHAINED_INFLIGHT)
                && advance(c, 1).is_err()
            {
                return -1;
            }
            chained = c.inputs.detached.steal_chain(out, &extra_outputs);
        } else if c.inputs.detached.can_chain_war(out, &extra_outputs) {
            if c.inputs
                .detached
                .needs_drain(cap, MAX_CHAINED_INFLIGHT)
                && advance(c, 1).is_err()
            {
                return -1;
            }
            if let Some((src_slot, ws)) = c.inputs.detached.defer_war_chain(out, &extra_outputs) {
                let target_owned: Vec<g31_linux::Buffer> = colors
                    .iter()
                    .flatten()
                    .map(|p| p.buffer.clone())
                    .chain(
                        (!elide_zs)
                            .then_some(depth)
                            .flatten()
                            .map(|z| z.buffer.clone()),
                    )
                    .collect();
                chained = Some(ChainedWrite::new_war_deferred(src_slot, target_owned, ws));
            } else {
                let target_bufs: Vec<&g31_linux::Buffer> = colors
                    .iter()
                    .flatten()
                    .map(|p| &p.buffer)
                    .chain((!elide_zs).then_some(depth).flatten().map(|z| &z.buffer))
                    .collect();
                chained = c
                    .inputs
                    .detached
                    .steal_war_chain(out, &extra_outputs, &target_bufs);
            }
        }
    }
    if chained.is_none() {
        let prefix = c
            .inputs
            .detached
            .prefix_capped_mrt(outputs, &extra_outputs, cap);
        if advance(c, prefix).is_err() {
            return -1;
        }
    }
    let touches_sampled = !sampled_ids.is_empty()
        && c.inputs.detached.0.iter().any(|p| {
            p.outputs.is_none()
                || p.extra_held.iter().any(|id| sampled_ids.contains(id))
                || sampled_ids.iter().any(|&id| p.outputs_contain(id))
        });
    let mut extra_held = Vec::new();
    if touches_sampled {
        if !feedback && matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) {
            match c.inputs.detached.steal_read_chain(&sampled_ids) {
                ReadChain::Chained(mut read_chain, held_ids) => {
                    let read_leases = read_chain.take_read_leases();
                    let mut waits = std::mem::take(&mut read_chain.fs_waits);
                    let first_wait = waits.remove(0);
                    match &mut chained {
                        Some(ch) => {
                            ch.add_read(read_leases, first_wait);
                            ch.fs_waits.extend(waits);
                        }
                        None => {
                            let mut ch = ChainedWrite::new_read(read_leases, first_wait);
                            ch.fs_waits.extend(waits);
                            chained = Some(ch);
                        }
                    }
                    extra_held = held_ids;
                }
                ReadChain::AllRetired => {}
                ReadChain::Cannot => {
                    if let Some(ch) = chained.take()
                        && ch.finish_sync().is_err()
                    {
                        lose(c);
                        return -1;
                    }
                    let len = c.inputs.detached.len();
                    if advance(c, len).is_err() {
                        return -1;
                    }
                }
            }
        } else {
            if let Some(ch) = chained.take()
                && ch.finish_sync().is_err()
            {
                lose(c);
                return -1;
            }
            let len = c.inputs.detached.len();
            if advance(c, len).is_err() {
                return -1;
            }
        }
    }
    if device.is_lost() {
        drop(chained);
        lose(c);
        return -1;
    }
    let mut job = match submit_bound_with(c, device, colors, depth, false, false, &mut chained) {
        Ok(job) => job,
        Err(OUT_OF_MEMORY) => return g31_abi::NO_MEMORY,
        Err(0x507) => {
            lose(c);
            return -1;
        }
        Err(_) => {
            return g31_abi::INVALID_LAYOUT;
        }
    };
    if matches!(job, Flush::Rejected(g31_abi::BUSY)) && !c.inputs.detached.is_empty() {
        if let Some(ch) = chained.take()
            && ch.finish_sync().is_err()
        {
            lose(c);
            return -1;
        }
        extra_held.clear();
        let len = c.inputs.detached.len();
        if advance(c, len).is_err() {
            return -1;
        }
        let mut none = None;
        job = match submit_bound_with(c, device, colors, depth, false, false, &mut none) {
            Ok(job) => job,
            Err(OUT_OF_MEMORY) => return g31_abi::NO_MEMORY,
            Err(0x507) => {
                lose(c);
                return -1;
            }
            Err(_) => {
                return g31_abi::INVALID_LAYOUT;
            }
        };
    }
    let Flush::Active {
        fence,
        write,
        held,
        depth_publish,
        _reads,
    } = job
    else {
        let wt = trace_pp_win().then(std::time::Instant::now);
        let rc = job.wait(depth, || lose(c));
        if let Some(t) = wt {
            trace_pp_add(9, t.elapsed().as_micros() as u64);
        }
        return rc;
    };
    let (token, done) = gpu_draw::Running::pair();
    let write_slot: WriteSlot = new_write_slot(Some(write));
    if held.is_empty() {
        extra_held.clear();
    }
    let held_slot: Option<WriteSlot> = (!held.is_empty()).then(|| new_write_slot(Some(held)));
    let slot_cb = write_slot.clone();
    let held_cb = held_slot.clone();
    let initialized = if elide_zs {
        None
    } else {
        depth.map(|p| p.initialized.clone())
    };
    let pass_fence = fence.clone();
    fence.on_complete(move |ok| {
        if ok && let Some(z) = initialized {
            z.publish(depth_publish);
        }
        release_write_slot(&slot_cb, ok);
        if let Some(s) = &held_cb {
            release_write_slot(s, ok);
        }
        drop(_reads);
        done(ok);
    });
    let reads: Vec<u64> = sampled_ids
        .iter()
        .copied()
        .filter(|id| !extra_held.contains(id))
        .collect();
    c.inputs.detached.push(Pass {
        token,
        outputs,
        extra_outputs,
        fence: Some(pass_fence),
        write_slot: Some(write_slot),
        held_slot,
        worker: None,
        extra_held,
        reads,
        leases_transferred: false,
        deferred_write: false,
        held_deferred_steal: false,
        superseded: false,
    });
    0
}

/// Release-mode async offload of a self-contained FBO pass onto the dedicated
/// `g31-submit` worker thread. Acquires or steals all write leases on Core 0
/// before returning so GL context ownership and subsequent passes remain
/// strictly ordered while Core 1 builds descriptors, uploads, and submits.
fn try_submit_offload(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> Option<i32> {
    if cfg!(any(test, debug_assertions))
        || !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || c.force_tile_rows
        || !c.mesh_lists
        || !c.packed_triangles
        || c.batch_pool.is_none()
        || c.batch_encoder.is_some()
        || lost(c)
        || c.inputs.observed()
        || c.inputs.pending.is_empty()
        || c.inputs.pending.len() + c.inputs.clears.len() > g31_linux::MAX_PACKED_DRAWS
        || !c.inputs.barriers.is_empty()
    {
        return None;
    }
    let tr_on = trace_on();
    let ft0 = tr_on.then(std::time::Instant::now);
    let ndr = c.inputs.pending.len();
    let is_small = ndr < 8;
    let workers = fbo_workers()?;
    let dst = colors[0].as_ref()?;
    if dst.buffer.is_imported()
        || dst.buffer.file_id() != device.id()
        || depth.is_some_and(|z| z.buffer.is_imported() || z.buffer.file_id() != device.id())
    {
        return None;
    }
    let out = Outputs {
        file: device.id(),
        color: dst.buffer.mapping().reservation,
        depth: depth.map(|z| z.buffer.mapping().reservation),
    };
    if !c.inputs.clears.is_empty() {
        super::try_promote_leading_clear(c, colors, false, depth.is_some(), false);
    }
    if c.inputs.clear.is_none() {
        super::try_promote_fullscreen_clear(c, colors);
    }
    let keep_color = c.inputs.clear.is_none();
    let clears_touch_zs = c.inputs.clears.iter().any(|cl| cl.2 & 0x500 != 0);
    let mut any_uses_zs = false;
    let mut any_writes_zs_or_stencil = false;
    let mut ops = 0usize;
    let mut total_jobs = 0usize;
    let mut sampled_inline = [0u64; 8];
    let mut sampled_inline_len = 0usize;
    let mut sampled_spill: Option<Vec<u64>> = None;
    for p in &c.inputs.pending {
        any_uses_zs |= p.raster.uses_zs();
        any_writes_zs_or_stencil |= p.raster.writes_zs() || p.raster.uses_stencil();
        let prims = p.primitives();
        ops = ops.saturating_add(prims.saturating_mul(p.raster.passes()));
        total_jobs += if p.mesh() { 1 } else { prims.div_ceil(1024) };
        for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
            .into_iter()
            .flatten()
            .chain(p.state.extra_textures.iter())
        {
            if let Some(id) = s.gpu_reservation() {
                if let Some(vec) = sampled_spill.as_mut() {
                    if !vec.contains(&id) {
                        vec.push(id);
                    }
                } else if !sampled_inline[..sampled_inline_len].contains(&id) {
                    if sampled_inline_len < sampled_inline.len() {
                        sampled_inline[sampled_inline_len] = id;
                        sampled_inline_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(16);
                        v.extend_from_slice(&sampled_inline);
                        v.push(id);
                        sampled_spill = Some(v);
                    }
                }
            }
        }
    }
    let sampled_ids: &[u64] = match sampled_spill.as_deref() {
        Some(v) => v,
        None => &sampled_inline[..sampled_inline_len],
    };
    let no_zs_use = dst.samples == 0
        && depth.is_some_and(|p| !p.buffer.is_imported())
        && !clears_touch_zs
        && !any_uses_zs;
    let effective_reset_zs =
        c.inputs.reset_zs || depth.is_some_and(|p| p.initialized.uniform_clear().is_some());
    let prior_materialized = depth.is_some_and(|p| p.initialized.is_materialized());
    let restore_zs = depth.is_some()
        && !effective_reset_zs
        && !no_zs_use
        && prior_materialized
        && !indexed::strict_audit();
    let depth_only_restore = restore_zs && !clears_touch_zs && !any_writes_zs_or_stencil;
    let full_zs_restore = restore_zs && !depth_only_restore;
    if keep_color && indexed::strict_audit() {
        return None;
    }
    if depth.is_some() && !effective_reset_zs && !no_zs_use && !restore_zs {
        return None;
    }
    let preload_extra =
        usize::from(keep_color) + usize::from(restore_zs) + c.inputs.clears.len();
    if c.inputs.pending.len() + preload_extra > g31_linux::MAX_PACKED_DRAWS {
        return None;
    }
    if dst.bgra() && indexed::strict_audit() {
        return None;
    }
    if ops + preload_extra * 2 > g31_linux::MAX_MESH_PASS_TRIANGLES
        || total_jobs + preload_extra > g31_linux::MAX_PACKED_DRAWS
        || !c
            .inputs
            .prepare_arrays(ops, c.mesh_lists, c.trace_lists, c.packed_arrays)
    {
        return None;
    }
    let (has_depth, has_stencil) = c.frames.aspects();
    let attached = depth.is_some();
    let elide_zs = depth.is_some() && no_zs_use;
    let eff_outputs = Outputs {
        file: out.file,
        color: out.color,
        depth: if elide_zs { None } else { out.depth },
    };
    if sampled_ids.contains(&eff_outputs.color)
        || eff_outputs.depth.is_some_and(|d| sampled_ids.contains(&d))
    {
        return None;
    }
    let layout = stream::Layout {
        multi: false,
        flip_y: false,
        attached: attached && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: ops,
    };
    let mut rasters = take_rasters_buf(c.inputs.pending.len())?;
    let all_listable = c.inputs.pending.iter().all(|p| {
        if p.occlusion.is_some()
            || p.generated.is_some()
            || p.raster.expands()
            || p.raster.passes() != 1
            || p.state.program.output_mask() != 1
            || p.state.texture.is_some() != p.state.program.needs_sampled_image()
            || p.state
                .texture
                .as_ref()
                .is_some_and(|s| s.is_texel_buffer())
            || (p.indexed.is_some() && p.state.texture.is_some())
        {
            return false;
        }
        let Ok(st) = layout.raster(p, dst.size[1], 0) else {
            return false;
        };
        if !g31_linux::is_packable_draw(&p.state.program, &st) {
            return false;
        }
        rasters.push(st);
        true
    });
    if !all_listable {
        return None;
    }
    if g31_linux::Device::needs_fragment_bands(
        dst.size,
        c.inputs
            .pending
            .iter()
            .map(|p| (&*p.state.program, p.primitives() * p.raster.passes())),
    ) {
        return None;
    }
    let eff_depth_buf = (!elide_zs).then_some(depth).flatten().map(|z| &z.buffer);
    let ft1 = tr_on.then(std::time::Instant::now);
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let mut chained = None;
    let mut deferred_war: Option<(WriteSlot, [Option<g31_linux::Buffer>; 2])> = None;
    let mut deferred_war_wait: Option<WaitSource> = None;
    let active_cap = if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if c.inputs.had_server_wait {
        56
    } else {
        MAX_CHAINED_INFLIGHT
    };
    let same_ok = c.inputs.detached.can_chain_same_fbo_opts(
        eff_outputs,
        &[],
        eff_depth_buf.is_some(),
    );
    let war_ok = !same_ok && c.inputs.detached.can_chain_war(eff_outputs, &[]);
    if same_ok {
        if c.inputs.detached.needs_drain(active_cap, chained_cap) {
            let wt = trace_pp_win().then(std::time::Instant::now);
            let dl = c.inputs.detached.len();
            let al = c.inputs.detached.active_len();
            if advance(c, 1).is_err() {
                return Some(-1);
            }
            if let Some(t) = wt {
                let us = t.elapsed().as_micros();
                if us >= 500 {
                    eprintln!("TR_HO_W site=same_drain us={us} d={dl} a={al} out={}", eff_outputs.color);
                }
            }
        }
        if let Some((src_slot, ws)) = c.inputs.detached.defer_same_fbo_chain(eff_outputs, &[]) {
            deferred_war = Some((src_slot, [Some(dst.buffer.clone()), eff_depth_buf.cloned()]));
            deferred_war_wait = Some(ws);
        } else {
            chained = c
                .inputs
                .detached
                .steal_chain_with_depth(eff_outputs, &[], eff_depth_buf);
        }
    } else if war_ok {
        if c.inputs.detached.needs_drain(active_cap, chained_cap) {
            let wt = trace_pp_win().then(std::time::Instant::now);
            let dl = c.inputs.detached.len();
            let al = c.inputs.detached.active_len();
            if advance(c, 1).is_err() {
                return Some(-1);
            }
            if let Some(t) = wt {
                let us = t.elapsed().as_micros();
                if us >= 500 {
                    eprintln!("TR_HO_W site=war_drain us={us} d={dl} a={al} out={}", eff_outputs.color);
                }
            }
        }
        if let Some((src_slot, ws)) = c.inputs.detached.defer_war_chain(eff_outputs, &[]) {
            deferred_war = Some((src_slot, [Some(dst.buffer.clone()), eff_depth_buf.cloned()]));
            deferred_war_wait = Some(ws);
        } else {
            let mut target_arr = [&dst.buffer, &dst.buffer];
            let target_len = if let Some(z) = eff_depth_buf {
                target_arr[1] = z;
                2
            } else {
                1
            };
            chained =
                c.inputs
                    .detached
                    .steal_war_chain(eff_outputs, &[], &target_arr[..target_len]);
        }
    }
    if chained.is_none() && deferred_war.is_none() {
        let dlen = c.inputs.detached.0.len();
        let alen = c.inputs.detached.active_len();
        let prefix = c.inputs.detached.prefix_capped_limit(
            Some(eff_outputs),
            &[],
            active_cap,
            chained_cap,
        );
        let at0 = (trace_pp_win() && prefix > 0).then(std::time::Instant::now);
        let dbg_conf = if at0.is_some() {
            c.inputs.detached.0.iter().take(prefix).map(|p| {
                format!("({:?},lt={},eh={:?},rd={:?})", p.outputs.map(|o| (o.color, o.depth)), p.leases_transferred as u8, p.extra_held, p.reads)
            }).collect::<Vec<_>>().join(";")
        } else {
            String::new()
        };
        if advance(c, prefix).is_err() {
            return Some(-1);
        }
        if let Some(t) = at0 {
            let us = t.elapsed().as_micros();
            if us >= 1000 {
                eprintln!("TR_ADV out=({},{:?}) us={us} pfx={prefix} dlen={dlen} alen={alen} same={same_ok} war={war_ok} conf=[{dbg_conf}]", eff_outputs.color, eff_outputs.depth);
            }
        }
    }
    if device.is_lost() {
        drop(chained);
        lose(c);
        return Some(-1);
    }
    let ft2 = tr_on.then(std::time::Instant::now);
    let (write, mut fs_waits) = if let Some(mut ch) = chained {
        let leases = ch.take_target_leases();
        let waits = std::mem::take(&mut ch.fs_waits);
        (Some(leases), waits)
    } else if let Some(ws) = deferred_war_wait {
        (None, vec![ws])
    } else {
        let acquire = |d: Option<&Plane>| {
            let buffers = std::iter::once(&dst.buffer)
                .chain((!elide_zs).then_some(d).flatten().map(|z| &z.buffer));
            super::super::framebuffer::acquire_writes(buffers)
        };
        let leases = match acquire(depth) {
            Ok(w) => w,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock && !c.inputs.detached.is_empty() =>
            {
                let wt = trace_pp_win().then(std::time::Instant::now);
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    return Some(-1);
                }
                if let Some(t) = wt {
                    eprintln!("TR_HO_W site=acq_wb us={} d={len} out={}", t.elapsed().as_micros(), eff_outputs.color);
                }
                match acquire(depth) {
                    Ok(w) => w,
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        };
        (Some(leases), Vec::new())
    };
    let ft2b = tr_on.then(std::time::Instant::now);
    let touches_sampled = !sampled_ids.is_empty()
        && c.inputs.detached.0.iter().any(|p| {
            p.outputs.is_none()
                || p.extra_held.iter().any(|id| sampled_ids.contains(id))
                || (!p.leases_transferred && sampled_ids.iter().any(|&id| p.outputs_contain(id)))
        });
    let (mut held_slot, mut extra_held, deferred_reads, deferred_skip_ids) = if touches_sampled {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(sampled_ids, DeferRead::DeferredWriteOnly)
        {
            ReadChain::Chained(mut read_chain, mut held_ids) => {
                let held_leases = read_chain.take_read_leases();
                let raw_def = read_chain.take_deferred_reads();
                let mut def_reads = Vec::with_capacity(raw_def.len());
                let mut def_skip = Vec::with_capacity(raw_def.len());
                let mut missing_buf = false;
                let mut def_held = Vec::with_capacity(raw_def.len() * 2);
                for (slot, ids) in raw_def {
                    if ids.is_empty() {
                        missing_buf = true;
                        break;
                    }
                    let mut bufs = Vec::with_capacity(ids.len());
                    for &id in &ids {
                        def_held.push(id);
                        if !sampled_ids.contains(&id) {
                            // Unsampled companion output (e.g. producer depth):
                            // tracked in `extra_held` for WAR ordering and
                            // transferred if still live, without needing a
                            // fresh re-acquire if the producer already retired.
                            continue;
                        }
                        let found = c.inputs.pending.iter().find_map(|p| {
                            [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                                .into_iter()
                                .flatten()
                                .chain(p.state.extra_textures.iter())
                                .find_map(|s| {
                                    s.gpu_buffer()
                                        .filter(|b| b.mapping().reservation == id)
                                        .cloned()
                                })
                        });
                        if let Some(buf) = found {
                            bufs.push(buf);
                            def_skip.push(id);
                        } else {
                            missing_buf = true;
                            break;
                        }
                    }
                    if missing_buf {
                        break;
                    }
                    def_reads.push((slot, bufs, ids));
                }
                if missing_buf {
                    drop(held_leases);
                    drop(write);
                    lose(c);
                    return Some(-1);
                }
                fs_waits.extend(std::mem::take(&mut read_chain.fs_waits));
                held_ids.extend_from_slice(&def_held);
                let slot = (!held_leases.is_empty() || !def_reads.is_empty())
                    .then(|| new_write_slot((!held_leases.is_empty()).then_some(held_leases)));
                (slot, held_ids, def_reads, def_skip)
            }
            ReadChain::AllRetired => (None, Vec::new(), Vec::new(), Vec::new()),
            ReadChain::Cannot => {
                // Drain remaining passes; first wait on any target wait fences before completing leases.
                for w in &fs_waits {
                    let Ok(f) = w.resolve() else {
                        drop(write);
                        lose(c);
                        return Some(-1);
                    };
                    if f.wait(TIMEOUT).is_err() {
                        drop(write);
                        lose(c);
                        return Some(-1);
                    }
                }
                fs_waits.clear();
                let wt = trace_pp_win().then(std::time::Instant::now);
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    if let Some(leases) = write {
                        for lease in leases {
                            lease.complete();
                        }
                    }
                    return Some(-1);
                }
                if let Some(t) = wt {
                    eprintln!("TR_HO_W site=rd_cannot us={} d={len} out={} samp={sampled_ids:?}", t.elapsed().as_micros(), eff_outputs.color);
                }
                (None, Vec::new(), Vec::new(), Vec::new())
            }
        }
    } else {
        (None, Vec::new(), Vec::new(), Vec::new())
    };
    // Claim idle recently-rendered private FBO textures sampled by this pass
    // via an owned `ImageWrite` lease (mirroring `submit_default_async`) so a
    // subsequent pass writing the same FBO can WAR-chain instead of stalling
    // on `ImageRead` retirement while gated on a server-wait fence.
    if !sampled_ids.is_empty()
        && sampled_ids.len() <= 4
        && sampled_ids
            .iter()
            .any(|id| !extra_held.contains(id) && !deferred_skip_ids.contains(id))
    {
        for p in &c.inputs.pending {
            for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                .into_iter()
                .flatten()
                .chain(p.state.extra_textures.iter())
            {
                if let Some(buf) = s.gpu_buffer()
                    && !buf.is_imported()
                    && buf.file_id() == device.id()
                {
                    let id = buf.mapping().reservation;
                    if c.inputs.is_recent_fbo(id)
                        && id != eff_outputs.color
                        && eff_outputs.depth != Some(id)
                        && !extra_held.contains(&id)
                        && !deferred_skip_ids.contains(&id)
                        && !c.inputs.detached.0.iter().any(|dp| {
                            dp.extra_held.contains(&id)
                                || dp.reads.contains(&id)
                                || (!dp.leases_transferred && dp.outputs_contain(id))
                        })
                        && let Ok(lease) = buf.begin_image_write(None)
                    {
                        match held_slot.as_ref() {
                            Some(slot) => {
                                let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
                                g.leases.get_or_insert_with(Vec::new).push(lease);
                            }
                            None => held_slot = Some(new_write_slot(Some(vec![lease]))),
                        }
                        extra_held.push(id);
                    }
                }
            }
        }
    }
    let ft3 = tr_on.then(std::time::Instant::now);
    let (clear_depth, clear_stencil) = if restore_zs {
        (1.0, 0)
    } else if c.inputs.reset_zs {
        (c.inputs.depth, c.inputs.stencil)
    } else if let Some((d, s)) = depth.and_then(|p| p.initialized.uniform_clear()) {
        (d, s)
    } else {
        (c.inputs.depth, c.inputs.stencil)
    };
    let depth_publish = if elide_zs {
        if effective_reset_zs {
            super::super::framebuffer::DepthPublish::UniformClear(clear_depth, clear_stencil)
        } else {
            super::super::framebuffer::DepthPublish::Keep
        }
    } else if depth_only_restore {
        super::super::framebuffer::DepthPublish::Keep
    } else {
        super::super::framebuffer::DepthPublish::Materialized
    };
    let lane = if is_small {
        let l = if c.fbo_small_lane == 0 { 1 } else { 3 };
        c.fbo_small_lane ^= 1;
        l
    } else {
        let l = if c.fbo_large_lane == 0 { 0 } else { 2 };
        c.fbo_large_lane ^= 1;
        l
    };
    let tx = &workers[lane];
    let worker_pool = c.fbo_worker_pools[lane]
        .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling())
        .clone();
    let clear_rgba = c.inputs.clear.map_or([0; 4], u32::to_le_bytes);
    let pending = std::mem::replace(&mut c.inputs.pending, take_pending_buf());
    let clears = std::mem::take(&mut c.inputs.clears);
    c.inputs.submitted(true);
    let (token, done) = gpu_draw::Running::pair();
    let worker_slot = WorkerSlot::new();
    let has_deferred_war = deferred_war.is_some();
    let has_deferred_rd = !deferred_skip_ids.is_empty();
    let write_slot: WriteSlot = new_write_slot(write);
    let no_clears = clears.is_empty();
    let Ok(server_waits) = super::active_server_waits(c, device.id()) else {
        release_write_slot(&write_slot, false);
        if let Some(s) = &held_slot {
            release_write_slot(s, false);
        }
        return Some(-1);
    };
    let work = FboWork {
        device: device.clone(),
        pool: worker_pool,
        forward_pixels: c.forward_pixels && !keep_color && !restore_zs && no_clears,
        dst: dst.clone(),
        depth: depth.cloned(),
        elide_zs,
        keep_color,
        depth_only_restore,
        full_zs_restore,
        clear_rgba,
        clear_depth,
        clear_stencil,
        depth_publish,
        layout,
        rasters,
        pending,
        clears,
        write_slot: write_slot.clone(),
        held_slot: held_slot.clone(),
        deferred_war,
        deferred_reads: Mutex::new(deferred_reads),
        deferred_skip_ids,
        deferred_read_owned: Mutex::new(Vec::new()),
        fs_waits,
        server_waits,
        worker_slot: worker_slot.clone(),
        done: Box::new(done),
        caller_cpu: current_cpu(),
        lane,
    };
    if tx.send(WorkerMsg::Submit(Box::new(work))).is_err() {
        lose(c);
        return Some(-1);
    }
    if let (Some(a), Some(b), Some(c_), Some(cb), Some(d)) = (ft0, ft1, ft2, ft2b, ft3) {
        trace_pp_add(15, a.elapsed().as_micros() as u64);
        static PREV_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static WN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static T_BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let now_us = T_BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64;
        let dt = now_us.saturating_sub(PREV_US.swap(now_us, std::sync::atomic::Ordering::Relaxed));
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if (600..620).contains(&k) || (trace_pp_win() && WN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30) {
            eprintln!("TR_OFF dt={dt} cpu={} lane={lane} dr={ndr} out={} tot={} prep={} adv={} acq={} rd={} send={} dw={} drd={}",
                current_cpu(), eff_outputs.color, a.elapsed().as_micros(), (b-a).as_micros(), (c_-b).as_micros(), (cb-c_).as_micros(), (d-cb).as_micros(), d.elapsed().as_micros(),
                has_deferred_war as u8, has_deferred_rd as u8);
        }
    }
    let reads: Vec<u64> = sampled_ids
        .iter()
        .copied()
        .filter(|id| !extra_held.contains(id))
        .collect();
    c.inputs.record_fbo_output(eff_outputs.color);
    if let Some(d) = eff_outputs.depth {
        c.inputs.record_fbo_output(d);
    }
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(eff_outputs),
        extra_outputs: Vec::new(),
        fence: None,
        write_slot: Some(write_slot),
        held_slot,
        worker: Some(worker_slot),
        extra_held,
        reads,
        leases_transferred: false,
        deferred_write: has_deferred_war,
        held_deferred_steal: false,
        superseded: false,
    });
    Some(0)
}

/// Release-mode async offload of a self-contained MRT FBO pass onto the large
/// worker lanes so Pass 1 (MRT G-buffer write) overlaps Pass 2 (resolve) and
/// Pass 3 (composite/blit) across CPU cores without blocking the main thread.
fn try_submit_mrt_offload(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> Option<i32> {
    if cfg!(any(test, debug_assertions))
        || !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || c.force_tile_rows
        || c.batch_pool.is_none()
        || c.batch_encoder.is_some()
        || lost(c)
        || c.inputs.observed()
        || c.inputs.pending.is_empty()
        || !c.inputs.barriers.is_empty()
        || indexed::strict_audit()
    {
        return None;
    }
    let workers = fbo_workers()?;
    let count = colors.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
    if count < 2 {
        return None;
    }
    let dst = colors.iter().flatten().next()?;
    if dst.samples != 0 {
        return None;
    }
    let clears_touch_zs = c.inputs.clears.iter().any(|cl| cl.2 & 0x500 != 0);
    let mut any_uses_zs = false;
    let mut ops = 0usize;
    let mut sampled_inline = [0u64; 8];
    let mut sampled_inline_len = 0usize;
    let mut sampled_spill: Option<Vec<u64>> = None;
    for p in &c.inputs.pending {
        any_uses_zs |= p.raster.uses_zs();
        let prims = p.primitives();
        ops = ops.saturating_add(prims.saturating_mul(p.raster.passes()));
        for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
            .into_iter()
            .flatten()
            .chain(p.state.extra_textures.iter())
        {
            if let Some(id) = s.gpu_reservation() {
                if let Some(vec) = sampled_spill.as_mut() {
                    if !vec.contains(&id) {
                        vec.push(id);
                    }
                } else if !sampled_inline[..sampled_inline_len].contains(&id) {
                    if sampled_inline_len < sampled_inline.len() {
                        sampled_inline[sampled_inline_len] = id;
                        sampled_inline_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(16);
                        v.extend_from_slice(&sampled_inline);
                        v.push(id);
                        sampled_spill = Some(v);
                    }
                }
            }
        }
    }
    let sampled_ids: &[u64] = match sampled_spill.as_deref() {
        Some(v) => v,
        None => &sampled_inline[..sampled_inline_len],
    };
    let no_zs_use = depth.is_some_and(|p| !p.buffer.is_imported())
        && !clears_touch_zs
        && !any_uses_zs;
    let elide_zs = depth.is_some() && no_zs_use;
    let effective_reset_zs =
        c.inputs.reset_zs || depth.is_some_and(|p| p.initialized.uniform_clear().is_some());
    let prior_materialized = depth.is_some_and(|p| p.initialized.is_materialized());
    let restore = depth.is_some() && !effective_reset_zs && !elide_zs;
    if restore && !prior_materialized {
        return None;
    }
    let (eff_outputs, extra_outputs) = local_outputs_all(c, device, colors, depth, elide_zs)?;
    if sampled_ids.contains(&eff_outputs.color)
        || eff_outputs.depth.is_some_and(|d| sampled_ids.contains(&d))
        || extra_outputs.iter().any(|id| sampled_ids.contains(id))
    {
        return None;
    }
    if ops > g31_linux::MAX_MESH_PASS_TRIANGLES {
        return None;
    }
    let (has_depth, has_stencil) = c.frames.aspects();
    let layout = stream::Layout {
        multi: true,
        flip_y: false,
        attached: depth.is_some() && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: ops.saturating_add(c.inputs.clears.len()),
    };
    let all_valid = c.inputs.pending.iter().all(|p| {
        p.occlusion.is_none()
            && p.generated.is_none()
            && !p.raster.expands()
            && p.raster.passes() == 1
            && p.state
                .texture
                .as_ref()
                .is_none_or(|s| !s.is_texel_buffer())
            && layout.raster(p, dst.size[1], 0).is_ok()
            && p.fallback_extra().is_ok()
    }) && c.inputs.clears.iter().all(|(_, state, mask, color)| {
        state
            .rect_clear(dst.size[1], false, layout.attached, *mask, *color)
            .is_ok()
    });
    if !all_valid {
        return None;
    }
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let active_cap = if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if c.inputs.had_server_wait {
        56
    } else {
        MAX_CHAINED_INFLIGHT
    };
    let mut chained = None;
    let mut deferred_war: Option<(WriteSlot, Vec<g31_linux::Buffer>)> = None;
    let mut deferred_war_wait: Option<WaitSource> = None;
    let same_ok = c
        .inputs
        .detached
        .can_chain_same_fbo(eff_outputs, &extra_outputs);
    let war_ok = !same_ok
        && c.inputs
            .detached
            .can_chain_war(eff_outputs, &extra_outputs);
    if same_ok {
        if c.inputs.detached.needs_drain(active_cap, chained_cap) && advance(c, 1).is_err() {
            return Some(-1);
        }
        if let Some((src_slot, ws)) = c
            .inputs
            .detached
            .defer_same_fbo_chain(eff_outputs, &extra_outputs)
        {
            let target_owned: Vec<g31_linux::Buffer> = colors
                .iter()
                .flatten()
                .map(|p| p.buffer.clone())
                .chain((!elide_zs).then_some(depth).flatten().map(|z| z.buffer.clone()))
                .collect();
            deferred_war = Some((src_slot, target_owned));
            deferred_war_wait = Some(ws);
        } else {
            chained = c.inputs.detached.steal_chain(eff_outputs, &extra_outputs);
        }
    } else if war_ok {
        if c.inputs.detached.needs_drain(active_cap, chained_cap) && advance(c, 1).is_err() {
            return Some(-1);
        }
        if let Some((src_slot, ws)) = c
            .inputs
            .detached
            .defer_war_chain(eff_outputs, &extra_outputs)
        {
            let target_owned: Vec<g31_linux::Buffer> = colors
                .iter()
                .flatten()
                .map(|p| p.buffer.clone())
                .chain((!elide_zs).then_some(depth).flatten().map(|z| z.buffer.clone()))
                .collect();
            deferred_war = Some((src_slot, target_owned));
            deferred_war_wait = Some(ws);
        } else {
            let target_bufs: Vec<&g31_linux::Buffer> = colors
                .iter()
                .flatten()
                .map(|p| &p.buffer)
                .chain((!elide_zs).then_some(depth).flatten().map(|z| &z.buffer))
                .collect();
            chained =
                c.inputs
                    .detached
                    .steal_war_chain(eff_outputs, &extra_outputs, &target_bufs);
        }
    }
    if chained.is_none() && deferred_war.is_none() {
        let prefix = c.inputs.detached.prefix_capped_limit(
            Some(eff_outputs),
            &extra_outputs,
            active_cap,
            chained_cap,
        );
        if advance(c, prefix).is_err() {
            return Some(-1);
        }
    }
    if device.is_lost() {
        drop(chained);
        lose(c);
        return Some(-1);
    }
    let (write, mut fs_waits) = if let Some(mut ch) = chained {
        let leases = ch.take_target_leases();
        let waits = std::mem::take(&mut ch.fs_waits);
        (Some(leases), waits)
    } else if let Some(ws) = deferred_war_wait {
        (None, vec![ws])
    } else {
        let acquire = || {
            let buffers = colors
                .iter()
                .flatten()
                .map(|p| &p.buffer)
                .chain((!elide_zs).then_some(depth).flatten().map(|z| &z.buffer));
            super::super::framebuffer::acquire_writes(buffers)
        };
        let leases = match acquire() {
            Ok(w) => w,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock && !c.inputs.detached.is_empty() =>
            {
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    return Some(-1);
                }
                match acquire() {
                    Ok(w) => w,
                    Err(_) => return None,
                }
            }
            Err(_) => return None,
        };
        (Some(leases), Vec::new())
    };
    let touches_sampled = !sampled_ids.is_empty()
        && c.inputs.detached.0.iter().any(|p| {
            p.outputs.is_none()
                || p.extra_held.iter().any(|id| sampled_ids.contains(id))
                || (!p.leases_transferred && sampled_ids.iter().any(|&id| p.outputs_contain(id)))
        });
    let (held_slot, extra_held, deferred_reads, deferred_skip_ids) = if touches_sampled {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(sampled_ids, DeferRead::DeferredWriteOnly)
        {
            ReadChain::Chained(mut read_chain, mut held_ids) => {
                let held_leases = read_chain.take_read_leases();
                let raw_def = read_chain.take_deferred_reads();
                let mut def_reads = Vec::with_capacity(raw_def.len());
                let mut def_skip = Vec::with_capacity(raw_def.len());
                let mut missing_buf = false;
                let mut def_held = Vec::with_capacity(raw_def.len() * 2);
                for (slot, ids) in raw_def {
                    if ids.is_empty() {
                        missing_buf = true;
                        break;
                    }
                    let mut bufs = Vec::with_capacity(ids.len());
                    for &id in &ids {
                        def_held.push(id);
                        if !sampled_ids.contains(&id) {
                            continue;
                        }
                        let found = c.inputs.pending.iter().find_map(|p| {
                            [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                                .into_iter()
                                .flatten()
                                .chain(p.state.extra_textures.iter())
                                .find_map(|s| {
                                    s.gpu_buffer()
                                        .filter(|b| b.mapping().reservation == id)
                                        .cloned()
                                })
                        });
                        if let Some(buf) = found {
                            bufs.push(buf);
                            def_skip.push(id);
                        } else {
                            missing_buf = true;
                            break;
                        }
                    }
                    if missing_buf {
                        break;
                    }
                    def_reads.push((slot, bufs, ids));
                }
                if missing_buf {
                    drop(held_leases);
                    drop(write);
                    lose(c);
                    return Some(-1);
                }
                fs_waits.extend(std::mem::take(&mut read_chain.fs_waits));
                held_ids.extend_from_slice(&def_held);
                let slot = (!held_leases.is_empty() || !def_reads.is_empty())
                    .then(|| new_write_slot((!held_leases.is_empty()).then_some(held_leases)));
                (slot, held_ids, def_reads, def_skip)
            }
            ReadChain::AllRetired => (None, Vec::new(), Vec::new(), Vec::new()),
            ReadChain::Cannot => {
                for w in &fs_waits {
                    let Ok(f) = w.resolve() else {
                        drop(write);
                        lose(c);
                        return Some(-1);
                    };
                    if f.wait(TIMEOUT).is_err() {
                        drop(write);
                        lose(c);
                        return Some(-1);
                    }
                }
                fs_waits.clear();
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    if let Some(leases) = write {
                        for lease in leases {
                            lease.complete();
                        }
                    }
                    return Some(-1);
                }
                (None, Vec::new(), Vec::new(), Vec::new())
            }
        }
    } else {
        (None, Vec::new(), Vec::new(), Vec::new())
    };
    let (clear_depth, clear_stencil) = if restore {
        (1.0, 0)
    } else if c.inputs.reset_zs {
        (c.inputs.depth, c.inputs.stencil)
    } else if let Some((d, s)) = depth.and_then(|p| p.initialized.uniform_clear()) {
        (d, s)
    } else {
        (c.inputs.depth, c.inputs.stencil)
    };
    let depth_publish = if elide_zs {
        if effective_reset_zs {
            super::super::framebuffer::DepthPublish::UniformClear(clear_depth, clear_stencil)
        } else {
            super::super::framebuffer::DepthPublish::Keep
        }
    } else {
        super::super::framebuffer::DepthPublish::Materialized
    };
    let lane = if c.fbo_large_lane == 0 { 0 } else { 2 };
    c.fbo_large_lane ^= 1;
    let tx = &workers[lane];
    let worker_pool = c.fbo_worker_pools[lane]
        .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling())
        .clone();
    let clear = c.inputs.clear;
    let pending = std::mem::replace(&mut c.inputs.pending, take_pending_buf());
    let clears = std::mem::take(&mut c.inputs.clears);
    c.inputs.submitted(true);
    let (token, done) = gpu_draw::Running::pair();
    let worker_slot = WorkerSlot::new();
    let has_deferred_war = deferred_war.is_some();
    let write_slot: WriteSlot = new_write_slot(write);
    let Ok(server_waits) = super::active_server_waits(c, device.id()) else {
        release_write_slot(&write_slot, false);
        if let Some(s) = &held_slot {
            release_write_slot(s, false);
        }
        return Some(-1);
    };
    let work = MrtWork {
        device: device.clone(),
        pool: worker_pool,
        colors: colors.clone(),
        count,
        depth: depth.cloned(),
        elide_zs,
        restore,
        clear,
        clear_depth,
        clear_stencil,
        depth_publish,
        layout,
        pending,
        clears,
        write_slot: write_slot.clone(),
        held_slot: held_slot.clone(),
        deferred_war,
        deferred_reads: Mutex::new(deferred_reads),
        deferred_skip_ids,
        deferred_read_owned: Mutex::new(Vec::new()),
        fs_waits,
        server_waits,
        worker_slot: worker_slot.clone(),
        done: Box::new(done),
        caller_cpu: current_cpu(),
        lane,
    };
    if tx.send(WorkerMsg::SubmitMrt(Box::new(work))).is_err() {
        lose(c);
        return Some(-1);
    }
    let reads: Vec<u64> = sampled_ids
        .iter()
        .copied()
        .filter(|id| !extra_held.contains(id))
        .collect();
    c.inputs.record_fbo_output(eff_outputs.color);
    for &id in &extra_outputs {
        c.inputs.record_fbo_output(id);
    }
    if let Some(d) = eff_outputs.depth {
        c.inputs.record_fbo_output(d);
    }
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(eff_outputs),
        extra_outputs,
        fence: None,
        write_slot: Some(write_slot),
        held_slot,
        worker: Some(worker_slot),
        extra_held,
        reads,
        leases_transferred: false,
        deferred_write: has_deferred_war,
        held_deferred_steal: false,
        superseded: false,
    });
    Some(0)
}

/// Release-mode pipelined submission for default-framebuffer swaps: chains
/// JS0 directly onto an in-flight render-to-texture producer (`fs_wait`) and
/// detaches completion onto `c.inputs.detached` so CPU frame recording and
/// kernel KMS `dma_resv` synchronization overlap GPU execution.
pub(super) fn submit_default_async(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> Option<i32> {
    if cfg!(any(test, debug_assertions))
        || c.fbo_handoff == Mode::Off
        || c.trace_lists
        || lost(c)
        || c.inputs.flight.is_some()
        || c.inputs.feedback_running()
        || !c.inputs.queries.can_detach()
        || c.inputs.gpu_draw.is_some()
    {
        return None;
    }
    if !has_work(c) {
        if c.inputs.detached.is_empty() {
            return None;
        }
        if dispatch_batches(c).is_err()
            || storage::progress_storage_only(c, true).is_err()
            || advance(c, 0).is_err()
        {
            return Some(-1);
        }
        return Some(0);
    }
    let dst = colors[0].as_ref()?;
    if dst.samples != 0 || !valid_target(device, dst) {
        return None;
    }
    let zs_prior_dead = depth.is_some_and(|p| !p.initialized.is_materialized());
    super::try_promote_leading_clear(c, colors, true, depth.is_some(), zs_prior_dead);
    super::try_promote_fullscreen_clear(c, colors);
    let strict = indexed::strict_audit();
    if c.inputs.pending.is_empty()
        || (strict && (c.inputs.clear.is_none() || !c.inputs.clears.is_empty()))
        || !c.inputs.barriers.is_empty()
        || c.inputs.observed()
        || c.inputs.pending.iter().any(|p| {
            p.generated.is_some() || p.raster.expands() || p.state.program.output_mask() != 1
        })
    {
        if trace_pp_win() {
            static DN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if DN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                let exp = c.inputs.pending.iter().any(|p| p.generated.is_some() || p.raster.expands() || p.state.program.output_mask() != 1);
                let c0 = c.inputs.clears.first().map(|cl| (cl.0, cl.2, cl.1.color_mask(0), cl.1.scissor_box(), cl.1.depth_write(), cl.1.stencil_write_mask()));
                eprintln!("TR_DEF_NO clr={} pend={} clrs={} strict={strict} bar={} obs={} exp={} c0={c0:?}",
                    c.inputs.clear.is_some(), c.inputs.pending.len(), c.inputs.clears.len(),
                    c.inputs.barriers.len(), c.inputs.observed(), exp);
            }
        }
        return None;
    }
    if dispatch_batches(c).is_err() {
        return Some(-1);
    }
    if storage::progress_storage_only(c, true).is_err() {
        return Some(-1);
    }
    let st0 = trace_on().then(std::time::Instant::now);
    let dlen0 = c.inputs.detached.len();
    let alen0 = c.inputs.detached.active_len();
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let st1 = st0.map(|_| std::time::Instant::now());
    let dlen1 = c.inputs.detached.len();
    let alen1 = c.inputs.detached.active_len();
    let will_elide_zs = depth.is_some_and(|p| !p.buffer.is_imported())
        && !c.inputs.clears.iter().any(|cl| cl.2 & 0x500 != 0)
        && c.inputs.pending.iter().all(|p| !p.raster.uses_zs());
    let next_outputs = Outputs {
        file: device.id(),
        color: dst.buffer.mapping().reservation,
        depth: if will_elide_zs {
            None
        } else {
            depth.map(|z| z.buffer.mapping().reservation)
        },
    };
    let active_cap = if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if c.inputs.had_server_wait {
        60
    } else {
        MAX_CHAINED_INFLIGHT + 4
    };
    let mut target_chain: Option<ChainedWrite> = None;
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        && c.inputs.detached.can_chain_same_fbo(next_outputs, &[])
    {
        if c.inputs
            .detached
            .needs_drain(active_cap, chained_cap)
            && advance(c, 1).is_err()
        {
            return Some(-1);
        }
        target_chain = c.inputs.detached.steal_chain(next_outputs, &[]);
    }
    let prefix = if target_chain.is_none() {
        c.inputs.detached.prefix_capped_limit(
            Some(next_outputs),
            &[],
            active_cap,
            chained_cap,
        )
    } else {
        0
    };
    if prefix > 0 && advance(c, prefix).is_err() {
        return Some(-1);
    }
    let st2 = st0.map(|_| std::time::Instant::now());
    let mut sampled_ids = Vec::new();
    for p in &c.inputs.pending {
        for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
            .into_iter()
            .flatten()
            .chain(p.state.extra_textures.iter())
        {
            if let Some(id) = s.gpu_reservation()
                && !sampled_ids.contains(&id)
            {
                sampled_ids.push(id);
            }
        }
    }
    let mut steal_cannot = false;
    let (mut chained, mut extra_held) = if !c.inputs.detached.is_empty() && !sampled_ids.is_empty()
    {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(&sampled_ids, DeferRead::All)
        {
            ReadChain::Chained(mut chain, held) => {
                if let Some(mut tc) = target_chain.take() {
                    let leases = tc.take_target_leases();
                    let first_wait = tc.fs_waits.remove(0);
                    chain.set_target(leases, first_wait);
                    chain.fs_waits.extend(std::mem::take(&mut tc.fs_waits));
                }
                (Some(chain), held)
            }
            ReadChain::AllRetired => (target_chain.take(), Vec::new()),
            ReadChain::Cannot => {
                steal_cannot = true;
                if let Some(tc) = target_chain.take()
                    && tc.finish_sync().is_err()
                {
                    lose(c);
                    return Some(-1);
                }
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    return Some(-1);
                }
                (None, Vec::new())
            }
        }
    } else {
        (target_chain.take(), Vec::new())
    };
    let st3 = st0.map(|_| std::time::Instant::now());
    let deferred_skip: Vec<u64> = chained
        .as_ref()
        .map_or_else(Vec::new, |ch| ch.deferred_skip_ids().to_vec());
    let deferred_ids_handle = chained.as_ref().and_then(ChainedWrite::resolved_ids_handle);
    // Claim idle private FBO textures sampled by the default pass via an
    // owned `ImageWrite` lease so a subsequent frame's FBO write can WAR-chain
    // onto this pass's `fs_wait` instead of stalling on `ImageRead` retirement.
    for p in &c.inputs.pending {
        for s in [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
            .into_iter()
            .flatten()
            .chain(p.state.extra_textures.iter())
        {
            if let Some(buf) = s.gpu_buffer()
                && !buf.is_imported()
                && buf.file_id() == device.id()
            {
                let id = buf.mapping().reservation;
                if id != next_outputs.color
                    && next_outputs.depth != Some(id)
                    && !extra_held.contains(&id)
                    && !deferred_skip.contains(&id)
                    && !c.inputs.detached.0.iter().any(|dp| {
                        dp.extra_held.contains(&id)
                            || dp.reads.contains(&id)
                            || (!dp.leases_transferred && dp.outputs_contain(id))
                    })
                    && let Ok(lease) = buf.begin_image_write(None)
                {
                    match &mut chained {
                        Some(ch) => ch.add_read_owned(lease),
                        None => chained = Some(ChainedWrite::new_read_only(vec![lease])),
                    }
                    extra_held.push(id);
                }
            }
        }
    }
    if device.is_lost() {
        drop(chained);
        lose(c);
        return Some(-1);
    }
    let st4 = st0.map(|_| std::time::Instant::now());
    let def_ndr = c.inputs.pending.len();
    let n_waits = chained.as_ref().map_or(0, |ch| ch.fs_waits.len());
    let mut job = match submit_bound_with(c, device, colors, depth, true, false, &mut chained) {
        Ok(job) => job,
        Err(OUT_OF_MEMORY) => {
            if deferred_ids_handle.is_some() {
                drop(chained);
                let len = c.inputs.detached.len();
                let _ = advance(c, len);
            }
            return Some(g31_abi::NO_MEMORY);
        }
        Err(0x507) => {
            drop(chained);
            lose(c);
            return Some(-1);
        }
        Err(_) => {
            if deferred_ids_handle.is_some() {
                drop(chained);
                let len = c.inputs.detached.len();
                let _ = advance(c, len);
            }
            return Some(g31_abi::INVALID_LAYOUT);
        }
    };
    let mut held = extra_held;
    if let Some(handle) = &deferred_ids_handle {
        let mut g = handle.lock().unwrap_or_else(|e| e.into_inner());
        held.extend(g.drain(..));
    }
    if let (Some(a), Some(b), Some(c_), Some(d), Some(e)) = (st0, st1, st2, st3, st4) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static WN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if (150..165).contains(&k) || (trace_pp_win() && WN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30) {
            eprintln!("TR_DEF dr={def_ndr} out={} d={dlen0}->{dlen1} a={alen0}->{alen1} pfx={prefix} cant={steal_cannot} nw={n_waits} busy={} tot={} adv0={} advp={} steal={} own={} sub={}",
                next_outputs.color, matches!(job, Flush::Rejected(g31_abi::BUSY)),
                a.elapsed().as_micros(), (b-a).as_micros(), (c_-b).as_micros(), (d-c_).as_micros(), (e-d).as_micros(), e.elapsed().as_micros());
        }
    }
    if matches!(job, Flush::Rejected(g31_abi::BUSY)) && !c.inputs.detached.is_empty() {
        if let Some(ch) = chained.take()
            && ch.finish_sync().is_err()
        {
            lose(c);
            return Some(-1);
        }
        let len = c.inputs.detached.len();
        if advance(c, len).is_err() {
            return Some(-1);
        }
        held.clear();
        let mut none = None;
        job = match submit_bound_with(c, device, colors, depth, true, false, &mut none) {
            Ok(job) => job,
            Err(OUT_OF_MEMORY) => return Some(g31_abi::NO_MEMORY),
            Err(0x507) => {
                lose(c);
                return Some(-1);
            }
            Err(_) => return Some(g31_abi::INVALID_LAYOUT),
        };
    }
    let Flush::Active {
        fence,
        write,
        held: held_leases_vec,
        depth_publish,
        _reads,
    } = job
    else {
        drop(chained);
        if deferred_ids_handle.is_some() {
            let len = c.inputs.detached.len();
            let _ = advance(c, len);
        }
        let wt = trace_pp_win().then(std::time::Instant::now);
        let rc = job.wait(depth, || lose(c));
        if let Some(t) = wt {
            trace_pp_add(9, t.elapsed().as_micros() as u64);
        }
        return Some(rc);
    };
    let (token, done) = gpu_draw::Running::pair();
    let write_slot: WriteSlot = new_write_slot(Some(write));
    if held_leases_vec.is_empty() {
        held.clear();
    }
    let held_slot: Option<WriteSlot> =
        (!held_leases_vec.is_empty()).then(|| new_write_slot(Some(held_leases_vec)));
    let slot_cb = write_slot.clone();
    let held_cb = held_slot.clone();
    let initialized = if will_elide_zs {
        None
    } else {
        depth.map(|p| p.initialized.clone())
    };
    let pass_fence = fence.clone();
    fence.on_complete(move |ok| {
        if ok && let Some(z) = initialized {
            z.publish(depth_publish);
        }
        release_write_slot(&slot_cb, ok);
        if let Some(s) = &held_cb {
            release_write_slot(s, ok);
        }
        drop(_reads);
        done(ok);
    });
    let reads: Vec<u64> = sampled_ids
        .into_iter()
        .filter(|id| !held.contains(id))
        .collect();
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(next_outputs),
        extra_outputs: Vec::new(),
        fence: Some(pass_fence),
        write_slot: Some(write_slot),
        held_slot,
        worker: None,
        extra_held: held,
        reads,
        leases_transferred: false,
        deferred_write: false,
        held_deferred_steal: false,
        superseded: false,
    });
    Some(0)
}

pub(super) fn snapshot_fences(c: &mut Binding, device_id: u64) -> Option<Vec<WaitSource>> {
    if lost(c)
        || c.inputs.flight.is_some()
        || c.inputs.feedback_running()
        || !c.inputs.queries.can_detach()
        || c.inputs.gpu_draw.is_some()
        || has_work(c)
    {
        return None;
    }
    if dispatch_batches(c).is_err() || storage::progress_storage_only(c, true).is_err() {
        return None;
    }
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return None;
    }
    let mut out = Vec::new();
    for f in &c.inputs.server_waits {
        match f.status() {
            g31_linux::Status::Success => (),
            g31_linux::Status::Active if f.file_id() == device_id => {
                out.push(WaitSource::Ready(f.clone()));
            }
            _ => return None,
        }
    }
    for p in &c.inputs.detached.0 {
        if p.outputs.is_none_or(|o| o.file != device_id) {
            return None;
        }
        if p.superseded {
            continue;
        }
        let ws = p.wait_source()?;
        if ws.poll_status() == 1 {
            continue;
        }
        out.push(ws);
    }
    Some(out)
}

pub(in crate::gl) fn storage_ready(c: &mut Binding) -> Result<bool> {
    storage::raster_ready(c)
}

pub(in crate::gl) fn prior(c: &mut Binding) -> Result<()> {
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) && storage::raster_ready(c)? {
        return Ok(());
    }
    storage::progress(c, true)
}

pub(in crate::gl) fn dispatch_batches(c: &mut Binding) -> Result<()> {
    dispatch_open(c, true)
}

fn dispatch_open(c: &mut Binding, boundary: bool) -> Result<()> {
    if c.inputs.open_batches.pending() {
        let has_slots = c.inputs.open_batches.has_slots();
        if lost(c) || (has_slots && !c.inputs.detached.is_empty()) {
            lose(c);
            return Err(0x507);
        }
        let queued = c
            .inputs
            .open_batches
            .submit(boundary)
            .inspect_err(|_| lose(c))?;
        c.inputs.detached.append(queued);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
