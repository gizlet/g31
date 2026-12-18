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
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_INFLIGHT: usize = 4;
/// Total detached passes allowed when earlier entries have already transferred
/// their write leases via GPU WAR/RAW `fs_wait` chaining (e.g. multi-pass bloom).
/// Same-FBO chains stay capped at `MAX_INFLIGHT` (4) to avoid Panfrost JS1 queue
/// starvation/timeouts on heavy geometry rings.
const MAX_CHAINED_INFLIGHT: usize = 12;

pub(super) struct LeaseSlot {
    leases: Option<Vec<g31_linux::ImageWrite>>,
    retired_ok: Option<bool>,
}

pub(super) type WriteSlot = Arc<Mutex<LeaseSlot>>;

pub(super) fn take_write_slot(
    slot: &WriteSlot,
) -> (Option<Vec<g31_linux::ImageWrite>>, Option<bool>) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    (guard.leases.take(), guard.retired_ok)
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
fn restore_write_slot(slot: &WriteSlot, leases: Vec<g31_linux::ImageWrite>) {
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

pub(super) struct WorkerSlot {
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
    clear_rgba: [u8; 4],
    clear_depth: f32,
    clear_stencil: u8,
    depth_publish: super::super::framebuffer::DepthPublish,
    layout: stream::Layout,
    rasters: Vec<g31_linux::RasterState>,
    pending: Vec<Packet>,
    write_slot: WriteSlot,
    held_slot: Option<WriteSlot>,
    deferred_war: Option<(WriteSlot, [Option<g31_linux::Buffer>; 2])>,
    deferred_reads: Mutex<Vec<(WriteSlot, g31_linux::Buffer)>>,
    deferred_skip_ids: Vec<u64>,
    deferred_read_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    fs_waits: Vec<WaitSource>,
    worker_slot: Arc<WorkerSlot>,
    done: Box<dyn FnOnce(bool) + Send>,
    caller_cpu: i32,
    lane: usize,
}

enum WorkerMsg {
    Submit(Box<FboWork>),
    DropPackets(Vec<Packet>),
}

#[cfg(target_os = "linux")]
fn current_cpu() -> i32 {
    // SAFETY: standard glibc/Linux sched_getcpu syscall wrapper.
    unsafe { libc::sched_getcpu() }
}

#[cfg(not(target_os = "linux"))]
fn current_cpu() -> i32 {
    -1
}

#[cfg(target_os = "linux")]
fn ensure_worker_off_cpu(avoid_cpu: i32, lane: usize, allowed: &[usize]) {
    if avoid_cpu < 0 || allowed.len() < 2 {
        return;
    }
    let me = current_cpu();
    if me != avoid_cpu {
        return;
    }
    let mut cands = allowed
        .iter()
        .rev()
        .copied()
        .filter(|&c| c as i32 != avoid_cpu);
    let pick = if lane >= 3 { 1 } else { lane };
    let target = cands.clone().nth(pick).or_else(|| cands.next());
    if let Some(target) = target {
        // SAFETY: stack cpu_set_t with valid CPU index from initial process affinity.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(target, &mut set);
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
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
fn ensure_worker_off_cpu(_avoid_cpu: i32, _lane: usize, _allowed: &[usize]) {}

pub(super) fn offload_drop(pending: Vec<Packet>) {
    if let Some(tx) = fbo_worker(3) {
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
    let batch = work
        .layout
        .lists_with_rasters(
            work.dst.size,
            work.dst.stride,
            work.clear_rgba,
            &work.pending,
            &images,
            Some(&work.rasters),
        )
        .map_err(|_| ())?
        .ok_or(())?;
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
            for (src_slot, buf) in pending_reads {
                let (taken, retired_ok) = take_write_slot(&src_slot);
                if let Some(leases) = taken {
                    owned.extend(leases);
                } else if retired_ok == Some(true) {
                    owned.push(buf.begin_image_write(None)?);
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
    let submit_res = pooled.submit_lists_deferred_waits(
        batch,
        target,
        u64::from(work.dst.offset),
        ds,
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
                let mut cands = allowed
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&c| c as i32 != _init_avoid);
                let pick = if lane >= 3 { 1 } else { lane };
                if let Some(target) = cands.clone().nth(pick).or_else(|| cands.next()) {
                    // SAFETY: valid CPU from process affinity mask.
                    unsafe {
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_ZERO(&mut set);
                        libc::CPU_SET(target, &mut set);
                        let _ = libc::sched_setaffinity(
                            0,
                            std::mem::size_of::<libc::cpu_set_t>(),
                            &set,
                        );
                    }
                }
            }
            for msg in rx {
                let work = match msg {
                    WorkerMsg::DropPackets(packets) => {
                        drop(packets);
                        continue;
                    }
                    WorkerMsg::Submit(work) => *work,
                };
                ensure_worker_off_cpu(work.caller_cpu, work.lane, &allowed);
                match execute_fbo_work(&work) {
                    Ok((fence, reads)) => {
                        let FboWork {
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
                        worker_slot.finish(WorkerState::Submitted { fence: pass_fence });
                        drop(pending);
                    }
                    Err(()) => {
                        let FboWork {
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
                        drop(pending);
                    }
                }
            }
        })
        .ok()?;
    Some(tx)
}

fn fbo_worker(lane: usize) -> Option<&'static std::sync::mpsc::Sender<WorkerMsg>> {
    static TX0: std::sync::OnceLock<Option<std::sync::mpsc::Sender<WorkerMsg>>> =
        std::sync::OnceLock::new();
    static TX1: std::sync::OnceLock<Option<std::sync::mpsc::Sender<WorkerMsg>>> =
        std::sync::OnceLock::new();
    static TX2: std::sync::OnceLock<Option<std::sync::mpsc::Sender<WorkerMsg>>> =
        std::sync::OnceLock::new();
    static TX3: std::sync::OnceLock<Option<std::sync::mpsc::Sender<WorkerMsg>>> =
        std::sync::OnceLock::new();
    let slot = match lane {
        0 => &TX0,
        1 => &TX1,
        2 => &TX2,
        _ => &TX3,
    };
    slot.get_or_init(|| spawn_fbo_worker(lane)).as_ref()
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
        let active_now = self.active_len();
        let has_read_chain = self.0.iter().any(|p| !p.extra_held.is_empty());
        let total_cap = if cap >= MAX_INFLIGHT && active_now < MAX_INFLIGHT && has_read_chain {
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
                    || p.held_deferred_steal
                    || p.wait_source().is_none()
                    || match_len >= match_idxs.len()
                {
                    return ReadChain::Cannot;
                }
                match_idxs[match_len] = (idx, true);
                match_len += 1;
            }
            let touches = sampled.iter().any(|&id| p.outputs_contain(id));
            if touches {
                if p.leases_transferred {
                    continue;
                }
                let produces_sampled_color = sampled.contains(&out.color)
                    || p.extra_outputs.iter().any(|id| sampled.contains(id));
                if !produces_sampled_color
                    || p.wait_source().is_none()
                    || p.write_slot.is_none()
                    || match_len >= match_idxs.len()
                {
                    return ReadChain::Cannot;
                }
                match_idxs[match_len] = (idx, false);
                match_len += 1;
            }
        }
        if match_len == 0 {
            return ReadChain::AllRetired;
        }
        let mut stolen: Vec<(usize, bool, Vec<g31_linux::ImageWrite>, WaitSource)> =
            Vec::with_capacity(match_len);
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
                    !from_held
                        && self.0[idx].deferred_write
                        && self.0[idx].extra_outputs.is_empty()
                        && self.0[idx].outputs.is_some_and(|o| o.depth.is_none())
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
            let (taken, retired_ok) = take_write_slot(slot);
            let Some(leases) = taken else {
                if retired_ok == Some(true) {
                    // Producer already completed and released its lease; skip without stalling.
                    retired.push((idx, from_held));
                    continue;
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
    fn can_chain_same_fbo(&self, next: Outputs, next_extra: &[u64]) -> bool {
        let mut has_matching = false;
        let ok = self.0.iter().all(|p| {
            let held_conflict = p.extra_held.contains(&next.color)
                || next.depth.is_some_and(|d| p.extra_held.contains(&d))
                || next_extra.iter().any(|id| p.extra_held.contains(id))
                || p.reads.contains(&next.color)
                || next.depth.is_some_and(|d| p.reads.contains(&d))
                || next_extra.iter().any(|id| p.reads.contains(id));
            if held_conflict {
                return false;
            }
            if p.outputs_independent(next, next_extra) {
                true
            } else if p.outputs_equal(next, next_extra) {
                if !p.leases_transferred {
                    has_matching = true;
                }
                p.leases_transferred
                    || (p.write_slot.is_some() && (p.fence.is_some() || p.worker.is_some()))
            } else {
                false
            }
        });
        ok && has_matching
    }

    fn steal_chain(&mut self, next: Outputs, next_extra: &[u64]) -> Option<ChainedWrite> {
        let prev = self
            .0
            .iter_mut()
            .rev()
            .find(|p| p.outputs_equal(next, next_extra) && !p.leases_transferred)?;
        if prev.deferred_write && prev.fence.is_none() {
            let f = prev.worker.as_ref()?.wait_submitted()?;
            prev.fence = Some(f);
        }
        let wait_src = prev.wait_source()?;
        let slot = prev.write_slot.as_ref()?;
        let leases = slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .leases
            .take()?;
        prev.leases_transferred = true;
        Some(ChainedWrite::new(leases, wait_src))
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
                    || !p.extra_held.contains(&next.color)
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
            if idx == h {
                continue;
            }
            if !p.outputs_independent(next, next_extra) && !(idx < h && p.leases_transferred) {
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
        let holder = self
            .0
            .iter_mut()
            .find(|p| p.extra_held.contains(&next.color))?;
        if holder.fence.is_some() {
            return None;
        }
        let wait_src = holder.wait_source()?;
        let slot = holder.held_slot.clone()?;
        holder
            .extra_held
            .retain(|&id| id != next.color && next.depth != Some(id) && !next_extra.contains(&id));
        holder.held_deferred_steal = true;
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
        let holder = self
            .0
            .iter_mut()
            .find(|p| p.extra_held.contains(&next.color))?;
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
        Some(ChainedWrite::new(stolen, wait_src))
    }

    fn wait(&self, count: usize) -> std::io::Result<()> {
        let start = std::time::Instant::now();
        for pass in self.0.iter().take(count) {
            pass.token.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
        }
        Ok(())
    }

    fn wait_all(&self) -> std::io::Result<()> {
        self.wait(self.0.len())
    }

    fn advance(&mut self, count: usize) -> std::io::Result<()> {
        self.wait(count)?;
        self.0.drain(..count);
        // Check every remaining pass even when the oldest is still active. A
        // late failure cannot hide behind an unrelated outstanding pass.
        let mut first_err = None;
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
        if lost(c) {
            return Err(0x507);
        }
        c.inputs.open_batches.finish()?;
        c.inputs.detached.wait_all().map_err(|_| 0x507u32)?;
    }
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
            if c.inputs.detached.len() >= cap && advance(c, 1).is_err() {
                return -1;
            }
            chained = c.inputs.detached.steal_chain(out, &extra_outputs);
        } else if c.inputs.detached.can_chain_war(out, &extra_outputs) {
            if c.inputs.detached.len() >= cap && advance(c, 1).is_err() {
                return -1;
            }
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
        return job.wait(depth, || lose(c));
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
        .into_iter()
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
        || c.inputs.pending.len() > g31_linux::MAX_PACKED_DRAWS
        || !c.inputs.clears.is_empty()
        || !c.inputs.barriers.is_empty()
    {
        return None;
    }
    let is_small = c.inputs.pending.len() < 8;
    let _ = fbo_worker(0)?;
    let _ = fbo_worker(1)?;
    let _ = fbo_worker(2)?;
    let _ = fbo_worker(3)?;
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
    if c.inputs.clear.is_none() {
        super::try_promote_fullscreen_clear(c, colors);
    }
    let clear = c.inputs.clear?;
    let no_zs_use = dst.samples == 0
        && depth.is_some_and(|p| !p.buffer.is_imported())
        && c.inputs.pending.iter().all(|p| !p.raster.uses_zs());
    let effective_reset_zs =
        c.inputs.reset_zs || depth.is_some_and(|p| p.initialized.uniform_clear().is_some());
    if depth.is_some() && !effective_reset_zs && !no_zs_use {
        return None;
    }
    if dst.bgra() && indexed::strict_audit() {
        return None;
    }
    let ops = c.inputs.operation_count();
    if ops > g31_linux::MAX_MESH_PASS_TRIANGLES
        || !c
            .inputs
            .prepare_arrays(ops, c.mesh_lists, c.trace_lists, c.packed_arrays)
    {
        return None;
    }
    let (has_depth, has_stencil) = c.frames.aspects();
    let attached = depth.is_some();
    let elide_zs = depth.is_some() && no_zs_use;
    let layout = stream::Layout {
        multi: false,
        flip_y: false,
        attached: attached && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: ops,
    };
    let mut rasters = Vec::new();
    if rasters.try_reserve_exact(c.inputs.pending.len()).is_err() {
        return None;
    }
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
    let eff_outputs = Outputs {
        file: out.file,
        color: out.color,
        depth: if elide_zs { None } else { out.depth },
    };
    let eff_depth_buf = (!elide_zs).then_some(depth).flatten().map(|z| &z.buffer);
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
    if sampled_ids.contains(&eff_outputs.color)
        || eff_outputs.depth.is_some_and(|d| sampled_ids.contains(&d))
    {
        return None;
    }
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let mut chained = None;
    let mut deferred_war: Option<(WriteSlot, [Option<g31_linux::Buffer>; 2])> = None;
    let mut deferred_war_wait: Option<WaitSource> = None;
    let same_ok = c.inputs.detached.can_chain_same_fbo(eff_outputs, &[]);
    let war_ok = !same_ok && c.inputs.detached.can_chain_war(eff_outputs, &[]);
    if same_ok {
        if c.inputs.detached.len() >= MAX_INFLIGHT && advance(c, 1).is_err() {
            return Some(-1);
        }
        chained = c.inputs.detached.steal_chain(eff_outputs, &[]);
    } else if war_ok {
        if c.inputs
            .detached
            .needs_drain(MAX_INFLIGHT, MAX_CHAINED_INFLIGHT)
            && advance(c, 1).is_err()
        {
            return Some(-1);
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
        let prefix = c
            .inputs
            .detached
            .prefix_capped(Some(eff_outputs), MAX_INFLIGHT);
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
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    return Some(-1);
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
    let touches_sampled = !sampled_ids.is_empty()
        && c.inputs.detached.0.iter().any(|p| {
            p.outputs.is_none()
                || p.extra_held.iter().any(|id| sampled_ids.contains(id))
                || sampled_ids.iter().any(|&id| p.outputs_contain(id))
        });
    let (held_slot, extra_held, deferred_reads, deferred_skip_ids) = if touches_sampled {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(&sampled_ids, DeferRead::DeferredWriteOnly)
        {
            ReadChain::Chained(mut read_chain, mut held_ids) => {
                let held_leases = read_chain.take_read_leases();
                let raw_def = read_chain.take_deferred_reads();
                let mut def_reads = Vec::with_capacity(raw_def.len());
                let mut def_skip = Vec::with_capacity(raw_def.len());
                let mut missing_buf = false;
                for (slot, ids) in raw_def {
                    let Some(&id) = ids.first().filter(|_| ids.len() == 1) else {
                        missing_buf = true;
                        break;
                    };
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
                        def_reads.push((slot, buf));
                        def_skip.push(id);
                    } else {
                        missing_buf = true;
                        break;
                    }
                }
                if missing_buf {
                    drop(held_leases);
                    drop(write);
                    lose(c);
                    return Some(-1);
                }
                fs_waits.extend(std::mem::take(&mut read_chain.fs_waits));
                held_ids.extend_from_slice(&def_skip);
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
    let (clear_depth, clear_stencil) = if c.inputs.reset_zs {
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
    let lane = if is_small {
        if fs_waits.is_empty() && deferred_war.is_none() && deferred_reads.is_empty() {
            3
        } else {
            let l = 1 + usize::from(c.fbo_small_lane & 1);
            c.fbo_small_lane ^= 1;
            l
        }
    } else {
        0
    };
    let Some(tx) = fbo_worker(lane) else {
        lose(c);
        return Some(-1);
    };
    let worker_pool = c.fbo_worker_pools[lane]
        .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling())
        .clone();
    let pending = std::mem::take(&mut c.inputs.pending);
    c.inputs.submitted(true);
    let (token, done) = gpu_draw::Running::pair();
    let worker_slot = WorkerSlot::new();
    let has_deferred_war = deferred_war.is_some();
    let write_slot: WriteSlot = new_write_slot(write);
    let work = FboWork {
        device: device.clone(),
        pool: worker_pool,
        forward_pixels: c.forward_pixels,
        dst: dst.clone(),
        depth: depth.cloned(),
        elide_zs,
        clear_rgba: clear.to_le_bytes(),
        clear_depth,
        clear_stencil,
        depth_publish,
        layout,
        rasters,
        pending,
        write_slot: write_slot.clone(),
        held_slot: held_slot.clone(),
        deferred_war,
        deferred_reads: Mutex::new(deferred_reads),
        deferred_skip_ids,
        deferred_read_owned: Mutex::new(Vec::new()),
        fs_waits,
        worker_slot: worker_slot.clone(),
        done: Box::new(done),
        caller_cpu: current_cpu(),
        lane,
    };
    if tx.send(WorkerMsg::Submit(Box::new(work))).is_err() {
        lose(c);
        return Some(-1);
    }
    let reads: Vec<u64> = sampled_ids
        .into_iter()
        .filter(|id| !extra_held.contains(id))
        .collect();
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
        || !has_work(c)
        || c.inputs.flight.is_some()
        || c.inputs.feedback_running()
        || !c.inputs.queries.can_detach()
        || c.inputs.gpu_draw.is_some()
        || c.inputs.clear.is_none()
        || c.inputs.pending.is_empty()
        || !c.inputs.clears.is_empty()
        || !c.inputs.barriers.is_empty()
        || c.inputs.observed()
        || c.inputs.pending.iter().any(|p| {
            p.generated.is_some() || p.raster.expands() || p.state.program.output_mask() != 1
        })
    {
        return None;
    }
    let dst = colors[0].as_ref()?;
    if dst.samples != 0 || !valid_target(device, dst) {
        return None;
    }
    if dispatch_batches(c).is_err() {
        return Some(-1);
    }
    if storage::progress_storage_only(c, true).is_err() {
        return Some(-1);
    }
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let will_elide_zs = depth.is_some_and(|p| !p.buffer.is_imported())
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
    let prefix = c
        .inputs
        .detached
        .prefix_capped(Some(next_outputs), MAX_INFLIGHT);
    if prefix > 0 && advance(c, prefix).is_err() {
        return Some(-1);
    }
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
    let (mut chained, mut extra_held) = if !c.inputs.detached.is_empty() && !sampled_ids.is_empty()
    {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(&sampled_ids, DeferRead::All)
        {
            ReadChain::Chained(chain, held) => (Some(chain), held),
            ReadChain::AllRetired => (None, Vec::new()),
            ReadChain::Cannot => {
                let len = c.inputs.detached.len();
                if advance(c, len).is_err() {
                    return Some(-1);
                }
                (None, Vec::new())
            }
        }
    } else {
        (None, Vec::new())
    };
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
        let rc = job.wait(depth, || lose(c));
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
    });
    Some(0)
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
