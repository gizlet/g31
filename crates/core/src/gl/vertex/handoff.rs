//! Hand a submitted offscreen pass to the per-file completion service.
//! A binding can record more CPU packets, but never submits a dependent
//! pass or publishes a sync marker before the previous result is known.
use super::super::framebuffer::{Colors, Plane};
use super::*;
use g31_linux::Device;
use std::collections::VecDeque;
use std::time::Duration;
mod batch;
mod continuation;
pub(super) use batch::OpenBatches;

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_INFLIGHT: usize = 4;
/// Total detached passes allowed when earlier entries have already transferred
/// their write leases via GPU WAR/RAW `fs_wait` chaining (e.g. multi-pass bloom).
/// Same-FBO chains stay capped at `MAX_INFLIGHT` (4) to avoid Panfrost JS1 queue
/// starvation/timeouts on heavy geometry rings.
const MAX_CHAINED_INFLIGHT: usize = 36;

/// Small inline set/list of reservation IDs (<=4 inline, zero heap allocation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SmallIds {
    Inline { buf: [u64; 4], len: u8 },
    Heap(Vec<u64>),
}

impl Default for SmallIds {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallIds {
    #[inline]
    pub(super) const fn new() -> Self {
        Self::Inline {
            buf: [0; 4],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline(always)]
    pub(super) fn contains(&self, id: &u64) -> bool {
        let target = *id;
        match self {
            Self::Inline { buf, len } => match *len {
                0 => false,
                1 => buf[0] == target,
                2 => buf[0] == target || buf[1] == target,
                3 => buf[0] == target || buf[1] == target || buf[2] == target,
                _ => buf[0] == target || buf[1] == target || buf[2] == target || buf[3] == target,
            },
            Self::Heap(v) => v.contains(id),
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> std::slice::Iter<'_, u64> {
        self.as_slice().iter()
    }

    #[inline]
    pub(super) fn push(&mut self, id: u64) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < buf.len() {
                    buf[n] = id;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(buf);
                    v.push(id);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(id),
        }
    }

    pub(super) fn extend_from_slice(&mut self, ids: &[u64]) {
        for &id in ids {
            self.push(id);
        }
    }

    pub(super) fn append(&mut self, other: &mut Self) {
        let taken = std::mem::take(other);
        match (self, taken) {
            (dst @ Self::Inline { len: 0, .. }, src) => *dst = src,
            (dst, src) => dst.extend_from_slice(src.as_slice()),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }

    pub(super) fn retain(&mut self, mut f: impl FnMut(&u64) -> bool) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                let mut w = 0usize;
                for r in 0..n {
                    let val = buf[r];
                    if f(&val) {
                        buf[w] = val;
                        w += 1;
                    }
                }
                *len = w as u8;
            }
            Self::Heap(v) => v.retain(f),
        }
    }

    fn into_vec(self) -> Vec<u64> {
        match self {
            Self::Inline { buf, len } => buf[..usize::from(len)].to_vec(),
            Self::Heap(v) => v,
        }
    }
}

impl std::ops::Deref for SmallIds {
    type Target = [u64];
    #[inline]
    fn deref(&self) -> &[u64] {
        self.as_slice()
    }
}

impl<const N: usize> PartialEq<[u64; N]> for SmallIds {
    fn eq(&self, other: &[u64; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Small inline list of `WaitSource` (<=2 inline, zero heap allocation).
#[derive(Default)]
enum SmallWaits {
    #[default]
    Empty,
    One(WaitSource),
    Two([WaitSource; 2]),
    Heap(Vec<WaitSource>),
}

impl SmallWaits {
    #[inline]
    fn as_slice(&self) -> &[WaitSource] {
        match self {
            Self::Empty => &[],
            Self::One(a) => std::slice::from_ref(a),
            Self::Two(ab) => ab.as_slice(),
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn from_vec(mut v: Vec<WaitSource>) -> Self {
        match v.len() {
            0 => Self::Empty,
            1 => Self::One(v.pop().unwrap()),
            2 => {
                let b = v.pop().unwrap();
                let a = v.pop().unwrap();
                Self::Two([a, b])
            }
            _ => Self::Heap(v),
        }
    }

    fn push(&mut self, item: WaitSource) {
        let taken = std::mem::take(self);
        *self = match taken {
            Self::Empty => Self::One(item),
            Self::One(a) => Self::Two([a, item]),
            Self::Two([a, b]) => Self::Heap(vec![a, b, item]),
            Self::Heap(mut v) => {
                v.push(item);
                Self::Heap(v)
            }
        };
    }

    fn take_all(&mut self) -> SmallWaitsIntoIter {
        std::mem::take(self).into_iter()
    }

    fn into_vec(self) -> Vec<WaitSource> {
        match self {
            Self::Empty => Vec::new(),
            Self::One(a) => vec![a],
            Self::Two([a, b]) => vec![a, b],
            Self::Heap(v) => v,
        }
    }
}

impl std::ops::Deref for SmallWaits {
    type Target = [WaitSource];
    #[inline]
    fn deref(&self) -> &[WaitSource] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a SmallWaits {
    type Item = &'a WaitSource;
    type IntoIter = std::slice::Iter<'a, WaitSource>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

enum SmallWaitsIntoIter {
    Inline([Option<WaitSource>; 2], usize),
    Heap(std::vec::IntoIter<WaitSource>),
}

impl Iterator for SmallWaitsIntoIter {
    type Item = WaitSource;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline(arr, idx) => {
                while *idx < 2 {
                    let cur = *idx;
                    *idx += 1;
                    if let Some(item) = arr[cur].take() {
                        return Some(item);
                    }
                }
                None
            }
            Self::Heap(it) => it.next(),
        }
    }
}

impl IntoIterator for SmallWaits {
    type Item = WaitSource;
    type IntoIter = SmallWaitsIntoIter;
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => SmallWaitsIntoIter::Inline([None, None], 2),
            Self::One(a) => SmallWaitsIntoIter::Inline([Some(a), None], 0),
            Self::Two([a, b]) => SmallWaitsIntoIter::Inline([Some(a), Some(b)], 0),
            Self::Heap(v) => SmallWaitsIntoIter::Heap(v.into_iter()),
        }
    }
}

/// Small inline list of `Buffer` (<=2 inline, zero heap allocation).
#[derive(Default)]
enum SmallBufs {
    #[default]
    Empty,
    One(g31_linux::Buffer),
    Two([g31_linux::Buffer; 2]),
    Heap(Vec<g31_linux::Buffer>),
}

impl SmallBufs {
    fn push(&mut self, buf: g31_linux::Buffer) {
        let taken = std::mem::take(self);
        *self = match taken {
            Self::Empty => Self::One(buf),
            Self::One(a) => Self::Two([a, buf]),
            Self::Two([a, b]) => Self::Heap(vec![a, b, buf]),
            Self::Heap(mut v) => {
                v.push(buf);
                Self::Heap(v)
            }
        };
    }
}

enum SmallBufsIntoIter {
    Inline([Option<g31_linux::Buffer>; 2], usize),
    Heap(std::vec::IntoIter<g31_linux::Buffer>),
}

impl Iterator for SmallBufsIntoIter {
    type Item = g31_linux::Buffer;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline(arr, idx) => {
                while *idx < 2 {
                    let cur = *idx;
                    *idx += 1;
                    if let Some(item) = arr[cur].take() {
                        return Some(item);
                    }
                }
                None
            }
            Self::Heap(it) => it.next(),
        }
    }
}

impl IntoIterator for SmallBufs {
    type Item = g31_linux::Buffer;
    type IntoIter = SmallBufsIntoIter;
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => SmallBufsIntoIter::Inline([None, None], 2),
            Self::One(a) => SmallBufsIntoIter::Inline([Some(a), None], 0),
            Self::Two([a, b]) => SmallBufsIntoIter::Inline([Some(a), Some(b)], 0),
            Self::Heap(v) => SmallBufsIntoIter::Heap(v.into_iter()),
        }
    }
}

/// Small inline list of `DeferredRead` (1 inline, zero heap allocation).
#[derive(Default)]
#[allow(clippy::large_enum_variant)]
enum SmallDeferredReads {
    #[default]
    Empty,
    One(DeferredRead),
    Heap(Vec<DeferredRead>),
}

impl SmallDeferredReads {
    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::One(_) => false,
            Self::Heap(v) => v.is_empty(),
        }
    }

    fn push(&mut self, item: DeferredRead) {
        let taken = std::mem::take(self);
        *self = match taken {
            Self::Empty => Self::One(item),
            Self::One(a) => Self::Heap(vec![a, item]),
            Self::Heap(mut v) => {
                v.push(item);
                Self::Heap(v)
            }
        };
    }
}

#[allow(clippy::large_enum_variant)]
enum SmallDeferredReadsIntoIter {
    Empty,
    One(Option<DeferredRead>),
    Heap(std::vec::IntoIter<DeferredRead>),
}

impl Iterator for SmallDeferredReadsIntoIter {
    type Item = DeferredRead;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One(opt) => opt.take(),
            Self::Heap(it) => it.next(),
        }
    }
}

impl IntoIterator for SmallDeferredReads {
    type Item = DeferredRead;
    type IntoIter = SmallDeferredReadsIntoIter;
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => SmallDeferredReadsIntoIter::Empty,
            Self::One(a) => SmallDeferredReadsIntoIter::One(Some(a)),
            Self::Heap(v) => SmallDeferredReadsIntoIter::Heap(v.into_iter()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetChain {
    None,
    SameFbo(usize),
    WarHolder(usize),
}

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
    // The common render-to-texture dependency transfers the whole set.
    // Keep the allocation with its leases, including companion Z/S.
    if !leases.is_empty()
        && leases
            .iter()
            .all(|w| w.reservation().is_some_and(|id| ids.contains(&id)))
    {
        return (guard.leases.take(), retired);
    }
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
    Parked,
    Building,
    Submitted { fence: g31_linux::Fence },
    Failed,
}

const WORKER_BUILDING: u8 = 0;
const WORKER_SUBMITTED: u8 = 1;
const WORKER_PARKED: u8 = 2;
const WORKER_FAILED: u8 = 3;

impl WorkerState {
    fn tag(&self) -> u8 {
        match self {
            Self::Building => WORKER_BUILDING,
            Self::Submitted { .. } => WORKER_SUBMITTED,
            Self::Parked => WORKER_PARKED,
            Self::Failed => WORKER_FAILED,
        }
    }
}

pub(crate) struct WorkerSlot {
    tag: std::sync::atomic::AtomicU8,
    waiters: std::sync::atomic::AtomicU8,
    state: Mutex<WorkerState>,
    wake: std::sync::Condvar,
}

impl WorkerSlot {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            tag: std::sync::atomic::AtomicU8::new(WORKER_BUILDING),
            waiters: std::sync::atomic::AtomicU8::new(0),
            state: Mutex::new(WorkerState::Building),
            wake: std::sync::Condvar::new(),
        })
    }

    #[inline]
    fn parked(&self) -> bool {
        self.tag.load(std::sync::atomic::Ordering::Acquire) == WORKER_PARKED
    }
    pub(super) fn wait_submitted(&self) -> Option<g31_linux::Fence> {
        let tag = self.tag.load(std::sync::atomic::Ordering::Acquire);
        if tag == WORKER_PARKED || tag == WORKER_FAILED {
            return None;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, WorkerState::Building) {
            self.waiters
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            while matches!(*state, WorkerState::Building) {
                state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            self.waiters
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        match &*state {
            WorkerState::Submitted { fence } => Some(fence.clone()),
            WorkerState::Parked | WorkerState::Failed | WorkerState::Building => None,
        }
    }

    pub(super) fn poll_submitted(&self) -> Option<Option<g31_linux::Fence>> {
        match self.tag.load(std::sync::atomic::Ordering::Acquire) {
            WORKER_BUILDING | WORKER_PARKED => None,
            WORKER_FAILED => Some(None),
            _ => {
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                match &*state {
                    WorkerState::Building | WorkerState::Parked => None,
                    WorkerState::Submitted { fence } => Some(Some(fence.clone())),
                    WorkerState::Failed => Some(None),
                }
            }
        }
    }

    pub(super) fn wait_submitted_timeout(
        &self,
        timeout: Duration,
    ) -> Option<Option<g31_linux::Fence>> {
        let start = std::time::Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, WorkerState::Building) {
            self.waiters
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            while matches!(*state, WorkerState::Building) {
                let rem = timeout.saturating_sub(start.elapsed());
                if rem.is_zero() {
                    self.waiters
                        .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
                state = self
                    .wake
                    .wait_timeout(state, rem)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            self.waiters
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        match &*state {
            WorkerState::Submitted { fence } => Some(Some(fence.clone())),
            WorkerState::Parked | WorkerState::Failed | WorkerState::Building => Some(None),
        }
    }

    fn finish(&self, next: WorkerState) {
        let tag = next.tag();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = next;
        self.tag.store(tag, std::sync::atomic::Ordering::Release);
        let notify = self.waiters.load(std::sync::atomic::Ordering::Relaxed) != 0;
        drop(state);
        if notify {
            self.wake.notify_all();
        }
    }

    #[inline]
    fn finish_if_building(&self, next: WorkerState) {
        if self.tag.load(std::sync::atomic::Ordering::Acquire) != WORKER_BUILDING {
            return;
        }
        self.finish(next);
    }
}

fn fire_worker_submitted(fence: &g31_linux::Fence, arg: usize) {
    // SAFETY: `arg` is `&*work.worker_slot` as `*const WorkerSlot as usize`,
    // kept alive on the worker stack until `SubmittedHookGuard` clears the
    // thread-local hook on return or unwind.
    let slot = unsafe { &*(arg as *const WorkerSlot) };
    slot.finish(WorkerState::Submitted {
        fence: fence.clone(),
    });
}

struct SubmittedHookGuard;

impl SubmittedHookGuard {
    #[inline]
    fn arm(slot: &WorkerSlot) -> Self {
        g31_linux::set_submitted_hook(Some((
            fire_worker_submitted,
            std::ptr::from_ref(slot) as usize,
        )));
        Self
    }
}

impl Drop for SubmittedHookGuard {
    #[inline]
    fn drop(&mut self) {
        g31_linux::set_submitted_hook(None);
    }
}

#[allow(clippy::large_enum_variant)]
enum PreparedReads {
    Empty,
    One(Option<super::super::texture::Prepared>),
    Many(Vec<Option<super::super::texture::Prepared>>),
    Unique {
        items: Vec<super::super::texture::Prepared>,
        map: Vec<Option<usize>>,
    },
}

impl PreparedReads {
    #[inline]
    fn as_list(&self) -> stream::ImageList<'_> {
        match self {
            Self::Empty => stream::ImageList::Slice(&[]),
            Self::One(item) => stream::ImageList::Slice(std::slice::from_ref(item)),
            Self::Many(v) => stream::ImageList::Slice(v.as_slice()),
            Self::Unique { items, map } => {
                stream::ImageList::Unique(items.as_slice(), map.as_slice())
            }
        }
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
    discard_zs: bool,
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
    deferred_reads: std::cell::RefCell<SmallDeferredReads>,
    deferred_skip_ids: SmallIds,
    deferred_read_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    fs_waits: SmallWaits,
    server_waits: Vec<g31_linux::Fence>,
    worker_slot: Arc<WorkerSlot>,
    done: gpu_draw::Completion,
    lane: usize,
    pending_cost: usize,
    ioctl_seq: u64,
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
    deferred_reads: std::cell::RefCell<SmallDeferredReads>,
    deferred_skip_ids: SmallIds,
    deferred_read_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    fs_waits: SmallWaits,
    server_waits: Vec<g31_linux::Fence>,
    worker_slot: Arc<WorkerSlot>,
    done: gpu_draw::Completion,
}

type DeferredRead = (WriteSlot, SmallBufs, SmallIds);

/// Recycled `Box<Option<FboWork>>` so steady-state passes reuse the heap
/// allocation across `gl_main -> w0/w1 -> g31-ioctl` with zero `malloc`/`free`.
struct FboWorkBox(Option<Box<Option<FboWork>>>);

impl FboWorkBox {
    fn new(work: FboWork) -> Self {
        let mut b = FBOWORK_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| Box::new(None));
        *b = Some(work);
        Self(Some(b))
    }

    fn into_inner(mut self) -> FboWork {
        let mut b = self.0.take().expect("FboWorkBox empty");
        let work = b.take().expect("FboWorkBox missing value");
        let mut pool = FBOWORK_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 16 {
            pool.push(b);
        }
        work
    }
}

impl std::ops::Deref for FboWorkBox {
    type Target = FboWork;
    #[inline]
    fn deref(&self) -> &FboWork {
        self.0
            .as_deref()
            .and_then(Option::as_ref)
            .expect("FboWorkBox empty")
    }
}

impl std::ops::DerefMut for FboWorkBox {
    #[inline]
    fn deref_mut(&mut self) -> &mut FboWork {
        self.0
            .as_deref_mut()
            .and_then(Option::as_mut)
            .expect("FboWorkBox empty")
    }
}

impl Drop for FboWorkBox {
    fn drop(&mut self) {
        if let Some(mut b) = self.0.take() {
            let _ = b.take();
            let mut pool = FBOWORK_POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < 16 {
                pool.push(b);
            }
        }
    }
}

struct FastJobBox(Option<Box<Option<FastIoctlJob>>>);

impl FastJobBox {
    fn new(job: FastIoctlJob) -> Self {
        let mut b = FASTJOB_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| Box::new(None));
        *b = Some(job);
        Self(Some(b))
    }

    fn into_inner(mut self) -> FastIoctlJob {
        let mut b = self.0.take().expect("FastJobBox empty");
        let job = b.take().expect("FastJobBox missing value");
        let mut pool = FASTJOB_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 16 {
            pool.push(b);
        }
        job
    }
}

impl std::ops::Deref for FastJobBox {
    type Target = FastIoctlJob;
    #[inline]
    fn deref(&self) -> &FastIoctlJob {
        self.0
            .as_deref()
            .and_then(Option::as_ref)
            .expect("FastJobBox empty")
    }
}

impl Drop for FastJobBox {
    fn drop(&mut self) {
        if let Some(mut b) = self.0.take() {
            let _ = b.take();
            let mut pool = FASTJOB_POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < 16 {
                pool.push(b);
            }
        }
    }
}

enum WorkerMsg {
    Submit(FboWorkBox),
    SubmitMrt(Box<MrtWork>),
    DropPackets(Vec<Packet>),
}

static PENDING_POOL: std::sync::Mutex<Vec<Vec<Packet>>> = std::sync::Mutex::new(Vec::new());
static RASTERS_POOL: std::sync::Mutex<Vec<Vec<g31_linux::RasterState>>> =
    std::sync::Mutex::new(Vec::new());
#[allow(clippy::vec_box)]
static FBOWORK_POOL: std::sync::Mutex<Vec<Box<Option<FboWork>>>> =
    std::sync::Mutex::new(Vec::new());
#[allow(clippy::vec_box)]
static FASTJOB_POOL: std::sync::Mutex<Vec<Box<Option<FastIoctlJob>>>> =
    std::sync::Mutex::new(Vec::new());
static FAST_STREAK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline]
fn record_fast_streak_hit() {
    let cur = FAST_STREAK.load(std::sync::atomic::Ordering::Relaxed);
    if cur < 4 {
        FAST_STREAK.store(cur + 1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn reset_fast_streak() {
    if FAST_STREAK.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        FAST_STREAK.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
fn fast_streak_active() -> bool {
    FAST_STREAK.load(std::sync::atomic::Ordering::Relaxed) >= 2
}

static MT_APP_HEAVY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "linux")]
#[inline]
fn clock_ns(id: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid timespec out pointer.
    if unsafe { libc::clock_gettime(id, &mut ts) } == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    } else {
        0
    }
}

/// Extract `utime + stime` ticks (fields 14 and 15) from a Linux
/// `/proc/self/task/<tid>/stat` line, safely skipping spaces/parentheses inside
/// `(comm)`.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_stat_ticks(stat: &str) -> Option<u64> {
    let (_, rest) = stat.rsplit_once(')')?;
    let mut fields = rest.split_ascii_whitespace();
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some(utime.saturating_add(stime))
}

#[inline]
pub(super) fn mt_app_heavy() -> bool {
    MT_APP_HEAVY.load(std::sync::atomic::Ordering::Relaxed)
}

static MT_POLL_CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sample non-driver sibling-thread CPU load at most once every 500 ms (or
/// 1500 ms when no external threads are present) via `/proc/self/task`.
/// Single-threaded GL processes (only the GL thread plus `g31-*` driver
/// threads) see zero external threads and never trigger. When external
/// application threads burn >= 35% of a core (e.g. a multi-threaded emulator
/// CPU thread or game engine worker), unpin GL + workers across all cores and
/// disable `g31-ioctl` busy-spinning so 4+ busy threads do not starve on 3
/// non-IRQ cores.
#[cfg(target_os = "linux")]
#[cold]
#[inline(never)]
fn poll_mt_app_heavy_slow() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    const ACTIVE_INTERVAL_NS: u64 = 500_000_000;
    const IDLE_INTERVAL_NS: u64 = 1_500_000_000;
    static CLK_TCK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static PREV_WALL: AtomicU64 = AtomicU64::new(0);
    static PREV_TICKS: AtomicU64 = AtomicU64::new(0);
    static SAW_EXT: AtomicBool = AtomicBool::new(false);
    let prev_wall = PREV_WALL.load(Ordering::Relaxed);
    let wall = clock_ns(libc::CLOCK_MONOTONIC);
    let interval = if SAW_EXT.load(Ordering::Relaxed) {
        ACTIVE_INTERVAL_NS
    } else {
        IDLE_INTERVAL_NS
    };
    if prev_wall != 0 && wall.saturating_sub(prev_wall) < interval {
        return mt_app_heavy();
    }
    // SAFETY: `SYS_gettid` takes no arguments and always returns the caller TID.
    let tid_raw = unsafe { libc::syscall(libc::SYS_gettid) };
    let self_tid = if tid_raw > 0 { tid_raw as u64 } else { 0 };
    let mut ext_threads = 0u32;
    let mut ext_ticks = 0u64;
    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(tid_str) = name.to_str() else {
                continue;
            };
            let Ok(tid) = tid_str.parse::<u64>() else {
                continue;
            };
            if tid == self_tid {
                continue;
            }
            let dir = entry.path();
            if let Ok(comm) = std::fs::read_to_string(dir.join("comm"))
                && comm.starts_with("g31-")
            {
                continue;
            }
            ext_threads += 1;
            if let Ok(stat) = std::fs::read_to_string(dir.join("stat"))
                && let Some(t) = parse_proc_stat_ticks(&stat)
            {
                ext_ticks = ext_ticks.saturating_add(t);
            }
        }
    }
    let prev_ticks = PREV_TICKS.swap(ext_ticks, Ordering::Relaxed);
    PREV_WALL.store(wall, Ordering::Relaxed);
    SAW_EXT.store(ext_threads != 0, Ordering::Relaxed);
    if ext_threads == 0 {
        if mt_app_heavy() {
            MT_APP_HEAVY.store(false, Ordering::Relaxed);
        }
        return false;
    }
    if prev_wall == 0 {
        return mt_app_heavy();
    }
    let dt_wall = wall.saturating_sub(prev_wall);
    if dt_wall == 0 || ext_ticks < prev_ticks {
        return mt_app_heavy();
    }
    let clk_tck = *CLK_TCK.get_or_init(|| {
        // SAFETY: standard POSIX sysconf query.
        let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if hz > 0 { hz as u64 } else { 100 }
    });
    let dt_ticks = ext_ticks - prev_ticks;
    let pct_num = u128::from(dt_ticks).saturating_mul(100_000_000_000);
    let pct_den = u128::from(clk_tck).saturating_mul(u128::from(dt_wall));
    let was = mt_app_heavy();
    let now = if was {
        pct_num >= pct_den.saturating_mul(18)
    } else {
        pct_num >= pct_den.saturating_mul(35)
    };
    if now != was {
        MT_APP_HEAVY.store(now, Ordering::Relaxed);
    }
    now
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn poll_mt_app_heavy_slow() -> bool {
    false
}

#[cold]
#[inline(never)]
fn apply_gl_main_affinity(c: &mut Binding, want_non_irq: bool) {
    let allowed = initial_allowed_cpus();
    let non_irq = non_irq_cpus(&allowed);
    if non_irq.len() < allowed.len() {
        if want_non_irq {
            set_thread_affinity(&non_irq);
        } else {
            set_thread_affinity(&allowed);
        }
    }
    c.gl_pinned_non_irq = Some(want_non_irq);
}

#[inline(always)]
fn sync_gl_main_affinity(c: &mut Binding) {
    let n = MT_POLL_CALLS.load(std::sync::atomic::Ordering::Relaxed);
    MT_POLL_CALLS.store(n.wrapping_add(1), std::sync::atomic::Ordering::Relaxed);
    let want_non_irq = if n == 0 || (n & 255) == 0 {
        !poll_mt_app_heavy_slow()
    } else {
        !mt_app_heavy()
    };
    if c.gl_pinned_non_irq != Some(want_non_irq) {
        apply_gl_main_affinity(c, want_non_irq);
    }
}

#[cfg(target_os = "linux")]
fn initial_allowed_cpus() -> Vec<usize> {
    static INITIAL: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    INITIAL
        .get_or_init(|| {
            let mut cpus = Vec::new();
            // SAFETY: standard Linux sched_getaffinity on stack cpu_set_t.
            unsafe {
                let mut mask: libc::cpu_set_t = std::mem::zeroed();
                if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask)
                    == 0
                {
                    for cpu in 0..libc::CPU_SETSIZE as usize {
                        if libc::CPU_ISSET(cpu, &mask) {
                            cpus.push(cpu);
                        }
                    }
                }
            }
            cpus
        })
        .clone()
}

#[cfg(not(target_os = "linux"))]
fn initial_allowed_cpus() -> Vec<usize> {
    Vec::new()
}

/// On systems with `>= 4` allowed CPUs including CPU 0, exclude CPU 0 (which
/// handles Panfrost GPU & timer IRQs on RK3326) from submit/ioctl worker
/// affinity while strictly respecting any narrower `taskset` mask.
fn non_irq_cpus(allowed: &[usize]) -> Vec<usize> {
    if allowed.len() >= 4 && allowed.contains(&0) {
        allowed.iter().copied().filter(|&c| c != 0).collect()
    } else {
        allowed.to_vec()
    }
}

#[cfg(target_os = "linux")]
fn set_thread_affinity(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    // SAFETY: stack cpu_set_t populated from valid CPUs in initial affinity.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn set_thread_affinity(_cpus: &[usize]) {}

const IOCTL_SPIN_WINDOW: Duration = Duration::from_micros(200);
const IOCTL_ACTIVE_WINDOW: Duration = Duration::from_millis(2);

/// Receive the next message on `g31-ioctl`, briefly spinning when recently
/// active on `>= 4`-CPU systems so consecutive passes avoid `futex_wait` /
/// `cpuidle` L1 eviction, then falling back cleanly to blocking `recv` for 0%
/// idle CPU usage.
fn recv_ioctl_msg<T>(
    rx: &std::sync::mpsc::Receiver<T>,
    can_spin: bool,
    recently_active: bool,
    timeout: Option<Duration>,
) -> std::result::Result<T, std::sync::mpsc::RecvTimeoutError> {
    match rx.try_recv() {
        Ok(msg) => return Ok(msg),
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            return Err(std::sync::mpsc::RecvTimeoutError::Disconnected);
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {}
    }
    let spin_start = if can_spin && recently_active {
        let spin_limit = timeout.map_or(IOCTL_SPIN_WINDOW, |t| t.min(IOCTL_SPIN_WINDOW));
        let start = std::time::Instant::now();
        let mut polls = 0u32;
        loop {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            match rx.try_recv() {
                Ok(msg) => return Ok(msg),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(std::sync::mpsc::RecvTimeoutError::Disconnected);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            polls = polls.wrapping_add(1);
            if (polls & 7) == 0 && start.elapsed() >= spin_limit {
                break;
            }
        }
        Some(start)
    } else {
        None
    };
    match timeout {
        Some(t) => {
            let rem = spin_start.map_or(t, |s| t.saturating_sub(s.elapsed()));
            if rem.is_zero() {
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            } else {
                rx.recv_timeout(rem)
            }
        }
        None => rx
            .recv()
            .map_err(|_| std::sync::mpsc::RecvTimeoutError::Disconnected),
    }
}

fn take_pending_buf() -> Vec<Packet> {
    PENDING_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

fn put_pending_buf(mut v: Vec<Packet>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 256 {
        let mut pool = PENDING_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 8 {
            pool.push(v);
        }
    }
}

std::thread_local! {
    static TLS_RASTERS_POOL: std::cell::RefCell<Vec<Vec<g31_linux::RasterState>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn take_rasters_buf(needed: usize) -> Option<Vec<g31_linux::RasterState>> {
    let mut v = TLS_RASTERS_POOL
        .try_with(|cell| cell.borrow_mut().pop())
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            RASTERS_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .unwrap_or_default()
        });
    v.clear();
    if v.capacity() < needed && v.try_reserve_exact(needed).is_err() {
        return None;
    }
    Some(v)
}

fn put_rasters_buf(mut v: Vec<g31_linux::RasterState>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 256 {
        let kept = TLS_RASTERS_POOL
            .try_with(|cell| {
                let mut tls = cell.borrow_mut();
                if tls.len() < 4 {
                    tls.push(std::mem::take(&mut v));
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if !kept && v.capacity() > 0 {
            let mut pool = RASTERS_POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < 8 {
                pool.push(v);
            }
        }
    }
}

pub(super) fn offload_drop(pending: Vec<Packet>) {
    if let Some(workers) = fbo_workers() {
        let mut best_lane = 0usize;
        let mut best_load = LANE_PENDING_DRAWS[0].load(std::sync::atomic::Ordering::Relaxed);
        for cand in [2usize, 3] {
            let load = LANE_PENDING_DRAWS[cand].load(std::sync::atomic::Ordering::Relaxed);
            if load < best_load {
                best_load = load;
                best_lane = cand;
            }
        }
        let _ = workers[best_lane].send(WorkerMsg::DropPackets(pending));
    }
}

/// The async pass was admitted with space for one preload list. Its shape
/// may grow to MAX_PACKED_TRIANGLES, but never past the unscissored limit.
/// Internal copies are the only packets guaranteeing opaque replacement.
fn copy_preload(
    size: [u32; 2],
    bounds: Option<[u32; 4]>,
    ops: usize,
    packets: &[Packet],
) -> Option<crate::preload::Geometry> {
    if packets.is_empty()
        || ops > g31_linux::MAX_PACKED_PASS_TRIANGLES - g31_linux::MAX_PACKED_TRIANGLES
        || packets.iter().any(|p| p.copy_rect.is_none())
    {
        return None;
    }
    Some(crate::preload::Geometry::for_writes(
        size,
        bounds,
        packets.iter().filter_map(|p| p.copy_rect),
    ))
}

struct FastIoctlJob {
    work: FboWorkBox,
    images: PreparedReads,
    prepared: g31_linux::PreparedFastSubmit,
}

enum IoctlMsg {
    Fast {
        seq: u64,
        job: FastJobBox,
    },
    /// 1-draw multi-texture blit (e.g. 4-attachment MRT blit) routed 1-hop
    /// directly from `gl_main` to hot `g31-ioctl`, bypassing `w1`/`w3` and
    /// waking immediately on `slot.wait_submitted()` once upstream `MrtWork` submits.
    DirectFallback {
        seq: u64,
        work: FboWorkBox,
    },
    Skip {
        seq: u64,
    },
}

/// Strictly ordered per-sequence queue with a cross-context ready-item safety
/// valve. Fast path (`seq == next_seq` and ready) executes immediately with
/// zero buffering; out-of-order arrivals from parallel encoders are held in a
/// tiny `Vec` and drained in exact `seq` order.
struct OrderedQueue<T> {
    next_seq: u64,
    pending: Vec<(u64, T)>,
    completed_ahead: Vec<u64>,
}

impl<T> OrderedQueue<T> {
    const fn new() -> Self {
        Self {
            next_seq: 0,
            pending: Vec::new(),
            completed_ahead: Vec::new(),
        }
    }

    fn advance_completed(&mut self) {
        while let Some(pos) = self
            .completed_ahead
            .iter()
            .position(|&s| s == self.next_seq)
        {
            self.completed_ahead.swap_remove(pos);
            self.next_seq += 1;
        }
    }

    fn push(&mut self, seq: u64, item: T) {
        self.pending.push((seq, item));
    }

    /// Pop the next strictly-ordered item (`seq == next_seq`) if ready, or if
    /// `next_seq` is blocked on a cross-context dependency, pop any buffered
    /// ready item (`seq > next_seq`) so it can unblock `next_seq`.
    /// When `allow_blocked_head` is true (after timeout or disconnect):
    /// - if `next_seq` is present and no buffered item is ready, pops `next_seq`
    ///   so the caller can wait on an external lane (e.g. `MrtWork`);
    /// - if `next_seq` has not arrived yet (e.g. a parallel `Fallback` pass on
    ///   `w0`/`w1` waiting on a cross-context `Fast` pass with `seq > next_seq`),
    ///   pops the lowest-`seq` ready buffered item to prevent any deadlock.
    fn pop_next(
        &mut self,
        mut is_ready: impl FnMut(&T) -> bool,
        allow_blocked_head: bool,
    ) -> Option<T> {
        self.advance_completed();
        if let Some(pos) = self.pending.iter().position(|(s, _)| *s == self.next_seq) {
            if is_ready(&self.pending[pos].1) {
                let (_, item) = self.pending.swap_remove(pos);
                self.next_seq += 1;
                return Some(item);
            }
            if let Some(rpos) = self
                .pending
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != pos)
                .min_by_key(|&(_, (s, _))| *s)
                .filter(|&(_, (_, it))| is_ready(it))
                .map(|(i, _)| i)
            {
                let (seq, item) = self.pending.swap_remove(rpos);
                self.completed_ahead.push(seq);
                return Some(item);
            }
            if allow_blocked_head {
                let (_, item) = self.pending.swap_remove(pos);
                self.next_seq += 1;
                return Some(item);
            }
            return None;
        }
        if allow_blocked_head
            && let Some(rpos) = self
                .pending
                .iter()
                .enumerate()
                .filter(|&(_, (_, it))| is_ready(it))
                .min_by_key(|&(_, (s, _))| *s)
                .map(|(i, _)| i)
        {
            let (seq, item) = self.pending.swap_remove(rpos);
            self.completed_ahead.push(seq);
            return Some(item);
        }
        None
    }

    fn has_pending(&mut self) -> bool {
        self.advance_completed();
        !self.pending.is_empty()
    }
}

struct SeqSkipGuard<'a> {
    tx: &'a std::sync::mpsc::Sender<IoctlMsg>,
    seq: u64,
    sent: bool,
}

impl Drop for SeqSkipGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.sent {
            let _ = self.tx.send(IoctlMsg::Skip { seq: self.seq });
        }
    }
}

static NEXT_FBO_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn wait_source_ready(w: &WaitSource) -> bool {
    match w {
        WaitSource::Ready(_) => true,
        WaitSource::Pending(slot) => slot.poll_submitted().is_some(),
    }
}

fn ioctl_msg_ready(msg: &IoctlMsg) -> bool {
    match msg {
        IoctlMsg::Skip { .. } => true,
        IoctlMsg::Fast { job, .. } => job.work.fs_waits.iter().all(wait_source_ready),
        IoctlMsg::DirectFallback { work, .. } => work.fs_waits.iter().all(wait_source_ready),
    }
}

/// 1-draw pass sampling `>= 3` textures (such as 4-attachment MRT blit) that
/// cannot use `fast_pass` (`view_count > 2`), routed 1-hop directly to hot
/// `g31-ioctl` in parallel with `MrtWork` on `w0`/`w2`.
fn is_direct_multi_tex_blit(work: &FboWork) -> bool {
    work.pending.len() == 1
        && work.clears.is_empty()
        && work.dst.samples == 0
        && work.server_waits.len() <= 4
        && !work.pending[0].state.extra_textures.is_empty()
}

/// Fast host-side filter on `gl_main` before assigning an `ioctl_seq`.
/// Passes that cannot qualify for `fast_pass` (multi-draw `> 3`, MSAA, `> 4`
/// server waits, or `>= 3` sampled textures such as 4-attachment MRT blits)
/// skip `prepare_fbo_work` and `IoctlMsg::Skip` completely and execute
/// directly in parallel on `w0`/`w1`/`w2`/`w3` without waking `g31-ioctl`.
fn may_use_fast_pass(work: &FboWork) -> bool {
    work.pending.len() <= 3
        && work.pending.len().saturating_add(work.clears.len()) <= 3
        && work.dst.samples == 0
        && work.server_waits.len() <= 4
}

fn prepare_fbo_work(
    work: &FboWork,
) -> std::result::Result<Option<(PreparedReads, g31_linux::PreparedFastSubmit)>, ()> {
    if !may_use_fast_pass(work) {
        return Ok(None);
    }
    let images = {
        let held_guard = work
            .held_slot
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
        let owned_writes: &[g31_linux::ImageWrite] = held_guard
            .as_ref()
            .and_then(|g| g.leases.as_deref())
            .unwrap_or(&[]);
        if work.pending.is_empty() {
            PreparedReads::Empty
        } else if work.pending.len() == 1 {
            let packet = &work.pending[0];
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
            PreparedReads::One(prep)
        } else {
            let mut vec: Vec<Option<super::super::texture::Prepared>> = Vec::new();
            if vec.try_reserve_exact(work.pending.len()).is_err() {
                return Err(());
            }
            let mut last_single: Option<(&super::super::texture::Sample, usize)> = None;
            for packet in &work.pending {
                if packet.state.second_texture.is_none()
                    && packet.state.extra_textures.is_empty()
                    && let Some(s) = packet.state.texture.as_ref()
                    && let Some((prev_s, prev_idx)) = last_single
                    && s.same_single_key(prev_s)
                    && let Some(prev_prep) = vec[prev_idx].as_ref()
                {
                    vec.push(Some(prev_prep.clone_in_pass()));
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
                {
                    last_single = Some((s, vec.len()));
                }
                vec.push(prep);
            }
            PreparedReads::Many(vec)
        }
    };
    let ds = if work.elide_zs {
        None
    } else {
        work.depth.as_ref().map(|p| g31_linux::DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: work.clear_depth,
            clear_stencil: work.clear_stencil,
        })
    };
    let target = stream::color(&work.dst);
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
    let tile_clip = if work.keep_color
        && (ds.is_none() || work.depth_only_restore || work.full_zs_restore)
        && work.clears.is_empty()
    {
        stream::pass_tile_bounds(
            work.dst.size,
            &work.layout,
            &work.pending,
            Some(&work.rasters),
        )
    } else {
        None
    };
    let copy_geometry =
        if work.keep_color && ds.is_none() && !work.layout.flip_y && work.clears.is_empty() {
            copy_preload(
                work.dst.size,
                tile_clip.map(|(_, b)| b),
                work.layout.operations,
                &work.pending,
            )
        } else {
            None
        };
    let preload_color =
        if work.keep_color && copy_geometry.as_ref().is_none_or(|g| !g.points.is_empty()) {
            Some(
                target
                    .load_view(&work.device, work.dst.offset)
                    .map_err(|_| ())?,
            )
        } else {
            None
        };
    let forward = work
        .forward_pixels
        .then(|| work.device.with_forward_pixel_kill());
    let dev = forward.as_ref().unwrap_or(&work.device);
    let pooled = dev.with_batch_pool(&work.pool);
    let opts = g31_linux::ListSubmitOpts {
        store_zs: !work.depth_only_restore && !work.discard_zs,
        allow_crc: !work.keep_color && !work.full_zs_restore && work.clears.is_empty(),
        tile_bounds: tile_clip.map(|(_, tb)| tb),
    };
    let prepared = work
        .layout
        .with_list_draws(
            work.dst.size,
            work.dst.samples,
            &work.pending,
            &prepared_clears,
            images.as_list(),
            Some(&work.rasters),
            stream::Preload {
                color_geometry: copy_geometry.as_ref(),
                color: preload_color.as_ref(),
                color_scissor: None,
                depth_only: preload_depth.as_ref(),
                depth_full: work.full_zs_restore,
            },
            |draws, attached| {
                if draws.len() > 3 || attached != ds.is_some() {
                    return Ok(Some(None));
                }
                match pooled.prepare_fast_draws(
                    work.dst.size,
                    work.dst.stride,
                    work.clear_rgba,
                    draws,
                    target,
                    u64::from(work.dst.offset),
                    ds,
                    opts,
                ) {
                    Ok(Some(prep)) => Ok(Some(Some(prep))),
                    Ok(None) => Ok(Some(None)),
                    Err(_) => Err(INVALID_OPERATION),
                }
            },
        )
        .map_err(|_| ())?
        .flatten();
    Ok(prepared.map(|p| (images, p)))
}

fn finish_fast_fbo_work(
    work: &FboWork,
    prepared: g31_linux::PreparedFastSubmit,
) -> std::result::Result<g31_linux::Fence, ()> {
    let mut held_guard = work
        .held_slot
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
    let owned_writes: &[g31_linux::ImageWrite] = held_guard
        .as_ref()
        .and_then(|g| g.leases.as_deref())
        .unwrap_or(&[]);
    let forward = work
        .forward_pixels
        .then(|| work.device.with_forward_pixel_kill());
    let dev = forward.as_ref().unwrap_or(&work.device);
    let mut ready_stack: [std::mem::MaybeUninit<&g31_linux::Fence>; 8] =
        [const { std::mem::MaybeUninit::uninit() }; 8];
    let mut ready_stack_len = 0usize;
    let mut ready_heap: Vec<&g31_linux::Fence> = Vec::new();
    let mut has_pending = false;
    for w in &work.fs_waits {
        if let Some(f) = w.as_ready() {
            if ready_heap.is_empty() && ready_stack_len < ready_stack.len() {
                ready_stack[ready_stack_len].write(f);
                ready_stack_len += 1;
            } else {
                if ready_heap.is_empty() {
                    ready_heap.reserve(work.fs_waits.len());
                    for slot in &ready_stack[..ready_stack_len] {
                        // SAFETY: slots `..ready_stack_len` were initialized above.
                        ready_heap.push(unsafe { slot.assume_init() });
                    }
                }
                ready_heap.push(f);
            }
        } else {
            has_pending = true;
        }
    }
    let ready_waits: &[&g31_linux::Fence] = if ready_heap.is_empty() {
        // SAFETY: `&Fence` is Copy and slots `..ready_stack_len` are initialized.
        unsafe {
            std::slice::from_raw_parts(
                ready_stack.as_ptr().cast::<&g31_linux::Fence>(),
                ready_stack_len,
            )
        }
    } else {
        &ready_heap
    };
    let resolve_waits = || -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = if has_pending {
            Vec::with_capacity(work.fs_waits.len())
        } else {
            Vec::new()
        };
        for w in &work.fs_waits {
            if w.as_ready().is_none() {
                out.push(w.resolve()?);
            }
        }
        if let Some((src_slot, targets)) = &work.deferred_war {
            let mut acquired = {
                let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(leases) = guard.leases.as_mut() {
                    if !leases.is_empty()
                        && leases
                            .iter()
                            .all(|w| targets.iter().flatten().any(|b| w.owns(b)))
                    {
                        guard.leases.take().unwrap_or_default()
                    } else {
                        let mut taken = Vec::with_capacity(2);
                        let mut keep = Vec::with_capacity(leases.len());
                        for w in leases.drain(..) {
                            if targets.iter().flatten().any(|b| w.owns(b)) {
                                taken.push(w);
                            } else {
                                keep.push(w);
                            }
                        }
                        if keep.is_empty() {
                            guard.leases = None;
                        } else {
                            *leases = keep;
                        }
                        taken
                    }
                } else {
                    Vec::new()
                }
            };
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
        let pending_reads = work.deferred_reads.take();
        if !pending_reads.is_empty() {
            let mut owned = work
                .deferred_read_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (src_slot, bufs, ids) in pending_reads {
                let (taken, retired_ok) = take_write_slot_ids(&src_slot, &ids);
                if retired_ok == Some(false) {
                    return Err(std::io::Error::other("deferred fbo read producer failed"));
                }
                if let Some(leases) = taken {
                    owned.extend(leases);
                }
                for buf in bufs {
                    if !owned.iter().any(|w| w.owns(&buf)) {
                        owned.push(buf.begin_image_write(None)?);
                    }
                }
            }
        }
        Ok(out)
    };
    let has_deferred_reads = !work.deferred_skip_ids.is_empty();
    let wait_fn: Option<&dyn Fn() -> std::io::Result<Vec<g31_linux::Fence>>> =
        (has_pending || work.deferred_war.is_some() || has_deferred_reads)
            .then_some(&resolve_waits as _);
    let mut server_stack: [std::mem::MaybeUninit<&g31_linux::Fence>; 4] =
        [const { std::mem::MaybeUninit::uninit() }; 4];
    for (slot, f) in server_stack.iter_mut().zip(&work.server_waits) {
        slot.write(f);
    }
    // SAFETY: `prepare_fbo_work` verified `server_waits.len() <= 4` and `&Fence` is Copy.
    let server_refs: &[&g31_linux::Fence] = unsafe {
        std::slice::from_raw_parts(
            server_stack.as_ptr().cast::<&g31_linux::Fence>(),
            work.server_waits.len(),
        )
    };
    let deferred_owned = has_deferred_reads.then_some(&work.deferred_read_owned);
    let submit_res = prepared.submit(
        dev,
        server_refs,
        ready_waits,
        wait_fn,
        owned_writes,
        deferred_owned,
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
    Ok(fence)
}

fn complete_fbo_work(
    work: FboWork,
    res: std::result::Result<(g31_linux::Fence, PreparedReads), ()>,
) {
    match res {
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
                lane,
                pending_cost,
                ..
            } = work;
            let slot_cb = write_slot;
            let held_cb = held_slot;
            let pass_fence = fence.clone();
            let initialized = depth.map(|p| p.initialized);
            worker_slot.finish_if_building(WorkerState::Submitted { fence: pass_fence });
            fence.on_complete(move |ok| {
                if ok && let Some(z) = initialized {
                    z.publish(depth_publish);
                }
                release_write_slot(&slot_cb, ok);
                if let Some(s) = &held_cb {
                    release_write_slot(s, ok);
                }
                drop(reads);
                done.complete(ok);
            });
            put_pending_buf(pending);
            put_rasters_buf(rasters);
            release_lane_load(lane, pending_cost);
        }
        Err(()) => {
            let FboWork {
                pending,
                rasters,
                write_slot,
                held_slot,
                worker_slot,
                done,
                lane,
                pending_cost,
                ..
            } = work;
            release_write_slot(&write_slot, false);
            if let Some(s) = &held_slot {
                release_write_slot(s, false);
            }
            worker_slot.finish(WorkerState::Failed);
            done.complete(false);
            put_pending_buf(pending);
            put_rasters_buf(rasters);
            release_lane_load(lane, pending_cost);
        }
    }
}

fn spawn_ioctl_worker() -> Option<std::sync::mpsc::Sender<IoctlMsg>> {
    let (tx, rx) = std::sync::mpsc::channel::<IoctlMsg>();
    let allowed = initial_allowed_cpus();
    let worker_cpus = non_irq_cpus(&allowed);
    let exclude_irq = worker_cpus.len() < allowed.len();
    let can_spin = allowed.len() >= 4;
    std::thread::Builder::new()
        .name("g31-ioctl".into())
        .spawn(move || {
            if exclude_irq {
                set_thread_affinity(&worker_cpus);
            }
            let mut last_work: Option<std::time::Instant> = None;
            let mut queue: OrderedQueue<IoctlMsg> = OrderedQueue::new();
            let mut disconnected = false;
            loop {
                while let Ok(msg) = rx.try_recv() {
                    let seq = match &msg {
                        IoctlMsg::Fast { seq, .. }
                        | IoctlMsg::DirectFallback { seq, .. }
                        | IoctlMsg::Skip { seq } => *seq,
                    };
                    queue.push(seq, msg);
                }
                if let Some(item) = queue.pop_next(ioctl_msg_ready, false) {
                    match item {
                        IoctlMsg::Fast { job, .. } => {
                            let FastIoctlJob {
                                work,
                                images,
                                prepared,
                            } = job.into_inner();
                            let res = finish_fast_fbo_work(&work, prepared).map(|f| (f, images));
                            complete_fbo_work(work.into_inner(), res);
                            last_work = Some(std::time::Instant::now());
                        }
                        IoctlMsg::DirectFallback { work, .. } => {
                            reset_fast_streak();
                            let res = execute_fbo_work(&work);
                            complete_fbo_work(work.into_inner(), res);
                            last_work = Some(std::time::Instant::now());
                        }
                        IoctlMsg::Skip { .. } => {}
                    }
                    continue;
                }
                if disconnected {
                    if let Some(item) = queue.pop_next(ioctl_msg_ready, true) {
                        match item {
                            IoctlMsg::Fast { job, .. } => {
                                let FastIoctlJob {
                                    work,
                                    images,
                                    prepared,
                                } = job.into_inner();
                                let res =
                                    finish_fast_fbo_work(&work, prepared).map(|f| (f, images));
                                complete_fbo_work(work.into_inner(), res);
                            }
                            IoctlMsg::DirectFallback { work, .. } => {
                                let res = execute_fbo_work(&work);
                                complete_fbo_work(work.into_inner(), res);
                            }
                            IoctlMsg::Skip { .. } => {}
                        }
                        continue;
                    }
                    return;
                }
                let recently_active = last_work.is_some_and(|t| t.elapsed() < IOCTL_ACTIVE_WINDOW);
                if queue.has_pending() {
                    // Never busy-spin while a buffered pass is waiting on an
                    // upstream `Fallback`/`MrtWork` worker on another core.
                    match recv_ioctl_msg(&rx, false, false, Some(Duration::from_micros(200))) {
                        Ok(msg) => {
                            let seq = match &msg {
                                IoctlMsg::Fast { seq, .. }
                                | IoctlMsg::DirectFallback { seq, .. }
                                | IoctlMsg::Skip { seq } => *seq,
                            };
                            queue.push(seq, msg);
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if let Some(item) = queue.pop_next(ioctl_msg_ready, true) {
                                match item {
                                    IoctlMsg::Fast { job, .. } => {
                                        let FastIoctlJob {
                                            work,
                                            images,
                                            prepared,
                                        } = job.into_inner();
                                        let res = finish_fast_fbo_work(&work, prepared)
                                            .map(|f| (f, images));
                                        complete_fbo_work(work.into_inner(), res);
                                        last_work = Some(std::time::Instant::now());
                                    }
                                    IoctlMsg::DirectFallback { work, .. } => {
                                        reset_fast_streak();
                                        let res = execute_fbo_work(&work);
                                        complete_fbo_work(work.into_inner(), res);
                                        last_work = Some(std::time::Instant::now());
                                    }
                                    IoctlMsg::Skip { .. } => {}
                                }
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            disconnected = true;
                        }
                    }
                } else {
                    match recv_ioctl_msg(&rx, can_spin && !mt_app_heavy(), recently_active, None) {
                        Ok(msg) => {
                            let seq = match &msg {
                                IoctlMsg::Fast { seq, .. }
                                | IoctlMsg::DirectFallback { seq, .. }
                                | IoctlMsg::Skip { seq } => *seq,
                            };
                            queue.push(seq, msg);
                        }
                        Err(_) => {
                            disconnected = true;
                        }
                    }
                }
            }
        })
        .ok()?;
    Some(tx)
}

fn ioctl_worker() -> Option<&'static std::sync::mpsc::Sender<IoctlMsg>> {
    static WORKER: std::sync::OnceLock<Option<std::sync::mpsc::Sender<IoctlMsg>>> =
        std::sync::OnceLock::new();
    WORKER.get_or_init(spawn_ioctl_worker).as_ref()
}

static LANE_PENDING_DRAWS: [std::sync::atomic::AtomicUsize; 4] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 4];

#[inline]
fn pick_least_loaded_lane() -> usize {
    const CANDIDATES: [usize; 3] = [0, 2, 3];
    let mut best_lane = CANDIDATES[0];
    let mut best_load = LANE_PENDING_DRAWS[best_lane].load(std::sync::atomic::Ordering::Relaxed);
    if best_load == 0 {
        return best_lane;
    }
    for &cand in &CANDIDATES[1..] {
        let load = LANE_PENDING_DRAWS[cand].load(std::sync::atomic::Ordering::Relaxed);
        if load < best_load {
            best_load = load;
            best_lane = cand;
            if load == 0 {
                break;
            }
        }
    }
    best_lane
}

#[inline]
fn release_lane_load(lane: usize, cost: usize) {
    if cost != 0 && lane < LANE_PENDING_DRAWS.len() {
        LANE_PENDING_DRAWS[lane].fetch_sub(cost, std::sync::atomic::Ordering::Relaxed);
    }
}

fn send_fbo_work(mut work: FboWorkBox) -> std::result::Result<(), FboWorkBox> {
    if is_direct_multi_tex_blit(&work) {
        let Some(ioctl_tx) = ioctl_worker() else {
            return Err(work);
        };
        let seq = NEXT_FBO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        work.ioctl_seq = seq;
        return match ioctl_tx.send(IoctlMsg::DirectFallback { seq, work }) {
            Ok(()) => Ok(()),
            Err(e) => match e.0 {
                IoctlMsg::DirectFallback { work, .. } => Err(work),
                _ => unreachable!(),
            },
        };
    }
    let Some(workers) = fbo_workers() else {
        return Err(work);
    };
    let mt_heavy = mt_app_heavy();
    let fast_eligible = !mt_heavy && may_use_fast_pass(&work);
    let (ioctl_tx, seq, pending_cost) = if fast_eligible {
        let Some(tx) = ioctl_worker() else {
            return Err(work);
        };
        let s = NEXT_FBO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (Some(tx), s, 0usize)
    } else {
        if mt_heavy {
            work.lane = pick_least_loaded_lane();
        }
        let cost = work.pending.len().saturating_add(8);
        LANE_PENDING_DRAWS[work.lane].fetch_add(cost, std::sync::atomic::Ordering::Relaxed);
        (None, u64::MAX, cost)
    };
    work.pending_cost = pending_cost;
    work.ioctl_seq = seq;
    let lane = work.lane;
    match workers[lane].send(WorkerMsg::Submit(work)) {
        Ok(()) => Ok(()),
        Err(e) => {
            release_lane_load(lane, pending_cost);
            if let Some(tx) = ioctl_tx {
                let _ = tx.send(IoctlMsg::Skip { seq });
            }
            match e.0 {
                WorkerMsg::Submit(mut w) => {
                    w.pending_cost = 0;
                    Err(w)
                }
                _ => unreachable!(),
            }
        }
    }
}

fn execute_fbo_work(work: &FboWork) -> std::result::Result<(g31_linux::Fence, PreparedReads), ()> {
    let mut held_guard = work
        .held_slot
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
    let owned_writes: &[g31_linux::ImageWrite] = held_guard
        .as_ref()
        .and_then(|g| g.leases.as_deref())
        .unwrap_or(&[]);
    let images = if work.pending.is_empty() {
        PreparedReads::Empty
    } else if work.pending.len() == 1 {
        let packet = &work.pending[0];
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
        PreparedReads::One(prep)
    } else if work.pending.len() > 128 {
        #[inline(never)]
        fn prepare_many_reads(
            work: &FboWork,
            owned_writes: &[g31_linux::ImageWrite],
        ) -> std::result::Result<PreparedReads, ()> {
            let mut items: Vec<super::super::texture::Prepared> = Vec::new();
            let mut map: Vec<Option<usize>> = Vec::new();
            if map.try_reserve_exact(work.pending.len()).is_err() {
                return Err(());
            }
            let mut recent: [Option<(&super::super::texture::Sample, usize)>; 512] = [None; 512];
            for packet in &work.pending {
                if packet.state.second_texture.is_none()
                    && packet.state.extra_textures.is_empty()
                    && let Some(s) = packet.state.texture.as_ref()
                {
                    let slot = s.single_cache_slot();
                    if let Some((prev_s, idx)) = recent[slot]
                        && s.same_single_key(prev_s)
                    {
                        map.push(Some(idx));
                        continue;
                    }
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
                if let Some(p) = prep {
                    let idx = items.len();
                    items.push(p);
                    if packet.state.second_texture.is_none()
                        && packet.state.extra_textures.is_empty()
                        && let Some(s) = packet.state.texture.as_ref()
                    {
                        recent[s.single_cache_slot()] = Some((s, idx));
                    }
                    map.push(Some(idx));
                } else {
                    map.push(None);
                }
            }
            Ok(PreparedReads::Unique { items, map })
        }
        prepare_many_reads(work, owned_writes)?
    } else {
        let mut items: Vec<super::super::texture::Prepared> = Vec::new();
        let mut map: Vec<Option<usize>> = Vec::new();
        if map.try_reserve_exact(work.pending.len()).is_err() {
            return Err(());
        }
        let mut recent: [Option<(&super::super::texture::Sample, usize)>; 16] = [None; 16];
        let mut recent_next = 0usize;
        for packet in &work.pending {
            if packet.state.second_texture.is_none()
                && packet.state.extra_textures.is_empty()
                && let Some(s) = packet.state.texture.as_ref()
                && let Some(idx) = recent
                    .iter()
                    .flatten()
                    .find_map(|&(prev_s, idx)| s.same_single_key(prev_s).then_some(idx))
            {
                map.push(Some(idx));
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
            if let Some(p) = prep {
                let idx = items.len();
                items.push(p);
                if packet.state.second_texture.is_none()
                    && packet.state.extra_textures.is_empty()
                    && let Some(s) = packet.state.texture.as_ref()
                {
                    recent[recent_next] = Some((s, idx));
                    recent_next = (recent_next + 1) & 15;
                }
                map.push(Some(idx));
            } else {
                map.push(None);
            }
        }
        PreparedReads::Unique { items, map }
    };
    let ds = if work.elide_zs {
        None
    } else {
        work.depth.as_ref().map(|p| g31_linux::DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: work.clear_depth,
            clear_stencil: work.clear_stencil,
        })
    };
    let target = stream::color(&work.dst);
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
    let tile_clip = if work.keep_color
        && (ds.is_none() || work.depth_only_restore || work.full_zs_restore)
        && work.clears.is_empty()
    {
        stream::pass_tile_bounds(
            work.dst.size,
            &work.layout,
            &work.pending,
            Some(&work.rasters),
        )
    } else {
        None
    };
    let copy_geometry =
        if work.keep_color && ds.is_none() && !work.layout.flip_y && work.clears.is_empty() {
            copy_preload(
                work.dst.size,
                tile_clip.map(|(_, b)| b),
                work.layout.operations,
                &work.pending,
            )
        } else {
            None
        };
    let preload_color =
        if work.keep_color && copy_geometry.as_ref().is_none_or(|g| !g.points.is_empty()) {
            Some(
                target
                    .load_view(&work.device, work.dst.offset)
                    .map_err(|_| ())?,
            )
        } else {
            None
        };
    let forward = work
        .forward_pixels
        .then(|| work.device.with_forward_pixel_kill());
    let dev = forward.as_ref().unwrap_or(&work.device);
    let pooled = dev.with_batch_pool(&work.pool);
    let mut ready_stack: [std::mem::MaybeUninit<&g31_linux::Fence>; 8] =
        [const { std::mem::MaybeUninit::uninit() }; 8];
    let mut ready_stack_len = 0usize;
    let mut ready_heap: Vec<&g31_linux::Fence> = Vec::new();
    let mut has_pending = false;
    for w in &work.fs_waits {
        if let Some(f) = w.as_ready() {
            if ready_heap.is_empty() && ready_stack_len < ready_stack.len() {
                ready_stack[ready_stack_len].write(f);
                ready_stack_len += 1;
            } else {
                if ready_heap.is_empty() {
                    ready_heap.reserve(work.fs_waits.len());
                    for slot in &ready_stack[..ready_stack_len] {
                        // SAFETY: slots `..ready_stack_len` were initialized above.
                        ready_heap.push(unsafe { slot.assume_init() });
                    }
                }
                ready_heap.push(f);
            }
        } else {
            has_pending = true;
        }
    }
    let ready_waits: &[&g31_linux::Fence] = if ready_heap.is_empty() {
        // SAFETY: `&Fence` is Copy and slots `..ready_stack_len` are initialized.
        unsafe {
            std::slice::from_raw_parts(
                ready_stack.as_ptr().cast::<&g31_linux::Fence>(),
                ready_stack_len,
            )
        }
    } else {
        &ready_heap
    };
    let resolve_waits = || -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = if has_pending {
            Vec::with_capacity(work.fs_waits.len())
        } else {
            Vec::new()
        };
        for w in &work.fs_waits {
            if w.as_ready().is_none() {
                out.push(w.resolve()?);
            }
        }
        if let Some((src_slot, targets)) = &work.deferred_war {
            let mut acquired = {
                let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(leases) = guard.leases.as_mut() {
                    if !leases.is_empty()
                        && leases
                            .iter()
                            .all(|w| targets.iter().flatten().any(|b| w.owns(b)))
                    {
                        guard.leases.take().unwrap_or_default()
                    } else {
                        let mut taken = Vec::with_capacity(2);
                        let mut keep = Vec::with_capacity(leases.len());
                        for w in leases.drain(..) {
                            if targets.iter().flatten().any(|b| w.owns(b)) {
                                taken.push(w);
                            } else {
                                keep.push(w);
                            }
                        }
                        if keep.is_empty() {
                            guard.leases = None;
                        } else {
                            *leases = keep;
                        }
                        taken
                    }
                } else {
                    Vec::new()
                }
            };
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
        let pending_reads = work.deferred_reads.take();
        if !pending_reads.is_empty() {
            let mut owned = work
                .deferred_read_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (src_slot, bufs, ids) in pending_reads {
                let (taken, retired_ok) = take_write_slot_ids(&src_slot, &ids);
                if retired_ok == Some(false) {
                    return Err(std::io::Error::other("deferred fbo read producer failed"));
                }
                if let Some(leases) = taken {
                    owned.extend(leases);
                }
                for buf in bufs {
                    if !owned.iter().any(|w| w.owns(&buf)) {
                        owned.push(buf.begin_image_write(None)?);
                    }
                }
            }
        }
        Ok(out)
    };
    let has_deferred_reads = !work.deferred_skip_ids.is_empty();
    let wait_fn: Option<&dyn Fn() -> std::io::Result<Vec<g31_linux::Fence>>> =
        (has_pending || work.deferred_war.is_some() || has_deferred_reads)
            .then_some(&resolve_waits as _);
    let mut server_stack: [std::mem::MaybeUninit<&g31_linux::Fence>; 4] =
        [const { std::mem::MaybeUninit::uninit() }; 4];
    let mut server_heap: Vec<&g31_linux::Fence> = Vec::new();
    let server_refs: &[&g31_linux::Fence] = if work.server_waits.len() <= server_stack.len() {
        for (slot, f) in server_stack.iter_mut().zip(&work.server_waits) {
            slot.write(f);
        }
        // SAFETY: `&Fence` is Copy and the first `work.server_waits.len()` slots are initialized.
        unsafe {
            std::slice::from_raw_parts(
                server_stack.as_ptr().cast::<&g31_linux::Fence>(),
                work.server_waits.len(),
            )
        }
    } else {
        server_heap.extend(work.server_waits.iter());
        &server_heap
    };
    let opts = g31_linux::ListSubmitOpts {
        store_zs: !work.depth_only_restore && !work.discard_zs,
        allow_crc: !work.keep_color && !work.full_zs_restore && work.clears.is_empty(),
        tile_bounds: tile_clip.map(|(_, tb)| tb),
    };
    let deferred_owned = has_deferred_reads.then_some(&work.deferred_read_owned);
    let submit_res = work
        .layout
        .with_list_draws(
            work.dst.size,
            work.dst.samples,
            &work.pending,
            &prepared_clears,
            images.as_list(),
            Some(&work.rasters),
            stream::Preload {
                color_geometry: copy_geometry.as_ref(),
                color: preload_color.as_ref(),
                color_scissor: None,
                depth_only: preload_depth.as_ref(),
                depth_full: work.full_zs_restore,
            },
            |draws, attached| {
                let _hook = SubmittedHookGuard::arm(&work.worker_slot);
                if draws.len() <= 3 && work.dst.samples == 0 && attached == ds.is_some() {
                    match pooled.try_submit_fast_draws(
                        work.dst.size,
                        work.dst.stride,
                        work.clear_rgba,
                        draws,
                        target,
                        u64::from(work.dst.offset),
                        ds,
                        server_refs,
                        ready_waits,
                        wait_fn,
                        owned_writes,
                        deferred_owned,
                        opts,
                    ) {
                        Ok(Some(fence)) => return Ok(Some(Ok(fence))),
                        Ok(None) => {}
                        Err(e) => return Ok(Some(Err(e))),
                    }
                }
                let Some(batch) = g31_linux::PreparedLists::prepare_draws(
                    work.dst.size,
                    work.dst.stride,
                    work.clear_rgba,
                    draws,
                    attached,
                )
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::OutOfMemory {
                        OUT_OF_MEMORY
                    } else {
                        INVALID_OPERATION
                    }
                })?
                else {
                    return Ok(None);
                };
                Ok(Some(pooled.submit_lists_deferred_waits_opts(
                    batch,
                    target,
                    u64::from(work.dst.offset),
                    ds,
                    server_refs,
                    ready_waits,
                    wait_fn,
                    owned_writes,
                    deferred_owned,
                    opts,
                )))
            },
        )
        .map_err(|_| ())?
        .ok_or(())?;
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
    let mut last_single: Option<(&super::super::texture::Sample, usize)> = None;
    for packet in &work.pending {
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && let Some((prev_s, prev_idx)) = last_single
            && s.same_single_key(prev_s)
            && let Some(prev_prep) = images[prev_idx].as_ref()
        {
            images.push(Some(prev_prep.clone_in_pass()));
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
        {
            last_single = Some((s, images.len()));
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
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: work.clear_depth,
            clear_stencil: work.clear_stencil,
        })
    };
    let load = work.clear.map_or(g31_linux::ColorLoad::Keep, |v| {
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
    let mut ready_stack: [std::mem::MaybeUninit<&g31_linux::Fence>; 8] =
        [const { std::mem::MaybeUninit::uninit() }; 8];
    let mut ready_stack_len = 0usize;
    let mut ready_heap: Vec<&g31_linux::Fence> = Vec::new();
    let mut has_pending = false;
    for w in &work.fs_waits {
        if let Some(f) = w.as_ready() {
            if ready_heap.is_empty() && ready_stack_len < ready_stack.len() {
                ready_stack[ready_stack_len].write(f);
                ready_stack_len += 1;
            } else {
                if ready_heap.is_empty() {
                    ready_heap.reserve(work.fs_waits.len());
                    for slot in &ready_stack[..ready_stack_len] {
                        // SAFETY: slots `..ready_stack_len` were initialized above.
                        ready_heap.push(unsafe { slot.assume_init() });
                    }
                }
                ready_heap.push(f);
            }
        } else {
            has_pending = true;
        }
    }
    let ready_waits: &[&g31_linux::Fence] = if ready_heap.is_empty() {
        // SAFETY: `&Fence` is Copy and slots `..ready_stack_len` are initialized.
        unsafe {
            std::slice::from_raw_parts(
                ready_stack.as_ptr().cast::<&g31_linux::Fence>(),
                ready_stack_len,
            )
        }
    } else {
        &ready_heap
    };
    let resolve_waits = || -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = if has_pending {
            Vec::with_capacity(work.fs_waits.len())
        } else {
            Vec::new()
        };
        for w in &work.fs_waits {
            if w.as_ready().is_none() {
                out.push(w.resolve()?);
            }
        }
        if let Some((src_slot, targets)) = &work.deferred_war {
            let mut stolen = {
                let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(leases) = guard.leases.as_mut() {
                    if !leases.is_empty()
                        && leases.iter().all(|w| targets.iter().any(|b| w.owns(b)))
                    {
                        guard.leases.take().unwrap_or_default()
                    } else {
                        let mut taken = Vec::with_capacity(targets.len());
                        let mut keep = Vec::with_capacity(leases.len());
                        for w in leases.drain(..) {
                            if targets.iter().any(|b| w.owns(b)) {
                                taken.push(w);
                            } else {
                                keep.push(w);
                            }
                        }
                        if keep.is_empty() {
                            guard.leases = None;
                        } else {
                            *leases = keep;
                        }
                        taken
                    }
                } else {
                    Vec::new()
                }
            };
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
        let pending_reads = work.deferred_reads.take();
        if !pending_reads.is_empty() {
            let mut owned = work
                .deferred_read_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (src_slot, bufs, ids) in pending_reads {
                let (taken, retired_ok) = take_write_slot_ids(&src_slot, &ids);
                if retired_ok == Some(false) {
                    return Err(std::io::Error::other("deferred mrt read producer failed"));
                }
                if let Some(leases) = taken {
                    owned.extend(leases);
                }
                for buf in bufs {
                    if !owned.iter().any(|w| w.owns(&buf)) {
                        owned.push(buf.begin_image_write(None)?);
                    }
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
    let _hook = (!work.restore && work.clears.is_empty())
        .then(|| SubmittedHookGuard::arm(&work.worker_slot));
    let submit_res = pooled.render_pass_streamed_mrt_ordered_chained_deferred(
        &targets[..work.count],
        &mrt,
        ds,
        work.restore,
        dst.samples,
        &server_refs,
        &[],
        ready_waits,
        wait_fn,
        owned_writes,
        has_deferred_reads.then_some(&work.deferred_read_owned),
    );
    drop(_hook);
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
    let name = match lane {
        0 => "g31-submit",
        1 => "g31-submit-s1",
        2 => "g31-submit-s2",
        _ => "g31-submit-ind",
    };
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let allowed = initial_allowed_cpus();
            let worker_cpus = non_irq_cpus(&allowed);
            let can_toggle = lane != 1 && worker_cpus.len() < allowed.len();
            let mut pinned_non_irq = !mt_app_heavy();
            if worker_cpus.len() < allowed.len() && (lane == 1 || pinned_non_irq) {
                set_thread_affinity(&worker_cpus);
            }
            loop {
                if can_toggle {
                    let want = !mt_app_heavy();
                    if want != pinned_non_irq {
                        if want {
                            set_thread_affinity(&worker_cpus);
                        } else {
                            set_thread_affinity(&allowed);
                        }
                        pinned_non_irq = want;
                    }
                }
                let msg = match rx.try_recv() {
                    Ok(m) => m,
                    Err(std::sync::mpsc::TryRecvError::Empty) => match rx.recv() {
                        Ok(m) => m,
                        Err(_) => return,
                    },
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                };
                let work = match msg {
                    WorkerMsg::DropPackets(packets) => {
                        put_pending_buf(packets);
                        continue;
                    }
                    WorkerMsg::SubmitMrt(work) => {
                        reset_fast_streak();
                        let work = *work;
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
                                worker_slot.finish_if_building(WorkerState::Submitted {
                                    fence: pass_fence,
                                });
                                fence.on_complete(move |ok| {
                                    if ok && let Some(z) = initialized {
                                        z.publish(depth_publish);
                                    }
                                    release_write_slot(&slot_cb, ok);
                                    if let Some(s) = &held_cb {
                                        release_write_slot(s, ok);
                                    }
                                    drop(reads);
                                    done.complete(ok);
                                });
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
                                done.complete(false);
                                put_pending_buf(pending);
                            }
                        }
                        continue;
                    }
                    WorkerMsg::Submit(work) => {
                        let seq = work.ioctl_seq;
                        if seq == u64::MAX {
                            reset_fast_streak();
                        }
                        if seq != u64::MAX
                            && let Some(ioctl_tx) = ioctl_worker()
                        {
                            let mut guard = SeqSkipGuard {
                                tx: ioctl_tx,
                                seq,
                                sent: false,
                            };
                            match prepare_fbo_work(&work) {
                                Ok(Some((images, prepared))) => {
                                    record_fast_streak_hit();
                                    if ioctl_tx
                                        .send(IoctlMsg::Fast {
                                            seq,
                                            job: FastJobBox::new(FastIoctlJob {
                                                work,
                                                images,
                                                prepared,
                                            }),
                                        })
                                        .is_ok()
                                    {
                                        guard.sent = true;
                                    }
                                }
                                Ok(None) => {
                                    reset_fast_streak();
                                    // Execute non-fast-pass work directly in parallel on w0/w1
                                    // instead of bouncing to g31-ioctl; SeqSkipGuard emits Skip
                                    // after complete_fbo_work publishes this pass's fence so any
                                    // dependent later Fast pass sees it ready immediately.
                                    let res = execute_fbo_work(&work);
                                    complete_fbo_work(work.into_inner(), res);
                                }
                                Err(()) => {
                                    complete_fbo_work(work.into_inner(), Err(()));
                                }
                            }
                            continue;
                        }
                        work.into_inner()
                    }
                };
                let res = execute_fbo_work(&work);
                complete_fbo_work(work, res);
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
    extra_outputs: SmallIds,
    fence: Option<g31_linux::Fence>,
    write_slot: Option<WriteSlot>,
    held_slot: Option<WriteSlot>,
    worker: Option<Arc<WorkerSlot>>,
    // Reservation IDs of producer planes whose ImageWrite leases were stolen
    // into this pass via GPU read-after-write chaining (`fs_wait`).
    extra_held: SmallIds,
    // Reservation IDs of non-host GPU planes this pass reads via ImageRead
    // (must finish before any subsequent pass acquires ImageWrite on them).
    reads: SmallIds,
    leases_transferred: bool,
    deferred_write: bool,
    held_deferred_steal: bool,
    superseded: bool,
}
impl Pass {
    fn has_wait_source(&self) -> bool {
        self.fence.is_some() || self.worker.as_ref().is_some_and(|w| !w.parked())
    }
    fn wait_source(&self) -> Option<WaitSource> {
        if let Some(f) = &self.fence {
            Some(WaitSource::Ready(f.clone()))
        } else {
            self.worker
                .as_ref()
                .filter(|s| !s.parked())
                .map(|slot| WaitSource::Pending(slot.clone()))
        }
    }
    fn outputs_contain(&self, id: u64) -> bool {
        self.outputs
            .is_some_and(|o| o.color == id || o.depth == Some(id))
            || self.extra_outputs.contains(&id)
    }
    #[inline(always)]
    fn outputs_independent(&self, next: Outputs, next_extra: &[u64]) -> bool {
        let Some(o) = self.outputs else {
            return false;
        };
        if !o.independent(next) {
            return false;
        }
        if self.extra_outputs.is_empty() && next_extra.is_empty() {
            return true;
        }
        !self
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

// Transfer these directly into the work packet. Only the default surface
// needs the late resolution machinery of a full ChainedWrite.
#[derive(Default)]
enum SmallDeferredSlots {
    #[default]
    Empty,
    One((WriteSlot, SmallIds)),
    Two([(WriteSlot, SmallIds); 2]),
    Heap(Vec<(WriteSlot, SmallIds)>),
}

impl SmallDeferredSlots {
    #[inline]
    fn as_slice(&self) -> &[(WriteSlot, SmallIds)] {
        match self {
            Self::Empty => &[],
            Self::One(a) => std::slice::from_ref(a),
            Self::Two(ab) => ab.as_slice(),
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn push(&mut self, item: (WriteSlot, SmallIds)) {
        let taken = std::mem::take(self);
        *self = match taken {
            Self::Empty => Self::One(item),
            Self::One(a) => Self::Two([a, item]),
            Self::Two([a, b]) => Self::Heap(vec![a, b, item]),
            Self::Heap(mut v) => {
                v.push(item);
                Self::Heap(v)
            }
        };
    }
}

impl std::ops::Deref for SmallDeferredSlots {
    type Target = [(WriteSlot, SmallIds)];
    #[inline]
    fn deref(&self) -> &[(WriteSlot, SmallIds)] {
        self.as_slice()
    }
}

enum SmallDeferredSlotsIntoIter {
    Inline([Option<(WriteSlot, SmallIds)>; 2], usize),
    Heap(std::vec::IntoIter<(WriteSlot, SmallIds)>),
}

impl Iterator for SmallDeferredSlotsIntoIter {
    type Item = (WriteSlot, SmallIds);
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline(arr, idx) => {
                while *idx < 2 {
                    let cur = *idx;
                    *idx += 1;
                    if let Some(item) = arr[cur].take() {
                        return Some(item);
                    }
                }
                None
            }
            Self::Heap(it) => it.next(),
        }
    }
}

impl IntoIterator for SmallDeferredSlots {
    type Item = (WriteSlot, SmallIds);
    type IntoIter = SmallDeferredSlotsIntoIter;
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => SmallDeferredSlotsIntoIter::Inline([None, None], 2),
            Self::One(a) => SmallDeferredSlotsIntoIter::Inline([Some(a), None], 0),
            Self::Two([a, b]) => SmallDeferredSlotsIntoIter::Inline([Some(a), Some(b)], 0),
            Self::Heap(v) => SmallDeferredSlotsIntoIter::Heap(v.into_iter()),
        }
    }
}

struct ReadSet {
    leases: Vec<g31_linux::ImageWrite>,
    waits: SmallWaits,
    deferred: SmallDeferredSlots,
    held: SmallIds,
}

enum ReadChain {
    Chained(ReadSet),
    AllRetired,
    Cannot,
}

#[derive(Default)]
struct WorkerReads {
    slot: Option<WriteSlot>,
    held: SmallIds,
    deferred: SmallDeferredReads,
    skip: SmallIds,
}

fn worker_reads(
    c: &mut Binding,
    sampled: &[u64],
    write: &mut Option<Vec<g31_linux::ImageWrite>>,
    waits: &mut SmallWaits,
) -> Result<WorkerReads> {
    let set = match c
        .inputs
        .detached
        .steal_read_chain_inner(sampled, DeferRead::DeferredWriteOnly)
    {
        ReadChain::AllRetired => return Ok(WorkerReads::default()),
        ReadChain::Chained(set) => set,
        ReadChain::Cannot => {
            // An unchainable texture cannot be acquired until the old
            // writers retire. Keep target ownership across the wait.
            for w in waits.take_all() {
                w.resolve()
                    .and_then(|f| f.wait(TIMEOUT))
                    .map_err(|_| 0x507u32)?;
            }
            let len = c.inputs.detached.len();
            if let Err(e) = advance(c, len) {
                if let Some(leases) = write.take() {
                    finish_leases(leases, true);
                }
                return Err(e);
            }
            return Ok(WorkerReads::default());
        }
    };
    let ReadSet {
        leases,
        waits: dependencies,
        deferred,
        mut held,
    } = set;
    let mut reads = SmallDeferredReads::default();
    let mut skip = SmallIds::new();
    for (slot, ids) in deferred {
        if ids.is_empty() {
            return Err(0x507);
        }
        let mut buffers = SmallBufs::default();
        // Unsampled companion attachments still participate in WAR
        // ordering but need no new lease if the producer already retired.
        held.extend_from_slice(&ids);
        for &id in ids.iter() {
            if sampled.contains(&id) {
                let buffer = c
                    .inputs
                    .pending
                    .iter()
                    .find_map(|p| {
                        [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                            .into_iter()
                            .flatten()
                            .chain(p.state.extra_textures.iter())
                            .find_map(|s| s.gpu_buffer().filter(|b| b.mapping().reservation == id))
                    })
                    .ok_or(0x507u32)?;
                buffers.push(buffer.clone());
                skip.push(id);
            }
        }
        reads.push((slot, buffers, ids));
    }
    if waits.is_empty() {
        *waits = dependencies;
    } else {
        for dependency in dependencies {
            // A ping-pong pass reads the previous output and writes its
            // input. Both ownership transfers wait on the same submission.
            if !waits.iter().any(|other| match (other, &dependency) {
                (WaitSource::Pending(a), WaitSource::Pending(b)) => Arc::ptr_eq(a, b),
                (WaitSource::Ready(a), WaitSource::Ready(b)) => a.id() == b.id(),
                _ => false,
            }) {
                waits.push(dependency);
            }
        }
    }
    let slot = (!leases.is_empty() || !reads.is_empty())
        .then(|| new_write_slot((!leases.is_empty()).then_some(leases)));
    Ok(WorkerReads {
        slot,
        held,
        deferred: reads,
        skip,
    })
}

#[derive(Default)]
pub(super) struct Queue(VecDeque<Pass>, continuation::Deferred);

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

    // True once every pass is on a kernel queue: lane passes have reached
    // SUBMIT, others were submitted by this thread. False when a pass needs
    // full serialization, or its lane failed or parked without submitting.
    fn wait_queued(&self) -> std::io::Result<bool> {
        self.1.dispatch()?;
        for pass in &self.0 {
            if pass.outputs.is_none() {
                return Ok(false);
            }
            if pass.fence.is_none()
                && let Some(worker) = &pass.worker
                && worker.wait_submitted().is_none()
            {
                return Ok(false);
            }
        }
        Ok(true)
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
                if p.held_slot.is_none() || !p.has_wait_source() || match_len >= match_idxs.len() {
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
                    || !p.has_wait_source()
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
        type StolenItem = (usize, bool, Vec<g31_linux::ImageWrite>, WaitSource);
        type DeferredItem = (usize, bool, WriteSlot, WaitSource);
        let mut stolen: [Option<StolenItem>; 8] = std::array::from_fn(|_| None);
        let mut stolen_len = 0usize;
        let mut deferred: [Option<DeferredItem>; 8] = std::array::from_fn(|_| None);
        let mut deferred_len = 0usize;
        let mut retired = [(0usize, false); 8];
        let mut retired_len = 0usize;
        let rollback = |passes: &std::collections::VecDeque<Pass>,
                        taken: &mut [Option<StolenItem>],
                        len: usize| {
            for slot_item in taken.iter_mut().take(len) {
                if let Some((si, was_held, leases, _)) = slot_item.take() {
                    let slot = if was_held {
                        passes[si].held_slot.as_ref().unwrap()
                    } else {
                        passes[si].write_slot.as_ref().unwrap()
                    };
                    restore_write_slot(slot, leases);
                }
            }
        };
        for &(idx, from_held) in &match_idxs[..match_len] {
            let Some(slot_ref) = (if from_held {
                self.0[idx].held_slot.as_ref()
            } else {
                self.0[idx].write_slot.as_ref()
            }) else {
                rollback(&self.0, &mut stolen, stolen_len);
                return ReadChain::Cannot;
            };
            let can_defer = match defer_mode {
                DeferRead::None => false,
                DeferRead::All => from_held || self.0[idx].deferred_write,
                DeferRead::DeferredWriteOnly => {
                    if from_held {
                        !self.0[idx].extra_held.is_empty()
                    } else {
                        self.0[idx].deferred_write
                    }
                }
            };
            if can_defer
                && self.0[idx].fence.is_none()
                && let Some(worker) = self.0[idx].worker.as_ref()
            {
                deferred[deferred_len] = Some((
                    idx,
                    from_held,
                    slot_ref.clone(),
                    WaitSource::Pending(worker.clone()),
                ));
                deferred_len += 1;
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
                            rollback(&self.0, &mut stolen, stolen_len);
                            return ReadChain::Cannot;
                        };
                        self.0[idx].fence = Some(f.clone());
                        f
                    }
                };
                WaitSource::Ready(fence)
            } else {
                let Some(ws) = self.0[idx].wait_source() else {
                    rollback(&self.0, &mut stolen, stolen_len);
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
                    retired[retired_len] = (idx, from_held);
                    retired_len += 1;
                    continue;
                }
                rollback(&self.0, &mut stolen, stolen_len);
                return ReadChain::Cannot;
            };
            stolen[stolen_len] = Some((idx, from_held, leases, wait_src));
            stolen_len += 1;
        }
        for &(idx, from_held) in &retired[..retired_len] {
            let prod = &mut self.0[idx];
            if from_held {
                prod.extra_held.clear();
            } else {
                prod.leases_transferred = true;
            }
        }
        if stolen_len == 0 && deferred_len == 0 {
            return ReadChain::AllRetired;
        }
        let mut all_leases = Vec::new();
        let mut all_waits = SmallWaits::Empty;
        let mut held = SmallIds::new();
        for item in stolen.iter_mut().take(stolen_len) {
            let (idx, from_held, leases, wait_src) = item.take().unwrap();
            let prod = &mut self.0[idx];
            prod.superseded = true;
            if all_leases.is_empty() {
                all_leases = leases;
            } else {
                all_leases.extend(leases);
            }
            all_waits.push(wait_src);
            if from_held {
                held.append(&mut prod.extra_held);
            } else {
                let out = prod.outputs.unwrap();
                prod.leases_transferred = true;
                held.push(out.color);
                held.extend_from_slice(&prod.extra_outputs);
                if let Some(d) = out.depth {
                    held.push(d);
                }
            }
        }
        let mut def_list = SmallDeferredSlots::default();
        for item in deferred.iter_mut().take(deferred_len) {
            let (idx, from_held, slot, wait_src) = item.take().unwrap();
            let prod = &mut self.0[idx];
            prod.superseded = true;
            all_waits.push(wait_src);
            if from_held {
                let ids = std::mem::take(&mut prod.extra_held);
                prod.held_deferred_steal = true;
                def_list.push((slot, ids));
            } else {
                let out = prod.outputs.unwrap();
                prod.leases_transferred = true;
                let mut ids = SmallIds::new();
                ids.push(out.color);
                ids.extend_from_slice(&prod.extra_outputs);
                if let Some(d) = out.depth {
                    ids.push(d);
                }
                def_list.push((slot, ids));
            }
        }
        ReadChain::Chained(ReadSet {
            leases: all_leases,
            waits: all_waits,
            deferred: def_list,
            held,
        })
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
                    && p.has_wait_source()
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
                && p.has_wait_source()
            {
                owner_idx = Some(idx);
            } else {
                return false;
            }
        }
        let Some(oi) = owner_idx else {
            return false;
        };
        depth_holder_idx.is_none() || self.0[oi].outputs.is_some_and(|o| o.depth.is_none())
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

    fn defer_same_fbo_chain_at(
        &mut self,
        idx: usize,
        next: Outputs,
        next_extra: &[u64],
    ) -> Option<(WriteSlot, WaitSource)> {
        let prev = self.0.get_mut(idx)?;
        if prev.leases_transferred
            || !prev.outputs_equal(next, next_extra)
            || !prev.deferred_write
            || prev.fence.is_some()
        {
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
        self.steal_chain_with_depth_at(prev_idx, next, next_extra, fresh_depth)
    }

    fn steal_chain_with_depth_at(
        &mut self,
        prev_idx: usize,
        next: Outputs,
        next_extra: &[u64],
        fresh_depth: Option<&g31_linux::Buffer>,
    ) -> Option<ChainedWrite> {
        let allow_add_depth =
            fresh_depth.is_some() && next.depth.is_some() && next_extra.is_empty();
        if prev_idx >= self.0.len() || self.0[prev_idx].leases_transferred {
            return None;
        }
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
            g.leases.take()?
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

    /// Returns the index of the single downstream reader pass currently holding
    /// `next`'s color/depth leases in `extra_held` (with any earlier producer
    /// already chained into it) so the next write pass can WAR-chain via `fs_wait`.
    /// Single-pass classification matching `can_chain_same_fbo_opts` followed
    /// by `find_war_holder`, avoiding three separate queue traversals per pass.
    fn classify_target(
        &self,
        next: Outputs,
        next_extra: &[u64],
        allow_add_depth: bool,
    ) -> TargetChain {
        if self.0.is_empty() {
            return TargetChain::None;
        }
        let mut same_ok = true;
        let mut owner_idx: Option<usize> = None;
        let mut depth_holder_idx: Option<usize> = None;
        let mut war_ok = true;
        let mut war_holder_idx: Option<usize> = None;
        let has_extra = !next_extra.is_empty();

        for (idx, p) in self.0.iter().enumerate() {
            let Some(o) = p.outputs else {
                return TargetChain::None;
            };
            if o.file != next.file {
                return TargetChain::None;
            }
            let reads_conflict = !p.reads.is_empty()
                && (p.reads.contains(&next.color)
                    || next.depth.is_some_and(|d| p.reads.contains(&d))
                    || (has_extra && next_extra.iter().any(|id| p.reads.contains(id))));
            if reads_conflict {
                return TargetChain::None;
            }
            let held_color_or_extra = !p.extra_held.is_empty()
                && (p.extra_held.contains(&next.color)
                    || (has_extra && next_extra.iter().any(|id| p.extra_held.contains(id))));
            let held_depth =
                !p.extra_held.is_empty() && next.depth.is_some_and(|d| p.extra_held.contains(&d));
            let independent = p.outputs_independent(next, next_extra);

            if same_ok {
                if p.leases_transferred
                    && owner_idx.is_none()
                    && p.extra_held.is_empty()
                    && p.reads.is_empty()
                {
                    // Skip fully superseded entry before owner.
                } else if held_color_or_extra {
                    same_ok = false;
                } else {
                    if held_depth {
                        if allow_add_depth
                            && next_extra.is_empty()
                            && depth_holder_idx.is_none()
                            && p.held_slot.is_some()
                            && p.has_wait_source()
                        {
                            depth_holder_idx = Some(idx);
                        } else {
                            same_ok = false;
                        }
                    }
                    if same_ok && !independent && !(p.leases_transferred && owner_idx.is_none()) {
                        let same_or_add_depth = p.outputs_equal(next, next_extra)
                            || (allow_add_depth
                                && next.depth.is_some()
                                && next_extra.is_empty()
                                && p.extra_outputs.is_empty()
                                && o.color == next.color
                                && o.depth.is_none());
                        if same_or_add_depth
                            && !p.leases_transferred
                            && owner_idx.is_none()
                            && p.write_slot.is_some()
                            && p.has_wait_source()
                        {
                            owner_idx = Some(idx);
                        } else {
                            same_ok = false;
                        }
                    }
                }
            }

            if war_ok {
                if held_color_or_extra || held_depth {
                    if war_holder_idx.is_some()
                        || !p.has_wait_source()
                        || p.held_slot.is_none()
                        || !independent
                    {
                        war_ok = false;
                    } else {
                        war_holder_idx = Some(idx);
                    }
                } else if (war_holder_idx.is_some() || !p.leases_transferred) && !independent {
                    war_ok = false;
                }
            }

            if !same_ok && !war_ok {
                return TargetChain::None;
            }
        }

        if same_ok
            && let Some(oi) = owner_idx
            && (depth_holder_idx.is_none() || self.0[oi].outputs.is_some_and(|o| o.depth.is_none()))
        {
            return TargetChain::SameFbo(oi);
        }
        if war_ok && let Some(h) = war_holder_idx {
            return TargetChain::WarHolder(h);
        }
        TargetChain::None
    }

    fn find_war_holder(&self, next: Outputs, next_extra: &[u64]) -> Option<usize> {
        let mut holder_idx = None;
        for (idx, p) in self.0.iter().enumerate() {
            let o = p.outputs?;
            if o.file != next.file {
                return None;
            }
            if !p.reads.is_empty()
                && (p.reads.contains(&next.color)
                    || next.depth.is_some_and(|d| p.reads.contains(&d))
                    || next_extra.iter().any(|id| p.reads.contains(id)))
            {
                return None;
            }
            let holds_any = !p.extra_held.is_empty()
                && (p.extra_held.contains(&next.color)
                    || next.depth.is_some_and(|d| p.extra_held.contains(&d))
                    || next_extra.iter().any(|id| p.extra_held.contains(id)));
            if holds_any {
                if holder_idx.is_some()
                    || !p.has_wait_source()
                    || p.held_slot.is_none()
                    || !p.outputs_independent(next, next_extra)
                {
                    return None;
                }
                holder_idx = Some(idx);
            } else if (holder_idx.is_some() || !p.leases_transferred)
                && !p.outputs_independent(next, next_extra)
            {
                return None;
            }
        }
        holder_idx
    }

    fn can_chain_war(&self, next: Outputs, next_extra: &[u64]) -> bool {
        self.find_war_holder(next, next_extra).is_some()
    }

    fn defer_war_chain(
        &mut self,
        next: Outputs,
        next_extra: &[u64],
    ) -> Option<(WriteSlot, WaitSource)> {
        let idx = self.find_war_holder(next, next_extra)?;
        self.defer_war_chain_at(idx, next, next_extra)
    }

    fn defer_war_chain_at(
        &mut self,
        idx: usize,
        next: Outputs,
        next_extra: &[u64],
    ) -> Option<(WriteSlot, WaitSource)> {
        let holder = self.0.get_mut(idx)?;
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
        let idx = self.find_war_holder(next, next_extra)?;
        self.steal_war_chain_at(idx, next, next_extra, targets)
    }

    fn steal_war_chain_at(
        &mut self,
        idx: usize,
        next: Outputs,
        next_extra: &[u64],
        targets: &[&g31_linux::Buffer],
    ) -> Option<ChainedWrite> {
        let holder = self.0.get_mut(idx)?;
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
        self.1.dispatch()?;
        let full_drain = count >= self.0.len();
        let start = std::time::Instant::now();
        for pass in self.0.iter().take(count) {
            if pass.token.poll()? {
                continue;
            }
            let _wait_guard = if full_drain {
                pass.fence
                    .as_ref()
                    .map(g31_linux::Fence::retire_wait_guard)
                    .or_else(|| {
                        pass.worker
                            .as_ref()
                            .and_then(|w| w.poll_submitted().flatten())
                            .map(|f| f.retire_wait_guard())
                    })
                    .or_else(|| {
                        self.0.iter().find_map(|p| {
                            p.fence
                                .as_ref()
                                .map(g31_linux::Fence::retire_wait_guard)
                                .or_else(|| {
                                    p.worker
                                        .as_ref()
                                        .and_then(|w| w.poll_submitted().flatten())
                                        .map(|f| f.retire_wait_guard())
                                })
                        })
                    })
            } else {
                None
            };
            pass.token.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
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
        if self.0.len() > 1
            && (count > 0 || gpu_draw::Running::any_failed() || self.active_len() >= MAX_INFLIGHT)
        {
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

pub(in crate::gl) struct PendingGlMip {
    pub(in crate::gl) device: Device,
    pub(in crate::gl) bo: g31_linux::Buffer,
    pub(in crate::gl) base_size: [u32; 2],
    pub(in crate::gl) mips: Vec<g31_linux::LinearMip>,
    pub(in crate::gl) max: usize,
    pub(in crate::gl) format: g31_linux::MipFormat,
    pub(in crate::gl) res: u64,
    pub(in crate::gl) writer: g31_linux::ImageWrite,
    pub(in crate::gl) waits: Vec<g31_linux::Fence>,
}

#[derive(Default)]
pub(super) struct PendingMips(std::sync::Mutex<Vec<PendingGlMip>>);

impl PendingMips {
    fn is_empty(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    fn has_res(&self, res: u64) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|m| m.res == res)
    }

    fn take(&self) -> Vec<PendingGlMip> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

struct MipBatchSubmitted {
    fence: g31_linux::Fence,
    owned_writes: Vec<g31_linux::ImageWrite>,
    res_ids: Vec<u64>,
    dev_id: u64,
    keep_waits: Vec<Vec<g31_linux::Fence>>,
}

fn submit_mip_batch_bfs(
    batch_pool: Option<&g31_linux::BatchPool>,
    batch: Vec<PendingGlMip>,
) -> std::result::Result<MipBatchSubmitted, Vec<g31_linux::ImageWrite>> {
    let dev0 = batch[0].device.clone();
    let dev_id = dev0.id();
    let pooled = batch_pool.map(|p| dev0.with_batch_pool(p));
    let dev = pooled.as_ref().unwrap_or(&dev0);

    let max_depth = batch.iter().map(|m| m.max).max().unwrap_or(0);
    let total_steps: usize = batch.iter().map(|m| m.max).sum();
    let mut owned_writes: Vec<g31_linux::ImageWrite> = Vec::with_capacity(batch.len());
    let mut res_ids: Vec<u64> = Vec::with_capacity(batch.len());
    let mut meta = Vec::with_capacity(batch.len());
    for m in batch {
        owned_writes.push(m.writer);
        res_ids.push(m.res);
        meta.push((m.bo, m.base_size, m.mips, m.max, m.format, m.waits));
    }
    let mut steps: Vec<g31_linux::MipStep<'_>> = Vec::with_capacity(total_steps);
    for depth in 0..max_depth {
        let mut first_in_level = true;
        for (bo, base_size, mips, max, format, _) in &meta {
            if depth < *max {
                let next = [
                    (base_size[0] >> (depth + 1)).max(1),
                    (base_size[1] >> (depth + 1)).max(1),
                ];
                steps.push(g31_linux::MipStep {
                    src: bo,
                    src_offset: u64::from(mips[depth].offset),
                    src_stride: mips[depth].row_pitch,
                    dst: bo,
                    dst_offset: u64::from(mips[depth + 1].offset),
                    dst_stride: mips[depth + 1].row_pitch,
                    dst_size: next,
                    format: *format,
                    dep_prev: depth > 0 && first_in_level,
                });
                first_in_level = false;
            }
        }
    }
    let mut wait_fences: Vec<&g31_linux::Fence> = Vec::with_capacity(meta.len() * 2);
    for (_, _, _, _, _, waits) in &meta {
        for f in waits {
            if !wait_fences.iter().any(|w| w.id() == f.id()) {
                wait_fences.push(f);
            }
        }
    }
    match dev.downsample_mips(&steps, &wait_fences, &owned_writes) {
        Ok(fence) => {
            let keep_waits = meta.into_iter().map(|(_, _, _, _, _, w)| w).collect();
            Ok(MipBatchSubmitted {
                fence,
                owned_writes,
                res_ids,
                dev_id,
                keep_waits,
            })
        }
        Err(_) => Err(owned_writes),
    }
}

pub(in crate::gl) fn queue_compute_mip(c: &mut Binding, mip: PendingGlMip) -> Result<()> {
    let conflict = {
        let g = c
            .inputs
            .pending_gl_mips
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        g.len() >= 4
            || g.iter()
                .any(|m| m.res == mip.res || m.device.id() != mip.device.id())
    };
    if conflict {
        flush_pending_gl_mips(c)?;
    }
    c.inputs
        .pending_gl_mips
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(mip);
    Ok(())
}

pub(in crate::gl) fn flush_pending_gl_mips(c: &mut Binding) -> Result<()> {
    let batch = c.inputs.pending_gl_mips.take();
    if batch.is_empty() {
        return Ok(());
    }
    if lost(c) {
        return Err(0x507);
    }
    match submit_mip_batch_bfs(c.batch_pool.as_ref(), batch) {
        Ok(MipBatchSubmitted {
            fence,
            owned_writes,
            res_ids,
            dev_id,
            keep_waits,
        }) => {
            let slot = new_write_slot(Some(owned_writes));
            let (token, done) = gpu_draw::Running::pair();
            let release = slot.clone();
            fence.on_complete(move |ok| {
                release_write_slot(&release, ok);
                drop(keep_waits);
                done(ok);
            });
            for &id in &res_ids {
                c.inputs.record_fbo_output(id);
            }
            let mut extra_outputs = SmallIds::new();
            for &id in &res_ids[1..] {
                extra_outputs.push(id);
            }
            c.inputs.detached.push(Pass {
                token,
                outputs: Some(Outputs {
                    file: dev_id,
                    color: res_ids[0],
                    depth: None,
                }),
                extra_outputs,
                fence: Some(fence),
                write_slot: Some(slot),
                held_slot: None,
                worker: None,
                extra_held: SmallIds::new(),
                reads: SmallIds::new(),
                leases_transferred: false,
                deferred_write: false,
                held_deferred_steal: false,
                superseded: false,
            });
            Ok(())
        }
        Err(_writers) => {
            lose(c);
            Err(0x507)
        }
    }
}

/// These passes have left their framebuffers. They do not belong to the
/// current attachment's dirty mask or participate in its discard logic.
pub(in crate::gl) fn pending(c: &Binding) -> bool {
    c.inputs.open_batches.pending()
        || !c.inputs.detached.is_empty()
        || !c.inputs.pending_gl_mips.is_empty()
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
    } else if !c.inputs.pending_gl_mips.is_empty() {
        flush_pending_gl_mips(c)?;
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

/// Join only if a detached pass may write `plane`, holds a chained write
/// on it, or needs full serialization. A pass that merely samples the plane
/// is unaffected: an image store never reuses a plane that still has a
/// reader lease, a submitted job or another owner (`take_retired`).
///
/// A `full` store never reads the current plane (no seed copy) and targets
/// a fresh plane or a retired one that is provably idle: `take_retired`
/// needs a unique Level and `reusable_image_store` (no read or write lease,
/// no submitted job). So only a pass that needs full serialization waits.
pub(in crate::gl) fn join_writers(c: &mut Binding, plane: Option<u64>, full: bool) -> Result<()> {
    if !pending(c) {
        return Ok(());
    }
    dispatch_batches(c)?;
    let Some(id) = plane.or(full.then_some(0)) else {
        return join(c);
    };
    if c.inputs.detached.0.iter().any(|p| {
        p.outputs.is_none() || !full && (p.outputs_contain(id) || p.extra_held.contains(&id))
    }) {
        return join(c);
    }
    ready(c, false).map(|_| ())
}

/// Queue every detached pass, but wait only for those whose reads and
/// writes are not tracked (`outputs` unknown), which need full serialization.
pub(in crate::gl) fn join_unknown(c: &mut Binding) -> Result<()> {
    join_writers(c, None, true)
}

/// True if a compute image store can hand its write lease to the
/// detached-pass queue instead of publishing after a CPU wait.
pub(in crate::gl) fn can_publish_compute(c: &Binding, device: &Device, plane: &Plane) -> bool {
    matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        && !lost(c)
        && !c.trace_lists
        && plane.buffer.file_id() == device.id()
        && !plane.buffer.is_imported()
        && plane.buffer.private_image()
}

/// True if any pending draw or in-flight detached pass reads or writes `res`.
pub(in crate::gl) fn has_live_reference(c: &Binding, res: u64) -> bool {
    if c.inputs.pending_gl_mips.has_res(res) {
        return true;
    }
    if c.inputs.pending.iter().any(|p| {
        p.state
            .texture
            .iter()
            .chain(p.state.second_texture.as_deref())
            .chain(p.state.extra_textures.iter())
            .any(|s| s.gpu_reservation() == Some(res))
    }) {
        return true;
    }
    c.inputs.detached.0.iter().any(|p| {
        p.reads.contains(&res)
            || p.outputs
                .is_some_and(|o| o.color == res || o.depth == Some(res))
            || p.extra_outputs.contains(&res)
            || p.extra_held.contains(&res)
    })
}

/// Steal the active exclusive write lease and GPU producer fence(s) for `plane`
/// from the detached-pass queue so `glGenerateMipmap` can chain directly onto
/// the producing FBO pass without a CPU stall.
pub(in crate::gl) fn steal_mip_writer(
    c: &mut Binding,
    device: &Device,
    plane: &Plane,
) -> Option<(g31_linux::ImageWrite, Vec<g31_linux::Fence>)> {
    if !can_publish_compute(c, device, plane) {
        return None;
    }
    let res = plane.buffer.mapping().reservation;
    if c.inputs.pending_gl_mips.has_res(res) && flush_pending_gl_mips(c).is_err() {
        return None;
    }
    let out = Outputs {
        file: device.id(),
        color: res,
        depth: None,
    };
    let prev_idx = c
        .inputs
        .detached
        .0
        .iter()
        .rposition(|p| !p.leases_transferred && p.outputs_equal(out, &[]))?;
    // Earlier passes (e.g. previous frame's composite reader) already precede
    // `prev_idx` via WAR `fs_wait`; only reject a reader queued AFTER `prev_idx`.
    if c.inputs
        .detached
        .0
        .iter()
        .skip(prev_idx + 1)
        .any(|p| p.reads.contains(&res))
    {
        return None;
    }
    let mut ch = c
        .inputs
        .detached
        .steal_chain_with_depth_at(prev_idx, out, &[], None)?;
    let mut waits = Vec::with_capacity(ch.fs_waits.len());
    for w in &ch.fs_waits {
        let Ok(f) = w.resolve() else {
            return None;
        };
        waits.push(f);
    }
    if ch.resolve_deferred_war().is_err() || ch.resolve_deferred_reads().is_err() {
        return None;
    }
    let mut leases = ch.take_target_leases();
    let pos = leases.iter().position(|w| w.owns(&plane.buffer))?;
    let writer = leases.swap_remove(pos);
    for extra in leases {
        extra.complete();
    }
    Some((writer, waits))
}

/// Register an accepted compute image store as an in-flight producer. Its
/// destination is already published; the exclusive write lease lives in
/// the pass's `WriteSlot`. A GPU consumer steals it with an `fs_wait` on
/// `fence` (`steal_read_chain`); every CPU access, texture update or
/// non-chaining sampler joins the queue first. On failure the lease is
/// dropped incomplete, so the plane becomes unreadable (`FAILED`), and the
/// pass token fails the context like any detached graphics pass.
pub(in crate::gl) fn push_compute_write(
    c: &mut Binding,
    device: &Device,
    fence: g31_linux::Fence,
    plane: &Plane,
    writer: g31_linux::ImageWrite,
    keep: Box<dyn Send>,
) {
    let slot = new_write_slot(Some(vec![writer]));
    let (token, done) = gpu_draw::Running::pair();
    let release = slot.clone();
    fence.on_complete(move |ok| {
        // Release the lease before waking any CPU waiter of the token.
        release_write_slot(&release, ok);
        drop(keep);
        done(ok);
    });
    c.inputs
        .record_fbo_output(plane.buffer.mapping().reservation);
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(Outputs {
            file: device.id(),
            color: plane.buffer.mapping().reservation,
            depth: None,
        }),
        extra_outputs: SmallIds::new(),
        fence: Some(fence),
        write_slot: Some(slot),
        held_slot: None,
        worker: None,
        extra_held: SmallIds::new(),
        reads: SmallIds::new(),
        leases_transferred: false,
        deferred_write: false,
        held_deferred_steal: false,
        superseded: false,
    });
}

/// Before a dispatch: put every detached pass on the kernel queues ahead of
/// the compute job, without waiting for it to complete. Dispatches that read
/// or write images still `join` on their own. Otherwise fall back to `join`.
pub(in crate::gl) fn queue_before_dispatch(c: &mut Binding) -> Result<()> {
    if !pending(c) {
        return Ok(());
    }
    dispatch_batches(c)?;
    match c.inputs.detached.wait_queued() {
        Ok(true) => {
            ready(c, false)?;
            // Keep at most 2 compute+blit cycles (4 detached passes) ahead of a
            // new dispatch so ping-pong SSBO spares and retired image planes are
            // reclaimed before allocating again, while leaving a full cycle
            // queued on the GPU so it never idles.
            if c.inputs.detached.len() >= 4 {
                let drain = c.inputs.detached.len() - 2;
                advance(c, drain)?;
            }
            Ok(())
        }
        Ok(false) => join(c),
        Err(_) => {
            lose(c);
            Err(0x507)
        }
    }
}

/// Texture selection can materialize a mip chain during draw recording,
/// before the next submission. Never wait while holding a texture lock.
pub(in crate::gl) fn before_sample(
    c: &Binding,
    unit: i32,
    kind: g31_compiler::graphics::SamplerKind,
) -> Result<()> {
    use g31_compiler::graphics::SamplerKind;
    let reads_back = match kind {
        SamplerKind::Tex2D | SamplerKind::Tex2DShadow => c.textures.needs_mip_sync(unit),
        SamplerKind::Cube => c.textures.needs_cube_sync(unit),
        SamplerKind::Tex2DArray | SamplerKind::Tex3D => false,
    };
    if reads_back && pending(c) {
        wait_mip_sync(c)?;
    }
    Ok(())
}

pub(in crate::gl) fn wait_mip_sync(c: &Binding) -> Result<()> {
    if lost(c) {
        return Err(0x507);
    }
    let batch = c.inputs.pending_gl_mips.take();
    if !batch.is_empty() {
        match submit_mip_batch_bfs(c.batch_pool.as_ref(), batch) {
            Ok(MipBatchSubmitted {
                fence,
                owned_writes,
                keep_waits,
                ..
            }) => {
                let res = fence.wait(std::time::Duration::from_secs(5));
                drop(keep_waits);
                match res {
                    Ok(()) => {
                        for w in owned_writes {
                            w.complete();
                        }
                    }
                    Err(_) => return Err(0x507),
                }
            }
            Err(_) => return Err(0x507),
        }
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
) -> Option<(Outputs, SmallIds)> {
    if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || depth.is_some_and(|z| z.buffer.is_imported() || z.buffer.file_id() != device.id())
    {
        return None;
    }
    let mut primary = None;
    let mut extra = SmallIds::new();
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

/// The depth producer may detach only after a full clear of its sole
/// attachment. No sampled inputs, stencil aspect, feedback or partial clears
/// can depend on the initial contents of its private color plane.
fn depth_only_draw(c: &Binding) -> bool {
    let i = &c.inputs;
    if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) || i.discard_zs || i.clear.is_some() {
        return false;
    }
    let [(0, state, 0x100, _)] = i.clears.as_slice() else {
        return false;
    };
    let Some(size) = c.frames.local_depth_extent() else {
        return false;
    };
    state.depth_write()
        && state.covers_full_scissor(size)
        && c.frames.full_zs_view()
        && !i.pending.is_empty()
        && i.pending.iter().all(|p| {
            p.raster.writes_zs()
                && !p.raster.uses_stencil()
                && p.raster.written() == 0
                && p.state.texture.is_none()
                && !p.state.program.reads_tile()
                && p.state.program.output_mask() == 1
        })
}

pub(in crate::gl) fn eligible(c: &Binding) -> bool {
    let i = &c.inputs;
    let release = !cfg!(any(test, debug_assertions));
    let slots = written_slots(c);
    let shadow = release && slots == 0 && depth_only_draw(c);
    !lost(c)
        && i.flight.is_none()
        && !i.feedback_running()
        && i.queries.can_detach()
        && i.gpu_draw.is_none()
        && (i.clear.is_some() || release)
        && !i.pending.is_empty()
        && (i.clears.is_empty() || shadow)
        && i.barriers.is_empty()
        && (slots == 1 || (release && slots != 0) || shadow)
        && i.pending.iter().all(|p| {
            // A renderbuffer can be rebound for a new MSAA draw without a
            // texture dependency. Outside the paired queue, finish its
            // layered read before that bind. In the paired queue a detached
            // reader keeps the 4x planes leased, and the next four-sample
            // writer either takes those leases with this pass's fence as its
            // kernel input (`msaa_detachable`) or drains the queue first.
            (p.copy_rect.is_none()
                || p.state.extra_textures.is_empty()
                || (release && c.fbo_handoff == Mode::Pair))
                && p.occlusion.is_none()
                && p.generated.is_none()
                && !p.raster.expands()
                && (p.state.program.output_mask() == 1
                    || (release && p.state.program.output_mask() != 0))
        })
}

/// A fully cleared four-sample pass with a reset or absent depth plane uses
/// the packed layered path. Its chained producers and WAR readers become
/// kernel input fences of the whole submission, resolved before it starts.
/// Every other four-sample pass keeps the synchronous flush.
fn msaa_detachable(c: &Binding, colors: &Colors, depth: Option<&Plane>) -> bool {
    let i = &c.inputs;
    !cfg!(any(test, debug_assertions))
        && c.fbo_handoff == Mode::Pair
        && colors[1..].iter().all(Option::is_none)
        && colors[0].as_ref().is_some_and(|p| p.samples == 4)
        && depth.is_none_or(|z| z.samples == 4)
        && i.clear.is_some()
        && (depth.is_none() || i.reset_zs)
        && i.clears.is_empty()
        && !i.observed()
        && !c.trace_lists
        && !c.force_tile_rows
        && c.packed_triangles
        && !indexed::strict_audit()
}

/// A decline precedes command construction. After a kernel submission
/// every failure is terminal and may not re-enter the ordered path.
pub(in crate::gl) fn submit(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> i32 {
    submit_switch(c, device, colors, depth, 0)
}

pub(in crate::gl) fn submit_switch(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
    next: u32,
) -> i32 {
    if !c.inputs.pending_gl_mips.is_empty() && flush_pending_gl_mips(c).is_err() {
        return -1;
    }
    let release = !cfg!(any(test, debug_assertions));
    let shadow = release && depth.is_some() && !c.inputs.clears.is_empty() && depth_only_draw(c);
    try_promote_leading_clear(c, colors, false, depth.is_some(), false);
    if shadow {
        if !c.inputs.reset_zs || !c.inputs.clears.is_empty() {
            return g31_abi::FRAME_DECLINED;
        }
        // Frame::resolve supplies a private plane. There is no application
        // color image to preload, and all draws have disabled color writes.
        c.inputs.clear = Some(0);
    }
    try_promote_fullscreen_clear(c, colors);
    let msaa = colors.iter().flatten().any(|p| p.samples != 0);
    if msaa && !msaa_detachable(c, colors, depth) {
        return g31_abi::FRAME_DECLINED;
    }
    let active_colors: usize = colors.iter().flatten().count();
    let multi_rt = colors[1..].iter().any(Option::is_some);
    let opaque_unsupported = colors.iter().flatten().any(|p| p.opaque())
        && (!release || c.inputs.has_logic_or_advanced_blend);
    let bad_color = active_colors == 0
        || (!release && multi_rt)
        || opaque_unsupported
        || colors
            .iter()
            .flatten()
            .any(|p| (p.samples != 0 && !msaa) || p.bgra() || !valid_target(device, p));
    if bad_color || (!release && depth.is_some() && !c.inputs.reset_zs) {
        return g31_abi::FRAME_DECLINED;
    }
    // Only the batch builder and the diagnostic fallback need the
    // host-only test. The paired path collects GPU reads below.
    let single_outputs =
        if (!release || c.fbo_handoff == Mode::Batch) && !multi_rt && c.inputs.clear.is_some() {
            colors[0]
                .as_ref()
                .and_then(|color| local_outputs(c, device, color, depth))
        } else {
            None
        };
    // A depth texture is immediately eligible for shader reads in the next
    // pass. Publish its producer through the normal dependency queue now.
    if !shadow
        && c.fbo_handoff == Mode::Batch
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
    let switching =
        next != 0 && c.frames.draw_name() != 0 && c.fbo_handoff == Mode::Pair && !multi_rt;
    if !switching && dispatch_batches(c).is_err() {
        return -1;
    }
    if !multi_rt
        && colors[0].as_ref().is_some_and(|p| !p.rg16f())
        && let Some(code) =
            try_submit_offload(c, device, colors, depth, if switching { next } else { 0 })
    {
        return code;
    }
    if switching && dispatch_batches(c).is_err() {
        return -1;
    }
    if multi_rt && let Some(code) = try_submit_mrt_offload(c, device, colors, depth) {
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
    // A four-sample pass always stores its depth planes.
    let no_zs_use = release
        && !msaa
        && depth.is_some_and(|p| !p.buffer.is_imported())
        && c.inputs.pending.iter().all(|p| !p.raster.uses_zs());
    let elide_zs = release && depth.is_some() && no_zs_use;
    let eff_pair = if release {
        local_outputs_all(c, device, colors, depth, elide_zs)
    } else {
        single_outputs.map(|o| (o, SmallIds::new()))
    };
    let (outputs, extra_outputs) = match eff_pair {
        Some((o, extra)) => (Some(o), extra),
        None => (None, SmallIds::new()),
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
    let collapse_bonus = if !feedback
        && matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        && !sampled_ids.is_empty()
    {
        c.inputs
            .detached
            .0
            .iter()
            .filter(|p| {
                !p.leases_transferred && p.outputs.is_some_and(|o| sampled_ids.contains(&o.color))
            })
            .count()
            .min(4)
    } else {
        0
    };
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
                .needs_drain(cap + collapse_bonus, MAX_CHAINED_INFLIGHT)
                && advance(c, 1).is_err()
            {
                return -1;
            }
            chained = c.inputs.detached.steal_chain(out, &extra_outputs);
        } else if let Some(mut holder_idx) = c.inputs.detached.find_war_holder(out, &extra_outputs)
        {
            // Multi-FBO pipelines (e.g. 4 independent render targets + 1 composite
            // holder) transiently have >4 distinct active targets while draining
            // `holder`'s `extra_held` via WAR chaining.
            let war_cap = cap.max(8);
            if c.inputs.detached.needs_drain(war_cap, MAX_CHAINED_INFLIGHT) {
                if advance(c, 1).is_err() {
                    return -1;
                }
                holder_idx = c
                    .inputs
                    .detached
                    .find_war_holder(out, &extra_outputs)
                    .unwrap_or(usize::MAX);
            }
            if holder_idx != usize::MAX {
                if let Some((src_slot, ws)) =
                    c.inputs
                        .detached
                        .defer_war_chain_at(holder_idx, out, &extra_outputs)
                {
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
                    chained = c.inputs.detached.steal_war_chain_at(
                        holder_idx,
                        out,
                        &extra_outputs,
                        &target_bufs,
                    );
                }
            }
        }
    }
    if chained.is_none() {
        let prefix =
            c.inputs
                .detached
                .prefix_capped_mrt(outputs, &extra_outputs, cap + collapse_bonus);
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
    let mut extra_held = SmallIds::new();
    if touches_sampled {
        if !feedback && matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) {
            match c.inputs.detached.steal_read_chain(&sampled_ids) {
                ReadChain::Chained(ReadSet {
                    leases: read_leases,
                    waits,
                    deferred,
                    held: held_ids,
                }) => {
                    debug_assert!(deferred.is_empty());
                    let mut waits = waits.into_iter();
                    let first_wait = waits.next().unwrap();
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
    let mut reads = SmallIds::new();
    for &id in &sampled_ids {
        if !extra_held.contains(&id) {
            reads.push(id);
        }
    }
    if let Some(o) = outputs {
        c.inputs.record_fbo_output(o.color);
    }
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
    next: u32,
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
    let is_small = c.inputs.pending.len() < 8;
    fbo_workers()?;
    ioctl_worker()?;
    sync_gl_main_affinity(c);
    let mt_heavy = mt_app_heavy();
    let dst = colors[0].as_ref()?;
    if dst.samples != 0
        || depth.is_some_and(|z| z.samples != 0)
        || dst.buffer.is_imported()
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
    // `submit` already ran both clear promotions with these exact
    // arguments and no recorded state changes in between.
    let keep_color = c.inputs.clear.is_none();
    let clears_touch_zs = c.inputs.clears.iter().any(|cl| cl.2 & 0x500 != 0);
    let device_id = device.id();
    let (has_depth, has_stencil) = c.frames.aspects();
    let attached = depth.is_some();
    let pre_layout = stream::Layout {
        multi: false,
        opaque: dst.lacks_alpha(),
        flip_y: false,
        attached,
        has_depth,
        has_stencil,
        operations: 0,
    };
    let cont_active = c.inputs.detached.1.is_active();
    let may_cont = next != 0 && (cont_active || depth.is_some() || mt_heavy);
    let mut rasters = take_rasters_buf(c.inputs.pending.len())?;
    let mut any_uses_zs = false;
    let mut any_writes_zs_or_stencil = false;
    let mut any_depth_bias = false;
    let mut any_large_shader = false;
    let mut all_frozen = may_cont;
    let mut shader_bytes = 0usize;
    let mut ops = 0usize;
    let mut total_jobs = 0usize;
    let mut arrays_ok = c.inputs.gpu_draw.is_none() && c.inputs.clears.is_empty();
    let mut sampled_inline = [0u64; 8];
    let mut sampled_inline_len = 0usize;
    let mut sampled_spill: Option<Vec<u64>> = None;
    let mut sampled_hash: Option<Box<[u64; 256]>> = None;
    let mut sampled_hash_overflow = false;
    let mut last_prog_ptr = 0usize;
    let mut last_prog_needs_tex = false;
    let mut last_packable_key: Option<(
        g31_linux::BlendMode,
        u8,
        g31_linux::Primitive,
        bool,
        bool,
        bool,
        bool,
    )> = None;
    let mut scan_ok = true;
    for p in &c.inputs.pending {
        // Layered resolves, four-sample targets, queries, and expanded/multi-pass
        // draws are built on this thread.
        if (p.copy_rect.is_some() && !p.state.extra_textures.is_empty())
            || p.occlusion.is_some()
            || p.generated.is_some()
            || p.raster.expands()
            || p.raster.passes() != 1
        {
            scan_ok = false;
            break;
        }
        let prog_ptr = Arc::as_ptr(&p.state.program) as usize;
        let same_prog = prog_ptr == last_prog_ptr;
        let needs_tex = if same_prog {
            last_prog_needs_tex
        } else {
            if p.state.program.output_mask() != 1
                || !g31_linux::is_packable_program(&p.state.program)
            {
                scan_ok = false;
                break;
            }
            let nt = p.state.program.needs_sampled_image();
            if !any_large_shader {
                let prog = &p.state.program;
                if prog.fragment_end().saturating_sub(prog.fragment_entry()) >= 4096
                    || prog.fragment_tuples() >= 1024
                    || prog.reused_literals() + prog.saved_sample_words() >= 512
                    || prog.fragment_schedule().saved_words() >= 512
                {
                    any_large_shader = true;
                }
            }
            last_prog_ptr = prog_ptr;
            last_prog_needs_tex = nt;
            last_packable_key = None;
            nt
        };
        if p.state.texture.is_some() != needs_tex
            || p.state
                .texture
                .as_ref()
                .is_some_and(|s| s.is_texel_buffer())
            || (p.indexed.is_some() && p.state.texture.is_some())
        {
            scan_ok = false;
            break;
        }
        let Ok(st) = pre_layout.raster(p, dst.size[1], 0) else {
            scan_ok = false;
            break;
        };
        let packable_key = (
            st.blend,
            st.color_mask,
            st.primitive,
            st.position_w.is_some(),
            st.flat_integer.is_some(),
            st.texel_extent.is_some(),
            st.programmable_point_size,
        );
        if !(same_prog && last_packable_key == Some(packable_key)) {
            if !g31_linux::is_packable_draw_state(&p.state.program, &st) {
                scan_ok = false;
                break;
            }
            last_packable_key = Some(packable_key);
        }
        any_depth_bias |= st.depth_bias.is_some();
        rasters.push(st);
        any_uses_zs |= p.raster.uses_zs();
        any_writes_zs_or_stencil |= p.raster.writes_zs() || p.raster.uses_stencil();
        let prims = p.primitives();
        ops = ops.saturating_add(prims);
        total_jobs += if p.mesh() { 1 } else { prims.div_ceil(1024) };
        if arrays_ok
            && (!(1..=g31_linux::MAX_MESH_PASS_TRIANGLES).contains(&prims)
                || p.per_instance == 0
                || !prims.is_multiple_of(p.per_instance)
                || (!p.mesh() && p.per_instance != prims)
                || p.flat_integer.is_some()
                || p.position_w.is_some())
        {
            arrays_ok = false;
        }
        if may_cont {
            shader_bytes = shader_bytes.saturating_add(p.state.program.code().len());
            if all_frozen && !continuation::packet_frozen(p, device_id) {
                all_frozen = false;
            }
        }
        let mut push_sampled = |s: &super::super::texture::Sample| {
            if let Some(id) = s.gpu_reservation() {
                if let Some(vec) = sampled_spill.as_mut() {
                    if id != 0 && !sampled_hash_overflow {
                        let table = sampled_hash.get_or_insert_with(|| Box::new([0u64; 256]));
                        let mut idx = (id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize & 255;
                        let mut inserted = false;
                        for _ in 0..8 {
                            let cur = table[idx];
                            if cur == id {
                                return;
                            }
                            if cur == 0 {
                                table[idx] = id;
                                inserted = true;
                                break;
                            }
                            idx = (idx + 1) & 255;
                        }
                        if inserted {
                            vec.push(id);
                            return;
                        }
                        sampled_hash_overflow = true;
                    }
                    if !vec.contains(&id) {
                        vec.push(id);
                    }
                    return;
                }
                if !sampled_inline[..sampled_inline_len].contains(&id) {
                    if sampled_inline_len < sampled_inline.len() {
                        sampled_inline[sampled_inline_len] = id;
                        sampled_inline_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(32);
                        v.extend_from_slice(&sampled_inline);
                        v.push(id);
                        let mut table = Box::new([0u64; 256]);
                        for &existing in &v {
                            if existing == 0 {
                                continue;
                            }
                            let mut idx =
                                (existing.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize & 255;
                            let mut placed = false;
                            for _ in 0..8 {
                                if table[idx] == 0 {
                                    table[idx] = existing;
                                    placed = true;
                                    break;
                                }
                                idx = (idx + 1) & 255;
                            }
                            if !placed {
                                sampled_hash_overflow = true;
                                break;
                            }
                        }
                        sampled_hash = Some(table);
                        sampled_spill = Some(v);
                    }
                }
            }
        };
        if let Some(s) = p.state.texture.as_ref() {
            push_sampled(s);
        }
        if let Some(s) = p.state.second_texture.as_deref() {
            push_sampled(s);
        }
        if !p.state.extra_textures.is_empty() {
            for s in &p.state.extra_textures {
                push_sampled(s);
            }
        }
    }
    if !scan_ok {
        put_rasters_buf(rasters);
        return None;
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
        put_rasters_buf(rasters);
        return None;
    }
    if depth.is_some() && !effective_reset_zs && !no_zs_use && prior_materialized && !restore_zs {
        put_rasters_buf(rasters);
        return None;
    }
    let preload_extra = usize::from(keep_color) + usize::from(restore_zs) + c.inputs.clears.len();
    if c.inputs.pending.len() + preload_extra > g31_linux::MAX_PACKED_DRAWS {
        put_rasters_buf(rasters);
        return None;
    }
    if dst.bgra() && indexed::strict_audit() {
        put_rasters_buf(rasters);
        return None;
    }
    if ops + preload_extra * 2 > g31_linux::MAX_MESH_PASS_TRIANGLES
        || total_jobs + preload_extra > g31_linux::MAX_PACKED_DRAWS
        || (!arrays_ok
            && !c.inputs.prepare_arrays(
                ops + c.inputs.clears.len(),
                c.mesh_lists,
                c.trace_lists,
                c.packed_arrays,
            ))
    {
        put_rasters_buf(rasters);
        return None;
    }
    let elide_zs = depth.is_some() && no_zs_use;
    let eff_outputs = Outputs {
        file: out.file,
        color: out.color,
        depth: if elide_zs { None } else { out.depth },
    };
    if sampled_ids.contains(&eff_outputs.color)
        || eff_outputs.depth.is_some_and(|d| sampled_ids.contains(&d))
    {
        put_rasters_buf(rasters);
        return None;
    }
    if elide_zs && any_depth_bias {
        for st in &mut rasters {
            st.depth_bias = None;
        }
    }
    let layout = stream::Layout {
        multi: false,
        opaque: dst.lacks_alpha(),
        flip_y: false,
        attached: attached && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: ops,
    };
    if any_large_shader
        && g31_linux::Device::needs_scissored_fragment_bands(
            dst.size,
            false,
            c.inputs.pending.iter().map(|p| {
                (
                    &*p.state.program,
                    p.primitives() * p.raster.passes(),
                    p.raster.scissor_box(),
                )
            }),
        )
    {
        put_rasters_buf(rasters);
        return None;
    }
    if next != 0 && cont_active {
        match continuation::resume(
            c,
            continuation::Incoming {
                dst,
                depth,
                out: eff_outputs,
                layout: &layout,
                target: next,
                elide_zs,
                jobs: total_jobs,
                shader_bytes,
                any_large_shader,
                all_frozen,
                any_writes_zs_or_stencil,
                sampled_ids,
            },
            &mut rasters,
        ) {
            Ok(true) => {
                put_rasters_buf(rasters);
                return Some(0);
            }
            Ok(false) => (),
            Err(_) => {
                lose(c);
                return Some(-1);
            }
        }
    }
    let eff_depth_buf = (!elide_zs).then_some(depth).flatten().map(|z| &z.buffer);
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return Some(-1);
    }
    let mut chained = None;
    let mut deferred_war: Option<(WriteSlot, [Option<g31_linux::Buffer>; 2])> = None;
    let mut deferred_war_wait: Option<WaitSource> = None;
    let active_cap = if mt_heavy && !indexed::strict_audit() {
        32
    } else if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if (mt_heavy && !indexed::strict_audit()) || c.inputs.had_server_wait {
        56
    } else {
        MAX_CHAINED_INFLIGHT
    };
    let collapse_bonus = if !sampled_ids.is_empty() {
        c.inputs
            .detached
            .0
            .iter()
            .filter(|p| {
                !p.leases_transferred && p.outputs.is_some_and(|o| sampled_ids.contains(&o.color))
            })
            .count()
            .min(4)
    } else {
        0
    };
    match c
        .inputs
        .detached
        .classify_target(eff_outputs, &[], eff_depth_buf.is_some())
    {
        TargetChain::SameFbo(owner_idx) => {
            let drained = c
                .inputs
                .detached
                .needs_drain(active_cap + collapse_bonus, chained_cap);
            if drained && advance(c, 1).is_err() {
                return Some(-1);
            }
            if drained {
                if let Some((src_slot, ws)) =
                    c.inputs.detached.defer_same_fbo_chain(eff_outputs, &[])
                {
                    deferred_war =
                        Some((src_slot, [Some(dst.buffer.clone()), eff_depth_buf.cloned()]));
                    deferred_war_wait = Some(ws);
                } else {
                    chained =
                        c.inputs
                            .detached
                            .steal_chain_with_depth(eff_outputs, &[], eff_depth_buf);
                }
            } else if let Some((src_slot, ws)) =
                c.inputs
                    .detached
                    .defer_same_fbo_chain_at(owner_idx, eff_outputs, &[])
            {
                deferred_war = Some((src_slot, [Some(dst.buffer.clone()), eff_depth_buf.cloned()]));
                deferred_war_wait = Some(ws);
            } else {
                chained = c.inputs.detached.steal_chain_with_depth_at(
                    owner_idx,
                    eff_outputs,
                    &[],
                    eff_depth_buf,
                );
            }
        }
        TargetChain::WarHolder(mut holder_idx) => {
            let war_cap = active_cap.max(8);
            if c.inputs.detached.needs_drain(war_cap, chained_cap) {
                if advance(c, 1).is_err() {
                    return Some(-1);
                }
                holder_idx = c
                    .inputs
                    .detached
                    .find_war_holder(eff_outputs, &[])
                    .unwrap_or(usize::MAX);
            }
            if holder_idx != usize::MAX {
                if let Some((src_slot, ws)) =
                    c.inputs
                        .detached
                        .defer_war_chain_at(holder_idx, eff_outputs, &[])
                {
                    deferred_war =
                        Some((src_slot, [Some(dst.buffer.clone()), eff_depth_buf.cloned()]));
                    deferred_war_wait = Some(ws);
                } else {
                    let mut target_arr = [&dst.buffer, &dst.buffer];
                    let target_len = if let Some(z) = eff_depth_buf {
                        target_arr[1] = z;
                        2
                    } else {
                        1
                    };
                    chained = c.inputs.detached.steal_war_chain_at(
                        holder_idx,
                        eff_outputs,
                        &[],
                        &target_arr[..target_len],
                    );
                }
            }
        }
        TargetChain::None => {}
    }
    if chained.is_none() && deferred_war.is_none() {
        let prefix = c.inputs.detached.prefix_capped_limit(
            Some(eff_outputs),
            &[],
            active_cap + collapse_bonus,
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
    let (mut write, mut fs_waits) = if let Some(mut ch) = chained {
        let leases = ch.take_target_leases();
        let waits = SmallWaits::from_vec(std::mem::take(&mut ch.fs_waits));
        (Some(leases), waits)
    } else if let Some(ws) = deferred_war_wait {
        (None, SmallWaits::One(ws))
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
        (Some(leases), SmallWaits::Empty)
    };
    let Ok(WorkerReads {
        slot: mut held_slot,
        held: mut extra_held,
        deferred: deferred_reads,
        skip: deferred_skip_ids,
    }) = worker_reads(c, sampled_ids, &mut write, &mut fs_waits)
    else {
        lose(c);
        return Some(-1);
    };
    // Claim idle recently-rendered private FBO textures sampled by this pass
    // via an owned `ImageWrite` lease (mirroring `submit_default_async`) so a
    // subsequent pass writing the same FBO can WAR-chain instead of stalling
    // on `ImageRead` retirement while gated on a server-wait fence.
    if !sampled_ids.is_empty()
        && sampled_ids.len() <= 8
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
    let mut clear_rgba = c.inputs.clear.map_or([0; 4], u32::to_le_bytes);
    if dst.opaque() {
        clear_rgba[3] = 255;
    }
    let discard_zs = c.inputs.discard_zs;
    let bytes = c.inputs.packet_bytes();
    let pending = std::mem::replace(&mut c.inputs.pending, take_pending_buf());
    let clears = std::mem::take(&mut c.inputs.clears);
    c.inputs.submitted(true);
    let (token, done) = gpu_draw::Running::pair_completion();
    let worker_slot = WorkerSlot::new();
    let has_deferred_war = deferred_war.is_some();
    let write_slot: WriteSlot = new_write_slot(write);
    let no_clears = clears.is_empty();
    let Ok(server_waits) = super::active_server_waits(c, device.id()) else {
        release_write_slot(&write_slot, false);
        if let Some(s) = &held_slot {
            release_write_slot(s, false);
        }
        return Some(-1);
    };
    let expects_color = cont_active
        && next != 0
        && c.inputs
            .detached
            .1
            .expects_color(c.frames.draw_name(), next);
    let fast_lane_eligible =
        pending.len() <= 3 && pending.len().saturating_add(clears.len()) <= 3 && dst.samples == 0;
    let lane = if mt_heavy {
        pick_least_loaded_lane()
    } else if fast_lane_eligible && fast_streak_active() {
        1
    } else if is_small {
        std::thread_local! {
            static SMALL_LANE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        }
        SMALL_LANE.with(|cell| {
            let cur = cell.get();
            cell.set(cur ^ 1);
            if cur == 0 { 1 } else { 3 }
        })
    } else {
        let l = if c.fbo_large_lane == 0 { 0 } else { 2 };
        c.fbo_large_lane ^= 1;
        l
    };
    let work_pool = if mt_heavy {
        c.inputs.fbo_mt_pools[lane]
            .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling_shared())
            .clone()
    } else {
        c.fbo_worker_pools[lane]
            .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling())
            .clone()
    };
    let work = FboWork {
        device: device.clone(),
        pool: work_pool,
        forward_pixels: c.forward_pixels && !keep_color && !restore_zs && no_clears,
        dst: dst.clone(),
        depth: depth.cloned(),
        elide_zs,
        keep_color,
        depth_only_restore,
        full_zs_restore,
        discard_zs,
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
        deferred_reads: std::cell::RefCell::new(deferred_reads),
        deferred_skip_ids,
        deferred_read_owned: Mutex::new(Vec::new()),
        fs_waits,
        server_waits,
        worker_slot: worker_slot.clone(),
        done,
        lane,
        pending_cost: 0,
        ioctl_seq: 0,
    };
    let will_save = may_cont
        && !expects_color
        && continuation::may_save(&work, bytes, total_jobs, shader_bytes, all_frozen, c);
    let ok = if expects_color {
        c.inputs
            .detached
            .1
            .submit_color(
                FboWorkBox::new(work),
                bytes,
                total_jobs,
                shader_bytes,
                any_large_shader,
                all_frozen,
            )
            .is_ok()
    } else if will_save {
        c.inputs
            .detached
            .1
            .save(
                FboWorkBox::new(work),
                c.frames.draw_name(),
                next,
                bytes,
                total_jobs,
                shader_bytes,
                any_large_shader,
            )
            .is_ok()
    } else {
        send_fbo_work(FboWorkBox::new(work)).is_ok()
    };
    if !ok {
        lose(c);
        return Some(-1);
    }
    let mut reads = SmallIds::new();
    for &id in sampled_ids {
        if !extra_held.contains(&id) {
            reads.push(id);
        }
    }
    c.inputs.record_fbo_output(eff_outputs.color);
    if let Some(d) = eff_outputs.depth {
        c.inputs.record_fbo_output(d);
    }
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(eff_outputs),
        extra_outputs: SmallIds::new(),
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
    sync_gl_main_affinity(c);
    let count = colors
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |i| i + 1);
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
    let mut sampled_hash: Option<Box<[u64; 256]>> = None;
    let mut sampled_hash_overflow = false;
    for p in &c.inputs.pending {
        any_uses_zs |= p.raster.uses_zs();
        let prims = p.primitives();
        ops = ops.saturating_add(prims.saturating_mul(p.raster.passes()));
        let mut push_sampled = |s: &super::super::texture::Sample| {
            if let Some(id) = s.gpu_reservation() {
                if let Some(vec) = sampled_spill.as_mut() {
                    if id != 0 && !sampled_hash_overflow {
                        let table = sampled_hash.get_or_insert_with(|| Box::new([0u64; 256]));
                        let mut idx = (id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize & 255;
                        let mut inserted = false;
                        for _ in 0..8 {
                            let cur = table[idx];
                            if cur == id {
                                return;
                            }
                            if cur == 0 {
                                table[idx] = id;
                                inserted = true;
                                break;
                            }
                            idx = (idx + 1) & 255;
                        }
                        if inserted {
                            vec.push(id);
                            return;
                        }
                        sampled_hash_overflow = true;
                    }
                    if !vec.contains(&id) {
                        vec.push(id);
                    }
                    return;
                }
                if !sampled_inline[..sampled_inline_len].contains(&id) {
                    if sampled_inline_len < sampled_inline.len() {
                        sampled_inline[sampled_inline_len] = id;
                        sampled_inline_len += 1;
                    } else {
                        let mut v = Vec::with_capacity(32);
                        v.extend_from_slice(&sampled_inline);
                        v.push(id);
                        let mut table = Box::new([0u64; 256]);
                        for &existing in &v {
                            if existing == 0 {
                                continue;
                            }
                            let mut idx =
                                (existing.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize & 255;
                            let mut placed = false;
                            for _ in 0..8 {
                                if table[idx] == 0 {
                                    table[idx] = existing;
                                    placed = true;
                                    break;
                                }
                                idx = (idx + 1) & 255;
                            }
                            if !placed {
                                sampled_hash_overflow = true;
                                break;
                            }
                        }
                        sampled_hash = Some(table);
                        sampled_spill = Some(v);
                    }
                }
            }
        };
        if let Some(s) = p.state.texture.as_ref() {
            push_sampled(s);
        }
        if let Some(s) = p.state.second_texture.as_deref() {
            push_sampled(s);
        }
        if !p.state.extra_textures.is_empty() {
            for s in &p.state.extra_textures {
                push_sampled(s);
            }
        }
    }
    let sampled_ids: &[u64] = match sampled_spill.as_deref() {
        Some(v) => v,
        None => &sampled_inline[..sampled_inline_len],
    };
    let no_zs_use =
        depth.is_some_and(|p| !p.buffer.is_imported()) && !clears_touch_zs && !any_uses_zs;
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
        opaque: dst.lacks_alpha(),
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
    let mt_heavy = mt_app_heavy();
    let active_cap = if mt_heavy && !indexed::strict_audit() {
        32
    } else if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if (mt_heavy && !indexed::strict_audit()) || c.inputs.had_server_wait {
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
    let war_ok = !same_ok && c.inputs.detached.can_chain_war(eff_outputs, &extra_outputs);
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
                .chain(
                    (!elide_zs)
                        .then_some(depth)
                        .flatten()
                        .map(|z| z.buffer.clone()),
                )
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
                .chain(
                    (!elide_zs)
                        .then_some(depth)
                        .flatten()
                        .map(|z| z.buffer.clone()),
                )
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
            chained = c
                .inputs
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
    let (mut write, mut fs_waits) = if let Some(mut ch) = chained {
        let leases = ch.take_target_leases();
        let waits = SmallWaits::from_vec(std::mem::take(&mut ch.fs_waits));
        (Some(leases), waits)
    } else if let Some(ws) = deferred_war_wait {
        (None, SmallWaits::One(ws))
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
        (Some(leases), SmallWaits::Empty)
    };
    let Ok(WorkerReads {
        slot: held_slot,
        held: extra_held,
        deferred: deferred_reads,
        skip: deferred_skip_ids,
    }) = worker_reads(c, sampled_ids, &mut write, &mut fs_waits)
    else {
        lose(c);
        return Some(-1);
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
    let worker_pool = if mt_heavy {
        c.inputs.fbo_mt_pools[lane]
            .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling_shared())
            .clone()
    } else {
        c.fbo_worker_pools[lane]
            .get_or_insert_with(|| c.batch_pool.as_ref().unwrap().fork_sibling())
            .clone()
    };
    let clear = c.inputs.clear;
    let pending = std::mem::replace(&mut c.inputs.pending, take_pending_buf());
    let clears = std::mem::take(&mut c.inputs.clears);
    c.inputs.submitted(true);
    let (token, done) = gpu_draw::Running::pair_completion();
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
        deferred_reads: std::cell::RefCell::new(deferred_reads),
        deferred_skip_ids,
        deferred_read_owned: Mutex::new(Vec::new()),
        fs_waits,
        server_waits,
        worker_slot: worker_slot.clone(),
        done,
    };
    if tx.send(WorkerMsg::SubmitMrt(Box::new(work))).is_err() {
        lose(c);
        return Some(-1);
    }
    let mut reads = SmallIds::new();
    for &id in sampled_ids {
        if !extra_held.contains(&id) {
            reads.push(id);
        }
    }
    c.inputs.record_fbo_output(eff_outputs.color);
    for &id in extra_outputs.iter() {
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
    if !c.inputs.pending_gl_mips.is_empty() && flush_pending_gl_mips(c).is_err() {
        return Some(-1);
    }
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
        return None;
    }
    let max_draws = g31_linux::MAX_PACKED_DRAWS - 4;
    let max_tris = g31_linux::MAX_MESH_PASS_TRIANGLES - 4;
    let needs_split = c.inputs.pending.len() + c.inputs.clears.len() > max_draws
        || c.inputs.operation_count() + c.inputs.clears.len() * 2 > max_tris
        || (c.inputs.has_wide_general
            && c.inputs
                .pending
                .iter()
                .any(|p| !g31_linux::is_packable_program(&p.state.program)));
    if needs_split && c.inputs.pending.len() > 1 {
        let mut all_pending =
            std::collections::VecDeque::from(std::mem::take(&mut c.inputs.pending));
        let mut all_clears = std::collections::VecDeque::from(std::mem::take(&mut c.inputs.clears));
        let saved_clear = c.inputs.clear.take();
        let saved_load_dirty = std::mem::take(&mut c.inputs.load_dirty);
        let saved_reset_zs = std::mem::take(&mut c.inputs.reset_zs);
        let saved_discard_zs = std::mem::take(&mut c.inputs.discard_zs);
        let saved_depth = c.inputs.depth;
        let saved_stencil = c.inputs.stencil;
        c.inputs.has_wide_general = false;
        c.inputs.budget.set_triangles(0);

        let mut draw_base = 0usize;
        let mut first_chunk = true;

        while !all_pending.is_empty() {
            let mut take_draws = 0usize;
            let mut take_clears = 0usize;
            let mut draw_tris = 0usize;
            let mut chunk_wide = false;
            let mut chunk_nonpack = false;

            while take_draws < all_pending.len() {
                let global_idx = draw_base + take_draws;
                let mut added_clears = 0usize;
                while take_clears + added_clears < all_clears.len()
                    && all_clears[take_clears + added_clears].0 <= global_idx
                {
                    added_clears += 1;
                }
                let p = &all_pending[take_draws];
                let p_tris = p.primitives() * p.raster.passes();
                let p_wide =
                    p.state.program.is_general() && p.state.program.general_attributes().len() > 4;
                let p_nonpack = !g31_linux::is_packable_program(&p.state.program);

                let next_d = take_draws + 1;
                let next_c = take_clears + added_clears;
                let next_ops_budget = draw_tris + p_tris + next_c * 3;
                let mixes_incompatible = (chunk_wide || p_wide) && (chunk_nonpack || p_nonpack);

                if take_draws > 0
                    && (next_d + next_c > max_draws
                        || next_ops_budget > max_tris
                        || mixes_incompatible)
                {
                    break;
                }
                take_clears = next_c;
                take_draws = next_d;
                draw_tris += p_tris;
                chunk_wide |= p_wide;
                chunk_nonpack |= p_nonpack;
            }
            let is_last = take_draws == all_pending.len();
            if is_last {
                take_clears = all_clears.len();
            }

            let chunk_pending: Vec<Packet> = all_pending.drain(..take_draws).collect();
            let chunk_clears: Vec<(usize, super::super::raster::State, u32, [u8; 4])> = all_clears
                .drain(..take_clears)
                .map(|(idx, st, mask, rgba)| (idx.saturating_sub(draw_base), st, mask, rgba))
                .collect();
            let chunk_clear_cnt = chunk_clears.len();
            let chunk_uses_zs = chunk_clears.iter().any(|cl| cl.2 & 0x500 != 0)
                || chunk_pending.iter().any(|p| p.raster.uses_zs());

            c.inputs.pending = chunk_pending;
            c.inputs.clears = chunk_clears;
            c.inputs.has_wide_general = chunk_wide;
            c.inputs
                .budget
                .set_triangles(draw_tris + 2 * chunk_clear_cnt);
            c.inputs.depth = saved_depth;
            c.inputs.stencil = saved_stencil;
            if first_chunk {
                c.inputs.clear = saved_clear;
                c.inputs.load_dirty = saved_load_dirty;
                c.inputs.reset_zs = saved_reset_zs;
            } else {
                c.inputs.clear = None;
                c.inputs.load_dirty = false;
                c.inputs.reset_zs = false;
            }
            c.inputs.discard_zs = is_last && saved_discard_zs;

            let rc = submit_default_async_single(c, device, colors, depth, is_last)?;
            if rc != 0 {
                return Some(rc);
            }
            // Mark depth materialized on CPU immediately after an async chunk
            // that actually rendered to ZS, so the chained next chunk restores
            // depth rather than assuming an uninitialized depth buffer.
            if let Some(d) = depth
                && c.frames.default_zs_clear.is_none()
                && (chunk_uses_zs || (first_chunk && saved_reset_zs))
            {
                d.initialized.set_materialized();
            }
            draw_base += take_draws;
            first_chunk = false;
        }
        return Some(0);
    }
    submit_default_async_single(c, device, colors, depth, true)
}

fn submit_default_async_single(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
    end_frame: bool,
) -> Option<i32> {
    let dst = colors[0].as_ref()?;
    let zs_prior_dead = depth.is_some_and(|p| !p.initialized.is_materialized());
    super::try_promote_leading_clear(c, colors, true, depth.is_some(), zs_prior_dead);
    if c.inputs.pending.len() > 1 {
        super::try_promote_fullscreen_clear(c, colors);
    }
    if c.inputs.pending.is_empty() {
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
    let mt_heavy = mt_app_heavy();
    let active_cap = if mt_heavy && !indexed::strict_audit() {
        32
    } else if c.inputs.had_server_wait {
        8
    } else {
        MAX_INFLIGHT
    };
    let chained_cap = if (mt_heavy && !indexed::strict_audit()) || c.inputs.had_server_wait {
        60
    } else {
        MAX_CHAINED_INFLIGHT + 4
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
    let collapse_bonus = if !sampled_ids.is_empty() {
        c.inputs
            .detached
            .0
            .iter()
            .filter(|p| {
                !p.leases_transferred && p.outputs.is_some_and(|o| sampled_ids.contains(&o.color))
            })
            .count()
            .min(4)
    } else {
        0
    };
    let mut target_chain: Option<ChainedWrite> = None;
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        && c.inputs.detached.can_chain_same_fbo(next_outputs, &[])
    {
        if c.inputs
            .detached
            .needs_drain(active_cap + collapse_bonus, chained_cap)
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
            active_cap + collapse_bonus,
            chained_cap,
        )
    } else {
        0
    };
    if prefix > 0 && advance(c, prefix).is_err() {
        return Some(-1);
    }
    let (mut chained, mut extra_held) = if !c.inputs.detached.is_empty() && !sampled_ids.is_empty()
    {
        match c
            .inputs
            .detached
            .steal_read_chain_inner(&sampled_ids, DeferRead::All)
        {
            ReadChain::Chained(ReadSet {
                leases,
                waits,
                deferred,
                held,
            }) => {
                let mut chain = if deferred.is_empty() {
                    let mut ch = ChainedWrite::new_read_only(leases);
                    ch.fs_waits = waits.into_vec();
                    ch
                } else {
                    let deferred_vecs: Vec<(WriteSlot, Vec<u64>)> = deferred
                        .into_iter()
                        .map(|(s, ids)| (s, ids.into_vec()))
                        .collect();
                    ChainedWrite::new_read_deferred(leases, waits.into_vec(), deferred_vecs)
                };
                if let Some(mut tc) = target_chain.take() {
                    let leases = tc.take_target_leases();
                    let first_wait = tc.fs_waits.remove(0);
                    chain.set_target(leases, first_wait);
                    chain.fs_waits.extend(std::mem::take(&mut tc.fs_waits));
                }
                (Some(chain), held)
            }
            ReadChain::AllRetired => (target_chain.take(), SmallIds::new()),
            ReadChain::Cannot => {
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
                (None, SmallIds::new())
            }
        }
    } else {
        (target_chain.take(), SmallIds::new())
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
        for id in g.drain(..) {
            held.push(id);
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
        return Some(job.wait(depth, || lose(c)));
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
    let mut reads = SmallIds::new();
    for id in sampled_ids {
        if !held.contains(&id) {
            reads.push(id);
        }
    }
    c.inputs.detached.push(Pass {
        token,
        outputs: Some(next_outputs),
        extra_outputs: SmallIds::new(),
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
    if end_frame {
        c.inputs.upload_ring.end_frame();
    }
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

/// Like `prior`, for an async FBO switch/flush (`flush_to`): active SSBO
/// buffer writes cannot affect FBO attachments and need not stall the switch.
pub(in crate::gl) fn prior_fbo(c: &mut Binding) -> Result<()> {
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) && storage::fbo_ready(c)? {
        return Ok(());
    }
    storage::progress(c, true)
}

pub(in crate::gl) fn dispatch_batches(c: &mut Binding) -> Result<()> {
    if !c.inputs.pending_gl_mips.is_empty() {
        flush_pending_gl_mips(c)?;
    }
    if lost(c) {
        c.inputs.detached.1.cancel();
    }
    if c.inputs.detached.1.dispatch().is_err() {
        lose(c);
        return Err(0x507);
    }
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
