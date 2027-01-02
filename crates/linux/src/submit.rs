//! Each accepted ioctl has a unique binary syncobj. A single per-device
//! thread observes sync_file results even if nobody waits or submits again.
use super::{
    Buffer, Device, Render, countdown::Countdown, drm, invalid, memory, next_id, unsupported,
};
use g31_execution::{CheckedChain, Mapping};
#[cfg(not(target_os = "linux"))]
use std::io::Write;
#[cfg(test)]
use std::sync::mpsc;
use std::{
    io,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    sync::{
        Arc, Condvar, Mutex, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
#[cfg(any(test, not(target_os = "linux")))]
use std::{io::Read, os::unix::net::UnixStream};

const MAX_PENDING: usize = 128;
const SYNC_FILE: u32 = 1;
/// Limit of a wait for the GPU. The kernel ends a job after half a second.
const TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) mod chain;
mod credits;
mod own;
mod staged;
mod streams;
pub use own::OwnJobs;
pub(super) use staged::{Continuation, resume_graphics};
pub(crate) use streams::SINGLE;
pub use streams::StreamPermit;

pub type SubmittedHook = fn(&Fence, usize);

std::thread_local! {
    static SUBMITTED_HOOK: std::cell::Cell<Option<(SubmittedHook, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Register a one-shot thread-local callback invoked as soon as the paired
/// `PANFROST_SUBMIT(FS)` returns (and after `mark_crc_submitted` when CRC is
/// bound), before retire enqueue, pool publish, and plan drops.
pub fn set_submitted_hook(hook: Option<(SubmittedHook, usize)>) {
    let _ = SUBMITTED_HOOK.try_with(|c| c.set(hook));
}

#[inline]
pub(super) fn run_submitted_hook(fence: &Fence) {
    let _ = SUBMITTED_HOOK.try_with(|c| {
        if let Some((f, arg)) = c.take() {
            f(fence, arg);
        }
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    VertexTiler,
    Fragment,
}

fn requirements(stage: Stage, clock: bool) -> u32 {
    u32::from(stage == Stage::Fragment) | (u32::from(clock) << 1)
}

// The checked graph and input handles must stay live through SUBMIT.
fn request(
    chain: &CheckedChain<'_>,
    stage: Stage,
    in_syncs: &[u32],
    out_sync: u32,
) -> io::Result<drm::Submit> {
    Ok(drm::Submit {
        jc: chain.jc(),
        in_syncs: if in_syncs.is_empty() {
            0
        } else {
            in_syncs.as_ptr() as u64
        },
        in_sync_count: in_syncs
            .len()
            .try_into()
            .map_err(|_| invalid("too many input fences"))?,
        out_sync,
        bo_handles: chain.handles().as_ptr() as u64,
        bo_handle_count: chain
            .handles()
            .len()
            .try_into()
            .map_err(|_| invalid("too many BOs"))?,
        requirements: requirements(stage, chain.cycle_count()),
        ..Default::default()
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Active,
    Success,
    Failed(i32),
    Unknown,
}

impl Status {
    fn parse(code: i32) -> io::Result<Self> {
        match code {
            0 => Ok(Self::Active),
            1 => Ok(Self::Success),
            n @ -4095..=-1 => Ok(Self::Failed(-n)),
            _ => Err(io::Error::other("invalid sync_file status")),
        }
    }

    pub(super) fn result(self) -> io::Result<()> {
        match self {
            Self::Active => Err(io::ErrorKind::WouldBlock.into()),
            Self::Success => Ok(()),
            Self::Failed(errno) => Err(io::Error::from_raw_os_error(errno)),
            Self::Unknown => Err(io::Error::other("unobservable GPU completion")),
        }
    }
}

/// An error in any predecessor survives a successful final job. Do not
/// release storage on error until every contributor is no longer executing.
fn combine(states: impl IntoIterator<Item = Status>) -> Status {
    let mut result = Status::Success;
    for status in states {
        match status {
            Status::Active => return Status::Active,
            Status::Success => {}
            Status::Unknown if result == Status::Success => result = status,
            Status::Failed(_) if !matches!(result, Status::Failed(_)) => result = status,
            _ => {}
        }
    }
    result
}

/// The kernel ends a job that faults or runs for too long, and goes on with
/// the next one. Its picture is incomplete, but the device still works: the
/// program can go on, as it does on other drivers. Only a device that is
/// gone reports one of the other two codes.
fn tolerate(status: Status) -> Status {
    match status {
        Status::Failed(code) if !matches!(code, libc::ENODEV | libc::EIO) => {
            let cause = if code == libc::ECANCELED {
                "was ended by the kernel"
            } else {
                "faulted"
            };
            crate::report(format_args!(
                "a GPU job {cause}, its picture is incomplete (error {code}, see the kernel log)"
            ));
            Status::Success
        }
        _ => status,
    }
}

/// Whether the fence behind a sync_file has signaled, without blocking.
///
/// Ask this before FILE_INFO, which makes the kernel build the names of the
/// fences even while they are pending. Linux 7.1.2 runs into a BUG
/// (`fence_to_crtc` in drm_crtc.c) when a CRTC fence signals at that moment,
/// and kills the thread that asked. An imported sync_file can hold such a
/// fence. poll() does not use the names.
fn signaled(fd: &OwnedFd) -> io::Result<bool> {
    let mut p = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one live descriptor and one writable pollfd.
    match unsafe { libc::poll(&mut p, 1, 0) } {
        -1 => Err(io::Error::last_os_error()),
        0 => Ok(false),
        _ if p.revents == libc::POLLIN => Ok(true),
        _ => Err(io::Error::other("invalid sync_file event")),
    }
}

fn read_sync_file(fd: &OwnedFd) -> io::Result<Status> {
    if !signaled(fd)? {
        return Ok(Status::Active);
    }
    let mut info = drm::FileInfo::default();
    drm::FILE_INFO.call(fd, &mut info)?;
    let top = Status::parse(info.status)?;
    if info.num_fences <= 1 {
        return Ok(top);
    }
    let mut members = Vec::<drm::FenceInfo>::new();
    members
        .try_reserve_exact(info.num_fences as usize)
        .map_err(io::Error::other)?;
    members.resize_with(info.num_fences as usize, Default::default);
    info.fences = members.as_mut_ptr() as u64;
    drm::FILE_INFO.call(fd, &mut info)?;
    if members.len() != info.num_fences as usize {
        return Err(io::Error::other("sync_file member count changed"));
    }
    let mut result = Status::parse(info.status)?;
    for member in members {
        result = combine([result, Status::parse(member.status)?]);
    }
    Ok(result)
}

/// Queue a job. A signal can end the wait for the lock of a buffer. Nothing
/// is queued then, so ask again.
fn issue(render: &Render, job: &mut drm::Submit) -> io::Result<()> {
    loop {
        match drm::SUBMIT.call(&render.fd, job) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

const SYNCOBJ_POOL_LIMIT: usize = 64;
const MAX_SLOT_CHAINS: usize = 3;

const VEC_POOL_LIMIT: usize = 16;

static BUFFER_VEC_POOL: Mutex<Vec<Vec<Buffer>>> = Mutex::new(Vec::new());
static FENCE_VEC_POOL: Mutex<Vec<Vec<Fence>>> = Mutex::new(Vec::new());

pub(crate) fn take_buffer_vec(min_cap: usize) -> Vec<Buffer> {
    let mut v = BUFFER_VEC_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default();
    v.clear();
    if v.capacity() < min_cap {
        v.reserve(min_cap - v.capacity());
    }
    v
}

fn put_buffer_vec(mut v: Vec<Buffer>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 32 {
        let mut pool = BUFFER_VEC_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < VEC_POOL_LIMIT {
            pool.push(v);
        }
    }
}

fn take_fence_vec(min_cap: usize) -> Vec<Fence> {
    let mut v = FENCE_VEC_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default();
    v.clear();
    if v.capacity() < min_cap {
        v.reserve(min_cap - v.capacity());
    }
    v
}

fn put_fence_vec(mut v: Vec<Fence>) {
    v.clear();
    if v.capacity() > 0 && v.capacity() <= 16 {
        let mut pool = FENCE_VEC_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < VEC_POOL_LIMIT {
            pool.push(v);
        }
    }
}

#[derive(Debug, Default)]
struct SlotGateState {
    active: std::collections::VecDeque<Fence>,
    submitting: usize,
    waiting: usize,
}

/// Limits concurrent un-chained fragment tips to `MAX_SLOT_CHAINS` without
/// holding its mutex across `drm::SUBMIT` ioctls so multiple worker lanes
/// submit in parallel.
#[derive(Debug, Default)]
pub(crate) struct SlotGate {
    state: Mutex<SlotGateState>,
    wake: Condvar,
}

impl SlotGate {
    fn acquire_pair(&self) -> Option<Fence> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            s.active.retain(|f| f.status() == Status::Active);
            if s.active.len() + s.submitting < MAX_SLOT_CHAINS {
                s.submitting += 1;
                return None;
            }
            if let Some(dep) = s.active.pop_front() {
                s.submitting += 1;
                return Some(dep);
            }
            s.waiting += 1;
            s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            s.waiting -= 1;
        }
    }

    fn acquire_stage(&self, stage: Stage, inputs: &[&Fence]) -> (Option<Fence>, Option<Fence>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            s.active.retain(|f| f.status() == Status::Active);
            if stage == Stage::Fragment
                && let Some(pos) = s
                    .active
                    .iter()
                    .position(|f| inputs.iter().any(|inp| inp.id() == f.id()))
            {
                let replaced = s.active.remove(pos);
                s.submitting += 1;
                return (None, replaced);
            }
            if s.active.len() + s.submitting < MAX_SLOT_CHAINS {
                s.submitting += 1;
                return (None, None);
            }
            if let Some(dep) = s.active.pop_front() {
                s.submitting += 1;
                return (Some(dep), None);
            }
            s.waiting += 1;
            s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            s.waiting -= 1;
        }
    }

    fn finish(&self, fence: Fence) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.submitting -= 1;
        s.active.push_back(fence);
        if s.waiting != 0 {
            drop(s);
            self.wake.notify_one();
        }
    }

    fn abort(&self, restore: Option<Fence>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.submitting -= 1;
        if let Some(dep) = restore {
            s.active.push_front(dep);
        }
        if s.waiting != 0 {
            drop(s);
            self.wake.notify_one();
        }
    }

    /// Wait for all previously submitted GPU work tracked by `SlotGate` to
    /// retire so an unfaulted `PANFROST_BO_HEAP` completes its one-time 2 MiB
    /// MMU fault with the GPU otherwise quiescent. Caller has closed the gate, so
    /// no new submitters can enter concurrently.
    fn drain(&self) {
        loop {
            let pending: Vec<Fence> = {
                let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while s.submitting > 0 {
                    s.waiting += 1;
                    s = self.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                    s.waiting -= 1;
                }
                s.active.retain(|f| f.status() == Status::Active);
                if s.active.is_empty() {
                    return;
                }
                s.active.iter().cloned().collect()
            };
            for f in pending {
                let _ = f.wait(Duration::from_secs(5));
            }
        }
    }
}

fn acquire_syncobj(device: &Device) -> io::Result<u32> {
    if let Ok(mut pool) = device.0.syncobj_pool.lock()
        && let Some(handle) = pool.pop()
    {
        return Ok(handle);
    }
    let mut arg = drm::Handle {
        handle: 0,
        flags: 0,
    };
    drm::SYNC_CREATE.call(&device.0.fd, &mut arg)?;
    if arg.handle == 0 {
        return Err(io::Error::other("invalid DRM syncobj"));
    }
    Ok(arg.handle)
}

fn release_syncobj(render: &Render, handle: u32, recycle: bool) {
    if handle == 0 {
        return;
    }
    if recycle
        && !render.lost.load(Ordering::Acquire)
        && let Ok(mut pool) = render.syncobj_pool.lock()
        && pool.len() < SYNCOBJ_POOL_LIMIT
    {
        pool.push(handle);
        return;
    }
    let _ = drm::SYNC_DESTROY.call(&render.fd, &mut drm::Handle { handle, flags: 0 });
}

const INLINE_CB_WORDS: usize = 12;

/// Small-buffer-optimized `FnOnce(bool) + Send` completion callback stored
/// inline inside `SignalState` to avoid per-pass cross-core `Box` allocation
/// and deallocation between `g31-ioctl` and `g31-retire`.
enum CompleteCb {
    Inline {
        buf: [std::mem::MaybeUninit<usize>; INLINE_CB_WORDS],
        call_fn: unsafe fn(*mut u8, bool),
        drop_fn: unsafe fn(*mut u8),
        live: bool,
    },
    Boxed(Option<Box<dyn FnOnce(bool) + Send>>),
}

// SAFETY: Every closure stored in `CompleteCb::Inline` is constrained to
// `F: FnOnce(bool) + Send + 'static` by `CompleteCb::new`.
unsafe impl Send for CompleteCb {}

impl CompleteCb {
    fn new<F: FnOnce(bool) + Send + 'static>(f: F) -> Self {
        let max_bytes = INLINE_CB_WORDS * std::mem::size_of::<usize>();
        if std::mem::size_of::<F>() <= max_bytes
            && std::mem::align_of::<F>() <= std::mem::align_of::<usize>()
        {
            unsafe fn invoke<F: FnOnce(bool)>(ptr: *mut u8, ok: bool) {
                // SAFETY: `ptr` points to a live, properly aligned `F` written in `new`.
                let f = unsafe { ptr.cast::<F>().read() };
                f(ok);
            }
            unsafe fn drop_val<F>(ptr: *mut u8) {
                // SAFETY: `ptr` points to a live, properly aligned `F` written in `new`.
                unsafe { std::ptr::drop_in_place(ptr.cast::<F>()) };
            }
            let mut buf = [std::mem::MaybeUninit::<usize>::uninit(); INLINE_CB_WORDS];
            // SAFETY: size and alignment of `F` fit inside `buf`.
            unsafe {
                buf.as_mut_ptr().cast::<F>().write(f);
            }
            Self::Inline {
                buf,
                call_fn: invoke::<F>,
                drop_fn: drop_val::<F>,
                live: true,
            }
        } else {
            Self::Boxed(Some(Box::new(f)))
        }
    }

    fn call(mut self, ok: bool) {
        match &mut self {
            Self::Inline {
                buf, call_fn, live, ..
            } => {
                *live = false;
                let f = *call_fn;
                // SAFETY: `live` was true, so `buf` holds an initialized `F` that
                // will not be dropped again because `live` is now false.
                unsafe { f(buf.as_mut_ptr().cast::<u8>(), ok) };
            }
            Self::Boxed(b) => {
                if let Some(f) = b.take() {
                    f(ok);
                }
            }
        }
    }
}

impl Drop for CompleteCb {
    fn drop(&mut self) {
        if let Self::Inline {
            buf, drop_fn, live, ..
        } = self
            && *live
        {
            *live = false;
            // SAFETY: `live` was true, so `buf` holds an initialized `F`.
            unsafe { drop_fn(buf.as_mut_ptr().cast::<u8>()) };
        }
    }
}

struct SignalState {
    status: Status,
    on_complete: Option<CompleteCb>,
}

struct Signal {
    id: u64,
    render: Arc<Render>,
    handle: u32,
    /// Non-VT fragment BO handles attached to this submission's `PANFROST_SUBMIT(FS)`
    /// `bo_handles`. Any subsequent `FS` on the same `render` whose `fs_handles`
    /// overlaps one of these handles is already strictly ordered by Panfrost's
    /// implicit `dma_resv` fences (`panfrost_attach_object_fences` +
    /// `drm_sched_job_add_implicit_dependencies`).
    covered_handles: [u32; 8],
    deferred: AtomicBool,
    audit_requested: AtomicBool,
    status_fast: AtomicU8,
    state: Mutex<SignalState>,
    wake: Condvar,
}

impl std::fmt::Debug for Signal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Signal")
            .field("id", &self.id)
            .field("handle", &self.handle)
            .finish()
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let cb = state.on_complete.take();
        let ok = state.status == Status::Success;
        if let Some(cb) = cb {
            cb.call(ok);
        }
        release_syncobj(
            &self.render,
            self.handle,
            ok && !self.deferred.load(Ordering::Acquire),
        );
    }
}

#[derive(Debug, Clone)]
pub struct Fence(Arc<Signal>);

/// RAII guard registering an active host waiter (e.g. GL `PassDone::wait`) on
/// a render file so `g31-retire` immediately disables batching and wakes on the
/// oldest signaled pass.
pub struct RetireWaitGuard(Arc<Render>);

impl Drop for RetireWaitGuard {
    fn drop(&mut self) {
        self.0.waiters.fetch_sub(1, Ordering::Release);
    }
}

impl Fence {
    /// Register an active host waiter on this fence's render file and wake
    /// `g31-retire` immediately while the returned guard is held.
    pub fn retire_wait_guard(&self) -> RetireWaitGuard {
        self.0.render.waiters.fetch_add(1, Ordering::Acquire);
        self.0.render.wake_retire();
        RetireWaitGuard(self.0.render.clone())
    }

    fn create(device: &Device, signaled: bool) -> io::Result<Self> {
        Self::create_covered(device, signaled, [0; 8])
    }

    fn create_covered(
        device: &Device,
        signaled: bool,
        covered_handles: [u32; 8],
    ) -> io::Result<Self> {
        let id = next_id()?;
        let handle = if signaled {
            let mut arg = drm::Handle {
                handle: 0,
                flags: 1,
            };
            drm::SYNC_CREATE.call(&device.0.fd, &mut arg)?;
            if arg.handle == 0 {
                return Err(io::Error::other("invalid DRM syncobj"));
            }
            arg.handle
        } else {
            acquire_syncobj(device)?
        };
        Ok(Self(Arc::new(Signal {
            id,
            render: device.0.clone(),
            handle,
            covered_handles,
            deferred: AtomicBool::new(false),
            audit_requested: AtomicBool::new(false),
            status_fast: AtomicU8::new(u8::from(signaled)),
            state: Mutex::new(SignalState {
                status: if signaled {
                    Status::Success
                } else {
                    Status::Active
                },
                on_complete: None,
            }),
            wake: Condvar::new(),
        })))
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn file_id(&self) -> u64 {
        self.0.render.id
    }

    pub(super) fn belongs_to(&self, device: &Device) -> bool {
        Arc::ptr_eq(&self.0.render, &device.0)
    }
    pub fn status(&self) -> Status {
        match self.0.status_fast.load(Ordering::Acquire) {
            0 => Status::Active,
            1 => Status::Success,
            _ => {
                self.0
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .status
            }
        }
    }

    /// Run `cb(ok)` exactly once when this fence reaches a terminal state,
    /// without allocating a separate logical stream or waking the retirement thread.
    pub fn on_complete(&self, cb: impl FnOnce(bool) + Send + 'static) {
        let immediate = {
            let mut guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.status != Status::Active {
                Some((cb, guard.status == Status::Success))
            } else {
                let next: CompleteCb = match guard.on_complete.take() {
                    Some(prev) => CompleteCb::new(move |ok| {
                        prev.call(ok);
                        cb(ok);
                    }),
                    None => CompleteCb::new(cb),
                };
                guard.on_complete = Some(next);
                None
            }
        };
        if let Some((cb, ok)) = immediate {
            cb(ok);
        }
    }

    fn finish(&self, status: Status) {
        let cb = {
            let mut guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.status == Status::Active {
                guard.status = status;
                let fast = match status {
                    Status::Active => 0,
                    Status::Success => 1,
                    Status::Failed(_) | Status::Unknown => 2,
                };
                self.0.status_fast.store(fast, Ordering::Release);
                let cb = guard.on_complete.take();
                self.0.wake.notify_all();
                cb
            } else {
                None
            }
        };
        if let Some(cb) = cb {
            cb.call(status == Status::Success);
        }
    }

    /// A timeout never consumes the fence or changes its state.
    pub fn wait(&self, timeout: Duration) -> io::Result<()> {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        let mut left = Countdown::new(timeout);
        own::wait(self, &mut left);
        let mut guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        let _waiter = if guard.status == Status::Active {
            self.0.render.waiters.fetch_add(1, Ordering::Acquire);
            self.0.audit_requested.store(true, Ordering::Release);
            self.0.render.wake_retire();
            Some(WaiterGuard(&self.0.render.waiters))
        } else {
            None
        };
        while guard.status == Status::Active {
            guard = left
                .step(|time| self.0.wake.wait_timeout(guard, time))
                .ok_or(io::ErrorKind::TimedOut)?
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        guard.status.result()
    }

    /// Export this exact submission's binary fence. Its own hardware status
    /// is independent of the predecessor diagnostics aggregated by wait().
    pub fn export(&self) -> io::Result<OwnedFd> {
        self.require_attached()?;
        let mut req = drm::SyncHandle {
            handle: self.0.handle,
            flags: SYNC_FILE,
            fd: -1,
            ..Default::default()
        };
        drm::SYNC_EXPORT.call(&self.0.render.fd, &mut req)?;
        if req.fd < 0 {
            return Err(io::Error::other("invalid sync_file export"));
        }
        // SAFETY: Successful HANDLE_TO_FD transfers a new fd to userspace.
        Ok(unsafe { OwnedFd::from_raw_fd(req.fd) })
    }

    fn stopped(&self) -> bool {
        let mut req = drm::SyncWait {
            handles: std::ptr::from_ref(&self.0.handle) as u64,
            count: 1,
            ..Default::default()
        };
        drm::SYNC_WAIT.call(&self.0.render.fd, &mut req).is_ok()
    }
}

#[derive(Debug)]
struct Permit(Arc<AtomicUsize>);

impl Permit {
    fn take(count: &Arc<AtomicUsize>) -> io::Result<Self> {
        let [permit] = Self::take_many(count)?;
        Ok(permit)
    }

    fn take_many<const N: usize>(count: &Arc<AtomicUsize>) -> io::Result<[Self; N]> {
        count
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                n.checked_add(N).filter(|total| *total <= MAX_PENDING)
            })
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        Ok(std::array::from_fn(|_| Self(count.clone())))
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Resources that can be acquired before an ioctl. Each job owns its
/// capacity permit, binary syncobj and a spare descriptor for fence export.
pub(super) struct Reservation {
    permit: Permit,
    fence: Fence,
    spare: Option<OwnedFd>,
}

impl Reservation {
    fn one(device: &Device, permit: Permit) -> io::Result<Self> {
        Ok(Self {
            permit,
            fence: Fence::create(device, false)?,
            spare: Some(device.0.fd.as_fd().try_clone_to_owned()?),
        })
    }

    /// For a job that can also retire without a descriptor.
    fn plain(device: &Device, permit: Permit) -> io::Result<Self> {
        Ok(Self {
            permit,
            fence: Fence::create(device, false)?,
            spare: None,
        })
    }

    fn pair(
        service: &Progress,
        mut prepare: impl FnMut(Permit) -> io::Result<Self>,
    ) -> io::Result<[Self; 2]> {
        let [head, tail] = service.take_many()?;
        Ok([prepare(head)?, prepare(tail)?])
    }

    fn pending(self, deps: Vec<Fence>, buffers: Vec<Buffer>) -> (Pending, Option<OwnedFd>) {
        let pending = Pending {
            _permit: self.permit,
            trace: None,
            fence: self.fence,
            deps,
            buffers,
            leases: Leases::default(),
            file: None,
            vt_sync: None,
            observed: Status::Active,
            export_attempts: 0,
            fast_retire: false,
        };
        (pending, self.spare)
    }
}

// JS1 may already be reading an exclusive destination for a Keep load
// when later submission fails. Retain the lease on both jobs so that a
// rejected JS0 does not expose mutable storage to that unfinished copy.
pub(super) struct RenderWrite {
    guard: Option<crate::ImageWrite>,
    failed: AtomicBool,
    // What must stay alive for as long as the write.
    _lifetime: Lifetime,
}
enum Lifetime {
    Direct,
    // The final copy reads a private image. Also retain the original
    // handles and source lease until that last fence is terminal.
    Resolve {
        _src: Buffer,
        _dst: Buffer,
        _read: Option<crate::ImageRead>,
    },
    // A rejected copy may leave the preceding resolve running on JS0.
    Intermediate {
        _target: Arc<RenderWrite>,
    },
}
impl RenderWrite {
    pub(super) fn guard(&self) -> io::Result<&crate::ImageWrite> {
        self.guard
            .as_ref()
            .ok_or_else(|| invalid("released writeback lease"))
    }
    pub fn reserve(dst: &Buffer) -> io::Result<Arc<Self>> {
        Self::acquire(dst, Lifetime::Direct)
    }
    pub fn resolve(src: &Buffer, dst: &Buffer, alias: bool) -> io::Result<Arc<Self>> {
        let read = if alias { None } else { Some(src.image_read()?) };
        Self::acquire(
            dst,
            Lifetime::Resolve {
                _src: src.clone(),
                _dst: dst.clone(),
                _read: read,
            },
        )
    }
    pub fn intermediate(scratch: &Buffer, target: Arc<Self>) -> io::Result<Arc<Self>> {
        Self::acquire(scratch, Lifetime::Intermediate { _target: target })
    }
    fn acquire(dst: &Buffer, lifetime: Lifetime) -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            guard: Some(dst.begin_image_write(None)?),
            failed: AtomicBool::new(false),
            _lifetime: lifetime,
        }))
    }
}
impl Drop for RenderWrite {
    fn drop(&mut self) {
        if !*self.failed.get_mut()
            && let Some(write) = self.guard.take()
        {
            write.complete();
        }
    }
}

pub(super) enum ImageUse<'a> {
    None,
    Transfer(&'a Buffer, Option<&'a Buffer>),
    // The destination's write lease is owned by the caller; only the
    // source is read (chained behind an in_sync writer where possible).
    OwnedTransfer(&'a Buffer),
    Feedback(&'a [&'a Buffer]),
    ImageWords {
        readers: &'a [&'a Buffer],
        writers: &'a [&'a Buffer],
    },
    Address(&'a [&'a Buffer]),
    AddressWithReader(&'a [&'a Buffer], &'a Buffer),
    IndirectImage {
        outputs: &'a [&'a Buffer],
        args: &'a Buffer,
        source: Option<&'a Buffer>,
    },
    AddressTransfer(&'a Buffer, Option<&'a Buffer>, &'a Buffer),
    Gather(SampleReads, Arc<RenderWrite>),
    PrepareDraw(SampleReads, Arc<RenderWrite>, Continuation),
    Vertex(&'a Buffer, Option<Arc<RenderWrite>>),
    Fragment {
        samples: SampleReads,
        writer: Option<&'a mut Option<Arc<RenderWrite>>>,
    },
    Target(&'a mut Option<Arc<RenderWrite>>),
    Geometry(Arc<RenderWrite>),
    Visibility(Arc<RenderWrite>, crate::visibility::Phase),
    Snapshot(&'a Buffer, Option<Arc<RenderWrite>>),
}

/// Reserve each live plane before JS1 admission, then move these reads
/// into JS0's retirement record. A later acquisition failure rolls back
/// the prefix, without invalidating any source or taking a target writer.
#[derive(Default)]
pub(super) struct SampleReads(Vec<crate::ImageRead>);
impl SampleReads {
    pub(super) fn acquire(planes: &[&Buffer]) -> io::Result<Self> {
        Self::acquire_with(planes, &[], &[], Buffer::image_read)
    }

    fn acquire_with(
        planes: &[&Buffer],
        owned_writes: &[crate::ImageWrite],
        extra_owned: &[crate::ImageWrite],
        read: fn(&Buffer) -> io::Result<crate::ImageRead>,
    ) -> io::Result<Self> {
        let mut reads = Self::default();
        reads
            .0
            .try_reserve_exact(planes.len())
            .map_err(io::Error::other)?;
        for &plane in planes {
            if owned_writes
                .iter()
                .chain(extra_owned)
                .any(|w| w.owns(plane))
            {
                continue;
            }
            reads.0.push(read(plane)?);
        }
        Ok(reads)
    }
}

impl Device {
    /// A view for a caller that holds a read lease on every image that its
    /// passes sample, until they are done. It has settled the order of its own
    /// passes, so a writer that is still there belongs to another context.
    pub fn with_leased_samples(&self) -> Self {
        let mut view = self.clone();
        view.1.leased_samples = true;
        view
    }

    /// Reserve what a pass samples, apart from images that the caller writes.
    pub(super) fn sample_reads(
        &self,
        planes: &[&Buffer],
        owned_writes: &[crate::ImageWrite],
        extra_owned: &[crate::ImageWrite],
    ) -> io::Result<SampleReads> {
        let read = if self.1.leased_samples {
            Buffer::image_read_shared
        } else {
            Buffer::image_read
        };
        SampleReads::acquire_with(planes, owned_writes, extra_owned, read)
    }
}

#[derive(Default)]
struct Leases {
    // Some jobs require a private GPU writeback to be checked before
    // publishing the destination. A failed fence never runs this check.
    check: Option<CompletionCheck>,
    draw: Option<Continuation>,
    _samples: SampleReads,
    _read: Option<crate::ImageRead>,
    write: Option<crate::ImageWrite>,
    target: Option<Arc<RenderWrite>>,
    _pin: Option<Arc<RenderWrite>>,
    // A visibility prefix actually writes the target. Its first accepted
    // submit must invalidate the data even if its successor is rejected.
    visibility: Option<(Arc<RenderWrite>, crate::visibility::Phase)>,
    writes: Vec<crate::ImageWrite>,
}

impl ImageUse<'_> {
    fn reserve(self) -> io::Result<Leases> {
        self.reserve_after(&[])
    }

    // `inputs` are this job's own in_syncs. A transfer source still being
    // written by one of them is read after it on the GPU, not blocked.
    fn reserve_after(self, inputs: &[&Fence]) -> io::Result<Leases> {
        let mut leases = Leases::default();
        match self {
            Self::None => (),
            Self::Vertex(src, pin) => {
                leases._read = Some(src.image_read()?);
                leases._pin = pin;
            }
            Self::Fragment { samples, writer } => {
                if let Some(writer) = writer {
                    leases = Self::Target(writer).reserve()?;
                }
                leases._samples = samples;
            }
            Self::Transfer(dst, src) => {
                leases._read = src.map(|s| s.image_read_after(inputs)).transpose()?;
                leases.write = Some(dst.begin_image_write(None)?);
            }
            Self::OwnedTransfer(src) => {
                leases._read = Some(src.image_read_after(inputs)?);
            }
            Self::AddressTransfer(dst, src, args) => {
                if !args.shares_image(dst) && src.is_none_or(|src| !args.shares_image(src)) {
                    leases._samples = SampleReads::acquire(&[args])?;
                }
                leases._read = src.map(Buffer::image_read).transpose()?;
                leases.write = Some(dst.begin_image_write(None)?);
            }
            Self::ImageWords { readers, writers } => {
                let samples = SampleReads::acquire(readers)?;
                // An unbound discard can legitimately have no data BO.
                if !writers.is_empty() {
                    leases = Self::Feedback(writers).reserve()?;
                }
                leases._samples = samples;
            }
            Self::IndirectImage {
                outputs,
                args,
                source,
            } => {
                // The source and argument window may share one read
                // domain, but no writer. Acquire reads before either
                // target so an unavailable input cannot poison a writer.
                let read = args.image_read()?;
                let samples = match source {
                    Some(b) if !b.shares_image(args) => SampleReads::acquire(&[b])?,
                    _ => SampleReads::default(),
                };
                leases = Self::Feedback(outputs).reserve()?;
                leases._read = Some(read);
                leases._samples = samples;
            }
            Self::AddressWithReader(writers, args) => {
                // An existing exclusive domain covers its own argument read.
                // Other argument buffers must stay readable through retirement.
                let read = if writers.iter().any(|writer| writer.shares_image(args)) {
                    None
                } else {
                    Some(args.image_read()?)
                };
                leases = Self::Address(writers).reserve()?;
                leases._read = read;
            }
            Self::Feedback(outputs) | Self::Address(outputs) => {
                let bound = if matches!(self, Self::Address(_)) {
                    crate::MAX_ADDRESS_BUFFERS
                } else {
                    4
                };
                if !(1..=bound).contains(&outputs.len()) {
                    return Err(invalid("invalid output lease count"));
                }
                leases
                    .writes
                    .try_reserve_exact(outputs.len())
                    .map_err(io::Error::other)?;
                // A failed acquisition leaves every earlier output untouched.
                // No hardware job has been accepted at this point.
                for b in outputs {
                    match b.begin_image_write(None) {
                        Ok(write) => leases.writes.push(write),
                        Err(e) => {
                            leases.release(true);
                            return Err(e);
                        }
                    }
                }
            }
            Self::Geometry(pin) => leases._pin = Some(pin),
            Self::Visibility(writer, phase) => leases.visibility = Some((writer, phase)),
            Self::Gather(reads, writer) => {
                leases._samples = reads;
                writer.failed.store(true, Ordering::Release);
                leases.target = Some(writer);
            }
            Self::PrepareDraw(reads, writer, draw) => {
                leases = Self::Gather(reads, writer).reserve()?;
                leases.draw = Some(draw);
            }
            Self::Target(reservation) => {
                let target = reservation
                    .take()
                    .ok_or_else(|| invalid("missing image reservation"))?;
                // Until retirement reports success (or an ioctl rejects
                // the job), dropping an admitted writer fails closed.
                target.failed.store(true, Ordering::Release);
                leases.target = Some(target);
            }
            Self::Snapshot(dst, pin) => {
                leases.write = Some(dst.begin_image_write(None)?);
                leases._pin = pin;
            }
        }
        Ok(leases)
    }
}

impl Leases {
    // Before the ioctl: this fence identifies the direct writes, so only a
    // later job that waits on it can chain a read behind them.
    fn tag(&self, fence: &Fence) {
        for w in self.write.iter().chain(&self.writes) {
            w.tag(fence.id());
        }
    }

    // Only called after the kernel accepts the job, before the observer
    // can publish completion or quarantine an unobservable submission.
    fn accepted(&mut self) {
        if let Some((writer, phase)) = self.visibility.take() {
            writer.failed.store(true, Ordering::Release);
            match phase {
                crate::visibility::Phase::First => self._pin = Some(writer),
                crate::visibility::Phase::Final => self.target = Some(writer),
            }
        }
    }

    fn release(self, valid: bool) {
        if valid && let Some(target) = &self.target {
            target.failed.store(false, Ordering::Release);
        }
        if valid && let Some(write) = self.write {
            write.complete();
        }
        if valid {
            for write in self.writes {
                write.complete();
            }
        }
    }
}

/// Images that compute jobs only read.
#[derive(Clone, Copy)]
pub(super) struct Readers<'a> {
    pub images: &'a [&'a Buffer],
    /// The caller has submitted all its own jobs that write them. Any other
    /// writer is somebody else's, and the kernel has the jobs in their order.
    pub beside_others: bool,
}

struct RecycledSync {
    render: Arc<Render>,
    handle: u32,
}

impl RecycledSync {
    fn release(mut self, ok: bool) {
        let handle = std::mem::take(&mut self.handle);
        release_syncobj(&self.render, handle, ok);
    }
}

impl Drop for RecycledSync {
    fn drop(&mut self) {
        if self.handle != 0 {
            release_syncobj(&self.render, self.handle, false);
        }
    }
}

struct Pending {
    _permit: Permit,
    trace: Option<crate::trace::Ticket>,
    fence: Fence,
    deps: Vec<Fence>,
    /// Released before the buffers. The last user of a buffer can only pass
    /// it on when nobody has a lease any more.
    leases: Leases,
    buffers: Vec<Buffer>,
    file: Option<OwnedFd>,
    vt_sync: Option<RecycledSync>,
    observed: Status,
    export_attempts: u8,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    fast_retire: bool,
}

impl Pending {
    fn advance(&mut self) -> bool {
        // A second job reads what this one wrote, or a check will. Neither
        // may use an incomplete result. A trace is to show the failure.
        let strict =
            self.leases.check.is_some() || self.leases.draw.is_some() || self.trace.is_some();
        let render = &self.fence.0.render;
        if !strict
            && self.observed == Status::Active
            && self.export_attempts > 0
            && self.file.is_none()
            && !self.buffers.is_empty()
            && !render.lost.load(Ordering::Acquire)
        {
            // The program has no file descriptor left to read the result
            // with. The kernel still tells when the job has ended.
            if !self.fence.stopped() {
                return false;
            }
            self.observed = Status::Success;
        }
        let observe = |file: &OwnedFd| {
            let status = read_sync_file(file)?;
            Ok(if strict { status } else { tolerate(status) })
        };
        self.advance_with(Fence::export, observe, Fence::stopped)
    }

    // Keep the same admission, propagation and retirement logic in the
    // fault tests. The production observer always supplies these three
    // kernel operations, with no fallback for a missing device.
    fn advance_with(
        &mut self,
        export: impl FnOnce(&Fence) -> io::Result<OwnedFd>,
        observe: impl FnOnce(&OwnedFd) -> io::Result<Status>,
        stopped: impl FnOnce(&Fence) -> bool,
    ) -> bool {
        let render = &self.fence.0.render;
        if render.lost.load(Ordering::Acquire) {
            self.fail(Status::Failed(libc::ENODEV));
        }
        // Abandoned imported sync_files have no local submission to retire.
        if self.buffers.is_empty() && Arc::strong_count(&self.fence.0) == 1 {
            return true;
        }
        if self.observed == Status::Active {
            if self.file.is_none() && self.export_attempts < 3 {
                self.file = export(&self.fence).ok();
                self.export_attempts += 1;
            }
            self.observed = match self.file.as_ref().map(observe) {
                Some(Ok(status)) if status != Status::Unknown => {
                    if status != Status::Active
                        && let Some(trace) = &self.trace
                    {
                        trace.observe(status);
                    }
                    status
                }
                Some(Err(e)) if e.kind() == io::ErrorKind::Interrupted => return false,
                None if self.export_attempts < 3 => return false,
                _ => {
                    self.file.take();
                    self.export_attempts = 3;
                    // A binary wait tells us when storage is safe to retire,
                    // but it can never prove success. Quarantine until stopped.
                    self.fail(Status::Unknown);
                    if !stopped(&self.fence) {
                        return false;
                    }
                    Status::Unknown
                }
            };
            if self.observed == Status::Active {
                return false;
            }
            self.file.take();
            if !self.buffers.is_empty()
                && matches!(self.observed, Status::Failed(libc::ENODEV | libc::EIO))
            {
                render.lost.store(true, Ordering::Release);
            }
        }
        let mut result = combine(self.deps.iter().map(Fence::status).chain([self.observed]));
        if result == Status::Active {
            return false;
        }
        if result == Status::Success
            && self.fence.status() == Status::Active
            && !render.lost.load(Ordering::Acquire)
        {
            // A draw may rely on GPU-patched records only with positive
            // evidence. A missing callback is as fatal as a failed audit.
            let valid = match self.leases.check.take() {
                Some(check) => check().is_ok(),
                None => self.leases.draw.is_none(),
            };
            if !valid {
                render.lost.store(true, Ordering::Release);
                result = Status::Failed(libc::EIO);
            }
        }
        // Another submission can lose the render file during observation
        // or a CPU readback. Commit success only if it is still live here.
        // Keep a more specific completion or postflight error intact.
        if result == Status::Success && render.lost.load(Ordering::Acquire) {
            result = Status::Failed(libc::ENODEV);
        }
        // Release each job's image leases before waking the client.
        // The next queue item may immediately reuse either BO. A failed
        // write must remain invalid, even if its client fence was dropped.
        let draw = self.leases.draw.take();
        let leases = std::mem::take(&mut self.leases);
        leases.release(result == Status::Success && self.fence.status() == Status::Active);
        // Drop this job's BO pins before publishing completion as well. A
        // following draw may immediately need the same texture budget.
        // Other active jobs retain their own Arc for any shared storage.
        put_buffer_vec(std::mem::take(&mut self.buffers));
        put_fence_vec(std::mem::take(&mut self.deps));
        if let Some(vt) = self.vt_sync.take() {
            vt.release(result == Status::Success);
        }
        self.publish(result);
        if let Some(draw) = draw {
            draw.advance(&self.fence);
        }
        true
    }
}

// A disconnected observer can neither prove success nor safely recycle an
// accepted job. Keep such jobs in their render file's bounded quarantine.
// Each retains its permit and the Render -> Progress chain, intentionally
// until process exit. No additional work is admitted on a lost file.
struct Quarantine(Mutex<Vec<Pending>>);

impl std::fmt::Debug for Quarantine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Quarantine")
    }
}

struct Accepted {
    stream: Option<Box<streams::Stream>>,
    job: Option<Pending>,
    quarantine: Arc<Quarantine>,
}

impl Accepted {
    fn should_check(&self, fd_ready: bool) -> bool {
        if fd_ready || self.stream.is_some() {
            return true;
        }
        let Some(job) = self.job.as_ref() else {
            return true;
        };
        job.file.is_none()
            || job.observed != Status::Active
            || job.fence.0.render.lost.load(Ordering::Acquire)
            || (job.buffers.is_empty() && Arc::strong_count(&job.fence.0) == 1)
    }

    fn advance(&mut self) -> bool {
        if let Some(stream) = self.stream.as_mut() {
            return stream.advance();
        }
        if self.job.as_mut().is_some_and(|job| job.advance()) {
            self.job.take();
            return true;
        }
        false
    }
}

impl Drop for Accepted {
    fn drop(&mut self) {
        // Covers a rejected send as well as queued or active work dropped
        // during observer unwinding. Do not issue an ioctl or wait here.
        let Some(job) = self.job.take() else {
            return;
        };
        job.fence.0.render.lost.store(true, Ordering::Release);
        job.fail(Status::Unknown);
        if !job.buffers.is_empty() {
            self.quarantine
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(job);
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct Waker(std::os::fd::OwnedFd);
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct WakeReader(std::os::fd::OwnedFd);
#[cfg(target_os = "linux")]
fn wake_pair() -> io::Result<(Waker, WakeReader)> {
    use std::os::fd::{FromRawFd, OwnedFd};
    // SAFETY: eventfd returns a fresh descriptor or -1 on error.
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is owned and valid.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let dup = owned.try_clone()?;
    Ok((Waker(owned), WakeReader(dup)))
}
#[cfg(target_os = "linux")]
impl Waker {
    fn wake(&self) {
        let one = 1u64.to_ne_bytes();
        // SAFETY: self.0 is a valid eventfd; 8-byte write increments counter.
        let _ = unsafe { libc::write(self.0.as_raw_fd(), one.as_ptr().cast(), one.len()) };
    }
}
#[cfg(target_os = "linux")]
impl WakeReader {
    fn raw_fd(&self) -> std::os::fd::RawFd {
        self.0.as_raw_fd()
    }
    fn drain(&mut self) {
        let mut buf = [0u8; 8];
        // SAFETY: self.0 is a valid nonblocking eventfd.
        let _ = unsafe { libc::read(self.0.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
    }
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
struct Waker(UnixStream);
#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
struct WakeReader(UnixStream);
#[cfg(not(target_os = "linux"))]
fn wake_pair() -> io::Result<(Waker, WakeReader)> {
    let (wake, reader) = UnixStream::pair()?;
    wake.set_nonblocking(true)?;
    reader.set_nonblocking(true)?;
    Ok((Waker(wake), WakeReader(reader)))
}
#[cfg(not(target_os = "linux"))]
impl Waker {
    fn wake(&self) {
        let _ = (&self.0).write(&[1]);
    }
}
#[cfg(not(target_os = "linux"))]
impl WakeReader {
    fn raw_fd(&self) -> std::os::fd::RawFd {
        self.0.as_raw_fd()
    }
    fn drain(&mut self) {
        let _ = self.0.read(&mut [0; MAX_PENDING]);
    }
}

struct RetireQueueState {
    items: std::collections::VecDeque<Accepted>,
    rx_open: bool,
    waiting: bool,
}

struct RetireQueue {
    state: Mutex<RetireQueueState>,
    wake: Condvar,
    pending: AtomicUsize,
    tx_open: AtomicBool,
}

struct RetireTx(Arc<RetireQueue>);
struct RetireRx(Arc<RetireQueue>);

impl std::fmt::Debug for RetireTx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RetireTx")
    }
}

fn retire_channel() -> (RetireTx, RetireRx) {
    let q = Arc::new(RetireQueue {
        state: Mutex::new(RetireQueueState {
            items: std::collections::VecDeque::with_capacity(MAX_PENDING),
            rx_open: true,
            waiting: false,
        }),
        wake: Condvar::new(),
        pending: AtomicUsize::new(0),
        tx_open: AtomicBool::new(true),
    });
    (RetireTx(q.clone()), RetireRx(q))
}

impl RetireTx {
    fn send(&self, item: Accepted) -> Result<(), ()> {
        let notify = {
            let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            if !s.rx_open {
                drop(s);
                drop(item);
                return Err(());
            }
            s.items.push_back(item);
            self.0.pending.fetch_add(1, Ordering::Release);
            s.waiting
        };
        if notify {
            self.0.wake.notify_one();
        }
        Ok(())
    }
}

impl Drop for RetireTx {
    fn drop(&mut self) {
        self.0.tx_open.store(false, Ordering::Release);
        let notify = {
            let s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            s.waiting
        };
        if notify {
            self.0.wake.notify_one();
        }
    }
}

impl RetireRx {
    fn recv(&self) -> Result<Accepted, ()> {
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = s.items.pop_front() {
                self.0.pending.fetch_sub(1, Ordering::Relaxed);
                return Ok(item);
            }
            if !self.0.tx_open.load(Ordering::Acquire) {
                return Err(());
            }
            s.waiting = true;
            s = self.0.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            s.waiting = false;
        }
    }

    fn try_recv(&self) -> Result<Accepted, std::sync::mpsc::TryRecvError> {
        if self.0.pending.load(Ordering::Acquire) == 0 {
            return Err(if self.0.tx_open.load(Ordering::Acquire) {
                std::sync::mpsc::TryRecvError::Empty
            } else {
                std::sync::mpsc::TryRecvError::Disconnected
            });
        }
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = s.items.pop_front() {
            self.0.pending.fetch_sub(1, Ordering::Relaxed);
            Ok(item)
        } else if self.0.tx_open.load(Ordering::Acquire) {
            Err(std::sync::mpsc::TryRecvError::Empty)
        } else {
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        }
    }

    #[cfg(test)]
    fn recv_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Accepted, std::sync::mpsc::RecvTimeoutError> {
        let start = Instant::now();
        let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = s.items.pop_front() {
                self.0.pending.fetch_sub(1, Ordering::Relaxed);
                return Ok(item);
            }
            if !self.0.tx_open.load(Ordering::Acquire) {
                return Err(std::sync::mpsc::RecvTimeoutError::Disconnected);
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(std::sync::mpsc::RecvTimeoutError::Timeout);
            }
            s.waiting = true;
            let (guard, _) = self
                .0
                .wake
                .wait_timeout(s, remaining)
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
            s.waiting = false;
        }
    }

    fn try_iter(&self) -> impl Iterator<Item = Accepted> + '_ {
        std::iter::from_fn(|| self.try_recv().ok())
    }
}

impl Drop for RetireRx {
    fn drop(&mut self) {
        let leftover = {
            let mut s = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            s.rx_open = false;
            self.0.pending.store(0, Ordering::Release);
            std::mem::take(&mut s.items)
        };
        drop(leftover);
    }
}

#[derive(Debug)]
pub(super) struct Progress {
    wake: Waker,
    in_poll: Arc<AtomicBool>,
    sender: RetireTx,
    logical: Arc<AtomicUsize>,
    credits: credits::Credits,
    count: Arc<AtomicUsize>,
    quarantine: Arc<Quarantine>,
}

impl Progress {
    fn new() -> io::Result<Self> {
        let (wake, reader) = wake_pair()?;
        let in_poll = Arc::new(AtomicBool::new(false));
        let poll_flag = in_poll.clone();
        let (sender, receiver) = retire_channel();
        let worker = std::thread::Builder::new()
            .name("g31-retire".into())
            .spawn(move || {
                let _own = crate::threads::DriverThread::new();
                retire(reader, receiver, poll_flag)
            })?
            .thread()
            .id();
        Ok(Self {
            wake,
            in_poll,
            sender,
            logical: Arc::new(AtomicUsize::new(0)),
            credits: credits::Credits::new(worker),
            count: Arc::new(AtomicUsize::new(0)),
            quarantine: Arc::new(Quarantine(Mutex::new(Vec::with_capacity(MAX_PENDING)))),
        })
    }

    fn enqueue(&self, pending: Pending) -> io::Result<()> {
        let Some(pending) = own::keep(pending) else {
            return Ok(());
        };
        self.send_inner(
            Accepted {
                job: Some(pending),
                stream: None,
                quarantine: self.quarantine.clone(),
            },
            true,
        )
    }

    fn enqueue_quiet(&self, pending: Pending) -> io::Result<()> {
        let Some(pending) = own::keep(pending) else {
            return Ok(());
        };
        self.send_inner(
            Accepted {
                job: Some(pending),
                stream: None,
                quarantine: self.quarantine.clone(),
            },
            false,
        )
    }

    pub(super) fn wake(&self) {
        if self.in_poll.swap(false, Ordering::SeqCst) {
            self.wake.wake();
        }
    }

    fn send(&self, accepted: Accepted) -> io::Result<()> {
        self.send_inner(accepted, true)
    }

    fn send_inner(&self, accepted: Accepted, wake_if_polling: bool) -> io::Result<()> {
        self.sender
            .send(accepted)
            .map_err(|_| io::Error::other("GPU completion service stopped"))?;
        // Only issue a wake syscall when the observer is parked in poll().
        // SeqCst pairs with retire's store(true)+try_recv to prevent lost wakes.
        // Back-to-back graphics pairs pass `wake_if_polling = false`: when
        // `jobs` is empty `retire` wakes from `receiver.recv()` directly; when
        // `jobs` is non-empty `retire` wakes when the earlier sync_file signals
        // (or on `Fence::wait` -> `wake_retire()`).
        if wake_if_polling && self.in_poll.swap(false, Ordering::SeqCst) {
            self.wake.wake();
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: valid writable timespec pointer.
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[cfg(target_os = "linux")]
const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;

/// Pin the low-frequency `g31-retire` thread to CPU 0 (the Panfrost IRQ core
/// on RK3326) when the process starts with >= 4 allowed CPUs including CPU 0,
/// strictly respecting any narrower `taskset` mask. Keeps `g31-retire` off the
/// non-IRQ worker/GL cores while improving cache locality with GPU IRQ signals.
#[cfg(target_os = "linux")]
fn pin_retire_to_irq_cpu() {
    // SAFETY: standard Linux sched_getaffinity/sched_setaffinity on stack cpu_set_t.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask) != 0 {
            return;
        }
        if !libc::CPU_ISSET(0, &mask) {
            return;
        }
        let mut count = 0usize;
        for cpu in 0..libc::CPU_SETSIZE as usize {
            if libc::CPU_ISSET(cpu, &mask) {
                count += 1;
            }
        }
        if count < 4 {
            return;
        }
        let mut irq_only: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut irq_only);
        libc::CPU_SET(0, &mut irq_only);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &irq_only);
    }
}

#[cfg(target_os = "linux")]
fn retire(mut wake: WakeReader, receiver: RetireRx, in_poll: Arc<AtomicBool>) {
    pin_retire_to_irq_cpu();
    // SAFETY: epoll_create1(EPOLL_CLOEXEC) returns a valid fd or -1.
    let ep_raw = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
    if ep_raw < 0 {
        retire_poll(wake, receiver, in_poll);
        return;
    }
    // SAFETY: ep_raw >= 0 is a newly created epoll descriptor.
    let epfd = unsafe { OwnedFd::from_raw_fd(ep_raw) };
    let mut wake_ev = libc::epoll_event {
        events: libc::EPOLLIN as u32,
        u64: 0,
    };
    // SAFETY: epfd and wake.raw_fd() are valid live descriptors.
    if unsafe {
        libc::epoll_ctl(
            epfd.as_raw_fd(),
            libc::EPOLL_CTL_ADD,
            wake.raw_fd(),
            &mut wake_ev,
        )
    } < 0
    {
        retire_poll(wake, receiver, in_poll);
        return;
    }

    struct Slot {
        accepted: Accepted,
        order: u64,
        registered: bool,
        in_dep_wait: bool,
    }

    let mut slots: Vec<Option<Slot>> = Vec::with_capacity(2 * MAX_PENDING);
    let mut free: Vec<usize> = Vec::with_capacity(2 * MAX_PENDING);
    let mut check: Vec<usize> = Vec::with_capacity(2 * MAX_PENDING);
    let mut dep_waiters: Vec<usize> = Vec::with_capacity(MAX_PENDING);
    let mut events = [libc::epoll_event { events: 0, u64: 0 }; 64];
    let mut live_count = 0usize;
    let mut streams_count = 0usize;
    let mut next_order = 0u64;
    let mut fast_retire_count = 0u32;
    let mut timeout_streak = 0u32;
    let mut slow_gpu = false;

    let ep_add = |epfd: &OwnedFd, fd: std::os::fd::RawFd, idx: usize| -> bool {
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLONESHOT) as u32,
            u64: (idx + 1) as u64,
        };
        // SAFETY: epfd and fd are valid; ev is initialized on stack.
        unsafe { libc::epoll_ctl(epfd.as_raw_fd(), libc::EPOLL_CTL_ADD, fd, &mut ev) == 0 }
    };

    let ep_rearm = |epfd: &OwnedFd, fd: std::os::fd::RawFd, idx: usize| -> bool {
        let mut ev = libc::epoll_event {
            events: (libc::EPOLLIN | libc::EPOLLONESHOT) as u32,
            u64: (idx + 1) as u64,
        };
        // SAFETY: epfd and fd are valid; ev is initialized on stack.
        unsafe { libc::epoll_ctl(epfd.as_raw_fd(), libc::EPOLL_CTL_MOD, fd, &mut ev) == 0 }
    };

    let insert = |mut accepted: Accepted,
                  slots: &mut Vec<Option<Slot>>,
                  free: &mut Vec<usize>,
                  check: &mut Vec<usize>,
                  live_count: &mut usize,
                  streams_count: &mut usize,
                  next_order: &mut u64,
                  epfd: &OwnedFd| {
        let idx = if let Some(i) = free.pop() {
            i
        } else {
            let i = slots.len();
            slots.push(None);
            i
        };
        let order = *next_order;
        *next_order = order.wrapping_add(1);
        *live_count += 1;
        if accepted.stream.is_some() {
            *streams_count += 1;
            slots[idx] = Some(Slot {
                accepted,
                order,
                registered: false,
                in_dep_wait: false,
            });
            check.push(idx);
            return;
        }
        let mut registered = false;
        let mut needs_check = true;
        if let Some(job) = accepted.job.as_mut()
            && job.observed == Status::Active
            && !job.fence.0.render.lost.load(Ordering::Acquire)
            && !(job.buffers.is_empty() && Arc::strong_count(&job.fence.0) == 1)
        {
            if let Some(fd) = job.file.as_ref() {
                if ep_add(epfd, fd.as_raw_fd(), idx) {
                    registered = true;
                    needs_check = false;
                }
            } else if !job.fence.0.deferred.load(Ordering::Acquire) {
                // Defer sync_file export until DRM_IOCTL_SYNCOBJ_WAIT reports
                // completion, skipping per-job epoll_ctl ADD/teardown while
                // still reading SYNC_IOC_FILE_INFO before releasing storage.
                needs_check = false;
            }
        }
        slots[idx] = Some(Slot {
            accepted,
            order,
            registered,
            in_dep_wait: false,
        });
        if needs_check {
            check.push(idx);
        }
    };

    loop {
        if live_count == 0 {
            let Ok(first) = receiver.recv() else { return };
            insert(
                first,
                &mut slots,
                &mut free,
                &mut check,
                &mut live_count,
                &mut streams_count,
                &mut next_order,
                &epfd,
            );
        }
        for job in receiver.try_iter() {
            insert(
                job,
                &mut slots,
                &mut free,
                &mut check,
                &mut live_count,
                &mut streams_count,
                &mut next_order,
                &epfd,
            );
        }
        while !check.is_empty() {
            let mut any_done = false;
            let mut cursor = 0usize;
            while cursor < check.len() {
                let idx = check[cursor];
                cursor += 1;
                let Some(slot) = slots[idx].as_mut() else {
                    continue;
                };
                let is_stream = slot.accepted.stream.is_some();
                if slot.accepted.advance() {
                    if is_stream {
                        streams_count -= 1;
                    }
                    slots[idx] = None;
                    free.push(idx);
                    live_count -= 1;
                    any_done = true;
                } else if let Some(job) = slot.accepted.job.as_ref() {
                    if job.observed == Status::Active {
                        if let Some(fd) = job.file.as_ref() {
                            if !slot.registered {
                                slot.registered = ep_add(&epfd, fd.as_raw_fd(), idx);
                            } else {
                                let _ = ep_rearm(&epfd, fd.as_raw_fd(), idx);
                            }
                        }
                    } else if !slot.in_dep_wait {
                        slot.in_dep_wait = true;
                        dep_waiters.push(idx);
                    }
                }
            }
            check.clear();
            if any_done && !dep_waiters.is_empty() {
                for idx in dep_waiters.drain(..) {
                    if let Some(slot) = slots[idx].as_mut() {
                        slot.in_dep_wait = false;
                        check.push(idx);
                    }
                }
            }
        }
        if live_count == 0 {
            continue;
        }
        // Fast path: when all active jobs are unexported local syncobjs on one
        // render file and no streams are active, wait directly with
        // DRM_IOCTL_SYNCOBJ_WAIT. When >= 3 jobs are queued and no caller is
        // blocked in Fence::wait(), wait on the 3rd-oldest handle (up to 1 ms)
        // and retire the batch with one WAIT_ALL(timeout=0) check, slashing
        // per-pass wakeups and ioctl/lock churn.
        if streams_count == 0 {
            let mut wait_items = [(0u64, 0u32, 0usize); 64];
            let mut wait_count = 0usize;
            let mut render_fd: Option<&Arc<Render>> = None;
            let mut can_sync_wait = true;
            let mut any_audit = false;
            for (idx, slot) in slots.iter().enumerate() {
                let Some(s) = slot else { continue };
                let Some(job) = s.accepted.job.as_ref() else {
                    can_sync_wait = false;
                    break;
                };
                if job.observed != Status::Active {
                    continue;
                }
                if job.file.is_some()
                    || job.fence.0.deferred.load(Ordering::Acquire)
                    || job.fence.0.render.lost.load(Ordering::Acquire)
                    || (job.buffers.is_empty() && Arc::strong_count(&job.fence.0) == 1)
                    || wait_count >= wait_items.len()
                {
                    can_sync_wait = false;
                    break;
                }
                if let Some(r) = render_fd {
                    if !Arc::ptr_eq(r, &job.fence.0.render) {
                        can_sync_wait = false;
                        break;
                    }
                } else {
                    render_fd = Some(&job.fence.0.render);
                }
                if job.fence.0.audit_requested.load(Ordering::Acquire) {
                    any_audit = true;
                }
                wait_items[wait_count] = (s.order, job.fence.0.handle, idx);
                wait_count += 1;
            }
            if can_sync_wait && let Some(render) = render_fd {
                let caller_waiting = any_audit || render.waiters.load(Ordering::Acquire) > 0;
                // Only batch retire waits on deep `MAX_CHAINED_INFLIGHT` queues
                // (`>= 6` live passes like `fbo_feedback_atlas` / `fbo_multipass_chain`).
                // Entering `batch_mode` at `wait_count == 3..5` stalls `MAX_INFLIGHT = 4`
                // single-pass loops (`geom_3d`, `tex_bw`, `cf_ternary_select`, `alu_bitwise_pack`,
                // `cf_branch_div`) behind the 1 ms `ETIME` timeout while waiting on `wait_items[2]`
                // even after `wait_items[0]` has already finished.
                let batch_mode = wait_count >= 6
                    && !slow_gpu
                    && !caller_waiting
                    && !cfg!(any(test, debug_assertions))
                    && !render.lost.load(Ordering::Acquire);
                let mut signaled = [0usize; 64];
                let mut signaled_len = 0usize;
                let mut wait_elapsed_ns = 0u64;
                let mut fallback_all = false;
                let mut check_lost = false;
                if batch_mode {
                    wait_items[..wait_count].sort_unstable_by_key(|&(ord, _, _)| ord);
                    let target_pos = 4;
                    let target_handle = wait_items[target_pos].1;
                    let target_idx = wait_items[target_pos].2;
                    let wait_start = monotonic_ns();
                    let deadline = wait_start.saturating_add(1_000_000) as i64;
                    let mut req = drm::SyncWait {
                        handles: (&target_handle as *const u32) as u64,
                        timeout_ns: deadline,
                        count: 1,
                        flags: 0,
                        ..Default::default()
                    };
                    match drm::SYNC_WAIT.call(&render.fd, &mut req) {
                        Ok(()) => {
                            wait_elapsed_ns = monotonic_ns().saturating_sub(wait_start);
                            signaled[signaled_len] = target_idx;
                            signaled_len += 1;
                            let mut older = [0u32; 5];
                            for (dst, item) in older[..target_pos]
                                .iter_mut()
                                .zip(&wait_items[..target_pos])
                            {
                                *dst = item.1;
                            }
                            let mut all_req = drm::SyncWait {
                                handles: older.as_ptr() as u64,
                                timeout_ns: 0,
                                count: target_pos as u32,
                                flags: DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                ..Default::default()
                            };
                            if drm::SYNC_WAIT.call(&render.fd, &mut all_req).is_ok() {
                                for item in &wait_items[..target_pos] {
                                    signaled[signaled_len] = item.2;
                                    signaled_len += 1;
                                }
                            } else {
                                // Out-of-order completion: non-blocking drain of any other ready handles.
                                let mut rem_h = [0u32; 64];
                                let mut rem_i = [0usize; 64];
                                let mut rem_n = 0usize;
                                for &(_, h, i) in &wait_items[..wait_count] {
                                    if i != target_idx {
                                        rem_h[rem_n] = h;
                                        rem_i[rem_n] = i;
                                        rem_n += 1;
                                    }
                                }
                                while rem_n > 0 {
                                    let mut poll_req = drm::SyncWait {
                                        handles: rem_h.as_ptr() as u64,
                                        timeout_ns: 0,
                                        count: rem_n as u32,
                                        flags: 0,
                                        ..Default::default()
                                    };
                                    if drm::SYNC_WAIT.call(&render.fd, &mut poll_req).is_ok() {
                                        let p = poll_req.first_signaled as usize;
                                        if p < rem_n {
                                            signaled[signaled_len] = rem_i[p];
                                            signaled_len += 1;
                                            rem_n -= 1;
                                            rem_h.swap(p, rem_n);
                                            rem_i.swap(p, rem_n);
                                            continue;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        Err(e)
                            if e.raw_os_error() == Some(libc::ETIME)
                                || e.kind() == io::ErrorKind::Interrupted =>
                        {
                            wait_elapsed_ns = monotonic_ns().saturating_sub(wait_start);
                            let mut rem_h = [0u32; 64];
                            let mut rem_i = [0usize; 64];
                            let mut rem_n = wait_count;
                            for k in 0..wait_count {
                                rem_h[k] = wait_items[k].1;
                                rem_i[k] = wait_items[k].2;
                            }
                            while rem_n > 0 {
                                let mut poll_req = drm::SyncWait {
                                    handles: rem_h.as_ptr() as u64,
                                    timeout_ns: 0,
                                    count: rem_n as u32,
                                    flags: 0,
                                    ..Default::default()
                                };
                                if drm::SYNC_WAIT.call(&render.fd, &mut poll_req).is_ok() {
                                    let p = poll_req.first_signaled as usize;
                                    if p < rem_n {
                                        signaled[signaled_len] = rem_i[p];
                                        signaled_len += 1;
                                        rem_n -= 1;
                                        rem_h.swap(p, rem_n);
                                        rem_i.swap(p, rem_n);
                                        continue;
                                    }
                                }
                                break;
                            }
                            if signaled_len == 0 {
                                timeout_streak = timeout_streak.saturating_add(1);
                                if timeout_streak >= 3 {
                                    slow_gpu = true;
                                }
                                check_lost = true;
                            }
                        }
                        Err(_) => {
                            fallback_all = true;
                        }
                    }
                } else {
                    let mut wait_handles = [0u32; 64];
                    let mut wait_idxs = [0usize; 64];
                    for k in 0..wait_count {
                        wait_handles[k] = wait_items[k].1;
                        wait_idxs[k] = wait_items[k].2;
                    }
                    let wait_start = monotonic_ns();
                    let timeout_ns = if slow_gpu && !caller_waiting {
                        10_000_000
                    } else {
                        2_000_000
                    };
                    let deadline = wait_start.saturating_add(timeout_ns) as i64;
                    let mut req = drm::SyncWait {
                        handles: wait_handles.as_ptr() as u64,
                        timeout_ns: deadline,
                        count: wait_count as u32,
                        flags: 0,
                        ..Default::default()
                    };
                    match drm::SYNC_WAIT.call(&render.fd, &mut req) {
                        Ok(()) => {
                            wait_elapsed_ns = monotonic_ns().saturating_sub(wait_start);
                            let pos = req.first_signaled as usize;
                            if pos < wait_count {
                                let first_idx = wait_idxs[pos];
                                let mut rem = wait_count - 1;
                                wait_handles.swap(pos, rem);
                                wait_idxs.swap(pos, rem);
                                signaled[signaled_len] = first_idx;
                                signaled_len += 1;
                                // Drain any other already-signaled handles without blocking.
                                while rem > 0 {
                                    let mut poll_req = drm::SyncWait {
                                        handles: wait_handles.as_ptr() as u64,
                                        timeout_ns: 0,
                                        count: rem as u32,
                                        flags: 0,
                                        ..Default::default()
                                    };
                                    if drm::SYNC_WAIT.call(&render.fd, &mut poll_req).is_ok() {
                                        let p = poll_req.first_signaled as usize;
                                        if p < rem {
                                            signaled[signaled_len] = wait_idxs[p];
                                            signaled_len += 1;
                                            rem -= 1;
                                            wait_handles.swap(p, rem);
                                            wait_idxs.swap(p, rem);
                                            continue;
                                        }
                                    }
                                    break;
                                }
                            } else {
                                fallback_all = true;
                            }
                        }
                        Err(e)
                            if e.raw_os_error() == Some(libc::ETIME)
                                || e.kind() == io::ErrorKind::Interrupted =>
                        {
                            check_lost = true;
                        }
                        Err(_) => {
                            fallback_all = true;
                        }
                    }
                }
                if signaled_len > 0 {
                    timeout_streak = 0;
                    if wait_elapsed_ns < 500_000 {
                        slow_gpu = false;
                    }
                }
                let fast_window = !cfg!(any(test, debug_assertions))
                    && wait_elapsed_ns < if slow_gpu { 200_000_000 } else { 20_000_000 }
                    && !render.lost.load(Ordering::Acquire);
                if signaled_len > 0 {
                    for &slot_idx in &signaled[..signaled_len] {
                        if fast_window
                            && (fast_retire_count & 31) != 31
                            && let Some(job) = slots[slot_idx]
                                .as_mut()
                                .and_then(|s| s.accepted.job.as_mut())
                            && job.fast_retire
                            && job.observed == Status::Active
                            && job.trace.is_none()
                            && job.leases.check.is_none()
                            && !job.fence.0.audit_requested.load(Ordering::Acquire)
                        {
                            job.observed = Status::Success;
                        }
                        fast_retire_count = fast_retire_count.wrapping_add(1);
                        check.push(slot_idx);
                    }
                } else if fallback_all {
                    for &(_, _, idx) in &wait_items[..wait_count] {
                        check.push(idx);
                    }
                } else if check_lost {
                    for &(_, _, idx) in &wait_items[..wait_count] {
                        if let Some(j) = slots[idx].as_ref().and_then(|s| s.accepted.job.as_ref())
                            && (j.fence.0.render.lost.load(Ordering::Acquire)
                                || (j.buffers.is_empty() && Arc::strong_count(&j.fence.0) == 1))
                        {
                            check.push(idx);
                        }
                    }
                }
                continue;
            }
        }
        // Mixed/fallback state (e.g. imported sync_file or stream alongside
        // local jobs): export any deferred unexported jobs for epoll_wait.
        for (idx, slot) in slots.iter_mut().enumerate() {
            if let Some(s) = slot
                && !s.registered
                && let Some(job) = s.accepted.job.as_mut()
                && job.observed == Status::Active
                && job.file.is_none()
                && job.export_attempts < 3
            {
                job.file = Fence::export(&job.fence).ok();
                job.export_attempts += 1;
                if let Some(fd) = job.file.as_ref() {
                    s.registered = ep_add(&epfd, fd.as_raw_fd(), idx);
                }
                if !s.registered {
                    check.push(idx);
                }
            }
        }
        if !check.is_empty() {
            continue;
        }
        let mut ms = 50i32;
        if streams_count > 0 {
            for slot in slots.iter().flatten() {
                if let Some(stream) = slot.accepted.stream.as_deref() {
                    ms = stream.poll_ms(ms);
                }
            }
        }
        if slots.iter().flatten().any(|s| {
            s.accepted
                .job
                .as_ref()
                .is_some_and(|j| j.observed == Status::Active && j.file.is_none())
        }) {
            ms = ms.min(2);
        }
        in_poll.store(true, Ordering::SeqCst);
        let mut arrived = false;
        while let Ok(job) = receiver.try_recv() {
            insert(
                job,
                &mut slots,
                &mut free,
                &mut check,
                &mut live_count,
                &mut streams_count,
                &mut next_order,
                &epfd,
            );
            arrived = true;
        }
        if arrived {
            in_poll.store(false, Ordering::Release);
            continue;
        }
        // SAFETY: epfd is valid and events is a writable stack slice.
        let ready = unsafe {
            libc::epoll_wait(
                epfd.as_raw_fd(),
                events.as_mut_ptr(),
                events.len() as i32,
                ms,
            )
        };
        in_poll.store(false, Ordering::Release);
        if ready > 0 {
            let mut woke = false;
            for ev in &events[..ready as usize] {
                if ev.u64 == 0 {
                    wake.drain();
                    woke = true;
                } else {
                    let idx = (ev.u64 - 1) as usize;
                    if idx < slots.len() && slots[idx].is_some() {
                        check.push(idx);
                    }
                }
            }
            if woke {
                for (idx, slot) in slots.iter().enumerate() {
                    if let Some(s) = slot
                        && (s.accepted.stream.is_some()
                            || s.accepted.job.as_ref().is_some_and(|j| {
                                j.file.is_none()
                                    || j.fence.0.render.lost.load(Ordering::Acquire)
                                    || (j.buffers.is_empty() && Arc::strong_count(&j.fence.0) == 1)
                            }))
                    {
                        check.push(idx);
                    }
                }
            }
        } else if ready == 0 {
            for (idx, slot) in slots.iter().enumerate() {
                if let Some(s) = slot
                    && (s.accepted.stream.is_some()
                        || !s.registered
                        || s.accepted.job.as_ref().is_some_and(|j| {
                            j.file.is_none()
                                || j.observed != Status::Active
                                || j.fence.0.render.lost.load(Ordering::Acquire)
                                || (j.buffers.is_empty() && Arc::strong_count(&j.fence.0) == 1)
                        }))
                {
                    check.push(idx);
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn retire(wake: WakeReader, receiver: RetireRx, in_poll: Arc<AtomicBool>) {
    retire_poll(wake, receiver, in_poll);
}

fn retire_poll(mut wake: WakeReader, receiver: RetireRx, in_poll: Arc<AtomicBool>) {
    let mut jobs: Vec<(Accepted, bool)> = Vec::with_capacity(2 * MAX_PENDING);
    let mut fds = Vec::with_capacity(MAX_PENDING + 1);
    let mut fd_jobs: Vec<usize> = Vec::with_capacity(MAX_PENDING);
    loop {
        if jobs.is_empty() {
            let Ok(first) = receiver.recv() else { return };
            jobs.push((first, true));
        }
        for job in receiver.try_iter() {
            jobs.push((job, true));
        }
        // Only issue sync_file ioctls for newly arrived jobs or fds signaled by
        // poll(). Revisit children whose predecessor finished in the same pass
        // (they have `observed != Status::Active` so `should_check(false)` is true).
        loop {
            let pending = jobs.len();
            jobs.retain_mut(|(job, fd_ready)| {
                let check = job.should_check(*fd_ready);
                *fd_ready = false;
                if !check {
                    return true;
                }
                !job.advance()
            });
            if jobs.is_empty() || jobs.len() == pending {
                break;
            }
        }
        if jobs.is_empty() {
            continue;
        }
        let poll = |fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        fds.clear();
        fd_jobs.clear();
        fds.push(poll(wake.raw_fd()));
        for (idx, (owner, _)) in jobs.iter().enumerate() {
            if let Some(job) = owner.job.as_ref()
                && let Some(fd) = &job.file
            {
                fds.push(poll(fd.as_raw_fd()));
                fd_jobs.push(idx);
            }
        }
        let ms = if jobs
            .iter()
            .filter_map(|(owner, _)| owner.job.as_ref())
            .any(|j| j.observed == Status::Active && j.file.is_none())
        {
            2
        } else {
            50
        };
        let ms = jobs
            .iter()
            .filter_map(|(job, _)| job.stream.as_deref())
            .fold(ms, |limit, stream| stream.poll_ms(limit));
        in_poll.store(true, Ordering::SeqCst);
        let mut arrived = false;
        while let Ok(job) = receiver.try_recv() {
            jobs.push((job, true));
            arrived = true;
        }
        if arrived {
            in_poll.store(false, Ordering::Release);
            continue;
        }
        // SAFETY: poll receives a contiguous array of live, borrowed fds.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, ms) };
        in_poll.store(false, Ordering::Release);
        if ready > 0 {
            if fds[0].revents != 0 {
                wake.drain();
            }
            for (pfd, &job_idx) in fds[1..].iter().zip(&fd_jobs) {
                if pfd.revents != 0 {
                    jobs[job_idx].1 = true;
                }
            }
        } else if ready == 0 {
            for (_, fd_ready) in &mut jobs {
                *fd_ready = true;
            }
        }
    }
}

impl Buffer {
    pub fn mapping(&self) -> Mapping {
        Mapping {
            file: self.file_id(),
            handle: self.handle(),
            generation: self.generation(),
            gpu_va: self.gpu_va(),
            size: self.size(),
            reservation: self.reservation_id(),
            bda: false,
        }
    }
}

pub(crate) fn validate(chain: &CheckedChain<'_>, file: u64, buffers: &[Mapping]) -> io::Result<()> {
    if chain.file() != file || buffers.is_empty() || buffers.len() != chain.handles().len() {
        return Err(invalid("incomplete or foreign G31 chain"));
    }
    // BDA participation is a logical choice. The backing allocation
    // and its synchronization domain must match every live pin.
    for (i, (m, reservation)) in buffers.iter().zip(chain.reservations()).enumerate() {
        if m.file != file
            || reservation != m.reservation
            || chain.handles()[i] != m.handle
            || chain.generations()[i] != m.generation
            || chain.gpu_vas()[i] != m.gpu_va
            || chain.sizes()[i] != m.size
        {
            return Err(invalid("stale or incomplete G31 chain"));
        }
    }
    Ok(())
}

pub(super) type CompletionCheck = Box<dyn FnOnce() -> io::Result<()> + Send>;

impl Render {
    pub(super) fn wake_retire(&self) {
        if let Ok(guard) = self.progress.try_lock()
            && let Some(service) = guard.as_ref()
        {
            service.wake();
        }
    }

    /// Nobody can submit a new tiler heap as long as the result lives.
    pub(super) fn pass_gate(&self) -> RwLockReadGuard<'_, ()> {
        if let Ok(open) = self.heap_fault_gate.try_read() {
            return open;
        }
        // Who has closed the gate waits for all jobs, also for those that this thread keeps.
        OwnJobs::leave();
        let open = self.heap_fault_gate.read();
        open.unwrap_or_else(|e| e.into_inner())
    }

    /// Nobody else can submit anything as long as the result lives.
    fn close_gate(&self) -> RwLockWriteGuard<'_, ()> {
        if let Ok(closed) = self.heap_fault_gate.try_write() {
            return closed;
        }
        OwnJobs::leave();
        let closed = self.heap_fault_gate.write();
        closed.unwrap_or_else(|e| e.into_inner())
    }
}

impl Device {
    /// The service for a new job. What waits for company goes to the kernel first.
    fn progress(&self) -> io::Result<Arc<Progress>> {
        self.submit_chain()?;
        self.service()
    }

    fn service(&self) -> io::Result<Arc<Progress>> {
        let mut guard = self.0.progress.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(service) = guard.as_ref() {
            return Ok(service.clone());
        }
        let service = Arc::new(Progress::new()?);
        *guard = Some(service.clone());
        Ok(service)
    }

    pub fn is_lost(&self) -> bool {
        self.0.lost.load(Ordering::Acquire)
    }

    /// Import a copy of an external binary sync_file, or an already signaled
    /// payload (the API-level -1 sentinel). The caller retains fd ownership.
    pub fn import_fence(&self, fd: Option<BorrowedFd<'_>>) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let Some(fd) = fd else {
            return Fence::create(self, true);
        };
        let progress = self.progress()?;
        let permit = progress.take()?;
        let fence = Fence::create(self, false)?;
        let mut arg = drm::SyncHandle {
            handle: fence.0.handle,
            flags: SYNC_FILE,
            fd: fd.as_raw_fd(),
            ..Default::default()
        };
        drm::SYNC_IMPORT.call(&self.0.fd, &mut arg)?;
        progress.enqueue(Pending {
            _permit: permit,
            trace: None,
            fence: fence.clone(),
            deps: vec![],
            buffers: vec![],
            leases: Leases::default(),
            file: Some(fd.try_clone_to_owned()?),
            vt_sync: None,
            observed: Status::Active,
            export_attempts: 0,
            fast_retire: false,
        })?;
        Ok(fence)
    }

    /// The checked address graph and retained BOs must describe the same
    /// immutable descriptor image. Every submission gets an independent
    /// binary sync object, regardless of the number of input dependencies.
    pub fn submit(
        &self,
        chain: &CheckedChain<'_>,
        bos: &[&Buffer],
        inputs: &[&Fence],
        stage: Stage,
    ) -> io::Result<Fence> {
        self.submit_inner(chain, bos, inputs, stage, ImageUse::None)
    }

    pub(super) fn submit_transfer(
        &self,
        chain: &CheckedChain<'_>,
        job: &Buffer,
        code: &Buffer,
        dst: &Buffer,
        src: Option<&Buffer>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        // The same BO can be both source and destination for a disjoint
        // copy. Its exclusive lease and its handle must appear only once.
        let bos = [job, code, dst, src.unwrap_or(dst)];
        self.submit_inner(
            chain,
            &bos[..3 + usize::from(src.is_some())],
            inputs,
            Stage::VertexTiler,
            ImageUse::Transfer(dst, src),
        )
    }

    /// Unchecked fast path for release JS1 buffer transfers: skips `AddressSpace`
    /// graph verification, uses stack arrays for handles/locks and pooled `Vec`s,
    /// and avoids saturating the graphics `SlotGate` with tiny memcpy jobs.
    pub(super) fn submit_transfer_fast(
        &self,
        jc: u64,
        job: &Buffer,
        code: &Buffer,
        dst: &Buffer,
        src: Option<&Buffer>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let mut in_syncs = [0u32; 8];
        let mut in_count = 0usize;
        let mut deps = if inputs.is_empty() {
            Vec::new()
        } else {
            take_fence_vec(inputs.len())
        };
        for &f in inputs {
            if f.0.render.id != self.id() {
                return Err(invalid("foreign syncobj"));
            }
            f.require_attached()?;
            let status = f.status();
            if status != Status::Active {
                status.result()?;
            } else if !in_syncs[..in_count].contains(&f.0.handle) {
                if in_count >= in_syncs.len() {
                    f.wait(TIMEOUT)?;
                    continue;
                }
                in_syncs[in_count] = f.0.handle;
                in_count += 1;
                deps.push(f.clone());
            }
        }
        let mut buffers = take_buffer_vec(4);
        buffers.push(job.clone());
        buffers.push(code.clone());
        buffers.push(dst.clone());
        if let Some(s) = src {
            buffers.push(s.clone());
        }
        // Small insertion sort (3-4 BOs) for AB-BA lock order.
        for i in 1..buffers.len() {
            let mut j = i;
            while j > 0 && buffers[j - 1].handle() > buffers[j].handle() {
                buffers.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut handles = [0u32; 4];
        let bo_count = buffers.len();
        for (slot, bo) in handles.iter_mut().zip(&buffers) {
            *slot = bo.handle();
        }
        let progress = self.progress()?;
        let reservation = Reservation::plain(self, progress.take_waiting()?)?;
        let (mut pending, _) = reservation.pending(deps, buffers);
        let fence = pending.fence.clone();
        let mut req = drm::Submit {
            jc,
            in_syncs: if in_count > 0 {
                in_syncs.as_ptr() as u64
            } else {
                0
            },
            in_sync_count: in_count as u32,
            out_sync: fence.0.handle,
            bo_handles: handles.as_ptr() as u64,
            bo_handle_count: bo_count as u32,
            requirements: 0,
            ..Default::default()
        };
        let _fault_read = self.0.pass_gate();
        let mut locks: [Option<_>; 4] = std::array::from_fn(|_| None);
        for (slot, bo) in locks.iter_mut().zip(&pending.buffers) {
            if bo.is_heap() || bo.is_sealed() || bo.is_client_ordered() {
                continue;
            }
            *slot = Some(bo.lock()?);
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        pending.leases = ImageUse::Transfer(dst, src).reserve_after(inputs)?;
        pending.leases.tag(&fence);
        for bo in &pending.buffers {
            bo.mark_submitted();
        }
        memory::memory_barrier();
        if let Err(error) = issue(&self.0, &mut req) {
            std::mem::take(&mut pending.leases).release(true);
            return Err(error);
        }
        pending.leases.accepted();
        pending.fence.0.deferred.store(false, Ordering::Release);
        drop(locks);
        pending.file = None;
        pending.fast_retire = !cfg!(any(test, debug_assertions));
        progress.enqueue_quiet(pending)?;
        drop(_fault_read);
        Ok(fence)
    }

    /// Unchecked fast path for multi-BO chained JS1 compute batches (mip
    /// downsampling, batched buffer transfers and dispatches). Dedupes/sorts
    /// BO handles, skips `begin_image_write` for any BO already held in
    /// `owned_writes`, chains `image_read_after(inputs)` for distinct read-only
    /// sources, and submits everything in a single JS1 ioctl without touching
    /// `SlotGate`. The jobs also use `named`, such as vertices, and `kept`, which
    /// the kernel does not have to know: the jobs, their code.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_compute_batch_fast(
        &self,
        jc: u64,
        (named, mut kept): (&[&Buffer], Vec<Buffer>),
        writers: &[&Buffer],
        readers: Readers<'_>,
        owned_writes: &[crate::ImageWrite],
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let mut in_syncs = [0u32; 16];
        let mut in_count = 0usize;
        let mut deps = if inputs.is_empty() {
            Vec::new()
        } else {
            take_fence_vec(inputs.len())
        };
        for &f in inputs {
            if f.0.render.id != self.id() {
                return Err(invalid("foreign syncobj"));
            }
            f.require_attached()?;
            let status = f.status();
            if status != Status::Active {
                status.result()?;
            } else if !in_syncs[..in_count].contains(&f.0.handle) {
                if in_count >= in_syncs.len() {
                    f.wait(TIMEOUT)?;
                    continue;
                }
                in_syncs[in_count] = f.0.handle;
                in_count += 1;
                deps.push(f.clone());
            }
        }

        let count = named.len() + writers.len() + readers.images.len();
        let mut buffers = take_buffer_vec(count + kept.len());
        let mut push_unique = |bo: &Buffer| {
            if !buffers.iter().any(|b| b.handle() == bo.handle()) {
                buffers.push(bo.clone());
            }
        };
        for &buffer in named.iter().chain(writers).chain(readers.images) {
            push_unique(buffer);
        }
        buffers.sort_unstable_by_key(Buffer::handle);
        let bo_count = buffers.len();
        let mut stack_handles = [0u32; 16];
        let mut heap_handles: Vec<u32> = Vec::new();
        let handles_ptr = if bo_count <= stack_handles.len() {
            for (slot, bo) in stack_handles[..bo_count].iter_mut().zip(&buffers) {
                *slot = bo.handle();
            }
            stack_handles.as_ptr() as u64
        } else {
            heap_handles.extend(buffers.iter().map(Buffer::handle));
            heap_handles.as_ptr() as u64
        };
        buffers.append(&mut kept);

        let progress = self.progress()?;
        let reservation = Reservation::plain(self, progress.take_waiting()?)?;
        let (mut pending, _) = reservation.pending(deps, buffers);
        let fence = pending.fence.clone();
        let mut req = drm::Submit {
            jc,
            in_syncs: if in_count > 0 {
                in_syncs.as_ptr() as u64
            } else {
                0
            },
            in_sync_count: in_count as u32,
            out_sync: fence.0.handle,
            bo_handles: handles_ptr,
            bo_handle_count: bo_count
                .try_into()
                .map_err(|_| invalid("too many compute batch BOs"))?,
            requirements: 0,
            ..Default::default()
        };
        let _fault_read = self.0.pass_gate();
        let mut stack_locks: [Option<_>; 16] = std::array::from_fn(|_| None);
        let mut heap_locks = Vec::new();
        if pending.buffers.len() <= stack_locks.len() {
            for (slot, bo) in stack_locks.iter_mut().zip(&pending.buffers) {
                if bo.is_heap() || bo.is_sealed() || bo.is_client_ordered() {
                    continue;
                }
                *slot = Some(bo.lock()?);
            }
        } else {
            heap_locks.reserve(pending.buffers.len());
            for bo in &pending.buffers {
                if bo.is_heap() || bo.is_sealed() || bo.is_client_ordered() {
                    continue;
                }
                heap_locks.push(bo.lock()?);
            }
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }

        let mut leases = Leases::default();
        for &r in readers.images {
            if writers.iter().any(|w| w.shares_image(r)) || owned_writes.iter().any(|ow| ow.owns(r))
            {
                continue;
            }
            let read = r.image_read_after(inputs);
            match read.or_else(|e| match readers.beside_others {
                true => r.image_read_shared(),
                false => Err(e),
            }) {
                Ok(read) => leases._samples.0.push(read),
                Err(e) => {
                    leases.release(true);
                    return Err(e);
                }
            }
        }
        for &w in writers {
            if owned_writes.iter().any(|ow| ow.owns(w)) {
                // The next pass with tile checksums may run under this lease.
                w.invalidate_crc();
                continue;
            }
            match w.begin_image_write(None) {
                Ok(write) => leases.writes.push(write),
                Err(e) => {
                    leases.release(true);
                    return Err(e);
                }
            }
        }
        leases.tag(&fence);
        pending.leases = leases;
        for bo in &pending.buffers {
            bo.mark_submitted();
        }
        memory::memory_barrier();
        if let Err(error) = issue(&self.0, &mut req) {
            std::mem::take(&mut pending.leases).release(true);
            return Err(error);
        }
        pending.leases.accepted();
        pending.fence.0.deferred.store(false, Ordering::Release);
        drop((stack_locks, heap_locks));
        drop(heap_handles);
        pending.file = None;
        pending.fast_retire = !cfg!(any(test, debug_assertions));
        progress.enqueue_quiet(pending)?;
        drop(_fault_read);
        Ok(fence)
    }

    /// Fast paired JS1 (Vertex/Tiler) + JS0 (Fragment) graphics submission:
    /// submits JS1 and JS0 under one BO lock pass, uses a pooled internal
    /// syncobj for JS1 -> JS0 handoff, and retires both with a single sync_file
    /// export and one completion wakeup on JS0. An optional `fs_wait` fence
    /// serializes only JS0 (fragment writeback) after an earlier pass on the
    /// same target while allowing JS1 (vertex/tiler) to run immediately.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_graphics_pair(
        &self,
        vt_jc: u64,
        vt_handles: &[u32],
        fs_jc: u64,
        fs_handles: &[u32],
        buffers: Vec<Buffer>,
        samples: SampleReads,
        fs_wait: Option<&Fence>,
    ) -> io::Result<Fence> {
        let one;
        let waits: &[&Fence] = match fs_wait {
            Some(f) => {
                one = [f];
                &one
            }
            None => &[],
        };
        self.submit_graphics_pair_waits(
            vt_jc,
            vt_handles,
            fs_jc,
            fs_handles,
            buffers,
            samples,
            &[],
            waits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_graphics_pair_waits(
        &self,
        vt_jc: u64,
        vt_handles: &[u32],
        fs_jc: u64,
        fs_handles: &[u32],
        buffers: Vec<Buffer>,
        samples: SampleReads,
        vt_waits: &[&Fence],
        fs_waits: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_graphics_pair_waits_opt(
            vt_jc, vt_handles, fs_jc, fs_handles, buffers, samples, vt_waits, fs_waits, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_graphics_pair_waits_opt(
        &self,
        vt_jc: u64,
        vt_handles: &[u32],
        fs_jc: u64,
        fs_handles: &[u32],
        buffers: Vec<Buffer>,
        samples: SampleReads,
        vt_waits: &[&Fence],
        fs_waits: &[&Fence],
        defer_submitted_hook: bool,
    ) -> io::Result<Fence> {
        self.submit_chain()?;
        self.submit_pair(
            vt_jc,
            vt_handles,
            fs_jc,
            fs_handles,
            buffers,
            samples,
            vt_waits,
            fs_waits,
            defer_submitted_hook,
            None,
        )
    }

    /// The same for a small pass, which can wait for others.
    pub(super) fn submit_small_pass(
        &self,
        place: &chain::Place<'_>,
        [(vertex, vertex_buffers), (fragment, fragment_buffers)]: [(u64, &[u32]); 2],
        buffers: Vec<Buffer>,
        samples: SampleReads,
        [vertex_waits, fragment_waits]: [&[&Fence]; 2],
    ) -> io::Result<Fence> {
        let jobs = chain::Jobs {
            vertex,
            vertex_buffers: vertex_buffers.to_vec(),
            fragment,
            fragment_buffers: fragment_buffers.to_vec(),
            buffers,
            samples,
        };
        self.join_chain(place, jobs, vertex_waits, fragment_waits)
    }

    fn submit_jobs(
        &self,
        jobs: chain::Jobs,
        vertex_waits: &[&Fence],
        fragment_waits: &[&Fence],
        ready: Option<(Fence, Permit)>,
    ) -> io::Result<Fence> {
        self.submit_pair(
            jobs.vertex,
            &jobs.vertex_buffers,
            jobs.fragment,
            &jobs.fragment_buffers,
            jobs.buffers,
            jobs.samples,
            vertex_waits,
            fragment_waits,
            true,
            ready,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_pair(
        &self,
        vt_jc: u64,
        vt_handles: &[u32],
        fs_jc: u64,
        fs_handles: &[u32],
        buffers: Vec<Buffer>,
        samples: SampleReads,
        vt_waits: &[&Fence],
        fs_waits: &[&Fence],
        defer_submitted_hook: bool,
        ready: Option<(Fence, Permit)>,
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        // A pass that only clears has no vertices, and its only job waits for all.
        let alone = vt_jc == 0;
        let (vt_waits, more_waits) = match alone {
            true => (&[][..], vt_waits),
            false => (vt_waits, &[][..]),
        };
        // In release builds, when VT and FS share a BO (e.g. `geometry`),
        // Panfrost's `panfrost_attach_object_fences` +
        // `drm_sched_job_add_implicit_dependencies` strictly orders FS after
        // VT via `dma_resv`, eliminating per-pass `vt_sync` syncobj overhead.
        let shared = |first: &u32| fs_handles.contains(first);
        let implicit_vt_fs =
            alone || !cfg!(any(test, debug_assertions)) && vt_handles.first().is_some_and(shared);
        let fs_sync_start = usize::from(!implicit_vt_fs);
        let mut vt_in_syncs = [0u32; 9];
        let mut vt_in_count = 0usize;
        let mut fs_in_syncs = [0u32; 12];
        let mut fs_in_count = fs_sync_start;
        let max_deps = vt_waits.len() + fs_waits.len() + more_waits.len();
        let mut deps = if max_deps == 0 {
            Vec::new()
        } else {
            take_fence_vec(max_deps)
        };
        for &prev in vt_waits {
            if prev.0.render.id != self.id() {
                return Err(invalid("foreign syncobj"));
            }
            prev.require_attached()?;
            let status = prev.status();
            if status != Status::Active {
                status.result()?;
            } else if !vt_in_syncs[..vt_in_count].contains(&prev.0.handle) {
                if vt_in_count + 1 >= vt_in_syncs.len() {
                    prev.wait(TIMEOUT)?;
                    continue;
                }
                vt_in_syncs[vt_in_count] = prev.0.handle;
                vt_in_count += 1;
                deps.push(prev.clone());
            }
        }
        for &prev in fs_waits.iter().chain(more_waits) {
            if prev.0.render.id != self.id() {
                return Err(invalid("foreign syncobj"));
            }
            prev.require_attached()?;
            let status = prev.status();
            if status != Status::Active {
                status.result()?;
            } else {
                // Skip redundant explicit `fs_in_sync` when Panfrost's
                // implicit `dma_resv` on a shared non-VT BO in `fs_handles`
                // already orders this FS job after `prev`.
                let covered_by_resv = !cfg!(any(test, debug_assertions))
                    && prev
                        .0
                        .covered_handles
                        .iter()
                        .any(|&h| h != 0 && fs_handles.contains(&h));
                if covered_by_resv {
                    if !deps.iter().any(|d| d.0.id == prev.0.id) {
                        deps.push(prev.clone());
                    }
                } else if !fs_in_syncs[fs_sync_start..fs_in_count].contains(&prev.0.handle) {
                    if fs_in_count >= fs_in_syncs.len() {
                        prev.wait(TIMEOUT)?;
                        continue;
                    }
                    fs_in_syncs[fs_in_count] = prev.0.handle;
                    fs_in_count += 1;
                    deps.push(prev.clone());
                }
            }
        }
        let fs_in_count = fs_in_count as u32;
        let progress = self.service()?;
        let (ready, permit) = match ready {
            Some((fence, permit)) => (Some(fence), permit),
            None => (None, progress.take_waiting()?),
        };
        let vt_sync = if implicit_vt_fs {
            0
        } else {
            let h = acquire_syncobj(self)?;
            fs_in_syncs[0] = h;
            h
        };
        let mut covered_handles = [0u32; 8];
        let mut covered_len = 0usize;
        for &h in fs_handles {
            if h != 0 && !vt_handles.contains(&h) && covered_len < covered_handles.len() {
                covered_handles[covered_len] = h;
                covered_len += 1;
            }
        }
        let made = ready.map_or_else(|| Fence::create_covered(self, false, covered_handles), Ok);
        let fence = match made {
            Ok(f) => f,
            Err(e) => {
                release_syncobj(&self.0, vt_sync, true);
                return Err(e);
            }
        };
        let mut vt_req = drm::Submit {
            jc: vt_jc,
            in_syncs: 0,
            in_sync_count: 0,
            out_sync: vt_sync,
            bo_handles: vt_handles.as_ptr() as u64,
            bo_handle_count: vt_handles.len() as u32,
            requirements: 0,
            ..Default::default()
        };
        let mut fs_req = drm::Submit {
            jc: fs_jc,
            in_syncs: if fs_in_count > 0 {
                fs_in_syncs.as_ptr() as u64
            } else {
                0
            },
            in_sync_count: fs_in_count,
            out_sync: fence.0.handle,
            bo_handles: fs_handles.as_ptr() as u64,
            bo_handle_count: fs_handles.len() as u32,
            requirements: 1,
            ..Default::default()
        };
        let fresh_heap = buffers
            .iter()
            .find(|b| b.is_heap() && !b.is_heap_warm())
            .cloned();
        let (_fault_read, _fault_write) = if fresh_heap.is_some() {
            let w = self.0.close_gate();
            self.0.slot_gate.drain();
            (None, Some(w))
        } else {
            (Some(self.0.pass_gate()), None)
        };
        let mut stack_locks: [Option<_>; 16] = std::array::from_fn(|_| None);
        let mut heap_locks = Vec::new();
        if buffers.len() <= stack_locks.len() {
            for (slot, bo) in stack_locks.iter_mut().zip(&buffers) {
                if bo.is_heap() || bo.is_sealed() || bo.is_client_ordered() {
                    continue;
                }
                match bo.lock() {
                    Ok(g) => *slot = Some(g),
                    Err(e) => {
                        drop(stack_locks);
                        release_syncobj(&self.0, vt_sync, true);
                        return Err(e);
                    }
                }
            }
        } else {
            heap_locks
                .try_reserve_exact(buffers.len())
                .map_err(io::Error::other)?;
            for bo in &buffers {
                if bo.is_heap() || bo.is_sealed() || bo.is_client_ordered() {
                    continue;
                }
                match bo.lock() {
                    Ok(g) => heap_locks.push(g),
                    Err(e) => {
                        drop(heap_locks);
                        release_syncobj(&self.0, vt_sync, true);
                        return Err(e);
                    }
                }
            }
        }
        if self.is_lost() {
            drop((stack_locks, heap_locks));
            release_syncobj(&self.0, vt_sync, true);
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        for bo in &buffers {
            bo.mark_submitted();
        }
        memory::memory_barrier();
        let gate_dep = self.0.slot_gate.acquire_pair();
        let limits = gate_dep.as_ref().map(|f| f.0.handle);
        if let Some(handle) = limits.filter(|_| !alone)
            && !vt_in_syncs[..vt_in_count].contains(&handle)
        {
            vt_in_syncs[vt_in_count] = handle;
            vt_in_count += 1;
        }
        let used = fs_in_count as usize;
        if let Some(handle) = limits.filter(|_| alone)
            && !fs_in_syncs[..used].contains(&handle)
            && let Some(slot) = fs_in_syncs.get_mut(used)
        {
            *slot = handle;
            fs_req.in_syncs = fs_in_syncs.as_ptr() as u64;
            fs_req.in_sync_count = fs_in_count + 1;
        }
        if vt_in_count > 0 {
            vt_req.in_syncs = vt_in_syncs.as_ptr() as u64;
            vt_req.in_sync_count = vt_in_count as u32;
        }
        if !alone && let Err(e) = issue(&self.0, &mut vt_req) {
            self.0.slot_gate.abort(gate_dep);
            drop((stack_locks, heap_locks));
            release_syncobj(&self.0, vt_sync, true);
            return Err(e);
        }
        if let Err(e) = issue(&self.0, &mut fs_req) {
            self.0.slot_gate.abort(gate_dep.filter(|_| alone));
            drop((stack_locks, heap_locks));
            if alone {
                return Err(e);
            }
            // JS1 was accepted by the kernel; keep its BOs pinned until JS1 finishes.
            if vt_sync == 0 {
                if let Some(&geo) = vt_handles.first() {
                    let mut wait = drm::WaitBo {
                        handle: geo,
                        timeout_ns: 5_000_000_000,
                        ..Default::default()
                    };
                    let _ = drm::WAIT_BO.call(&self.0.fd, &mut wait);
                }
            } else if let Ok(id) = next_id() {
                let vt_fence = Fence(Arc::new(Signal {
                    id,
                    render: self.0.clone(),
                    handle: vt_sync,
                    covered_handles: [0; 8],
                    deferred: AtomicBool::new(false),
                    audit_requested: AtomicBool::new(false),
                    status_fast: AtomicU8::new(0),
                    state: Mutex::new(SignalState {
                        status: Status::Active,
                        on_complete: None,
                    }),
                    wake: Condvar::new(),
                }));
                let _ = progress.enqueue(Pending {
                    _permit: permit,
                    trace: None,
                    fence: vt_fence,
                    deps: Vec::new(),
                    buffers,
                    leases: Leases {
                        _samples: samples,
                        ..Leases::default()
                    },
                    file: None,
                    vt_sync: None,
                    observed: Status::Active,
                    export_attempts: 0,
                    fast_retire: false,
                });
            } else {
                release_syncobj(&self.0, vt_sync, false);
            }
            return Err(e);
        }
        self.0.slot_gate.finish(fence.clone());
        drop(gate_dep);
        drop((stack_locks, heap_locks));
        if !defer_submitted_hook {
            run_submitted_hook(&fence);
        }
        // Offload sync_file export (DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD) to the
        // g31-retire background thread; Pending::advance() exports it before polling.
        let file = None;
        let pending = Pending {
            _permit: permit,
            trace: None,
            fence: fence.clone(),
            deps,
            buffers,
            leases: Leases {
                _samples: samples,
                ..Leases::default()
            },
            file,
            vt_sync: (vt_sync != 0).then(|| RecycledSync {
                render: self.0.clone(),
                handle: vt_sync,
            }),
            observed: Status::Active,
            export_attempts: 0,
            fast_retire: !cfg!(any(test, debug_assertions)),
        };
        progress.enqueue_quiet(pending)?;
        if let Some(heap_bo) = fresh_heap {
            // Complete this brand-new `PANFROST_BO_HEAP`'s one-time 2 MiB MMU
            // page fault while holding `_fault_write` so concurrent submits,
            // CREATE_BO maps, and worker GEM_CLOSE unmaps cannot race with
            // `panfrost_mmu_map_fault_addr`.
            if fence.wait(Duration::from_secs(5)).is_ok() {
                heap_bo.mark_heap_warm();
            }
        }
        drop(_fault_write);
        drop(_fault_read);
        Ok(fence)
    }

    pub(super) fn submit_inner(
        &self,
        chain: &CheckedChain<'_>,
        bos: &[&Buffer],
        inputs: &[&Fence],
        stage: Stage,
        usage: ImageUse<'_>,
    ) -> io::Result<Fence> {
        self.submit_reserved(chain, bos, inputs, stage, usage, None)
    }

    pub(super) fn reserve_visibility(&self) -> io::Result<[Reservation; 2]> {
        Reservation::pair(self.progress()?.as_ref(), |permit| {
            Reservation::one(self, permit)
        })
    }

    pub(super) fn reserve_job(&self) -> io::Result<Reservation> {
        Reservation::one(self, self.progress()?.take()?)
    }

    pub(super) fn submit_reserved(
        &self,
        chain: &CheckedChain<'_>,
        bos: &[&Buffer],
        inputs: &[&Fence],
        stage: Stage,
        usage: ImageUse<'_>,
        reservation: Option<Reservation>,
    ) -> io::Result<Fence> {
        self.submit_checked(chain, bos, inputs, stage, usage, reservation, None)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "One optional post-fence check on the same reserved submission"
    )]
    pub(super) fn submit_checked(
        &self,
        chain: &CheckedChain<'_>,
        bos: &[&Buffer],
        inputs: &[&Fence],
        stage: Stage,
        usage: ImageUse<'_>,
        reservation: Option<Reservation>,
        check: Option<CompletionCheck>,
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if matches!(
            usage,
            ImageUse::PrepareDraw(..)
                | ImageUse::IndirectImage { .. }
                | ImageUse::ImageWords { .. }
        ) && check.is_none()
        {
            return Err(invalid("indirect helper requires a completion audit"));
        }
        if chain.cycle_count() && self.info().drm_version[1] < 3 {
            return Err(unsupported("job timestamps require Panfrost 1.3"));
        }
        let mut buffers: Vec<_> = bos.iter().map(|b| (*b).clone()).collect();
        buffers.sort_unstable_by_key(Buffer::handle);
        validate(
            chain,
            self.id(),
            &buffers.iter().map(Buffer::mapping).collect::<Vec<_>>(),
        )?;
        let (mut in_syncs, deps) = dependencies(self.id(), inputs)?;
        let progress = self.progress()?;
        let reservation = match reservation {
            Some(r)
                if Arc::ptr_eq(&r.permit.0, &progress.count)
                    && Arc::ptr_eq(&r.fence.0.render, &self.0) =>
            {
                r
            }
            Some(_) => return Err(invalid("foreign submit reservation")),
            None if matches!(usage, ImageUse::Visibility(..)) => {
                return Err(invalid("missing visibility reservation"));
            }
            None => Reservation::one(self, progress.take()?)?,
        };
        let (mut pending, spare) = reservation.pending(deps, buffers);
        let fence = pending.fence.clone();
        let mut req = request(chain, stage, &in_syncs, fence.0.handle)?;
        let trace = self.1.trace.as_ref().and_then(|scope| {
            scope.prepare(
                &fence,
                stage,
                req.requirements,
                &pending.deps,
                &pending.buffers,
            )
        });
        let fresh_heap = if stage == Stage::VertexTiler {
            pending
                .buffers
                .iter()
                .find(|b| b.is_heap() && !b.is_heap_warm())
                .cloned()
        } else {
            None
        };
        let (_fault_read, _fault_write) = if fresh_heap.is_some() {
            let w = self.0.close_gate();
            self.0.slot_gate.drain();
            (None, Some(w))
        } else {
            (Some(self.0.pass_gate()), None)
        };
        // Hold map locks in handle order so a CPU transfer cannot start
        // between its WAIT_BO check and the job entering the reservation.
        let locks = pending
            .buffers
            .iter()
            .filter(|bo| !(bo.is_heap() || bo.is_sealed() || bo.is_client_ordered()))
            .map(Buffer::lock)
            .collect::<io::Result<Vec<_>>>()?;
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        pending.leases = usage.reserve_after(inputs)?;
        pending.leases.tag(&fence);
        pending.leases.check = check;
        for bo in &pending.buffers {
            bo.mark_submitted();
        }
        memory::memory_barrier();
        let mut gate_guard = if trace.is_none() {
            let (dep, replaced) = self.0.slot_gate.acquire_stage(stage, inputs);
            if let Some(ref f) = dep
                && !in_syncs.contains(&f.0.handle)
            {
                in_syncs.push(f.0.handle);
                req.in_syncs = in_syncs.as_ptr() as u64;
                req.in_sync_count = in_syncs.len() as u32;
            }
            Some((dep, replaced))
        } else {
            None
        };
        let mut submit = || issue(&self.0, &mut req);
        let result = if let Some(trace) = trace {
            let (result, ticket) = trace.issue(submit);
            pending.trace = ticket;
            result
        } else {
            submit()
        };
        if let Err(error) = result {
            if let Some((dep, replaced)) = gate_guard.take() {
                self.0.slot_gate.abort(replaced.or(dep));
            }
            // Cancel only this ioctl's reservations. A visibility write
            // accepted by an earlier job retains its unpublished state.
            std::mem::take(&mut pending.leases).release(true);
            return Err(error);
        }
        if let Some((dep, replaced)) = gate_guard.take() {
            self.0.slot_gate.finish(fence.clone());
            drop(dep);
            drop(replaced);
        }
        pending.leases.accepted();
        pending.fence.0.deferred.store(false, Ordering::Release);
        drop(locks);
        drop(spare);
        pending.file = fence.export().ok();
        progress.enqueue(pending)?;
        if let Some(heap_bo) = fresh_heap
            && fence.wait(Duration::from_secs(5)).is_ok()
        {
            heap_bo.mark_heap_warm();
        }
        drop(_fault_write);
        drop(_fault_read);
        Ok(fence)
    }
}

// Separate feedback streams can each refer to the same earlier draw.
// Preserve the input order for error reporting while passing one syncobj
// and retaining one software predecessor for each distinct fence.
pub(super) fn dependencies(device: u64, inputs: &[&Fence]) -> io::Result<(Vec<u32>, Vec<Fence>)> {
    let mut handles = Vec::new();
    let mut deps = Vec::new();
    handles
        .try_reserve_exact(inputs.len())
        .map_err(io::Error::other)?;
    deps.try_reserve_exact(inputs.len())
        .map_err(io::Error::other)?;
    let mut seen = std::collections::HashSet::new();
    if inputs.len() > 1 {
        seen.try_reserve(inputs.len()).map_err(io::Error::other)?;
    }
    for &f in inputs {
        if f.0.render.id != device {
            return Err(invalid("foreign syncobj"));
        }
        f.require_attached()?;
        if inputs.len() > 1 && !seen.insert(f.id()) {
            continue;
        }
        let status = f.status();
        if status != Status::Active {
            status.result()?;
        }
        handles.push(f.0.handle);
        deps.push(f.clone());
    }
    Ok((handles, deps))
}

impl Fence {
    /// Bridge an accepted GPU job to the shared queue scheduler.
    pub fn into_poll(self) -> g31_execution::Poll {
        Box::new(move || match self.status() {
            Status::Active => Ok(false),
            Status::Success => Ok(true),
            Status::Failed(_) if self.0.render.lost.load(Ordering::Acquire) => {
                Err(g31_execution::Error::DeviceLost)
            }
            Status::Failed(errno) => Err(g31_execution::Error::FenceFailed(-errno)),
            Status::Unknown => Err(g31_execution::Error::FenceUnknown),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_execution::{Address, AddressSpace, Chain};

    #[test]
    fn a_pending_sync_file_is_not_asked_for_its_status() {
        // A socket accepts poll() like a sync_file, but no FILE_INFO.
        let (file, mut peer) = UnixStream::pair().unwrap();
        let file = OwnedFd::from(file);
        assert_eq!(read_sync_file(&file).unwrap(), Status::Active);
        std::io::Write::write_all(&mut peer, &[1]).unwrap();
        assert!(read_sync_file(&file).is_err());
    }

    #[test]
    fn verify_terminal_status_for_every_input() {
        use Status::*;
        let error = Failed(libc::EIO);
        assert_eq!(Status::parse(-libc::EIO).unwrap(), error);
        assert_eq!(Status::parse(0).unwrap(), Active);
        assert_eq!(Status::parse(1).unwrap(), Success);
        assert!(Status::parse(2).is_err());
        assert_eq!(combine([Active, error]), Active);
        assert_eq!(combine([error, Active]), Active);
        assert_eq!(combine([error, Success]), error);
        assert_eq!(combine([Success, Unknown]), Unknown);
        assert_eq!(combine([Unknown, error]), error);
        assert_eq!(combine([Success, Success]), Success);
        assert!(Unknown.result().is_err());
        assert_eq!(error.result().unwrap_err().raw_os_error(), Some(libc::EIO));
    }

    #[test]
    fn a_failed_job_costs_its_picture_but_not_the_device() {
        use Status::*;
        for code in [libc::EINVAL, libc::ECANCELED, libc::ETIMEDOUT] {
            assert_eq!(tolerate(Failed(code)), Success);
        }
        for status in [
            Active,
            Success,
            Unknown,
            Failed(libc::ENODEV),
            Failed(libc::EIO),
        ] {
            assert_eq!(tolerate(status), status);
        }
    }

    #[test]
    fn generation_and_file_are_rechecked_at_submission() {
        let first = Mapping {
            file: 1,
            handle: 10,
            generation: 42,
            gpu_va: 0x2000000,
            size: 4096,
            reservation: 10,
            bda: false,
        };
        let second = Mapping {
            handle: 11,
            gpu_va: 0x2001000,
            ..first
        };
        let mut space = AddressSpace::new(1);
        let root = Address::new(space.insert(first).unwrap(), 0, 64);
        let target = Address::new(space.insert(second).unwrap(), 0, 4);
        let mut chain = Chain::new(root);
        chain.reference(root, target, second.gpu_va);
        let checked = space.check(&chain).unwrap();
        validate(&checked, 1, &[first, second]).unwrap();
        assert!(validate(&checked, 1, &[first]).is_err());
        assert!(validate(&checked, 2, &[first, second]).is_err());
        for wrong in [
            Mapping { file: 2, ..second },
            Mapping {
                handle: 10,
                ..second
            },
            Mapping {
                generation: 43,
                ..second
            },
            Mapping {
                gpu_va: 0x2002000,
                ..second
            },
            Mapping {
                size: 8192,
                ..second
            },
        ] {
            assert!(validate(&checked, 1, &[first, wrong]).is_err());
        }
    }

    #[test]
    fn reservation_contract_is_checked_before_dependencies_for_both_slots() {
        use super::faults::{fixture, test_fence};
        let d = fixture();
        let job = Buffer::retirement_fixture_at(&d, 1);
        let a = Buffer::retirement_fixture_at(&d, 2);
        let b = a.retirement_alias(&d, 3);
        // A failed predecessor stops the real submit path before any
        // kernel request, even if the identity check were to regress.
        let stop = test_fence(&d, Status::Failed(libc::ECANCELED));
        let mut results = Vec::new();
        for stage in [Stage::VertexTiler, Stage::Fragment] {
            for stale in [false, true] {
                let mut table = AddressSpace::new(d.id());
                let root = Address::new(table.insert(job.mapping()).unwrap(), 0, 64);
                let mut chain = Chain::new(root);
                for bo in [&a, &b] {
                    let mut m = bo.mapping();
                    m.bda = true; // Logical participation may differ from the physical mapping.
                    if stale && bo.handle() == b.handle() {
                        m.reservation ^= 0x100;
                    }
                    let target = Address::new(table.insert(m).unwrap(), 0, 4);
                    chain.reference(root, target, bo.gpu_va());
                }
                let table = Arc::new(table);
                let borrowed = table.check(&chain).unwrap();
                let owned = table.check_shared(&chain).unwrap();
                for proof in [&borrowed, &owned] {
                    let err = d
                        .submit(proof, &[&b, &job, &a], &[&stop], stage)
                        .unwrap_err();
                    if stale {
                        results.push((err.kind(), err.raw_os_error()));
                    } else {
                        assert_eq!(err.raw_os_error(), Some(libc::ECANCELED));
                    }
                }
            }
        }
        assert!(d.0.progress.lock().unwrap().is_none());
        assert_eq!(results, [(io::ErrorKind::InvalidInput, None); 4]);
    }

    #[test]
    fn bounded_retirement_releases_permits_after_errors() {
        let count = Arc::new(AtomicUsize::new(0));
        let mut permits: Vec<_> = (0..MAX_PENDING)
            .map(|_| Permit::take(&count).unwrap())
            .collect();
        assert_eq!(
            Permit::take(&count).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        permits.pop();
        assert!(Permit::take(&count).is_ok());
        drop(permits);
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
pub(crate) mod faults {
    use super::*;
    use crate::{Coherency, DeviceInfo};

    mod draw;
    mod gather;
    mod image_store;
    mod indirect;
    mod observe;
    mod streams;
    mod tiles;
    mod timestamp;
    mod trace;
    mod visibility_pair;
    mod workgroup;

    // Real reference counting and file lifetimes, but no GPU. The inert file
    // is one end of an unconnected pair, never a DRM device.
    pub(crate) fn fixture() -> Device {
        fixture_with(|_| {})
    }

    /// A device that differs from the ordinary one in what `edit` changes.
    pub(crate) fn fixture_with(edit: impl FnOnce(&mut DeviceInfo)) -> Device {
        let fd: OwnedFd = UnixStream::pair().unwrap().0.into();
        let mut info = DeviceInfo {
            drm_version: [1, 6, 0],
            gpu_id: 0x7003,
            gpu_revision: 0,
            shader_present: 1,
            js_present: 3,
            js_features: [0; 16],
            texture_features: [0; 4],
            page_size: 4096,
            tiler_features: 0,
            thread_tls_alloc: 0,
            max_threads: 0,
            afbc_features: 0,
            coherent: false,
            coherency: Coherency::None,
            syncobj: true,
            timeline: false,
            timestamp_frequency: None,
        };
        edit(&mut info);
        let render = Arc::new(Render {
            fd: fd.into(),
            id: next_id().unwrap(),
            buffers: Default::default(),
            image_scratch: Default::default(),
            progress: Default::default(),
            syncobj_pool: Default::default(),
            cache: Default::default(),
            slot_gate: Default::default(),
            chains: Default::default(),
            heap_fault_gate: std::sync::RwLock::new(()),
            meshes: Default::default(),
            linear_scratch: Default::default(),
            linear_pool: std::sync::OnceLock::new(),
            view_cache: Default::default(),
            copy4_code: Default::default(),
            mip_code: Default::default(),
            waiters: AtomicUsize::new(0),
            lost: Default::default(),
            workgroup: None,
            timestamp: None,
            info,
        });
        Device(render, Default::default())
    }
    fn pending(device: &Device, deps: Vec<Fence>) -> Pending {
        let id = next_id().unwrap();
        let fence = Fence(Arc::new(Signal {
            id,
            render: device.0.clone(),
            handle: id as u32,
            covered_handles: [0; 8],
            deferred: AtomicBool::new(false),
            audit_requested: AtomicBool::new(false),
            status_fast: AtomicU8::new(0),
            state: Mutex::new(SignalState {
                status: Status::Active,
                on_complete: None,
            }),
            wake: Condvar::new(),
        }));
        Pending {
            _permit: Permit::take(&Arc::new(AtomicUsize::new(0))).unwrap(),
            trace: None,
            fence,
            deps,
            buffers: vec![Buffer::retirement_fixture(device)],
            leases: Leases::default(),
            file: None,
            vt_sync: None,
            observed: Status::Active,
            export_attempts: 0,
            fast_retire: false,
        }
    }
    pub(crate) fn batch_retirement(
        device: &Device,
        bos: &[&Buffer],
        deps: Vec<Fence>,
    ) -> (Fence, impl FnOnce(Status) + use<>) {
        let mut job = pending(device, deps);
        job.buffers = bos.iter().map(|b| (*b).clone()).collect();
        (job.fence.clone(), move |status| {
            assert!(job.advance_with(export, |_| Ok(status), ready));
        })
    }

    pub(crate) fn test_fence(device: &Device, status: Status) -> Fence {
        let fence = pending(device, vec![]).fence;
        fence.finish(status);
        fence
    }

    // Inject only acceptance and the observed kernel result. The normal
    // image lease and fence retirement paths still run in their entirety.
    pub(crate) fn accepted_fragment(
        device: &Device,
        writer: &Arc<RenderWrite>,
    ) -> (Fence, impl FnOnce(Status) + use<>) {
        let mut job = pending(device, vec![]);
        let mut pin = Some(writer.clone());
        job.leases = ImageUse::Fragment {
            samples: SampleReads::default(),
            writer: Some(&mut pin),
        }
        .reserve()
        .unwrap();
        job.leases.accepted();
        (job.fence.clone(), move |status| {
            assert!(job.advance_with(export, |_| Ok(status), ready));
        })
    }
    fn export(_: &Fence) -> io::Result<OwnedFd> {
        Ok(UnixStream::pair()?.0.into())
    }
    fn ready(_: &Fence) -> bool {
        true
    }
    fn exhaust(_: &Fence) -> io::Result<OwnedFd> {
        Err(io::Error::from_raw_os_error(libc::EMFILE))
    }

    fn manual_service(device: &Device) -> (Arc<Progress>, RetireRx) {
        let (sender, receiver) = retire_channel();
        let service = Arc::new(Progress {
            wake: wake_pair().unwrap().0,
            in_poll: Arc::new(AtomicBool::new(false)),
            sender,
            logical: Arc::new(AtomicUsize::new(0)),
            credits: credits::Credits::new(std::thread::current().id()),
            count: Arc::new(AtomicUsize::new(0)),
            quarantine: Arc::new(Quarantine(Mutex::new(Vec::with_capacity(MAX_PENDING)))),
        });
        *device.0.progress.lock().unwrap() = Some(service.clone());
        (service, receiver)
    }

    #[test]
    fn a_submission_waits_until_a_full_queue_has_room() {
        let (service, _jobs) = manual_service(&fixture());
        let mut held: Vec<_> = (0..MAX_PENDING).map(|_| service.take().unwrap()).collect();
        // The service's own thread is the one that would make room.
        let own = service.take_waiting().unwrap_err();
        assert_eq!(own.kind(), io::ErrorKind::WouldBlock);
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| service.take_waiting().is_ok());
            std::thread::sleep(Duration::from_millis(20));
            assert!(!waiting.is_finished());
            held.pop();
            assert!(waiting.join().unwrap());
        });
    }

    #[test]
    fn four_sample_pass_rejects_short_foreign_aliased_and_failed_storage_before_submit() {
        use crate::{ColorAttachment, ColorLoad, DepthStencil};
        let device = fixture();
        let other = fixture();
        let bo = Buffer::retirement_fixture(&device);
        let target = ColorAttachment {
            buffer: &bo,
            size: [16, 16],
            stride: 64,
            bgra: false,
        };
        let zs = DepthStencil {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            buffer: &bo,
            stride: 64,
            clear_depth: 1.,
            clear_stencil: 0,
        };
        let reject = |device: &Device, at, depth| {
            let failure = device.render_pass_streamed_msaa4(
                target,
                at,
                ColorLoad::Keep,
                &[],
                depth,
                false,
                &[],
            );
            assert!(matches!(failure,Err(e) if e.kind()==io::ErrorKind::InvalidInput));
        };
        reject(&device, 64, None);
        reject(&device, u64::MAX, None);
        reject(&other, 0, None);
        reject(&device, 0, Some(zs));
        for result in [
            device.resolve_msaa4(target, 0, target, 0, &[]),
            device.copy_msaa4(target, 0, target, 0, &[]),
        ] {
            assert!(matches!(result,Err(e) if e.kind()==io::ErrorKind::InvalidInput));
        }
        assert!(!bo.image_failed());
        drop(bo.begin_image_write(None).unwrap());
        reject(&device, 0, None);
        assert!(device.0.progress.lock().unwrap().is_none());
    }

    #[test]
    fn input_fences_shared_across_feedback_targets_are_waited_once() {
        let d = fixture();
        let a = pending(&d, vec![]).fence;
        let b = pending(&d, vec![]).fence;
        let copy = b.clone();
        let targets = [&b, &a, &copy, &a];
        let (syncs, deps) = dependencies(d.id(), &targets).unwrap();
        assert_eq!(syncs, [b.0.handle, a.0.handle]);
        assert_eq!(
            deps.iter().map(Fence::id).collect::<Vec<_>>(),
            [b.id(), a.id()]
        );
        assert!(dependencies(fixture().id(), &targets).is_err());
        b.finish(Status::Failed(libc::ECANCELED));
        assert_eq!(
            dependencies(d.id(), &targets).unwrap_err().raw_os_error(),
            Some(libc::ECANCELED)
        );
    }

    #[test]
    fn feedback_stream_leases_rollback_as_one_before_admission() {
        let d = fixture();
        let outputs: [Buffer; 4] = std::array::from_fn(|_| Buffer::retirement_fixture(&d));
        let refs = outputs.each_ref();
        let busy = outputs[3].image_read().unwrap();
        assert!(ImageUse::Feedback(&refs).reserve().is_err());
        for b in &outputs[..3] {
            b.begin_image_write(None).unwrap().complete();
        }
        drop(busy);
        assert!(
            ImageUse::Feedback(&[refs[0], refs[1], refs[0]])
                .reserve()
                .is_err()
        );
        assert!(ImageUse::Feedback(&[]).reserve().is_err());
        assert!(ImageUse::Feedback(&[refs[0]; 5]).reserve().is_err());
        ImageUse::Feedback(&refs).reserve().unwrap().release(true);
        assert!(outputs.iter().all(|b| b.image_read().is_ok()));
    }

    #[test]
    fn feedback_retires_every_output_before_the_shared_fence_and_honors_failed_dependencies() {
        for outcome in [Status::Success, Status::Failed(libc::ECANCELED)] {
            let d = fixture();
            let mut input = pending(&d, vec![]);
            let mut job = pending(&d, vec![input.fence.clone()]);
            let outputs: [Buffer; 4] = std::array::from_fn(|_| Buffer::retirement_fixture(&d));
            let observer = job.fence.clone();
            job.leases = ImageUse::Feedback(&outputs.each_ref()).reserve().unwrap();
            job.buffers.extend(outputs.iter().cloned());
            let pinned = Arc::downgrade(&outputs[3].0);
            drop(outputs);
            assert!(pinned.upgrade().is_some());
            assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
            assert_eq!(observer.status(), Status::Active);
            for output in &job.buffers[1..] {
                assert!(output.image_read().is_err());
            }
            let observed = job.buffers[1..].to_vec();
            assert!(input.advance_with(export, |_| Ok(outcome), ready));
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            assert_eq!(observer.status(), outcome);
            for output in &observed {
                assert_eq!(output.image_failed(), outcome != Status::Success);
                assert_eq!(output.image_read().is_ok(), outcome == Status::Success);
            }
            drop(observed);
            assert!(pinned.upgrade().is_none());
        }
    }

    #[test]
    fn subgroup_dispatch_keeps_a_single_output_write_and_releases_its_only_permit() {
        for terminal in [
            None,
            Some(Status::Success),
            Some(Status::Failed(libc::ECANCELED)),
            Some(Status::Unknown),
        ] {
            let d = fixture();
            let (service, _) = manual_service(&d);
            let held: Vec<_> = (1..MAX_PENDING)
                .map(|_| Permit::take(&service.count).unwrap())
                .collect();
            let dst = Buffer::retirement_fixture_at(&d, 8);
            let ticket = Reservation {
                permit: Permit::take(&service.count).unwrap(),
                fence: test_fence(&d, Status::Active),
                spare: Some(d.0.fd.as_fd().try_clone_to_owned().unwrap()),
            };
            let controls = [
                Buffer::retirement_fixture_at(&d, 10),
                Buffer::retirement_fixture_at(&d, 11),
            ];
            let pins = controls.each_ref().map(|bo| Arc::downgrade(&bo.0));
            let mut buffers = Vec::from(controls);
            buffers.push(dst.clone());
            let (mut job, spare) = ticket.pending(vec![], buffers);
            job.leases = ImageUse::Transfer(&dst, None).reserve().unwrap();
            assert_eq!(service.count.load(Ordering::Acquire), MAX_PENDING);
            if let Some(outcome) = terminal {
                job.leases.accepted();
                drop(spare);
                assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
                if outcome == Status::Unknown {
                    assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
                }
                assert!(pins.iter().all(|p| p.strong_count() == 1));
                assert!(dst.image_read().is_err());
                assert!(job.advance_with(export, |_| Ok(outcome), ready));
                assert_eq!(job.fence.status(), outcome);
            } else {
                std::mem::take(&mut job.leases).release(true);
            }
            drop(job);
            assert!(pins.iter().all(|p| p.strong_count() == 0));
            assert_eq!(service.count.load(Ordering::Acquire), MAX_PENDING - 1);
            assert_eq!(
                dst.image_read().is_ok(),
                matches!(terminal, None | Some(Status::Success))
            );
            drop(held);
            assert_eq!(service.count.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn transfer_reader_chains_behind_its_in_sync_writer_through_retirement() {
        for writer_result in [Status::Success, Status::Failed(libc::EIO)] {
            let d = fixture();
            // Producer job: an exclusive write of `ssbo`, tagged before SUBMIT.
            let mut writer = pending(&d, vec![]);
            let ssbo = writer.buffers[0].clone();
            writer.leases = ImageUse::Transfer(&ssbo, None).reserve().unwrap();
            writer.leases.tag(&writer.fence);
            let other = pending(&d, vec![]).fence;
            let dst = Buffer::retirement_fixture(&d);
            // Without the producer among its in_syncs, a reader still blocks;
            // a reader depending on an unrelated fence blocks as well.
            for inputs in [&[][..], &[&other][..]] {
                let e = ImageUse::Transfer(&dst, Some(&ssbo))
                    .reserve_after(inputs)
                    .err()
                    .unwrap();
                assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
                assert!(!dst.image_failed());
            }
            let mut reader = pending(&d, vec![writer.fence.clone()]);
            reader.leases = ImageUse::Transfer(&dst, Some(&ssbo))
                .reserve_after(&[&writer.fence])
                .unwrap();
            reader.buffers.push(ssbo.clone());
            // The reader cannot retire ahead of its producer.
            assert!(!reader.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(writer.advance_with(export, |_| Ok(writer_result), ready));
            if writer_result == Status::Success {
                // WAR: no writer may start while the chained read is live.
                assert!(ssbo.begin_image_write(None).is_err());
                assert!(ssbo.image_read().is_ok());
            } else {
                assert!(ssbo.image_failed());
            }
            assert!(reader.advance_with(export, |_| Ok(Status::Success), ready));
            // A failed producer fails its dependent and poisons its output.
            assert_eq!(
                reader.fence.status() == Status::Success,
                writer_result == Status::Success
            );
            assert_eq!(dst.image_failed(), writer_result != Status::Success);
            if writer_result == Status::Success {
                drop(reader);
                ssbo.begin_image_write(None).unwrap().complete();
            } else {
                drop(reader);
                assert!(ssbo.image_failed());
            }
        }
    }

    #[test]
    fn owned_destination_stays_unreadable_until_its_owner_completes_or_fails() {
        for (producer, consumer) in [
            (Status::Success, Some(true)),
            (Status::Success, Some(false)),
            (Status::Failed(libc::EIO), None),
        ] {
            let d = fixture();
            let mut writer_job = pending(&d, vec![]);
            let ssbo = writer_job.buffers[0].clone();
            writer_job.leases = ImageUse::Transfer(&ssbo, None).reserve().unwrap();
            writer_job.leases.tag(&writer_job.fence);
            let plane = Buffer::retirement_fixture(&d);
            // The caller (a detached compute pass) owns the plane's lease.
            let owner = plane.begin_image_write(None).unwrap();
            let mut store = pending(&d, vec![writer_job.fence.clone()]);
            store.leases = ImageUse::OwnedTransfer(&ssbo)
                .reserve_after(&[&writer_job.fence])
                .unwrap();
            // The job itself takes no destination lease.
            assert!(store.leases.write.is_none() && store.leases.writes.is_empty());
            assert!(writer_job.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(store.advance_with(export, |_| Ok(producer), ready));
            // Retirement of the job never publishes the owned plane.
            assert!(plane.image_read().is_err());
            assert!(plane.begin_image_write(None).is_err());
            match consumer {
                // A consumer pass stole the lease and finished: readable.
                Some(true) => owner.complete(),
                // The consumer (or the slot on a failed fence) drops it
                // incomplete: the plane is failed, never readable again.
                Some(false) | None => drop(owner),
            }
            let ok = producer == Status::Success && consumer == Some(true);
            assert_eq!(plane.image_read().is_ok(), ok);
            assert_eq!(plane.image_failed(), !ok);
            drop(store);
            // WAR on the source: free again once the reading job retired.
            ssbo.begin_image_write(None).unwrap().complete();
        }
    }

    #[test]
    fn transfer_retirement_owns_storage_and_publishes_before_fence_success() {
        for result in [Status::Success, Status::Failed(libc::ECANCELED)] {
            let d = fixture();
            let mut job = pending(&d, vec![]);
            let dst = job.buffers[0].clone();
            let upload = Buffer::retirement_fixture(&d);
            let lifetime = Arc::downgrade(&upload.0);
            job.leases = ImageUse::Transfer(&dst, Some(&upload)).reserve().unwrap();
            job.buffers.push(upload);
            assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
            assert!(lifetime.upgrade().is_some());
            assert!(dst.image_read().is_err());
            let observed = job.buffers[1].clone();
            assert!(observed.begin_image_write(None).is_err());
            assert!(job.advance_with(export, |_| Ok(result), ready));
            assert_eq!(job.fence.status(), result);
            assert_eq!(dst.image_read().is_ok(), result == Status::Success);
            assert_eq!(dst.image_failed(), result != Status::Success);
            observed.begin_image_write(None).unwrap().complete();
            drop(observed);
            assert!(lifetime.upgrade().is_none());
        }
    }

    #[test]
    fn terminal_jobs_release_fallback_budget_before_the_next_draw() {
        let d = fixture();
        let budget = Arc::new(AtomicUsize::new(0));
        let reserve = || crate::TextureCharge::reserve(&budget, 4096, 4096, 4096);
        let mut vertex = pending(&d, vec![]);
        vertex.buffers[0]
            .charge_texture(&reserve().unwrap(), None)
            .unwrap();
        let mut fragment = pending(&d, vec![vertex.fence.clone()]);
        fragment.buffers.push(vertex.buffers[0].clone());
        assert!(!fragment.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(reserve().is_err());
        assert!(vertex.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(reserve().is_err());
        assert!(fragment.advance_with(export, |_| unreachable!(), ready));
        assert_eq!(fragment.fence.status(), Status::Success);
        // Both job records are still alive in the observer's collection.
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert!(reserve().is_ok());
    }

    #[test]
    fn early_device_loss_cannot_republish_an_uncertain_transfer() {
        let d = fixture();
        let mut job = pending(&d, vec![]);
        let dst = job.buffers[0].clone();
        job.leases = ImageUse::Transfer(&dst, None).reserve().unwrap();
        d.0.lost.store(true, Ordering::Release);
        assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
        assert_eq!(job.fence.status(), Status::Failed(libc::ENODEV));
        assert!(dst.image_read().is_err());
        assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(dst.image_failed());
    }

    #[test]
    fn sampled_plane_stays_reserved_through_each_pending_fragment_and_its_dependencies() {
        for result in [Status::Success, Status::Failed(libc::ECANCELED)] {
            let device = fixture();
            let source = Buffer::retirement_fixture_at(&device, 2);
            let caller = source.image_read().unwrap();
            let mut vt = pending(&device, vec![]);
            let mut first = pending(&device, vec![vt.fence.clone()]);
            let mut last = pending(&device, vec![first.fence.clone()]);
            first.buffers.push(source.clone());
            last.buffers.push(source.clone());
            let target = last.buffers[0].clone();
            let mut writer = Some(RenderWrite::reserve(&target).unwrap());
            first.leases = ImageUse::Fragment {
                samples: SampleReads::acquire(&[&source]).unwrap(),
                writer: None,
            }
            .reserve()
            .unwrap();
            last.leases = ImageUse::Fragment {
                samples: SampleReads::acquire(&[&source]).unwrap(),
                writer: Some(&mut writer),
            }
            .reserve()
            .unwrap();
            assert!(writer.is_none());
            assert!(last.fence.wait(Duration::ZERO).is_err());
            drop(caller);
            assert!(source.begin_image_write(None).is_err());
            assert!(!first.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(vt.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(first.advance_with(export, |_| unreachable!(), ready));
            assert!(!last.advance_with(export, |_| Ok(Status::Active), ready));
            assert!(source.begin_image_write(None).is_err());
            assert!(target.image_read().is_err());
            assert!(last.advance_with(export, |_| Ok(result), ready));
            assert_eq!(last.fence.status(), result);
            assert_eq!(target.image_failed(), result != Status::Success);
            source.begin_image_write(None).unwrap().complete();
        }
    }

    #[test]
    fn unknown_sampled_plane_remains_pinned_until_the_kernel_has_stopped() {
        for fail_export in [false, true] {
            let device = fixture();
            let mut job = pending(&device, vec![]);
            let source = job.buffers[0].clone();
            job.leases = ImageUse::Fragment {
                samples: SampleReads::acquire(&[&source]).unwrap(),
                writer: None,
            }
            .reserve()
            .unwrap();
            if fail_export {
                for _ in 0..3 {
                    assert!(!job.advance_with(exhaust, |_| unreachable!(), |_| false));
                }
            } else {
                assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            }
            assert_eq!(job.fence.status(), Status::Unknown);
            assert!(job.fence.wait(Duration::ZERO).is_err());
            assert!(source.begin_image_write(None).is_err());
            assert!(!job.advance_with(|_| unreachable!(), |_| unreachable!(), |_| false));
            assert!(source.begin_image_write(None).is_err());
            assert!(job.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
            assert_eq!(job.fence.status(), Status::Unknown);
            source.begin_image_write(None).unwrap().complete();
        }
    }

    #[test]
    fn failed_sample_admission_releases_the_prefix_and_never_poisons_sources() {
        let d = fixture();
        let a = Buffer::retirement_fixture(&d);
        let b = Buffer::retirement_fixture(&d);
        let write = b.begin_image_write(None).unwrap();
        assert!(
            matches!(SampleReads::acquire(&[&a,&b]),Err(e) if e.kind()==io::ErrorKind::WouldBlock)
        );
        a.begin_image_write(None).unwrap().complete();
        write.complete();
        let samples = SampleReads::acquire(&[&a, &b]).unwrap();
        let leases = ImageUse::Fragment {
            samples,
            writer: None,
        }
        .reserve()
        .unwrap();
        assert!(b.begin_image_write(None).is_err());
        // Same rollback path as a rejected DRM submit.
        leases.release(true);
        a.begin_image_write(None).unwrap().complete();
        b.begin_image_write(None).unwrap().complete();
        drop(b.begin_image_write(None).unwrap());
        assert!(SampleReads::acquire(&[&a, &b]).is_err());
        a.begin_image_write(None).unwrap().complete();
    }

    #[test]
    fn leased_samples_are_read_next_to_a_writer_of_another_context() {
        let d = fixture();
        let a = Buffer::retirement_fixture(&d);
        let leased = d.with_leased_samples();
        let write = a.begin_image_write(None).unwrap();
        let refused = d.sample_reads(&[&a], &[], &[]);
        assert!(matches!(refused, Err(e) if e.kind() == io::ErrorKind::WouldBlock));
        let reads = leased.sample_reads(&[&a], &[], &[]).unwrap();
        write.complete();
        assert!(a.begin_image_write(None).is_err());
        drop(reads);
        // An image whose last pass failed is still refused.
        drop(a.begin_image_write(None).unwrap());
        assert!(leased.sample_reads(&[&a], &[], &[]).is_err());
    }

    #[test]
    fn vertex_storage_and_color_publish_on_independent_job_retirement() {
        for result in [Status::Success, Status::Failed(libc::ECANCELED)] {
            let d = fixture();
            let mut vt = pending(&d, vec![]);
            let mut fs = pending(&d, vec![vt.fence.clone()]);
            let target = fs.buffers[0].clone();
            let mut reservation = Some(RenderWrite::reserve(&target).unwrap());
            vt.leases = ImageUse::Vertex(&vt.buffers[0], None).reserve().unwrap();
            fs.leases = ImageUse::Target(&mut reservation).reserve().unwrap();
            assert!(reservation.is_none());
            assert!(ImageUse::Target(&mut reservation).reserve().is_err());
            assert!(!fs.advance_with(export, |_| Ok(Status::Success), ready));
            let vertices = vt.buffers[0].clone();
            assert!(vertices.begin_image_write(None).is_err());
            assert!(target.image_read().is_err());
            assert!(vt.advance_with(export, |_| Ok(result), ready));
            vertices.begin_image_write(None).unwrap().complete();
            assert!(target.image_read().is_err());
            assert!(fs.advance_with(export, |_| unreachable!(), ready));
            assert_eq!(fs.fence.status(), result);
            assert_eq!(target.image_failed(), result != Status::Success);
        }
    }

    #[test]
    fn shared_vbo_and_sample_retire_in_different_slots_with_one_target_reservation() {
        for accepted in [false, true] {
            let device = fixture();
            let mut vt = pending(&device, vec![]);
            let mut fs = pending(&device, vec![vt.fence.clone()]);
            let source = Buffer::retirement_fixture_at(&device, 2);
            let destination = Buffer::retirement_fixture_at(&device, 3);
            let mut writer = Some(RenderWrite::reserve(&destination).unwrap());
            let reads = SampleReads::acquire(&[&source]).unwrap();
            vt.buffers.extend([source.clone(), destination.clone()]);
            vt.leases = ImageUse::Vertex(&source, writer.clone()).reserve().unwrap();
            if accepted {
                fs.buffers.extend([source.clone(), destination.clone()]);
                fs.leases = ImageUse::Fragment {
                    samples: reads,
                    writer: Some(&mut writer),
                }
                .reserve()
                .unwrap();
            } else {
                drop(reads);
            }
            drop(writer);
            assert!(source.begin_image_write(None).is_err());
            assert!(destination.image_read().is_err());
            assert!(vt.advance_with(export, |_| Ok(Status::Success), ready));
            if accepted {
                assert!(source.begin_image_write(None).is_err());
                assert!(destination.image_read().is_err());
                assert!(fs.advance_with(export, |_| Ok(Status::Failed(libc::ECANCELED)), ready));
            }
            assert_eq!(destination.image_failed(), accepted);
            source.begin_image_write(None).unwrap().complete();
        }
    }

    #[test]
    fn resolve_keeps_source_readable_and_destination_exclusive_until_fragment_retirement() {
        for status in [Status::Success, Status::Failed(libc::EIO)] {
            let d = fixture();
            let mut vt = pending(&d, vec![]);
            let mut fs = pending(&d, vec![vt.fence.clone()]);
            let src = vt.buffers[0].clone();
            let dst = fs.buffers[0].clone();
            let mut write = Some(RenderWrite::resolve(&src, &dst, false).unwrap());
            vt.leases = ImageUse::Geometry(write.as_ref().unwrap().clone())
                .reserve()
                .unwrap();
            fs.leases = ImageUse::Target(&mut write).reserve().unwrap();
            fs.buffers.push(src.clone());
            assert!(vt.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(src.image_read().is_ok());
            assert!(src.begin_image_write(None).is_err());
            assert!(dst.image_read().is_err());
            assert!(!fs.advance_with(export, |_| Ok(Status::Active), ready));
            assert!(src.begin_image_write(None).is_err());
            assert!(fs.advance_with(export, |_| Ok(status), ready));
            assert_eq!(fs.fence.status(), status);
            assert_eq!(dst.image_failed(), status != Status::Success);
            src.begin_image_write(None).unwrap().complete();
        }
    }

    #[test]
    fn aliased_snapshot_keeps_one_exclusive_reservation_on_later_rejection_or_failure() {
        for accepted in [false, true] {
            let d = fixture();
            let mut copy = pending(&d, vec![]);
            let mut draw = pending(&d, vec![copy.fence.clone()]);
            let dst = draw.buffers[0].clone();
            let mut write = Some(RenderWrite::reserve(&dst).unwrap());
            copy.leases = ImageUse::Snapshot(&copy.buffers[0], write.clone())
                .reserve()
                .unwrap();
            copy.buffers.push(dst.clone());
            if accepted {
                draw.leases = ImageUse::Target(&mut write).reserve().unwrap();
            }
            drop(write);
            assert!(dst.image_read().is_err());
            assert!(dst.begin_image_write(None).is_err());
            assert!(copy.advance_with(export, |_| Ok(Status::Success), ready));
            if accepted {
                assert!(dst.image_read().is_err());
                assert!(draw.advance_with(export, |_| Ok(Status::Failed(libc::EIO)), ready));
                assert!(dst.image_failed());
            } else {
                assert!(dst.image_read().is_ok());
            }
        }
    }

    #[test]
    fn region_owner_survives_a_rejected_copy_and_the_full_chain_on_success_or_fault() {
        for alias in [true, false] {
            for result in [
                None,
                Some(Status::Success),
                Some(Status::Failed(libc::ECANCELED)),
            ] {
                let d = fixture();
                let mut resolve = pending(&d, vec![]);
                let mut rows = pending(&d, vec![resolve.fence.clone()]);
                let scratch = resolve.buffers[0].clone();
                let dst = rows.buffers[0].clone();
                let src = if alias {
                    dst.clone()
                } else {
                    Buffer::retirement_fixture(&d)
                };
                let active = || {
                    assert!(src.begin_image_write(None).is_err());
                    assert!(dst.image_read().is_err());
                };
                let write = RenderWrite::resolve(&src, &dst, alias).unwrap();
                let temp = RenderWrite::intermediate(&scratch, write.clone()).unwrap();
                resolve.leases = ImageUse::Target(&mut Some(temp)).reserve().unwrap();
                if result.is_some() {
                    rows.leases = ImageUse::Target(&mut Some(write)).reserve().unwrap();
                } else {
                    drop(write);
                }
                active();
                assert!(resolve.advance_with(export, |_| Ok(Status::Success), ready));
                assert!(scratch.image_read().is_ok());
                if let Some(status) = result {
                    active();
                    assert!(rows.advance_with(export, |_| Ok(status), ready));
                    assert_eq!(rows.fence.status(), status);
                }
                let failed = result.is_some_and(|s| s != Status::Success);
                assert_eq!(dst.image_failed(), failed);
                assert_eq!(src.image_failed(), alias && failed);
                if !alias {
                    src.begin_image_write(None).unwrap().complete();
                }
                assert_eq!(dst.image_read().is_ok(), !failed);
            }
        }
    }

    #[test]
    fn rejected_region_fragment_still_pins_resources_on_accepted_geometry() {
        let d = fixture();
        let mut geometry = pending(&d, vec![]);
        let src = Buffer::retirement_fixture(&d);
        let dst = Buffer::retirement_fixture(&d);
        let scratch = Buffer::retirement_fixture(&d);
        let target = RenderWrite::resolve(&src, &dst, false).unwrap();
        let temp = RenderWrite::intermediate(&scratch, target).unwrap();
        geometry.leases = ImageUse::Geometry(temp.clone()).reserve().unwrap();
        // The JS0 ioctl rejects the request after taking its reservation.
        ImageUse::Target(&mut Some(temp))
            .reserve()
            .unwrap()
            .release(true);
        assert!(src.begin_image_write(None).is_err());
        assert!(dst.image_read().is_err());
        assert!(geometry.advance_with(export, |_| Ok(Status::Success), ready));
        src.begin_image_write(None).unwrap().complete();
        assert!(dst.image_read().is_ok());
        assert!(scratch.image_read().is_ok());
    }

    #[test]
    fn region_copy_fence_cannot_hide_a_failed_resolve() {
        let d = fixture();
        let mut first = pending(&d, vec![]);
        let mut last = pending(&d, vec![first.fence.clone()]);
        let src = Buffer::retirement_fixture(&d);
        let lifetime = Arc::downgrade(&src.0);
        let dst = last.buffers[0].clone();
        let target = RenderWrite::resolve(&src, &dst, false).unwrap();
        let scratch = RenderWrite::intermediate(&first.buffers[0], target.clone()).unwrap();
        first.leases = ImageUse::Target(&mut Some(scratch)).reserve().unwrap();
        last.leases = ImageUse::Target(&mut Some(target)).reserve().unwrap();
        drop(src);
        assert!(!last.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(lifetime.upgrade().is_some());
        assert_eq!(last.fence.status(), Status::Active);
        assert!(first.advance_with(export, |_| Ok(Status::Failed(libc::ECANCELED)), ready));
        assert!(lifetime.upgrade().is_some());
        assert!(last.advance_with(export, |_| unreachable!(), ready));
        assert!(lifetime.upgrade().is_none());
        assert!(dst.image_failed());
        assert_eq!(last.fence.status(), Status::Failed(libc::ECANCELED));
    }

    #[test]
    fn disconnected_service_never_waits_for_unobservable_work() {
        let d = fixture();
        let (service, rx) = manual_service(&d);
        drop(rx);
        let predecessor = pending(&d, vec![]);
        let mut job = pending(&d, vec![predecessor.fence.clone()]);
        job._permit = Permit::take(&service.count).unwrap();
        job.export_attempts = 3;
        let fence = job.fence.clone();
        let pin = Arc::downgrade(&job.buffers[0].0);
        let (sent, done) = mpsc::channel();
        let worker = service.clone();
        let submitter = std::thread::spawn(move || sent.send(worker.enqueue(job)).unwrap());
        assert!(done.recv_timeout(Duration::from_secs(2)).unwrap().is_err());
        submitter.join().unwrap();
        assert!(d.is_lost());
        assert_eq!(
            d.import_fence(None).unwrap_err().raw_os_error(),
            Some(libc::ENODEV)
        );
        assert_eq!(fence.status(), Status::Unknown);
        assert!(fence.wait(Duration::ZERO).is_err());
        assert_eq!(service.count.load(Ordering::Acquire), 1);
        assert_eq!(service.quarantine.0.lock().unwrap().len(), 1);
        drop(fence);
        drop(predecessor);
        drop(d);
        let quarantine = Arc::downgrade(&service.quarantine);
        drop(service);
        assert!(pin.upgrade().is_some());
        // Only the test controls this fake observer. No job entered a kernel.
        quarantine.upgrade().unwrap().0.lock().unwrap().clear();
        assert!(pin.upgrade().is_none());
    }

    #[test]
    fn dropped_observer_preserves_active_and_queued_bos_within_the_admission_limit() {
        let d = fixture();
        let (service, rx) = manual_service(&d);
        let mut fences = vec![];
        let source = Buffer::retirement_fixture_at(&d, 2);
        for _ in 0..MAX_PENDING {
            let mut job = pending(&d, vec![]);
            job._permit = Permit::take(&service.count).unwrap();
            job.buffers.push(source.clone());
            job.leases = ImageUse::Fragment {
                samples: SampleReads::acquire(&[&source]).unwrap(),
                writer: None,
            }
            .reserve()
            .unwrap();
            fences.push(job.fence.clone());
            service.enqueue(job).unwrap();
        }
        let active = rx.recv().unwrap();
        drop(rx);
        drop(active);
        assert!(d.is_lost());
        assert!(fences.iter().all(|f| f.status() == Status::Unknown));
        assert!(Permit::take(&service.count).is_err());
        let mut jobs = service.quarantine.0.lock().unwrap();
        assert_eq!(jobs.len(), MAX_PENDING);
        assert!(source.begin_image_write(None).is_err());
        // No real submission occurred. Only a test may drop quarantined jobs.
        jobs.clear();
        source.begin_image_write(None).unwrap().complete();
        assert_eq!(service.count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn normal_retirement_and_orphaned_import_do_not_enter_quarantine() {
        let d = fixture();
        let (service, rx) = manual_service(&d);
        let mut job = pending(&d, vec![]);
        job.observed = Status::Success;
        let fence = job.fence.clone();
        let pin = Arc::downgrade(&job.buffers[0].0);
        service.enqueue(job).unwrap();
        assert!(rx.recv().unwrap().advance());
        assert!(pin.upgrade().is_none());
        assert_eq!(fence.status(), Status::Success);
        assert!(!d.is_lost());
        drop(rx);
        let mut import = pending(&d, vec![]);
        import.buffers.clear();
        assert!(service.enqueue(import).is_err());
        assert!(service.quarantine.0.lock().unwrap().is_empty());
    }

    #[test]
    fn timeout_and_export_retries_preserve_one_sync_object() {
        let d = fixture();
        let mut job = pending(&d, vec![]);
        let sig = job.fence.clone();
        let pin = Arc::downgrade(&job.buffers[0].0);
        assert_eq!(
            sig.wait(Duration::ZERO).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        for _ in 0..2 {
            assert!(!job.advance_with(
                |f| {
                    assert_eq!(f.id(), sig.id());
                    exhaust(f)
                },
                |_| panic!(),
                ready
            ));
            assert_eq!(sig.status(), Status::Active);
            assert!(pin.upgrade().is_some());
        }
        assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
        assert!(!job.advance_with(
            |_| panic!(),
            |_| Err(io::ErrorKind::Interrupted.into()),
            ready
        ));
        assert!(job.file.is_some());
        assert!(job.advance_with(|_| panic!(), |_| Ok(Status::Success), ready));
        assert!(job.file.is_none());
        drop(job);
        assert!(pin.upgrade().is_none());
        sig.wait(Duration::ZERO).unwrap();
    }

    #[test]
    fn permanent_export_failure_wakes_waiters_but_quarantines_buffers() {
        let d = fixture();
        let mut job = pending(&d, vec![]);
        let sig = job.fence.clone();
        let pin = Arc::downgrade(&job.buffers[0].0);
        for _ in 0..3 {
            assert!(!job.advance_with(exhaust, |_| panic!(), |_| false));
        }
        assert_eq!(sig.status(), Status::Unknown);
        assert!(sig.wait(Duration::ZERO).is_err());
        assert!(pin.upgrade().is_some());
        assert!(job.advance_with(|_| panic!(), |_| panic!(), ready));
        drop(job);
        assert!(pin.upgrade().is_none());
        assert_eq!(sig.status(), Status::Unknown);
    }

    #[test]
    fn indirect_address_leases_roll_back_until_accepted() {
        let d = fixture();
        let buffers: Vec<_> = (3..=12)
            .map(|i| Buffer::retirement_fixture_at(&d, i))
            .collect();
        let refs: Vec<_> = buffers.iter().collect();
        let busy = buffers[8].image_read().unwrap();
        assert!(
            matches!(ImageUse::Address(&refs).reserve(),Err(e) if e.kind()==io::ErrorKind::WouldBlock)
        );
        drop(busy);
        for b in &buffers {
            b.begin_image_write(None).unwrap().complete();
        }
        assert!(ImageUse::Feedback(&refs).reserve().is_err());
        let leases = ImageUse::Address(&refs).reserve().unwrap();
        assert!(buffers.iter().all(|b| b.image_read().is_err()));
        // Same release path as a rejected SUBMIT ioctl.
        leases.release(true);
        for b in &buffers {
            drop(b.image_read().unwrap());
        }
    }

    #[test]
    fn address_submission_pins_controls_and_every_candidate_until_retirement() {
        for terminal in [
            Status::Success,
            Status::Failed(libc::ECANCELED),
            Status::Unknown,
        ] {
            let d = fixture();
            let mut before = pending(&d, vec![]);
            let mut job = pending(&d, vec![before.fence.clone()]);
            // Handles 1 and 2 stand for job and code, 3..=9 are the BDA
            // table, possible sources and possible destinations.
            job.buffers
                .extend((2..=9).map(|n| Buffer::retirement_fixture_at(&d, n)));
            let refs: Vec<_> = job.buffers[2..].iter().collect();
            job.leases = ImageUse::Address(&refs).reserve().unwrap();
            let watches: Vec<_> = job.buffers.iter().map(|b| Arc::downgrade(&b.0)).collect();
            let candidate = job.buffers[5].clone();
            assert!(job.fence.wait(Duration::ZERO).is_err());
            assert!(!job.advance_with(export, |_| Ok(terminal), |_| false));
            assert!(candidate.image_read().is_err());
            assert!(watches.iter().all(|w| w.strong_count() > 0));
            assert!(before.advance_with(export, |_| Ok(Status::Success), ready));
            if terminal == Status::Unknown {
                assert_eq!(job.fence.status(), Status::Unknown);
                assert!(!job.advance_with(|_| unreachable!(), |_| unreachable!(), |_| false));
                assert!(watches.iter().all(|w| w.strong_count() > 0));
                assert!(candidate.image_read().is_err());
            }
            assert!(job.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
            assert_eq!(job.fence.status(), terminal);
            assert_eq!(candidate.image_failed(), terminal != Status::Success);
            drop(candidate);
            assert!(watches.iter().all(|w| w.strong_count() == 0));
        }
    }

    #[test]
    fn successful_last_batch_retains_an_upstream_failure() {
        let d = fixture();
        let mut first = pending(&d, vec![]);
        let mut last = pending(&d, vec![first.fence.clone()]);
        assert!(!last.advance_with(export, |_| Ok(Status::Success), ready));
        assert_eq!(last.fence.status(), Status::Active);
        assert!(first.advance_with(export, |_| Status::parse(-libc::ECANCELED), ready));
        assert!(last.advance_with(|_| panic!(), |_| panic!(), ready));
        assert_eq!(last.fence.status(), Status::Failed(libc::ECANCELED));
        assert!(!d.is_lost());
    }

    #[test]
    fn device_loss_notifies_every_waiter_before_a_late_stop() {
        let d = fixture();
        let mut failed = pending(&d, vec![]);
        let mut other = pending(&d, vec![]);
        let waiter = other.fence.clone();
        let thread = std::thread::spawn(move || waiter.wait(Duration::from_secs(2)));
        assert!(failed.advance_with(export, |_| Status::parse(-libc::EIO), ready));
        assert!(d.is_lost());
        assert!(!other.advance_with(export, |_| Ok(Status::Active), ready));
        assert_eq!(
            thread.join().unwrap().unwrap_err().raw_os_error(),
            Some(libc::ENODEV)
        );
        assert!(other.advance_with(|_| panic!(), |_| Ok(Status::Success), ready));
        assert_eq!(other.fence.status(), Status::Failed(libc::ENODEV));
        assert_eq!(
            other.fence.into_poll()(),
            Err(g31_execution::Error::DeviceLost)
        );
    }

    #[test]
    fn small_complete_cb_handles_inline_boxed_and_drop_without_call() {
        let hit = Arc::new(AtomicUsize::new(0));
        let h1 = hit.clone();
        let cb_inline = CompleteCb::new(move |ok| {
            assert!(ok);
            h1.fetch_add(1, Ordering::SeqCst);
        });
        assert!(matches!(cb_inline, CompleteCb::Inline { .. }));
        cb_inline.call(true);
        assert_eq!(hit.load(Ordering::SeqCst), 1);

        // Oversized capture (> 96 bytes) falls back cleanly to Boxed.
        let big = [42u64; 16];
        let h2 = hit.clone();
        let cb_boxed = CompleteCb::new(move |ok| {
            assert!(!ok);
            assert_eq!(big[15], 42);
            h2.fetch_add(10, Ordering::SeqCst);
        });
        assert!(matches!(cb_boxed, CompleteCb::Boxed(_)));
        cb_boxed.call(false);
        assert_eq!(hit.load(Ordering::SeqCst), 11);

        // Dropping an uncalled inline callback drops its captured Arc cleanly.
        let witness = Arc::new(());
        let weak = Arc::downgrade(&witness);
        let cb_drop = CompleteCb::new(move |_| {
            let _keep = witness;
        });
        assert!(matches!(cb_drop, CompleteCb::Inline { .. }));
        drop(cb_drop);
        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn sealed_buffer_rejects_writes() {
        let d = fixture();
        let bo = Buffer::retirement_fixture_at(&d, 7);
        assert!(!bo.is_sealed());
        bo.seal();
        assert!(bo.is_sealed());
        assert!(bo.write(0, &[1, 2, 3, 4]).is_err());
    }
}
