//! Each accepted ioctl has a unique binary syncobj. A single per-device
//! thread observes sync_file results even if nobody waits or submits again.
use super::{Buffer, Device, Render, drm, invalid, memory, next_id, unsupported};
use g31_execution::{CheckedChain, Mapping};
use std::{
    io::{self, Read, Write},
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
        unix::net::UnixStream,
    },
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const MAX_PENDING: usize = 128;
const SYNC_FILE: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    VertexTiler,
    Fragment,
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

    fn result(self) -> io::Result<()> {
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

fn read_sync_file(fd: &OwnedFd) -> io::Result<Status> {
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

#[derive(Debug)]
struct Signal {
    id: u64,
    render: Arc<Render>,
    handle: u32,
    status: Mutex<Status>,
    wake: Condvar,
}

impl Drop for Signal {
    fn drop(&mut self) {
        let _ = drm::SYNC_DESTROY.call(
            &self.render.fd,
            &mut drm::Handle {
                handle: self.handle,
                flags: 0,
            },
        );
    }
}

#[derive(Debug, Clone)]
pub struct Fence(Arc<Signal>);

impl Fence {
    fn create(device: &Device, signaled: bool) -> io::Result<Self> {
        let id = next_id()?;
        let mut arg = drm::Handle {
            handle: 0,
            flags: u32::from(signaled),
        };
        drm::SYNC_CREATE.call(&device.0.fd, &mut arg)?;
        if arg.handle == 0 {
            return Err(io::Error::other("invalid DRM syncobj"));
        }
        Ok(Self(Arc::new(Signal {
            id,
            render: device.0.clone(),
            handle: arg.handle,
            status: Mutex::new(if signaled {
                Status::Success
            } else {
                Status::Active
            }),
            wake: Condvar::new(),
        })))
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn status(&self) -> Status {
        *self.0.status.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(&self, status: Status) {
        let mut guard = self.0.status.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == Status::Active {
            *guard = status;
            self.0.wake.notify_all();
        }
    }

    /// A timeout never consumes the fence or changes its state.
    pub fn wait(&self, timeout: Duration) -> io::Result<()> {
        let start = Instant::now();
        let mut status = self.0.status.lock().unwrap_or_else(|e| e.into_inner());
        while *status == Status::Active {
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            status = self
                .0
                .wake
                .wait_timeout(status, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        status.result()
    }

    /// Export this exact submission's binary fence. Its own hardware status
    /// is independent of the predecessor diagnostics aggregated by wait().
    pub fn export(&self) -> io::Result<OwnedFd> {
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
        count
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                (n < MAX_PENDING).then_some(n + 1)
            })
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        Ok(Self(count.clone()))
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct Pending {
    _permit: Permit,
    fence: Fence,
    deps: Vec<Fence>,
    buffers: Vec<Buffer>,
    file: Option<OwnedFd>,
    observed: Status,
    export_attempts: u8,
}

impl Pending {
    fn advance(&mut self) -> bool {
        let render = &self.fence.0.render;
        if render.lost.load(Ordering::Acquire) {
            self.fence.finish(Status::Failed(libc::ENODEV));
        }
        // Abandoned imported sync_files have no local submission to retire.
        if self.buffers.is_empty() && Arc::strong_count(&self.fence.0) == 1 {
            return true;
        }
        if self.observed == Status::Active {
            if self.file.is_none() && self.export_attempts < 3 {
                self.file = self.fence.export().ok();
                self.export_attempts += 1;
            }
            self.observed = match self.file.as_ref().map(read_sync_file) {
                Some(Ok(status)) => status,
                Some(Err(e)) if e.kind() == io::ErrorKind::Interrupted => return false,
                None if self.export_attempts < 3 => return false,
                _ => {
                    self.file.take();
                    self.export_attempts = 3;
                    // A binary wait tells us when storage is safe to retire,
                    // but it can never prove success. Quarantine until stopped.
                    self.fence.finish(Status::Unknown);
                    if !self.fence.stopped() {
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
        let result = combine(self.deps.iter().map(Fence::status).chain([self.observed]));
        if result == Status::Active {
            return false;
        }
        self.fence.finish(result);
        true
    }
}

#[derive(Debug)]
pub(super) struct Progress {
    wake: UnixStream,
    sender: mpsc::Sender<Pending>,
    count: Arc<AtomicUsize>,
}

impl Progress {
    fn new() -> io::Result<Self> {
        let (wake, reader) = UnixStream::pair()?;
        wake.set_nonblocking(true)?;
        reader.set_nonblocking(true)?;
        let (sender, receiver) = mpsc::channel();
        std::thread::Builder::new()
            .name("g31-retire".into())
            .spawn(move || retire(reader, receiver))?;
        Ok(Self {
            wake,
            sender,
            count: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn enqueue(&self, pending: Pending) -> io::Result<()> {
        if let Err(failure) = self.sender.send(pending) {
            let mut pending = failure.0;
            pending.fence.0.render.lost.store(true, Ordering::Release);
            pending.fence.finish(Status::Unknown);
            // A terminated observer may never release accepted work early.
            while !pending.advance() {
                std::thread::sleep(Duration::from_millis(1));
            }
            return Err(io::Error::other("GPU completion service stopped"));
        }
        // A full wake socket already guarantees a notification. A bounded
        // poll interval handles interruption without duplicating a submission.
        let _ = (&self.wake).write(&[1]);
        Ok(())
    }
}

fn retire(mut wake: UnixStream, receiver: mpsc::Receiver<Pending>) {
    let mut jobs: Vec<Pending> = Vec::with_capacity(MAX_PENDING);
    let mut fds = Vec::with_capacity(MAX_PENDING + 1);
    loop {
        if jobs.is_empty() {
            let Ok(first) = receiver.recv() else { return };
            jobs.push(first);
        }
        jobs.extend(receiver.try_iter());
        jobs.retain_mut(|job| !job.advance());
        if jobs.is_empty() {
            continue;
        }
        let poll = |fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        fds.clear();
        fds.push(poll(wake.as_raw_fd()));
        for job in &jobs {
            if let Some(fd) = &job.file {
                fds.push(poll(fd.as_raw_fd()));
            }
        }
        let ms = if jobs
            .iter()
            .any(|j| j.observed == Status::Active && j.file.is_none())
        {
            2
        } else {
            50
        };
        // SAFETY: poll receives a contiguous array of live, borrowed fds.
        if unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, ms) } > 0 && fds[0].revents != 0 {
            let _ = wake.read(&mut [0; MAX_PENDING]);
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
            reservation: self.generation(),
            bda: false,
        }
    }
}

fn validate(chain: &CheckedChain<'_>, file: u64, buffers: &[Mapping]) -> io::Result<()> {
    if chain.file() != file || buffers.is_empty() || buffers.len() != chain.handles().len() {
        return Err(invalid("incomplete or foreign G31 chain"));
    }
    for (i, m) in buffers.iter().enumerate() {
        if m.file != file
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

impl Device {
    fn progress(&self) -> io::Result<Arc<Progress>> {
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
        let Some(fd) = fd else {
            return Fence::create(self, true);
        };
        let progress = self.progress()?;
        let permit = Permit::take(&progress.count)?;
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
            fence: fence.clone(),
            deps: vec![],
            buffers: vec![],
            file: Some(fd.try_clone_to_owned()?),
            observed: Status::Active,
            export_attempts: 0,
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
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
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
        let mut in_syncs = Vec::with_capacity(inputs.len());
        for f in inputs {
            if f.0.render.id != self.id() {
                return Err(invalid("foreign syncobj"));
            }
            if f.status() != Status::Active {
                f.status().result()?;
            }
            in_syncs.push(f.0.handle);
        }
        let progress = self.progress()?;
        let permit = Permit::take(&progress.count)?;
        let fence = Fence::create(self, false)?;
        // Reserve one descriptor before publishing a job to the kernel.
        let reserve = self.0.fd.as_fd().try_clone_to_owned()?;
        let mut pending = Pending {
            _permit: permit,
            fence: fence.clone(),
            deps: inputs.iter().map(|d| (*d).clone()).collect(),
            buffers,
            file: None,
            observed: Status::Active,
            export_attempts: 0,
        };
        let mut req = drm::Submit {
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
            out_sync: fence.0.handle,
            bo_handles: chain.handles().as_ptr() as u64,
            bo_handle_count: chain
                .handles()
                .len()
                .try_into()
                .map_err(|_| invalid("too many BOs"))?,
            requirements: u32::from(stage == Stage::Fragment) | u32::from(chain.cycle_count()) << 1,
            ..Default::default()
        };
        // Hold map locks in handle order so a CPU transfer cannot start
        // between its WAIT_BO check and the job entering the reservation.
        let locks = pending
            .buffers
            .iter()
            .map(Buffer::lock)
            .collect::<io::Result<Vec<_>>>()?;
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        memory::memory_barrier();
        drm::SUBMIT.call(&self.0.fd, &mut req)?;
        drop(locks);
        drop(reserve);
        pending.file = fence.export().ok();
        progress.enqueue(pending)?;
        Ok(fence)
    }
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
