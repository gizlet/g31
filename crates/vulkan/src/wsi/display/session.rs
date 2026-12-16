//! A single acquired connector owns a FIFO across swapchain replacement.
//! The CRTC out-fence retires the *previous* front buffer. GPU completion
//! or an unrelated event on the caller's DRM fd cannot retire scanout.
mod restore;
use super::{
    Caps, External, Frame, Platform, Render, Result,
    drm::{Card, Flip, Route, Scanout},
};
use ash::vk;
use std::{
    collections::{HashMap, HashSet},
    io,
    os::fd::OwnedFd,
    sync::{
        Arc, LazyLock, Mutex, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const LOST: vk::Result = vk::Result::ERROR_SURFACE_LOST_KHR;
const STALE: vk::Result = vk::Result::ERROR_OUT_OF_DATE_KHR;
const INIT: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const OOM: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct Key {
    node: u64,
    connector: u32,
    crtc: u32,
    plane: u32,
}
static OWNED: LazyLock<Mutex<HashSet<Key>>> = LazyLock::new(Mutex::default);
struct Owner(Key);
impl Owner {
    fn take(key: Key) -> Result<Self> {
        let mut table = OWNED.lock().map_err(|_| INIT)?;
        if table.iter().any(|k| {
            k.node == key.node
                && (k.connector == key.connector || k.crtc == key.crtc || k.plane == key.plane)
        }) {
            return Err(INIT);
        }
        table.try_reserve(1).map_err(|_| OOM)?;
        table.insert(key);
        Ok(Self(key))
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        OWNED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

struct Scan {
    bo: Scanout,
    retired: bool,
}

struct Queue<F> {
    front: Option<u64>,
    next: Option<(u64, F, Instant)>,
}
impl<F> Queue<F> {
    fn new() -> Self {
        Self {
            front: None,
            next: None,
        }
    }
    fn free(&self, key: u64) -> bool {
        self.front != Some(key) && !self.next.as_ref().is_some_and(|n| n.0 == key)
    }
    fn submit(&mut self, key: u64, send: impl FnOnce() -> Result<F>) -> Result {
        if self.next.is_some() || !self.free(key) {
            return Err(vk::Result::NOT_READY);
        }
        let fence = send()?;
        self.next = Some((key, fence, Instant::now()));
        Ok(())
    }
    fn advance(&mut self, complete: impl FnOnce(&F) -> io::Result<bool>) -> Result {
        if let Some((key, fence, start)) = &self.next {
            if complete(fence).map_err(|_| LOST)? {
                self.front = Some(*key);
                self.next = None;
            } else if start.elapsed() >= Duration::from_secs(2) {
                return Err(LOST);
            }
        }
        Ok(())
    }
}

struct Active {
    card: Arc<Card>,
    route: Route,
    original: u32,
    frames: HashMap<u64, Scan>,
    queue: Queue<Flip>,
    _owner: Owner,
}
impl Active {
    fn verify(&self) -> Result {
        if self.queue.next.is_some() {
            // The kernel may already expose the new plane assignment
            // before the previous frame is safe to reuse.
            return self.card.still_master().then_some(()).ok_or(LOST);
        }
        let expected = if let Some(key) = self.queue.front {
            self.frames.get(&key).ok_or(LOST)?.bo.fb
        } else {
            self.original
        };
        self.card.verify(self.route, expected).map_err(|_| LOST)
    }
    fn advance(&mut self) -> Result {
        self.queue.advance(Flip::ready)?;
        self.frames
            .retain(|k, v| !v.retired || !self.queue.free(*k));
        Ok(())
    }
    fn restore(self) -> Result {
        // Keep both generations and the process-local owner pinned until
        // the private fence and the single restoration attempt are done.
        self.queue.restore(
            Flip::wait,
            |front| {
                let expected = front
                    .map(|key| {
                        self.frames
                            .get(&key)
                            .map(|s| s.bo.fb)
                            .ok_or(io::ErrorKind::InvalidData)
                    })
                    .transpose()?;
                self.card.matches_route(self.route, expected)
            },
            || self.card.flip(self.route, self.original),
        )
    }
    fn caps(&self) -> Caps {
        Caps {
            extent: Some(self.route.output.size),
            format: if self.route.bgra() {
                vk::Format::B8G8R8A8_UNORM
            } else {
                vk::Format::R8G8B8A8_UNORM
            },
            alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        }
    }
}

pub(super) struct Session {
    render: Arc<Render>,
    active: Mutex<Option<Active>>,
    surface: AtomicBool,
}
impl Session {
    pub fn acquire(
        card: Arc<Card>,
        render: Arc<Render>,
        route: Route,
        original: u32,
    ) -> Result<Arc<Self>> {
        let owner = Owner::take(Key {
            node: card.node,
            connector: route.output.connector,
            crtc: route.output.crtc,
            plane: route.plane,
        })?;
        let state = Active {
            card,
            route,
            original,
            frames: HashMap::new(),
            queue: Queue::new(),
            _owner: owner,
        };
        state.verify().map_err(|_| INIT)?;
        Ok(Arc::new(Self {
            render,
            active: Mutex::new(Some(state)),
            surface: AtomicBool::new(false),
        }))
    }
    pub fn live(&self) -> bool {
        self.operate(false, |s| s.verify()).is_ok()
    }
    pub fn release(&self) -> Result {
        let old = match self.active.lock() {
            Ok(mut active) => active.take(),
            Err(poisoned) => {
                poisoned.into_inner().take();
                return Err(super::UNKNOWN);
            }
        };
        if let Some(lease) = old {
            lease.restore()?;
        }
        Ok(())
    }
    pub fn invalidate(&self) {
        // Lost master or unplug: never try to restore a foreign route.
        self.active.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
    pub fn surface(self: &Arc<Self>) -> Result<Arc<dyn Platform>> {
        if !self.live() {
            return Err(LOST);
        }
        self.surface
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR)?;
        Ok(Arc::new(Surface(self.clone())))
    }

    fn operate<T>(&self, poll: bool, action: impl FnOnce(&mut Active) -> Result<T>) -> Result<T> {
        let mut guard = if poll {
            self.active.try_lock().map_err(|e| match e {
                TryLockError::WouldBlock => vk::Result::NOT_READY,
                TryLockError::Poisoned(_) => LOST,
            })?
        } else {
            self.active.lock().map_err(|_| LOST)?
        };
        let state = guard.as_mut().ok_or(LOST)?;
        let result = state.advance().and_then(|_| action(state));
        if matches!(result, Err(LOST)) {
            guard.take();
        }
        result
    }
}
struct Surface(Arc<Session>);
fn check_frame(caps: Caps, frame: Frame) -> Result {
    if frame.mode != vk::PresentModeKHR::FIFO
        || Some(frame.size) != caps.extent
        || frame.alpha != caps.alpha
        || frame.format != caps.format
    {
        return Err(STALE);
    }
    Ok(())
}
impl Drop for Surface {
    fn drop(&mut self) {
        self.0.surface.store(false, Ordering::Release);
    }
}
impl Platform for Surface {
    fn caps(&self, render: &Render) -> Result<Caps> {
        if !std::ptr::eq(render, &*self.0.render) {
            return Err(LOST);
        }
        self.0.operate(false, |s| {
            s.verify()?;
            Ok(s.caps())
        })
    }
    fn status(&self, frame: Frame) -> Result {
        // A busy session is transient. present() always checks ownership
        // again once it has exclusive access to the flip state.
        let mut guard = match self.0.active.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => return Ok(()),
            Err(TryLockError::Poisoned(_)) => return Err(LOST),
        };
        let s = guard.as_ref().ok_or(LOST)?;
        if !s.card.still_master() {
            guard.take();
            return Err(LOST);
        }
        if s.frames.get(&frame.key).is_none_or(|f| f.retired) {
            return Err(STALE);
        }
        check_frame(s.caps(), frame)
    }
    fn allocate(&self, frame: Frame) -> Result<Option<External>> {
        self.0.operate(false, |s| {
            s.verify()?;
            check_frame(s.caps(), frame)?;
            if s.frames.contains_key(&frame.key) {
                return Err(STALE);
            }
            s.frames.try_reserve(1).map_err(|_| OOM)?;
            let (bo, external) = s.card.allocate(s.route).map_err(|e| {
                if e.raw_os_error() == Some(libc::ENOMEM) {
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                } else {
                    LOST
                }
            })?;
            s.frames.insert(frame.key, Scan { bo, retired: false });
            Ok(Some(external))
        })
    }
    fn register(&self, _frame: Frame, _fd: OwnedFd, _stride: u32) -> Result {
        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)
    }
    fn present(&self, key: u64) -> Result {
        self.0.operate(true, |s| {
            if s.queue.next.is_some() {
                return Err(vk::Result::NOT_READY);
            }
            s.verify()?;
            let fb = s
                .frames
                .get(&key)
                .filter(|f| !f.retired)
                .ok_or(STALE)?
                .bo
                .fb;
            s.queue.submit(key, || {
                s.card.flip(s.route, fb).map_err(|e| {
                    if e.raw_os_error() == Some(libc::EBUSY) {
                        vk::Result::NOT_READY
                    } else {
                        LOST
                    }
                })
            })
        })
    }
    fn released(&self, key: u64) -> Result<bool> {
        match self.0.operate(true, |s| {
            if !s.frames.contains_key(&key) {
                return Err(STALE);
            }
            Ok(s.queue.free(key))
        }) {
            Err(vk::Result::NOT_READY) => Ok(false),
            result => result,
        }
    }
    fn retire(&self, key: u64) {
        let mut state = self.0.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = state.as_mut() {
            if s.queue.free(key) {
                s.frames.remove(&key);
            } else if let Some(f) = s.frames.get_mut(&key) {
                f.retired = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_fifo_with_matching_extent_format_and_alpha() {
        let frame = Frame {
            key: 3,
            size: [640, 480],
            mode: vk::PresentModeKHR::FIFO,
            format: vk::Format::B8G8R8A8_UNORM,
            alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        };
        let caps = Caps {
            extent: Some(frame.size),
            format: frame.format,
            alpha: frame.alpha,
        };
        check_frame(caps, frame).unwrap();
        for wrong in [
            Frame {
                mode: vk::PresentModeKHR::MAILBOX,
                ..frame
            },
            Frame {
                size: [480, 640],
                ..frame
            },
            Frame {
                format: vk::Format::R8G8B8A8_UNORM,
                ..frame
            },
            Frame {
                alpha: vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                ..frame
            },
        ] {
            assert_eq!(check_frame(caps, wrong), Err(STALE));
        }
    }

    #[test]
    fn no_duplicate_controller_even_across_display_handles_or_instances() {
        let key = Key {
            node: 91,
            connector: 31,
            crtc: 32,
            plane: 33,
        };
        let owner = Owner::take(key).unwrap();
        for k in [
            key,
            Key {
                connector: 41,
                ..key
            },
            Key {
                plane: 43,
                crtc: 42,
                ..key
            },
            Key {
                connector: 41,
                crtc: 42,
                ..key
            },
        ] {
            assert!(Owner::take(k).is_err());
        }
        drop(Owner::take(Key { node: 92, ..key }).unwrap());
        drop(
            Owner::take(Key {
                node: 91,
                connector: 41,
                crtc: 42,
                plane: 43,
            })
            .unwrap(),
        );
        drop(owner);
        drop(Owner::take(key).unwrap());
    }

    #[test]
    fn an_old_completion_cannot_release_the_current_scanout() {
        let mut q = Queue::new();
        q.submit(11, || Ok(701)).unwrap();
        assert!(!q.free(11));
        assert_eq!(q.submit(12, || unreachable!()), Err(vk::Result::NOT_READY));
        q.advance(|_| Ok(false)).unwrap();
        assert!(!q.free(11));
        q.advance(|f| Ok(*f == 701)).unwrap();
        assert!(!q.free(11));
        assert_eq!(q.submit(11, || unreachable!()), Err(vk::Result::NOT_READY));
        q.submit(12, || Ok(702)).unwrap();
        q.advance(|f| Ok(*f == 701)).unwrap();
        assert!(!q.free(11) && !q.free(12));
        q.advance(|f| Ok(*f == 702)).unwrap();
        assert!(q.free(11) && !q.free(12));
        q.advance(|_| unreachable!()).unwrap();
        assert!(!q.free(12));
    }

    #[test]
    fn rejected_commit_retains_front_error_and_timeout_never_signal_release() {
        let mut q = Queue::new();
        q.submit(13, || Ok(1)).unwrap();
        q.advance(|_| Ok(true)).unwrap();
        assert_eq!(
            q.submit(14, || Err(vk::Result::NOT_READY)),
            Err(vk::Result::NOT_READY)
        );
        assert!(!q.free(13) && q.free(14));
        q.submit(14, || Ok(2)).unwrap();
        assert_eq!(
            q.advance(|_| Err(io::ErrorKind::BrokenPipe.into())),
            Err(LOST)
        );
        assert!(!q.free(13) && !q.free(14));
        q.next.as_mut().unwrap().2 = Instant::now() - Duration::from_secs(3);
        assert_eq!(q.advance(|_| Ok(false)), Err(LOST));
        assert!(!q.free(13) && !q.free(14));
    }
}
