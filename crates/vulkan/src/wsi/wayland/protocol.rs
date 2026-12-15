use super::{feedback::Feedback, *};
use std::{
    fs::File,
    os::{fd::AsFd, unix::fs::MetadataExt},
};
use wayland_client::{
    Dispatch, EventQueue, Proxy, QueueHandle,
    backend::{Backend, ObjectId},
    protocol::{
        wl_buffer::{self, WlBuffer},
        wl_callback::{self, WlCallback},
        wl_registry::{self, WlRegistry},
        wl_surface::WlSurface,
    },
};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1::{self as params, ZwpLinuxBufferParamsV1 as Params},
    zwp_linux_dmabuf_feedback_v1::{self as feed, ZwpLinuxDmabufFeedbackV1 as FeedbackProxy},
    zwp_linux_dmabuf_v1::{self as dma, ZwpLinuxDmabufV1 as Dma},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Importing,
    Ready,
    Held,
    Rejected,
}

struct Lease {
    phase: Phase,
    retired: bool,
}
impl Lease {
    fn imported(&self) -> Result<bool> {
        if self.retired {
            return Err(CHANGED);
        }
        match self.phase {
            Phase::Importing => Ok(false),
            Phase::Rejected => Err(UNSUPPORTED),
            Phase::Ready | Phase::Held => Ok(true),
        }
    }
    fn available(&self) -> Result<bool> {
        Ok(self.imported()? && self.phase == Phase::Ready)
    }
    fn release(&mut self) {
        if self.phase == Phase::Held {
            self.phase = Phase::Ready;
        }
    }
    fn removable(&self) -> bool {
        self.retired && matches!(self.phase, Phase::Ready | Phase::Rejected)
    }
}

struct Slot {
    frame: Frame,
    main: Option<u64>,
    identity: (u64, u64),
    _dma: File,
    import: Option<Params>,
    buffer: Option<WlBuffer>,
    lease: Lease,
}
impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(p) = self.import.take() {
            p.destroy()
        }
        if let Some(b) = self.buffer.take() {
            b.destroy()
        }
    }
}

// A frame callback is a pacing credit. Its serial is independent of image
// identity: the compositor may release a buffer before or after this callback.
#[derive(Default)]
struct Pace {
    next: u64,
    outstanding: Option<u64>,
}
impl Pace {
    fn issue(&mut self) -> Result<u64> {
        if self.outstanding.is_some() {
            return Err(R::NOT_READY);
        }
        self.next = self.next.checked_add(1).ok_or(LOST)?;
        self.outstanding = Some(self.next);
        Ok(self.next)
    }
    fn done(&mut self, serial: u64) -> bool {
        if self.outstanding != Some(serial) {
            return false;
        }
        self.outstanding = None;
        true
    }
}
enum Callback {
    Barrier(u8),
    Frame(u64),
}

#[derive(Default)]
struct State {
    surface: Option<WlSurface>,
    dma: Option<(u32, Dma)>,
    feedback: Option<Feedback>,
    modifiers: Vec<(u32, u64)>,
    slots: Vec<Slot>,
    pace: Pace,
    callback: Option<WlCallback>,
    barrier: u8,
    failed: Option<R>,
}
impl State {
    fn check(&self) -> Result {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if self.surface.as_ref().is_some_and(|s| !s.is_alive()) {
            return Err(LOST);
        }
        Ok(())
    }
    fn formats(&self) -> &[(u32, u64)] {
        self.feedback
            .as_ref()
            .map_or(&self.modifiers, |f| &f.formats)
    }
    fn slot(&self, key: u64) -> Result<&Slot> {
        self.check()?;
        self.slots
            .iter()
            .find(|v| v.frame.key == key)
            .ok_or(CHANGED)
    }
    fn current(&self, key: u64) -> Result<&Slot> {
        let slot = self.slot(key)?;
        let code = fourcc(slot.frame.format, slot.frame.alpha)?;
        if self.feedback.as_ref().and_then(|f| f.main) != slot.main
            || !self.formats().contains(&(code, 0))
        {
            return Err(CHANGED);
        }
        Ok(slot)
    }
    fn collect(&mut self) {
        self.slots.retain(|slot| !slot.lease.removable());
    }
}

pub(super) struct Session {
    state: State,
    registry: WlRegistry,
    queue: EventQueue<State>,
    pub(super) connection: Connection,
}

impl Session {
    /// # Safety
    /// The application owns the live display and optional surface. In
    /// particular, a null surface denotes a display-only capability query.
    pub unsafe fn open(display: *mut vk::wl_display, surface: *mut vk::wl_surface) -> Result<Self> {
        if display.is_null() || !available() {
            return Err(LOST);
        }
        // SAFETY: guest mode never disconnects the caller's display or
        // reassigns the application's surface proxy to a different queue.
        let backend = unsafe { Backend::from_foreign_display(display.cast()) };
        let connection = Connection::from_backend(backend);
        let surface = if surface.is_null() {
            None
        } else {
            let id = unsafe { ObjectId::from_ptr(WlSurface::interface(), surface.cast()) }
                .map_err(|_| LOST)?;
            if id
                .display_ptr()
                .map_err(|_| LOST)?
                .as_ptr()
                .cast::<vk::wl_display>()
                != display
            {
                return Err(LOST);
            }
            Some(WlSurface::from_id(&connection, id).map_err(|_| LOST)?)
        };
        let queue = connection.new_event_queue();
        let registry = connection.display().get_registry(&queue.handle(), ());
        let mut session = Self {
            state: State {
                surface,
                ..Default::default()
            },
            registry,
            queue,
            connection,
        };
        // Bind globals during the first round trip. The second receives all
        // v3 modifiers or the first complete v4 surface/default feedback.
        let start = Instant::now();
        for serial in [1, 2] {
            session
                .connection
                .display()
                .sync(&session.queue.handle(), Callback::Barrier(serial));
            while session.state.barrier != serial {
                let blocked = session.dispatch()?;
                if session.state.barrier == serial {
                    break;
                }
                let left = TIMEOUT.saturating_sub(start.elapsed());
                if left.is_zero() {
                    return Err(LOST);
                }
                read(
                    &session.connection,
                    blocked,
                    left.min(Duration::from_millis(20)),
                )?;
            }
        }
        if session.state.dma.is_none() || session.caps().is_err() {
            return Err(R::ERROR_INITIALIZATION_FAILED);
        }
        Ok(session)
    }

    pub fn fail(&mut self, err: R) {
        self.state.failed = Some(err)
    }
    pub fn caps(&self) -> Result<Caps> {
        self.state.check()?;
        choose(self.state.formats())
    }
    pub fn busy(&self) -> bool {
        self.state.callback.is_some()
            || self
                .state
                .slots
                .iter()
                .any(|v| matches!(v.lease.phase, Phase::Importing | Phase::Held))
    }
    pub fn dispatch(&mut self) -> Result<bool> {
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|_| LOST)?;
        self.state.check()?;
        self.state.collect();
        self.flush()
    }
    fn flush(&self) -> Result<bool> {
        match self.queue.flush() {
            Ok(()) => Ok(false),
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(true),
            Err(_) => Err(LOST),
        }
    }

    pub fn import(&mut self, frame: Frame, fd: OwnedFd, stride: u32) -> Result {
        if !matches!(
            frame.mode,
            vk::PresentModeKHR::FIFO | vk::PresentModeKHR::MAILBOX
        ) {
            return Err(R::ERROR_FEATURE_NOT_PRESENT);
        }
        let caps = self.caps()?;
        let code = fourcc(frame.format, frame.alpha)?;
        if frame.format != caps.format || !caps.alpha.contains(frame.alpha) {
            return Err(UNSUPPORTED);
        }
        let file = File::from(fd);
        let stat = file
            .metadata()
            .map_err(|_| R::ERROR_INVALID_EXTERNAL_HANDLE)?;
        validate(frame.size, stride, stat.len())?;
        let identity = (stat.dev(), stat.ino());
        let state = &mut self.state;
        if state
            .slots
            .iter()
            .any(|v| v.frame.key == frame.key || v.identity == identity)
        {
            return Err(CHANGED);
        }
        // Retired images do not count as available slots. Keep their PRIME
        // references until release, even if the swapchain has been destroyed.
        if state.slots.len() >= 64 {
            return Err(OOM);
        }
        state.slots.try_reserve(1).map_err(|_| OOM)?;
        let (_, dma) = state.dma.as_ref().ok_or(LOST)?;
        let params = dma.create_params(&self.queue.handle(), frame.key);
        params.add(file.as_fd(), 0, 0, stride, 0, 0);
        let [width, height] = frame.size;
        // Asynchronous create has a recoverable Failed event, unlike
        // create_immed which can terminate the application's wl_display.
        params.create(width as i32, height as i32, code, params::Flags::empty());
        state.slots.push(Slot {
            frame,
            main: state.feedback.as_ref().and_then(|f| f.main),
            identity,
            _dma: file,
            import: Some(params),
            buffer: None,
            lease: Lease {
                phase: Phase::Importing,
                retired: false,
            },
        });
        Ok(())
    }
    pub fn imported(&self, key: u64) -> Result<bool> {
        self.state.current(key)?.lease.imported()
    }
    pub fn status(&self, frame: Frame) -> Result {
        let slot = self.state.current(frame.key)?;
        if !slot.lease.imported()?
            || slot.frame.size != frame.size
            || slot.frame.format != frame.format
            || slot.frame.alpha != frame.alpha
            || slot.frame.mode != frame.mode
        {
            return Err(CHANGED);
        }
        Ok(())
    }
    pub fn released(&self, key: u64) -> Result<bool> {
        // Even when updated v4 feedback requires a different swapchain,
        // release events from the old compositor device still retire it.
        self.state.slot(key)?.lease.available()
    }
    pub fn retire(&mut self, key: u64) {
        if let Some(slot) = self.state.slots.iter_mut().find(|s| s.frame.key == key) {
            slot.lease.retired = true;
        }
        self.state.collect();
    }
    pub fn present(&mut self, key: u64) -> Result {
        let state = &mut self.state;
        let slot = state.current(key)?;
        if !slot.lease.available()? {
            return Err(R::NOT_READY);
        }
        let frame = slot.frame;
        let surface = state.surface.as_ref().ok_or(LOST)?;
        let slot = state
            .slots
            .iter_mut()
            .find(|slot| slot.frame.key == key)
            .ok_or(CHANGED)?;
        let buffer = slot.buffer.as_ref().ok_or(LOST)?;
        if frame.mode == vk::PresentModeKHR::FIFO {
            let serial = state.pace.issue()?;
            // No NOT_READY return is possible after the first request.
            let callback = surface.frame(&self.queue.handle(), Callback::Frame(serial));
            if !callback.is_alive() {
                self.fail(LOST);
                return Err(LOST);
            }
            state.callback = Some(callback);
        }
        // In MAILBOX the compositor can select the newest pending commit.
        // Superseded buffers remain unavailable until their own release.
        slot.lease.phase = Phase::Held;
        surface.attach(Some(buffer), 0, 0);
        if surface.version() >= 4 {
            surface.damage_buffer(0, 0, frame.size[0] as i32, frame.size[1] as i32);
        } else {
            surface.damage(0, 0, i32::MAX, i32::MAX);
        }
        surface.commit();
        if let Err(err) = self.flush() {
            self.fail(err);
            return Err(err);
        }
        Ok(())
    }
}

fn validate(size: [u32; 2], stride: u32, bytes: u64) -> Result {
    if size.iter().any(|n| !(1..=16384).contains(n))
        || !stride.is_multiple_of(64)
        || stride < size[0] * 4
        || u64::from(stride) * u64::from(size[1]) > bytes
    {
        return Err(R::ERROR_INVALID_EXTERNAL_HANDLE);
    }
    Ok(())
}

impl Drop for Session {
    fn drop(&mut self) {
        // A surface teardown cannot make a busy image acquireable. The
        // compositor has its own dma-buf reference, and we never reassign
        // these backing stores or detach the application's wl_surface.
        if let Some(cb) = self.state.callback.take() {
            let _ = self.connection.backend().destroy_object(&cb.id());
        }
        self.state.slots.clear();
        self.state.feedback.take();
        if let Some((_, dma)) = self.state.dma.take() {
            dma.destroy();
        }
        let _ = self
            .connection
            .backend()
            .destroy_object(&self.registry.id());
        let _ = self.queue.flush();
    }
}

impl Dispatch<WlRegistry, ()> for State {
    fn event(
        s: &mut Self,
        r: &WlRegistry,
        e: wl_registry::Event,
        _: &(),
        _: &Connection,
        q: &QueueHandle<Self>,
    ) {
        match e {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } if interface == Dma::interface().name && version >= 3 && s.dma.is_none() => {
                let proxy: Dma = r.bind(name, version.min(4), q, ());
                if version >= 4 {
                    s.feedback = Some(Feedback::new(match &s.surface {
                        Some(surface) => proxy.get_surface_feedback(surface, q, ()),
                        None => proxy.get_default_feedback(q, ()),
                    }));
                }
                s.dma = Some((name, proxy));
            }
            wl_registry::Event::GlobalRemove { name }
                if s.dma.as_ref().is_some_and(|(id, _)| *id == name) =>
            {
                s.failed = Some(LOST)
            }
            _ => (),
        }
    }
}
impl Dispatch<Dma, ()> for State {
    fn event(s: &mut Self, _: &Dma, e: dma::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        // v3 Format alone does not promise linear storage.
        if let dma::Event::Modifier {
            format,
            modifier_hi: 0,
            modifier_lo: 0,
        } = e
            && matches!(&format.to_le_bytes(), b"XR24" | b"AR24" | b"XB24" | b"AB24")
            && !s.modifiers.contains(&(format, 0))
        {
            s.modifiers.push((format, 0));
        }
    }
}
impl Dispatch<FeedbackProxy, ()> for State {
    fn event(
        s: &mut Self,
        proxy: &FeedbackProxy,
        e: feed::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(f) = &mut s.feedback
            && &f.proxy == proxy
            && let Err(e) = f.receive(e)
        {
            s.failed = Some(e.into());
        }
    }
}
impl Dispatch<Params, u64> for State {
    wayland_client::event_created_child!(State, Params, [0 => (WlBuffer, ())]);
    fn event(
        s: &mut Self,
        proxy: &Params,
        e: params::Event,
        key: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(slot) = s
            .slots
            .iter_mut()
            .find(|v| v.frame.key == *key && v.import.as_ref() == Some(proxy))
        else {
            if let params::Event::Created { buffer } = e {
                buffer.destroy();
            }
            return;
        };
        if let Some(p) = slot.import.take() {
            p.destroy();
        }
        if let params::Event::Created { buffer } = e {
            slot.buffer = Some(buffer);
            slot.lease.phase = Phase::Ready;
        } else {
            slot.lease.phase = Phase::Rejected;
        }
    }
}
impl Dispatch<WlBuffer, ()> for State {
    fn event(
        s: &mut Self,
        b: &WlBuffer,
        e: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(e, wl_buffer::Event::Release)
            && let Some(slot) = s.slots.iter_mut().find(|v| v.buffer.as_ref() == Some(b))
        {
            slot.lease.release();
        }
    }
}
impl Dispatch<WlCallback, Callback> for State {
    fn event(
        s: &mut Self,
        _: &WlCallback,
        _: wl_callback::Event,
        token: &Callback,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match *token {
            Callback::Barrier(i) => s.barrier = i,
            Callback::Frame(serial) if s.pace.done(serial) => s.callback = None,
            Callback::Frame(_) => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_credit_is_independent_of_buffer_ownership_in_both_orders() {
        let mut lease = Lease {
            phase: Phase::Held,
            retired: false,
        };
        let mut pacing = Pace::default();
        let first = pacing.issue().unwrap();
        assert_eq!(pacing.issue(), Err(R::NOT_READY));
        assert!(pacing.done(first));
        assert!(!lease.available().unwrap());
        let second = pacing.issue().unwrap();
        assert!(!pacing.done(first));
        lease.release();
        assert!(lease.available().unwrap());
        assert_eq!(pacing.issue(), Err(R::NOT_READY));
        assert!(pacing.done(second));
        lease.phase = Phase::Held;
        lease.retired = true;
        assert!(!lease.removable());
        assert_eq!(lease.available(), Err(CHANGED));
        lease.release();
        assert!(lease.removable());
        assert_eq!(lease.available(), Err(CHANGED));
    }

    #[test]
    fn import_failure_and_invalid_storage_cannot_grant_reuse() {
        let mut lease = Lease {
            phase: Phase::Importing,
            retired: false,
        };
        lease.release();
        assert!(!lease.imported().unwrap());
        lease.phase = Phase::Rejected;
        lease.release();
        assert_eq!(lease.imported(), Err(UNSUPPORTED));
        assert!(validate([17, 3], 128, 384).is_ok());
        for (size, stride, bytes) in [
            ([17, 3], 128, 383),
            ([17, 3], 64, 384),
            ([0, 1], 64, 64),
            ([1, 0], 64, 64),
            ([1, 1], 63, 64),
            ([16385, 1], 65600, 65600),
            ([u32::MAX, 1], 64, u64::MAX),
        ] {
            assert!(validate(size, stride, bytes).is_err());
        }
    }
}
