//! A guest libwayland connection maintains a dedicated dispatch queue.
//! Ownership of display, surface, configure/ack and KMS stays with the caller.
use super::{
    Error, Geometry, Window,
    feedback::Feedback,
    release::{Gate, status},
};
use std::{
    ffi::c_void,
    fs::File,
    os::fd::{AsFd, AsRawFd, OwnedFd},
    os::unix::fs::MetadataExt,
    time::{Duration, Instant},
};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle,
    backend::{Backend, ObjectId, WaylandError},
    protocol::{
        wl_buffer::WlBuffer,
        wl_callback::WlCallback,
        wl_registry::{self, WlRegistry},
        wl_surface::WlSurface,
    },
};
use wayland_protocols::wp::{
    linux_dmabuf::zv1::client::{
        zwp_linux_buffer_params_v1::{self as params, ZwpLinuxBufferParamsV1 as Params},
        zwp_linux_dmabuf_feedback_v1::{
            self as feedback, ZwpLinuxDmabufFeedbackV1 as FeedbackProxy,
        },
        zwp_linux_dmabuf_v1::{self as dmabuf, ZwpLinuxDmabufV1 as Dma},
    },
    linux_explicit_synchronization::zv1::client::{
        zwp_linux_buffer_release_v1::{self as release, ZwpLinuxBufferReleaseV1 as Release},
        zwp_linux_explicit_synchronization_v1::ZwpLinuxExplicitSynchronizationV1 as Explicit,
        zwp_linux_surface_synchronization_v1::ZwpLinuxSurfaceSynchronizationV1 as SurfaceSync,
    },
};

pub struct Frame {
    pub geometry: Geometry,
    pub format: u32,
    pub modifier: u64,
    pub offset: u32,
    pub stride: u32,
    pub dma: OwnedFd,
    pub acquire: Option<OwnedFd>,
}

impl Frame {
    fn validate(&self, bytes: u64, formats: &[(u32, u64)]) -> Result<(), Error> {
        self.geometry.logical()?;
        let [w, h] = self.geometry.pixels.map(|n| n as u64);
        if !matches!(
            &self.format.to_le_bytes(),
            b"XR24" | b"AR24" | b"XB24" | b"AB24"
        ) || self.modifier != 0
            || !formats.contains(&(self.format, self.modifier))
        {
            return Err(Error::UnsupportedFormat);
        }
        if u64::from(self.stride) < w * 4
            || !self.offset.is_multiple_of(4)
            || !self.stride.is_multiple_of(4)
            || self.offset as u64 + h * u64::from(self.stride) > bytes
        {
            return Err(Error::InvalidGeometry);
        }
        Ok(())
    }
}

struct Bound {
    feedback: Option<Feedback>,
    native: Window,
    owns_scale: bool,
    proxy: WlSurface,
    sync: Option<SurfaceSync>,
    pacing: Option<(u64, WlCallback)>,
}
impl Drop for Bound {
    fn drop(&mut self) {
        if let Some(s) = self.sync.take() {
            s.destroy()
        }
        if let Some((_, callback)) = self.pacing.take()
            && let Some(backend) = callback.backend().upgrade()
        {
            let _ = backend.destroy_object(&callback.id());
        }
    }
}
struct Commit {
    id: u64,
    window: usize,
    identity: (u64, u64),
    frame: Frame,
    params: Option<Params>,
    buffer: Option<WlBuffer>,
    gate: Gate,
}

impl Drop for Commit {
    fn drop(&mut self) {
        if let Some(p) = self.params.take() {
            p.destroy()
        }
        if let Some(b) = self.buffer.take() {
            b.destroy()
        }
    }
}

#[derive(Default)]
struct State {
    feedback: Option<Feedback>,
    invalid_feedback: bool,
    dma: Option<(u32, Dma)>,
    explicit: Option<(u32, Explicit)>,
    formats: Vec<(u32, u64)>,
    windows: Vec<Bound>,
    commits: Vec<Commit>,
    barrier: u64,
    serial: u64,
    failed: bool,
}

impl State {
    fn serial(&mut self) -> Result<u64, Error> {
        self.serial = self.serial.checked_add(1).ok_or(Error::OutOfMemory)?;
        Ok(self.serial)
    }
}

pub struct Session {
    state: State,
    registry: WlRegistry,
    queue: EventQueue<State>,
    connection: Connection,
}

impl Session {
    /// # Safety
    /// The explicitly supplied wl_display must outlive this session, and
    /// must remain connected while any of its buffers are in use.
    pub unsafe fn from_display(display: *mut c_void, timeout: Duration) -> Result<Self, Error> {
        if display.is_null() {
            return Err(Error::WrongDisplay);
        }
        if !wayland_sys::client::is_lib_available() {
            return Err(Error::LibraryUnavailable);
        }
        // SAFETY: the caller retains the display. Backend operates in guest mode.
        let backend = unsafe { Backend::from_foreign_display(display.cast()) };
        let connection = Connection::from_backend(backend);
        Self::connect(connection, timeout)
    }
    pub fn connect_default(timeout: Duration) -> Result<Self, Error> {
        if !wayland_sys::client::is_lib_available() {
            return Err(Error::LibraryUnavailable);
        }
        let connection = Connection::connect_to_env().map_err(|_| Error::Disconnected)?;
        Self::connect(connection, timeout)
    }
    fn connect(connection: Connection, timeout: Duration) -> Result<Self, Error> {
        let queue = connection.new_event_queue();
        let registry = connection.display().get_registry(&queue.handle(), ());
        let mut session = Self {
            state: State::default(),
            registry,
            queue,
            connection,
        };
        let start = Instant::now();
        // Discover globals and collect modifier announcements / v4 feedback
        // from the bindings made while dispatching the registry.
        for _ in 0..2 {
            let token = session.state.serial()?;
            session
                .connection
                .display()
                .sync(&session.queue.handle(), Callback::Barrier(token));
            while session.state.barrier != token {
                let left = timeout.saturating_sub(start.elapsed());
                if left.is_zero() {
                    return Err(Error::Timeout);
                }
                session.pump(left.min(Duration::from_millis(20)))?;
            }
        }
        if session.state.invalid_feedback
            || session
                .state
                .feedback
                .as_ref()
                .is_some_and(|f| f.main.is_none())
        {
            return Err(Error::InvalidFeedback);
        }
        Ok(session)
    }

    pub fn formats(&self) -> &[(u32, u64)] {
        self.state
            .feedback
            .as_ref()
            .map_or(self.state.formats.as_slice(), |f| f.formats.as_slice())
    }
    pub fn main_device(&self) -> Option<u64> {
        self.state.feedback.as_ref()?.main
    }

    pub fn explicit_available(&self) -> bool {
        self.state.explicit.is_some()
    }
    pub fn can_present(&self, id: usize) -> Result<bool, Error> {
        let window = self
            .state
            .windows
            .iter()
            .find(|w| w.native.id() == id)
            .ok_or(Error::BadWindow)?;
        window.native.geometry()?;
        Ok(window.feedback.as_ref().is_none_or(|f| f.main.is_some())
            && window.pacing.is_none()
            && !self
                .state
                .commits
                .iter()
                .any(|j| j.window == id && matches!(j.gate, Gate::Importing)))
    }
    fn cleanup(&mut self) {
        self.state.windows.retain(|w| w.native.surface().is_ok());
        self.state.commits.retain_mut(|j| {
            if self.state.windows.iter().any(|w| w.native.id() == j.window) {
                return true;
            }
            // Detached windows may still have compositor-owned images.
            // Drop the PRIME reference only after an actual release.
            let _ = j.gate.observe(status);
            !matches!(j.gate, Gate::Reusable | Gate::Failed(_))
        });
    }

    /// Complete asynchronous import and flush the actual surface commit.
    /// A completed import is distinct from a render or release signal.
    pub fn wait_commit(&mut self, id: u64, timeout: Duration) -> Result<(), Error> {
        let start = Instant::now();
        loop {
            let job = self
                .state
                .commits
                .iter()
                .find(|j| j.id == id)
                .ok_or(Error::Stale)?;
            match job.gate {
                Gate::Failed(reason) => return Err(reason),
                Gate::Importing => (),
                _ => match self.queue.flush() {
                    Ok(()) => return Ok(()),
                    Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => (),
                    Err(_) => return Err(Error::Disconnected),
                },
            }
            let left = timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(Error::Timeout);
            }
            self.pump(left.min(Duration::from_millis(8)))?;
        }
    }

    /// # Safety
    /// The application supplies a live v3 wl_egl_window for a configured
    /// wl_surface on this display. It must serialize native object operations
    /// and grant this session exclusive surface commits and sync extension use.
    pub unsafe fn register(
        &mut self,
        window: *mut c_void,
        scale: i32,
        explicit: bool,
    ) -> Result<usize, Error> {
        self.cleanup();
        // SAFETY: only an explicit Wayland platform passes native windows here.
        let native = unsafe { Window::attach(window) }?;
        native.set_scale(scale)?;
        // SAFETY: the registered window holds a live application wl_surface.
        let object =
            unsafe { ObjectId::from_ptr(WlSurface::interface(), native.surface()?.cast()) }
                .map_err(|_| Error::BadWindow)?;
        if object
            .display_ptr()
            .map_err(|_| Error::WrongDisplay)?
            .as_ptr()
            != self.connection.backend().display_ptr()
        {
            return Err(Error::WrongDisplay);
        }
        let proxy = WlSurface::from_id(&self.connection, object).map_err(|_| Error::BadWindow)?;
        if proxy.version() < 3 && scale != 1 {
            return Err(Error::InvalidGeometry);
        }
        self.state
            .windows
            .try_reserve(1)
            .map_err(|_| Error::OutOfMemory)?;
        let sync = if explicit {
            let (_, manager) = self.state.explicit.as_ref().ok_or(Error::UnsupportedSync)?;
            Some(manager.get_synchronization(&proxy, &self.queue.handle(), ()))
        } else {
            None
        };
        let id = native.id();
        let feedback = self
            .state
            .dma
            .as_ref()
            .filter(|(_, dma)| dma.version() >= 4)
            .map(|(_, dma)| {
                Feedback::new(dma.get_surface_feedback(&proxy, &self.queue.handle(), id))
            });
        self.state.windows.push(Bound {
            feedback,
            native,
            owns_scale: scale != 1,
            proxy,
            sync,
            pacing: None,
        });
        Ok(id)
    }
    pub fn detach(&mut self, id: usize) {
        self.state.windows.retain(|w| w.native.id() != id);
        // Committed frames remain in the session until compositor release.
    }
    pub fn geometry(&self, id: usize) -> Result<Geometry, Error> {
        self.state
            .windows
            .iter()
            .find(|w| w.native.id() == id)
            .ok_or(Error::BadWindow)?
            .native
            .geometry()
    }
    pub fn set_scale(&mut self, id: usize, scale: i32) -> Result<(), Error> {
        let w = self
            .state
            .windows
            .iter_mut()
            .find(|w| w.native.id() == id)
            .ok_or(Error::BadWindow)?;
        if w.proxy.version() < 3 && scale != 1 {
            return Err(Error::InvalidGeometry);
        }
        w.native.set_scale(scale)?;
        w.owns_scale = true;
        Ok(())
    }

    /// Transfer a genuine, render-complete or acquire-fenced core PRIME
    /// export. Do not reuse the backing allocation until take_release().
    pub fn submit(&mut self, id: usize, frame: Frame) -> Result<u64, Error> {
        let window = self
            .state
            .windows
            .iter()
            .find(|w| w.native.id() == id)
            .ok_or(Error::BadWindow)?;
        if window.native.geometry()? != frame.geometry {
            return Err(Error::Stale);
        }
        if window.pacing.is_some()
            || self.state.commits.len() >= 64
            || self
                .state
                .commits
                .iter()
                .any(|j| j.window == id && matches!(j.gate, Gate::Importing))
        {
            return Err(Error::WouldBlock);
        }
        if let Some(acquire) = &frame.acquire {
            if window.sync.is_none() {
                return Err(Error::UnsupportedSync);
            }
            status(acquire)?;
        }
        let stat = File::from(frame.dma.try_clone().map_err(|_| Error::OutOfMemory)?)
            .metadata()
            .map_err(|_| Error::InvalidGeometry)?;
        let identity = (stat.dev(), stat.ino());
        if self.state.commits.iter().any(|j| j.identity == identity) {
            return Err(Error::WouldBlock);
        }
        if self.state.invalid_feedback {
            return Err(Error::InvalidFeedback);
        }
        if let Some(feedback) = &window.feedback {
            if feedback.main.is_none() {
                return Err(Error::WouldBlock);
            }
            if feedback.main != self.main_device() {
                return Err(Error::Stale);
            }
            frame.validate(stat.len(), &feedback.formats)?;
        } else {
            frame.validate(stat.len(), self.formats())?;
        }
        self.state
            .commits
            .try_reserve(1)
            .map_err(|_| Error::OutOfMemory)?;
        let token = self.state.serial()?;
        let (_, dma) = self.state.dma.as_ref().ok_or(Error::UnsupportedFormat)?;
        let params = dma.create_params(&self.queue.handle(), token);
        params.add(
            frame.dma.as_fd(),
            0,
            frame.offset,
            frame.stride,
            (frame.modifier >> 32) as u32,
            frame.modifier as u32,
        );
        let [w, h] = frame.geometry.pixels;
        // Use the asynchronous import, allowing a normal Failed reply.
        params.create(w, h, frame.format, params::Flags::empty());
        self.state.commits.push(Commit {
            id: token,
            window: id,
            identity,
            frame,
            params: Some(params),
            buffer: None,
            gate: Gate::Importing,
        });
        Ok(token)
    }

    pub fn take_release(&mut self, token: u64) -> Result<(), Error> {
        let i = self
            .state
            .commits
            .iter()
            .position(|j| j.id == token)
            .ok_or(Error::Stale)?;
        let job = &mut self.state.commits[i];
        job.gate.observe(status)?;
        let result = match job.gate {
            Gate::Reusable => Ok(()),
            Gate::Failed(reason) => Err(reason),
            _ => return Err(Error::WouldBlock),
        };
        self.state.commits.swap_remove(i);
        result
    }

    /// Dispatch only the private queue. Polling has a deadline and handles
    /// the socket's output back pressure without dispatching app callbacks.
    pub fn pump(&mut self, timeout: Duration) -> Result<usize, Error> {
        self.cleanup();
        let n = self
            .queue
            .dispatch_pending(&mut self.state)
            .map_err(|_| Error::Disconnected)?;
        let mut events = libc::POLLIN;
        match self.queue.flush() {
            Ok(()) => (),
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
                events |= libc::POLLOUT
            }
            Err(_) => return Err(Error::Disconnected),
        }
        if self.state.invalid_feedback {
            return Err(Error::InvalidFeedback);
        }
        if self.state.failed {
            return Err(Error::OutOfMemory);
        }
        if n > 0 {
            return Ok(n);
        }
        if let Some(guard) = self.queue.prepare_read() {
            let mut poll = libc::pollfd {
                fd: self.connection.as_fd().as_raw_fd(),
                events,
                revents: 0,
            };
            let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
            // SAFETY: the fd is borrowed through poll and the guard coordinates
            // socket reads with other threads using this wl_display.
            let ret = unsafe { libc::poll(&mut poll, 1, ms) };
            if ret < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
            {
                return Err(Error::Disconnected);
            }
            if poll.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                return Err(Error::Disconnected);
            }
            if poll.revents & libc::POLLIN != 0 {
                match guard.read() {
                    Ok(_) => (),
                    Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => (),
                    Err(_) => return Err(Error::Disconnected),
                }
            }
        }
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|_| Error::Disconnected)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.state.windows.clear();
        self.state.commits.clear();
        self.state.feedback.take();
        if let Some((_, v)) = self.state.dma.take() {
            v.destroy()
        }
        if let Some((_, v)) = self.state.explicit.take() {
            v.destroy()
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
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        q: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                // v4 carries per-device tranches. v3 has explicit modifier
                // events. Neither path infers layout from format alone.
                if interface == Dma::interface().name && version >= 3 && s.dma.is_none() {
                    let dma: Dma = registry.bind(name, version.min(4), q, ());
                    if version >= 4 {
                        s.feedback = Some(Feedback::new(dma.get_default_feedback(q, 0usize)))
                    }
                    s.dma = Some((name, dma));
                } else if interface == Explicit::interface().name && s.explicit.is_none() {
                    s.explicit = Some((name, registry.bind(name, version.min(2), q, ())));
                }
            }
            wl_registry::Event::GlobalRemove { name } => {
                if s.dma.as_ref().is_some_and(|(n, _)| *n == name)
                    && let Some((_, dma)) = s.dma.take()
                {
                    s.feedback.take();
                    dma.destroy();
                    s.formats.clear();
                }
                if s.explicit.as_ref().is_some_and(|(n, _)| *n == name)
                    && let Some((_, sync)) = s.explicit.take()
                {
                    sync.destroy();
                }
            }
            _ => (),
        }
    }
}
impl Dispatch<FeedbackProxy, usize> for State {
    fn event(
        s: &mut Self,
        proxy: &FeedbackProxy,
        event: feedback::Event,
        window: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let feedback = if *window == 0 {
            s.feedback.as_mut()
        } else {
            s.windows
                .iter_mut()
                .find(|w| w.native.id() == *window)
                .and_then(|w| w.feedback.as_mut())
        };
        if let Some(f) = feedback
            && &f.proxy == proxy
            && f.receive(event).is_err()
        {
            s.invalid_feedback = true;
        }
    }
}
impl Dispatch<Dma, ()> for State {
    fn event(
        s: &mut Self,
        _: &Dma,
        event: dmabuf::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let dmabuf::Event::Modifier {
            format,
            modifier_hi,
            modifier_lo,
        } = event
        {
            let pair = (
                format,
                u64::from(modifier_hi) << 32 | u64::from(modifier_lo),
            );
            if !s.formats.contains(&pair) {
                if s.formats.len() >= 65536 || s.formats.try_reserve(1).is_err() {
                    s.failed = true;
                    return;
                }
                s.formats.push(pair);
            }
        }
    }
}
wayland_client::delegate_noop!(State:Explicit);
wayland_client::delegate_noop!(State:SurfaceSync);

enum Callback {
    Barrier(u64),
    Frame(usize, u64),
}
impl Dispatch<WlCallback, Callback> for State {
    fn event(
        s: &mut Self,
        _: &WlCallback,
        _: wayland_client::protocol::wl_callback::Event,
        data: &Callback,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match *data {
            Callback::Barrier(token) => s.barrier = token,
            Callback::Frame(id, token) => {
                if let Some(w) = s.windows.iter_mut().find(|w| w.native.id() == id)
                    && w.pacing.as_ref().is_some_and(|p| p.0 == token)
                {
                    w.pacing = None;
                }
            }
        }
    }
}

impl Dispatch<Params, u64> for State {
    wayland_client::event_created_child!(State,Params,[0=>(WlBuffer,())]);
    fn event(
        s: &mut Self,
        _: &Params,
        event: params::Event,
        token: &u64,
        _: &Connection,
        q: &QueueHandle<Self>,
    ) {
        let Some(j) = s.commits.iter_mut().find(|j| j.id == *token) else {
            return;
        };
        if let Some(p) = j.params.take() {
            p.destroy()
        }
        let params::Event::Created { buffer } = event else {
            j.gate = Gate::Failed(Error::UnsupportedFormat);
            return;
        };
        let Some(w) = s
            .windows
            .iter_mut()
            .find(|w| w.native.id() == j.window && w.native.geometry() == Ok(j.frame.geometry))
        else {
            buffer.destroy();
            j.gate = Gate::Failed(Error::Stale);
            return;
        };
        let geometry = j.frame.geometry;
        let surface = &w.proxy;
        let [dx, dy] = geometry.offset;
        // An existing application's scale belongs to its wl_surface. The
        // window dimensions already include any scale the caller selected.
        if surface.version() >= 3 && w.owns_scale {
            surface.set_buffer_scale(geometry.scale)
        }
        if surface.version() >= 5 {
            if dx != 0 || dy != 0 {
                surface.offset(dx, dy)
            }
            surface.attach(Some(&buffer), 0, 0);
        } else {
            surface.attach(Some(&buffer), dx, dy)
        }
        if surface.version() >= 4 {
            surface.damage_buffer(0, 0, geometry.pixels[0], geometry.pixels[1])
        } else {
            surface.damage(
                0,
                0,
                geometry.pixels[0] / geometry.scale,
                geometry.pixels[1] / geometry.scale,
            )
        }
        if let Some(sync) = &w.sync {
            if let Some(fd) = j.frame.acquire.take() {
                sync.set_acquire_fence(fd.as_fd())
            }
            sync.get_release(q, *token);
            j.gate = Gate::Explicit;
        } else {
            j.gate = Gate::Implicit
        }
        w.pacing = Some((*token, surface.frame(q, Callback::Frame(j.window, *token))));
        surface.commit();
        j.buffer = Some(buffer);
        let _ = w.native.attached(geometry);
    }
}

impl Dispatch<WlBuffer, ()> for State {
    fn event(
        s: &mut Self,
        b: &WlBuffer,
        event: wayland_client::protocol::wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wayland_client::protocol::wl_buffer::Event::Release)
            && let Some(j) = s.commits.iter_mut().find(|j| j.buffer.as_ref() == Some(b))
        {
            j.gate.release()
        }
    }
}
impl Dispatch<Release, u64> for State {
    fn event(
        s: &mut Self,
        _: &Release,
        event: release::Event,
        token: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(j) = s.commits.iter_mut().find(|j| j.id == *token) {
            match event {
                release::Event::FencedRelease { fence } => j.gate.explicit(Some(fence)),
                release::Event::ImmediateRelease => j.gate.explicit(None),
                _ => (),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wayland_client::{
        globals::{GlobalListContents, registry_queue_init},
        protocol::wl_compositor::WlCompositor,
    };

    #[test]
    fn implicit_layout_is_not_linear_and_size_includes_offset() {
        let mut f = Frame {
            geometry: Geometry {
                pixels: [32, 16],
                scale: 1,
                offset: [0, 0],
                revision: 1,
            },
            format: u32::from_le_bytes(*b"XR24"),
            modifier: 0,
            offset: 64,
            stride: 192,
            dma: std::os::unix::net::UnixStream::pair().unwrap().0.into(),
            acquire: None,
        };
        let size = 64 + 192 * 16;
        let supported = [(f.format, 0)];
        assert_eq!(f.validate(size, &supported), Ok(()));
        assert_eq!(
            f.validate(size - 1, &supported),
            Err(Error::InvalidGeometry)
        );
        assert_eq!(
            f.validate(size, &[(f.format, 0x00ff_ffff_ffff_ffff)]),
            Err(Error::UnsupportedFormat)
        );
        f.modifier = 0x00ff_ffff_ffff_ffff;
        assert_eq!(
            f.validate(size, &[(f.format, f.modifier)]),
            Err(Error::UnsupportedFormat)
        );
        f.modifier = 0;
        f.stride = 100;
        assert_eq!(f.validate(size, &supported), Err(Error::InvalidGeometry));
    }

    #[derive(Default)]
    struct App(u32);
    impl Dispatch<WlRegistry, GlobalListContents> for App {
        fn event(
            _: &mut Self,
            _: &WlRegistry,
            _: wl_registry::Event,
            _: &GlobalListContents,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }
    impl Dispatch<WlCallback, ()> for App {
        fn event(
            app: &mut Self,
            _: &WlCallback,
            _: wayland_client::protocol::wl_callback::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            app.0 += 1;
        }
    }
    wayland_client::delegate_noop!(App:WlCompositor);
    wayland_client::delegate_noop!(App:ignore WlSurface);

    #[test]
    #[ignore = "requires a dedicated Wayland compositor. Checks the ABI and queues without GPU submission"]
    fn real_native_window_and_borrowed_display() {
        let app = Connection::connect_to_env().unwrap();
        let other = Connection::connect_to_env().unwrap();
        let (globals, mut queue) = registry_queue_init::<App>(&app).unwrap();
        let q = queue.handle();
        let compositor = globals.bind::<WlCompositor, _, _>(&q, 3..=5, ()).unwrap();
        let surface = compositor.create_surface(&q, ());
        let mut state = App::default();
        let callback = app.display().sync(&q, ());
        app.flush().unwrap();
        let attach = |c: &Connection| {
            // SAFETY: both original connections outlive their guest sessions.
            unsafe {
                Session::from_display(c.backend().display_ptr().cast(), Duration::from_secs(2))
                    .unwrap()
            }
        };
        let mut session = attach(&app);
        let mut unrelated = attach(&other);
        assert_eq!(state.0, 0);
        queue.dispatch_pending(&mut state).unwrap();
        assert_eq!(state.0, 1);
        assert!(!callback.is_alive());
        let egl = wayland_sys::egl::wayland_egl_option().expect("libwayland-egl.so.1");
        // SAFETY: wl_surface and wl_display are live throughout both
        // native destruction orders. No compositor or GPU buffers submitted.
        unsafe {
            let native = (egl.wl_egl_window_create)(surface.id().as_ptr(), 640, 480);
            assert!(!native.is_null());
            assert_eq!(
                unrelated.register(native.cast(), 1, false),
                Err(Error::WrongDisplay)
            );
            let id = session.register(native.cast(), 1, false).unwrap();
            (egl.wl_egl_window_resize)(native, 1280, 960, 2, 4);
            session.set_scale(id, 2).unwrap();
            let geo = session.geometry(id).unwrap();
            assert_eq!(geo.logical(), Ok([640, 480]));
            assert_eq!(geo.offset, [2, 4]);
            session.detach(id);
            (egl.wl_egl_window_resize)(native, 320, 240, 0, 0);
            let fresh = session.register(native.cast(), 1, false).unwrap();
            assert_ne!(id, fresh);
            assert_eq!(session.geometry(fresh).unwrap().pixels, [320, 240]);
            (egl.wl_egl_window_destroy)(native);
            assert_eq!(session.geometry(fresh), Err(Error::BadWindow));
        }
        drop(session);
        drop(unrelated);
        surface.destroy();
        queue.roundtrip(&mut state).unwrap();
    }
}
