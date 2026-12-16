//! One private event selection per surface. Frame polling never waits for
//! an X reply. A completed flip can still own its pixmap until a later flip.
use super::*;
use events::{Listener, Notice};
use native::{Reply, Signal};
use std::{collections::HashMap, time::Instant};

struct Resource {
    conn: Arc<XCBConnection>,
    id: u32,
    fence: bool,
}
impl Resource {
    fn new(c: &Arc<XCBConnection>, fence: bool) -> Result<Self> {
        Ok(Self {
            conn: c.clone(),
            id: c.generate_id().map_err(|_| OOM)?,
            fence,
        })
    }
}
impl Drop for Resource {
    fn drop(&mut self) {
        let c = self.conn.as_ref();
        let result = if self.fence {
            sync::destroy_fence(c, self.id)
        } else {
            xproto::free_pixmap(c, self.id)
        };
        if let Ok(request) = result {
            request.ignore_error();
        }
        let _ = c.flush();
    }
}

struct Flight {
    serial: u32,
    ack: Option<Reply>,
    complete: bool,
    idle: bool,
}

pub(super) struct Image {
    pixmap: Resource,
    fence: Resource,
    signal: Arc<Signal>,
    size: [u32; 2],
    flight: Option<Flight>,
    stale: bool,
    retired: bool,
}
impl Image {
    pub fn new(
        c: &Arc<XCBConnection>,
        window: u32,
        depth: u8,
        size: [u32; 2],
        fd: OwnedFd,
        stride: u32,
    ) -> Result<Self> {
        let pixmap = Resource::new(c, false)?;
        let create = dri3::pixmap_from_buffers(
            c.as_ref(),
            pixmap.id,
            window,
            size[0] as u16,
            size[1] as u16,
            stride,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            depth,
            32,
            0,
            vec![fd],
        )
        .map_err(|_| FORMAT)?;
        checked(c, create)?;
        let (signal, fd) = Signal::create()?;
        let fence = Resource::new(c, true)?;
        checked(
            c,
            dri3::fence_from_fd(c.as_ref(), window, fence.id, false, fd).map_err(|_| LOST)?,
        )?;
        Ok(Self {
            pixmap,
            fence,
            signal: Arc::new(signal),
            size,
            flight: None,
            stale: false,
            retired: false,
        })
    }

    fn notify(&mut self, event: Notice) {
        if let Notice::Resize(extent) = event {
            self.stale |= extent != self.size;
        }
        if let Some(flight) = &mut self.flight {
            match event {
                Notice::Complete(s) if s == flight.serial => flight.complete = true,
                Notice::Idle(s, p, f)
                    if (s, p, f) == (flight.serial, self.pixmap.id, self.fence.id) =>
                {
                    flight.idle = true
                }
                _ => (),
            }
        }
    }

    fn reap(&mut self) -> Result {
        if let Some(flight) = &mut self.flight {
            if let Some(ack) = &mut flight.ack
                && ack.poll()?.is_some()
            {
                flight.ack = None;
            }
            if flight.ack.is_none() && flight.complete && flight.idle && self.signal.triggered() {
                self.flight = None;
            }
        }
        Ok(())
    }

    fn issue(&mut self, window: u32, wait: u32) -> Result {
        let c = &self.pixmap.conn;
        let serial = events::next_serial()?;
        self.signal.reset();
        let cookie = present::pixmap(
            c.as_ref(),
            window,
            self.pixmap.id,
            serial,
            0,
            0,
            0,
            0,
            0,
            wait,
            self.fence.id,
            0,
            0,
            0,
            0,
            &[],
        )
        .map_err(|_| LOST)?;
        let ack = Reply::new(c, cookie.sequence_number())?;
        // Transfer the sequence to Reply, which consumes the checked error
        // or discards it on teardown. It must never reach application events.
        std::mem::forget(cookie);
        self.flight = Some(Flight {
            serial,
            ack: Some(ack),
            complete: false,
            idle: false,
        });
        Ok(())
    }
}

pub(super) struct State {
    conn: Arc<XCBConnection>,
    window: u32,
    visual: Visual,
    images: HashMap<u64, Image>,
    probe: Option<(Option<u64>, Reply)>,
    validated: Option<u64>,
    last: Instant,
    lost: bool,
    // Drop the selection after frame resources so the deselect round-trip
    // covers their free requests too. The X server owns its own dma-buf
    // references while any outstanding display operation still needs them.
    listener: Listener,
}

impl State {
    pub fn new(c: &Arc<XCBConnection>, window: u32, visual: Visual) -> Result<Self> {
        let version = present::query_version(c.as_ref(), 1, 2).map_err(|_| LOST)?;
        if answer(c, version)?.major_version < 1 {
            return Err(LOST);
        }
        let listener = Listener::new(c, window)?;
        Ok(Self {
            conn: c.clone(),
            window,
            visual,
            images: HashMap::new(),
            probe: None,
            validated: None,
            last: Instant::now(),
            lost: false,
            listener,
        })
    }

    pub fn register(&mut self, key: u64, image: Image) -> Result {
        self.progress()?;
        // Includes retired pixmaps still awaiting server release. Repeated
        // replacement cannot grow a window's outstanding resources forever.
        if self.images.len() >= 64 {
            return Err(OOM);
        }
        if self.images.contains_key(&key) {
            return Err(STALE);
        }
        self.images.try_reserve(1).map_err(|_| OOM)?;
        self.images.insert(key, image);
        Ok(())
    }

    fn geometry(&mut self, key: Option<u64>) -> Result {
        let cookie = xproto::get_geometry(self.conn.as_ref(), self.window).map_err(|_| LOST)?;
        let reply = Reply::new(&self.conn, cookie.sequence_number())?;
        std::mem::forget(cookie);
        self.probe = Some((key, reply));
        self.conn.flush().map_err(|_| LOST)
    }

    fn drain(&mut self) -> Result {
        if self.lost {
            return Err(LOST);
        }
        if let Some((key, probe)) = &mut self.probe
            && let Some(bytes) = probe.poll()?
        {
            let short = |i| u16::from_ne_bytes([bytes[i], bytes[i + 1]]) as u32;
            let root = u32::from_ne_bytes(bytes[8..12].try_into().unwrap());
            if bytes[0] != 1 || bytes[1] != self.visual.depth || root != self.visual.root {
                return Err(LOST);
            }
            let size = [short(16), short(18)];
            for image in self.images.values_mut() {
                image.stale |= image.size != size;
            }
            self.validated = *key;
            self.probe = None;
            self.last = Instant::now();
        }
        self.listener.drain(|notice| {
            for image in self.images.values_mut() {
                image.notify(notice);
            }
        })?;
        for image in self.images.values_mut() {
            image.reap()?;
        }
        self.images.retain(|_, i| !i.retired || i.flight.is_some());
        Ok(())
    }

    fn progress(&mut self) -> Result {
        let result = self.drain();
        self.lost |= result.is_err();
        result
    }

    fn image(&self, key: u64) -> Result<&Image> {
        self.images
            .get(&key)
            .filter(|i| !i.retired && !i.stale)
            .ok_or(STALE)
    }

    fn health(&mut self) -> Result {
        // The Present extension has no DestroyNotify. Probe the drawable
        // without selecting normal events on the application's connection.
        if self.probe.is_none() && self.last.elapsed() >= Duration::from_millis(50) {
            self.geometry(None)?;
        }
        Ok(())
    }

    pub(super) fn pump(&mut self) -> Result {
        self.progress()?;
        if !self.images.is_empty() {
            self.health()?;
        }
        Ok(())
    }
    pub(super) fn paced(&self) -> bool {
        self.images
            .values()
            .any(|i| i.flight.as_ref().is_some_and(|f| !f.complete))
    }
    pub(super) fn snapshot(&self, key: u64) -> Option<(bool, bool)> {
        self.images.get(&key).map(|i| (i.flight.is_some(), i.stale))
    }
    #[cfg(test)]
    pub fn status(&mut self, frame: Frame) -> Result {
        self.progress()?;
        if self.image(frame.key)?.size != frame.size {
            return Err(STALE);
        }
        self.health()
    }

    pub fn present(&mut self, key: u64) -> Result {
        self.progress()?;
        if self.image(key)?.flight.is_some()
            || self
                .images
                .values()
                .any(|image| image.flight.as_ref().is_some_and(|f| !f.complete))
        {
            self.health()?;
            return Err(vk::Result::NOT_READY);
        }
        if self.validated != Some(key) || self.probe.is_some() {
            if self.probe.is_none() {
                self.geometry(Some(key))?;
            }
            return Err(vk::Result::NOT_READY);
        }
        self.validated = None;
        self.images
            .get_mut(&key)
            .ok_or(STALE)?
            .issue(self.window, 0)?;
        // The trailing reply lets libxcb distinguish successful checked
        // void requests from those that have not reached the server yet.
        if self.geometry(None).is_err() {
            self.lost = true;
            return Err(LOST);
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn released(&mut self, key: u64) -> Result<bool> {
        self.progress()?;
        let available = self.image(key)?.flight.is_none();
        self.health()?;
        Ok(available)
    }

    pub fn retire(&mut self, key: u64) {
        if let Some(image) = self.images.get_mut(&key) {
            image.retired = true;
        }
        let _ = self.progress();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;
    use x11rb::connection::RequestConnection;

    // Xvfb has Present and SYNC but no DRI3. Pair a server-created pixmap
    // and XSync fence with an independent shared-memory fence. This tests
    // both halves of release without presenting a fake dma-buf to X.
    fn fixture(c: &Arc<XCBConnection>, window: u32, visual: Visual) -> Image {
        let pixmap = Resource::new(c, false).unwrap();
        let fence = Resource::new(c, true).unwrap();
        xproto::create_pixmap(c.as_ref(), visual.depth, pixmap.id, window, 48, 48)
            .unwrap()
            .check()
            .unwrap();
        sync::create_fence(c.as_ref(), window, fence.id, false)
            .unwrap()
            .check()
            .unwrap();
        let (signal, fd) = Signal::create().unwrap();
        drop(fd);
        assert!(!signal.triggered());
        Image {
            pixmap,
            fence,
            signal: Arc::new(signal),
            size: [48, 48],
            flight: None,
            retired: false,
            stale: false,
        }
    }

    #[track_caller]
    fn until(mut predicate: impl FnMut() -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !predicate() {
            assert!(Instant::now() < deadline, "no Xvfb progress");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn worker_transport(app: &Arc<XCBConnection>, window: u32, visual: Visual) {
        let mut server = Server::new(app, window, visual).unwrap();
        assert_ne!(server.conn.as_raw_fd(), app.as_raw_fd());
        sync::initialize(server.conn.as_ref(), 3, 1)
            .unwrap()
            .reply()
            .unwrap();
        let first = fixture(&server.conn, window, visual);
        let release = first.signal.clone();
        let retired = first.pixmap.id;
        let second = fixture(&server.conn, window, visual);
        let again = second.signal.clone();
        let idle = second.fence.id;
        sync::initialize(app.as_ref(), 3, 1)
            .unwrap()
            .reply()
            .unwrap();
        server.state.register(41, first).unwrap();
        server.state.register(42, second).unwrap();
        let surface = worker::Surface::for_test(server, [41, 42]);
        let current = Frame {
            mode: vk::PresentModeKHR::FIFO,
            key: 42,
            size: [48, 48],
            format: visual.format,
            alpha: Alpha::OPAQUE,
        };
        until(|| surface.present(41).is_ok());
        // CompleteNotify releases FIFO pacing while the first image is
        // still held by its independent shared-memory fence.
        until(|| surface.present(42).is_ok());
        assert_eq!(surface.released(41), Ok(false));
        surface.retire(41);
        assert!(
            xproto::get_geometry(app.as_ref(), retired)
                .unwrap()
                .reply()
                .is_ok()
        );
        release.trigger();
        until(|| {
            xproto::get_geometry(app.as_ref(), retired)
                .unwrap()
                .reply()
                .is_err()
        });
        // present(42) only queues the request. The worker can retire 41
        // before it issues 42, and issue() resets the shared-memory fence.
        // Mirror the second server fence only after X has released its
        // pixmap. Observe it from the test client, never the worker socket.
        until(|| {
            sync::query_fence(app.as_ref(), idle)
                .unwrap()
                .reply()
                .unwrap()
                .triggered
        });
        assert_eq!(surface.released(42), Ok(false));
        again.trigger();
        until(|| surface.released(42) == Ok(true));
        // Stall the worker in a real X reply wait on the private socket.
        // No GPU/acquire-facing method may send, flush or await a reply.
        surface.stall_for_test();
        let start = Instant::now();
        assert!(surface.status(current).is_ok());
        assert_eq!(surface.released(42), Ok(true));
        assert_eq!(surface.present(42), Ok(()));
        assert_eq!(surface.present(42), Err(vk::Result::NOT_READY));
        surface.retire(42);
        assert!(start.elapsed() < Duration::from_millis(250));
        drop(surface);
        assert!(start.elapsed() < TIMEOUT);
        xproto::get_input_focus(app.as_ref())
            .unwrap()
            .reply()
            .unwrap();
    }

    #[test]
    #[ignore = "dedicated Xvfb only, no DRI3 device"]
    fn xvfb_private_present_events_release_and_borrowed_display_lifetime() {
        assert_eq!(std::env::var("G31_TEST_XVFB").as_deref(), Ok("1"));
        assert!(xcb_available() && xlib_available());
        let (connection, n) = XCBConnection::connect(None).unwrap();
        let app = Arc::new(connection);
        assert!(
            app.extension_information(dri3::X11_EXTENSION_NAME)
                .unwrap()
                .is_none()
        );
        let root = &app.setup().roots[n];
        let window = app.generate_id().unwrap();
        let mask =
            xproto::CreateWindowAux::default().event_mask(xproto::EventMask::STRUCTURE_NOTIFY);
        xproto::create_window(
            app.as_ref(),
            root.root_depth,
            window,
            root.root,
            0,
            0,
            48,
            48,
            0,
            xproto::WindowClass::INPUT_OUTPUT,
            root.root_visual,
            &mask,
        )
        .unwrap()
        .check()
        .unwrap();
        xproto::map_window(app.as_ref(), window)
            .unwrap()
            .check()
            .unwrap();
        let raw = app.get_raw_xcb_connection();
        let render = Render {
            api: unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, 0) }.unwrap(),
            device: std::ptr::null_mut(),
        };
        unsafe {
            assert!(!xcb_support(&render, raw, root.root_visual));
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(raw)
                .window(window);
            let platform = xcb_create(&info).unwrap();
            assert!(platform.caps(&render).is_err());
            let (_, fd) = Signal::create().unwrap();
            let file = fd.as_raw_fd();
            let frame = Frame {
                mode: vk::PresentModeKHR::FIFO,
                key: 33,
                size: [48, 48],
                format: vk::Format::B8G8R8A8_UNORM,
                alpha: Alpha::OPAQUE,
            };
            assert!(platform.register(frame, fd, 192).is_err());
            assert_eq!(libc::fcntl(file, libc::F_GETFD), -1);
            drop(platform);
            assert!(xcb_create(&info.window(0)).is_err());
            // The opt-in Xvfb test runs alone. Repeated registration and
            // rejection must close both the socket and its interrupt fd.
            #[cfg(target_os = "linux")]
            {
                let descriptors = || std::fs::read_dir("/proc/self/fd").unwrap().count();
                let before = descriptors();
                for _ in 0..8 {
                    let tmp = xcb_create(&info).unwrap();
                    let (_, fd) = Signal::create().unwrap();
                    assert!(tmp.register(frame, fd, 192).is_err());
                    drop(tmp);
                }
                assert_eq!(descriptors(), before);
            }
        }
        native::with_display(|display| unsafe {
            assert!(!xlib_support(&render, display, root.root_visual));
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(display)
                .window(window.into());
            let platform = xlib_create(&info).unwrap();
            assert!(platform.caps(&render).is_err());
            drop(platform);
        });

        let (conn, abort) = local::open(&app).unwrap();
        assert_ne!(conn.as_raw_fd(), app.as_raw_fd());
        assert_ne!(conn.setup().resource_id_base, app.setup().resource_id_base);
        let private_visual = visual(&conn, root.root_visual).unwrap();
        assert_eq!(
            compatible(&conn, &abort, private_visual, window, 0),
            Err(FORMAT)
        );
        sync::initialize(conn.as_ref(), 3, 1)
            .unwrap()
            .reply()
            .unwrap();
        let (visual, size) = describe(&conn, window).unwrap();
        assert_eq!(size, [48, 48]);
        worker_transport(&app, window, visual);
        let mut state = State::new(&conn, window, visual).unwrap();
        let wait = Resource::new(&conn, true).unwrap();
        sync::create_fence(conn.as_ref(), window, wait.id, false)
            .unwrap()
            .check()
            .unwrap();
        state.register(7, fixture(&conn, window, visual)).unwrap();
        state.register(8, fixture(&conn, window, visual)).unwrap();
        let current = Frame {
            mode: vk::PresentModeKHR::FIFO,
            key: 8,
            size: [48, 48],
            format: visual.format,
            alpha: Alpha::OPAQUE,
        };
        assert!(state.status(current).is_ok());
        assert_eq!(
            state.status(Frame {
                size: [64, 36],
                ..current
            }),
            Err(STALE)
        );
        assert_eq!(
            state.register(7, fixture(&conn, window, visual)),
            Err(STALE)
        );
        let first = state.images.get_mut(&7).unwrap();
        first.issue(window, wait.id).unwrap();
        let serial = first.flight.as_ref().unwrap().serial;
        let fence = first.fence.id;
        let pixmap = first.pixmap.id;
        first.notify(Notice::Complete(serial + 1));
        first.notify(Notice::Idle(serial, pixmap + 1, fence));
        first.notify(Notice::Idle(serial, pixmap, fence + 1));
        let pending = first.flight.as_ref().unwrap();
        assert!(!pending.complete && !pending.idle);
        state.geometry(None).unwrap();
        assert_eq!(state.present(8), Err(vk::Result::NOT_READY));
        assert_eq!(state.released(7), Ok(false));
        state.retire(7);
        assert!(state.images.contains_key(&7));

        sync::trigger_fence(conn.as_ref(), wait.id)
            .unwrap()
            .check()
            .unwrap();
        until(|| {
            state.progress().unwrap();
            let flight = state.images[&7].flight.as_ref().unwrap();
            flight.complete && flight.idle && flight.ack.is_none()
        });
        assert!(
            sync::query_fence(conn.as_ref(), fence)
                .unwrap()
                .reply()
                .unwrap()
                .triggered
        );
        // Neither complete nor idle alone, nor even both without the
        // independent release fence, can retire a submitted frame.
        assert!(state.images.contains_key(&7));
        state.images[&7].signal.trigger();
        state.progress().unwrap();
        assert!(!state.images.contains_key(&7));
        assert!(
            xproto::get_geometry(conn.as_ref(), pixmap)
                .unwrap()
                .reply()
                .is_err()
        );
        until(|| match state.present(8) {
            Ok(()) => true,
            Err(vk::Result::NOT_READY) => false,
            Err(e) => panic!("unexpected Present result {e:?}"),
        });
        until(|| {
            state.progress().unwrap();
            let flight = state.images[&8].flight.as_ref().unwrap();
            flight.complete && flight.idle
        });
        assert_eq!(state.released(8), Ok(false));
        assert_eq!(state.present(8), Err(vk::Result::NOT_READY));
        let second = &state.images[&8];
        assert_ne!(second.flight.as_ref().unwrap().serial, serial);
        second.signal.trigger();
        until(|| state.released(8).unwrap());
        xproto::configure_window(
            conn.as_ref(),
            window,
            &xproto::ConfigureWindowAux::default().width(64).height(36),
        )
        .unwrap()
        .check()
        .unwrap();
        until(|| state.status(current) == Err(STALE));
        assert_eq!(state.present(8), Err(STALE));
        assert_eq!(describe(&conn, window).unwrap().1, [64, 36]);
        xproto::destroy_window(conn.as_ref(), window)
            .unwrap()
            .check()
            .unwrap();
        assert!(describe(&conn, window).is_err());
        state.geometry(None).unwrap();
        until(|| state.progress() == Err(LOST));
        drop(state);
        drop(wait);
        drop(conn);
        // The original connection remains open and all application events
        // are still on its queue. No Present notification escapes to it.
        xproto::get_input_focus(app.as_ref())
            .unwrap()
            .reply()
            .unwrap();
        let mut ordinary = [false; 3];
        while let Some(event) = app.poll_for_event().unwrap() {
            use x11rb::protocol::Event;
            match event {
                Event::MapNotify(e) if e.window == window => ordinary[0] = true,
                Event::ConfigureNotify(e) if e.window == window => ordinary[1] = true,
                Event::DestroyNotify(e) if e.window == window => ordinary[2] = true,
                Event::PresentCompleteNotify(_)
                | Event::PresentIdleNotify(_)
                | Event::PresentConfigureNotify(_) => panic!("private Present event escaped"),
                _ => (),
            }
        }
        assert_eq!(ordinary, [true; 3]);
    }
}
