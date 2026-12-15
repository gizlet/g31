//! Request Present feedback on a private XGE queue. Never consume events
//! from Xlib's default queue. A completion describes presentation and timing,
//! while an idle record identifies one exact pixmap ownership transfer.
use super::{
    P,
    x11::{Client, Library, lock},
};
use std::{
    collections::HashMap,
    ptr::null_mut,
    sync::{Arc, Mutex, OnceLock, Weak},
};
use x11rb::{
    connection::{Connection, RequestConnection},
    protocol::present,
    xcb_ffi::XCBConnection,
};

type Register = unsafe extern "C" fn(P, P, u32, *mut u32) -> P;
type Poll = unsafe extern "C" fn(P, P) -> P;
type Unregister = unsafe extern "C" fn(P, P);

struct Events {
    register: Register,
    poll: Poll,
    unregister: Unregister,
    present_id: usize,
    _xcb: Library,
    _present: Library,
}
impl Events {
    fn load() -> Option<Self> {
        let xcb = Library::load(c"libxcb.so.1")?;
        let present = Library::load(c"libxcb-present.so.0")?;
        // SAFETY: exact libxcb special-event signatures from xcb.h and
        // xcb_present_id (the extension descriptor, not a function).
        unsafe {
            Some(Self {
                register: std::mem::transmute::<P, Register>(
                    xcb.lookup(c"xcb_register_for_special_xge")?,
                ),
                poll: std::mem::transmute::<P, Poll>(xcb.lookup(c"xcb_poll_for_special_event")?),
                unregister: std::mem::transmute::<P, Unregister>(
                    xcb.lookup(c"xcb_unregister_for_special_event")?,
                ),
                present_id: present.lookup(c"xcb_present_id")? as usize,
                _xcb: xcb,
                _present: present,
            })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub mode: u8,
    pub ust: u64,
    pub msc: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Complete(u32, Completion),
    Idle {
        serial: u32,
        pixmap: u32,
        fence: u32,
    },
}

fn decode(bytes: &[u8], opcode: u8, eid: u32, window: u32) -> Option<Event> {
    let head = bytes.first_chunk::<36>()?;
    let word = |at: usize| u32::from_ne_bytes(head[at..at + 4].try_into().unwrap());
    if head[0] != 35 || head[1] != opcode || word(12) != eid || word(16) != window {
        return None;
    }
    let serial = word(20);
    match u16::from_ne_bytes([head[8], head[9]]) {
        1 if word(4) == 2 && head[10] == 0 && head[11] <= 3 => {
            let full = bytes.first_chunk::<44>()?;
            // XCB inserts full_sequence at offset 32. MSC is packed and
            // unaligned, unlike the contiguous fields of the wire packet.
            Some(Event::Complete(
                serial,
                Completion {
                    mode: head[11],
                    ust: u64::from_ne_bytes(full[24..32].try_into().unwrap()),
                    msc: u64::from_ne_bytes(full[36..44].try_into().unwrap()),
                },
            ))
        }
        2 if word(4) == 0 => Some(Event::Idle {
            serial,
            pixmap: word(24),
            fence: word(28),
        }),
        _ => None,
    }
}

#[derive(Default, Debug)]
pub struct Feedback {
    serial: u32,
    pixmap: u32,
    fence: u32,
    pub completed: Option<Completion>,
    pub idle: bool,
}
impl Feedback {
    pub fn new(serial: u32, pixmap: u32, fence: u32) -> Self {
        Self {
            serial,
            pixmap,
            fence,
            ..Default::default()
        }
    }
    pub fn apply(&mut self, event: Event) {
        match event {
            Event::Complete(serial, c) if serial == self.serial && self.completed.is_none() => {
                self.completed = Some(c)
            }
            Event::Idle {
                serial,
                pixmap,
                fence,
            } if (serial, pixmap, fence) == (self.serial, self.pixmap, self.fence) => {
                self.idle = true
            }
            _ => {}
        }
    }
}

struct Registration {
    api: &'static Events,
    queue: usize,
    window: u32,
}

impl Registration {
    fn close(self, conn: &XCBConnection, eid: u32) {
        // Wait for server acknowledgement before removing the private queue.
        // A destroyed application window may already have lost its selection.
        if let Ok(req) = present::select_input(conn, eid, self.window, present::EventMask::NO_EVENT)
        {
            let _ = req.check();
        }
        // SAFETY: the display registry owns the queue exclusively and removes
        // each registration exactly once, even if TLS outlives XCloseDisplay.
        unsafe { (self.api.unregister)(conn.get_raw_xcb_connection(), self.queue as P) }
    }
}

#[derive(Default)]
struct State {
    queues: HashMap<u32, Registration>,
    serial: u32,
    closed: bool,
}

#[derive(Default)]
pub struct Subscriptions(Mutex<State>);
impl Subscriptions {
    /// X11 resources may be released from TLS after Xlib started closing
    /// the display. Pin its transport for the checked destroy request.
    pub fn connected(&self) -> Option<impl Drop + '_> {
        let state = lock(&self.0);
        (!state.closed).then_some(state)
    }

    pub fn shutdown(&self, conn: &XCBConnection) {
        let mut state = lock(&self.0);
        state.closed = true;
        for (eid, reg) in state.queues.drain() {
            reg.close(conn, eid);
        }
    }
}

pub struct Listener {
    owner: Weak<Client>,
    opcode: u8,
    eid: u32,
    window: u32,
}

impl Listener {
    pub fn create(c: &Arc<Client>, window: u32) -> Option<Self> {
        static API: OnceLock<Option<Events>> = OnceLock::new();
        let api = API.get_or_init(Events::load).as_ref()?;
        let mut state = lock(&c.subscriptions.0);
        if state.closed {
            return None;
        }
        state.queues.try_reserve(1).ok()?;
        let opcode = c
            .conn
            .extension_information(present::X11_EXTENSION_NAME)
            .ok()??
            .major_opcode;
        let eid = c.conn.generate_id().ok()?;
        if state.queues.contains_key(&eid) {
            return None;
        }
        // SAFETY: libxcb owns the borrowed Xlib connection. Each listener
        // reserves its own XID, without an optional client timestamp pointer.
        let queue = unsafe {
            (api.register)(
                c.conn.get_raw_xcb_connection(),
                api.present_id as P,
                eid,
                null_mut(),
            )
        };
        if queue.is_null() {
            return None;
        }
        let reg = Registration {
            api,
            queue: queue as usize,
            window,
        };
        let mask = present::EventMask::COMPLETE_NOTIFY | present::EventMask::IDLE_NOTIFY;
        if !present::select_input(&c.conn, eid, window, mask).is_ok_and(|req| req.check().is_ok()) {
            reg.close(&c.conn, eid);
            return None;
        }
        state.queues.insert(eid, reg);
        Some(Self {
            owner: Arc::downgrade(c),
            opcode,
            eid,
            window,
        })
    }

    pub fn next_serial(&self) -> Option<u32> {
        // Present reports to every active selection on the underlying X
        // window. A replacement GLX drawable can receive its predecessor's
        // late CompleteNotify, which contains a serial but no pixmap or fence.
        let c = self.owner.upgrade()?;
        let mut state = lock(&c.subscriptions.0);
        state.queues.get(&self.eid)?;
        state.serial = state.serial.checked_add(1)?;
        Some(state.serial)
    }

    pub fn dispatch(&self, mut apply: impl FnMut(Event)) -> Option<()> {
        let c = self.owner.upgrade()?;
        let state = lock(&c.subscriptions.0);
        let reg = state.queues.get(&self.eid)?;
        let raw = c.conn.get_raw_xcb_connection();
        // A bounded queue drain keeps an unexpected event flood from
        // monopolizing the calling thread.
        for _ in 0..64 {
            // SAFETY: the registry guard pins this queue through the poll.
            let p = unsafe { (reg.api.poll)(raw, reg.queue as P) }.cast::<u8>();
            if p.is_null() {
                return c.conn.has_error().is_none().then_some(());
            }
            // SAFETY: XCB allocates 36 bytes for all events, plus 4*length
            // for an XGE event. Reject unknown lengths without reading them.
            let event = unsafe {
                let head = std::slice::from_raw_parts(p, 36);
                let length = u32::from_ne_bytes(head[4..8].try_into().unwrap());
                let n = if head[0] == 35 && length == 2 { 44 } else { 36 };
                let event = decode(
                    std::slice::from_raw_parts(p, n),
                    self.opcode,
                    self.eid,
                    self.window,
                );
                libc::free(p.cast());
                event
            };
            if let Some(event) = event {
                apply(event);
            }
        }
        Some(())
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if let Some(c) = self.owner.upgrade() {
            let mut state = lock(&c.subscriptions.0);
            if let Some(reg) = state.queues.remove(&self.eid) {
                reg.close(&c.conn, self.eid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completions_do_not_grant_reuse_or_accept_a_different_serial() {
        let mut feedback = Feedback::new(0, 22, 40);
        let complete = Completion {
            mode: 1,
            ust: 123,
            msc: 99,
        };
        feedback.apply(Event::Complete(u32::MAX, complete));
        assert!(feedback.completed.is_none());
        feedback.apply(Event::Complete(0, complete));
        feedback.apply(Event::Complete(
            0,
            Completion {
                mode: 2,
                ..complete
            },
        ));
        assert_eq!(feedback.completed, Some(complete));
        assert!(!feedback.idle);
        for (serial, pixmap, fence) in [(1, 22, 40), (0, 21, 40), (0, 22, 41)] {
            feedback.apply(Event::Idle {
                serial,
                pixmap,
                fence,
            });
            assert!(!feedback.idle);
        }
        feedback.apply(Event::Idle {
            serial: 0,
            pixmap: 22,
            fence: 40,
        });
        assert!(feedback.idle);
    }

    #[test]
    fn xge_full_sequence_is_not_part_of_the_msc() {
        let mut bytes = [0u8; 44];
        bytes[..2].copy_from_slice(&[35, 111]);
        bytes[4..8].copy_from_slice(&2u32.to_ne_bytes());
        bytes[8..10].copy_from_slice(&1u16.to_ne_bytes());
        bytes[12..16].copy_from_slice(&5u32.to_ne_bytes());
        bytes[16..20].copy_from_slice(&71u32.to_ne_bytes());
        bytes[20..24].copy_from_slice(&6u32.to_ne_bytes());
        bytes[24..32].copy_from_slice(&100u64.to_ne_bytes());
        bytes[32..36].copy_from_slice(&u32::MAX.to_ne_bytes());
        bytes[36..44].copy_from_slice(&312u64.to_ne_bytes());
        assert_eq!(
            decode(&bytes, 111, 5, 71),
            Some(Event::Complete(
                6,
                Completion {
                    mode: 0,
                    ust: 100,
                    msc: 312
                }
            ))
        );
        assert!(decode(&bytes, 111, 4, 71).is_none());
        assert!(decode(&bytes, 111, 5, 10).is_none());
        assert!(decode(&bytes, 115, 5, 71).is_none());
        for n in 0..44 {
            assert!(decode(&bytes[..n], 111, 5, 71).is_none())
        }
    }

    #[test]
    #[ignore = "requires a dedicated Xvfb. Exercises Present and Sync, not G31 or DRI3"]
    fn private_xge_queue_preserves_application_events() {
        use std::time::{Duration, Instant};
        use x11rb::{
            protocol::{sync, xproto},
            xcb_ffi::{XCBConnection, load_libxcb},
        };
        load_libxcb().unwrap();
        let (conn, index) = XCBConnection::connect(None).unwrap();
        let c = Client::fixture(conn);
        let conn = &c.conn;
        let screen = &conn.setup().roots[index];
        let window = conn.generate_id().unwrap();
        let pixmap = conn.generate_id().unwrap();
        let fence = conn.generate_id().unwrap();
        let wait = conn.generate_id().unwrap();
        present::query_version(conn, 1, 2).unwrap().reply().unwrap();
        sync::initialize(conn, 3, 1).unwrap().reply().unwrap();
        let attrs =
            xproto::CreateWindowAux::default().event_mask(xproto::EventMask::STRUCTURE_NOTIFY);
        xproto::create_window(
            conn,
            screen.root_depth,
            window,
            screen.root,
            0,
            0,
            48,
            48,
            0,
            xproto::WindowClass::INPUT_OUTPUT,
            screen.root_visual,
            &attrs,
        )
        .unwrap()
        .check()
        .unwrap();
        let listener = Listener::create(&c, window).unwrap();
        xproto::map_window(conn, window).unwrap().check().unwrap();
        xproto::create_pixmap(conn, screen.root_depth, pixmap, window, 48, 48)
            .unwrap()
            .check()
            .unwrap();
        for f in [fence, wait] {
            sync::create_fence(conn, window, f, false)
                .unwrap()
                .check()
                .unwrap();
        }
        let mut feedback = Feedback::new(19, pixmap, fence);
        present::pixmap(
            conn,
            window,
            pixmap,
            19,
            0,
            0,
            0,
            0,
            0,
            wait,
            fence,
            0,
            0,
            0,
            0,
            &[],
        )
        .unwrap()
        .check()
        .unwrap();
        listener.dispatch(|event| feedback.apply(event)).unwrap();
        assert!(feedback.completed.is_none() && !feedback.idle);
        sync::trigger_fence(conn, wait).unwrap().check().unwrap();
        let start = Instant::now();
        while !feedback.idle || feedback.completed.is_none() {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "missing Present event {feedback:?}"
            );
            xproto::get_input_focus(conn).unwrap().reply().unwrap();
            listener.dispatch(|event| feedback.apply(event)).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        eprintln!("private Present events {feedback:?}");
        assert!(
            sync::query_fence(conn, fence)
                .unwrap()
                .reply()
                .unwrap()
                .triggered
        );

        drop(listener);
        assert!(lock(&c.subscriptions.0).queues.is_empty());
        // A failed selection also rolls back registration.
        assert!(Listener::create(&c, pixmap).is_none());
        assert!(lock(&c.subscriptions.0).queues.is_empty());

        let glx = c.screen(index as i32).unwrap();
        let config = glx
            .configs
            .iter()
            .find(|cfg| cfg.visual == screen.root_visual)
            .unwrap();
        let make = || crate::drawable::lookup(&c, &glx, config, window).unwrap();
        let draw = make();
        let rebind = make();
        assert!(Arc::ptr_eq(&draw, &rebind));
        let old = lock(&draw)
            .targets
            .listen(&c, window)
            .unwrap()
            .next_serial()
            .unwrap();
        for f in [fence, wait] {
            sync::reset_fence(conn, f).unwrap().check().unwrap();
        }
        present::pixmap(
            conn,
            window,
            pixmap,
            old,
            0,
            0,
            0,
            0,
            0,
            wait,
            fence,
            0,
            0,
            0,
            0,
            &[],
        )
        .unwrap()
        .check()
        .unwrap();
        drop(draw);
        assert_eq!(lock(&c.subscriptions.0).queues.len(), 1);
        // The application keeps the underlying X window alive. Deleting its
        // last GLX reference must deselect before the blocked flip retires.
        drop(rebind);
        assert!(lock(&c.subscriptions.0).queues.is_empty());
        let replacement = make();
        let mut target = lock(&replacement);
        let listener = target.targets.listen(&c, window).unwrap();
        let new = listener.next_serial().unwrap();
        assert_ne!(old, new);
        let mut other = Feedback::new(new, pixmap, fence);
        sync::trigger_fence(conn, wait).unwrap().check().unwrap();
        let start = Instant::now();
        while !sync::query_fence(conn, fence)
            .unwrap()
            .reply()
            .unwrap()
            .triggered
        {
            assert!(start.elapsed() < Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(1));
        }
        listener.dispatch(|event| other.apply(event)).unwrap();
        assert!(other.completed.is_none() && !other.idle);

        // Emulate XCloseDisplay while a thread retains a current drawable.
        c.subscriptions.shutdown(conn);
        assert!(listener.dispatch(|_| unreachable!()).is_none());
        assert!(listener.next_serial().is_none());
        assert!(Listener::create(&c, window).is_none());
        c.subscriptions.shutdown(conn);
        drop(target);
        drop(replacement);
        assert!(lock(&c.subscriptions.0).queues.is_empty());
        // Only the fixture owns this X connection. The driver never reads
        // the application queue. Its MapNotify must still be present.
        let mut mapped = false;
        while let Some(event) = conn.poll_for_event().unwrap() {
            match event {
                x11rb::protocol::Event::MapNotify(e) => mapped |= e.window == window,
                x11rb::protocol::Event::PresentCompleteNotify(_)
                | x11rb::protocol::Event::PresentIdleNotify(_) => {
                    panic!("driver event leaked to application")
                }
                _ => (),
            }
        }
        assert!(mapped);
        for f in [fence, wait] {
            sync::destroy_fence(conn, f).unwrap().check().unwrap();
        }
        xproto::free_pixmap(conn, pixmap).unwrap().check().unwrap();
        xproto::destroy_window(conn, window)
            .unwrap()
            .check()
            .unwrap();
        close_with_live_listener();
    }

    fn close_with_live_listener() {
        let x = Library::load(c"libX11.so.6").unwrap();
        // SAFETY: Xlib ABI. Open a second private display, then release it
        // once, with the real vendor close hook and an outstanding selection.
        let (open, close) = unsafe {
            (
                std::mem::transmute::<P, unsafe extern "C" fn(*const libc::c_char) -> P>(
                    x.lookup(c"XOpenDisplay").unwrap(),
                ),
                std::mem::transmute::<P, unsafe extern "C" fn(P) -> i32>(
                    x.lookup(c"XCloseDisplay").unwrap(),
                ),
            )
        };
        let display = unsafe { open(std::ptr::null()) };
        assert!(!display.is_null());
        let c = crate::x11::client(display).unwrap();
        present::query_version(&c.conn, 1, 2)
            .unwrap()
            .reply()
            .unwrap();
        let listener = Listener::create(&c, c.conn.setup().roots[0].root).unwrap();
        assert_eq!(lock(&c.subscriptions.0).queues.len(), 1);
        unsafe { close(display) };
        assert!(lock(&c.subscriptions.0).closed);
        assert!(lock(&c.subscriptions.0).queues.is_empty());
        assert!(c.subscriptions.connected().is_none());
        // Even a stale owner must stop before touching the disconnected XCB.
        assert!(listener.dispatch(|_| unreachable!()).is_none());
        drop(listener);
    }
}
