//! Present selections are private XGE queues. Neither XNextEvent nor
//! xcb_poll_for_event can be used on an application-owned connection.
use super::*;
use native::P;
use std::sync::atomic::{AtomicU32, Ordering};
use x11rb::connection::RequestConnection;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Notice {
    Resize([u32; 2]),
    Complete(u32),
    Idle(u32, u32, u32),
}

fn decode(header: &[u8; 32], opcode: u8, eid: u32, window: u32) -> Option<Notice> {
    let short = |i: usize| u16::from_ne_bytes([header[i], header[i + 1]]);
    let word = |i: usize| u32::from_ne_bytes(header[i..i + 4].try_into().unwrap());
    // Ignore synthetic events and anything selected by another client.
    if header[0] != 35 || header[1] != opcode || word(12) != eid || word(16) != window {
        return None;
    }
    match (short(8), word(4)) {
        (0, 2) => Some(Notice::Resize([short(24) as u32, short(26) as u32])),
        // kind=Pixmap only. NotifyMSC also has a serial but is unrelated
        // to ownership or FIFO pacing. All four completion modes count.
        (1, 2) if header[10] == 0 && header[11] <= 3 => Some(Notice::Complete(word(20))),
        (2, 0) => Some(Notice::Idle(word(20), word(24), word(28))),
        _ => None,
    }
}

// A window can have several simultaneous selections, for example during
// swapchain replacement. CompleteNotify identifies a request only by serial.
// Never recycle one across this process's XCB and Xlib surfaces, even on wrap.
pub(super) fn next_serial() -> Result<u32> {
    static SERIAL: AtomicU32 = AtomicU32::new(0x8000_0000);
    SERIAL
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| LOST)
}

pub(super) struct Listener {
    conn: Arc<XCBConnection>,
    window: u32,
    opcode: u8,
    eid: u32,
    queue: usize,
    api: &'static native::Api,
}
impl Listener {
    pub fn new(conn: &Arc<XCBConnection>, window: u32) -> Result<Self> {
        let api = native::api()?;
        let opcode = conn
            .extension_information(present::X11_EXTENSION_NAME)
            .map_err(|_| LOST)?
            .ok_or(LOST)?
            .major_opcode;
        let eid = conn.generate_id().map_err(|_| LOST)?;
        // SAFETY: only this listener owns this queue and its dedicated XID.
        let queue = unsafe {
            (api.register)(
                conn.get_raw_xcb_connection(),
                api.present_id as P,
                eid,
                std::ptr::null_mut(),
            )
        };
        if queue.is_null() {
            return Err(LOST);
        }
        let listener = Self {
            conn: conn.clone(),
            window,
            opcode,
            eid,
            queue: queue as usize,
            api,
        };
        let mask = present::EventMask::CONFIGURE_NOTIFY
            | present::EventMask::COMPLETE_NOTIFY
            | present::EventMask::IDLE_NOTIFY;
        let selection =
            present::select_input(conn.as_ref(), eid, window, mask).map_err(|_| LOST)?;
        checked(conn, selection)?;
        Ok(listener)
    }

    pub fn drain(&self, mut dispatch: impl FnMut(Notice)) -> Result {
        let raw = self.conn.get_raw_xcb_connection();
        for _ in 0..64 {
            // SAFETY: each returned XCB event is at least 32 bytes. All
            // fields we need precede XCB's inserted full_sequence word.
            let data = unsafe { (self.api.poll)(raw, self.queue as P) };
            if data.is_null() {
                break;
            }
            let event = unsafe {
                let header = data.cast::<[u8; 32]>().read();
                libc::free(data);
                decode(&header, self.opcode, self.eid, self.window)
            };
            if let Some(event) = event {
                dispatch(event);
            }
        }
        if self.conn.has_error().is_some() {
            return Err(LOST);
        }
        Ok(())
    }
}
impl Drop for Listener {
    fn drop(&mut self) {
        // Deselect before releasing the XGE queue. Never await an idle
        // notification during teardown: the last flipped frame may stay
        // on screen until another client replaces it.
        if let Ok(off) = present::select_input(
            self.conn.as_ref(),
            self.eid,
            self.window,
            present::EventMask::NO_EVENT,
        ) {
            off.ignore_error();
            let _ = native::roundtrip(&self.conn, Duration::from_millis(50));
        }
        unsafe {
            (self.api.unregister)(self.conn.get_raw_xcb_connection(), self.queue as P);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn events_are_scoped_to_the_window_selection_and_pixmap_kind() {
        let mut h = [0u8; 32];
        h[0] = 35;
        h[1] = 19;
        h[4..8].copy_from_slice(&2u32.to_ne_bytes());
        h[8..10].copy_from_slice(&1u16.to_ne_bytes());
        for (i, n) in [(12, 7u32), (16, 11), (20, 29)] {
            h[i..i + 4].copy_from_slice(&n.to_ne_bytes());
        }
        for mode in 0..=3 {
            h[11] = mode;
            assert_eq!(decode(&h, 19, 7, 11), Some(Notice::Complete(29)));
        }
        assert!(decode(&h, 19, 6, 11).is_none());
        assert!(decode(&h, 19, 7, 8).is_none());
        assert!(decode(&h, 17, 7, 11).is_none());
        for (i, value) in [(0, 35 | 128), (10, 1), (11, 4), (4, 9)] {
            let mut wrong = h;
            wrong[i] = value;
            assert!(decode(&wrong, 19, 7, 11).is_none());
        }
        h[8..10].copy_from_slice(&2u16.to_ne_bytes());
        h[4..8].fill(0);
        h[24..28].copy_from_slice(&101u32.to_ne_bytes());
        h[28..32].copy_from_slice(&102u32.to_ne_bytes());
        assert_eq!(decode(&h, 19, 7, 11), Some(Notice::Idle(29, 101, 102)));
        assert_ne!(next_serial().unwrap(), next_serial().unwrap());
    }
}
