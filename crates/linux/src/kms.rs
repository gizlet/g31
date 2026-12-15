//! One CRTC, one event owner. This module never reads the application DRM
//! file and never starts an event thread. The existing KMS loop supplies flip
//! events. An initial modeset and an OSD repaint cannot confirm a trial.
//!
//! Keep the tracker alive for the display session, including loss of master.
//! Return pins only on a matching flip or following a confirmed modeset or
//! disable. Keep the GPU fence and any other consumers' references separately.

use super::{drm, invalid, next_id, unsupported};
mod snapshot;
pub use snapshot::{Output, Snapshot};
use std::{io, os::fd::BorrowedFd};

const FLIP_COMPLETE: u32 = 2;
const EVENT: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generation {
    pub trial: u64,
    pub connection: u64,
    pub crtc: u32,
    pub payload: [u8; 32],
    pub renderer: [u8; 32],
}

impl Generation {
    fn validate(self) -> io::Result<()> {
        if self.trial == 0
            || self.connection == 0
            || self.crtc == 0
            || self.payload == [0; 32]
            || self.renderer == [0; 32]
        {
            return Err(invalid("unidentified display generation"));
        }
        Ok(())
    }
}

/// The pin is typically a locked GBM front buffer and its FB lifetime guard.
/// The allocation id is independent of both the GEM handle and FB number.
#[derive(Debug)]
pub struct Scanout<T> {
    pub framebuffer: u32,
    pub allocation: u64,
    pub pin: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppFrame {
    pub pid: u32,
    pub frame: u64,
    pub submission: u64,
    pub image_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    pub id: u64,
    /// First application frame that actually consumed this event.
    pub consumed_by: AppFrame,
    pub monotonic_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Present {
    pub pixmap: u32,
    pub xid: u32,
    pub serial: u32,
    pub xwayland_pid: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wayland {
    pub surface: u64,
    pub buffer_generation: u64,
    pub weston_pid: u32,
    pub repaint: u64,
}

/// A client can be copied, dropped, or replaced at each transition. Only a
/// complete, unique association can account for an application's frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Direct,
    Composite {
        source: AppFrame,
        x11: Option<Present>,
        wayland: Wayland,
        output_allocation: u64,
    },
    Unattributed,
    Osd,
    Hidden,
    Software,
}

impl Route {
    fn linked(self, frame: AppFrame, allocation: u64) -> bool {
        match self {
            Self::Direct => true,
            Self::Composite {
                source,
                x11,
                wayland,
                output_allocation,
            } => {
                source == frame
                    && output_allocation == allocation
                    && wayland.surface != 0
                    && wayland.buffer_generation != 0
                    && wayland.weston_pid != 0
                    && wayland.repaint != 0
                    && x11.is_none_or(|x| x.pixmap != 0 && x.xid != 0 && x.xwayland_pid != 0)
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub generation: Generation,
    pub app: AppFrame,
    pub route: Route,
    pub input: Option<Input>,
    pub recorded_ns: u64,
    pub requested_ns: u64,
    pub draw_ok: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub cookie: u64,
    pub crtc: u32,
    pub sequence: u32,
    pub monotonic_ns: u64,
}

impl Event {
    /// Decode exactly one event already dispatched by the DRM file owner.
    /// The owner must first verify DRM_CAP_TIMESTAMP_MONOTONIC.
    pub fn decode(record: &[u8]) -> io::Result<Option<Self>> {
        if record.len() < 8 {
            return Err(invalid("truncated DRM event header"));
        }
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        if word(4) as usize != record.len() {
            return Err(invalid("DRM event size mismatch"));
        }
        if word(0) != FLIP_COMPLETE {
            return Ok(None);
        }
        if record.len() < 32 || word(20) >= 1_000_000 {
            return Err(invalid("invalid flip event"));
        }
        Ok(Some(Self {
            cookie: u64::from_le_bytes(record[8..16].try_into().unwrap()),
            crtc: word(28),
            sequence: word(24),
            monotonic_ns: u64::from(word(16)) * 1_000_000_000 + u64::from(word(20)) * 1000,
        }))
    }
}

/// A single request. Either consume it directly from the sole display
/// owner or pass its fields to the owner's existing page-flip implementation.
#[derive(Debug)]
pub struct Request {
    pub cookie: u64,
    pub crtc: u32,
    pub framebuffer: u32,
}

/// A borrowed file of the calling display owner. No open, SET_MASTER,
/// DROP_MASTER or event reads. Never construct this for a Wayland client.
pub struct DisplayFile<'a>(BorrowedFd<'a>);

impl<'a> DisplayFile<'a> {
    pub fn bind(fd: BorrowedFd<'a>) -> io::Result<Self> {
        // DRM_CAP_TIMESTAMP_MONOTONIC and DRM_CAP_CRTC_IN_VBLANK_EVENT.
        for id in [6, 0x12] {
            let mut cap = drm::Capability { id, value: 0 };
            drm::GET_CAP.call(fd, &mut cap)?;
            if cap.value == 0 {
                return Err(unsupported("cannot attribute timed flips on this DRM file"));
            }
        }
        Ok(Self(fd))
    }

    pub fn flip(&mut self, request: Request) -> io::Result<()> {
        let mut arg = drm::PageFlip {
            crtc_id: request.crtc,
            fb_id: request.framebuffer,
            flags: EVENT,
            user_data: request.cookie,
            ..Default::default()
        };
        // Never retry an ioctl automatically after an uncertain return.
        drm::PAGE_FLIP.call(self.0, &mut arg)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pause {
    Background,
    TimedOut,
    LostMaster,
    Disconnected,
    ModeChanged,
}

#[derive(Debug)]
struct Pending<T> {
    cookie: u64,
    next: Scanout<T>,
    draw: Draw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputLatency {
    pub input_id: u64,
    /// Software input-to-flip interval, never an optical measurement.
    pub ns: u64,
}

#[derive(Debug)]
pub struct Proof {
    pub generation: Generation,
    pub app: AppFrame,
    pub route: Route,
    pub framebuffer: u32,
    pub allocation: u64,
    pub event: Event,
    pub requested_ns: u64,
    pub input: Option<InputLatency>,
}

#[derive(Debug)]
pub struct Completion<T> {
    pub released: Scanout<T>,
    pub event: Event,
    pub extended_sequence: u64,
    pub missed_refreshes: Option<u32>,
    pub repeat: bool,
    pub proof: Option<Proof>,
}

#[derive(Debug)]
pub struct Rejected<T> {
    pub error: io::Error,
    pub target: Scanout<T>,
}

#[derive(Debug)]
pub struct Retired<T> {
    pub previous: Scanout<T>,
    pub pending: Option<Scanout<T>>,
}

#[derive(Debug)]
pub struct Tracker<T> {
    generation: Generation,
    scanning: Scanout<T>,
    pending: Option<Pending<T>>,
    paused: Option<Pause>,
    previous_event: Option<(Event, u64)>,
    last_visible: Option<AppFrame>,
}

fn validate_target<T>(target: &Scanout<T>) -> io::Result<()> {
    if target.framebuffer == 0 || target.allocation == 0 {
        return Err(invalid("unknown scanout allocation"));
    }
    Ok(())
}

impl<T> Tracker<T> {
    /// Establish the first pinned image. There is no display proof until a
    /// second draw is submitted and its own flip completion is received.
    pub fn modeset(
        generation: Generation,
        first: Scanout<T>,
        set: impl FnOnce(u32, u32) -> io::Result<()>,
    ) -> Result<Self, Rejected<T>> {
        let result = generation
            .validate()
            .and_then(|_| validate_target(&first))
            .and_then(|_| set(generation.crtc, first.framebuffer));
        if let Err(error) = result {
            return Err(Rejected {
                error,
                target: first,
            });
        }
        Ok(Self {
            generation,
            scanning: first,
            pending: None,
            paused: None,
            previous_event: None,
            last_visible: None,
        })
    }

    pub fn scanning(&self) -> &Scanout<T> {
        &self.scanning
    }
    pub fn pending(&self) -> Option<&Scanout<T>> {
        self.pending.as_ref().map(|p| &p.next)
    }
    pub fn paused(&self) -> Option<Pause> {
        self.paused
    }

    /// Loss of master or timeout cannot establish which BO is safe to
    /// overwrite. Keep both until an event or positive quiescence proof.
    pub fn pause(&mut self, reason: Pause) {
        self.paused = Some(reason)
    }

    pub fn check_timeout(&mut self, now_ns: u64, limit_ns: u64) -> bool {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| now_ns.saturating_sub(p.draw.requested_ns) >= limit_ns)
        {
            self.pause(Pause::TimedOut);
            return true;
        }
        false
    }

    /// On EBUSY or a rejected request return only the unsubmitted target.
    /// The callback belongs to the only owner of this CRTC's event queue.
    pub fn queue(
        &mut self,
        next: Scanout<T>,
        draw: Draw,
        submit: impl FnOnce(Request) -> io::Result<()>,
    ) -> Result<u64, Rejected<T>> {
        let result = (|| {
            validate_target(&next)?;
            if self.pending.is_some() || self.paused.is_some() {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            if draw.generation != self.generation
                || next.framebuffer == self.scanning.framebuffer
                || next.allocation == self.scanning.allocation
                || draw.recorded_ns > draw.requested_ns
            {
                return Err(invalid("stale or overlapping scanout request"));
            }
            let cookie = next_id()?;
            submit(Request {
                cookie,
                crtc: self.generation.crtc,
                framebuffer: next.framebuffer,
            })?;
            Ok(cookie)
        })();
        match result {
            Ok(cookie) => {
                self.pending = Some(Pending { cookie, next, draw });
                Ok(cookie)
            }
            Err(error) => Err(Rejected {
                error,
                target: next,
            }),
        }
    }

    /// Returns no record for an unrelated or duplicate callback. A canceled
    /// request's real completion still retires the old image without evidence.
    pub fn complete(&mut self, event: Event) -> Option<Completion<T>> {
        let pending = self.pending.as_ref()?;
        if pending.cookie != event.cookie
            || event.crtc != self.generation.crtc
            || event.monotonic_ns.saturating_add(999) < pending.draw.requested_ns
        {
            return None;
        }
        let (extended_sequence, missed_refreshes) =
            if let Some((last, extended)) = self.previous_event {
                let delta = event.sequence.wrapping_sub(last.sequence);
                if delta == 0 || delta > i32::MAX as u32 || event.monotonic_ns < last.monotonic_ns {
                    return None;
                }
                (extended.checked_add(u64::from(delta))?, Some(delta - 1))
            } else {
                (u64::from(event.sequence), None)
            };
        let pending = self.pending.take()?;
        self.previous_event = Some((event, extended_sequence));
        let old = std::mem::replace(&mut self.scanning, pending.next);
        let draw = pending.draw;
        let app = draw.app;
        let visible = self.paused.is_none()
            && draw.draw_ok
            && draw.route.linked(app, self.scanning.allocation)
            && app.pid != 0
            && app.frame != 0
            && app.submission != 0
            && app.image_generation != 0;
        let repeat = visible
            && self
                .last_visible
                .is_some_and(|prev| prev.pid == app.pid && prev.frame == app.frame);
        let proof = if visible && !repeat {
            self.last_visible = Some(app);
            let input = draw
                .input
                .filter(|sample| {
                    sample.id != 0
                        && sample.consumed_by == app
                        && sample.monotonic_ns <= draw.recorded_ns
                })
                .and_then(|sample| {
                    Some(InputLatency {
                        input_id: sample.id,
                        ns: event.monotonic_ns.checked_sub(sample.monotonic_ns)?,
                    })
                });
            Some(Proof {
                generation: self.generation,
                app,
                route: draw.route,
                framebuffer: self.scanning.framebuffer,
                allocation: self.scanning.allocation,
                event,
                requested_ns: draw.requested_ns,
                input,
            })
        } else {
            None
        };
        Some(Completion {
            released: old,
            event,
            extended_sequence,
            missed_refreshes,
            repeat,
            proof,
        })
    }

    /// The caller performs a synchronous replacement modeset. On failure the
    /// original pins are untouched. A connection change alone is insufficient.
    pub fn recover(
        &mut self,
        generation: Generation,
        first: Scanout<T>,
        set: impl FnOnce(u32, u32) -> io::Result<()>,
    ) -> Result<Retired<T>, Rejected<T>> {
        if self.paused.is_none()
            || self.generation.connection == generation.connection
            || self.generation.crtc != generation.crtc
            || first.allocation == self.scanning.allocation
            || self
                .pending
                .as_ref()
                .is_some_and(|p| p.next.allocation == first.allocation)
        {
            return Err(Rejected {
                error: invalid("replacement must quiesce the same CRTC with a fresh generation"),
                target: first,
            });
        }
        let replacement = Self::modeset(generation, first, set)?;
        Ok(std::mem::replace(self, replacement).retired())
    }

    fn retired(self) -> Retired<T> {
        Retired {
            previous: self.scanning,
            pending: self.pending.map(|p| p.next),
        }
    }

    /// On failure the caller retains this tracker and its original pins.
    pub fn disable(
        self,
        stop: impl FnOnce(u32) -> io::Result<()>,
    ) -> Result<Retired<T>, Box<(Self, io::Error)>> {
        match stop(self.generation.crtc) {
            Ok(()) => Ok(self.retired()),
            Err(error) => Err(Box::new((self, error))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Weak};
    const SESSION: Generation = Generation {
        trial: 8,
        connection: 14,
        crtc: 101,
        payload: [9; 32],
        renderer: [3; 32],
    };
    fn target(id: u32) -> Scanout<Arc<u32>> {
        Scanout {
            framebuffer: id,
            allocation: u64::from(id) + 1000,
            pin: Arc::new(id),
        }
    }
    fn begin() -> Tracker<Arc<u32>> {
        Tracker::modeset(SESSION, target(1), |crtc, fb| {
            assert_eq!((crtc, fb), (101, 1));
            Ok(())
        })
        .unwrap()
    }
    fn draw(frame: u64) -> Draw {
        let app = AppFrame {
            pid: 18,
            frame,
            submission: frame + 180,
            image_generation: frame + 44,
        };
        Draw {
            generation: SESSION,
            app,
            route: Route::Direct,
            input: Some(Input {
                id: frame + 21,
                consumed_by: app,
                monotonic_ns: 10_000 * frame,
            }),
            recorded_ns: 10_000 * frame + 1000,
            requested_ns: 10_000 * frame + 2000,
            draw_ok: true,
        }
    }
    fn event(cookie: u64, sequence: u32) -> Event {
        Event {
            cookie,
            crtc: 101,
            sequence,
            monotonic_ns: 1_000_000 + cookie * 1000,
        }
    }
    fn no_release(tracker: &Tracker<Arc<u32>>) -> [Weak<u32>; 2] {
        [
            Arc::downgrade(&tracker.scanning().pin),
            Arc::downgrade(&tracker.pending().unwrap().pin),
        ]
    }

    #[test]
    fn modeset_busy_and_wrong_events_never_release_the_live_frame() {
        let mut t = begin();
        assert!(t.complete(event(1, 0)).is_none());
        let busy = t
            .queue(target(2), draw(2), |_| {
                Err(io::Error::from_raw_os_error(libc::EBUSY))
            })
            .unwrap_err();
        assert_eq!(busy.error.raw_os_error(), Some(libc::EBUSY));
        assert_eq!(busy.target.framebuffer, 2);
        assert_eq!(t.scanning().framebuffer, 1);
        assert!(t.pending().is_none());
        let cookie = t
            .queue(busy.target, draw(2), |request| {
                assert_eq!((request.crtc, request.framebuffer), (101, 2));
                Ok(())
            })
            .unwrap();
        assert!(
            t.queue(target(3), draw(3), |_| panic!("duplicate flip"))
                .is_err()
        );
        let done = event(cookie, 99);
        for unrelated in [
            Event {
                cookie: cookie + 1,
                ..done
            },
            Event { crtc: 102, ..done },
            Event {
                monotonic_ns: 0,
                ..done
            },
        ] {
            assert!(t.complete(unrelated).is_none());
            assert_eq!(t.scanning().framebuffer, 1);
        }
        let release = t.complete(done).unwrap();
        assert_eq!(release.released.framebuffer, 1);
        let proof = release.proof.unwrap();
        assert_eq!(proof.framebuffer, 2);
        assert_eq!(proof.generation, SESSION);
        assert_eq!(proof.app, draw(2).app);
        assert_eq!(
            proof.input,
            Some(InputLatency {
                input_id: 23,
                ns: done.monotonic_ns - 20_000
            })
        );
        assert!(t.complete(done).is_none());
        assert_eq!(t.scanning().framebuffer, 2);
    }

    #[test]
    fn dropped_flip_requires_real_quiescence_after_connection_change() {
        let mut t = begin();
        let late = t.queue(target(2), draw(2), |_| Ok(())).unwrap();
        let old = no_release(&t);
        assert!(!t.check_timeout(22_099, 100));
        assert!(t.check_timeout(22_100, 100));
        assert_eq!(t.paused(), Some(Pause::TimedOut));
        assert!(
            t.queue(target(3), draw(3), |_| panic!("queued after timeout"))
                .is_err()
        );
        assert!(
            t.recover(SESSION, target(3), |_, _| panic!("stale generation"))
                .is_err()
        );
        let new = Generation {
            connection: 15,
            ..SESSION
        };
        let failed = t
            .recover(new, target(3), |_, _| {
                Err(io::ErrorKind::PermissionDenied.into())
            })
            .unwrap_err();
        assert!(old.iter().all(|o| o.upgrade().is_some()));
        let released = t.recover(new, failed.target, |_, _| Ok(())).unwrap();
        assert!(old.iter().all(|o| o.upgrade().is_some()));
        drop(released);
        assert!(old.iter().all(|o| o.upgrade().is_none()));
        let next = t
            .queue(
                target(4),
                Draw {
                    generation: new,
                    ..draw(4)
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_ne!(late, next);
        assert!(t.complete(event(late, 2)).is_none());
        let complete = t.complete(event(next, 3)).unwrap();
        assert_eq!(complete.released.framebuffer, 3);
        assert_eq!(complete.proof.unwrap().generation, new);
    }

    #[test]
    fn late_completion_while_hidden_releases_storage_without_proof() {
        for reason in [
            Pause::Background,
            Pause::Disconnected,
            Pause::LostMaster,
            Pause::ModeChanged,
        ] {
            let mut t = begin();
            let id = t.queue(target(2), draw(2), |_| Ok(())).unwrap();
            t.pause(reason);
            let completion = t.complete(event(id, 1)).unwrap();
            assert!(completion.proof.is_none());
            assert_eq!(completion.released.framebuffer, 1);
            let failed = t
                .disable(|_| Err(io::ErrorKind::PermissionDenied.into()))
                .unwrap_err();
            let (t, _) = *failed;
            assert_eq!(t.scanning().framebuffer, 2);
            assert_eq!(t.disable(|_| Ok(())).unwrap().previous.framebuffer, 2);
        }
    }

    #[test]
    fn wraps_count_missed_refreshes_without_counting_repeated_frames() {
        let mut t = begin();
        let a = t.queue(target(2), draw(2), |_| Ok(())).unwrap();
        let first = t.complete(event(a, u32::MAX - 1)).unwrap();
        assert_eq!(first.missed_refreshes, None);
        let b = t.queue(target(3), draw(2), |_| Ok(())).unwrap();
        assert!(t.complete(event(b, u32::MAX - 2)).is_none());
        let repeat = t.complete(event(b, 1)).unwrap();
        assert_eq!(repeat.extended_sequence, (1u64 << 32) + 1);
        assert_eq!(repeat.missed_refreshes, Some(2));
        assert!(repeat.repeat && repeat.proof.is_none());
    }

    #[test]
    fn other_clients_osd_and_unlinked_composition_supply_no_evidence() {
        let mut t = begin();
        let wl = Wayland {
            surface: 100,
            buffer_generation: 15,
            weston_pid: 60,
            repaint: 101,
        };
        let x11 = Some(Present {
            xid: 7,
            pixmap: 99,
            serial: 0,
            xwayland_pid: 61,
        });
        for (n, route) in [
            Route::Software,
            Route::Osd,
            Route::Hidden,
            Route::Unattributed,
            Route::Composite {
                source: draw(99).app,
                x11,
                wayland: wl,
                output_allocation: 1006,
            },
        ]
        .into_iter()
        .enumerate()
        {
            let id = n as u32 + 2;
            let cookie = t
                .queue(
                    target(id),
                    Draw {
                        route,
                        ..draw(u64::from(id))
                    },
                    |_| Ok(()),
                )
                .unwrap();
            assert!(t.complete(event(cookie, id)).unwrap().proof.is_none());
        }
        let cookie = t
            .queue(
                target(7),
                Draw {
                    draw_ok: false,
                    ..draw(7)
                },
                |_| Ok(()),
            )
            .unwrap();
        assert!(t.complete(event(cookie, 7)).unwrap().proof.is_none());
        let frame = draw(8);
        let route = Route::Composite {
            source: frame.app,
            x11,
            wayland: wl,
            output_allocation: 1008,
        };
        let cookie = t
            .queue(
                target(8),
                Draw {
                    route,
                    input: draw(7).input,
                    ..frame
                },
                |_| Ok(()),
            )
            .unwrap();
        let proof = t.complete(event(cookie, 8)).unwrap().proof.unwrap();
        assert_eq!(proof.route, route);
        assert!(proof.input.is_none());
        for wrong in [
            Generation {
                payload: [8; 32],
                ..SESSION
            },
            Generation {
                renderer: [8; 32],
                ..SESSION
            },
            Generation {
                trial: 9,
                ..SESSION
            },
        ] {
            assert!(
                t.queue(
                    target(9),
                    Draw {
                        generation: wrong,
                        ..draw(9)
                    },
                    |_| panic!("wrong generation")
                )
                .is_err()
            );
        }
    }

    #[test]
    fn only_the_owner_supplies_one_flip_record() {
        let mut record = [0u8; 32];
        for (dst, value) in record
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([2u32, 32, 1, 2, 3, 4, 5, 6])
        {
            *dst = value.to_le_bytes();
        }
        assert_eq!(
            Event::decode(&record).unwrap(),
            Some(Event {
                cookie: 2u64 << 32 | 1,
                crtc: 6,
                sequence: 5,
                monotonic_ns: 3_000_004_000,
            })
        );
        for n in 0..32 {
            assert!(Event::decode(&record[..n]).is_err())
        }
        record[0] = 1; // a plain vblank can have the same payload and cookie
        assert!(Event::decode(&record).unwrap().is_none());
        record[0] = 2;
        record[20..24].copy_from_slice(&1_000_000u32.to_le_bytes());
        assert!(Event::decode(&record).is_err());
    }
}
