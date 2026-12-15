//! Only the worker touches its XCB socket. Application acquire/present
//! callbacks observe cached state and never perform X protocol operations.
use super::*;
use std::{
    collections::HashMap,
    sync::{
        MutexGuard, TryLockError,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

enum Request {
    Probe(u64, SyncSender<Result<Caps>>),
    Register(Frame, OwnedFd, u32, SyncSender<Result>),
    Wake,
    #[cfg(test)]
    Stall(SyncSender<()>),
}

#[derive(Default)]
struct Slot {
    held: bool,
    retired: bool,
    stale: bool,
}

struct Cache {
    frames: HashMap<u64, Slot>,
    pending: Option<(u64, Instant)>,
    paced: bool,
    heartbeat: Instant,
}
impl Cache {
    fn slot(&self, key: u64) -> Result<&Slot> {
        self.frames
            .get(&key)
            .filter(|slot| !slot.stale && !slot.retired)
            .ok_or(STALE)
    }
}

pub(super) struct Surface {
    cache: Arc<Mutex<Cache>>,
    commands: SyncSender<Request>,
    stopped: Arc<AtomicBool>,
    abort: Arc<local::Interrupt>,
    worker: Option<JoinHandle<()>>,
}

impl Surface {
    pub(super) fn spawn(server: Server) -> Result<Self> {
        let mut frames = HashMap::new();
        frames.try_reserve(64).map_err(|_| OOM)?;
        let cache = Arc::new(Mutex::new(Cache {
            frames,
            pending: None,
            paced: false,
            heartbeat: Instant::now(),
        }));
        let stopped = Arc::new(AtomicBool::new(false));
        let (commands, rx) = mpsc::sync_channel(32);
        let abort = server.abort.clone();
        let state = cache.clone();
        let shutdown = stopped.clone();
        let worker = thread::Builder::new()
            .name("g31-x11".into())
            .spawn(move || {
                let _ = run(server, &state, rx, &shutdown);
                shutdown.store(true, Ordering::Release);
            })
            .map_err(|_| OOM)?;
        Ok(Self {
            cache,
            commands,
            stopped,
            abort,
            worker: Some(worker),
        })
    }

    #[cfg(test)]
    pub(super) fn for_test(server: Server, keys: [u64; 2]) -> Self {
        let surface = Self::spawn(server).unwrap();
        for key in keys {
            surface
                .cache
                .lock()
                .unwrap()
                .frames
                .insert(key, Slot::default());
        }
        surface
    }

    #[cfg(test)]
    pub(super) fn stall_for_test(&self) {
        let (tx, rx) = mpsc::sync_channel(1);
        self.commands.try_send(Request::Stall(tx)).unwrap();
        rx.recv_timeout(TIMEOUT).unwrap();
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.abort.stop();
        let _ = self.commands.try_send(Request::Wake);
    }

    fn poll(&self) -> Result<Option<MutexGuard<'_, Cache>>> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(LOST);
        }
        match self.cache.try_lock() {
            Ok(state) if state.heartbeat.elapsed() >= Duration::from_secs(5) => {
                drop(state);
                self.stop();
                Err(LOST)
            }
            Ok(state) => Ok(Some(state)),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(_) => Err(LOST),
        }
    }

    // Capability discovery and registration are synchronous application
    // calls. On timeout, interrupt only the worker's private socket.
    fn call<T>(&self, request: impl FnOnce(SyncSender<Result<T>>) -> Request) -> Result<T> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(LOST);
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.commands.try_send(request(tx)).map_err(|e| match e {
            TrySendError::Full(_) => OOM,
            TrySendError::Disconnected(_) => LOST,
        })?;
        rx.recv_timeout(TIMEOUT).map_err(|_| {
            self.stop();
            LOST
        })?
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.stop();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Platform for Surface {
    fn caps(&self, render: &Render) -> Result<Caps> {
        let expected = device_number(render_fd(render)?).ok_or(FORMAT)?;
        self.call(|tx| Request::Probe(expected, tx))
    }
    fn register(&self, frame: Frame, fd: OwnedFd, stride: u32) -> Result {
        self.call(|tx| Request::Register(frame, fd, stride, tx))
    }
    fn status(&self, frame: Frame) -> Result {
        if let Some(state) = self.poll()? {
            state.slot(frame.key)?;
        }
        Ok(())
    }
    fn present(&self, key: u64) -> Result {
        let mut state = self.poll()?.ok_or(vk::Result::NOT_READY)?;
        if state.slot(key)?.held || state.pending.is_some() || state.paced {
            return Err(vk::Result::NOT_READY);
        }
        // One pending request per surface. Once accepted, keep its slot
        // alive even if the application immediately retires the swapchain.
        state.frames.get_mut(&key).ok_or(STALE)?.held = true;
        state.pending = Some((key, Instant::now()));
        if let Err(TrySendError::Disconnected(_)) = self.commands.try_send(Request::Wake) {
            return Err(LOST);
        }
        // A full mailbox already guarantees the worker will wake up.
        Ok(())
    }
    fn released(&self, key: u64) -> Result<bool> {
        let Some(state) = self.poll()? else {
            return Ok(false);
        };
        Ok(!state.slot(key)?.held)
    }
    fn retire(&self, key: u64) {
        if let Ok(mut state) = self.cache.lock()
            && let Some(slot) = state.frames.get_mut(&key)
        {
            slot.retired = true;
            let _ = self.commands.try_send(Request::Wake);
        }
    }
}

fn update(server: &mut Server, cache: &Mutex<Cache>) -> Result<bool> {
    // Never call into XCB under the cache lock. The fixed capacity matches
    // the per-surface cap on server pixmaps, including deferred releases.
    let mut retiring = [0; 64];
    let mut count = 0;
    let pending = {
        let state = cache.lock().map_err(|_| LOST)?;
        for (&key, slot) in &state.frames {
            if slot.retired && state.pending.is_none_or(|(id, _)| key != id) {
                retiring[count] = key;
                count += 1;
            }
        }
        state.pending
    };
    let queue = &mut server.state;
    for &key in &retiring[..count] {
        queue.retire(key);
    }
    queue.pump()?;
    let mut done = false;
    let mut failed = false;
    if let Some((key, start)) = pending {
        match queue.present(key) {
            Ok(()) => done = true,
            Err(vk::Result::NOT_READY) if start.elapsed() < Duration::from_secs(5) => (),
            Err(STALE | vk::Result::NOT_READY) => {
                done = true;
                failed = true;
            }
            Err(e) => return Err(e),
        }
    }
    let mut state = cache.lock().map_err(|_| LOST)?;
    state.heartbeat = Instant::now();
    state.paced = queue.paced();
    if done {
        state.pending = None;
    }
    let outstanding = state.pending.map(|(id, _)| id);
    let mut busy = outstanding.is_some();
    state.frames.retain(|&key, slot| {
        let Some((held, stale)) = queue.snapshot(key) else {
            return false;
        };
        slot.stale |= stale || (failed && pending.is_some_and(|(id, _)| id == key));
        slot.held = held || outstanding == Some(key);
        busy |= slot.held || slot.retired;
        true
    });
    Ok(busy)
}

fn run(
    mut server: Server,
    cache: &Mutex<Cache>,
    rx: Receiver<Request>,
    stop: &AtomicBool,
) -> Result {
    while !stop.load(Ordering::Acquire) {
        let delay = if update(&mut server, cache)? { 1 } else { 32 };
        match rx.recv_timeout(Duration::from_millis(delay)) {
            Ok(Request::Probe(device, reply)) => {
                let result = server.caps(device);
                let lost = matches!(result, Err(LOST));
                let _ = reply.send(result);
                if lost {
                    return Err(LOST);
                }
            }
            Ok(Request::Register(frame, fd, stride, reply)) => {
                let full = cache.lock().map_err(|_| LOST)?.frames.len() >= 64;
                let result = if full {
                    Err(OOM)
                } else {
                    server.register(frame, fd, stride)
                };
                if result.is_ok() {
                    cache
                        .lock()
                        .map_err(|_| LOST)?
                        .frames
                        .insert(frame.key, Slot::default());
                }
                let _ = reply.send(result);
            }
            #[cfg(test)]
            Ok(Request::Stall(started)) => {
                // Only the Xvfb test selects this branch. SYNC AwaitFence
                // pauses this client's own request stream until interrupted.
                let c = server.conn.as_ref();
                let fence = c.generate_id().unwrap();
                sync::create_fence(c, server.window, fence, false)
                    .unwrap()
                    .check()
                    .unwrap();
                sync::await_fence(c, &[fence]).unwrap().ignore_error();
                let reply = xproto::get_input_focus(c).unwrap();
                c.flush().unwrap();
                started.send(()).unwrap();
                assert!(reply.reply().is_err());
                return Err(LOST);
            }
            Ok(Request::Wake) | Err(mpsc::RecvTimeoutError::Timeout) => (),
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}
