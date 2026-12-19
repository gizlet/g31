//! Fence commands have two stages: publishing the submit and waiting for
//! hardware completion. Imported SYNC_FD payloads are already published.
use super::{
    entry::accept,
    state::{self, Result, display, lock},
    *,
};
use g31_abi::interop::Interop;
use std::{
    os::fd::{FromRawFd, OwnedFd},
    sync::{Arc, Condvar, Mutex, Weak},
    time::{Duration, Instant},
};

const FENCE: u32 = 0x30f9;
const NATIVE: u32 = 0x3144;
const NATIVE_FD: i32 = 0x3145;
const SIGNALED: i32 = 0x30f2;
const UNSIGNALED: i32 = 0x30f3;
const TIMEOUT: i32 = 0x30f5;
const SATISFIED: i32 = 0x30f6;
const FOREVER: u64 = u64::MAX;

#[derive(Default)]
struct Published {
    // None until the producer either submits or loses its context.
    result: Mutex<Option<Result<()>>>,
    wake: Condvar,
}
impl Published {
    fn settle(&self, result: Result<()>) {
        let mut state = lock(&self.result);
        if state.is_none() {
            *state = Some(result);
            self.wake.notify_all();
        }
    }

    fn wait(&self, ns: u64) -> Result<Option<u64>> {
        let start = Instant::now();
        let mut ready = lock(&self.result);
        let remaining =
            || ns.saturating_sub(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        loop {
            if let Some(result) = *ready {
                result?;
                return Ok(Some(if ns == FOREVER { ns } else { remaining() }));
            }
            if ns == FOREVER {
                ready = self.wake.wait(ready).unwrap_or_else(|e| e.into_inner());
            } else {
                let left = remaining();
                if left == 0 {
                    return Ok(None);
                }
                ready = self
                    .wake
                    .wait_timeout(ready, Duration::from_nanos(left))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
    }
}

pub struct Sync {
    table: &'static Interop,
    key: usize,
    kind: u32,
    async_fence: bool,
    original: Option<OwnedFd>,
    submitted: Arc<Published>,
}

impl Drop for Sync {
    fn drop(&mut self) {
        (self.table.destroy_fence)(self.key as P);
    }
}
impl Sync {
    fn wait(&self, ns: u64) -> Result<bool> {
        let Some(left) = self.submitted.wait(ns)? else {
            return Ok(false);
        };
        let left = if left == g31_abi::interop::ATTACH_SERVER_WAIT {
            left - 1
        } else {
            left
        };
        match (self.table.wait_fence)(self.key as P, left) {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(CONTEXT_LOST),
        }
    }
    pub(super) fn ready(&self) -> Result<bool> {
        self.wait(0)
    }
    pub fn before_gpu(&self) -> Result<()> {
        if self.wait(FOREVER)? {
            Ok(())
        } else {
            Err(CONTEXT_LOST)
        }
    }
}

#[cfg(test)]
pub(super) fn failed_dependency(table: &'static Interop) -> Arc<Sync> {
    // A lost producer publishes failure before it has a native fence.
    // Waiting stops at that publication, without calling into DRM.
    let submitted = Arc::<Published>::default();
    submitted.settle(Err(CONTEXT_LOST));
    Arc::new(Sync {
        table,
        key: 0,
        kind: FENCE,
        async_fence: false,
        original: None,
        submitted,
    })
}

#[derive(Default)]
pub(super) struct Markers(Vec<(Weak<Published>, bool)>);
impl Markers {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn has_blocking(&self) -> bool {
        self.0
            .iter()
            .any(|(w, async_f)| !async_f && w.strong_count() > 0)
    }
    pub fn settle(&mut self, result: Result<()>) {
        for (marker, _) in self.0.drain(..) {
            if let Some(m) = marker.upgrade() {
                m.settle(result);
            }
        }
    }
}
impl Drop for Markers {
    fn drop(&mut self) {
        // A waiter can outlive a deleted or terminated producer. Never
        // leave that thread waiting on an unpublishable native fence.
        self.settle(Err(CONTEXT_LOST));
    }
}

fn get(d: P, key: P) -> Result<Arc<Sync>> {
    display(d, |s| {
        s.ready()?;
        s.syncs.get(&(key as usize)).cloned().ok_or(BAD_PARAMETER)
    })
}

unsafe fn attributes<T: Copy + TryInto<i32>>(kind: u32, p: *const T) -> Result<i32> {
    if !matches!(kind, FENCE | NATIVE) {
        return Err(BAD_ATTRIBUTE);
    }
    let mut fd = None;
    // SAFETY: EGL provides an array of the requested width terminated by EGL_NONE.
    unsafe {
        entry::attrs(p, |k, v| {
            if kind != NATIVE || k != NATIVE_FD || v < -1 || fd.is_some() {
                return Err(BAD_ATTRIBUTE);
            }
            fd = Some(v);
            Ok(())
        })
    }?;
    Ok(fd.unwrap_or(-1))
}

unsafe fn create<T: Copy + TryInto<i32>>(d: P, kind: u32, attrs: *const T) -> P {
    let make = || -> Result<P> {
        let device = display(d, |s| s.ready())?;
        // SAFETY: typed EGLAttrib or EGLint list from the matching entry.
        let fd = unsafe { attributes(kind, attrs) }?;
        let context = state::bound(d)?;
        let table = state::interop()?;
        let mut async_key: P = null_mut();
        if fd < 0 {
            if !cfg!(any(test, debug_assertions)) {
                state::async_flush_current()?;
                // SAFETY: device is pinned by the EGLDisplay; CURRENT_FENCE_FD
                // snapshots the current context's in-flight detached GPU fences.
                async_key = unsafe {
                    (table.create_fence)(device.handle, g31_abi::interop::CURRENT_FENCE_FD)
                };
            }
            if async_key.is_null() {
                // Complete the prior render pass and compute writes. Publish
                // its native sync_file only at a subsequent client flush.
                state::finish_current()?;
            }
            if std::env::var_os("G31_TRACE").is_some() {
                static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
                if T0.get_or_init(Instant::now).elapsed().as_secs() == 25 {
                    eprintln!("TR_SYNC kind={kind:#x} async={}", !async_key.is_null());
                }
            }
            let mut state = lock(&context);
            state.markers.0.retain(|(m, _)| m.strong_count() > 0);
            if state.markers.0.try_reserve(1).is_err() {
                if !async_key.is_null() {
                    (table.destroy_fence)(async_key);
                }
                return Err(BAD_ALLOC);
            }
        }
        let async_fence = !async_key.is_null();
        let inserted = display(d, |s| {
            if !Arc::ptr_eq(&device, &s.ready()?) {
                return Err(BAD_DISPLAY);
            }
            s.syncs.try_reserve(1).map_err(|_| BAD_ALLOC)?;
            let key = if async_fence {
                async_key
            } else {
                // SAFETY: core duplicates and validates any input fd before
                // we accept ownership of the caller's original descriptor.
                let k = unsafe { (table.create_fence)(device.handle, fd) };
                if k.is_null() {
                    return Err(if fd < 0 { BAD_ALLOC } else { BAD_ATTRIBUTE });
                }
                k
            };
            let original = if fd < 0 {
                None
            } else {
                // SAFETY: the validated fd is transferred on success only.
                Some(unsafe { OwnedFd::from_raw_fd(fd) })
            };
            let sync = Arc::new(Sync {
                table,
                key: key as usize,
                kind,
                async_fence,
                original,
                submitted: Arc::default(),
            });
            if fd < 0 {
                lock(&context)
                    .markers
                    .0
                    .push((Arc::downgrade(&sync.submitted), async_fence))
            } else {
                sync.submitted.settle(Ok(()))
            }
            s.syncs.insert(key as usize, sync);
            Ok(key)
        });
        if inserted.is_err() && async_fence {
            (table.destroy_fence)(async_key);
        }
        inserted
    };
    accept(make())
}
unsafe extern "C" fn create_khr(d: P, kind: u32, p: *const i32) -> P {
    // SAFETY: KHR uses EGLint.
    unsafe { create(d, kind, p) }
}
unsafe extern "C" fn create_core(d: P, kind: u32, p: *const isize) -> P {
    // SAFETY: EGL 1.5 uses EGLAttrib.
    unsafe { create(d, kind, p) }
}

extern "C" fn destroy(d: P, key: P) -> u32 {
    accept(display(d, |s| {
        s.ready()?;
        s.syncs.remove(&(key as usize)).ok_or(BAD_PARAMETER)?;
        Ok(1)
    }))
}
extern "C" fn client_wait(d: P, key: P, flags: i32, timeout: u64) -> i32 {
    accept(get(d, key).and_then(|sync| {
        if flags & !1 != 0 {
            return Err(BAD_PARAMETER);
        }
        if flags == 1 && !sync.wait(0)? && state::bound(d).is_ok() {
            if sync.async_fence {
                state::async_flush_current()?
            } else {
                state::flush_current()?
            }
        }
        let cw_t0 = std::env::var_os("G31_TRACE").is_some().then(Instant::now);
        let ready = sync.wait(timeout)?;
        if let Some(t) = cw_t0 {
            static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            let us = t.elapsed().as_micros();
            if us >= 100 && T0.get_or_init(Instant::now).elapsed().as_secs() == 25 {
                eprintln!("TR_CW us={us} ready={ready} async={} flags={flags}", sync.async_fence);
            }
        }
        Ok(if ready { SATISFIED } else { TIMEOUT })
    }))
}
extern "C" fn server_wait(d: P, key: P, flags: i32) -> u32 {
    accept(get(d, key).and_then(|sync| {
        if flags != 0 {
            return Err(BAD_PARAMETER);
        }
        let ctx = state::bound(d)?;
        // Seal preceding work and any local fence issued before this wait.
        // Never call a blocking wait on the incoming fence at this entry.
        let has_blocking = lock(&ctx).markers.has_blocking();
        if (state::dispatch()?.pending)() || !lock(&ctx).markers.is_empty() {
            if !cfg!(any(test, debug_assertions)) && !has_blocking {
                state::async_flush_current()?
            } else {
                state::flush_current()?
            }
        }
        let ready0 = sync.wait(0)?;
        let attached = !ready0
            && !cfg!(any(test, debug_assertions))
            && sync.original.is_some()
            && (sync.table.wait_fence)(sync.key as P, g31_abi::interop::ATTACH_SERVER_WAIT) == 1;
        if std::env::var_os("G31_TRACE").is_some() {
            static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            if T0.get_or_init(Instant::now).elapsed().as_secs() == 25 {
                eprintln!("TR_SRVW ready0={ready0} blk={has_blocking} att={attached}");
            }
        }
        if !ready0 && !attached {
            let mut context = lock(&ctx);
            context.dependencies.try_reserve(1).map_err(|_| BAD_ALLOC)?;
            context.dependencies.push(sync);
        }
        Ok(1)
    }))
}
fn query(d: P, key: P, field: i32) -> Result<i32> {
    let sync = get(d, key)?;
    match field {
        0x30f7 => Ok(sync.kind as i32),
        0x30f8 => Ok(if sync.original.is_some() {
            0x3146
        } else {
            0x30f0
        }),
        0x30f1 => Ok(if sync.wait(0)? { SIGNALED } else { UNSIGNALED }),
        _ => Err(BAD_ATTRIBUTE),
    }
}
unsafe extern "C" fn query_khr(d: P, key: P, field: i32, out: *mut i32) -> u32 {
    accept(query(d, key, field).and_then(|v| {
        if out.is_null() {
            return Err(BAD_PARAMETER);
        }
        // SAFETY: one writable EGLint from the caller.
        unsafe { out.write(v) }
        Ok(1)
    }))
}
unsafe extern "C" fn query_core(d: P, key: P, field: i32, out: *mut isize) -> u32 {
    accept(query(d, key, field).and_then(|v| {
        if out.is_null() {
            return Err(BAD_PARAMETER);
        }
        // SAFETY: one writable EGLAttrib from the caller.
        unsafe { out.write(v as isize) }
        Ok(1)
    }))
}
extern "C" fn duplicate(d: P, key: P) -> i32 {
    get(d, key)
        .and_then(|sync| {
            if sync.kind != NATIVE || sync.submitted.wait(0)?.is_none() {
                return Err(BAD_PARAMETER);
            }
            let fd = (sync.table.export_fence)(sync.key as P);
            if fd < 0 {
                return Err(BAD_ALLOC);
            }
            Ok(fd)
        })
        .unwrap_or_else(|e| fail(e, -1))
}
pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"eglCreateSync" => create_core as Proc,
        b"eglCreateSyncKHR" => create_khr as Proc,
        b"eglDestroySync" | b"eglDestroySyncKHR" => destroy as Proc,
        b"eglGetSyncAttrib" => query_core as Proc,
        b"eglGetSyncAttribKHR" => query_khr as Proc,
        b"eglClientWaitSync" | b"eglClientWaitSyncKHR" => client_wait as Proc,
        b"eglWaitSync" | b"eglWaitSyncKHR" => server_wait as Proc,
        b"eglDupNativeFenceFDANDROID" => duplicate as Proc,
        _ => null(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polling_never_waits_on_server_dependencies_or_publishes_an_egl_marker() {
        use std::cell::Cell;
        thread_local! {
            static READY:Cell<i32>=const{Cell::new(0)};
            static TIMEOUT:Cell<u64>=const{Cell::new(u64::MAX)};
        }
        extern "C" fn wait(_: P, timeout: u64) -> i32 {
            TIMEOUT.set(timeout);
            READY.get()
        }
        extern "C" fn destroy(_: P) -> bool {
            true
        }
        static TABLE: std::sync::OnceLock<Interop> = std::sync::OnceLock::new();
        let table = TABLE.get_or_init(|| {
            // SAFETY: the linked core retains the immutable interop table.
            let api =
                unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::INTEROP) }.unwrap();
            Interop {
                wait_fence: wait,
                destroy_fence: destroy,
                ..*unsafe { &*(api.interop)() }
            }
        });
        let producer = Arc::new(Published::default());
        let marker = Arc::new(Published::default());
        let mut context = state::Context::default();
        context.dependencies.push(Arc::new(Sync {
            table,
            key: 0,
            kind: FENCE,
            async_fence: false,
            original: None,
            submitted: producer.clone(),
        }));
        assert!(
            context
                .switch_with(|_| panic!("unresolved dependency"))
                .is_none()
        );
        context.markers.0.push((Arc::downgrade(&marker), false));
        context
            .poll_raster(|_| panic!("unpublished producer"))
            .unwrap();
        assert_eq!(TIMEOUT.get(), u64::MAX);
        producer.settle(Ok(()));
        context
            .poll_raster(|_| panic!("unsignaled dependency"))
            .unwrap();
        assert_eq!(TIMEOUT.get(), 0);
        assert_eq!(context.dependencies.len(), 1);
        READY.set(1);
        for status in [g31_abi::OCCLUSION_RETRY, g31_abi::OCCLUSION_PENDING, 0] {
            context.poll_raster(|_| Ok(status)).unwrap();
            assert!(context.dependencies.is_empty());
            assert!(context.switch_with(|_| panic!("pending marker")).is_none());
            assert_eq!(marker.wait(0), Ok(None));
        }
        // Only the regular full-context submission may publish success.
        context.markers.settle(Ok(()));
        assert_eq!(context.switch_with(|_| Some(0)), Some(Ok(())));
        assert_eq!(marker.wait(0), Ok(Some(0)));
        let failed = Arc::new(Published::default());
        context.markers.0.push((Arc::downgrade(&failed), false));
        context.dependencies.push(failed_dependency(table));
        assert_eq!(
            context.poll_raster(|_| panic!("lost dependency")),
            Err(CONTEXT_LOST)
        );
        assert_eq!(failed.wait(0), Err(CONTEXT_LOST));
        assert!(context.lost);
    }

    #[test]
    fn validate_native_fence_ownership_arguments() {
        let arg = [NATIVE_FD, 0, NONE as i32];
        // SAFETY: terminated EGLint and EGLAttrib test arrays.
        unsafe {
            assert_eq!(attributes(FENCE, arg.as_ptr()), Err(BAD_ATTRIBUTE));
            assert_eq!(attributes(NATIVE, arg.as_ptr()), Ok(0));
            let wide = arg.map(|n| n as isize);
            assert_eq!(attributes(NATIVE, wide.as_ptr()), Ok(0));
            assert_eq!(
                attributes(NATIVE, [NATIVE_FD, -2, NONE as i32].as_ptr()),
                Err(BAD_ATTRIBUTE)
            );
            assert_eq!(attributes(FENCE, null::<i32>()), Ok(-1));
        }
    }
    #[test]
    fn publication_is_monotonic_and_never_consumed_by_a_timeout() {
        let fence = Arc::new(Published::default());
        assert_eq!(fence.wait(0), Ok(None));
        assert_eq!(fence.wait(1000), Ok(None));
        let waiter = fence.clone();
        let t = std::thread::spawn(move || waiter.wait(FOREVER));
        fence.settle(Ok(()));
        fence.settle(Err(CONTEXT_LOST));
        assert_eq!(t.join().unwrap(), Ok(Some(FOREVER)));
        assert_eq!(fence.wait(0), Ok(Some(0)));
    }

    #[test]
    fn producer_loss_or_destruction_wakes_all_unpublished_waiters() {
        for destroy in [false, true] {
            let mut context = state::Context::default();
            let marker = Arc::new(Published::default());
            context.markers.0.push((Arc::downgrade(&marker), false));
            let (tx, rx) = std::sync::mpsc::channel();
            let waiters = [FOREVER, FOREVER].map(|timeout| {
                let marker = marker.clone();
                let tx = tx.clone();
                std::thread::spawn(move || tx.send(marker.wait(timeout)).unwrap())
            });
            if destroy {
                drop(context);
            } else {
                context.lose();
                assert!(context.lost && context.markers.is_empty());
            }
            for waiter in waiters {
                assert_eq!(
                    rx.recv_timeout(Duration::from_secs(2)),
                    Ok(Err(CONTEXT_LOST))
                );
                waiter.join().unwrap();
            }
            marker.settle(Ok(()));
            assert_eq!(marker.wait(0), Err(CONTEXT_LOST));
        }
    }
}
