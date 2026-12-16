//! A bounded pool per native window. Releasing an EGLSurface cannot
//! release storage still in use by the compositor; the session retains
//! the exported dma-buf through the matching implicit or explicit release.
use super::{Image, Render, Storage, linear_size};
use crate::{
    BAD_ACCESS, BAD_ALLOC, BAD_MATCH, BAD_NATIVE_WINDOW, BAD_SURFACE, CONTEXT_LOST, P,
    state::{self, Result, lock},
    wayland::{Error, Frame, Geometry, Session},
};
use std::{
    os::fd::{FromRawFd, OwnedFd},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(2);

#[cfg(target_os = "linux")]
fn same_device(render: &Render, main: u64) -> Result<bool> {
    use std::{fs::File, os::unix::fs::MetadataExt};
    let interop = state::interop()?;
    // SAFETY: this render device lives across the call. A successful
    // export gives the caller an owned duplicate of the render file.
    let raw = unsafe { (interop.render_fd)(render.handle) };
    if raw < 0 {
        return Err(BAD_ACCESS);
    }
    let file = unsafe { File::from_raw_fd(raw) };
    let gpu = file.metadata().map_err(|_| BAD_ACCESS)?.rdev();
    if gpu == main {
        return Ok(true);
    }
    let identity = |number: u64| {
        let path = format!(
            "/sys/dev/char/{}:{}/device",
            libc::major(number),
            libc::minor(number)
        );
        std::fs::canonicalize(path).map_err(|_| BAD_MATCH)
    };
    Ok(identity(gpu)? == identity(main)?)
}
#[cfg(not(target_os = "linux"))]
fn same_device(_: &Render, _: u64) -> Result<bool> {
    Err(BAD_MATCH)
}

fn egl(error: Error) -> i32 {
    match error {
        Error::BadWindow | Error::AbiMismatch | Error::WrongDisplay | Error::Stale => {
            BAD_NATIVE_WINDOW
        }
        Error::UnsupportedSync | Error::UnsupportedFormat | Error::InvalidGeometry => BAD_MATCH,
        Error::AlreadyBound | Error::OutOfMemory => BAD_ALLOC,
        Error::Timeout | Error::WouldBlock => BAD_ACCESS,
        _ => BAD_SURFACE,
    }
}

struct Back {
    storage: Storage,
    stride: u32,
    size: [u32; 2],
}

impl Back {
    fn new(render: &Arc<Render>, size: [u32; 2]) -> Result<Self> {
        let (stride, len) = linear_size(size[0], size[1]).ok_or(BAD_ALLOC)?;
        // SAFETY: display holds the render device over allocation.
        let bo = unsafe { (render.api.create)(render.handle, len) };
        if bo.is_null() {
            return Err(BAD_ALLOC);
        }
        Ok(Self {
            storage: Storage {
                render: render.clone(),
                bo,
            },
            stride,
            size,
        })
    }
    fn dma(&self) -> Result<OwnedFd> {
        // SAFETY: the backing BO remains pinned through this fresh export.
        let raw = unsafe { (self.storage.render.api.export)(self.storage.bo) };
        if raw < 0 {
            return Err(BAD_ALLOC);
        }
        Ok(unsafe { OwnedFd::from_raw_fd(raw) })
    }
}

pub(super) struct Chain {
    pub(super) id: usize,
    pub(super) native: usize,
    session: Arc<Mutex<Session>>,
    render: Arc<Render>,
    format: u32,
    explicit: bool,
    main: Option<u64>,
    back: Option<Back>,
    submitted: Vec<(u64, Back)>,
}

impl Drop for Chain {
    fn drop(&mut self) {
        lock(&self.session).detach(self.id);
    }
}

impl Chain {
    pub(super) unsafe fn create(
        session: Arc<Mutex<Session>>,
        render: Arc<Render>,
        window: P,
        format: u32,
    ) -> Result<Self> {
        let mut client = lock(&session);
        if !client.formats().contains(&(format, 0)) {
            return Err(BAD_MATCH);
        }
        let main = client.main_device();
        if let Some(device) = main
            && !same_device(&render, device)?
        {
            // A main_device change requires renegotiation. Do not guess
            // cross-GPU importability from a matching fourcc alone.
            return Err(BAD_MATCH);
        }
        let explicit = client.explicit_available();
        // SAFETY: this is only reached for EGL_PLATFORM_WAYLAND and the
        // explicit native window supplied to eglCreateWindowSurface.
        let id = unsafe { client.register(window, 1, explicit) }.map_err(egl)?;
        drop(client);
        Ok(Self {
            id,
            native: window as usize,
            session,
            render,
            format,
            explicit,
            main,
            back: None,
            submitted: Vec::new(),
        })
    }

    fn geometry(&self) -> Result<Geometry> {
        lock(&self.session).geometry(self.id).map_err(egl)
    }
    pub(super) fn size(&self) -> Result<[u32; 2]> {
        let size = self.geometry()?.pixels.map(|n| n as u32);
        linear_size(size[0], size[1]).ok_or(BAD_ALLOC)?;
        Ok(size)
    }

    fn reap(&mut self, size: [u32; 2]) -> Result<()> {
        let mut client = lock(&self.session);
        client.pump(Duration::ZERO).map_err(egl)?;
        let mut index = 0;
        while index < self.submitted.len() {
            match client.take_release(self.submitted[index].0) {
                Ok(()) => {
                    let (_, back) = self.submitted.swap_remove(index);
                    if self.back.is_none() && back.size == size {
                        self.back = Some(back)
                    }
                }
                Err(Error::WouldBlock) => index += 1,
                Err(e) => return Err(egl(e)),
            }
        }
        Ok(())
    }

    pub(super) fn image(&mut self, size: [u32; 2], wait: bool) -> Result<Option<Image>> {
        if self.back.as_ref().is_some_and(|b| b.size != size) {
            self.back = None
        }
        let start = Instant::now();
        while self.back.is_none() {
            self.reap(size)?;
            if self.back.is_some() {
                break;
            }
            if self.submitted.len() < 3 {
                self.back = Some(Back::new(&self.render, size)?);
                break;
            }
            if !wait {
                return Ok(None);
            }
            if start.elapsed() >= LIMIT {
                return Err(BAD_ACCESS);
            }
            lock(&self.session)
                .pump(Duration::from_millis(2))
                .map_err(egl)?;
        }
        let back = self.back.as_ref().ok_or(BAD_ALLOC)?;
        Ok(Some(Image {
            ticket: 0,
            render: self.render.handle,
            storage: back.storage.bo,
            stride: back.stride,
            offset: 0,
        }))
    }

    fn acquire_sync(&self) -> Result<Option<OwnedFd>> {
        if !self.explicit {
            return Ok(None);
        }
        let interop = state::interop()?;
        // SAFETY: the synchronous GL flush has completed the submitted draw
        // and its JS0 fence. Export a real materialized binary sync_file.
        let key = unsafe { (interop.create_fence)(self.render.handle, -1) };
        if key.is_null() {
            return Err(CONTEXT_LOST);
        }
        let raw = (interop.export_fence)(key);
        (interop.destroy_fence)(key);
        if raw < 0 {
            return Err(BAD_ACCESS);
        }
        // SAFETY: positive export transfers one new descriptor.
        Ok(Some(unsafe { OwnedFd::from_raw_fd(raw) }))
    }

    pub(super) fn swap(&mut self) -> Result<()> {
        let start = Instant::now();
        loop {
            let mut client = lock(&self.session);
            if client.main_device() != self.main {
                return Err(BAD_MATCH);
            }
            if client.can_present(self.id).map_err(egl)? {
                break;
            }
            if start.elapsed() >= LIMIT {
                return Err(BAD_ACCESS);
            }
            // Returning from one frame callback paces the producer. It is
            // never interpreted as permission to reuse a submitted image.
            client.pump(Duration::from_millis(4)).map_err(egl)?;
        }
        self.submitted.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        let geometry = self.geometry()?;
        let back = self.back.as_ref().ok_or(BAD_SURFACE)?;
        if geometry.pixels.map(|n| n as u32) != back.size {
            return Err(BAD_NATIVE_WINDOW);
        }
        let frame = Frame {
            geometry,
            format: self.format,
            modifier: 0,
            offset: 0,
            stride: back.stride,
            dma: back.dma()?,
            acquire: self.acquire_sync()?,
        };
        let token = lock(&self.session).submit(self.id, frame).map_err(egl)?;
        let back = self.back.take().ok_or(BAD_SURFACE)?;
        self.submitted.push((token, back));
        // Do not hold the shared session lock through a long wait, so
        // unrelated windows can drain their own callbacks as well.
        loop {
            let mut client = lock(&self.session);
            match client.wait_commit(token, Duration::from_millis(4)) {
                Ok(()) => return Ok(()),
                Err(Error::Timeout) if start.elapsed() < LIMIT => continue,
                Err(e) => return Err(egl(e)),
            }
        }
    }
}
