//! The application connection identifies the X server and window. Every
//! Present, DRI3 and release operation uses a separate transport to that
//! same server. Only the owning worker services this connection.
mod events;
mod local;
mod native;
mod present_queue;
mod worker;

use super::{Caps, Frame, Platform, Render, Result, render_fd};
use ash::vk::{self, CompositeAlphaFlagsKHR as Alpha};
use std::{
    fs::File,
    os::{
        fd::OwnedFd,
        unix::fs::{FileTypeExt, MetadataExt},
    },
    sync::{Arc, Mutex},
    time::Duration,
};
use x11rb::{
    connection::Connection,
    cookie::{Cookie, VoidCookie},
    protocol::{dri3, present, sync, xproto},
    x11_utils::TryParse,
    xcb_ffi::XCBConnection,
};

const LOST: vk::Result = vk::Result::ERROR_SURFACE_LOST_KHR;
const STALE: vk::Result = vk::Result::ERROR_OUT_OF_DATE_KHR;
const FORMAT: vk::Result = vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
const OOM: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
const TIMEOUT: Duration = Duration::from_secs(2);

fn checked(c: &Arc<XCBConnection>, cookie: VoidCookie<'_, XCBConnection>) -> Result {
    if let Err(error) = native::roundtrip(c, TIMEOUT) {
        cookie.ignore_error();
        return Err(error);
    }
    cookie.check().map_err(|_| LOST)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Visual {
    id: u32,
    root: u32,
    depth: u8,
    format: vk::Format,
    alpha: Alpha,
}

fn pixel_format(depth: u8, visual: &xproto::Visualtype) -> Option<(vk::Format, Alpha)> {
    if visual.class != xproto::VisualClass::TRUE_COLOR || visual.bits_per_rgb_value != 8 {
        return None;
    }
    let format = match (visual.red_mask, visual.green_mask, visual.blue_mask) {
        (0xff0000, 0xff00, 0xff) => vk::Format::B8G8R8A8_UNORM,
        (0xff, 0xff00, 0xff0000) => vk::Format::R8G8B8A8_UNORM,
        _ => return None,
    };
    let alpha = match depth {
        24 => Alpha::OPAQUE,
        32 => Alpha::PRE_MULTIPLIED | Alpha::INHERIT,
        _ => return None,
    };
    Some((format, alpha))
}

fn visual(c: &XCBConnection, id: u32) -> Result<Visual> {
    let setup = c.setup();
    if id == 0 || setup.image_byte_order != xproto::ImageOrder::LSB_FIRST {
        return Err(FORMAT);
    }
    for screen in &setup.roots {
        for depth in &screen.allowed_depths {
            if let Some(v) = depth.visuals.iter().find(|v| v.visual_id == id) {
                let (format, alpha) = pixel_format(depth.depth, v).ok_or(FORMAT)?;
                if !setup
                    .pixmap_formats
                    .iter()
                    .any(|f| f.depth == depth.depth && f.bits_per_pixel == 32)
                {
                    return Err(FORMAT);
                }
                return Ok(Visual {
                    id,
                    root: screen.root,
                    depth: depth.depth,
                    format,
                    alpha,
                });
            }
        }
    }
    Err(FORMAT)
}

fn answer<T: TryParse>(c: &Arc<XCBConnection>, query: Cookie<'_, XCBConnection, T>) -> Result<T> {
    if let Err(error) = native::roundtrip(c, TIMEOUT) {
        // In particular, never leave a pending geometry error on the
        // borrowed application connection if the setup probe times out.
        query.discard_reply_and_errors();
        return Err(error);
    }
    query.reply().map_err(|_| LOST)
}

fn describe(c: &Arc<XCBConnection>, window: u32) -> Result<(Visual, [u32; 2])> {
    if window == 0 {
        return Err(LOST);
    }
    let g = answer(
        c,
        xproto::get_geometry(c.as_ref(), window).map_err(|_| LOST)?,
    )?;
    let a = answer(
        c,
        xproto::get_window_attributes(c.as_ref(), window).map_err(|_| LOST)?,
    )?;
    let vis = visual(c, a.visual)?;
    if a.class != xproto::WindowClass::INPUT_OUTPUT || vis.root != g.root || vis.depth != g.depth {
        return Err(LOST);
    }
    Ok((vis, [g.width.into(), g.height.into()]))
}

fn device_number(fd: OwnedFd) -> Option<u64> {
    let metadata = File::from(fd).metadata().ok()?;
    metadata
        .file_type()
        .is_char_device()
        .then_some(metadata.rdev())
}

fn compatible(
    c: &Arc<XCBConnection>,
    abort: &local::Interrupt,
    v: Visual,
    window: u32,
    expected: u64,
) -> Result {
    let dri = answer(
        c,
        dri3::query_version(c.as_ref(), 1, 2).map_err(|_| FORMAT)?,
    )?;
    let present = answer(
        c,
        present::query_version(c.as_ref(), 1, 2).map_err(|_| FORMAT)?,
    )?;
    let sync = answer(c, sync::initialize(c.as_ref(), 3, 1).map_err(|_| FORMAT)?)?;
    if (dri.major_version, dri.minor_version) < (1, 2)
        || present.major_version < 1
        || (sync.major_version, sync.minor_version) < (3, 1)
    {
        return Err(FORMAT);
    }
    let modifiers =
        dri3::get_supported_modifiers(c.as_ref(), window, v.depth, 32).map_err(|_| FORMAT)?;
    let modifiers = answer(c, modifiers)?;
    if !(modifiers.screen_modifiers.contains(&0) || modifiers.window_modifiers.contains(&0)) {
        return Err(FORMAT);
    }
    let device = dri3::open(c.as_ref(), v.root, 0).map_err(|_| FORMAT)?;
    if native::roundtrip(c, TIMEOUT).is_err() {
        // A queued FD response must be consumed even when the following
        // reply timed out. Cut off this private socket before consuming so
        // a server that never responds cannot leave us waiting in reply().
        abort.stop();
        let _ = device.reply();
        return Err(LOST);
    }
    let device = device.reply().map_err(|_| FORMAT)?;
    if device.nfd != 1 {
        return Err(FORMAT);
    }
    // An identical GPU model is insufficient. Require the same character
    // device as the render file validated during physical-device discovery.
    let actual = device_number(device.device_fd).ok_or(FORMAT)?;
    if actual != expected {
        return Err(FORMAT);
    }
    Ok(())
}

struct Server {
    conn: Arc<XCBConnection>,
    abort: Arc<local::Interrupt>,
    window: u32,
    visual: Visual,
    supported: bool,
    state: present_queue::State,
}

impl Server {
    fn new(caller: &XCBConnection, window: u32, expected: Visual) -> Result<Self> {
        let (conn, abort) = local::open(caller)?;
        let (visual, _) = describe(&conn, window)?;
        if visual != expected {
            return Err(LOST);
        }
        let state = present_queue::State::new(&conn, window, visual)?;
        Ok(Self {
            conn,
            abort,
            window,
            visual,
            supported: false,
            state,
        })
    }
    fn extent(&self) -> Result<[u32; 2]> {
        let (visual, extent) = describe(&self.conn, self.window)?;
        if visual != self.visual {
            return Err(LOST);
        }
        Ok(extent)
    }
}

impl Server {
    fn caps(&mut self, expected: u64) -> Result<Caps> {
        let extent = self.extent()?;
        compatible(&self.conn, &self.abort, self.visual, self.window, expected)?;
        self.supported = true;
        Ok(Caps {
            extent: Some(extent),
            format: self.visual.format,
            alpha: self.visual.alpha,
        })
    }

    fn register(&mut self, frame: Frame, fd: OwnedFd, stride: u32) -> Result {
        if frame.mode != vk::PresentModeKHR::FIFO
            || !self.supported
            || frame.format != self.visual.format
            || !self.visual.alpha.contains(frame.alpha)
            || frame.alpha.as_raw().count_ones() != 1
        {
            return Err(FORMAT);
        }
        if frame.size != self.extent()? || frame.size.iter().any(|v| !(1..=16384).contains(v)) {
            return Err(STALE);
        }
        let file = File::from(fd);
        if !stride.is_multiple_of(64)
            || stride < 4 * frame.size[0]
            || file.metadata().map_err(|_| FORMAT)?.len()
                < u64::from(stride) * u64::from(frame.size[1])
        {
            return Err(FORMAT);
        }
        // Finish all blocking DRI3 setup before taking the frame map lock.
        let image = present_queue::Image::new(
            &self.conn,
            self.window,
            self.visual.depth,
            frame.size,
            file.into(),
            stride,
        )?;
        self.state.register(frame.key, image)
    }
}

fn attach(caller: Arc<XCBConnection>, window: u32) -> Result<Arc<dyn Platform>> {
    let (visual, _) = describe(&caller, window)?;
    let server = Server::new(&caller, window, visual)?;
    worker::Surface::spawn(server).map(|surface| Arc::new(surface) as Arc<dyn Platform>)
}

pub(super) fn xcb_available() -> bool {
    cfg!(target_os = "linux") && native::api().is_ok()
}
pub(super) fn xlib_available() -> bool {
    cfg!(target_os = "linux") && native::xlib().is_ok()
}

pub(super) unsafe fn xcb_create(
    info: &vk::XcbSurfaceCreateInfoKHR<'_>,
) -> Result<Arc<dyn Platform>> {
    if info.s_type != vk::StructureType::XCB_SURFACE_CREATE_INFO_KHR
        || !info.flags.is_empty()
        || !info.p_next.is_null()
    {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let conn = unsafe { native::borrow(info.connection) }?;
    attach(conn, info.window)
}
pub(super) unsafe fn xlib_create(
    info: &vk::XlibSurfaceCreateInfoKHR<'_>,
) -> Result<Arc<dyn Platform>> {
    if info.s_type != vk::StructureType::XLIB_SURFACE_CREATE_INFO_KHR
        || !info.flags.is_empty()
        || !info.p_next.is_null()
    {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let conn = unsafe { native::from_display(info.dpy) }?;
    attach(conn, info.window.try_into().map_err(|_| LOST)?)
}
fn support(render: &Render, c: Arc<XCBConnection>, id: u32) -> Result {
    let v = visual(&c, id)?;
    let expected = device_number(render_fd(render)?).ok_or(FORMAT)?;
    let (private, abort) = local::open(&c)?;
    if visual(&private, id)? != v {
        return Err(LOST);
    }
    compatible(&private, &abort, v, v.root, expected)
}
pub(super) unsafe fn xcb_support(
    render: &Render,
    conn: *mut vk::xcb_connection_t,
    visual: vk::xcb_visualid_t,
) -> bool {
    unsafe { native::borrow(conn) }
        .and_then(|c| support(render, c, visual))
        .is_ok()
}
pub(super) unsafe fn xlib_support(
    render: &Render,
    display: *mut vk::Display,
    visual: vk::VisualID,
) -> bool {
    unsafe { native::from_display(display) }
        .and_then(|c| support(render, c, visual))
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_unsupported_visual_layouts_and_null_connections() {
        let mut v = xproto::Visualtype {
            class: xproto::VisualClass::TRUE_COLOR,
            bits_per_rgb_value: 8,
            red_mask: 0xff0000,
            green_mask: 0xff00,
            blue_mask: 0xff,
            ..Default::default()
        };
        let (format, alpha) = pixel_format(24, &v).unwrap();
        assert!(format == vk::Format::B8G8R8A8_UNORM && alpha == Alpha::OPAQUE);
        std::mem::swap(&mut v.red_mask, &mut v.blue_mask);
        let (format, alpha) = pixel_format(32, &v).unwrap();
        assert!(format == vk::Format::R8G8B8A8_UNORM && alpha.contains(Alpha::PRE_MULTIPLIED));
        assert!(pixel_format(30, &v).is_none());
        v.class = xproto::VisualClass::DIRECT_COLOR;
        assert!(pixel_format(24, &v).is_none());
        v.class = xproto::VisualClass::TRUE_COLOR;
        v.red_mask = 0x3ff;
        assert!(pixel_format(32, &v).is_none());
        unsafe {
            assert!(xcb_create(&vk::XcbSurfaceCreateInfoKHR::default()).is_err());
            assert!(xlib_create(&vk::XlibSurfaceCreateInfoKHR::default()).is_err());
        }
    }
}
