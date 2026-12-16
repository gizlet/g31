//! GLX protocol objects are distinct from the application Window or Pixmap.
//! Creation and destruction use the server's actual FBConfig and XID.
use super::{
    P, Proc,
    config::{self, Config},
    x11::{Client, Screen, Visual, client, lock},
};
use std::{
    ffi::c_ulong,
    ptr::null,
    sync::{Arc, Mutex, Weak},
};
use x11rb::{
    connection::Connection,
    protocol::{glx, xproto},
};

pub type Xid = c_ulong;
pub const WIDTH: u32 = 0x801d;
pub const HEIGHT: u32 = 0x801e;
const EVENT_MASK: u32 = 0x801f;
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Native,
    Window,
    Pixmap,
    LegacyPixmap,
    Pbuffer,
}

pub struct Drawable {
    pub targets: super::present::Targets,
    owner: Weak<Client>,
    pub kind: Kind,
    pub native: u32,
    pub xid: u32,
    pub screen: Arc<Screen>,
    pub config: u32,
    pub depth: u8,
    pub depth_stencil: bool,
    pub extent: [u16; 2],
}

impl Drop for Drawable {
    fn drop(&mut self) {
        self.targets.detach();
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let Some(_live) = owner.subscriptions.connected() else {
            return;
        };
        let c = &owner.conn;
        let req = match self.kind {
            Kind::Window => glx::delete_window(c, self.xid),
            Kind::Pixmap => glx::destroy_pixmap(c, self.xid),
            Kind::LegacyPixmap => glx::destroy_glx_pixmap(c, self.xid),
            Kind::Pbuffer => glx::destroy_pbuffer(c, self.xid),
            Kind::Native => return,
        };
        if let Ok(cookie) = req {
            let _ = cookie.check();
        }
    }
}

fn geometry(client: &Client, screen: &Screen, xid: u32) -> Option<(u8, [u16; 2])> {
    let g = xproto::get_geometry(&client.conn, xid).ok()?.reply().ok()?;
    if g.root != screen.root || g.width == 0 || g.height == 0 {
        return None;
    }
    Some((g.depth, [g.width, g.height]))
}

pub fn lookup(
    client: &Arc<Client>,
    screen: &Arc<Screen>,
    cfg: &Config,
    xid: u32,
) -> Option<Arc<Mutex<Drawable>>> {
    if let Some(draw) = lock(&client.drawables).get(&xid).cloned() {
        let valid = {
            let d = lock(&draw);
            d.screen.index == screen.index && d.config == cfg.id
        };
        return valid.then_some(draw);
    }
    // Legacy glXMakeCurrent accepts a plain X window. It is owned by the
    // application, and must not receive a GLX DeleteWindow on unbind.
    let (depth, extent) = geometry(client, screen, xid)?;
    let attrs = xproto::get_window_attributes(&client.conn, xid)
        .ok()?
        .reply()
        .ok()?;
    if attrs.visual != cfg.visual {
        return None;
    }
    // Rebinding a live legacy window must not lose its color or D24S8
    // storage. Avoid owning the application window after the final unbind.
    let mut natives = lock(&client.natives);
    let key = (xid, cfg.id);
    if let Some(draw) = natives.get(&key).and_then(Weak::upgrade) {
        return Some(draw);
    }
    natives.retain(|_, draw| draw.strong_count() != 0);
    natives.try_reserve(1).ok()?;
    let draw = Arc::new(Mutex::new(Drawable {
        owner: Arc::downgrade(client),
        targets: Default::default(),
        kind: Kind::Native,
        native: xid,
        xid,
        screen: screen.clone(),
        config: cfg.id,
        depth,
        depth_stencil: cfg.get(12) == Some(24) && cfg.get(13) == Some(8),
        extent,
    }));
    natives.insert(key, Arc::downgrade(&draw));
    Some(draw)
}

impl Drawable {
    pub fn resize(&mut self, c: &Client) -> Option<()> {
        // Keep both back attachments until the submitted work retires.
        if self.targets.polling() {
            return Some(());
        }
        if matches!(self.kind, Kind::Native | Kind::Window) {
            let (depth, extent) = geometry(c, &self.screen, self.native)?;
            if depth != self.depth {
                return None;
            }
            if self.extent != extent {
                self.targets.resized();
                self.extent = extent;
            }
        }
        Some(())
    }
}

fn construct(
    client: &Arc<Client>,
    screen: &Arc<Screen>,
    cfg: &Config,
    kind: Kind,
    native: Xid,
    attrs: &[[u32; 2]],
) -> Option<u32> {
    let native = u32::try_from(native).ok()?;
    let s = screen.index as u32;
    let c = &client.conn;
    let required = match kind {
        Kind::Window => 1,
        Kind::Pixmap | Kind::LegacyPixmap => 2,
        Kind::Pbuffer => 4,
        Kind::Native => return None,
    };
    if cfg.get(config::DRAWABLE)? & required == 0 {
        return None;
    }
    let (depth, mut extent) = if kind == Kind::Pbuffer {
        (if cfg.get(11).unwrap_or(0) > 0 { 32 } else { 24 }, [0, 0])
    } else {
        geometry(client, screen, native)?
    };
    if kind == Kind::Window
        && xproto::get_window_attributes(c, native)
            .ok()?
            .reply()
            .ok()?
            .visual
            != cfg.visual
    {
        return None;
    }
    for &[k, v] in attrs {
        match (kind, k) {
            (Kind::Pbuffer, 0x8040) => extent[1] = v.try_into().ok()?,
            (Kind::Pbuffer, 0x8041) => extent[0] = v.try_into().ok()?,
            (Kind::Pbuffer, 0x801b | 0x801c) if v <= 1 => {}
            (_, EVENT_MASK) => {}
            _ => return None,
        }
    }
    if extent.contains(&0) {
        return None;
    }
    let raw = attrs.as_flattened();
    let xid = c.generate_id().ok()?;
    let mut map = lock(&client.drawables);
    map.try_reserve(1).ok()?;
    if map.contains_key(&xid) {
        return None;
    }
    match kind {
        Kind::Window => glx::create_window(c, s, cfg.id, native, xid, raw),
        Kind::Pixmap => glx::create_pixmap(c, s, cfg.id, native, xid, raw),
        Kind::LegacyPixmap => glx::create_glx_pixmap(c, s, cfg.visual, native, xid),
        Kind::Pbuffer => glx::create_pbuffer(c, s, cfg.id, xid, raw),
        Kind::Native => return None,
    }
    .ok()?
    .check()
    .ok()?;
    map.insert(
        xid,
        Arc::new(Mutex::new(Drawable {
            owner: Arc::downgrade(client),
            targets: Default::default(),
            kind,
            native,
            xid,
            screen: screen.clone(),
            config: cfg.id,
            depth,
            depth_stencil: cfg.get(12) == Some(24) && cfg.get(13) == Some(8),
            extent,
        })),
    );
    Some(xid)
}

unsafe fn create(d: P, config: P, kind: Kind, native: Xid, attrs: *const i32) -> Option<u32> {
    let client = client(d)?;
    let (screen, i) = client.config(config)?;
    // SAFETY: all attribute-list entry points use pairs terminated by zero.
    let attrs = unsafe { config::attributes(attrs, false) }?;
    construct(&client, &screen, &screen.configs[i], kind, native, &attrs)
}

unsafe extern "C" fn window(d: P, config: P, n: Xid, attrs: *const i32) -> Xid {
    // SAFETY: glXCreateWindow caller supplies a terminated list.
    unsafe { create(d, config, Kind::Window, n, attrs) }
        .unwrap_or(0)
        .into()
}
unsafe extern "C" fn pixmap(d: P, config: P, n: Xid, attrs: *const i32) -> Xid {
    // SAFETY: glXCreatePixmap caller supplies a terminated list.
    unsafe { create(d, config, Kind::Pixmap, n, attrs) }
        .unwrap_or(0)
        .into()
}
unsafe extern "C" fn pbuffer(d: P, config: P, attrs: *const i32) -> Xid {
    // SAFETY: glXCreatePbuffer caller supplies a terminated list.
    unsafe { create(d, config, Kind::Pbuffer, 0, attrs) }
        .unwrap_or(0)
        .into()
}

unsafe extern "C" fn legacy(d: P, v: *const Visual, pixmap: Xid) -> Xid {
    // SAFETY: glXCreateGLXPixmap borrows XVisualInfo.
    let Some(v) = (unsafe { v.as_ref() }) else {
        return 0;
    };
    let Some(c) = client(d) else { return 0 };
    let Some(s) = c.screen(v.screen) else {
        return 0;
    };
    let Some(cfg) = s
        .configs
        .iter()
        .find(|cfg| cfg.visual != 0 && u64::from(cfg.visual) == v.visualid)
    else {
        return 0;
    };
    construct(&c, &s, cfg, Kind::LegacyPixmap, pixmap, &[])
        .unwrap_or(0)
        .into()
}

fn destroy(d: P, xid: Xid, kind: Kind) {
    let (Some(c), Ok(id)) = (client(d), u32::try_from(xid)) else {
        return;
    };
    let mut map = lock(&c.drawables);
    if map.get(&id).is_some_and(|object| lock(object).kind == kind) {
        let old = map.remove(&id);
        drop(map);
        drop(old);
    }
}
extern "C" fn destroy_pixmap(d: P, n: Xid) {
    destroy(d, n, Kind::Pixmap)
}
extern "C" fn destroy_legacy(d: P, n: Xid) {
    destroy(d, n, Kind::LegacyPixmap)
}
extern "C" fn destroy_window(d: P, n: Xid) {
    destroy(d, n, Kind::Window)
}
extern "C" fn destroy_pbuffer(d: P, n: Xid) {
    destroy(d, n, Kind::Pbuffer)
}

fn attribute(d: P, xid: Xid, key: u32) -> Option<u32> {
    let c = client(d)?;
    let id = u32::try_from(xid).ok()?;
    let draw = lock(&c.drawables).get(&id).cloned()?;
    let mut draw = lock(&draw);
    match key {
        WIDTH | HEIGHT => {
            draw.resize(&c)?;
            Some(draw.extent[usize::from(key == HEIGHT)].into())
        }
        config::FB => Some(draw.config),
        _ => {
            let reply = glx::get_drawable_attributes(&c.conn, id)
                .ok()?
                .reply()
                .ok()?;
            reply
                .attribs
                .as_chunks::<2>()
                .0
                .iter()
                .find_map(|&[k, v]| (k == key).then_some(v))
        }
    }
}

unsafe extern "C" fn query(d: P, n: Xid, key: i32, out: *mut u32) {
    if !out.is_null()
        && let Some(value) = attribute(d, n, key as u32)
    {
        // SAFETY: caller's output word is writable.
        unsafe { out.write(value) }
    }
}
extern "C" fn select(d: P, n: Xid, mask: c_ulong) {
    let (Some(c), Ok(id), Ok(mask)) = (client(d), u32::try_from(n), u32::try_from(mask)) else {
        return;
    };
    if !lock(&c.drawables).contains_key(&id) {
        return;
    }
    if let Ok(req) = glx::change_drawable_attributes(&c.conn, id, &[EVENT_MASK, mask]) {
        let _ = req.check();
    }
}
unsafe extern "C" fn selected(d: P, n: Xid, out: *mut c_ulong) {
    if !out.is_null()
        && let Some(value) = attribute(d, n, EVENT_MASK)
    {
        // SAFETY: one unsigned long, which is wider than a wire word on LP64.
        unsafe { out.write(value.into()) }
    }
}

pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"glXCreateGLXPixmap" => legacy as Proc,
        b"glXCreatePixmap" => pixmap as Proc,
        b"glXCreateWindow" => window as Proc,
        b"glXCreatePbuffer" => pbuffer as Proc,
        b"glXDestroyGLXPixmap" => destroy_legacy as Proc,
        b"glXDestroyPixmap" => destroy_pixmap as Proc,
        b"glXDestroyWindow" => destroy_window as Proc,
        b"glXDestroyPbuffer" => destroy_pbuffer as Proc,
        b"glXQueryDrawable" => query as Proc,
        b"glXSelectEvent" => select as Proc,
        b"glXGetSelectedEvent" => selected as Proc,
        _ => null(),
    }
}
