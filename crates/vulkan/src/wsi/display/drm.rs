//! Linux 7.1.2 drm.h, drm_mode.h and sync_file.h. Only the caller's file
//! description is used. No SET_MASTER, SET_CLIENT_CAP, event request or
//! read on the DRM fd. Atomic properties must already be visible.
use crate::queue::Render;
use std::{
    fs::File,
    io,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::Arc,
};

const XR24: u32 = u32::from_le_bytes(*b"XR24");
const XB24: u32 = u32::from_le_bytes(*b"XB24");
const CRTC: u32 = 0xcccc_cccc;
const PLANE: u32 = 0xeeee_eeee;
const CONNECTOR: u32 = 0xc0c0_c0c0;
const TEST_ONLY: u32 = 0x100;
const NONBLOCK: u32 = 0x200;

macro_rules! record {
    ($name:ident, $bytes:literal, $nr:expr, { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[repr(C)]
        #[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
        struct $name { $($field: $ty),+ }
        const _: () = assert!(size_of::<$name>() == $bytes);
        impl $name {
            const REQUEST: u32 = 0xc000_6400 | ($bytes << 16) | $nr;
            fn call(&mut self, card: &Card) -> io::Result<()> {
                // SAFETY: record layout and all pointed arrays correspond
                // to this ioctl. All storage lives until its return.
                unsafe { ioctl(&card.file, Self::REQUEST, self) }
            }
        }
    }
}

unsafe fn ioctl<T>(file: &File, op: u32, value: &mut T) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: each caller supplies the matching LP64 UAPI record.
        if unsafe { libc::ioctl(file.as_raw_fd(), op as _, value as *mut T) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, op, value);
        Err(io::ErrorKind::Unsupported.into())
    }
}

record!(Capability, 16, 0x0c, { cap:u64, value:u64 });
record!(Resources, 64, 0xa0, {
    fb_ptr:u64, crtcs:u64, connectors:u64, encoder_ptr:u64,
    nfb:u32, ncrtc:u32, nconn:u32, nenc:u32, limits:[u32;4],
});
#[repr(C)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct Mode {
    clock: u32,
    h: u16,
    hsync: [u16; 2],
    htotal: u16,
    hskew: u16,
    v: u16,
    vsync: [u16; 2],
    vtotal: u16,
    vscan: u16,
    refresh: u32,
    flags: u32,
    kind: u32,
    name: [u8; 32],
}
record!(Crtc, 104, 0xa1, {
    connectors:u64, count:u32, id:u32, fb:u32, x:u32, y:u32, gamma:u32, valid:u32, mode:Mode,
});
record!(Encoder, 20, 0xa6, { id:u32, kind:u32, crtc:u32, possible:u32, clones:u32 });
record!(Port, 80, 0xa7, {
    encoders:u64, modes:u64, props:u64, values:u64,
    mode_count:u32, prop_count:u32, encoder_count:u32,
    encoder:u32, id:u32, kind:u32, index:u32, status:u32, width:u32, height:u32, subpixel:u32, pad:u32,
});
record!(Property, 64, 0xaa, {
    values:u64, enums:u64, id:u32, flags:u32, name:[u8;32], value_count:u32, enum_count:u32,
});
record!(Planes,16,0xb5,{ids:u64,count:u32,pad:u32});
record!(Plane,32,0xb6,{id:u32,crtc:u32,fb:u32,possible:u32,gamma:u32,count:u32,formats:u64});
record!(Properties,32,0xb9,{props:u64,values:u64,count:u32,id:u32,kind:u32,pad:u32});
record!(Lease,16,0xc8,{count:u32,pad:u32,objects:u64});
record!(Dumb,32,0xb2,{height:u32,width:u32,bpp:u32,flags:u32,handle:u32,pitch:u32,size:u64});
record!(Destroy,4,0xb4,{handle:u32});
record!(Prime,12,0x2d,{handle:u32,flags:u32,fd:i32});
record!(Framebuffer,104,0xb8,{
    id:u32,width:u32,height:u32,format:u32,flags:u32,
    handles:[u32;4],pitches:[u32;4],offsets:[u32;4],modifiers:[u64;4],
});
record!(CloseFb,8,0xd0,{id:u32,pad:u32});
record!(Atomic,56,0xbc,{
    flags:u32, count:u32, objects:u64, counts:u64, properties:u64, values:u64, reserved:u64, data:u64,
});
#[repr(C)]
#[derive(Default)]
struct SyncInfo {
    name: [u8; 32],
    status: i32,
    flags: u32,
    count: u32,
    pad: u32,
    fences: u64,
}
const _: () = assert!(size_of::<SyncInfo>() == 56);

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}
fn unsupported() -> io::Error {
    io::ErrorKind::Unsupported.into()
}
fn array<T: Default + Clone>(n: u32) -> io::Result<Vec<T>> {
    if n > 16384 {
        return Err(invalid());
    }
    let mut v = Vec::new();
    v.try_reserve_exact(n as usize).map_err(io::Error::other)?;
    v.resize(n as usize, T::default());
    Ok(v)
}

pub(super) struct Card {
    file: File,
    pub node: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Output {
    pub connector: u32,
    pub crtc: u32,
    pub dimensions: [u32; 2],
    pub size: [u32; 2],
    pub millihz: u32,
    kind: u32,
    index: u32,
    encoder: u32,
    edid: u64,
    timings: Mode,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Route {
    pub output: Output,
    pub plane: u32,
    fb_prop: u32,
    fence_prop: u32,
    format: u32,
}

impl Route {
    pub fn bgra(self) -> bool {
        self.format == XR24
    }
}

fn timing(mut mode: Mode) -> io::Result<(Mode, u32)> {
    if mode.h == 0
        || mode.v == 0
        || mode.h > mode.htotal
        || mode.v > mode.vtotal
        || mode.clock == 0
        || mode.flags & 0x30 != 0
        || mode.vscan > 1
    {
        return Err(unsupported());
    }
    let pixels = u64::from(mode.htotal) * u64::from(mode.vtotal);
    let mhz = (u64::from(mode.clock) * 1_000_000 + pixels / 2) / pixels;
    if mhz == 0 || mhz > u64::from(u32::MAX) {
        return Err(invalid());
    }
    mode.kind = 0;
    mode.name.fill(0);
    mode.refresh = 0;
    Ok((mode, mhz as u32))
}

type Props = Vec<([u8; 32], u32, u64)>;
fn lookup(props: &Props, name: &[u8]) -> io::Result<(u32, u64)> {
    props
        .iter()
        .find(|(bytes, _, _)| bytes.split(|b| *b == 0).next() == Some(name))
        .map(|&(_, id, value)| (id, value))
        .ok_or_else(unsupported)
}

impl Card {
    pub fn duplicate(fd: i32) -> io::Result<Arc<Self>> {
        // SAFETY: duplicate first, without constructing a Rust borrow from
        // an untrusted fd. No changes to the original open file description.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a successful F_DUPFD_CLOEXEC creates one owned descriptor.
        let file = unsafe { File::from_raw_fd(dup) };
        let node = node(&file)?;
        static FILES: g31_abi::open_file::Files<Card> = g31_abi::open_file::Files::new();
        FILES.get_or_open(
            file,
            |card| &card.file,
            |file| {
                let card = Card { file, node };
                for (id, mask) in [(1, 1), (5, 2)] {
                    let mut cap = Capability { cap: id, value: 0 };
                    cap.call(&card)?;
                    if cap.value & mask == 0 {
                        return Err(unsupported());
                    }
                }
                Ok(card)
            },
        )
    }

    fn resources(&self) -> io::Result<(Vec<u32>, Vec<u32>)> {
        for _ in 0..4 {
            let mut counts = Resources::default();
            counts.call(self)?;
            let mut crtcs = array::<u32>(counts.ncrtc)?;
            let mut ports = array::<u32>(counts.nconn)?;
            let mut r = Resources {
                crtcs: crtcs.as_mut_ptr() as u64,
                connectors: ports.as_mut_ptr() as u64,
                ncrtc: counts.ncrtc,
                nconn: counts.nconn,
                ..Default::default()
            };
            r.call(self)?;
            if (r.ncrtc, r.nconn) == (counts.ncrtc, counts.nconn)
                && !ports.contains(&0)
                && !crtcs.contains(&0)
            {
                return Ok((crtcs, ports));
            }
        }
        Err(io::ErrorKind::WouldBlock.into())
    }

    fn properties(&self, id: u32, kind: u32) -> io::Result<Props> {
        let mut p = Properties {
            id,
            kind,
            ..Default::default()
        };
        p.call(self)?;
        let mut ids = array::<u32>(p.count)?;
        let mut values = array::<u64>(p.count)?;
        p.props = ids.as_mut_ptr() as u64;
        p.values = values.as_mut_ptr() as u64;
        p.call(self)?;
        if p.count as usize != ids.len() || ids.contains(&0) {
            return Err(invalid());
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(ids.len())
            .map_err(io::Error::other)?;
        for (id, value) in ids.into_iter().zip(values) {
            let mut prop = Property {
                id,
                ..Default::default()
            };
            prop.call(self)?;
            result.push((prop.name, id, value));
        }
        Ok(result)
    }

    fn port(&self, id: u32) -> io::Result<Port> {
        // A zero mode count could force a reprobe. Do not initiate one on
        // a borrowed master, even when only checking the current route.
        let mut scratch = Mode::default();
        let mut port = Port {
            id,
            mode_count: 1,
            modes: std::ptr::from_mut(&mut scratch) as u64,
            ..Default::default()
        };
        port.call(self)?;
        Ok(port)
    }
    fn encoder(&self, id: u32) -> io::Result<Encoder> {
        let mut e = Encoder {
            id,
            ..Default::default()
        };
        e.call(self)?;
        Ok(e)
    }

    pub fn observe(&self, id: u32) -> io::Result<Option<(Output, u32)>> {
        let (crtcs, ports) = self.resources()?;
        if !ports.contains(&id) {
            return Err(invalid());
        }
        let p = self.port(id)?;
        if p.status != 1 || p.encoder == 0 {
            return Ok(None);
        }
        let e = self.encoder(p.encoder)?;
        if e.crtc == 0 {
            return Ok(None);
        }
        let mask = crtc_mask(&crtcs, e.crtc)?;
        if e.possible & mask == 0 {
            return Ok(None);
        }
        for other in ports.into_iter().filter(|x| *x != id) {
            let port = self.port(other)?;
            if port.encoder != 0 && self.encoder(port.encoder)?.crtc == e.crtc {
                return Ok(None);
            }
        }
        let mut state = Crtc {
            id: e.crtc,
            ..Default::default()
        };
        state.call(self)?;
        if state.valid == 0 || state.fb == 0 || state.x != 0 || state.y != 0 {
            return Ok(None);
        }
        let (timings, millihz) = match timing(state.mode) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        let props = self.properties(id, CONNECTOR)?;
        Ok(Some((
            Output {
                connector: id,
                crtc: e.crtc,
                kind: p.kind,
                index: p.index,
                encoder: e.id,
                dimensions: [p.width, p.height],
                size: [timings.h.into(), timings.v.into()],
                millihz,
                edid: lookup(&props, b"EDID").map_or(0, |(_, id)| id),
                timings,
            },
            state.fb,
        )))
    }

    // DRM_IOCTL_MODE_GET_LEASE is itself DRM_MASTER-only on Linux 7.1.2.
    // It additionally tells us which objects the active lease owns.
    fn authorized(&self, output: Output, plane: u32) -> io::Result<()> {
        let mut a = Lease::default();
        a.call(self)?;
        let mut objects = array::<u32>(a.count)?;
        a.objects = objects.as_mut_ptr() as u64;
        a.call(self)?;
        if a.count as usize != objects.len()
            || ![output.connector, output.crtc, plane]
                .iter()
                .all(|id| objects.contains(id))
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    }

    pub fn acquire(&self, output: Output) -> io::Result<(Route, u32)> {
        let (now, fb) = self.observe(output.connector)?.ok_or_else(unsupported)?;
        if now != output {
            return Err(unsupported());
        }
        let (crtcs, _) = self.resources()?;
        let mask = crtc_mask(&crtcs, output.crtc)?;
        let props = self.properties(output.crtc, CRTC)?;
        if lookup(&props, b"ACTIVE")?.1 != 1 {
            return Err(unsupported());
        }
        let fence_prop = lookup(&props, b"OUT_FENCE_PTR")?.0;
        let mut list = Planes::default();
        list.call(self)?;
        let mut ids = array::<u32>(list.count)?;
        list.ids = ids.as_mut_ptr() as u64;
        list.call(self)?;
        if list.count as usize != ids.len() {
            return Err(invalid());
        }
        for id in ids {
            let mut plane = Plane {
                id,
                ..Default::default()
            };
            plane.call(self)?;
            if plane.crtc != output.crtc || plane.fb != fb || plane.possible & mask == 0 {
                continue;
            }
            let props = self.properties(id, PLANE)?;
            if lookup(&props, b"type")?.1 != 1 {
                continue;
            }
            let fb_prop = validate_plane(&props, output.size, output.crtc, fb)?;
            self.authorized(output, id)?;
            let mut formats = array::<u32>(plane.count)?;
            plane.formats = formats.as_mut_ptr() as u64;
            plane.call(self)?;
            if plane.count as usize != formats.len() || plane.fb != fb || plane.crtc != output.crtc
            {
                return Err(invalid());
            }
            let format = [XR24, XB24]
                .into_iter()
                .find(|x| formats.contains(x))
                .ok_or_else(unsupported)?;
            let route = Route {
                output,
                plane: id,
                fb_prop,
                fence_prop,
                format,
            };
            self.test(route, fb)?;
            return Ok((route, fb));
        }
        Err(unsupported())
    }

    pub fn verify(&self, route: Route, expected: u32) -> io::Result<()> {
        self.authorized(route.output, route.plane)?;
        let (now, fb) = self
            .observe(route.output.connector)?
            .ok_or_else(unsupported)?;
        if now != route.output || fb != expected {
            return Err(invalid());
        }
        let props = self.properties(route.plane, PLANE)?;
        if validate_plane(&props, now.size, now.crtc, fb)? != route.fb_prop {
            return Err(invalid());
        }
        Ok(())
    }

    /// Count-only lease query. No connector reprobe, array allocation,
    /// waiting for vblank, or reading events from the application fd.
    pub fn still_master(&self) -> bool {
        let mut lease = Lease::default();
        match lease.call(self) {
            Ok(()) => lease.count != 0,
            Err(e) => matches!(
                e.kind(),
                io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
            ),
        }
    }
}

fn crtc_mask(crtcs: &[u32], crtc: u32) -> io::Result<u32> {
    crtcs
        .iter()
        .position(|id| *id == crtc)
        .and_then(|n| 1u32.checked_shl(n as u32))
        .ok_or_else(invalid)
}

fn validate_plane(props: &Props, size: [u32; 2], crtc: u32, fb: u32) -> io::Result<u32> {
    let [w, h] = size.map(u64::from);
    for (name, value) in [
        (b"CRTC_ID".as_slice(), u64::from(crtc)),
        (b"FB_ID", u64::from(fb)),
        (b"CRTC_X", 0),
        (b"CRTC_Y", 0),
        (b"CRTC_W", w),
        (b"CRTC_H", h),
        (b"SRC_X", 0),
        (b"SRC_Y", 0),
        (b"SRC_W", w << 16),
        (b"SRC_H", h << 16),
    ] {
        if lookup(props, name)?.1 != value {
            return Err(unsupported());
        }
    }
    for (name, expected) in [(b"rotation".as_slice(), 1), (b"alpha", 65535)] {
        if lookup(props, name).is_ok_and(|(_, v)| v != expected) {
            return Err(unsupported());
        }
    }
    Ok(lookup(props, b"FB_ID")?.0)
}

#[cfg(target_os = "linux")]
fn node(file: &File) -> io::Result<u64> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let m = file.metadata()?;
    if !m.file_type().is_char_device()
        || libc::major(m.rdev()) != 226
        || libc::minor(m.rdev()) >= 64
    {
        return Err(unsupported());
    }
    Ok(m.rdev())
}
#[cfg(not(target_os = "linux"))]
fn node(_: &File) -> io::Result<u64> {
    Err(unsupported())
}

// CLOSEFB relinquishes the file's framebuffer reference without disabling
// any plane. Even on ownership loss, KMS keeps any active FB and its GEM
// backing until a subsequent flip. Do not use RMFB as a fallback here.
pub(super) struct Scanout {
    card: Arc<Card>,
    handle: u32,
    pub fb: u32,
}
impl Drop for Scanout {
    fn drop(&mut self) {
        if self.fb != 0 {
            let _ = CloseFb {
                id: self.fb,
                pad: 0,
            }
            .call(&self.card);
        }
        let _ = Destroy {
            handle: self.handle,
        }
        .call(&self.card);
    }
}

fn check_dumb(d: Dumb, size: [u32; 2]) -> io::Result<()> {
    if d.handle == 0
        || d.pitch < size[0] * 4
        || !d.pitch.is_multiple_of(64)
        || d.size > u64::from(u32::MAX)
        || d.size < u64::from(d.pitch) * u64::from(size[1])
    {
        return Err(invalid());
    }
    Ok(())
}

impl Card {
    fn dumb(self: &Arc<Self>, size: [u32; 2]) -> io::Result<(Scanout, Dumb, OwnedFd)> {
        let mut d = Dumb {
            width: size[0].next_multiple_of(16),
            height: size[1],
            bpp: 32,
            ..Default::default()
        };
        d.call(self)?;
        if d.handle == 0 {
            return Err(invalid());
        }
        let bo = Scanout {
            card: self.clone(),
            handle: d.handle,
            fb: 0,
        };
        check_dumb(d, size)?;
        let mut prime = Prime {
            handle: d.handle,
            flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
            fd: -1,
        };
        prime.call(self)?;
        if prime.fd < 0 {
            return Err(invalid());
        }
        // SAFETY: a successful PRIME_HANDLE_TO_FD transferred this new fd.
        Ok((bo, d, unsafe { OwnedFd::from_raw_fd(prime.fd) }))
    }

    /// Display-only cards have a separate DRM namespace. Prove sharing
    /// through an actual display allocation and the selected render file.
    pub fn can_share(self: &Arc<Self>, render: &Render) -> io::Result<()> {
        if render.device.is_null()
            || !render.api.header.supports(
                g31_abi::MAJOR,
                g31_abi::MINOR,
                g31_abi::API_BYTES,
                g31_abi::PRIME,
            )
        {
            return Err(unsupported());
        }
        let (_pin, d, fd) = self.dumb([16, 1])?;
        // SAFETY: the Render owns the core token, and import borrows fd.
        let imported = unsafe { (render.api.import)(render.device, fd.as_raw_fd(), d.size) };
        if imported.is_null() {
            return Err(unsupported());
        }
        // SAFETY: release exactly the one newly obtained core pin.
        unsafe { (render.api.destroy)(imported) };
        Ok(())
    }

    pub fn allocate(self: &Arc<Self>, route: Route) -> io::Result<(Scanout, super::External)> {
        let [width, height] = route.output.size;
        let (mut bo, d, fd) = self.dumb([width, height])?;
        let mut fb = Framebuffer {
            width,
            height,
            format: route.format,
            handles: [bo.handle, 0, 0, 0],
            pitches: [d.pitch, 0, 0, 0],
            ..Default::default()
        };
        fb.call(self)?;
        if fb.id == 0 {
            return Err(invalid());
        }
        bo.fb = fb.id;
        self.test(route, fb.id)?;
        Ok((
            bo,
            super::External {
                fd,
                stride: d.pitch,
                bytes: d.size,
            },
        ))
    }

    fn test(&self, route: Route, fb: u32) -> io::Result<()> {
        self.commit(route, fb, None)
    }

    pub fn flip(&self, route: Route, fb: u32) -> io::Result<Flip> {
        let mut out = -1i32;
        self.commit(route, fb, Some(&mut out))?;
        if out < 0 {
            return Err(invalid());
        }
        // SAFETY: OUT_FENCE_PTR returned ownership of a fresh sync_file.
        Ok(Flip(unsafe { File::from_raw_fd(out) }))
    }

    fn commit(&self, route: Route, fb: u32, output: Option<&mut i32>) -> io::Result<()> {
        transaction(route, fb, output, |arg| arg.call(self))
    }
}

fn transaction(
    route: Route,
    fb: u32,
    output: Option<&mut i32>,
    issue: impl FnOnce(&mut Atomic) -> io::Result<()>,
) -> io::Result<()> {
    // A test-only transaction checks only the plane. The live commit
    // attaches a private completion fence to the associated CRTC. No
    // MODESET, no PAGE_FLIP_EVENT, no asynchronous retry on EINTR.
    let objects = [route.plane, route.output.crtc];
    let counts = [1u32, 1];
    let props = [route.fb_prop, route.fence_prop];
    let slot = output.map_or(0, |fd| std::ptr::from_mut(fd) as u64);
    let values = [u64::from(fb), slot];
    let mut arg = Atomic {
        flags: if slot == 0 { TEST_ONLY } else { NONBLOCK },
        count: if slot == 0 { 1 } else { 2 },
        objects: objects.as_ptr() as u64,
        counts: counts.as_ptr() as u64,
        properties: props.as_ptr() as u64,
        values: values.as_ptr() as u64,
        ..Default::default()
    };
    issue(&mut arg)
}

pub(super) struct Flip(File);
impl Flip {
    pub fn ready(&self) -> io::Result<bool> {
        let mut status = SyncInfo::default();
        // SAFETY: SYNC_IOC_FILE_INFO on the private, single-CRTC fence.
        unsafe { ioctl(&self.0, 0xc038_3e04, &mut status) }?;
        match status.status {
            0 => Ok(false),
            1 => Ok(true),
            -4095..=-1 => Err(io::Error::from_raw_os_error(-status.status)),
            _ => Err(invalid()),
        }
    }

    /// Only the explicit release path may wait. Never poll the DRM file.
    pub fn wait(&self) -> io::Result<()> {
        let mut p = libc::pollfd {
            fd: self.0.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one live sync_file and a single writable pollfd.
        let n = unsafe { libc::poll(&mut p, 1, 1000) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        if n == 0 || !self.ready()? {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn fixture(id: u32) -> Output {
    let mode = Mode {
        clock: 25200,
        h: 640,
        htotal: 800,
        v: 480,
        vtotal: 525,
        ..Default::default()
    };
    Output {
        connector: id,
        crtc: 31,
        encoder: 20,
        kind: 16,
        index: 1,
        dimensions: [72, 54],
        size: [640, 480],
        millihz: 60000,
        edid: 55,
        timings: mode,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        mem::offset_of,
        os::unix::net::UnixStream,
    };

    #[test]
    fn linux_lp64_topology_plane_and_completion_layouts() {
        assert_eq!(Resources::REQUEST, 0xc04064a0);
        assert_eq!(Crtc::REQUEST, 0xc06864a1);
        assert_eq!(Port::REQUEST, 0xc05064a7);
        assert_eq!(Plane::REQUEST, 0xc02064b6);
        assert_eq!(Framebuffer::REQUEST, 0xc06864b8);
        assert_eq!(Properties::REQUEST, 0xc02064b9);
        assert_eq!(Atomic::REQUEST, 0xc03864bc);
        assert_eq!(Lease::REQUEST, 0xc01064c8);
        assert_eq!(CloseFb::REQUEST, 0xc00864d0);
        assert_eq!(offset_of!(Crtc, mode), 36);
        assert_eq!(offset_of!(Port, id), 48);
        assert_eq!(offset_of!(Framebuffer, modifiers), 72);
        assert_eq!(offset_of!(Atomic, values), 32);
        assert_eq!(offset_of!(SyncInfo, status), 32);
        assert_eq!(offset_of!(SyncInfo, fences), 48);
        assert_eq!(size_of::<Mode>(), 68);
    }

    #[test]
    fn real_commit_writes_only_plane_fb_and_crtc_fence_without_event_or_modeset() {
        let route = Route {
            output: fixture(17),
            plane: 23,
            fb_prop: 301,
            fence_prop: 302,
            format: XR24,
        };
        transaction(route, 93, None, |arg| {
            assert_eq!((arg.count, arg.flags, arg.data), (1, 0x100, 0));
            Ok(())
        })
        .unwrap();
        let mut out = -1;
        let slot = std::ptr::from_mut(&mut out) as u64;
        transaction(route, 94, Some(&mut out), |arg| {
            assert_eq!(
                (arg.count, arg.flags, arg.data, arg.reserved),
                (2, 0x200, 0, 0)
            );
            // SAFETY: transaction holds these two-element vectors on the
            // stack for the callback. No kernel request is performed.
            unsafe {
                assert_eq!(*(arg.objects as *const [u32; 2]), [23, 31]);
                assert_eq!(*(arg.counts as *const [u32; 2]), [1, 1]);
                assert_eq!(*(arg.properties as *const [u32; 2]), [301, 302]);
                assert_eq!(*(arg.values as *const [u64; 2]), [94, slot]);
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn rejecting_a_non_drm_descriptor_does_not_consume_or_close_it() {
        let (mut client, mut producer) = UnixStream::pair().unwrap();
        producer.write_all(b"application event").unwrap();
        client.set_nonblocking(true).unwrap();
        assert!(Card::duplicate(client.as_raw_fd()).is_err());
        let mut event = [0u8; 17];
        client.read_exact(&mut event).unwrap();
        assert_eq!(&event, b"application event");
        assert_eq!(
            client.read(&mut event).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn refresh_rate_uses_timing_not_rounded_hertz_or_mode_labels() {
        let mode = fixture(1).timings;
        assert_eq!(timing(mode).unwrap().1, 60000);
        assert_eq!(
            timing(Mode {
                clock: 25175,
                refresh: 60,
                ..mode
            })
            .unwrap()
            .1,
            59940
        );
        assert_eq!(
            timing(Mode {
                kind: 1 << 5,
                name: [1; 32],
                ..mode
            })
            .unwrap()
            .0,
            mode
        );
        for m in [
            Mode { htotal: 0, ..mode },
            Mode { vscan: 2, ..mode },
            Mode { flags: 16, ..mode },
            Mode { clock: 0, ..mode },
        ] {
            assert!(timing(m).is_err());
        }
        assert_eq!(crtc_mask(&[9000, 31, 17], 31).unwrap(), 2);
        assert!(crtc_mask(&[1; 32], 31).is_err());
        assert!(array::<u32>(u32::MAX).is_err());
    }

    #[test]
    fn only_full_extent_unrotated_primary_and_real_dumb_pitch() {
        let fields = [
            ("FB_ID", 221),
            ("CRTC_ID", 31),
            ("CRTC_X", 0),
            ("CRTC_Y", 0),
            ("CRTC_W", 640),
            ("CRTC_H", 480),
            ("SRC_X", 0),
            ("SRC_Y", 0),
            ("SRC_W", 640u64 << 16),
            ("SRC_H", 480 << 16),
            ("rotation", 1),
            ("alpha", 65535),
        ];
        let mut props: Props = fields
            .into_iter()
            .enumerate()
            .map(|(i, (name, value))| {
                let mut data = [0; 32];
                data[..name.len()].copy_from_slice(name.as_bytes());
                (data, i as u32 + 100, value)
            })
            .collect();
        assert_eq!(validate_plane(&props, [640, 480], 31, 221).unwrap(), 100);
        for i in 0..props.len() {
            props[i].2 ^= 1;
            assert!(validate_plane(&props, [640, 480], 31, 221).is_err());
            props[i].2 ^= 1;
        }
        let d = Dumb {
            handle: 7,
            pitch: 128,
            size: 384,
            ..Default::default()
        };
        check_dumb(d, [17, 3]).unwrap();
        for bad in [
            Dumb { pitch: 64, ..d },
            Dumb { pitch: 68, ..d },
            Dumb { size: 383, ..d },
            Dumb { handle: 0, ..d },
        ] {
            assert!(check_dumb(bad, [17, 3]).is_err());
        }
    }
}
