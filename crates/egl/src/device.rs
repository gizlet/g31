//! EGLDeviceEXT identities come from validated render files. Resolve a
//! primary node only through that GPU's sysfs device, never by card number.
use super::{
    entry::accept,
    state::{self, Result},
    surface::Render,
    *,
};
use std::{
    ffi::CString,
    fs::{File, OpenOptions},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{FileTypeExt, MetadataExt},
        },
    },
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub const PLATFORM: u32 = 0x313f;
const BAD_DEVICE: i32 = 0x322b;
const DEVICE: i32 = 0x322c;
const PRIMARY: i32 = 0x3233;
const RENDER: i32 = 0x3377;

struct Node {
    number: u64,
    render: CString,
    primary: Option<CString>,
}

static NODES: Mutex<Vec<Arc<Node>>> = Mutex::new(Vec::new());

fn lookup(key: P) -> Result<Arc<Node>> {
    state::lock(&NODES)
        .iter()
        .find(|n| Arc::as_ptr(n).cast_mut().cast::<c_void>() == key)
        .cloned()
        .ok_or(BAD_DEVICE)
}

fn primary(path: &Path) -> Option<CString> {
    let device = Path::new("/sys/class/drm")
        .join(path.file_name()?)
        .join("device/drm");
    for file in std::fs::read_dir(device).ok()?.flatten() {
        let name = file.file_name();
        if name
            .to_str()?
            .strip_prefix("card")
            .and_then(|id| id.parse::<u32>().ok())
            .is_none()
        {
            continue;
        }
        let primary = Path::new("/dev/dri").join(name);
        if primary.metadata().ok()?.file_type().is_char_device() {
            return CString::new(primary.as_os_str().as_bytes()).ok();
        }
    }
    None
}

fn renders() -> impl Iterator<Item = PathBuf> {
    std::fs::read_dir("/dev/dri")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let minor = entry
                .file_name()
                .to_str()?
                .strip_prefix("renderD")?
                .parse::<u32>()
                .ok()?;
            (128..192).contains(&minor).then(|| entry.path())
        })
}

fn register(render: &Render) -> Result<P> {
    let api = state::interop()?;
    // SAFETY: render owns a live device. Core returns an independent fd.
    let raw = unsafe { (api.render_fd)(render.handle) };
    if raw < 0 {
        return Err(BAD_DEVICE);
    }
    let fd = unsafe { File::from_raw_fd(raw) };
    let num = fd.metadata().map_err(|_| BAD_DEVICE)?.rdev();
    let name = renders()
        .find(|p| {
            p.metadata()
                .is_ok_and(|m| m.file_type().is_char_device() && m.rdev() == num)
        })
        .ok_or(BAD_DEVICE)?;
    let render = CString::new(name.as_os_str().as_bytes()).map_err(|_| BAD_DEVICE)?;
    let primary = primary(&name);
    let mut nodes = state::lock(&NODES);
    if let Some(n) = nodes
        .iter()
        .find(|n| n.number == num && n.render == render && n.primary == primary)
    {
        return Ok(Arc::as_ptr(n).cast_mut().cast());
    }
    nodes.try_reserve(1).map_err(|_| BAD_ALLOC)?;
    let node = Arc::new(Node {
        number: num,
        render,
        primary,
    });
    let key = Arc::as_ptr(&node).cast_mut().cast();
    nodes.push(node);
    Ok(key)
}

pub fn open(key: P) -> Result<P> {
    let n = lookup(key)?;
    let path = Path::new(std::ffi::OsStr::from_bytes(n.render.to_bytes()));
    let fd = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|_| NOT_INITIALIZED)?;
    if fd.metadata().map_err(|_| NOT_INITIALIZED)?.rdev() != n.number {
        return Err(BAD_DEVICE);
    }
    // SAFETY: revalidate the exact file with the core, including driver and GPU id.
    let handle = unsafe { (state::api()?.open)(fd.as_raw_fd()) };
    if handle.is_null() {
        return Err(NOT_INITIALIZED);
    }
    Ok(handle)
}

pub fn valid(key: P) -> bool {
    lookup(key).is_ok()
}

unsafe extern "C" fn enumerate(max: i32, out: *mut P, len: *mut i32) -> u32 {
    if len.is_null() || (!out.is_null() && max <= 0) {
        return fail(BAD_PARAMETER, 0);
    }
    let Ok(api) = state::api() else {
        return fail(NOT_INITIALIZED, 0);
    };
    let mut devices = Vec::new();
    for path in renders() {
        let Ok(fd) = OpenOptions::new().read(true).write(true).open(path) else {
            continue;
        };
        // SAFETY: this is an explicit enumeration. Only the validated G31
        // family qualifies, irrespective of the render node's minor.
        let handle = unsafe { (api.open)(fd.as_raw_fd()) };
        if handle.is_null() {
            continue;
        }
        if let Ok(key) = register(&Render { handle, api })
            && !devices.contains(&key)
        {
            devices.push(key)
        }
    }
    devices.sort_by_cached_key(|key| lookup(*key).map(|n| n.number).unwrap_or(u64::MAX));
    if !out.is_null() {
        devices.truncate(max as usize);
        // SAFETY: length was clamped to the writable array supplied by EGL.
        unsafe { std::ptr::copy_nonoverlapping(devices.as_ptr(), out, devices.len()) }
    }
    unsafe { len.write(devices.len() as i32) }
    1
}

unsafe extern "C" fn display_attribute(d: P, key: i32, out: *mut isize) -> u32 {
    accept(state::display(d, |s| {
        let render = s.ready()?;
        if out.is_null() {
            return Err(BAD_PARAMETER);
        }
        if key != DEVICE {
            return Err(BAD_ATTRIBUTE);
        }
        let id = register(&render)?;
        // SAFETY: one pointer-width EGLAttrib output.
        unsafe { out.write(id as isize) }
        Ok(1)
    }))
}
extern "C" fn device_attribute(value: P, _: i32, _: *mut isize) -> u32 {
    // EXT_device_query defines no integer device attributes. Node paths
    // are obtained with eglQueryDeviceStringEXT, never by casting strings.
    fail(
        if valid(value) {
            BAD_ATTRIBUTE
        } else {
            BAD_DEVICE
        },
        0,
    )
}
extern "C" fn device_string(value: P, which: i32) -> *const c_char {
    let Ok(node) = lookup(value) else {
        return fail(BAD_DEVICE, null());
    };
    match which {
        EXTENSIONS => c"EGL_EXT_device_drm EGL_EXT_device_drm_render_node".as_ptr(),
        PRIMARY => node.primary.as_ref().map_or(null(), |p| p.as_ptr()),
        RENDER => node.render.as_ptr(),
        _ => fail(BAD_PARAMETER, null()),
    }
}

pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"eglQueryDevicesEXT" => enumerate as Proc,
        b"eglQueryDisplayAttribEXT" => display_attribute as Proc,
        b"eglQueryDeviceStringEXT" => device_string as Proc,
        b"eglQueryDeviceAttribEXT" => device_attribute as Proc,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_device_is_never_dereferenced() {
        for key in [
            null_mut(),
            std::ptr::without_provenance_mut(12),
            std::ptr::without_provenance_mut(usize::MAX),
        ] {
            assert!(!valid(key));
            assert!(device_string(key, RENDER).is_null());
            assert_eq!(get_error(), BAD_DEVICE);
            assert_eq!(device_attribute(key, 0, null_mut()), 0);
            assert_eq!(get_error(), BAD_DEVICE);
        }
    }
}
