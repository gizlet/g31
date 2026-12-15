//! GLVND dynamically resolves KHR, EXT and ANDROID entrypoints against the
//! vendor of the actual first argument, even in a mixed-vendor process.
use super::*;
use std::sync::{
    OnceLock,
    atomic::{AtomicI32, Ordering},
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Exports {
    initialize: Option<unsafe extern "C" fn()>,
    api: Option<unsafe extern "C" fn() -> u32>,
    current: [usize; 4],
    fetch: Option<unsafe extern "C" fn(P, i32) -> Proc>,
    error: Option<unsafe extern "C" fn(i32)>,
    select: Option<unsafe extern "C" fn(P) -> u32>,
    display: Option<unsafe extern "C" fn(P) -> P>,
    device: Option<unsafe extern "C" fn(P) -> P>,
    add_device: usize,
}

static TABLE: OnceLock<Exports> = OnceLock::new();

pub unsafe fn install(table: Proc) -> bool {
    // SAFETY: GLVND's version 0.2 handshake supplies the LP64 exports table.
    let Some(&exports) = (unsafe { table.cast::<Exports>().as_ref() }) else {
        return false;
    };
    if exports.initialize.is_none()
        || exports.api.is_none()
        || exports.fetch.is_none()
        || exports.error.is_none()
        || exports.select.is_none()
        || exports.display.is_none()
        || exports.device.is_none()
    {
        return false;
    }
    let _ = TABLE.set(exports);
    true
}

pub fn client() -> u32 {
    // SAFETY: getCurrentApi is a resident libEGL function.
    TABLE
        .get()
        .and_then(|t| t.api)
        .map_or(0x30a0, |api| unsafe { api() })
}

fn target(handle: P, index: i32, device: bool) -> Option<Proc> {
    let api = TABLE.get()?;
    // SAFETY: no vendor pointer is dereferenced by us. GLVND validates the
    // display/device key and provides the per-vendor typed entry point.
    unsafe {
        (api.initialize?)();
        let vendor = if device {
            (api.device?)(handle)
        } else {
            (api.display?)(handle)
        };
        if vendor.is_null() {
            (api.error?)(if device { 0x322b } else { BAD_DISPLAY });
            return None;
        }
        let p = if index >= 0 {
            (api.fetch?)(vendor, index)
        } else {
            null()
        };
        if p.is_null() || (api.select?)(vendor) == 0 {
            (api.error?)(BAD_ACCESS);
            return None;
        }
        Some(p)
    }
}

macro_rules! entries {
    ($( $name:literal => $module:ident ($($var:ident:$ty:ty),*) -> $out:ty, $default:expr,$device:literal; )+) => {
        $(mod $module {
            use super::*;
            pub(super) static INDEX:AtomicI32=AtomicI32::new(-1);
            pub(super) unsafe extern "C" fn call(first:P,$($var:$ty),*) -> $out {
                let Some(address)=target(first,INDEX.load(Ordering::Acquire),$device)else{return $default};
                // SAFETY: this dispatch slot has the exact extension signature
                // listed below. Pointer ownership is the original EGL call's.
                let f=unsafe {std::mem::transmute::<Proc,unsafe extern "C" fn(P,$($ty),*)->$out>(address)};
                unsafe {f(first,$($var),*)}
            }
        })+
        fn entry(name:&[u8])->Option<(Proc,&'static AtomicI32)>{
            match name {
                $($name=>Some(($module::call as Proc,&$module::INDEX)),)+
                _=>None,
            }
        }
    };
}
entries! {
    b"eglQueryDeviceStringEXT"=>device_string(which:i32)->*const c_char,null(),true;
    b"eglQueryDeviceAttribEXT"=>device_attrib(attr:i32,out:*mut isize)->u32,0,true;
    b"eglCreateImageKHR"=>create_image(context:P,target:u32,buffer:P,attrs:*const i32)->P,null_mut(),false;
    b"eglDestroyImageKHR"=>destroy_image(image:P)->u32,0,false;
    b"eglQueryDmaBufFormatsEXT"=>formats(n:i32,out:*mut i32,count:*mut i32)->u32,0,false;
    b"eglQueryDmaBufModifiersEXT"=>modifiers(format:i32,n:i32,out:*mut u64,external:*mut u32,count:*mut i32)->u32,0,false;
    b"eglExportDMABUFImageQueryMESA"=>export_query(image:P,format:*mut i32,n:*mut i32,modifiers:*mut u64)->u32,0,false;
    b"eglExportDMABUFImageMESA"=>export(image:P,fds:*mut i32,strides:*mut i32,offsets:*mut i32)->u32,0,false;
    b"eglCreateSyncKHR"=>create_sync(kind:u32,attrs:*const i32)->P,null_mut(),false;
    b"eglDestroySyncKHR"=>destroy_sync(sync:P)->u32,0,false;
    b"eglClientWaitSyncKHR"=>client_wait(sync:P,flags:i32,timeout:u64)->i32,0,false;
    b"eglWaitSyncKHR"=>server_wait(sync:P,flags:i32)->i32,0,false;
    b"eglGetSyncAttribKHR"=>sync_attrib(sync:P,key:i32,out:*mut i32)->u32,0,false;
    b"eglDupNativeFenceFDANDROID"=>dup(sync:P)->i32,-1,false;
}

pub unsafe extern "C" fn address(name: *const c_char) -> Proc {
    if name.is_null() {
        return null();
    }
    // SAFETY: the lookup name is a borrowed NUL-terminated string.
    entry(unsafe { CStr::from_ptr(name) }.to_bytes()).map_or(null(), |e| e.0)
}

pub unsafe extern "C" fn index(name: *const c_char, index: i32) {
    if name.is_null() || index < 0 {
        return;
    }
    // SAFETY: the lookup name is a borrowed NUL-terminated string.
    if let Some((_, slot)) = entry(unsafe { CStr::from_ptr(name) }.to_bytes()) {
        slot.store(index, Ordering::Release)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn glvnd_abi_layout_and_private_vendors() {
        assert_eq!(size_of::<Exports>(), 96);
        assert_eq!(std::mem::offset_of!(Exports, fetch), 48);
        assert_eq!(std::mem::offset_of!(Exports, device), 80);
        assert!(entry(b"eglCreateImageKHR").is_some());
        assert!(entry(b"eglCreateImage").is_none());
        assert!(entry(b"eglCreateImageKKK").is_none());
    }
}
