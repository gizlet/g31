//! GBM stores native BO pointers, EGL receives borrowed core handles. The
//! registry retains GPU objects even if GBM goes away with an outstanding
//! acquisition. No Rust layout or DSO callback crosses that boundary.
use g31_abi::{
    Handle,
    surface::{Image, SLOTS, Slot, SurfaceInfo, SurfaceRegistry},
};
use g31_linux::{Buffer, Device};
use std::{
    ptr,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

static REGISTRY: SurfaceRegistry = SurfaceRegistry {
    register,
    unregister,
    describe,
    acquire,
    publish,
    cancel,
    lock_front,
    release,
    has_free,
    register_device,
    unregister_device,
    pin_device,
    device_generation,
};

pub extern "C" fn registry() -> *const SurfaceRegistry {
    &REGISTRY
}

fn serial() -> Option<u64> {
    static SERIAL: AtomicU64 = AtomicU64::new(1);
    SERIAL
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .ok()
}

struct Registered {
    key: usize,
    generation: u64,
    render: Device,
}

fn devices() -> MutexGuard<'static, Vec<Registered>> {
    static DEVICES: Mutex<Vec<Registered>> = Mutex::new(Vec::new());
    DEVICES.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn register_device(key: Handle, render: Handle) -> u64 {
    if key.is_null() {
        return 0;
    }
    // SAFETY: GBM borrows this core-owned render handle for registration.
    let Some(device) = (unsafe { render.cast::<Device>().as_ref() }) else {
        return 0;
    };
    let mut devices = devices();
    if devices.iter().any(|d| d.key == key as usize) || devices.try_reserve(1).is_err() {
        return 0;
    }
    let Some(generation) = serial() else { return 0 };
    devices.push(Registered {
        key: key as usize,
        generation,
        render: device.clone(),
    });
    generation
}

extern "C" fn unregister_device(key: Handle, generation: u64) {
    devices().retain(|d| d.key != key as usize || d.generation != generation);
}

extern "C" fn pin_device(key: Handle, generation: u64) -> Handle {
    let render = devices()
        .iter()
        .find(|d| d.key == key as usize && (generation == 0 || d.generation == generation))
        .map(|d| d.render.clone());
    render.map_or(ptr::null_mut(), |r| g31_abi::allocate(r).cast())
}

extern "C" fn device_generation(key: Handle) -> u64 {
    devices()
        .iter()
        .find(|d| d.key == key as usize)
        .map_or(0, |d| d.generation)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Free,
    Rendering(u64),
    Published,
    Held,
}

struct Ring {
    slots: [Phase; SLOTS],
    cursor: usize,
}

impl Ring {
    fn new() -> Self {
        Self {
            slots: [Phase::Free; SLOTS],
            cursor: 0,
        }
    }
    fn begin(&mut self, ticket: u64) -> Option<usize> {
        let index = (0..SLOTS)
            .map(|k| (self.cursor + k) % SLOTS)
            .find(|&i| self.slots[i] == Phase::Free)?;
        self.slots[index] = Phase::Rendering(ticket);
        self.cursor = (index + 1) % SLOTS;
        Some(index)
    }
    fn finish(&mut self, ticket: u64, publish: bool) -> bool {
        let Some(i) = self
            .slots
            .iter()
            .position(|s| *s == Phase::Rendering(ticket))
        else {
            return false;
        };
        if publish {
            // A newer swap supersedes an unlocked front. Never recycle a
            // buffer held by a KMS page flip until the app releases it.
            for s in &mut self.slots {
                if *s == Phase::Published {
                    *s = Phase::Free;
                }
            }
            self.slots[i] = Phase::Published;
        } else {
            self.slots[i] = Phase::Free;
        }
        true
    }
    fn lock(&mut self) -> Option<usize> {
        let i = self.slots.iter().position(|s| *s == Phase::Published)?;
        self.slots[i] = Phase::Held;
        Some(i)
    }
    fn release(&mut self, index: usize) -> bool {
        if self.slots[index] != Phase::Held {
            return false;
        }
        self.slots[index] = Phase::Free;
        true
    }
    fn busy(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, Phase::Rendering(_)))
    }
}

struct Frame {
    bo: usize,
    render: Device,
    storage: Buffer,
    stride: u32,
    offset: u32,
}

struct Window {
    key: usize,
    generation: u64,
    device: usize,
    device_generation: u64,
    width: u32,
    height: u32,
    format: u32,
    flags: u32,
    // Allocated once and never resized, keeping Image pointers stable
    // even if other registrations move Window records in the vector.
    frames: Vec<Frame>,
    ring: Ring,
    live: bool,
}

fn windows() -> MutexGuard<'static, Vec<Window>> {
    static WINDOWS: Mutex<Vec<Window>> = Mutex::new(Vec::new());
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn register(
    key: Handle,
    render: Handle,
    info: *const SurfaceInfo,
    slots: *const Slot,
) -> u64 {
    if key.is_null() || slots.is_null() {
        return 0;
    }
    // SAFETY: GBM provides one live render handle and three live core BOs
    // for registration. Each is cloned here, never borrowed afterward.
    let (Some(desc), Some(device)) = (unsafe { info.as_ref() }, unsafe {
        render.cast::<Device>().as_ref()
    }) else {
        return 0;
    };
    if desc.width == 0 || desc.height == 0 || desc.device.is_null() {
        return 0;
    }
    let Some(device_generation) = devices()
        .iter()
        .find(|d| d.key == desc.device as usize && d.render.id() == device.id())
        .map(|d| d.generation)
    else {
        return 0;
    };
    let mut frames = Vec::<Frame>::new();
    if frames.try_reserve_exact(SLOTS).is_err() {
        return 0;
    }
    for slot in unsafe { std::slice::from_raw_parts(slots, SLOTS) } {
        // SAFETY: storage is a core BO borrowed through registration.
        let Some(buffer) = (unsafe { slot.storage.cast::<Buffer>().as_ref() }) else {
            return 0;
        };
        if slot.bo.is_null()
            || slot.offset != 0
            || buffer.file_id() != device.id()
            || u64::from(slot.stride) < u64::from(desc.width) * 4
            || u64::from(slot.stride) * u64::from(desc.height) > buffer.size()
            || frames
                .iter()
                .any(|f| f.bo == slot.bo as usize || f.storage.handle() == buffer.handle())
        {
            return 0;
        }
        frames.push(Frame {
            bo: slot.bo as usize,
            render: device.clone(),
            storage: buffer.clone(),
            stride: slot.stride,
            offset: slot.offset,
        });
    }
    let mut windows = windows();
    if windows.iter().any(|w| w.key == key as usize && w.live) || windows.try_reserve(1).is_err() {
        return 0;
    }
    let Some(generation) = serial() else { return 0 };
    windows.push(Window {
        key: key as usize,
        generation,
        device: desc.device as usize,
        device_generation,
        width: desc.width,
        height: desc.height,
        format: desc.format,
        flags: desc.flags,
        frames,
        ring: Ring::new(),
        live: true,
    });
    generation
}

extern "C" fn unregister(key: Handle, generation: u64) {
    windows().retain_mut(|w| {
        if w.key == key as usize && w.generation == generation {
            w.live = false;
            return w.ring.busy();
        }
        true
    });
}

unsafe extern "C" fn describe(key: Handle, out: *mut SurfaceInfo) -> bool {
    if out.is_null() {
        return false;
    }
    let windows = windows();
    let Some(w) = windows.iter().find(|w| w.live && w.key == key as usize) else {
        return false;
    };
    if device_generation(w.device as Handle) != w.device_generation {
        return false;
    }
    // SAFETY: EGL provides writable storage. Never dereference the opaque key.
    unsafe {
        out.write(SurfaceInfo {
            generation: w.generation,
            device: w.device as Handle,
            width: w.width,
            height: w.height,
            format: w.format,
            flags: w.flags,
        })
    }
    true
}

unsafe extern "C" fn acquire(key: Handle, generation: u64, out: *mut Image) -> bool {
    if out.is_null() {
        return false;
    }
    let mut windows = windows();
    let Some(w) = windows
        .iter_mut()
        .find(|w| w.live && w.key == key as usize && w.generation == generation)
    else {
        return false;
    };
    if device_generation(w.device as Handle) != w.device_generation {
        return false;
    }
    let Some(ticket) = serial() else { return false };
    let Some(i) = w.ring.begin(ticket) else {
        return false;
    };
    let f = &w.frames[i];
    // SAFETY: only release of this exact ticket can invalidate the returned
    // pinned handles. Callers must stop using both before publish/cancel.
    unsafe {
        out.write(Image {
            ticket,
            render: ptr::from_ref(&f.render).cast_mut().cast(),
            storage: ptr::from_ref(&f.storage).cast_mut().cast(),
            stride: f.stride,
            offset: f.offset,
        })
    }
    true
}

fn finish(key: Handle, generation: u64, ticket: u64, publish: bool) -> bool {
    let mut windows = windows();
    let Some(i) = windows
        .iter()
        .position(|w| w.key == key as usize && w.generation == generation)
    else {
        return false;
    };
    let w = &mut windows[i];
    if !w.ring.finish(ticket, publish && w.live) {
        return false;
    }
    let live = w.live;
    if !live && !w.ring.busy() {
        windows.swap_remove(i);
    }
    live || !publish
}

extern "C" fn publish(key: Handle, generation: u64, ticket: u64) -> bool {
    finish(key, generation, ticket, true)
}
extern "C" fn cancel(key: Handle, generation: u64, ticket: u64) -> bool {
    finish(key, generation, ticket, false)
}

extern "C" fn lock_front(key: Handle, generation: u64) -> Handle {
    let mut windows = windows();
    let Some(w) = windows
        .iter_mut()
        .find(|w| w.live && w.key == key as usize && w.generation == generation)
    else {
        return ptr::null_mut();
    };
    w.ring
        .lock()
        .map_or(ptr::null_mut(), |i| w.frames[i].bo as Handle)
}

extern "C" fn release(key: Handle, generation: u64, bo: Handle) -> bool {
    let mut windows = windows();
    let Some(w) = windows
        .iter_mut()
        .find(|w| w.live && w.key == key as usize && w.generation == generation)
    else {
        return false;
    };
    let Some(i) = w.frames.iter().position(|f| f.bo == bo as usize) else {
        return false;
    };
    w.ring.release(i)
}

extern "C" fn has_free(key: Handle, generation: u64) -> bool {
    windows().iter().any(|w| {
        w.live
            && w.key == key as usize
            && w.generation == generation
            && w.ring.slots.contains(&Phase::Free)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_published_images_can_be_locked_and_only_owners_can_release() {
        let mut ring = Ring::new();
        let first = ring.begin(1).unwrap();
        assert_eq!(ring.lock(), None);
        assert!(!ring.release(first));
        assert!(!ring.finish(9, true));
        assert!(ring.finish(1, true));
        assert_eq!(ring.lock(), Some(first));
        assert_eq!(ring.lock(), None);
        let second = ring.begin(2).unwrap();
        let third = ring.begin(3).unwrap();
        let fourth = ring.begin(4).unwrap();
        assert_ne!(second, first);
        assert_ne!(third, first);
        assert_ne!(fourth, first);
        assert_eq!(ring.begin(5), None);
        assert!(ring.finish(2, true));
        assert!(ring.finish(3, true));
        assert!(ring.finish(4, true));
        assert!(!ring.finish(2, false));
        assert_eq!(ring.lock(), Some(fourth));
        assert_eq!(ring.begin(5), Some(second));
        assert!(ring.release(first));
        assert!(!ring.release(first));
        assert!(ring.busy());
        assert!(ring.finish(5, false));
        assert!(!ring.busy());
    }

    #[test]
    fn external_keys_are_not_dereferenced() {
        let key = ptr::dangling_mut::<u8>().cast();
        assert_eq!(device_generation(key), 0);
        assert!(pin_device(key, 0).is_null());
        assert!(pin_device(key, 1).is_null());
        unregister_device(key, 0);
        // SAFETY: key is an opaque comparison value. Outputs remain live.
        unsafe {
            assert!(!describe(key, &mut SurfaceInfo::default()));
            assert!(!acquire(key, 1, &mut Image::default()));
        }
        assert!(!publish(key, 1, 2));
        assert!(!cancel(key, 1, 2));
        assert!(lock_front(key, 1).is_null());
        assert!(!release(key, 1, key));
    }
}
