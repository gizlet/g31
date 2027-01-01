//! The fences of OpenGL itself, from `glFenceSync` on. They work like those of
//! EGL. But they belong to no display, every context can use them, and errors
//! go to `glGetError`.
use super::*;
use crate::gl::report;
use g31_execution::Habit;
use std::{cell::Cell, collections::BTreeMap, sync::MutexGuard};

const INVALID_ENUM: u32 = 0x500;
const INVALID_VALUE: u32 = 0x501;
const COMMANDS_COMPLETE: u32 = 0x9117;
const ALREADY_SIGNALED: u32 = 0x911a;
const TIMEOUT_EXPIRED: u32 = 0x911b;
const CONDITION_SATISFIED: u32 = 0x911c;
const WAIT_FAILED: u32 = 0x911d;

std::thread_local! {
    /// The names of the fences that this thread makes.
    static HABIT: Cell<Habit<usize>> = Cell::default();
}

struct Fence {
    /// None if all commands before it were done when it was made.
    sync: Option<Arc<Sync>>,
    context: Weak<Mutex<state::Context>>,
    /// The name that the program gives it.
    label: Mutex<String>,
}
impl Fence {
    /// Behind all commands of the current context. These go to the GPU now, so
    /// that nobody has to flush them later. If the thread will wait for them at once,
    /// it can just as well do so here, without a detour over other threads.
    fn new(wait: bool) -> Result<Self> {
        let (display_key, context) = state::current_binding()?;
        let mut sync = None;
        if !wait && !cfg!(any(test, debug_assertions)) {
            state::async_flush_current()?;
            let device = display(display_key, |s| s.ready())?;
            let table = state::interop()?;
            let what = g31_abi::interop::CURRENT_FENCE_FD;
            // SAFETY: the display keeps its device.
            let key = unsafe { (table.create_fence)(device.handle, what) };
            if !key.is_null() {
                let submitted = Arc::<Published>::default();
                submitted.settle(Ok(()));
                sync = Some(Arc::new(Sync {
                    table,
                    key: key as usize,
                    kind: FENCE,
                    async_fence: true,
                    original: None,
                    submitted,
                }));
            }
        }
        if sync.is_none() {
            state::finish_current()?;
        }
        Ok(Self {
            sync,
            context: Arc::downgrade(&context),
            label: Mutex::default(),
        })
    }
    fn wait(&self, nanoseconds: u64) -> Result<bool> {
        match &self.sync {
            Some(sync) => sync.wait(nanoseconds),
            None => Ok(true),
        }
    }
}

type Fences = BTreeMap<usize, Arc<Fence>>;
fn fences() -> MutexGuard<'static, Fences> {
    static FENCES: Mutex<Fences> = Mutex::new(BTreeMap::new());
    lock(&FENCES)
}
fn get(name: P) -> Option<Arc<Fence>> {
    fences().get(&name.addr()).cloned()
}

extern "C" fn create(condition: u32, flags: u32) -> P {
    if condition != COMMANDS_COMPLETE || flags != 0 {
        report(if flags == 0 {
            INVALID_ENUM
        } else {
            INVALID_VALUE
        });
        return null_mut();
    }
    let mut habit = HABIT.get();
    match Fence::new(habit.waits()) {
        Ok(fence) => {
            let mut fences = fences();
            // They look like pointers, but are never followed.
            let name = fences.last_key_value().map_or(0, |(last, _)| *last) + 16;
            fences.insert(name, Arc::new(fence));
            habit.handed_over(name);
            HABIT.set(habit);
            std::ptr::without_provenance_mut(name)
        }
        Err(e) => {
            report(state::gl_error(e));
            null_mut()
        }
    }
}
extern "C" fn is_sync(name: P) -> u8 {
    get(name).is_some().into()
}
extern "C" fn delete(name: P) {
    // Threads that wait for it keep it until then.
    if !name.is_null() && fences().remove(&name.addr()).is_none() {
        report(INVALID_VALUE);
    }
}
extern "C" fn client_wait(name: P, flags: u32, timeout: u64) -> u32 {
    let Some(fence) = get(name).filter(|_| flags & !1 == 0) else {
        report(INVALID_VALUE);
        return WAIT_FAILED;
    };
    if timeout != 0 {
        let mut habit = HABIT.get();
        habit.wait(&name.addr());
        HABIT.set(habit);
    }
    let waited = match fence.wait(0) {
        Ok(true) => return ALREADY_SIGNALED,
        Ok(false) if timeout != 0 => fence.wait(timeout),
        result => result,
    };
    match waited {
        Ok(true) => CONDITION_SATISFIED,
        Ok(false) => TIMEOUT_EXPIRED,
        Err(e) => {
            report(state::gl_error(e));
            WAIT_FAILED
        }
    }
}
extern "C" fn server_wait(name: P, flags: u32, timeout: u64) {
    let Some(fence) = get(name).filter(|_| flags == 0 && timeout == u64::MAX) else {
        return report(INVALID_VALUE);
    };
    let result = state::current_binding().and_then(|(_, context)| {
        // The commands of one context are in order anyway.
        let own = std::ptr::eq(fence.context.as_ptr(), Arc::as_ptr(&context));
        match &fence.sync {
            Some(sync) if !own => sync.clone().before_next(&context),
            _ => Ok(()),
        }
    });
    if let Err(e) = result {
        report(state::gl_error(e));
    }
}
unsafe extern "C" fn query(name: P, what: u32, capacity: i32, length: *mut i32, out: *mut i32) {
    let Some(fence) = get(name).filter(|_| capacity >= 0) else {
        return report(INVALID_VALUE);
    };
    let value = match what {
        // The type, the condition and the flags are the same for all.
        0x9112 => 0x9116,
        0x9113 => COMMANDS_COMPLETE as i32,
        0x9115 => 0,
        0x9114 => match fence.wait(0) {
            Ok(true) => 0x9119,
            Ok(false) => 0x9118,
            Err(e) => return report(state::gl_error(e)),
        },
        _ => return report(INVALID_ENUM),
    };
    let written = capacity.min(1);
    // SAFETY: the caller has room for `capacity` integers and for the length.
    unsafe {
        if written == 1 && !out.is_null() {
            out.write(value);
        }
        if !length.is_null() {
            length.write(written);
        }
    }
}

unsafe extern "C" fn label(name: P, length: i32, text: *const std::ffi::c_char) {
    const MOST: usize = 256;
    let Some(fence) = get(name) else {
        return report(INVALID_VALUE);
    };
    let mut label = String::new();
    if !text.is_null() {
        // SAFETY: the text has this length, or ends with a zero.
        let text = unsafe {
            match usize::try_from(length) {
                Ok(length) => std::slice::from_raw_parts(text.cast(), length),
                Err(_) => std::ffi::CStr::from_ptr(text).to_bytes(),
            }
        };
        if text.len() >= MOST {
            return report(INVALID_VALUE);
        }
        label = String::from_utf8_lossy(text).into_owned();
    }
    *lock(&fence.label) = label;
}
unsafe extern "C" fn get_label(name: P, size: i32, length: *mut i32, out: *mut std::ffi::c_char) {
    let Some(fence) = get(name).filter(|_| size >= 0) else {
        return report(INVALID_VALUE);
    };
    let label = lock(&fence.label);
    let mut written = label.len();
    // SAFETY: the caller has room for so many bytes, and for the length.
    unsafe {
        if !out.is_null() && size > 0 {
            written = written.min(size as usize - 1);
            out.copy_from_nonoverlapping(label.as_ptr().cast(), written);
            out.add(written).write(0);
        }
        if !length.is_null() {
            length.write(written as i32);
        }
    }
}

pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"glObjectPtrLabel" => label as Proc,
        b"glGetObjectPtrLabel" => get_label as Proc,
        b"glFenceSync" => create as Proc,
        b"glIsSync" => is_sync as Proc,
        b"glDeleteSync" => delete as Proc,
        b"glClientWaitSync" => client_wait as Proc,
        b"glWaitSync" => server_wait as Proc,
        b"glGetSynciv" => query as Proc,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keep(fence: Fence) -> P {
        let mut fences = fences();
        let name = fences.last_key_value().map_or(0, |(last, _)| *last) + 16;
        fences.insert(name, Arc::new(fence));
        std::ptr::without_provenance_mut(name)
    }

    #[test]
    fn a_fence_lives_until_it_is_deleted_and_has_the_state_of_its_work() {
        // Without a context there is nothing to wait for.
        assert!(create(COMMANDS_COMPLETE, 0).is_null());
        let context = Weak::new();
        let name = keep(Fence {
            sync: None,
            context,
            label: Mutex::default(),
        });
        let state = |what| {
            let (mut length, mut value) = (-1, -1);
            // SAFETY: room for one integer each.
            unsafe { query(name, what, 1, &mut length, &mut value) };
            (length, value)
        };
        assert_eq!(is_sync(name), 1);
        assert_eq!(state(0x9112), (1, 0x9116));
        assert_eq!(state(0x9113), (1, COMMANDS_COMPLETE as i32));
        assert_eq!(state(0x9114), (1, 0x9119));
        assert_eq!(client_wait(name, 1, 0), ALREADY_SIGNALED);
        assert_eq!(client_wait(name, 2, 0), WAIT_FAILED);
        let mut text = [b'x' as _; 4];
        let mut length = -1;
        // SAFETY: room for the text and its length.
        unsafe {
            label(name, -1, c"Frame".as_ptr());
            get_label(name, 4, &mut length, text.as_mut_ptr());
            assert_eq!((length, text), (3, [b'F', b'r', b'a', 0].map(|b| b as _)));
            label(name, 2, c"Frame".as_ptr());
            get_label(name, 0, &mut length, null_mut());
            assert_eq!(length, 2);
        }
        delete(null_mut());
        delete(name);
        assert_eq!(is_sync(name), 0);
        assert_eq!(client_wait(name, 0, 0), WAIT_FAILED);
        assert_eq!(state(0x9114), (-1, -1));
    }

    #[test]
    fn waiting_for_work_that_is_lost_fails_at_once() {
        // SAFETY: the linked core keeps this table.
        let api = unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::INTEROP) };
        // SAFETY: as above.
        let table = unsafe { &*(api.unwrap().interop)() };
        let name = keep(Fence {
            sync: Some(failed_dependency(table)),
            context: Weak::new(),
            label: Mutex::default(),
        });
        assert_eq!(client_wait(name, 1, u64::MAX), WAIT_FAILED);
        let mut value = -1;
        // SAFETY: room for one integer, and no length.
        unsafe { query(name, 0x9114, 1, null_mut(), &mut value) };
        assert_eq!(value, -1);
        delete(name);
    }
}
