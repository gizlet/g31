//! Counters of samples. Each use of a query has one of its own, and its draws
//! can be in several passes.
use super::*;

pub(crate) unsafe extern "C" fn create_vk_counter(session: Handle) -> Handle {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller keeps the session.
    let s = unsafe { &*session.cast::<VkSession>() };
    match s.attempt(|_| s.device.occlusion()) {
        Ok(counter) => allocate(counter).cast(),
        Err(e) => {
            s.outcome("a query", Err::<(), _>(e));
            null_mut()
        }
    }
}

pub(crate) unsafe extern "C" fn read_vk_counter(counter: Handle, samples: *mut u64) -> i32 {
    if counter.is_null()
        || !counter.cast::<Occlusion>().is_aligned()
        || samples.is_null()
        || !samples.is_aligned()
    {
        return -1;
    }
    // SAFETY: the caller keeps the counter, and has room for one number.
    let (counter, samples) = unsafe { (&*counter.cast::<Occlusion>(), &mut *samples) };
    *samples = match counter.read() {
        Ok(count) => count,
        // No draw has got as far as the GPU.
        Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => return 0,
        Err(_) => return -1,
    };
    1
}

pub(crate) unsafe extern "C" fn destroy_vk_counter(counter: Handle) {
    // SAFETY: the caller passes its only reference, or null.
    unsafe { release(counter.cast::<Occlusion>()) }
}
