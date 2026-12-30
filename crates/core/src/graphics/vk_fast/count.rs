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

pub(crate) unsafe extern "C" fn submit_vk_counted_pass(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    clears: *const abi::DepthClear,
    clear_count: u32,
    counters: *const Handle,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || pass.is_null()
        || !pass.is_aligned()
        || !coverage.is_aligned()
        || clear_count != 0 && (clears.is_null() || !clears.is_aligned())
        || clear_count as usize > abi::MAX_DEPTH_CLEARS
        || counters.is_null()
        || !counters.is_aligned()
    {
        return -1;
    }
    // SAFETY: the caller lends all of it for this call. The arrays have an
    // entry for each draw, or for each clear.
    let (s, p, samples, clears, counters) = unsafe {
        let p = &*pass;
        let count = p.draw_count as usize;
        (
            &*session.cast::<VkSession>(),
            p,
            (!coverage.is_null()).then(|| std::slice::from_raw_parts(coverage, count)),
            match clear_count {
                0 => &[][..],
                n => std::slice::from_raw_parts(clears, n as usize),
            },
            std::slice::from_raw_parts(counters, count),
        )
    };
    let mut known = Vec::with_capacity(counters.len());
    for counter in counters {
        if !counter.cast::<Occlusion>().is_aligned() {
            return -1;
        }
        // SAFETY: null, or a counter that the caller keeps.
        known.push(unsafe { counter.cast::<Occlusion>().as_ref() });
    }
    s.submit(p, samples, None, clears, &known)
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
