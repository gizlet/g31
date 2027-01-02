//! The entries for passes. The current one takes tables and draws that refer to
//! them. The older ones have a whole description for each draw, which stand for
//! themselves in the tables here.
use super::*;

/// What a caller lends for a pass, checked as far as the pointers go.
struct Lent<'a> {
    session: &'a VkSession,
    pass: &'a abi::PassDesc,
    draws: &'a [abi::DrawDesc],
}

/// # Safety
/// The caller has a session, and keeps the description and its arrays for the
/// time of the call.
unsafe fn lend<'a>(session: Handle, pass: *const abi::PassDesc) -> Option<Lent<'a>> {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || pass.is_null()
        || !pass.is_aligned()
    {
        return None;
    }
    // SAFETY: just what the caller promises.
    unsafe {
        let pass = &*pass;
        Some(Lent {
            session: &*session.cast::<VkSession>(),
            pass,
            draws: items(pass.draws, pass.draw_count)?,
        })
    }
}

/// None for a pointer that cannot have so many items.
///
/// # Safety
/// If it is not null, the caller lends them.
unsafe fn items<'a, T>(first: *const T, count: u32) -> Option<&'a [T]> {
    match count {
        0 => Some(&[]),
        _ if first.is_null() || !first.is_aligned() => None,
        // SAFETY: just what the caller promises.
        _ => Some(unsafe { std::slice::from_raw_parts(first, count as usize) }),
    }
}

/// The counters behind these handles, some of which are null.
///
/// # Safety
/// The caller keeps the counters.
unsafe fn counters<'a>(handles: &[Handle]) -> Option<Vec<Option<&'a Occlusion>>> {
    let counter = |handle: &Handle| {
        let counter = handle.cast::<Occlusion>();
        match counter.is_aligned() {
            // SAFETY: null, or a counter that the caller keeps.
            true => Some(unsafe { counter.as_ref() }),
            false => None,
        }
    };
    handles.iter().map(counter).collect()
}

pub(crate) unsafe extern "C" fn submit_vk_steps(session: Handle, steps: *const abi::Steps) -> i32 {
    if steps.is_null() || !steps.is_aligned() {
        return -1;
    }
    // SAFETY: the caller lends all of it for this call. The arrays have as many
    // entries as the description says.
    let submitted = unsafe {
        let all = &*steps;
        submit_steps(session, all)
    };
    submitted.unwrap_or(-1)
}

/// # Safety
/// The caller has a session, and lends all that the description names.
unsafe fn submit_steps(session: Handle, all: &abi::Steps) -> Option<i32> {
    // SAFETY: the same condition.
    unsafe {
        let lent = lend(session, all.pass)?;
        let states = lent.draws.len() as u32;
        let coverage = match all.coverage.is_null() {
            true => None,
            false => Some(items(all.coverage, states)?),
        };
        let counting = match all.counters.is_null() {
            true => Vec::new(),
            false => counters(items(all.counters, states)?)?,
        };
        let colors = match all.colors.is_null() {
            true => None,
            false => {
                let colors = items(all.colors, lent.pass.color_count)?;
                let color = |i| colors.get(i).copied().map(ClearColor::words);
                Some(std::array::from_fn(|i| color(i).unwrap_or_default()))
            }
        };
        if !all.resolve.is_aligned() {
            return None;
        }
        Some(lent.session.submit(&draws::Pass {
            desc: lent.pass,
            states: lent.draws,
            steps: items(all.steps, all.step_count)?,
            lists: items(all.lists, all.list_count)?,
            push: items(all.push, all.push_bytes)?,
            coverage,
            counters: &counting,
            clears: items(all.clears, all.clear_count)?,
            colors,
            resolve: all.resolve.as_ref(),
            vertices: match all.vertices.is_null() {
                true => &[],
                false => items(all.vertices, states)?,
            },
            dynamics: items(all.dynamics, all.dynamic_count)?,
        }))
    }
}

/// What the older entries take besides the pass.
#[derive(Default)]
struct More<'a> {
    coverage: Option<&'a [abi::Coverage4]>,
    counters: Vec<Option<&'a Occlusion>>,
    clears: &'a [abi::DepthClear],
    resolve: Option<&'a abi::ColorAttachment>,
}

/// Submit a pass whose draws have nothing in common.
fn submit_apart(lent: &Lent<'_>, more: &More<'_>) -> i32 {
    let mut steps = Vec::with_capacity(lent.draws.len());
    let mut lists = Vec::with_capacity(lent.draws.len());
    let mut push = Vec::new();
    for (draw, number) in lent.draws.iter().zip(0..) {
        lists.push(abi::Lists {
            ubos: draw.ubos,
            textures: draw.textures,
            ubo_count: draw.ubo_count,
            texture_count: draw.texture_count,
        });
        let start = push.len() as u32;
        // SAFETY: the caller lends the list, and the bytes that an entry for
        // push constants names.
        unsafe {
            let buffers = items(draw.ubos, draw.ubo_count).unwrap_or_default();
            let own = buffers.iter().find(|b| b.set == abi::PUSH_SET);
            if let Some(own) = own.filter(|b| !b.bo.is_null()) {
                let bytes = std::slice::from_raw_parts(own.bo.cast::<u8>(), own.range as usize);
                push.extend_from_slice(bytes);
            }
        }
        steps.push(abi::Step {
            state: number,
            dynamic: number,
            lists: number,
            push: start,
            count: draw.count,
            instances: draw.instances,
            first: draw.first,
            vertex_offset: draw.vertex_offset,
            first_instance: draw.first_instance,
        });
    }
    let dynamics: Vec<abi::Dynamic> = lent.draws.iter().map(Into::into).collect();
    let mut st = lent.session.state.lock().unwrap_or_else(|e| e.into_inner());
    let colors = st.clear_words.take();
    drop(st);
    lent.session.submit(&draws::Pass {
        desc: lent.pass,
        states: lent.draws,
        steps: &steps,
        lists: &lists,
        push: &push,
        coverage: more.coverage,
        counters: &more.counters,
        clears: more.clears,
        colors,
        resolve: more.resolve,
        vertices: &[],
        dynamics: &dynamics,
    })
}

/// Colors for the next pass that comes through one of the older entries.
pub(crate) unsafe extern "C" fn set_vk_clear_words(
    session: Handle,
    colors: *const [u32; 4],
    count: u32,
) {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || count as usize > abi::MAX_COLOR_ATTACHMENTS
    {
        return;
    }
    // SAFETY: the caller keeps the session and lends `count` colors.
    let (session, colors) = unsafe { (&*session.cast::<VkSession>(), items(colors, count)) };
    let Some(colors) = colors.filter(|colors| !colors.is_empty()) else {
        return;
    };
    let color = |i| colors.get(i).copied().map(ClearColor::words);
    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    st.clear_words = Some(std::array::from_fn(|i| color(i).unwrap_or_default()));
}

pub(crate) unsafe extern "C" fn submit_vk_pass(session: Handle, pass: *const abi::PassDesc) -> i32 {
    // SAFETY: the caller lends the pass for this call.
    match unsafe { lend(session, pass) } {
        Some(lent) => submit_apart(&lent, &More::default()),
        None => -1,
    }
}

pub(crate) unsafe extern "C" fn submit_vk_depth_clears(
    session: Handle,
    pass: *const abi::PassDesc,
    clears: *const abi::DepthClear,
    count: u32,
) -> i32 {
    // SAFETY: the caller lends the pass and the clears for this call.
    let (lent, clears) = unsafe { (lend(session, pass), items(clears, count)) };
    match (lent, clears) {
        (Some(lent), Some(clears)) if !clears.is_empty() => {
            let more = More {
                clears,
                ..More::default()
            };
            submit_apart(&lent, &more)
        }
        _ => -1,
    }
}

pub(crate) unsafe extern "C" fn submit_vk_pass_msaa4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
) -> i32 {
    unsafe { submit_msaa4(session, pass, coverage, None) }
}

pub(crate) unsafe extern "C" fn submit_vk_tile_resolve4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    dst: *const abi::ColorAttachment,
) -> i32 {
    if dst.is_null() || !dst.is_aligned() {
        return -1;
    }
    // SAFETY: the caller lends the description for this call.
    unsafe { submit_msaa4(session, pass, coverage, Some(&*dst)) }
}

unsafe fn submit_msaa4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    resolve: Option<&abi::ColorAttachment>,
) -> i32 {
    // SAFETY: the caller lends the pass, and one coverage for each draw.
    unsafe {
        let Some(lent) = lend(session, pass) else {
            return -1;
        };
        let Some(coverage) = items(coverage, lent.pass.draw_count) else {
            return -1;
        };
        let more = More {
            coverage: Some(coverage),
            resolve,
            ..More::default()
        };
        submit_apart(&lent, &more)
    }
}

pub(crate) unsafe extern "C" fn submit_vk_counted_pass(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    clears: *const abi::DepthClear,
    clear_count: u32,
    handles: *const Handle,
) -> i32 {
    // SAFETY: the caller lends all of it for this call. The arrays have an
    // entry for each draw, or for each clear.
    unsafe {
        let Some(lent) = lend(session, pass) else {
            return -1;
        };
        let count = lent.pass.draw_count;
        let samples = match coverage.is_null() {
            true => Some(None),
            false => items(coverage, count).map(Some),
        };
        let (Some(coverage), Some(clears), Some(handles)) =
            (samples, items(clears, clear_count), items(handles, count))
        else {
            return -1;
        };
        let Some(counters) = counters(handles) else {
            return -1;
        };
        let more = More {
            coverage,
            counters,
            clears,
            resolve: None,
        };
        submit_apart(&lent, &more)
    }
}
