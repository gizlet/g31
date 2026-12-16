//! A fixed CPU model for the two dependent indexed-vk producers. Only
//! the final private ABI callbacks may read or mutate the fixture BOs.
//! The real command stream, wait points and retained BOs stay in the ICD.
use super::*;
use g31_abi::IndirectDispatch;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Step {
    Copy(usize, u64, usize, [u32; 3]),
    Fill(usize, u32),
    Dispatch {
        program: usize,
        args: usize,
        at: u64,
        output: usize,
        dims: [u32; 3],
        push: [u32; 2],
    },
    Draw,
}

#[derive(Default)]
struct Trace {
    steps: Vec<Step>,
    pending: Option<(usize, bool)>,
}
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

pub(super) fn active() -> bool {
    TRACE.lock().unwrap().is_some()
}

fn issue(step: Step) -> Token {
    let mut state = TRACE.lock().unwrap();
    let Some(trace) = state.as_mut() else {
        return ptr::null_mut();
    };
    if trace.pending.is_some() || ENABLED.get() {
        return ptr::null_mut();
    }
    let token: Token = Box::into_raw(Box::new(false)).cast();
    LIVE.fetch_add(1, Ordering::SeqCst);
    trace.pending = Some((token.addr(), false));
    trace.steps.push(step);
    token
}

pub(super) fn poll(fence: Token, done: bool) -> Option<i32> {
    let mut state = TRACE.lock().unwrap();
    let trace = state.as_mut()?;
    let Some((id, polled)) = trace.pending else {
        return Some(-5);
    };
    if id != fence.addr() || done != polled {
        return Some(-5);
    }
    trace.pending = (!done).then_some((id, true));
    Some(i32::from(done))
}

pub(super) unsafe fn transfer(
    src: Token,
    at: u64,
    dst: Token,
    offset: u64,
    len: u64,
    pattern: u32,
) -> Token {
    if src == dst {
        return ptr::null_mut();
    }
    // SAFETY: the transfer callback checked both Vec lengths. The command
    // owns distinct pinned BOs until the worker has retired this fence.
    let output = unsafe { &mut *dst.cast::<Vec<u8>>() };
    let out = &mut output[offset as usize..][..len as usize];
    if src.is_null() && len == 28 && offset == 512 {
        for word in out.as_chunks_mut::<4>().0 {
            *word = pattern.to_le_bytes();
        }
        issue(Step::Fill(dst.addr(), pattern))
    } else if !src.is_null() && len == 12 && offset == 272 {
        let input = unsafe { &*src.cast::<Vec<u8>>() };
        out.copy_from_slice(&input[at as usize..][..12]);
        let words =
            std::array::from_fn(|i| u32::from_le_bytes(out[4 * i..][..4].try_into().unwrap()));
        issue(Step::Copy(src.addr(), at, dst.addr(), words))
    } else {
        ptr::null_mut()
    }
}

pub(super) unsafe fn dispatch(
    program: Token,
    cmd: IndirectDispatch,
    dest: Token,
    dims: [u32; 3],
    push: *const u8,
) -> Token {
    if cmd.arguments == dest
        || !matches!(cmd.offset, 272 | 512)
        || !matches!(dims, [0, 0, 0] | [0, 1, 1] | [1, 1, 1])
    {
        return ptr::null_mut();
    }
    // SAFETY: the caller checked the compiled program, eight-byte push,
    // offset and descriptor range. Neither BO is host mapped during work.
    let [factor, bias] = unsafe { push.cast::<[u32; 2]>().read_unaligned() };
    if dims == [1; 3] {
        let output = unsafe { &mut *dest.cast::<Vec<u8>>() };
        for (i, word) in output[512..540]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            *word = (i as u32)
                .wrapping_mul(factor)
                .wrapping_add(bias)
                .to_le_bytes();
        }
    }
    issue(Step::Dispatch {
        program: program.addr(),
        args: cmd.arguments.addr(),
        at: cmd.offset,
        output: dest.addr(),
        dims,
        push: [factor, bias],
    })
}

pub(super) fn draw() -> Token {
    issue(Step::Draw)
}

pub(super) fn exercise(d: &ash::Device) {
    for counted in [false, true] {
        replay(d, counted);
    }
}
fn replay(d: &ash::Device, counted: bool) {
    *TRACE.lock().unwrap() = Some(Trace::default());
    crate::device::tests::draw::direct::jm::capture(d, counted);
    let trace = TRACE.lock().unwrap().take().unwrap();
    assert!(trace.pending.is_none());
    assert_eq!(trace.steps.len(), 6 * 13);
    let [
        Step::Copy(seed, _, trigger, _),
        Step::Fill(groups, 0),
        Step::Fill(draws, _),
        Step::Dispatch { program: p, .. },
        Step::Dispatch { program: q, .. },
        ..,
    ] = trace.steps[..]
    else {
        panic!("unexpected first execution {:?}", trace.steps)
    };
    let buffers = [seed, trigger, groups, draws];
    assert!([p, q].iter().all(|id| *id != 0));
    for (i, (chunk, active)) in trace
        .steps
        .as_chunks::<13>()
        .0
        .iter()
        .zip([true, false, false, true, true, false])
        .enumerate()
    {
        let n = u32::from(active);
        let at = if i % 2 == 0 { 272 } else { 288 };
        assert_eq!(
            chunk[..5],
            [
                Step::Copy(seed, at, trigger, [n, 1, 1]),
                Step::Fill(groups, 0),
                Step::Fill(draws, if counted { 3 } else { 0 }),
                Step::Dispatch {
                    program: p,
                    args: trigger,
                    at: 272,
                    output: groups,
                    dims: [n, 1, 1],
                    push: [0, 1]
                },
                Step::Dispatch {
                    program: q,
                    args: groups,
                    at: 512,
                    output: draws,
                    dims: [n; 3],
                    push: [u32::MAX, 4]
                },
            ]
        );
        assert_eq!(chunk[5..], [Step::Draw; 8]);
    }
    graphics::indirect::verify_shared(buffers, counted);
    eprintln!(
        "loader shared secondary counted={counted} executions=6 copies=6 fills=12 dispatches=12 slices=48 argument replay verified"
    );
}
