//! The Vulkan worker must pass the retained argument BO to the final
//! core callback. Only this CPU recorder decodes the fixture's 12 bytes.
//! Zero work still has a real fence lifecycle. Failed grids surface as
//! terminal fence failures. Only jm models a dependent producer.
use super::*;
use g31_abi::IndirectDispatch;

mod cases;
static ADDRESS: AtomicUsize = AtomicUsize::new(0);
pub(super) fn address(dims: [u32; 3], max_groups: u32, active: impl FnOnce() -> Token) -> Token {
    let result = classify(dims, 1, u64::from(max_groups), false);
    let mut state = PENDING.lock().unwrap();
    if state.is_some() {
        return ptr::null_mut();
    }
    let fence = if result == Outcome::Dispatch {
        active()
    } else {
        empty_fence()
    };
    if !fence.is_null() {
        *state = Some(Pending {
            token: fence.addr(),
            polled: false,
            result,
            command: None,
        });
    }
    fence
}

fn empty_fence() -> Token {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Dispatch,
    Zero,
    Grid,
    Short,
}

#[derive(Debug, Clone, Copy)]
struct Observation {
    slot: u8,
    program: usize,
    args: usize,
    output: usize,
    at: u64,
    dims: [u32; 3],
    offset: u64,
    range: u64,
    robust: bool,
    result: Outcome,
}

struct Pending {
    token: usize,
    polled: bool,
    result: Outcome,
    command: Option<Observation>,
}

static EARLY: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
static COMPLETED: Mutex<Vec<Observation>> = Mutex::new(Vec::new());

pub(super) fn mapped() {
    // Only the application thread has enabled the direct loader.
    if !ENABLED.get() {
        unexpected_read();
    }
}

pub(super) fn unexpected_read() {
    EARLY.fetch_add(1, Ordering::SeqCst);
}

pub(super) fn poll(token: Token, done: bool) -> Option<i32> {
    let mut state = PENDING.lock().unwrap();
    let p = state.as_mut().filter(|p| p.token == token.addr())?;
    if !done {
        p.polled = true;
        return Some(0);
    }
    if !p.polled {
        return Some(-5);
    }
    let result = p.result;
    if let Some(record) = p.command {
        COMPLETED.lock().unwrap().push(record);
    } else {
        ADDRESS.fetch_add(1, Ordering::SeqCst);
    }
    *state = None;
    Some(match result {
        Outcome::Grid | Outcome::Short => -5,
        Outcome::Dispatch | Outcome::Zero => 1,
    })
}

pub(super) fn decode(data: &[u8], at: u64) -> Option<[u32; 3]> {
    if !at.is_multiple_of(4) {
        return None;
    }
    let words = data.get(usize::try_from(at).ok()?..)?.first_chunk::<12>()?;
    Some(std::array::from_fn(|i| {
        u32::from_le_bytes(words[i * 4..][..4].try_into().unwrap())
    }))
}

fn classify([x, y, z]: [u32; 3], group_bytes: u64, range: u64, robust: bool) -> Outcome {
    if x > 65535 || y > 1 || z > 1 {
        Outcome::Grid
    } else if x == 0 || y == 0 || z == 0 {
        Outcome::Zero
    } else if !robust && u64::from(x) * group_bytes > range {
        Outcome::Short
    } else {
        Outcome::Dispatch
    }
}

fn metadata<T: Copy>(programs: &Mutex<Vec<(usize, T)>>, token: Token) -> Option<T> {
    programs
        .lock()
        .unwrap()
        .iter()
        .find(|(id, _)| *id == token.addr())
        .map(|(_, info)| *info)
}

// For each typed slot consult the immutable program linked by the real
// compiler. Keep the count check independent of allocation capacity.
unsafe fn group_size(slot: u8, program: Token, bytes: usize) -> Option<(u64, bool)> {
    let mut scalar = false;
    let (local, stride) = match slot {
        0 => {
            let (mut local, mut indexed) = (0, 0);
            if !unsafe { ((*((core().compute)())).grid)(program, &mut local, &mut indexed) }
                || indexed > 1
                || indexed == 0 && (local != 1 || bytes != 12)
            {
                return None;
            }
            scalar = indexed == 0;
            (local, 4)
        }
        1 => {
            let info = metadata(&ordering::PROGRAMS, program)?;
            if bytes != info.producer as usize * 12 {
                return None;
            }
            (info.local_x, 16)
        }
        2 if bytes == 0 => (
            metadata(&subgroups::PROGRAMS, program)?.local_x,
            g31_abi::SUBGROUP_STRIDE,
        ),
        3 => {
            let info = metadata(&ballots::PROGRAMS, program)?;
            if bytes != info.push_bytes as usize {
                return None;
            }
            (info.local_x, u64::from(info.stride))
        }
        4 => (
            metadata(&compute_cases::PROGRAMS, program)?.local_x,
            g31_abi::DOT_STRIDE,
        ),
        5 if bytes == 4 => (
            metadata(&workgroup::PROGRAMS, program)?.local_x,
            g31_abi::WORKGROUP_STRIDE,
        ),
        _ => return None,
    };
    (1..=64)
        .contains(&local)
        .then_some((u64::from(local) * stride, scalar))
}

pub(super) unsafe extern "C" fn submit<const SLOT: u8>(
    device: Token,
    program: Token,
    push: *const u8,
    bytes: usize,
    dest: Token,
    offset: u64,
    range: u64,
    command: *const IndirectDispatch,
) -> Token {
    if command.is_null()
        || !command.is_aligned()
        || program.is_null()
        || dest.is_null()
        || !offset.is_multiple_of(4)
        || range == 0
        || bytes > 62 * 4
        || !bytes.is_multiple_of(4)
        || (bytes != 0 && push.is_null())
        || ENABLED.get()
    {
        return ptr::null_mut();
    }
    // SAFETY: only this fixture supplies boxed vectors to these callbacks.
    // Queue admission pins both complete allocations through this call.
    let c = unsafe { *command };
    if c.arguments.is_null()
        || c.reserved != 0
        || c.robust > 1
        || offset
            .checked_add(range)
            .is_none_or(|end| end > unsafe { &*dest.cast::<Vec<u8>>() }.len() as u64)
    {
        return ptr::null_mut();
    }
    let Some(dims) = decode(unsafe { &*c.arguments.cast::<Vec<u8>>() }, c.offset) else {
        return ptr::null_mut();
    };
    let Some((size, scalar)) = (unsafe { group_size(SLOT, program, bytes) }) else {
        return ptr::null_mut();
    };
    let robust = c.robust != 0;
    if jm::active() {
        if SLOT != 0 || scalar || robust || bytes != 8 || size != 28 || offset != 512 || range != 32
        {
            return ptr::null_mut();
        }
        return unsafe { jm::dispatch(program, c, dest, dims, push) };
    }
    let result = if scalar && dims[0] > 1 && !dims.contains(&0) {
        Outcome::Grid
    } else {
        classify(dims, size, range, robust)
    };
    let mut state = PENDING.lock().unwrap();
    if state.is_some() {
        return ptr::null_mut();
    }
    // Preserve the original profile traces for successful nonempty work.
    // The other cases only retire a fence. None writes to either BO.
    let fence = if result == Outcome::Dispatch {
        unsafe {
            if robust {
                robust::submit::<SLOT>(device, program, push, bytes, dest, offset, dims[0], range)
            } else {
                match SLOT {
                    0 => submit_1d(device, program, push, bytes, dest, offset, dims[0], range),
                    1 => {
                        ordering::submit(device, program, push, bytes, dest, offset, dims[0], range)
                    }
                    2 => subgroups::submit(device, program, dest, offset, dims[0], range),
                    3 => {
                        ballots::submit(device, program, push, bytes, dest, offset, dims[0], range)
                    }
                    4 => compute_cases::submit(
                        device, program, push, bytes, dest, offset, dims[0], range,
                    ),
                    5 => workgroup::submit(
                        device, program, push, bytes, dest, offset, dims[0], range,
                    ),
                    _ => return ptr::null_mut(),
                }
            }
        }
    } else {
        empty_fence()
    };
    if !fence.is_null() {
        COMMANDS.lock().unwrap().push(c.offset);
        *state = Some(Pending {
            token: fence.addr(),
            polled: false,
            result,
            command: Some(Observation {
                slot: SLOT,
                program: program.addr(),
                args: c.arguments.addr(),
                output: dest.addr(),
                at: c.offset,
                dims,
                offset,
                range,
                robust,
                result,
            }),
        });
    }
    fence
}

pub(super) fn no_dispatches() {
    assert!(PENDING.lock().unwrap().is_none());
    assert!(COMPLETED.lock().unwrap().is_empty());
    assert_eq!(ADDRESS.load(Ordering::SeqCst), 0);
    assert_eq!(EARLY.load(Ordering::SeqCst), 0);
}

pub(super) fn verify(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    let _ = std::mem::take(&mut *COMMANDS.lock().unwrap());
    cases::exercise(physical, gpa, open);
    assert!(PENDING.lock().unwrap().is_none());
    let records = std::mem::take(&mut *COMPLETED.lock().unwrap());
    let mut slots = [0usize; 6];
    let mut outcomes = [0usize; 4];
    for r in &records {
        slots[r.slot as usize] += 1;
        outcomes[r.result as usize] += 1;
        assert_ne!(r.program, 0);
        let shared = r.slot == 0 && !r.robust;
        assert_eq!(r.args == r.output, shared);
        if shared {
            assert!(matches!(r.offset, 44 | 52) && r.range == 84);
            assert!(r.offset + r.range <= r.at);
        } else {
            assert_eq!(r.at, 268);
        }
        assert_eq!(r.robust, !shared && r.slot != 2);
    }
    let indexed = records
        .iter()
        .filter(|r| r.slot == 0 && !r.robust)
        .map(|r| (r.at, r.dims[0]))
        .collect::<Vec<_>>();
    assert_eq!(
        indexed,
        [
            (136, 3),
            (148, 0),
            (136, 3),
            (148, 0),
            (136, 4),
            (136, 65536)
        ]
    );
    let dots = records.iter().filter(|r| r.slot == 4).collect::<Vec<_>>();
    for block in dots.chunks(6) {
        for (i, r) in block.iter().enumerate() {
            assert_eq!(
                (r.program, r.args, r.output),
                (block[0].program, block[0].args, block[0].output)
            );
            assert_eq!(r.dims, [[3, 1, 1], [4, 1, 1], [0, 1, 1]][i % 3]);
            assert_eq!(r.range, [672, 896][i / 3]);
        }
    }
    let [active, zero, grid, short] = outcomes;
    let failed = grid + short;
    let fences = records.len();
    let address = ADDRESS.load(Ordering::SeqCst);
    let early_cpu_reads = EARLY.load(Ordering::SeqCst);
    eprintln!(
        "loader indirect slots={slots:?} fences={fences} zero={zero} failed={failed} address={address} early_cpu_reads={early_cpu_reads}"
    );
    assert_eq!(slots, [12, 6, 194, 6, 12, 6]);
    assert_eq!(
        (active, zero, grid, short, address, early_cpu_reads),
        (139, 90, 5, 2, 1, 0)
    );
    eprintln!(
        "loader indirect ABI, 12-byte arguments, guarded replay, zero-work fences and rejected grids verified"
    );
}

#[test]
fn exact_argument_span_and_completion_classes_are_independent() {
    let mut words = [0x99u8; 16];
    for (dst, word) in words[4..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([3u32, 1, 1])
    {
        *dst = word.to_le_bytes();
    }
    assert_eq!(decode(&words, 4), Some([3, 1, 1]));
    for offset in [1, 3, 8, u64::MAX - 3] {
        assert_eq!(decode(&words, offset), None);
    }
    assert_eq!(decode(&words[..15], 4), None);
    for robust in [false, true] {
        for invalid in [[65536, 1, 1], [1, 2, 1], [1, 1, 2]] {
            assert_eq!(classify(invalid, 28, 84, robust), Outcome::Grid);
        }
        for zero in [[0, 1, 1], [3, 0, 1], [3, 1, 0]] {
            assert_eq!(classify(zero, 28, 1, robust), Outcome::Zero);
        }
        assert_eq!(classify([3, 1, 1], 28, 84, robust), Outcome::Dispatch);
        assert_eq!(
            classify([3, 1, 1], 28, 83, robust),
            if robust {
                Outcome::Dispatch
            } else {
                Outcome::Short
            }
        );
    }
}
