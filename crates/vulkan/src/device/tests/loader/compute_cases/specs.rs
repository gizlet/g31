//! Observe successful layout compiles and the exact kernel selected at
//! submission. The loader runs these cases serially in its own process.
use super::*;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Compile(usize, Option<[u32; 2]>),
    Submit(usize),
}
use Event::*;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACE: Mutex<Vec<Event>> = Mutex::new(Vec::new());

pub(in crate::device::tests::loader) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    compact: *mut u32,
) -> Token {
    // SAFETY: forward the original compiler inputs and output unchanged.
    let token = unsafe {
        (core().compute_layout().unwrap().compile_layout)(code, words, entry, specs, count, compact)
    };
    if !token.is_null() && ACTIVE.load(Ordering::Acquire) {
        // SAFETY: success implies complete borrowed code and packed pairs
        // valid through this call. The core accepts unaligned inputs.
        let bytes = unsafe { std::slice::from_raw_parts(code.cast::<u8>(), words * 4) };
        if bytes == signed::CODE && count <= 1 {
            let pair = (count == 1).then(|| unsafe { specs.cast::<[u32; 2]>().read_unaligned() });
            TRACE.lock().unwrap().push(Compile(token.addr(), pair));
        }
    }
    token
}

pub(in crate::device::tests::loader) fn submit(token: Token) {
    if ACTIVE.load(Ordering::Acquire) {
        TRACE.lock().unwrap().push(Submit(token.addr()));
    }
}

fn verified(trace: &[Event]) -> bool {
    // The shader's default is -7. Overrides are passed as exact words,
    // including all bits of -1. A later compile can reuse a freed address.
    let specs = [None, Some([3, 3]), Some([3, u32::MAX])];
    trace.len() == specs.len() * 4
        && trace
            .as_chunks::<4>()
            .0
            .iter()
            .zip(specs)
            .all(|(batch, spec)| {
                let [Compile(id, got), replays @ ..] = batch else {
                    return false;
                };
                *got == spec && *id != 0 && replays == &[Submit(*id); 3]
            })
}

pub(super) fn capture(run: impl FnOnce() -> usize) -> usize {
    assert!(!ACTIVE.swap(true, Ordering::AcqRel));
    let n = run();
    ACTIVE.store(false, Ordering::Release);
    let trace = std::mem::take(&mut *TRACE.lock().unwrap());
    assert!(verified(&trace), "signed kernel bindings {trace:?}");
    n
}

#[test]
fn signed_overrides_and_replays_must_match_each_live_kernel() {
    let mut trace = Vec::new();
    for (id, spec) in [(1, None), (2, Some([3, 3])), (1, Some([3, u32::MAX]))] {
        trace.push(Compile(id, spec));
        trace.extend([Submit(id); 3]);
    }
    assert!(verified(&trace));
    assert!(!verified(&trace[..11]));
    for (index, wrong) in [
        (0, Compile(1, Some([3, 0]))),
        (4, Compile(2, None)),
        (4, Compile(2, Some([5, 3]))),
        (8, Compile(1, Some([3, 0x7fff_ffff]))),
        (6, Submit(1)),
    ] {
        let mut bad = trace.clone();
        bad[index] = wrong;
        assert!(!verified(&bad));
    }
}
