//! Observe the complete ordered ABI trace. No stores or atomics are
//! emulated by this recorder. The independent software test checks bytes.
use super::super::visibility::{self, CASES, LOCAL, PARAMS};
use super::*;
use g31_abi::VisibilityInfo;

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Compute {
        info: VisibilityInfo,
        bo: usize,
        at: u64,
        range: u64,
        groups: u32,
        params: Vec<u8>,
    },
    Copy {
        src: usize,
        dst: usize,
        start: u64,
        offset: u64,
        len: u64,
    },
}
pub(super) static PROGRAMS: Mutex<Vec<(usize, VisibilityInfo)>> = Mutex::new(Vec::new());
static LOGGED: Mutex<Option<Vec<Event>>> = Mutex::new(None);

pub(super) unsafe extern "C" fn compile(
    words: *const u32,
    len: usize,
    entry: *const c_char,
    specs: *const u32,
    n: usize,
    out: *mut VisibilityInfo,
) -> Token {
    let ops = unsafe { core().compute_visibility().unwrap() };
    let result = unsafe { (ops.compile_visibility)(words, len, entry, specs, n, out) };
    if !result.is_null() {
        PROGRAMS
            .lock()
            .unwrap()
            .push((result.addr(), unsafe { *out }));
    }
    result
}
pub(super) unsafe extern "C" fn destroy(p: Token) {
    PROGRAMS.lock().unwrap().retain(|(k, _)| *k != p.addr());
    unsafe { (core().compute_visibility().unwrap().destroy_visibility)(p) }
}
pub(super) unsafe extern "C" fn submit(
    _: Token,
    p: Token,
    data: *const u8,
    n: usize,
    bo: Token,
    at: u64,
    groups: u32,
    range: u64,
) -> Token {
    let Some(&(_, info)) = PROGRAMS
        .lock()
        .unwrap()
        .iter()
        .find(|(k, _)| *k == p.addr())
    else {
        return ptr::null_mut();
    };
    if bo.is_null() || !(n == 0 || n == 12 && !data.is_null()) {
        return ptr::null_mut();
    }
    let params = if n == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, n) }.to_vec()
    };
    let mut slot = LOGGED.lock().unwrap();
    let Some(log) = slot.as_mut() else {
        return ptr::null_mut();
    };
    log.push(Event::Compute {
        info,
        bo: bo.addr(),
        at,
        range,
        groups,
        params,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
pub(super) fn copied(src: Token, dst: Token, start: u64, offset: u64, len: u64) {
    if let Some(log) = LOGGED.lock().unwrap().as_mut() {
        log.push(Event::Copy {
            src: src.addr(),
            dst: dst.addr(),
            start,
            offset,
            len,
        });
    }
}
pub(super) fn exercise(d: &ash::Device, scope: bool, sync2: bool) {
    *LOGGED.lock().unwrap() = Some(Vec::new());
    visibility::exercise(d, 1, 4, scope, sync2, true);
    let records = LOGGED.lock().unwrap().take().unwrap();
    assert_eq!(records.len(), CASES.len() * 3);
    for (chunk, (groups, _)) in records.as_chunks::<3>().0.iter().zip(CASES) {
        let Event::Copy { src, dst, .. } = chunk[2] else {
            panic!("missing visibility copy: {chunk:?}")
        };
        assert_ne!(src, dst);
        let range = u64::from(groups * LOCAL * 16);
        let dispatch = |producer: bool| Event::Compute {
            info: VisibilityInfo {
                producer: producer.into(),
                device_scope: scope.into(),
                set: 0,
                binding: 0,
                local_x: LOCAL,
            },
            bo: src,
            at: 320,
            groups,
            range,
            params: if producer {
                PARAMS.map(u32::to_le_bytes).as_flattened().to_vec()
            } else {
                vec![]
            },
        };
        assert_eq!(
            *chunk,
            [
                dispatch(true),
                dispatch(false),
                Event::Copy {
                    src,
                    dst,
                    start: 320,
                    offset: 352,
                    len: range
                }
            ]
        );
    }
    transfer::discard_checked();
    eprintln!("loader device_scope={scope} sync2={sync2} release, acquire and transfer verified");
}
