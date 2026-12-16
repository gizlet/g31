//! Capture physical-address job inputs without touching GPU pointer tables.
//! Synthetic VAs exist only inside the loader child. No GPU node is needed.
use super::super::address::{self, DIRECT, GROUPS, INDIRECT, LOCAL};
use super::*;
use g31_abi::{ADDRESS_DIRECT, ADDRESS_INDIRECT, ADDRESS_PUBLISH, AddressInfo};

#[derive(Default)]
struct Trace {
    allocations: Vec<usize>,
    count_update: Option<(usize, u64, [u32; 3])>,
    max_groups: Option<u32>,
    read_count: u32,
    calls: Vec<Call>,
}
#[derive(Debug, PartialEq, Eq)]
struct Call {
    kind: u32,
    local: u32,
    groups: u32,
    push: Vec<u8>,
    owners: Vec<usize>,
}
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);
static PROGRAMS: Mutex<Vec<(usize, AddressInfo)>> = Mutex::new(Vec::new());
fn base(i: usize) -> u64 {
    0x0400_0000 + 0x1_0000 * (i as u64)
}

pub(super) unsafe extern "C" fn va(_: Token, b: Token) -> u64 {
    if b.is_null() {
        return 0;
    }
    let mut guard = TRACE.lock().unwrap();
    let Some(t) = guard.as_mut() else { return 0 };
    let va = base(t.allocations.len());
    t.allocations.push(b.addr());
    va
}
pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    n: usize,
    name: *const c_char,
    values: *const u32,
    count: usize,
    out: *mut AddressInfo,
) -> Token {
    let ops = unsafe { core().compute_address().unwrap() };
    let program = unsafe { (ops.compile_address)(code, n, name, values, count, out) };
    if !program.is_null() {
        PROGRAMS
            .lock()
            .unwrap()
            .push((program.addr(), unsafe { *out }));
    }
    program
}
pub(super) unsafe extern "C" fn destroy(p: Token) {
    PROGRAMS
        .lock()
        .unwrap()
        .retain(|(token, _)| *token != p.addr());
    unsafe { (core().compute_address().unwrap().destroy_address)(p) }
}
pub(super) unsafe extern "C" fn submit(
    _: Token,
    p: Token,
    bytes: *const u8,
    n: usize,
    groups: u32,
    handles: *const Token,
    count: usize,
) -> Token {
    let Some(&(_, info)) = PROGRAMS
        .lock()
        .unwrap()
        .iter()
        .find(|(token, _)| *token == p.addr())
    else {
        return ptr::null_mut();
    };
    if bytes.is_null()
        || n != info.push_bytes as usize
        || handles.is_null()
        || !(1..=4096).contains(&count)
    {
        return ptr::null_mut();
    }
    let mut slot = TRACE.lock().unwrap();
    let Some(trace) = slot.as_mut() else {
        return ptr::null_mut();
    };
    let mut owners = Vec::new();
    for h in unsafe { std::slice::from_raw_parts(handles, count) } {
        let Some(i) = trace.allocations.iter().position(|b| *b == h.addr()) else {
            return ptr::null_mut();
        };
        owners.push(i);
    }
    owners.sort_unstable();
    trace.calls.push(Call {
        kind: info.operation,
        local: info.local_x,
        groups,
        push: unsafe { std::slice::from_raw_parts(bytes, n) }.to_vec(),
        owners,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
pub(super) unsafe fn update(bo: Token, at: u64, src: *const u8, len: usize) {
    if len == 12
        && let Some(t) = TRACE.lock().unwrap().as_mut()
    {
        let values = unsafe { src.cast::<[[u8; 4]; 3]>().read_unaligned() }.map(u32::from_le_bytes);
        t.count_update = Some((bo.addr(), at, values));
    }
}

pub(super) unsafe extern "C" fn submit_indirect(
    device: Token,
    p: Token,
    bytes: *const u8,
    n: usize,
    max_groups: u32,
    handles: *const Token,
    count: usize,
    command: *const g31_abi::IndirectDispatch,
) -> Token {
    if command.is_null() || !command.is_aligned() || ENABLED.get() {
        return ptr::null_mut();
    }
    let c = unsafe { *command };
    if c.arguments.is_null() || c.reserved != 0 || c.robust != 0 || c.offset != 288 {
        return ptr::null_mut();
    }
    let dims = {
        // The recorder captured an earlier 12-byte transfer. Its mock BO
        // remains untouched. Require the same allocation and absolute address.
        let mut guard = TRACE.lock().unwrap();
        let Some(t) = guard.as_mut() else {
            return ptr::null_mut();
        };
        let Some((id, at, values)) = t.count_update.take() else {
            return ptr::null_mut();
        };
        if id != c.arguments.addr() || at != c.offset || max_groups > 65535 {
            return ptr::null_mut();
        }
        t.read_count += 1;
        t.max_groups = Some(max_groups);
        values
    };
    // SAFETY: the real address closure and program token remain pinned.
    indirect::address(dims, max_groups, || unsafe {
        submit(device, p, bytes, n, dims[0], handles, count)
    })
}

fn expected(kind: u32, addresses: &[u64], data: &[u32], n: usize) -> Call {
    let mut push: Vec<u8> = addresses.iter().flat_map(|v| v.to_le_bytes()).collect();
    push.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    let (local, groups) = if kind == ADDRESS_PUBLISH {
        (1, 1)
    } else {
        (LOCAL, GROUPS)
    };
    Call {
        kind,
        local,
        groups,
        push,
        owners: (0..n).collect(),
    }
}
fn trace(d: &ash::Device, f: fn(&ash::Device, u32, bool)) -> Trace {
    *TRACE.lock().unwrap() = Some(Trace::default());
    f(d, 1, true);
    TRACE.lock().unwrap().take().unwrap()
}

pub(super) fn pointers(d: &ash::Device, model: bool) {
    let (src, dst, table) = (base(0) + 268, base(1) + 540, base(2) + 808);
    let normal = trace(
        d,
        if model {
            address::vulkan
        } else {
            address::exercise
        },
    );
    assert_eq!(normal.allocations.len(), 4);
    assert_eq!(
        normal.calls,
        [
            expected(ADDRESS_DIRECT, &[src, dst], &DIRECT, 2),
            expected(ADDRESS_PUBLISH, &[table, src, dst], &[], 3),
            expected(ADDRESS_INDIRECT, &[table], &INDIRECT, 4)
        ]
    );
    assert_eq!(normal.read_count, 0);
    if model {
        eprintln!("loader Vulkan memory model and physical pointers verified");
    } else {
        eprintln!(
            "loader address closure verified for 2 direct, 3 publish and 4 indirect allocations"
        );
    }
}
pub(super) fn exercise(d: &ash::Device) {
    pointers(d, false);
    let src = base(0) + 268;
    let dst = base(1) + 540;
    let shared = trace(d, address::shared);
    assert_eq!(shared.read_count, 1);
    // The destination VkBuffer ends 512 bytes after its binding. The
    // first output lies 28 bytes into it, not at the allocation base.
    assert_eq!(shared.max_groups, Some((512 - 28) / (LOCAL * 4)));
    assert_eq!(
        shared.calls,
        [expected(ADDRESS_DIRECT, &[src, base(0) + 1052], &DIRECT, 1)]
    );
    transfer::discard_checked();
    let alias = trace(d, address::aliases);
    assert_eq!(
        alias.calls,
        [expected(ADDRESS_DIRECT, &[src, dst], &DIRECT, 2)]
    );
    eprintln!("loader indirect dispatch, disjoint suballocations and surviving alias verified");
}
