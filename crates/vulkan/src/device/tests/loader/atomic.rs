//! Only the test adapter inspects the retained indirect buffer. Never
//! write application storage from the recorder or emulate a GPU result.
use super::*;
use crate::device::tests::compute_cases::{Target, atomic_reference as app};
use g31_abi::{AtomicInfo, IndirectDispatch};
use std::sync::Arc;

struct Program {
    info: AtomicInfo,
    code: Vec<u8>,
}
static PROGRAMS: Mutex<Vec<(usize, Arc<Program>)>> = Mutex::new(Vec::new());
struct Call {
    program: Arc<Program>,
    target: usize,
    offset: u64,
    range: u64,
    seed: u32,
    push: Vec<u32>,
    groups: [u32; 3],
    command: Option<(usize, u64)>,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut AtomicInfo,
) -> Token {
    // SAFETY: the loader borrows the module and reflection record for this call.
    let token = unsafe {
        (core().compute_atomic().unwrap().compile_atomic)(code, words, entry, specs, count, out)
    };
    if !token.is_null() {
        // SAFETY: a successful compile validates the input length. Copy the
        // exact module before the application destroys its shader handle.
        let code = unsafe { std::slice::from_raw_parts(code.cast::<u8>(), words * 4) }.to_vec();
        let info = unsafe { out.read_unaligned() };
        PROGRAMS
            .lock()
            .unwrap()
            .push((token.addr(), Arc::new(Program { info, code })));
    }
    token
}

pub(super) unsafe extern "C" fn destroy(token: Token) {
    PROGRAMS.lock().unwrap().retain(|(p, _)| *p != token.addr());
    // SAFETY: the real compiler issued this token.
    unsafe { (core().compute_atomic().unwrap().destroy_atomic)(token) };
}

enum Grid {
    Direct(u32),
    Indirect(*const IndirectDispatch),
}

unsafe fn record(
    program: Token,
    push: *const u8,
    n: usize,
    output: Token,
    offset: u64,
    range: u64,
    grid: Grid,
) -> Option<Token> {
    let p = PROGRAMS
        .lock()
        .unwrap()
        .iter()
        .find(|(id, _)| *id == program.addr())?
        .1
        .clone();
    if output.is_null()
        || push.is_null()
        || !matches!(n, 4 | 8)
        || n != p.info.push_bytes as usize
        || !offset.is_multiple_of(4)
        || range < 4
    {
        return None;
    }
    // SAFETY: only this fixture's allocator supplies the output and
    // indirect argument vectors. Both are retained until completion.
    let data = unsafe { &*output.cast::<Vec<u8>>() };
    if offset.checked_add(range)? > data.len() as u64 {
        return None;
    }
    let seed = u32::from_le_bytes(*data.get(offset as usize..)?.first_chunk()?);
    let (groups, command) = match grid {
        Grid::Direct(x) => ([x, 1, 1], None),
        Grid::Indirect(command) => {
            if command.is_null() || !command.is_aligned() || ENABLED.get() {
                return None;
            }
            // SAFETY: input comes from the worker at the last ABI boundary.
            let c = unsafe { *command };
            if c.arguments.is_null() || c.arguments == output || c.robust != 0 || c.reserved != 0 {
                return None;
            }
            let bytes = unsafe { &*c.arguments.cast::<Vec<u8>>() };
            (
                indirect::decode(bytes, c.offset)?,
                Some((c.arguments.addr(), c.offset)),
            )
        }
    };
    // SAFETY: the ABI borrows n bytes through this call.
    let push = unsafe { std::slice::from_raw_parts(push, n) }
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    CALLS.lock().unwrap().push(Call {
        program: p,
        target: output.addr(),
        offset,
        range,
        seed,
        push,
        groups,
        command,
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Some(Box::into_raw(Box::new(false)).cast())
}

pub(super) unsafe extern "C" fn submit(
    _: Token,
    program: Token,
    push: *const u8,
    n: usize,
    output: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    // SAFETY: the ICD keeps all arguments live through this call.
    unsafe {
        record(
            program,
            push,
            n,
            output,
            offset,
            range,
            Grid::Direct(groups),
        )
    }
    .unwrap_or(ptr::null_mut())
}
pub(super) unsafe extern "C" fn submit_indirect(
    _: Token,
    program: Token,
    push: *const u8,
    n: usize,
    output: Token,
    offset: u64,
    range: u64,
    cmd: *const IndirectDispatch,
) -> Token {
    // SAFETY: the ICD keeps all arguments live through this call.
    unsafe { record(program, push, n, output, offset, range, Grid::Indirect(cmd)) }
        .unwrap_or(ptr::null_mut())
}
pub(super) fn retired() -> bool {
    PROGRAMS.lock().unwrap().is_empty()
}

pub(super) fn exercise(target: Target<'_>) {
    app::exercise(target);
    let mut calls = std::mem::take(&mut *CALLS.lock().unwrap()).into_iter();
    let mut argument_buffer = None;
    for signed in [false, true] {
        for returned in [false, true] {
            for op in app::OPS {
                let cas = op == app::Op::CompSwap;
                let code = app::module(signed, returned, op);
                let info = AtomicInfo {
                    set: 0,
                    binding: 0,
                    local_x: 7,
                    push_bytes: if cas { 8 } else { 4 },
                    return_values: u32::from(returned),
                    reserved: 0,
                    push_mask: if cas { 3 } else { 1 },
                };
                let mut owner = None;
                for miss in [false, true] {
                    if miss && !cas {
                        continue;
                    }
                    let (seed, step, compare) = app::operands(op, signed, miss);
                    let expected = [step, compare];
                    for groups in [9, 2, 0] {
                        let call = calls.next().expect("missing atomic invocation");
                        assert_eq!(call.program.info, info);
                        assert_eq!(call.program.code, code);
                        assert_eq!(call.seed, seed);
                        assert_eq!(call.groups, [groups, 1, 1]);
                        assert_eq!(call.push, expected[..info.push_bytes as usize / 4]);
                        let (program, buffer) =
                            owner.get_or_insert((call.program.clone(), call.target));
                        assert!(Arc::ptr_eq(program, &call.program));
                        assert_eq!(*buffer, call.target);
                        assert_eq!(
                            (call.offset, call.range),
                            if returned { (580, 256) } else { (324, 4) }
                        );
                        if groups == 9 {
                            assert!(call.command.is_none());
                        } else {
                            let (args, offset) = call.command.expect("missing indirect command");
                            assert_eq!(offset, 268);
                            assert_eq!(*argument_buffer.get_or_insert(args), args);
                        }
                    }
                }
            }
        }
    }
    assert!(calls.next().is_none());
    eprintln!(
        "loader atomic int/uint modules=32 direct=36 indirect=72 empty=36 commands=268 ranges=4/256 program, push and guard checks verified"
    );
}
