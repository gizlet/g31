//! Use the real shader compiler and pipeline layout validation. Only the
//! final two submit callbacks record arguments instead of enqueuing work.
use super::*;
use creation::tests::{fixture, layout, shader};
use g31_abi::{Api, Compute, ComputeAtomic, Handle as Token, IndirectDispatch};
use std::sync::OnceLock;

const ADD: &[u8] = include_bytes!("../../../../compiler/tests/shaders/atomic/uint-add-return.spv");
const DROP: &[u8] = include_bytes!("../../../../compiler/tests/shaders/atomic/int-add-discard.spv");

#[derive(PartialEq, Eq, Debug)]
struct Call {
    program: usize,
    step: u32,
    offset: u64,
    range: u64,
    groups: u32,
    indirect: Option<(u64, u32)>,
}
static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

unsafe extern "C" fn direct(
    _: Token,
    program: Token,
    input: *const u8,
    bytes: usize,
    _: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    if input.is_null() || bytes != 4 {
        return ptr::null_mut();
    }
    // SAFETY: the invocation retains exactly one borrowed input word.
    let step = unsafe { input.cast::<u32>().read_unaligned() };
    CALLS.lock().unwrap().push(Call {
        program: program.addr(),
        step,
        offset,
        range,
        groups,
        indirect: None,
    });
    ptr::dangling_mut()
}

unsafe extern "C" fn indirect(
    device: Token,
    program: Token,
    input: *const u8,
    bytes: usize,
    bo: Token,
    offset: u64,
    range: u64,
    args: *const IndirectDispatch,
) -> Token {
    // SAFETY: capture the borrowed descriptor only. Never inspect its BO.
    let Some(args) = (unsafe { args.as_ref() }) else {
        return ptr::null_mut();
    };
    if args.reserved != 0 {
        return ptr::null_mut();
    }
    let fence = unsafe { direct(device, program, input, bytes, bo, offset, 0, range) };
    if !fence.is_null() {
        CALLS.lock().unwrap().last_mut().unwrap().indirect = Some((args.offset, args.robust));
    }
    fence
}

fn api() -> &'static Api {
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::ATOMIC_FEATURES) }.unwrap()
}
extern "C" fn record() -> *const Compute {
    static TABLE: OnceLock<ComputeAtomic> = OnceLock::new();
    ptr::from_ref(TABLE.get_or_init(|| ComputeAtomic {
        submit_atomic: direct,
        submit_atomic_indirect: indirect,
        // SAFETY: all fields are static callbacks. Keep the typed compiler.
        ..unsafe { ptr::read(api().compute_atomic().unwrap()) }
    }))
    .cast()
}
fn recorder() -> Arc<queue::Render> {
    static TABLE: OnceLock<Api> = OnceLock::new();
    Arc::new(queue::Render {
        api: TABLE.get_or_init(|| Api {
            header: g31_abi::Header::new(g31_abi::ATOMIC_FEATURES),
            compute: record,
            // SAFETY: the immutable header and callbacks have no drop glue.
            ..unsafe { ptr::read(api()) }
        }),
        device: ptr::null_mut(),
    })
}

pub(super) fn build(d: &ash::Device, code: &[u8], bytes: u32) -> Result<Arc<Kernel>> {
    // SAFETY: the device owns every object through creation. Only the
    // resulting executable and layout survive destruction of the PFN handles.
    unsafe {
        let module = shader(d, code);
        let layout = layout(d, false, bytes);
        let info = vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            );
        let created = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        let pipeline = created.map_err(|(_, e)| e)?[0];
        let Pipeline::Compute(k) = pipeline.get()? else {
            panic!()
        };
        let kernel = k.clone();
        d.destroy_pipeline(pipeline, None);
        Ok(kernel)
    }
}

#[test]
fn every_atomic_lane_runs_even_if_the_robust_ticket_stream_is_short() {
    let render = recorder();
    for robust in [false, true] {
        let d = fixture(true, true, |l, _| l.robust = robust);
        for (code, returns) in [(ADD, true), (DROP, false)] {
            let kernel = build(&d, code, 4).unwrap();
            assert_eq!((kernel.local_x, kernel.bytes, kernel.indexed), (7, 4, true));
            assert!(build(&d, code, 0).is_err());
            let required = if returns { 4 + 65535 * 7 * 4 } else { 4 };
            assert_eq!(kernel.required(65535).unwrap(), required);
            assert!(kernel.required(65536).is_err());
            let memory = memory::Allocation::presentation(
                d.handle(),
                &render,
                ptr::null_mut(),
                required + 256,
            );
            let mut invoke = Invocation {
                kernel: kernel.clone(),
                push: 0x81000001u32.to_ne_bytes().to_vec(),
                reads: Vec::new(),
                output: View {
                    memory: memory.clone(),
                    offset: 128,
                    range: 1,
                },
                groups_x: 65535,
                groups_y: 1,
                storage_image: None,
                indirect: None,
            };
            for range in [1, 3, 4, 7, required - 1, required] {
                invoke.output.range = range;
                invoke.indirect = None;
                invoke.groups_x = 65535;
                let expected = |groups, indirect| Call {
                    program: kernel.program.raw.addr(),
                    step: 0x81000001,
                    offset: 128,
                    range,
                    groups,
                    indirect,
                };
                if robust || range >= required {
                    assert!(invoke.start().unwrap().is_some());
                    assert_eq!(CALLS.lock().unwrap().pop(), Some(expected(65535, None)));
                } else {
                    assert!(matches!(invoke.start(), Err(Error::InvalidRange)));
                    assert!(CALLS.lock().unwrap().is_empty());
                }
                // The indirect shader may see zero groups, even with a
                // subword non-robust range. Its helper owns that decision.
                invoke.groups_x = 0;
                invoke.indirect = Some((memory.clone(), 16));
                assert!(invoke.start().unwrap().is_some());
                assert_eq!(
                    CALLS.lock().unwrap().pop(),
                    Some(expected(0, Some((16, robust.into()))))
                );
            }
        }
        unsafe { d.destroy_device(None) };
    }
}

#[test]
fn atomic_output_includes_the_counter_at_the_largest_grid() {
    let d = fixture(true, true, |_, _| {});
    let mut code = ADD.to_vec();
    let mut at = 20;
    let mut edits = 0;
    while at < code.len() {
        let op = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        let n = (op >> 16) as usize;
        assert_ne!(n, 0);
        // Keep OpExecutionMode LocalSize and gl_WorkGroupSize in sync.
        if matches!((op as u16, n), (16, 6) | (43, 4))
            && code[at + 12..at + 16] == 7u32.to_le_bytes()
        {
            code[at + 12..at + 16].copy_from_slice(&64u32.to_le_bytes());
            edits += 1;
        }
        at += 4 * n;
    }
    assert_eq!(edits, 2);
    let kernel = build(&d, &code, 4).unwrap();
    assert_eq!(kernel.required(65535).unwrap(), 4 + 65535 * 64 * 4);
    drop(kernel);
    // The atomic program is still well-formed at binding one, but the
    // fixture layout only exposes a storage descriptor at binding zero.
    let mut at = 20;
    while at < code.len() {
        let op = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        if op == (4 << 16 | 71) && code[at + 8..at + 12] == 33u32.to_le_bytes() {
            code[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
            break;
        }
        at += (op >> 16) as usize * 4;
    }
    assert!(at < code.len() && build(&d, &code, 4).is_err());
    unsafe { d.destroy_device(None) };
}
