//! Drive the public entry points without a render node. The inspection
//! sink saves ranges only. Command and index bytes are deliberately poison.
use super::*;

const CODE: &str = include_str!("../../../../../egl/tests/indirect.c");
const DRAW: u32 = 0x8f3f;
const COMPUTE: u32 = 0x91b9;
type Arrays = extern "C" fn(u32, *const c_void);
type Elements = extern "C" fn(u32, u32, *const c_void);
type Data = unsafe extern "C" fn(u32, isize, *const c_void, u32);

fn src(name: &str) -> String {
    let key = format!("static const char {name}[] =");
    let body = CODE
        .split_once(&key)
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0;
    let mut clean = body.replace(r"\n", "\n").replace('"', "");
    clean = clean.trim_start().to_string();
    assert!(!clean.contains('\\'));
    clean
}
fn graphics(color: &str) -> u32 {
    link_program([
        [CString::new(src("vertex")).unwrap(), CString::default()],
        [
            CString::new(src("fragment")).unwrap(),
            CString::new(src(color)).unwrap(),
        ],
    ])
}

fn poison(target: u32, n: usize) {
    let upload = gl!(c"glBufferData", Data);
    let data = vec![0xffu8; n];
    unsafe {
        upload(target, n as isize, data.as_ptr().cast(), 0x88e8);
    }
}
fn setup() -> (Scene, [u32; 3], u32) {
    let scene = Scene::open(true);
    let shader = graphics("red");
    let [a, v, i] = names(gl!(c"glGenBuffers", Generate));
    let [vao] = names(gl!(c"glGenVertexArrays", Generate));
    gl!(c"glBindVertexArray", extern "C" fn(u32))(vao);
    let bind = gl!(c"glBindBuffer", Bind);
    for (name, object, n) in [(DRAW, a, 640), (ELEMENT, i, 32), (ARRAY, v, 240)] {
        bind(name, object);
        poison(name, n);
    }
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    unsafe {
        pointer(0, 2, 0x1406, 0, 12, ptr(4));
    }
    gl!(c"glEnableVertexAttribArray", Cap)(0);
    gl!(c"glUseProgram", Cap)(shader);
    gl!(c"glDisable", Cap)(0x8d69);
    gl!(c"glViewport", Rectangle)(2, 1, 7, 9);
    current(|c| {
        c.inputs.inspect_indirect = true;
        Ok(())
    });
    expect(0);
    (scene, [a, v, i], shader)
}

fn ptr(offset: usize) -> *const c_void {
    std::ptr::without_provenance(offset)
}
fn close() {
    current(|c| {
        assert!(c.inputs.gpu_draw.take().is_some());
        c.inputs.submitted(true);
        Ok(())
    });
    assert!(!(api().pending)());
}

#[test]
fn draw_signatures_capture_the_command_offset_and_frozen_bindings_not_the_counts() {
    let (_scene, _, _) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    for (ty, width) in [(0, 0), (0x1401, 1), (0x1403, 2), (0x1405, 4)] {
        let at = if width == 0 { 256 } else { 512 };
        if width == 0 {
            arrays(TRIANGLES, ptr(at));
        } else {
            elements(TRIANGLES, ty, ptr(at));
        }
        expect(0);
        assert!((api().pending)());
        current(|c| {
            assert_eq!(written_slots(c), 1);
            assert!(c.inputs.pending.is_empty());
            let packet = c.inputs.gpu_draw.as_ref().unwrap();
            let inputs = packet.inspect();
            assert_eq!(
                (inputs.command.offset, inputs.command.bytes),
                (at as u64, if width == 0 { 16 } else { 20 })
            );
            assert_eq!(
                (inputs.vertices.offset, inputs.vertices.bytes, inputs.stride),
                (4, 236, 12)
            );
            assert_ne!(inputs.vertices.buffer, inputs.command.buffer);
            assert_eq!(
                inputs
                    .indices
                    .as_ref()
                    .map(|(b, w)| (b.offset, b.bytes, *w)),
                (width != 0).then_some((0, 32, width))
            );
            assert_eq!(packet.state([16, 16], false).2.viewport, Some([2, 1, 7, 9]));
            Ok(())
        });
        close();
    }
}

#[test]
fn rejected_flush_cannot_drop_a_packet_or_append_later_commands() {
    let (_scene, ids, shader) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    let next = graphics("green");
    elements(TRIANGLES, 0x1401, null());
    expect(0);
    let snapshot = || {
        current(|c| {
            let packet = c.inputs.gpu_draw.as_ref().unwrap();
            let inputs = packet.inspect();
            Ok((
                packet.state([16, 16], false).0,
                inputs.command.buffer,
                inputs.indices.as_ref().unwrap().0.buffer,
                inputs.vertices.buffer,
            ))
        })
    };
    let before = snapshot();
    // FBO target resolution fails before Linux submission. All original
    // input bindings and the linked generation must survive that failure.
    assert_eq!(
        unsafe { (api().flush)(null_mut(), null_mut(), 16, 16, 64, 0) },
        -1
    );
    assert!((api().pending)());
    gl!(c"glUseProgram", Cap)(next);
    gl!(c"glDeleteProgram", Cap)(shader);
    gl!(c"glViewport", Rectangle)(0, 0, 16, 16);
    let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    unsafe {
        delete(3, ids.as_ptr());
    }
    expect(0);
    arrays(TRIANGLES, null());
    expect(INVALID_OPERATION);
    let direct = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    unsafe { direct(TRIANGLES, 0, 0) };
    expect(INVALID_OPERATION);
    assert_eq!((api().clear_mask)(0x4000, 0), INVALID_OPERATION);
    assert_eq!(snapshot(), before);
    current(|c| {
        let packet = c.inputs.gpu_draw.as_ref().unwrap();
        assert_eq!(packet.state([16, 16], true).2.viewport, Some([2, 6, 7, 9]));
        Ok(())
    });
    close();
}
#[test]
fn gles_draws_cannot_consume_unsupported_state_even_when_the_argument_may_be_empty() {
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    let (_scene, _, shader) = setup();
    let bind = gl!(c"glBindBuffer", Bind);
    let caps = gl!(c"glEnable", Cap);
    let disable = gl!(c"glDisable", Cap);
    let use_program = gl!(c"glUseProgram", Cap);
    let draw = || arrays(TRIANGLES, null());
    for (mode, offset, expected) in [
        (0xffff, 0, INVALID_ENUM),
        (0, 0, INVALID_OPERATION),
        (TRIANGLES, 1, INVALID_VALUE),
        (TRIANGLES, 628, INVALID_OPERATION),
        (TRIANGLES, usize::MAX - 3, INVALID_OPERATION),
    ] {
        arrays(mode, ptr(offset));
        expect(expected);
        assert!(!(api().pending)());
    }
    elements(TRIANGLES, 0x1406, null());
    expect(INVALID_ENUM);
    elements(TRIANGLES, 0x1401, ptr(624));
    expect(INVALID_OPERATION);
    // One more word fits in the array form.
    arrays(TRIANGLES, ptr(624));
    expect(0);
    close();
    for capability in [0x8c89, 0x0b44, 0x8d69] {
        caps(capability);
        elements(TRIANGLES, 0x1403, null());
        expect(INVALID_OPERATION);
        assert!(!(api().pending)());
        disable(capability);
    }
    // A shader with uniform inputs needs more than the packed RG32F profile.
    let (unsupported, _) = link(true, false);
    use_program(unsupported);
    draw();
    expect(INVALID_OPERATION);
    use_program(0);
    draw();
    expect(INVALID_OPERATION);
    use_program(shader);
    let [id] = names(gl!(c"glGenQueries", Generate));
    let generated = 0x8c87;
    gl!(c"glBeginQuery", Bind)(generated, id);
    draw();
    expect(INVALID_OPERATION);
    gl!(c"glEndQuery", Cap)(generated);
    expect(0);
    bind(ELEMENT, 0);
    elements(TRIANGLES, 0x1403, null());
    expect(INVALID_OPERATION);
    bind(DRAW, 0);
    draw();
    expect(INVALID_OPERATION);
    assert!(!(api().pending)());
}

#[test]
fn desktop_context_and_no_device_do_not_offer_a_cpu_fallback() {
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    {
        let _desktop = Scene::open(false);
        arrays(TRIANGLES, null());
        expect(INVALID_OPERATION);
        gl!(c"glBindBuffer", Bind)(DRAW, 0);
        expect(INVALID_ENUM);
    }
    let (_scene, _, _) = setup();
    current(|c| {
        c.inputs.inspect_indirect = false;
        Ok(())
    });
    arrays(TRIANGLES, null());
    expect(INVALID_OPERATION);
    assert!(!(api().pending)());
}

#[test]
fn four_sample_and_window_origins_resolve_only_when_an_indirect_command_is_flushed() {
    let (scene, _, _) = setup();
    let bind = gl!(c"glBindFramebuffer", Bind);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    for target in [scene.fb[MS], scene.fb[OUT], 0] {
        bind(FBO, target);
        expect(0);
        let samples = if target == scene.fb[MS] { 4 } else { 0 };
        let color = [12, 23, 34, 255];
        (api().begin)(u32::from_le_bytes(color));
        elements(TRIANGLES, 0x1405, ptr(620));
        expect(0);
        current(|c| {
            let p = c.inputs.gpu_draw.as_ref().unwrap();
            let (_, n, raster) = p.state([16, 16], target == 0);
            assert_eq!(samples, n);
            assert_eq!(
                raster.viewport,
                Some([2, if target == 0 { 6 } else { 1 }, 7, 9])
            );
            assert_eq!(raster.flip_y, target == 0);
            assert!(!raster.first_provoking);
            assert_eq!(raster.sample_mask, if n == 4 { 15 } else { u16::MAX });
            assert_eq!(c.inputs.clear, Some(u32::from_le_bytes(color)));
            Ok(())
        });
        close();
    }
}

#[test]
fn pending_draw_never_allows_a_compute_producer_to_replace_its_arguments() {
    let (_scene, _, _) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let dispatch = gl!(c"glDispatchCompute", extern "C" fn(u32, u32, u32));
    let dispatch_indirect = gl!(c"glDispatchComputeIndirect", extern "C" fn(isize));
    let program = link_typed(
        [(
            COMPUTE,
            [
                CString::new(src("header") + &src("lanes4")).unwrap(),
                CString::new(src("producer")).unwrap(),
            ],
        )],
        |_| {},
    );
    arrays(TRIANGLES, ptr(256));
    expect(0);
    gl!(c"glUseProgram", Cap)(program);
    expect(0);
    dispatch(0, 1, 1);
    expect(INVALID_OPERATION);
    dispatch_indirect(0);
    expect(INVALID_OPERATION);
    close();
    dispatch(0, 1, 1);
    expect(0);
}

#[test]
fn only_a_successful_reservation_consumes_the_command_and_its_load_clear() {
    use std::io::ErrorKind;
    let (_scene, _, _) = setup();
    let clear = [0xf1, 0x71, 0x3d, 0xcc];
    (api().begin)(u32::from_le_bytes(clear));
    gl!(c"glDrawArraysIndirect", Arrays)(TRIANGLES, ptr(256));
    expect(0);
    current(|c| {
        let packet = || c.inputs.gpu_draw.as_deref().unwrap() as *const gpu_draw::Packet;
        let id = packet();
        for (kind, rc) in [
            (ErrorKind::WouldBlock, g31_abi::BUSY),
            (ErrorKind::OutOfMemory, g31_abi::NO_MEMORY),
            (ErrorKind::InvalidInput, g31_abi::INVALID_LAYOUT),
        ] {
            let blocked = gpu_draw::reserve::<()>(
                c,
                |p, load| {
                    assert_eq!(p as *const _, id);
                    assert_eq!(p.inspect().command.offset, 256);
                    assert_eq!(load, Some(clear));
                    Err(kind.into())
                },
                || false,
            );
            assert_eq!(blocked.err(), Some(rc));
            assert!(pending_indirect(c));
            assert_eq!(written_slots(c), 1);
            assert!(!lost(c));
        }
        let (owned, load) = gpu_draw::reserve(c, |_, color| Ok(color), || false)
            .unwrap_or_else(|_| panic!("reservation failed"));
        assert_eq!(load, Some(clear));
        assert_eq!(&*owned as *const _, id);
        assert!(!has_work(c));
        assert!(c.inputs.clear.is_none());
        let retry = gpu_draw::reserve(c, |_, _| Ok(()), || false);
        assert_eq!(retry.err(), Some(g31_abi::INVALID_LAYOUT));
        Ok(())
    });
    expect(0);
}

#[test]
fn losing_the_device_during_reservation_never_leaves_a_replayable_packet() {
    let (_scene, _, _) = setup();
    gl!(c"glDrawElementsIndirect", Elements)(TRIANGLES, 0x1405, ptr(512));
    expect(0);
    current(|c| {
        let blocked = gpu_draw::reserve::<()>(
            c,
            |_, _| Err(std::io::ErrorKind::WouldBlock.into()),
            || true,
        );
        assert_eq!(blocked.err(), Some(-1));
        assert!(lost(c));
        assert!(has_work(c));
        assert!(!pending_indirect(c));
        Ok(())
    });
}

#[test]
fn coverage_only_direct_and_indirect_packets_never_claim_a_color_write() {
    let (_scene, _, _) = setup();
    let program = link_program([
        [CString::new(src("vertex")).unwrap(), CString::default()],
        [
            CString::new("#version 320 es\nprecision highp float;void main(){discard;}").unwrap(),
            CString::default(),
        ],
    ]);
    gl!(c"glUseProgram", Cap)(program);
    for clear in [false, true] {
        if clear {
            (api().begin)(0x8040_208f);
        }
        gl!(c"glDrawArraysIndirect", Arrays)(TRIANGLES, ptr(64));
        expect(0);
        current(|c| {
            assert_eq!(written_slots(c), u8::from(clear));
            let packet = c.inputs.gpu_draw.as_ref().unwrap();
            assert_eq!(packet.state([16, 16], false).2.color_mask, 0);
            Ok(())
        });
        close();
    }
    // Restore initialized geometry for a direct draw. Poisoned indirect
    // source bytes must never be interpreted as host vertex data here.
    geometry();
    gl!(c"glEnable", Cap)(0x0b71);
    draw(3);
    current(|c| {
        assert_eq!(written_slots(c), 0);
        let packet = &c.inputs.pending[0];
        assert!(packet.state.program.may_discard());
        assert_eq!(packet.state.program.output_mask(), 0);
        assert!(packet.raster.resolve(16, false, true)?.depth.is_some());
        Ok(())
    });
}

#[test]
fn indirect_query_generation_survives_retry_and_is_poisoned_by_device_loss() {
    let (_scene, _, _) = setup();
    let [name] = names(gl!(c"glGenQueries", Generate));
    let target = 0x8c2f;
    gl!(c"glBeginQuery", Bind)(target, name);
    gl!(c"glDrawArraysIndirect", Arrays)(TRIANGLES, ptr(256));
    gl!(c"glEndQuery", Cap)(target);
    expect(0);
    assert!(query::occlusion_pending(name, false, false));
    current(|c| {
        let original = c
            .inputs
            .gpu_draw
            .as_ref()
            .unwrap()
            .occlusion()
            .unwrap()
            .clone();
        let failure = |_: &gpu_draw::Packet, _| Err::<(), _>(std::io::ErrorKind::WouldBlock.into());
        assert!(matches!(
            gpu_draw::reserve(c, failure, || false),
            Err(g31_abi::BUSY)
        ));
        assert!(original.ptr_eq(c.inputs.gpu_draw.as_ref().unwrap().occlusion().unwrap()));
        assert!(matches!(gpu_draw::reserve(c, failure, || true), Err(-1)));
        assert!(c.inputs.gpu_draw.is_none() && lost(c));
        Ok(())
    });
    assert!(!query::occlusion_pending(name, false, false));
    let mut result = 19;
    let get = gl!(
        c"glGetQueryObjectuiv",
        unsafe extern "C" fn(u32, u32, *mut u32)
    );
    // SAFETY: a writable sentinel scalar.
    unsafe { get(name, 0x8866, &mut result) };
    expect(0x507);
    assert_eq!(result, 19);
}
