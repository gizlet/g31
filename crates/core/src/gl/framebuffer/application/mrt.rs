//! Exercise the cross-product of output locations, selected attachments,
//! indexed blend and component state in device-less GL and ES sessions.
use super::*;
use g31_linux::BlendMode;
#[path = "advanced.rs"]
mod advanced;
#[path = "blend.rs"]
mod blend;

const COLOR0: u32 = 0x8ce0;
const BLEND: u32 = 0x0be2;
const WRITES: u32 = 0xc23;
const ALL: [u32; 8] = [
    COLOR0,
    COLOR0 + 1,
    COLOR0 + 2,
    COLOR0 + 3,
    COLOR0 + 4,
    COLOR0 + 5,
    COLOR0 + 6,
    COLOR0 + 7,
];
fn targets8(es: bool) -> Scene {
    let scene = Scene::open(es);
    gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
    let names = names::<7>(gl!(c"glGenRenderbuffers", Generate));
    for (i, name) in names.into_iter().enumerate() {
        gl!(c"glBindRenderbuffer", Bind)(RBO, name);
        gl!(
            c"glRenderbufferStorageMultisample",
            extern "C" fn(u32, i32, u32, i32, i32)
        )(RBO, 4, RGBA8, SIDE, SIDE);
        gl!(
            c"glFramebufferRenderbuffer",
            extern "C" fn(u32, u32, u32, u32)
        )(FBO, ALL[i + 1], RBO, name);
    }
    assert_eq!(
        gl!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32)(FBO),
        0x8cd5
    );
    expect(0);
    scene
}
fn routes(modes: &[u32]) {
    let set = gl!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32));
    // SAFETY: count is the length of the supplied array.
    unsafe { set(modes.len() as i32, modes.as_ptr()) }
}
pub(super) fn query(name: u32) -> u32 {
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut result = [-1; 2];
    // SAFETY: callers query one scalar followed by a canary.
    unsafe { get(name, result.as_mut_ptr()) }
    expect(0);
    assert_eq!(result[1], -1);
    result[0] as u32
}
pub(super) fn stages(app: &str, es: bool, fragment: &str) -> [[CString; 2]; 2] {
    let versions = app
        .split_once("const char *parts[] = {")
        .unwrap()
        .1
        .split_once("es ? ")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0;
    let (gles, desktop) = versions.split_once(" : ").unwrap();
    let version = if es { gles } else { desktop };
    literal_stages(app, version, fragment)
}
fn literal_stages(app: &str, version: &str, fragment: &str) -> [[CString; 2]; 2] {
    named_stages(app, version, "vertex", fragment)
}
pub(super) fn named_stages(
    app: &str,
    version: &str,
    vertex: &str,
    fragment: &str,
) -> [[CString; 2]; 2] {
    let decode = |s: &str| {
        s.trim()
            .strip_prefix('"')
            .unwrap()
            .strip_suffix('"')
            .unwrap()
            .replace(r"\n", "\n")
    };
    let version = decode(version);
    [vertex, fragment].map(|stage| {
        let key = format!("static const char {stage}[] =");
        let body = app.split_once(&key).unwrap().1.split_once("\";").unwrap().0;
        let body: String = format!("{body}\"").trim().lines().map(decode).collect();
        [
            CString::new(version.as_str()).unwrap(),
            CString::new(body).unwrap(),
        ]
    })
}

#[test]
fn packaged_program_captures_one_geometry_stream_with_eight_exports() {
    const APP: &str = include_str!("../../../../../egl/tests/mrt.c");
    for es in [true, false] {
        let _scene = targets8(es);
        let program = link_program(stages(APP, es, "fragment"));
        let masks: [u8; 8] = APP
            .split_once("masks[SLOTS] = {")
            .unwrap()
            .1
            .split_once("};")
            .unwrap()
            .0
            .split(',')
            .map(|v| v.trim().parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let set = gl!(c"glColorMaski", extern "C" fn(u32, u8, u8, u8, u8));
        for (i, m) in masks.iter().copied().enumerate() {
            set(i as u32, m & 1, m & 2, m & 4, m & 8);
        }
        routes(&ALL);
        gl!(c"glUseProgram", Cap)(program);
        gl!(c"glEnable", Cap)(0xb90);
        gl!(c"glStencilOp", extern "C" fn(u32, u32, u32))(0x1e00, 0x1e00, 0x1e02);
        draw(6);
        routes(&[0, 0, ALL[2]]);
        gl!(c"glDisable", Cap)(0xb90);
        draw(3);
        current(|c| {
            assert_eq!(c.inputs.operation_count(), 3);
            let a = &c.inputs.pending[0];
            let b = &c.inputs.pending[1];
            assert_eq!(a.state.program.output_mask(), 255);
            assert_eq!(a.state.program.targets().len(), 8);
            assert_eq!(a.raster.masks(), masks);
            assert_eq!(
                a.raster.resolve(16, false, true)?.stencil.unwrap().pass,
                g31_linux::StencilOp::IncrementClamp
            );
            assert_eq!(a.vertices.len(), 2);
            assert_eq!(b.raster.written(), 4);
            assert!(b.raster.resolve(16, false, true)?.stencil.is_none());
            assert_eq!(written_slots(c), 239);
            Ok(())
        });
    }
}

#[test]
fn sparse_clear_cannot_discard_an_unrelated_draw_or_change_a_pending_route() {
    for es in [false, true] {
        let scene = targets8(es);
        assert_eq!((query(0x8cdf), query(0x8824)), (8, 8));
        let mut holes = [0; 8];
        holes[7] = ALL[7];
        routes(&ALL);
        gl!(c"glReadBuffer", Cap)(ALL[6]);
        scene.paint("diagonal", 3);
        routes(&holes);
        assert_eq!(
            (query(0xc02), query(0x8825), query(0x882c)),
            (ALL[6], 0, ALL[7])
        );
        let clear = gl!(
            c"glClearBufferfv",
            unsafe extern "C" fn(u32, i32, *const f32)
        );
        // SAFETY: slot 3 is disabled, slot 7 receives four values.
        unsafe {
            clear(0x1800, 3, null());
            clear(0x1800, 7, [1., 0., 1., 0.].as_ptr())
        }
        expect(0);
        current(|c| {
            assert_eq!(c.inputs.pending.len(), 1);
            assert_eq!(c.inputs.pending[0].raster.written(), 1);
            assert_eq!(c.inputs.clears.len(), 1);
            let (i, ref s, _, color) = c.inputs.clears[0];
            assert_eq!((i, s.written()), (1, 128));
            assert_eq!(color.to_floats(), [1., 0., 1., 0.]);
            assert_eq!(written_slots(c), 129);
            Ok(())
        });
        routes(&[COLOR0, COLOR0]);
        expect(INVALID_OPERATION);
        // ES does not permit permutations. Desktop requires a successful
        // flush to reassign slots and this context has no render device.
        routes(&[ALL[7], ALL[0]]);
        expect(INVALID_OPERATION);
        assert_eq!((query(0x8825), query(0x882c)), (0, ALL[7]));
        routes(&ALL);
        assert_eq!(clear_mask(0x4500, 0x12345678), 0);
        current(|c| {
            assert!(c.inputs.pending.is_empty() && c.inputs.clears.is_empty());
            let color = [0x78, 0x56, 0x34, 0x12].into();
            assert_eq!((written_slots(c), c.inputs.clear), (255, Some(color)));
            Ok(())
        });
    }
}
#[test]
fn indexed_masks_and_blends_have_independent_guarded_queries_and_global_reset() {
    for es in [false, true] {
        let _scene = targets8(es);
        let mask = gl!(c"glColorMaski", extern "C" fn(u32, u8, u8, u8, u8));
        let enabled = gl!(c"glIsEnabledi", extern "C" fn(u32, u32) -> u8);
        let get_i = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
        let get_b = gl!(c"glGetBooleani_v", unsafe extern "C" fn(u32, u32, *mut u8));
        let func = gl!(c"glBlendFunci", extern "C" fn(u32, u32, u32));
        routes(&ALL);
        gl!(c"glBlendFunc", Bind)(1, 1);
        gl!(c"glEnable", Cap)(BLEND);
        gl!(c"glDisablei", Bind)(BLEND, 4);
        mask(7, 1, 0, 2, 0);
        mask(8, 0, 0, 0, 0);
        expect(INVALID_VALUE);
        func(7, 0x302, 0x303);
        expect(if es { 0 } else { INVALID_OPERATION });
        assert_eq!((enabled(BLEND, 4), enabled(BLEND, 7)), (0, 1));
        let mut values = [-1; 5];
        let mut bytes = [71; 5];
        // SAFETY: four components + one sentinel, including invalid index.
        unsafe {
            get_i(WRITES, 7, values.as_mut_ptr());
            get_b(WRITES, 7, bytes.as_mut_ptr());
        }
        expect(0);
        assert_eq!(values, [1, 0, 1, 0, -1]);
        assert_eq!(bytes, [1, 0, 1, 0, 71]);
        // SAFETY: rejected indices must leave the array unchanged.
        unsafe { get_i(WRITES, 8, values.as_mut_ptr()) }
        expect(INVALID_VALUE);
        assert_eq!(values, [1, 0, 1, 0, -1]);
        gl!(c"glEnable", Cap)(0x809f);
        expect(if es { INVALID_ENUM } else { 0 });
        assert_eq!(clear_mask(0x4000, 42), 0);
        gl!(c"glDisable", Cap)(BLEND);
        gl!(c"glColorMask", extern "C" fn(u8, u8, u8, u8))(1, 1, 1, 1);
        current(|c| {
            let (_, ref s, _, _) = c.inputs.clears[0];
            assert_eq!(s.masks(), [15, 15, 15, 15, 15, 15, 15, 5]);
            assert_eq!(s.blends()[0], BlendMode::Additive);
            assert_eq!(s.blends()[4], BlendMode::Replace);
            assert_eq!(
                s.blends()[7],
                if es {
                    BlendMode::SrcAlpha
                } else {
                    BlendMode::Additive
                }
            );
            let mut native = RasterState::default();
            s.samples.apply(&mut native, 4);
            assert_eq!(native.alpha_to_one, !es);
            assert_eq!(c.raster.masks(), [15; 8]);
            assert_eq!(c.raster.blends(), [BlendMode::Replace; 8]);
            Ok(())
        });
    }
}
#[test]
fn desktop_reordering_redirects_single_shader_output_without_changing_read_selection() {
    let scene = targets8(false);
    routes(&[ALL[7], ALL[0]]);
    expect(0);
    assert_eq!(query(0xc01), ALL[7]);
    assert_eq!(query(0xc02), ALL[0]);
    scene.paint("diagonal", 3);
    current(|c| {
        assert_eq!(c.frames.all_slots(), 255);
        assert_eq!(c.frames.draw_slots(), 3);
        assert_eq!(written_slots(c), 1);
        Ok(())
    });
}
