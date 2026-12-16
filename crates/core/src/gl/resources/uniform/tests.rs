use super::super::tests::{bound, program, values};
use super::*;
use std::ptr::null_mut;

fn linked() -> u32 {
    let block = "layout(std140,binding=3) uniform Paint { layout(row_major) mat2x3 basis; vec4 rgba[2]; bool enabled; uint n; } paint[2];";
    let v = format!(
        "#version 320 es\nprecision highp float;precision highp int;{block} in vec2 pos;void main(){{gl_Position=vec4(pos*paint[0].basis[1][2],0.,1.);}}"
    );
    let f = format!(
        "#version 320 es\nprecision highp float;precision highp int;{block} uniform float gain;layout(location=0) out vec4 result;void main(){{result=paint[1].rgba[1]*gain;}}"
    );
    program(&[
        (ShaderKind::Graphics(Stage::Vertex), &v),
        (ShaderKind::Graphics(Stage::Fragment), &f),
    ])
}

fn error() -> u32 {
    // SAFETY: exact prototype of the resident GL error function.
    unsafe {
        let p = ((*crate::gl::table()).get_proc)(c"glGetError".as_ptr());
        assert!(!p.is_null());
        std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(p)()
    }
}

#[test]
fn interface_indices_and_member_layouts_are_distinct_from_locations() {
    bound(|| {
        let p = linked();
        let mut got = -1;
        // SAFETY: names are terminated and queries write to checked arrays.
        unsafe {
            interface_iv(p, UNIFORM_BLOCK, 0x92f5, &mut got);
            assert_eq!(got, 2);
            interface_iv(p, UNIFORM_BLOCK, 0x92f7, &mut got);
            assert_eq!(got, 4);
            interface_iv(p, UNIFORM, 0x92f5, &mut got);
            assert_eq!(got, 5);
            assert_eq!(get_block(p, c"Paint[0]".as_ptr()), 0);
            assert_eq!(get_block(p, c"Paint[1]".as_ptr()), 1);
            assert_eq!(get_block(p, c"paint".as_ptr()), u32::MAX);
            assert_eq!(resource_location(p, UNIFORM, c"gain".as_ptr()), 0);
            assert_eq!(resource_location(p, UNIFORM, c"Paint.rgba[1]".as_ptr()), -1);
            let names = [
                c"gain",
                c"Paint.basis",
                c"Paint.rgba",
                c"Paint.enabled",
                c"Paint.n",
                c"Paint.rgba[0]",
                c"Paint.rgba[1]",
                c"Paint.rgba[2]",
                c"paint.rgba",
                c"Paint[0].basis",
                c"Paint.rgba[-1]",
            ]
            .map(|s| s.as_ptr());
            for name in [c"Paint.rgba[1]", c"Paint.rgba[00]", c"Paint.rgba[+0]"] {
                assert_eq!(resource_index(p, UNIFORM, name.as_ptr()), u32::MAX);
            }
            let mut ids = [99; 12];
            get_indices(p, 11, names.as_ptr(), ids.as_mut_ptr());
            assert_eq!(
                ids,
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                    2,
                    u32::MAX,
                    u32::MAX,
                    u32::MAX,
                    u32::MAX,
                    u32::MAX,
                    99
                ]
            );
            assert_eq!(
                values(
                    p,
                    UNIFORM,
                    1,
                    [
                        0x92fa, 0x92fb, 0x92fc, 0x92fd, 0x92fe, 0x92ff, 0x9300, 0x9306, 0x930a,
                        0x930e
                    ]
                ),
                [0x8b65, 1, 0, 0, 0, 16, 1, 1, 0, -1]
            );
            assert_eq!(
                values(
                    p,
                    UNIFORM,
                    2,
                    [
                        0x92fa, 0x92fb, 0x92fc, 0x92fd, 0x92fe, 0x92ff, 0x9300, 0x9306, 0x930a,
                        0x930e
                    ]
                ),
                [0x8b52, 2, 48, 0, 16, 0, 0, 0, 1, -1]
            );
            assert_eq!(
                values(p, UNIFORM, 3, [0x92fa, 0x92fc, 0x9306, 0x930a]),
                [0x8b56, 80, 0, 0]
            );
            assert_eq!(values(p, UNIFORM, 4, [0x92fa, 0x92fc]), [0x1405, 84]);
            assert_eq!(
                values(
                    p,
                    UNIFORM_BLOCK,
                    0,
                    [0x9302, 0x9303, 0x9304, 0x9306, 0x930a]
                ),
                [3, 96, 4, 1, 0]
            );
            assert_eq!(
                values(
                    p,
                    UNIFORM_BLOCK,
                    1,
                    [0x9302, 0x9303, 0x9304, 0x9306, 0x930a]
                ),
                [4, 96, 4, 0, 1]
            );
            let properties = [0x9303, 0x9305, 0x9302];
            for n in 0..=7 {
                let mut out = [-99; 8];
                let mut len = -1;
                resource_iv(
                    p,
                    UNIFORM_BLOCK,
                    1,
                    3,
                    properties.as_ptr(),
                    n,
                    &mut len,
                    out.as_mut_ptr(),
                );
                let k = (n as usize).min(6);
                assert_eq!(len, k as i32);
                assert_eq!(&out[..k], &[96, 1, 2, 3, 4, 4][..k]);
                assert!(out[k..].iter().all(|&v| v == -99));
            }
            assert_eq!(error(), 0);
        }
    })
}

#[test]
fn default_uniforms_and_sampler_keep_their_locations_before_the_block_members() {
    bound(|| {
        let p = program(&[
            (
                ShaderKind::Graphics(Stage::Vertex),
                "#version 320 es\nprecision highp float;layout(std140) uniform Shift {vec2 v;} scene;uniform float bias;in vec2 pos;in vec2 uv;out vec2 tex;void main(){tex=uv;gl_Position=vec4(pos*scene.v+bias,0.,1.);}",
            ),
            (
                ShaderKind::Graphics(Stage::Fragment),
                "#version 320 es\nprecision highp float;uniform highp sampler2D img;in vec2 tex;layout(location=0)out vec4 color;void main(){color=texture(img,tex);}",
            ),
        ]);
        let names = [c"bias", c"img", c"Shift.v"].map(|s| s.as_ptr());
        let mut ids = [u32::MAX; 3];
        let mut active = [-1; 3];
        // SAFETY: each pointer has storage for all named outputs.
        unsafe {
            get_indices(p, 3, names.as_ptr(), ids.as_mut_ptr());
            block_values(p, 0, 0x8a43, active.as_mut_ptr());
        }
        assert_eq!(ids, [0, 1, 2]);
        assert_eq!(active, [2, -1, -1]);
        assert_eq!(
            values(p, UNIFORM, 0, [0x92fa, 0x92fd, 0x930e]),
            [0x1406, -1, 0]
        );
        assert_eq!(
            values(p, UNIFORM, 1, [0x92fa, 0x92fd, 0x930e]),
            [0x8b5e, -1, 1]
        );
        assert_eq!(
            values(p, UNIFORM, 2, [0x92fa, 0x92fd, 0x930e]),
            [0x8b50, 0, -1]
        );
        current(|c| {
            c.use_program(p)?;
            c.uniform(0, &[1.25])?;
            c.sampler(1, 5)?;
            assert_eq!(c.uniform(2, &[0., 1.]), Err(INVALID_OPERATION));
            assert_eq!(c.sampler(2, 1), Err(INVALID_OPERATION));
            Ok(())
        });
        assert_eq!(error(), 0);
    })
}

#[test]
fn rejected_queries_are_atomic_and_a_binding_change_does_not_change_layout() {
    bound(|| {
        let p = linked();
        let mut out = [-7; 5];
        let mut len = -23;
        // SAFETY: all inputs and output arrays stay live during each call.
        unsafe {
            let names = [c"gain".as_ptr(), std::ptr::null()];
            let mut ids = [99u32; 2];
            get_indices(p, 2, names.as_ptr(), ids.as_mut_ptr());
            assert_eq!((error(), ids), (INVALID_VALUE, [99, 99]));
            get_values(p, 2, [1, 999].as_ptr(), 0x8a3b, out.as_mut_ptr());
            assert_eq!((error(), out), (INVALID_VALUE, [-7; 5]));
            get_values(p, 1, [1].as_ptr(), 0xdead, out.as_mut_ptr());
            assert_eq!((error(), out), (INVALID_ENUM, [-7; 5]));
            resource_iv(
                p,
                UNIFORM_BLOCK,
                0,
                2,
                [0x9305, 0x930e].as_ptr(),
                1,
                &mut len,
                out.as_mut_ptr(),
            );
            assert_eq!((error(), len, out), (INVALID_OPERATION, -23, [-7; 5]));
            let mut text = [37u8; 7];
            get_name::<true>(p, 1, 5, &mut len, text.as_mut_ptr().cast());
            assert_eq!(&text, b"Pain\0%%");
            assert_eq!(len, 4);
            get_name::<true>(p, 1, 0, &mut len, null_mut());
            assert_eq!((error(), len), (0, 0));
            for key in [0x8a45, 0x84f0, 0x84f1, 0x90ec] {
                block_values(p, 1, key, out.as_mut_ptr());
                assert_eq!((error(), out), (INVALID_ENUM, [-7; 5]));
            }
            assert_eq!(
                values(p, UNIFORM_BLOCK, 1, [0x9307, 0x9308, 0x9309, 0x930b]),
                [0; 4]
            );
            block_values(p, 1, 0x8a43, out.as_mut_ptr());
            assert_eq!(out, [1, 2, 3, 4, -7]);
            assign(p, 1, 11);
            assign(p, 2, 1);
            assert_eq!(error(), INVALID_VALUE);
            assign(p, 1, 72);
            assert_eq!(error(), INVALID_VALUE);
            assert_eq!(
                values(p, UNIFORM_BLOCK, 1, [0x9302, 0x9303, 0x9304]),
                [11, 96, 4]
            );
            assert_eq!(values(p, UNIFORM_BLOCK, 0, [0x9302]), [3]);
            assert_eq!(error(), 0);
        }
    })
}
