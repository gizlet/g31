use super::{Stage, compile_shader, link, model, model_outputs, pair};
use g31_compiler::graphics::{
    blocks::Scalar, compile_compat_fragment, compile_compat_vertex, link_with_feedback,
};

const V: &str = "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
const F: &str = "#version 330 core\nout vec4 c;
    layout(std140) uniform Scene {int selector;vec4 tint[3];} scene;
    void main(){ c=scene.tint[scene.selector]; }";

#[test]
fn probe_palette_replays_alternating_raw_indices_through_the_same_binary() {
    for version in ["330 core", "320 es", "140"] {
        let header = if version == "320 es" {
            "#version 320 es\nprecision highp float;precision highp int;\n".to_owned()
        } else {
            format!("#version {version}\n")
        };
        let location = if version == "140" {
            ""
        } else {
            "layout(location=0)"
        };
        let instance = if version == "140" { "" } else { "palette" };
        let root = if version == "140" { "" } else { "palette." };
        let vs = format!(
            "{header}{location} in vec2 position;
            void main(){{gl_Position=vec4(position,0.0,1.0);}}"
        );
        let fs = format!(
            "{header}layout(std140) uniform Palette {{vec4 tint[2];int pick;}} {instance};
            {location} out vec4 result;void main(){{result={root}tint[{root}pick];}}"
        );
        let p = if version == "140" {
            link(
                &compile_compat_vertex(&vs).unwrap(),
                &compile_compat_fragment(&fs).unwrap(),
            )
            .unwrap()
        } else {
            pair(&vs, &fs)
        };
        let info = p.blocks();
        assert_eq!(info.blocks[0].size, 48);
        assert_eq!(info.uniforms[0].array_stride, 16);
        assert_eq!(info.uniforms[1].offset, 32);
        assert_eq!(info.uniforms[1].shape.scalar, Scalar::Int);
        assert_eq!(p.uniform_words(), 9);
        assert!(p.uniforms().is_empty());
        let code = &p.code()[p.fragment_entry()..];
        let colors = [[1., 0., 0., 1.], [0., 1., 0., 1.]];
        let mut data = [f32::NAN; 12];
        data[..8].copy_from_slice(colors.as_flattened());
        for selector in [0, 1, 0, 1] {
            data[8] = f32::from_bits(selector);
            let row = info
                .words
                .iter()
                .map(|word| data[word.offset as usize / 4])
                .collect::<Vec<_>>();
            let push = p.push(Stage::Fragment, [32; 2], &row).unwrap();
            assert_eq!(
                model(code, &push, [0.; 4])[0],
                Some(colors[selector as usize])
            );
        }
    }
}

#[test]
fn two_outputs_with_identical_member_names_reload_distinct_tables_after_blend() {
    let f = "#version 330 core
        layout(std140) uniform First {vec4 v[2]; int i;} a;
        layout(std140) uniform Second {vec4 v[2]; int i;} b;
        layout(std140) uniform Dead {vec4 v[15]; int i;} unused;
        layout(location=0) out vec4 x;layout(location=3) out vec4 y;
        void main(){vec4 dead=unused.v[unused.i];x=a.v[a.i];y=b.v[b.i];}";
    let p = pair(V, f);
    assert_eq!(p.blocks().blocks.len(), 3);
    assert!(!p.blocks().blocks[2].fragment);
    assert_eq!(p.uniform_words(), 18);
    let mut a = [0.; 9];
    let mut b = [0.; 9];
    a[..4].fill(0.25);
    b[4..8].fill(0.75);
    b[8] = f32::from_bits(1);
    let inputs = p
        .blocks()
        .words
        .iter()
        .map(|w| [a, b][w.block][w.offset as usize / 4])
        .collect::<Vec<_>>();
    let push = p.push(Stage::Fragment, [16; 2], &inputs).unwrap();
    let (results, _) = model_outputs(&p.code()[p.fragment_entry()..], &push, [[f32::NAN; 4]; 3]);
    assert_eq!(results[0], Some([0.25; 4]));
    assert_eq!(results[3], Some([0.75; 4]));
}

#[test]
fn fau_capacity_is_checked_after_selected_lanes_and_shared_literals() {
    let f = "#version 330 core
        layout(std140) uniform T {uint i; vec4 values[62];};
        out vec4 c;void main(){c=vec4(values[i].z);}";
    let p = pair(V, f);
    assert_eq!(p.uniform_words(), 63);
    assert!(p.blocks().words[1..].iter().all(|w| w.offset % 16 == 8));
    for i in [0, 1, 30, 61, 62, 63, 0xffff_ffff] {
        let mut values = vec![f32::from_bits(i)];
        values.extend((0..62).map(|n| (n + 1) as f32));
        let push = p.push(Stage::Fragment, [8; 2], &values).unwrap();
        assert_eq!(push.len(), 64);
        let want = if i < 62 { (i + 1) as f32 } else { 0. };
        assert_eq!(
            model(&p.code()[p.fragment_entry()..], &push, [0.; 4])[0],
            Some([want; 4])
        );
    }
    let f = f.replace(".z);", ".z)+0.25;");
    let v = compile_shader(Stage::Vertex, V).unwrap();
    let f = compile_shader(Stage::Fragment, &f).unwrap();
    assert!(link(&v, &f).is_err());
}

#[test]
fn selector_does_not_change_code_and_selected_bits_survive_unmodified() {
    let p = pair(V, F);
    assert_eq!(p.uniform_words(), 13);
    let code = &p.code()[p.fragment_entry()..];
    let copy = code.to_vec();
    let data = [
        [(-0.0f32).to_bits(), 0x7fc12345, 0x7f800000, 1],
        [0xff800000, 0x3f800000, 0x7f800001, 0xffffffff],
        [0, 0xffc78901, 0x12345678, 0x80000001],
    ];
    assert_eq!(p.blocks().words[0].scalar, Scalar::Int);
    assert_eq!(p.blocks().words[0].offset, 0);
    for index in [
        0, 1, 2, 3, 4, 0x80000000, 0xffffffff, 0x7fc54321, 0x3f800000,
    ] {
        let values = std::iter::once(index)
            .chain(data.into_iter().flatten())
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        let push = p.push(Stage::Fragment, [32; 2], &values).unwrap();
        assert_eq!(push[0], index);
        assert_eq!(push.len(), 14);
        let bits = model(code, &push, [0.; 4])[0].unwrap().map(f32::to_bits);
        assert_eq!(bits, data.get(index as usize).copied().unwrap_or([0; 4]));
        assert_eq!(copy, &p.code()[p.fragment_entry()..]);
    }
}

#[test]
fn csel_rejects_invalid_registers_and_uses_the_exact_high_and_low_fau_lanes() {
    use g31_bifrost::{Error, isa::GraphicsOp as Op};
    let encode = |dst, index, word, first| {
        Op::SelectWord {
            dst,
            index,
            word,
            first,
        }
        .encode(Some(Op::AlphaTest))
    };
    for first in [false, true] {
        for (dst, index) in [(2, 14), (15, 3)] {
            for word in 0..64 {
                let bytes = encode(dst, index, word, first).unwrap();
                let [a, b, c, _] = std::array::from_fn(|i| {
                    u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
                });
                let fma = (b >> 11) | ((c & 3) << 21);
                assert_eq!(fma & !0xfff, 0x2e3000);
                assert_eq!((a >> 8) & 255, 0x80 + u32::from(word / 2));
                assert_eq!((a >> 16) & 63, u32::from(dst));
                assert_eq!((fma >> 6) & 7, 4 + u32::from(word & 1));
                assert_eq!((fma >> 3) & 7, 3);
                assert_eq!((fma >> 9) & 7 == 3, first);
            }
        }
        assert_eq!(encode(1, 1, 0, first), Err(Error::InvalidRegister));
        assert_eq!(encode(1, 16, 0, first), Err(Error::InvalidRegister));
        assert_eq!(encode(16, 1, 0, first), Err(Error::InvalidRegister));
        assert_eq!(encode(1, 2, 64, first), Err(Error::InvalidUniform));
    }
}

#[test]
fn clip_and_feedback_use_the_same_stable_table_when_fragment_declarations_are_reordered() {
    let vs = compile_shader(
        Stage::Vertex,
        "#version 330 core
        layout(std140) uniform Palette {vec4 tint[2];} foreground;
        layout(std140) uniform Params {int pick;} control;
        in vec2 p;out vec4 feedbackValue;
        void main(){gl_Position=vec4(p,0.0,1.0);
         gl_ClipDistance[0]=foreground.tint[control.pick].z;
         feedbackValue=foreground.tint[control.pick];}",
    )
    .unwrap();
    let fs = compile_shader(
        Stage::Fragment,
        "#version 330 core
        layout(std140) uniform Params {int pick;} choose;
        layout(std140) uniform Palette {vec4 tint[2];} fill;
        out vec4 result;void main(){result=fill.tint[choose.pick].bgra;}",
    )
    .unwrap();
    let link =
        |mask| link_with_feedback(&vs, Some(&fs), mask, &[], 1, &["feedbackValue"], true).unwrap();
    let p = link(1);
    assert_eq!(p.blocks(), link(0).blocks());
    assert_eq!(p.uniform_words(), 9);
    // A variable captured by the application only does not occupy a
    // raster slot. Also link the version that genuinely interpolates it.
    let with_varying = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 feedbackValue;out vec4 result;
        void main(){result=feedbackValue;}",
    )
    .unwrap();
    let interpolated = super::link_with_clip_distances(&vs, &with_varying, 1).unwrap();
    assert_eq!(interpolated.blocks().words, p.blocks().words);
    let table = [[0.25, 0.5, -0.125, 1.], [0.5, 0.25, 0.75, 1.]];
    for (index, &expected) in table.iter().enumerate() {
        let inputs = p
            .blocks()
            .words
            .iter()
            .map(|w| match w.block {
                0 => table.as_flattened()[w.offset as usize / 4],
                1 => f32::from_bits(index as u32),
                _ => panic!("unexpected block"),
            })
            .collect::<Vec<_>>();
        let xfb = p.feedback().unwrap();
        assert_eq!(
            model(xfb.code(), &xfb.push(&inputs).unwrap(), [0.; 4])[0],
            Some(expected)
        );
        let poly = p.polygon().unwrap();
        let capture = poly.capture().feedback().unwrap();
        let raw = model_outputs(
            capture.code(),
            &capture.push(&inputs).unwrap(),
            [[0.; 4]; 3],
        )
        .0;
        assert_eq!(capture.outputs()[1].name, "clip0");
        assert_eq!(raw[1].unwrap()[0], expected[2]);
        assert!(raw[2].is_none());
        let extra = interpolated
            .polygon()
            .unwrap()
            .capture()
            .feedback()
            .unwrap();
        let forwarded = model_outputs(extra.code(), &extra.push(&inputs).unwrap(), [[0.; 4]; 3]).0;
        assert_eq!(extra.outputs()[1].name, "feedbackValue");
        assert_eq!(extra.outputs()[2].name, "clip0");
        assert_eq!(forwarded[1], Some(expected));
        assert_eq!(forwarded[2].unwrap()[0], expected[2]);
        let r = poly.raster();
        let words = r.push(Stage::Fragment, [16; 2], &inputs).unwrap();
        let result = model(&r.code()[r.fragment_entry()..], &words, [0.; 4])[0];
        assert_eq!(
            result,
            Some([expected[2], expected[1], expected[0], expected[3]])
        );
    }
}

#[test]
fn unsigned_index_in_second_block_drives_capture_and_raster_across_profiles() {
    for version in ["140", "330 core", "300 es", "310 es", "320 es"] {
        let decl = format!(
            "#version {version}\n{} layout(std140) uniform T {{vec4 values[4];}};
            layout(std140) uniform I {{uint selector;}};",
            if version.ends_with(" es") {
                "precision highp float;precision highp int;"
            } else {
                ""
            }
        );
        let vs = format!(
            "{decl}in vec2 p;out vec4 copied;
            void main(){{vec4 v=values[selector];copied=v;gl_Position=vec4(p+v.xy,0.0,1.0);}}"
        );
        let fs = format!(
            "{decl}out vec4 color;uniform float factor;
            void main(){{color=values[selector].wzyx*factor;}}"
        );
        let v = compile_shader(Stage::Vertex, &vs).unwrap();
        let f = compile_shader(Stage::Fragment, &fs).unwrap();
        let p = link_with_feedback(&v, Some(&f), 0, &[], 1, &["copied"], true).unwrap();
        assert_eq!(p.uniforms().len(), 1);
        assert_eq!(p.uniform_words(), 18);
        assert!(p.blocks().blocks.iter().all(|b| b.vertex && b.fragment));
        assert_eq!(
            p.blocks()
                .words
                .iter()
                .filter(|w| w.scalar == Scalar::Uint)
                .count(),
            1
        );
        for index in [0, 1, 2, 3, 4, u32::MAX] {
            let mut values = vec![2.0];
            for w in &p.blocks().words {
                values.push(if w.block == 1 {
                    f32::from_bits(index)
                } else {
                    (w.offset / 4 + 1) as f32 / 16.
                });
            }
            let want: [f32; 4] = if index < 4 {
                std::array::from_fn(|lane| (index * 4 + lane as u32 + 1) as f32 / 16.)
            } else {
                [0.; 4]
            };
            let capture = p.feedback().unwrap();
            assert_eq!(
                model(capture.code(), &capture.push(&values).unwrap(), [0.; 4])[0],
                Some(want)
            );
            let (v, f) = p.code().split_at(p.fragment_entry());
            let vp = p.push(Stage::Vertex, [32; 2], &values).unwrap();
            let fp = p.push(Stage::Fragment, [32; 2], &values).unwrap();
            assert_eq!(
                model(v, &vp, [0.; 4])[0],
                Some([16. + 16. * want[0], 16. + 16. * want[1], 0.5, 1.])
            );
            assert_eq!(
                model(f, &fp, [0.; 4])[0],
                Some([2. * want[3], 2. * want[2], 2. * want[1], 2. * want[0]])
            );
            assert!(p.polygon().is_some());
        }
    }
}

#[test]
fn only_reachable_lanes_of_struct_array_are_packed() {
    let f = "#version 330 core\nstruct Material {mat2x3 m; vec4 ignored;};
        layout(std140,row_major) uniform T {Material table[5]; int id;} b;
        out vec4 c;void main(){c=b.table[b.id].m[1].xyyx;}";
    let p = pair(V, f);
    assert_eq!(p.uniform_words(), 11);
    assert_eq!(
        p.blocks()
            .words
            .iter()
            .map(|w| w.offset)
            .collect::<Vec<_>>(),
        [320, 4, 20, 68, 84, 132, 148, 196, 212, 260, 276]
    );
    let mut values = vec![f32::from_bits(4)];
    values.extend((1..=10).map(|i| i as f32));
    let push = p.push(Stage::Fragment, [32; 2], &values).unwrap();
    assert_eq!(
        model(&p.code()[p.fragment_entry()..], &push, [0.; 4])[0],
        Some([9., 10., 10., 9.])
    );
}

#[test]
fn illegal_or_unrepresentable_indices_are_diagnosed() {
    for bad in [
        F.replace("int selector", "float selector"),
        F.replace("int selector", "bool selector"),
        F.replace("int selector", "ivec2 selector"),
        F.replace("scene.selector", "scene.selector+1"),
        F.replace("scene.selector", "unknown"),
        F.replace("scene.selector", "scene.tint[0].x"),
        F.replace("tint[3]", "tint[63]"),
        F.replace("tint[3]", "tint[3][2]"),
        "#version 330 core\nlayout(std140) uniform Scene {int selector;vec4 tint[3];};
          out vec4 c;void main(){float selector=1.0;c=tint[selector];}"
            .to_owned(),
    ] {
        assert!(compile_shader(Stage::Fragment, &bad).is_err(), "{bad}");
    }
    let v = compile_shader(Stage::Vertex, V).unwrap();
    let src = F.replace("tint[3]", "tint[16]");
    let f = compile_shader(Stage::Fragment, &src).unwrap();
    assert!(link(&v, &f).is_err());
}
