//! The GL frontend selects a provoking vertex. The encoder only receives
//! that raw attribute word and the independent zero-based instance number.
use super::*;
use g31_compiler::graphics::link_with_feedback;
const INPUT: &str = "layout(location=0) in vec2 position;layout(location=1) in int first;";
const VS: &str = "flat out int coord;void main(){gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);coord=first;}";
const FS: &str = "uniform samplerBuffer src;flat in int coord;layout(location=0) out vec4 result;
void main(){result=texelFetch(src,coord);}";

fn compile(version: &str, expression: &str) -> Program {
    let high = if version == "320 es" {
        "precision highp float;precision highp int;"
    } else {
        ""
    };
    let prefix = format!("#version {version}\n{high}");
    let mut v = format!("{prefix}{INPUT}{VS}");
    v = v.replace("coord=first;", &format!("coord={expression};"));
    let mut f = format!("{prefix}{FS}");
    if version == "320 es" {
        f = f.replace("uniform samplerBuffer", "uniform highp samplerBuffer");
    }
    let (v, f) = if version == "140" {
        v = v
            .replace("layout(location=0) ", "")
            .replace("layout(location=1) ", "");
        f = f.replace("layout(location=0) ", "");
        (compile_compat_vertex(&v), compile_compat_fragment(&f))
    } else {
        (
            compile_shader(Stage::Vertex, &v),
            compile_sampled_fragment(&f),
        )
    };
    link(&v.unwrap(), &f.unwrap()).unwrap()
}

fn view() -> Prepared {
    View {
        gpu: BO,
        bytes: 64,
        offset: 0,
        size: 32,
        format: Format::Rgba8Unorm,
    }
    .prepare(TABLE)
    .unwrap()
}

fn draw_flat(
    p: &Program,
    view: &Prepared,
    first: u32,
    instance: u32,
    stride: u32,
) -> [u8; GEOMETRY_BYTES] {
    let a = Addresses {
        geometry: GEOM,
        fragment: 0x21000000,
        code: CODE,
        heap: 0x24000000,
        target: 0x26000000,
    };
    let t = Triangle {
        size: [32; 2],
        stride: 128,
        points: [[-1., -1.], [0., -1.], [-1., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let vp = p.push_for_instance([32; 2], &[], instance).unwrap();
    let fp = p
        .push_for_buffer_with_flat([32; 2], &[], 7, view, first, instance)
        .unwrap();
    assert_eq!(vp[6], instance);
    assert_eq!(fp[..2], [8, first]);
    if stride != 0 {
        assert_eq!(fp[2..], [instance, if stride <= 2 { 0 } else { stride }]);
    } else {
        assert_eq!(fp.len(), 2);
    }
    let mut job = t
        .encode_linked(
            a,
            0x809,
            Stages {
                code: p.code(),
                fragment_entry: p.fragment_entry(),
                vertex_push: &vp,
                fragment_push: &fp,
                varying: false,
            },
        )
        .unwrap()
        .geometry;
    let slot = p.texel_count_slot().unwrap();
    view.bind(&mut job, GEOM, slot).unwrap();
    view.validate(&job, GEOM, slot, view.descriptor()).unwrap();
    assert_eq!(word(&job, 524), 1);
    assert_eq!(word(&job, 1604), first);
    assert_eq!(word(&job, 1368), instance);
    job
}

#[test]
fn size_query_shares_the_count_with_a_flat_instance_coordinate() {
    let v = format!(
        "#version 330 core\n{INPUT}{}",
        VS.replace("coord=first;", "coord=first+3*gl_InstanceID;")
    );
    let f = format!(
        "#version 330 core\n{}",
        FS.replace(
            "texelFetch(src,coord)",
            "texelFetch(src,coord)+float(textureSize(src))"
        )
    );
    let p = link(
        &compile_shader(Stage::Vertex, &v).unwrap(),
        &compile_sampled_fragment(&f).unwrap(),
    )
    .unwrap();
    assert_eq!(p.texel_count_slot(), Some(0));
    assert_eq!(p.fragment_push_pairs(), 2);
    let view = view();
    let mut pixels = [0; 32];
    pixels[20..24].copy_from_slice(&[255, 0, 255, 0]);
    let job = draw_flat(&p, &view, 2, 1, 3);
    let (color, read) = run(&job, p.code(), view.descriptor(), &pixels);
    assert_eq!(read, 20);
    assert_eq!(color.map(f32::from_bits), [9., 8., 9., 8.]);
}

#[test]
fn conditional_address_comes_from_raw_fau_values_and_native_integer_adds() {
    let view = view();
    let pixels = std::array::from_fn::<_, 32, _>(|i| (i * 7 + 5) as u8);
    for version in ["140", "330 core", "320 es"] {
        for extra in [false, true] {
            let p = compile(
                version,
                if extra {
                    "first+2*gl_InstanceID"
                } else {
                    "first"
                },
            );
            assert_eq!(p.flat_integer_attribute(), Some("first"));
            assert_eq!(p.flat_integer_location(), (version != "140").then_some(1));
            assert_eq!(p.active_attribute(), Some("position"));
            assert_eq!(p.sampler(), Some("src"));
            assert_eq!(p.interpolator_count(), 0);
            assert_eq!(p.uniform_words(), 0);
            assert_eq!(p.flat_mask(), 0);
            assert!(p.polygon().is_none());
            assert!(p.push_for_buffer([32; 2], &[], 0, &view).is_err());
            assert!(
                p.push_for_buffer_with_flat([32; 2], &[], 0, &view, 1, u32::MAX)
                    .is_err()
            );
            let code = &p.code()[p.fragment_entry()..];
            let mut adds = 0;
            for op in code[..code.len() - 112].as_chunks::<16>().0 {
                let add = word(op, 8) >> 2 & 0x1ffff | (word(op, 0) & 7) << 17;
                assert!(!matches!(add, 0x3cbc4 | 0x3cbc5));
                adds += usize::from(add & !63 == 0xbc600);
            }
            assert_eq!(adds, if extra { 2 } else { 0 });
            for (first, instance) in [
                (0, 0),
                (1, 0),
                (2, 1),
                (4, 1),
                (7, 0),
                (8, 0),
                (u32::MAX, 1),
                (0x01000001, 0),
                (0x80000000, 0),
                (0xfeff_ffff, 0x0080_0001),
                (0x80000003, 0x40000000),
                (0, i32::MAX as u32),
            ] {
                let job = draw_flat(&p, &view, first, instance, if extra { 2 } else { 0 });
                let (out, access) = run(&job, p.code(), view.descriptor(), &pixels);
                let idx = if extra {
                    first.wrapping_add(instance.wrapping_mul(2))
                } else {
                    first
                };
                let expected = if idx < 8 {
                    std::array::from_fn(|lane| {
                        (f32::from(pixels[4 * idx as usize + lane]) / 255.).to_bits()
                    })
                } else {
                    [0; 4]
                };
                assert_eq!(out, expected, "{first:#x} instance={instance}");
                assert_eq!(access, if idx < 8 { idx as usize * 4 } else { 0 });
            }
        }
    }
}

#[test]
fn flat_interface_requires_a_complete_typed_assignment_and_matching_stage_pair() {
    let v = format!("#version 330 core\n{INPUT}{VS}");
    let f = format!("#version 330 core\n{FS}");
    for bad in [
        v.replace("flat out", "out"),
        v.replace("flat out", "smooth out"),
        v.replace("in int", "in uint"),
        v.replace("in int", "in ivec2"),
        v.replace("in int", "in float"),
        v.replace("location=1", "location=0"),
        v.replace("location=1", "location=16"),
        v.replace("coord=first;", ""),
        v.replace("coord=first;", "coord=first;coord=first;"),
        v.replace("coord=first;", "coord=first+3*first;"),
        v.replace("coord=first;", "coord=first+2147483648*gl_InstanceID;"),
        v.replace("coord=first;", "coord=first+gl_InstanceID*4294967295;"),
        v.replace("coord=first;", "coord=first+4294967296*gl_InstanceID;"),
        v.replace("coord=first;", "coord=first+gl_InstanceID*3u;"),
        v.replace("coord=first;", "coord=first+gl_InstanceID*-3;"),
        v.replace("coord=first;", "coord=first+gl_InstanceID+1;"),
        v.replace("coord=first;", "coord=first*gl_InstanceID;"),
        v.replace("coord=first;", "coord=first+2*gl_InstanceIndex;"),
        v.replace("coord=first;", "coord=position;"),
        v.replace("coord=first;", "coord=first;gl_PointSize=1.0;"),
        v.replace("coord=first;", "coord=first;gl_ClipDistance[0]=1.0;"),
        v.replace("coord=first;", "float first=0.0;coord=first;"),
    ] {
        assert!(compile_shader(Stage::Vertex, &bad).is_err(), "{bad}");
    }
    for bad in [
        f.replace("flat in", "in"),
        f.replace("flat in", "smooth in"),
        f.replace("in int", "in uint"),
        f.replace("coord);", "coord+1);"),
        f.replace("coord);", "0);"),
        f.replace("src,coord", "src,missing"),
    ] {
        assert!(compile_sampled_fragment(&bad).is_err(), "{bad}");
    }
    let vertex = compile_shader(Stage::Vertex, &v).unwrap();
    let fragment = compile_sampled_fragment(&f).unwrap();
    let renamed = f.replace("coord", "other");
    let other = compile_sampled_fragment(&renamed).unwrap();
    assert!(link(&vertex, &other).is_err());
    assert!(
        link_with_feedback(&vertex, Some(&fragment), 0, &[], 1, &["gl_Position"], true).is_err()
    );
    assert!(link_with_feedback(&vertex, None, 0, &[], 1, &["coord"], true).is_err());
    let plain = compile_shader(
        Stage::Vertex,
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    assert!(link(&plain, &fragment).is_err());
    let p = pair("330 core", "0");
    assert!(p.flat_integer_attribute().is_none());
    assert!(
        p.push_for_buffer_with_flat([32; 2], &[], 0, &view(), 0, 0)
            .is_err()
    );
}

#[test]
fn signed_strides_in_both_orders_use_bounded_integer_machine_code() {
    let view = view();
    let pixels = std::array::from_fn::<_, 32, _>(|i| i as u8 + 1);
    for version in ["140", "330 core", "320 es"] {
        for k in [0u32, 1, 2, 3, 5, 65537, 0x7fff_ffff] {
            let p = compile(version, &format!("first+{k}*gl_InstanceID"));
            let reverse = compile(version, &format!("first+gl_InstanceID*{k}"));
            assert_eq!(p.code(), reverse.code());
            if k == 1 {
                assert_eq!(p.code(), compile(version, "first+gl_InstanceID").code());
            }
            if k == 0 {
                assert_eq!(p.code(), compile(version, "first").code());
            }
            let code = &p.code()[p.fragment_entry()..];
            let mut counts = (0, 0);
            for op in code[..code.len() - 112].as_chunks::<16>().0 {
                let fma = word(op, 4) >> 11 | (word(op, 8) & 3) << 21;
                let add = word(op, 8) >> 2 & 0x1ffff | (word(op, 0) & 7) << 17;
                counts.0 += usize::from(fma & !63 == 0x73c0c0);
                counts.1 += usize::from(add & !63 == 0xbc600);
            }
            assert_eq!(
                counts,
                (
                    usize::from(k > 2),
                    usize::from(k != 0) + usize::from(k == 2)
                )
            );
            assert!(code.len() <= 336);
            for instance in [0, 1, 2, 0x0080_0001, 0x7fff_ffff] {
                let product = k.wrapping_mul(instance);
                for first in [0, 1, 5, 0xffff_ffff, 3u32.wrapping_sub(product)] {
                    let job = draw_flat(&p, &view, first, instance, k);
                    let (out, access) = run(&job, p.code(), view.descriptor(), &pixels);
                    let index = first.wrapping_add(product);
                    let expected = if index < 8 {
                        std::array::from_fn(|lane| {
                            (f32::from(pixels[4 * index as usize + lane]) / 255.).to_bits()
                        })
                    } else {
                        [0; 4]
                    };
                    assert_eq!(out, expected, "k={k} first={first} instance={instance}");
                    assert_eq!(access, if index < 8 { index as usize * 4 } else { 0 });
                }
            }
        }
    }
}
