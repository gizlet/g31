//! Sampler class, register conversion and host reflection must agree.
//! Interpret real, linked FS clauses. Do not derive expected colors from
//! the hardware format encoding or the attribute conversion model.
use super::*;
use g31_bifrost::texel::Class;

const VERSIONS: [&str; 3] = ["140", "330 core", "320 es"];

fn source(version: &str, class: Class, body: &str) -> String {
    let es = version == "320 es";
    let default = if es {
        "precision highp float;precision highp int;"
    } else {
        ""
    };
    let precision = if es { "highp " } else { "" };
    let kind = match class {
        Class::Float => "samplerBuffer",
        Class::Sint => "isamplerBuffer",
        Class::Uint => "usamplerBuffer",
    };
    format!(
        "#version {version}\n{default}uniform {precision}{kind} t;
        layout(std140) uniform Select {{int pick;}};
        out vec4 c;void main(){{{body}}}"
    )
}
fn parse(version: &str, fs: &str) -> bool {
    if version == "140" {
        compile_compat_fragment(fs).is_ok()
    } else {
        compile_sampled_fragment(fs).is_ok()
    }
}
fn shader(version: &str, src: &str) -> Program {
    let vs = format!(
        "#version {version}\nin vec2 position;void main(){{gl_Position=vec4(position,0.0,1.0);}}"
    );
    let (v, f) = if version == "140" {
        (compile_compat_vertex(&vs), compile_compat_fragment(src))
    } else {
        (
            compile_shader(Stage::Vertex, &vs),
            compile_sampled_fragment(src),
        )
    };
    link(&v.unwrap(), &f.unwrap()).unwrap()
}

fn view(format: Format, size: usize) -> Prepared {
    View {
        gpu: BO,
        bytes: 4096,
        offset: 64,
        size: size as u64,
        format,
    }
    .prepare(TABLE)
    .unwrap()
}

#[test]
fn signed_and_unsigned_views_preserve_numeric_values_and_distinguish_high_bits() {
    use Format::*;
    for version in VERSIONS {
        for (class, token, formats) in [
            (
                Class::Sint,
                0x8dd0,
                [
                    R8Sint, Rg8Sint, Rgba8Sint, R16Sint, Rg16Sint, Rgba16Sint, R32Sint, Rg32Sint,
                    Rgba32Sint, Rgb32Sint,
                ],
            ),
            (
                Class::Uint,
                0x8dd8,
                [
                    R8Uint, Rg8Uint, Rgba8Uint, R16Uint, Rg16Uint, Rgba16Uint, R32Uint, Rg32Uint,
                    Rgba32Uint, Rgb32Uint,
                ],
            ),
        ] {
            let p = shader(
                version,
                &source(version, class, "c=vec4(texelFetch(t,pick));"),
            );
            assert_eq!(p.buffer_sampler_type(), Some(token));
            assert_eq!(p.buffer_sampler_class(), Some(class));
            assert_eq!(p.sampler(), Some("t"));
            assert_eq!(p.uniform_words(), 1);
            let raster = p.polygon().unwrap().raster();
            assert_eq!(raster.buffer_sampler_type(), Some(token));
            for (k, format) in formats.into_iter().enumerate() {
                if k == 9 && version != "320 es" {
                    continue;
                }
                let width = if k < 3 {
                    1
                } else if k < 6 {
                    2
                } else {
                    4
                };
                let channels = [1usize, 2, 4, 1, 2, 4, 1, 2, 4, 3][k];
                let stride = channels * width;
                let mut data = [0x5au8; 128];
                let prepared = view(format, 3 * stride + stride - 1);
                assert_eq!(prepared.texels(), 3);
                for words in [
                    [0x8000_0000u32, 0x7fff_ffff, u32::MAX, 0],
                    [0xfeff_ffff, 0x0100_0001, 0x7f80_0001, 0x8000_0001],
                    [0x0000_8080, 0x0000_7f7f, 0x0000_ffff, 42],
                ] {
                    let mut rgba = [0., 0., 0., 1.];
                    for (lane, &bits) in words[..channels].iter().enumerate() {
                        let a = 64 + stride * 2 + lane * width;
                        data[a..a + width].copy_from_slice(&bits.to_le_bytes()[..width]);
                        rgba[lane] = match (class, width) {
                            (Class::Sint, 1) => bits as i8 as f32,
                            (Class::Sint, 2) => bits as i16 as f32,
                            (Class::Sint, 4) => bits as i32 as f32,
                            (Class::Uint, 1) => bits as u8 as f32,
                            (Class::Uint, 2) => bits as u16 as f32,
                            (Class::Uint, 4) => bits as f32,
                            _ => unreachable!(),
                        };
                    }
                    for index in [2, 3, u32::MAX, i32::MIN as u32] {
                        let packet = draw(&p, &prepared, &[f32::from_bits(index)]);
                        let (raw, at) = run(&packet, p.code(), prepared.descriptor(), &data);
                        assert_eq!(at, 64 + if index == 2 { 2 * stride } else { 0 });
                        let expected = if index == 2 {
                            rgba.map(f32::to_bits)
                        } else {
                            [0; 4]
                        };
                        assert_eq!(raw, expected, "{version} {format:?} {index}");
                    }
                }
            }
        }
    }
}

#[test]
fn type_rules_default_precision_and_integer_locals() {
    for v in VERSIONS {
        for (s, kind, ty, wrong) in [
            (Class::Sint, "isamplerBuffer", "ivec4", "uvec4"),
            (Class::Uint, "usamplerBuffer", "uvec4", "ivec4"),
        ] {
            let explicit = source(v, s, "c=vec4(texelFetch(t,1));");
            assert!(parse(v, &explicit));
            let implicit = source(v, s, "c=texelFetch(t,1);");
            assert_eq!(parse(v, &implicit), v != "320 es");
            if v == "320 es" {
                let unqualified = explicit.replace("uniform highp ", "uniform ");
                assert!(!parse(v, &unqualified));
                let default = unqualified.replacen(
                    "uniform ",
                    &format!("precision highp {kind};uniform "),
                    1,
                );
                assert!(parse(v, &default));
                let other = if s == Class::Sint {
                    "usamplerBuffer"
                } else {
                    "isamplerBuffer"
                };
                assert!(!parse(
                    v,
                    &default.replace(&format!("highp {kind};"), &format!("highp {other};"))
                ));
                assert!(!parse(v, &source(v, s, "c=texelFetch(t,2)*vec4(0.5);")));
                assert!(!parse(v, &source(v, s, "vec4 x=texelFetch(t,1);c=x;")));
            }
            let ok = source(v, s, &format!("{ty} x=texelFetch(t,1);c=vec4(x.bgra);"));
            assert!(parse(v, &ok));
            assert!(!parse(v, &ok.replace(ty, wrong)));
            for body in [
                "c=texture(t,vec2(0.0));",
                "c=vec4(-texelFetch(t,1));",
                "c=vec4(texelFetch(t,1,0));",
                "c=vec4(texelFetch(t,1.0));",
            ] {
                assert!(!parse(v, &source(v, s, body)));
            }
        }
    }
}

#[test]
fn alias_and_swizzle_convert_before_ordinary_arithmetic() {
    for (class, format, ty, expected) in [
        (
            Class::Uint,
            Format::Rgba8Uint,
            "uvec4",
            [128., 128.5, 0.5, 33.],
        ),
        (Class::Sint, Format::Rgba8Sint, "ivec4", [0., 0.5, 0.5, 33.]),
    ] {
        for version in VERSIONS {
            let src = source(
                version,
                class,
                &format!("{ty} v=texelFetch(t,1);c=vec4(v.bgra)*scale+bias;"),
            )
            .replace(
                "out vec4 c;",
                "uniform vec4 scale; uniform vec4 bias;out vec4 c;",
            );
            let p = shader(version, &src);
            let mut data = [0; 72];
            data[68..72].copy_from_slice(&[1, 255, 254, 64]);
            let image = view(format, 8);
            let g = draw(&p, &image, &[0.5, 0.5, 0.5, 0.5, 1., 1., 0., 1.]);
            let (out, at) = run(&g, p.code(), image.descriptor(), &data);
            assert_eq!(at, 68);
            assert_eq!(out.map(f32::from_bits), expected);
        }
    }
}

#[test]
fn sampler_class_is_checked_before_a_push_and_is_preserved_without_a_load() {
    for (class, format) in [
        (Class::Float, Format::Rgba8Unorm),
        (Class::Sint, Format::Rgba8Sint),
        (Class::Uint, Format::Rgba8Uint),
    ] {
        let p = shader(
            "330 core",
            &source("330 core", class, "c=vec4(texelFetch(t,1));"),
        );
        let mut size = shader(
            "330 core",
            &source("330 core", class, "c=vec4(float(textureSize(t)));"),
        );
        assert!(size.size_only());
        assert_eq!(size.buffer_sampler_class(), Some(class));
        size.require_texel_storage();
        for f in [Format::Rgba8Unorm, Format::Rgba8Sint, Format::Rgba8Uint] {
            let image = view(f, 8);
            for prog in [&p, &size] {
                assert_eq!(
                    prog.push_for_buffer([32; 2], &[], 0, &image).is_ok(),
                    f == format
                );
            }
        }
    }
}
