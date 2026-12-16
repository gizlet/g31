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
                "c=vec4(texelFetch(t,1)&1.0);",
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

#[test]
fn rgba_bytes_come_from_exact_uint_texels_before_conversion() {
    const EXPR: &str =
        "uint u=texelFetch(t,pick).r;c=vec4(uvec4(u,u>>8u,u>>16u,u>>24u)&uvec4(255u))*scale;";
    let image = view(Format::R32Uint, 16);
    let mut data = [0xd3; 80];
    let mut seed = 0x3f80_0001u32;
    for version in VERSIONS {
        let src = source(version, Class::Uint, EXPR)
            .replace("out vec4 c;", "uniform float scale;out vec4 c;");
        for candidate in [
            src.clone(),
            src.replace("&uvec4(255u)", "&255u").replace(">>8u", ">>8"),
            src.replace("uint u=", "uint v=")
                .replace(";c=", ";uint u=(v^3735928559u)^3735928559u;c="),
        ] {
            let program = shader(version, &candidate);
            assert_eq!(program.uniform_words(), 2);
            for (i, word) in [
                0,
                1,
                0x7fff_ffff,
                0x8000_0000,
                0x7f80_0001,
                0x0100_0001,
                0xffff_ffff,
                0x89ab_cdef,
            ]
            .into_iter()
            .chain((0..64).map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed
            }))
            .enumerate()
            {
                let index = 1 + i % 2;
                let start = 64 + 4 * index;
                data[start..start + 4].copy_from_slice(&word.to_le_bytes());
                let packet = draw(&program, &image, &[1. / 255., f32::from_bits(index as u32)]);
                let (out, read) = run(&packet, program.code(), image.descriptor(), &data);
                assert_eq!(read, start);
                assert_eq!(
                    out,
                    word.to_le_bytes()
                        .map(|b| (f32::from(b) * (1. / 255.)).to_bits())
                );
            }
        }
    }
}

#[test]
fn signed_cancellation_keeps_the_low_bits_of_large_components() {
    let image = view(Format::R32Sint, 4);
    let mut data = [0u8; 68];
    for version in VERSIONS {
        for body in [
            "int s=texelFetch(t,pick).r;c=vec4(float((s+1073741824)*3-7))*scale;",
            "int s=texelFetch(t,pick).r;c=vec4(float((s+1073741824)*3+(-7)))*scale;",
            "int s=texelFetch(t,pick).r;int k=s+1073741824;int n=3*k;c=vec4(n-7)*scale;",
        ] {
            let program = shader(
                version,
                &source(version, Class::Sint, body)
                    .replace("out vec4 c;", "uniform float scale;out vec4 c;"),
            );
            for n in 3..=87i32 {
                let x = n - 1_073_741_824;
                data[64..].copy_from_slice(&x.to_le_bytes());
                let packet = draw(&program, &image, &[1. / 255., 0.]);
                let (out, at) = run(&packet, program.code(), image.descriptor(), &data);
                assert_eq!(at, 64);
                assert_eq!(out, [((n * 3 - 7) as f32 * (1. / 255.)).to_bits(); 4]);
            }
        }
    }
}

#[test]
fn bitwise_precedence_shift_limits_and_signedness() {
    for version in VERSIONS {
        let image = view(Format::R32Uint, 4);
        let mut data = [0; 68];
        let u = 0xa100_0123u32;
        data[64..].copy_from_slice(&u.to_le_bytes());
        let valid = source(
            version,
            Class::Uint,
            "uint u=texelFetch(t,0).r;c=vec4(uvec4(u>>31u,u<<31>>31,u>>3+5&255u^4u|8u,u>>24u));",
        );
        let p = shader(version, &valid);
        let g = draw(&p, &image, &[]);
        let (out, _) = run(&g, p.code(), image.descriptor(), &data);
        let expected = [u >> 31, u & 1, (((u >> 8) & 255) ^ 4) | 8, u >> 24];
        assert_eq!(out, expected.map(|x| (x as f32).to_bits()));
        for rhs in [
            "u>>32",
            "u<<33u",
            "u>>u",
            "u&255",
            "u+1",
            "u*1.0&1u",
            "u|vec2(1.0)",
            "u>>uvec2(1u)",
            "u^true",
            "u>>-1",
            "u&&u",
        ] {
            let bad = source(
                version,
                Class::Uint,
                &format!("uint u=texelFetch(t,0).r;c=vec4({rhs});"),
            );
            assert!(!parse(version, &bad), "{version} {rhs}");
        }
    }
}

#[test]
fn right_shifts_use_the_left_expression_type_including_reinterpreted_words() {
    let image = view(Format::R32Sint, 4);
    let mut data = [0; 68];
    for v in VERSIONS {
        let p = shader(
            v,
            &source(
                v,
                Class::Sint,
                "int x=texelFetch(t,0).r;c=vec4(x>>31u,uint(x)>>31,-(x>>16),x>>8);",
            ),
        );
        let g = draw(&p, &image, &[]);
        for bits in [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xf100_807f] {
            data[64..].copy_from_slice(&bits.to_le_bytes());
            let (out, at) = run(&g, p.code(), image.descriptor(), &data);
            let x = bits as i32;
            assert_eq!(at, 64);
            assert_eq!(
                out.map(f32::from_bits),
                [
                    (x >> 31) as f32,
                    (bits >> 31) as f32,
                    -(x >> 16) as f32,
                    (x >> 8) as f32
                ]
            );
        }
    }
}
