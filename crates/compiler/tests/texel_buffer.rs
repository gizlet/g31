//! Disassemble a real v7 FS job. Read its attribute tables and staged
//! index without access to the caller's intended coordinate or format.
use g31_bifrost::texel::{Format, Prepared, View};
use g31_bifrost::triangle::{Addresses, GEOMETRY_BYTES, Stages, Triangle};
use g31_compiler::graphics::{
    Program, Stage, compile_compat_fragment, compile_compat_vertex, compile_sampled_fragment,
    compile_shader, link,
};
const BO: u64 = 0x10000000;
const TABLE: u64 = 0x14000000;
const GEOM: u64 = 0x20000000;
const CODE: u64 = 0x22000000;

fn pair(version: &str, index: &str) -> Program {
    let es = version.ends_with(" es");
    let precision = if es {
        "precision highp float;precision highp int;"
    } else {
        ""
    };
    let highp = if es { "highp" } else { "" };
    let vs = format!("#version {version}\nin vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}");
    let fs = format!(
        "#version {version}\n{precision}
        layout(std140) uniform Q {{int pick;}};uniform {highp} samplerBuffer tex;
        out vec4 color;void main(){{color=texelFetch(tex,{index});}}"
    );
    let (v, f) = if version == "140" {
        (compile_compat_vertex(&vs), compile_compat_fragment(&fs))
    } else {
        (
            compile_shader(Stage::Vertex, &vs),
            compile_sampled_fragment(&fs),
        )
    };
    link(&v.unwrap(), &f.unwrap()).unwrap()
}
fn draw(p: &Program, view: &Prepared, values: &[f32]) -> [u8; GEOMETRY_BYTES] {
    let fp = p.push_for_buffer([32; 2], values, 0, view).unwrap();
    let mut job = encode(p, values, &fp);
    let slot = p.texel_count_slot().unwrap();
    view.bind(&mut job, GEOM, slot).unwrap();
    view.validate(&job, GEOM, slot, view.descriptor()).unwrap();
    job
}

fn encode(p: &Program, values: &[f32], fp: &[u32]) -> [u8; GEOMETRY_BYTES] {
    let a = Addresses {
        geometry: GEOM,
        fragment: 0x21000000,
        code: CODE,
        heap: 0x24000000,
        target: 0x26000000,
    };
    let t = Triangle {
        size: [32, 32],
        stride: 128,
        points: [[-1., -1.], [1., -1.], [0., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    assert!(p.push(Stage::Fragment, [32; 2], values).is_err());
    let vp = p.push(Stage::Vertex, [32; 2], values).unwrap();
    let job = t
        .encode_linked(
            a,
            0x809,
            Stages {
                code: p.code(),
                fragment_entry: p.fragment_entry(),
                vertex_push: &vp,
                fragment_push: fp,
                varying: false,
            },
        )
        .unwrap()
        .geometry;
    assert_eq!(fp.len() as u32, 2 * p.fragment_push_pairs());
    assert_eq!((word(&job, 560) >> 15) & 127, p.fragment_push_pairs());
    job
}

#[path = "texel_buffer/decode.rs"]
mod decode;
#[path = "texel_buffer/flat.rs"]
mod flat;
#[path = "texel_buffer/size.rs"]
mod size;
use decode::word;
fn run(job: &[u8], code: &[u8], table: &[u8], memory: &[u8]) -> ([u32; 4], usize) {
    decode::Memory {
        geometry: GEOM,
        shader: (CODE, code),
        descriptor: (TABLE, table),
        data: (BO, memory),
    }
    .run(job)
}
#[derive(Clone, Copy)]
enum Encoding {
    Unorm8,
    Unorm16,
    Half,
    Float,
}

impl Encoding {
    fn write(self, src: &mut [u8], lane: usize) -> u32 {
        let (bits, expected) = match self {
            Self::Unorm8 => {
                let raw = [0, 1, 127, 255][lane];
                (raw, ((raw as f64 / 255.) as f32).to_bits())
            }
            Self::Unorm16 => {
                let raw = [0, 1, 0x8123, 65535][lane];
                (raw, ((raw as f64 / 65535.) as f32).to_bits())
            }
            Self::Half => [
                (0x8000, (-0.0f32).to_bits()),
                (1, 0x33800000),
                (0xb900, (-0.625f32).to_bits()),
                (0x7bff, 65504f32.to_bits()),
            ][lane],
            Self::Float => {
                let raw = [0x3f400000, 0x80000000, 0x7fc98765, 0xff800000][lane];
                (raw, raw)
            }
        };
        src.copy_from_slice(&u32::to_le_bytes(bits)[..src.len()]);
        expected
    }
}

#[test]
fn every_supported_float_result_format_uses_the_same_binary_per_profile() {
    use Encoding::*;
    let mut executions = 0;
    for version in ["140", "330 core", "320 es"] {
        let p = pair(version, "pick");
        assert_eq!(p.sampler(), Some("tex"));
        assert!(p.buffer_sampler());
        assert_eq!(p.blocks().words.len(), 1);
        assert_eq!(p.uniform_words(), 1);
        let copy = p.code().to_vec();
        for (format, components, encoding) in [
            (Format::R8Unorm, 1, Unorm8),
            (Format::Rg8Unorm, 2, Unorm8),
            (Format::Rgba8Unorm, 4, Unorm8),
            (Format::R16Unorm, 1, Unorm16),
            (Format::Rg16Unorm, 2, Unorm16),
            (Format::Rgba16Unorm, 4, Unorm16),
            (Format::R16Float, 1, Half),
            (Format::Rg16Float, 2, Half),
            (Format::Rgba16Float, 4, Half),
            (Format::R32Float, 1, Float),
            (Format::Rg32Float, 2, Float),
            (Format::Rgb32Float, 3, Float),
            (Format::Rgba32Float, 4, Float),
        ] {
            let es = version == "320 es";
            if es && matches!(encoding, Unorm16) || !es && components == 3 {
                continue;
            }
            let width = match encoding {
                Unorm8 => 1,
                Unorm16 | Half => 2,
                Float => 4,
            };
            let stride = width * components;
            let mut pixels = [0xa5; 256];
            let view = View {
                gpu: BO,
                bytes: 256,
                offset: 64,
                size: (4 * stride + stride - 1) as u64,
                format,
            }
            .prepare(TABLE)
            .unwrap();
            assert_eq!(view.texels(), 4);
            assert_eq!(view.data(), (BO + 64, (stride * 4) as u32));
            assert_eq!(format.stride() as usize, stride);
            assert_eq!(word(view.descriptor(), 8) as usize, stride);
            let mut colors = [[0, 0, 0, 1f32.to_bits()]; 4];
            for (i, color) in colors.iter_mut().enumerate() {
                let at = 64 + i * stride;
                for (lane, dst) in pixels[at..at + stride].chunks_exact_mut(width).enumerate() {
                    color[lane] = encoding.write(dst, (i + lane) % 4);
                }
            }
            for i in [0, 1, 2, 3, 4, 5, 0x7fffffff, 0x80000000, u32::MAX] {
                let job = draw(&p, &view, &[f32::from_bits(i)]);
                let (out, read) = run(&job, p.code(), view.descriptor(), &pixels);
                executions += 1;
                assert_eq!(out, colors.get(i as usize).copied().unwrap_or([0; 4]));
                assert_eq!(read, 64 + if i < 4 { i as usize * stride } else { 0 });
                assert_eq!(p.code(), copy);
            }
        }
    }
    assert_eq!(executions, (12 + 12 + 10) * 9);
}

#[test]
fn signed_literals_count_clamp_and_last_complete_texel() {
    let mut data = vec![0xa5; 65537];
    data[65535] = 51;
    let view = View {
        gpu: BO,
        bytes: 65537,
        offset: 0,
        size: 65537,
        format: Format::R8Unorm,
    }
    .prepare(TABLE)
    .unwrap();
    assert_eq!(view.texels(), 65536);
    for index in ["0", "65535", "65536", "-1", "2147483647", "-2147483648"] {
        let p = pair("330 core", index);
        assert_eq!(p.uniform_words(), 0);
        let job = draw(&p, &view, &[]);
        let (out, at) = run(&job, p.code(), view.descriptor(), &data);
        let (read, red, a) = match index {
            "0" => (0, 165. / 255., 1.),
            "65535" => (65535, 51. / 255., 1.),
            _ => (0, 0., 0.),
        };
        assert_eq!(at, read);
        assert_eq!(out, [red, 0., 0., a].map(f32::to_bits));
    }
}

#[test]
fn descriptor_bounds_alignment_terminator_and_fau_count_are_independent() {
    let valid = View {
        gpu: BO,
        bytes: 128,
        offset: 64,
        size: 64,
        format: Format::Rgba32Float,
    };
    for invalid in [
        View { gpu: 0, ..valid },
        View {
            gpu: BO + 1,
            ..valid
        },
        View { offset: 4, ..valid },
        View {
            offset: u64::MAX,
            ..valid
        },
        View {
            bytes: u64::MAX,
            ..valid
        },
        View { size: 65, ..valid },
        View { size: 0, ..valid },
        View { size: 15, ..valid },
        View {
            size: u64::MAX,
            ..valid
        },
    ] {
        assert!(invalid.prepare(TABLE).is_err());
    }
    for invalid in [0, BO, BO + 64, TABLE + 8, (1u64 << 32) - 32] {
        assert!(valid.prepare(invalid).is_err());
    }
    let p = pair("330 core", "pick");
    let view = valid.prepare(TABLE).unwrap();
    let slot = p.texel_count_slot().unwrap();
    let mut job = draw(&p, &view, &[f32::from_bits(2)]);
    let old = job;
    assert!(view.bind(&mut job, GEOM, slot).is_err());
    assert_eq!(old, job);
    assert!(
        view.validate(&job, GEOM, slot ^ 1, view.descriptor())
            .is_err()
    );
    assert!(view.validate(&job, GEOM, 255, view.descriptor()).is_err());
    assert!(
        view.validate(&job, GEOM + 64, slot, view.descriptor())
            .is_err()
    );
    assert!(
        view.validate(&job, GEOM, slot, &view.descriptor()[..39])
            .is_err()
    );
    for i in 0..40 {
        let mut corrupt = *view.descriptor();
        corrupt[i] ^= 1;
        assert!(view.validate(&job, GEOM, slot, &corrupt).is_err());
    }
    for at in [352, 360, 368, 384, 392, 520, 524, 1600 + 4 * slot as usize] {
        let mut corrupt = job;
        corrupt[at] ^= 1;
        assert!(
            view.validate(&corrupt, GEOM, slot, view.descriptor())
                .is_err()
        );
    }
    let smaller = View { size: 48, ..valid }.prepare(TABLE).unwrap();
    assert!(
        smaller
            .validate(&job, GEOM, slot, smaller.descriptor())
            .is_err()
    );
}

#[test]
fn explicit_scalar_ubo_selector_coexists_with_regular_uniform_and_component_swizzle() {
    let vs = compile_shader(
        Stage::Vertex,
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 330 core
       layout(std140) uniform Read {ivec2 choose;} lookup;
       uniform samplerBuffer tex;uniform vec4 bias;
       out vec4 c;void main(){c=texelFetch(tex,lookup.choose.y).bgra+bias;}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.uniforms().len(), 1);
    assert_eq!(p.blocks().words[0].offset, 4);
    let view = View {
        gpu: BO,
        bytes: 256,
        offset: 64,
        size: 16,
        format: Format::Rgba8Unorm,
    }
    .prepare(TABLE)
    .unwrap();
    let mut memory = [0xa5; 256];
    memory[68..72].copy_from_slice(&[0, 255, 255, 0]);
    let job = draw(&p, &view, &[0.125, 0.25, 0.5, 0.75, f32::from_bits(1)]);
    let (rgba, read) = run(&job, p.code(), view.descriptor(), &memory);
    assert_eq!(read, 68);
    assert_eq!(rgba.map(f32::from_bits), [1.125, 1.25, 0.5, 0.75]);
}

#[test]
fn reject_mixed_resources_and_unimplemented_coordinate_types() {
    let source = "#version 330 core\nlayout(std140) uniform Q {int pick;};
        uniform samplerBuffer t;out vec4 c;void main(){c=texelFetch(t,pick);}";
    for bad in [
        source.replace("330 core", "130"),
        source.replace("330 core", "300 es\nprecision highp float;"),
        source.replace("int pick", "uint pick"),
        source.replace("int pick", "float pick"),
        source.replace("int pick", "ivec2 pick"),
        source.replace(",pick", ",1.0"),
        source.replace(",pick", ",2147483648"),
        source.replace(",pick", ",pick,0"),
        source.replace("texelFetch", "texture"),
        source.replace("samplerBuffer", "sampler2D"),
        source.replace("samplerBuffer", "sampler2DArray"),
        source.replace("texelFetch(t,pick)", "texelFetch(t,pick)+texelFetch(t,1)"),
        source.replace("out vec4", "in vec2 uv;out vec4"),
    ] {
        assert!(compile_sampled_fragment(&bad).is_err(), "{bad}");
    }
}

#[test]
fn buffer_sampler_keywords_are_not_identifiers() {
    use g31_compiler::graphics::blocks::Declarations;
    for version in ["140", "330 core", "320 es"] {
        let header = format!("#version {version}\nprecision highp float;precision highp int;\n");
        for name in ["samplerBuffer", "isamplerBuffer", "usamplerBuffer"] {
            let sampled = format!(
                "{header}uniform highp samplerBuffer {name};out vec4 c;void main(){{c=texelFetch({name},1);}}"
            );
            assert!(compile_sampled_fragment(&sampled).is_err(), "{sampled}");
            let source = format!(
                "{header}layout(std140) uniform Q {{int {name};}};uniform highp samplerBuffer t;out vec4 c;void main(){{c=texelFetch(t,{name});}}"
            );
            assert!(compile_sampled_fragment(&source).is_err(), "{source}");
            for body in [
                format!("uniform float {name};out vec4 c;void main(){{c=vec4({name});}}"),
                format!("out vec4 c;void main(){{float {name}=0.5;c=vec4({name});}}"),
                format!("out vec4 {name};void main(){{{name}=vec4(1.0);}}"),
            ] {
                let src = format!("{header}{body}");
                assert!(compile_shader(Stage::Fragment, &src).is_err(), "{src}");
            }
            for decl in [
                format!("layout(std140) uniform {name} {{int i;}};"),
                format!("layout(std140) uniform Q {{int {name};}};"),
                format!("struct S {{int {name};}};"),
                format!("struct {name} {{int i;}};"),
            ] {
                let src = format!("{header}{decl}");
                assert!(Declarations::parse(Stage::Fragment, &src).is_err(), "{src}");
            }
            if version != "140" {
                let src = format!("{header}layout(std140) uniform Q {{int i;}} {name};");
                assert!(Declarations::parse(Stage::Fragment, &src).is_err(), "{src}");
            }
            let vs =
                format!("{header}in vec2 {name};void main(){{gl_Position=vec4({name},0.0,1.0);}}");
            assert!(compile_shader(Stage::Vertex, &vs).is_err(), "{vs}");
            let valid = format!(
                "{header}uniform highp samplerBuffer {name}0;out vec4 c;void main(){{c=texelFetch({name}0,1);}}"
            );
            compile_sampled_fragment(&valid).unwrap();
        }
    }
}

#[test]
fn compatibility_identifiers_follow_the_declared_version() {
    for version in ["110", "120", "130", "140"] {
        for name in ["samplerBuffer", "isamplerBuffer", "usamplerBuffer"] {
            let src = format!(
                "#version {version}\nuniform float {name};void main(){{gl_FragColor=vec4({name});}}"
            );
            let reserved = version == "140" || version == "130" && name == "samplerBuffer";
            assert_eq!(compile_compat_fragment(&src).is_err(), reserved, "{src}");
        }
    }
    for version in ["300 es", "310 es"] {
        for name in ["samplerBuffer", "isamplerBuffer", "usamplerBuffer"] {
            let src = format!(
                "#version {version}\nprecision highp float;uniform float {name};out vec4 c;void main(){{c=vec4({name});}}"
            );
            assert!(compile_shader(Stage::Fragment, &src).is_err(), "{src}");
        }
    }
}

#[path = "texel_buffer/integers.rs"]
mod integers;
