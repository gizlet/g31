//! Check the packaged GLSL against an independent decoder of v7 job bytes.
use g31_bifrost::image::{Addresses, Grid, Target};
use g31_compiler::glsl::{ComputeStage, ImageStore, compile_compute_stage};
use std::collections::BTreeSet;
#[path = "../../bifrost/tests/image/decode.rs"]
mod decode;
#[path = "image/load.rs"]
mod load;
const PIXELS: u64 = 0x0500_0040;
const EDGE: u64 = 0x0600_0000;
fn build(source: &str) -> ImageStore<'_> {
    let ComputeStage::Image(m) = compile_compute_stage(source).unwrap() else {
        panic!("expected an image store")
    };
    m
}
fn application(version: u16) -> String {
    shader(version, "cs")
}
fn shader(version: u16, name: &str) -> String {
    let src = include_str!("../../egl/tests/images.c");
    let text = src
        .split_once(&format!("static const char {name}[] ="))
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0;
    let mut shader = format!("#version {version} es\n");
    for part in text.split('"').skip(1).step_by(2) {
        shader.push_str(&part.replace("\\n", "\n"));
    }
    shader
}

#[test]
fn application_keeps_the_exact_footprint_of_each_mip() {
    for version in [310, 320] {
        let source = application(version);
        let m = build(&source);
        assert_eq!(m.version, version);
        assert_eq!((m.name, m.binding, m.location), ("dst", 2, 0));
        assert_eq!(m.local_size, [4, 2, 1]);
        assert!(m.uniforms.is_empty());
        let mut counts = [0; 2];
        for (size, groups) in [
            ([6, 3], [1, 1]),
            ([13, 7], [4, 4]),
            ([13, 7], [3, 3]),
            ([3, 1], [1, 1]),
            ([6, 3], [2, 2]),
        ] {
            let grid = Grid::new(groups, [4, 2]).unwrap();
            let bytes = grid.scratch_bytes(size).unwrap();
            let target = Target {
                gpu: PIXELS,
                bytes: u64::from((size[1] - 1) * 64 + size[0] * 4),
                stride: 64,
                size,
            };
            let a = Addresses {
                job: 0x0200_0000,
                code: 0x0300_0000,
                scratch: (bytes != 0).then_some(EDGE),
            };
            let p = m.kernel.prepare(grid, target, a, &[]).unwrap();
            assert_eq!(decode::dimensions(p.job()), (groups, [4, 2]));
            assert_eq!(decode::ptr(p.job(), 320), PIXELS);
            assert_eq!(decode::ptr(p.job(), 328), a.scratch.unwrap_or(0));
            let mut seen = BTreeSet::new();
            for y in 0..groups[1] * 2 {
                for x in 0..groups[0] * 4 {
                    let (addr, color) = decode::invoke(p.job(), p.code(), x, y);
                    assert!(addr.is_multiple_of(4) && seen.insert(addr));
                    if x >= size[0] || y >= size[1] {
                        assert!((EDGE..EDGE + bytes).contains(&addr));
                        counts[1] += 1;
                    } else {
                        assert_eq!(addr, PIXELS + u64::from(y * 64 + x * 4));
                        assert_eq!(
                            color,
                            [
                                ((255 * x + 8) / 16) as u8,
                                ((255 * y + 4) / 8) as u8,
                                64,
                                255
                            ]
                        );
                        counts[0] += 1;
                    }
                }
            }
        }
        assert_eq!(counts, [192, 56]);
    }
}

#[test]
fn dead_and_sparse_inputs_do_not_move_live_values_or_the_image_binding() {
    let m = build(
        "#version 320 es
        layout(local_size_y=3,local_size_x=5)in;
        layout(binding=7,location=18,rgba8) uniform writeonly highp image2D surface;
        layout(location=57)uniform float factor;
        uniform float unused;
        uniform highp float gain;
        void main(){
          ivec2 xy=ivec2(gl_GlobalInvocationID.xy);
          vec2 uv=vec2(xy)*factor;
          vec4 color=vec4(uv.yx,gain,fma(factor,1.0,gain));
          imageStore(surface,xy,color);
        }",
    );
    assert_eq!((m.name, m.location, m.binding), ("surface", 18, 7));
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.location))
            .collect::<Vec<_>>(),
        [("factor", 57), ("gain", 1)]
    );
    assert_eq!(m.kernel.input_words(), 2);
    let g = Grid::new([1, 1], [5, 3]).unwrap();
    let target = Target {
        gpu: PIXELS,
        bytes: 60,
        stride: 20,
        size: [5, 3],
    };
    let addresses = Addresses {
        job: 0x0200_0000,
        code: 0x0300_0000,
        scratch: None,
    };
    for (gain, expected) in [(0.25f32, [64, 128, 64, 96]), (0.75, [64, 128, 191, 223])] {
        let out = m
            .kernel
            .prepare(g, target, addresses, &[0.125f32.to_bits(), gain.to_bits()])
            .unwrap();
        assert_eq!(
            decode::invoke(out.job(), out.code(), 4, 2),
            (PIXELS + 56, expected)
        );
    }
}

#[test]
fn invalid_or_unaddressable_images_do_not_compile_as_buffer_kernels() {
    let src = application(310);
    for (from, to) in [
        ("310 es", "300 es"),
        ("310 es", "330 core"),
        ("local_size_x=4", "local_size_x=33"),
        ("local_size_z=1", "local_size_z=2"),
        ("local_size_y=2", "local_size_x=2"),
        ("rgba8", "rgba16f"),
        ("rgba8", "rgba8,rgba8"),
        ("binding=2", "binding=2,binding=1"),
        ("writeonly", "readonly"),
        ("image2D", "image3D"),
        ("highp image2D", "image2D"),
        ("dst,p", "other,p"),
        ("dst,p", "dst,p.yx"),
        ("xy", "yx"),
        ("ivec2 p", "uvec2 p"),
        ("p.x", "p.z"),
        ("vec4(", "vec3("),
        ("0.25,1.0", "0.25"),
        ("0.25", "vec3(1.0)"),
        ("imageStore", "imageLoad"),
        ("imageStore", "barrier();imageStore"),
        ("void main", "uniform float dst;void main"),
        (";}", ";imageStore(dst,p,vec4(1.0));}"),
    ] {
        let bad = src.replace(from, to);
        assert_ne!(bad, src);
        assert!(compile_compute_stage(&bad).is_err(), "{bad}");
    }
    for (i, _) in src.char_indices().skip(1) {
        let short = src[..i].trim_end();
        if !short.ends_with('}') {
            assert!(compile_compute_stage(short).is_err());
        }
    }
}

#[test]
fn versioned_image_names_reject_reserved_spellings_only() {
    for version in [310, 320] {
        let source = application(version);
        for id in [
            "continue",
            "centroid",
            "sample",
            "patch",
            "inout",
            "coherent",
            "float",
            "image2D",
            "uint",
            "uvec2",
            "class",
            "namespace",
            "gl_store",
        ] {
            assert!(
                compile_compute_stage(&source.replace("dst", id)).is_err(),
                "{version} {id}"
            );
            if !id.starts_with("gl_") {
                assert!(compile_compute_stage(&source.replace("dst", &format!("{id}0"))).is_ok());
            }
        }
    }
}

#[test]
fn omitted_local_axes_default_to_one_after_a_workgroup_declaration() {
    for version in [310, 320] {
        let src = application(version);
        for (layout, expected) in [
            ("local_size_y=2", [1, 2, 1]),
            ("local_size_z=1", [1, 1, 1]),
            ("local_size_x=3,local_size_y=5", [3, 5, 1]),
        ] {
            let variant = src.replace("local_size_x=4,local_size_y=2,local_size_z=1", layout);
            assert_eq!(build(&variant).local_size, expected);
        }
        assert!(
            compile_compute_stage(
                &src.lines()
                    .filter(|line| !line.contains("local_size"))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
            .is_err()
        );
    }
}
