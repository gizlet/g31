//! Run the staged application's producer and six transforms through the
//! job decoder. Reads always see the preceding immutable level.
use super::*;

fn view(size: [u32; 2], gpu: u64, stride: u32) -> Target {
    Target {
        gpu,
        size,
        stride,
        bytes: u64::from((size[1] - 1) * stride + size[0] * 4),
    }
}

#[test]
fn packaged_load_chain_observes_predecessors_even_in_place() {
    for version in [310, 320] {
        let first = application(version);
        let second = shader(version, "cs_load");
        let producer = build(&first);
        let transform = build(&second);
        let src = transform.source.unwrap();
        assert_eq!((src.name, src.location, src.binding), ("src", 0, 1));
        assert_eq!(
            (transform.name, transform.location, transform.binding),
            ("dst", 1, 2)
        );
        assert_eq!(transform.uniforms.len(), 1);
        assert_eq!(
            (transform.uniforms[0].name, transform.uniforms[0].location),
            ("gain", 2)
        );
        assert!(transform.kernel.reads_image());
        let sizes = [[13, 7], [6, 3], [3, 1], [13, 7], [6, 3], [3, 1]];
        let mut levels = sizes.map(|[w, h]| vec![[35, 77, 13, 31]; (w * h) as usize]);
        let mut counts = [0; 3];
        // Index A and B by consecutive mip levels. Missing bindings
        // and undefined levels both use the no-source executable.
        for (input, out, groups, divisor) in [
            (None, 0, [4, 4], 0u8),
            (Some(0), 3, [4, 4], 4),
            (Some(3), 4, [2, 2], 1),
            (Some(4), 0, [3, 3], 1),
            (Some(0), 0, [1, 1], 1),
            (None, 1, [1, 1], 1),
            (None, 5, [1, 1], 1),
        ] {
            let size = sizes[out];
            let target = view(size, PIXELS, 64);
            let source = input.map(|i| view(sizes[i], 0x0400_0040, 80));
            let grid = Grid::new(groups, [4, 2]).unwrap();
            let bytes = grid.scratch_bytes(size).unwrap();
            let addr = Addresses {
                job: 0x0200_0000,
                code: 0x0300_0000,
                scratch: (bytes != 0).then_some(EDGE),
            };
            let p = if divisor == 0 {
                producer.kernel.prepare(grid, target, addr, &[]).unwrap()
            } else {
                let gain = 1.0 / f32::from(divisor);
                transform
                    .kernel
                    .prepare_with_source(grid, source, target, addr, &[gain.to_bits()])
                    .unwrap()
            };
            let mut next = levels[out].clone();
            let mut seen = BTreeSet::new();
            for y in 0..2 * groups[1] {
                for x in 0..4 * groups[0] {
                    let valid = source.is_some_and(|s| x < s.size[0] && y < s.size[1]);
                    let mut loads = 0;
                    let (address, color) = decode::with_source(
                        p.job(),
                        p.code(),
                        x,
                        y,
                        |va| {
                            loads += 1;
                            let s = source.unwrap();
                            let offset = u32::try_from(va.checked_sub(s.gpu).unwrap()).unwrap();
                            assert_eq!(offset, if valid { y * 80 + x * 4 } else { 0 });
                            let index = (offset / 80) * s.size[0] + (offset % 80) / 4;
                            u32::from_le_bytes(levels[input.unwrap()][index as usize])
                        },
                        |_, _| {},
                    );
                    assert_eq!(loads, usize::from(source.is_some()));
                    assert!(seen.insert(address));
                    if x >= size[0] || y >= size[1] {
                        counts[1] += 1;
                        assert!((EDGE..EDGE + bytes).contains(&address));
                        continue;
                    }
                    let expected = if divisor == 0 {
                        [
                            ((255 * x + 8) / 16) as u8,
                            ((255 * y + 4) / 8) as u8,
                            64,
                            255,
                        ]
                    } else if valid {
                        let i = input.unwrap();
                        let [r, g, b, _] = levels[i][(y * sizes[i][0] + x) as usize];
                        let scale = |v: u8| {
                            ((u16::from(v) + u16::from(divisor) / 2) / u16::from(divisor)) as u8
                        };
                        [scale(b), scale(g), scale(r), 255]
                    } else {
                        counts[2] += 1;
                        [0, 0, 0, 255]
                    };
                    assert_eq!(address, PIXELS + u64::from(y * 64 + 4 * x));
                    assert_eq!(color, expected, "{version} {input:?} -> {out} ({x},{y})");
                    next[(y * size[0] + x) as usize] = color;
                    counts[0] += 1;
                }
            }
            levels[out] = next;
        }
        assert_eq!(counts, [291, 93, 65]);
        assert_eq!(levels[0][0], [0, 0, 16, 255]);
        assert_eq!(levels[1][4], [35, 77, 13, 31]);
        assert_eq!(levels[5], [[0, 0, 0, 255]; 3]);
    }
}

#[test]
fn repeated_loads_share_one_message_and_unused_loads_need_none() {
    let src="#version 320 es
        precision highp image2D;
        layout(local_size_x=1)in;
        layout(location=61,rgba8,binding=0) uniform writeonly image2D outTex;
        uniform float unused;
        layout(binding=7,location=0,rgba8) uniform readonly image2D inTex;
        layout(location=37)uniform float factor;
        void main(){
            ivec2 p=ivec2(gl_GlobalInvocationID.xy);
            vec4 readback=imageLoad(inTex,p);
            imageStore(outTex,p,vec4(readback.ab,imageLoad(inTex,ivec2(gl_GlobalInvocationID.xy)).gr)*factor);
        }";
    let m = build(src);
    assert_eq!(
        (
            m.location,
            m.source.unwrap().location,
            m.uniforms[0].location
        ),
        (61, 0, 37)
    );
    let a = Addresses {
        job: 0x0200_0000,
        code: 0x0300_0000,
        scratch: None,
    };
    let g = Grid::new([1, 1], [1, 1]).unwrap();
    let target = view([1, 1], PIXELS, 4);
    let s = view([1, 1], 0x0400_0040, 4);
    let p = m
        .kernel
        .prepare_with_source(g, Some(s), target, a, &[0.5f32.to_bits()])
        .unwrap();
    let mut reads = 0;
    assert_eq!(
        decode::with_source(
            p.job(),
            p.code(),
            0,
            0,
            |addr| {
                reads += 1;
                assert_eq!(addr, s.gpu);
                u32::from_le_bytes([128, 36, 222, 208])
            },
            |_, _| {}
        ),
        (PIXELS, [104, 111, 18, 64])
    );
    assert_eq!(reads, 1);
    let dead = src.replace(
        "vec4(readback.ab,imageLoad(inTex,ivec2(gl_GlobalInvocationID.xy)).gr)*factor",
        "vec4(1.0)",
    );
    let unused = build(&dead);
    assert!(unused.uniforms.is_empty());
    assert!(!unused.kernel.reads_image());
    let p = unused.kernel.prepare(g, target, a, &[]).unwrap();
    assert_eq!(decode::invoke(p.job(), p.code(), 0, 0), (PIXELS, [255; 4]));
}

#[test]
fn wrong_image_access_or_address_cannot_change_the_dispatch() {
    let src = shader(310, "cs_load");
    for (from, to) in [
        ("imageLoad(src,p)", "imageLoad(dst,p)"),
        ("imageStore(dst,p", "imageStore(src,p"),
        ("imageLoad(src,p)", "imageLoad(src,p.yx)"),
        ("imageLoad(src,p)", "imageLoad(src,ivec2(1))"),
        ("imageLoad(src,p)", "imageLoad(src,p,0)"),
        ("imageLoad(src,p)", "imageLoad(gain,p)"),
        ("imageLoad(src,p)", "imageLoad(src,p).z"),
        ("readonly", "readonly writeonly"),
        ("readonly", "writeonly"),
        ("readonly", ""),
        ("readonly", "uniform readonly"),
        ("highp image2D src", "image2D src"),
        ("image2D src", "image3D src"),
        ("image2D src", "image2D src[2]"),
        ("image2D src", "image2D dst"),
        ("vec4 c", "vec4 src"),
        (
            "void main",
            "layout(rgba8) uniform readonly highp image2D another;void main",
        ),
        ("binding=1", "location=2,binding=1"),
    ] {
        let broken = src.replace(from, to);
        assert_ne!(broken, src);
        let bad = broken.replace("binding=2", "binding=2,location=2");
        assert!(compile_compute_stage(&bad).is_err(), "{bad}");
    }
    for (i, _) in src.char_indices().skip(1) {
        let fragment = src[..i].trim_end();
        if !fragment.ends_with('}') {
            assert!(compile_compute_stage(fragment).is_err());
        }
    }
}

#[test]
fn only_identity_coordinate_swizzles_share_a_texel() {
    for pair in ["xy", "st", "rg", "xx", "zy", "yx", "xr", "x", "xyx"] {
        let code = shader(320, "cs_load")
            .replace("ID.xy", "ID.rg")
            .replace("src,p)", &format!("src,p.{pair})"))
            .replace("dst,p,", "dst,p.st,");
        assert_eq!(
            compile_compute_stage(&code).is_ok(),
            matches!(pair, "xy" | "st" | "rg"),
            "{pair}"
        );
    }
}
