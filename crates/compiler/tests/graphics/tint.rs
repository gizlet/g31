//! Compare fragment outputs and ATEST operands from the emitted clauses,
//! not a re-evaluation of the expression tree.
use super::*;
use g31_bifrost::isa::{GraphicsOp, PREFETCH_PADDING};

const VS: &str = "#version 330 core
    in vec2 position; in vec2 coords; out vec2 uv; out float gl_ClipDistance[1];
    uniform vec4 scale;
    void main(){ uv=coords*scale.zw+scale.xy; gl_Position=vec4(position,0.0,1.0);
        gl_ClipDistance[0]=position.x; }";

fn variants(declarations: &str, body: &str, clip: u8) -> (Program, Program) {
    let vertex = compile_uv_vertex(VS).unwrap();
    let source = format!(
        "#version 330 core
        in vec2 uv;uniform sampler2D image;uniform float dead;uniform vec4 color;
        {declarations}void main(){{vec4 t=texture(image,uv);{body}}}"
    );
    let mut fragment = compile_sampled_fragment(&source).unwrap();
    let direct = link_with_clip_distances(&vertex, &fragment, clip).unwrap();
    fragment.require_staged_tint();
    let staged = link_with_clip_distances(&vertex, &fragment, clip).unwrap();
    assert_eq!(direct.uniforms(), staged.uniforms());
    assert_eq!(direct.sampler(), staged.sampler());
    assert_eq!(direct.fragment_entry(), staged.fragment_entry());
    assert_eq!(
        &direct.code()[..direct.fragment_entry()],
        &staged.code()[..staged.fragment_entry()]
    );
    (direct, staged)
}

fn body(p: &Program) -> &[u8] {
    &p.code()[p.fragment_entry()..]
}

fn shade(p: &Program, texel: [f32; 4], color: [f32; 4], distance: f32) -> Option<[u32; 4]> {
    let mut values = [0.; 8];
    values[..4].copy_from_slice(&[0.125, 0.25, 1.5, 1.5]);
    values[4..].copy_from_slice(&color);
    let push = p.push(Stage::Fragment, [640, 480], &values).unwrap();
    assert_eq!(push, color.map(f32::to_bits));
    let mut loads = 0;
    let (out, alpha) = clauses::model_sample(
        body(p),
        &push,
        [[0.25, 0.75, 0., 0.], [distance; 4]],
        |_, _| {},
        |u, v| {
            assert_eq!((u, v), (0.25, 0.75));
            loads += 1;
            texel
        },
    );
    assert_eq!(loads, 1);
    assert_eq!(
        alpha.map(f32::to_bits),
        out[0].map(|rgba| rgba[3].to_bits())
    );
    out[0].map(|rgba| rgba.map(f32::to_bits))
}

#[test]
fn per_component_uniform_tint_preserves_exact_fp32_results() {
    let (fast, old) = variants(
        "out vec4 result;",
        "result=vec4(t.rgb*color.rgb,t.a*color.a);",
        0,
    );
    assert_eq!(body(&fast).len(), 8 * 16 + PREFETCH_PADDING);
    assert_eq!(body(&old).len(), 16 * 16 + PREFETCH_PADDING);
    assert_eq!(fast.uniforms()[1].word, 4);
    assert!(!fast.may_discard());
    let values = [
        0.,
        -0.,
        f32::from_bits(1),
        -f32::MIN_POSITIVE,
        0.125,
        0.35,
        f32::from_bits(0x3eff_ffff),
        0.5,
        0.75,
        -1.,
        1.,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc12234),
        f32::from_bits(0xff812345),
    ];
    let group = |i: usize| std::array::from_fn(|j| values[(i + 3 * j) % values.len()]);
    for a in 0..values.len() {
        for b in 0..values.len() {
            let (texel, color) = (group(a), group(b));
            let got = shade(&fast, texel, color, 1.).unwrap();
            assert_eq!(got, shade(&old, texel, color, 1.).unwrap());
            for i in 0..4 {
                let expected = texel[i] * color[i];
                if expected.is_nan() {
                    assert!(f32::from_bits(got[i]).is_nan());
                } else {
                    assert_eq!(got[i], expected.to_bits());
                }
            }
        }
    }
}

#[test]
fn the_multiplier_selects_its_reflected_word_even_when_swizzled_or_reused() {
    let texel = [0.125, 0.25, 0.5, 1.0];
    let color = [0.25, 0.5, 0.75, 0.125];
    for (expr, slots) in [
        ("result=t*color.abgr;", [3, 2, 1, 0]),
        ("result=t*color.g;", [1, 1, 1, 1]),
    ] {
        let (fast, old) = variants("out vec4 result;", expr, 0);
        assert_eq!(body(&fast).len(), 8 * 16 + PREFETCH_PADDING);
        let got = shade(&fast, texel, color, 1.).unwrap();
        assert_eq!(Some(got), shade(&old, texel, color, 1.));
        for (lane, slot) in slots.into_iter().enumerate() {
            assert_eq!(got[lane], (texel[lane] * color[slot]).to_bits());
        }
    }
}

#[test]
fn clipped_tint_and_polygon_copy_keep_their_own_coverage() {
    let (fast, old) = variants("out vec4 result;", "result=t*color;", 1);
    let texel = [0.25, 0.5, 0.75, 1.];
    let color = [0.75, 0.25, 0.5, 0.125];
    for p in [&fast, &old] {
        assert!(p.may_discard());
        assert!(shade(p, texel, color, -1.).is_none());
        let rgba = shade(p, texel, color, 0.).unwrap();
        let raster = p.polygon().unwrap().raster();
        assert!(!raster.may_discard());
        assert_eq!(shade(raster, texel, color, -1.), Some(rgba));
    }
}

#[test]
fn modified_channels_extra_sources_and_mrt_keep_general_staging() {
    let one = "out vec4 c;";
    for (outputs, expr) in [
        (one, "c=t.bgra*color;"),
        (one, "c=color*t;"),
        (one, "c=t*color+color;"),
        (one, "c=t*vec4(0.5);"),
        (one, "if(t.a<color.a)discard;c=t*color;"),
        ("layout(location=1) out vec4 c;", "c=t*color;"),
        (
            "layout(location=0) out vec4 c;layout(location=1) out vec4 b;",
            "c=t*color;b=t*color;",
        ),
        (
            "layout(location=0) out vec4 c;layout(location=0,index=1) out vec4 b;",
            "c=t*color;b=t;",
        ),
    ] {
        let (fast, old) = variants(outputs, expr, 0);
        assert_eq!(fast.code(), old.code(), "{outputs}{expr}");
    }
}

#[test]
fn each_push_half_multiplies_its_own_register_and_announces_atest() {
    use GraphicsOp::{AlphaTest, Tint};
    for lane in 0..4 {
        for word in 0..64 {
            let op = Tint { lane, word };
            let bytes = op.encode(Some(AlphaTest)).unwrap();
            let raw = u128::from_le_bytes(bytes);
            let fma = (raw >> 43) & 0x7fffff;
            let add = (raw >> 66) & 0x1ffff | (raw & 7) << 17;
            assert_eq!(add, 0x3d964);
            assert_eq!(fma & !63, 0x040000 | 3 << 6);
            assert_eq!(fma & 7, 0);
            assert_eq!(fma >> 3 & 7, 4 + u128::from(word % 2));
            assert_eq!(raw >> 8 & 255, 128 + u128::from(word / 2));
            assert_eq!(raw >> 28 & 31, u128::from(lane));
            assert_eq!(raw >> 16 & 63, u128::from(lane));
            assert_eq!(raw >> 33 & 63, 9 << 2);
            assert_eq!(raw >> 83, (3 << 11) | (1 << 16) | (1 << 30) | (13 << 40));
        }
    }
    for op in [Tint { lane: 4, word: 1 }, Tint { lane: 3, word: 64 }] {
        assert!(op.encode(Some(AlphaTest)).is_err());
    }
}
