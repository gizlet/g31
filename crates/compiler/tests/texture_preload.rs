use g31_bifrost::raster::FragmentConfig;
use g31_bifrost::triangle::{FS, GEOMETRY_BYTES};
use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};

fn tint(texture: &str, interpolation: &str) -> Program {
    let vertex = format!(
        "#version 310 es
        in vec4 p; in vec4 c; in vec2 xy;
        out vec4 color; {interpolation} out vec2 uv;
        void main() {{ gl_Position = p; color = c; uv = xy; }}"
    );
    let fragment = format!(
        "#version 310 es
        precision highp float; uniform sampler2D image; uniform float lod;
        in vec4 color; {interpolation} in vec2 uv; out vec4 result;
        void main() {{ result = color * ({texture}); }}"
    );
    let vs = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fs = compile_general_shader(Stage::Fragment, &fragment).unwrap();
    link(&vs, &fs).unwrap()
}

#[test]
fn direct_smooth_coordinates_and_color_preload_independently_in_fp32() {
    let p = tint("texture(image, uv)", "smooth");
    assert_eq!(p.sampler_count(), 1);
    assert_eq!(p.general_streams(), 2);
    let cfg = p.fragment_config();
    assert_eq!(cfg.message_preload, FragmentConfig::ld_var(0, false, 4));
    assert_eq!(
        cfg.message_preload_2,
        FragmentConfig::var_tex(1, 0, false, true, false)
    );
    assert!(!cfg.fp16_blend);
    let mut bytes = [0; GEOMETRY_BYTES];
    cfg.apply(&mut bytes);
    assert_eq!(&bytes[FS + 60..FS + 64], &[1, 0x18, 0x12, 0x40]);
    // Four independent FP32 products, ATEST and BLEND. No texture clause.
    assert_eq!(p.fragment_tuples(), 6);
}

#[test]
fn transformed_shared_or_flat_coordinates_keep_explicit_sampling() {
    for access in [
        "texture(image, uv.yx)",
        "texture(image, uv + 0.25)",
        "texture(image, uv, lod)",
        "texture(image, uv) + uv.x",
    ] {
        let p = tint(access, "");
        assert_eq!(
            p.fragment_config().message_preload_2,
            FragmentConfig::ld_var(1, false, 2)
        );
        assert!(p.fragment_tuples() > 6);
    }
    let flat = tint("texture(image, uv)", "flat");
    assert_eq!(flat.fragment_config().message_preload_2, 0);
    assert_ne!(flat.flat_mask(), 0);
}
