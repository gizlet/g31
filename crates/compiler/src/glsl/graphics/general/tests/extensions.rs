//! What the extensions of GLSL ES bring, and that shaders have to ask for the rest.
use super::*;

fn enabled(version: &str, name: &str, code: &str) -> String {
    format!("#version {version}\n#extension {name} : enable\n{code}")
}

fn fragment(source: &str) -> Result<Shader<'_>> {
    compile_general_shader(Stage::Fragment, source)
}

#[test]
fn each_extension_has_a_macro_and_can_be_required() {
    for name in crate::graphics::extensions() {
        for version in ["100", "300 es", "310 es"] {
            let source = format!(
                "#version {version}\n#ifndef {name}\n#error missing\n#endif
                #extension {name} : require\nvoid main() {{}}"
            );
            fragment(&source).unwrap_or_else(|e| panic!("{name} in {version}: {e:?}"));
        }
        // Macros of the newer names would hide that desktop OpenGL has other ones.
        let source = format!("#version 330\n#ifdef {name}\n#error there\n#endif\nvoid main() {{}}");
        fragment(&source).unwrap();
    }
    let unknown = |behavior: &str| {
        let source =
            format!("#version 300 es\n#extension GL_EXT_none : {behavior}\nvoid main() {{}}");
        fragment(&source).is_ok()
    };
    assert_eq!(
        ["enable", "warn", "disable", "require"].map(unknown),
        [true, true, true, false]
    );
}

#[test]
fn numbers_turn_into_other_ones_where_a_shader_asks_for_it() {
    const HEAD: &str = "precision highp float; precision highp int;
        uniform float k; uniform int n; uniform int table[4]; out vec4 color;
        float twice(float x) { return x * 2.0; }
        uint next(uint x) { return x + 1u; }
        float pick(int x) { return 1.0; }
        float pick(float x) { return 2.0; }
        struct S { float x; uint y; };
        void main() { float r = 0.0; ";
    let cases: &[(&str, f32)] = &[
        ("float x = 3; r = x;", 3.0),
        ("float x = n; r = x / 2;", 2.5),
        ("uint u = n; r = float(u);", 5.0),
        ("uint u = 7u; u += n; u <<= 1; r = float(u);", 24.0),
        ("r = k * n + 1;", 3.5),
        ("r += n; r *= 2;", 10.0),
        ("r = n > 4.5 ? 1 : 0.5;", 1.0),
        ("r = (k > 0.1) ? n : 0.5;", 5.0),
        ("r = (n == 5u && 5.0 == n) ? 1.0 : 0.0;", 1.0),
        ("r = float(n > 4u) + float(n + 2u);", 8.0),
        ("vec2 v = ivec2(n, 2); r = v.x - v.y;", 3.0),
        ("vec3 v = vec3(1.0) * n; r = v.x + v.y;", 10.0),
        ("r = (vec2(5.0, 2.0) == ivec2(n, 2)) ? 1.0 : 0.0;", 1.0),
        ("r = twice(n);", 10.0),
        ("r = float(next(n));", 6.0),
        ("r = pick(n) + pick(k);", 3.0),
        ("S s = S(n, 4); r = s.x + float(s.y);", 9.0),
        ("r = max(k, n) + min(1, k);", 5.5),
        ("r = pow(2, 3) + sqrt(n + 4);", 11.0),
        ("r = clamp(n, 0.0, 1.5);", 1.5),
        ("r = mix(0, 4, k);", 2.0),
        (
            "vec4 v = vec4(0.0); v.yz = ivec2(n, 1); r = v.y + v.z;",
            6.0,
        ),
        ("float a[2] = float[2](1.0, 2.0); a[1] = n; r = a[1];", 5.0),
        ("mat2 m = mat2(1.0); m[1] = ivec2(3, n); r = m[1].y;", 5.0),
    ];
    for &(code, expected) in cases {
        // A function that takes the arguments as they are needs no extension.
        let exact = code.contains("pick");
        let code = format!("{HEAD}{code} color = vec4(r); }}");
        let source = enabled("310 es", "GL_EXT_shader_implicit_conversions", &code);
        let found = outputs(Stage::Fragment, &source, &[env(0.5, 5)]);
        let found = found[0].as_ref().unwrap()[0];
        assert!(
            (found - expected).abs() < 1e-3,
            "{code}: {found} instead of {expected}"
        );
        assert!(
            fragment(&format!("#version 310 es\n{code}")).is_err() != exact,
            "{code}"
        );
    }
    // Nothing becomes smaller or a boolean by itself.
    for code in [
        "int i = k;",
        "int i = 3u;",
        "bool b = n;",
        "float x = true;",
        "uint u = k;",
    ] {
        let code = format!("{HEAD}{code} color = vec4(r); }}");
        let source = enabled("310 es", "GL_EXT_shader_implicit_conversions", &code);
        assert!(fragment(&source).is_err(), "{code}");
    }
}

#[test]
fn outputs_can_say_how_they_are_blended_and_how_they_change_the_depth() {
    let code = "precision highp float; layout(blend_support_multiply, blend_support_screen) out;
        layout(location = 0) out vec4 c; void main() { c = vec4(0.5); }";
    fragment(&enabled("310 es", "GL_KHR_blend_equation_advanced", code)).unwrap();
    fragment(&format!("#version 320 es\n{code}")).unwrap();
    assert!(fragment(&format!("#version 310 es\n{code}")).is_err());

    for layout in [
        "",
        "layout(depth_any) ",
        "layout(depth_greater) ",
        "layout(depth_unchanged) ",
    ] {
        let code = format!(
            "precision highp float; {layout}out highp float gl_FragDepth; out vec4 c;
            void main() {{ c = vec4(1.0); gl_FragDepth = 0.25; }}"
        );
        let source = enabled("300 es", "GL_EXT_conservative_depth", &code);
        assert!(fragment(&source).unwrap().frag_depth.is_some());
    }
    let wrong =
        "precision highp float; layout(depth_any) out vec4 c; void main() { c = vec4(1.0); }";
    assert!(fragment(&enabled("300 es", "GL_EXT_conservative_depth", wrong)).is_err());
}

#[test]
fn the_texels_of_buffers_can_be_read() {
    let code = "precision highp float; precision highp int; uniform int n;
        uniform highp samplerBuffer a; uniform highp isamplerBuffer b; uniform highp usamplerBuffer c;
        out vec4 color; void main() {
            color = texelFetch(a, n) + vec4(texelFetch(b, textureSize(a) - 1)) + vec4(texelFetch(c, 3));
        }";
    for name in ["GL_EXT_texture_buffer", "GL_OES_texture_buffer"] {
        fragment(&enabled("310 es", name, code)).unwrap();
    }
    fragment(&format!("#version 320 es\n{code}")).unwrap();
    for version in ["300 es", "310 es"] {
        assert!(fragment(&format!("#version {version}\n{code}")).is_err());
    }
}

#[test]
fn old_shaders_get_what_newer_ones_have() {
    let vertex = enabled(
        "100",
        "GL_EXT_draw_instanced",
        "attribute vec4 a; void main() { gl_Position = a + vec4(gl_InstanceIDEXT); }",
    );
    compile_general_shader(Stage::Vertex, &vertex).unwrap();
    for (name, code) in [
        (
            "GL_OES_texture_3D",
            "uniform sampler3D s; void main() { gl_FragColor = texture3D(s, v) + texture3DProj(s, v.xyzz); }",
        ),
        (
            "GL_EXT_shadow_samplers",
            "uniform sampler2DShadow s;
            void main() { gl_FragColor = vec4(shadow2DEXT(s, v) + shadow2DProjEXT(s, v.xyzz)); }",
        ),
        (
            "GL_EXT_shader_texture_lod",
            "uniform sampler2D s; uniform samplerCube c; void main() {
                gl_FragColor = texture2DLodEXT(s, v.xy, 1.0) + texture2DProjLodEXT(s, v, 1.0)
                    + textureCubeLodEXT(c, v, 2.0) + texture2DGradEXT(s, v.xy, v.xy, v.yz); }",
        ),
        (
            "GL_OES_standard_derivatives",
            "void main() { gl_FragColor = vec4(fwidth(v.x) + dFdx(v.y) + dFdy(v.z)); }",
        ),
        (
            "GL_EXT_draw_buffers",
            "void main() { gl_FragData[0] = vec4(0.5); gl_FragData[3] = vec4(v, 1.0); }",
        ),
        (
            "GL_EXT_frag_depth",
            "void main() { gl_FragColor = vec4(0.5); gl_FragDepthEXT = v.x; }",
        ),
    ] {
        let code = format!(
            "precision highp float; precision highp sampler3D;
            precision highp sampler2DShadow; varying vec3 v; {code}"
        );
        let source = enabled("100", name, &code);
        fragment(&source).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
    let ints = "precision highp float; precision highp int; uniform int n; out vec4 color;
        void main() { ivec2 a = mix(ivec2(n), ivec2(1, 2), bvec2(false, true)); color = vec4(a, a); }";
    let source = enabled("300 es", "GL_EXT_shader_integer_mix", ints);
    let found = outputs(Stage::Fragment, &source, &[env(0.5, 5)]);
    assert_eq!(found[0].as_ref().unwrap()[..2], [5.0, 2.0]);
}
