//! End-to-end compilation, linking, and ISA verification tests for the general
//! GLSL ES 3.0 compiler backend, including all 10 verbatim shaders from
//! `li3g/little-prince`.
use g31_compiler::graphics::{Stage, compile_general_shader, link};

const RAYLIB_DEFAULT_VS: &str = r#"#version 300 es
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
out vec2 fragTexCoord;
out vec4 fragColor;
void main() {
    fragTexCoord = vertexTexCoord;
    fragColor = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"#;

const VS_HEAD: &str =
    "#version 300 es\n#define attribute in\n#define varying out\n#define texture2D texture\n";
const FS_HEAD: &str = concat!(
    "#version 300 es\nprecision mediump float;\n#define varying in\n#define texture2D texture\n",
    "out vec4 fragOut;\n#define FRAG fragOut\n"
);

const LIGHTING_GLSL: &str = r#"
vec3 lamp_light(vec3 base, vec3 n, vec3 l, vec3 color) {
    float ld = length(l);
    float lamp = max(0.0, 1.0 - ld / 2.3);
    return base * color * lamp * lamp * (0.35 + 0.65 * max(dot(n, l / max(ld, 0.001)), 0.0));
}

float fog_factor(vec3 delta, vec2 range) {
    return clamp((length(delta) - range.x) / (range.y - range.x), 0.0, 1.0);
}
"#;

const OUTLINE_GLSL: &str = r#"
vec4 expand_outline(vec4 c, vec4 c2, float width) {
    vec2 s = c2.xy / c2.w - c.xy / c.w;
    float l = length(s);
    s = l > 0.000001 ? s / l : vec2(0.0);
    c.xy += s * width * vec2(2.0 / 640.0, 2.0 / 480.0) * c.w;
    return c;
}
"#;

const LIT_VS: &str = r#"
attribute vec3 vertexPosition;
attribute vec3 vertexNormal;
attribute vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matModel;
varying vec3 vN;
varying vec3 vW;
varying vec4 vC;
void main() {
    vW = (matModel * vec4(vertexPosition, 1.0)).xyz;
    vN = (matModel * vec4(vertexNormal, 0.0)).xyz;
    vC = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"#;

const LIT_FS: &str = r#"
varying vec3 vN;
varying vec3 vW;
varying vec4 vC;
uniform vec4 colDiffuse;
uniform vec3 sunDir;
uniform vec3 sunCol;
uniform vec3 shadeCol;
uniform vec3 skyCol;
uniform vec3 camPos;
uniform vec3 rimCol;
uniform vec3 fogCol;
uniform vec3 lampPos;
uniform vec3 lampCol;
uniform vec2 fogRange;
uniform float emissive;
uniform float fresnel;
void main() {
    vec3 n = normalize(vN);
    vec3 up = normalize(vW);
    vec3 base = vC.rgb * colDiffuse.rgb;
    float ndl = dot(n, sunDir);
    float lit = smoothstep(-0.02, 0.07, ndl);
    float day = smoothstep(-0.28, 0.18, dot(up, sunDir));
    vec3 light = mix(shadeCol, sunCol * 0.9, lit * day) + skyCol * (0.06 + 0.1 * (dot(n, up) * 0.5 + 0.5));
    vec3 col = base * light;
    if (lampCol.r > 0.0) {
        col += lamp_light(base, n, lampPos - vW, lampCol);
    }
    vec3 v = normalize(camPos - vW);
    float rim = 1.0 - max(dot(n, v), 0.0);
    col += rimCol * smoothstep(0.62, 0.74, rim) * lit * day * 0.22 * vC.a;
    col += base * emissive;
    float a = colDiffuse.a * vC.a;
    if (fresnel > 0.0) {
        float fr = rim * rim;
        col += vec3(1.0) * fresnel * fr * rim;
        a = clamp(a + fresnel * fr, 0.0, 1.0);
    }
    float f = fog_factor(camPos - vW, fogRange);
    col = mix(col, fogCol, f * 0.4);
    FRAG = vec4(col, a);
}
"#;

const LITV_VS: &str = r#"
attribute vec3 vertexPosition;
attribute vec3 vertexNormal;
attribute vec2 vertexTexCoord;
attribute vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matModel;
uniform float time;
uniform vec3 pusher;
uniform vec3 wind;
uniform vec3 sunDir;
uniform vec3 sunCol;
uniform vec3 shadeCol;
uniform vec3 skyCol;
uniform vec3 camPos;
uniform vec3 fogCol;
uniform vec3 lampPos;
uniform vec3 lampCol;
uniform vec2 fogRange;
varying vec4 vC;
void main() {
    vec3 w = (matModel * vec4(vertexPosition, 1.0)).xyz;
    vec3 off = vec3(0.0);
    float k = vertexTexCoord.x;
    if (k > 0.0) {
        float s = sin(time * 2.3 + vertexTexCoord.y * 6.2831 + dot(w, vec3(0.9, 0.4, 0.7)));
        float g = sin(time * 0.7 + dot(w, vec3(0.2, 0.5, 0.3))) * 0.5 + 0.5;
        off = wind * (0.03 + 0.06 * s * g) * k;
        vec3 d = w - pusher;
        float dl = length(d);
        off += d / max(dl, 0.001) * k * 0.2 * max(0.0, 1.0 - dl / 0.5);
        vec3 upw = normalize(w);
        off -= upw * dot(off, upw) * 0.6;
    }
    w += off;
    vec3 n = normalize((matModel * vec4(vertexNormal, 0.0)).xyz);
    vec3 up = normalize(w);
    vec3 base = vertexColor.rgb;
    float lit = smoothstep(-0.02, 0.07, dot(n, sunDir));
    float day = smoothstep(-0.28, 0.18, dot(up, sunDir));
    vec3 col = base * (mix(shadeCol, sunCol * 0.9, lit * day) + skyCol * (0.06 + 0.1 * (dot(n, up) * 0.5 + 0.5)));
    if (lampCol.r > 0.0) {
        col += lamp_light(base, n, lampPos - w, lampCol);
    }
    float f = fog_factor(camPos - w, fogRange);
    vC = vec4(mix(col, fogCol, f * f * 0.85), vertexColor.a);
    gl_Position = mvp * vec4(vertexPosition + off, 1.0);
}
"#;

const LITV_FS: &str = r#"
varying vec4 vC;
void main() {
    FRAG = vC;
}
"#;

const RIG_HEAD: &str = "attribute vec3 vertexPosition;\nattribute vec3 vertexNormal;\nattribute vec2 vertexTexCoord;\nuniform mat4 mvp;\nuniform vec4 bones[256];\n";

const RIG_VS: &str = r#"
varying vec3 vN;
varying vec3 vW;
varying vec4 vC;
void main() {
    int i = int(vertexTexCoord.x + 0.5) * 4;
    vec4 r0 = bones[i];
    vec4 r1 = bones[i + 1];
    vec4 r2 = bones[i + 2];
    vec3 p = vertexPosition;
    vec3 w = vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
    vec3 a = vec3(r0.x, r1.x, r2.x);
    vec3 b = vec3(r0.y, r1.y, r2.y);
    vec3 c = vec3(r0.z, r1.z, r2.z);
    vec3 n = vertexNormal;
    vN = (cross(b, c) * n.x + cross(c, a) * n.y + cross(a, b) * n.z) * sign(dot(a, cross(b, c)));
    vW = w;
    vC = bones[i + 3];
    gl_Position = mvp * vec4(w, 1.0);
}
"#;

const RIG_FS: &str = r#"
varying vec3 vN;
varying vec3 vW;
varying vec4 vC;
uniform vec3 sunDir;
uniform vec3 sunCol;
uniform vec3 shadeCol;
uniform vec3 skyCol;
uniform vec3 camPos;
uniform vec3 rimCol;
uniform vec3 fogCol;
uniform vec3 lampPos;
uniform vec3 lampCol;
uniform vec2 fogRange;
void main() {
    vec3 n = normalize(vN);
    vec3 up = normalize(vW);
    vec3 base = vC.rgb;
    float lit = smoothstep(-0.02, 0.07, dot(n, sunDir));
    float day = smoothstep(-0.28, 0.18, dot(up, sunDir));
    vec3 col = base * (mix(shadeCol, sunCol * 0.9, lit * day) + skyCol * (0.06 + 0.1 * (dot(n, up) * 0.5 + 0.5)));
    if (lampCol.r > 0.0) {
        col += lamp_light(base, n, lampPos - vW, lampCol);
    }
    float rim = 1.0 - max(dot(n, normalize(camPos - vW)), 0.0);
    col += rimCol * smoothstep(0.62, 0.74, rim) * lit * day * 0.22;
    col += base * vC.a;
    float f = fog_factor(camPos - vW, fogRange);
    FRAG = vec4(mix(col, fogCol, f * 0.4), 1.0);
}
"#;

const RIG_OUTLINE_VS: &str = r#"
uniform float width;
void main() {
    int i = int(vertexTexCoord.x + 0.5) * 4;
    vec4 r0 = bones[i];
    vec4 r1 = bones[i + 1];
    vec4 r2 = bones[i + 2];
    vec3 p = vertexPosition;
    vec3 d = vec3(dot(r0.xyz, p), dot(r1.xyz, p), dot(r2.xyz, p));
    vec3 w = d + vec3(r0.w, r1.w, r2.w);
    vec4 c = mvp * vec4(w, 1.0);
    vec4 c2 = mvp * vec4(w + normalize(d) * 0.05, 1.0);
    gl_Position = expand_outline(c, c2, width);
}
"#;

const SKIN_VS: &str = r#"
attribute vec3 vertexPosition;
attribute vec3 vertexNormal;
attribute vec2 vertexTexCoord;
uniform mat4 mvp;
uniform mat4 matModel;
varying vec3 vN;
varying vec3 vW;
varying vec2 vUV;
void main() {
    vW = (matModel * vec4(vertexPosition, 1.0)).xyz;
    vN = (matModel * vec4(vertexNormal, 0.0)).xyz;
    vUV = vertexTexCoord;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"#;

const SKIN_FS: &str = r#"
varying vec3 vN;
varying vec3 vW;
varying vec2 vUV;
uniform sampler2D texture0;
uniform vec4 colDiffuse;
uniform vec3 sunDir;
uniform vec3 sunCol;
uniform vec3 shadeCol;
uniform vec3 skyCol;
uniform vec3 camPos;
uniform vec3 rimCol;
uniform vec3 fogCol;
uniform vec3 lampPos;
uniform vec3 lampCol;
uniform vec2 fogRange;
void main() {
    vec3 n = normalize(vN);
    vec3 up = normalize(vW);
    vec3 base = texture2D(texture0, vUV).rgb * colDiffuse.rgb;
    float lit = smoothstep(-0.02, 0.07, dot(n, sunDir));
    float day = smoothstep(-0.28, 0.18, dot(up, sunDir));
    vec3 col = base * (mix(shadeCol, sunCol * 0.95, lit * day) + skyCol * (0.08 + 0.12 * (dot(n, up) * 0.5 + 0.5)));
    if (lampCol.r > 0.0) {
        col += lamp_light(base, n, lampPos - vW, lampCol);
    }
    float rim = 1.0 - max(dot(n, normalize(camPos - vW)), 0.0);
    col += rimCol * smoothstep(0.6, 0.72, rim) * (0.25 + 0.75 * lit * day) * 0.3;
    float f = fog_factor(camPos - vW, fogRange);
    FRAG = vec4(mix(col, fogCol, f * 0.4), 1.0);
}
"#;

const OUTLINE_VS: &str = r#"
attribute vec3 vertexPosition;
attribute vec3 vertexNormal;
uniform mat4 mvp;
uniform float width;
uniform float radial;
void main() {
    vec3 n = radial > 0.5 ? vertexPosition : vertexNormal;
    vec4 c = mvp * vec4(vertexPosition, 1.0);
    vec4 c2 = mvp * vec4(vertexPosition + normalize(n) * 0.05, 1.0);
    gl_Position = expand_outline(c, c2, width);
}
"#;

const OUTLINE_FS: &str = r#"
uniform vec4 colDiffuse;
void main() {
    FRAG = vec4(colDiffuse.rgb, 1.0);
}
"#;

const BRIGHT_FS: &str = r#"
varying vec2 fragTexCoord;
uniform sampler2D texture0;
uniform float threshold;
void main() {
    vec3 c = texture2D(texture0, fragTexCoord).rgb;
    float l = max(c.r, max(c.g, c.b));
    FRAG = vec4(c * smoothstep(threshold, threshold + 0.25, l), 1.0);
}
"#;

const BLUR_FS: &str = r#"
varying vec2 fragTexCoord;
uniform sampler2D texture0;
uniform vec2 dir;
void main() {
    vec3 c = texture2D(texture0, fragTexCoord).rgb * 0.227;
    c += texture2D(texture0, fragTexCoord + dir * 1.385).rgb * 0.316;
    c += texture2D(texture0, fragTexCoord - dir * 1.385).rgb * 0.316;
    c += texture2D(texture0, fragTexCoord + dir * 3.231).rgb * 0.070;
    c += texture2D(texture0, fragTexCoord - dir * 3.231).rgb * 0.070;
    FRAG = vec4(c, 1.0);
}
"#;

const PRESENT_FX1_FS: &str = r#"
varying vec2 fragTexCoord;
uniform sampler2D texture0;
uniform sampler2D paper;
uniform float flash;
void main() {
    vec2 uv = fragTexCoord;
    vec2 d = uv - vec2(0.5);
    vec3 c = texture2D(texture0, uv).rgb;
    float p = texture2D(paper, uv * vec2(9.0, 6.75)).r;
    c *= (1.0 + (p - 0.5) * 0.08) * (1.0 - 0.42 * smoothstep(0.16, 0.6, dot(d, d)));
    c *= vec3(1.018, 1.0, 0.97);
    c = mix(c, vec3(1.0), flash);
    FRAG = vec4(c, 1.0);
}
"#;

const COMPOSITE_FS: &str = r#"
varying vec2 fragTexCoord;
uniform sampler2D texture0;
uniform sampler2D bloom;
uniform sampler2D paper;
uniform float bloomAmt;
uniform float aberr;
uniform float warp;
uniform float flash;
uniform float vignette;
uniform float paperAmt;
void main() {
    vec2 uv = fragTexCoord;
    vec2 d = uv - vec2(0.5);
    float r2 = dot(d, d);
    vec3 c;
    if (warp > 0.001) {
        if (WARP_TAPS <= 3) {
            vec3 c0 = texture2D(texture0, uv).rgb;
            vec3 c1 = texture2D(texture0, vec2(0.5) + d * (1.0 - warp * 0.07)).rgb;
            vec3 c2 = texture2D(texture0, vec2(0.5) + d * (1.0 - warp * 0.14)).rgb;
            c = (c0 + c1 + c2) * 0.3333;
            if (aberr > 0.001) {
                c.r = mix(c.r, c0.r, 0.55 * aberr);
                c.b = mix(c.b, c2.b, 0.55 * aberr);
            }
        } else {
            c = vec3(0.0);
            for (int i = 0; i < WARP_TAPS; i++) {
                float k = 1.0 - warp * WARP_STEP * float(i);
                c += texture2D(texture0, vec2(0.5) + d * k).rgb;
            }
            c /= float(WARP_TAPS);
            if (aberr > 0.001) {
                vec2 o = d * aberr * 0.03;
                c.r = mix(c.r, texture2D(texture0, uv + o).r, 0.85);
                c.b = mix(c.b, texture2D(texture0, uv - o).b, 0.85);
            }
        }
    } else {
        c = texture2D(texture0, uv).rgb;
        if (aberr > 0.001) {
            vec2 o = d * aberr * 0.03;
            c.r = mix(c.r, texture2D(texture0, uv + o).r, 0.85);
            c.b = mix(c.b, texture2D(texture0, uv - o).b, 0.85);
        }
    }
    if (bloomAmt > 0.0) {
        c += texture2D(bloom, uv).rgb * bloomAmt;
    }
    if (paperAmt > 0.0 && (WARP_TAPS > 3 || warp <= 0.02)) {
        float p = texture2D(paper, uv * vec2(9.0, 6.75)).r;
        c *= 1.0 + (p - 0.5) * 0.08 * paperAmt;
        c = mix(c, c * vec3(1.03, 1.0, 0.95), paperAmt * 0.6);
    }
    c *= 1.0 - vignette * smoothstep(0.16, 0.6, r2);
    c = mix(c, vec3(1.0), flash);
    FRAG = vec4(c, 1.0);
}
"#;

#[test]
fn all_ten_little_prince_shaders_compile_and_link_verbatim() {
    let pairs: Vec<(&str, String, String, usize, u8, usize, bool)> = vec![
        (
            "lit",
            format!("{VS_HEAD}{LIT_VS}"),
            format!("{FS_HEAD}{LIGHTING_GLSL}{LIT_FS}"),
            3,
            3,
            0,
            false,
        ),
        (
            "litv",
            format!("{VS_HEAD}{LIGHTING_GLSL}{LITV_VS}"),
            format!("{FS_HEAD}{LITV_FS}"),
            4,
            1,
            0,
            true,
        ),
        (
            "rig",
            format!("{VS_HEAD}{RIG_HEAD}{RIG_VS}"),
            format!("{FS_HEAD}{LIGHTING_GLSL}{RIG_FS}"),
            3,
            3,
            0,
            true,
        ),
        (
            "rig_outline",
            format!("{VS_HEAD}{OUTLINE_GLSL}{RIG_HEAD}{RIG_OUTLINE_VS}"),
            format!("{FS_HEAD}{OUTLINE_FS}"),
            2,
            0,
            0,
            true,
        ),
        (
            "skin",
            format!("{VS_HEAD}{SKIN_VS}"),
            format!("{FS_HEAD}{LIGHTING_GLSL}{SKIN_FS}"),
            3,
            3,
            1,
            false,
        ),
        (
            "outline",
            format!("{VS_HEAD}{OUTLINE_GLSL}{OUTLINE_VS}"),
            format!("{FS_HEAD}{OUTLINE_FS}"),
            2,
            0,
            0,
            false,
        ),
        (
            "bright",
            RAYLIB_DEFAULT_VS.to_string(),
            format!("{FS_HEAD}{BRIGHT_FS}"),
            2,
            1,
            1,
            false,
        ),
        (
            "blur",
            RAYLIB_DEFAULT_VS.to_string(),
            format!("{FS_HEAD}{BLUR_FS}"),
            2,
            1,
            1,
            false,
        ),
        (
            "present_fx1",
            RAYLIB_DEFAULT_VS.to_string(),
            format!("{FS_HEAD}{PRESENT_FX1_FS}"),
            2,
            1,
            2,
            false,
        ),
        (
            "composite_lod3",
            RAYLIB_DEFAULT_VS.to_string(),
            format!("{FS_HEAD}#define WARP_TAPS 3\n#define WARP_STEP 0.08\n{COMPOSITE_FS}"),
            2,
            1,
            3,
            false,
        ),
    ];

    for (name, vs_src, fs_src, want_attrs, want_streams, want_samplers, want_ubuf) in pairs {
        let vs = compile_general_shader(Stage::Vertex, &vs_src)
            .unwrap_or_else(|e| panic!("{name} VS failed: {e}"));
        let fs = compile_general_shader(Stage::Fragment, &fs_src)
            .unwrap_or_else(|e| panic!("{name} FS failed: {e}"));
        let prog = link(&vs, &fs).unwrap_or_else(|e| panic!("{name} link failed: {e}"));

        assert!(prog.is_general(), "{name} should be general");
        assert_eq!(
            prog.general_attributes().len(),
            want_attrs,
            "{name} attrs: {:?}",
            prog.general_attributes()
        );
        assert_eq!(prog.general_streams(), want_streams, "{name} streams");
        assert_eq!(prog.sampler_count(), want_samplers, "{name} samplers");
        assert_eq!(prog.uses_uniform_buffer(), want_ubuf, "{name} ubuf");

        let values = vec![0.25f32; prog.uniform_words()];
        let mut buf = [0u32; 64];
        let vn = prog
            .push_into_with_ubuf(Stage::Vertex, [640, 480], &values, 0x1_2345_6780, &mut buf)
            .unwrap_or_else(|e| panic!("{name} VS push failed: {e}"));
        let fn_ = prog
            .push_into_with_ubuf(
                Stage::Fragment,
                [640, 480],
                &values,
                0x1_2345_6780,
                &mut buf,
            )
            .unwrap_or_else(|e| panic!("{name} FS push failed: {e}"));
        assert!(vn <= 64 && vn.is_multiple_of(2), "{name} VS push={vn}");
        assert!(fn_ <= 64 && fn_.is_multiple_of(2), "{name} FS push={fn_}");
        eprintln!(
            "{name:14}: attrs={} streams={} samplers={} ubuf={} words={} vs={}B ({}w) fs={}B ({}t, {}w)",
            prog.general_attributes().len(),
            prog.general_streams(),
            prog.sampler_count(),
            prog.uses_uniform_buffer(),
            prog.uniform_words(),
            prog.fragment_entry(),
            vn,
            prog.fragment_end() - prog.fragment_entry(),
            prog.fragment_tuples(),
            fn_,
        );
    }
}
