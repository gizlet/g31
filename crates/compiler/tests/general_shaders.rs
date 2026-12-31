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

#[test]
fn ppsspp_3d_and_skinned_shaders_compile() {
    let vs_182 = r#"#version 310 es
precision highp float;
#define splat3(x) vec3(x)
#define mul(x, y) ((x) * (y))
in vec3 position;
uniform vec4 u_xywh;
uniform float u_NaN;
uniform highp vec2 u_minZmaxZ;
uniform vec2 u_rasterOffset;
uniform vec3 u_vpScale;
uniform vec3 u_vpOffset;
uniform mat4 u_proj;
uniform mat4 u_world;
uniform mat4 u_view;
uniform vec4 u_uvscaleoffset;
uniform lowp vec4 u_matambientalpha;
uniform highp vec2 u_fogcoef;
out lowp vec4 v_color0;
out mediump vec3 v_texcoord;
out mediump float v_fogdepth;
void main() {
  vec3 worldpos = mul(vec4(position, 1.0), u_world).xyz;
  vec4 viewPos = vec4(mul(vec4(worldpos, 1.0), u_view).xyz, 1.0);
  vec4 outPos = mul(u_proj, viewPos);
  float recip = 1.0 / outPos.w;
  outPos.xyz = (outPos.xyz * u_vpScale.xyz) * recip + u_vpOffset.xyz;
  v_color0 = u_matambientalpha;
  v_texcoord = splat3(0.0);
  v_fogdepth = (viewPos.z + u_fogcoef.x) * u_fogcoef.y;
  outPos.xy = (((outPos.xy + u_xywh.xy) * u_xywh.zw) - vec2(1.0, 1.0)) * outPos.w;
  gl_Position = outPos;
}
"#;
    let fs_182 = r#"#version 310 es
precision lowp float;
in lowp vec4 v_color0;
uniform vec3 u_fogcolor;
in mediump float v_fogdepth;
out vec4 fragColor0;
void main() {
  vec4 v = v_color0;
  float fogCoef = clamp(v_fogdepth, 0.0, 1.0);
  v.rgb = mix(u_fogcolor, v.rgb, fogCoef);
  fragColor0 = v;
}
"#;
    let vs_skin6 = r#"#version 310 es
precision highp float;
#define mul(x, y) ((x) * (y))
in vec3 position;
in vec3 normal;
in vec2 texcoord;
in vec4 w1;
in vec4 w2;
uniform vec4 u_xywh;
uniform float u_NaN;
uniform highp vec2 u_minZmaxZ;
uniform vec2 u_rasterOffset;
uniform vec3 u_vpScale;
uniform vec3 u_vpOffset;
uniform mat4 u_proj;
uniform mat4 u_world;
uniform mat4 u_view;
uniform vec4 u_uvscaleoffset;
uniform mat4 u_bone0;
uniform mat4 u_bone1;
uniform mat4 u_bone2;
uniform mat4 u_bone3;
uniform mat4 u_bone4;
uniform mat4 u_bone5;
uniform vec3 u_ambient;
uniform vec4 u_matdiffuse;
uniform vec4 u_matambientalpha;
uniform vec3 u_lightpos0;
uniform vec3 u_lightdiffuse0;
uniform vec3 u_lightpos1;
uniform vec3 u_lightdiffuse1;
uniform highp vec2 u_fogcoef;
out lowp vec4 v_color0;
out mediump vec3 v_texcoord;
out mediump float v_fogdepth;
void main() {
  vec3 skinnedpos = mul(vec4(position, 1.0), u_bone0).xyz * w1.x;
  vec3 skinnednrm = mul(vec4(normal, 0.0), u_bone0).xyz * w1.x;
  skinnedpos += mul(vec4(position, 1.0), u_bone1).xyz * w1.y;
  skinnednrm += mul(vec4(normal, 0.0), u_bone1).xyz * w1.y;
  skinnedpos += mul(vec4(position, 1.0), u_bone2).xyz * w1.z;
  skinnednrm += mul(vec4(normal, 0.0), u_bone2).xyz * w1.z;
  skinnedpos += mul(vec4(position, 1.0), u_bone3).xyz * w1.w;
  skinnednrm += mul(vec4(normal, 0.0), u_bone3).xyz * w1.w;
  skinnedpos += mul(vec4(position, 1.0), u_bone4).xyz * w2.x;
  skinnednrm += mul(vec4(normal, 0.0), u_bone4).xyz * w2.x;
  skinnedpos += mul(vec4(position, 1.0), u_bone5).xyz * w2.y;
  skinnednrm += mul(vec4(normal, 0.0), u_bone5).xyz * w2.y;
  vec3 worldpos = mul(vec4(skinnedpos, 1.0), u_world).xyz;
  vec3 wn = normalize(mul(vec4(skinnednrm, 0.0), u_world).xyz);
  vec4 viewPos = vec4(mul(vec4(worldpos, 1.0), u_view).xyz, 1.0);
  vec4 outPos = mul(u_proj, viewPos);
  vec3 l0 = normalize(u_lightpos0 - worldpos);
  vec3 l1 = normalize(u_lightpos1 - worldpos);
  vec3 c = u_ambient * u_matambientalpha.rgb
         + max(dot(wn, l0), 0.0) * u_lightdiffuse0 * u_matdiffuse.rgb
         + max(dot(wn, l1), 0.0) * u_lightdiffuse1 * u_matdiffuse.rgb;
  v_color0 = vec4(clamp(c, 0.0, 1.0), u_matambientalpha.a);
  v_texcoord = vec3(texcoord * u_uvscaleoffset.xy + u_uvscaleoffset.zw, 1.0);
  v_fogdepth = (viewPos.z + u_fogcoef.x) * u_fogcoef.y;
  gl_Position = outPos;
}
"#;
    let fs_342 = r#"#version 310 es
precision lowp float;
uniform sampler2D tex;
uniform vec2 u_texNoAlphaMul;
uniform float u_texLodBias;
in lowp vec4 v_color0;
uniform vec3 u_fogcolor;
in mediump float v_fogdepth;
in mediump vec3 v_texcoord;
out vec4 fragColor0;
void main() {
  vec4 t = texture(tex, v_texcoord.xy, u_texLodBias);
  vec4 p = v_color0;
  t.a = max(t.a, u_texNoAlphaMul.x);
  vec4 v = p * t;
  v.rgb = clamp(v.rgb * u_texNoAlphaMul.y, 0.0, 1.0);
  float fogCoef = clamp(v_fogdepth, 0.0, 1.0);
  v.rgb = mix(u_fogcolor, v.rgb, fogCoef);
  fragColor0 = v;
}
"#;

    let vs_260 = r#"#version 310 es
precision highp float;
#define splat3(x) vec3(x)
#define mul(x, y) ((x) * (y))
in vec4 position;
in highp float fog;
in vec2 texcoord;
in lowp vec4 color0;
uniform vec4 u_xywh;
uniform float u_NaN;
uniform highp vec2 u_minZmaxZ;
uniform highp vec2 u_fogcoef;
out lowp vec4 v_color0;
out mediump vec3 v_texcoord;
out mediump float v_fogdepth;
void main() {
  bool zClipped = false;
  v_texcoord = vec3(texcoord, 1.0);
  v_color0 = color0;
  v_fogdepth = fog;
  vec4 outPos = position;
  outPos.z = floor(outPos.z * 8.0 + 0.5) * 0.125;
  outPos.w = uintBitsToFloat((floatBitsToUint(outPos.w) + 128u) & 4294967040u);
  outPos.xy = (((outPos.xy + u_xywh.xy) * u_xywh.zw) - vec2(1.0, 1.0)) * outPos.w;
  outPos.z *= outPos.w * (1.0 / 65536.0);
  gl_Position = outPos;
  gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;
}
"#;
    let fs_260 = r#"#version 310 es
#define DISCARD discard
precision lowp float;
precision highp int;
#define splat3(x) vec3(x)
#define mul(x, y) ((x) * (y))
uniform sampler2D tex;
uniform vec2 u_texNoAlphaMul;
uniform vec3 u_blendFixA;
uniform vec3 u_blendFixB;
uniform vec4 u_texclamp;
uniform vec2 u_texclampoff;
uniform uint u_alphacolorref;
uniform uint u_alphacolormask;
uniform float u_texLodBias;
in lowp vec4 v_color0;
in mediump float v_fogdepth;
in mediump vec3 v_texcoord;
int roundAndScaleTo255i(in float x) { return int(floor(x * 255.0 + 0.5)); }
out vec4 fragColor0;
void main() {
  vec2 fixedcoord = vec2((clamp(v_texcoord.x, u_texclamp.z, u_texclamp.x - u_texclamp.z) + u_texclampoff.x), (clamp(v_texcoord.y, u_texclamp.w, u_texclamp.y - u_texclamp.w) + u_texclampoff.y));
  vec4 t = texture(tex, fixedcoord.xy, u_texLodBias);
  vec4 p = v_color0;
  t.a = max(t.a, u_texNoAlphaMul.x);
  vec4 v = p * t;
  v.rgb = clamp(v.rgb * u_texNoAlphaMul.y, 0.0, 1.0);
  if ((roundAndScaleTo255i(v.a) & int(u_alphacolormask >> 0x18u)) != int(u_alphacolorref >> 0x18u)) DISCARD;
  mediump vec3 fixA2 = u_blendFixA;
  mediump vec3 fixB2 = u_blendFixB;
  mediump vec3 srcTerm = v.rgb;
  fixA2 = floor(fixA2 * 510.0 + 0.5) + 1.0;
  fixB2 = floor(fixB2 * 510.0 + 0.5) + 1.0;
  srcTerm = floor((floor(srcTerm * 255.0 + 0.01) + 0.5) * (fixA2 / 512.0));
  v.rgb = (srcTerm - 0.5 + fixB2 / 1024.0) / 255.0;
  fragColor0 = v;
}
"#;
    let vs_342 = r#"#version 310 es
precision highp float;
#define splat3(x) vec3(x)
#define mul(x, y) ((x) * (y))
in vec4 position;
in highp float fog;
in vec2 texcoord;
in lowp vec4 color0;
uniform vec4 u_xywh;
uniform float u_NaN;
uniform highp vec2 u_minZmaxZ;
uniform vec2 u_rasterOffset;
uniform highp vec2 u_fogcoef;
out lowp vec4 v_color0;
out mediump vec3 v_texcoord;
out mediump float v_fogdepth;
void main() {
  bool zClipped = false;
  v_texcoord = vec3(texcoord, 1.0);
  v_color0 = color0;
  v_fogdepth = fog;
  vec4 outPos = position;
  if (!zClipped && (outPos.x < 0.0 || outPos.y < 0.0 || outPos.x >= 4096.0 || outPos.y >= 4096.0 || outPos.w < -1.0)) {
    outPos = vec4(u_NaN, u_NaN, u_NaN, u_NaN);
  }
  outPos.xy -= u_rasterOffset.xy;
  outPos.z = floor(outPos.z * 8.0 + 0.5) * 0.125;
  outPos.w = uintBitsToFloat((floatBitsToUint(outPos.w) + 128u) & 4294967040u);
  outPos.xy = (((outPos.xy + u_xywh.xy) * u_xywh.zw) - vec2(1.0, 1.0)) * outPos.w;
  outPos.z *= outPos.w * (1.0 / 65536.0);
  gl_Position = outPos;
  gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;
}
"#;

    for (name, vs_s, fs_s) in [
        ("pp_hwx_simple", vs_182, fs_182),
        ("pp_skin6_lit", vs_skin6, fs_342),
        ("pp_260_real", vs_260, fs_260),
        ("pp_342_real", vs_342, fs_342),
    ] {
        let mut vs = compile_general_shader(Stage::Vertex, vs_s).expect(name);
        let mut fs = compile_general_shader(Stage::Fragment, fs_s).expect(name);
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let prog = link(&vs, &fs).unwrap_or_else(|e| panic!("{name} link failed: {e}"));
        eprintln!(
            "PP {name:14}: total={}B vs={}B fs={}B({}) vs_push={} fs_push={} words={} ubuf={} idvs={} vs_wide={}",
            prog.code().len(),
            prog.fragment_entry(),
            prog.fragment_end() - prog.fragment_entry(),
            prog.fragment_tuples(),
            prog.vertex_push_pairs() * 2,
            prog.fragment_push_pairs() * 2,
            prog.uniform_words(),
            prog.uses_uniform_buffer(),
            prog.idvs_entries().is_some(),
            prog.fragment_config().vs_wide_regs,
        );
    }
}

#[test]
fn balanced_reduction_fits_narrow_fragment_registers() {
    // Source order keeps all 32 leaf results live until the first reduction.
    let mut src = String::from(
        "#version 300 es\nprecision highp float;\nin vec2 fragTexCoord;\nout vec4 color;\nvoid main() {\n",
    );
    let mut names = Vec::new();
    for i in 0..32 {
        src.push_str(&format!("float p{i} = min(fragTexCoord.x, {i}.25);\n"));
        names.push(format!("p{i}"));
    }
    while names.len() > 1 {
        names = names
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| format!("({} + {})", pair[0], pair[1]))
            .collect();
    }
    src.push_str(&format!("color = vec4({});\n}}", names[0]));
    let vs = compile_general_shader(Stage::Vertex, RAYLIB_DEFAULT_VS).unwrap();
    let fs = compile_general_shader(Stage::Fragment, &src).unwrap();
    let program = link(&vs, &fs).unwrap();
    assert!(!program.fragment_config().fs_wide_regs);
    assert!(program.fragment_tuples() >= 32);
}

#[test]
fn direct_varying_sample_precedes_independent_lighting() {
    let vs = compile_general_shader(Stage::Vertex, RAYLIB_DEFAULT_VS).unwrap();
    let src = r#"#version 300 es
precision highp float;
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D tex;
out vec4 color;
void main() {
    vec3 n = normalize(fragColor.rgb);
    float light = max(dot(n, vec3(0.2, 0.5, 0.1)), 0.0);
    color = texture(tex, fragTexCoord) * light;
}
"#;
    let fs = compile_general_shader(Stage::Fragment, src).unwrap();
    let program = link(&vs, &fs).unwrap();
    assert_ne!(program.fragment_config().message_preload, 0);
    let offset = program.fragment_entry();
    let first = u128::from_le_bytes(program.code()[offset..offset + 16].try_into().unwrap());
    // The UV varying is preloaded. The first clause issues TEX, then the
    // second issues LD_VAR for the independent color calculation.
    assert_eq!(program.fragment_config().message_preload_2, 0);
    assert_eq!((first >> 118) & 31, 3);
    assert_eq!((first >> 123) & 31, 1);
    assert_eq!((first >> 107) & 63, 0);
}

#[test]
fn vs_uint_ubershader_specializes_and_shrinks() {
    let vs_src = r#"#version 310 es
precision highp float;
in vec3 a_pos;
in vec3 a_nrm;
in vec2 a_uv;
in vec4 a_col;
uniform mat4 u_world;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform uint u_flags;
uniform vec3 u_lpos0;
uniform vec3 u_latt0;
uniform vec3 u_ldir0;
uniform vec3 u_ldiff0;
uniform vec3 u_lspec0;
uniform vec3 u_lpos1;
uniform vec3 u_latt1;
uniform vec3 u_ldir1;
uniform vec3 u_ldiff1;
uniform vec3 u_lspec1;
uniform vec3 u_lpos2;
uniform vec3 u_latt2;
uniform vec3 u_ldir2;
uniform vec3 u_ldiff2;
uniform vec3 u_lspec2;
uniform vec3 u_lpos3;
uniform vec3 u_latt3;
uniform vec3 u_ldir3;
uniform vec3 u_ldiff3;
uniform vec3 u_lspec3;
uniform vec4 u_amb;
out vec4 v_col;
out vec2 v_uv;
vec3 eval_light(vec3 wp, vec3 wn, vec3 lp, vec3 la, vec3 ld, vec3 ldiff, vec3 lspec, uint mode) {
    vec3 tl = lp;
    float sc = 1.0;
    if ((mode & 3u) != 0u) {
        tl = lp - wp;
        float d2 = dot(tl, tl);
        float invd = inversesqrt(d2);
        float dist = d2 * invd;
        tl *= invd;
        sc = clamp(1.0 / dot(la, vec3(1.0, dist, d2)), 0.0, 1.0);
        if ((mode & 3u) == 2u) {
            float ang = max(dot(ld, tl), 0.0);
            sc *= ang * ang;
        }
    }
    float ndl = max(dot(tl, wn), 0.0);
    vec3 res = ldiff * ndl * sc;
    if (((mode >> 2u) & 1u) != 0u && ndl > 0.0) {
        vec3 hv = normalize(tl + vec3(0.0, 0.0, 1.0));
        float sp = max(dot(hv, wn), 0.0);
        res += lspec * (sp * sp * sp * sp) * sc;
    }
    return res;
}
void main() {
    vec3 wp = (u_world * vec4(a_pos, 1.0)).xyz;
    vec3 wn = normalize((u_world * vec4(a_nrm, 0.0)).xyz);
    vec4 vp = u_view * vec4(wp, 1.0);
    gl_Position = u_proj * vp;
    vec3 acc = ((u_flags & (1u << 20u)) != 0u) ? a_col.rgb : u_amb.rgb;
    if ((u_flags & 1u) != 0u) acc += eval_light(wp, wn, u_lpos0, u_latt0, u_ldir0, u_ldiff0, u_lspec0, (u_flags >> 4u) & 7u);
    if ((u_flags & 2u) != 0u) acc += eval_light(wp, wn, u_lpos1, u_latt1, u_ldir1, u_ldiff1, u_lspec1, (u_flags >> 8u) & 7u);
    if ((u_flags & 4u) != 0u) acc += eval_light(wp, wn, u_lpos2, u_latt2, u_ldir2, u_ldiff2, u_lspec2, (u_flags >> 12u) & 7u);
    if ((u_flags & 8u) != 0u) acc += eval_light(wp, wn, u_lpos3, u_latt3, u_ldir3, u_ldiff3, u_lspec3, (u_flags >> 16u) & 7u);
    v_col = vec4(acc, a_col.a);
    v_uv = a_uv;
}
"#;
    let fs_src = r#"#version 310 es
precision mediump float;
in vec4 v_col;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 o_col;
void main() { o_col = texture(u_tex, v_uv) * v_col; }
"#;
    let mut vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let base = link(&vs, &fs).unwrap();
    let spec = base
        .vs_spec_uniform()
        .expect("should detect u_flags control uniform");
    // Specialize for 1 directional light (u_flags = 1u).
    let mut vs1 = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    vs1.enable_fast_opt();
    vs1.set_vs_const_specs(vec![(spec.vs_uniform_idx, spec.unsigned, 1u32)]);
    let p1 = link(&vs1, &fs).unwrap();
    eprintln!(
        "UBER base: vs={}B ubuf={} wide={} idvs={} | spec(1u): vs={}B ubuf={} wide={} idvs={}",
        base.fragment_entry(),
        base.uses_uniform_buffer(),
        base.fragment_config().vs_wide_regs,
        base.idvs_entries().is_some(),
        p1.fragment_entry(),
        p1.uses_uniform_buffer(),
        p1.fragment_config().vs_wide_regs,
        p1.idvs_entries().is_some(),
    );
    assert!(p1.fragment_entry() * 2 < base.fragment_entry());
    assert!(!p1.uses_uniform_buffer());
    assert!(!p1.fragment_config().vs_wide_regs);
    assert!(p1.idvs_entries().is_some());
}

#[test]
fn little_prince_shaders_compile_and_validate() {
    use g31_bifrost::triangle::{Addresses, GEOMETRY_BYTES, SampleMode, Stages, Triangle};
    let vs_hdr =
        "#version 300 es\n#define attribute in\n#define varying out\n#define texture2D texture\n";
    let fs_hdr = "#version 300 es\nprecision mediump float;\n#define varying in\n#define texture2D texture\nout vec4 fragOut;\n#define FRAG fragOut\n";
    let lighting = r#"
vec3 lamp_light(vec3 base, vec3 n, vec3 l, vec3 color) {
    float ld = length(l);
    float lamp = max(0.0, 1.0 - ld / 2.3);
    return base * color * lamp * lamp * (0.35 + 0.65 * max(dot(n, l / max(ld, 0.001)), 0.0));
}
float fog_factor(vec3 delta, vec2 range) {
    return clamp((length(delta) - range.x) / (range.y - range.x), 0.0, 1.0);
}
"#;
    let outline_fn = r#"
vec4 expand_outline(vec4 c, vec4 c2, float width) {
    vec2 s = c2.xy / c2.w - c.xy / c.w;
    float l = length(s);
    s = l > 0.000001 ? s / l : vec2(0.0);
    c.xy += s * width * vec2(2.0 / 640.0, 2.0 / 480.0) * c.w;
    return c;
}
"#;
    let lit_vs = format!(
        "{vs_hdr}attribute vec3 vertexPosition;\nattribute vec3 vertexNormal;\nattribute vec4 vertexColor;\nuniform mat4 mvp;\nuniform mat4 matModel;\nvarying vec3 vN;\nvarying vec3 vW;\nvarying vec4 vC;\nvoid main(){{vW=(matModel*vec4(vertexPosition,1.0)).xyz;vN=(matModel*vec4(vertexNormal,0.0)).xyz;vC=vertexColor;gl_Position=mvp*vec4(vertexPosition,1.0);}}"
    );
    let lit_fs = format!(
        "{fs_hdr}{lighting}varying vec3 vN;\nvarying vec3 vW;\nvarying vec4 vC;\nuniform vec4 colDiffuse;\nuniform vec3 sunDir;\nuniform vec3 sunCol;\nuniform vec3 shadeCol;\nuniform vec3 skyCol;\nuniform vec3 camPos;\nuniform vec3 rimCol;\nuniform vec3 fogCol;\nuniform vec3 lampPos;\nuniform vec3 lampCol;\nuniform vec2 fogRange;\nuniform float emissive;\nuniform float fresnel;\nvoid main(){{vec3 n=normalize(vN);vec3 up=normalize(vW);vec3 base=vC.rgb*colDiffuse.rgb;float ndl=dot(n,sunDir);float lit=smoothstep(-0.02,0.07,ndl);float day=smoothstep(-0.28,0.18,dot(up,sunDir));vec3 light=mix(shadeCol,sunCol*0.9,lit*day)+skyCol*(0.06+0.1*(dot(n,up)*0.5+0.5));vec3 col=base*light;if(lampCol.r>0.0){{col+=lamp_light(base,n,lampPos-vW,lampCol);}}vec3 v=normalize(camPos-vW);float rim=1.0-max(dot(n,v),0.0);col+=rimCol*smoothstep(0.62,0.74,rim)*lit*day*0.22*vC.a;col+=base*emissive;float a=colDiffuse.a*vC.a;if(fresnel>0.0){{float fr=rim*rim;col+=vec3(1.0)*fresnel*fr*rim;a=clamp(a+fresnel*fr,0.0,1.0);}}float f=fog_factor(camPos-vW,fogRange);col=mix(col,fogCol,f*0.4);FRAG=vec4(col,a);}}"
    );
    let litv_vs = format!(
        "{vs_hdr}{lighting}attribute vec3 vertexPosition;\nattribute vec3 vertexNormal;\nattribute vec2 vertexTexCoord;\nattribute vec4 vertexColor;\nuniform mat4 mvp;\nuniform mat4 matModel;\nuniform float time;\nuniform vec3 pusher;\nuniform vec3 wind;\nuniform vec3 sunDir;\nuniform vec3 sunCol;\nuniform vec3 shadeCol;\nuniform vec3 skyCol;\nuniform vec3 camPos;\nuniform vec3 fogCol;\nuniform vec3 lampPos;\nuniform vec3 lampCol;\nuniform vec2 fogRange;\nvarying vec4 vC;\nvoid main(){{vec3 w=(matModel*vec4(vertexPosition,1.0)).xyz;vec3 off=vec3(0.0);float k=vertexTexCoord.x;if(k>0.0){{float s=sin(time*2.3+vertexTexCoord.y*6.2831+dot(w,vec3(0.9,0.4,0.7)));float g=sin(time*0.7+dot(w,vec3(0.2,0.5,0.3)))*0.5+0.5;off=wind*(0.03+0.06*s*g)*k;vec3 d=w-pusher;float dl=length(d);off+=d/max(dl,0.001)*k*0.2*max(0.0,1.0-dl/0.5);vec3 upw=normalize(w);off-=upw*dot(off,upw)*0.6;}}w+=off;vec3 n=normalize((matModel*vec4(vertexNormal,0.0)).xyz);vec3 up=normalize(w);vec3 base=vertexColor.rgb;float lit=smoothstep(-0.02,0.07,dot(n,sunDir));float day=smoothstep(-0.28,0.18,dot(up,sunDir));vec3 col=base*(mix(shadeCol,sunCol*0.9,lit*day)+skyCol*(0.06+0.1*(dot(n,up)*0.5+0.5)));if(lampCol.r>0.0){{col+=lamp_light(base,n,lampPos-w,lampCol);}}float f=fog_factor(camPos-w,fogRange);vC=vec4(mix(col,fogCol,f*f*0.85),vertexColor.a);gl_Position=mvp*vec4(vertexPosition+off,1.0);}}"
    );
    let litv_fs = format!("{fs_hdr}varying vec4 vC;\nvoid main(){{FRAG=vC;}}");
    let rig_head = "attribute vec3 vertexPosition;\nattribute vec3 vertexNormal;\nattribute vec2 vertexTexCoord;\nuniform mat4 mvp;\nuniform vec4 bones[256];\n";
    let rig_vs = format!(
        "{vs_hdr}{rig_head}varying vec3 vN;\nvarying vec3 vW;\nvarying vec4 vC;\nvoid main(){{int i=int(vertexTexCoord.x+0.5)*4;vec4 r0=bones[i];vec4 r1=bones[i+1];vec4 r2=bones[i+2];vec3 p=vertexPosition;vec3 w=vec3(dot(r0.xyz,p)+r0.w,dot(r1.xyz,p)+r1.w,dot(r2.xyz,p)+r2.w);vec3 a=vec3(r0.x,r1.x,r2.x);vec3 b=vec3(r0.y,r1.y,r2.y);vec3 c=vec3(r0.z,r1.z,r2.z);vec3 n=vertexNormal;vN=(cross(b,c)*n.x+cross(c,a)*n.y+cross(a,b)*n.z)*sign(dot(a,cross(b,c)));vW=w;vC=bones[i+3];gl_Position=mvp*vec4(w,1.0);}}"
    );
    let rig_fs = format!(
        "{fs_hdr}{lighting}varying vec3 vN;\nvarying vec3 vW;\nvarying vec4 vC;\nuniform vec3 sunDir;\nuniform vec3 sunCol;\nuniform vec3 shadeCol;\nuniform vec3 skyCol;\nuniform vec3 camPos;\nuniform vec3 rimCol;\nuniform vec3 fogCol;\nuniform vec3 lampPos;\nuniform vec3 lampCol;\nuniform vec2 fogRange;\nvoid main(){{vec3 n=normalize(vN);vec3 up=normalize(vW);vec3 base=vC.rgb;float lit=smoothstep(-0.02,0.07,dot(n,sunDir));float day=smoothstep(-0.28,0.18,dot(up,sunDir));vec3 col=base*(mix(shadeCol,sunCol*0.9,lit*day)+skyCol*(0.06+0.1*(dot(n,up)*0.5+0.5)));if(lampCol.r>0.0){{col+=lamp_light(base,n,lampPos-vW,lampCol);}}float rim=1.0-max(dot(n,normalize(camPos-vW)),0.0);col+=rimCol*smoothstep(0.62,0.74,rim)*lit*day*0.22;col+=base*vC.a;float f=fog_factor(camPos-vW,fogRange);FRAG=vec4(mix(col,fogCol,f*0.4),1.0);}}"
    );
    let rigo_vs = format!(
        "{vs_hdr}{rig_head}{outline_fn}uniform float width;\nvoid main(){{int i=int(vertexTexCoord.x+0.5)*4;vec4 r0=bones[i];vec4 r1=bones[i+1];vec4 r2=bones[i+2];vec3 p=vertexPosition;vec3 d=vec3(dot(r0.xyz,p),dot(r1.xyz,p),dot(r2.xyz,p));vec3 w=d+vec3(r0.w,r1.w,r2.w);vec4 c=mvp*vec4(w,1.0);vec4 c2=mvp*vec4(w+normalize(d)*0.05,1.0);gl_Position=expand_outline(c,c2,width);}}"
    );
    let outline_fs =
        format!("{fs_hdr}uniform vec4 colDiffuse;\nvoid main(){{FRAG=vec4(colDiffuse.rgb,1.0);}}");

    for (name, vs_src, fs_src) in [
        ("LIT", lit_vs.as_str(), lit_fs.as_str()),
        ("LITV", litv_vs.as_str(), litv_fs.as_str()),
        ("RIG", rig_vs.as_str(), rig_fs.as_str()),
        ("RIG_OUTLINE", rigo_vs.as_str(), outline_fs.as_str()),
    ] {
        let mut vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
        let mut fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let prog = link(&vs, &fs).unwrap();
        let vals = vec![0.0f32; prog.uniform_words()];
        let mut vp = [0u32; 64];
        let mut fp = [0u32; 64];
        let vn = prog
            .push_into_with_ubuf(Stage::Vertex, [448, 336], &vals, 0x1000_0000, &mut vp)
            .unwrap();
        let fn_ = prog
            .push_into_with_ubuf(Stage::Fragment, [448, 336], &vals, 0x1000_0000, &mut fp)
            .unwrap();
        let mut geom = [0u8; GEOMETRY_BYTES];
        let tri = Triangle {
            size: [448, 336],
            stride: 448 * 4,
            clear: [0; 4].into(),
            color: [255; 4],
            points: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        };
        let enc_res = tri.encode_linked_geometry_into(
            &mut geom,
            Addresses {
                geometry: 0x1000_0000,
                fragment: 0x2000_0000,
                code: 0x3000_0000,
                heap: 0x4000_0000,
                target: 0x5000_0000,
            },
            0x809,
            Stages {
                code: prog.code(),
                fragment_entry: prog.fragment_entry(),
                vertex_push: &vp[..vn],
                fragment_push: &fp[..fn_],
                varying: prog.varying().is_some(),
            },
            SampleMode::Single,
            2 << 20,
            false,
        );
        eprintln!(
            "LP {name:12}: vs={}B fs={}B code={}B vn={vn} fn={fn_} ubuf={} idvs={:?} wide={:?} vsw={} fsw={} spec={:?} enc={enc_res:?}",
            prog.fragment_entry(),
            prog.fragment_end() - prog.fragment_entry(),
            prog.code().len(),
            prog.uses_uniform_buffer(),
            prog.idvs_entries(),
            prog.idvs_wide(),
            prog.fragment_config().vs_wide_regs,
            prog.fragment_config().fs_wide_regs,
            prog.vs_spec_uniform().is_some(),
        );
        enc_res.unwrap();
    }
}

#[test]
fn fbfetch_es2_and_es3_compile_and_set_reads_tile() {
    let vs_es2 = r#"#version 100
attribute vec2 aPos;
attribute vec2 aUv;
varying vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}"#;
    let fs_es2 = r#"#version 100
#extension GL_EXT_shader_framebuffer_fetch : require
precision highp float;
varying vec2 vUv;
uniform vec4 uParams;
void main() {
    vec3 dst = gl_LastFragData[0].rgb;
    float a = vUv.x + uParams.x;
    vec3 src = vec3(a, vUv.y, 0.5);
    gl_FragColor = vec4(clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0), 1.0);
}"#;
    let vs2 = compile_general_shader(Stage::Vertex, vs_es2).unwrap();
    let fs2 = compile_general_shader(Stage::Fragment, fs_es2).unwrap();
    let prog2 = link(&vs2, &fs2).unwrap();
    assert!(prog2.reads_tile());
    assert!(prog2.fragment_config().reads_tile);

    let vs_es3 = r#"#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}"#;
    let fs_es3_nc = r#"#version 300 es
#extension GL_EXT_shader_framebuffer_fetch_non_coherent : require
precision highp float;
in vec2 vUv;
uniform vec4 uParams;
layout(noncoherent, location = 0) inout vec4 fragOut;
void main() {
    vec3 dst = fragOut.rgb;
    float a = vUv.x + uParams.x;
    vec3 src = vec3(a, vUv.y, 0.5);
    fragOut = vec4(clamp(dst * dst * 0.65 + src * (1.0 - dst * 0.5), 0.0, 1.0), 1.0);
}"#;
    let vs3 = compile_general_shader(Stage::Vertex, vs_es3).unwrap();
    let fs3 = compile_general_shader(Stage::Fragment, fs_es3_nc).unwrap();
    let prog3 = link(&vs3, &fs3).unwrap();
    assert!(prog3.reads_tile());
    assert!(prog3.fragment_config().reads_tile);
}

#[test]
fn blend_func_extended_and_frag_depth_ext_compile() {
    let vs2 = r#"#version 100
attribute vec2 aPos;
attribute vec2 aUv;
varying vec2 vUv;
void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }"#;
    let fs2_dual = r#"#version 100
#extension GL_EXT_blend_func_extended : require
precision highp float;
varying vec2 vUv;
void main() {
    gl_FragColor = vec4(vUv, 0.25, 0.5);
    gl_SecondaryFragColorEXT = vec4(1.0 - vUv.x, 1.0 - vUv.y, 0.75, 1.0);
}"#;
    let p2 = link(
        &compile_general_shader(Stage::Vertex, vs2).unwrap(),
        &compile_general_shader(Stage::Fragment, fs2_dual).unwrap(),
    )
    .unwrap();
    assert!(p2.dual_source());
    assert_eq!(p2.output_mask(), 1);

    let fs2_depth = r#"#version 100
#extension GL_EXT_frag_depth : require
precision highp float;
varying vec2 vUv;
void main() {
    gl_FragDepthEXT = vUv.x;
    gl_FragColor = vec4(vUv, 0.0, 1.0);
}"#;
    let p2d = link(
        &compile_general_shader(Stage::Vertex, vs2).unwrap(),
        &compile_general_shader(Stage::Fragment, fs2_depth).unwrap(),
    )
    .unwrap();
    assert!(p2d.writes_depth());

    let vs3 = r#"#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }"#;
    let fs3_dual = r#"#version 300 es
#extension GL_EXT_blend_func_extended : require
precision highp float;
in vec2 vUv;
layout(location = 0, index = 0) out vec4 fragOut0;
layout(location = 0, index = 1) out vec4 fragOut1;
void main() {
    fragOut0 = vec4(vUv, 0.25, 0.5);
    fragOut1 = vec4(1.0 - vUv.x, 1.0 - vUv.y, 0.75, 1.0);
}"#;
    let p3 = link(
        &compile_general_shader(Stage::Vertex, vs3).unwrap(),
        &compile_general_shader(Stage::Fragment, fs3_dual).unwrap(),
    )
    .unwrap();
    assert!(p3.dual_source());
    assert_eq!(p3.output_mask(), 1);

    let vs31 = r#"#version 310 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out vec2 vUv;
void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }"#;
    let fs3_unlocated_dual = r#"#version 310 es
#extension GL_EXT_blend_func_extended : require
#extension GL_EXT_shader_framebuffer_fetch : require
precision lowp float;
in vec2 vUv;
out vec4 fragColor0;
out vec4 fragColor1;
void main() {
    fragColor0 = vec4(vUv, 0.25, 0.5);
    fragColor1 = vec4(0.0, 0.0, 0.0, vUv.x);
}"#;
    let p3_bound = g31_compiler::graphics::link_with_indexed_targets(
        &compile_general_shader(Stage::Vertex, vs31).unwrap(),
        &compile_general_shader(Stage::Fragment, fs3_unlocated_dual).unwrap(),
        0,
        &[("fragColor0", 0, 0), ("fragColor1", 0, 1)],
        1,
    )
    .unwrap();
    assert!(p3_bound.dual_source());
    assert_eq!(p3_bound.output_mask(), 1);
}

#[test]
fn vector_alu_guard_specializes_both_arms() {
    let src = r#"#version 300 es
precision highp float;
in vec4 fragColor;
uniform float mode;
out vec4 color;
void main() {
    if (mode > 0.5) {
        vec4 a = fract(fragColor * vec4(1.25, 1.75, 2.25, 2.75));
        color = abs(a * 2.0 - 1.0) * 0.7 + 0.1;
    } else {
        vec4 b = fract(fragColor * vec4(3.25, 3.75, 4.25, 4.75));
        color = abs(b * 3.0 - 2.0) * 0.4 + 0.2;
    }
}
"#;
    let mut vs = compile_general_shader(Stage::Vertex, RAYLIB_DEFAULT_VS).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, src).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let base = link(&vs, &fs).unwrap();
    let [guard] = base.uniform_guards() else {
        panic!("expected a single shared guard");
    };
    for val in [0.0, 1.0] {
        fs.set_uniform_guard_specs(vec![(
            guard.slot,
            guard.cmp,
            guard.rhs_bits,
            guard.rhs_on_left,
            guard.eval(val),
        )]);
        let specialized = link(&vs, &fs).unwrap();
        assert!(specialized.uniform_guards().is_empty());
        assert!(specialized.fragment_tuples() < base.fragment_tuples());
    }
}

#[test]
fn many_distinct_samples_do_not_alias_coordinates_or_color_inputs() {
    let vs = compile_general_shader(Stage::Vertex, RAYLIB_DEFAULT_VS).unwrap();
    let mut src = String::from(
        "#version 300 es\nprecision highp float; in vec2 fragTexCoord; in vec4 fragColor; out vec4 color; uniform sampler2D tex; void main() { vec4 sum = fragColor;",
    );
    for i in 0..128 {
        src.push_str(&format!(
            "sum += texture(tex, fragTexCoord + vec2({i}.0, 0.0) * 0.01);\n"
        ));
    }
    let complete = format!("{src} color = sum * (gl_FragCoord.x * 0.00001); }}");
    let mut fs = compile_general_shader(Stage::Fragment, &complete).unwrap();
    fs.enable_fast_opt();
    let program = link(&vs, &fs).unwrap();
    assert_eq!(program.sampler_count(), 1);
    assert!(program.fragment_tuples() >= 128);
    src.push_str("color = sum + texture(tex, fragTexCoord.yx); }");
    assert!(compile_general_shader(Stage::Fragment, &src).is_err());
}

#[test]
fn shared_mul_reassoc_sum_factoring_preload2_and_vs_branch_shrink_lighting() {
    let lit_vs = format!("#version 100\n{LIT_VS}");
    let lit_fs = format!(
        "#version 100\nprecision mediump float;\n#define FRAG gl_FragColor\n{LIGHTING_GLSL}{LIT_FS}"
    );
    let mut vs = compile_general_shader(Stage::Vertex, &lit_vs).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, &lit_fs).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let base = link(&vs, &fs).unwrap();
    // Untextured multi-varying FS preloads both slot 0 and slot 1 in hardware.
    assert_eq!(
        base.fragment_config().message_preload,
        g31_bifrost::raster::FragmentConfig::ld_var(0, false, 3)
    );
    assert_eq!(
        base.fragment_config().message_preload_2,
        g31_bifrost::raster::FragmentConfig::ld_var(1, false, 3)
    );
    assert!(!base.fragment_config().fs_wide_regs);

    let guards = base.uniform_guards().to_vec();
    assert_eq!(guards.len(), 2);
    // Lamp-off variant (mask 0): shrunk from 87 tuples to <= 76.
    let mut fs0 = compile_general_shader(Stage::Fragment, &lit_fs).unwrap();
    fs0.enable_fast_opt();
    fs0.set_guard_outcomes(&guards, 0b00);
    let p0 = link(&vs, &fs0).unwrap();
    assert!(!p0.fragment_config().fs_wide_regs);
    assert!(
        p0.fragment_tuples() <= 76,
        "expected lamp-off LIT_FS <= 76 tuples, got {}",
        p0.fragment_tuples()
    );
    // Lamp-on variant (mask 1): shrunk from 112 tuples to <= 92.
    let mut fs1 = compile_general_shader(Stage::Fragment, &lit_fs).unwrap();
    fs1.enable_fast_opt();
    fs1.set_guard_outcomes(&guards, 0b01);
    let p1 = link(&vs, &fs1).unwrap();
    assert!(!p1.fragment_config().fs_wide_regs);
    assert!(
        p1.fragment_tuples() <= 92,
        "expected lamp-on LIT_FS <= 92 tuples, got {}",
        p1.fragment_tuples()
    );

    // Vertex-lit scenery shader (`LITV_VS`): heavy optional `if (k > 0.0)` and
    // `if (lampCol.r > 0.0)` lower to `BRANCHZ` in narrow IDVS stages.
    let litv_vs = format!("#version 100\n{LIGHTING_GLSL}{LITV_VS}");
    let litv_fs =
        format!("#version 100\nprecision mediump float;\n#define FRAG gl_FragColor\n{LITV_FS}");
    let mut lvs = compile_general_shader(Stage::Vertex, &litv_vs).unwrap();
    let mut lfs = compile_general_shader(Stage::Fragment, &litv_fs).unwrap();
    lvs.enable_fast_opt();
    lfs.enable_fast_opt();
    let litv = link(&lvs, &lfs).unwrap();
    assert_eq!(litv.idvs_wide(), (false, false));
    assert!(litv.idvs_entries().is_some());

    // Multi-output conditional skinning VS (`g11_uber_vs` pattern: 6 selects
    // on `(uFlags & 1) != 0` split across `gl_Position` and `vNormFog`) must
    // link cleanly in narrow/wide without losing vertex attribute lanes.
    let uber_vs = r#"#version 300 es
precision highp float;
in vec3 aPos; in vec3 aNrm; in vec2 aUv; in vec4 aBoneIdx; in vec4 aBoneW;
uniform mat4 uBones[16]; uniform vec4 uTileRect; uniform vec4 uParams;
uniform int uFlags; uniform vec4 uLightPos[3];
out vec4 vWorldPos; out vec4 vNormFog; out vec4 vUvDiff; out vec4 vSpecTint;
void main() {
    vec4 sp = vec4(aPos, 1.0);
    vec3 sn = normalize(aNrm);
    if ((uFlags & 1) != 0) {
        int b0 = int(aBoneIdx.x); int b1 = int(aBoneIdx.y);
        int b2 = int(aBoneIdx.z); int b3 = int(aBoneIdx.w);
        mat4 skin = uBones[b0] * aBoneW.x + uBones[b1] * aBoneW.y
                  + uBones[b2] * aBoneW.z + uBones[b3] * aBoneW.w;
        sp = skin * vec4(aPos, 1.0);
        sn = normalize(mat3(skin) * aNrm);
    }
    vec3 wpos = vec3(sp.x + uTileRect.x * 0.5, sp.y + uTileRect.y * 0.5, sp.z);
    vec3 toEye = vec3(0.0, 0.2, 2.5) - wpos;
    float viewDist = length(toEye);
    float fogF = clamp(exp(-viewDist * uParams.z), 0.0, 1.0);
    vec3 viewDir = normalize(toEye);
    vec3 l0 = normalize(uLightPos[0].xyz - wpos);
    vec3 l1 = normalize(uLightPos[1].xyz - wpos);
    vWorldPos = vec4(wpos, viewDist);
    vNormFog = vec4(sn, fogF);
    vUvDiff = vec4(aUv, max(dot(sn, l0), 0.0), max(dot(sn, l1), 0.0));
    vSpecTint = vec4(normalize(l0 + viewDir), uParams.w);
    gl_Position = vec4(uTileRect.xy + sp.xy * uTileRect.zw, clamp(-sp.z * 0.5, -0.9, 0.9), 1.0);
}"#;
    let uber_fs = r#"#version 300 es
precision mediump float;
in vec4 vWorldPos; in vec4 vNormFog; in vec4 vUvDiff; in vec4 vSpecTint;
out vec4 fragOut;
void main() { fragOut = vWorldPos + vNormFog + vUvDiff + vSpecTint; }"#;
    let mut uvs = compile_general_shader(Stage::Vertex, uber_vs).unwrap();
    let mut ufs = compile_general_shader(Stage::Fragment, uber_fs).unwrap();
    uvs.enable_fast_opt();
    ufs.enable_fast_opt();
    let uber = link(&uvs, &ufs).unwrap();
    assert!(uber.vs_spec_uniform().is_some());
}

#[test]
fn integer_float_compare_canonicalization_and_conjunction_factoring_shrink_ternary() {
    let vs_src = "#version 300 es\n\
        in vec2 aPos; in vec2 aUv; out vec2 vUv;\n\
        void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let gles3_fs = r#"#version 300 es
precision highp float;
in vec2 vUv; uniform vec4 uParams; out vec4 fragOut;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 3.0), 0.0, 2.0);
    bool a = mod(cx, 2.0) > 0.5;
    bool b = cx >= 1.5;
    bool c = cy >= 0.5;
    bool d = cy >= 1.5;
    float side = 0.20 + 0.02 * fract(uParams.x);
    bool sc_and = a && (((side += 0.30) > -1.0) && b);
    bool sc_or = c || (((side += 0.25) > -1.0) && d);
    vec3 va = vec3(cx * 0.25, cy * 0.35, 0.5);
    vec3 vb = vec3(0.4, 0.4, 0.4);
    bvec3 lt = lessThan(va, vb);
    bool any_lt = any(lt);
    bool all_lt = all(lt);
    float r = sc_and ? (any_lt ? 0.86 : 0.64) : (sc_or ? 0.42 : 0.18);
    float g = clamp(side, 0.0, 1.0);
    float bv = all_lt ? 0.90 : (any_lt ? (d ? 0.72 : 0.52) : 0.24);
    fragOut = vec4(r, g, bv, 1.0);
}"#;
    let vk_fs = r#"#version 300 es
precision highp float;
in vec2 vUv; uniform vec4 uParams; out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 3.0), 0.0, 2.0));
    bool a = (cx & 1) != 0;
    bool b = (cx & 2) != 0;
    bool c = cy >= 1;
    bool d = cy >= 2;
    float side = 0.20 + 0.02 * fract(uParams.x);
    bool sc_and = false;
    if (a) { side += 0.30; sc_and = (side > -1.0) && b; }
    bool sc_or = true;
    if (!c) { side += 0.25; sc_or = (side > -1.0) && d; }
    vec3 va = vec3(float(cx) * 0.25, float(cy) * 0.35, 0.5);
    vec3 vb = vec3(0.4, 0.4, 0.4);
    bvec3 lt = lessThan(va, vb);
    bool any_lt = any(lt);
    bool all_lt = all(lt);
    float r = sc_and ? (any_lt ? 0.86 : 0.64) : (sc_or ? 0.42 : 0.18);
    float g = clamp(side, 0.0, 1.0);
    float bv = all_lt ? 0.90 : (any_lt ? (d ? 0.72 : 0.52) : 0.24);
    fragOut = vec4(r, g, bv, 1.0);
}"#;
    for (label, fs_src) in [("gles3", gles3_fs), ("vk", vk_fs)] {
        let mut vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
        let mut fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let prog = link(&vs, &fs).unwrap();
        assert!(!prog.fragment_config().fs_wide_regs);
        assert!(
            prog.fragment_tuples() <= 20,
            "expected {label} cf_ternary_select <= 20 tuples, got {}",
            prog.fragment_tuples()
        );
    }

    // Half-integer upper-bound guards (`cell < 5.5`, `cell < 10.5`) inside a
    // dynamic loop must keep loop-exit hoisting intact (no `cf_loop_dynamic` regression).
    let es2_vs = "#version 100\nattribute vec2 aPos; attribute vec2 aUv; varying vec2 vUv;\n\
        void main() { vUv = aUv; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let g2_loop_fs = r#"#version 100
precision highp float;
varying vec2 vUv; uniform vec4 uParams;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    float cell = cy * 4.0 + cx;
    float lim = clamp(floor(uParams.x + 0.5), 1.0, 32.0);
    float acc = 0.0; float taken = 0.0; float skipped = 0.0;
    for (int i = 0; i < 32; i++) {
        float fi = float(i);
        if (fi >= lim) { break; }
        if (cell < 5.5 && fi >= 4.0 + cell * 2.0) { break; }
        if (cell >= 5.5 && cell < 10.5 && abs(mod(fi, 3.0) - mod(cell - 6.0, 3.0)) < 0.25) {
            skipped += 1.0; continue;
        }
        taken += 1.0; acc += (fi + 1.0) * 0.017;
    }
    gl_FragColor = vec4(clamp(taken / 24.0, 0.0, 1.0), clamp(skipped / 12.0 + 0.15, 0.0, 1.0), clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0), 1.0);
}"#;
    let mut lvs = compile_general_shader(Stage::Vertex, es2_vs).unwrap();
    let mut lfs = compile_general_shader(Stage::Fragment, g2_loop_fs).unwrap();
    lvs.enable_fast_opt();
    lfs.enable_fast_opt();
    let lprog = link(&lvs, &lfs).unwrap();
    assert!(!lprog.fragment_config().fs_wide_regs);
    assert!(
        lprog.fragment_tuples() <= 40,
        "expected ES2 cf_loop_dynamic <= 40 tuples, got {}",
        lprog.fragment_tuples()
    );

    // Dynamic-index local-array writeback (`arr[idx] = fold(arr[idx] + 0.25)`)
    // shares a 4-way `FSelect` mux across `arr[0..3]`; `assume_select_arm` must
    // not clone the shared mux across every arm (prevents Vulkan `cf_func_inout`
    // 49 -> 58 tuple blow-up).
    let g3_func_fs = r#"#version 300 es
precision highp float;
in vec2 vUv; uniform vec4 uParams; out vec4 fragOut;
float fold1(float x) { return fract(x * 1.37 + 0.19); }
float fold2(vec2 xy) { return fract(xy.x * 0.73 + xy.y * 1.19 + 0.11); }
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 3.0), 0.0, 2.0);
    float a0 = 0.15 + 0.18 * cx;
    float a1 = 0.20 + 0.22 * cy;
    float a2 = 0.35 + 0.10 * fract(uParams.x);
    float a3 = 0.50 + 0.08 * abs(cx - cy);
    int idx = (int(cx) + int(cy)) & 3;
    float picked = (idx == 0) ? a0 : ((idx == 1) ? a1 : ((idx == 2) ? a2 : a3));
    float upd = fold1(picked + 0.25);
    float b0 = (idx == 0) ? upd : a0;
    float b1 = (idx == 1) ? upd : a1;
    float b2 = (idx == 2) ? upd : a2;
    float b3 = (idx == 3) ? upd : a3;
    float ix = fold1(b0 + b3 * 0.5);
    float iy = fold2(vec2(b1, ix));
    float iz = fold2(vec2(b2, upd));
    float ow = (ix + iy + iz) / 3.0;
    fragOut = vec4(
        clamp(0.15 + 0.75 * fold1(ix + ow * 0.4), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold1(iy + upd * 0.3), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold2(vec2(iz, ow)), 0.0, 1.0),
        1.0
    );
}"#;
    let mut fvs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut ffs = compile_general_shader(Stage::Fragment, g3_func_fs).unwrap();
    fvs.enable_fast_opt();
    ffs.enable_fast_opt();
    let fprog = link(&fvs, &ffs).unwrap();
    assert!(!fprog.fragment_config().fs_wide_regs);
    assert!(
        fprog.fragment_tuples() <= 49,
        "expected cf_func_inout array mux <= 49 tuples, got {}",
        fprog.fragment_tuples()
    );
}

#[test]
fn mat4_skinning_caches_base_address_and_precomputes_strided_row_addrs() {
    let es3_vs = r#"#version 300 es
precision highp float;
in vec3 aPos; in vec3 aNrm; in vec4 aBoneIdx; in vec4 aBoneW; in vec3 aColor;
layout(std140) uniform BoneUbo { mat4 uBones[64]; };
out vec3 vColor;
void main() {
    int b0 = int(aBoneIdx.x); int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z); int b3 = int(aBoneIdx.w);
    mat4 m = uBones[b0] * aBoneW.x + uBones[b1] * aBoneW.y
           + uBones[b2] * aBoneW.z + uBones[b3] * aBoneW.w;
    vec4 sp = m * vec4(aPos, 1.0);
    vec3 sn = normalize(mat3(m) * aNrm);
    float diff = max(dot(sn, normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}"#;
    let es3_fs = "#version 300 es\nprecision mediump float;\nin vec3 vColor; out vec4 fragOut;\n\
        void main() { fragOut = vec4(vColor, 1.0); }";
    let mut vs3 = compile_general_shader(Stage::Vertex, es3_vs).unwrap();
    let mut fs3 = compile_general_shader(Stage::Fragment, es3_fs).unwrap();
    vs3.enable_fast_opt();
    fs3.enable_fast_opt();
    let p3 = link(&vs3, &fs3).unwrap();
    assert!(!p3.fragment_config().vs_wide_regs);
    assert_eq!(p3.idvs_wide(), (false, false));
    let (pos3, var3) = p3.idvs_entries().expect("ES3 skinning IDVS");
    let pos3_bytes = var3 - pos3;
    let var3_bytes = p3.code().len() - var3;
    // Before 1-reg mat_base_cache: IDVS_POS = 1968 B (132t), IDVS_VAR = 1664 B (112t).
    assert!(
        pos3_bytes <= 1600,
        "expected ES3 skinning IDVS_POS <= 1600 B, got {pos3_bytes}"
    );
    assert!(
        var3_bytes <= 1440,
        "expected ES3 skinning IDVS_VAR <= 1440 B, got {var3_bytes}"
    );

    let es2_vs = r#"#version 100
attribute vec3 aPos; attribute vec3 aNrm; attribute vec4 aBoneIdx;
attribute vec4 aBoneW; attribute vec3 aColor;
uniform vec4 uBones[96]; varying vec3 vColor;
vec3 xform(int b, vec3 p) {
    vec4 r0 = uBones[b * 3]; vec4 r1 = uBones[b * 3 + 1]; vec4 r2 = uBones[b * 3 + 2];
    return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
void main() {
    int b0 = int(aBoneIdx.x); int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z); int b3 = int(aBoneIdx.w);
    vec3 sp = xform(b0, aPos) * aBoneW.x + xform(b1, aPos) * aBoneW.y
            + xform(b2, aPos) * aBoneW.z + xform(b3, aPos) * aBoneW.w;
    float diff = max(dot(normalize(aNrm), normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}"#;
    let es2_fs = "#version 100\nprecision mediump float;\nvarying vec3 vColor;\n\
        void main() { gl_FragColor = vec4(vColor, 1.0); }";
    let mut vs2 = compile_general_shader(Stage::Vertex, es2_vs).unwrap();
    let mut fs2 = compile_general_shader(Stage::Fragment, es2_fs).unwrap();
    vs2.enable_fast_opt();
    fs2.enable_fast_opt();
    let p2 = link(&vs2, &fs2).unwrap();
    assert!(!p2.fragment_config().vs_wide_regs);
    assert_eq!(p2.idvs_wide(), (false, false));
    let (pos2, var2) = p2.idvs_entries().expect("ES2 skinning IDVS");
    let pos2_bytes = var2 - pos2;
    assert!(
        pos2_bytes <= 1344,
        "expected ES2 skinning IDVS_POS <= 1344 B, got {pos2_bytes}"
    );
}

#[test]
fn g11_fg_post_fs_specializes_modes_3_4_5_to_var_tex_fp16() {
    use g31_bifrost::raster::FragmentConfig;
    let vs_src = r#"#version 300 es
precision highp float;
in vec2 aPos;
in vec2 aUv;
uniform vec4 uPosScaleBias;
uniform vec4 uUvLayer;
uniform float uZ;
out vec2 vUv;
void main() {
    vUv = aUv * uUvLayer.zw + uUvLayer.xy;
    vec2 p = aPos * uPosScaleBias.xy + uPosScaleBias.zw;
    gl_Position = vec4(p, uZ, 1.0);
}"#;
    let fs_src = r#"#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uT0;
uniform sampler2D uT1;
uniform vec4 uParams;
uniform vec4 uStep;
out vec4 fragOut;
void main() {
    float m = uParams.x;
    vec2 d = uStep.xy;
    vec3 outc = vec3(0.0);
    if (m < 0.5) {
        vec3 s0 = texture(uT0, vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = texture(uT0, vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = texture(uT0, vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = texture(uT0, vUv + vec2( d.x,  d.y)).rgb;
        outc = 0.25 * (s0 + s1 + s2 + s3);
    } else if (m < 1.5) {
        vec3 s0 = texture(uT0, vUv + vec2(-d.x, -d.y)).rgb;
        vec3 s1 = texture(uT0, vUv + vec2( d.x, -d.y)).rgb;
        vec3 s2 = texture(uT0, vUv + vec2(-d.x,  d.y)).rgb;
        vec3 s3 = texture(uT0, vUv + vec2( d.x,  d.y)).rgb;
        vec3 avg = 0.25 * (s0 + s1 + s2 + s3);
        outc = clamp(max(avg - vec3(0.55), vec3(0.0)) * 1.8, 0.0, 1.0);
    } else if (m < 2.5) {
        vec3 c0 = texture(uT0, vUv).rgb;
        vec3 p1 = texture(uT0, vUv + d).rgb;
        vec3 m1 = texture(uT0, vUv - d).rgb;
        vec3 p2 = texture(uT0, vUv + 2.0 * d).rgb;
        vec3 m2 = texture(uT0, vUv - 2.0 * d).rgb;
        outc = clamp(c0 * 0.25 + (p1 + m1) * 0.21 + (p2 + m2) * 0.165, 0.0, 1.0);
    } else if (m < 3.5) {
        outc = texture(uT0, vUv).rgb * 0.45;
    } else if (m < 4.5) {
        vec3 c0 = texture(uT0, vUv).rgb;
        vec3 c1 = texture(uT1, vUv).rgb;
        outc = clamp(c0 * 0.72 + c1 * 0.38, 0.0, 1.0);
    } else {
        outc = texture(uT0, vUv).rgb;
    }
    fragOut = vec4(outc, 1.0);
}"#;
    let mut vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let base = link(&vs, &fs).unwrap();
    let guards = base.uniform_guards().to_vec();
    assert_eq!(guards.len(), 5);

    let eval_mask = |m_val: f32| -> u8 {
        let mut mask = 0u8;
        for (i, g) in guards.iter().enumerate() {
            if g.try_eval(m_val).unwrap() {
                mask |= 1 << i;
            }
        }
        mask
    };

    // Mode 3: scaled single sample (t.rgb * 0.45, 1.0) -> VAR_TEX FP16
    let mut fs3 = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    fs3.enable_fast_opt();
    fs3.set_guard_outcomes(&guards, eval_mask(3.0));
    let p3 = link(&vs, &fs3).unwrap();
    assert_eq!(
        p3.fragment_config().message_preload,
        FragmentConfig::var_tex(0, 0, true, true, false)
    );
    assert_eq!(p3.fragment_config().message_preload_2, 0);
    assert!(p3.fragment_config().fp16_blend);
    assert!(p3.uses_quad_helpers());

    // Mode 4: dual-sampler composite (c0 * 0.72 + c1 * 0.38) -> dual VAR_TEX FP16
    let mut fs4 = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    fs4.enable_fast_opt();
    fs4.set_guard_outcomes(&guards, eval_mask(4.0));
    let p4 = link(&vs, &fs4).unwrap();
    assert_eq!(
        p4.fragment_config().message_preload,
        FragmentConfig::var_tex(0, 0, true, true, false)
    );
    assert_eq!(
        p4.fragment_config().message_preload_2,
        FragmentConfig::var_tex(0, 1, true, true, false)
    );
    assert!(p4.fragment_config().fp16_blend);
    assert!(p4.uses_quad_helpers());

    // Mode 5: fullscreen copy (t.rgb, 1.0) -> VAR_TEX FP16
    let mut fs5 = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    fs5.enable_fast_opt();
    fs5.set_guard_outcomes(&guards, eval_mask(5.0));
    let p5 = link(&vs, &fs5).unwrap();
    assert_eq!(
        p5.fragment_config().message_preload,
        FragmentConfig::var_tex(0, 0, true, true, false)
    );
    assert_eq!(p5.fragment_config().message_preload_2, 0);
    assert!(p5.fragment_config().fp16_blend);
    assert!(p5.uses_quad_helpers());
}

#[test]
fn gles100_fragcolor_partial_writes_matrix_col_assign_and_distance() {
    let vs_src = r#"
#version 100
attribute vec3 aPos;
attribute vec2 aUv;
uniform vec4 uCol0;
uniform vec4 uCol1;
uniform vec4 uCol2;
uniform vec4 uCol3;
varying vec2 vUv;
varying float vDist;
void main() {
    mat4 m = mat4(1.0);
    m[0] = uCol0;
    m[1] = uCol1;
    m[2] = uCol2;
    m[3] = uCol3;
    vUv = aUv;
    vDist = distance(aPos, vec3(0.0, 1.0, 2.0));
    gl_Position = m * vec4(aPos, 1.0);
}
"#;
    let fs_src = r#"
#version 100
precision mediump float;
varying vec2 vUv;
varying float vDist;
uniform vec4 uTint;
void main() {
    gl_FragColor = vec4(vUv, 0.0, 1.0);
    gl_FragColor.rgb = gl_FragColor.rgb * uTint.rgb + vec3(vDist * 0.01);
    gl_FragColor.a = gl_FragColor.a * uTint.a;
}
"#;
    let vs = compile_general_shader(Stage::Vertex, vs_src).expect("vs compile");
    let fs = compile_general_shader(Stage::Fragment, fs_src).expect("fs compile");
    let prog = link(&vs, &fs).expect("link");
    assert!(prog.is_general());
    assert_eq!(prog.general_attributes().len(), 2);
}

#[test]
fn general_instance_id_with_ubo_and_fast_push() {
    let vs_src = r#"#version 300 es
layout(location = 0) in vec2 aPos;
uniform vec4 uTable[32];
flat out vec3 vCol;
void main() {
    int iid = gl_InstanceID;
    vec4 t = uTable[iid & 31];
    vCol = t.rgb;
    gl_Position = vec4(aPos + t.xy * 0.01, 0.0, 1.0);
}
"#;
    let fs_src = r#"#version 300 es
precision highp float;
flat in vec3 vCol;
out vec4 fragOut;
void main() {
    fragOut = vec4(vCol, 1.0);
}
"#;
    let mut vs = compile_general_shader(Stage::Vertex, vs_src).expect("vs compile");
    let mut fs = compile_general_shader(Stage::Fragment, fs_src).expect("fs compile");
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let prog = link(&vs, &fs).expect("link");
    assert!(prog.is_general());
    assert!(prog.reads_instance_id());
    assert!(prog.hw_instance_id());
    assert!(prog.uses_uniform_buffer());
    assert!(prog.has_fast_push());
    let vals = vec![0.25f32; prog.uniform_words()];
    let mut vp0 = [0u32; 64];
    let mut vp7 = [0u32; 64];
    let n0 = prog
        .push_into_with_ubuf_for_instance(
            Stage::Vertex,
            [640, 480],
            &vals,
            0x1000_2000,
            0,
            &mut vp0,
        )
        .expect("push inst 0");
    let n7 = prog
        .push_into_with_ubuf_for_instance(
            Stage::Vertex,
            [640, 480],
            &vals,
            0x1000_2000,
            7,
            &mut vp7,
        )
        .expect("push inst 7");
    assert_eq!(n0, n7);
    assert!(vp7[..n7].contains(&7));
    assert!(
        prog.push_into_with_ubuf(Stage::Vertex, [640, 480], &vals, 0x1000_2000, &mut vp0)
            .is_err()
    );
}
