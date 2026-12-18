use g31_compiler::graphics::{Stage, compile_general_shader, link};

const VS_ES2: &str =
    "#version 100\nprecision highp float;\n#define ATTR attribute\n#define VARY varying\n";
const VS_ES3: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\n#define ATTR in\n#define VARY out\n";
const FS_ES2: &str = "#version 100\n#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n#define VARY varying\n#define TEX texture2D\n#define TEX_CUBE textureCube\n#define FRAG gl_FragColor\n";
const FS_ES3: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DArray;\n#define VARY in\n#define TEX texture\n#define TEX_CUBE texture\nout vec4 fragOut;\n#define FRAG fragOut\n";
const VS_ES3_RAW: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
const FS_ES3_RAW: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DArray;\n";

const QUAD_VS: &str = "
ATTR vec2 aPos;
ATTR vec2 aUv;
uniform vec4 uPosScaleBias;
uniform vec4 uUvLayer;
uniform float uZ;
VARY vec2 vUv;
void main() {
    vUv = aUv * uUvLayer.zw + uUvLayer.xy;
    vec2 p = aPos * uPosScaleBias.xy + uPosScaleBias.zw;
    gl_Position = vec4(p, uZ, 1.0);
}
";

fn check_pair(name: &str, vs_src: &str, fs_src: &str) {
    let vs = compile_general_shader(Stage::Vertex, vs_src)
        .unwrap_or_else(|e| panic!("{name} VS compile failed: {e}"));
    let fs = compile_general_shader(Stage::Fragment, fs_src)
        .unwrap_or_else(|e| panic!("{name} FS compile failed: {e}"));
    let prog = link(&vs, &fs).unwrap_or_else(|e| panic!("{name} link failed: {e}"));
    assert!(!prog.code().is_empty(), "{name} produced empty code");
    eprintln!(
        "  {name:20} code={:5}B  frag_tuples={:4}  preload={:#06x}",
        prog.code().len(),
        prog.fragment_tuples(),
        prog.fragment_config().message_preload,
    );
}

#[test]
fn wave8a_all_nine_full_shaders_compile_and_link() {
    let trans_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float phase = uParams.x;
    float x = 0.25 + 0.70 * vUv.x + 0.05 * phase;
    float y = 0.25 + 0.70 * vUv.y + 0.03 * phase;
    float z = 0.40 + 0.50 * fract(vUv.x + vUv.y + phase * 0.1);
    for (int k = 0; k < 8; k++) {
        float fk = float(k) * 0.13 + 0.2;
        float a = sin(x * 3.1 + fk) * 0.5 + 0.5;
        float b = cos(y * 2.7 + fk) * 0.5 + 0.5;
        float ang = atan(y + 0.2, x + 0.2) / 3.14159265 * 0.5 + 0.5;
        float e = exp2(a * 0.8 + 0.2);
        float l = log2(e + 1.0) * 0.5;
        float p = pow(0.3 + 0.6 * b, 1.5);
        float invs = inversesqrt(x * x + y * y + 0.5);
        float sq = sqrt(z + 0.5) * 0.7;
        float md = mod(a + b + l, 1.0);
        float sm = smoothstep(0.15, 0.85, fract(p + invs * 0.4));
        x = mix(a, md, 0.45);
        y = mix(b, sm, 0.50);
        z = mix(ang, fract(sq + l * 0.35), 0.50);
    }
    FRAG = vec4(clamp(vec3(x, y, z), 0.0, 1.0), 1.0);
}";
    check_pair(
        "trans_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{trans_fs}"),
    );
    check_pair(
        "trans_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{trans_fs}"),
    );

    let special_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float phase = uParams.x;
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    vec3 a = vec3(0.2 + 0.18 * cx + 0.03 * phase, 0.15 + 0.20 * cy, 0.3 + 0.1 * (cx - cy));
    vec3 tiny = vec3(1e-4 * (cx + 1.0), -1e-4 * (cy + 1.0), 1e-4);
    vec3 tn = tiny / sqrt(dot(tiny, tiny) + 1e-8);
    mat3 m3 = mat3(vec3(0.8, 0.2, -0.1), vec3(-0.15, 0.85, 0.25), vec3(0.1, -0.2, 0.9));
    mat4 m4 = mat4(
        vec4(0.75, 0.10, -0.05, 0.0),
        vec4(-0.08, 0.80, 0.12, 0.0),
        vec4(0.05, -0.10, 0.85, 0.0),
        vec4(0.12, 0.08, 0.10, 1.0)
    );
    for (int k = 0; k < 8; k++) {
        float s0 = step(0.45, a.x);
        float sg = sign(a.y - 0.45);
        vec3 v3 = vec3(
            a.x * 0.92 + 0.08 * s0 + 0.04 * abs(tn.x),
            abs(a.y * 0.88 + 0.10 + 0.05 * sg),
            a.z * 0.90 + 0.09 + 0.03 * abs(tn.y)
        );
        vec3 r3 = m3 * v3;
        vec4 r4 = m4 * vec4(r3, 1.0);
        a = clamp(abs(r4.xyz), 0.0, 1.0);
    }
    FRAG = vec4(a, 1.0);
}";
    check_pair(
        "special_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{special_fs}"),
    );
    check_pair(
        "special_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{special_fs}"),
    );

    let branch_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float fx = floor(gl_FragCoord.x);
    float fy = floor(gl_FragCoord.y);
    float bx = mod(fx, 2.0);
    float by = mod(fy, 2.0);
    float bz = (fx >= 320.0) ? 1.0 : 0.0;
    float q = (fy >= 240.0) ? 1.0 : 0.0;
    float p = 0.05 * fract(uParams.x);
    vec3 c;
    if (bx < 0.5) {
        if (by < 0.5) {
            if (bz < 0.5) { c = vec3(0.85 - p, 0.20 + p, 0.25); } else { c = vec3(0.20 + p, 0.85 - p, 0.30); }
        } else {
            if (bz < 0.5) { c = vec3(0.25, 0.30 + p, 0.88 - p); } else { c = vec3(0.88 - p, 0.78 - p, 0.20); }
        }
    } else {
        if (by < 0.5) {
            if (bz < 0.5) { c = vec3(0.78 - p, 0.22, 0.82 - p); } else { c = vec3(0.20, 0.80 - p, 0.84 - p); }
        } else {
            if (bz < 0.5) { c = vec3(0.90 - p, 0.52 + p, 0.18); } else { c = vec3(0.55 + p, 0.86 - p, 0.65); }
        }
    }
    if (q > 0.5) {
        c = clamp(c * 0.75 + vec3(0.12, 0.08, 0.16), 0.0, 1.0);
    }
    FRAG = vec4(c, 1.0);
}";
    check_pair(
        "branch_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{branch_fs}"),
    );
    check_pair(
        "branch_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{branch_fs}"),
    );

    let loop_es2 = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    float cell = cy * 4.0 + cx;
    float lim = clamp(floor(uParams.x + 0.5), 1.0, 32.0);
    float acc = 0.0;
    float taken = 0.0;
    float skipped = 0.0;
    for (int i = 0; i < 32; i++) {
        float fi = float(i);
        if (fi >= lim) { break; }
        if (cell < 5.5 && fi >= 4.0 + cell * 2.0) { break; }
        if (cell >= 5.5 && cell < 10.5 && abs(mod(fi, 3.0) - mod(cell - 6.0, 3.0)) < 0.25) {
            skipped += 1.0;
            continue;
        }
        taken += 1.0;
        acc += (fi + 1.0) * 0.017;
    }
    FRAG = vec4(clamp(taken / 24.0, 0.0, 1.0), clamp(skipped / 12.0 + 0.15, 0.0, 1.0), clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0), 1.0);
}";
    check_pair(
        "loop_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{loop_es2}"),
    );

    let loop_es3 = "
in vec2 vUv;
uniform vec4 uParams;
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int lim = clamp(int(uParams.x + 0.5), 1, 32);
    float acc = 0.0;
    int taken = 0;
    int skipped = 0;
    int i = 0;
    while (i < lim) {
        if (cell < 6 && i >= 4 + cell * 2) { break; }
        if (cell >= 6 && cell < 11 && (i % 3 == (cell - 6) % 3)) {
            skipped += 1;
            i += 1;
            continue;
        }
        taken += 1;
        acc += (float(i) + 1.0) * 0.017;
        i += 1;
    }
    fragOut = vec4(clamp(float(taken) / 24.0, 0.0, 1.0), clamp(float(skipped) / 12.0 + 0.15, 0.0, 1.0), clamp(fract(acc * 0.5 + 0.12), 0.0, 1.0), 1.0);
}";
    check_pair(
        "loop_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3_RAW}{loop_es3}"),
    );

    let func_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
struct Acc {
    vec3 v;
    float w;
};
float fold(float x) {
    return fract(x * 1.37 + 0.19);
}
float fold(vec2 xy) {
    return fract(xy.x * 0.73 + xy.y * 1.19 + 0.11);
}
void lvl1(in float a3, in float aidx, inout vec3 iv) {
    iv.x = fold(iv.x + a3 * 0.5);
    iv.y = fold(vec2(iv.y, iv.x));
    iv.z = fold(vec2(iv.z, aidx));
}
void lvl2(in float a3, in float aidx, inout vec3 iv, out float ow) {
    lvl1(a3, aidx, iv);
    ow = (iv.x + iv.y + iv.z) / 3.0;
}
Acc lvl3(float cx, float cy, float phase) {
    float arr[4];
    arr[0] = 0.15 + 0.18 * cx;
    arr[1] = 0.20 + 0.22 * cy;
    arr[2] = 0.35 + 0.10 * fract(phase);
    arr[3] = 0.50 + 0.08 * abs(cx - cy);
    float m = mod(cx + cy, 4.0);
    float aidx = arr[0];
    if (m < 0.5) { arr[0] = fold(arr[0] + 0.25); aidx = arr[0]; }
    else if (m < 1.5) { arr[1] = fold(arr[1] + 0.25); aidx = arr[1]; }
    else if (m < 2.5) { arr[2] = fold(arr[2] + 0.25); aidx = arr[2]; }
    else { arr[3] = fold(arr[3] + 0.25); aidx = arr[3]; }
    vec3 iv = vec3(arr[0], arr[1], arr[2]);
    float ow = 0.0;
    lvl2(arr[3], aidx, iv, ow);
    Acc res;
    res.v = vec3(
        clamp(0.15 + 0.75 * fold(iv.x + ow * 0.4), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(iv.y + aidx * 0.3), 0.0, 1.0),
        clamp(0.15 + 0.75 * fold(vec2(iv.z, ow)), 0.0, 1.0)
    );
    res.w = ow;
    return res;
}
vec3 lvl4(vec2 uv, float phase) {
    float cx = clamp(floor(uv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(uv.y * 3.0), 0.0, 2.0);
    Acc a = lvl3(cx, cy, phase);
    return a.v;
}
void main() {
    FRAG = vec4(lvl4(vUv, uParams.x), 1.0);
}";
    check_pair(
        "func_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{func_fs}"),
    );
    check_pair(
        "func_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{func_fs}"),
    );

    let ternary_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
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
    FRAG = vec4(r, g, bv, 1.0);
}";
    check_pair(
        "ternary_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{ternary_fs}"),
    );
    check_pair(
        "ternary_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{ternary_fs}"),
    );

    let int_vs = "
in vec2 aPos;
in ivec4 aCell;
flat out ivec4 vFlatInt;
void main() {
    vFlatInt = aCell;
    gl_Position = vec4(aPos, 0.0, 1.0);
}";
    let int_fs = "
flat in ivec4 vFlatInt;
uniform vec4 uParams;
out vec4 fragOut;
void main() {
    int flat_id = vFlatInt.z;
    int seed = int(uParams.x + 0.5);
    int s = -137 - flat_id * 53 - seed * 7;
    uint uu = uint(flat_id) * 2654435761u + uint(seed) * 97u + 13u;
    for (int k = 1; k <= 6; k++) {
        int d = (k * 3 + (flat_id & 3)) + 2;
        int q = s / d;
        int rem = s - q * d;
        int prem = abs(s) % d;
        s = q * 17 - rem * 11 + prem + flat_id * k;
        uint ud = uint(k * 5 + 3);
        uu = (uu / ud) * 31u + (uu % ud) + uint(k) * 19u;
    }
    float r = float(abs(s) % 256) / 255.0;
    float g = float(uu & 255u) / 255.0;
    float b = float(abs(s + int(uu)) % 256) / 255.0;
    fragOut = vec4(r, g, b, 1.0);
}";
    check_pair(
        "int_arith_es3",
        &format!("{VS_ES3_RAW}{int_vs}"),
        &format!("{FS_ES3_RAW}{int_fs}"),
    );

    let bitwise_fs = "
in vec2 vUv;
uniform vec4 uParams;
out vec4 fragOut;
void main() {
    uint cx = uint(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    uint cy = uint(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    uint id = cy * 4u + cx;
    uint seed = uint(uParams.x + 0.5);
    float fval = 0.375 + float(id) * 0.125 + float(seed & 7u) * 0.0625;
    uint bits = floatBitsToUint(fval);
    int neg = -1024 - int(id) * 197;
    int ashr = neg >> 3;
    bits = (bits ^ 0x5A3C96F1u) & 0xFFFFFFFFu;
    bits = (bits >> 5u) | ((bits & 0x1Fu) << 27u);
    bits = bits ^ (~uint(ashr));
    uint safe_bits = 0x3F800000u | (bits & 0x007FFFFFu);
    float rt = uintBitsToFloat(safe_bits);
    uint rt_bits = floatBitsToUint(rt + 0.5);
    uint mix_u = bits ^ rt_bits ^ (id * 0x9E3779B9u);
    vec4 raw = vec4(
        float(mix_u & 255u) / 255.0,
        float((mix_u >> 8u) & 255u) / 255.0,
        float((mix_u >> 16u) & 255u) / 255.0,
        1.0
    );
    uint pk0 = packUnorm2x16(raw.xy);
    uint pk1 = packUnorm2x16(raw.zw);
    vec2 u0 = unpackUnorm2x16(pk0);
    vec2 u1 = unpackUnorm2x16(pk1);
    vec3 outc = vec3(u0.x, u0.y, u1.x);
    fragOut = vec4(outc, 1.0);
}";
    check_pair(
        "bitwise_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3_RAW}{bitwise_fs}"),
    );

    let inst_vs = "
in vec2 aPos;
in vec2 aHalfOff;
in vec4 aInstColor;
in vec4 aPairTint;
flat out vec3 vColor;
void main() {
    int iid = gl_InstanceID;
    int vid = gl_VertexID;
    int col = iid % 12;
    int row = iid / 12;
    vec2 cellCenter = vec2((float(col) + 0.5) / 12.0 * 2.0 - 1.0, (float(row) + 0.5) / 8.0 * 2.0 - 1.0);
    vec2 cellHalf = vec2(0.85 / 12.0, 0.85 / 8.0);
    vec2 local = aPos + aHalfOff + vec2(0.0, float(vid & 1) * 0.0001);
    vec2 p = cellCenter + local * cellHalf;
    float idBias = float(iid % 6) * 0.04;
    vColor = clamp(aInstColor.rgb * aPairTint.rgb + vec3(idBias, 0.02, 0.0), 0.0, 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}";
    let inst_fs = "
flat in vec3 vColor;
out vec4 fragOut;
void main() {
    fragOut = vec4(vColor, 1.0);
}";
    check_pair(
        "inst_es3",
        &format!("{VS_ES3_RAW}{inst_vs}"),
        &format!("{FS_ES3_RAW}{inst_fs}"),
    );

    // Bonus: early return in main + uniform array (G8_KEEP_BASE_FS)
    let keep_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
uniform vec4 uColors[16];
void main() {
    if (uParams.x > 0.5) {
        FRAG = vec4(0.15, 0.25, 0.35, 1.0);
        return;
    }
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int idx = cy * 4 + cx;
    FRAG = vec4(uColors[idx].rgb, 1.0);
}";
    check_pair(
        "keep_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{keep_fs}"),
    );
    check_pair(
        "keep_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{keep_fs}"),
    );
}

#[test]
fn wave8b_ubo_skin_discard_deriv_compile_and_link() {
    let ubo_es3_vs = "
in vec2 aPos;
in vec2 aUv;
layout(std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
};
out vec2 vUv;
out float vVsProbe;
void main() {
    vUv = aUv;
    int idx = int(uHeader.x) & 15;
    vVsProbe = uScalars[idx];
    gl_Position = vec4(aPos, 0.0, 1.0);
}";
    let ubo_es3_fs = "
in vec2 vUv;
in float vVsProbe;
layout(std140) uniform LargeUbo {
    vec4 uHeader;
    vec3 uPalette[16];
    float uScalars[32];
    mat4 uMats[48];
    vec4 uTail[15];
};
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int cell = cy * 4 + cx;
    int phase = int(uHeader.x + 0.5);
    int pidx = (cell + (phase & 15)) & 15;
    int sidx = (cell * 2 + 1) & 31;
    int midx = (cell * 3) % 48;
    int tidx = cell % 15;
    vec3 pal = uPalette[pidx];
    float sc = uScalars[sidx];
    vec4 mv = uMats[midx] * vec4(pal * sc, 1.0);
    vec3 tail = uTail[tidx].xyz;
    float keep = (vVsProbe - vVsProbe);
    fragOut = vec4(clamp(mv.xyz + tail + keep, 0.0, 1.0), 1.0);
}";
    let link_pair = |vs_src: &str, fs_src: &str| {
        let vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
        let fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
        link(&vs, &fs).unwrap()
    };

    let p_ubo = link_pair(
        &format!("{VS_ES3_RAW}{ubo_es3_vs}"),
        &format!("{FS_ES3_RAW}{ubo_es3_fs}"),
    );
    assert_eq!(p_ubo.blocks().blocks.len(), 1);
    assert_eq!(p_ubo.blocks().blocks[0].name, "LargeUbo");
    assert_eq!(p_ubo.blocks().blocks[0].size, 4096);
    assert_eq!(p_ubo.blocks().words.len(), 1024);
    assert_eq!(p_ubo.uniform_words(), 1024);
    assert!(p_ubo.uses_uniform_buffer());
    eprintln!(
        "ubo_es3: code={}B, frag_tuples={}, ubo_words={}",
        p_ubo.code().len(),
        p_ubo.fragment_tuples(),
        p_ubo.blocks().words.len()
    );

    let skin_es3_vs = "
in vec3 aPos;
in vec3 aNrm;
in vec4 aBoneIdx;
in vec4 aBoneW;
in vec3 aColor;
layout(std140) uniform BoneUbo {
    mat4 uBones[64];
};
out vec3 vColor;
void main() {
    int b0 = int(aBoneIdx.x);
    int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z);
    int b3 = int(aBoneIdx.w);
    mat4 m = uBones[b0] * aBoneW.x
           + uBones[b1] * aBoneW.y
           + uBones[b2] * aBoneW.z
           + uBones[b3] * aBoneW.w;
    vec4 sp = m * vec4(aPos, 1.0);
    vec3 sn = normalize(mat3(m) * aNrm);
    float diff = max(dot(sn, normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}";
    let skin_es2_vs = "
ATTR vec3 aPos;
ATTR vec3 aNrm;
ATTR vec4 aBoneIdx;
ATTR vec4 aBoneW;
ATTR vec3 aColor;
uniform vec4 uBones[96];
VARY vec3 vColor;
vec3 xform(int b, vec3 p) {
    vec4 r0 = uBones[b * 3];
    vec4 r1 = uBones[b * 3 + 1];
    vec4 r2 = uBones[b * 3 + 2];
    return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
void main() {
    int b0 = int(aBoneIdx.x);
    int b1 = int(aBoneIdx.y);
    int b2 = int(aBoneIdx.z);
    int b3 = int(aBoneIdx.w);
    vec3 sp = xform(b0, aPos) * aBoneW.x
            + xform(b1, aPos) * aBoneW.y
            + xform(b2, aPos) * aBoneW.z
            + xform(b3, aPos) * aBoneW.w;
    float diff = max(dot(normalize(aNrm), normalize(vec3(0.3, 0.4, 0.85))), 0.0);
    vColor = aColor * (0.35 + 0.65 * diff);
    gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
}";
    let skin_fs = "
VARY vec3 vColor;
void main() {
    FRAG = vec4(vColor, 1.0);
}";
    let p_skin2 = link_pair(
        &format!("{VS_ES2}{skin_es2_vs}"),
        &format!("{FS_ES2}{skin_fs}"),
    );
    assert_eq!(p_skin2.general_attributes().len(), 5);
    assert!(p_skin2.uses_uniform_buffer());
    eprintln!(
        "skin_es2: code={}B, attrs={}, uwords={}",
        p_skin2.code().len(),
        p_skin2.general_attributes().len(),
        p_skin2.uniform_words()
    );
    let p_skin3 = link_pair(
        &format!("{VS_ES3_RAW}{skin_es3_vs}"),
        &format!("{FS_ES3}{skin_fs}"),
    );
    assert_eq!(p_skin3.general_attributes().len(), 5);
    assert_eq!(p_skin3.blocks().blocks.len(), 1);
    assert_eq!(p_skin3.blocks().blocks[0].name, "BoneUbo");
    assert_eq!(p_skin3.blocks().blocks[0].size, 4096);
    assert_eq!(p_skin3.blocks().words.len(), 1024);
    assert!(p_skin3.uses_uniform_buffer());
    eprintln!(
        "skin_es3: code={}B, attrs={}, ubo_words={}",
        p_skin3.code().len(),
        p_skin3.general_attributes().len(),
        p_skin3.blocks().words.len()
    );

    let discard_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float cx = floor((gl_FragCoord.x + uParams.x) / 32.0);
    float cy = floor(gl_FragCoord.y / 32.0);
    if (mod(cx + cy, 2.0) < 0.5) {
        discard;
    }
    FRAG = vec4(220.0 / 255.0, 55.0 / 255.0, 65.0 / 255.0, 1.0);
}";
    let p_disc2 = link_pair(
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{discard_fs}"),
    );
    assert!(p_disc2.may_discard());
    eprintln!(
        "discard_es2: code={}B, frag_tuples={}",
        p_disc2.code().len(),
        p_disc2.fragment_tuples()
    );
    check_pair(
        "discard_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{discard_fs}"),
    );

    let deriv_body = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    float band = clamp(floor(gl_FragCoord.y / 80.0), 0.0, 5.0);
    float kx = 0.20;
    float ky = 0.10;
    if (band > 4.5) { kx = 0.75; ky = 0.25; }
    else if (band > 3.5) { kx = 0.50; ky = 0.35; }
    else if (band > 2.5) { kx = 0.25; ky = 0.45; }
    else if (band > 1.5) { kx = 0.60; ky = 0.20; }
    else if (band > 0.5) { kx = 0.40; ky = 0.15; }
    float uval = gl_FragCoord.x * kx + uParams.x;
    float vval = gl_FragCoord.y * ky - uParams.x;
    float gx = abs(dFdx(uval));
    float gy = abs(dFdy(vval));
    float fw = fwidth(uval + vval) * 0.5;
    FRAG = vec4(clamp(vec3(gx, gy, fw), 0.0, 1.0), 1.0);
}";
    let deriv_es2_src = format!(
        "#version 100\n#extension GL_OES_standard_derivatives : enable\nprecision highp float;\n#define VARY varying\n#define FRAG gl_FragColor\n{deriv_body}"
    );
    let p_deriv2 = link_pair(&format!("{VS_ES2}{QUAD_VS}"), &deriv_es2_src);
    assert!(p_deriv2.uses_quad_helpers());
    eprintln!(
        "deriv_es2: code={}B, frag_tuples={}",
        p_deriv2.code().len(),
        p_deriv2.fragment_tuples()
    );
    let p_deriv3 = link_pair(
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3}{deriv_body}"),
    );
    assert!(p_deriv3.uses_quad_helpers());
    eprintln!(
        "deriv_es3: code={}B, frag_tuples={}",
        p_deriv3.code().len(),
        p_deriv3.fragment_tuples()
    );
}

#[test]
fn wave8c_mipmap_lod_compile_and_link() {
    let mip_es2_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uMip;
uniform samplerCube uCube;
void main() {
    float cx = clamp(floor(vUv.x * 4.0), 0.0, 3.0);
    float cy = clamp(floor(vUv.y * 4.0), 0.0, 3.0);
    int idx = int(cy * 4.0 + cx + 0.5);
    vec2 luv = fract(vUv * 4.0 + vec2(uParams.x * 0.1));
    vec2 natUv = gl_FragCoord.xy / 32.0 + vec2(uParams.x * 0.1);
    vec3 c = vec3(0.0);
    if (idx == 0 || idx == 4) {
        c = TEX(uMip, natUv, 0.0).rgb;
    } else if (idx == 1 || idx == 5) {
        c = TEX(uMip, natUv, 1.0).rgb;
    } else if (idx == 2 || idx == 6) {
        c = TEX(uMip, natUv, 2.0).rgb;
    } else if (idx == 3 || idx == 7) {
        c = TEX(uMip, natUv, 3.0).rgb;
    } else if (idx == 8 || idx == 14) {
        c = TEX_CUBE(uCube, vec3(1.0, 0.0, 0.0)).rgb;
    } else if (idx == 9) {
        c = TEX_CUBE(uCube, vec3(-1.0, 0.0, 0.0)).rgb;
    } else if (idx == 10) {
        c = TEX_CUBE(uCube, vec3(0.0, 1.0, 0.0)).rgb;
    } else if (idx == 11) {
        c = TEX_CUBE(uCube, vec3(0.0, -1.0, 0.0)).rgb;
    } else if (idx == 12 || idx == 15) {
        c = TEX_CUBE(uCube, vec3(0.0, 0.0, 1.0)).rgb;
    } else {
        c = TEX_CUBE(uCube, vec3(0.0, 0.0, -1.0)).rgb;
    }
    FRAG = vec4(c, 1.0);
}";
    let mip_es3_fs = "
in vec2 vUv;
uniform vec4 uParams;
uniform sampler2D uMip;
uniform sampler2DArray uArr;
uniform samplerCube uCube;
out vec4 fragOut;
void main() {
    int cx = int(clamp(floor(vUv.x * 4.0), 0.0, 3.0));
    int cy = int(clamp(floor(vUv.y * 4.0), 0.0, 3.0));
    int idx = cy * 4 + cx;
    vec2 luv = fract(vUv * 4.0 + vec2(uParams.x * 0.1));
    vec3 c = vec3(0.0);
    if (idx == 0) {
        c = textureLod(uMip, luv, 0.0).rgb;
    } else if (idx == 1) {
        c = textureLod(uMip, luv, 1.0).rgb;
    } else if (idx == 2) {
        c = textureLod(uMip, luv, 2.0).rgb;
    } else if (idx == 3) {
        c = textureGrad(uMip, luv, vec2(0.5, 0.0), vec2(0.0, 0.5)).rgb;
    } else if (idx >= 4 && idx <= 7) {
        c = texture(uArr, vec3(luv, float(idx - 4))).rgb;
    } else if (idx == 8) {
        c = texture(uCube, vec3(1.0, 0.0, 0.0)).rgb;
    } else if (idx == 9) {
        c = texture(uCube, vec3(-1.0, 0.0, 0.0)).rgb;
    } else if (idx == 10) {
        c = texture(uCube, vec3(0.0, 1.0, 0.0)).rgb;
    } else if (idx == 11) {
        c = texture(uCube, vec3(0.0, -1.0, 0.0)).rgb;
    } else if (idx == 12) {
        c = texture(uCube, vec3(0.0, 0.0, 1.0)).rgb;
    } else if (idx == 13) {
        c = texture(uCube, vec3(0.0, 0.0, -1.0)).rgb;
    } else if (idx == 14) {
        c = texelFetch(uMip, ivec2(2, 2), 0).rgb;
    } else {
        c = texelFetch(uMip, ivec2(1, 1), 1).rgb;
    }
    fragOut = vec4(c, 1.0);
}";
    check_pair(
        "mipmap_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{mip_es2_fs}"),
    );
    check_pair(
        "mipmap_es3",
        &format!("{VS_ES3}{QUAD_VS}"),
        &format!("{FS_ES3_RAW}{mip_es3_fs}"),
    );
}

#[test]
fn wave19_composite_nested_branch_and_varying_liveness() {
    let vs = "#version 100
precision highp float;
attribute vec3 vertexPosition;
attribute vec2 vertexTexCoord;
attribute vec4 vertexColor;
uniform mat4 mvp;
varying vec2 fragTexCoord;
varying vec4 fragColor;
void main() {
    fragTexCoord = vertexTexCoord;
    fragColor = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}";
    let fs_body = "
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
        vec3 c0 = texture2D(texture0, uv).rgb;
        vec3 c1 = texture2D(texture0, vec2(0.5) + d * (1.0 - warp * 0.07)).rgb;
        vec3 c2 = texture2D(texture0, vec2(0.5) + d * (1.0 - warp * 0.14)).rgb;
        c = (c0 + c1 + c2) * 0.3333;
        if (aberr > 0.001) {
            c.r = mix(c.r, c0.r, 0.55 * aberr);
            c.b = mix(c.b, c2.b, 0.55 * aberr);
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
    if (paperAmt > 0.0 && warp <= 0.02) {
        float p = texture2D(paper, uv * vec2(9.0, 6.75)).r;
        c *= 1.0 + (p - 0.5) * 0.08 * paperAmt;
        c = mix(c, c * vec3(1.03, 1.0, 0.95), paperAmt * 0.6);
    }
    c *= 1.0 - vignette * smoothstep(0.16, 0.6, r2);
    c = mix(c, vec3(1.0), flash);
    gl_FragColor = vec4(c, 1.0);
}";
    check_pair("composite_es2", vs, &format!("{FS_ES2}{fs_body}"));
    let alu_fs = "
VARY vec2 vUv;
uniform vec4 uParams;
void main() {
    vec2 p = (vUv - 0.5) * vec2(uParams.y, 1.0) * 6.0;
    float h = 0.0;
    vec2 g = vec2(0.0);
    float a = 0.5;
    for (int k = 0; k < 24; k++) {
        float fk = float(k);
        vec2 d = vec2(cos(fk * 2.399963), sin(fk * 2.399963));
        float f = 0.6 + 0.09 * fk;
        float s = dot(d, p) * f + uParams.x * (0.3 + 0.02 * fk) + fk * 1.7;
        h += a * sin(s);
        g += (a * f * cos(s)) * d;
        a *= 0.93;
    }
    vec3 n = normalize(vec3(-0.35 * g, 1.0));
    vec3 l = normalize(vec3(0.4, 0.5, 0.75));
    float diff = max(dot(n, l), 0.0);
    vec3 hv = normalize(l + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(dot(n, hv), 0.0), 12.0);
    vec3 base = 0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + 1.3 * h);
    FRAG = vec4(base * (0.25 + 0.75 * diff) + 0.3 * spec, 1.0);
}";
    check_pair(
        "basic_alu_es2",
        &format!("{VS_ES2}{QUAD_VS}"),
        &format!("{FS_ES2}{alu_fs}"),
    );
}

#[test]
fn wave22_strided_vec4_uniform_base_sharing() {
    let skin_vs = format!(
        "{VS_ES2}\n\
ATTR vec3 aPos;\n\
ATTR vec3 aNrm;\n\
ATTR vec4 aBoneIdx;\n\
ATTR vec4 aBoneW;\n\
ATTR vec3 aColor;\n\
uniform vec4 uBones[96];\n\
VARY vec3 vColor;\n\
vec3 xform(int b, vec3 p) {{\n\
    vec4 r0 = uBones[b * 3];\n\
    vec4 r1 = uBones[b * 3 + 1];\n\
    vec4 r2 = uBones[b * 3 + 2];\n\
    return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);\n\
}}\n\
void main() {{\n\
    vec3 sp = xform(int(aBoneIdx.x), aPos) * aBoneW.x\n\
            + xform(int(aBoneIdx.y), aPos) * aBoneW.y\n\
            + xform(int(aBoneIdx.z), aPos) * aBoneW.z\n\
            + xform(int(aBoneIdx.w), aPos) * aBoneW.w;\n\
    vColor = aColor * (0.35 + 0.65 * max(dot(normalize(aNrm), normalize(vec3(0.3, 0.4, 0.85))), 0.0));\n\
    gl_Position = vec4(sp, 1.0);\n\
}}"
    );
    let skin_fs =
        format!("{FS_ES2}\nVARY vec3 vColor;\nvoid main() {{ FRAG = vec4(vColor, 1.0); }}");
    check_pair("skin_es2_strided_vec4", &skin_vs, &skin_fs);

    let rig_vs = "#version 100\nprecision highp float;\n\
attribute vec3 vertexPosition;\n\
attribute vec3 vertexNormal;\n\
attribute vec2 vertexTexCoord;\n\
uniform mat4 mvp;\n\
uniform vec4 bones[256];\n\
varying vec3 vN;\n\
varying vec4 vC;\n\
void main() {\n\
    int i = int(vertexTexCoord.x + 0.5) * 4;\n\
    vec4 r0 = bones[i];\n\
    vec4 r1 = bones[i + 1];\n\
    vec4 r2 = bones[i + 2];\n\
    vec3 p = vertexPosition;\n\
    vec3 w = vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);\n\
    vN = normalize(vec3(dot(r0.xyz, vertexNormal), dot(r1.xyz, vertexNormal), dot(r2.xyz, vertexNormal)));\n\
    vC = bones[i + 3] + vec4(float(i) * 0.001);\n\
    gl_Position = mvp * vec4(w, 1.0);\n\
}";
    let rig_fs = "#version 100\nprecision highp float;\nvarying vec3 vN;\nvarying vec4 vC;\nvoid main() { gl_FragColor = vC * abs(vN.z); }";
    check_pair("rig_es2_strided_vec4_live_scaled", rig_vs, rig_fs);

    let stride2_vs = format!(
        "{VS_ES2}\n\
ATTR vec3 aPos;\n\
ATTR float aIdx;\n\
uniform vec4 uPairs[32];\n\
VARY vec4 vOut;\n\
void main() {{\n\
    int b = int(aIdx);\n\
    int k = b + b;\n\
    vOut = uPairs[k] + uPairs[k + 1];\n\
    gl_Position = vec4(aPos, 1.0);\n\
}}"
    );
    let stride2_fs = format!("{FS_ES2}\nVARY vec4 vOut;\nvoid main() {{ FRAG = vOut; }}");
    check_pair("stride2_add_self_vec4", &stride2_vs, &stride2_fs);
}
