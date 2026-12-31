//! Forms of declarations, types and builtin functions, each in a small shader
//! with a known result.
use super::*;

/// Uniforms whose words count up: 1, 2, 3 and so on in the order of memory.
const SCENE: &str = "#version 300 es
precision highp float;
precision highp int;
struct Light { vec3 position; float power; vec3 color; };
struct Pair { Light lamp; float list[3]; ivec2 at; };
layout(std140) uniform Frame {
    mat4 view;            // words 0 to 15
    Light lights[3];      // 16, eight words each
    vec4 tint;            // 40
    bool on; bool off;    // 44, 45
    ivec2 size;           // 46, 47
    float weights[4];     // 48, four words each
    layout(row_major) mat2x3 turned; // 64, three rows of four words
} frame;
layout(std140) uniform Plain { Pair pairs[2]; uint last; };
uniform Light sun;
uniform Light lamps[2];
uniform bool flag, flags[2];
uniform mat3 turn;
uniform ivec3 cell;
uniform int one;
in vec2 uv;
out vec4 color;
";

fn scene() -> Env {
    let mut env = Env {
        depth: [0.25, 2.0],
        back: true,
        point: [0.125, 0.75],
        ..Env::default()
    };
    let count = |first: usize, n: usize| -> Vec<u32> {
        let numbers = first..first + n;
        numbers.map(|v| (v as f32).to_bits()).collect()
    };
    let mut frame = count(0, 80);
    (frame[44], frame[45]) = (7, 0);
    (frame[46], frame[47]) = (46, 47);
    let mut plain = count(100, 60);
    // A pair is a light of eight words, three of four words, and two integers.
    for pair in 0..2 {
        for i in 0..2 {
            let word = pair * 24 + 20 + i;
            plain[word] = 100 + word as u32;
        }
    }
    plain[48] = 148;
    env.named.insert("Frame", frame);
    env.named.insert("Plain", plain);
    for (name, first) in [("sun", 200), ("lamps[0]", 210), ("lamps[1]", 220)] {
        let member = |member: &str| -> &'static str { format!("{name}.{member}").leak() };
        env.named.insert(member("position"), count(first, 3));
        env.named.insert(member("power"), count(first + 3, 1));
        env.named.insert(member("color"), count(first + 4, 3));
    }
    env.named.insert("flag", count(1, 1));
    env.named.insert("flags", count(0, 2));
    env.named.insert("turn", count(1, 9));
    env.named.insert("cell", vec![3, 4, (-5i32) as u32]);
    env.named.insert("one", vec![1]);
    env.named.insert("uv", count(5, 2));
    env
}

#[track_caller]
fn scene_gives(code: &str, expected: [f32; 4]) {
    let code = if code.contains("main") {
        code.to_owned()
    } else {
        format!("void main() {{ {code} }}")
    };
    let found = outputs(Stage::Fragment, &format!("{SCENE}{code}"), &[scene()]);
    let found = found[0].clone().expect("discarded");
    let close = found
        .iter()
        .zip(expected)
        .all(|(a, b)| (a - b).abs() <= 1e-3 * b.abs().max(1.0));
    assert!(close, "{found:?} instead of {expected:?}\n{code}");
}

#[test]
fn uniform_blocks_can_hold_structures() {
    for (code, expected) in [
        ("color = frame.view[2];", [8., 9., 10., 11.]),
        ("color.x = frame.view[one][3];", [7., 0., 0., 1.]),
        ("color.xyz = frame.lights[1].color;", [28., 29., 30., 1.]),
        (
            "color.xyz = frame.lights[one + 1].color;",
            [36., 37., 38., 1.],
        ),
        ("color.x = frame.lights[one].power;", [27., 0., 0., 1.]),
        ("color = frame.tint.wzyx;", [43., 42., 41., 40.]),
        ("color.xy = vec2(frame.on, frame.off);", [1., 0., 0., 1.]),
        ("color.xy = vec2(frame.size.yx);", [47., 46., 0., 1.]),
        ("color.x = frame.weights[one + 2];", [60., 0., 0., 1.]),
        ("color.xyz = frame.turned[1];", [65., 69., 73., 1.]),
        ("color.x = frame.turned[one][one + 1];", [73., 0., 0., 1.]),
        // Whole structures and arrays as values.
        (
            "Light l = frame.lights[one]; color = vec4(l.position, l.power);",
            [24., 25., 26., 27.],
        ),
        (
            "float w[4] = frame.weights; color.x = w[1] + w[3];",
            [112., 0., 0., 1.],
        ),
        (
            "color.x = float(frame.weights.length() + frame.lights.length());",
            [7., 0., 0., 1.],
        ),
        // Members of members, in a block without a name for the shader.
        ("color.xyz = pairs[one].lamp.color;", [128., 129., 130., 1.]),
        ("color.x = pairs[one].list[2];", [140., 0., 0., 1.]),
        ("color.x = pairs[1].list[one + 1];", [140., 0., 0., 1.]),
        ("color.x = pairs[one].list[one];", [136., 0., 0., 1.]),
        ("color.xy = vec2(pairs[1].at);", [144., 145., 0., 1.]),
        ("color.x = float(last);", [148., 0., 0., 1.]),
    ] {
        scene_gives(code, expected);
    }
}

#[test]
fn each_element_of_an_array_of_blocks_is_a_block() {
    let source = "#version 300 es
        precision highp float;
        layout(std140) uniform Bone { vec4 head; vec4 rows[2]; } bones[3];
        uniform int one;
        out vec4 color;
        void main() {
            const int LAST = 2;
            color = vec4(bones[0].head.x, bones[1].rows[one].y, bones[LAST].rows[0].z, 1.0);
        }";
    let mut env = Env::default();
    for (name, first) in [("Bone[0]", 0), ("Bone[1]", 100), ("Bone[2]", 200)] {
        let words = (first..first + 12).map(|v| (v as f32).to_bits());
        env.named.insert(name, words.collect());
    }
    env.named.insert("one", vec![1]);
    let found = outputs(Stage::Fragment, source, &[env]);
    assert_eq!(found, [Some(vec![0., 109., 206., 1.])]);

    // The program gathers the words of each block from its own buffer.
    let vertex = "#version 300 es
        in vec4 at; void main() { gl_Position = at; }";
    let vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, source).unwrap();
    let program = super::super::link(&vertex, &fragment).unwrap();
    let blocks = program.blocks();
    let names: Vec<_> = blocks.blocks.iter().map(|b| &*b.name).collect();
    assert_eq!(names, ["Bone[0]", "Bone[1]", "Bone[2]"]);
    let words: Vec<_> = blocks.words.iter().map(|w| (w.block, w.offset)).collect();
    let expected = (0..3).flat_map(|b| (0..12).map(move |w| (b, 4 * w)));
    assert_eq!(words, expected.collect::<Vec<_>>());
}

#[test]
fn structures_can_be_uniforms_of_their_own() {
    scene_gives(
        "color = vec4(sun.color, sun.power);",
        [204., 205., 206., 203.],
    );
    scene_gives("color.xyz = lamps[1].position;", [220., 221., 222., 1.]);
    scene_gives("color.x = lamps[one].power;", [223., 0., 0., 1.]);
    scene_gives(
        "float sum(Light all[2]) { return all[0].power + all[1].power; }
        void main() { color.x = sum(lamps); }",
        [436., 0., 0., 1.],
    );
    scene_gives(
        "color.xyz = turn[2]; color.x -= turn[one][0];",
        [3., 8., 9., 1.],
    );
    scene_gives("color.xyz = vec3(cell);", [3., 4., -5., 1.]);
    scene_gives(
        "color.xyz = vec3(flag, flags[0], flags[one]);",
        [1., 0., 1., 1.],
    );
}

#[test]
fn booleans_are_a_type_of_their_own() {
    scene_gives(
        "float kind(bool b) { return 1.0; }
        float kind(float f) { return 2.0; }
        float kind(int i) { return 3.0; }
        void main() { color = vec4(kind(flag), kind(1.0), kind(one), kind(bool(2.5))); }",
        [1., 2., 3., 1.],
    );
    scene_gives(
        "color = vec4(bool(0.5), bool(0.0), bool(cell.z), float(true) + float(int(flag)));",
        [1., 0., 1., 2.],
    );
    scene_gives(
        "bvec3 b = bvec3(uv, 0.0); bvec3 c = bvec3(true, false, false);
        color = vec4(b == c, b != c, any(b), all(not(b)));",
        [0., 1., 1., 0.],
    );
    scene_gives(
        "color = vec4(flag ^^ true, flag ^^ false, (one == 1) == flag, flag != true);",
        [0., 1., 1., 0.],
    );
    scene_gives(
        "color = mix(vec4(1.0), vec4(2.0), bvec4(uv.x > 0.0, uv.x < 0.0, flag, false));",
        [2., 1., 2., 1.],
    );
    for wrong in [
        "if (1.0) color = vec4(0.0);",
        "color = vec4(flag + 1.0);",
        "bool b = 1.0;",
        "color = vec4(1.0 && flag);",
        "float f = flag;",
    ] {
        let source = format!("{SCENE}void main() {{ {wrong} }}");
        assert!(
            compile_general_shader(Stage::Fragment, &source).is_err(),
            "{wrong}"
        );
    }
}

#[test]
fn values_of_all_types_can_be_compared_and_assigned() {
    scene_gives(
        "Light a = sun, b = sun; b.color.y += 1.0;
        mat3 m = turn; m[1][1] += 1.0;
        color = vec4(a == sun, a == b, turn != m, vec3(cell) == vec3(3.0, 4.0, -5.0));",
        [1., 0., 1., 1.],
    );
    scene_gives(
        "Light a[2]; a[one] = sun; a[one].color.zx = vec2(1.0, 2.0); a[0] = a[1];
        color = vec4(a[0].color, a[one].power);",
        [2., 205., 1., 203.],
    );
    scene_gives(
        "mat2 m = mat2(1.0, 2.0, 3.0, 4.0); m *= mat2(0.0, 1.0, 1.0, 0.0); m += mat2(1.0);
        vec2 v = vec2(1.0, 2.0); v *= m; vec3 w = vec3(1.0); w.zy += v; ivec2 i = ivec2(3, 4);
        i++; --i.y;
        color = vec4(w, float(i.x * 10 + i.y));",
        [1., 8., 13., 44.],
    );
    scene_gives(
        "int a = 1, b, c; a += (b = 2, c = b * 3); color = vec4(a, b, c, (a = 5) + a);",
        [7., 2., 6., 10.],
    );
}

#[test]
fn functions_can_write_outputs_and_discard() {
    scene_gives(
        "float total = 0.5;
        void add(float v) { total += v; }
        void shade(const vec3 c) { color.rgb = c; add(1.0); }
        void finish();
        void main() { color.a = 0.25; shade(vec3(3.0)); finish(); }
        void finish() { color.r = total; }",
        [1.5, 3., 3., 0.25],
    );
    let cut = "void cut(float v) { if (v > 4.0) discard; color.r = 1.0; }
        void main() { cut(uv.x); color = vec4(1.0); }";
    let found = outputs(Stage::Fragment, &format!("{SCENE}{cut}"), &[scene()]);
    assert_eq!(found, [None]);
    // Only threads that call the function are affected.
    scene_gives(
        &cut.replace("cut(uv.x)", "if (uv.x < 5.0) cut(uv.x)"),
        [1.; 4],
    );
    // An output can be read, and written in a loop.
    scene_gives(
        "color = vec4(1.0); for (int i = 0; i < cell.y; i++) color.x += color.y;",
        [5., 1., 1., 1.],
    );
}

#[test]
fn a_vertex_shader_can_write_its_outputs_in_parts() {
    let source = "#version 300 es
        struct Edge { vec2 at; float width; };
        layout(location = 2) in mat3 turn;
        in ivec2 cell;
        out vec4 both;
        out vec2 list[3];
        flat out ivec2 kept;
        out Edge edge;
        out Block { vec2 inside; flat int count; } block;
        out Loose { float alone; };
        void main() {
            both.xy = turn[1].xy;
            both.zw = turn[2].yz;
            for (int i = 0; i < 3; i++) list[i] = vec2(i, i + cell.x);
            list[cell.y].x = 9.0;
            edge.at = vec2(7.0); edge.width = 8.0;
            block.inside = both.yz; block.count = cell.x;
            alone = 6.0;
            gl_Position.w = 1.0; gl_Position.xyz = turn[0];
        }";
    let mut env = Env::default();
    let words = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let turn = [1., 2., 3., 0., 4., 5., 6., 0., 7., 8., 9., 0.];
    env.named.insert("turn", words(&turn));
    env.named.insert("cell", vec![3, 1]);
    let found = outputs(Stage::Vertex, source, &[env]);
    // `kept` is never written, which the other stage may not care about.
    let count = f32::from_bits(3);
    let expected = [
        [1., 2., 3., 1.].as_slice(),
        &[4., 5., 8., 9.],
        &[0., 3., 9., 4., 2., 5.],
        &[0., 0.],
        &[7., 7., 8.],
        &[5., 8.],
        &[count],
        &[6.],
    ];
    assert_eq!(found, [Some(expected.concat())]);
    let shader = compile_general_shader(Stage::Vertex, source).unwrap();
    let locations: Vec<_> = shader.general_attrs.iter().map(|a| a.location).collect();
    assert_eq!(locations, [Some(2), Some(3), Some(4), None]);

    // The fragment shader can give the instance of the block another name.
    let fragment = "#version 300 es
        precision highp float;
        struct Edge { vec2 at; float width; };
        in vec2 list[3];
        in Edge edge;
        in Block { vec2 inside; flat int count; } other;
        out vec4 color;
        void main() {
            color = vec4(list[2] + list[other.count], edge.width, other.inside.x);
        }";
    let mut env = Env::default();
    env.named.insert(
        "list",
        words(&[1., 2., 0., 0., 3., 4., 0., 0., 5., 6., 0., 0.]),
    );
    env.named
        .insert("edge", words(&[7., 7., 0., 0., 8., 0., 0., 0.]));
    env.named.insert("inside", words(&[5., 8., 0., 0.]));
    env.named.insert("count", vec![1, 0, 0, 0]);
    let found = outputs(Stage::Fragment, fragment, &[env]);
    assert_eq!(found, [Some(vec![8., 10., 8., 5.])]);
    let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
    super::super::link(&shader, &fragment).unwrap();
}

#[test]
fn pixels_know_their_place() {
    scene_gives(
        "color = vec4(gl_FragCoord.zw, gl_FrontFacing, gl_PointCoord.y);",
        [0.25, 2., 0., 0.75],
    );
}

#[test]
fn pixels_know_whether_they_are_only_there_for_derivatives() {
    let source = "#version 310 es
        precision highp float;
        out vec4 color;
        void main() {
            color = vec4(gl_HelperInvocation, !gl_HelperInvocation, 2, 3);
        }";
    let env = |helper| Env {
        helper,
        ..Env::default()
    };
    let found = outputs(Stage::Fragment, source, &[env(false), env(true)]);
    let expected = [[0., 1., 2., 3.], [1., 0., 2., 3.]].map(|v| Some(v.to_vec()));
    assert_eq!(found, expected);
    let old = source.replace("310", "300");
    let refused = compile_general_shader(Stage::Fragment, &old);
    refused.map(drop).unwrap_err();
}

#[test]
#[allow(clippy::approx_constant, reason = "the results have few digits")]
fn builtin_functions_of_es_300() {
    let k = "float k = float(one);";
    for (code, expected) in [
        (
            "reflect(vec4(k, -k, 0, 0), vec4(0, k, 0, 0))",
            [1., 1., 0., 0.],
        ),
        (
            "refract(vec4(0, -k, 0, 0), vec4(0, k, 0, 0), 0.5)",
            [0., -1., 0., 0.],
        ),
        (
            "refract(vec4(0.8, -0.6, 0, 0), vec4(0, k, 0, 0), 2.0)",
            [0.; 4],
        ),
        ("faceforward(vec4(k), vec4(k), vec4(k))", [-1.; 4]),
        ("faceforward(vec4(k), vec4(k), vec4(-k))", [1.; 4]),
        (
            "vec4(ceil(k * 1.2), ceil(k * -1.2), trunc(k * 1.7), trunc(k * -1.7))",
            [2., -1., 1., -1.],
        ),
        (
            "vec4(radians(k * 180.0), degrees(k), tan(k), atan(k))",
            [3.14159, 57.2958, 1.5574, 0.7854],
        ),
        (
            "vec4(asin(k * 0.5), acos(k * 0.5), asin(-k), acos(-k))",
            [0.5236, 1.0472, -1.5708, 3.14159],
        ),
        (
            "vec4(sinh(k), cosh(k), tanh(k), asinh(k))",
            [1.1752, 1.54308, 0.76159, 0.88137],
        ),
        (
            "vec4(acosh(k * 2.0), atanh(k * 0.5), asinh(-k), tanh(k * 99.0))",
            [1.31696, 0.54931, -0.88137, 1.],
        ),
        (
            "vec4(roundEven(k * 2.5), roundEven(k * 3.5), sign(-k), fract(-k * 0.25))",
            [2., 4., -1., 0.75],
        ),
        (
            "vec4(isnan(k), isinf(k), isinf(k / (k - 1.0)), isnan(uintBitsToFloat(0x7fc00000u)))",
            [0., 0., 1., 1.],
        ),
        (
            "vec4(unpackSnorm2x16(packSnorm2x16(vec2(k * 0.5, -k))), unpackUnorm2x16(packUnorm2x16(vec2(k * 0.25, k))))",
            [0.5, -1., 0.25, 1.],
        ),
        (
            "vec4(unpackHalf2x16(packHalf2x16(vec2(k * 1.5, -k * 0.25))), unpackHalf2x16(0x7bff0001u))",
            [1.5, -0.25, 5.96e-8, 65504.],
        ),
        (
            "vec4(determinant(mat3(2.0 * k)), determinant(mat2(k, 2, 3, 4)), transpose(mat2(k, 2, 3, 4))[0])",
            [8., -2., 1., 3.],
        ),
        (
            "vec4(inverse(mat2(k, 2, 3, 4)) * vec2(1, 2), (inverse(mat3(2.0 * k)) * vec3(4.0)).xy)",
            [1., 0., 2., 2.],
        ),
        (
            "inverse(mat4(k,0,0,0, 0,2,0,0, 0,0,4,0, 5,6,8,1)) * vec4(5, 6, 8, 1)",
            [0., 0., 0., 1.],
        ),
        (
            "vec4(matrixCompMult(mat2(k, 2, 3, 4), mat2(2.0, 3.0, 4.0, 5.0)))",
            [2., 6., 12., 20.],
        ),
        (
            "vec4(outerProduct(vec2(k, 2), vec2(3, 4)))",
            [3., 6., 4., 8.],
        ),
        ("vec4(mat2(turn)[1], mat3x2(turn)[2])", [4., 5., 7., 8.]),
        (
            "vec4(cross(vec3(k, 0, 0), vec3(0, k, 0)), distance(vec2(k), vec2(4, 5)))",
            [0., 0., 1., 5.],
        ),
    ] {
        scene_gives(&format!("{k} color = {code};"), expected);
    }
    scene_gives(
        "vec2 whole; vec2 rest = modf(vec2(cell.xz) * 1.25, whole); color = vec4(rest, whole);",
        [0.75, -0.25, 3., -6.],
    );
    // Functions of constants are constants themselves.
    scene_gives(
        "const float ROOT = sqrt(16.0); float list[int(ROOT)]; const vec2 N = normalize(vec2(3, 4));
        color = vec4(list.length(), N, pow(2.0, ROOT));",
        [4., 0.6, 0.8, 16.],
    );
}

#[test]
fn limits_are_constants() {
    scene_gives(
        "const int UNITS = gl_MaxVertexTextureImageUnits; float list[UNITS];
        color = vec4(list.length(), gl_MaxCombinedTextureImageUnits,
            gl_MinProgramTexelOffset, gl_MaxProgramTexelOffset);",
        [16., 48., -8., 7.],
    );
}

#[test]
fn desktop_versions_turn_integers_into_numbers() {
    let fragment = |code: &str| {
        format!(
            "#version 330 core\nuniform int one; uniform float x; out vec4 color;
            float twice(float v) {{ return v * 2; }} float three() {{ return 3; }}
            void main() {{ color = {code}; }}"
        )
    };
    let mut env = Env::default();
    env.named.insert("one", vec![1]);
    env.named.insert("x", vec![0.5f32.to_bits()]);
    let envs = [env];
    for (code, expected) in [
        (
            "vec4(pow(x, 2), max(x, 1), min(one, x), clamp(x, 1, 2))",
            [0.25, 1., 0.5, 1.],
        ),
        (
            "vec4(max(one, 3), clamp(one, 2, 5), abs(-one), mix(one, 3, x))",
            [3., 2., 1., 2.],
        ),
        (
            "vec4(twice(one), three(), step(one, x), atan(0, one))",
            [2., 3., 0., 0.],
        ),
        (
            "vec4(vec2(one, 2) * 3, smoothstep(0, 1, x), radians(180) - 3)",
            [3., 6., 0.5, 0.141_592_7],
        ),
    ] {
        let found = outputs(Stage::Fragment, &fragment(code), &envs);
        let found = found[0].clone().unwrap();
        let close = found
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-3);
        assert!(close, "{found:?} instead of {expected:?}\n{code}");
        // OpenGL ES wants the same types.
        let es = fragment(code).replace("330 core", "300 es\nprecision highp float;");
        assert!(compile_general_shader(Stage::Fragment, &es).is_err());
    }
}

#[test]
fn any_value_can_be_an_argument() {
    scene_gives(
        "vec4 add(vec4 a, vec4 b) { return a + b; }
        void swap(inout vec2 a, vec2 b) { a = b; }
        void main() {
            vec4 v = vec4(uv, 1.0, 2.0);
            swap(v.zw, v.xx);
            color = add(v.xyxy, v.wwwx);
        }",
        [10., 11., 10., 11.],
    );
}

#[test]
fn subscripts_that_no_thread_uses_can_be_out_of_range() {
    scene_gives(
        "float at(float list[3], int i) { return i < 3 ? list[i] : 9.0; }
        void main() {
            float list[3] = float[](1.0, 2.0, 3.0);
            for (int i = 0; i < 5; i++) {
                color.x += at(list, i);
                if (i < 3) list[i] = 0.0;
            }
            color.yzw = vec3(list[0], list[1], list[2]);
        }",
        [24., 0., 0., 0.],
    );
    let wrong = format!("{SCENE}void main() {{ color.x = frame.weights[4]; }}");
    assert!(compile_general_shader(Stage::Fragment, &wrong).is_err());
}

#[test]
fn a_shader_can_have_functions_with_the_names_of_builtin_ones() {
    scene_gives(
        "float round(float v, float to) { return floor(v / to + 0.5) * to; }
        vec3 mix(vec3 a) { return a * 2.0; }
        void main() { color = vec4(round(7.0, 5.0), round(1.75), mix(vec3(1.0)).x, mix(1.0, 3.0, 0.5)); }",
        [5., 2., 2., 2.],
    );
}

#[test]
fn scopes_end_where_the_language_says() {
    scene_gives(
        "int a = 5;
        void main() {
            float s = 0.0;
            int i = 0;
            while (bool a = i < 3) { s += float(a); i++; }
            if (flag) int a = 100;
            { int a = 1000; }
            for (int a = 0; a < 2; a++) s += 10.0;
            color = vec4(s, a, i, 0.0);
        }",
        [23., 5., 3., 0.],
    );
    scene_gives(
        "struct S { float a; };
        void main() {
            struct T { vec2 b; } t; t.b = uv;
            { struct S { vec2 a; }; S s = S(vec2(7.0)); color.zw = s.a; }
            S s = S(3.0); color.x = s.a; color.y = t.b.y;
        }",
        [3., 6., 7., 7.],
    );
}

#[test]
fn samplers_can_be_parameters_members_and_elements() {
    let source = "#version 300 es
        precision highp float;
        struct Material { sampler2D map; float scale; };
        uniform sampler2D first, list[3];
        uniform Material material;
        uniform int one;
        out vec4 color;
        vec4 at(sampler2D image, int x) { return texelFetch(image, ivec2(x, 0), 0); }
        vec4 of(Material m) { return at(m.map, 3) * m.scale; }
        void main() {
            color = at(first, 1) + at(list[2], 2) + of(material) + at(list[one], 4);
        }";
    let shader = compile_general_shader(Stage::Fragment, source).unwrap();
    let names: Vec<_> = shader.general_samplers.iter().map(|s| &*s.name).collect();
    assert_eq!(
        names,
        ["first", "list[0]", "list[1]", "list[2]", "material.map"]
    );
    // An element that is known at run time only is looked up in all of them.
    let units: Vec<_> = shader.lookups.iter().map(|l| l.unit).collect();
    assert_eq!(units.len(), 6);
    let mut env = Env::default();
    env.named.insert("one", vec![1]);
    env.named.insert("material.scale", vec![2f32.to_bits()]);
    let red = |x: i32| f32::from(interp::texel(x, 0)[0]) / 255.0;
    let found = outputs(Stage::Fragment, source, &[env])[0].clone().unwrap();
    let expected = red(1) + red(2) + 2.0 * red(3) + red(4);
    assert!((found[0] - expected).abs() < 1e-5, "{found:?} {expected}");
}

#[test]
fn shaders_name_the_places_of_uniforms_and_the_units_of_samplers() {
    let vertex = "#version 310 es
        in vec4 at; struct S { vec4 a; float b[2]; }; layout(location = 7) uniform S s;
        layout(location = 30) uniform vec4 both; uniform vec4 free;
        void main() { gl_Position = at + s.a * s.b[1] + both + free; }";
    let fragment = "#version 310 es
        precision highp float; uniform vec4 both; layout(location = 3) uniform float list[4];
        layout(location = 20, binding = 5) uniform sampler2D images[2];
        layout(binding = 9) uniform sampler2D other; layout(location = 100) uniform float unused;
        layout(location = 40) uniform vec4 free; uniform int one; out vec4 color;
        void main() {
            color = both * list[one] + texture(images[1], vec2(0)) + texture(other, vec2(0));
        }";
    let link = |fragment: &str| {
        let vertex = compile_general_shader(Stage::Vertex, vertex)?;
        let fragment = compile_general_shader(Stage::Fragment, fragment)?;
        link_with_indexed_targets(&vertex, &fragment, 0, &[], 1)
    };
    let program = link(fragment).unwrap();
    assert!(program.uniform_locations());
    let uniforms = program.uniforms().iter();
    let mut places: Vec<_> = uniforms.map(|u| (&*u.name, u.location)).collect();
    places.sort();
    let expected = [
        ("both", Some(30)),
        ("free", Some(40)), // which the other stage says without a use
        ("list", Some(3)),
        ("one", None),
        ("s.a", Some(7)),
        ("s.b", Some(8)),
    ];
    assert_eq!(places, expected);
    let samplers = (0..program.sampler_count()).map(|i| {
        let place = program.sampler_place(i);
        (program.sampler_at(i).unwrap(), place.location, place.unit)
    });
    let samplers: Vec<_> = samplers.collect();
    let expected = [
        ("images[0]", Some(20), Some(5)),
        ("images[1]", Some(21), Some(6)),
        ("other", None, Some(9)),
    ];
    assert_eq!(samplers, expected);

    let change = |from: &str, to: &str| {
        assert!(fragment.contains(from));
        link(&fragment.replace(from, to))
            .map(drop)
            .unwrap_err()
            .to_string()
    };
    for (from, to, why) in [
        (
            "uniform vec4 both",
            "layout(location = 31) uniform vec4 both",
            "differs",
        ),
        ("location = 3)", "location = 5)", "same location"),
        ("location = 100", "location = 1024", "too large"),
        ("location = 20", "location = 7", "same location"),
        ("location = 100", "location = 9", "same location"),
        ("location = 100", "location = 21", "same location"),
        ("location = 40", "location = 30", "same location"),
        ("binding = 9", "binding = 48", "texture unit"),
        (
            "uniform vec4 both",
            "layout(binding = 1) uniform vec4 both",
            "binding",
        ),
        ("location = 100", "offset = 100", "only atomic counters"),
    ] {
        let error = change(from, to);
        assert!(error.contains(why), "{to}: {error}");
    }
}

#[test]
fn lookup_functions_of_all_versions_have_their_meaning() {
    use lookups::{Access, ArrayLod, LookupKind};
    let kinds = |version: &str, declarations: &str, call: &str| -> Vec<LookupKind> {
        let (output, color) = if version.contains("es") {
            ("out vec4 color;", "color")
        } else {
            ("", "gl_FragColor")
        };
        let source = format!(
            "#version {version}\nprecision highp float; {declarations} uniform vec4 p; {output}
            void main() {{ {color} = vec4({call}); }}"
        );
        let shader = compile_general_shader(Stage::Fragment, &source);
        let shader = shader.unwrap_or_else(|e| panic!("{e:?}\n{source}"));
        shader.lookups.iter().map(|l| l.kind).collect()
    };
    let new = |call| {
        kinds(
            "300 es",
            "uniform sampler2D t; uniform highp sampler3D v; uniform highp sampler2DArray a; uniform highp sampler2DShadow s; uniform samplerCube c; uniform highp sampler2DArrayShadow b; uniform highp samplerCubeShadow d;",
            call,
        )
    };
    let old = |call| kinds("100", "uniform sampler2D t; uniform samplerCube c;", call);
    let desktop = |call| {
        kinds(
            "120",
            "uniform sampler2D t; uniform sampler2DShadow s;",
            call,
        )
    };
    for found in [
        new("texture(t, p.xy)"),
        new("textureProj(t, p)"),
        new("textureProj(t, p.xyz)"),
        new("texture(t, p.xy, 0.0)"),
        old("texture2D(t, p.xy)"),
        old("texture2DProj(t, p)"),
        desktop("texture2D(t, p.xy)"),
    ] {
        assert_eq!(found, [LookupKind::Sample2D]);
    }
    for found in [
        new("textureLod(t, p.xy, p.z)"),
        new("textureProjLod(t, p, p.z)"),
        old("texture2DLodEXT(t, p.xy, p.z)"),
    ] {
        assert!(matches!(found[..], [LookupKind::Lod { .. }]), "{found:?}");
    }
    let bias = new("texture(t, p.xy, p.z)");
    assert!(matches!(bias[..], [LookupKind::Bias { .. }]));
    for found in [
        new("texture(s, p.xyz)"),
        new("textureProj(s, p)"),
        desktop("shadow2D(s, p.xyz)"),
    ] {
        assert!(
            matches!(found[..], [LookupKind::Shadow { .. }]),
            "{found:?}"
        );
    }
    let fetch = new("texelFetchOffset(t, ivec2(p.xy), 1, ivec2(2, 3))");
    assert!(matches!(fetch[..], [LookupKind::Fetch { layer: None, .. }]));
    let any = |found: &[LookupKind]| -> Access {
        match *found {
            [LookupKind::Any(access)] => access,
            _ => panic!("{found:?}"),
        }
    };
    let moved = any(&new("textureOffset(t, p.xy, ivec2(-1, 2))"));
    assert_eq!(
        (moved.offset, moved.lod),
        (Some(0x02ff), ArrayLod::Implicit)
    );
    let moved = any(&new("textureLodOffset(a, p.xyz, p.w, ivec2(3, -4))"));
    assert_eq!(moved.offset, Some(0xfc03));
    assert!(moved.layer.is_some() && matches!(moved.lod, ArrayLod::Explicit(_)));
    let level = any(&new("textureLod(v, p.xyz, p.w)"));
    assert!(level.z.is_some() && matches!(level.lod, ArrayLod::Explicit(_)));
    let compared = any(&new("textureLod(s, p.xyz, 0.0)"));
    assert!(compared.reference.is_some() && compared.lod == ArrayLod::Zero);
    let texel = any(&new("texelFetch(v, ivec3(p.xyz), 0)"));
    assert!(texel.task == lookups::Task::Fetch && texel.z.is_some());
    // The sides of a cube are smaller on its other levels as well.
    for (call, lod) in [
        ("texture(c, p.xyz)", 0),
        ("texture(c, p.xyz, p.w)", 1),
        ("textureLod(c, p.xyz, p.w)", 2),
    ] {
        let side = any(&new(call));
        assert!(side.cube && side.layer.is_none() && side.reference.is_none());
        let found = match side.lod {
            ArrayLod::Implicit => 0,
            ArrayLod::Bias(_) => 1,
            ArrayLod::Explicit(_) => 2,
            ArrayLod::Zero | ArrayLod::Steps(_) => 3,
        };
        assert_eq!(found, lod, "{call}");
    }
    let steps = |found: &[LookupKind]| match any(found) {
        access @ Access {
            lod: ArrayLod::Steps(steps),
            ..
        } => (access, steps),
        access => panic!("{access:?}"),
    };
    for (call, z, layer, compares, moved) in [
        (
            "textureGrad(t, p.xy, p.zw, p.xy)",
            false,
            false,
            false,
            false,
        ),
        (
            "textureProjGrad(t, p, p.zw, p.xy)",
            false,
            false,
            false,
            false,
        ),
        (
            "textureGrad(v, p.xyz, p.xyz, p.xyz)",
            true,
            false,
            false,
            false,
        ),
        (
            "textureGrad(a, p.xyz, p.xy, p.xy)",
            false,
            true,
            false,
            false,
        ),
        (
            "textureGrad(s, p.xyz, p.xy, p.xy)",
            false,
            false,
            true,
            false,
        ),
        ("textureGrad(b, p, p.xy, p.xy)", false, true, true, false),
        (
            "textureGradOffset(t, p.xy, p.zw, p.xy, ivec2(1))",
            false,
            false,
            false,
            true,
        ),
        (
            "textureGrad(c, p.xyz, p.xyz, p.xyz)",
            false,
            false,
            false,
            false,
        ),
        ("textureGrad(d, p, p.xyz, p.xyz)", false, false, true, false),
    ] {
        let (access, steps) = steps(&new(call));
        assert_eq!((access.z.is_some(), steps.z.is_some()), (z, z), "{call}");
        assert_eq!(access.layer.is_some(), layer, "{call}");
        assert_eq!(access.reference.is_some(), compares, "{call}");
        assert_eq!(access.offset.is_some(), moved, "{call}");
        assert_eq!(
            access.cube,
            call.contains("(c") || call.contains("(d"),
            "{call}"
        );
    }
    steps(&old("texture2DGradEXT(t, p.xy, p.zw, p.xy)"));
    let depth = any(&new("texture(d, p)"));
    assert!(depth.cube && depth.reference.is_some());
    let depth = any(&new("texture(b, p)"));
    assert!(!depth.cube && depth.reference.is_some() && depth.layer.is_some());
}

/// The GPU hangs at places that are only just outside.
#[test]
fn directions_to_an_edge_of_a_cube_stay_on_its_side() {
    let source = "#version 300 es
        precision highp float;
        uniform samplerCube c; uniform vec3 d; out vec4 color;
        void main() { color = texture(c, d); }";
    let mut directions = Vec::new();
    for i in 1..200u32 {
        let a = i as f32 / 17.0;
        for signs in 0..8u32 {
            let sign = |k: u32| if signs >> k & 1 == 0 { a } else { -a };
            directions.push([sign(0), sign(1), sign(2)]);
            directions.push([sign(0), sign(1), 0.3 * sign(2)]);
        }
    }
    directions.extend([[0.0; 3], [f32::NAN; 3], [f32::INFINITY, 1.0, 1.0]]);
    let envs: Vec<_> = directions
        .iter()
        .map(|d| {
            let mut env = Env::default();
            env.named.insert("d", d.map(f32::to_bits).to_vec());
            env
        })
        .collect();
    let found = outputs(Stage::Fragment, source, &envs);
    for (d, found) in directions.iter().zip(found) {
        let [side, x, y, _] = found.unwrap()[..] else {
            panic!("one color")
        };
        let [side, x, y] = [side, x, y].map(f32::to_bits);
        // The first one of equal axes.
        if d.iter().all(|v| v.is_finite()) && d[0] != 0.0 {
            assert_eq!(side, u32::from(d[0] < 0.0), "{d:?}");
            let last = interp::TEXELS as u32 - 1;
            assert_eq!(y, if d[1] > 0.0 { 0 } else { last }, "{d:?}");
            assert!(x <= last);
        }
    }
}

#[test]
fn gathers_take_one_component_of_four_texels() {
    use lookups::{Access, ArrayLod, LookupKind, Task};
    let compile = |version: u32, call: &str| {
        let source = format!(
            "#version {version} es
            precision highp float; uniform sampler2D t; uniform highp sampler2DArray a;
            uniform samplerCube c; uniform highp sampler2DShadow s;
            uniform highp sampler2DArrayShadow b; uniform highp samplerCubeShadow d;
            uniform highp sampler3D v; uniform vec4 p; uniform int i; out vec4 color;
            void main() {{ color = {call}; }}"
        );
        let shader = compile_general_shader(Stage::Fragment, &source);
        shader.map(|shader| match shader.lookups[..] {
            [lookup] => match lookup.kind {
                LookupKind::Any(access) => access,
                kind => panic!("{kind:?}"),
            },
            _ => panic!("{} lookups", shader.lookups.len()),
        })
    };
    let gather = |call| compile(310, call).unwrap_or_else(|e| panic!("{call}: {e:?}"));
    for (call, component, layer, compares, cube, offset) in [
        ("textureGather(t, p.xy)", 0, false, false, false, None),
        ("textureGather(t, p.xy, 3)", 3, false, false, false, None),
        (
            "textureGatherOffset(t, p.xy, ivec2(1, -2))",
            0,
            false,
            false,
            false,
            Some(0xfe01),
        ),
        (
            "textureGatherOffset(t, p.xy, ivec2(1, 0), 2)",
            2,
            false,
            false,
            false,
            Some(1),
        ),
        ("textureGather(a, p.xyz, 1)", 1, true, false, false, None),
        ("textureGather(c, p.xyz, 1)", 1, false, false, true, None),
        ("textureGather(s, p.xy, p.z)", 0, false, true, false, None),
        (
            "textureGatherOffset(s, p.xy, p.z, ivec2(2))",
            0,
            false,
            true,
            false,
            Some(0x202),
        ),
        ("textureGather(b, p.xyz, p.w)", 0, true, true, false, None),
        ("textureGather(d, p.xyz, p.w)", 0, false, true, true, None),
    ] {
        let access = gather(call);
        assert_eq!(access.task, Task::Gather(component), "{call}");
        assert_eq!(access.layer.is_some(), layer, "{call}");
        assert_eq!(access.reference.is_some(), compares, "{call}");
        assert_eq!((access.cube, access.offset), (cube, offset), "{call}");
        assert_eq!(access.lod, ArrayLod::Zero, "{call}");
        assert!(access.z.is_none(), "{call}");
    }
    let plain = Access {
        task: Task::Gather(0),
        lod: ArrayLod::Zero,
        ..Access::PLAIN
    };
    assert_eq!(gather("textureGather(t, p.xy)"), plain);
    for call in [
        "textureGather(v, p.xyz)",
        "textureGather(t, p.xyz)",
        "textureGather(t, p.xy, 4)",
        "textureGather(t, p.xy, i)",
        "textureGather(s, p.xy)",
        "textureGather(s, p.xy, p.z, 1)",
        "textureGatherOffset(c, p.xyz, ivec2(1))",
        "textureGatherOffset(t, p.xy)",
    ] {
        assert!(compile(310, call).is_err(), "{call}");
    }
    // The older version does not have these functions.
    assert!(compile(300, "textureGather(t, p.xy)").is_err());
    // A level is asked for twice, and needs no layer and no depth.
    let levels = |version, sampler: &str, call: &str| {
        let source = format!(
            "#version {version} es
            precision highp float; uniform highp {sampler} t; uniform vec4 p; out vec4 color;
            void main() {{ color = vec4({call}, 0.0, 1.0); }}"
        );
        compile_general_shader(Stage::Fragment, &source).map(|shader| shader.lookups)
    };
    for (sampler, size) in [
        ("sampler2D", "xy"),
        ("sampler2DShadow", "xy"),
        ("sampler2DArray", "xy"),
        ("sampler3D", "xyz"),
        ("samplerCube", "xyz"),
    ] {
        let call = format!("textureQueryLod(t, p.{size})");
        let found = levels(320, sampler, &call).unwrap_or_else(|e| panic!("{sampler}: {e:?}"));
        let tasks = found.iter().map(|lookup| {
            assert!(lookup.implicit(), "{sampler}");
            match lookup.kind {
                LookupKind::Any(access) => (access.task, access.z.is_some(), access.cube),
                kind => panic!("{kind:?}"),
            }
        });
        let tasks: Vec<_> = tasks.collect();
        let of = |existing| {
            let task = Task::Level { existing };
            (task, sampler == "sampler3D", sampler == "samplerCube")
        };
        assert_eq!(tasks, [of(true), of(false)], "{sampler}");
        assert!(levels(310, sampler, &call).is_err(), "{sampler}");
        assert!(levels(320, sampler, "textureQueryLod(t, p)").is_err());
    }
    // The four texels come in the order of the language.
    let source = format!(
        "#version 310 es
        precision highp float; uniform sampler2D t; out vec4 color;
        void main() {{ color = textureGather(t, vec2(3.0, 2.0) / {:.1}, 1); }}",
        interp::TEXELS as f32
    );
    let found = outputs(Stage::Fragment, &source, &[Env::default()]);
    let texels = [[2, 2], [3, 2], [3, 1], [2, 1]].map(|[x, y]| interp::texel(x, y)[1]);
    let texels = texels.map(|v| f32::from(v) / 255.0).to_vec();
    assert_eq!(found, [Some(texels)]);
}

#[test]
fn the_size_of_a_texture_comes_from_the_driver() {
    let source = "#version 300 es
        precision highp float;
        uniform sampler2D t; uniform int one; out vec4 color;
        void main() { color = vec4(textureSize(t, 0), textureSize(t, one + 1)); }";
    let mut env = Env::default();
    env.named.insert("one", vec![1]);
    env.named.insert("gl_TextureSize.t", vec![64, 3, 1]);
    let found = outputs(Stage::Fragment, source, &[env]);
    assert_eq!(found, [Some(vec![64., 3., 16., 1.])]);
}

fn integer_outputs(declarations: &str, code: &str) -> Vec<u32> {
    let source = format!(
        "#version 310 es
        precision highp float;
        precision highp int;
        uniform highp isampler2D signs;
        uniform highp usampler2D numbers;
        uniform ivec3 cell;
        {declarations}
        void main() {{ {code} }}"
    );
    let found = outputs(Stage::Fragment, &source, &[scene()]);
    let found = found[0].as_ref().expect("discarded");
    found.iter().map(|word| word.to_bits()).collect()
}

#[test]
fn colors_can_be_integers() {
    let minus = |v: i32| v as u32;
    for (declaration, code, expected) in [
        (
            "out ivec4 c;",
            "c = ivec4(cell, -7);",
            [3, 4, minus(-5), minus(-7)],
        ),
        (
            "out uvec4 c;",
            "c = uvec4(cell, 0x7fc00001u);",
            [3, 4, minus(-5), 0x7fc0_0001],
        ),
        // What the shader does not write is black without any transparency.
        ("out highp ivec2 c;", "c = -cell.xz;", [minus(-3), 5, 0, 1]),
        ("out uint c;", "c = uint(cell.y);", [4, 0, 0, 1]),
        ("out uvec3 c;", "c.y = 9u;", [0, 9, 0, 1]),
    ] {
        assert_eq!(integer_outputs(declaration, code), expected, "{code}");
    }
    for wrong in ["out uvec4 c;", "out vec4 c;"] {
        let source = format!(
            "#version 300 es
            precision highp float; uniform highp isampler2D t; {wrong}
            void main() {{ c = texture(t, vec2(0.5)); }}"
        );
        assert!(compile_general_shader(Stage::Fragment, &source).is_err());
    }
}

#[test]
fn colors_can_be_arrays() {
    let source = "#version 300 es
        precision highp float;
        precision highp int;
        uniform int one;
        layout(location = 1) out vec4 colors[2];
        layout(location = 0) out ivec2 other[1];
        void main() {
            colors[0] = vec4(1.0, 2.0, 3.0, 4.0);
            colors[1].y = float(one) * 5.0;
            other[0] = ivec2(one, 7);
        }";
    let mut env = Env::default();
    env.named.insert("one", vec![1]);
    let found = outputs(Stage::Fragment, source, &[env]);
    let words = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut expected = words(&[1.0, 2.0, 3.0, 4.0, 0.0, 5.0, 0.0, 1.0]);
    expected.extend([1, 7, 0, 1]);
    assert_eq!(words(found[0].as_ref().unwrap()), expected);
    for wrong in [
        "out vec4 c[2]; out vec4 d; void main() { c[0] = c[1] = d = vec4(1.0); }",
        "layout(location = 7) out vec4 c[2]; void main() { c[0] = c[1] = vec4(1.0); }",
    ] {
        let source = format!("#version 300 es\nprecision highp float; {wrong}");
        assert!(compile_general_shader(Stage::Fragment, &source).is_err());
    }
}

#[test]
fn textures_can_hold_integers() {
    let (x, y) = (5, 9);
    let place = format!("ivec2({x}, {y})");
    let middle = format!("(vec2({x}, {y}) + 0.5) / 16.0");
    let bytes = interp::texel(x, y);
    let unsigned = bytes.map(u32::from);
    let signed = bytes.map(|b| i32::from(b as i8) as u32);
    for (how, sampler, expected) in [
        (format!("texelFetch(signs, {place}, 0)"), "ivec4", signed),
        (
            format!("texelFetch(numbers, {place}, 0)"),
            "uvec4",
            unsigned,
        ),
        (format!("texture(signs, {middle})"), "ivec4", signed),
        (
            format!("textureLod(numbers, {middle}, 0.0)"),
            "uvec4",
            unsigned,
        ),
    ] {
        let found = integer_outputs(&format!("out {sampler} c;"), &format!("c = {how};"));
        assert_eq!(found, expected, "{how}");
    }
    let gathered = integer_outputs("out uvec4 c;", "c = textureGather(numbers, vec2(0.5), 2);");
    let around = [[7, 8], [8, 8], [8, 7], [7, 7]];
    let expected = around.map(|[x, y]| u32::from(interp::texel(x, y)[2]));
    assert_eq!(gathered, expected);
}

#[test]
fn every_kind_of_texture_can_hold_integers() {
    use crate::glsl::graphics::lookups::LookupKind;
    for (sampler, code) in [
        ("isampler3D", "texture(t, vec3(at, 0.5))"),
        ("isampler3D", "texelFetch(t, ivec3(1), 1)"),
        ("isampler2DArray", "texture(t, vec3(at, 1.0))"),
        ("isampler2DArray", "texelFetch(t, ivec3(1, 2, 3), 0)"),
        (
            "isampler2DArray",
            "textureLodOffset(t, vec3(at, 1.0), 1.0, ivec2(1))",
        ),
        ("isamplerCube", "texture(t, vec3(at, 1.0))"),
        (
            "isamplerCube",
            "textureGrad(t, vec3(at, 1.0), vec3(0.1), vec3(0.2))",
        ),
        ("isampler2D", "textureProj(t, vec3(at, 1.0))"),
        ("isampler2D", "texture(t, at, 1.0)"),
        ("isampler2DMS", "texelFetch(t, ivec2(1), 3)"),
    ] {
        for (first, vector, class) in [
            ("i", "ivec4", TexelClass::Sint),
            ("u", "uvec4", TexelClass::Uint),
        ] {
            let sampler = sampler.replacen('i', first, 1);
            let source = format!(
                "#version 310 es
                precision highp float;
                uniform highp {sampler} t; in vec2 at; out highp {vector} c;
                void main() {{ c = {code}; }}"
            );
            let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
            let [lookup] = shader.lookups[..] else {
                panic!("one lookup")
            };
            let LookupKind::Any(access) = lookup.kind else {
                panic!("{:?}", lookup.kind)
            };
            assert_eq!(access.texels, class, "{code}");
            assert!(shader.disable_fp16_blend);
            let vertex = "#version 310 es
                in vec2 p; out vec2 at; void main() { at = p; gl_Position = vec4(p, 0, 1); }";
            let vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
            let program = super::super::link(&vertex, &shader).unwrap();
            assert_eq!(program.sampler_texels(0), class);
        }
    }
    for old in ["#version 100", "#version 120"] {
        let source = format!("{old}\nuniform isampler2D t; void main() {{}}");
        assert!(compile_general_shader(Stage::Fragment, &source).is_err());
    }
}
