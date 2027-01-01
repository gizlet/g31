//! Whole programs with made-up inputs: one vertex and a pixel that gets its
//! outputs, once on the expression graphs and once on the instructions of every
//! version of the shaders.
use super::interp::{self, Env};
use super::*;
use crate::glsl::{Diagnostic, graphics::blocks::Scalar};

/// A program with values for all that it reads.
struct Inputs {
    /// What the graphs look up by name.
    env: Env,
    /// Default uniforms and then the blocks, as the driver lays them out.
    uniforms: Vec<u32>,
    attributes: Vec<[f32; 4]>,
}

/// A number that depends on nothing but a name, a seed and an index.
fn hash(name: &str, seed: u32, index: usize) -> u32 {
    let mix = |h: u32, v: u32| (h ^ v).wrapping_mul(16_777_619);
    let mut h = 2_166_136_261 ^ seed.wrapping_mul(0x9e37_79b9);
    h = name.bytes().fold(h, |h, b| mix(h, b.into()));
    h = mix(h, index as u32);
    h = (h ^ h >> 15).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ h >> 12).wrapping_mul(0x297a_2d39);
    h ^ h >> 15
}

/// The words of an element with `columns` columns of `rows` numbers. Matrices
/// are close to the identity, and integers small.
fn element(
    name: &str,
    seed: u32,
    scalar: Scalar,
    [columns, rows]: [usize; 2],
    at: usize,
) -> Vec<u32> {
    let word = |i: usize| {
        let (column, row) = (i / rows, i % rows);
        let hash = hash(name, seed, at * 16 + i);
        let unit = (hash >> 8) as f32 / 16_777_216.0;
        let number = if columns == 1 {
            0.05 + 0.95 * unit
        } else if row == 3 {
            f32::from(u8::from(column == 3))
        } else {
            0.3 * (unit - 0.5) + if column == row { 0.8 } else { 0.0 }
        };
        match scalar {
            Scalar::Int | Scalar::Uint => hash % 4,
            Scalar::Bool => f32::from(hash.is_multiple_of(2)).to_bits(),
            Scalar::Float => number.to_bits(),
        }
    };
    (0..columns * rows).map(word).collect()
}

/// Names in an environment live as long as the tests.
fn leak(name: &str) -> &'static str {
    name.to_owned().leak()
}

impl Inputs {
    fn new(seed: u32, vertex: &Shader<'_>, fragment: &Shader<'_>, program: &emit::Program) -> Self {
        let mut env = Env {
            depth: [0.5, 1.0],
            ..Env::default()
        };
        for u in [vertex, fragment].iter().flat_map(|s| &s.general_uniforms) {
            let scalar = match u.class {
                Class::Float => Scalar::Float,
                Class::Sint => Scalar::Int,
                Class::Uint => Scalar::Uint,
                _ => Scalar::Bool,
            };
            let shape = [u.columns, u.width / u.columns];
            let words = (0..u.array_len).flat_map(|i| element(&u.name, seed, scalar, shape, i));
            env.named.insert(leak(&u.name), words.collect());
        }
        let mut uniforms = vec![0; program.uniform_words()];
        for u in program.uniforms() {
            let words = &env.named[&u.name[..]];
            uniforms[usize::from(u.word)..][..words.len()].copy_from_slice(words);
        }

        let interface = program.blocks();
        let empty = |b: &blocks::Block| vec![0u32; b.size as usize / 4];
        let mut contents: Vec<_> = interface.blocks.iter().map(empty).collect();
        for u in &interface.uniforms {
            let shape = [u.shape.columns, u.shape.rows].map(usize::from);
            for i in 0..u.array_size {
                let words = element(&u.name, seed, u.shape.scalar, shape, i as usize);
                for (k, word) in words.into_iter().enumerate() {
                    let (column, row) = (k / shape[1], k % shape[1]);
                    let (major, minor) = if u.row_major {
                        (row, column)
                    } else {
                        (column, row)
                    };
                    let byte = (u.offset + i * u.array_stride) as usize
                        + major * u.matrix_stride as usize
                        + 4 * minor;
                    contents[u.block][byte / 4] = word;
                }
            }
        }
        let first = uniforms.len() - interface.words.len();
        for (word, from) in uniforms[first..].iter_mut().zip(&interface.words) {
            *word = contents[from.block][from.offset as usize / 4];
        }
        for (block, words) in interface.blocks.iter().zip(contents) {
            env.named.insert(leak(&block.name), words);
        }

        for a in &vertex.general_attrs {
            let mut words = [0, 0, 0, 1f32.to_bits()];
            for (i, word) in words.iter_mut().enumerate().take(a.decl.width) {
                let hash = hash(a.decl.name, seed, 4 * usize::from(a.part) + i);
                *word = match a.class {
                    Class::Float => ((hash >> 8) as f32 / 10_485_760.0 - 0.8).to_bits(),
                    _ => hash % 4,
                };
            }
            env.named
                .entry(leak(a.decl.name))
                .or_default()
                .extend(words);
        }
        let attributes = program.general_attributes().iter().map(|a| {
            let words = &env.named[&a.name[..]][4 * usize::from(a.column)..];
            std::array::from_fn(|i| f32::from_bits(words[i]))
        });
        Self {
            attributes: attributes.collect(),
            uniforms,
            env,
        }
    }
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(&a, &b)| {
        a == b || (a - b).abs() <= 2e-3 * a.abs().max(1.0) || a.is_nan() && b.is_nan()
    })
}

/// The most lookups of a pixel, if no other one in its quad needs another part
/// of the shader, and if others need all parts.
type Lookups = [usize; 2];

/// Compare the graphs with all versions of the instructions. The error is what
/// the compiler or the comparison says.
fn check(vertex: &str, fragment: &str, seeds: u32) -> std::result::Result<Lookups, String> {
    let (lookups, colors) = check_attempt(vertex, fragment, seeds, 0)?;
    // The same with variables in memory.
    for attempt in 1..ATTEMPTS.len() {
        let (_, found) = check_attempt(vertex, fragment, seeds.min(4), attempt)
            .map_err(|why| format!("attempt {attempt}: {why}"))?;
        for (seed, pair) in found.iter().zip(&colors).enumerate() {
            let same = match pair {
                (Some(a), Some(b)) => close(a, b),
                (None, None) => true,
                _ => false,
            };
            if !same {
                return Err(format!("attempt {attempt}, seed {seed}: {pair:?}"));
            }
        }
    }
    Ok(lookups)
}

/// The color of a pixel, or None after `discard`.
type Color = Option<Vec<f32>>;

fn check_attempt(
    vertex: &str,
    fragment: &str,
    seeds: u32,
    attempt: usize,
) -> std::result::Result<(Lookups, Vec<Color>), String> {
    let reason = |e: Diagnostic| format!("line {}: {}", e.line, e.reason);
    let compile = |stage, source| compile_once(stage, source, false, attempt).map_err(reason);
    let mut vertex = compile(Stage::Vertex, vertex)?;
    let mut fragment = compile(Stage::Fragment, fragment)?;
    vertex.enable_fast_opt();
    fragment.enable_fast_opt();
    emit::VERSIONS.take();
    let program = link(&vertex, &fragment).map_err(reason)?;
    let mut versions = emit::VERSIONS.take();
    // The same with so few registers that values have to leave them.
    for tight in [14, 28] {
        emit::TIGHT.set(tight);
        let linked = link(&vertex, &fragment);
        emit::TIGHT.set(0);
        let more = emit::VERSIONS.take();
        if linked.is_ok() {
            versions.extend(more);
        }
    }
    let of = |stage| versions.iter().filter(move |v| v.stage == stage);
    let main = of(Stage::Vertex).next().unwrap();
    // The graphs that the instructions come from. Then rounding is the same.
    let faster = [opt::optimize(&vertex), opt::optimize(&fragment)];
    let vertex_graph = faster[0].as_ref().unwrap_or(&vertex);
    let fragment_graph = faster[1].as_ref().unwrap_or(&fragment);
    let mut lookups = [0; 2];
    let mut colors = Vec::new();

    for seed in 0..seeds {
        let mut inputs = Inputs::new(seed, &vertex, &fragment, &program);
        let outputs = interp::run(vertex_graph, &inputs.env).values.unwrap();
        let mut rest = &outputs[4..];
        for out in &vertex_graph.general_varyings_out {
            let Some(value) = &out.value else { continue };
            let (words, behind) = rest.split_at(value.len);
            rest = behind;
            let all = inputs.env.named.entry(leak(out.decl.name)).or_default();
            all.resize(4 * usize::from(out.part), 0);
            all.extend(words);
            all.resize(4 * usize::from(out.part) + 4, 0);
        }
        let [x, y, z, w] = std::array::from_fn(|i| f32::from_bits(outputs[i]));
        let position = [x / w, y / w, z / w, 1.0 / w];
        let color = interp::run(fragment_graph, &inputs.env).values;
        let color = color.map(|words| words.into_iter().map(f32::from_bits).collect::<Vec<_>>());

        let mut stored: Vec<HashMap<u8, [f32; 4]>> = Vec::new();
        for (i, version) in of(Stage::Vertex).enumerate() {
            // Those for only a part of the outputs share the constants.
            let slots = Some(&version.slots).filter(|s| !s.is_empty());
            let push = machine::constants(slots.unwrap_or(&main.slots), &inputs.uniforms);
            for (noise, company) in [(0x3f51_7cc1, 0), (0xc2b2_ae35, !0)] {
                let start = machine::Start {
                    attributes: inputs.attributes.clone(),
                    integers: program.integer_inputs(),
                    uniforms: inputs.uniforms.clone(),
                    noise,
                    jumps: version.jumps.clone(),
                    company,
                    ..Default::default()
                };
                let found = machine::run_both(&version.ops, false, &push, &start).stored;
                for (slot, value) in &found {
                    let expected = match slot {
                        0 => &position,
                        slot => stored.first().map_or(value, |first| &first[slot]),
                    };
                    if !close(expected, value) {
                        return Err(format!(
                            "seed {seed}, vertex shader {i}, output {slot}: {value:?} instead of {expected:?}"
                        ));
                    }
                }
                stored.push(found);
            }
        }
        // Every other version stores the same as the first one.
        let varyings: Vec<_> = (1..=program.interpolator_count() as u8)
            .map(|slot| stored[0][&slot])
            .collect();
        for version in of(Stage::Fragment) {
            let push = machine::constants(&version.slots, &inputs.uniforms);
            for company in [0, !0, 0x9a4c_61d3] {
                let start = machine::Start {
                    varyings: varyings.clone(),
                    uniforms: inputs.uniforms.clone(),
                    back: Some(false),
                    message: version.message,
                    noise: 0x3f51_7cc1,
                    jumps: version.jumps.clone(),
                    company,
                    ..Default::default()
                };
                let end = machine::run_both(&version.ops, true, &push, &start);
                if let Some(most) = [0, !0].iter().position(|&c| c == company) {
                    lookups[most] = end.lookups.max(lookups[most]);
                }
                let found = end.color;
                let same = match (&color, &found) {
                    (None, None) => true,
                    (Some(a), Some(b)) => {
                        // The numbers of all colors follow each other.
                        let mut rest = &a[..];
                        let sizes = fragment_graph.outputs.values().map(|v| v.len);
                        let colors = [*b].into_iter().chain(end.others.iter().copied());
                        sizes.zip(colors).all(|(len, found)| {
                            let (own, behind) = rest.split_at(len);
                            rest = behind;
                            close(own, &found)
                        }) && rest.is_empty()
                    }
                    _ => false,
                };
                if !same {
                    return Err(format!(
                        "seed {seed}, color: {found:?} {:?} instead of {color:?}",
                        end.others
                    ));
                }
            }
        }
        colors.push(color);
    }
    Ok((lookups, colors))
}

const FRAGMENT: &str = "#version 300 es
precision highp float;
in vec2 uv; in float depth; in vec3 tint;
layout(std140) uniform Look { vec4 fog; mat3 turn; vec4 lights[4]; int count; } look;
uniform sampler2D image;
out vec4 color;
void main() {
    vec4 texel = texture(image, uv);
    vec3 sum = look.turn * tint;
    for (int i = 0; i < look.count; i++) {
        float far = distance(look.lights[i].xyz, sum);
        if (far < look.lights[i].w) { sum += texel.rgb * (1.0 - far); }
    }
    if (depth > 0.9 && texel.r > 0.1) { discard; }
    color = vec4(mix(sum, look.fog.rgb, clamp(depth * look.fog.a, 0.0, 1.0)), floor(depth * 255.0));
}";

#[test]
fn instructions_mean_the_same_as_their_graphs() {
    let vertex = |body: &str| {
        format!(
            "#version 300 es
            in vec3 place; in vec2 at; in vec4 paint;
            uniform mat4 view; uniform vec4 wind; uniform mat4 bones[3]; uniform int bone;
            out vec2 uv; out float depth; out vec3 tint;
            void main() {{ vec3 p = place; uv = at; tint = paint.rgb; {body}
                vec4 clip = view * vec4(p, 1.0); depth = clip.z / max(clip.w, 1e-6); gl_Position = clip; }}"
        )
    };
    for body in [
        "",
        // What is needed again after the first output is in a register.
        "float sway = paint.w * wind.y;
        if (sway > 0.001) {
            float phase = p.x * 0.43 + p.z * 0.37;
            p.x += sin(wind.x * 1.65 + phase) * 0.22 * sway;
            p.z += cos(wind.x * 1.25 + phase * 1.3) * 0.14 * sway;
            p.y += sin(wind.x * 2.4 + phase) * 0.05 * sway;
        }",
        "p = (bones[bone % 3] * vec4(p, 1.0)).xyz; tint *= dot(normalize(p), wind.xyz);",
        "for (int i = 0; i < 3; i++) { p += (bones[i] * vec4(place, 0.0)).xyz * wind.x; }
        uv = p.xy * at.x;",
    ] {
        let source = vertex(body);
        if let Err(why) = check(&source, FRAGMENT, 16) {
            panic!("{why}\n{source}");
        }
        // Fewer outputs share fewer registers.
        for fragment in [
            "in float depth; out vec4 c; void main() { c = vec4(depth); }",
            "in vec2 uv; in float depth; out vec4 c; void main() { c = vec4(uv, depth, 1.0); }",
            "in vec2 uv; in vec3 tint; out vec4 c; void main() { c = vec4(tint * uv.x, uv.y); }",
        ] {
            let fragment = format!("#version 300 es\nprecision highp float; {fragment}");
            if let Err(why) = check(&source, &fragment, 16) {
                panic!("{why}\n{source}\n{fragment}");
            }
        }
    }
}

#[test]
fn a_pixel_runs_only_the_arms_that_it_needs() {
    let vertex = "#version 300 es
        in vec2 at; out vec2 uv; out float depth; out vec3 tint;
        void main() { uv = at; depth = at.x * at.y; tint = vec3(at, 1.0); gl_Position = vec4(at, 0.0, 1.0); }";
    let several = |lookup: &str, level: &str| {
        format!(
            "if (band == 0) {{ texel = {lookup}(a, uv{level}); }}
            else if (band == 1) {{ texel = {lookup}(b, uv.yx{level}); }}
            else if (band == 2) {{ texel = {lookup}(a, uv * 0.5{level}) * depth; }}
            else {{ vec4 hdr = {lookup}(b, uv * 0.25{level}); texel = hdr / (1.0 + hdr); }}"
        )
    };
    for (body, lookups) in [
        // The four pixels of a quad jump together, or each for itself.
        (several("texture", ""), [1, 4]),
        (several("textureLod", ", 0.0"), [1, 1]),
        // The block writes over the old value, which it also reads.
        ("if (band > 1) { vec4 more = texture(a, texel.xy); texel = fract(texel * 1.7 + more); }".into(), [1, 1]),
        // Two blocks of one condition, and a selection between them.
        ("bool far = depth > 0.1;
          if (far) { texel += texture(a, uv); }
          texel.x = fract(texel.x * 9.0 + (far ? texel.y : 0.3));
          if (far) { texel += texture(b, texel.xy); }".into(), [2, 2]),
        // One arm inside of the other, with a value for both.
        ("float k = 1.0;
          if (band != 0) { k = 0.5; if (band != 1) { texel = texture(a, uv * k); k = texel.y; } }
          texel *= k;".into(), [1, 1]),
        // A loop must not start with what a block has left out.
        ("float end = 0.0;
          if (band > 0) { end = floor(texture(a, uv).x * 4.0 + 2.0); texel = fract(texel * 3.0 + end); }
          if (band > 0) { for (float i = 0.0; i < end; i++) { texel = fract(texel * 1.3 + 0.1 * i); } }".into(), [1, 1]),
        // The same condition again in an arm has one answer there.
        ("if (band > 1) { texel = band > 1 ? texture(a, uv) : texture(b, uv); }".into(), [1, 1]),
    ] {
        let fragment = format!(
            "#version 300 es
            precision highp float;
            in vec2 uv; in float depth; in vec3 tint;
            uniform sampler2D a; uniform sampler2D b;
            out vec4 color;
            void main() {{
                int band = int(fract(uv.x * 7.0) * 4.0);
                vec4 texel = vec4(tint, depth);
                {body}
                color = texel * 0.5;
            }}"
        );
        match check(vertex, &fragment, 32) {
            Ok(found) => assert_eq!(found, lookups, "{fragment}"),
            Err(why) => panic!("{why}\n{fragment}"),
        }
    }
}

#[test]
fn lookups_share_the_words_of_their_levels_and_layers() {
    let vertex = "#version 300 es
        in vec2 at; out vec2 uv; out float far;
        void main() { uv = at; far = at.x * 9.0 - 3.0; gl_Position = vec4(at, 0.0, 1.0); }";
    for (lookups, conversions) in [
        ("textureLod(image, uv, far)", 1),
        (
            "textureLod(image, uv, far) + textureLod(image, uv.yx, far) + textureLod(image, uv * 0.5, far)",
            1,
        ),
        (
            "textureLod(image, uv, far) + textureLod(image, uv.yx, far * 0.5)",
            2,
        ),
        (
            "textureLod(image, uv, 1.5) + textureLod(image, uv.yx, 1.5)",
            0,
        ),
        (
            "textureLod(layers, vec3(uv, far), 2.0) + textureLod(layers, vec3(uv.yx, far), 1.0)",
            1,
        ),
        (
            "textureLod(layers, vec3(uv, far), far) + textureLod(layers, vec3(uv.yx, far), far)",
            2,
        ),
        (
            "texelFetch(image, ivec2(uv * 4.0), 0) + texelFetch(image, ivec2(uv * 3.0), 0)",
            4,
        ),
    ] {
        let fragment = format!(
            "#version 300 es
            precision highp float; precision highp sampler2DArray;
            in vec2 uv; in float far;
            uniform sampler2D image; uniform sampler2DArray layers;
            out vec4 color;
            void main() {{ color = ({lookups}) * 0.25; }}"
        );
        // The graphs know no layers.
        let known = !lookups.contains("layers");
        if let Err(why) = known.then(|| check(vertex, &fragment, 16)).transpose() {
            panic!("{why}\n{fragment}");
        }
        let shaders = [(Stage::Vertex, vertex), (Stage::Fragment, &fragment[..])];
        let [vertex, fragment] = shaders.map(|(stage, source)| {
            let mut shader = compile_general_shader(stage, source).unwrap();
            shader.enable_fast_opt();
            shader
        });
        emit::VERSIONS.take();
        link(&vertex, &fragment).unwrap();
        for version in emit::VERSIONS.take() {
            if version.stage == Stage::Fragment {
                let whole = |op: &&Op| {
                    use g31_bifrost::isa::Alu::FloatToInt;
                    matches!(
                        op,
                        Op::Arithmetic {
                            op: FloatToInt { .. },
                            ..
                        }
                    )
                };
                let found = version.ops.iter().filter(whole).count();
                assert_eq!(found, conversions, "{lookups}");
            }
        }
    }
}

#[test]
fn a_color_does_not_change_what_the_others_need() {
    let vertex = "#version 300 es
        in vec4 place; in vec4 a; in vec4 b; in vec4 c; in vec4 d;
        out vec4 one; out vec4 two; out vec4 three; out vec4 four;
        void main() { one = a; two = b; three = c; four = d; gl_Position = place; }";
    let names = ["one", "two", "three", "four"];
    for targets in 2..=8 {
        for lanes in 1..=4 {
            for shared in [false, true] {
                let swizzle = &"xyzw"[..lanes];
                let ty = ["float", "vec2", "vec3", "vec4"][lanes - 1];
                let mut outputs = String::new();
                let mut body = String::new();
                for k in 0..targets {
                    let from = names[k % 4];
                    outputs += &format!("layout(location = {k}) out {ty} color{k};");
                    body += &match shared {
                        // Values of the first color that come back in the last ones.
                        true => format!("color{k} = (sum * {from}.wzyx * {k}.5 + sum).{swizzle};"),
                        false => format!("color{k} = {from}.{swizzle} * {}.0;", 1 + k / 4),
                    };
                }
                let fragment = format!(
                    "#version 300 es
                    precision highp float;
                    in vec4 one; in vec4 two; in vec4 three; in vec4 four;
                    {outputs}
                    void main() {{ vec4 sum = one * two + three; {body} }}"
                );
                if let Err(why) = check(vertex, &fragment, 4) {
                    panic!("{why}\n{fragment}");
                }
            }
        }
    }
}

/// For collections of real shaders. `G31_PAIRS` is a folder with the names of
/// the programs in `index.txt`, one per line in front of a space, and two files
/// for each, `NAME.vert` and `NAME.frag`.
#[test]
fn programs_of_a_folder_mean_the_same_as_their_graphs() {
    let Ok(folder) = std::env::var("G31_PAIRS") else {
        return;
    };
    let read = |file: String| std::fs::read_to_string(format!("{folder}/{file}")).unwrap();
    // What the machine does not have.
    let limits = ["not modelled", "flat texture", "level", "palette"];
    let (mut right, mut others, mut wrong) = (0, 0, 0);
    for line in read("index.txt".into()).lines() {
        let name = line.split(' ').next().unwrap();
        let [vertex, fragment] = ["vert", "frag"].map(|end| read(format!("{name}.{end}")));
        let result = std::panic::catch_unwind(|| check(&vertex, &fragment, 4));
        match result {
            Ok(Ok(_)) => right += 1,
            Ok(Err(why)) => {
                others += 1;
                println!("{line}: {why}");
            }
            Err(why) => {
                let why = why.downcast_ref::<String>().map_or("?", String::as_str);
                match limits.iter().any(|limit| why.contains(limit)) {
                    true => others += 1,
                    false => wrong += 1,
                }
                println!("{line}: {}", why.lines().next().unwrap_or_default());
            }
        }
    }
    assert_eq!(wrong, 0, "{right} programs right, {others} others");
    println!("{right} programs right, {others} others");
}
