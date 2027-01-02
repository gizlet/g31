//! Follow all addresses of a pass and compare what its draws refer to with
//! what `PreparedLists` writes for the same draws.
use super::*;
use crate::submit::faults;
use crate::triangle::mrt;
use crate::triangle::raster::{ImageView, Plane, TextureSource};
use crate::{DepthFormat, LogicOp, Sampler, SamplerParams, StorageLayout};
use g31_bifrost::raster::{BlendMode, Compare, DepthBias, DepthTest, StencilOp, StencilTest};
use g31_bifrost::texture::{Filter, Format};
use g31_compiler::graphics::{compile_general_shader, link};
use packed::{DirectBuf, GeneralMesh, IndexType, RawAttrFmt, RawAttrSpec};
use std::sync::Arc;

const SIZE: [u32; 2] = [256, 128];
const FEATURES: u64 = 0x809;
const CODE: u64 = 0x0400_0000;
const HEAP: u64 = 0x0800_0000;
const STACK: u64 = 0x0a00_0000;
const TRIANGLES: Primitive = Primitive::Triangles;

thread_local! {
    /// Choose the kind of jobs as the general path does, to compare with it.
    pub(in crate::triangle::batch) static LIKE_BEFORE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Another size for the memory that an encoder takes at once.
    pub(super) static SMALL_CHUNKS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}
/// Where the memory of the first part is, unless it has to be somewhere.
const FIRST_BLOCK: u64 = 0x6000_0000;
const FIRST_PIECE: u64 = 0x4000_0000;
const FIRST_SHADERS: u64 = 0x7000_0000;

#[derive(Clone)]
struct Part {
    gpu: u64,
    bytes: Vec<u8>,
}

impl Part {
    fn contains(&self, gpu: u64) -> bool {
        gpu >= self.gpu && gpu < self.gpu + self.bytes.len() as u64
    }
}

/// Memory as the GPU sees it. The pass itself comes first, and then its code.
#[derive(Default)]
struct Memory {
    parts: Vec<Part>,
}

impl Memory {
    fn bytes(&self, gpu: u64, len: usize) -> &[u8] {
        let found = self.parts.iter().find(|part| part.contains(gpu));
        let part = found.unwrap_or_else(|| panic!("no memory at {gpu:#x}"));
        &part.bytes[(gpu - part.gpu) as usize..][..len]
    }
    fn word(&self, gpu: u64) -> u32 {
        u32::from_le_bytes(self.bytes(gpu, 4).try_into().unwrap())
    }
    fn address(&self, gpu: u64) -> u64 {
        u64::from_le_bytes(self.bytes(gpu, 8).try_into().unwrap())
    }
    fn words(&self, gpu: u64, count: usize) -> Vec<u32> {
        (0..count).map(|i| self.word(gpu + 4 * i as u64)).collect()
    }
}

/// Contents of some memory, short enough for a message.
#[derive(Debug, PartialEq)]
struct Contents(usize, u64);

impl Contents {
    fn new(bytes: &[u8]) -> Self {
        use std::hash::{DefaultHasher, Hasher};
        let mut hasher = DefaultHasher::new();
        hasher.write(bytes);
        Self(bytes.len(), hasher.finish())
    }
}

/// An input of the vertex shader with all that finds its values.
#[derive(Debug, PartialEq)]
struct Input {
    format: u32,
    kind: u32,
    shift: u32,
    stride: u32,
    numerator: u32,
    divisor: u32,
    /// From the first value to the last one or the end of the buffer.
    data: Contents,
}

#[derive(Debug, PartialEq)]
struct Seen {
    header: [u32; 2],
    vertex_header: Option<[u32; 2]>,
    invocation: Vec<u32>,
    split: Option<u32>,
    primitive: Vec<u32>,
    indices: Contents,
    size: u64,
    flags: [u32; 2],
    vertex_state: Vec<u32>,
    fragment_state: Vec<u32>,
    vertex_push: Vec<u32>,
    fragment_push: Vec<u32>,
    inputs: Vec<Input>,
    /// Formats of all that the vertex shader stores.
    outputs: Vec<u32>,
    textures: Vec<Contents>,
    viewport: Vec<u32>,
    storage: [Vec<u32>; 2],
}

impl Seen {
    fn lacks_shader(&self) -> bool {
        self.fragment_state[..2] == [0; 2]
    }
    /// Whether a draw with this program only tests and stores depths and stencils.
    fn only_tests(&self, program: &Program) -> bool {
        let mut blends = self.fragment_state[16..].as_chunks::<4>().0.iter();
        // No blend shader, and no channel for the equation.
        blends.all(|blend| blend[2] & 3 != 0 && blend[1] >> 28 == 0)
            && self.fragment_state[9] >> 17 & 1 == 0
            && !(program.may_discard() || program.writes_depth() || program.restores_depth())
    }
    /// Take away what such a draw does not need.
    fn leave_out_shader(&mut self) {
        let state = &mut self.fragment_state[..16];
        state[..4].fill(0);
        state[4] = 1 << 16 | 3 << 19;
        state[8] |= 3 << 22;
        state[12..].fill(0);
        for blend in self.fragment_state[16..].as_chunks_mut::<4>().0 {
            *blend = [0, 0, 3, 0];
        }
        self.textures.clear();
    }
}

/// The range of the output of each vertex shader, and all draws.
type Found = (Vec<[u64; 2]>, Vec<Seen>);

struct Reader<'m> {
    memory: &'m Memory,
    program: &'m Program,
    /// The number of constants in the uniform buffer.
    uniforms: usize,
    targets: usize,
}

impl Reader<'_> {
    /// Constants, with the contents of the uniform buffer for its address.
    fn push(&self, gpu: u64, pairs: u32) -> Vec<u32> {
        if gpu == 0 {
            return Vec::new();
        }
        let words = self.memory.words(gpu, 2 * pairs as usize);
        let mut out = Vec::new();
        for (i, &word) in words.iter().enumerate() {
            let address = u64::from(word);
            // What belongs to the pass is in front of the code.
            let mut own = self.memory.parts.iter().take_while(|p| p.gpu != CODE);
            let inside = own.any(|part| part.contains(address));
            if self.program.uses_uniform_buffer() && inside && words.get(i + 1) == Some(&0) {
                assert!(address.is_multiple_of(16));
                let Contents(_, hash) =
                    Contents::new(self.memory.bytes(address, 4 * self.uniforms));
                out.push(hash as u32);
            } else {
                out.push(word);
            }
        }
        out
    }

    /// `first` is the first of the `vertices` in the buffers.
    fn inputs(
        &self,
        [buffers, attributes]: [u64; 2],
        count: usize,
        first: u64,
        vertices: u64,
    ) -> Vec<Input> {
        (0..count)
            .map(|i| {
                let [word, offset] =
                    [0, 4].map(|at| self.memory.word(attributes + 8 * i as u64 + at));
                let at = buffers + 16 * u64::from(word & 0x1ff);
                let pointer = self.memory.address(at);
                let start = pointer & 0x00ff_ffff_ffff_ffc0;
                let kind = (pointer & 63) as u32;
                let [stride, size] = [8, 12].map(|a| self.memory.word(at + a));
                let next = if kind == 4 {
                    assert_eq!(self.memory.word(at + 16), 32);
                    [20, 28].map(|a| self.memory.word(at + a))
                } else {
                    [0; 2]
                };
                let mut at = start + u64::from(offset);
                let end = start + u64::from(size);
                let mut bytes = end - at;
                if kind == 1 {
                    at += first * u64::from(stride);
                    bytes = end - at;
                    // Some leave room for more vertices than there are.
                    bytes = bytes.min(u64::from(stride) * (vertices - 1) + 16);
                }
                Input {
                    format: word >> 10,
                    kind,
                    shift: (pointer >> 56) as u32,
                    stride,
                    numerator: next[0],
                    divisor: next[1],
                    data: Contents::new(self.memory.bytes(at, bytes as usize)),
                }
            })
            .collect()
    }

    /// Follow both stages of a draw. `vertices` is what the outputs are for.
    fn draw(
        &self,
        [vertex, fragment]: [u64; 2],
        vertices: u64,
        seen: &mut Seen,
        written: &mut Vec<[u64; 2]>,
    ) {
        let m = self.memory;
        let vs = m.address(vertex + 56);
        let fs = m.address(fragment + 56);
        seen.flags = [m.word(vertex), m.word(fragment)];
        seen.vertex_state = m.words(vs, 16);
        // What each target does follows the state of the fragment shader.
        let outputs = self.program.output_mask();
        let targets = self.targets.max(8 - outputs.leading_zeros() as usize);
        seen.fragment_state = m.words(fs, 16 + 4 * targets);
        // The order of the shaders in their buffer does not matter.
        let code = |word: &mut u32| {
            let gpu = u64::from(*word & !15);
            if gpu != 0 {
                let Contents(_, code) = Contents::new(m.bytes(gpu, 64));
                *word = code as u32 & !15 | *word & 15;
            }
        };
        code(&mut seen.vertex_state[0]);
        if self.program.idvs_entries().is_some() {
            code(&mut seen.vertex_state[14]);
        }
        let has_shader = !seen.lacks_shader();
        code(&mut seen.fragment_state[0]);
        for blend in seen.fragment_state[16..].as_chunks_mut::<4>().0 {
            if blend[2] & 3 == 3 {
                // The rest has no meaning for a target without blending and colors.
                *blend = [0, 0, 3, 0];
            }
            if blend[2] & 3 == 0 {
                // Where its shader is, and where that returns to.
                blend[2..].iter_mut().for_each(code);
            }
        }
        seen.vertex_push = self.push(m.address(vertex + 48), self.program.vertex_push_pairs());
        seen.fragment_push =
            self.push(m.address(fragment + 48), self.program.fragment_push_pairs());
        let counts = m.word(vs + 12);
        let tables = [64, 72].map(|at| m.address(vertex + at));
        let first = u64::from(m.word(vertex + 4));
        let count = (counts & 0xffff) as usize;
        seen.inputs = self.inputs(tables, count, first, vertices);
        let outputs = u64::from(counts >> 16);
        let [buffers, records] = [80, 88].map(|at| m.address(vertex + at));
        let place = |table: u64, records: u64, slot: u64| {
            let word = m.word(records + 8 * slot);
            let offset = u64::from(m.word(records + 8 * slot + 4));
            let at = table + 16 * u64::from(word & 0x1ff);
            let pointer = m.address(at);
            assert_eq!(pointer & 63, 1, "outputs are in a plain buffer");
            let [stride, size] = [8, 12].map(|a| u64::from(m.word(at + a)));
            // One to four words, floats or halves, or a position.
            let bytes = match u64::from(word >> 22) {
                format @ 126..=157 => (format - 125) / 2,
                format @ 160..=191 => (format - 159) / 2,
                format @ 192..=223 => (format - 191) / 4,
                _ => 16,
            };
            assert!(stride * (vertices - 1) + offset + bytes <= size);
            (word >> 10, (pointer & !63) + offset, stride, bytes)
        };
        let mut places = Vec::new();
        for slot in 0..outputs {
            let place = place(buffers, records, slot);
            let (format, at, stride, bytes) = place;
            // Outputs of a vertex must not touch those of any other one.
            for v in 0..vertices {
                let start = at + stride * v;
                written.push([start, start + bytes]);
            }
            seen.outputs.push(format);
            places.push(place);
        }
        assert_eq!(m.address(fragment + 16), places[0].1, "position");
        assert_eq!(places[0].2, 16);
        if self.program.writes_point_size() {
            let sizes = places.last().unwrap();
            assert_eq!(sizes.2, 2);
            if seen.primitive[0] >> 12 & 3 != 0 {
                assert_eq!(seen.size, sizes.1, "sizes of points");
                seen.size = 0;
            }
        }
        let varyings = u64::from(m.word(fs + 12) >> 16);
        let sizes = u64::from(self.program.writes_point_size());
        assert!(!has_shader || varyings + 1 + sizes == outputs);
        let [buffers, records] = [80, 88].map(|at| m.address(fragment + at));
        for slot in 0..varyings {
            assert_eq!(
                place(buffers, records, slot),
                places[slot as usize + 1],
                "both stages have to find varying {slot} in the same place"
            );
        }
        let count = m.word(fs + 8);
        assert_eq!(count >> 16, count & 0xffff);
        let [textures, samplers] = [32, 40].map(|at| m.address(fragment + at));
        for i in 0..u64::from(count >> 16) {
            // The table of its surfaces can be anywhere.
            let texture = textures + 32 * i;
            let mut descriptor = m.bytes(texture, 32).to_vec();
            descriptor[16..24].fill(0);
            let levels = 1 + usize::from(descriptor[10] & 0x1f);
            descriptor.extend_from_slice(m.bytes(m.address(texture + 16), 16 * levels));
            seen.textures.push(Contents::new(&descriptor));
            let sampler = m.bytes(samplers + 32 * i, 32);
            seen.textures.push(Contents::new(sampler));
        }
        seen.viewport = m.words(m.address(fragment + 96), 8);
        // A shader that keeps everything in registers may have any storage.
        for (stage, storage) in [vertex, fragment].into_iter().zip(&mut seen.storage) {
            let words = m.words(m.address(stage + 112), 8);
            if self.program.fragment_config().tls_per_thread != 0 {
                *storage = words;
            }
        }
        assert_eq!(m.address(fragment + 104), 0, "no occlusion query");
    }
}

/// The program of a draw and the number of its constants.
fn shader<'a>(draw: &ListDraw<'a>) -> (&'a Program, usize) {
    match draw {
        ListDraw::Arrays(a) => (a.program, a.uniforms.len()),
        ListDraw::GeneralMesh {
            program, uniforms, ..
        } => (*program, uniforms.len()),
        ListDraw::Indexed {
            program, uniforms, ..
        } => (*program, uniforms.len()),
    }
}

/// Follow the chain of jobs from `first`.
fn follow(
    memory: &Memory,
    first: u64,
    context: u64,
    draws: &[ListDraw<'_>],
    targets: usize,
) -> Found {
    let mut written = Vec::new();
    let mut all = Vec::new();
    let mut job = first;
    // The numbers of jobs only have to be different, so that one can name another.
    let mut numbers: Vec<u32> = vec![0];
    let mut counted = |[kind, others]: [u32; 2]| {
        let number = kind >> 16;
        assert!(!numbers.contains(&number), "two jobs with number {number}");
        numbers.push(number);
        let place = |number: u32| numbers.iter().position(|&n| n == number).unwrap() as u32;
        let others = [others & 0xffff, others >> 16].map(place);
        [
            place(number) << 16 | kind & 0xffff,
            others[1] << 16 | others[0],
        ]
    };
    for draw in draws {
        let (program, uniforms) = shader(draw);
        let reader = Reader {
            memory,
            program,
            uniforms,
            targets,
        };
        let mut seen = Seen {
            header: [0; 2],
            vertex_header: None,
            invocation: Vec::new(),
            split: None,
            primitive: Vec::new(),
            indices: Contents::new(&[]),
            size: 0,
            flags: [0; 2],
            vertex_state: Vec::new(),
            fragment_state: Vec::new(),
            vertex_push: Vec::new(),
            fragment_push: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            textures: Vec::new(),
            viewport: Vec::new(),
            storage: [Vec::new(), Vec::new()],
        };
        assert!(job.is_multiple_of(64));
        let header = |job: u64| [16, 20].map(|at| memory.word(job + at));
        let kind = (header(job)[0] >> 1) & 0x7f;
        let (tiler, stages) = if kind == g31_bifrost::JobType::IndexedVertex as u32 {
            (job, [job + 256, job + 128])
        } else {
            assert_eq!(kind, g31_bifrost::JobType::Vertex as u32);
            let tiler = memory.address(job + 24);
            assert_eq!(
                memory.words(job + 32, 2),
                memory.words(tiler + 32, 2),
                "both jobs count the same vertices"
            );
            seen.vertex_header = Some(counted(header(job)));
            // Only a hint, and other meshes have a better one.
            if !matches!(draw, ListDraw::Indexed { .. }) {
                seen.split = Some(memory.word(job + 40));
            }
            (tiler, [job + 64, tiler + 128])
        };
        seen.header = counted(header(tiler));
        seen.invocation = memory.words(tiler + 32, 2);
        seen.primitive = memory.words(tiler + 40, 4);
        let [indices, size, heap] = [16, 24, 32].map(|at| memory.address(tiler + 40 + at));
        assert_eq!(heap, context);
        seen.size = size;
        let count = memory.word(tiler + 52) as usize + 1;
        let width = [0, 1, 2, 4][(seen.primitive[0] >> 8 & 7) as usize];
        if width != 0 {
            seen.indices = Contents::new(memory.bytes(indices, count * width));
        } else {
            assert_eq!(indices, 0);
            // What to add to each index means nothing then.
            seen.primitive[1] = 0;
        }
        // Several instances leave room between their vertices.
        let [low, high] = seen.invocation[..] else {
            unreachable!()
        };
        let shift = high >> 22 & 0x3f;
        let (vertices, instances) = if shift < 32 {
            ((low & ((1 << shift) - 1)) + 1, (low >> shift) + 1)
        } else {
            (low + 1, 1)
        };
        let padded = if instances == 1 {
            vertices
        } else {
            g31_bifrost::triangle::native::padded(vertices as usize) as u32
        };
        let stored = u64::from(padded) * u64::from(instances);
        reader.draw(stages, stored, &mut seen, &mut written);
        all.push(seen);
        job = memory.address(tiler + 24);
    }
    assert_eq!(job, 0, "the chain ends with the last draw");
    (written, all)
}

fn general(vertex: &str, fragment: &str) -> Program {
    let vertex = format!("#version 300 es\n{vertex}");
    let fragment = format!(
        "#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 color;\n{fragment}"
    );
    let vertex = compile_general_shader(ShaderStage::Vertex, &vertex).unwrap();
    let fragment = compile_general_shader(ShaderStage::Fragment, &fragment).unwrap();
    let program = link(&vertex, &fragment).unwrap();
    assert!(program.is_general());
    program
}

const PLAIN_VERTEX: &str = "in vec4 a; in vec4 b; in vec4 c;
    uniform mat4 m; out vec4 v; out vec2 w;
    void main() { gl_Position = m * a; v = b; w = c.xy; }";

/// A program as the front ends for simple shaders make it.
fn simple(vertex: &str, fragment: &str) -> Program {
    use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex};
    let vertex = format!("#version 300 es\n{vertex}");
    let fragment = format!("#version 300 es\nprecision highp float;\nout vec4 color;\n{fragment}");
    let vertex = compile_uv_vertex(&vertex).unwrap();
    let fragment = compile_sampled_fragment(&fragment).unwrap();
    let program = link(&vertex, &fragment).unwrap();
    assert!(!program.is_general());
    program
}

fn simple_programs() -> Vec<Program> {
    vec![
        simple(
            "in vec3 a; in vec2 b; in vec4 c; uniform mat4 m; out vec2 v; out vec4 w;
             void main() { v = b; w = c; gl_Position = m * vec4(a, 1.0); }",
            "in vec2 v; in vec4 w; uniform sampler2D s; uniform vec4 tint;
             void main() { color = texture(s, v) * w * tint; }",
        ),
        simple(
            "in vec2 a; in vec2 b; out vec2 v;
             void main() { v = b; gl_Position = vec4(a, 0.0, 1.0); }",
            "in vec2 v; uniform sampler2D s; uniform vec4 tint;
             void main() { color = texture(s, v) * tint; }",
        ),
    ]
}

/// A shader with more values than registers.
fn pressure() -> String {
    let mut body = String::from("in vec4 v; in vec2 w; void main() { float s = v.y, t = v.x;\n");
    for i in 0..96 {
        body.push_str(&format!("float v{i} = min(w.x, {i}.25);\n"));
    }
    for i in 0..96 {
        let other = 95 - i;
        body.push_str(&format!("s = s * 0.75 + v{i}; t = t * 0.25 + v{other};\n"));
    }
    body + "color = vec4(s, t, s, t); }"
}

fn programs() -> Vec<Program> {
    vec![
        general(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform vec4 tint;
             void main() { color = v * tint + w.xyxy; }",
        ),
        general(
            "in vec4 a; in vec4 b; in vec4 c; uniform vec4 at;
             void main() { gl_Position = a + at + b * c; }",
            "uniform vec4 tint; void main() { color = tint; }",
        ),
        general(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform sampler2D s;
             void main() { color = v * texture(s, w); }",
        ),
        general(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform sampler2D s; uniform sampler2D t;
             void main() { vec4 x = texture(s, w); if (x.a < 0.5) discard; color = v * x * texture(t, w); }",
        ),
        // More constants than fit into the registers.
        general(
            "in vec4 a; in vec4 b; in vec4 c; uniform mat4 m[8]; uniform int i; out vec4 v; out vec2 w;
             void main() { gl_Position = m[i] * a; v = b; w = c.xy; }",
            "in vec4 v; in vec2 w; uniform vec4 tint[20]; uniform int k;
             void main() { color = v * tint[k] + w.xyxy; }",
        ),
        general(
            "in vec4 a; in vec4 b; in vec4 c; flat out int n; out vec4 v;
             void main() { gl_Position = a + float(gl_InstanceID) * b; n = int(c.x); v = c; }",
            "flat in int n; in vec4 v;
             void main() { color = v + float(n) + gl_FragCoord * dFdx(v.x); }",
        ),
        general(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform sampler2D s; uniform sampler2D t; uniform sampler2D u;
             void main() { gl_FragDepth = v.x; color = texture(s, w) + texture(t, w) + texture(u, w); }",
        ),
        general(PLAIN_VERTEX, &pressure()),
        general(
            "in vec4 a; in vec4 b; in vec4 c;
             out vec4 p; out vec4 q; out vec4 r; out vec4 s; out vec4 t; out vec4 u;
             void main() { gl_Position = a; p = b; q = c; r = a; s = b * c; t = a * b; u = a * c; }",
            "in vec4 p; in vec4 q; in vec4 r; in vec4 s; in vec4 t; in vec4 u;
             void main() { color = p + q * r + s * t * u; }",
        ),
    ]
}

struct Random(u64);
impl Random {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % below
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.next(of.len())]
    }
}

fn states() -> Vec<RasterState> {
    let plain = RasterState::default();
    let test = |compare, write| Some(DepthTest { compare, write });
    let stencil = StencilTest {
        compare: Compare::Equal,
        reference: 3,
        compare_mask: 0xff,
        write_mask: 0x0f,
        fail: StencilOp::Keep,
        depth_fail: StencilOp::IncrementClamp,
        pass: StencilOp::Replace,
    };
    vec![
        plain,
        RasterState {
            depth: test(Compare::Less, true),
            cull_back: true,
            ..plain
        },
        RasterState {
            depth: test(Compare::LessEqual, false),
            blend: BlendMode::SrcAlpha,
            front_ccw: true,
            cull_front: true,
            ..plain
        },
        RasterState {
            blend: BlendMode::Additive,
            scissor: Some([10, 20, 100, 60]),
            viewport: Some([-8, 4, 200, 90]),
            depth_range: [0.25, 0.75],
            ..plain
        },
        RasterState {
            color_mask: 0b0101,
            depth: test(Compare::Always, true),
            stencil: Some(stencil),
            flip_y: true,
            ..plain
        },
        RasterState {
            color_mask: 0,
            depth: test(Compare::Greater, true),
            stencil: Some(stencil),
            stencil_back: Some(StencilTest {
                compare: Compare::Always,
                write_mask: 0xf0,
                ..stencil
            }),
            ..plain
        },
        RasterState {
            blend: BlendMode::Logic(LogicOp::Xor),
            first_provoking: true,
            ..plain
        },
        RasterState {
            blend: BlendMode::Logic(LogicOp::Invert),
            color_mask: 0b0111,
            depth: test(Compare::Less, true),
            depth_bias: Some(DepthBias {
                factor: 1.5,
                units: -2.0,
                clamp: 0.25,
            }),
            ..plain
        },
        RasterState {
            sample_mask: 0x5555,
            alpha_to_coverage: true,
            ..plain
        },
    ]
}

/// All values of all inputs are different.
fn numbers(count: usize, from: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| ((from * 1000 + i) as f32).to_le_bytes())
        .collect()
}

/// Meshes of three inputs, and their buffers.
fn meshes(device: &Device, memory: &mut Memory) -> Vec<Arc<GeneralMesh>> {
    let mut all: Vec<Arc<GeneralMesh>> = Vec::new();
    let head = [[[0.5; 4]; 3]; 4];
    // What the driver keeps in its own memory between passes.
    let kept = Buffer::batch_fixture(device, 30, MemoryKind::Data, 1 << 20);
    let place = |mesh: &GeneralMesh, i: usize| {
        if !mesh.is_inline() {
            mesh.place(device, kept.clone(), 64 * 1024 * i as u64 + 192);
        }
    };
    for (vertices, indices) in [(3, 0), (66, 0), (7, 12), (130, 300)] {
        let (_, index_at, bytes) = GeneralMesh::staged_layout(vertices, indices, 3).unwrap();
        let mut staged = vec![0u8; bytes];
        let values = numbers(vertices * 12, all.len());
        staged[..values.len()].copy_from_slice(&values);
        for i in 0..indices {
            let index = (i * 5 % vertices) as u16;
            staged[index_at + 2 * i..][..2].copy_from_slice(&index.to_le_bytes());
        }
        for inline in [true, false] {
            let mesh =
                GeneralMesh::new(vertices, 3, indices, staged.clone(), head, inline).unwrap();
            place(&mesh, all.len());
            all.push(Arc::new(mesh));
        }
    }
    for (vertices, instances, indices, mask) in [(5, 3, 9, 0b100), (24, 17, 0, 0b110)] {
        let (_, _, _, index_at, bytes) =
            GeneralMesh::staged_layout_instanced(TRIANGLES, vertices, indices, instances, 3, mask)
                .unwrap();
        let mut staged = numbers(bytes.div_ceil(4), all.len());
        staged.truncate(bytes);
        for i in 0..indices {
            staged[index_at + 2 * i..][..2].copy_from_slice(&((i % vertices) as u16).to_le_bytes());
        }
        for inline in [true, false] {
            let mesh = GeneralMesh::new_instanced(
                TRIANGLES,
                vertices,
                instances,
                3,
                mask,
                indices,
                staged.clone(),
                head,
                inline,
            )
            .unwrap();
            place(&mesh, all.len());
            all.push(Arc::new(mesh));
        }
    }
    // Positions and coordinates in one vector.
    let rows = numbers(4 * 9, 7);
    let indices = [0u16, 1, 2, 2, 1, 3, 8, 7, 6];
    let spec = |offset| RawAttrSpec {
        fmt: RawAttrFmt::F32_2,
        buf_idx: 0,
        offset,
        stride: 16,
    };
    let mut raw = packed::RawMesh {
        raw_indices: packed::RawBuf::Owned(indices.map(u16::to_le_bytes).concat()),
        min_id: 0,
        unique: vec![],
        attrs: std::array::from_fn(|i| spec(if i == 1 { 8 } else { 0 })),
        n_attrs: 2,
        n_verts: 9,
        indices_len: 9,
        index_offset: 0,
        input_bytes: 0,
        compact: None,
        bufs: Vec::new(),
    };
    let row = |i: usize| -> [f32; 4] {
        std::array::from_fn(|k| f32::from_le_bytes(*rows[16 * i + 4 * k..].first_chunk().unwrap()))
    };
    let mut first = [[[0.; 4]; 3]; 4];
    for (k, i) in indices[..3].iter().enumerate() {
        let [x, y, u, v] = row(usize::from(*i));
        first[0][k] = [x, y, 0., 1.];
        first[1][k] = [u, v, 0., 1.];
    }
    raw.bufs.push(packed::RawBuf::Owned(rows));
    assert!(raw.enable_compact());
    let mesh = GeneralMesh::new_raw_with_mode(raw, first, false).unwrap();
    place(&mesh, all.len());
    assert!(mesh.xyuv_bounds().is_some());
    all.push(Arc::new(mesh));
    // Buffers of the program. One has all kinds of indices, the others the
    // vertices, some of them one for several instances.
    let mut bos: [Option<Buffer>; 8] = Default::default();
    for (i, slot) in bos.iter_mut().enumerate().take(4) {
        let buffer = Buffer::batch_fixture(device, 40 + i as u32, MemoryKind::Data, 8192);
        let data = if i == 0 {
            vec![1u8; 8192]
        } else {
            numbers(2048, 50 + i)
        };
        memory.parts.push(Part {
            gpu: buffer.gpu_va(),
            bytes: data,
        });
        *slot = Some(buffer);
    }
    let spec = |buf_idx, offset, fmt| RawAttrSpec {
        buf_idx,
        offset,
        fmt,
        stride: 0,
    };
    let attrs = [
        spec(0, 4, RawAttrFmt::F32_3),
        spec(1, 0, RawAttrFmt::U8N4),
        spec(2, 8, RawAttrFmt::F32_2),
    ];
    let slot = |bo, offset, stride| {
        (
            bo,
            DirectBuf {
                offset,
                stride,
                bytes: 4000,
            },
        )
    };
    for (kind, divisors, instances) in [
        (None, [0, 0, 0], 1),
        (Some(IndexType::U8), [0, 0, 0], 1),
        (Some(IndexType::U16), [0, 1, 0], 6),
        (Some(IndexType::U32), [0, 4, 3], 13),
        (None, [0, 2, 7], 9),
    ] {
        let mut slots = [slot(1, 0, 4); packed::MAX_DIRECT_BUFFERS];
        slots[0] = slot(1, 100, 20);
        slots[1] = slot(2, 36, 4);
        slots[2] = slot(3, 0, 16);
        let mut steps = [0; packed::MAX_DIRECT_BUFFERS];
        steps[..3].copy_from_slice(&divisors);
        let mesh = GeneralMesh::new_direct_dedup_ext(
            device,
            TRIANGLES,
            bos.clone(),
            4,
            kind.map(|k| (0, 64, 30, k)),
            slots,
            steps,
            3,
            &attrs,
            33,
            instances,
            None,
        );
        // Some indices do not start at zero.
        let first = if kind == Some(IndexType::U16) { 257 } else { 0 };
        let mesh = mesh.and_then(|mesh| mesh.starting_at(first));
        all.push(Arc::new(mesh.unwrap()));
    }
    all
}

/// A program that reads two vectors of each vertex and two of each instance,
/// and meshes that have them.
fn pairs() -> (Program, Vec<packed::IndexedMesh>) {
    use g31_compiler::graphics::compile_shader;
    let compile = |stage, source| compile_shader(stage, source).unwrap();
    let program = link(
        &compile(
            ShaderStage::Vertex,
            include_str!("../../../../../compiler/tests/shaders/four.vert"),
        ),
        &compile(
            ShaderStage::Fragment,
            include_str!("../../../../../compiler/tests/shaders/four.frag"),
        ),
    )
    .unwrap();
    let mesh = |(vertices, instances, indices): (usize, usize, usize)| {
        let row = |i: usize| {
            let v = i as f32;
            [[v, 2., 3., 1.], [0.5, v + 1., 4., 1.]]
        };
        packed::IndexedMesh::new(
            (0..vertices).map(row).collect(),
            (0..instances).map(|i| row(i + 100)).collect(),
            (0..indices).map(|i| (i % vertices) as u16).collect(),
        )
        .unwrap()
    };
    let sizes = [(3, 2, 3), (4, 1, 6), (21, 5, 36), (70, 3, 90)];
    (program, sizes.map(mesh).into())
}

fn textures(device: &Device, memory: &mut Memory) -> Vec<SampledImage> {
    let pixels = Buffer::batch_fixture(device, 60, MemoryKind::Data, 1 << 16);
    (0..4u32)
        .map(|i| {
            let table = Buffer::batch_fixture(device, 61 + i, MemoryKind::Data, 4096);
            let info = TextureInfo {
                source: TextureSource::Plane(Plane {
                    layout: StorageLayout::Linear,
                    depth_pair: false,
                    mapping: pixels.mapping(),
                    offset: 0,
                    stride: 256 << (i & 1),
                    format: Format::Rgba8,
                }),
                ..TextureInfo::probe(table.mapping())
            }
            .rebound(
                table.mapping(),
                Sampler {
                    min: if i < 2 {
                        Filter::Nearest
                    } else {
                        Filter::Linear
                    },
                    ..Sampler::NEAREST
                },
                SamplerParams::default(),
            );
            let descriptor =
                pair::multi_descriptors(&[info], device.info().texture_features).unwrap();
            memory.parts.push(Part {
                gpu: table.gpu_va(),
                bytes: descriptor[0].to_vec(),
            });
            SampledImage::new(ImageView {
                second: None,
                source: Some(pixels.clone()),
                buffer: table,
                attachment_load: false,
                info,
            })
        })
        .collect()
}

struct Encoded {
    memory: Vec<u8>,
    frame: Vec<u8>,
    code: Vec<u8>,
}

/// The only image of a pass.
#[derive(Clone, Copy)]
struct Target<'a> {
    color: ColorAttachment<'a>,
    clear: crate::ClearColor,
    depth: Option<DepthStencil<'a>>,
    opts: packed::ListSubmitOpts,
}

impl<'a> Target<'a> {
    fn colors(&self) -> [Option<MrtColor<'a>>; 1] {
        [Some(MrtColor {
            target: self.color,
            opaque: false,
            format: self.color.buffer.target_format(),
            offset: 0,
            load: crate::ColorLoad::Clear(self.clear),
        })]
    }

    fn with<'b>(&self, colors: &'b [Option<MrtColor<'a>>; 1]) -> DrawTargets<'b> {
        DrawTargets {
            size: self.color.size,
            colors,
            depth: self.depth,
            opts: self.opts,
            ..DrawTargets::default()
        }
    }
}

/// The pass as the general path writes it.
fn old(
    device: &Device,
    target: &Target<'_>,
    draws: &[ListDraw<'_>],
    addresses: Addresses,
    scratch: Option<[u8; 32]>,
) -> Encoded {
    let color = target.color;
    let batch = packed::PreparedLists::prepare_draws(
        color.size,
        color.stride,
        target.clear,
        draws,
        target.depth.is_some(),
    );
    let (rasters, lists) = batch.unwrap().unwrap().into_parts();
    let commands: Vec<BatchDraw<'_>> = rasters.iter().map(|r| r.draw).collect();
    let mut plan = Plan::new_for_rasters(&commands, &rasters).unwrap();
    plan.packed = Some(&lists);
    plan.forward = forward::Policy::new(true);
    plan.depth = target.depth.map(DepthInfo::from);
    plan.store_zs = target.opts.store_zs;
    plan.tile_bounds = target.opts.tile_bounds;
    plan.texture_features = device.info().texture_features;
    plan.extra = rasters.iter().map(|r| r.extra).collect();
    if color.bgra {
        plan.order = StoreOrder::Bgra;
    }
    for (i, r) in rasters.iter().enumerate() {
        if let Some(t) = r.texture {
            plan.bind_texture(i, t).unwrap();
        }
    }
    plan.link_blends().unwrap();
    let base = lists.validate(plan.draws.len()).unwrap();
    let aux = plan.aux_bytes(base);
    let slices: Vec<_> = lists
        .external_meshes
        .iter()
        .map(|m| m.as_ref().map(|m| m.gpu_slice(device).unwrap()))
        .collect();
    let mut memory = vec![0u8; base + aux];
    let mut frame = vec![0u8; plan.fragment_bytes()];
    plan.encode_packed_into_slice_tls(
        &mut memory,
        &mut frame,
        addresses,
        FEATURES,
        &slices,
        &lists,
        base,
        aux > 0,
        scratch.map(|words| (triangle::TLS, words)),
    )
    .unwrap();
    lists.copy_payload_direct(&mut memory[..base]).unwrap();
    plan.materialize_code().unwrap();
    Encoded {
        memory,
        frame,
        code: plan.code.clone(),
    }
}

/// A pass whose draws are single primitives, as the oldest path writes it.
fn old_primitives(
    device: &Device,
    draws: &[ListDraw<'_>],
    addresses: Addresses,
    depth: Option<DepthStencil<'_>>,
    mode: SampleMode,
    several: Option<(&mrt::Pass<'_>, &[Route<'_>])>,
) -> Encoded {
    let rasters: Vec<RasterDraw<'_>> = draws
        .iter()
        .map(|draw| {
            let ListDraw::Arrays(a) = draw else {
                unreachable!()
            };
            assert_eq!(a.points.len(), 1);
            RasterDraw {
                draw: BatchDraw {
                    program: a.program,
                    uniforms: a.uniforms,
                    triangle: Triangle {
                        size: SIZE,
                        stride: 1024,
                        points: a.points[0],
                        color: [0; 4],
                        clear: [1, 2, 3, 4].into(),
                    },
                },
                state: RasterState {
                    position_z: a.z.map(|z| z[0]),
                    uv: a.uv.map(|uv| uv[0]),
                    colors: a.colors.map(|c| c[0]),
                    ..*a.state
                },
                texture: a.texture,
                extra: a.extra.map(|e| &e[0]),
                occlusion: None,
            }
        })
        .collect();
    let commands: Vec<BatchDraw<'_>> = rasters.iter().map(|r| r.draw).collect();
    let batch = several.map(|(pass, routes)| {
        let routes = draws.iter().zip(routes).map(|(draw, route)| {
            let ListDraw::Arrays(a) = draw else {
                unreachable!()
            };
            let outputs = a.program.output_mask();
            pass.frame.routes(outputs, route.masks, *route.blend)
        });
        let colors = pass.colors.iter().flatten().map(|c| c.target.buffer);
        mrt::Batch {
            frame: pass.frame,
            routes: routes.collect(),
            extra: colors.skip(1).collect(),
            polygons: Default::default(),
        }
    });
    let mut plan = Plan::new_for_rasters(&commands, &rasters).unwrap();
    plan.forward = forward::Policy::new(true);
    plan.depth = depth.map(DepthInfo::from);
    plan.texture_features = device.info().texture_features;
    plan.extra = rasters.iter().map(|r| r.extra).collect();
    plan.mode = mode;
    plan.mrt = batch.as_ref();
    if let Some((pass, _)) = several {
        plan.target_formats = pass.frame.formats();
    }
    for (i, r) in rasters.iter().enumerate() {
        if let Some(t) = r.texture {
            plan.bind_texture(i, t).unwrap();
        }
    }
    plan.link_blends().unwrap();
    let packet = plan.encode(addresses, FEATURES).unwrap();
    let mut memory = packet.draws.concat();
    memory.resize(packet.aux_base.max(memory.len()), 0);
    memory.extend_from_slice(&packet.aux);
    plan.materialize_code().unwrap();
    Encoded {
        memory,
        frame: packet.fragment[..plan.fragment_bytes()].to_vec(),
        code: plan.code.clone(),
    }
}

const ADDRESSES: Addresses = Addresses {
    geometry: 0x0200_0000,
    fragment: 0x0300_0000,
    code: CODE,
    heap: HEAP,
    target: 0,
};

/// Memory of the host in place of buffers, with addresses for the GPU.
#[derive(Default)]
struct Host {
    /// Which part of a pass has it.
    part: u64,
    blocks: Vec<Part>,
    pieces: Vec<(u64, usize)>,
    code: Vec<(u64, Part)>,
    /// The descriptors of shaders.
    shaders: Vec<Part>,
}

/// The same address for the context of the tiler lets it be compared.
const CONTEXT: u64 = ADDRESSES.geometry + triangle::CONTEXT as u64;

impl Supply for Host {
    fn block(&mut self, bytes: usize) -> io::Result<(std::ptr::NonNull<[u8]>, u64)> {
        let gpu = match (self.part, self.blocks.len() as u64) {
            (0, 0) => CONTEXT,
            (part, n) => FIRST_BLOCK + (part << 26) + 0x10_0000 * n,
        };
        // Whatever the encoder leaves alone has to be harmless.
        let mut bytes = vec![0xa5u8; bytes];
        let found = std::ptr::NonNull::from(&mut bytes[..]);
        self.blocks.push(Part { gpu, bytes });
        Ok((found, gpu))
    }
    fn outputs(&mut self, bytes: usize) -> io::Result<u64> {
        let gpu = FIRST_PIECE + (self.part << 26) + 0x10_0000 * self.pieces.len() as u64;
        self.pieces.push((gpu, bytes));
        Ok(gpu)
    }
    fn shaders(&mut self, _: &Key) -> Option<Placed> {
        None
    }
    fn add_shaders(&mut self, _: &Key, new: &Descriptors, code: &[u64]) -> io::Result<Placed> {
        let known = |id: &u64| self.code.iter().any(|(other, _)| other == id);
        assert!(code.iter().all(known), "code that nobody has asked for");
        let gpu = FIRST_SHADERS + (self.part << 24) + 0x1000 * self.shaders.len() as u64;
        let mut bytes = vec![0xa5u8; new.bytes()];
        let placed = new.write(&mut super::Memory::new(&mut bytes, gpu));
        self.shaders.push(Part { gpu, bytes });
        Ok(placed)
    }
    fn code(&mut self, id: u64, code: &[u8]) -> io::Result<u64> {
        if let Some((_, known)) = self.code.iter().find(|known| known.0 == id) {
            return Ok(known.gpu);
        }
        let gpu = CODE + (self.part << 22) + 0x1_0000 * self.code.len() as u64;
        let mut bytes = code.to_vec();
        // The comparison looks at 64 bytes from any place in it.
        bytes.resize(code.len() + 64, 0);
        self.code.push((id, Part { gpu, bytes }));
        Ok(gpu)
    }
    fn end(&mut self, used: u64) {
        let block = self.blocks.last();
        assert!(used == 0 || block.is_some_and(|block| used - 1 - block.gpu < 1 << 20));
    }
}

type Written<'p, 'a> = Encoder<'p, 'a, Host>;

/// Storage of threads for the shaders of a pass that need some.
fn scratch(pass: &Pass<'_>, parts: &[Written<'_, '_>], any: Mapping) -> Option<[u8; 32]> {
    let ring = Mapping {
        gpu_va: STACK,
        size: 1 << 24,
        bda: false,
        ..any
    };
    let layout = pass.scratch(parts).unwrap()?;
    Some(layout.encode_direct(ring, Some((ring, 0))).unwrap().1)
}

/// The memory of meshes that have some of their own.
fn external<'a>(device: &Device, draws: impl Iterator<Item = &'a ListDraw<'a>>) -> Vec<Part> {
    let meshes = draws.filter_map(|draw| match draw {
        ListDraw::GeneralMesh { mesh, .. } if !mesh.is_inline() && !mesh.is_direct() => Some(mesh),
        _ => None,
    });
    let part = |mesh: &&GeneralMesh| {
        let (buffer, offset) = mesh.gpu_slice(device).unwrap();
        Part {
            gpu: buffer.gpu_va() + offset,
            bytes: mesh.staged().to_vec(),
        }
    };
    meshes.map(part).collect()
}

/// Write the end of a pass. Returns its first job, and all that it has in memory,
/// the code last.
fn end(
    pass: &Pass<'_>,
    parts: &[Written<'_, '_>],
    scratch: Option<[u8; 32]>,
    label: &str,
) -> (u64, Vec<Part>) {
    let all = parts.iter().map(|part| part.primitives).sum();
    let heap = packed::heap_bytes(pass.frame.size, std::iter::once((true, all))).unwrap();
    pass.finish((HEAP, heap.next_power_of_two()), None, scratch)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let first = join(parts).first;
    let blocks = parts.iter().flat_map(|part| &part.supply.blocks);
    let blocks = blocks.chain(parts.iter().flat_map(|part| &part.supply.shaders));
    let code = parts.iter().flat_map(|part| &part.supply.code);
    let all = blocks.chain(code.map(|(_, part)| part));
    (first, all.cloned().collect())
}

/// Compare `pass` with what the other encoder made of `draws`.
fn compare(
    device: &Device,
    (pass, parts): (&Pass<'_>, Vec<Written<'_, '_>>),
    draws: &[ListDraw<'_>],
    reference: Encoded,
    scratch: Option<[u8; 32]>,
    shared: &Memory,
    label: &str,
) {
    let context = CONTEXT;
    let external = external(device, draws.iter());
    let (first, memory) = end(pass, &parts, scratch, label);
    let mut frame = vec![0u8; pass.frame.bytes()];
    let job = ADDRESSES.fragment;
    pass.frame.encode(job, context, None, &mut frame).unwrap();
    assert_eq!(frame, reference.frame, "{label}: frame");
    let tiler = triangle::CONTEXT..triangle::VS_PUSH;
    assert_eq!(
        memory[0].bytes[..tiler.len()],
        reference.memory[tiler],
        "{label}: tiler"
    );

    let with = |mut parts: Vec<Part>| {
        parts.extend(shared.parts.iter().cloned());
        parts.extend(external.iter().cloned());
        Memory { parts }
    };
    let own = with(memory);
    let start = ADDRESSES.geometry;
    let mut code = reference.code;
    code.resize(code.len() + 64, 0);
    let other = [(start, reference.memory), (CODE, code)];
    let other = with(other.map(|(gpu, bytes)| Part { gpu, bytes }).to_vec());
    let targets = pass.frame.count();
    let (mut written, new) = follow(&own, first, context, draws, targets);
    let (_, mut old) = follow(&other, start, context, draws, targets);
    // The other encoder has four lanes for each varying in any case.
    for (old, draw) in old.iter_mut().zip(draws) {
        let (program, _) = shader(draw);
        let formats = old.outputs.iter_mut().skip(1);
        for (i, format) in formats.take(program.interpolator_count()).enumerate() {
            let words = program.flat_mask() >> i & 1 != 0;
            assert_eq!(*format, triangle::output_format(words) >> 10, "{label}");
            *format = program.stored_varying(i).format() >> 10;
        }
    }
    for (i, (new, old)) in new.iter().zip(&mut old).enumerate() {
        if old.only_tests(shader(&draws[i]).0) {
            old.leave_out_shader();
        }
        if new != old {
            let [new, old] = [new, &*old].map(|seen| format!("{seen:#?}"));
            let lines = new.lines().zip(old.lines()).enumerate();
            let first: Vec<_> = lines.filter(|(_, (a, b))| a != b).take(8).collect();
            panic!("{label}: draw {i} is different: {first:?}\n{new}");
        }
    }
    written.sort_unstable();
    for pair in written.windows(2) {
        assert!(pair[0][1] <= pair[1][0], "{label}: outputs overlap");
    }
    let blocks = parts.iter().flat_map(|part| &part.supply.blocks);
    let pieces = parts.iter().flat_map(|part| &part.supply.pieces);
    let blocks = blocks.map(|part| (part.gpu, part.bytes.len()));
    let bounds: Vec<_> = blocks.chain(pieces.copied()).collect();
    for [start, end] in written {
        let inside = |(at, bytes): &(u64, usize)| *at <= start && end <= at + *bytes as u64;
        assert!(bounds.iter().any(inside), "{label}: outputs elsewhere");
    }
}

/// A pass without draws, and the memory for the first ones.
fn start<'a>(
    device: &'a Device,
    targets: &'a DrawTargets<'a>,
) -> (Pass<'a>, (super::Memory<'a>, Host)) {
    let mut host = Host::default();
    let frame = Frame::new(device, targets).unwrap();
    let mut memory = block(&mut host, encode::FIXED).unwrap();
    let queries = crate::triangle::occlusion::Batch::of(device, &[]).unwrap();
    let pass = Pass::new(device, frame, queries, &mut memory);
    (pass, (memory, host))
}

/// Write the draws of a pass in so many parts, or say which draw it cannot have.
fn write<'p, 'a>(
    pass: &'p Pass<'a>,
    first: (super::Memory<'a>, Host),
    draws: &'a [ListDraw<'a>],
    routes: &[Route<'a>],
    parts: usize,
    label: &str,
) -> Vec<Written<'p, 'a>> {
    let call = |i: usize| Call {
        route: routes.get(i).copied(),
        ..Call::new(&draws[i])
    };
    if accepts((0..draws.len()).map(call)) {
        let mut first = Some(first);
        let mut written = Vec::new();
        for part in 0..parts {
            let host = Host {
                part: part as u64,
                ..Host::default()
            };
            let other = || (super::Memory::none(), host);
            let (memory, host) = first.take().unwrap_or_else(other);
            let [from, to] = [part, part + 1].map(|part| draws.len() * part / parts);
            let mut own = Encoder::new(pass, memory, host, from);
            for i in from..to {
                let drawn = own.draw(&call(i));
                assert!(drawn.unwrap_or_else(|e| panic!("{label}: draw {i}: {e}")));
            }
            own.supply.end(own.memory.used());
            written.push(own);
        }
        return written;
    }
    let refused = |i: &usize| !accepts(std::iter::once(call(*i)));
    let first = (0..draws.len()).find(refused).map(|i| match &draws[i] {
        ListDraw::GeneralMesh {
            program,
            mesh,
            state,
            ..
        } => {
            let vertices = mesh.vertices();
            format!("program {}, {vertices} vertices, {state:?}", program.id())
        }
        ListDraw::Arrays(a) => format!("arrays, program {}, {:?}", a.program.id(), a.state),
        ListDraw::Indexed { .. } => "indexed".into(),
    });
    panic!("{label}: refused, first {first:?}")
}

#[test]
fn passes_mean_the_same_as_those_of_the_general_path() {
    as_released(compare_random_passes);
}

fn compare_random_passes() {
    LIKE_BEFORE.set(true);
    let device = faults::fixture_with(|info| {
        info.tiler_features = FEATURES;
        info.thread_tls_alloc = 512;
    })
    .with_forward_pixel_kill();
    let mut memory = Memory::default();
    let mut programs = programs();
    programs.append(&mut simple_programs());
    let meshes = meshes(&device, &mut memory);
    let textures = textures(&device, &mut memory);
    let states = states();
    let (pairs_program, pairs) = pairs();
    let pairs_uniforms: Vec<f32> = (0..pairs_program.uniform_words())
        .map(|i| i as f32 + 0.25)
        .collect();
    let pair = device.sample_multi(&[&textures[0], &textures[2]]).unwrap();
    let three = device
        .sample_multi(&[&textures[3], &textures[1], &textures[0]])
        .unwrap();
    let uniforms: Vec<Vec<Vec<f32>>> = programs
        .iter()
        .map(|p| {
            let set = |n: usize| (0..p.uniform_words()).map(move |i| (i * n + n) as f32);
            (1..4).map(|n| set(n).collect()).collect()
        })
        .collect();
    let color_buffer = Buffer::batch_fixture(&device, 10, MemoryKind::Data, 256 * 128 * 4);
    let depth_buffer = Buffer::batch_fixture(&device, 11, MemoryKind::Data, 256 * 128 * 4);
    let depth = DepthStencil {
        format: DepthFormat::D24S8,
        offset: 0,
        buffer: &depth_buffer,
        stride: 1024,
        clear_depth: 1.0,
        clear_stencil: 7,
    };
    let points = [
        [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0]],
        [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
    ];
    let uv = points.map(|t| t.map(|p| [p[0] * 0.5 + 0.5, p[1] * 0.5 + 0.5]));
    for (i, p) in programs.iter().enumerate() {
        assert!(packed::compatible(p), "program {i}");
        assert!(p.has_fast_push(), "program {i}");
        assert!(meshes.iter().any(|m| m.fits(p)), "program {i}");
    }
    let spills = |p: &&Program| p.fragment_config().tls_per_thread != 0;
    assert_eq!(programs.iter().filter(spills).count(), 1);
    let mut random = Random(7);
    let mut indexed = 0;
    let (mut pieces, mut blocks) = (0, 0);
    for round in 0..600 {
        let count = 1 + random.next(if round < 300 { 3 } else { 14 });
        let mut draws = Vec::new();
        if random.next(4) == 0 {
            draws.push(ListDraw::arrays(packed::TriangleArrays {
                program: packed::color_preload_program().unwrap(),
                uniforms: &[],
                texture: Some(&textures[1]),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &points,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }));
        }
        let has_depth = random.next(3) != 0;
        if random.next(6) == 0 {
            draws.push(ListDraw::arrays(packed::TriangleArrays {
                program: &programs[0],
                uniforms: &uniforms[0][1],
                texture: None,
                state: (states[usize::from(has_depth)]).into(),
                per_instance: 2,
                points: &points,
                z: Some(&[[0.5; 3]; 2]),
                uv: None,
                colors: None,
                extra: Some(&[[[[1.0, 2.0, 3.0, 4.0]; 3]; 3]; 2]),
            }));
        }
        for _ in 0..count {
            if random.next(9) == 0 {
                draws.push(ListDraw::arrays(packed::TriangleArrays {
                    program: packed::clear_quad_program().unwrap(),
                    uniforms: &[0.25, 0.5, 0.75, 1.0],
                    texture: None,
                    state: (RasterState {
                        scissor: Some([3, 5, 70, 80]),
                        ..Default::default()
                    })
                    .into(),
                    per_instance: 2,
                    points: &points,
                    z: None,
                    uv: None,
                    colors: None,
                    extra: None,
                }));
                continue;
            }
            let p = random.next(programs.len());
            let program = &programs[p];
            let mut state = random.pick(&states);
            if !has_depth {
                state.depth = None;
                state.stencil = None;
                state.stencil_back = None;
                state.depth_bias = None;
            }
            if random.next(9) == 0 {
                draws.push(ListDraw::Indexed {
                    mesh: &pairs[random.next(pairs.len())],
                    program: &pairs_program,
                    uniforms: &pairs_uniforms,
                    state: state.into(),
                });
                continue;
            }
            if program.is_general() && random.next(5) == 0 {
                state.instance_id = 4;
            }
            let mesh = loop {
                let mesh = &meshes[random.next(meshes.len())];
                if mesh.fits(program) {
                    break mesh;
                }
            };
            draws.push(ListDraw::GeneralMesh {
                mesh,
                program,
                uniforms: &uniforms[p][random.next(3)],
                texture: match program.sampler_count() {
                    0 => None,
                    1 => Some(&textures[random.next(4)]),
                    2 => Some(&pair),
                    _ => Some(&three),
                },
                state: state.into(),
            });
        }
        let target = Target {
            color: ColorAttachment {
                buffer: &color_buffer,
                size: SIZE,
                stride: 1024,
                bgra: false,
            },
            clear: [1, 2, 3, 4].into(),
            depth: has_depth.then_some(depth),
            opts: packed::ListSubmitOpts {
                store_zs: random.next(2) == 0,
                ..Default::default()
            },
        };
        let label = format!("pass {round}");
        let colors = target.colors();
        let targets = target.with(&colors);
        SMALL_CHUNKS.set([None, Some(4096), Some(1024)][round % 3]);
        let count = 1 + random.next(4);
        let (pass, first) = start(&device, &targets);
        let parts = write(&pass, first, &draws, &[], count, &label);
        for part in &parts {
            pieces += part.supply.pieces.len();
            blocks += part.supply.blocks.len();
            indexed += part.shaders.iter().filter(|s| s.shaders.indexed).count();
        }
        let addresses = Addresses {
            target: color_buffer.gpu_va(),
            ..ADDRESSES
        };
        let scratch = scratch(&pass, &parts, color_buffer.mapping());
        let reference = old(&device, &target, &draws, addresses, scratch);
        let pass = (&pass, parts);
        compare(&device, pass, &draws, reference, scratch, &memory, &label);
    }
    assert!(indexed > 20, "jobs of both kinds: {indexed}");
    assert!(pieces > 400, "outputs in pieces: {pieces}");
    assert!(blocks > 40, "more blocks than one: {blocks}");
}

#[test]
fn several_threads_write_the_same_pass_as_one() {
    let device = faults::fixture_with(|info| info.tiler_features = FEATURES).with_helpers();
    let mut memory = Memory::default();
    let programs = programs();
    let program = &programs[0];
    let meshes = meshes(&device, &mut memory);
    let meshes: Vec<_> = meshes.iter().filter(|mesh| mesh.fits(program)).collect();
    let uniforms: Vec<Vec<f32>> = (0..40)
        .map(|n| {
            (0..program.uniform_words())
                .map(|i| (i * n) as f32)
                .collect()
        })
        .collect();
    let states = states();
    let color = Buffer::batch_fixture(&device, 10, MemoryKind::Data, 256 * 128 * 4);
    let target = Target {
        color: ColorAttachment {
            buffer: &color,
            size: SIZE,
            stride: 1024,
            bgra: false,
        },
        clear: [1, 2, 3, 4].into(),
        depth: None,
        opts: Default::default(),
    };
    let mut random = Random(5);
    let draw = |_| ListDraw::GeneralMesh {
        mesh: meshes[random.next(meshes.len())],
        program,
        uniforms: &uniforms[random.next(uniforms.len())],
        texture: None,
        state: [&states[0], &states[3], &states[6]][random.next(3)].into(),
    };
    let draws: Vec<ListDraw<'_>> = (0..3 * SHARE).map(draw).collect();
    let colors = target.colors();
    let targets = target.with(&colors);
    let found = |parts: usize| {
        let (pass, first) = start(&device, &targets);
        let written = if parts == 1 {
            write(&pass, first, &draws, &[], 1, "one thread")
        } else {
            let number = std::sync::atomic::AtomicU64::new(1);
            let more = || Host {
                part: number.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                ..Host::default()
            };
            let written = encode(&pass, first, more, &draws[..], parts);
            let Tried::Done(written) = written.unwrap() else {
                panic!("the encoder does not want them");
            };
            written
        };
        assert_eq!(written.len(), parts);
        let (first, mut all) = end(&pass, &written, None, "both");
        all.extend(memory.parts.iter().cloned());
        all.extend(external(&device, draws.iter()));
        let all = Memory { parts: all };
        follow(&all, first, CONTEXT, &draws, 1).1
    };
    assert!(found(1) == found(3));
}

/// Shaders and a frame, with all that can decide on their descriptors.
#[derive(Clone)]
struct Case {
    program: usize,
    state: RasterState,
    route: Option<([BlendMode; 8], [u8; 8])>,
    numbers: [u32; 2],
    indexed: bool,
    forward_pixels: bool,
    colors: Vec<Option<(crate::TargetFormat, bool)>>,
    depth: Option<DepthFormat>,
    samples: u32,
}

impl Case {
    /// The ways to change a case.
    const WAYS: usize = 24;

    fn change(&mut self, way: usize, random: &mut Random) {
        use crate::TargetFormat::{R8, Rg16Float, Rgb565, Rgba8, Srgb8Alpha8};
        let replace = g31_bifrost::blend::Arithmetic::REPLACE;
        let blends = [
            BlendMode::Replace,
            BlendMode::SrcAlpha,
            BlendMode::Additive,
            BlendMode::FixedConst(0x722, 0x122, 0x3fc0),
            BlendMode::FixedConst(0x722, 0x122, 0x7f80),
            BlendMode::Logic(LogicOp::Xor),
            BlendMode::Arithmetic(replace),
        ];
        let s = &mut self.state;
        let test = |random: &mut Random| StencilTest {
            compare: random.pick(&[Compare::Always, Compare::Less]),
            reference: random.next(3) as u8,
            compare_mask: random.pick(&[255, 15]),
            write_mask: random.pick(&[255, 15, 0]),
            fail: random.pick(&[StencilOp::Keep, StencilOp::Invert]),
            depth_fail: random.pick(&[StencilOp::Keep, StencilOp::IncrementClamp]),
            pass: random.pick(&[StencilOp::Keep, StencilOp::Replace]),
        };
        match way {
            0 => {
                s.depth = (random.next(4) != 0).then(|| DepthTest {
                    compare: random.pick(&[Compare::Less, Compare::Always, Compare::Equal]),
                    write: random.next(2) == 0,
                });
            }
            1 => s.stencil = (random.next(3) != 0).then(|| test(random)),
            2 => s.stencil_back = (random.next(3) != 0).then(|| test(random)),
            3 => {
                s.depth_bias = (random.next(3) != 0).then(|| DepthBias {
                    factor: random.next(3) as f32,
                    units: random.next(3) as f32,
                    clamp: random.next(3) as f32,
                });
            }
            4 => s.sample_mask = random.pick(&[u16::MAX, 5, 0]),
            5 => s.alpha_to_coverage ^= true,
            6 => s.alpha_to_one ^= true,
            7 => s.multisample ^= true,
            8 => s.primitive = random.pick(&[Primitive::Points, Primitive::Lines, TRIANGLES]),
            9 => s.flip_y ^= true,
            10 => s.point_coord_lower_left ^= true,
            11 => s.rectangular_lines ^= true,
            12 => s.blend = random.pick(&blends),
            13 => s.color_mask = random.pick(&[15, 7, 8, 0]),
            14 => {
                s.viewport = Some([random.next(9) as i32, 3, 40, 50]);
                s.scissor = Some([random.next(9) as i32, 3, 40, 50]);
                s.depth_range = [0.25, 0.5 + random.next(3) as f32 / 8.];
            }
            15 => s.cull_back ^= true,
            16 => s.first_provoking ^= true,
            17 => (s.front_ccw, s.counter) = (!s.front_ccw, s.counter + 64),
            18 => {
                let route = || {
                    let blend = std::array::from_fn(|_| random.pick(&blends));
                    (blend, std::array::from_fn(|_| random.pick(&[15, 7, 0])))
                };
                self.route = self.route.is_none().then(route);
            }
            19 => self.numbers = [1 + random.next(5) as u32, 0x1_0001 * random.next(3) as u32],
            20 => self.indexed ^= true,
            21 => self.forward_pixels ^= true,
            22 => {
                let image = |random: &mut Random| {
                    let formats = [Rgba8, R8, Rg16Float, Rgb565, Srgb8Alpha8];
                    (random.next(5) != 0).then(|| (random.pick(&formats), random.next(3) == 0))
                };
                self.colors = (0..random.next(4)).map(|_| image(random)).collect();
            }
            _ => {
                let formats = [None, Some(DepthFormat::D24S8), Some(DepthFormat::D16)];
                self.depth = random.pick(&formats);
                self.samples = random.pick(&[0, 4]);
            }
        }
    }
}

#[test]
fn shaders_with_the_same_key_have_the_same_descriptors() {
    as_released(compare_keys);
}

fn compare_keys() {
    let device = faults::fixture_with(|info| info.tiler_features = FEATURES);
    let mut programs = programs();
    programs.extend(simple_programs());
    programs.extend(programs_with_outputs());
    let buffer = |number| {
        // Four samples of eight bytes each.
        Buffer::batch_fixture(&device, number, MemoryKind::Data, 32 * 256 * 128)
    };
    let images: Vec<Buffer> = (10..14).map(buffer).collect();
    let mut host = Some(Host::default());
    // None if no pass can have such shaders.
    let mut describe = |case: &Case| -> Option<(Key, Placed, Vec<u8>)> {
        let color = |(slot, color): (usize, &Option<(crate::TargetFormat, bool)>)| {
            let (format, opaque) = (*color)?;
            Some(MrtColor {
                target: ColorAttachment {
                    buffer: &images[slot],
                    size: SIZE,
                    stride: 256 * format.bytes_per_pixel(),
                    bgra: false,
                },
                opaque,
                format,
                offset: 0,
                load: crate::ColorLoad::Clear(Default::default()),
            })
        };
        let colors: Vec<_> = case.colors.iter().enumerate().map(color).collect();
        let targets = DrawTargets {
            size: SIZE,
            colors: &colors,
            depth: case.depth.map(|format| DepthStencil {
                format,
                buffer: &images[3],
                offset: 0,
                stride: 256 * format.bytes(),
                clear_depth: 1.,
                clear_stencil: 0,
            }),
            samples: case.samples,
            ..DrawTargets::default()
        };
        let (program, state) = (&programs[case.program], &case.state);
        let frame = Frame::new(&device, &targets).unwrap();
        frame.check(program, state).ok()?;
        state.validate_raster(SIZE, case.depth.is_some()).ok()?;
        let route = case.route.as_ref();
        let shaders = Shaders {
            program,
            state,
            route: route.map(|(blend, masks)| Route {
                blend,
                masks: *masks,
            }),
            indexed: case.indexed && program.idvs_entries().is_some(),
            attributes: case.numbers[0] as u8,
            textures: case.numbers[1],
        };
        let mut supply = host.take().unwrap();
        let mut memory = block(&mut supply, encode::FIXED).unwrap();
        let queries = crate::triangle::occlusion::Batch::of(&device, &[]).unwrap();
        let mut pass = Pass::new(&device, frame, queries, &mut memory);
        pass.forward_pixels = case.forward_pixels;
        let key = shaders.key(&pass.frame, pass.forward_pixels);
        let mut encoder = Encoder::new(&pass, memory, supply, 0);
        let placed = encoder.describe(&shaders, &key);
        let mut supply = encoder.supply;
        supply.blocks.clear();
        let written = supply.shaders.pop();
        host = Some(supply);
        Some((key, placed.ok()?, written?.bytes))
    };

    let (mut random, states) = (Random(17), states());
    let (mut same, mut others, mut finer) = (0, 0, 0);
    for round in 0..400 {
        let mut case = Case {
            program: round % programs.len(),
            state: states[random.next(states.len())],
            route: None,
            numbers: [3, 0],
            indexed: false,
            forward_pixels: true,
            colors: vec![Some((crate::TargetFormat::Rgba8, false))],
            depth: Some(DepthFormat::D24S8),
            samples: 0,
        };
        for _ in 0..random.next(5) {
            case.change(random.next(Case::WAYS), &mut random);
        }
        let Some((key, placed, bytes)) = describe(&case) else {
            continue;
        };
        for way in 0..Case::WAYS {
            let mut other = case.clone();
            other.change(way, &mut random);
            let Some((other, at, written)) = describe(&other) else {
                continue;
            };
            let alike = (at, &written) == (placed, &bytes);
            assert!(alike || key != other, "round {round}, way {way}: {key:x?}");
            match (key == other, alike) {
                (true, _) => same += 1,
                (false, false) => others += 1,
                (false, true) => finer += 1,
            }
        }
    }
    // Most of what makes no difference is not in the key.
    assert!(
        same > 800 && others > 1500 && finer < same,
        "{same} the same, {others} others, {finer} with the same descriptors"
    );
}

#[test]
fn halves_of_a_vertex_shader_run_where_that_saves_work() {
    let program = |varyings: usize, body: &str| {
        let vertex = format!(
            "#version 300 es
             layout(location = 0) in vec4 place; layout(location = 1) in vec4 normal;
             uniform mat4 view; uniform mat4 bones[4]; uniform vec4 lights[6];
             out vec4 color, from; void main() {{ {body} }}"
        );
        let read = ["color", "color * from"][varyings - 1];
        let fragment = format!(
            "#version 300 es
             precision highp float; in vec4 color, from; out vec4 result;
             void main() {{ result = {read}; }}"
        );
        let mut vertex = compile_general_shader(ShaderStage::Vertex, &vertex).unwrap();
        vertex.enable_fast_opt();
        let fragment = compile_general_shader(ShaderStage::Fragment, &fragment).unwrap();
        link(&vertex, &fragment).unwrap()
    };
    let light = |i: usize| {
        format!(
            "way = lights[{i}].xyz - place.xyz;
             sum += max(dot(normalize(way), n), 0.0) * lights[{i}].w / (1.0 + dot(way, way));"
        )
    };
    let lights: String = (0..6).map(light).collect();
    let lit = format!(
        "gl_Position = view * place; vec3 n = normalize(normal.xyz); vec3 way, sum = vec3(0.0);
         {lights} color = vec4(pow(sum, vec3(0.45)), 1.0); from = place;"
    );
    let lit = program(2, &lit);
    let skinned = program(
        2,
        "mat4 bone = bones[int(normal.w) & 3] * 0.5 + bones[int(place.w) & 3] * 0.5;
         gl_Position = view * (bone * vec4(place.xyz, 1.0)); from = place;
         color = bone * vec4(normal.xyz, 0.0);",
    );
    let [single, small] = [1, 2].map(|varyings| {
        program(
            varyings,
            "gl_Position = view * place; color = normal; from = place;",
        )
    });

    let layout = |vertices: usize, indices: usize| {
        let mut layout = GeneralMeshLayout::rows(TRIANGLES, vertices, 2).unwrap();
        layout.indices = indices;
        layout
    };
    let state = RasterState::default();
    let culled = RasterState {
        cull_back: true,
        ..state
    };
    // Whether they do without and with culling.
    for (name, program, vertices, indices, halves) in [
        ("grass", &lit, 3650, 4881, [true, true]),
        ("a figure", &skinned, 900, 4800, [false, true]),
        ("a wall", &small, 600, 1800, [true, true]),
        ("a wall with one varying", &single, 600, 1800, [false, true]),
        ("a small wall", &small, 300, 900, [false, true]),
        ("a box", &small, 72, 108, [false, true]),
        ("a sign", &small, 4, 6, [false, false]),
        ("a part of a figure", &skinned, 1681, 18, [true, true]),
        ("triangles without indices", &lit, 3000, 0, [true, true]),
    ] {
        let layout = layout(vertices, indices);
        let shape = Shape::whole(&layout);
        let found = [&state, &culled].map(|state| in_halves(program, state, &shape));
        assert_eq!(found, halves, "{name}");
    }
}

/// Programs for points, lines and several targets.
fn programs_with_outputs() -> Vec<Program> {
    let link = |vertex: &str, fragment: &str| {
        let vertex = format!("#version 300 es\n{vertex}");
        let fragment = format!("#version 300 es\nprecision highp float;\n{fragment}");
        let vertex = compile_general_shader(ShaderStage::Vertex, &vertex).unwrap();
        let fragment = compile_general_shader(ShaderStage::Fragment, &fragment).unwrap();
        link(&vertex, &fragment).unwrap()
    };
    let sized = "in vec4 a; in vec4 b; in vec4 c; out vec4 v; flat out vec2 w;
        void main() { gl_Position = a; gl_PointSize = b.x; v = b; w = c.xy; }";
    vec![
        link(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform vec4 tint; layout(location = 0) out vec4 x;
             void main() { x = v * tint + w.xyxy; }",
        ),
        link(
            sized,
            "in vec4 v; flat in vec2 w; uniform sampler2D s; layout(location = 0) out vec4 x;
             void main() { x = v * texture(s, gl_PointCoord) + w.xyxy; }",
        ),
        link(
            "in vec4 a; in vec4 b; in vec4 c;
             void main() { gl_Position = a + c; gl_PointSize = b.y; }",
            "layout(location = 0) out vec4 x; void main() { x = vec4(gl_PointCoord, 0.0, 1.0); }",
        ),
        link(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; uniform sampler2D s;
             layout(location = 0) out vec4 x; layout(location = 1) out vec4 y;
             void main() { x = v; y = texture(s, w); if (y.a < 0.5) discard; }",
        ),
        link(
            sized,
            "in vec4 v; flat in vec2 w; uniform vec4 t;
             layout(location = 1) out vec4 x; layout(location = 3) out vec4 y;
             void main() { x = v * t; y = w.xyxy; }",
        ),
        link(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; layout(location = 0) out vec4 x; layout(location = 1) out vec4 y;
             layout(location = 2) out vec4 z; layout(location = 3) out vec4 u;
             void main() { x = v; y = w.xyxy; z = v + 1.0; u = v * 0.5; gl_FragDepth = w.x; }",
        ),
        link(
            PLAIN_VERTEX,
            "in vec4 v; in vec2 w; void main() { if (v.x < w.y) discard; }",
        ),
    ]
}

/// The jobs of a mesh say nothing else than what becomes of its vertices.
#[test]
fn meshes_of_points_and_lines_have_the_jobs_of_triangles() {
    as_released(compare_meshes_of_all_primitives);
}

fn compare_meshes_of_all_primitives() {
    let device = faults::fixture_with(|info| info.tiler_features = FEATURES);
    let program = programs_with_outputs().swap_remove(2);
    let color = Buffer::batch_fixture(&device, 10, MemoryKind::Data, 256 * 128 * 4);
    let buffer = Buffer::batch_fixture(&device, 40, MemoryKind::Data, 8192);
    let mut shared = Memory::default();
    shared.parts.push(Part {
        gpu: buffer.gpu_va(),
        bytes: numbers(2048, 3),
    });
    let kept = Buffer::batch_fixture(&device, 30, MemoryKind::Data, 1 << 16);
    let spec = |i: usize| RawAttrSpec {
        buf_idx: i as u8,
        offset: 0,
        fmt: RawAttrFmt::F32_4,
        stride: 16,
    };
    // Meshes with six, twelve and thirty corners.
    let staged = |primitive, vertices, indices, instances, inline| {
        let sizes = (vertices, indices, instances, 3, 0);
        let (v, i, n, a, m) = sizes;
        let (_, _, _, index_at, bytes) =
            GeneralMesh::staged_layout_instanced(primitive, v, i, n, a, m).unwrap();
        let mut staged = numbers(bytes.div_ceil(4), 9);
        staged.truncate(bytes);
        for i in 0..indices {
            staged[index_at + 2 * i..][..2].copy_from_slice(&((i % vertices) as u16).to_le_bytes());
        }
        let head = [[[0.5; 4]; 3]; 4];
        let mesh =
            GeneralMesh::new_instanced(primitive, v, n, a, m, i, staged, head, inline).unwrap();
        if !inline {
            mesh.place(&device, kept.clone(), 192);
        }
        Arc::new(mesh)
    };
    let direct = |primitive, vertices, index: Option<(u8, u64, usize, IndexType)>, instances| {
        let mut bos: [Option<Buffer>; 8] = Default::default();
        bos[0] = Some(buffer.clone());
        let place = |i: usize| DirectBuf {
            offset: 1024 * i as u64,
            stride: 16,
            bytes: 1024,
        };
        let mesh = GeneralMesh::new_direct_dedup_ext(
            &device,
            primitive,
            bos,
            1,
            index,
            std::array::from_fn(|i| (0, place(i))),
            [0; packed::MAX_DIRECT_BUFFERS],
            3,
            &[spec(0), spec(1), spec(2)],
            vertices,
            instances,
            None,
        );
        Arc::new(mesh.unwrap())
    };
    let make = |primitive: Primitive| {
        let strip = direct(primitive, 7, Some((0, 4096, 30, IndexType::U16)), 1);
        let part = packed::MeshPart {
            primitive,
            by: 3,
            vertices: 6,
            indices: Some(packed::PartIndices {
                offset: 4100,
                count: 12,
                first: 40,
            }),
        };
        vec![
            staged(primitive, 6, 0, 1, true),
            staged(primitive, 5, 12, 1, false),
            staged(primitive, 30, 0, 4, true),
            direct(primitive, 12, None, 1),
            direct(primitive, 6, None, 5),
            direct(primitive, 9, Some((0, 4097, 12, IndexType::U8)), 1),
            direct(primitive, 9, Some((0, 4096, 30, IndexType::U32)), 3),
            Arc::new(GeneralMesh::shifted(&strip, part).unwrap()),
        ]
    };
    let state = RasterState {
        first_provoking: true,
        programmable_point_size: false,
        ..RasterState::default()
    };
    let seen = |mesh: &Arc<GeneralMesh>, state: RasterState| {
        let draws = [ListDraw::GeneralMesh {
            mesh,
            program: &program,
            uniforms: &[],
            texture: None,
            state: state.into(),
        }];
        let target = Target {
            color: ColorAttachment {
                buffer: &color,
                size: SIZE,
                stride: 1024,
                bgra: false,
            },
            clear: [0; 4].into(),
            depth: None,
            opts: Default::default(),
        };
        let colors = target.colors();
        let targets = target.with(&colors);
        let (pass, first) = start(&device, &targets);
        let written = write(&pass, first, &draws, &[], 1, "a mesh");
        let (first, mut parts) = end(&pass, &written, None, "a mesh");
        parts.extend(shared.parts.iter().cloned());
        parts.extend(external(&device, draws.iter()));
        let (_, mut seen) = follow(&Memory { parts }, first, CONTEXT, &draws, 1);
        (seen.remove(0), mesh.primitives())
    };
    let triangles = make(TRIANGLES);
    for (primitive, size) in [(Primitive::Points, 7.0), (Primitive::Lines, 2.5)] {
        for (i, (mesh, triangles)) in make(primitive).iter().zip(&triangles).enumerate() {
            let sized = RasterState {
                primitive,
                primitive_size: size,
                ..state
            };
            let (mut new, primitives) = seen(mesh, sized);
            let (old, fewer) = seen(triangles, state);
            assert_eq!(primitives * primitive.vertices(), 3 * fewer, "mesh {i}");
            let line = u32::from(primitive == Primitive::Lines);
            let mode = |seen: &Seen| (seen.primitive[0] & 0xff, seen.primitive[0] >> 15 & 1);
            assert_eq!(mode(&new), (primitive as u32, 1));
            assert_eq!(mode(&old), (TRIANGLES as u32, 1));
            assert_eq!((new.size, old.size), (size.to_bits().into(), 0x3f80_0000));
            // A line takes flat values from its first or its last vertex.
            assert_eq!(new.flags[1], old.flags[1] | line << 8);
            // The coordinates in a point start at its upper edge.
            let origin = u32::from(primitive == Primitive::Points) << 27;
            assert_eq!(new.fragment_state[4], old.fragment_state[4] | origin);
            // The ends of a line with one sample are along the pixels.
            assert_eq!(new.fragment_state[9], old.fragment_state[9] | line << 30);
            new.primitive[0] = old.primitive[0];
            new.size = old.size;
            new.flags = old.flags;
            for word in [4, 9] {
                new.fragment_state[word] = old.fragment_state[word];
            }
            assert_eq!(new, old, "mesh {i} with {primitive:?}");
            // A mesh must not become something else than what it was made for.
            let draw = |mesh, state: RasterState| {
                [ListDraw::GeneralMesh {
                    mesh,
                    program: &program,
                    uniforms: &[],
                    texture: None,
                    state: state.into(),
                }]
            };
            assert!(accepts(draw(mesh, sized).iter().map(Call::new)));
            assert!(!accepts(draw(mesh, state).iter().map(Call::new)));
            assert!(!accepts(draw(triangles, sized).iter().map(Call::new)));
            for (mesh, state) in [(mesh, sized), (mesh, state), (triangles, sized)] {
                let lists = packed::PreparedLists::prepare_draws(
                    SIZE,
                    1024,
                    [0; 4].into(),
                    &draw(mesh, state),
                    false,
                );
                assert!(lists.unwrap().is_none());
            }
        }
    }
}

/// Single points, lines and triangles, with one target or several ones.
#[test]
fn primitives_mean_the_same_as_those_of_the_streamed_path() {
    as_released(compare_random_primitives);
}

fn compare_random_primitives() {
    let device = faults::fixture_with(|info| {
        info.tiler_features = FEATURES;
        info.thread_tls_alloc = 512;
    })
    .with_forward_pixel_kill();
    let mut memory = Memory::default();
    let textures = textures(&device, &mut memory);
    let programs = programs_with_outputs();
    let states = states();
    let uniforms: Vec<Vec<f32>> = programs
        .iter()
        .map(|p| (0..p.uniform_words()).map(|i| i as f32 + 0.5).collect())
        .collect();
    let rgba8 = crate::TargetFormat::Rgba8;
    let formats = [
        rgba8,
        rgba8,
        crate::TargetFormat::R8,
        crate::TargetFormat::Rgba16Float,
    ];
    let images: Vec<Buffer> = formats
        .iter()
        .enumerate()
        .map(|(i, &format)| {
            let bytes = 256 * 128 * 8 * 4;
            let image = Buffer::batch_fixture(&device, 10 + i as u32, MemoryKind::Data, bytes);
            image.set_target_format(format);
            image
        })
        .collect();
    let depth_buffer = Buffer::batch_fixture(&device, 20, MemoryKind::Data, 256 * 128 * 4 * 4);
    let depth = DepthStencil {
        format: DepthFormat::D24S8,
        offset: 0,
        buffer: &depth_buffer,
        stride: 1024,
        clear_depth: 0.5,
        clear_stencil: 7,
    };
    let depth16 = DepthStencil {
        format: DepthFormat::D16,
        offset: 64,
        stride: 512,
        clear_stencil: 0,
        ..depth
    };
    let modes = [
        BlendMode::Replace,
        BlendMode::Replace,
        BlendMode::SrcAlpha,
        BlendMode::Additive,
        BlendMode::Logic(LogicOp::Xor),
        BlendMode::Logic(LogicOp::Invert),
    ];
    let points = [[[-0.5f32, 0.25], [0.75, -1.0], [0.5, 0.5]]];
    let z = [[0.25f32, 0.5, 0.75]];
    let extra = [[
        [[1.0f32, 2.0, 3.0, 4.0]; 3],
        [[5.0, 6.0, 7.0, 8.0]; 3],
        [[0.0; 4]; 3],
    ]];
    let mut random = Random(11);
    for round in 0..800 {
        let several = random.next(3) != 0;
        let samples = if several && random.next(3) == 0 { 4 } else { 0 };
        let has_depth = random.next(2) == 0;
        let has_stencil = samples == 4 || random.next(3) != 0;
        let format = if has_stencil { depth } else { depth16 };
        let depth = has_depth.then_some(format);
        // Pixels that others hide go without their shader where there is just one image.
        let least = if several && samples == 0 { 2 } else { 1 };
        let count = least + random.next(3);
        let colors: Vec<Option<MrtColor<'_>>> = (0..count)
            .map(|slot| {
                let used = slot + 1 == count || random.next(4) != 0;
                used.then(|| MrtColor {
                    target: ColorAttachment {
                        buffer: &images[slot],
                        size: SIZE,
                        stride: 256 * formats[slot].bytes_per_pixel(),
                        bgra: false,
                    },
                    opaque: formats[slot] == rgba8 && random.next(3) == 0,
                    format: formats[slot],
                    offset: 0,
                    load: crate::ColorLoad::Clear([1, 2, 3, 4].into()),
                })
            })
            .collect();
        let blends: Vec<[BlendMode; 8]> = (0..4)
            .map(|_| std::array::from_fn(|_| random.pick(&modes)))
            .collect();
        let mut draws = Vec::new();
        let mut routes = Vec::new();
        for _ in 0..1 + random.next(6) {
            let limit = if several { count } else { 1 };
            let p = loop {
                let p = random.next(programs.len());
                if u16::from(programs[p].output_mask()) >> limit == 0 {
                    break p;
                }
            };
            let program = &programs[p];
            let mut state = random.pick(&states);
            if !has_depth {
                state.depth = None;
            }
            if !has_depth || !has_stencil {
                state.stencil = None;
                state.stencil_back = None;
            }
            state.primitive =
                random.pick(&[Primitive::Points, Primitive::Lines, Primitive::Triangles]);
            if state.primitive != Primitive::Triangles {
                state.depth_bias = None;
                state.primitive_size = random.pick(&[1.0, 2.5, 7.0]);
                state.point_coord_lower_left = random.next(2) == 0;
            }
            let point = state.primitive == Primitive::Points;
            state.programmable_point_size =
                point && program.writes_point_size() && random.next(3) != 0;
            if samples == 4 {
                state.multisample = random.next(4) != 0;
                state.sample_mask = random.pick(&[u16::MAX, 0b0101]);
            }
            if program.output_mask() == 0 && !several {
                state.color_mask = 0;
                state.blend = BlendMode::Replace;
            }
            draws.push(ListDraw::arrays(packed::TriangleArrays {
                program,
                uniforms: &uniforms[p],
                texture: (program.sampler_count() != 0).then(|| &textures[random.next(4)]),
                state: state.into(),
                per_instance: 1,
                points: &points,
                z: Some(&z),
                uv: None,
                colors: None,
                extra: Some(&extra),
            }));
            routes.push(Route {
                blend: &blends[random.next(4)],
                masks: std::array::from_fn(|_| random.pick(&[15, 15, 15, 7, 2, 0])),
            });
        }
        let checked = several.then(|| {
            mrt::Pass::new(&device, &colors, depth, false, samples, &[])
                .unwrap_or_else(|e| panic!("pass {round}: {e}"))
        });
        let one = [Some(MrtColor {
            target: ColorAttachment {
                buffer: &images[0],
                size: SIZE,
                stride: 1024,
                bgra: false,
            },
            opaque: false,
            format: rgba8,
            offset: 0,
            load: crate::ColorLoad::Clear([1, 2, 3, 4].into()),
        })];
        let targets = DrawTargets {
            size: SIZE,
            colors: if several { &colors } else { &one },
            depth,
            samples,
            ..DrawTargets::default()
        };
        let label = format!("pass {round}, several {several}, samples {samples}");
        let routes = if several { &routes[..] } else { &[] };
        let (pass, first) = start(&device, &targets);
        let parts = write(&pass, first, &draws, routes, 1 + random.next(2), &label);
        let first = checked
            .as_ref()
            .map_or(&images[0], |p| p.primary.target.buffer);
        let addresses = Addresses {
            target: first.gpu_va(),
            ..ADDRESSES
        };
        let mode = pass.frame.mode;
        let several = checked.as_ref().map(|pass| (pass, routes));
        let reference = old_primitives(&device, &draws, addresses, depth, mode, several);
        let pass = (&pass, parts);
        compare(&device, pass, &draws, reference, None, &memory, &label);
    }
}

#[test]
fn draws_that_need_a_stencil_do_not_go_where_there_is_none() {
    let device = faults::fixture_with(|info| info.tiler_features = FEATURES);
    let image = |id, bytes| Buffer::batch_fixture(&device, id, MemoryKind::Data, bytes);
    let (color, zs) = (image(10, 256 * 128 * 4), image(20, 256 * 128 * 4));
    let target = |format, stride| Target {
        color: ColorAttachment {
            buffer: &color,
            size: SIZE,
            stride: 1024,
            bgra: false,
        },
        clear: [0; 4].into(),
        depth: Some(DepthStencil {
            format,
            offset: 0,
            buffer: &zs,
            stride,
            clear_depth: 0.5,
            clear_stencil: 0,
        }),
        opts: Default::default(),
    };
    let restore = packed::depth_restore_program().unwrap();
    let restore16 = &crate::triangle::pass::depths::compile(None, true).unwrap();
    assert!(restore.restores_depth() && !restore16.restores_depth());
    assert!(restore16.writes_depth());
    let (both, depth) = (
        RasterState::depth_restore(),
        RasterState::depth_only_restore(),
    );
    for (format, stride, stencil) in [
        (DepthFormat::D24S8, 1024, true),
        (DepthFormat::D16, 512, false),
        (DepthFormat::D32F, 1024, false),
    ] {
        let target = target(format, stride);
        let colors = target.colors();
        let targets = target.with(&colors);
        let frame = Frame::new(&device, &targets).unwrap();
        assert_eq!(frame.check(restore, &both).is_ok(), stencil);
        assert_eq!(frame.check(restore16, &both).is_ok(), stencil);
        assert!(frame.check(restore16, &depth).is_ok());
        // Both images can be in one buffer, but not in the same place.
        let mut same = target;
        let shared = image(30, 2 * 256 * 128 * 4);
        same.color.buffer = &shared;
        for (offset, disjoint) in [(1024 * 100, false), (1024 * 128, true)] {
            same.depth = same.depth.map(|z| DepthStencil {
                buffer: &shared,
                offset,
                ..z
            });
            let colors = same.colors();
            assert_eq!(Frame::new(&device, &same.with(&colors)).is_ok(), disjoint);
        }
    }
}
