//! Whole modules, translated and then evaluated without a GPU.
use super::super::general::tests::interp::{Env, outputs};
use super::*;

mod flow;
mod integers;
mod lanes;
mod stages;

// Ids that every module here has.
const MAIN: u32 = 1;
const VOID: u32 = 2;
const MAIN_TYPE: u32 = 3;
const FLOAT: u32 = 4;
const VEC2: u32 = 5;
const VEC4: u32 = 6;
const INT: u32 = 7;
const IVEC2: u32 = 8;
const BOOL: u32 = 9;
const INPUT_POINTER: u32 = 10;
const OUTPUT_POINTER: u32 = 11;
const INPUT: u32 = 12;
const OUTPUT: u32 = 13;
const ZERO: u32 = 14;
const LABEL: u32 = 15;
const VARYING: u32 = 16;
const VARYING_POINTER: u32 = 17;
const FREE: u32 = 20;

/// The words of a module that the device checks have as well.
pub(crate) fn stored(name: &str) -> Vec<u32> {
    let text = include_str!("../../../../../../tests/device/modules.h");
    let start = text.find(&format!(" {name}[")).unwrap();
    let (_, words) = text[start..].split_once('{').unwrap();
    let (words, _) = words.split_once('}').unwrap();
    let words = words.split(',').map(str::trim).filter(|w| !w.is_empty());
    let number = |w: &str| u32::from_str_radix(w.strip_prefix("0x").unwrap(), 16).unwrap();
    words.map(number).collect()
}

type Code<'a> = &'a [(u32, &'a [u32])];

fn put(words: &mut Vec<u32>, code: Code) {
    for &(op, args) in code {
        words.push(op | (args.len() as u32 + 1) << 16);
        words.extend(args);
    }
}

/// A vertex shader that writes the position and a vec2 at location 0, or a
/// fragment shader that reads this vec2 and writes a color. `builtin` is the
/// input of a vertex shader, if it has one.
fn module(
    stage: Stage,
    builtin: Option<u32>,
    names: Code,
    constants: Code,
    body: Code,
) -> Vec<u32> {
    let vertex = stage == Stage::Vertex;
    let mut words = vec![0x0723_0203, 0x0001_0000, 0, 200, 0];
    let mut entry = vec![if vertex { 0 } else { 4 }, MAIN];
    entry.extend([u32::from_le_bytes(*b"main"), 0, OUTPUT]);
    if vertex {
        entry.push(VARYING);
    }
    if !vertex || builtin.is_some() {
        entry.push(INPUT);
    }
    put(&mut words, &[(17, &[1]), (14, &[0, 1]), (15, &entry)]);
    if vertex {
        put(
            &mut words,
            &[(71, &[OUTPUT, 11, 0]), (71, &[VARYING, 30, 0])],
        );
    } else {
        put(&mut words, &[(16, &[MAIN, 7])]);
        put(&mut words, &[(71, &[OUTPUT, 30, 0]), (71, &[INPUT, 30, 0])]);
    }
    if let Some(kind) = builtin {
        put(&mut words, &[(71, &[INPUT, 11, kind])]);
    }
    put(&mut words, names);
    put(
        &mut words,
        &[
            (19, &[VOID]),
            (33, &[MAIN_TYPE, VOID]),
            (22, &[FLOAT, 32]),
            (23, &[VEC2, FLOAT, 2]),
            (23, &[VEC4, FLOAT, 4]),
            (21, &[INT, 32, 1]),
            (23, &[IVEC2, INT, 2]),
            (20, &[BOOL]),
            (32, &[INPUT_POINTER, 1, if vertex { INT } else { VEC2 }]),
            (32, &[OUTPUT_POINTER, 3, VEC4]),
            (32, &[VARYING_POINTER, 3, VEC2]),
            (59, &[OUTPUT_POINTER, OUTPUT, 3]),
            (43, &[FLOAT, ZERO, 0]),
        ],
    );
    if vertex {
        put(&mut words, &[(59, &[VARYING_POINTER, VARYING, 3])]);
    }
    if !vertex || builtin.is_some() {
        put(&mut words, &[(59, &[INPUT_POINTER, INPUT, 1])]);
    }
    put(&mut words, constants);
    put(
        &mut words,
        &[(54, &[VOID, MAIN, 0, MAIN_TYPE]), (248, &[LABEL])],
    );
    put(&mut words, body);
    put(&mut words, &[(253, &[]), (56, &[])]);
    words
}

/// A vertex shader whose position is its input, or nothing.
fn vertex(builtin: Option<u32>) -> Vec<u32> {
    let value: Code = if builtin.is_some() {
        &[(61, &[INT, 100, INPUT]), (111, &[FLOAT, 101, 100])]
    } else {
        &[(83, &[FLOAT, 101, ZERO])]
    };
    let mut body = value.to_vec();
    body.push((80, &[VEC4, 102, 101, ZERO, ZERO, ZERO]));
    body.push((62, &[OUTPUT, 102]));
    body.push((80, &[VEC2, 103, 101, 101]));
    body.push((62, &[VARYING, 103]));
    module(Stage::Vertex, builtin, &[], &[], &body)
}

/// The color that a fragment shader gives the components `x` and `y`, which
/// can be integers or floats.
fn color(names: Code, constants: Code, body: Code, input: [f32; 2]) -> Vec<f32> {
    let code = module(Stage::Fragment, None, names, constants, body);
    let program = link_spirv_general(&vertex(None), "main", &code, "main").unwrap();
    let source = &program.fragment_glsl;
    // The translator names the varying after its location.
    let name = source
        .lines()
        .find_map(|l| l.split(" in vec2 ").nth(1)?.strip_suffix(';'))
        .unwrap();
    let name: &'static str = name.to_owned().leak();
    let mut env = Env::default();
    env.named.insert(name, input.map(f32::to_bits).to_vec());
    outputs(Stage::Fragment, source, &[env])[0].clone().unwrap()
}

#[test]
fn a_signed_modulo_has_the_sign_of_the_divisor() {
    let first = |body: Code, input| color(&[], &[(43, &[INT, FREE, 4])], body, input)[0];
    // The divisor is known at run time, or a power of two.
    for (divisor, y) in [(104, 3.0f32), (104, -3.0), (104, 5.0), (FREE, 4.0)] {
        for x in [-9.0f32, -8.0, -4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0, 7.0] {
            let found = first(
                &[
                    (61, &[VEC2, 100, INPUT]),
                    (81, &[FLOAT, 101, 100, 0]),
                    (81, &[FLOAT, 102, 100, 1]),
                    (110, &[INT, 103, 101]),
                    (110, &[INT, 104, 102]),
                    (139, &[INT, 105, 103, divisor]),
                    (111, &[FLOAT, 106, 105]),
                    (80, &[VEC4, 107, 106, ZERO, ZERO, ZERO]),
                    (62, &[OUTPUT, 107]),
                ],
                [x, y],
            );
            assert_eq!(found, x - y * (x / y).floor(), "{x} mod {y}");
        }
    }
}

#[test]
fn a_module_computes_its_constants() {
    const A: u32 = FREE;
    const B: u32 = FREE + 1;
    const V: u32 = FREE + 2;
    // Constants `A` = 7 and `B` = -2 that an application may replace, the
    // vector `V` of both, and four results.
    let constants: Code = &[
        (50, &[INT, A, 7]),
        (50, &[INT, B, -2i32 as u32]),
        (51, &[IVEC2, V, A, B]),
        (52, &[INT, 30, 139, A, B]),
        (52, &[IVEC2, 31, 130, V, V]),
        (52, &[IVEC2, 32, 79, V, 31, 1, 2]),
        (52, &[INT, 33, 81, 32, 0]),
        (52, &[BOOL, 34, 177, A, B]),
        (52, &[INT, 35, 169, 34, A, 33]),
        (52, &[INT, 36, 132, 35, A]),
    ];
    let body: Code = &[
        (111, &[FLOAT, 101, 30]),
        (111, &[FLOAT, 102, 33]),
        (111, &[FLOAT, 103, 35]),
        (111, &[FLOAT, 104, 36]),
        (80, &[VEC4, 105, 101, 102, 103, 104]),
        (62, &[OUTPUT, 105]),
    ];
    let names: Code = &[(71, &[A, 1, 0]), (71, &[B, 1, 1])];
    assert_eq!(
        color(names, constants, body, [0.0; 2]),
        [-1.0, -2.0, -2.0, -14.0]
    );
}

#[test]
fn constant_expressions_follow_the_rules_of_the_instructions() {
    let n = |v: i32| v as u32;
    for (op, args, result) in [
        (126, &[n(5)][..], n(-5)),
        (128, &[n(-1), 2], 1),
        (134, &[n(-2), 2], 0x7fff_ffff),
        (135, &[n(-7), 2], n(-3)),
        (137, &[n(-1), 10], 5),
        (138, &[n(-7), 3], n(-1)),
        (139, &[n(-7), 3], 2),
        (139, &[7, n(-3)], n(-2)),
        (139, &[n(-6), 3], 0),
        (194, &[n(-8), 1], 0x7fff_fffc),
        (195, &[n(-8), 1], n(-4)),
        (196, &[3, 4], 48),
        (169, &[0, 4, 9], 9),
        (169, &[1, 4, 9], 4),
        (172, &[n(-1), 1], 1),
        (173, &[n(-1), 1], 0),
        (164, &[1, 1], 1),
        (168, &[1], 0),
        // Undefined results, which must not stop the compiler.
        (134, &[1, 0], 0),
        (135, &[n(i32::MIN), n(-1)], 0),
        (139, &[1, 0], 0),
        (196, &[1, 32], 0),
        (195, &[n(-1), 99], n(-1)),
    ] {
        assert_eq!(constant_op(op, args), Some(result), "{op} {args:?}");
    }
    assert_eq!(constant_op(129, &[0, 0]), None);
}

#[test]
fn the_number_of_the_vertex_is_an_input() {
    let color: Code = &[
        (80, &[VEC4, 102, ZERO, ZERO, ZERO, ZERO]),
        (62, &[OUTPUT, 102]),
    ];
    let fragment = module(Stage::Fragment, None, &[], &[], color);
    // VertexIndex, and a shader without any input.
    for builtin in [Some(42), None] {
        let code = vertex(builtin);
        let program = link_spirv_general(&code, "main", &fragment, "main").unwrap();
        assert_eq!(program.inputs, [(VERTEX_INDEX, 0, 1, false)]);
        assert!(!program.program.reads_instance_id());
    }
    // InstanceIndex comes from the hardware.
    let program = link_spirv_general(&vertex(Some(43)), "main", &fragment, "main").unwrap();
    assert!(program.program.reads_instance_id());
}

// Ids of push constants, which are an array of vec4 or a single one.
const BLOCK: u32 = 40;
const ROW: u32 = 41;
const LENGTH: u32 = 42;
const BLOCK_POINTER: u32 = 43;
const PUSH: u32 = 44;
const ROW_POINTER: u32 = 45;
const FIRST: u32 = 46;

fn pushed(stage: Stage, builtin: Option<u32>, rows: Option<u32>, at: u32, body: Code) -> Vec<u32> {
    let place = [BLOCK, 0, 35, at];
    let mut names = vec![(72, &place[..]), (71, &[BLOCK, 2])];
    let length = [INT, LENGTH, rows.unwrap_or(1)];
    let mut constants = vec![(43, &[INT, FIRST, 0][..]), (43, &length)];
    if rows.is_some() {
        names.push((71, &[ROW, 6, 16]));
        constants.push((28, &[ROW, VEC4, LENGTH]));
        constants.push((30, &[BLOCK, ROW]));
    } else {
        constants.push((30, &[BLOCK, VEC4]));
    }
    constants.push((32, &[BLOCK_POINTER, 9, BLOCK]));
    constants.push((32, &[ROW_POINTER, 9, VEC4]));
    constants.push((59, &[BLOCK_POINTER, PUSH, 9]));
    module(stage, builtin, &names, &constants, body)
}

#[test]
fn push_constants_are_a_buffer_of_their_own() {
    let copy = |src_word, dst_word, words| SpirvUniformCopy {
        set: PUSH_SET,
        binding: 0,
        src_word,
        dst_word,
        words,
    };
    // A single member behind others that only the other stage knows.
    let body: Code = &[
        (65, &[ROW_POINTER, 100, PUSH, FIRST]),
        (61, &[VEC4, 101, 100]),
        (62, &[OUTPUT, 101]),
    ];
    let single = pushed(Stage::Fragment, None, None, 32, body);
    let program = link_spirv_general(&vertex(None), "main", &single, "main").unwrap();
    assert_eq!(program.uniform_copies, [copy(8, 0, 4)]);

    // Elements that are known at run time, from arrays of different lengths.
    let by_vertex: Code = &[
        (61, &[INT, 100, INPUT]),
        (65, &[ROW_POINTER, 101, PUSH, FIRST, 100]),
        (61, &[VEC4, 102, 101]),
        (62, &[OUTPUT, 102]),
        (79, &[VEC2, 103, 102, 102, 0, 1]),
        (62, &[VARYING, 103]),
    ];
    let by_color: Code = &[
        (61, &[VEC2, 100, INPUT]),
        (81, &[FLOAT, 101, 100, 0]),
        (110, &[INT, 102, 101]),
        (65, &[ROW_POINTER, 103, PUSH, FIRST, 102]),
        (61, &[VEC4, 104, 103]),
        (62, &[OUTPUT, 104]),
    ];
    let first = pushed(Stage::Vertex, Some(42), Some(3), 0, by_vertex);
    for rows in [2, 3, 7] {
        let second = pushed(Stage::Fragment, None, Some(rows), 0, by_color);
        let program = link_spirv_general(&first, "main", &second, "main").unwrap();
        let words = 4 * rows.max(3);
        assert_eq!(program.uniform_copies, [copy(0, 0, words)], "{rows}");
    }
    // Or only one of them, next to a plain member.
    let program = link_spirv_general(&first, "main", &single, "main").unwrap();
    let mut copies = program.uniform_copies.clone();
    copies.sort_by_key(|c| c.src_word);
    assert_eq!(copies.iter().map(|c| c.words).sum::<u32>(), 12 + 4);
    assert!(copies.contains(&copy(8, copies[1].dst_word, 4)));
}

#[test]
fn a_fragment_shader_can_read_its_side() {
    const SIDE: u32 = FREE;
    const SIDE_POINTER: u32 = FREE + 1;
    let names: Code = &[(71, &[SIDE, 11, 17])];
    let constants: Code = &[
        (32, &[SIDE_POINTER, 1, BOOL]),
        (59, &[SIDE_POINTER, SIDE, 1]),
        (43, &[FLOAT, FREE + 2, 1f32.to_bits()]),
    ];
    let body: Code = &[
        (61, &[BOOL, 100, SIDE]),
        (169, &[FLOAT, 101, 100, FREE + 2, ZERO]),
        (80, &[VEC4, 102, 101, ZERO, ZERO, ZERO]),
        (62, &[OUTPUT, 102]),
    ];
    // The front, as nothing else is said.
    assert_eq!(color(names, constants, body, [0.0; 2])[0], 1.0);
}

#[test]
fn logical_vector_guards_lower_per_component() {
    let module = SpvModule {
        stage: Stage::Fragment,
        glsl450: None,
        entry_id: 0,
        local_size: None,
        depth_unchanged_entries: HashSet::new(),
        types: HashMap::from([(1, Ty::Scalar(ScalarTy::Bool)), (2, Ty::Vec(1, 2))]),
        next_id: 0,
        globals: Vec::new(),
        arrays: HashMap::new(),
        global_by_id: HashMap::new(),
        decs: HashMap::new(),
        funcs: HashMap::new(),
        consts: HashMap::new(),
    };
    let env = HashMap::from([
        (3, Val::Expr("left".into(), 2)),
        (4, Val::Expr("right".into(), 2)),
    ]);
    let mut emitter = Emitter::new(&module).unwrap();
    for (op, sym) in [(166, "||"), (167, "&&")] {
        let ins = Insn {
            op,
            words: vec![2, 5, 3, 4],
        };
        let (_, _, expr) = emitter.emit_value_insn(&ins, &env).unwrap();
        assert_eq!(
            expr,
            format!("bvec2(((left).x {sym} (right).x), ((left).y {sym} (right).y))")
        );
        let src = format!(
            "#version 300 es\nprecision highp float; out vec4 c; void main(){{bvec2 left = bvec2(true,false); bvec2 right = bvec2(false,true); bvec2 result = {expr}; c=vec4(result.x ? 1.0 : 0.0);}}"
        );
        super::super::compile_general_shader(Stage::Fragment, &src).unwrap();
    }
}

/// A shader that fetches from the buffer at binding 3 of set 1. `kind` has the
/// types of its numbers and of their vectors, unless they are floats.
fn row(stage: Stage, kind: Code, vector: u32) -> Vec<u32> {
    const ROW: u32 = FREE;
    const ROWS: u32 = FREE + 1;
    const POINTER: u32 = FREE + 2;
    const TEXELS: u32 = FREE + 3;
    let mut constants = kind.to_vec();
    let number = if kind.is_empty() { FLOAT } else { kind[0].1[0] };
    let image = [ROW, number, 5, 0, 0, 0, 1, 0];
    let types: Code = &[
        (25, &image),
        (27, &[ROWS, ROW]),
        (32, &[POINTER, 0, ROWS]),
        (59, &[POINTER, TEXELS, 0]),
        (43, &[INT, 30, 7]),
    ];
    constants.extend(types);
    let names: Code = &[(71, &[TEXELS, 34, 1]), (71, &[TEXELS, 33, 3])];
    let mut body: Vec<(u32, &[u32])> = vec![
        (61, &[ROWS, 100, TEXELS]),
        (100, &[ROW, 101, 100]),
        (104, &[INT, 104, 101]),
        (111, &[FLOAT, 105, 104]),
    ];
    let fetch = [vector, 102, 101, 30];
    let convert = [VEC4, 103, 102];
    body.push((95, &fetch));
    if !kind.is_empty() {
        body.push((112, &convert));
    }
    let scale = [VEC4, 106, if kind.is_empty() { 102 } else { 103 }, 105];
    body.push((142, &scale));
    body.push((62, &[OUTPUT, 106]));
    if stage == Stage::Vertex {
        body.push((80, &[VEC2, 107, 105, 105]));
        body.push((62, &[VARYING, 107]));
    }
    module(stage, None, names, &constants, &body)
}

#[test]
fn buffers_are_rows_of_texels() {
    let floats = row(Stage::Fragment, &[], VEC4);
    let unsigned: Code = &[(21, &[40, 32, 0]), (23, &[41, 40, 4])];
    let integers = row(Stage::Fragment, unsigned, 41);
    for (code, texels) in [(floats, TexelClass::Float), (integers, TexelClass::Uint)] {
        let program = link_spirv_general(&vertex(None), "main", &code, "main").unwrap();
        let [sampler] = &program.samplers[..] else {
            panic!("{:?}", program.samplers);
        };
        assert_eq!((sampler.img_set, sampler.img_binding), (1, 3));
        assert_eq!(
            (sampler.kind, sampler.texels),
            (SamplerKind::Buffer, texels)
        );
        let [size] = program.texture_sizes[..] else {
            panic!("{:?}", program.texture_sizes);
        };
        assert_eq!((size.img_set, size.img_binding), (1, 3));
        assert!(!program.program.samples_in_vertices());
    }
}

#[test]
fn both_stages_share_a_texture() {
    let vertices = row(Stage::Vertex, &[], VEC4);
    let floats = row(Stage::Fragment, &[], VEC4);
    let program = link_spirv_general(&vertices, "main", &floats, "main").unwrap();
    assert!(program.program.samples_in_vertices());
    assert_eq!(program.samplers.len(), 1);
    assert_eq!(program.texture_sizes.len(), 1);
    // The same buffer with numbers of another kind is another one.
    let unsigned: Code = &[(21, &[40, 32, 0]), (23, &[41, 40, 4])];
    let integers = row(Stage::Fragment, unsigned, 41);
    let program = link_spirv_general(&vertices, "main", &integers, "main").unwrap();
    assert_eq!(program.samplers.len(), 2);
}

#[test]
fn the_size_of_a_texture_that_nobody_reads_comes_with_its_view() {
    const IMAGE: u32 = FREE;
    const TYPE: u32 = FREE + 1;
    const POINTER: u32 = FREE + 2;
    const PICTURE: u32 = FREE + 3;
    let constants: Code = &[
        (25, &[IMAGE, FLOAT, 1, 0, 0, 0, 1, 0]),
        (27, &[TYPE, IMAGE]),
        (32, &[POINTER, 0, TYPE]),
        (59, &[POINTER, PICTURE, 0]),
        (43, &[INT, 30, 0]),
    ];
    let names: Code = &[(71, &[PICTURE, 34, 0]), (71, &[PICTURE, 33, 2])];
    let body: Code = &[
        (61, &[TYPE, 100, PICTURE]),
        (100, &[IMAGE, 101, 100]),
        (103, &[IVEC2, 102, 101, 30]),
        (111, &[VEC2, 103, 102]),
        (80, &[VEC4, 104, 103, 103]),
        (62, &[OUTPUT, 104]),
    ];
    let code = module(Stage::Fragment, None, names, constants, body);
    let program = link_spirv_general(&vertex(None), "main", &code, "main").unwrap();
    assert_eq!(program.program.sampler_count(), 0);
    let [image] = &program.samplers[..] else {
        panic!("{:?}", program.samplers);
    };
    assert_eq!((image.img_set, image.img_binding), (0, 2));
    assert_eq!((image.kind, image.has_sampler), (SamplerKind::Tex2D, false));
}

/// What a lookup in an image becomes, where `P` is the position, a vec4, and
/// `S` the sampler. `image` has the dimension and whether there are layers.
fn lookup(image: [u32; 2], op: u32, operands: &[u32]) -> Result<String> {
    const IMAGE: u32 = 60;
    const TYPE: u32 = 61;
    const POINTER: u32 = 62;
    const PICTURE: u32 = 63;
    let constants: Code = &[
        (23, &[VEC3, FLOAT, 3]),
        (23, &[IVEC3, INT, 3]),
        (43, &[FLOAT, HALF, 0.5f32.to_bits()]),
        (43, &[INT, 30, 1]),
        (43, &[INT, 31, -2i32 as u32]),
        (43, &[INT, COMPONENT, 2]),
        (44, &[IVEC2, MOVED, 30, 31]),
        (44, &[IVEC3, MOVED_3, 30, 31, 30]),
        (44, &[VEC3, STEP_3, HALF, ZERO, HALF]),
        (25, &[IMAGE, FLOAT, image[0], 0, image[1], 0, 1, 0]),
        (27, &[TYPE, IMAGE]),
        (32, &[POINTER, 0, TYPE]),
        (59, &[POINTER, PICTURE, 0]),
    ];
    let names: Code = &[(71, &[PICTURE, 34, 0]), (71, &[PICTURE, 33, 2])];
    // Comparisons have a single result, unless they are those of four texels.
    let single = matches!(op, 89 | 90 | 93 | 94);
    let result = match op {
        _ if single => FLOAT,
        105 => VEC2,
        _ => VEC4,
    };
    let mut sample = vec![result, 91, 100, 90];
    sample.extend(operands);
    let color = [VEC4, 92, 91, 91, 91, 91];
    let mut body: Vec<(u32, &[u32])> = vec![
        (61, &[VEC2, 101, INPUT]),
        (80, &[VEC4, 90, 101, 101]),
        (61, &[TYPE, 100, PICTURE]),
        (op, &sample),
    ];
    match op {
        _ if single => body.push((80, &color)),
        105 => body.push((80, &[VEC4, 92, 91, 91])),
        _ => body.push((83, &[VEC4, 92, 91])),
    }
    body.push((62, &[OUTPUT, 92]));
    let code = module(Stage::Fragment, None, names, constants, &body);
    let program = link_spirv_general(&vertex(None), "main", &code, "main")?;
    let source = &program.fragment_glsl;
    let named = |end: &str| {
        let words = source.split([' ', ';', '(', ',']);
        let name = words
            .into_iter()
            .find(|w| w.starts_with('_') && w.ends_with(end));
        name.unwrap_or_else(|| panic!("nothing ends with {end}:\n{source}"))
    };
    let call = source.lines().find_map(|l| {
        let (_, call) = l.split_once(" = ")?;
        call.starts_with("texture").then_some(call)
    });
    let call = call.unwrap_or_else(|| panic!("no lookup:\n{source}"));
    let call = call
        .replace(named("_0_2_0_2"), "S")
        .replace(named("_90"), "P");
    let call = call
        .replace("vec3(0.5, 0.0, 0.5)", "D")
        .replace("(-2)", "-2");
    Ok(call.trim_end_matches(';').to_owned())
}
const VEC3: u32 = FREE;
const IVEC3: u32 = FREE + 1;
const HALF: u32 = 40;
const COMPONENT: u32 = 41;
const MOVED: u32 = 42;
const MOVED_3: u32 = 43;
const STEP_3: u32 = 44;

#[test]
fn lookups_have_all_of_their_operands() {
    let (flat, layers, volume, cube) = ([1, 0], [1, 1], [2, 0], [3, 0]);
    // Images with one dimension are those with a single row.
    let (line, lines) = ([0, 0], [0, 1]);
    // The steps of a flat lookup, and those with three coordinates.
    let steps = [101, 101];
    for (image, op, operands, expected) in [
        (flat, 87, &[][..], "texture(S, (P).xy)"),
        (flat, 87, &[0], "texture(S, (P).xy)"),
        (flat, 87, &[1, HALF], "texture(S, (P).xy, 0.5)"),
        (
            flat,
            87,
            &[8, MOVED],
            "textureOffset(S, (P).xy, ivec2(1, -2))",
        ),
        (
            flat,
            87,
            &[9, HALF, MOVED],
            "textureOffset(S, (P).xy, ivec2(1, -2), 0.5)",
        ),
        (flat, 88, &[2, HALF], "textureLod(S, (P).xy, 0.5)"),
        (
            flat,
            88,
            &[10, HALF, MOVED],
            "textureLodOffset(S, (P).xy, 0.5, ivec2(1, -2))",
        ),
        (
            flat,
            88,
            &[4, steps[0], steps[1]],
            "textureGrad(S, (P).xy, I, I)",
        ),
        (
            flat,
            88,
            &[12, steps[0], steps[1], MOVED],
            "textureGradOffset(S, (P).xy, I, I, ivec2(1, -2))",
        ),
        (flat, 89, &[HALF], "texture(S, vec3((P).xy, (0.5)))"),
        (
            flat,
            89,
            &[HALF, 8, MOVED],
            "textureOffset(S, vec3((P).xy, (0.5)), ivec2(1, -2))",
        ),
        (
            flat,
            90,
            &[HALF, 2, ZERO],
            "textureLod(S, vec3((P).xy, (0.5)), 0.0)",
        ),
        (flat, 91, &[], "texture(S, ((P).xy / (P).z))"),
        (flat, 92, &[2, HALF], "textureLod(S, ((P).xy / (P).z), 0.5)"),
        (
            flat,
            93,
            &[HALF],
            "texture(S, vec3(((P).xy / (P).z), ((0.5) / (P).z)))",
        ),
        (
            flat,
            94,
            &[HALF, 2, ZERO],
            "textureLod(S, vec3(((P).xy / (P).z), ((0.5) / (P).z)), 0.0)",
        ),
        (flat, 96, &[COMPONENT], "textureGather(S, (P).xy, 2)"),
        (
            flat,
            96,
            &[COMPONENT, 8, MOVED],
            "textureGatherOffset(S, (P).xy, ivec2(1, -2), 2)",
        ),
        (
            flat,
            96,
            &[COMPONENT, 16, MOVED],
            "textureGatherOffset(S, (P).xy, ivec2(1, -2), 2)",
        ),
        (flat, 97, &[HALF], "textureGather(S, (P).xy, (0.5))"),
        (
            flat,
            97,
            &[HALF, 8, MOVED],
            "textureGatherOffset(S, (P).xy, (0.5), ivec2(1, -2))",
        ),
        (
            layers,
            87,
            &[8, MOVED],
            "textureOffset(S, (P).xyz, ivec2(1, -2))",
        ),
        (
            layers,
            88,
            &[4, steps[0], steps[1]],
            "textureGrad(S, (P).xyz, I, I)",
        ),
        (layers, 89, &[HALF], "texture(S, vec4((P).xyz, (0.5)))"),
        (
            layers,
            90,
            &[HALF, 10, ZERO, MOVED],
            "textureLodOffset(S, vec4((P).xyz, (0.5)), 0.0, ivec2(1, -2))",
        ),
        (layers, 96, &[COMPONENT], "textureGather(S, (P).xyz, 2)"),
        (layers, 97, &[HALF], "textureGather(S, (P).xyz, (0.5))"),
        (volume, 87, &[1, HALF], "texture(S, (P).xyz, 0.5)"),
        (
            volume,
            87,
            &[8, MOVED_3],
            "textureOffset(S, (P).xyz, ivec3(1, -2, 1))",
        ),
        (volume, 88, &[2, HALF], "textureLod(S, (P).xyz, 0.5)"),
        (
            volume,
            88,
            &[4, STEP_3, STEP_3],
            "textureGrad(S, (P).xyz, D, D)",
        ),
        (
            cube,
            88,
            &[4, STEP_3, STEP_3],
            "textureGrad(S, (P).xyz, D, D)",
        ),
        (volume, 91, &[], "texture(S, ((P).xyz / (P).w))"),
        (cube, 87, &[1, HALF], "texture(S, (P).xyz, 0.5)"),
        (cube, 88, &[2, HALF], "textureLod(S, (P).xyz, 0.5)"),
        (cube, 89, &[HALF], "texture(S, vec4((P).xyz, (0.5)))"),
        (
            cube,
            90,
            &[HALF, 2, ZERO],
            "textureLod(S, vec4((P).xyz, (0.5)), 0.0)",
        ),
        (cube, 96, &[COMPONENT], "textureGather(S, (P).xyz, 2)"),
        (cube, 97, &[HALF], "textureGather(S, (P).xyz, (0.5))"),
        (line, 87, &[], "texture(S, vec2((P).x, 0.5))"),
        (line, 87, &[1, HALF], "texture(S, vec2((P).x, 0.5), 0.5)"),
        (
            line,
            87,
            &[8, 30],
            "textureOffset(S, vec2((P).x, 0.5), ivec2(1, 0))",
        ),
        (line, 88, &[2, HALF], "textureLod(S, vec2((P).x, 0.5), 0.5)"),
        (
            line,
            88,
            &[4, HALF, ZERO],
            "textureGrad(S, vec2((P).x, 0.5), vec2(0.5, 0.0), vec2(0.0, 0.0))",
        ),
        (
            line,
            89,
            &[HALF],
            "texture(S, vec3(vec2((P).x, 0.5), (0.5)))",
        ),
        (line, 91, &[], "texture(S, vec2(((P).x / (P).y), 0.5))"),
        (lines, 87, &[], "texture(S, vec3((P).xy, 0.5).xzy)"),
        (
            lines,
            88,
            &[10, HALF, 30],
            "textureLodOffset(S, vec3((P).xy, 0.5).xzy, 0.5, ivec2(1, 0))",
        ),
        (
            lines,
            89,
            &[HALF],
            "texture(S, vec4(vec3((P).xy, 0.5).xzy, (0.5)))",
        ),
        (line, 105, &[], "textureQueryLod(S, vec2((P).x, 0.5))"),
        (lines, 105, &[], "textureQueryLod(S, vec2((P).x, 0.5))"),
        (flat, 105, &[], "textureQueryLod(S, (P).xy)"),
        (layers, 105, &[], "textureQueryLod(S, (P).xy)"),
        (volume, 105, &[], "textureQueryLod(S, (P).xyz)"),
        (cube, 105, &[], "textureQueryLod(S, (P).xyz)"),
    ] {
        let found = lookup(image, op, operands);
        let found = found.unwrap_or_else(|e| panic!("{op} {operands:?}: {e:?}"));
        // The input is in a variable of the translator.
        let words = found.split(", ").map(|word| {
            let closed = word.ends_with(')');
            match word.starts_with("_t") {
                true if closed => "I)",
                true => "I",
                false => word,
            }
        });
        assert_eq!(words.collect::<Vec<_>>().join(", "), expected);
    }
    for (image, op, operands) in [
        (volume, 89, &[HALF][..]),
        (layers, 91, &[]),
        (cube, 91, &[]),
        (cube, 87, &[8, MOVED]),
        (flat, 87, &[0x80, HALF]),
        (flat, 87, &[1]),
        (flat, 88, &[4, 101]),
        (flat, 87, &[0x20, MOVED]),
    ] {
        assert!(lookup(image, op, operands).is_err(), "{op} {operands:?}");
    }
}

#[test]
fn a_shader_can_ask_for_the_number_of_levels() {
    const IMAGE: u32 = FREE;
    const TYPE: u32 = FREE + 1;
    const POINTER: u32 = FREE + 2;
    const PICTURE: u32 = FREE + 3;
    let constants: Code = &[
        (25, &[IMAGE, FLOAT, 3, 0, 0, 0, 1, 0]),
        (27, &[TYPE, IMAGE]),
        (32, &[POINTER, 0, TYPE]),
        (59, &[POINTER, PICTURE, 0]),
    ];
    let names: Code = &[(71, &[PICTURE, 34, 1]), (71, &[PICTURE, 33, 2])];
    let body: Code = &[
        (61, &[TYPE, 100, PICTURE]),
        (100, &[IMAGE, 101, 100]),
        (106, &[INT, 102, 101]),
        (111, &[FLOAT, 103, 102]),
        (80, &[VEC4, 104, 103, 103, 103, 103]),
        (62, &[OUTPUT, 104]),
    ];
    let code = module(Stage::Fragment, None, names, constants, body);
    let program = link_spirv_general(&vertex(None), "main", &code, "main").unwrap();
    let [levels] = program.texture_sizes[..] else {
        panic!("{:?}", program.texture_sizes);
    };
    assert!(levels.levels && levels.components == 1);
    assert_eq!((levels.img_set, levels.img_binding), (1, 2));
    assert_eq!(program.samplers.len(), 1);
    assert_eq!(program.samplers[0].kind, SamplerKind::Cube);
}

/// A shader that reads one texel of an image without a sampler. `image` has the
/// dimension, whether there are layers and whether there are several samples.
/// Returns the call and the size of the image as the shader sees it.
fn fetch(image: [u32; 3], at: &[u32], operands: &[u32]) -> Result<(SpirvProgram, String)> {
    const IMAGE: u32 = FREE;
    const POINTER: u32 = FREE + 1;
    const PICTURE: u32 = FREE + 2;
    const PLACE: u32 = FREE + 3;
    let [dimension, layers, samples] = image;
    let place = match at.len() {
        1 => INT,
        2 => IVEC2,
        _ => 41,
    };
    let values = [&[place, PLACE], at].concat();
    let mut constants: Vec<(u32, &[u32])> = vec![
        (23, &[41, INT, 3]),
        (43, &[INT, 30, 5]),
        (43, &[INT, 31, 7]),
        (43, &[INT, 32, 3]),
    ];
    let picture = [IMAGE, FLOAT, dimension, 0, layers, samples, 1, 0];
    constants.push((25, &picture));
    constants.push((32, &[POINTER, 0, IMAGE]));
    constants.push((59, &[POINTER, PICTURE, 0]));
    if at.len() > 1 {
        constants.push((44, &values));
    }
    let place = if at.len() > 1 { PLACE } else { at[0] };
    let names: Code = &[(71, &[PICTURE, 34, 0]), (71, &[PICTURE, 33, 2])];
    let texel = [&[VEC4, 101, 100, place], operands].concat();
    // The number of samples, or the size of the first level.
    let (query, size) = match samples {
        0 => (103, [INT, 102, 100, 32]),
        _ => (107, [INT, 102, 100, 0]),
    };
    let size = &size[..if samples == 0 { 4 } else { 3 }];
    let mut body: Vec<(u32, &[u32])> = vec![(61, &[IMAGE, 100, PICTURE]), (95, &texel)];
    if layers == 0 && (samples != 0 || dimension == 0) {
        body.push((query, size));
        body.push((111, &[FLOAT, 103, 102]));
        body.push((142, &[VEC4, 104, 101, 103]));
    } else {
        body.push((83, &[VEC4, 104, 101]));
    }
    body.push((62, &[OUTPUT, 104]));
    let code = module(Stage::Fragment, None, names, &constants, &body);
    let program = link_spirv_general(&vertex(None), "main", &code, "main")?;
    let source = &program.fragment_glsl;
    let call = source.lines().find_map(|l| {
        let (_, call) = l.split_once(" = ")?;
        call.starts_with("texel").then_some(call)
    });
    let call = call.unwrap_or_else(|| panic!("no fetch:\n{source}"));
    let (_, rest) = call.split_once(", ").unwrap();
    let call = rest.trim_end_matches(';').to_owned();
    Ok((program, call))
}

#[test]
fn a_shader_can_read_single_samples_and_rows() {
    use SamplerKind::{Tex2D, Tex2DArray, Tex2DMS, Tex2DMSArray};
    for (image, at, operands, kind, expected) in [
        (
            [1, 0, 0],
            &[30, 31][..],
            &[2, 32][..],
            Tex2D,
            "ivec2(5, 7), 3)",
        ),
        (
            [1, 0, 1],
            &[30, 31],
            &[0x40, 32],
            Tex2DMS,
            "ivec2(5, 7), 3)",
        ),
        (
            [1, 1, 1],
            &[30, 31, 32],
            &[0x40, 32],
            Tex2DMSArray,
            "ivec3(5, 7, 3), 3)",
        ),
        ([0, 0, 0], &[30], &[2, 32], Tex2D, "ivec2(5, 0), 3)"),
        (
            [0, 0, 0],
            &[30],
            &[10, 32, 31],
            Tex2D,
            "ivec2(5, 0), 3, ivec2(7, 0))",
        ),
        (
            [0, 1, 0],
            &[30, 31],
            &[2, 32],
            Tex2DArray,
            "ivec3((ivec2(5, 7)).x, 0, (ivec2(5, 7)).y), 3)",
        ),
    ] {
        let (program, call) = fetch(image, at, operands).unwrap();
        assert_eq!(call, expected, "{image:?}");
        let [sampler] = &program.samplers[..] else {
            panic!("{:?}", program.samplers);
        };
        assert_eq!((sampler.kind, sampler.has_sampler), (kind, false));
        // All images with several samples have four.
        let asks = [image[1], image[2]] == [0, 0] && image[0] == 0;
        assert_eq!(program.texture_sizes.len(), usize::from(asks));
    }
    for (image, at, operands) in [
        // The sample is missing, or there is a level or an offset.
        ([1, 0, 1], &[30, 31][..], &[][..]),
        ([1, 0, 1], &[30, 31], &[2, 32]),
        ([1, 0, 1], &[30, 31], &[0x48, 31, 32]),
        ([1, 0, 0], &[30, 31], &[0x40, 32]),
    ] {
        assert!(
            fetch(image, at, operands).is_err(),
            "{image:?} {operands:?}"
        );
    }
}
