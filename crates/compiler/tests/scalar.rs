//! Independent host interpreter of the emitted single-tuple encoding.
//! Intentionally uses physical word slices rather than the ISA packer's
//! fields, and obtains inputs from the real job's uniform block.
use g31_compiler::{Error, Expr::*, Type::*, *};
#[path = "scalar/compute.rs"]
mod compute;
#[path = "scalar/image_dispatch.rs"]
mod image_dispatch;
#[path = "scalar/indirect.rs"]
mod indirect;
#[path = "scalar/spirv_i32.rs"]
mod spirv_i32;
#[path = "scalar/uniform.rs"]
mod uniform;

const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const OUT: u64 = 0x0412_3450;

fn load(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn run(k: &ScalarKernel, input: &[u32]) -> u32 {
    let b = k.job(JOB, CODE, OUT, input).unwrap();
    execute(k, &b, None)
}

fn execute(k: &ScalarKernel, b: &[u8], global_x: Option<u32>) -> u32 {
    let (address, value) = execute_store(k, b, global_x);
    assert_eq!(address, OUT + 4 * u64::from(global_x.unwrap_or(0)));
    value
}

// Keep the actual decoded STORE address observable for suballocated SSBOs.
fn execute_store(k: &ScalarKernel, b: &[u8], global_x: Option<u32>) -> (u64, u32) {
    assert_eq!(k.indexed(), global_x.is_some());
    let preload = load(b, 240);
    assert_eq!(preload & 0x7fff, u32::from(global_x.is_some()) << 12);
    let count = preload >> 15;
    let uniform = |pair: u32, half: u32| {
        assert!(pair < count);
        load(b, 320 + 8 * (pair as usize) + 4 * (half as usize))
    };
    let mut reg = [None; 64];
    reg[60] = global_x;
    let code = k.code();
    let end = k.stats().clauses * 16;
    assert_eq!(&code[end..], &[0; 112]);
    for (i, clause) in code[..end].as_chunks::<16>().0.iter().enumerate() {
        let [a, b, c, d] = std::array::from_fn(|j| load(clause, j * 4));
        assert_eq!(a & 0xf8, 0x48);
        let fau = (a >> 8) & 255;
        let dst = (a >> 16) & 63;
        let ports = [(a >> 28) | (b & 1) << 4, (b >> 1) & 63, (a >> 22) & 63];
        let ctrl = (b >> 7) & 15;
        let mode = if ctrl == 0 { ports[1] >> 2 } else { ctrl };
        if mode != 3 {
            assert_eq!(ports[2], dst);
        }
        let fma = (b >> 11) | (c & 3) << 21;
        let add = (c >> 2) & 0x1ffff | (a & 7) << 17;
        let read = |selector: u32| match selector & 7 {
            0 => {
                assert!(ctrl != 0 || ports[1] & 2 == 0);
                let high = if ctrl == 0 { (ports[1] & 1) << 5 } else { 0 };
                reg[(ports[0] | high) as usize].unwrap()
            }
            1 => {
                assert!(ctrl != 0 && ports[0] < ports[1]);
                reg[ports[1] as usize].unwrap()
            }
            2 => {
                assert_eq!(mode, 3);
                reg[ports[2] as usize].unwrap()
            }
            3 => 0,
            half @ (4 | 5) => {
                assert!(fau >= 128);
                uniform(fau - 128, half - 4)
            }
            _ => panic!("unexpected forwarding selector"),
        };
        let header = u64::from(d) << 13 | u64::from(c >> 19);
        if i + 1 == k.stats().clauses {
            assert_eq!((fma, add & !63, mode), (0x701963, 0x62c40, 8));
            let addr = u64::from(read(add)) | (u64::from(read(add >> 3)) << 32);
            assert_eq!(header & !(63 << 18), 6 << 35);
            return (addr, reg[(header >> 18 & 63) as usize].unwrap());
        }
        let next_store = i + 2 == k.stats().clauses;
        assert_eq!(
            header,
            if next_store {
                (6 << 40) | (1 << 24) | 0x11800
            } else {
                0x11800
            }
        );
        let value = if fma == 0x701963 {
            assert_eq!(mode, 13);
            let (a, b) = (read(add), read(add >> 3));
            match add & !63 {
                0xbc600 => a.wrapping_add(b),
                0xbd600 => a.wrapping_sub(b),
                _ => panic!("unexpected ADD pipe opcode"),
            }
        } else {
            assert_eq!(add, 0x3d964);
            assert!(matches!(mode, 3 | 9));
            if fma & !7 == 0x701968 {
                read(fma)
            } else {
                let (lhs, rhs) = (read(fma), read(fma >> 3));
                let (x, y) = (f32::from_bits(lhs), f32::from_bits(rhs));
                match fma & !63 {
                    0x73c0c0 => lhs.wrapping_mul(rhs),
                    0x2c0000 => (x + y).to_bits(),
                    0x2c0100 => (x - y).to_bits(),
                    _ => {
                        assert_eq!(fma & !0x401ff, 0);
                        let z = f32::from_bits(read(fma >> 6));
                        x.mul_add(y, if fma & 0x40000 != 0 { -z } else { z })
                            .to_bits()
                    }
                }
            }
        };
        reg[dst as usize] = Some(value);
    }
    panic!("missing terminal store");
}

#[test]
fn actual_probe_image() {
    let k = probe_kernel().unwrap();
    assert_eq!(k.code().len(), 208);
    assert_eq!(
        k.stats(),
        Stats {
            clauses: 6,
            peak_registers: 4,
            input_words: 3,
            literal_words: 0,
            output: U32
        }
    );
    for [a, b, c] in [
        [91u32, 37, 12],
        [0, 0, 0],
        [1, 2, 3],
        [0xffff_ffff, 19, 7],
        [0x55aa, 0xabcd, 0xcdef_7788],
    ] {
        assert_eq!(run(&k, &[a, b, c]), a.wrapping_mul(b).wrapping_add(c));
    }
}

#[test]
fn fold_cse_dce_preserve_dynamic_argument() {
    let src = [
        Input(U32, 0),
        Literal(U32, u32::MAX),
        Literal(U32, 2),
        IAdd(1, 2),
        IAdd(0, 3),
        Input(U32, 0),
        Literal(U32, 1),
        IAdd(5, 6),
        ISub(4, 7),
        IMul(3, 7),
    ];
    let k = compile(&src, 8).unwrap();
    assert_eq!(k.stats().literal_words, 1);
    assert_eq!(k.stats().clauses, 5);
    assert_eq!(run(&k, &[91]), 0);
    assert_eq!(run(&compile(&src, 3).unwrap(), &[]), 1);
    assert_eq!(run(&compile(&src, 9).unwrap(), &[20]), 21);
}

#[test]
fn f32_contraction_is_explicit() {
    let src = [
        Input(F32, 0),
        Input(F32, 1),
        Input(F32, 2),
        FMul(0, 1),
        FAdd(3, 2),
        Fma(0, 1, 2),
        FSub(2, 1),
        Fma(0, 0, 2),
    ];
    let x = 1.0f32 + f32::EPSILON;
    let y = 1.0f32 - f32::EPSILON;
    let z = -1.0f32;
    let args = [x, y, z].map(f32::to_bits);
    assert_ne!(x.mul_add(y, z), x * y + z);
    for (output, expected) in [
        (4, x * y + z),
        (5, x.mul_add(y, z)),
        (6, z - y),
        (7, x.mul_add(x, z)),
    ] {
        assert_eq!(
            run(&compile(&src, output).unwrap(), &args),
            expected.to_bits()
        );
    }
    let mul = compile(&src, 3).unwrap();
    assert_eq!(
        run(&mul, &[(-0.0f32).to_bits(), 1.0f32.to_bits()]),
        (-0.0f32).to_bits()
    );
    assert!(f32::from_bits(run(&mul, &[f32::NAN.to_bits(), 1.0f32.to_bits()])).is_nan());
}

#[test]
fn generated_arithmetic_programs() {
    let mut state = 182734u32;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..128 {
        let arg = random();
        let mut src = vec![Input(U32, 0)];
        let mut value = arg;
        for _ in 0..50 {
            let n = src.len();
            let lit = random();
            src.push(Literal(U32, lit));
            match random() % 4 {
                0 => {
                    src.push(IAdd(n, n - 1));
                    value = lit.wrapping_add(value);
                }
                1 => {
                    src.push(IMul(n - 1, n));
                    value = value.wrapping_mul(lit);
                }
                2 => {
                    src.push(ISub(n, n - 1));
                    value = lit.wrapping_sub(value);
                }
                _ => {
                    src.push(ISub(n - 1, n));
                    value = value.wrapping_sub(lit);
                }
            }
        }
        let k = compile(&src, src.len() - 1).unwrap();
        assert_eq!(run(&k, &[arg]), value);
    }
}

#[test]
fn reject_bad_ir_including_dead_code() {
    assert_eq!(compile(&[], 0).unwrap_err(), Error::BadOutput);
    assert_eq!(
        compile(&[Input(F32, 0); MAX_NODES + 1], 0).unwrap_err(),
        Error::TooManyNodes
    );
    assert_eq!(
        compile(&[Input(U32, 0), IMul(0, 1)], 0).unwrap_err(),
        Error::InvalidReference {
            node: 1,
            reference: 1
        }
    );
    assert_eq!(
        compile(&[Input(U32, 0), FAdd(0, 0)], 1).unwrap_err(),
        Error::TypeMismatch { node: 1 }
    );
    assert_eq!(
        compile(&[Input(F32, 0), Input(U32, 0)], 1).unwrap_err(),
        Error::TypeMismatch { node: 1 }
    );
    assert_eq!(
        compile(&[Input(F32, 62)], 0).unwrap_err(),
        Error::UniformLimit
    );
    assert_eq!(
        compile(&[Input(F32, 61), Literal(F32, 0), FAdd(0, 1)], 2).unwrap_err(),
        Error::UniformLimit
    );
    assert_eq!(
        probe_kernel().unwrap().job(JOB, CODE, OUT, &[1, 2]),
        Err(Error::InputLayout)
    );
}

#[test]
fn pressure_and_long_inputs_fail_or_compile_within_bounds() {
    let mut src: Vec<_> = (0..17).map(|slot| Input(U32, slot)).collect();
    let mut head = 0;
    for i in 1..17 {
        src.push(IAdd(head, i));
        head = src.len() - 1;
    }
    assert_eq!(
        compile(&src, head).unwrap_err(),
        Error::RegisterPressure { node: 16 }
    );
    let mut src = vec![Input(U32, 0)];
    for i in 1..MAX_NODES {
        src.push(IAdd(i - 1, 0));
    }
    assert_eq!(
        run(&compile(&src, MAX_NODES - 1).unwrap(), &[3]),
        (MAX_NODES * 3) as u32
    );
}

const MAD: &[u8] = include_bytes!("shaders/mad.spv");
const FUSED: &[u8] = include_bytes!("shaders/fused.spv");

#[test]
fn khronos_glslang_modules() {
    use spirv::compile_spirv;
    for (specs, bias) in [(&[][..], 7), (&[(3, 0)][..], 0), (&[(3, 19001)][..], 19001)] {
        let module = compile_spirv(MAD, "main", specs).unwrap();
        assert_eq!((module.set, module.binding, module.push_bytes), (0, 0, 12));
        let observed = run(&module.kernel, &[91, 37, 12]);
        assert_eq!(observed, (91u32 * 37 + 12).wrapping_sub(bias));
    }
    let module = compile_spirv(FUSED, "main", &[]).unwrap();
    assert_eq!((module.set, module.binding, module.push_bytes), (0, 0, 12));
    let values = [1.0f32 + f32::EPSILON, 1.0f32 - f32::EPSILON, -1.0];
    assert_eq!(
        run(&module.kernel, &values.map(f32::to_bits)),
        values[0].mul_add(values[1], values[2]).to_bits()
    );
}

fn patch(original: &[u8], opcode: u16, nth: usize, at: usize, new: u32) -> Vec<u8> {
    let mut b = original.to_vec();
    let mut pc = 20;
    let mut seen = 0;
    while pc < b.len() {
        let first = load(&b, pc);
        if first as u16 == opcode {
            if nth == seen {
                let start = pc + 4 * at;
                b[start..start + 4].copy_from_slice(&new.to_le_bytes());
                return b;
            }
            seen += 1;
        }
        pc += (first >> 16) as usize * 4;
    }
    panic!("instruction missing")
}

#[test]
fn malformed_spirv_is_not_executable() {
    use spirv::{FrontendError, compile_spirv};
    for (op, nth, at, new) in [
        (17, 0, 0, 0),
        (17, 0, 0, u32::MAX),
        (17, 0, 1, 2), // length and capability
        (14, 0, 1, 1),
        (14, 0, 2, 3), // addressing and memory model
        (15, 0, 1, 4),
        (15, 0, 2, 0),
        (16, 0, 3, 2), // entry and local size
        (71, 0, 2, 0),
        (71, 2, 2, 700),
        (72, 2, 4, 12), // block layout
        (21, 0, 2, 64),
        (21, 1, 1, 6),
        (30, 0, 2, 99), // type size, duplicate ID, reference
        (65, 0, 4, 9),
        (61, 0, 3, 29),
        (132, 0, 4, u32::MAX), // invalid load and failed dominance
        (65, 0, 4, 26),
        (62, 0, 1, 16),
        (62, 0, 2, 1), // dynamic struct index and output
        (54, 0, 1, 6),
        (56, 0, 0, 0x0001_00fd),
    ] {
        let modified = patch(MAD, op, nth, at, new);
        assert!(
            compile_spirv(&modified, "main", &[]).is_err(),
            "op {op}, at {at}"
        );
    }
    assert!(compile_spirv(&patch(FUSED, 15, 0, 6, 9), "main", &[]).is_err());
    assert!(compile_spirv(&patch(FUSED, 12, 0, 4, 51), "main", &[]).is_err());
    assert!(compile_spirv(MAD, "other", &[]).is_err());
    assert_eq!(
        compile_spirv(MAD, "main", &[(3, 1), (3, 2)]).unwrap_err(),
        FrontendError::Specialization
    );
    assert_eq!(
        compile_spirv(MAD, "main", &[(4, 1)]).unwrap_err(),
        FrontendError::Specialization
    );
    for (i, w) in [(0, 0u32), (1, 0x0001_0700), (3, 0xffff_ffff), (4, 1)] {
        let mut bad = MAD.to_vec();
        bad[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        assert!(compile_spirv(&bad, "main", &[]).is_err());
    }
}

#[test]
fn every_spirv_truncation_and_extreme_word_is_bounded() {
    for source in [MAD, FUSED] {
        for end in 0..source.len() {
            assert!(spirv::compile_spirv(&source[..end], "main", &[]).is_err());
        }
        for offset in (0..source.len()).step_by(4) {
            let mut mutated = source.to_vec();
            mutated[offset..offset + 4].fill(255);
            // Some fields, e.g. generator ID or a u32 literal, can be
            // legally changed. The parser must not panic or run unbounded.
            let _ = spirv::compile_spirv(&mutated, "main", &[]);
        }
    }
}

const ADDITIVE_ES: &str = include_str!("shaders/additive-es.comp");
const FUSED_ES: &str = include_str!("shaders/fused-es.comp");

#[test]
fn es_compute_reflection_and_wire_result() {
    use glsl::compile_compute;
    let additive = compile_compute(ADDITIVE_ES).unwrap();
    assert_eq!(
        (
            additive.version,
            additive.block,
            additive.member,
            additive.binding
        ),
        (310, "Result", "word", 0)
    );
    assert_eq!(additive.uniforms.len(), 3);
    assert_eq!(
        additive.uniforms[2],
        glsl::Uniform {
            name: "c",
            location: 2,
            ty: U32
        }
    );
    assert_eq!(run(&additive.kernel, &[91, 37, 12]), 3379);
    assert_eq!(additive.kernel.code(), probe_kernel().unwrap().code());
    let es = compile_compute(FUSED_ES).unwrap();
    let vk = spirv::compile_spirv(FUSED, "main", &[]).unwrap();
    assert_eq!(
        (es.version, es.block, es.member, es.binding),
        (320, "Output", "value", 1)
    );
    assert_eq!(es.kernel.code(), vk.kernel.code());
    assert_eq!(
        run(&es.kernel, &[1.5f32, -2.0, 4.0].map(f32::to_bits)),
        1.0f32.to_bits()
    );
}

#[test]
fn es_literals_precedence_comments_and_rounding() {
    let expression = |source: &str| {
        let s = ADDITIVE_ES.replace("product + c", source);
        let program = glsl::compile_compute(&s).unwrap();
        run(&program.kernel, &[11, 3, 2])
    };
    assert_eq!(expression("a - b - c"), 6);
    assert_eq!(expression("a - b * c + 15u"), 20);
    assert_eq!(expression("(a - b) * /* comment */ c + 15u"), 31);
    assert_eq!(expression("product // next\n + c - 40u"), u32::MAX - 4);
    let negative = FUSED_ES.replace("fma(x, y, z)", "x * -0.0");
    assert_eq!(
        run(
            &glsl::compile_compute(&negative).unwrap().kernel,
            &[1f32.to_bits()]
        ),
        (-0.0f32).to_bits()
    );
}

#[test]
fn es_rejects_invalid_layout_precision_and_syntax() {
    use glsl::compile_compute;
    for (before, after, line) in [
        ("310", "300", 1),
        ("local_size_y = 1", "local_size_y = 4", 2),
        ("uniform highp", "uniform mediump", 3),
        ("location = 1", "location = 0", 4),
        ("binding = 0", "binding = 0, packed", 6),
        ("highp uint word", "highp float word", 11),
        ("a * b", "a * mystery", 10),
        ("product + c", "product + 1.5", 11),
        ("product + c", "product + 048u", 11),
        ("product + c", "product + 4294967296u", 11),
        ("product + c", "product + /*", 11),
        ("result.word", "result.other", 11),
        ("product + c", "product ++ c", 11),
        ("product + c", "product + c; result.word = 0u", 11),
    ] {
        let err = compile_compute(&ADDITIVE_ES.replace(before, after)).unwrap_err();
        assert_eq!(err.line, line, "{before} -> {after}: {err}");
    }
    assert!(compile_compute(&FUSED_ES.replace("320", "310")).is_err());
    for input in [ADDITIVE_ES, FUSED_ES] {
        for (i, _) in input.trim_end().char_indices() {
            assert!(compile_compute(&input[..i]).is_err());
        }
    }
    let deep = format!("{}c{}", "(".repeat(65), ")".repeat(65));
    assert!(compile_compute(&ADDITIVE_ES.replace("product + c", &deep)).is_err());
    assert!(compile_compute(&" ".repeat(128 * 1024 + 1)).is_err());
}

#[path = "scalar/signed.rs"]
mod signed;

#[path = "scalar/spirv_atomic.rs"]
mod spirv_atomic;
