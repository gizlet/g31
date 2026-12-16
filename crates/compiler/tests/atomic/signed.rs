//! Decode the staged signed application without using its C arithmetic.
//! Every atomic step is checked at its physical address, with image and
//! buffer counters initialized to the same two's-complement word.
use super::*;
use g31_bifrost::word::Program as Image;
use g31_compiler::Type;

const PIXEL: u64 = 0x0700_0048;

fn resolve(version: u16, image: bool, kind: &str, step: i32) -> Image {
    let name = match (image, kind) {
        (false, "discard") => "cs_signed_discard",
        (false, "query") => "cs_signed_query",
        (false, "CompSwap") => "cs_signed_cas",
        (false, _) => "cs_signed",
        (true, "discard") => "cs_iword_discard",
        (true, "query") => "cs_iword_load",
        (true, "CompSwap") => "cs_iword_cas",
        (true, _) => "cs_iword",
    };
    let mut text = shader(version, name);
    if !matches!(kind, "discard" | "query" | "CompSwap") {
        text = text.replace("Add(", &format!("{kind}("));
    }
    let words = [1, 2, 3, 4, step as u32];
    let m = compile_compute_stage(&text).unwrap();
    let (ty, size, uniforms, program) = match m {
        ComputeStage::Atomic(a) => {
            assert!(!image);
            assert_eq!((a.member, a.indexed, a.binding), ("value", true, 2));
            (
                a.ty,
                a.local_size,
                a.uniforms,
                Image::Atomic(a.kernel.resolve(&words).unwrap()),
            )
        }
        ComputeStage::Word(a) => {
            assert!(image);
            assert_eq!((a.image.binding, a.xy.resolve(&[]).unwrap()), (3, [2, 1]));
            assert_eq!(
                a.stream.as_ref().map(|b| b.binding),
                (kind != "discard").then_some(2)
            );
            let p = a.resolve(&words).unwrap();
            (a.ty, a.local_size, a.uniforms, p)
        }
        _ => panic!("missing atomic memory operation"),
    };
    assert_eq!(ty, Type::I32);
    assert_eq!(size, [if kind == "query" { 1 } else { 7 }, 1, 1]);
    if matches!(kind, "discard" | "query") {
        assert!(uniforms.is_empty());
    } else {
        assert_eq!(uniforms.len(), 1);
        let u = &uniforms[0];
        assert_eq!((u.name, u.location, u.ty), ("step", 4, Type::I32));
    }
    program
}

#[test]
fn c_application_uses_signed_min_max_and_raw_old_values_at_both_addresses() {
    let steps = [
        ("Max", 3, i32::MAX),
        ("Min", 3, i32::MIN),
        ("Add", 3, 3),
        ("discard", 2, -2),
        ("Add", 1, -1),
        ("And", 3, i32::MIN + 15),
        ("Or", 3, 0x4000_0000),
        ("Xor", 3, i32::MAX),
        ("Exchange", 3, -7),
        ("CompSwap", 3, i32::MAX),
        ("CompSwap", 3, i32::MIN),
        ("Add", 0, -3),
        ("Add", 5, -3),
        ("Max", 1, -123),
        ("Min", 1, -16_777_217),
        ("query", 1, 0),
    ];
    for (version, image) in [(310, false), (320, false), (320, true)] {
        let mut raw = i32::MIN as u32;
        let mut expected = i32::MIN;
        let mut counters = [0; 3];
        let mut stream = [0xaaab_0001; 65];
        for (kind, groups, step) in steps {
            let p = resolve(version, image, kind, step);
            if groups == 0 {
                continue;
            }
            let local = if kind == "query" { 1 } else { 7 };
            let g = Dispatch1D::new(groups, local).unwrap();
            let dest = if p.return_values() { BASE } else { 0 };
            let (job, code) = if image {
                (
                    p.job(JOB, CODE, g, dest, Some(PIXEL)).unwrap(),
                    p.code(true),
                )
            } else {
                let Image::Atomic(op) = p else { panic!() };
                (op.job(JOB, CODE, g, BASE).unwrap(), op.code())
            };
            assert_eq!(decode::dimensions(&job), (groups, local));
            let mut want = stream;
            let mut seen = 0u64;
            let n = local * groups;
            for i in 0..n {
                let x = (i * 17) % n;
                let old = expected;
                expected = match kind {
                    "Max" => old.max(step),
                    "Min" => old.min(step),
                    "Add" | "discard" => old.checked_add(step).unwrap(),
                    "And" => old & step,
                    "Or" => old | step,
                    "Xor" => old ^ step,
                    "Exchange" => step,
                    "CompSwap" if old == -7 => step,
                    "CompSwap" | "query" => old,
                    _ => unreachable!(),
                };
                let result = if image {
                    decode::word(&job, &code, x, Some((PIXEL, &mut raw)))
                } else {
                    decode::invoke(&job, &code, x, &mut raw)
                };
                assert_eq!(raw, expected as u32, "{kind} {old} {step}");
                if kind == "discard" {
                    assert_eq!(result, None);
                    counters[1] += 1;
                } else {
                    let (va, bits) = result.unwrap();
                    let offset = x + u32::from(!image);
                    assert_eq!(va, BASE + u64::from(offset) * 4);
                    assert_eq!(bits as i32, old);
                    assert_eq!(seen & (1 << x), 0);
                    seen |= 1 << x;
                    stream[((va - BASE) / 4) as usize] = bits;
                    want[offset as usize] = old as u32;
                    counters[if kind == "query" { 2 } else { 0 }] += 1;
                }
            }
            assert_eq!(stream, want);
        }
        assert_eq!((raw as i32, counters), (-16_777_217, [245, 14, 1]));
    }
}

#[test]
fn signed_uniform_arithmetic_respects_constructor_boundaries_and_cas_order() {
    let src = "#version 320 es
    layout(local_size_x=4)in;
    layout(std430,binding=7)buffer Output{int a[];};
    uniform float inactive;
    layout(location=61)uniform int delta;
    uniform uint raw;
    void main(){
       int old=atomicCompSwap(a[0],-delta+int(raw),int(uint(-1)*2u));
       a[gl_GlobalInvocationID.x+1u]=old;
    }";
    let m = compile(src);
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.ty, u.location))
            .collect::<Vec<_>>(),
        [("delta", Type::I32, 61), ("raw", Type::U32, 0)]
    );
    let mut words = [0; 62];
    words[0] = (-23i32) as u32;
    words[61] = (-16i32) as u32;
    assert!(m.kernel.resolve(&words[..61]).is_none());
    assert_eq!(
        m.kernel.resolve(&words),
        Some(Program {
            op: CompSwap,
            compare: (-7i32) as u32,
            step: (-2i32) as u32,
            return_values: true
        })
    );
    for (item, replacement) in [
        ("int old", "uint old"),
        ("int a", "uint a"),
        ("-delta+int(raw)", "-delta+raw"),
        ("int(raw)", "raw"),
        ("int(uint(-1)*2u)", "uint(-1)"),
        ("int(raw)", "float(raw)"),
        ("int(raw)", "int(gl_GlobalInvocationID.x)"),
        ("int(raw)", "1.0"),
        ("+1u]", "+1]"),
        ("uniform int delta", "uniform uint delta"),
    ] {
        let bad = src.replace(item, replacement);
        assert_ne!(bad, src);
        assert!(compile_compute_stage(&bad).is_err(), "{bad}");
    }
}

#[test]
fn integer_image_type_format_and_result_must_agree() {
    let src = shader(320, "cs_iword");
    for (from, to) in [
        ("320 es", "310 es"),
        ("r32i,", "r32ui,"),
        ("iimage2D", "uimage2D"),
        ("int value", "uint value"),
        ("int step", "uint step"),
        (",step)", ",1u)"),
        ("uniform highp iimage2D", "readonly uniform highp iimage2D"),
        ("uniform highp iimage2D", "uniform mediump iimage2D"),
        ("highp int;", "highp uimage2D;"),
        ("img,ivec2", "step,ivec2"),
    ] {
        let mut bad = src.replace(from, to);
        if from == "highp int;" {
            bad = bad.replace("highp iimage2D", "iimage2D");
        }
        assert_ne!(bad, src);
        assert!(compile_compute_stage(&bad).is_err(), "{bad}");
    }
    let explicit = src
        .replace("highp int;", "highp iimage2D;")
        .replace("uniform highp iimage2D", "uniform iimage2D");
    assert!(compile_compute_stage(&explicit).is_ok());
    for version in [310, 320] {
        let read = shader(version, "cs_iword_load");
        let ComputeStage::Word(m) = compile_compute_stage(&read).unwrap() else {
            panic!()
        };
        assert_eq!((m.ty, m.resolve(&[])), (Type::I32, Some(Image::Load)));
        assert!(compile_compute_stage(&read.replace("int value", "uint value")).is_err());
    }
}

#[test]
fn discarded_signed_updates_and_dead_computations_keep_one_atomic() {
    for version in [310, 320] {
        let src = "#version 310 es
            layout(local_size_x=64)in;
            layout(std430) buffer State { int n; } dst;
            void main(){int ignored=atomicMin(dst.n,-7);}"
            .replace("310", &version.to_string());
        let m = compile(&src);
        assert!(!m.indexed);
        let op = m.kernel.resolve(&[]).unwrap();
        assert_eq!(
            (op.op, op.return_values, op.step),
            (SignedMin, false, (-7i32) as u32)
        );
        let mut value = 3;
        let job = op
            .job(JOB, CODE, Dispatch1D::new(1, 64).unwrap(), BASE)
            .unwrap();
        assert!(decode::invoke(&job, &op.code(), 63, &mut value).is_none());
        assert_eq!(value as i32, -7);
    }
}
#[test]
fn integer_index_constructors_do_not_convert_data_or_relax_alias_checks() {
    let s = shader(320, "cs_signed");
    for idx in [
        "int(gl_GlobalInvocationID.x)+1",
        "1+int(gl_GlobalInvocationID.x)",
        "int(gl_GlobalInvocationID.x+1u)",
        "uint(int(gl_GlobalInvocationID.x))+1u",
    ] {
        let text = s.replace("gl_GlobalInvocationID.x+1u", idx);
        assert!(
            compile(&text)
                .kernel
                .resolve(&[3; 5])
                .unwrap()
                .return_values
        );
    }
    for idx in [
        "int(gl_GlobalInvocationID.x)",
        "int(gl_GlobalInvocationID.x)+2",
        "int(step)+1",
        "1u+int(gl_GlobalInvocationID.x)",
    ] {
        let text = s.replace("gl_GlobalInvocationID.x+1u", idx);
        assert!(compile_compute_stage(&text).is_err(), "{idx}");
    }
    for (literal, bits) in [
        ("040", 32),
        ("0xfffffff9", -7),
        ("int(0xffffffffu)", -1),
        ("-2147483648", i32::MIN),
        ("0X7FFFFFFF", i32::MAX),
    ] {
        let text = s.replace(",step);", &format!(",{literal});"));
        let a = compile(&text);
        assert!(a.uniforms.is_empty());
        assert_eq!(a.kernel.resolve(&[]).unwrap().step, bits as u32);
    }
}

#[test]
fn shared_word_index_must_resolve_to_zero_without_uniforms() {
    for name in ["cs_signed", "cs_atomic"] {
        let src = shader(310, name);
        for index in ["0U", "0x0", "00", "int(0u)", "1-1", "0xffffffffu+1u"] {
            let text = src.replace("value[0]", &format!("value[{index}]"));
            assert_ne!(src, text);
            assert!(compile(&text).indexed);
        }
        for index in [
            "1",
            "-1",
            "0.0",
            "step",
            "step-step",
            "int(gl_GlobalInvocationID.x)",
        ] {
            let text = src.replace("value[0]", &format!("value[{index}]"));
            assert!(compile_compute_stage(&text).is_err(), "{text}");
        }
    }
}
