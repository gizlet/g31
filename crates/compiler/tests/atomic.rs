//! Check the exact application shaders and the actual v7 atomic messages.
//! Host order here represents a possible serialization, not an ordering
//! guarantee between shader invocations.
use g31_bifrost::{
    Dispatch1D,
    atomic::{
        Operation::{self, *},
        Program,
    },
};
use g31_compiler::glsl::{AtomicModule, ComputeStage, compile_compute_stage};
#[path = "../../bifrost/tests/atomic/decode.rs"]
mod decode;

const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const BASE: u64 = 0x0400_0040;

fn shader(version: u16, name: &str) -> String {
    let text = include_str!("../../egl/tests/compute.c")
        .split_once(&format!("static const char {name}[] ="))
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0;
    let mut out = format!("#version {version} es\n");
    for s in text.split('"').skip(1).step_by(2) {
        out.push_str(&s.replace("\\n", "\n"));
    }
    out
}
fn compile(src: &str) -> AtomicModule<'_> {
    let ComputeStage::Atomic(m) = compile_compute_stage(src).unwrap() else {
        panic!("atomic was lost");
    };
    *m
}
fn fold(op: Operation, a: u32, v: u32) -> u32 {
    match op {
        Add => a.wrapping_add(v),
        Max => a.max(v),
        Min => a.min(v),
        SignedMin => (a as i32).min(v as i32) as u32,
        SignedMax => (a as i32).max(v as i32) as u32,
        And => a & v,
        Or => a | v,
        Xor => a ^ v,
        Exchange => v,
        CompSwap => {
            if a == 123 {
                v
            } else {
                a
            }
        }
    }
}
#[test]
fn packaged_counter_chain_returns_exactly_one_old_value_per_writer() {
    for version in [310, 320] {
        let mut word = u32::MAX - 28;
        let mut expected = word;
        let mut outputs = [0xbbaa_0123; 63];
        let mut counts = [0, 0];
        for (op, g, v, keep) in [
            (Add, 9, 3, true),
            (Add, 0, 17, true),
            (Add, 3, 13, false),
            (Add, 5, 5, true),
            (Add, 2, 7, true),
            (Add, 1, 1, true),
            (Max, 3, 0x8000_0011, true),
            (Min, 3, 123, true),
            (And, 3, 0x70, true),
            (Or, 3, 0x8000_0003, true),
            (Xor, 3, 0xaaaa_5555, true),
            (Exchange, 3, 123, true),
            (CompSwap, 3, 245, true),
            (CompSwap, 3, 246, true),
        ] {
            let text = if !keep {
                shader(version, "cs_atomic_discard")
            } else if op == CompSwap {
                shader(version, "cs_atomic_cas")
            } else {
                shader(version, "cs_atomic").replace("atomicAdd", &format!("atomic{op:?}"))
            };
            let m = compile(&text);
            assert_eq!(
                (m.version, m.local_size, m.binding, m.indexed),
                (version, [7, 1, 1], 2, true)
            );
            assert_eq!(
                (m.block, m.member, m.instance),
                ("Output", "value", Some("dst"))
            );
            assert_eq!(m.uniforms.len(), usize::from(keep));
            let program = if keep {
                assert_eq!((m.uniforms[0].name, m.uniforms[0].location), ("step", 4));
                assert!(m.kernel.resolve(&[0; 4]).is_none());
                m.kernel
                    .resolve(&[0xaaaa, 0xaaaa, 0xaaaa, 0xaaaa, v])
                    .unwrap()
            } else {
                m.kernel.resolve(&[]).unwrap()
            };
            assert_eq!(
                program,
                Program {
                    op,
                    step: v,
                    compare: if op == CompSwap { 123 } else { 0 },
                    return_values: keep
                }
            );
            if g == 0 {
                continue;
            }
            let grid = Dispatch1D::new(g, 7).unwrap();
            let b = program.job(JOB, CODE, grid, BASE).unwrap();
            assert_eq!(decode::dimensions(&b), (g, 7));
            let code = program.code();
            let old = outputs;
            let mut ideal = Vec::new();
            let mut touched = [false; 63];
            // Interleave groups and reverse the lanes. Verify the multiset
            // and every physical STORE, independent of execution order.
            for x in (0..7)
                .rev()
                .flat_map(|lane| (0..g).map(move |group| group * 7 + lane))
            {
                let prev = expected;
                expected = fold(op, expected, v);
                let result = decode::invoke(&b, &code, x, &mut word);
                assert_eq!(word, expected);
                if keep {
                    let (va, value) = result.unwrap();
                    assert_eq!(va, BASE + 4 + 4 * u64::from(x));
                    let slot = ((va - BASE - 4) / 4) as usize;
                    assert!(!std::mem::replace(&mut touched[slot], true));
                    outputs[slot] = value;
                    ideal.push(prev);
                    counts[0] += 1;
                } else {
                    assert!(result.is_none());
                    counts[1] += 1;
                }
            }
            let n = ideal.len();
            let mut actual = outputs[..n].to_vec();
            actual.sort_unstable();
            ideal.sort_unstable();
            assert_eq!(actual, ideal);
            assert_eq!(outputs[n..], old[n..]);
        }
        assert_eq!((word, counts), (245, [287, 21]));
    }
}

#[test]
fn sparse_inputs_are_resolved_once_and_unused_results_keep_the_side_effect() {
    let base = "#version 320 es
        layout(local_size_x=32)in;
        layout(binding=7,std430) coherent buffer State {highp uint words[];};
        uniform float unused;
        layout(location=61) uniform uint first;
        uniform uint offset;
        void main(){
            uint step=first*2u-1u;
            uint ticket=atomicCompSwap(words[0u],step,offset+first);
            words[1u+gl_GlobalInvocationID.x]=ticket;
        }";
    let mut words = [0u32; 62];
    words[61] = u32::MAX;
    words[0] = 4;
    for (src, keep) in [
        (base.to_owned(), true),
        (
            base.replace("words[1u+gl_GlobalInvocationID.x]=ticket;", ""),
            false,
        ),
    ] {
        let m = compile(&src);
        assert_eq!(
            m.uniforms
                .iter()
                .map(|u| (u.name, u.location))
                .collect::<Vec<_>>(),
            [("first", 61), ("offset", 0)]
        );
        assert!(m.kernel.resolve(&words[..61]).is_none());
        assert_eq!(
            m.kernel.resolve(&words),
            Some(Program {
                op: CompSwap,
                step: 3,
                compare: u32::MAX - 2,
                return_values: keep
            })
        );
    }
    let scalar = "#version 310 es
        layout(local_size_x=64)in;
        layout(std430) buffer State{uint counter;};
        void main(){uint unused=atomicAdd(counter,0u);}";
    let m = compile(scalar);
    assert!(!m.indexed);
    assert_eq!(m.binding, 0);
    let prog = m.kernel.resolve(&[]).unwrap();
    assert!(!prog.return_values);
    let g = Dispatch1D::new(13, 64).unwrap();
    let mut word = 42;
    assert_eq!(prog.output_bytes(g), 4);
    assert_eq!(
        decode::invoke(
            &prog.job(JOB, CODE, g, BASE).unwrap(),
            &prog.code(),
            0,
            &mut word
        ),
        None
    );
    assert_eq!(word, 42);
}

#[test]
fn reject_inexact_mapping_wrong_types_and_multiple_effects() {
    for version in [310, 320] {
        let src = shader(version, "cs_atomic");
        for (from, to) in [
            (" buffer Output", " writeonly buffer Output"),
            (" buffer Output", " readonly buffer Output"),
            ("uint value", "float value"),
            ("highp uint", "highp float"),
            ("highp uint", "mediump uint"),
            ("value[]", "value[8]"),
            ("value[0]", "value[1]"),
            ("value[0]", "value[gl_GlobalInvocationID.x]"),
            ("x+1u", "x"),
            ("x+1u", "x+2u"),
            ("x+1u", "y+1u"),
            ("x+1u", "x+step"),
            ("dst.value[0]", "other.value[0]"),
            ("dst.value[0]", "step"),
            ("dst.value[0]", "dst.missing[0]"),
            ("atomicAdd", "atomicCompSwap"),
            ("atomicAdd", "atomicSub"),
            (",step)", ",step,1u)"),
            (",step)", ",1.0)"),
            (",step)", ",gl_GlobalInvocationID.x)"),
            (";}", ";atomicAdd(dst.value[0],1u);}"),
            ("local_size_x=7", "local_size_x=7,local_size_y=2"),
            ("void main", "uniform uint dst;void main"),
        ] {
            let bad = src.replace(from, to);
            assert_ne!(src, bad);
            assert!(compile_compute_stage(&bad).is_err(), "{bad}");
        }
        for (i, _) in src.char_indices().skip(1) {
            let truncated = src[..i].trim_end();
            if !truncated.ends_with('}') {
                assert!(compile_compute_stage(truncated).is_err());
            }
        }
        let long = src.replace(",step)", &format!(",step{})", "+1u".repeat(40)));
        assert!(compile_compute_stage(&long).is_err());
    }
}
#[test]
fn atomic_builtins_cannot_be_called_through_shadowing_variables() {
    for version in [310, 320] {
        let src = shader(version, "cs_atomic");
        for id in [
            "continue",
            "inout",
            "class",
            "ivec2",
            "uvec3",
            "sampler2D",
            "atomic_uint",
            "atomicAdd",
            "gl_update",
            "pref__x",
        ] {
            let text = src.replace("step", id);
            assert!(compile_compute_stage(&text).is_err(), "{text}");
            if !id.starts_with("gl_") && !id.contains("__") {
                assert!(
                    compile_compute_stage(&src.replace("step", &format!("{id}_value"))).is_ok()
                );
            }
        }
        assert!(compile_compute_stage(&src.replace("value", "atomicAdd")).is_ok());
        assert!(compile_compute_stage(&src.replace("dst", "atomicAdd")).is_err());
    }
}

#[path = "atomic/word.rs"]
mod word;

#[path = "atomic/signed.rs"]
mod signed;
