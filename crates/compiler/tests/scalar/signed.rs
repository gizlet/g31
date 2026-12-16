use super::*;

#[test]
fn signed_arithmetic_and_constructors_preserve_all_bits_in_the_gpu_stream() {
    for version in [310, 320] {
        let source = format!(
            "#version {version} es\n
            layout(local_size_x=7)in;
            layout(std430,binding=2) buffer Output{{int value[];}} dst;
            layout(location=11) uniform int bias;
            layout(location=1) uniform uint raw;
            void main(){{
                int i=int(gl_GlobalInvocationID.x);
                int value=(bias-i)*3+int(raw);
                dst.value[i]=value;
            }}"
        );
        let m = glsl::compile_compute(&source).unwrap();
        assert_eq!(m.member_type, I32);
        assert_eq!(m.kernel.stats().output, I32);
        assert_eq!(m.kernel.stats().input_words, 12);
        assert_eq!(
            m.uniforms
                .iter()
                .map(|u| (u.ty, u.location))
                .collect::<Vec<_>>(),
            [(I32, 11), (U32, 1)]
        );
        for (bias, raw) in [
            (-16_777_217i32, (-23i32) as u32),
            (16_777_217, 17),
            (-1, 0xffff_ffff),
        ] {
            let mut words = [0xfeed_f00d; 12];
            words[1] = raw;
            words[11] = bias as u32;
            let job = m.kernel.job_1d(JOB, CODE, OUT, &words, 9, 7).unwrap();
            for i in 0..63u32 {
                assert_eq!(
                    execute(&m.kernel, &job, Some(i)) as i32,
                    (bias - i as i32) * 3 + raw as i32
                );
            }
        }
        for (from, to) in [
            ("int i=int(", "uint i=int("),
            ("int(raw)", "raw"),
            ("bias-i", "bias-gl_GlobalInvocationID.x"),
            ("value[i]", "value[1+i]"),
            ("buffer Output{int", "buffer Output{uint"),
            ("int(raw)", "int(1.0)"),
        ] {
            let bad = source.replace(from, to);
            assert_ne!(bad, source);
            assert!(glsl::compile_compute(&bad).is_err(), "{bad}");
        }
    }
}

#[test]
fn signed_literals_use_a_full_word_and_unsigned_octal_is_not_decimal() {
    for (expr, expected) in [
        ("040", 32),
        ("int(0U)", 0),
        ("-7", -7),
        ("0xfffffff9", -7),
        ("-2147483648", i32::MIN),
        ("2147483648", i32::MIN),
        ("2147483647", i32::MAX),
        ("037777777777", -1),
        ("0XFFFFFFFF", -1),
        ("4294967295", -1),
        ("int(0xffffffffu)", -1),
        ("int(-1u)", -1),
        ("int(uint(-7))", -7),
        ("-(0x7fffffff)-1", i32::MIN),
    ] {
        let body = expr;
        let src = format!(
            "#version 320 es\nlayout(local_size_x=1)in;layout(std430)buffer B{{int v;}};void main(){{v={body};}}"
        );
        let m = glsl::compile_compute(&src).unwrap();
        assert_eq!(m.kernel.stats().output, I32);
        assert_eq!(run(&m.kernel, &[]) as i32, expected, "{expr}");
    }
    for expr in [
        "048",
        "0x",
        "0x100000000",
        "4294967296",
        "-0x100000000",
        "040u",
        "0xffffffffu",
        "1.0",
        "--1",
    ] {
        let src = format!(
            "#version 320 es\nlayout(local_size_x=1)in;layout(std430)buffer B{{int v;}};void main(){{v={expr};}}"
        );
        assert!(glsl::compile_compute(&src).is_err(), "{expr}");
    }
    for (expr, v) in [
        ("040u", 32),
        ("0X80000000U", 1 << 31),
        ("037777777777u", u32::MAX),
        ("-1u", u32::MAX),
        ("uint(-7)", u32::MAX - 6),
    ] {
        let s = ADDITIVE_ES.replace("product + c", &format!("product + {expr}"));
        let m = glsl::compile_compute(&s).unwrap();
        assert_eq!(run(&m.kernel, &[2, 4]), v.wrapping_add(8));
    }
}

#[test]
fn integer_casts_are_typed_but_do_not_cost_an_alu_or_lose_the_final_type() {
    let raw = compile(&[Input(U32, 0)], 0).unwrap();
    for (src, dst, cast) in [(I32, U32, ToUnsigned(0)), (U32, I32, ToSigned(0))] {
        let k = compile(&[Input(src, 0), cast], 1).unwrap();
        assert_eq!(k.stats().output, dst);
        assert_eq!(k.code(), raw.code());
        for v in [0, u32::MAX, 1 << 31, 0xfeff_ffff, 0x0100_0001] {
            assert_eq!(run(&k, &[v]), v);
        }
        assert_eq!(
            compile(&[Input(dst, 0), cast], 1).unwrap_err(),
            Error::TypeMismatch { node: 1 }
        );
        assert_eq!(
            compile(&[Input(F32, 0), cast], 1).unwrap_err(),
            Error::TypeMismatch { node: 1 }
        );
    }
    let folded = compile(
        &[
            Literal(I32, 0xffff_fff9),
            Literal(I32, 3),
            SAdd(0, 1),
            SMul(2, 1),
        ],
        3,
    )
    .unwrap();
    assert_eq!(
        (
            folded.stats().literal_words,
            folded.stats().output,
            run(&folded, &[]) as i32
        ),
        (1, I32, -12)
    );
    for bad in [
        SAdd(0, 1),
        SSub(0, 1),
        SMul(0, 1),
        IAdd(0, 1),
        ISub(0, 1),
        IMul(0, 1),
    ] {
        assert_eq!(
            compile(&[Input(I32, 0), Input(U32, 1), bad], 0).unwrap_err(),
            Error::TypeMismatch { node: 2 }
        );
    }
}
#[test]
fn folded_shift_counts_keep_explicit_integer_conversions_and_reject_invalid_widths() {
    use g31_bifrost::isa::Bitwise::{AShr, Shl, Shr};
    for kind in [Shl, Shr, AShr] {
        for count in [0u32, 1, 31, 32, 256, u32::MAX] {
            let code = compile(
                &[
                    Input(U32, 0),
                    Literal(I32, count),
                    ToUnsigned(1),
                    Bitwise(kind, 0, 2),
                ],
                3,
            );
            if count < 32 {
                let direct = compile(
                    &[Input(U32, 0), Literal(U32, count), Bitwise(kind, 0, 1)],
                    2,
                )
                .unwrap();
                let cast = code.unwrap();
                assert_eq!(cast.code(), direct.code());
                assert_eq!(
                    cast.job(JOB, CODE, OUT, &[7]).unwrap(),
                    direct.job(JOB, CODE, OUT, &[7]).unwrap()
                );
            } else {
                assert_eq!(code.unwrap_err(), Error::InvalidShift { node: 3 });
            }
            assert_eq!(
                compile(
                    &[Input(U32, 0), Literal(I32, count), Bitwise(kind, 0, 1)],
                    2
                )
                .unwrap_err(),
                Error::TypeMismatch { node: 2 }
            );
        }
        assert_eq!(
            compile(
                &[
                    Input(U32, 0),
                    Input(I32, 1),
                    ToUnsigned(1),
                    Bitwise(kind, 0, 2)
                ],
                3
            )
            .unwrap_err(),
            Error::InvalidShift { node: 3 }
        );
    }
}
