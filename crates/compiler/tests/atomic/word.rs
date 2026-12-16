use super::*;
use g31_bifrost::word::Program as Word;
use g31_compiler::glsl::WordModule;

fn parse(text: &str) -> WordModule<'_> {
    let ComputeStage::Word(m) = compile_compute_stage(text).unwrap() else {
        panic!("expected an image word program")
    };
    *m
}

#[test]
fn staged_image_shaders_address_one_pixel_and_a_separate_old_value_stream() {
    // No grid clipping to the 6x3 image. All 63 updates on the first step
    // contend for one word, and the old value array starts at index zero.
    const IMAGE: u64 = 0x0800_0040;
    let mut texels = std::array::from_fn::<_, 48, _>(|n| 0x7ff1_0000 + n as u32);
    texels[18] = u32::MAX - 28;
    let mut wanted = texels;
    let mut stream = [0xbaad_0000u32; 65];
    let mut counts = [0; 3];
    for (op, groups, step, variant) in [
        (Add, 9, 3, "cs_word"),
        (Add, 3, 13, "cs_word_discard"),
        (Add, 1, 0, "cs_word_query"),
        (Add, 5, 5, "cs_word"),
        (Add, 2, 7, "cs_word"),
        (Add, 1, 1, "cs_word"),
        (Max, 3, 0x8000_0011, "cs_word"),
        (Min, 3, 123, "cs_word"),
        (And, 3, 0x70, "cs_word"),
        (Or, 3, 0x8000_0003, "cs_word"),
        (Xor, 3, 0xaaaa_5555, "cs_word"),
        (Exchange, 3, 123, "cs_word"),
        (CompSwap, 3, 245, "cs_word_cas"),
        (CompSwap, 3, 246, "cs_word_cas"),
        (Add, 1, 0, "cs_word_query"),
        (Add, 1, 0, "cs_word_load"),
    ] {
        let text = shader(320, variant).replace("imageAtomicAdd", &format!("imageAtomic{op:?}"));
        let m = parse(&text);
        assert_eq!(
            (
                m.version,
                m.image.name,
                m.image.binding,
                m.xy.resolve(&[]).unwrap()
            ),
            (320, "img", 3, [2, 1])
        );
        let query = matches!(variant, "cs_word_load" | "cs_word_query");
        let local = if query { 1 } else { 7 };
        assert_eq!(m.local_size, [local, 1, 1]);
        let program = m.resolve(&[0xdead_beef, 0, 0, 0, step]).unwrap();
        if variant == "cs_word_load" {
            assert_eq!(program, Word::Load);
        } else {
            assert_eq!(
                program,
                Word::Atomic(Program {
                    op,
                    step,
                    compare: if op == CompSwap { 123 } else { 0 },
                    return_values: variant != "cs_word_discard"
                })
            );
        }
        if let Some(s) = m.stream {
            assert_eq!(
                (s.binding, s.member, s.block, s.instance),
                (2, "value", "Stream", Some("dst"))
            );
        }
        assert_eq!(
            m.uniforms.len(),
            usize::from(!query && program.return_values())
        );
        let g = Dispatch1D::new(groups, local).unwrap();
        let n = groups * local;
        let [x, y] = m.xy.resolve(&[]).unwrap();
        let address = IMAGE + y as u64 * 64 + x as u64 * 4;
        assert_eq!(address, IMAGE + 4 * 18);
        let out = if program.return_values() { BASE } else { 0 };
        let job = program.job(JOB, CODE, g, out, Some(address)).unwrap();
        let code = program.code(true);
        assert_eq!(decode::dimensions(&job), (groups, local));
        let mut expected = stream;
        for t in 0..n {
            let x = (17 * t) % n;
            let prior = wanted[18];
            wanted[18] = fold(op, prior, step);
            let result = decode::word(&job, &code, x, Some((address, &mut texels[18])));
            if program.return_values() {
                let (addr, word) = result.unwrap();
                assert_eq!(addr, BASE + 4 * u64::from(x));
                stream[((addr - BASE) / 4) as usize + 1] = word;
                expected[x as usize + 1] = prior;
                counts[if query { 2 } else { 0 }] += 1;
            } else {
                assert!(result.is_none());
                counts[1] += 1;
            }
            assert_eq!(texels, wanted);
        }
        assert_eq!(stream, expected);
        let absent = program.job(JOB, CODE, g, out, None).unwrap();
        let code = program.code(false);
        for x in 0..n {
            assert_eq!(
                decode::word(&absent, &code, x, None),
                program
                    .return_values()
                    .then_some((BASE + 4 * u64::from(x), 0))
            );
        }
    }
    assert_eq!(counts, [287, 21, 3]);
    assert_eq!(texels[18], 245);
}

#[test]
fn global_coordinates_cannot_silently_replace_fixed_image_coordinates() {
    let src = shader(320, "cs_word");
    for (from, to) in [
        ("320 es", "310 es"),
        ("uimage2D", "image2D"),
        ("r32ui", "r32i"),
        ("r32ui", "rgba8"),
        ("r32ui", "r32ui,r32ui"),
        ("binding=3", "binding=3,location=4"),
        ("uniform highp uimage2D", "readonly uniform highp uimage2D"),
        ("uniform highp uimage2D", "writeonly uniform highp uimage2D"),
        ("highp uimage2D", "mediump uimage2D"),
        ("highp uimage2D", "uimage2D"),
        ("ivec2(2,1)", "ivec2(gl_GlobalInvocationID.xy)"),
        ("ivec2(2,1)", "ivec2(4294967296,1)"),
        ("ivec2(2,1)", "ivec2(1,2,3)"),
        ("ivec2(2,1)", "ivec2(int(gl_GlobalInvocationID.x),1)"),
        ("img,ivec2", "dst,ivec2"),
        ("step;", "img;"),
        ("step);", "step,step);"),
        ("step);", "1.0);"),
        ("step);", "gl_GlobalInvocationID.x);"),
        ("value[]", "value[32]"),
        ("uint value", "float value"),
        (
            "value[gl_GlobalInvocationID.x]",
            "value[1u+gl_GlobalInvocationID.x]",
        ),
        ("imageAtomicAdd", "imageAtomicCompSwap"),
        ("imageAtomicAdd", "atomicAdd"),
        (
            "void main",
            "layout(r32ui) uniform highp uimage2D other;void main",
        ),
        ("step", "imageAtomicAdd"),
        (";}", ";imageAtomicAdd(img,ivec2(2,1),1u);}"),
    ] {
        let bad = src.replace(from, to);
        assert_ne!(bad, src);
        assert!(compile_compute_stage(&bad).is_err(), "{bad}");
    }
    for key in ["cs_word", "cs_word_discard", "cs_word_load", "cs_word_cas"] {
        let src = shader(320, key);
        for (i, _) in src.char_indices().skip(1) {
            let fragment = src[..i].trim_end();
            if !fragment.ends_with('}') {
                assert!(compile_compute_stage(fragment).is_err());
            }
        }
    }
    let read = shader(310, "cs_word_load");
    assert_eq!(parse(&read).resolve(&[]), Some(Word::Load));
    assert!(compile_compute_stage(&read.replace(".r;", ".g;")).is_err());
    let extension = shader(310, "cs_word").replace(
        "310 es\n",
        "310 es\n#extension GL_OES_shader_image_atomic : require\n",
    );
    assert!(compile_compute_stage(&extension).is_err());
}

#[test]
fn sparse_image_unit_and_counter_inputs_are_distinct_from_the_storage_slot() {
    let text = "#version 320 es
        precision highp uimage2D;
        layout(local_size_x=3)in;
        layout(location=0)uniform uint replacement;
        layout(location=61,binding=7,r32ui) uniform coherent uimage2D plane;
        layout(std430,binding=7)writeonly buffer Words{uint value[];};
        uniform uint compare;
        uniform uint unused;
        void main(){
            uint id=gl_GlobalInvocationID.x;
            uint old=imageAtomicCompSwap(plane,ivec2(-1,2147483647),compare+1u,replacement*2u);
            value[id]=old;
        }";
    let m = parse(text);
    assert_eq!(
        (
            m.image.location,
            m.image.binding,
            m.xy.resolve(&[]).unwrap()
        ),
        (61, 7, [-1, i32::MAX])
    );
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.location))
            .collect::<Vec<_>>(),
        [("replacement", 0), ("compare", 1)]
    );
    assert!(m.resolve(&[3]).is_none());
    assert_eq!(
        m.resolve(&[3, 0xffff_ffff]),
        Some(Word::Atomic(Program {
            op: CompSwap,
            step: 6,
            compare: 0,
            return_values: true
        }))
    );
    let dead = "#version 320 es
        layout(local_size_x=32) in;
        layout(r32ui) uniform highp uimage2D plane;
        void main(){uint old=imageAtomicXor(plane,ivec2(0),15u);}";
    assert_eq!(
        parse(dead).resolve(&[]),
        Some(Word::Atomic(Program {
            op: Xor,
            step: 15,
            compare: 0,
            return_values: false
        }))
    );
}

#[test]
fn integer_coordinates_match_ivec2_conversions_for_both_view_types() {
    for name in ["cs_word", "cs_iword", "cs_iword_load", "cs_word_load"] {
        let src = shader(320, name);
        for (expr, expected) in [
            ("2u,1u", [2, 1]),
            ("0x2,01", [2, 1]),
            ("int(2u),1", [2, 1]),
            ("1+1,1", [2, 1]),
            ("2147483648,1", [i32::MIN, 1]),
            ("0xffffffff,1", [-1, 1]),
            ("-1,1", [-1, 1]),
            ("0xFFFFFFFFU", [-1; 2]),
        ] {
            let text = src.replace("ivec2(2,1)", &format!("ivec2({expr})"));
            assert_ne!(src, text);
            assert_eq!(parse(&text).xy.resolve(&[]), Some(expected), "{text}");
        }
    }
}

#[test]
fn coordinates_and_atomic_operands_share_live_uniform_locations() {
    let src = shader(320, "cs_iword_cas")
        .replace(
            "void main(){",
            "uniform int dead; uniform int x;
             layout(location=61) uniform uint y;
             void main(){int col=x+1;",
        )
        .replace("ivec2(2,1),-7,step", "ivec2(col,y-1u),int(y)-9,step+x");
    let m = parse(&src);
    assert_eq!(m.image.location, 0);
    assert_eq!(
        m.uniforms
            .iter()
            .map(|u| (u.name, u.location))
            .collect::<Vec<_>>(),
        [("step", 4), ("x", 1), ("y", 61)]
    );
    let mut words = [0; 62];
    words[4] = i32::MAX as u32;
    assert!(m.resolve(&words[..61]).is_none());
    for (x, y, xy, replacement, compare) in [
        (1, 2, [2, 1], i32::MIN, -7),
        (-2, 0, [-1, -1], i32::MAX - 2, -9),
    ] {
        words[1] = x as u32;
        words[61] = y;
        assert_eq!(m.xy.resolve(&words), Some(xy));
        assert_eq!(
            m.resolve(&words),
            Some(Word::Atomic(Program {
                op: CompSwap,
                step: replacement as u32,
                compare: compare as u32,
                return_values: true,
            }))
        );
    }
    let read = shader(310, "cs_iword_load")
        .replace("void main", "layout(location=60) uniform int pos;void main")
        .replace("ivec2(2,1)", "ivec2(uint(pos))");
    let load = parse(&read);
    assert_eq!(load.uniforms.len(), 1);
    assert!(load.resolve(&words[..60]).is_none());
    words[60] = (-3i32) as u32;
    assert_eq!(load.xy.resolve(&words), Some([-3, -3]));
    assert_eq!(load.resolve(&words), Some(Word::Load));
}
