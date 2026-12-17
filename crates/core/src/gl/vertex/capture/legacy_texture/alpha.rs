use super::*;
use crate::gl::legacy::alpha::TEST;
#[allow(dead_code)]
mod clauses {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../compiler/tests/graphics/clauses.rs"
    ));
}
type Alpha = extern "C" fn(u32, f32);
fn compare(mode: u32, alpha: f32, r: f32) -> bool {
    let (a, b) = (alpha.clamp(0., 1.), r.clamp(0., 1.));
    match mode {
        0x200 => false,
        0x201 => a < b,
        0x202 => a == b,
        0x203 => a <= b,
        0x204 => a > b,
        0x205 => a != b,
        0x206 => a >= b,
        0x207 => true,
        _ => unreachable!(),
    }
}
fn test(p: &Recorded, textured: bool, alpha: f32) -> bool {
    let program = &p.program;
    let words = program.push(Stage::Fragment, [64, 64], &p.values).unwrap();
    let color = [0.25, 0.5, 1., alpha];
    let coords = [0.5, 0.25, 0., 1.];
    let mut blends = 0;
    let (out, coverage) = clauses::model_sample(
        &program.code()[program.fragment_entry()..],
        &words,
        if textured {
            [coords, color]
        } else {
            [color, coords]
        },
        |slot, _| {
            assert_eq!(slot, 0);
            blends += 1;
        },
        |_, _| [1., 1., 1., 0.5],
    );
    assert_eq!(blends, usize::from(coverage.is_some()));
    if let Some(v) = out[0] {
        assert_eq!(v[..3], color[..3]);
        assert!(v[3].is_nan() || v[3] == if textured { alpha * 0.5 } else { alpha });
    }
    coverage.is_some()
}
#[test]
fn every_fixed_alpha_comparison_uses_the_fragment_value_before_atest() {
    let _ctx = context();
    let set = gl!(c"glAlphaFunc", Alpha);
    gl!(c"glEnable", Set)(TEST);
    let mut results = 0;
    for textured in [false, true] {
        if !textured {
            gl!(c"glDisable", Set)(0xde1);
        } else {
            gl!(c"glEnable", Set)(0xde1);
        }
        for mode in 0x200..=0x207 {
            for r in [-2., 0., 0.1, 0.5, 1., 2., f32::NAN] {
                set(mode, r);
                quads(1., 1., 1);
                assert_eq!(error(), 0, "{mode} {r}");
                assert!(current(|c| {
                    let packet = &c.inputs.pending[0];
                    let values = [
                        f32::NEG_INFINITY,
                        -1.,
                        -0.,
                        0.,
                        0.1f32.next_down(),
                        0.1,
                        0.1f32.next_up(),
                        0.5f32.next_down(),
                        0.5,
                        0.5f32.next_up(),
                        1.,
                        2.,
                        f32::INFINITY,
                        f32::NAN,
                    ];
                    for x in values {
                        let a = if textured { x * 2. } else { x };
                        assert_eq!(
                            test(&packet.state, textured, a),
                            compare(mode, x, r),
                            "mode={mode} r={r} a={x} tex={textured}"
                        );
                        results += 1;
                    }
                    c.inputs.discard_packets();
                    Ok(true)
                }));
            }
        }
    }
    assert_eq!(results, 1568);
}
#[test]
fn display_list_freezes_reference_and_selection_only_at_execution() {
    let _ctx = context();
    let set = gl!(c"glAlphaFunc", Alpha);
    let en = gl!(c"glEnable", Set);
    let compile = gl!(c"glNewList", Pair);
    let end = gl!(c"glEndList", End);
    let call = gl!(c"glCallList", Set);
    compile(1, 0x1300);
    quads(1., 1., 2);
    end();
    compile(2, 0x1300);
    en(TEST);
    set(0x204, 0.1);
    call(1);
    end();
    assert_eq!(gl!(c"glIsEnabled", extern "C" fn(u32) -> u8)(TEST), 0);
    assert!(!current(|c| Ok(!c.inputs.pending.is_empty())));
    call(2);
    set(0x204, 0.75);
    call(1);
    compile(3, 0x1301);
    gl!(c"glDisable", Set)(TEST);
    call(1);
    end();
    assert_eq!(error(), 0);
    assert!(current(|c| {
        assert_eq!(c.inputs.pending.len(), 3);
        let (a, b, z) = (
            &c.inputs.pending[0],
            &c.inputs.pending[1],
            &c.inputs.pending[2],
        );
        assert_eq!(a.vertices.len(), 4);
        assert!(Arc::ptr_eq(&a.state.program, &b.state.program));
        assert!(!z.state.program.may_discard());
        assert!(test(&a.state, true, 1.));
        assert!(!test(&b.state, true, 1.));
        assert!(test(&z.state, true, 1.));
        Ok(true)
    }));
}
