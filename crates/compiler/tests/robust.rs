//! Check terminal STORE instructions using the compiler's own kernels even
//! when the last application word occupies the final hardware FAU slot.
use g31_bifrost::{
    Dispatch1D,
    isa::{self, Alu},
    robust::Plan,
};
use g31_compiler::{
    Expr::{GlobalInvocationX, IAdd, IMul, Input, Literal},
    Type::U32,
    compile, compile_indexed,
};
use std::collections::BTreeMap;
#[path = "../../bifrost/tests/robust/decode.rs"]
mod decode;
use decode::{run, word};
const JOB: u64 = 0x0400_0000;
const CODE: u64 = 0x0500_0000;
const SINK: u64 = 0x0800_0000;
const END: u64 = 1 << 32;

#[test]
fn scalar_short_bindings_only_reach_private_storage() {
    let k = compile(&[Input(U32, 0), Literal(U32, 7), IMul(0, 1)], 2).unwrap();
    let original = k.code().to_vec();
    let grid = Dispatch1D::new(1, 1).unwrap();
    for range in 1..4 {
        let p = Plan::new(grid, 4, range, SINK).unwrap();
        let bin = k.robust_code(p).unwrap();
        assert_eq!(p.scratch_refs(&bin).unwrap(), [(0, SINK)]);
        let job = k.robust_job(JOB, CODE, END - 4, p, &[19]).unwrap();
        assert_eq!(word(&job, 320), u32::MAX - 3);
        assert_eq!(word(&job, 240), 0x11000);
        let mut mem = BTreeMap::from([(END - 4, 0xdeadbeef)]);
        assert_eq!(run(&bin, &job, 0, Some(&mut mem)), [(6, SINK)]);
        assert_eq!(mem[&SINK], 133);
        assert_eq!(mem[&(END - 4)], 0xdeadbeef);
        assert!(k.robust_job(JOB, CODE, END - 4, p, &[]).is_err());
    }
    let wrong = Plan::new(Dispatch1D::new(2, 1).unwrap(), 4, 1, SINK).unwrap();
    assert!(k.robust_code(wrong).is_err());
    assert!(k.robust_job(JOB, CODE, END - 4, wrong, &[19]).is_err());
    assert_eq!(k.code(), original);
    let legacy = k.job(JOB, CODE, END - 4, &[19]).unwrap();
    assert_eq!(word(&legacy, 240), 0x10000);
}

#[test]
fn last_uniform_remains_available_and_only_whole_words_reach_the_user() {
    let k = compile_indexed(&[Input(U32, 61), GlobalInvocationX, IAdd(0, 1)], 2).unwrap();
    let original = k.code().to_vec();
    assert_eq!(k.stats().input_words, 62);
    let args = std::array::from_fn::<_, 62, _>(|i| 0xffff_ffbb_u32.wrapping_add(i as u32));
    for local in [1, 3, 7, 64] {
        let original_grid = Dispatch1D::new(65535, local).unwrap();
        for range in [
            1u64,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            250,
            255,
            256,
            257,
            262,
            65535 * u64::from(local) * 4 - 1,
        ] {
            let plan = Plan::new(original_grid, 4, range, SINK).unwrap();
            let bin = k.robust_code(plan).unwrap();
            assert_eq!(bin.len(), original.len() + 96);
            let base = END - range.next_multiple_of(4);
            let job = k.robust_job(JOB, CODE, base, plan, &args).unwrap();
            let n = range.div_ceil(4 * u64::from(local)) as u32 * local;
            assert_eq!(plan.grid().dimensions(), (n / local, local));
            assert_eq!(word(&job, 240), 0x101000);
            for (i, input) in args.iter().enumerate() {
                assert_eq!(word(&job, 328 + 4 * i), *input);
            }
            let mut words = BTreeMap::new();
            for x in n.saturating_sub(65)..n {
                let at = if u64::from(x) * 4 + 4 <= range {
                    base + 4 * u64::from(x)
                } else {
                    SINK + u64::from(x % 64) * 4
                };
                assert_eq!(run(&bin, &job, x, Some(&mut words)), [(6, at)]);
                assert_eq!(words[&at], args[61].wrapping_add(x));
            }
            assert_eq!(words.len(), n.min(65) as usize);
            assert_eq!(plan.scratch_refs(&bin).unwrap(), [(0, SINK)]);
            assert!(k.robust_job(JOB, CODE, base, plan, &args[..61]).is_err());
        }
    }
    assert_eq!(k.code(), original);
    let legacy = k.job_1d(JOB, CODE, END - 28, &args, 1, 7).unwrap();
    let mut words = BTreeMap::new();
    assert_eq!(run(&original, &legacy, 6, Some(&mut words)), [(6, END - 4)]);
    assert_eq!(words[&(END - 4)], args[61].wrapping_add(6));
}

#[test]
fn every_possible_staging_register_survives_selection() {
    let grid = Dispatch1D::new(1, 3).unwrap();
    let p = Plan::new(grid, 4, 5, SINK).unwrap();
    for dst in 0..16 {
        let mut bin = isa::alu(dst, Alu::Uniform(0), false).unwrap().to_vec();
        bin.extend(p.scalar_suffix(dst).unwrap());
        bin.extend([0; isa::PREFETCH_PADDING]);
        assert_eq!(p.scratch_refs(&bin).unwrap(), [(0, SINK)]);
        let job = p
            .scalar_job(JOB, CODE, END - 8, bin.len(), &[0x8224_1311])
            .unwrap();
        let mut mem = BTreeMap::new();
        for x in 0..3 {
            run(&bin, &job, x, Some(&mut mem));
        }
        assert_eq!(
            mem,
            BTreeMap::from([
                (END - 8, 0x8224_1311),
                (SINK + 4, 0x8224_1311),
                (SINK + 8, 0x8224_1311)
            ])
        );
    }
}
