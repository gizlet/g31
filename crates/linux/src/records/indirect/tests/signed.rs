use super::*;
use std::collections::BTreeMap;

#[path = "../../../../../bifrost/tests/robust/decode.rs"]
mod guarded;

#[test]
fn signed_i32_indirect_guard_redirects_only_incomplete_words() {
    let src = include_bytes!("../../../../../compiler/tests/shaders/signed-vk.spv");
    for spec in [
        (-7i32) as u32,
        3,
        u32::MAX,
        0x0100_0001,
        0x7f80_0001,
        0x8000_0000,
    ] {
        let module = g31_compiler::spirv::compile_spirv(src, "main", &[(3, spec)]).unwrap();
        assert_eq!(module.kernel.stats().output, g31_compiler::Type::I32);
        for words @ [bias, offset] in [[u32::MAX, 0x7f80_0001], [0x8000_0000, 0x0100_0001]] {
            let (kernel, _) = RobustProgram::Indexed(&module.kernel, &words)
                .kernels(Dispatch1D::new(3, 7).unwrap())
                .unwrap();
            for range in [1, 3, 4, 27, 28, 29, 35, 55, 56, 83, 84, 87] {
                for robust in [false, true] {
                    let plan = Plan::new(7, 4, range, robust).unwrap();
                    let b = public(range);
                    let p = private(plan);
                    let job = build(b, p, plan, kernel).unwrap();
                    let (space, chain) =
                        p.graph(b, plan, Consumer::Standard(kernel), &job).unwrap();
                    let graph = space.check(&chain).unwrap();
                    let sink = p.sink.map_or(0, |s| s.gpu_va);
                    assert_eq!(graph.handles().contains(&7), sink != 0);
                    let [h, c] = run(&job, [0, 1, 1]);
                    assert_eq!(job.completed(&h, &c), Ok(Completion::Zero));
                    assert!(checked(&job, &run(&job, [65536, 1, 1])).is_err());
                    let [h, c] = run(&job, [3, 1, 1]);
                    if !robust && range < 84 {
                        assert!(job.completed(&h, &c).is_err());
                        continue;
                    }
                    let groups = 3.min(range.div_ceil(28) as u32);
                    assert_eq!(
                        job.completed(&h, &c),
                        Ok(Completion::Executed(Dispatch1D::new(groups, 7).unwrap()))
                    );
                    let code = kernel.binary(plan, sink).unwrap();
                    let mut memory = BTreeMap::new();
                    let base = b.dest.gpu_va + b.offset;
                    for x in 0..groups * 7 {
                        let trace = guarded::run(&code, &c, x, Some(&mut memory));
                        let &[(6, address)] = trace.as_slice() else {
                            panic!("unexpected memory trace {trace:?}")
                        };
                        if (u64::from(x) + 1) * 4 <= range {
                            assert_eq!(address, base + 4 * u64::from(x));
                        } else {
                            assert!(
                                sink != 0
                                    && (sink..=sink + plan.sink_bytes() - 4).contains(&address)
                            );
                        }
                        assert_eq!(
                            memory[&address],
                            x.wrapping_sub(bias).wrapping_mul(spec).wrapping_add(offset)
                        );
                    }
                    assert_eq!(
                        memory.range(base..base + range).count() as u64,
                        21.min(range / 4)
                    );
                }
            }
        }
    }
}
