use super::*;
use AtomicOperation::{Max, Min, SignedMax, SignedMin};

#[test]
fn signed_word_graph_checks_message_and_typed_identity_even_when_unbound() {
    let d = fixture();
    let image = Buffer::retirement_fixture_at(&d, 1);
    let result = Buffer::retirement_fixture_at(&d, 2);
    let args = Buffer::retirement_fixture_at(&d, 3);
    let m = control(&d, 4);
    let h = control(&d, 6);
    let grid = Dispatch1D::new(9, 7).unwrap();
    for (op, other) in [(SignedMin, Min), (SignedMax, Max)] {
        for save in [true, false] {
            let program = |op| {
                ImageWord::Atomic(AtomicProgram {
                    op,
                    step: 0x8000_0001,
                    compare: 0,
                    return_values: save,
                })
            };
            let dst = save.then_some((&result, 64, 252));
            for xy in [[2, 1], [-1, 0], [6, 2]] {
                let bound = xy == [2, 1];
                let launch = |req: &Request<'_>| {
                    layout(&d, program(op), req, Some(view(&image)), xy, dst).unwrap()
                };
                let direct = launch(&Request::Direct(grid));
                let job = direct.direct(m).unwrap();
                let code = direct.code().unwrap();
                assert_eq!(
                    direct.image().unwrap(),
                    bound.then_some(image.gpu_va() + 200)
                );
                let (space, chain) = direct.graph(m, &job, &code, None).unwrap();
                let checked = space.check(&chain).unwrap();
                assert_eq!(checked.handles().contains(&1), bound);
                assert_eq!(checked.handles().contains(&2), save);
                let wrong = program(other).code(bound);
                if bound {
                    assert!(direct.graph(m, &job, &wrong, None).is_err());
                } else {
                    assert_eq!(code, wrong);
                }
                let l = launch(&indirect(&args));
                let Grid::Indirect(plan, _) = l.grid else {
                    unreachable!()
                };
                let p = plan
                    .prepare_word(
                        l.addresses(m, h).unwrap(),
                        l.program,
                        l.image().unwrap(),
                        &code,
                    )
                    .unwrap();
                let pair = || {
                    Some(Pair {
                        helper: h,
                        prepared: &p,
                    })
                };
                let (space, chain) = l.graph(m, p.consumer(), &code, pair()).unwrap();
                space.check(&chain).unwrap();
                assert_eq!(
                    execute(&p, [9, 1, 1]).unwrap(),
                    v7::Completion::Executed(grid)
                );
                assert_eq!(execute(&p, [0, 65535, 1]).unwrap(), v7::Completion::Zero);
                let stale = Launch {
                    program: program(other),
                    ..l
                };
                // With an invalid texel there is no ATOMIC opcode. The
                // prepared program still identifies the requested operation.
                assert!(stale.graph(m, p.consumer(), &wrong, pair()).is_err());
            }
        }
    }
}
