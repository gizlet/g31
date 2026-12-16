use super::*;
use g31_bifrost::{
    ballot::Operation::{Ballot, Packed},
    dot::Shape,
    subgroup,
    visibility::Step::*,
};

#[test]
fn guard_private_records_and_reject_a_different_shader_or_parameters() {
    for guarded in [true, false] {
        let a = Addresses {
            sink: if guarded { SINK } else { 0 },
            ..A
        };
        let (job, shader, output) = (a.consumer, a.consumer_code, a.output);
        let check = |plan: Plan, record: Record<'_>, mut data: Job, mut code: Vec<u8>| {
            let p = plan.prepare_record(a, &data, &code, record).unwrap();
            assert!(plan.prepare(a, &data, &code).is_err());
            let refs = p
                .validate(p.helper(), p.consumer(), kernel().unwrap().code())
                .unwrap();
            assert_eq!(refs.sink_bytes, plan.sink_bytes());
            assert_eq!(!refs.sink_refs.is_empty(), guarded);
            for &(off, va) in &refs.sink_refs {
                assert!(off < refs.sink_bytes);
                assert_eq!(va, SINK + off);
            }
            let (h, c) = execute(&p, [7, 1, 1]);
            assert_eq!(
                p.completed(&h, &c),
                if guarded {
                    Ok(Completion::Executed(Dispatch1D::new(2, 7).unwrap()))
                } else {
                    Err(Error::InvalidExtent)
                }
            );
            data[328] ^= 1;
            assert!(plan.prepare_record(a, &data, &code, record).is_err());
            data[328] ^= 1;
            code[0] ^= 1;
            assert!(plan.prepare_record(a, &data, &code, record).is_err());
        };
        let plan = |stride| Plan::new(7, stride, stride * 7 + 5, guarded).unwrap();
        let p = plan(32);
        let (j, code) = match p.guard(a.sink).unwrap() {
            Some(g) => (
                subgroup::robust_job(job, shader, output, g),
                subgroup::robust_code(g).unwrap(),
            ),
            None => (
                subgroup::job(job, shader, p.grid(), output),
                subgroup::code(p.grid()),
            ),
        };
        check(p, Record::Subgroup, j.unwrap(), code);
        for width in [8, 16, 32] {
            for n in 2..=4 {
                let s = Shape::new(width, n).unwrap();
                let data = &[1; 9][..s.push_words()];
                let (j, code) = match p.guard(a.sink).unwrap() {
                    Some(g) => (
                        s.robust_job(job, shader, output, g, data),
                        s.robust_code(g).unwrap(),
                    ),
                    None => (s.job(job, shader, p.grid(), output, data), s.code()),
                };
                check(p, Record::Dot(s, data), j.unwrap(), code);
            }
        }
        for step in [Payload, Release, Acquire, Observe] {
            let p = plan(16);
            let params = [2, 3, 4];
            let (j, code) = match p.guard(a.sink).unwrap() {
                Some(g) => (
                    step.robust_job(job, shader, output, g, params),
                    step.robust_code(g).unwrap(),
                ),
                None => (step.job(job, shader, p.grid(), output, params), step.code()),
            };
            check(p, Record::Visibility(step, params), j.unwrap(), code);
        }
        for op in [
            Ballot { xor: 5 },
            Packed {
                xor: [3, 6, 9, 0, 7],
            },
        ] {
            let p = plan(op.stride());
            let params = [2, 0];
            let (j, code) = match p.guard(a.sink).unwrap() {
                Some(g) => (
                    op.robust_job(job, shader, output, g, params),
                    op.robust_code(g).unwrap(),
                ),
                None => (op.job(job, shader, p.grid(), output, params), op.code()),
            };
            check(p, Record::Ballot(op, params), j.unwrap(), code);
        }
    }
}
