use super::*;

#[test]
fn count_and_zero_command_are_exact_addresses_and_reads_may_alias() {
    for width in [0, 2, 4] {
        let (mut inputs, mut plan) = bindings(width);
        let p = private();
        let count = View {
            bo: map(8),
            offset: SCRATCH_BYTES - 4,
            bytes: 4,
        };
        let dst = map(9);
        inputs.count = Some(count);
        assert!(inputs.prepare(plan, p).is_err());
        plan.counted = true;
        inputs.validate(dst, 0..4096, plan.attribute).unwrap();
        let image = inputs.prepare(plan, p).unwrap();
        let ptr = |at| u64::from_le_bytes(image.job()[at..at + 8].try_into().unwrap());
        assert_eq!(ptr(480), count.bo.gpu_va + count.offset);
        assert_eq!(ptr(488), p.job.gpu_va + 512);
        let (mut space, chain) = inputs.graph(plan, p, &image).unwrap();
        let checked = space.check(&chain).unwrap();
        assert!(checked.handles().contains(&8));
        assert_eq!(checked.handles().len(), if width == 0 { 7 } else { 8 });
        space.remove(count.bo.bo()).unwrap();
        assert!(space.check(&chain).is_err());
        space
            .insert(Mapping {
                generation: 10,
                ..count.bo
            })
            .unwrap();
        assert!(space.check(&chain).is_err());
        let shifted = Plan {
            draw_index: plan.draw_index + 1,
            ..plan
        };
        assert!(inputs.graph(shifted, p, &image).is_err());
        for alias in [inputs.command, inputs.vertices] {
            inputs.count = Some(View {
                bo: alias.bo,
                offset: 12,
                bytes: 4,
            });
            inputs.validate(dst, 0..4096, plan.attribute).unwrap();
            assert!(inputs.graph(plan, p, &image).is_err());
            let alias_image = inputs.prepare(plan, p).unwrap();
            let (space, chain) = inputs.graph(plan, p, &alias_image).unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.handles().len(), if width == 0 { 6 } else { 7 });
        }
    }
}

#[test]
fn reject_missing_truncated_stale_or_aliased_count_views() {
    let (mut inputs, mut plan) = bindings(4);
    plan.counted = true;
    let p = private();
    assert!(inputs.prepare(plan, p).is_err());
    let bo = map(8);
    let count = View {
        bo,
        offset: 4,
        bytes: 4,
    };
    for bad in [
        View { offset: 2, ..count },
        View {
            offset: u64::MAX - 3,
            ..count
        },
        View {
            offset: bo.size,
            ..count
        },
        View { bytes: 0, ..count },
        View { bytes: 8, ..count },
        View {
            bo: Mapping {
                generation: 0,
                ..bo
            },
            ..count
        },
        View {
            bo: Mapping { file: 9, ..bo },
            ..count
        },
        View {
            bo: Mapping {
                reservation: p.geometry.reservation,
                ..bo
            },
            ..count
        },
        View { bo: p.job, ..count },
        View {
            bo: p.scratch,
            ..count
        },
        View {
            bo: p.geometry,
            ..count
        },
        View {
            bo: p.code,
            ..count
        },
    ] {
        inputs.count = Some(bad);
        assert!(inputs.prepare(plan, p).is_err());
    }
    inputs.count = Some(count);
    inputs.validate(bo, 8..128, plan.attribute).unwrap();
    assert!(inputs.validate(bo, 7..128, plan.attribute).is_err());
}
