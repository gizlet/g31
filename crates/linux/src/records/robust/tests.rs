//! Assemble real guarded shaders and JM descriptors with synthetic addresses.
//! No driver fd is opened and no instruction is executed on the host.
use super::*;
use crate::submit::faults;
use g31_compiler::{Expr::*, Type::U32, compile, compile_indexed};

fn mapping(n: u32) -> Mapping {
    Mapping {
        file: 17,
        handle: n,
        generation: u64::from(n) + 19,
        gpu_va: (64 << 20) + u64::from(n) * 65536,
        size: 8192,
        reservation: n.into(),
        bda: false,
    }
}

fn output(grid: Dispatch1D, range: u64) -> Output {
    let offset = 12;
    // No whole extra word fits, even when the descriptor covers 1..3 bytes.
    let size = offset + range;
    Output {
        grid,
        offset,
        range,
        target: Mapping {
            gpu_va: (1 << 32) - size.next_multiple_of(4),
            size,
            bda: true,
            ..mapping(1)
        },
    }
}

const BALLOT: BallotOperation = BallotOperation::Ballot { xor: 0xfedcba98 };
const PACKED: BallotOperation = BallotOperation::Packed {
    xor: [u32::MAX, 0xff, 0xf003, 0x8000_0000, 0x7fc0_0123],
};

fn check(out: Output, kernel: Kernel<'_>) -> Vec<u64> {
    let [job, code, scratch] = [mapping(2), mapping(3), mapping(5)];
    let plan = out.plan(kernel, scratch).unwrap();
    let stride = kernel.stride().unwrap();
    let shader = kernel.code(plan).unwrap();
    let base = out.base().unwrap();
    let image = kernel.image(job.gpu_va, code.gpu_va, base, plan).unwrap();
    let (space, chain) = out
        .graph(kernel, job, code, scratch, &shader, &image)
        .unwrap();
    let checked = space.check(&chain).unwrap();
    assert_eq!(checked.handles(), [1, 2, 3, 5]);
    assert_eq!(checked.generations(), [20, 21, 22, 24]);
    assert!(checked.verify_handles(17, &[1, 2, 3]).is_err());
    assert_eq!(&image[320..328], &base.to_le_bytes());
    let (_, local) = out.grid.dimensions();
    let live = out.range.div_ceil(stride * u64::from(local)) as u32;
    assert_eq!(plan.grid().dimensions(), (live, local));
    assert_eq!(
        u32::from_le_bytes(image[32..36].try_into().unwrap()),
        (local - 1) | ((live - 1) << local.next_power_of_two().ilog2())
    );
    assert_eq!(plan.scratch_bytes(), 64 * stride);
    let refs = plan.scratch_refs(&shader).unwrap();
    refs.into_iter()
        .map(|(k, va)| {
            assert_eq!(va, scratch.gpu_va + k);
            k
        })
        .collect()
}

#[test]
fn byte_tails_keep_the_live_local_size_and_reference_both_ec0_fields() {
    let indexed = compile_indexed(
        &[GlobalInvocationX, Literal(U32, 0xdead_beef), IAdd(0, 1)],
        2,
    )
    .unwrap();
    let mut programs = vec![
        (RobustProgram::Indexed(&indexed, &[]), 1),
        (RobustProgram::Subgroup, 5),
        (RobustProgram::Ballot(BALLOT, [3, u32::MAX]), 19),
        (RobustProgram::Ballot(PACKED, [1, 0]), 8),
    ];
    let words = [0x8000_ffff; 9];
    for width in [8, 16, 32] {
        for components in 2..=4 {
            let shape = DotShape::new(width, components).unwrap();
            programs.push((RobustProgram::Dot(shape, &words[..shape.push_words()]), 6));
        }
    }
    for (p, fields) in programs {
        for local in [1, 3, 7, 64] {
            let grid = Dispatch1D::new(65535, local).unwrap();
            let (op, None) = p.kernels(grid).unwrap() else {
                panic!()
            };
            let stride = op.stride().unwrap();
            // Every byte before/at/after every field, including row padding
            // and a partial first word at the very end of the VA space.
            for rem in 1..=stride {
                let at = rem & !3;
                let want = if at > 0 && at < 4 * fields {
                    vec![0, at]
                } else {
                    vec![0]
                };
                assert_eq!(check(output(grid, rem), op), want, "{p:?} {rem}");
            }
            for range in [
                u64::from(local) * stride + 3,
                grid.output_bytes() / 4 * stride - 1,
            ] {
                let refs = check(output(grid, range), op);
                assert_eq!(refs[0], 0);
            }
        }
    }
}

#[test]
fn visibility_references_independent_atomic_read_and_write_fields() {
    let grid = Dispatch1D::new(9, 7).unwrap();
    for producer in [true, false] {
        let p = RobustProgram::Visibility(producer, [2, 3, u32::MAX]);
        let (a, Some(b)) = p.kernels(grid).unwrap() else {
            panic!()
        };
        let fields: (&[u64], &[u64]) = if producer {
            (&[0], &[4])
        } else {
            (&[4, 12], &[0, 8])
        };
        for range in 1..=33 {
            let out = output(grid, range);
            assert_eq!(check(out, a), fields.0);
            assert_eq!(check(out, b), fields.1);
        }
    }
}

#[test]
fn short_scalar_and_full_fau_indexed_paths_keep_uniforms_intact() {
    let scalar = compile(&[Input(U32, 0), Literal(U32, 41), IMul(0, 1)], 2).unwrap();
    let indexed = compile_indexed(&[Input(U32, 61), GlobalInvocationX, IAdd(0, 1)], 2).unwrap();
    let words = std::array::from_fn::<_, 62, _>(|i| 0xa000_1000 + i as u32);
    for (kernel, values) in [(&scalar, &words[..1]), (&indexed, &words[..])] {
        assert_eq!(kernel.stats().input_words as usize, values.len());
        let grid = Dispatch1D::new(1, 1).unwrap();
        let program = if kernel.indexed() {
            RobustProgram::Indexed(kernel, values)
        } else {
            RobustProgram::Scalar(kernel, values)
        };
        let (op, _) = program.kernels(grid).unwrap();
        for range in 1..=3 {
            let out = output(grid, range);
            assert_eq!(check(out, op), [0]);
            let plan = out.plan(op, mapping(5)).unwrap();
            let image = op
                .image(
                    mapping(2).gpu_va,
                    mapping(3).gpu_va,
                    out.base().unwrap(),
                    plan,
                )
                .unwrap();
            for (word, &value) in image[328..].as_chunks::<4>().0.iter().zip(values) {
                assert_eq!(*word, value.to_le_bytes());
            }
            if !kernel.indexed() {
                assert_eq!(&image[332..336], &41u32.to_le_bytes());
            }
        }
    }
}

#[test]
fn relocation_byte_damage_stale_or_missing_private_storage_blocks_submission() {
    let grid = Dispatch1D::new(5, 7).unwrap();
    let (op, _) = RobustProgram::Ballot(BALLOT, [3, 0x666])
        .kernels(grid)
        .unwrap();
    let out = output(grid, 1292);
    let [job, code, scratch] = [mapping(2), mapping(3), mapping(4)];
    let plan = out.plan(op, scratch).unwrap();
    let mut shader = op.code(plan).unwrap();
    let mut image = op
        .image(job.gpu_va, code.gpu_va, out.base().unwrap(), plan)
        .unwrap();
    let valid = |out: Output, job, code, scratch, shader: &[u8], image: &[u8; COMPUTE_BYTES]| {
        out.graph(op, job, code, scratch, shader, image)
            .is_ok_and(|(space, chain)| space.check(&chain).is_ok())
    };
    assert!(valid(out, job, code, scratch, &shader, &image));
    for at in 0..shader.len() {
        shader[at] ^= 1;
        assert!(
            !valid(out, job, code, scratch, &shader, &image),
            "code[{at}]"
        );
        shader[at] ^= 1;
    }
    for at in 0..image.len() {
        image[at] ^= 1;
        assert!(
            !valid(out, job, code, scratch, &shader, &image),
            "image[{at}]"
        );
        image[at] ^= 1;
    }
    let (mut space, chain) = out.graph(op, job, code, scratch, &shader, &image).unwrap();
    for m in [job, code, scratch, out.target] {
        space.remove(m.bo()).unwrap();
        assert!(space.check(&chain).is_err());
        let stale = Mapping {
            generation: m.generation + 1,
            ..m
        };
        space.insert(stale).unwrap();
        assert!(space.check(&chain).is_err());
        space.remove(stale.bo()).unwrap();
        space.insert(m).unwrap();
    }
    assert!(space.check(&chain).is_ok());
    for bad in [
        Mapping { file: 9, ..scratch },
        Mapping {
            generation: 0,
            ..scratch
        },
        Mapping {
            bda: true,
            ..scratch
        },
        Mapping {
            size: plan.scratch_bytes() - 1,
            ..scratch
        },
        Mapping {
            handle: job.handle,
            ..scratch
        },
        Mapping {
            reservation: out.target.reservation,
            ..scratch
        },
        mapping(7),
        Mapping {
            gpu_va: code.gpu_va,
            ..scratch
        },
        Mapping {
            gpu_va: 1 << 32,
            ..scratch
        },
    ] {
        assert!(!valid(out, job, code, bad, &shader, &image));
    }
    for bad in [
        Mapping { size: 1024, ..code },
        Mapping {
            size: 1 << 24,
            ..code
        },
        Mapping {
            gpu_va: code.gpu_va + 16,
            ..code
        },
    ] {
        assert!(!valid(out, job, bad, scratch, &shader, &image));
    }
    for bad in [
        Output { offset: 16, ..out },
        Output { range: 0, ..out },
        Output {
            range: out.range - 4,
            ..out
        },
        Output {
            target: Mapping {
                size: out.target.size - 1,
                ..out.target
            },
            ..out
        },
    ] {
        assert!(!valid(bad, job, code, scratch, &shader, &image));
    }
}

#[test]
fn invalid_descriptor_program_or_dependency_fails_before_gem_allocation() {
    let d = faults::fixture();
    let other = faults::fixture();
    let buffer = Buffer::retirement_fixture(&d);
    let scalar = g31_compiler::probe_kernel().unwrap();
    let indexed = compile_indexed(&[GlobalInvocationX], 0).unwrap();
    let shape = DotShape::new(32, 4).unwrap();
    let grid = Dispatch1D::new(3, 7).unwrap();
    let reject = |d: &Device, p, at, n, deps: &[&Fence]| {
        assert_eq!(
            d.dispatch_robust(p, grid, &buffer, at, n, deps)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    };
    for p in [
        RobustProgram::Scalar(&scalar, &[1, 2, 3]),
        RobustProgram::Indexed(&scalar, &[1, 2, 3]),
        RobustProgram::Scalar(&indexed, &[]),
        RobustProgram::Indexed(&indexed, &[1]),
        RobustProgram::Ballot(BALLOT, [4, 0]),
        RobustProgram::Ballot(PACKED, [3, 1]),
        RobustProgram::Dot(shape, &[0; 8]),
    ] {
        reject(&d, p, 0, 1, &[]);
    }
    let foreign = faults::test_fence(&other, crate::Status::Success);
    for p in [
        RobustProgram::Subgroup,
        RobustProgram::Visibility(false, [1, 2, 3]),
        RobustProgram::Indexed(&indexed, &[]),
    ] {
        for (offset, range) in [
            (0, 0),
            (2, 1),
            (4, u64::MAX),
            (u64::MAX - 3, 16),
            (buffer.size(), 1),
            (4, buffer.size()),
        ] {
            reject(&d, p, offset, range, &[]);
        }
        reject(&other, p, 0, 1, &[]);
        reject(&d, p, 0, 1, &[&foreign]);
    }
    buffer.begin_image_write(None).unwrap().complete();
}
