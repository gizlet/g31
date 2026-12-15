//! Template identity, independent upload bytes, and an offline CPU timing
//! comparison. The benchmark contains the only fresh-code selection switch.
use super::*;
use std::{hint::black_box, sync::Barrier};

const STEPS: [Step; 4] = [Step::Payload, Step::Release, Step::Acquire, Step::Observe];

fn fresh(launch: Launch) -> Vec<u8> {
    match launch.program {
        Program::Subgroup => subgroup::code(launch.grid),
        Program::Visibility(step, _) => step.code(),
        Program::Ballot(op, _) => op.code(),
        Program::Dot(shape, _) => shape.code(),
    }
}

fn record(grid: Dispatch1D, program: Program) -> Launch {
    Launch {
        grid,
        offset: 12,
        program,
    }
}

#[test]
fn every_grid_and_step_matches_its_independent_encoder() {
    let tables = Templates::new();
    assert_eq!(tables.subgroups.len(), 16);
    for local in 1..=64 {
        for groups in [1, 3, 257, 65535] {
            let grid = Dispatch1D::new(groups, local).unwrap();
            let launch = record(grid, Program::Subgroup);
            let code = tables.get(launch);
            assert!(matches!(code, Cow::Borrowed(_)));
            assert_eq!(code.as_ref(), fresh(launch));
            let expected = tables.subgroups[((local - 1) / 4) as usize].get().unwrap();
            assert!(std::ptr::eq(code.as_ref(), expected.as_ref()));
            for (slot, step) in STEPS.into_iter().enumerate() {
                let launch = record(grid, Program::Visibility(step, [groups, local, !groups]));
                let code = tables.get(launch);
                assert_eq!(code.as_ref(), step.code());
                assert!(std::ptr::eq(
                    code.as_ref(),
                    tables.visibility[slot].get().unwrap().as_ref()
                ));
            }
        }
    }
    assert!(tables.subgroups.iter().all(|s| s.get().is_some()));
    assert!(tables.visibility.iter().all(|s| s.get().is_some()));
}

#[test]
fn first_use_is_shared_across_threads_and_dynamic_literals_never_enter_the_cache() {
    let tables = Templates::new();
    let ready = Barrier::new(8);
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let (tables, ready) = (&tables, &ready);
            scope.spawn(move || {
                let grid = Dispatch1D::new(3 + thread, 1 + thread % 4).unwrap();
                ready.wait();
                for i in 0..64 {
                    for program in [
                        Program::Subgroup,
                        Program::Visibility(STEPS[i % 4], [thread, i as u32, 0]),
                    ] {
                        let launch = record(grid, program);
                        let got = tables.get(launch);
                        assert_eq!(got.as_ref(), fresh(launch));
                        assert_eq!(got.as_ptr(), tables.get(launch).as_ptr());
                    }
                    for operation in [
                        BallotOperation::Ballot {
                            xor: thread * 100 + i as u32,
                        },
                        BallotOperation::Packed {
                            xor: [i as u32, thread, 0, u32::MAX, !thread],
                        },
                    ] {
                        let launch = record(grid, Program::Ballot(operation, [3, 0]));
                        let bytes = tables.get(launch);
                        assert!(matches!(bytes, Cow::Owned(_)));
                        assert_eq!(bytes.as_ref(), fresh(launch));
                    }
                }
            });
        }
    });
    assert_eq!(
        tables
            .subgroups
            .iter()
            .filter(|s| s.get().is_some())
            .count(),
        1
    );
    assert_eq!(
        tables
            .visibility
            .iter()
            .filter(|s| s.get().is_some())
            .count(),
        4
    );
}

#[test]
fn changing_staged_code_or_prefetch_cannot_poison_a_later_job() {
    let (job, code, dst) = (mapping(8), mapping(12), mapping(5));
    let grid = Dispatch1D::new(3, 7).unwrap();
    for program in
        std::iter::once(Program::Subgroup).chain(STEPS.map(|s| Program::Visibility(s, [7, 9, 11])))
    {
        let launch = record(grid, program);
        let image = launch
            .image(job.gpu_va, code.gpu_va, dst.gpu_va + 12)
            .unwrap();
        let mut scratch = [0u8; STAGING_BYTES];
        let staged = launch.stage(&mut scratch);
        assert!(matches!(staged, Cow::Borrowed(_)));
        assert_ne!(staged.as_ptr(), TEMPLATES.get(launch).as_ptr());
        let n = staged.len();
        assert_eq!(staged.as_ref(), fresh(launch));
        for i in [0, n - PREFETCH_PADDING - 1, n - 1] {
            scratch[i] ^= 1;
            assert!(launch.graph(job, code, dst, &scratch[..n], &image).is_err());
            let restored = launch.stage(&mut scratch);
            let (s, c) = launch.graph(job, code, dst, &restored, &image).unwrap();
            assert_eq!(s.check(&c).unwrap().handles(), [5, 8, 12]);
        }
        let mut tiny = [0u8; 1];
        let fallback = launch.stage(&mut tiny);
        assert!(matches!(fallback, Cow::Owned(_)));
        assert_eq!(fallback.as_ref(), fresh(launch));
    }
}

const N: u32 = 4096;
const SAMPLES: usize = 31;

fn thread_ns() -> u64 {
    let mut time = std::mem::MaybeUninit::uninit();
    // SAFETY: clock_gettime initializes the output on success.
    unsafe {
        assert_eq!(
            libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, time.as_mut_ptr()),
            0
        );
        let time = time.assume_init();
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
}

// Exercise the same final image validator, BO graph, and closure traversal
// in both arms. Private GPU allocations, kernel calls and waits are excluded.
fn batch<const CACHED: bool>(visibility: bool) -> u64 {
    let (job, code) = (mapping(7), mapping(11));
    let target = Mapping {
        gpu_va: 0x1000_0000,
        size: 128 << 20,
        ..mapping(2)
    };
    let mut checksum = 0u64;
    for i in 0..N {
        let program = if visibility {
            Program::Visibility(STEPS[(i % 4) as usize], [i, i ^ 0xabcd_1234, !i])
        } else {
            Program::Subgroup
        };
        let launch = black_box(Launch {
            program,
            grid: Dispatch1D::new(1 + (i * 131) % 65535, 1 + (i * 37) % 64).unwrap(),
            offset: u64::from((i & 31) * 4),
        });
        let (base, _) = launch.span(target).unwrap();
        let mut scratch = [0u8; STAGING_BYTES];
        let shader = if CACHED {
            launch.stage(&mut scratch)
        } else {
            Cow::Owned(fresh(launch))
        };
        let image = launch.image(job.gpu_va, code.gpu_va, base).unwrap();
        let actual = black_box(shader.as_ref());
        let (space, chain) = if CACHED {
            launch.graph(job, code, target, actual, black_box(&image))
        } else {
            // Before memoization the check independently regenerated a
            // second shader. Do not use the template table on this path.
            launch.checked_graph(job, code, target, actual, black_box(&image), &fresh(launch))
        }
        .unwrap();
        let checked = space.check(&chain).unwrap();
        black_box(&checked);
        let shape = u64::from_le_bytes(image[32..40].try_into().unwrap());
        let last = actual.len() - PREFETCH_PADDING;
        checksum = checksum.rotate_left(5).wrapping_add(shape)
            ^ u64::from_le_bytes(actual[last - 8..last].try_into().unwrap())
            ^ checked.jc()
            ^ base;
    }
    black_box(checksum)
}

#[test]
#[ignore = "offline graph benchmark; run --release --ignored --exact with G31_RECORDS_ARM=A or B"]
fn graph_profile() {
    let arms: &[usize] = match std::env::var("G31_RECORDS_ARM").as_deref() {
        Ok("A") => &[0],
        Ok("B") => &[1],
        Err(std::env::VarError::NotPresent) => &[0, 1],
        _ => panic!("G31_RECORDS_ARM must be A or B"),
    };
    for (case, visibility) in [("subgroup", false), ("visibility", true)] {
        let mut raw = [[0u64; SAMPLES]; 2];
        let mut checksum = None;
        for round in 0..=SAMPLES {
            for pass in 0..arms.len() {
                let arm = arms[(pass + round) % arms.len()];
                let begin = thread_ns();
                let sum = if arm == 0 {
                    batch::<false>(visibility)
                } else {
                    batch::<true>(visibility)
                };
                let elapsed = thread_ns() - begin;
                assert_eq!(*checksum.get_or_insert(sum), sum);
                if round != 0 {
                    raw[arm][round - 1] = elapsed;
                }
            }
        }
        let sum = checksum.unwrap();
        for &i in arms {
            let arm = ["A", "B"][i];
            let samples = raw[i];
            assert!(samples.iter().all(|&v| v > 0));
            eprintln!(
                r#"{{"case":"{case}","arm":"{arm}","iterations":{N},"raw_ns":{samples:?},"checksum":{sum}}}"#
            );
        }
    }
}
