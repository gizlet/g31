use super::*;
use crate::{
    Status,
    submit::faults::{fixture, test_fence},
};
use g31_bifrost::scatter::{Node::*, Store};

fn program() -> Scatter {
    Scatter::new(
        &[Read(3), Push(0), Equal(0, 1), Select(2, 0, 1)],
        &[
            Store {
                word: 0,
                value: 3,
                guard: None,
            },
            Store {
                word: 72,
                value: 0,
                guard: Some(2),
            },
        ],
        4,
        292,
    )
    .unwrap()
}

fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 5,
        handle,
        generation: u64::from(handle) + 100,
        reservation: u64::from(handle) + 500,
        gpu_va: u64::from(handle + 1) << 24,
        size: 4096,
        bda: false,
    }
}

fn buffers() -> PrivateBuffers {
    PrivateBuffers {
        job: mapping(4),
        shader: mapping(3),
        scratch: mapping(2),
    }
}

fn input(program: &Scatter) -> Invocation<'_> {
    Invocation {
        program,
        inputs: &[0x7f80_0001],
        output: Output {
            grid: Dispatch1D::new(1, 1).unwrap(),
            target: mapping(1),
            offset: 20,
            range: 292,
        },
    }
}

fn verify(op: Invocation<'_>, b: PrivateBuffers, job: &Job, code: &[u8]) -> io::Result<()> {
    let (space, chain) = op.graph(b, job, code)?;
    space.check(&chain).map_err(io::Error::other)?;
    Ok(())
}

#[test]
fn sparse_addresses_and_guard_sink_share_one_complete_js1_graph() {
    let p = program();
    let b = buffers();
    let mut op = input(&p);
    for (start, offset, range) in [
        (1 << 25, 20, 292),
        (1 << 25, 4, 295),
        ((1 << 32) - 4096, 4096 - 292, 292),
    ] {
        op.output.target.gpu_va = start;
        op.output.offset = offset;
        op.output.range = range;
        let job = p.encode(op.launch(b).unwrap()).unwrap();
        let (space, chain) = op.graph(b, &job, p.code()).unwrap();
        let proof = space.check(&chain).unwrap();
        assert_eq!(proof.jc(), b.job.gpu_va);
        assert!(!proof.cycle_count());
        assert_eq!(proof.handles(), [1, 2, 3, 4]);
        assert_eq!(proof.generations(), [101, 102, 103, 104]);
        assert_eq!(
            proof.reservations().collect::<Vec<_>>(),
            [501, 502, 503, 504]
        );
        assert_eq!(
            proof.gpu_vas(),
            [start, b.scratch.gpu_va, b.shader.gpu_va, b.job.gpu_va]
        );
        assert_eq!(proof.sizes(), [4096; 4]);
        for missing in 1..=4 {
            let handles = (1..=4).filter(|&i| i != missing).collect::<Vec<_>>();
            assert!(proof.verify_handles(5, &handles).is_err());
        }
        assert_eq!(graph::load(&job, 320), start + offset);
        assert_eq!(graph::load(&job, 328), b.scratch.gpu_va + 64);
        assert_eq!(graph::load(&job, 336), 0x7f80_0001);
        assert_eq!(p.scratch_bytes(), 20);
        assert_eq!(op.allocation().unwrap(), 64 + 20 + 64);
    }
}

#[test]
fn no_stale_command_shader_mapping_or_out_of_range_word_can_be_pinned() {
    let p = program();
    let op = input(&p);
    let b = buffers();
    let mut job = p.encode(op.launch(b).unwrap()).unwrap();
    for i in 0..job.len() {
        job[i] ^= 1;
        assert!(verify(op, b, &job, p.code()).is_err(), "byte={i}");
        job[i] ^= 1;
    }
    let mut changed = p.code().to_vec();
    for i in [0, changed.len() / 2, changed.len() - 1] {
        changed[i] ^= 1;
        assert!(verify(op, b, &job, &changed).is_err());
        changed[i] ^= 1;
    }
    for (offset, range) in [
        (0, 0),
        (0, 291),
        (20, 291),
        (20, 4077),
        (21, 292),
        (u64::MAX, 292),
        (20, u64::MAX),
    ] {
        let mut bad = op;
        bad.output.offset = offset;
        bad.output.range = range;
        assert!(bad.storage().is_err());
    }
    for n in 0..13 {
        let mut control = b;
        let mut invocation = op;
        match n {
            0 => control.job.size = COMPUTE_BYTES as u64 - 1,
            1 => control.scratch.size = u64::from(op.allocation().unwrap()) - 1,
            2 => control.scratch.gpu_va = u64::MAX - 16,
            3 => control.shader.size = 16,
            4 => control.shader.generation = 0,
            5 => control.job.file += 1,
            6 => control.scratch.reservation = op.output.target.reservation,
            7 => control.shader.handle = b.job.handle,
            8 => control.job.bda = true,
            9 => invocation.output.target.gpu_va = b.scratch.gpu_va,
            10 => invocation.output.grid = Dispatch1D::new(1, 2).unwrap(),
            11 => invocation.output.offset += 4,
            12 => invocation.inputs = &[0x7f80_0002],
            _ => unreachable!(),
        }
        assert!(
            verify(invocation, control, &job, p.code()).is_err(),
            "case={n}"
        );
    }
}

#[test]
fn only_a_completed_and_otherwise_untouched_record_with_both_guards_passes() {
    let p = program();
    let expected = p.encode(input(&p).launch(buffers()).unwrap()).unwrap();
    let mut actual = expected;
    assert!(audit(&expected, &actual, &PREFIX, &SUFFIX).is_err());
    actual[0] = 1;
    audit(&expected, &actual, &PREFIX, &SUFFIX).unwrap();
    for i in 0..actual.len() {
        actual[i] ^= 1;
        assert!(audit(&expected, &actual, &PREFIX, &SUFFIX).is_err());
        actual[i] ^= 1;
    }
    for i in 0..GUARD {
        let mut left = PREFIX;
        let mut right = SUFFIX;
        left[i] ^= 1;
        right[i] ^= 1;
        assert!(audit(&expected, &actual, &left, &SUFFIX).is_err());
        assert!(audit(&expected, &actual, &PREFIX, &right).is_err());
    }
    assert!(audit(&expected, &actual, &PREFIX[..63], &SUFFIX).is_err());
}

#[test]
fn bad_bindings_and_unusable_predecessors_stop_before_allocation() {
    let p = program();
    let d = fixture();
    let other = fixture();
    let target = Buffer::batch_fixture(&d, 6, MemoryKind::Data, 4096);
    let foreign = Buffer::batch_fixture(&other, 6, MemoryKind::Data, 4096);
    let code = Buffer::batch_fixture(&d, 7, MemoryKind::Code, 4096);
    let upstream = test_fence(&d, Status::Failed(libc::ECANCELED));
    let wrong = test_fence(&other, Status::Success);
    let run = |dst: &Buffer, words: &[u32], n: u64, deps: &[&Fence]| {
        d.dispatch_scatter(&p, words, dst, 20, n, deps).unwrap_err()
    };
    for e in [
        run(&foreign, &[1], 292, &[]),
        run(&code, &[1], 292, &[]),
        run(&target, &[], 292, &[]),
        run(&target, &[1, 2], 292, &[]),
        run(&target, &[1], 291, &[]),
        run(&target, &[1], 292, &[&wrong]),
    ] {
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(
        run(&target, &[1], 292, &[&upstream]).raw_os_error(),
        Some(libc::ECANCELED)
    );
    assert!(target.image_read().is_ok());
    assert!(!d.is_lost());
}
