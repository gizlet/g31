//! Jobs of compute shaders from the general compiler, beside the one that a
//! program of its own form has. That one runs on the device.
use g31_bifrost::draw::{self, DISPATCH_JOB_BYTES, Grid, KernelState, STATE_BYTES, Stage};
use g31_bifrost::{Dispatch1D, workgroup::Program};

const JOB: u64 = 0x0400_0000;
const CODE: u64 = 0x0500_0000;
const BASE: u64 = 0x0800_0004;
const SHARED: u64 = 0x0900_0000;

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn job(grid: Grid) -> [u8; DISPATCH_JOB_BYTES] {
    let mut job = [0; DISPATCH_JOB_BYTES];
    let stage = Stage {
        push: JOB + 320,
        renderer: JOB + 192,
        storage: JOB + 256,
        ..Stage::default()
    };
    draw::dispatch_job(&mut job, 1, 0, grid, &stage);
    job
}

#[test]
fn a_job_is_like_that_of_the_program_that_exchanges_words() {
    for (local, groups) in [(7, 37), (64, 1), (1, 65535), (8, 8)] {
        let program = Program::new(local).unwrap();
        let grid = Dispatch1D::new(groups, local).unwrap();
        let storage = program.scratch(grid, 1, 4).unwrap();
        let old = program.job(JOB, CODE, BASE, grid, 0, SHARED, storage);
        let old = old.unwrap();
        let grid = Grid::new([local, 1, 1], [groups, 1, 1]).unwrap();
        let new = job(grid);
        // The header, the grid, and the addresses.
        for at in [16, 20, 24, 28, 32, 36, 40, 112, 116, 120, 124, 176, 180] {
            assert_eq!(word(&new, at), word(&old, at), "{local} {groups} at {at}");
        }
        let state: [u8; STATE_BYTES] = draw::kernel_state(KernelState {
            code: CODE,
            textures: 0,
            push_pairs: word(&old, 240) >> 15,
            wide_registers: false,
            barrier: true,
            numbers: 1 | 1 << 5,
        });
        assert_eq!(state, old[192..256]);
    }
}

#[test]
fn six_numbers_fit_into_the_word_of_a_grid() {
    let sizes = [1, 2, 3, 4, 5, 8, 9, 31, 64, 100, 128];
    let mut next = 1u32;
    let mut any = |of: &[u32]| {
        next = next.wrapping_mul(1_103_515_245).wrapping_add(12345);
        of[(next >> 16) as usize % of.len()]
    };
    let mut refused = 0;
    for _ in 0..5000 {
        let local = [any(&sizes), any(&sizes), any(&sizes[..9])];
        let more = [1, 2, 17, 256, 1000, 40000, 65535];
        let groups = [any(&more), any(&more), any(&more)];
        let numbers: Vec<_> = local.into_iter().chain(groups).collect();
        // Bits for the greatest number of a thread or workgroup.
        let bits: Vec<_> = numbers
            .iter()
            .map(|n| 32 - (n - 1).leading_zeros())
            .collect();
        let Some(grid) = Grid::new(local, groups) else {
            assert!(bits.iter().sum::<u32>() > 32, "{numbers:?}");
            refused += 1;
            continue;
        };
        let job = job(grid);
        let (packed, places) = (u64::from(word(&job, 32)), word(&job, 36));
        let starts = [0, places & 31, places >> 5 & 31, places >> 10 & 63];
        let starts = [&starts[..], &[places >> 16 & 63, places >> 22 & 63]].concat();
        for (i, &n) in numbers.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(32);
            assert!(end - starts[i] >= bits[i], "{numbers:?}");
            let found = packed >> starts[i] & ((1 << (end - starts[i])) - 1);
            assert_eq!(found, u64::from(n - 1), "number {i} of {numbers:?}");
        }
        // The hardware keeps the threads of a workgroup together.
        assert_eq!(places >> 28, starts[3] & 15);
    }
    assert!((100..4900).contains(&refused), "{refused} refused");
}
