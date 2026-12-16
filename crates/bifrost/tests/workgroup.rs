//! G31 shared-memory initialization and peer exchange without a GPU.
use g31_bifrost::{
    Dispatch1D, Error,
    robust::Plan,
    workgroup::{Program, STRIDE},
};
#[path = "workgroup/decode.rs"]
mod decode;
use decode::{pair, run, word};

const JOB: u64 = 0x0400_0000;
const CODE: u64 = 0x0500_0000;
const BASE: u64 = 0x0800_0004;
const WLS: u64 = 0x0900_0000;
const SINK: u64 = 0x0a00_0000;
const END: u64 = 1 << 32;
const BIAS: u32 = 0xffff_ffed;

#[test]
fn four_dirty_slots_are_reused_across_partial_warps_and_noncontiguous_cores() {
    for local in 1..=64 {
        let p = Program::new(local).unwrap();
        let grid = Dispatch1D::new(37, local).unwrap();
        let storage = p.scratch(grid, 0b101, 4).unwrap();
        assert_eq!(storage.grid(), grid);
        assert_eq!(p.local(), local);
        let bytes = if local <= 32 { 128 } else { 256 };
        assert_eq!(storage.sizes(), [0, bytes * 4 * 3]);
        let job = p.job(JOB, CODE, BASE, grid, BIAS, WLS, storage).unwrap();
        let code = p.code();
        let results = run(&code, &job, storage.sizes()[1]);
        assert_eq!(results.len(), 2 * 37 * local as usize);
        for x in 0..37 * local {
            let peer = x / local * local + local - 1 - x % local;
            let address = BASE + 8 * u64::from(x);
            assert_eq!(results[&address], 0);
            assert_eq!(results[&(address + 4)], peer.wrapping_add(BIAS));
        }
    }
}

#[test]
fn job_and_barrier_vectors_match_v7_decode() {
    let grid = Dispatch1D::new(37, 7).unwrap();
    let p = Program::new(7).unwrap();
    let storage = p.scratch(grid, 5, 4).unwrap();
    let job = p.job(JOB, CODE, BASE, grid, BIAS, WLS, storage).unwrap();
    assert_eq!(word(&job, 16), 0x10109);
    assert_eq!(word(&job, 32), 6 | 36 << 3);
    assert_eq!(
        word(&job, 36),
        3 | 3 << 5 | 3 << 10 | 9 << 16 | 9 << 22 | 3 << 28
    );
    assert_eq!(word(&job, 40), 5 << 26);
    assert_eq!(pair(&job, 112), JOB + 320);
    assert_eq!(pair(&job, 120), JOB + 192);
    assert_eq!(pair(&job, 176), JOB + 256);
    assert_eq!(pair(&job, 192), CODE);
    assert_eq!(word(&job, 208), 0x2800);
    assert_eq!(word(&job, 240), 0x11080);
    assert_eq!(word(&job, 256), 0);
    assert_eq!(word(&job, 260), 0x802);
    assert_eq!(pair(&job, 264), 0);
    assert_eq!(pair(&job, 272), WLS);
    assert_eq!(pair(&job, 320), BASE);
    assert_eq!(word(&job, 328), BIAS);
    assert!(job[332..].iter().all(|&v| v == 0));
    let code = p.code();
    assert_eq!(code.len(), 448);
    // STORE.i32.wls, BARRIER slot 7, LOAD.i32.wls, BARRIER slot 7,
    // STORE.i32.wls, BARRIER slot 7, LOAD.i32.wls. The final load
    // drains slot 0 before its value can be stored in the SSBO.
    for (quad, expected) in [
        (7, 0x4181_f878_c000_b283_80cb_1840_1000_004b_u128),
        (8, 0x2a3c_0008_c005_e1d3_80cb_1844_0000_004e),
        (9, 0x4141_f888_c000_3283_80cb_1840_2000_004b),
        (10, 0x323c_0008_c005_e1d3_80cb_1844_0000_004e),
        (11, 0x4181_f8b8_c000_b283_80cb_1840_1000_004b),
        (12, 0x2a3c_0008_c005_e1d3_80cb_1844_0000_004e),
        (13, 0x0140_08c8_c000_3283_80cb_1840_2000_004b),
    ] {
        assert_eq!(code[quad * 16..quad * 16 + 16], expected.to_le_bytes());
    }
}

#[test]
fn short_rows_protect_outputs_without_skipping_the_reversed_peer() {
    assert_eq!(STRIDE, 8);
    for local in [1, 3, 4, 7, 32, 33, 64] {
        let grid = Dispatch1D::new(65535, local).unwrap();
        let p = Program::new(local).unwrap();
        for length in [
            1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 512, 515, 516, 519, 520,
        ] {
            let plan = Plan::new(grid, STRIDE, length, SINK).unwrap();
            let active = plan.grid();
            let storage = p.scratch(active, 5, 4).unwrap();
            let base = END - length.next_multiple_of(4);
            let job = p
                .robust_job(JOB, CODE, base, plan, BIAS, WLS, storage)
                .unwrap();
            let code = p.robust_code(plan).unwrap();
            // No branch or output guard may change who reaches the barriers.
            assert_eq!(code[..224], p.code()[..224]);
            let refs = plan.scratch_refs(&code).unwrap();
            if length % 8 >= 4 {
                assert_eq!(refs, [(0, SINK), (4, SINK + 4)]);
                assert_eq!(code.len(), 640);
            } else {
                assert_eq!(refs, [(0, SINK)]);
                assert_eq!(code.len(), 544);
            }
            let output = run(&code, &job, storage.sizes()[1]);
            let groups = length.div_ceil(u64::from(local) * 8) as u32;
            assert_eq!(active.dimensions(), (groups, local));
            assert_eq!(output.len(), (groups * local * 2) as usize);
            for x in 0..groups * local {
                let peer = x / local * local + local - 1 - x % local;
                for (offset, expected) in [(0, 0), (4, peer.wrapping_add(BIAS))] {
                    let delta = u64::from(x) * 8 + offset;
                    let address = if delta + 4 <= length {
                        base + delta
                    } else {
                        SINK + u64::from(x % 64) * 8 + offset
                    };
                    assert_eq!(output[&address], expected);
                }
            }
        }
    }
}

#[test]
fn layout_uses_the_grid_cap_and_highest_physical_core() {
    let p = Program::new(64).unwrap();
    for (groups, resident, instances) in [
        (1, 17, 1),
        (3, 17, 4),
        (19, 3, 4),
        (37, 9, 16),
        (65535, 512, 512),
    ] {
        let grid = Dispatch1D::new(groups, 64).unwrap();
        let storage = p.scratch(grid, 0b10001, resident).unwrap();
        assert_eq!(storage.sizes(), [0, instances * 256 * 5]);
        let bytes = u64::from(storage.sizes()[1]);
        let top = (END - bytes) & !4095;
        let job = p.job(JOB, CODE, BASE, grid, 0, top, storage).unwrap();
        assert_eq!(word(&job, 260), 0x900 | instances.ilog2());
        assert_eq!(pair(&job, 272), top);
        assert!(
            p.job(JOB, CODE, BASE, grid, 0, top + 4096, storage)
                .is_err()
        );
    }
}

#[test]
fn no_incompatible_grid_short_va_or_alias_is_accepted() {
    for bad in [0, 65, u32::MAX] {
        assert_eq!(Program::new(bad), Err(Error::InvalidExtent));
    }
    let p = Program::new(7).unwrap();
    let g = Dispatch1D::new(37, 7).unwrap();
    let other = Dispatch1D::new(37, 8).unwrap();
    let different = Dispatch1D::new(36, 7).unwrap();
    let storage = p.scratch(g, 5, 4).unwrap();
    for (mask, resident) in [(0, 1), (1, 0), (5, u32::MAX)] {
        assert_eq!(p.scratch(g, mask, resident), Err(Error::InvalidScratch));
    }
    assert_eq!(p.scratch(other, 5, 4), Err(Error::InvalidExtent));
    for grid in [other, different] {
        assert!(p.job(JOB, CODE, BASE, grid, 0, WLS, storage).is_err());
    }
    for bad in [0, WLS + 4, END, u64::MAX - 4095, JOB, CODE, BASE - 4] {
        assert!(p.job(JOB, CODE, BASE, g, 0, bad, storage).is_err());
    }
    let last = END - 37 * 7 * 8;
    assert!(p.job(JOB, CODE - 448, last, g, 0, WLS, storage).is_ok());
    assert_eq!(
        p.job(JOB, CODE - 432, last, g, 0, WLS, storage),
        Err(Error::InvalidAddress)
    );
    assert_eq!(
        p.job(JOB, CODE, last + 4, g, 0, WLS, storage),
        Err(Error::InvalidAddress)
    );
    assert_eq!(
        p.job(JOB, CODE, BASE + 2, g, 0, WLS, storage),
        Err(Error::Misaligned)
    );
    let wrong_stride = Plan::new(g, 16, 12, SINK).unwrap();
    let wrong_local = Plan::new(other, 8, 12, SINK).unwrap();
    assert!(p.robust_code(wrong_stride).is_err());
    assert!(p.robust_code(wrong_local).is_err());
    let plan = Plan::new(g, 8, 12, SINK).unwrap();
    let short = p.scratch(plan.grid(), 5, 4).unwrap();
    assert_eq!(
        p.robust_job(JOB, CODE, BASE, plan, 0, WLS, storage),
        Err(Error::InvalidScratch)
    );
    assert_eq!(
        p.robust_job(JOB, CODE, BASE, plan, 0, SINK, short),
        Err(Error::Overlap)
    );
    assert_eq!(
        p.robust_job(JOB, CODE, WLS - 4, plan, 0, WLS, short),
        Err(Error::Overlap)
    );
    assert!(
        p.robust_job(JOB, CODE - 640, BASE, plan, 0, WLS, short)
            .is_ok()
    );
    assert_eq!(
        p.robust_job(JOB, CODE - 624, BASE, plan, 0, WLS, short),
        Err(Error::InvalidAddress)
    );
    let mut code = p.robust_code(plan).unwrap();
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(plan.scratch_refs(&code).is_err(), "corruption at byte {i}");
        code[i] ^= 1;
    }
}
