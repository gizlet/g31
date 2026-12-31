//! Validate the actual padded chain, including tail jobs, and run its
//! shader bytes with the same independent interpreter as the ISA tests.
use super::*;
#[path = "../../../../bifrost/tests/blit/decode.rs"]
mod decode;

fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        file: 1,
        handle,
        reservation: handle.into(),
        generation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        bda: false,
    }
}

#[test]
fn clipped_word_rows_arrive_and_preserve_guards() {
    let source = mapping(1, 4096);
    let destination = mapping(2, 4096);
    let (job, shader) = (mapping(3, 4096), mapping(4, 4096));
    let runs = Runs::new((source, 132, 384), (destination, 196, 448), [65, 3]).unwrap();
    let mut input = [0xdead_0000; 1024];
    let values = [
        0u32,
        1,
        0x0100_0001,
        0x7fc1_ffff,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xffff_fff9,
        u32::MAX,
    ];
    for (i, value) in input.iter_mut().enumerate() {
        *value = values[i % values.len()];
    }
    let images = runs.encode(job, shader).unwrap();
    assert_eq!(images.len(), 6);
    let code = runs.0[0].work.code();
    let (space, chain) = runs.graph(job, shader, &images, &code).unwrap();
    assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3, 4]);
    let mut output = [0xa55a_3c81u32; 1024];
    let mut want = output;
    let mut visited = [false; 1024];
    for row in 0..3 {
        let (from, to) = (33 + row * 96, 49 + row * 112);
        want[to..to + 65].copy_from_slice(&input[from..from + 65]);
    }
    for image in &images {
        let word = |at| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        let shift = (word(36) >> 10) & 63;
        let n = ((word(32) & ((1 << shift) - 1)) + 1) * ((word(32) >> shift) + 1);
        for lane in 0..n {
            let ptr = u64::from_le_bytes(image[328..336].try_into().unwrap()) + 4 * u64::from(lane);
            let value = input[((ptr - source.gpu_va) / 4) as usize];
            let (from, to, stored) = decode::invoke(image, &code, lane, value);
            assert_eq!(from, ptr);
            let i = ((to - destination.gpu_va) / 4) as usize;
            assert!(!std::mem::replace(&mut visited[i], true));
            output[i] = stored;
        }
    }
    assert_eq!(visited.into_iter().filter(|v| *v).count(), 195);
    assert_eq!(output, want);
}

#[test]
fn stale_constants_wrong_program_and_mixed_rows_fail_validation() {
    let (job, shader) = (mapping(3, 4096), mapping(4, 4096));
    let make = || {
        Runs::new(
            (mapping(1, 4096), 132, 64),
            (mapping(2, 4096), 196, 128),
            [5, 3],
        )
        .unwrap()
    };
    let runs = make();
    let mut jobs = runs.encode(job, shader).unwrap();
    let mut code = runs.0[0].work.code();
    assert!(runs.graph(job, shader, &jobs, &code).is_ok());
    // One row that copies bytes.
    let mut mixed = make();
    mixed.0[1].work = Blit::new(Source::Copy((2 << 24) + 65), (3 << 24) + 129, 20).unwrap();
    assert!(mixed.graph(job, shader, &jobs, &code).is_err());
    assert!(runs.graph(job, shader, &jobs, &code[..255]).is_err());
    for n in 0..code.len() {
        code[n] ^= 1;
        assert!(runs.graph(job, shader, &jobs, &code).is_err());
        code[n] ^= 1;
    }
    for i in 0..jobs.len() {
        for offset in [18, 20, 24, 32, 112, 192, 320, 328, 336] {
            jobs[i][offset] ^= 4;
            let valid = runs
                .graph(job, shader, &jobs, &code)
                .is_ok_and(|(space, c)| space.check(&c).is_ok());
            assert!(!valid);
            jobs[i][offset] ^= 4;
        }
    }
}
