//! Fragment jobs that follow each other in one chain.
use crate::{Error, JobType, WriteValue, double, encode_write_value, word};

/// Where a job has the address of the next one.
pub const NEXT_JOB: usize = 24;
/// Where a fragment job has its numbers.
pub const JOB_NUMBERS: usize = 16;

/// A job between two passes. The texture unit can still have texels from before the first one
/// has drawn to them. What a pass stores goes to a cache that all of the GPU reads, so nothing
/// else is in the way. `after` is the number of the job before.
pub fn encode_texture_flush(number: u16, after: u16, next: u64) -> [u8; 64] {
    const BARRIER: u32 = 1 << 8;
    const SHADER_CORE_OTHER: u32 = 1 << 2;
    let mut job = [0; 64];
    let kind = (JobType::CacheFlush as u32) << 1;
    word(&mut job, 16, u32::from(number) << 16 | BARRIER | kind | 1);
    word(&mut job, 20, after.into());
    double(&mut job, NEXT_JOB, next);
    word(&mut job, 32, SHADER_CORE_OTHER);
    job
}

/// Bytes of the jobs that `encode_end` makes.
pub const END_BYTES: usize = 128;

/// Jobs behind the last one of a chain, which has the number `after`. The first of them brings
/// all that the GPU has written into the memory, the other one writes 1 to `end` then. They are
/// at `gpu`, and have the next two numbers.
///
/// What they write has its own line of the cache, which reaches the memory when the kernel
/// cleans the caches behind the chain.
pub fn encode_end(after: u16, gpu: u64, end: u64) -> Result<[u8; END_BYTES], Error> {
    const BARRIER: u32 = 1 << 8;
    const CLEAN: u32 = 1;
    let mut jobs = [0; END_BYTES];
    let (flush, write) = jobs.split_at_mut(64);
    write.copy_from_slice(&encode_write_value(end, WriteValue::U32(1))?);
    let all = [(flush, JobType::CacheFlush), (write, JobType::WriteValue)];
    for ((job, kind), before) in all.into_iter().zip(after..) {
        let kind = (kind as u32) << 1;
        word(job, 16, u32::from(before + 1) << 16 | BARRIER | kind | 1);
        word(job, 20, before.into());
    }
    double(&mut jobs, NEXT_JOB, gpu + 64);
    // What the shader cores have, and then the cache that all of the GPU reads.
    word(&mut jobs, 32, CLEAN);
    word(&mut jobs, 36, CLEAN);
    Ok(jobs)
}

/// The number of a fragment job, and that of the job which has to end before it. The first job
/// of a chain has no such job, and zero for it.
pub fn fragment_numbers(number: u16, after: u16) -> [u8; 8] {
    let mut words = [0; 8];
    let kind = (JobType::Fragment as u32) << 1;
    word(&mut words, 0, u32::from(number) << 16 | kind | 1);
    word(&mut words, 4, after.into());
    words
}

#[test]
fn the_end_of_a_chain_is_written_behind_everything_else() {
    use crate::JobHeader;
    const JOBS: u64 = 0x0300_0000;
    let jobs = encode_end(10, JOBS, JOBS + 128).unwrap();
    let flush = JobHeader::decode(&jobs).unwrap();
    let write = JobHeader::decode(&jobs[64..]).unwrap();
    let kinds = [flush, write].map(|job| (job.kind, job.barrier, job.next));
    assert_eq!(
        kinds,
        [
            (JobType::CacheFlush, true, JOBS + 64),
            (JobType::WriteValue, true, 0)
        ]
    );
    let order = [flush, write].map(|job| (job.index, job.dependencies));
    assert_eq!(order, [(11, [10, 0]), (12, [11, 0])]);
    let word = |at: usize| u32::from_le_bytes(jobs[at..at + 4].try_into().unwrap());
    assert_eq!([32, 36].map(word), [1, 1]);
    // Where it goes, the kind of the number, and the number.
    assert_eq!(
        [96, 100, 104, 112, 116].map(word),
        [JOBS as u32 + 128, 0, 6, 1, 0]
    );
}

#[test]
fn a_flush_lies_between_two_passes() {
    use crate::JobHeader;
    let passes = [0x0300_0000u64, 0x0300_1000];
    let mut fragments = [[0u8; 64]; 2];
    let mut header = |pass: usize, number, after, next: u64| {
        let job = &mut fragments[pass];
        crate::single(JobType::Fragment, job);
        let numbers = fragment_numbers(number, after);
        job[JOB_NUMBERS..][..8].copy_from_slice(&numbers);
        job[NEXT_JOB..][..8].copy_from_slice(&next.to_le_bytes());
        JobHeader::decode(job).unwrap()
    };
    let flush = encode_texture_flush(11, 10, passes[1]);
    let first = header(0, 10, 0, passes[1] + 512);
    let last = header(1, 12, 11, 0);
    let flush = JobHeader::decode(&flush).unwrap();
    assert_eq!(flush.kind, JobType::CacheFlush);
    assert_eq!((flush.next, flush.barrier), (passes[1], true));
    let order = [first, flush, last].map(|job| (job.index, job.dependencies));
    assert_eq!(order, [(10, [0, 0]), (11, [10, 0]), (12, [11, 0])]);
    assert_eq!([first.kind, last.kind], [JobType::Fragment; 2]);
}
