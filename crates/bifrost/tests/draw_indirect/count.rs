//! Execute the counted helper's own binary. Every lane must read count
//! before it may choose a command address. The CPU only supplies the
//! independent test memory and the expected mathematical result.
use super::*;

#[test]
fn counted_draws_select_a_safe_record_before_the_first_command_load() {
    for width in [0, 2, 4] {
        for mask in 0..8 {
            for ordinal in [0, 1, 2, 3, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1] {
                let (mut p, mut a) = setup(width, mask);
                p.counted = true;
                p.draw_index = ordinal;
                p.restore = [0, 2, 8][width as usize / 2];
                p.robust = mask & 1 == 0;
                p.instance = mask & 3;
                p.first_instance = false;
                a.count = Some((1 << 32) - 4);
                let prepared = p.prepare(a).unwrap();
                let program = Program::decode(&prepared);
                let index = |i: u32| i + 1;
                for count in [0, 1, ordinal, ordinal + 1, u32::MAX, 0] {
                    for cmd in [
                        [15, 4, 1, if width == 0 { 0 } else { u32::MAX }, 0],
                        [14, 4, 0, 0, 0],
                        [u32::MAX; 5],
                    ] {
                        for gid in 0..p.triangles {
                            let tr = program.run_counted(p, a, gid, count, cmd, index);
                            let enabled = ordinal < count;
                            assert_eq!(tr.count_load, a.count);
                            assert_eq!(
                                tr.commands[0],
                                if enabled { a.command } else { a.job + 512 }
                            );
                            let status =
                                check(p, a, gid, if enabled { cmd } else { [0; 5] }, index, &tr);
                            if !enabled {
                                assert_eq!(status, 1);
                                assert!(tr.indices.is_empty() && tr.vertices.is_empty());
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn count_caps_at_the_callers_record_budget_on_every_tail_and_instance() {
    for width in [0, 2, 4] {
        for max_draw_count in 0..=4 {
            for count in [0, 1, 2, 3, 4, 5, u32::MAX] {
                for instance in 0..4 {
                    for (first_lane, triangles) in [(0, 1016), (3048, 8)] {
                        let mut active = 0;
                        for ordinal in 0..max_draw_count {
                            let (mut p, mut a) = setup(width, 7);
                            p.counted = true;
                            p.draw_index = ordinal;
                            p.max_vertices = 3072;
                            p.first_lane = first_lane;
                            p.triangles = triangles;
                            p.restore = 8;
                            p.instance = instance;
                            a.count = Some(0x0900_000c);
                            a.command += u64::from(ordinal) * 32;
                            let prepared = p.prepare(a).unwrap();
                            let program = Program::decode(&prepared);
                            let cmd = [3072, 4, 0, 0, 0];
                            for gid in [0, triangles - 1] {
                                let tr = program.run_counted(p, a, gid, count, cmd, |i| i);
                                let status = check(
                                    p,
                                    a,
                                    gid,
                                    if ordinal < count { cmd } else { [0; 5] },
                                    |i| i,
                                    &tr,
                                );
                                active += u32::from(status == 0);
                            }
                        }
                        assert_eq!(active, 2 * count.min(max_draw_count));
                    }
                }
            }
        }
    }
}

#[test]
fn count_binding_and_private_empty_command_are_checked_before_and_after() {
    for width in [0, 2, 4] {
        let (mut p, mut a) = setup(width, 7);
        let fixed = p.prepare(a).unwrap();
        assert_eq!(fixed.empty_command(), None);
        p.counted = true;
        assert!(p.prepare(a).is_err());
        for bad in [
            0,
            1,
            0x0900_0002,
            1 << 32,
            u64::MAX - 3,
            a.job + 512,
            a.geometry + 16,
            a.scratch,
            a.code,
        ] {
            assert!(
                p.prepare(Addresses {
                    count: Some(bad),
                    ..a
                })
                .is_err()
            );
        }
        // The count may be a read-only alias of any other source.
        for va in [
            a.command,
            a.vertices.va,
            a.indices.map_or(a.command, |s| s.va),
        ] {
            p.prepare(Addresses {
                count: Some(va),
                ..a
            })
            .unwrap();
        }
        a.count = Some(0x0900_0004);
        assert!(
            Plan {
                counted: false,
                ..p
            }
            .prepare(a)
            .is_err()
        );
        let prepared = p.prepare(a).unwrap();
        assert_eq!(
            prepared.empty_command(),
            Some(Span {
                va: a.job + 512,
                bytes: if width == 0 { 16 } else { 20 }
            })
        );
        assert_ne!(fixed.code(), prepared.code());
        assert!(prepared.validate(prepared.job(), fixed.code()).is_err());
        let mut job = *prepared.job();
        let mut scratch = vec![0; SCRATCH_BYTES as usize];
        prepared.initialize(&mut scratch).unwrap();
        for gid in 0..p.triangles {
            write(&mut scratch, STATUS_OFFSET as usize + gid as usize * 4, 1);
        }
        job[0] = 1;
        prepared.completed(&job, &scratch).unwrap();
        for at in 476..532 {
            job[at] ^= 1;
            assert!(prepared.completed(&job, &scratch).is_err());
            job[at] ^= 1;
        }
        write(&mut scratch, STATUS_OFFSET as usize + 4, 0);
        assert!(prepared.completed(&job, &scratch).is_err());
    }
}
