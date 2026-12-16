//! Real Count entry points with opaque fake BOs. No map or count read
//! callback is available. The loader separately checks live word values.
use super::*;

fn enabled() -> Client {
    // Count has its own feature. In particular multiDrawIndirect is off.
    Client::with_indirect(
        false,
        128,
        12,
        Samples::TYPE_1,
        None,
        true,
        Some([false, true, true]),
    )
}

#[test]
fn count_feature_usage_alignment_and_full_unclipped_range_are_required() {
    for case in 0..19 {
        let c = if case == 0 {
            app(true, true, true)
        } else {
            enabled()
        };
        let other = enabled();
        let args = arguments(&c, 64 * 16, Some((c.memory, 1024)));
        let count = arguments(&c, 8, Some((c.memory, 512)));
        let missing = arguments(&c, 8, None);
        let foreign = arguments(&other, 8, Some((other.memory, 512)));
        let ib = Indices::shared(&c);
        let got = c.commands(|cmd| unsafe {
            let d = &c.d;
            if case != 14 {
                d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
            }
            let draw = |buffer, at, n, stride| {
                d.cmd_draw_indirect_count(cmd, args.1, 0, buffer, at, n, stride)
            };
            let indexed = |at, n, stride| {
                d.cmd_draw_indexed_indirect_count(cmd, args.1, at, count.1, 4, n, stride)
            };
            match case {
                0 => draw(count.1, 0, 0, 16),
                1 => draw(count.1, 1, 1, 16),
                2 => draw(count.1, 8, 0, 16),
                3 => draw(count.1, u64::MAX - 3, 1, 16),
                4 => draw(missing.1, 0, 1, 16),
                5 => draw(foreign.1, 0, 1, 16),
                6 => draw(c.src, 0, 1, 16),
                7 => draw(count.1, 4, 0, 0),
                8 => draw(count.1, 4, 1, 17),
                9 => draw(count.1, 4, 1, 12),
                10 => draw(count.1, 4, 65, 16),
                11 => indexed(0, 0, 16),
                12 => indexed(2, 1, 20),
                13 => indexed(u64::MAX - 3, 1, 20),
                14 => indexed(0, 1, 20),
                15 => indexed(0, 1, 16),
                16 => indexed(0, 2, 1008),
                17 => d.cmd_draw_indirect_count(cmd, missing.1, 0, count.1, 0, 0, 16),
                _ => d.cmd_draw_indirect_count(cmd, foreign.1, 0, count.1, 0, 0, 16),
            }
        });
        assert!(got.is_err(), "case {case}");
        assert!(c.log.lock().unwrap().calls.is_empty());
    }
}

#[test]
fn stored_count_limit_never_truncates_the_validated_argument_window() {
    let c = enabled();
    let args = arguments(&c, 65 * 16, Some((c.memory, 1024)));
    c.commands(|cmd| unsafe {
        c.d.cmd_draw_indirect_count(cmd, args.1, 0, args.1, 1036, 65, 16);
    })
    .unwrap();
    c.run().unwrap();
    let log = c.log.lock().unwrap();
    assert_eq!(log.calls.len(), 64 * 8);
    for (i, op) in log.calls.iter().enumerate() {
        let Call::Indirect {
            counter,
            draw,
            at,
            argument,
            clear,
            ..
        } = op
        else {
            panic!()
        };
        assert_eq!(*counter, Some((*argument, 2060)));
        assert_eq!(*clear, i == 0);
        assert_eq!(*draw, (i / 8) as u32);
        assert_eq!(*at, 1024 + (i / 8) as u64 * 16);
    }
}

#[test]
fn same_backing_can_feed_all_inputs_but_cannot_replace_a_dead_counter() {
    for indexed in [false, true] {
        let c = enabled();
        let ib = Indices::shared(&c);
        let args = arguments(&c, 64, Some((c.memory, 512)));
        let count = arguments(&c, 8, Some((c.memory, 512)));
        c.commands(|cmd| unsafe {
            let d = &c.d;
            d.cmd_draw_indirect_count(cmd, args.1, 64, count.1, 0, 0, 16);
            if indexed {
                d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT16);
                d.cmd_draw_indexed_indirect_count(cmd, args.1, 16, count.1, 4, 2, 28);
            } else {
                d.cmd_draw_indirect_count(cmd, args.1, 16, count.1, 4, 2, 28);
            }
        })
        .unwrap();
        for _ in 0..2 {
            c.run().unwrap();
            let log = std::mem::take(&mut c.log.lock().unwrap().calls);
            assert_eq!(log.len(), 16);
            for (i, op) in log.iter().enumerate() {
                let Call::Indirect {
                    counter,
                    draw,
                    at,
                    indices,
                    argument,
                    clear,
                    ..
                } = op
                else {
                    panic!()
                };
                assert_eq!(*counter, Some((*argument, 516)));
                assert_eq!(*indices, if indexed { *argument } else { 0 });
                assert_eq!(*draw, (i / 8) as u32);
                assert_eq!(*at, 528 + (i / 8) as u64 * 28);
                assert_eq!(*clear, i == 0);
            }
        }
        drop(count);
        let _same = arguments(&c, 8, Some((c.memory, 512)));
        assert!(c.submit().is_err());
        assert!(c.log.lock().unwrap().calls.is_empty());
    }
}

#[test]
fn only_the_count_word_not_the_entire_allocation_conflicts_with_target() {
    for at in [0, 508, 512] {
        let c = enabled();
        let args = arguments(&c, 16, Some((c.memory, 1024)));
        let count = arguments(&c, 516, Some((c.backing, 0)));
        let got = c.commands(|cmd| unsafe {
            c.d.cmd_draw_indirect_count(cmd, args.1, 0, count.1, at, 1, 16)
        });
        assert_eq!(got.is_ok(), at == 512);
        if got.is_ok() {
            c.run().unwrap();
            assert_eq!(c.log.lock().unwrap().calls.len(), 8);
        } else {
            assert!(c.log.lock().unwrap().calls.is_empty());
        }
    }
}
