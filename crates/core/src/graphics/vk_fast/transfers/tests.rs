use super::*;

fn pieces(at: [u64; 2], bytes: u64, count: u64, step: [u64; 2]) -> Pieces {
    Pieces {
        at,
        bytes,
        count,
        step,
    }
}

/// Put pieces together as transfers do it, and return what comes out.
fn put_together(all: &[Pieces], alias: bool) -> Vec<Pieces> {
    let mut joined: Vec<Pieces> = Vec::new();
    for next in all {
        if !joined.last_mut().is_some_and(|last| last.join(next, alias)) {
            joined.push(*next);
        }
    }
    joined
}

#[test]
fn rows_of_a_picture_become_one_transfer() {
    let rows: Vec<_> = (0..8)
        .map(|y| Pieces::one([256 + y * 64, 4096 + y * 512], 64))
        .collect();
    assert_eq!(
        put_together(&rows, false),
        // The source has no gaps, the target has some.
        [pieces([256, 4096], 64, 8, [64, 512])]
    );
    // Without gaps on both sides it is one piece.
    let whole: Vec<_> = (0..8)
        .map(|i| Pieces::one([i * 64, 128 + i * 64], 64))
        .collect();
    assert_eq!(
        put_together(&whole, false),
        [pieces([0, 128], 512, 1, [0; 2])]
    );
    // A last row that is shorter stands for itself.
    let mut short = rows.clone();
    short.push(Pieces::one([256 + 8 * 64, 4096 + 8 * 512], 32));
    assert_eq!(put_together(&short, false).len(), 2);
}

#[test]
fn pieces_that_depend_on_each_other_stay_apart() {
    // The second one writes to the same place again.
    let again = [Pieces::one([0, 64], 64), Pieces::one([512, 64], 64)];
    assert_eq!(put_together(&again, false), again);
    let partly = [Pieces::one([0, 64], 64), Pieces::one([512, 96], 64)];
    assert_eq!(put_together(&partly, false), partly);
    // Backwards.
    let back = [Pieces::one([512, 512], 64), Pieces::one([0, 0], 64)];
    assert_eq!(put_together(&back, false), back);
    // The second one reads what the first has written.
    let chain = [Pieces::one([0, 256], 64), Pieces::one([256, 512], 64)];
    assert_eq!(put_together(&chain, true), chain);
    assert_eq!(put_together(&chain, false).len(), 1);
    // Both sides are far enough from each other.
    let apart = [Pieces::one([0, 1024], 64), Pieces::one([256, 1280], 64)];
    assert_eq!(put_together(&apart, true).len(), 1);
}

#[test]
fn joined_pieces_say_the_same_as_the_single_ones() {
    use std::collections::BTreeMap;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % below
    };
    for round in 0..2000 {
        let (bytes, step) = (4 * (1 + random(4)), [random(3), random(3)]);
        let mut at = [random(8) * 4, 4096 + random(8) * 4];
        let all: Vec<_> = (0..1 + random(8))
            .map(|_| {
                let piece = Pieces::one(at, if random(6) == 0 { 4 } else { bytes });
                let skip = [0, 1].map(|k| match random(8) {
                    0 => random(6) * 4,
                    _ => bytes + step[k] * 4,
                });
                at = [at[0] + skip[0], at[1] + skip[1]];
                piece
            })
            .collect();
        // Where each byte comes from in the end.
        let result = |list: &[Pieces]| {
            let mut from = BTreeMap::new();
            for p in list {
                for i in 0..p.count {
                    for b in 0..p.bytes {
                        let [s, t] = [0, 1].map(|k| p.at[k] + i * p.step[k] + b);
                        from.insert(t, s);
                    }
                }
            }
            from
        };
        let joined = put_together(&all, false);
        assert!(joined.len() <= all.len());
        assert_eq!(result(&joined), result(&all), "round {round}: {all:?}");
        for p in &joined {
            assert!(p.count == 1 || p.step[1] >= p.bytes, "{p:?}");
            let last = [0, 1].map(|k| p.at[k] + (p.count - 1) * p.step[k] + p.bytes);
            assert_eq!(p.ends(), last);
        }
    }
}

#[test]
fn every_shader_is_one_that_the_gpu_can_run() {
    for number in 0..FORMS {
        let form = Form {
            fills: number & 1 != 0,
            wide: number & 2 != 0,
            rows: number & 4 != 0,
        };
        assert_eq!(form.number(), number);
        let program = form
            .program()
            .unwrap_or_else(|e| panic!("{e}: {}", form.text()));
        let what = program.kernel().unwrap();
        let [width, height] = form.local().map(|n| n as u32);
        assert_eq!(what.local_size, [width, height, 1]);
        assert!(!what.barrier && what.shared_bytes == 0 && what.private_bytes == 0);
        let bindings: Vec<_> = what.buffers.iter().map(|b| b.binding).collect();
        assert_eq!(bindings, if form.fills { &[1][..] } else { &[0, 1] });
        for &(_, word) in &what.driver {
            assert!(
                matches!(
                    word,
                    DriverWord::Address(_) | DriverWord::Size(_) | DriverWord::Last(..)
                ),
                "{word:?}"
            );
        }
        let has = |name: &str| program.uniforms().iter().any(|u| u.name == name);
        // Single words of a fill have to know where their piece ends.
        assert_eq!(has("shape"), form.rows || form.fills && !form.wide);
        assert_eq!(has("pattern"), form.fills);
    }
}
