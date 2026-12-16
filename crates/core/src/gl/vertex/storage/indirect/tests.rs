use super::*;

#[test]
fn maximum_write_is_the_intersection_of_the_current_store_and_whole_workgroups() {
    for local in 1..=64 {
        let step = local as usize * 4;
        for groups in [0, 1, 19, 65535, 65536] {
            for extra in [0, 1, 3, step - 1] {
                let size = groups * step + extra;
                let bytes = groups.min(65535) * step;
                let end = 12 + size;
                assert_eq!(writable(None, size, local, true), 0..bytes);
                assert_eq!(
                    writable(Some(12..end), end + 80, local, true),
                    12..12 + bytes
                );
                assert_eq!(
                    writable(Some(12..end + 80), end, local, true),
                    12..12 + bytes
                );
            }
        }
    }
    assert_eq!(writable(Some(12..128), 7, 1, true), 7..7);
    assert_eq!(writable(Some(4..7), 8, 1, false), 4..4);
    assert_eq!(writable(Some(4..65536), 32, 1, false), 4..8);
}

#[test]
fn only_the_last_covering_linear_producer_can_supply_the_original_bo() {
    let command = 20..32;
    for (writes, expected) in [
        (vec![], None),
        (vec![(4..36, false)], Some((0, 16))),
        (vec![(4..36, false), (32..64, false)], Some((0, 16))),
        (vec![(4..36, false), (20..24, false)], None),
        (vec![(4..36, false), (24..32, false)], None),
        (vec![(4..36, false), (20..32, true)], None),
        (vec![(4..36, true), (20..32, false)], Some((1, 0))),
        (vec![(1..33, false)], None),
    ] {
        assert_eq!(
            existing(&command, writes.iter().map(|(w, p)| (w, *p))),
            expected
        );
    }
}

#[test]
fn split_cpu_and_gpu_command_updates_preserve_unwritten_bytes_between_replays() {
    let shadow: [u8; 64] = std::array::from_fn(|i| i as u8);
    let mut expected = shadow;
    let mut writes = Vec::new();
    for (version, span) in [8..12, 16..20, 10..18, 32..64, 4..16, 15..33]
        .into_iter()
        .enumerate()
    {
        let data = vec![240 + version as u8; span.len()];
        expected[span.clone()].copy_from_slice(&data);
        writes.push((span, data));
        for at in (0..=52).step_by(4) {
            let mut dst = [0xcd; 20];
            dst[4..16].copy_from_slice(&shadow[at..at + 12]);
            for (target, src) in &writes {
                pieces(&(at..at + 12), target, None, |from, to, n| {
                    dst[4 + to..4 + to + n].copy_from_slice(&src[from..from + n]);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(dst[4..16], expected[at..at + 12]);
            assert_eq!(dst[..4], [0xcd; 4]);
            assert_eq!(dst[16..], [0xcd; 4]);
        }
    }
}

#[test]
fn an_aliased_command_survives_empty_and_partial_output_even_at_the_history_limit() {
    let writes: Vec<_> = (0..MAX_PENDING).map(|i| i * 8..i * 8 + 4).collect();
    let base = MAX_PENDING * 8;
    let target = writable(Some(base..base + 33), base + 40, 2, true);
    let initial: Vec<_> = (0..base + 40).map(|i| i as u8).collect();
    assert_eq!(snapshot(&target, writes[1..].iter()), target);
    assert_eq!(snapshot(&(base..base), writes.iter()), base..base);
    let window = snapshot(&target, writes.iter());
    assert_eq!(window, base - 8..base + 32);
    assert!(writes.iter().any(|old| covered(old, &window)));
    for groups in [0, 1, 3, 4] {
        let mut private = initial[window.clone()].to_vec();
        let start = target.start - window.start;
        private[start..start + groups * 8].fill(0xba);
        let mut visible = initial.clone();
        visible[window.clone()].copy_from_slice(&private);
        assert_eq!(visible[..target.start], initial[..target.start]);
        assert_eq!(
            visible[target.start + groups * 8..],
            initial[target.start + groups * 8..]
        );
        assert!(
            visible[target.start..target.start + groups * 8]
                .iter()
                .all(|b| *b == 0xba)
        );
    }
}
