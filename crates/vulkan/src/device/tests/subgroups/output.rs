//! Check each workgroup independently. Physical lanes need not follow
//! local X order, including for a full subgroup.
use super::*;

pub(super) fn verify(
    words: &[u32],
    case: Case,
    groups: u32,
    width: u32,
    readback: Readback,
) -> std::result::Result<(), String> {
    if !width.is_power_of_two() || width > 128 || words.len() * 4 != case.bytes() as usize {
        return Err("invalid subgroup width or result length".into());
    }
    let group_words = 8 * case.local as usize;
    let full = case.flags.contains(Flags::REQUIRE_FULL_SUBGROUPS)
        || (case.code[4..8] == 0x10600u32.to_le_bytes() && case.local.is_multiple_of(width));
    let (active, tail) = words.split_at(group_words * groups as usize);
    if tail.iter().any(|&w| w != GUARD) {
        return Err("write past the indirect group count".into());
    }
    for group in active.chunks_exact(group_words) {
        let count = group[1];
        let least = case.local.div_ceil(width);
        let maximum = match readback {
            Readback::Recorder => unreachable!(),
            Readback::Software(limit) => limit.min(case.local),
            Readback::G31 => least.min(subgroup::MAX_GROUPS),
        };
        if !(least..=maximum).contains(&count) {
            return Err(format!(
                "expected {least}..={maximum} subgroups, got {count}"
            ));
        }
        let mut masks = vec![(0u128, 0u128); count as usize];
        for row in group.as_chunks::<8>().0 {
            let &[size, n, id, lane, elected, a, b, c] = row;
            if size != width
                || n != count
                || id >= count
                || lane >= width
                || elected > 1
                || [a, b, c] != [GUARD; 3]
            {
                return Err(format!("invalid subgroup output {row:?}"));
            }
            let bit = 1u128 << lane;
            let (active, chosen) = &mut masks[id as usize];
            if *active & bit != 0 {
                return Err(format!("duplicate lane {lane} in subgroup {id}"));
            }
            *active |= bit;
            if elected == 1 {
                *chosen |= bit;
            }
        }
        for (active, chosen) in masks {
            if active == 0
                || full && active.count_ones() != width
                || chosen != active.isolate_lowest_one()
            {
                return Err(format!(
                    "incorrect subgroup membership or election, active={active:#x}, elected={chosen:#x}"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn reject_corrupt_counts_elections_and_padding_without_assuming_lane_order() {
    let mode = Mode {
        control: false,
        full: false,
    };
    let case = cases(mode, 4).into_iter().find(|c| c.local == 7).unwrap();
    let rows = [3, 0, 1, 2, 1, 3, 2]
        .into_iter()
        .enumerate()
        .map(|(x, lane)| {
            let id = u32::from(x >= 4);
            [4, 2, id, lane, u32::from(lane == id), GUARD, GUARD, GUARD]
        })
        .collect::<Vec<_>>();
    let good = rows.repeat(case.groups() as usize);
    verify(good.as_flattened(), case, case.groups(), 4, Readback::G31).unwrap();
    for groups in [0, 1] {
        assert!(verify(good.as_flattened(), case, groups, 4, Readback::G31).is_err());
    }
    for (x, index, val) in [
        (0, 0, 8),
        (0, 1, 0),
        (0, 1, u32::MAX),
        (3, 2, 2),
        (3, 3, 4),
        (2, 3, 3),
        (4, 4, 0),
        (5, 4, 1),
        (0, 4, 2),
        (6, 5, 0),
        (6, 6, 0),
        (6, 7, 0),
    ] {
        let mut bad = good.clone();
        bad[x][index] = val;
        assert!(verify(bad.as_flattened(), case, case.groups(), 4, Readback::G31).is_err());
    }
    let wide = cases(mode, 4).into_iter().find(|c| c.local == 63).unwrap();
    let excessive = (0..63)
        .map(|id| [4, 63, id, 0, 1, GUARD, GUARD, GUARD])
        .collect::<Vec<_>>();
    for readback in [Readback::G31, Readback::Software(32)] {
        assert!(verify(excessive.as_flattened(), wide, wide.groups(), 4, readback).is_err());
    }
}
