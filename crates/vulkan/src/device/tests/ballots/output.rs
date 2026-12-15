//! Recover subgroup membership from BroadcastFirst payloads instead of
//! assuming any relationship between global X and the hardware lane ID.
use super::*;

const KEYS: [u32; 5] = [
    0xff00_807f,
    0x9876_ffff,
    0x8000_7e01,
    0x8000_0000,
    0x6000_0007,
];
const KEY: u32 = 0xabcd_0000;
type Check = std::result::Result<(), String>;

#[derive(Default, Clone)]
struct Members {
    chosen: Option<u32>,
    count: u32,
    lanes: u32,
}

pub(super) fn verify(words: &[u32], case: Case, width: u32, source: u32, predicate: u32) -> Check {
    if case.stride() != if case.packed { 64 } else { 128 } {
        return Err("unexpected ballot record stride".into());
    }
    let check = if case.zero_xor {
        check::<true>
    } else {
        check::<false>
    };
    check(
        words,
        case.packed,
        case.local,
        case.groups(),
        width,
        source,
        predicate,
    )
}

fn check<const ZERO_XOR: bool>(
    words: &[u32],
    packed: bool,
    local: u32,
    groups: u32,
    width: u32,
    source: u32,
    predicate: u32,
) -> Check {
    if !matches!(width, 4 | 8)
        || source >= width
        || !(1..=64).contains(&local)
        || !local.is_multiple_of(width)
        || !(1..=65535).contains(&groups)
    {
        return Err(format!(
            "invalid full subgroup shape {groups}x{local}, width {width}, source {source}"
        ));
    }
    let (stride, used) = if packed { (16, 8) } else { (32, 19) };
    let group_words = stride * local as usize;
    let expected = group_words * groups as usize;
    if words.len() != expected {
        return Err(format!("expected {expected} words, got {}", words.len()));
    }
    let all = (1u32 << width) - 1;
    let vote = predicate & all;
    let keys = if ZERO_XOR { [0; 5] } else { KEYS };
    let key = if ZERO_XOR { 0 } else { KEY };
    let ids = |row: &[u32]| {
        if packed {
            (row[0] ^ keys[0], row[5] ^ keys[0])
        } else {
            (row[1] ^ key, row[2] ^ key)
        }
    };
    for (group, rows) in words.chunks_exact(group_words).enumerate() {
        let mut sets = vec![Members::default(); local as usize];
        let start = group as u32 * local;
        let member = |id: u32| &rows[(id - start) as usize * stride..][..stride];
        for (i, row) in rows.chunks_exact(stride).enumerate() {
            let global = start + i as u32;
            if let Some(offset) = row[used..].iter().position(|&w| w != GUARD) {
                return Err(format!("row {global} guard word {} changed", used + offset));
            }
            let (chosen, first) = ids(row);
            let range = start..start + local;
            if !range.contains(&chosen)
                || !range.contains(&first)
                || (chosen == first) != (source == 0)
            {
                return Err(format!(
                    "row {global} points outside group {group} or aliases lane 0: first {first}, chosen {chosen}, source {source}"
                ));
            }
            // A whole subgroup could consistently name a different subgroup's
            // chosen row. Require both referenced rows to name this same pair.
            if ids(member(chosen)) != (chosen, first) || ids(member(first)) != (chosen, first) {
                return Err(format!(
                    "row {global} references nonmembers first={first}, chosen={chosen}"
                ));
            }
            let set = &mut sets[(first - start) as usize];
            if *set.chosen.get_or_insert(chosen) != chosen {
                return Err(format!(
                    "inconsistent broadcast from subgroup first={first}"
                ));
            }
            set.count += 1;
            if packed {
                // Compare all words as bits. In particular, never convert the
                // half-float NaN or signed zero through a host numeric type.
                for (k, &key) in keys.iter().chain(&keys[..3]).enumerate() {
                    let origin = if k < 5 { chosen } else { first };
                    if row[k] ^ key != origin {
                        return Err(format!(
                            "packed row {global} word {k} expected source {origin}, got {:#010x}",
                            row[k]
                        ));
                    }
                }
                continue;
            }
            let lane = row[0];
            if lane >= width || member(first)[0] != 0 || member(chosen)[0] != source {
                return Err(format!(
                    "row {global} has invalid lane {lane} or source membership"
                ));
            }
            let bit = 1u32 << lane;
            if set.lanes & bit != 0 {
                return Err(format!("duplicate lane {lane} in subgroup first={first}"));
            }
            set.lanes |= bit;
            let lt = bit - 1;
            let le = lt | bit;
            let fields = [
                vote,
                0,
                0,
                0,
                (vote >> lane) & 1,
                (vote >> source) & 1,
                vote.count_ones(),
                (vote & le).count_ones(),
                (vote & lt).count_ones(),
                vote.trailing_zeros(),
                vote.checked_ilog2().unwrap_or(0),
                bit,
                lt,
                le,
                all ^ lt,
                all ^ le,
            ];
            for (index, want) in fields.into_iter().enumerate() {
                let at = 3 + index;
                // Only the find-LSB and find-MSB results are undefined for
                // an empty vote. All other fields remain observable.
                if vote == 0 && matches!(at, 12 | 13) {
                    continue;
                }
                if row[at] != want {
                    return Err(format!(
                        "ballot row {global} word {at} expected {want:#x}, got {:#x}",
                        row[at]
                    ));
                }
            }
        }
        let mut present = 0;
        for (first, set) in sets.iter().enumerate().filter(|(_, s)| s.count != 0) {
            if set.count != width || !packed && set.lanes != all {
                return Err(format!(
                    "workgroup {group} subgroup first={first} has {} members and mask {:#x}",
                    set.count, set.lanes
                ));
            }
            present += 1;
        }
        if present != local / width {
            return Err(format!("workgroup {group} has {present} subgroups"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two interleaved subgroups with lane zero at X=2 and X=5, and
    // lane three at X=4 and X=3. Neither lane order is sorted by X.
    const LANES: [usize; 8] = [2, 1, 0, 3, 3, 0, 1, 2];
    const FIRST: [u32; 2] = [2, 5];
    const CHOSEN: [u32; 2] = [4, 3];

    fn ballot() -> Vec<u32> {
        // Independent fixed rows for lanes 0..3, predicate 0b1010, source 3.
        const FIELDS: [[u32; 16]; 4] = [
            [10, 0, 0, 0, 0, 1, 2, 0, 0, 1, 3, 1, 0, 1, 15, 14],
            [10, 0, 0, 0, 1, 1, 2, 1, 0, 1, 3, 2, 1, 3, 14, 12],
            [10, 0, 0, 0, 0, 1, 2, 1, 1, 1, 3, 4, 3, 7, 12, 8],
            [10, 0, 0, 0, 1, 1, 2, 2, 1, 1, 3, 8, 7, 15, 8, 0],
        ];
        let mut words = vec![GUARD; 16 * 32];
        for (i, row) in words.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let start = 8 * (i as u32 / 8);
            let lane = LANES[i % 8];
            row[0] = lane as u32;
            row[1] = 0xabcd_0000 + (start + CHOSEN[i % 2]);
            row[2] = 0xabcd_0000 + (start + FIRST[i % 2]);
            row[3..19].copy_from_slice(&FIELDS[lane]);
        }
        words
    }

    fn packed_row(row: &mut [u32], chosen: u32, first: u32) {
        row[..8].copy_from_slice(&[
            0xff00_807f ^ chosen,
            0x9876_ffff ^ chosen,
            0x8000_7e01 ^ chosen,
            0x8000_0000 ^ chosen,
            0x6000_0007 ^ chosen,
            0xff00_807f ^ first,
            0x9876_ffff ^ first,
            0x8000_7e01 ^ first,
        ]);
    }

    fn packed() -> Vec<u32> {
        let mut words = vec![GUARD; 16 * 16];
        for (i, row) in words.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let start = 8 * (i as u32 / 8);
            packed_row(row, start + CHOSEN[i % 2], start + FIRST[i % 2]);
        }
        words
    }

    #[test]
    fn every_defined_word_and_guard_is_observed_in_permuted_groups() {
        for (kind, mut words) in [(false, ballot()), (true, packed())] {
            let validate = |w: &[u32]| check::<false>(w, kind, 8, 2, 4, 3, 0xffff_fffa);
            validate(&words).unwrap();
            assert!(validate(&words[1..]).is_err());
            for i in 0..words.len() {
                for bit in [1, 1 << 31] {
                    words[i] ^= bit;
                    assert!(
                        validate(&words).is_err(),
                        "packed={kind}, word={i}, bit={bit}"
                    );
                    words[i] ^= bit;
                }
            }
            for (local, groups, width, source) in [
                (0, 1, 4, 1),
                (7, 2, 4, 1),
                (8, 0, 4, 1),
                (8, 2, 0, 1),
                (8, 2, 4, 4),
            ] {
                assert!(check::<false>(&words, kind, local, groups, width, source, 10).is_err());
            }
        }
    }

    #[test]
    fn only_find_lsb_and_msb_are_undefined_when_the_low_predicate_bits_are_zero() {
        let mut words = ballot();
        for (i, row) in words.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            row[3..12].fill(0);
            row[12] = i as u32;
            row[13] = u32::MAX - i as u32;
        }
        let validate = |w: &[u32]| check::<false>(w, false, 8, 2, 4, 3, 0xfff0);
        validate(&words).unwrap();
        for word in 0..32 {
            words[word] ^= 1;
            assert_eq!(
                validate(&words).is_ok(),
                matches!(word, 12 | 13),
                "word {word}"
            );
            words[word] ^= 1;
        }
    }

    #[test]
    fn cross_subgroup_membership_cannot_hide_behind_consistent_packed_values() {
        let pristine = packed();
        let bad = |w: &[u32]| assert!(check::<false>(w, true, 8, 2, 4, 3, 0).is_err());
        // All fields within a row still encode the same pair in each case.
        for (chosen, first) in [(3, 2), (4, 5), (12, 10), (2, 2)] {
            let mut words = pristine.clone();
            for i in [0, 2, 4, 6] {
                packed_row(&mut words[i * 16..], chosen, first);
            }
            bad(&words);
        }
        let mut unequal = pristine.clone();
        packed_row(&mut unequal[..], 3, 5);
        bad(&unequal);
        let mut altered = pristine.clone();
        altered[2] &= 0x7fff_ffff; // change negative zero to positive zero
        bad(&altered);
        altered[2] = 0x8000_7e00; // canonicalize a half NaN
        bad(&altered);
        let mut first_only = vec![GUARD; 8 * 16];
        for row in first_only.as_chunks_mut::<16>().0 {
            packed_row(row, 7, 7);
        }
        check::<false>(&first_only, true, 8, 1, 8, 0, 0).unwrap();
        assert!(check::<false>(&first_only, true, 8, 1, 8, 1, 0).is_err());
    }

    #[test]
    fn consistent_but_wrong_lane_or_duplicate_members_fail() {
        let mut words = ballot();
        // Both 1 and 3 voted true. BitExtract alone cannot catch this.
        assert!(check::<false>(&words, false, 8, 2, 4, 1, 10).is_err());
        words.copy_within(6 * 32..7 * 32, 0);
        assert!(check::<false>(&words, false, 8, 2, 4, 3, 10).is_err());
        let mut words = ballot();
        for i in [0, 2, 4, 6] {
            words[i * 32 + 1] = 0xabcd_0006; // X=6 belongs here but is lane 1
        }
        assert!(check::<false>(&words, false, 8, 2, 4, 3, 10).is_err());
    }

    #[test]
    fn top_lane_and_nonzero_high_predicate_bits_at_width_eight() {
        let mut words = [GUARD; 8 * 32];
        for (i, row) in words.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let lane = [3, 2, 5, 0, 1, 7, 6, 4][i];
            let bit = 1 << lane;
            let voted = u32::from(lane == 7);
            row[..19].copy_from_slice(&[
                lane,
                0xabcd_0005,
                0xabcd_0003,
                128,
                0,
                0,
                0,
                voted,
                1,
                1,
                voted,
                0,
                7,
                7,
                bit,
                bit - 1,
                2 * bit - 1,
                256 - bit,
                256 - 2 * bit,
            ]);
        }
        check::<false>(&words, false, 8, 1, 8, 7, 0xface_ff80).unwrap();
        for bad in [0, 6, 8, u32::MAX] {
            assert!(check::<false>(&words, false, 8, 1, 8, bad, 0x80).is_err());
        }
        words[7 * 32 + 31] ^= 1 << 31;
        assert!(check::<false>(&words, false, 8, 1, 8, 7, 0x80).is_err());
    }
}
