//! Reconstruct the exact per-word policy from the readback. The software
//! reference also counts cases where RBA1 precludes an exact comparison.
use super::*;

type Check<T> = std::result::Result<T, String>;

fn fields(kernel: Kernel) -> usize {
    match kernel {
        Scalar | Indexed => 1,
        Producer => 2,
        Consumer => 4,
        Dot => 6,
        Subgroup => 5,
        Ballot => 19,
        Packed => 8,
    }
}

pub(super) fn verify(
    words: &[u32],
    kernel: Kernel,
    groups: u32,
    range: u64,
    width: u32,
    strict: bool,
) -> Check<bool> {
    if groups > 65535
        || (kernel == Scalar && groups > 1)
        || range == 0
        || range > words.len() as u64 * 4
        || kernel.size(groups) > words.len() as u64 * 4
    {
        return Err(format!(
            "invalid {kernel:?} grid {groups}, range {range}, payload words {}",
            words.len()
        ));
    }
    if matches!(kernel, Subgroup | Ballot | Packed) && !matches!(width, 4 | 8) {
        return Err(format!("unsupported full subgroup width {width}"));
    }
    let rows = (groups * kernel.local()) as usize;
    let stride = kernel.stride() as usize / 4;
    let limit = (range / 4) as usize;
    // A short range ending in padding can still cover every access. With
    // zero work no shader can change any part of the payload either.
    let outside_write = rows != 0 && (rows - 1) * stride + fields(kernel) > limit;
    match exact(words, kernel, rows, stride, limit, width) {
        Ok(()) => Ok(true),
        // Vulkan RBA1 allows a same-kind access <16 bytes from an OOB
        // access to be discarded. Any OOB write or RMW may also affect
        // *any* word in the bound buffer, even an earlier valid result.
        // Count such a differing observation separately. The caller checks
        // unbound allocation guards independently in both modes.
        Err(_) if !strict && outside_write => Ok(false),
        Err(e) => Err(e),
    }
}

fn initial(kernel: Kernel, x: u32, field: usize) -> u32 {
    match (kernel, field) {
        (Consumer, 0) => 0x6400_0000 + x,
        (Consumer, 1) => 0x5100_0000 + x,
        _ => GUARD,
    }
}

fn exact(
    words: &[u32],
    kernel: Kernel,
    rows: usize,
    stride: usize,
    limit: usize,
    width: u32,
) -> Check<()> {
    let mut group = Membership::default();
    for (i, row) in words.chunks(stride).enumerate() {
        let x = i as u32;
        let visible = if i < rows {
            limit.saturating_sub(i * stride).min(fields(kernel))
        } else {
            0
        };
        for (k, &got) in row.iter().enumerate().skip(visible) {
            if got != initial(kernel, x, k) {
                return Err(format!("row {x} word {k} must be untouched, got {got:#x}"));
            }
        }
        let data = &row[..visible];
        if matches!(kernel, Subgroup | Ballot | Packed) && i < rows {
            if !data.is_empty() {
                group.observe(kernel, x, data, width)?;
            }
            if i % 8 == 7 {
                group.complete(kernel, width)?;
                group = Membership::default();
            }
            continue;
        }
        if data.is_empty() {
            continue;
        }
        let value = x * 3 + 17;
        let ok = match kernel {
            Scalar => data == [5 * 7 + 13 - 7],
            Indexed => data == [value],
            Producer => [value, GUARD.wrapping_add(7)].starts_with(data),
            Consumer => {
                let a = 0x6400_0000 + x;
                let b = 0x5100_0000 + x;
                [a, b, a, b].starts_with(data)
            }
            Dot => {
                // The right operand has one non-zero byte, equal to 1.
                let u = (x ^ 1) & 255;
                let s = (u as i8) as i32;
                [s as u32, u, s as u32, (s + 4) as u32, u + 4, (s + 4) as u32].starts_with(data)
            }
            _ => unreachable!(),
        };
        if !ok {
            return Err(format!("wrong {kernel:?} result at row {x}: {data:?}"));
        }
    }
    Ok(())
}

// Rows are in global X order. Each workgroup has eight invocations,
// but neither the subgroup number nor the lane follows from that order.
// For broadcasts the invocation which supplied lane zero identifies a
// subgroup even when the leader's own row is outside the descriptor.
#[derive(Default)]
struct Membership {
    owner: [Option<usize>; 8],
    lane: [Option<u32>; 8],
}

impl Membership {
    fn observe(&mut self, kernel: Kernel, x: u32, row: &[u32], width: u32) -> Check<()> {
        let i = x as usize % 8;
        let invalid = || format!("invalid {kernel:?} prefix at row {x}: {row:?}");
        if kernel == Subgroup {
            let count = 8 / width;
            if row[0] != width || row.get(1).is_some_and(|&n| n != count) {
                return Err(invalid());
            }
            if let Some(&id) = row.get(2) {
                if id >= count {
                    return Err(invalid());
                }
                self.owner[i] = Some(id as usize);
            }
            if let Some(&lane) = row.get(3) {
                if lane >= width || row.get(4).is_some_and(|&vote| vote != u32::from(lane == 0)) {
                    return Err(invalid());
                }
                self.lane[i] = Some(lane);
            }
            return Ok(());
        }
        let leader = if kernel == Packed {
            let keys = [
                0xff00_807f,
                0x9876_ffff,
                0x8000_7e01,
                0x8000_0000,
                0x6000_0007,
            ];
            let origin = row[0] ^ keys[0];
            for (&got, key) in row.iter().zip(keys.iter().chain(&keys[..3])) {
                if got ^ key != origin {
                    return Err(invalid());
                }
            }
            origin
        } else {
            let lane = row[0];
            if lane >= width {
                return Err(invalid());
            }
            self.lane[i] = Some(lane);
            let Some(&selected) = row.get(1) else {
                if lane == 0 {
                    self.owner[i] = Some(i);
                }
                return Ok(());
            };
            let bit = 1u32 << lane;
            let all = (1u32 << width) - 1;
            let expected = [
                lane,
                selected,
                selected,
                all,
                0,
                0,
                0,
                1,
                1,
                width,
                lane + 1,
                lane,
                0,
                width - 1,
                bit,
                bit - 1,
                2 * bit - 1,
                all ^ (bit - 1),
                all ^ (2 * bit - 1),
            ];
            if !expected.starts_with(row) {
                return Err(invalid());
            }
            selected ^ 0xabcd_0000
        };
        if leader / 8 != x / 8 {
            return Err(invalid());
        }
        self.owner[i] = Some(leader as usize % 8);
        Ok(())
    }

    fn complete(&mut self, kernel: Kernel, width: u32) -> Check<()> {
        if kernel != Subgroup {
            for leader in self.owner.into_iter().flatten() {
                if self.owner[leader].is_some_and(|other| other != leader)
                    || self.lane[leader].is_some_and(|l| l != 0)
                {
                    return Err(format!("invalid broadcast leader {leader}"));
                }
                self.owner[leader] = Some(leader);
                self.lane[leader] = Some(0);
            }
        }
        let mut counts = [0u32; 8];
        let mut lanes = [0u32; 8];
        let mut partial = None;
        for (id, lane) in self.owner.into_iter().zip(self.lane) {
            let Some(id) = id else {
                // Only one prefix can end between the lane and source IDs.
                if lane.is_some() {
                    partial = lane;
                }
                continue;
            };
            counts[id] += 1;
            if counts[id] > width {
                return Err(format!("overfull subgroup {id}"));
            }
            if let Some(lane) = lane {
                let bit = 1 << lane;
                if lanes[id] & bit != 0 {
                    return Err(format!("duplicate lane {lane} in subgroup {id}"));
                }
                lanes[id] |= bit;
            }
        }
        let seen = counts.iter().filter(|&&n| n != 0).count() as u32;
        let needed = 8 / width;
        if seen > needed {
            return Err("too many subgroup leaders".into());
        }
        if let Some(lane) = partial
            && seen == needed
            && !(0..8).any(|j| counts[j] > 0 && counts[j] < width && lanes[j] & (1 << lane) == 0)
        {
            return Err(format!("no subgroup can contain partial lane {lane}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A deliberately non-linear lane assignment. The first two visible
    // invocations broadcast from rows that may both be outside the range.
    fn subgroup_data(kernel: Kernel, width: u32) -> Vec<u32> {
        let stride = kernel.stride() as usize / 4;
        let mut words = vec![GUARD; 8 * stride];
        for (i, r) in words.chunks_exact_mut(stride).enumerate() {
            let (id, lane, origin) = if width == 4 {
                (
                    i as u32 % 2,
                    [1u32, 2, 0, 0, 2, 3, 3, 1][i],
                    2 + i as u32 % 2,
                )
            } else {
                (0, 7 - i as u32, 7)
            };
            match kernel {
                Subgroup => {
                    r[..5].copy_from_slice(&[width, 8 / width, id, lane, u32::from(lane == 0)])
                }
                Packed => {
                    for (dst, bits) in r.iter_mut().zip([
                        0xff00807f, 0x9876ffff, 0x80007e01, 0x80000000, 0x60000007, 0xff00807f,
                        0x9876ffff, 0x80007e01,
                    ]) {
                        *dst = bits ^ origin;
                    }
                }
                Ballot => {
                    let first = 0xabcd0000 ^ origin;
                    let top = 1 << width;
                    let bit = 1 << lane;
                    r[..19].copy_from_slice(&[
                        lane,
                        first,
                        first,
                        top - 1,
                        0,
                        0,
                        0,
                        1,
                        1,
                        width,
                        lane + 1,
                        lane,
                        0,
                        width - 1,
                        bit,
                        bit - 1,
                        2 * bit - 1,
                        top - bit,
                        top - 2 * bit,
                    ]);
                }
                _ => unreachable!(),
            }
        }
        words
    }

    #[test]
    fn every_subgroup_prefix_accepts_permuted_lanes_and_preserves_padding() {
        for width in [4, 8] {
            for kernel in [Subgroup, Ballot, Packed] {
                let pristine = subgroup_data(kernel, width);
                for range in 1..=kernel.size(1) {
                    let mut data = pristine.clone();
                    data[range as usize / 4..].fill(GUARD);
                    assert_eq!(
                        verify(&data, kernel, 1, range, width, true),
                        Ok(true),
                        "{kernel:?} {width} {range}"
                    );
                    let index = (range as usize - 1) / 4;
                    data[index] ^= 1 << 31;
                    assert!(verify(&data, kernel, 1, range, width, true).is_err());
                }
            }
        }
    }

    #[test]
    fn no_duplicate_lanes_false_elections_or_inconsistent_hidden_leaders() {
        let mut rows = subgroup_data(Subgroup, 4);
        rows[2 * 8 + 4] = 0;
        assert!(verify(&rows, Subgroup, 1, 256, 4, true).is_err());
        rows[2 * 8 + 4] = 1;
        rows[4 * 8 + 3] = 1; // the same subgroup already contains lane one
        assert!(verify(&rows, Subgroup, 1, 256, 4, true).is_err());
        let mut partial = subgroup_data(Ballot, 4);
        partial[2 * 32 + 1..].fill(GUARD);
        assert_eq!(verify(&partial, Ballot, 1, 260, 4, true), Ok(true));
        partial[2 * 32] = 3; // earlier broadcasts already identify row 2 as lane zero
        assert!(verify(&partial, Ballot, 1, 260, 4, true).is_err());
        let mut packed = subgroup_data(Packed, 4);
        packed[16 + 5] ^= 4; // Broadcast and BroadcastFirst must agree for source 0
        assert!(verify(&packed, Packed, 1, 512, 4, true).is_err());
        let mut packed = subgroup_data(Packed, 4);
        packed[3 * 16..].fill(GUARD);
        for word in &mut packed[2 * 16..2 * 16 + 8] {
            *word ^= 2 ^ 4;
        }
        assert!(verify(&packed, Packed, 1, 192, 4, true).is_err());
    }

    #[test]
    fn short_atomic_fields_and_software_differences_are_distinguished() {
        let mut producer = [GUARD; 28];
        producer[0] = 17;
        assert_eq!(verify(&producer, Producer, 1, 7, 4, true), Ok(true));
        producer[1] = GUARD.wrapping_add(7);
        assert!(verify(&producer, Producer, 1, 7, 4, true).is_err());
        assert_eq!(verify(&producer, Producer, 1, 7, 4, false), Ok(false));
        assert_eq!(verify(&producer, Producer, 1, 8, 4, true), Ok(true));
        let mut consumer = Vec::new();
        for x in 0..7 {
            consumer.extend([0x64000000 + x, 0x51000000 + x, GUARD, GUARD]);
        }
        consumer[2] = consumer[0];
        assert_eq!(verify(&consumer, Consumer, 1, 15, 4, true), Ok(true));
        consumer[3] = consumer[1];
        assert!(verify(&consumer, Consumer, 1, 15, 4, true).is_err());
        assert_eq!(verify(&consumer, Consumer, 1, 16, 4, true), Ok(true));
        // Missing writes near a genuine out-of-range store are not strict.
        assert_eq!(verify(&[GUARD; 7], Indexed, 1, 4, 4, false), Ok(false));
        assert!(verify(&[GUARD; 7], Indexed, 1, 28, 4, false).is_err());
        assert_eq!(verify(&[41], Scalar, 1, 4, 4, true), Ok(true));
        assert!(verify(&[41], Scalar, 1, 3, 4, true).is_err());
        assert_eq!(verify(&[GUARD], Scalar, 1, 3, 4, true), Ok(true));
    }

    #[test]
    fn replay_checks_unexecuted_rows_and_short_guard_only_descriptors() {
        let mut words = vec![GUARD; 4 * 7 * 8];
        for x in 0..21u32 {
            let v = x ^ 1;
            let at = x as usize * 8;
            words[at..at + 6].copy_from_slice(&[v, v, v, v + 4, v + 4, v + 4]);
        }
        assert_eq!(verify(&words, Dot, 4, 672, 4, true), Ok(true));
        assert_eq!(verify(&words, Dot, 3, 896, 4, true), Ok(true));
        assert_eq!(verify(&words, Dot, 3, 664, 4, false), Ok(true));
        words[21 * 8] = 1;
        assert!(verify(&words, Dot, 3, 664, 4, false).is_err());
        assert!(verify(&words, Dot, 3, 896, 4, true).is_err());
        assert!(verify(&words, Dot, 0, 672, 4, false).is_err());
        words.fill(GUARD);
        assert_eq!(verify(&words, Dot, 0, 672, 4, false), Ok(true));
        assert!(verify(&words, Dot, 5, 672, 4, false).is_err());
        assert!(verify(&words, Dot, 3, 0, 4, false).is_err());
        assert!(verify(&words, Dot, 3, 897, 4, false).is_err());
    }
}
