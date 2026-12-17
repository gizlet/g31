//! Compare all applicable bounds for one run of homogeneous local passes.
//! This only chooses which existing admission test to try. It never keeps
//! commands, postpones a drain or authorizes a submission.
use super::{Target, lane::MAX_TARGETS};
const _: () = assert!(MAX_TARGETS <= u32::BITS as usize);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Bound {
    Ordinary,
    Clipped,
    Corners,
}

impl Bound {
    fn initial(limits: [usize; 3]) -> Self {
        // Don't change the original first-window choice without evidence.
        if limits[1] > limits[0] {
            Self::Clipped
        } else {
            Self::Ordinary
        }
    }

    fn choose(plans: [Schedule; 3]) -> Self {
        // Keep the earliest (least expansive) policy on equal totals. In
        // particular, a larger limit can just create a short tail without
        // saving a single hardware pass.
        match plans.map(Schedule::total) {
            [Some(a), Some(b), Some(c)] if c < a.min(b) => Self::Corners,
            [Some(a), Some(b), Some(_)] if b < a => Self::Clipped,
            _ => Self::Ordinary,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Schedule {
    open: [u8; MAX_TARGETS],
    occupied: u32,
    emitted: u64,
}

impl Schedule {
    fn total(self) -> Option<u64> {
        self.emitted
            .checked_add(u64::from(self.occupied.count_ones()))
    }

    fn push(&mut self, slot: usize, limit: usize, segmented: bool) -> Option<()> {
        if usize::from(self.open[slot]) == limit {
            if segmented {
                // At a per-target split the other partially filled
                // targets remain open. Global pressure seals the window.
                self.emitted = self.emitted.checked_add(1)?;
                self.open[slot] = 0;
            } else {
                self.emitted = self.total()?;
                self.open.fill(0);
                self.occupied = 0;
            }
        }
        self.open[slot] = self.open[slot].checked_add(1)?;
        self.occupied |= 1 << slot;
        Some(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Learn,
    Sealed,
    Replay,
}

#[cfg_attr(test, derive(Clone))]
struct Run<C> {
    first: Target,
    second: Option<Target>,
    // Two alternating targets need no allocation. Extra identities
    // are retained across matching windows, never resource references.
    more: Vec<Target>,
    seen: u32,
    previous: u32,
    cost: C,
    limits: [usize; 3],
    plans: [Schedule; 3],
    phase: Phase,
    bound: Bound,
}

impl<C: Copy + Eq> Run<C> {
    fn new(first: Target, cost: C, limits: [usize; 3]) -> Self {
        Self {
            first,
            second: None,
            more: Vec::new(),
            seen: 0,
            previous: 0,
            cost,
            limits,
            plans: Default::default(),
            phase: Phase::Learn,
            bound: Bound::initial(limits),
        }
    }

    fn targets(&self) -> impl Iterator<Item = Target> + '_ {
        std::iter::once(self.first)
            .chain(self.second)
            .chain(self.more.iter().copied())
    }

    fn record(
        &mut self,
        next: Target,
        cost: C,
        limits: [usize; 3],
        max_targets: usize,
        segmented: bool,
    ) -> Option<Bound> {
        let same = self.cost == cost && self.limits == limits;
        let mut slot = self.targets().position(|t| t == next);
        let prior = slot.is_some_and(|i| self.previous & (1 << i) != 0);
        if self.phase == Phase::Sealed {
            if !same || !prior {
                *self = Self::new(next, cost, limits);
                slot = Some(0);
            } else {
                self.phase = Phase::Replay;
            }
        } else if !same || self.phase == Phase::Replay && !prior {
            return None;
        }

        let slot = if let Some(index) = slot {
            if index >= max_targets {
                return None;
            }
            index
        } else {
            let index = self.targets().count();
            if index >= max_targets || !self.targets().all(|t| t.outputs.independent(next.outputs))
            {
                return None;
            }
            if index == 1 {
                self.second = Some(next);
            } else {
                self.more.try_reserve(1).ok()?;
                self.more.push(next);
            }
            index
        };
        self.seen |= 1 << slot;
        for (plan, limit) in self.plans.iter_mut().zip(limits) {
            plan.push(slot, limit, segmented)?;
        }
        Some(self.bound)
    }
}

#[cfg_attr(test, derive(Clone))]
pub(super) struct Burst<C> {
    run: Option<Run<C>>,
    invalid: bool,
    segmented: bool,
}

impl<C> Default for Burst<C> {
    fn default() -> Self {
        Self {
            run: None,
            invalid: false,
            segmented: false,
        }
    }
}

impl<C: Copy + Eq> Burst<C> {
    pub(super) fn new(segmented: bool) -> Self {
        Self {
            segmented,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(super) fn observe(&mut self, target: Target, cost: C, limits: [usize; 3]) -> Bound {
        self.observe_up_to(target, cost, limits, 2)
    }

    /// The caller returns the prediction to the context only when
    /// the complete application pass has been accepted.
    pub(super) fn observe_up_to(
        &mut self,
        target: Target,
        cost: C,
        limits: [usize; 3],
        max_targets: usize,
    ) -> Bound {
        if self.invalid {
            return Bound::Ordinary;
        }
        if limits[0] >= 2 && limits.is_sorted() && (2..=MAX_TARGETS).contains(&max_targets) {
            let run = self
                .run
                .get_or_insert_with(|| Run::new(target, cost, limits));
            if let Some(bound) = run.record(target, cost, limits, max_targets, self.segmented) {
                return bound;
            }
        }
        self.invalidate();
        Bound::Ordinary
    }

    /// A new external boundary ends an observation window. Internal
    /// capacity drains keep all simulations running. Empty seals are inert.
    pub(super) fn seal(&mut self) {
        self.invalid = false;
        let Some(run) = &mut self.run else {
            return;
        };
        if run.phase == Phase::Sealed {
            return;
        }
        run.previous = std::mem::take(&mut run.seen);
        run.bound = Bound::choose(run.plans);
        run.plans = Default::default();
        run.phase = Phase::Sealed;
    }

    /// No suffix of an inconsistent run may become the next prediction.
    pub(super) fn invalidate(&mut self) {
        self.run = None;
        self.invalid = true;
    }
}

#[cfg(test)]
mod tests {
    use super::super::Outputs;
    use super::*;

    fn target(n: u64) -> Target {
        Target {
            outputs: Outputs {
                file: 1,
                color: n,
                depth: Some(n + 1),
            },
            generation: n,
            depth_generation: Some(n + 1),
            size: [320, 240],
            offset: 0,
            stride: 1280,
            aspects: (true, true),
        }
    }

    // Independently split the immutable trace immediately before the
    // (capacity+1)-th occurrence of either target in each remaining suffix.
    fn offline(mut trace: &[u8], cap: usize) -> u64 {
        let mut result = 0;
        while !trace.is_empty() {
            let end = [0, 1]
                .into_iter()
                .filter_map(|v| {
                    trace
                        .iter()
                        .enumerate()
                        .filter(|(_, x)| **x == v)
                        .nth(cap)
                        .map(|(i, _)| i)
                })
                .min()
                .unwrap_or(trace.len());
            let (front, rest) = trace.split_at(end);
            result += 1 + u64::from(front.iter().any(|v| *v != front[0]));
            trace = rest;
        }
        result
    }

    #[test]
    fn all_limits_match_independent_splits_and_preserve_the_smaller_on_ties() {
        let targets = [target(3), target(8)];
        for len in 1..=10 {
            for bits in 0..(1 << len) {
                let trace = (0..len)
                    .map(|i| ((bits >> i) & 1) as u8)
                    .collect::<Vec<_>>();
                let swap = usize::from(trace.contains(&0) && trace.contains(&1));
                let costs = [2, 3, 4, 5, 6, 7].map(|limit| offline(&trace, limit));
                for a in 2..=6 {
                    for b in a..=7 {
                        for c in b..=7 {
                            let limits = [a, b, c];
                            let mut burst = Burst::default();
                            for &v in &trace {
                                assert_eq!(
                                    burst.observe(targets[v as usize], 17, limits),
                                    if a < b {
                                        Bound::Clipped
                                    } else {
                                        Bound::Ordinary
                                    }
                                );
                            }
                            let totals = limits.map(|limit| costs[limit - 2]);
                            assert_eq!(
                                burst.run.as_ref().unwrap().plans.map(Schedule::total),
                                totals.map(Some)
                            );
                            let best = totals
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, count)| *count)
                                .unwrap()
                                .0;
                            burst.seal();
                            burst.seal();
                            for &v in &trace {
                                assert_eq!(
                                    burst.observe(targets[v as usize ^ swap], 17, limits),
                                    [Bound::Ordinary, Bound::Clipped, Bound::Corners][best]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn retained_targets_select_the_lowest_total_and_forget_absent_writers() {
        let targets: [_; MAX_TARGETS] = std::array::from_fn(|i| target(2 * i as u64 + 1));
        for count in 3..=MAX_TARGETS {
            let mut b = Burst::default();
            for &t in targets[..count].iter().cycle().take(6 * count) {
                assert_eq!(b.observe_up_to(t, 1, [4, 5, 6], count), Bound::Clipped);
            }
            let n = count as u64;
            let plans = b.run.as_ref().unwrap().plans.map(Schedule::total);
            assert_eq!(plans, [Some(2 * n), Some(2 * n), Some(n)]);
            b.seal();
            // The order may change. Do not lend this prediction to a
            // target absent from the most recently completed window.
            for &t in targets[1..count].iter().rev() {
                assert_eq!(b.observe_up_to(t, 1, [4, 5, 6], count), Bound::Corners);
            }
            b.seal();
            assert_eq!(
                b.observe_up_to(targets[1], 1, [4, 5, 6], count),
                Bound::Ordinary
            );
            assert_eq!(
                b.observe_up_to(targets[0], 1, [4, 5, 6], count),
                Bound::Ordinary
            );
            assert!(b.invalid);
        }
    }

    #[test]
    fn a_retained_identity_cannot_exceed_the_cap_or_alias_an_earlier_plane() {
        for (next, limit) in [
            (target(9), 4),
            (target(6), 6),
            (
                Target {
                    generation: 7,
                    ..target(5)
                },
                6,
            ),
            (
                Target {
                    offset: 64,
                    ..target(5)
                },
                6,
            ),
        ] {
            let mut b = Burst::default();
            for i in [1, 3, 5, 7] {
                assert_eq!(
                    b.observe_up_to(target(i), 1, [4, 5, 6], limit),
                    Bound::Clipped
                );
            }
            assert_eq!(b.observe_up_to(next, 1, [4, 5, 6], limit), Bound::Ordinary);
            assert!(b.invalid && b.run.is_none());
            b.seal();
            assert_eq!(b.observe_up_to(next, 1, [4, 5, 6], limit), Bound::Clipped);
        }
    }

    #[test]
    fn a_full_segment_does_not_charge_partially_filled_neighbours_twice() {
        let [a, b] = [target(1), target(3)];
        let sequence = [a, a, a, a, a, b, a, a, a, b, a];
        for (segmented, totals, next) in [
            (false, [4, 4, 4], Bound::Ordinary),
            (true, [4, 3, 3], Bound::Clipped),
        ] {
            let mut history = Burst::new(segmented);
            for t in sequence {
                history.observe(t, 1, [4, 5, 6]);
            }
            assert_eq!(
                history.run.as_ref().unwrap().plans.map(Schedule::total),
                totals.map(Some)
            );
            history.seal();
            assert_eq!(history.observe(a, 1, [4, 5, 6]), next);
        }
    }

    #[test]
    fn keep_the_intermediate_capacity_when_a_longer_batch_only_moves_the_tail() {
        let targets = [target(3), target(8)];
        for (len, splits, choice) in [
            (6, [2, 2, 2], Bound::Ordinary),
            (12, [4, 4, 2], Bound::Corners),
            (20, [6, 4, 4], Bound::Clipped),
            (23, [6, 6, 4], Bound::Corners),
            (24, [6, 6, 4], Bound::Corners),
            (26, [8, 6, 6], Bound::Clipped),
        ] {
            let mut b = Burst::default();
            for i in 0..len {
                assert_eq!(b.observe(targets[i % 2], 1, [4, 5, 6]), Bound::Clipped);
            }
            assert_eq!(
                b.run.as_ref().unwrap().plans.map(Schedule::total),
                splits.map(Some)
            );
            b.seal();
            for i in 0..len {
                assert_eq!(b.observe(targets[(len + i) % 2], 1, [4, 5, 6]), choice);
            }
        }
    }

    #[test]
    fn an_entire_window_is_forecast_once_then_relearned_after_an_external_boundary() {
        let targets = [target(3), target(8)];
        let mut burst = Burst::default();
        for (len, clip) in [(12, true), (10, false), (12, true), (19, false), (12, true)] {
            for i in 0..len {
                assert_eq!(
                    burst.observe(targets[i % 2], 31, [4, 5, 5]),
                    if clip {
                        Bound::Clipped
                    } else {
                        Bound::Ordinary
                    }
                );
            }
            burst.seal();
        }
    }

    #[test]
    fn aliases_cost_changes_and_a_third_target_discard_the_entire_partial_history() {
        let a = target(3);
        let b = target(8);
        for (next, cost, limits) in [
            (target(16), 1, [4, 5]),
            (Target { generation: 7, ..a }, 1, [4, 5]),
            (
                Target {
                    depth_generation: Some(7),
                    ..a
                },
                1,
                [4, 5],
            ),
            (Target { offset: 64, ..a }, 1, [4, 5]),
            (
                Target {
                    outputs: Outputs {
                        depth: b.outputs.depth,
                        ..a.outputs
                    },
                    ..a
                },
                1,
                [4, 5],
            ),
            (a, 2, [4, 5]),
            (b, 1, [3, 5]),
            (b, 1, [4, 6]),
            (a, 1, [1, 1]),
            (b, 1, [5, 4]),
        ] {
            let mut burst = Burst::default();
            for t in [a, b] {
                assert_eq!(burst.observe(t, 1, [4, 5, 5]), Bound::Clipped);
            }
            assert_eq!(
                burst.observe(next, cost, [limits[0], limits[1], limits[1]]),
                Bound::Ordinary
            );
            assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Ordinary);
            burst.seal();
            assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Clipped);
            burst.invalidate();
            assert_eq!(burst.observe(b, 1, [4, 5, 5]), Bound::Ordinary);
            burst.seal();
            assert_eq!(burst.observe(b, 1, [4, 5, 5]), Bound::Clipped);
        }
    }

    #[test]
    fn new_generations_and_unseen_peers_cannot_inherit_a_stale_policy() {
        let a = target(3);
        let b = target(8);
        let mut burst = Burst::default();
        assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Clipped);
        burst.seal();
        for (t, cost, limits) in [(target(5), 1, [4, 5]), (a, 2, [4, 5]), (a, 1, [3, 5])] {
            let mut trial = burst.clone();
            assert_eq!(
                trial.observe(t, cost, [limits[0], limits[1], limits[1]]),
                Bound::Clipped
            );
        }
        assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Ordinary);
        assert_eq!(burst.observe(b, 1, [4, 5, 5]), Bound::Ordinary);
        burst.seal();
        assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Clipped);
        assert_eq!(burst.observe(b, 1, [4, 5, 5]), Bound::Clipped);
        burst.seal();
        assert_eq!(burst.observe(b, 1, [4, 5, 5]), Bound::Ordinary);
        burst.seal();
        assert_eq!(burst.observe(a, 1, [4, 5, 5]), Bound::Clipped);
    }

    #[test]
    fn changes_in_the_third_estimate_alone_reset_a_previous_win() {
        let a = target(3);
        let b = target(8);
        let three = [4, 5, 6];
        let mut t = Burst::default();
        for x in [a, b].into_iter().cycle().take(24) {
            assert_eq!(t.observe(x, (50, 40, 30), three), Bound::Clipped);
        }
        t.seal();
        let mut test = t.clone();
        assert_eq!(test.observe(a, (50, 40, 31), three), Bound::Clipped);
        let mut test = t.clone();
        assert_eq!(test.observe(a, (50, 40, 30), [4, 5, 5]), Bound::Clipped);
        for (next, cost, limits) in [
            (b, (50, 40, 31), three),
            (b, (50, 40, 30), [4, 5, 7]),
            (b, (50, 40, 30), [4, 5, 4]),
            (
                Target {
                    generation: 100,
                    ..b
                },
                (50, 40, 30),
                three,
            ),
        ] {
            let mut test = t.clone();
            assert_eq!(test.observe(a, (50, 40, 30), three), Bound::Corners);
            assert_eq!(test.observe(next, cost, limits), Bound::Ordinary);
            assert_eq!(test.observe(b, (50, 40, 30), three), Bound::Ordinary);
            test.seal();
            assert_eq!(test.observe(a, (50, 40, 30), three), Bound::Clipped);
        }
    }

    #[test]
    fn a_conflicting_second_attachment_or_overflow_cannot_manufacture_a_saving() {
        let a = target(3);
        for conflict in [
            target(4),
            Target {
                outputs: Outputs {
                    file: 7,
                    ..target(7).outputs
                },
                ..target(7)
            },
            Target { stride: 2048, ..a },
            Target {
                aspects: (true, false),
                ..a
            },
        ] {
            let mut burst = Burst::default();
            assert_eq!(burst.observe(a, 1, [2, 3, 3]), Bound::Clipped);
            assert_eq!(burst.observe(conflict, 1, [2, 3, 3]), Bound::Ordinary);
            assert!(burst.run.is_none());
        }
        let mut burst = Burst::default();
        assert_eq!(burst.observe(a, 1, [2, 3, 3]), Bound::Clipped);
        burst.run.as_mut().unwrap().plans[0].emitted = u64::MAX;
        burst.seal();
        assert_eq!(burst.observe(a, 1, [2, 3, 3]), Bound::Ordinary);
    }
}
