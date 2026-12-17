//! Two counterfactual schedules for one run of homogeneous local passes.
//! This only chooses which existing admission test to try. It never keeps
//! commands, postpones a drain or authorizes a submission.
use super::Target;

#[derive(Clone, Copy, Default)]
struct Schedule {
    open: [usize; 2],
    emitted: u64,
}

impl Schedule {
    fn total(self) -> Option<u64> {
        self.emitted
            .checked_add(u64::from(self.open[0] != 0) + u64::from(self.open[1] != 0))
    }

    fn push(&mut self, slot: usize, limit: usize) -> Option<()> {
        if self.open[slot] == limit {
            // A capacity drain submits both open targets. Independent
            // per-target ceil divisions would miss a partly filled peer.
            self.emitted = self.total()?;
            self.open = [0; 2];
        }
        self.open[slot] += 1;
        Some(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Learn,
    Sealed,
    Replay,
}

#[derive(Clone, Copy)]
struct Run<C> {
    first: Target,
    second: Option<Target>,
    seen_second: bool,
    cost: C,
    limits: [usize; 2],
    plans: [Schedule; 2],
    phase: Phase,
    clip: bool,
}

impl<C: Copy + Eq> Run<C> {
    fn new(first: Target, cost: C, limits: [usize; 2]) -> Self {
        Self {
            first,
            second: None,
            seen_second: false,
            cost,
            limits,
            plans: Default::default(),
            phase: Phase::Learn,
            clip: limits[1] > limits[0],
        }
    }

    fn record(&mut self, next: Target, cost: C, limits: [usize; 2]) -> Option<bool> {
        let same = self.cost == cost && self.limits == limits;
        if self.phase == Phase::Sealed {
            if !same || next != self.first && self.second != Some(next) {
                *self = Self::new(next, cost, limits);
            } else {
                // An odd number of passes can reverse the first target.
                if next != self.first {
                    self.second = Some(self.first);
                    self.first = next;
                }
                self.phase = Phase::Replay;
                self.seen_second = false;
            }
        } else if !same {
            return None;
        }

        let slot = if self.first == next {
            0
        } else {
            if self.second.is_none()
                && self.phase == Phase::Learn
                && self.first.outputs.independent(next.outputs)
            {
                self.second = Some(next);
            }
            if self.second != Some(next) {
                return None;
            }
            self.seen_second = true;
            1
        };
        for (plan, limit) in self.plans.iter_mut().zip(limits) {
            plan.push(slot, limit)?;
        }
        Some(self.clip)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Burst<C> {
    run: Option<Run<C>>,
    invalid: bool,
}

impl<C> Default for Burst<C> {
    fn default() -> Self {
        Self {
            run: None,
            invalid: false,
        }
    }
}

impl<C: Copy + Eq> Burst<C> {
    /// Observe once per complete application pass on a tentative copy,
    /// committing that copy only after the pass has been accepted.
    pub(super) fn observe(
        &mut self,
        target: Target,
        cost: C,
        ordinary: usize,
        clipped: usize,
    ) -> bool {
        if self.invalid {
            return false;
        }
        if ordinary >= 2 && clipped >= ordinary {
            let limits = [ordinary, clipped];
            let run = self
                .run
                .get_or_insert_with(|| Run::new(target, cost, limits));
            if let Some(clip) = run.record(target, cost, limits) {
                return clip;
            }
        }
        self.invalidate();
        false
    }

    /// A new external boundary ends an observation window. Internal
    /// capacity drains keep both simulations running. Empty seals are inert.
    pub(super) fn seal(&mut self) {
        self.invalid = false;
        let Some(run) = &mut self.run else {
            return;
        };
        if run.phase == Phase::Sealed {
            return;
        }
        if !run.seen_second {
            run.second = None;
        }
        let [base, clipped] = run.plans.map(Schedule::total);
        run.clip = matches!((base, clipped), (Some(a), Some(b)) if b < a);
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
    fn both_capacity_simulations_match_an_offline_partition_including_uneven_peers() {
        let targets = [target(3), target(8)];
        for len in 1..=10 {
            for bits in 0..(1 << len) {
                let trace = (0..len)
                    .map(|i| ((bits >> i) & 1) as u8)
                    .collect::<Vec<_>>();
                let swap = usize::from(trace.contains(&0) && trace.contains(&1));
                for a in 2..=6 {
                    for b in a..=7 {
                        let mut burst = Burst::default();
                        for &v in &trace {
                            assert_eq!(burst.observe(targets[v as usize], 17, a, b), a < b);
                        }
                        let expected = [offline(&trace, a), offline(&trace, b)];
                        assert_eq!(
                            burst.run.unwrap().plans.map(Schedule::total),
                            expected.map(Some)
                        );
                        burst.seal();
                        burst.seal();
                        for &v in &trace {
                            assert_eq!(
                                burst.observe(targets[v as usize ^ swap], 17, a, b),
                                expected[1] < expected[0]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn an_entire_window_is_forecast_once_then_relearned_after_an_external_boundary() {
        let targets = [target(3), target(8)];
        let mut burst = Burst::default();
        for (len, clip) in [(12, true), (10, false), (12, true), (19, false), (12, true)] {
            for i in 0..len {
                assert_eq!(burst.observe(targets[i % 2], 31, 4, 5), clip);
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
                assert!(burst.observe(t, 1, 4, 5));
            }
            assert!(!burst.observe(next, cost, limits[0], limits[1]));
            assert!(!burst.observe(a, 1, 4, 5));
            burst.seal();
            assert!(burst.observe(a, 1, 4, 5));
            burst.invalidate();
            assert!(!burst.observe(b, 1, 4, 5));
            burst.seal();
            assert!(burst.observe(b, 1, 4, 5));
        }
    }

    #[test]
    fn new_generations_and_unseen_peers_cannot_inherit_a_stale_policy() {
        let a = target(3);
        let b = target(8);
        let mut burst = Burst::default();
        assert!(burst.observe(a, 1, 4, 5));
        burst.seal();
        for (t, cost, limits) in [(target(5), 1, [4, 5]), (a, 2, [4, 5]), (a, 1, [3, 5])] {
            let mut trial = burst;
            assert!(trial.observe(t, cost, limits[0], limits[1]));
        }
        assert!(!burst.observe(a, 1, 4, 5));
        assert!(!burst.observe(b, 1, 4, 5));
        burst.seal();
        assert!(burst.observe(a, 1, 4, 5));
        assert!(burst.observe(b, 1, 4, 5));
        burst.seal();
        assert!(!burst.observe(b, 1, 4, 5));
        burst.seal();
        assert!(burst.observe(a, 1, 4, 5));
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
            assert!(burst.observe(a, 1, 2, 3));
            assert!(!burst.observe(conflict, 1, 2, 3));
            assert!(burst.run.is_none());
        }
        let mut burst = Burst::default();
        assert!(burst.observe(a, 1, 2, 3));
        burst.run.as_mut().unwrap().plans[0].emitted = u64::MAX;
        burst.seal();
        assert!(!burst.observe(a, 1, 2, 3));
    }
}
