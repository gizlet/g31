//! What a version of a shader takes to run, as far as its instructions tell. This only
//! serves to choose between versions of the same shader.
use super::*;
use g31_bifrost::isa::Place;

/// How often a loop goes round. Nobody knows, but all versions have the same loops.
const ROUNDS: f32 = 8.0;

/// Measured in instructions of the arithmetic units.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::glsl::graphics) struct Cost {
    pub all: f32,
    /// The part for loads from the private memory of a thread and stores to it.
    pub memory: f32,
}

impl Cost {
    /// `bytes` is the size of the private memory. There are hundreds of threads, and as
    /// soon as the memory of all of them does not fit into the cache any more, each access
    /// takes many times longer.
    pub fn of(ops: &[Op], bytes: u32) -> Self {
        let access = match bytes {
            0..=64 => 4.0,
            65..=128 => 8.0,
            129..=256 => 20.0,
            _ => 45.0,
        };
        let mut rounds = vec![1.0; ops.len()];
        for (from, to) in loops(ops) {
            rounds[from..to].iter_mut().for_each(|n| *n *= ROUNDS);
        }
        let mut cost = Self::default();
        for (op, rounds) in ops.iter().zip(rounds) {
            let private = matches!(
                op,
                Op::ThreadLocal { .. }
                    | Op::Memory {
                        place: Place::Private,
                        ..
                    }
            );
            match op {
                _ if private => cost.memory += access * rounds,
                Op::Label(_) => {}
                _ => cost.all += rounds,
            }
        }
        cost.all += cost.memory;
        cost
    }

    /// Whether another version can be worth the time to make it: much of the time goes to
    /// values that leave their registers and come back, in a loop perhaps.
    pub fn is_high(&self) -> bool {
        self.memory > 500.0 && self.memory > self.all / 4.0
    }
}

/// The instructions from the label of each loop to the last jump back to it.
fn loops(ops: &[Op]) -> Vec<(usize, usize)> {
    let mut labels = std::collections::HashMap::new();
    let mut found: Vec<(usize, usize)> = Vec::new();
    for (at, op) in ops.iter().enumerate() {
        let target = match *op {
            Op::Label(id) => {
                labels.insert(id, at);
                continue;
            }
            Op::BranchIfZero { target, .. }
            | Op::BranchIfAll { target, .. }
            | Op::Jump { target } => target,
            _ => continue,
        };
        let Some(&from) = labels.get(&target) else {
            continue;
        };
        match found.iter_mut().find(|l| l.0 == from) {
            Some(known) => known.1 = at + 1,
            None => found.push((from, at + 1)),
        }
    }
    found
}
