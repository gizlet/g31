//! The threads of a workgroup and the memory that they share.
use super::super::Deed;
use g31_bifrost::{atomic::Operation, isa::Place};
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

/// Where the hardware puts the memory of a workgroup.
pub(super) const SHARED: u32 = 0x9000_0000;

/// What all threads of a workgroup see.
pub(in crate::glsl::graphics) struct Team {
    /// Words of the buffers by their address, and those of the workgroup.
    pub global: Mutex<HashMap<u32, u32>>,
    pub shared: Mutex<Vec<u32>>,
    threads: u32,
    /// Threads that wait, and how often all have been there.
    waiting: Mutex<(u32, u32)>,
    complete: Condvar,
}

#[derive(Clone)]
pub(in crate::glsl::graphics) struct Thread {
    team: Arc<Team>,
    /// What the hardware puts into r55 and the registers behind it.
    pub words: [u32; 8],
}

impl Team {
    pub fn new(global: HashMap<u32, u32>, shared_bytes: u32, threads: u32) -> Arc<Self> {
        Arc::new(Self {
            global: Mutex::new(global),
            shared: Mutex::new(vec![0x7fc0_dead; shared_bytes.div_ceil(4) as usize]),
            threads,
            waiting: Mutex::default(),
            complete: Condvar::new(),
        })
    }
}

impl Thread {
    /// All threads of the workgroup `group`.
    pub fn all(team: &Arc<Team>, size: [u32; 3], group: [u32; 3]) -> Vec<Self> {
        let mut threads = Vec::new();
        for z in 0..size[2] {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let [a, b, c] = group;
                    let global = [a * size[0] + x, b * size[1] + y, c * size[2] + z];
                    threads.push(Self {
                        team: team.clone(),
                        words: [x | y << 16, z, a, b, c, global[0], global[1], global[2]],
                    });
                }
            }
        }
        threads
    }

    /// Go on when all threads are here.
    pub fn wait(&self) {
        let mut waiting = self.team.waiting.lock().unwrap();
        waiting.0 += 1;
        if waiting.0 == self.team.threads {
            *waiting = (0, waiting.1 + 1);
            self.team.complete.notify_all();
            return;
        }
        let round = waiting.1;
        let limit = Duration::from_secs(20);
        let others = self
            .team
            .complete
            .wait_timeout_while(waiting, limit, |w| w.1 == round);
        assert!(
            !others.unwrap().1.timed_out(),
            "the other threads do not come"
        );
    }

    /// The operands of `deed` are in `data`. Returns what comes back.
    pub fn act(&self, deed: Deed, place: Place, address: u32, data: Vec<u32>) -> [u32; 4] {
        let mut found = [0; 4];
        let words = match deed {
            Deed::Fence => return found,
            Deed::Barrier => {
                self.wait();
                return found;
            }
            Deed::Load(words) | Deed::Store(words) => words,
            Deed::Change(_) => 1,
        };
        assert!(address.is_multiple_of(4), "address of a word");
        let mut global = self.team.global.lock().unwrap();
        let mut shared = self.team.shared.lock().unwrap();
        for k in 0..u32::from(words) {
            let at = address + 4 * k;
            let word = match place {
                Place::Global => global
                    .get_mut(&at)
                    .unwrap_or_else(|| panic!("{at:#x} is outside of all buffers")),
                Place::Workgroup => &mut shared[at as usize / 4],
                Place::Private => panic!("no other thread sees this"),
            };
            let old = *word;
            found[k as usize] = old;
            match deed {
                Deed::Store(_) => *word = data[k as usize],
                // The new word comes in front of the one to compare.
                Deed::Change(Operation::CompSwap) if old != data[1] => {}
                Deed::Change(op) => *word = op.of(old, data[0]),
                _ => {}
            }
        }
        found
    }
}
