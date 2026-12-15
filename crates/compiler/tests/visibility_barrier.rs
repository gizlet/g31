//! Move the fixture's visibility semantics to an explicit OpMemoryBarrier.
//! The original address and atomic value must survive the transformation.
use g31_compiler::visibility::{Module, compile};

const CASES: [(&[u8], bool, bool); 4] = [
    (
        include_bytes!("shaders/visibility-producer.spv"),
        true,
        true,
    ),
    (
        include_bytes!("shaders/visibility-consumer.spv"),
        false,
        true,
    ),
    (
        include_bytes!("shaders/visibility-producer-family-raw.spv"),
        true,
        false,
    ),
    (
        include_bytes!("shaders/visibility-consumer-family-raw.spv"),
        false,
        false,
    ),
];
fn instructions(w: &[u32]) -> impl Iterator<Item = usize> + '_ {
    let mut i = 5;
    std::iter::from_fn(move || {
        let start = i;
        let n = (*w.get(i)? >> 16) as usize;
        i += n;
        Some(start)
    })
}
fn find(w: &[u32], op: u16) -> usize {
    instructions(w).find(|&i| w[i] as u16 == op).unwrap()
}
fn variant(
    w: &[u32],
    before: bool,
    atomic_semantics: u32,
    barrier_semantics: u32,
    scope: u32,
) -> Vec<u32> {
    let mut result = w.to_vec();
    let atomic = find(w, 234);
    let uint = w[atomic + 1];
    let first = w[3];
    result[3] += 3;
    result[atomic + 5] = first;
    let at = if before { atomic } else { atomic + 7 };
    result.splice(at..at, [3 << 16 | 225, first + 1, first + 2]);
    let declarations = find(w, 54);
    result.splice(
        declarations..declarations,
        [
            4 << 16 | 43,
            uint,
            first,
            atomic_semantics,
            4 << 16 | 43,
            uint,
            first + 1,
            scope,
            4 << 16 | 43,
            uint,
            first + 2,
            barrier_semantics,
        ],
    );
    result
}

#[test]
fn explicit_release_before_the_atomic_and_acquire_after_it_preserve_publication() {
    for (bytes, producer, device_scope) in CASES {
        let w: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let module = Module {
            producer,
            device_scope,
            set: 0,
            binding: 0,
            local_x: 7,
        };
        let (ordered, complete) = if producer {
            (0x44, 0x2044)
        } else {
            (0x42, 0x4042)
        };
        let scope = if device_scope { 1 } else { 5 };
        for order in [0, ordered, complete] {
            let explicit = variant(&w, producer, order, complete, scope);
            assert_eq!(compile(&explicit, "main", &[]), Ok(module));
            let mut duplicate = explicit.clone();
            let barrier = find(&explicit, 225);
            duplicate.splice(
                barrier..barrier,
                explicit[barrier..barrier + 3].iter().copied(),
            );
            assert!(compile(&duplicate, "main", &[]).is_err());
            assert!(compile(&variant(&w, !producer, order, complete, scope), "main", &[]).is_err());
            for other in [0, 2, 3, 4, 6 - scope] {
                assert!(
                    compile(&variant(&w, producer, order, complete, other), "main", &[]).is_err()
                );
            }
            // No missing Make bit, unrelated storage, stronger order, or
            // control barrier can be folded into this single-scope kernel.
            for bit in 0..32 {
                let wrong = variant(&w, producer, order, complete ^ (1 << bit), scope);
                assert!(compile(&wrong, "main", &[]).is_err(), "bit {bit}");
            }
            let mut control = explicit.clone();
            control[barrier] = 4 << 16 | 224;
            control.insert(barrier + 1, explicit[barrier + 1]);
            assert!(compile(&control, "main", &[]).is_err());
        }
        for bad in [0x40, 0x48, 0x6048, 0x8048, u32::MAX] {
            assert!(compile(&variant(&w, producer, bad, complete, scope), "main", &[]).is_err());
        }
    }
}
