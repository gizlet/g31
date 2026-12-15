//! Build address-vmm-{publish,direct,indirect}.comp using glslang 16.7.0
//! -V --target-env vulkan1.2 with and without -g0 -Os. The nonprivate
//! qualifier is on each member so even pointer loads carry the mask.
use g31_compiler::{
    address::{
        self,
        Operation::{self, *},
    },
    visibility,
};

const CASES: [(&[u8], Operation); 6] = [
    (include_bytes!("shaders/address-vmm-publish.spv"), Publish),
    (include_bytes!("shaders/address-vmm-direct.spv"), Direct),
    (include_bytes!("shaders/address-vmm-indirect.spv"), Indirect),
    (
        include_bytes!("shaders/address-vmm-publish-raw.spv"),
        Publish,
    ),
    (include_bytes!("shaders/address-vmm-direct-raw.spv"), Direct),
    (
        include_bytes!("shaders/address-vmm-indirect-raw.spv"),
        Indirect,
    ),
];
fn words(data: &[u8]) -> Vec<u32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn ops(w: &[u32], code: u16) -> impl Iterator<Item = usize> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        while at < w.len() {
            let i = at;
            at += (w[i] >> 16) as usize;
            if w[i] as u16 == code {
                return Some(i);
            }
        }
        None
    })
}
fn op(w: &[u32], code: u16) -> usize {
    ops(w, code).next().unwrap()
}
fn reject(w: &[u32], i: usize, value: u32) {
    let mut wrong = w.to_vec();
    assert_ne!(wrong[i], value);
    wrong[i] = value;
    assert!(
        address::compile(&wrong, "main", &[]).is_err(),
        "word {i}, value {value}"
    );
}

#[test]
fn both_memory_models_require_correct_alignment_and_reject_unhandled_effects() {
    for (bytes, operation) in CASES {
        let w = words(bytes);
        let expected = address::Module {
            op: operation,
            local_x: if operation == Publish { 1 } else { 7 },
        };
        assert_eq!(address::compile(&w, "main", &[]), Ok(expected));
        assert!(visibility::compile(&w, "main", &[]).is_err());
        let model = op(&w, 14);
        assert_eq!(&w[model + 1..model + 3], &[5348, 3]);
        reject(&w, model + 1, 0);
        reject(&w, model + 2, 1);
        let mut plain = w.clone();
        let mut count = 0;
        for (opcode, n) in [(61, 6), (62, 5)] {
            for i in ops(&w, opcode).filter(|&i| w[i] >> 16 == n) {
                let at = i + n as usize - 2;
                assert_eq!(w[at], 0x22);
                assert!(matches!(w[at + 1], 4 | 8));
                for unsupported in [0, 1, 0x20, 0x23, 0x2a, 0x32, 0x3a, u32::MAX] {
                    reject(&w, at, unsupported);
                }
                reject(&w, at + 1, w[at + 1] ^ 12);
                plain[at] = 2;
                count += 1;
            }
        }
        assert_eq!(count, if operation == Indirect { 4 } else { 2 });
        assert_eq!(address::compile(&plain, "main", &[]), Ok(expected));

        // GLSL450 cannot consume Vulkan-only memory operand bits.
        let cap = ops(&w, 17).find(|&i| w[i + 1] == 5345).unwrap();
        for (mut source, allowed) in [(w.clone(), false), (plain, true)] {
            source.drain(cap..cap + 2);
            assert!(address::compile(&source, "main", &[]).is_err());
            let memory = op(&source, 14);
            source[memory + 2] = 1;
            assert_eq!(address::compile(&source, "main", &[]).is_ok(), allowed);
        }
        for c in ops(&w, 17) {
            reject(&w, c + 1, 5346);
        }
        // A barrier is never implicit in any of the three address jobs.
        let mut extra = w.clone();
        let end = op(&w, 253);
        let id = w[op(&w, 43) + 2];
        extra.splice(end..end, [3 << 16 | 225, id, id]);
        assert!(address::compile(&extra, "main", &[]).is_err());
    }
}

fn extension(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let mut out = words(&bytes);
    out.insert(0, ((out.len() as u32 + 1) << 16) | 10);
    out
}

#[test]
fn older_physical_vulkan_modules_require_both_khr_declarations() {
    let physical = extension("SPV_KHR_physical_storage_buffer");
    let vulkan = extension("SPV_KHR_vulkan_memory_model");
    for (bytes, _) in CASES {
        let mut w = words(bytes);
        let expected = address::compile(&w, "main", &[]).unwrap();
        w[1] = 0x10400;
        let at = op(&w, 11);
        for pair in [[&physical, &vulkan], [&vulkan, &physical]] {
            let mut input = w.clone();
            input.splice(at..at, pair[0].iter().copied());
            assert!(address::compile(&input, "main", &[]).is_err());
            input.splice(at..at, pair[1].iter().copied());
            assert_eq!(address::compile(&input, "main", &[]), Ok(expected));
            input.splice(at..at, pair[0].iter().copied());
            assert!(address::compile(&input, "main", &[]).is_err());
        }
    }
}
