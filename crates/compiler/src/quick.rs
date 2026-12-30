//! Maps for keys that are a few numbers, or names in a shader. They are looked
//! up for every node of a graph, and the hash of the standard library takes
//! longer than the rest of the lookup.
use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
};

pub(crate) type Map<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;
pub(crate) type Set<K> = HashSet<K, BuildHasherDefault<Quick>>;

/// Multiplies by an odd number, whose upper bits depend on all of the key.
#[derive(Default)]
pub(crate) struct Quick(u64);

impl Quick {
    fn add(&mut self, word: u64) {
        self.0 = self
            .0
            .wrapping_add(word)
            .wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
}

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last) ^ (rest.len() as u64) << 56);
        }
    }
    fn write_u8(&mut self, value: u8) {
        self.add(value.into());
    }
    fn write_u16(&mut self, value: u16) {
        self.add(value.into());
    }
    fn write_u32(&mut self, value: u32) {
        self.add(value.into());
    }
    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }
    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
    fn write_isize(&mut self, value: isize) {
        self.add(value as u64);
    }
    /// Maps take the lower bits for the place of a key.
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

#[test]
fn keys_that_are_alike_have_places_of_their_own() {
    let hash = |write: &dyn Fn(&mut Quick)| {
        let mut h = Quick::default();
        write(&mut h);
        h.finish()
    };
    let mut places = [0; 256];
    for a in 0..64usize {
        for b in 0..64usize {
            let hash = hash(&|h| {
                h.write_usize(a);
                h.write_usize(b);
            });
            places[hash as usize % 256] += 1;
        }
    }
    // 16 on average.
    assert!(places.iter().all(|n| (1..64).contains(n)), "{places:?}");
    let name = |s: &str| hash(&|h| h.write(s.as_bytes()));
    assert_ne!(name("color"), name("color\0"));
    assert_ne!(name("texture_scale0"), name("texture_scale1"));
}
