//! Replay scheduled code independently of the reverse live analysis.
//! An omitted output invalidates its old register until a real write.
//! Only the immediate successor may consume it, through T0 or T1.
use super::{EMPTY, Origin, Schedule, Tuple, Word, mask, pack, single, writers};
#[derive(Default)]
struct Audit {
    invalid: u16,
    groups: usize,
    extra: usize,
    embedded: usize,
    writes: usize,
}
impl Audit {
    fn group(&mut self, words: &[Word; 6], origin: &Origin, pairs: u32) -> Option<()> {
        let raw = pack::decode(words, origin.ec)?;
        let mut prev = EMPTY;
        let mut pending = 0;
        let mut lanes = 0;
        for (i, &t) in raw.iter().enumerate() {
            let logical = origin.logical(i);
            let op = Tuple::decode(t, i == 0, prev, logical, pairs)?;
            if op.embedded() {
                if op.fau & 15 != origin.ec as u8 & 15 {
                    return None;
                }
                let lane = op.literal_lanes();
                if !matches!(lane, 1 | 2) || lane == 2 && lanes == 0 {
                    return None;
                }
                lanes |= lane;
                self.embedded += 1;
            }
            let actual = writers(raw[(i + 1) % 8], i == 7)?;
            if actual != origin.issued(i) || op.reads() != origin.reads[i] {
                return None;
            }
            if op.reads() & pending != pending || op.reads() & !mask(prev) & self.invalid != 0 {
                return None;
            }
            pending = mask(logical) & !mask(actual);
            self.invalid = (self.invalid & !mask(actual)) | pending;
            self.writes += pending.count_ones() as usize;
            self.extra += usize::from(logical.iter().all(Option::is_some));
            prev = logical;
        }
        if pending != 0 || lanes == 0 && origin.ec != 0 || lanes == 1 && origin.ec >> 32 != 0 {
            return None;
        }
        self.groups += 1;
        Some(())
    }
}
impl Schedule {
    /// The same padding-free fragment span passed to compact, after truncation.
    /// The enclosing stage verifier checks the ordinary message ABI and tail.
    pub fn valid(&self, words: &[Word], pairs: u32) -> bool {
        self.audit(words, pairs).is_some()
    }
    fn audit(&self, words: &[Word], pairs: u32) -> Option<()> {
        if pairs > 32 {
            return None;
        }
        let mut a = Audit::default();
        let mut i = 0;
        while let Some(w) = words.get(i) {
            match w[0] & 248 {
                0x28 => {
                    let origin = self.origins.as_ref()?.get(a.groups)?;
                    if origin.pc != i || u128::from_le_bytes(*words.get(i + 6)?) >> 118 & 31 != 0 {
                        return None;
                    }
                    a.group(words[i..].first_chunk()?, origin, pairs)?;
                    i += 6;
                }
                tag @ (0x48 | 0x08) => {
                    if a.invalid != 0 {
                        let (op, _) = single(&words[i..], pairs)?;
                        if op.reads() & a.invalid != 0 {
                            return None;
                        }
                        a.invalid &= !mask(op.wr);
                    }
                    i += 1 + usize::from(tag == 8);
                }
                _ => return None,
            }
        }
        (a.invalid == 0
            && i == words.len()
            && self.groups == a.groups
            && self.groups == self.origins.as_ref().map_or(0, |s| s.len())
            && self.saved_tuples == a.extra
            && self.embedded == a.embedded
            && self.saved_writes == a.writes)
            .then_some(())
    }
}
