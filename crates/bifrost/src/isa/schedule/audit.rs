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
    payloads: usize,
    writes: usize,
}
impl Audit {
    fn group(&mut self, body: &[Word], origin: &Origin, pairs: u32) -> Option<()> {
        let mut words = *body.first_chunk::<6>()?;
        if let Some(payload) = origin.ec.payload() {
            let m1 = (16 + (origin.ec.data[1] >> 60) - (origin.ec.data[2] >> 60)) & 15;
            if (1..8).contains(&m1) || words[5][0] & 64 != 0 || *body.get(6)? != payload {
                return None;
            }
            words[5][0] |= 64;
            self.payloads += 1;
        }
        let raw = pack::decode(&words, origin.ec.data[0])?;
        let mut prev = EMPTY;
        let mut pending = 0;
        let mut lanes = [0u8; 3];
        for (i, &t) in raw.iter().enumerate() {
            let logical = origin.logical(i);
            let op = Tuple::decode(t, i == 0, prev, logical, pairs)?;
            if u16::from(op.literal_key()) != origin.targets[i] >> 12
                || op.push_key() != origin.push[i]
            {
                return None;
            }
            if op.embedded() {
                let bank = usize::from((op.fau >> 4) - 4);
                if bank != 0 && !origin.ec.extra || op.fau & 15 != origin.ec.data[bank] as u8 & 15 {
                    return None;
                }
                let lane = op.literal_lanes();
                if !matches!(lane, 1 | 2) || lane == 2 && lanes[bank] == 0 {
                    return None;
                }
                lanes[bank] |= lane;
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
        if pending != 0
            || lanes[0] == 0 && origin.ec.data[0] != 0
            || lanes[0] == 1 && origin.ec.data[0] >> 32 != 0
            || origin.ec.extra && (lanes[0] != 3 || lanes[1] == 0)
        {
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
                    let size = origin.ec.size();
                    if origin.pc != i || u128::from_le_bytes(*words.get(i + size)?) >> 118 & 31 != 0
                    {
                        return None;
                    }
                    a.group(&words[i..], origin, pairs)?;
                    i += size;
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
            && self.payloads == a.payloads
            && self.saved_writes == a.writes)
            .then_some(())
    }
}
