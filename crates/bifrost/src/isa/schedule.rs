//! V7 scheduling for closed, linear FP32 fragments. In each window,
//! preserve every arithmetic operation and its rounding, and issue up
//! to eight tuples with same-cycle T and previous-cycle T0/T1 sources.
use super::{ADD_NOP, FMA_NOP, GraphicsOp};
use std::sync::Arc;
mod audit;
mod constants;
pub mod general;
use constants::{Banks, Literals};
mod pack;
mod tuple;
use tuple::{EMPTY, Tuple, Writes, mask, writers};
type Word = [u8; 16];
const HEADER: u128 = (3 << 11) | (1 << 16);
const LOW75: u128 = (1 << 75) - 1;

// Physical no-write encodings cannot retain a register identity. Keep
// both original destinations, write enables and the source-register
// sets independently of the bytes being submitted.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Origin {
    pc: usize,
    ec: Banks,
    targets: [u16; 8],
    reads: [u16; 8],
    push: [u16; 8],
}
impl Origin {
    fn new(pc: usize, window: &Window) -> Self {
        let targets = std::array::from_fn(|i| {
            let [a, b] = window.ops[i].wr.map(|r| u16::from(r.unwrap_or(16)));
            a | (b << 5)
                | (u16::from(window.issued[i][0].is_some()) << 10)
                | (u16::from(window.issued[i][1].is_some()) << 11)
                | (u16::from(window.ops[i].literal_key()) << 12)
        });
        Self {
            pc,
            ec: window.literals,
            targets,
            reads: window.ops.map(|op| op.reads()),
            push: window.ops.map(Tuple::push_key),
        }
    }
    fn logical(&self, i: usize) -> Writes {
        let x = self.targets[i];
        [x & 31, x >> 5 & 31].map(|r| (r < 16).then_some(r as u8))
    }
    fn issued(&self, i: usize) -> Writes {
        let bits = self.targets[i] >> 10 & 3;
        let logical = self.logical(i);
        std::array::from_fn(|pipe| {
            if bits & (1 << pipe) != 0 {
                logical[pipe]
            } else {
                None
            }
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Schedule {
    pub groups: usize,
    pub saved_tuples: usize,
    pub saved_writes: usize,
    pub embedded: usize,
    pub payloads: usize,
    origins: Option<Arc<Vec<Origin>>>,
}
impl Schedule {
    /// An eight-tuple clause uses six quadwords, including embedded
    /// constants. Charge the original work even when writes vanish.
    pub fn saved_words(&self) -> usize {
        self.groups
            .saturating_mul(2)
            .saturating_add(self.saved_tuples)
            .saturating_add(self.embedded)
            .saturating_sub(self.payloads)
    }
}

#[derive(Clone, Copy, Default)]
struct Input {
    op: Option<Tuple>,
    value: Option<u32>,
    ordinary_successor: bool,
    blocked: bool,
    live: u16,
}
fn single(words: &[Word], pairs: u32) -> Option<(Tuple, Option<u32>)> {
    let q = u128::from_le_bytes(*words.first()?);
    if q >> 83 != HEADER {
        return None;
    }
    let value = match q & 248 {
        0x48 => None,
        0x08 => match GraphicsOp::decode_extended(words.as_flattened()).ok()? {
            GraphicsOp::ArithmeticLiteral { bits, .. }
            | GraphicsOp::ForwardLiteral { bits, .. } => Some(bits),
            _ => return None,
        },
        _ => return None,
    };
    let t = q >> 8 & LOW75 | (q & 7) << 75;
    let wr = writers(t, true)?;
    let op = Tuple::decode(t, true, EMPTY, wr, pairs)?;
    (op.embedded() == value.is_some() && (!op.embedded() || op.literal_lanes() == 1))
        .then_some((op, value))
}

fn parse(words: &[Word], pairs: u32) -> Option<Vec<Input>> {
    let mut inputs = Vec::new();
    inputs.try_reserve_exact(words.len()).ok()?;
    inputs.resize(words.len(), Input::default());
    let mut i = 0;
    while i < words.len() {
        let ext = match words[i][0] & 248 {
            0x48 => false,
            0x08 => true,
            _ => return None,
        };
        if ext {
            GraphicsOp::decode_extended(words[i..].as_flattened()).ok()?;
            // The existing single-tuple EC0 decoder requires its physical
            // successor to be another single-tuple header.
            inputs[i + 2].blocked = true;
        }
        if let Some((op, value)) = single(&words[i..], pairs) {
            inputs[i].op = Some(op);
            inputs[i].value = value;
        }
        inputs[i].ordinary_successor = u128::from_le_bytes(words[i]) >> 118 & 31 == 0;
        i += 1 + usize::from(ext);
    }
    let mut live = u16::MAX;
    for i in (0..words.len()).rev() {
        if let Some(t) = inputs[i].op {
            live = (live & !mask(t.wr)) | t.reads();
        } else if i == 0 || inputs[i - 1].value.is_none() {
            // A message, control boundary or unrecognized ALU may use any
            // register, including an implicit staging source.
            live = u16::MAX;
        }
        inputs[i].live = live;
    }
    Some(inputs)
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Score {
    tuples: usize,
    writes: usize,
    words: usize,
}
#[derive(Clone, Copy, Default)]
struct Plan {
    score: Score,
    merge: Option<u8>,
}

struct Window {
    ops: [Tuple; 8],
    issued: [Writes; 8],
    literals: Banks,
    score: Score,
}
impl Window {
    fn choose(src: &[Input], merge: u8, extended: bool) -> Option<Self> {
        let mut ops = [Tuple::EMPTY; 8];
        let mut constants = Literals::default();
        let mut cursor = 0;
        for (i, t) in ops.iter_mut().enumerate() {
            let first = src.get(cursor)?;
            let mut op = first.op?;
            cursor += 1 + usize::from(first.value.is_some());
            let mut value = first.value;
            if merge & (1 << i) != 0 {
                let second = src.get(cursor)?;
                op = op.merge(second.op?)?;
                value = value.or(second.value);
                cursor += 1 + usize::from(second.value.is_some());
            }
            if let Some(x) = value {
                constants.add(i, x, extended)?;
            }
            *t = op;
        }
        let next = src.get(cursor)?;
        if !next.ordinary_successor {
            return None;
        }
        let literals = constants.assign(&mut ops);
        let mut live = next.live;
        let mut issued = ops.map(|t| t.wr);
        let mut writes = 0;
        for j in (0..8).rev() {
            let direct = ops.get(j + 1).map_or(0, Tuple::reads);
            for dest in &mut issued[j] {
                if dest.is_some_and(|r| direct & !live & (1 << r) != 0) {
                    *dest = None;
                    writes += 1;
                }
            }
            // A direct use by the next tuple is supplied by T0/T1. All later
            // consumers, and all real register reads, still need a write.
            let pass = if j > 0 { mask(ops[j - 1].wr) } else { 0 };
            live = (live & !mask(ops[j].wr)) | (ops[j].reads() & !pass);
        }
        let score = Score {
            tuples: merge.count_ones() as usize,
            writes,
            words: cursor - literals.size(),
        };
        Some(Self {
            ops,
            issued,
            literals,
            score,
        })
    }
    fn pack(&self) -> Option<[Word; 6]> {
        let mut raw = [0; 8];
        for (j, q) in raw.iter_mut().enumerate() {
            let prev = (j + 7) % 8;
            *q = self.ops[j].encode(self.issued[prev], self.ops[prev].wr, j == 0)?;
        }
        Some(pack::encode(raw, self.literals.data[0]))
    }
}

/// Only the body may be passed, without prefetch padding or externally
/// held return addresses. Keep the original encoding on allocation failure.
pub fn compact(words: &mut [Word], pairs: u32) -> Schedule {
    compact_with_constants(words, pairs, false)
}

/// When enabled, fit up to two further constant pairs in a terminal
/// format-12 word. Retain all original work in the admission cost.
pub fn compact_with_constants(words: &mut [Word], pairs: u32, extended: bool) -> Schedule {
    let mut out = Schedule::default();
    if pairs > 32 || words.len() < 9 {
        return out;
    }
    let Some(src) = parse(words, pairs) else {
        return out;
    };
    let mut plans = Vec::new();
    let mut origins = Vec::new();
    if plans.try_reserve_exact(words.len()).is_err()
        || origins.try_reserve_exact(words.len() / 8).is_err()
    {
        return out;
    }
    plans.resize(words.len(), Plan::default());
    for i in (0..words.len() - 8).rev() {
        plans[i].score = plans[i + 1].score;
        if src[i].blocked || src[i].op.is_none() {
            continue;
        }
        for m in 0..128 {
            let Some(w) = Window::choose(&src[i..], m, extended) else {
                continue;
            };
            let mut score = w.score;
            let remaining = plans[i + w.literals.size() + score.words].score;
            score.tuples += remaining.tuples;
            score.writes += remaining.writes;
            score.words += remaining.words;
            if score > plans[i].score && w.pack().is_some() {
                plans[i] = Plan {
                    score,
                    merge: Some(m),
                };
            }
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < words.len() {
        if let Some(m) = plans[i].merge
            && let Some(w) = Window::choose(&src[i..], m, extended)
            && let Some(packed) = w.pack()
        {
            words[j..j + 6].copy_from_slice(&packed);
            if let Some(payload) = w.literals.payload() {
                words[j + 5][0] &= !64;
                words[j + 6] = payload;
                out.payloads += 1;
            }
            out.groups += 1;
            out.saved_tuples += w.score.tuples;
            out.saved_writes += w.score.writes;
            out.embedded += w.score.words + w.literals.size() - 8 - w.score.tuples;
            origins.push(Origin::new(j, &w));
            i += w.literals.size() + w.score.words;
            j += w.literals.size();
        } else {
            words[j] = words[i];
            i += 1;
            j += 1;
        }
    }
    if !origins.is_empty() {
        out.origins = Some(Arc::new(origins));
    }
    out
}
