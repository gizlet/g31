//! Parse each arm exactly once. A branch may only rejoin at its
//! declared selection merge. There are no implicit fallthroughs.
use super::*;

pub(super) struct Block {
    pub(super) stores: Vec<Store>,
    pub(super) visible: u64,
    pub(super) bit: u64,
    label: u32,
}
impl Block {
    pub(super) fn entry(label: u32) -> Self {
        Self {
            label,
            stores: Vec::new(),
            visible: 1,
            bit: 1,
        }
    }
    fn empty(&self) -> Self {
        Self {
            label: self.label,
            stores: Vec::new(),
            visible: self.visible,
            bit: self.bit,
        }
    }
    pub(super) fn store(&mut self, effect: Store) -> Option<()> {
        if self.stores.len() >= MAX_STORES || self.stores.iter().any(|s| s.word == effect.word) {
            return None;
        }
        self.stores.try_reserve(1).ok()?;
        self.stores.push(effect);
        Some(())
    }
}
impl Builder<'_, '_> {
    fn label(&mut self, parent: &Block) -> Option<Block> {
        let (248, [id]) = self.parser.next()? else {
            return None;
        };
        let bit = 1u64.checked_shl(self.blocks)?;
        self.blocks += 1;
        self.parser.define(*id, Def::Label)?;
        Some(Block {
            label: *id,
            bit,
            visible: parent.visible | bit,
            stores: Vec::new(),
        })
    }
    pub(super) fn region(&mut self, block: &mut Block, exit: Option<u32>, depth: u8) -> Option<()> {
        if depth > 8 {
            return None;
        }
        loop {
            match self.parser.next()? {
                (253, []) if exit.is_none() => return Some(()),
                (249, [target]) if exit == Some(*target) => return Some(()),
                (247, [merge, 0]) => {
                    let (250, [id, yes, no]) = self.parser.next()? else {
                        return None;
                    };
                    if yes == no || self.parser.def(*merge).is_some() {
                        return None;
                    }
                    let cond = self.boolean(*id, block.visible)?;
                    let mut arms = [None, None];
                    for (i, target) in [yes, no].into_iter().enumerate() {
                        if target == merge {
                            arms[i] = Some(block.empty());
                        }
                    }
                    while arms.iter().any(Option::is_none) {
                        let mut arm = self.label(block)?;
                        let i = [*yes, *no].iter().position(|&t| t == arm.label)?;
                        if arms[i].is_some() {
                            return None;
                        }
                        self.region(&mut arm, Some(*merge), depth + 1)?;
                        arms[i] = Some(arm);
                    }
                    let [Some(a), Some(b)] = arms else {
                        return None;
                    };
                    let mut joined = self.label(block)?;
                    if joined.label != *merge {
                        return None;
                    }
                    while self.parser.peek() == Some(245) {
                        let (_, [ty, id, x, from_x, y, from_y]) = self.parser.next()? else {
                            return None;
                        };
                        let (x, y) = if (*from_x, *from_y) == (a.label, b.label) {
                            (*x, *y)
                        } else if (*from_y, *from_x) == (a.label, b.label) {
                            (*y, *x)
                        } else {
                            return None;
                        };
                        let lhs = self.typed(x, *ty, a.visible)?;
                        let rhs = self.typed(y, *ty, b.visible)?;
                        let value = self.select(cond, lhs, rhs)?;
                        self.define(*id, *ty, value, joined.bit)?;
                    }
                    joined.stores = std::mem::take(&mut block.stores);
                    self.merge(&mut joined, cond, a.stores, b.stores)?;
                    *block = joined;
                }
                (op, args) => self.instruction(op, args, block, depth == 0)?,
            }
        }
    }

    // Mutually exclusive writes to one word become a single selected
    // value. Missing arms keep the corresponding no-write condition.
    fn merge(
        &mut self,
        joined: &mut Block,
        cond: u32,
        yes: Vec<Store>,
        mut no: Vec<Store>,
    ) -> Option<()> {
        for a in yes {
            let result = if let Some(k) = no.iter().position(|s| s.word == a.word) {
                let b = no.remove(k);
                let guard = if a.guard.is_none() && b.guard.is_none() {
                    None
                } else {
                    let one = self.emit(Node::Literal(1))?;
                    Some(self.select(cond, a.guard.unwrap_or(one), b.guard.unwrap_or(one))?)
                };
                Store {
                    word: a.word,
                    value: self.select(cond, a.value, b.value)?,
                    guard,
                }
            } else {
                self.guarded(a, cond)?
            };
            joined.store(result)?;
        }
        if !no.is_empty() {
            let inverse = self.not(cond)?;
            for b in no {
                joined.store(self.guarded(b, inverse)?)?;
            }
        }
        Some(())
    }

    fn guarded(&mut self, mut store: Store, cond: u32) -> Option<Store> {
        store.guard = Some(if let Some(old) = store.guard {
            let zero = self.emit(Node::Literal(0))?;
            self.select(cond, old, zero)?
        } else {
            cond
        });
        Some(store)
    }
}
