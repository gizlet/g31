//! Which variables of a function hold something that a later block reads.
//!
//! SPIR-V declares all of them at the start of the function. Those that do not
//! keep anything from one iteration of a loop to the next belong into the loop,
//! or every iteration would carry them.
use super::flow::successors;
use super::*;

/// The scalars of a variable are bits. One with more of them counts as one
/// that is always read.
const MOST_SCALARS: u32 = u64::BITS;

#[derive(Default)]
struct Variable {
    /// Its pointee, or None if it has too many scalars.
    ty: Option<u32>,
    /// The pointers to it, and the blocks where they come from.
    pointers: Vec<(u32, u32)>,
}

/// Where a pointer leads.
#[derive(Clone, Copy)]
struct Part {
    variable: usize,
    ty: u32,
    first: u32,
    /// Whether it is always the same part.
    exact: bool,
}

/// The variables of one function.
pub(super) struct Live {
    variables: Vec<Variable>,
    /// For each block the scalars of the variables that hold something at its
    /// start.
    starts: HashMap<u32, Vec<u64>>,
}

impl SpvModule {
    /// How many scalars a type has.
    fn scalars(&self, ty: u32) -> Option<u32> {
        match self.types.get(&ty)? {
            Ty::Scalar(ScalarTy::Void) => None,
            Ty::Scalar(_) => Some(1),
            &Ty::Vec(_, len) => Some(len),
            &Ty::Mat(column, columns) => self.scalars(column)?.checked_mul(columns),
            &Ty::Array { elem, len } => self.scalars(elem)?.checked_mul(len),
            Ty::Struct(fields) => {
                let mut fields = fields.iter();
                fields.try_fold(0u32, |sum, &ty| sum.checked_add(self.scalars(ty)?))
            }
            _ => None,
        }
    }

    /// The part of `part` that an index leads to.
    fn step(&self, part: Part, index: u32) -> Option<Part> {
        let known = self.const_u32(index);
        let (ty, len) = match self.types.get(&part.ty)? {
            &Ty::Vec(ty, len) | &Ty::Mat(ty, len) => (ty, len),
            &Ty::Array { elem, len } => (elem, len),
            Ty::Struct(fields) => {
                let field = known? as usize;
                let before = fields.get(..field)?.iter();
                let before = before.map(|&ty| self.scalars(ty)).sum::<Option<u32>>()?;
                return Some(Part {
                    ty: *fields.get(field)?,
                    first: part.first + before,
                    ..part
                });
            }
            _ => return None,
        };
        match known {
            Some(i) if i < len => Some(Part {
                ty,
                first: part.first + i * self.scalars(ty)?,
                ..part
            }),
            // Any of them, so take all.
            _ => Some(Part {
                exact: false,
                ..part
            }),
        }
    }

    fn mask(&self, part: Part) -> u64 {
        let count = self.scalars(part.ty).unwrap_or(MOST_SCALARS);
        let all = u64::MAX >> (MOST_SCALARS - count.clamp(1, MOST_SCALARS));
        all.checked_shl(part.first).unwrap_or(0)
    }
}

impl Live {
    pub(super) fn new(m: &SpvModule, f: &Function) -> Self {
        let mut parts: HashMap<u32, Part> = HashMap::new();
        let mut variables = Vec::with_capacity(f.locals.len());
        for (variable, &(ty, id, _)) in f.locals.iter().enumerate() {
            let few = m.scalars(ty).is_some_and(|n| n <= MOST_SCALARS);
            variables.push(Variable {
                ty: few.then_some(ty),
                pointers: Vec::new(),
            });
            let part = Part {
                variable,
                ty,
                first: 0,
                exact: true,
            };
            parts.insert(id, part);
        }
        // What each block reads, and what it stores before anything reads it.
        let none = vec![0u64; variables.len()];
        let mut blocks = Vec::with_capacity(f.blocks.len());
        for blk in &f.blocks {
            let (mut reads, mut stores) = (none.clone(), none.clone());
            let mut read = |part: Part, stores: &[u64]| {
                reads[part.variable] |= m.mask(part) & !stores[part.variable];
            };
            for ins in &blk.insns {
                let part = |i: usize| parts.get(ins.words.get(i)?).copied();
                match ins.op {
                    // Access chains and copies of pointers.
                    65 | 66 | 83 => {
                        let Some(mut part) = part(2) else { continue };
                        for &index in ins.words.get(3..).unwrap_or(&[]) {
                            match m.step(part, index) {
                                // Nothing leads out of all elements again.
                                Some(next) if part.exact => part = next,
                                Some(_) => {}
                                None => part.exact = false,
                            }
                        }
                        let id = ins.words[1];
                        variables[part.variable].pointers.push((id, blk.label));
                        parts.insert(id, part);
                    }
                    62 | 63 => {
                        if ins.op == 63
                            && let Some(from) = part(1)
                        {
                            read(from, &stores);
                        }
                        if let Some(to) = part(0).filter(|to| to.exact) {
                            stores[to.variable] |= m.mask(to);
                        }
                    }
                    // Functions may read what they get a pointer to.
                    _ => {
                        for i in 0..ins.words.len() {
                            if let Some(part) = part(i) {
                                read(part, &stores);
                            }
                        }
                    }
                }
            }
            blocks.push((reads, stores));
        }
        let mut starts: HashMap<u32, Vec<u64>> = f
            .blocks
            .iter()
            .zip(&blocks)
            .map(|(blk, (reads, _))| (blk.label, reads.clone()))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (blk, (_, stores)) in f.blocks.iter().zip(&blocks).rev() {
                let mut end = none.clone();
                for next in successors(blk) {
                    let next = starts.get(&next).into_iter().flatten();
                    end.iter_mut()
                        .zip(next)
                        .for_each(|(end, next)| *end |= next);
                }
                let Some(start) = starts.get_mut(&blk.label) else {
                    continue;
                };
                for ((start, end), stores) in start.iter_mut().zip(end).zip(stores) {
                    let more = *start | end & !stores;
                    changed |= more != *start;
                    *start = more;
                }
            }
        }
        Self { variables, starts }
    }

    /// Whether each iteration of a loop can have its own variable number `i`,
    /// whose id is `id`. `inside` has the blocks of the loop.
    pub(super) fn is_of(
        &self,
        i: usize,
        id: u32,
        f: &Function,
        inside: &HashSet<u32>,
        [header, merge]: [u32; 2],
    ) -> bool {
        let variable = &self.variables[i];
        let unread = |label| self.starts.get(&label).is_none_or(|start| start[i] == 0);
        if variable.ty.is_none() || !unread(header) || !unread(merge) {
            return false;
        }
        let names = |blk: &Block, id| blk.insns.iter().any(|ins| ins.words.contains(&id));
        let mut within = f.blocks.iter().filter(|b| inside.contains(&b.label));
        // A pointer has the name of the variable at the time that it was made.
        let stays = |&(pointer, from): &(u32, u32)| {
            let mut blocks = f.blocks.iter();
            blocks
                .all(|b| inside.contains(&b.label) == inside.contains(&from) || !names(b, pointer))
        };
        within.any(|b| names(b, id)) && variable.pointers.iter().all(stays)
    }
}
