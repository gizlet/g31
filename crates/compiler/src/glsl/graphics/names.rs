//! The variables that the front end knows. A shader that was SPIR-V has one for
//! each instruction, and every use of a name looks for it.
use super::Value;
use crate::quick::Map;
use std::ops::{Deref, DerefMut};

/// Variables with their values, in the order of their declarations. The last one
/// of a name hides the others until its scope ends.
#[derive(Clone, Default)]
pub(super) struct Names<'a> {
    list: Vec<(&'a str, Value)>,
    last: Map<&'a str, usize>,
    /// For each variable the one that it hides.
    hidden: Vec<Option<usize>>,
}

impl<'a> Names<'a> {
    pub fn push(&mut self, name: &'a str, value: Value) {
        self.hidden.push(self.last.insert(name, self.list.len()));
        self.list.push((name, value));
    }

    pub fn append(&mut self, all: &[(&'a str, Value)]) {
        for (name, value) in all {
            self.push(name, value.clone());
        }
    }

    /// Forget all but the first `len`.
    pub fn truncate(&mut self, len: usize) {
        while self.list.len() > len
            && let Some((name, _)) = self.list.pop()
        {
            match self.hidden.pop().flatten() {
                Some(before) => self.last.insert(name, before),
                None => self.last.remove(name),
            };
        }
    }

    /// Where the variable is that the name stands for.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.last.get(name).copied()
    }
}

impl<'a> Deref for Names<'a> {
    type Target = [(&'a str, Value)];
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

/// The values can change, but not the names.
impl DerefMut for Names<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.list
    }
}

#[test]
fn a_name_stands_for_its_last_variable_until_the_scope_ends() {
    let value = |n| Value::single(n);
    let mut names = Names::default();
    names.push("a", value(0));
    names.push("b", value(1));
    names.push("a", value(2));
    let inner = names.len();
    names.push("a", value(3));
    names.push("c", value(4));
    let found = |names: &Names<'_>| ["a", "b", "c", "d"].map(|name| names.find(name));
    assert_eq!(found(&names), [Some(3), Some(1), Some(4), None]);
    let copy = names.clone();
    names.truncate(inner);
    assert_eq!(found(&names), [Some(2), Some(1), None, None]);
    names.truncate(1);
    assert_eq!(found(&names), [Some(0), None, None, None]);
    names.append(&copy[1..]);
    assert_eq!(found(&names), found(&copy));
    names.truncate(0);
    assert_eq!(found(&names), [None; 4]);
}
