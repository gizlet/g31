//! Statements that only some threads run. Every arm starts from the same
//! values, and afterwards each thread selects those of its own arm.
use super::*;

/// Numbers of the variables, arrays and structures that exist outside of a
/// statement.
pub(in crate::glsl::graphics) type Scope = (usize, usize, usize);

impl<'a> Reader<'a> {
    pub(super) fn scope(&self) -> Scope {
        (
            self.names.len(),
            self.local_arrays.len(),
            self.structs.len(),
        )
    }

    pub(super) fn close_scope(&mut self, scope: Scope) {
        self.general_locals[scope.0..self.names.len()].fill(false);
        self.names.truncate(scope.0);
        self.local_arrays.truncate(scope.1);
        // Values can still refer to a structure by its number.
        for hidden in &mut self.structs[scope.2..] {
            hidden.name = "";
        }
    }

    /// Everything that a statement can change, in a fixed order.
    fn values(&self, scope: Scope, ret: Option<Value>) -> Vec<Option<Value>> {
        let names = self.names[..scope.0].iter().map(|(_, v)| Some(*v));
        let elements = self.local_arrays[..scope.1].iter().flat_map(|a| &a.elems);
        let elements = elements.map(|v| Some(*v));
        names.chain(elements).chain([ret]).collect()
    }

    fn set_values(&mut self, scope: Scope, ret: &mut Option<Value>, values: &[Option<Value>]) {
        let mut values = values.iter().copied();
        let names = self.names[..scope.0].iter_mut().map(|(_, v)| v);
        let arrays = self.local_arrays[..scope.1].iter_mut();
        for v in names.chain(arrays.flat_map(|a| &mut a.elems)) {
            *v = values.next().flatten().unwrap();
        }
        *ret = values.next().flatten();
    }

    /// Threads with `cond` get `yes`, and the others keep what they have.
    fn select_values(
        &mut self,
        cond: usize,
        scope: Scope,
        ret: &mut Option<Value>,
        yes: &[Option<Value>],
        line: usize,
    ) -> Result<()> {
        let mut values = self.values(scope, *ret);
        for (value, &yes) in values.iter_mut().zip(yes) {
            *value = self.merge_opt_value(cond, yes, *value, line)?;
        }
        self.set_values(scope, ret, &values);
        Ok(())
    }

    /// The statement behind `if (cond)`, and the one behind `else`.
    pub(super) fn both_arms(
        &mut self,
        cond: usize,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        let scope = self.scope();
        let outer = self.cf;
        let before = self.values(scope, *ret);
        let mut arm = |r: &mut Self, ret: &mut _, taken| {
            // Updates are not predicated on `cond`. Only `discard` and loops
            // have to know it.
            r.path_conds.push((cond, taken));
            let done = r.exec_branch(iterations, ret, depth + 1);
            r.path_conds.pop();
            r.close_scope(scope);
            done
        };
        arm(self, ret, true)?;
        let left = self.cf;
        let yes = self.values(scope, *ret);
        self.set_values(scope, ret, &before);
        self.cf = outer;
        if self.p.eat("else") {
            arm(self, ret, false)?;
        }
        self.select_values(cond, scope, ret, &yes, line)?;
        let other = self.cf;
        self.cf = CtrlFlow {
            broken: self.merge_opt_pred(cond, left.broken, other.broken, line)?,
            continued: self.merge_opt_pred(cond, left.continued, other.continued, line)?,
            returned: self.merge_opt_pred(cond, left.returned, other.returned, line)?,
            ..outer
        };
        self.recompute_active(outer.active, line)
    }

    /// Run a statement as if every thread reached it, and select afterwards.
    /// What only the statement uses, such as a loop counter, can stay constant
    /// that way. `run` returns whether threads that are not active kept their
    /// values already.
    pub(super) fn for_active(
        &mut self,
        ret: &mut Option<Value>,
        line: usize,
        run: impl FnOnce(&mut Self, &mut Option<Value>) -> Result<bool>,
    ) -> Result<()> {
        let outer = self.cf;
        let Some(active) = outer.active else {
            return run(self, ret).map(|_| ());
        };
        let scope = self.scope();
        let before = self.values(scope, *ret);
        self.path_conds.push((active, true));
        self.cf = CtrlFlow {
            in_loop: outer.in_loop,
            in_switch: outer.in_switch,
            ..CtrlFlow::default()
        };
        let kept = run(self, ret);
        self.path_conds.pop();
        if !kept? {
            let after = self.values(scope, *ret);
            self.set_values(scope, ret, &before);
            self.select_values(active, scope, ret, &after, line)?;
        }
        let returned = self.cf.returned;
        self.cf = outer;
        if let Some(left) = returned {
            let left = self
                .and_pred(Some(active), Some(left), line)?
                .unwrap_or(left);
            self.cf.returned = self.or_pred(outer.returned, left, line)?;
        }
        self.recompute_active(outer.active, line)
    }
}
