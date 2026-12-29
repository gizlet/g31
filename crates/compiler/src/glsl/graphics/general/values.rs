//! Statements that only some threads run. Every arm starts from the same
//! values, and afterwards each thread selects those of its own arm.
use super::*;

/// The variables and arrays that exist outside of a statement.
type Scope = (usize, usize);

impl<'a> Reader<'a> {
    pub(super) fn scope(&self) -> Scope {
        (self.names.len(), self.local_arrays.len())
    }

    pub(super) fn close_scope(&mut self, scope: Scope) {
        self.general_locals[scope.0..self.names.len()].fill(false);
        self.names.truncate(scope.0);
        self.local_arrays.truncate(scope.1);
    }

    /// Everything that a statement can change, in a fixed order. Fragment
    /// colors come last, because an assignment can add one.
    fn values(
        &self,
        scope: Scope,
        out: Option<&MainOutputs<'a>>,
        ret: Option<Value>,
    ) -> Vec<Option<Value>> {
        let names = self.names[..scope.0].iter().map(|(_, v)| Some(*v));
        let elements = self.local_arrays[..scope.1].iter().flat_map(|a| &a.elems);
        let mut all: Vec<_> = names.chain(elements.map(|v| Some(*v))).collect();
        if let Some(out) = out {
            all.extend([out.main, out.point_size, out.frag_depth]);
            all.extend(out.varyings_out.iter().map(|(_, _, v)| *v));
        }
        all.push(ret);
        all.extend(self.outputs.entries.iter().map(|e| e.value));
        all
    }

    fn set_values(
        &mut self,
        scope: Scope,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        values: &[Option<Value>],
    ) {
        let mut values = values.iter().copied();
        let names = self.names[..scope.0].iter_mut().map(|(_, v)| v);
        let arrays = self.local_arrays[..scope.1].iter_mut();
        for v in names.chain(arrays.flat_map(|a| &mut a.elems)) {
            *v = values.next().flatten().unwrap();
        }
        if let Some(out) = out.as_deref_mut() {
            let fixed = [&mut out.main, &mut out.point_size, &mut out.frag_depth];
            let varyings = out.varyings_out.iter_mut().map(|(_, _, v)| v);
            for v in fixed.into_iter().chain(varyings) {
                *v = values.next().flatten();
            }
        }
        *ret = values.next().flatten();
        for e in &mut self.outputs.entries {
            e.value = values.next().flatten();
        }
        self.publish_outputs(out.as_deref());
    }

    /// Expressions read vertex outputs by name.
    pub(super) fn publish_outputs(&mut self, out: Option<&MainOutputs<'a>>) {
        let Some(out) = out else {
            return;
        };
        if self.stage != Stage::Vertex {
            return;
        }
        self.general_out_values.clear();
        let named = [("gl_Position", out.main), ("gl_PointSize", out.point_size)]
            .into_iter()
            .chain(out.varyings_out.iter().map(|(d, _, v)| (d.name, *v)));
        for (name, value) in named {
            if let Some(value) = value {
                self.general_out_values.push((name, value));
            }
        }
    }

    /// Threads with `cond` get `yes`, and the others keep what they have.
    fn select_values(
        &mut self,
        cond: usize,
        scope: Scope,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        yes: &[Option<Value>],
        line: usize,
    ) -> Result<()> {
        let mut values = self.values(scope, out.as_deref(), *ret);
        for (i, value) in values.iter_mut().enumerate() {
            let yes = yes.get(i).copied().flatten();
            *value = self.merge_opt_value(cond, yes, *value, line)?;
        }
        self.set_values(scope, out, ret, &values);
        Ok(())
    }

    /// The statement behind `if (cond)`, and the one behind `else`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn both_arms(
        &mut self,
        cond: usize,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        let scope = self.scope();
        let outer = self.cf;
        let before = self.values(scope, out.as_deref(), *ret);
        let mut arm = |r: &mut Self, out: Option<&mut MainOutputs<'a>>, ret: &mut _, taken| {
            // Updates are not predicated on `cond`. Only `discard` and loops
            // have to know it.
            r.path_conds.push((cond, taken));
            let done = r.exec_branch(iterations, out, ret, depth + 1);
            r.path_conds.pop();
            r.close_scope(scope);
            done
        };
        arm(self, out.as_deref_mut(), ret, true)?;
        let left = self.cf;
        let yes = self.values(scope, out.as_deref(), *ret);
        self.set_values(scope, out.as_deref_mut(), ret, &before);
        self.cf = outer;
        if self.p.eat("else") {
            arm(self, out.as_deref_mut(), ret, false)?;
        }
        self.select_values(cond, scope, out, ret, &yes, line)?;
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
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        line: usize,
        run: impl FnOnce(&mut Self, Option<&mut MainOutputs<'a>>, &mut Option<Value>) -> Result<bool>,
    ) -> Result<()> {
        let outer = self.cf;
        let Some(active) = outer.active else {
            return run(self, out, ret).map(|_| ());
        };
        let scope = self.scope();
        let before = self.values(scope, out.as_deref(), *ret);
        self.path_conds.push((active, true));
        self.cf = CtrlFlow {
            in_loop: outer.in_loop,
            in_switch: outer.in_switch,
            ..CtrlFlow::default()
        };
        let kept = run(self, out.as_deref_mut(), ret);
        self.path_conds.pop();
        if !kept? {
            let after = self.values(scope, out.as_deref(), *ret);
            self.set_values(scope, out.as_deref_mut(), ret, &before);
            self.select_values(active, scope, out, ret, &after, line)?;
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
