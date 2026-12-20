//! A bounded fragment loop has a fresh local scope per iteration. Updated
//! outer names refer to new SSA values. No runtime control flow is dropped.
use super::*;

impl Reader<'_> {
    pub(super) fn unroll(
        &mut self,
        locals: &mut [bool; MAX_NAMES],
        budget: &mut u32,
        line: usize,
    ) -> Result<()> {
        if self.stage != Stage::Fragment || self.blocks.has_blocks() || self.sampler.is_some() {
            return Err(error(line, "expected a pure arithmetic fragment loop"));
        }
        self.p.expect("(")?;
        self.p.expect("int")?;
        let name = self.language.identifier(&mut self.p)?;
        if self.declares(name) {
            return Err(error(line, "loop index shadows an existing declaration"));
        }
        self.p.expect("=")?;
        let start = self.p.decimal()?;
        self.p.expect(";")?;
        let bad = error(line, "expected a bounded ascending int loop");
        if self.p.take()?.text != name {
            return Err(bad);
        }
        self.p.expect("<")?;
        let end = self.p.decimal()?;
        if end <= start || end > i32::MAX as u32 {
            return Err(bad);
        }
        *budget = budget
            .checked_sub(end - start)
            .ok_or(error(line, "loop iteration limit"))?;
        self.p.expect(";")?;
        let prefix = self.p.eat("++");
        if self.p.take()?.text != name {
            return Err(bad);
        }
        if !prefix {
            self.p.expect("++")?;
        }
        self.p.expect(")")?;
        self.p.expect("{")?;
        let body = self.p.at;
        let scope = self.names.len();
        let index = Decl {
            name,
            width: 1,
            line,
            interpolation: Interpolation::Implicit,
        };
        for k in start..end {
            self.p.at = body;
            let mut v = Value::single(self.p.push(Expr::Literal(Type::U32, k), line)?);
            v.class = Class::Sint;
            self.define(index, v)?;
            while !self.p.eat("}") {
                if self.fragment_local(true)? {
                    locals[self.names.len() - 1] = true;
                } else if !self.assign_local(Some(locals))? {
                    return Err(error(
                        self.p.current().line,
                        "expected local declaration or update in loop",
                    ));
                }
                self.p.expect(";")?;
            }
            locals[scope..self.names.len()].fill(false);
            self.names.truncate(scope);
        }
        Ok(())
    }
}
