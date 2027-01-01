//! Pure scalar tests and local aliases used by fragment coverage.
use super::*;
impl Reader<'_> {
    // Bind the initial local value to existing SSA nodes. In particular,
    // testing a sampled alpha and exporting that texel share one lookup.
    pub(super) fn fragment_local(&mut self, in_loop: bool) -> Result<bool> {
        if self.stage != Stage::Fragment {
            return Ok(false);
        }
        let precision = matches!(self.p.current().text, "highp" | "mediump" | "lowp");
        let at = self.p.at + usize::from(precision);
        if self.p.tokens.get(at).and_then(|t| width(t.text)).is_none() {
            return Ok(false);
        }
        let decl = self.typed_name()?;
        if !in_loop {
            self.blocks.global(decl.name, decl.line)?;
        }
        self.p.expect("=")?;
        let value = self.expr(0, 0)?;
        if value.len != decl.width || value.columns != 1 {
            return Err(error(
                decl.line,
                "fragment local initializer has the wrong width",
            ));
        }
        let value = self.float_operand(value, decl.line)?;
        self.define(decl, value)?;
        Ok(true)
    }

    fn discard_condition(&mut self) -> Result<Predicate> {
        use g31_bifrost::isa::DiscardComparison::*;
        let line = self.p.current().line;
        let a = self.expr(0, 0)?;
        let op = self.p.take()?;
        let b = self.expr(0, 0)?;
        if [a.clone(), b.clone()]
            .iter()
            .any(|v| v.class != Class::Float || v.len != 1 || v.columns != 1)
        {
            return Err(error(line, "discard comparison needs scalar floats"));
        }
        let (cmp, reverse) = match op.text {
            "==" => (Equal, false),
            "!=" => (NotEqual, false),
            "<" => (Less, false),
            ">" => (Less, true),
            "<=" => (LessEqual, false),
            ">=" => (LessEqual, true),
            _ => return Err(error(op.line, "expected a scalar comparison for discard")),
        };
        let (left, right) = if reverse {
            (b.idx[0], a.idx[0])
        } else {
            (a.idx[0], b.idx[0])
        };
        Ok(Predicate { cmp, left, right })
    }

    fn constant_discard(&mut self, kill: bool, line: usize) -> Result<Predicate> {
        use g31_bifrost::isa::DiscardComparison::{Equal, NotEqual};
        // Comparing identical zeroes lets even an unconditional discard
        // use a real coverage instruction without a branch.
        let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
        Ok(Predicate {
            cmp: if kill { Equal } else { NotEqual },
            left: zero,
            right: zero,
        })
    }

    // Parentheses can surround a scalar expression or an entire test. Look
    // ahead without creating nodes or mutating texture and uniform state.
    fn predicate_group(&self) -> bool {
        if self.p.current().text != "(" {
            return false;
        }
        let mut nesting = 0;
        for t in &self.p.tokens[self.p.at..] {
            match t.text {
                "(" => nesting += 1,
                ")" if nesting == 1 => break,
                ")" => nesting -= 1,
                "true" | "false" | "||" | "==" | "!=" | "<" | ">" | "<=" | ">=" => return true,
                _ => {}
            }
        }
        false
    }

    fn discard_terms(&mut self, tests: &mut Vec<Predicate>, depth: usize) -> Result<()> {
        let line = self.p.current().line;
        if depth >= MAX_DEPTH {
            return Err(error(line, "discard nesting limit"));
        }
        loop {
            if self.predicate_group() {
                self.p.expect("(")?;
                self.discard_terms(tests, depth + 1)?;
                self.p.expect(")")?;
            } else {
                let t = self.p.current();
                let condition = if self.p.eat("true") || self.p.eat("false") {
                    self.constant_discard(t.text == "true", t.line)?
                } else {
                    self.discard_condition()?
                };
                tests
                    .try_reserve(1)
                    .map_err(|_| error(t.line, "out of memory"))?;
                tests.push(condition);
            }
            if !self.p.eat("||") {
                return Ok(());
            }
        }
    }

    pub(super) fn discard_statement(&mut self, tests: &mut Vec<Predicate>) -> Result<()> {
        let line = self.p.current().line;
        if self.stage != Stage::Fragment {
            return Err(error(line, "discard requires a fragment shader"));
        }
        // Pure comparisons joined by OR remove coverage independently.
        // Reject conjunctions and branches with additional statements.
        let block = if self.p.eat("if") {
            self.p.expect("(")?;
            self.discard_terms(tests, 0)?;
            self.p.expect(")")?;
            self.p.eat("{")
        } else {
            tests
                .try_reserve(1)
                .map_err(|_| error(line, "out of memory"))?;
            tests.push(self.constant_discard(true, line)?);
            false
        };
        self.p.expect("discard")?;
        self.p.expect(";")?;
        if block {
            self.p.expect("}")?;
        }
        Ok(())
    }
}
