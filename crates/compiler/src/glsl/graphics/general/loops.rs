//! Loops of the general front end.
//!
//! A loop either becomes copies of its body or a real loop (`GeneralLoop`).
//! Copies suit loops that end after few, known iterations: the counter folds
//! away and texture lookups of several copies can overlap. A real loop has its
//! body parsed once, with a placeholder for every value it changes.
//!
//! Both can fail, so each attempt starts from a [`Snapshot`]. No iteration is
//! ever dropped: a loop that fits neither form is an error.
use super::*;
use std::collections::HashSet;

/// One loop statement as positions in the token list.
#[derive(Clone, Copy)]
struct Source<'a> {
    /// First token that can run more than once.
    start: usize,
    /// A `for` loop over literal bounds needs neither `test` nor `tail`.
    counter: Option<Counter<'a>>,
    /// Condition checked before every iteration, and the token behind it.
    test: Option<(usize, &'static str)>,
    body: usize,
    braced: bool,
    tail: Tail,
    /// First token behind the statement.
    after: usize,
    line: usize,
    /// Number of iterations of a thread that does not leave earlier, if the
    /// header alone decides it. Never counted far beyond `MAX_COPIES`.
    trips: Option<u32>,
    /// The body always leaves the loop.
    once: bool,
}

/// What follows the body, also after `continue`.
#[derive(Clone, Copy)]
enum Tail {
    None,
    /// The step of a `for` loop. With `own`, it changes only variables that
    /// the loop declares.
    Step {
        at: usize,
        own: bool,
    },
    /// The condition of a `do` loop.
    Until(usize),
}

/// `for (int index = start; index < end; index += step)`
#[derive(Clone, Copy)]
struct Counter<'a> {
    index: Decl<'a>,
    start: i32,
    end: i32,
    step: u32,
}

impl Counter<'_> {
    fn trips(&self) -> u32 {
        self.end.abs_diff(self.start).div_ceil(self.step)
    }
}

/// How to try a loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plan {
    /// Few copies, whose number does not depend on anything at run time.
    Unroll,
    /// Copies that a thread can leave.
    Copies,
    /// A real loop. Overlapping lookups make copies faster, and many carried
    /// values fill the registers, so `any` such loop comes after copies.
    Loop { any: bool },
}

/// What became of a plan. The copies of an enclosing loop lead to the same
/// loop again and again.
pub(in crate::glsl::graphics) struct Tried {
    /// First token of the body, and the number of real loops around it.
    place: (usize, usize),
    plan: Plan,
    /// What was in use already when the plan failed, or None if it fitted.
    failed: Option<[usize; 5]>,
}

/// Another plan can avoid these errors. All others are mistakes in the shader.
const LIMITS: [&str; 3] = [
    TOO_MANY_COPIES,
    TOO_MANY_LOOKUPS,
    crate::glsl::TOO_MANY_NODES,
];

/// Copies per `main` or helper function.
pub(super) const MAX_COPIES: u32 = 128;
/// Copies of a loop that ends after a constant number of iterations.
const FEW_COPIES: u32 = 32;
const TOO_MANY_COPIES: &str = "loop is too complex, or runs longer than 128 iterations";
/// Carried values of a real loop that is worth more than copies.
const FEW_LANES: usize = 12;
/// Nodes that small constant copies may leave for run time.
const MAX_COPIED_NODES: usize = 2400;

/// Parser state that a failed attempt has to restore. Nodes and the lists that
/// refer to them only grow, so their length is enough.
struct Snapshot<'a> {
    at: usize,
    nodes: usize,
    parser_names: usize,
    names: Vec<(&'a str, Value)>,
    locals: Vec<bool>,
    arrays: Vec<LocalArray<'a>>,
    outputs: Outputs<'a>,
    out_values: Vec<(&'a str, Value)>,
    out: Option<MainOutputs<'a>>,
    ret: Option<Value>,
    iterations: u32,
    cf: CtrlFlow,
    path_conds: Vec<(usize, bool)>,
    bounds: Vec<(usize, i64, i64)>,
    lookups: usize,
    loops: usize,
    trig_ops: usize,
    block_nodes: usize,
}

/// A scalar that a loop body may change.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// A lane of a local variable.
    Local(usize, usize),
    /// A lane of an array element.
    Element(usize, usize, usize),
    /// A lane of a fragment color.
    Color(usize, usize),
    /// A lane of a varying that the vertex shader writes.
    Varying(usize, usize),
    Position(usize),
    PointSize,
    Depth,
}

/// Result of building a real loop.
#[derive(PartialEq, Eq)]
enum Built {
    Yes,
    No,
    /// The body always leaves, so nothing repeats.
    Once,
    /// Only the assumed range of the counter was wrong.
    WrongRange,
}

/// A value carried from one iteration of a real loop to the next.
struct Lane {
    /// None for a counter or an exit flag, which have no variable.
    place: Option<Place>,
    ty: Type,
    init: usize,
    phi: usize,
    next: usize,
}

impl Shader<'_> {
    /// The loop that leaves its result in a node.
    pub(in crate::glsl::graphics) fn loop_of(&self, node: Expr) -> Option<usize> {
        let Expr::Input(_, slot @ GENERAL_LOOP_OUT_BASE..GENERAL_LOOP_PLACEHOLDER) = node else {
            return None;
        };
        let lane = slot - GENERAL_LOOP_OUT_BASE;
        self.general_loops
            .iter()
            .rposition(|l| l.first_lane <= lane)
    }

    /// The lookup that a node is a result of.
    pub(in crate::glsl::graphics) fn lookup_of(&self, node: Expr) -> Option<&lookups::Lookup> {
        match node {
            Expr::Input(_, slot @ GENERAL_LOOKUP_BASE..GENERAL_LOOKUP_END)
                if self.stage == Stage::Fragment =>
            {
                self.lookups
                    .get(usize::from(slot - GENERAL_LOOKUP_BASE) / 4)
            }
            _ => None,
        }
    }

    /// Marks the nodes that can change while a loop with these carried values
    /// runs. A texture result changes with its coordinates. A loop with a
    /// changing input is nested, and all its values belong to the outer loop.
    pub(in crate::glsl::graphics) fn changes_with(&self, phis: &[usize]) -> Vec<bool> {
        let mut changes = vec![false; self.nodes.len()];
        for &phi in phis {
            changes[phi] = true;
        }
        loop {
            let mut found = false;
            for l in &self.general_loops {
                if !changes[l.outs[0]] && l.reads(|_| true).any(|s| changes[s]) {
                    for &value in l.outs.iter().chain(&l.phis) {
                        changes[value] = true;
                    }
                    found = true;
                }
            }
            for (i, &node) in self.nodes.iter().enumerate() {
                if changes[i] {
                    continue;
                }
                let mut any = node.sources().any(|s| changes[s]);
                if let Some(lookup) = self.lookup_of(node) {
                    lookup.for_each_source(|s| any |= changes[s]);
                }
                if any {
                    changes[i] = true;
                    found = true;
                }
            }
            if !found {
                return changes;
            }
        }
    }
}

impl GeneralLoop {
    /// Values that the loop reads: its conditions, and the start and next
    /// value of the lanes that `lane` selects by their index.
    pub(in crate::glsl::graphics) fn reads(
        &self,
        lane: impl Fn(usize) -> bool,
    ) -> impl Iterator<Item = usize> {
        let lanes = (0..self.phis.len()).filter(move |&j| lane(j));
        lanes
            .flat_map(|j| [self.init[j], self.next[j]])
            .chain([self.cond])
            .chain(self.broken)
    }

    fn replace(&mut self, resolved: &[usize]) {
        let lanes = self.init.iter_mut().chain(&mut self.next);
        for node in lanes.chain([&mut self.cond]).chain(&mut self.broken) {
            *node = resolved[*node];
        }
    }
}

fn same(a: &Value, b: &Value) -> bool {
    a.len == b.len && a.idx[..a.len] == b.idx[..b.len]
}
fn same_option(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(a, b),
        _ => false,
    }
}

impl<'a> Snapshot<'a> {
    fn take(
        r: &Reader<'a>,
        out: Option<&MainOutputs<'a>>,
        ret: Option<Value>,
        iterations: u32,
    ) -> Self {
        Self {
            at: r.p.at,
            nodes: r.p.nodes.len(),
            parser_names: r.p.names.len(),
            names: r.names.clone(),
            locals: r.general_locals.clone(),
            arrays: r.local_arrays.clone(),
            outputs: r.outputs.clone(),
            out_values: r.general_out_values.clone(),
            out: out.cloned(),
            ret,
            iterations,
            cf: r.cf,
            path_conds: r.path_conds.clone(),
            bounds: r.loop_tmp_bounds.clone(),
            lookups: r.lookups.len(),
            loops: r.general_loops.len(),
            trig_ops: r.trig_ops.len(),
            block_nodes: r.block_nodes.len(),
        }
    }

    fn restore(
        &self,
        r: &mut Reader<'a>,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        iterations: &mut u32,
    ) {
        r.p.at = self.at;
        r.p.nodes.truncate(self.nodes);
        r.p.lines.truncate(self.nodes);
        r.p.names.truncate(self.parser_names);
        r.names.clone_from(&self.names);
        r.general_locals.clone_from(&self.locals);
        r.local_arrays.clone_from(&self.arrays);
        r.outputs.clone_from(&self.outputs);
        r.general_out_values.clone_from(&self.out_values);
        if let (Some(out), Some(saved)) = (out, &self.out) {
            out.clone_from(saved);
        }
        *ret = self.ret;
        *iterations = self.iterations;
        r.cf = self.cf;
        r.path_conds.clone_from(&self.path_conds);
        r.loop_tmp_bounds.clone_from(&self.bounds);
        r.lookups.truncate(self.lookups);
        r.general_loops.truncate(self.loops);
        r.trig_ops.truncate(self.trig_ops);
        r.block_nodes.truncate(self.block_nodes);
    }

    /// Whether every variable and output has the value it had.
    fn matches(&self, r: &Reader<'a>, out: Option<&MainOutputs<'a>>) -> bool {
        r.names.len() == self.names.len()
            && r.names
                .iter()
                .zip(&self.names)
                .all(|(a, b)| same(&a.1, &b.1))
            && r.local_arrays.len() == self.arrays.len()
            && r.local_arrays.iter().zip(&self.arrays).all(|(a, b)| {
                a.elems.len() == b.elems.len()
                    && a.elems.iter().zip(&b.elems).all(|(a, b)| same(a, b))
            })
            && r.outputs.entries.len() == self.outputs.entries.len()
            && r.outputs
                .entries
                .iter()
                .zip(&self.outputs.entries)
                .all(|(a, b)| same_option(a.value.as_ref(), b.value.as_ref()))
            && match (out, &self.out) {
                (Some(a), Some(b)) => {
                    same_option(a.main.as_ref(), b.main.as_ref())
                        && same_option(a.point_size.as_ref(), b.point_size.as_ref())
                        && same_option(a.frag_depth.as_ref(), b.frag_depth.as_ref())
                        && a.varyings_out
                            .iter()
                            .zip(&b.varyings_out)
                            .all(|(a, b)| same_option(a.2.as_ref(), b.2.as_ref()))
                }
                _ => true,
            }
    }
}

/// Names that look written somewhere in `tokens`. `by_call` also counts
/// arguments, for bodies that call functions with `out` parameters.
fn written_names<'a>(tokens: &[Token<'a>], by_call: bool) -> HashSet<&'a str> {
    let text = |i: usize| tokens.get(i).map_or("", |t| t.text);
    let mut names = HashSet::new();
    for (i, token) in tokens.iter().enumerate() {
        let before = i.checked_sub(1).map_or("", text);
        if before == "."
            || !token
                .text
                .starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        {
            continue;
        }
        // Go behind the swizzles, fields and subscripts.
        let mut next = i + 1;
        loop {
            match text(next) {
                "." => next += 2,
                "[" => {
                    let mut nesting = 1;
                    next += 1;
                    while nesting > 0 && next < tokens.len() {
                        match text(next) {
                            "[" => nesting += 1,
                            "]" => nesting -= 1,
                            _ => {}
                        }
                        next += 1;
                    }
                }
                _ => break,
            }
        }
        let written = matches!(before, "++" | "--")
            || match text(next) {
                "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
                | "++" | "--" => true,
                "," | ")" => by_call && matches!(before, "(" | ","),
                _ => false,
            };
        if written {
            names.insert(token.text);
        }
    }
    names
}

/// A counter that starts at `phi` and only ever has constants added keeps the
/// lower bound it started with.
fn only_grows(nodes: &[Expr], id: usize, phi: usize, depth: u8) -> bool {
    if id == phi {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let small = |id: usize| matches!(nodes[id], Expr::Literal(Type::I32 | Type::U32, 0..=1024));
    match nodes[id] {
        Expr::SAdd(a, b) | Expr::IAdd(a, b) => {
            only_grows(nodes, a, phi, depth - 1) && small(b)
                || only_grows(nodes, b, phi, depth - 1) && small(a)
        }
        Expr::FSelect { yes, no, .. } => {
            only_grows(nodes, yes, phi, depth - 1) && only_grows(nodes, no, phi, depth - 1)
        }
        _ => false,
    }
}

impl<'a> Reader<'a> {
    /// Go behind the `end` that is not nested in brackets.
    pub(super) fn skip_past(&mut self, end: &str) -> Result<()> {
        let mut nesting = 0usize;
        loop {
            let t = self.p.take()?;
            if nesting == 0 && t.text == end {
                return Ok(());
            }
            match t.text {
                "(" | "[" => nesting += 1,
                ")" | "]" => {
                    nesting = nesting
                        .checked_sub(1)
                        .ok_or(error(t.line, "unbalanced parentheses"))?;
                }
                _ => {}
            }
        }
    }

    /// The comma separated expressions in the header of a `for` loop.
    fn loop_step(&mut self, depth: usize) -> Result<()> {
        loop {
            if !self.assign_local_array(depth)? && !self.assign_local(None)? {
                self.general_expr(0, depth + 1)?;
            }
            if !self.p.eat(",") {
                return Ok(());
            }
        }
    }

    fn loop_test(&mut self, at: usize, end: &'static str, depth: usize) -> Result<usize> {
        self.p.at = at;
        let line = self.p.current().line;
        let cond = self.general_expr(0, depth + 1)?;
        self.p.expect(end)?;
        if cond.len != 1 || cond.columns != 1 || cond.class != Class::Float {
            return Err(error(line, "loop condition must be a scalar boolean"));
        }
        Ok(cond.idx[0])
    }

    /// `int i = 0; i < 8; i++)` with literal numbers, or None without having
    /// read anything. A counter that leaves the range of `int` is an error.
    fn literal_counter(&mut self, line: usize) -> Result<Option<Counter<'a>>> {
        let saved = self.p.at;
        let Some((name, start, end, step)) = self.literal_header() else {
            self.p.at = saved;
            return Ok(None);
        };
        let bad = error(line, "loop counter exceeds the range of int");
        let int = |v: i64| i32::try_from(v).map_err(|_| bad);
        let (start, end) = (int(start)?, int(end)?.max(int(start)?));
        let counter = Counter {
            index: Decl {
                name,
                width: 1,
                line,
                interpolation: Interpolation::Implicit,
            },
            start,
            end,
            step: u32::try_from(int(step)?).map_err(|_| bad)?,
        };
        if counter.step == 0 {
            return Err(bad);
        }
        // It must still fit at the first failing comparison.
        int(i64::from(start) + i64::from(counter.trips()) * step)?;
        if counter.trips() > 1 << 16 {
            return Err(error(line, "loop iteration limit"));
        }
        Ok(Some(counter))
    }

    fn literal_header(&mut self) -> Option<(&'a str, i64, i64, i64)> {
        self.p.eat("int").then_some(())?;
        let name = self.language.identifier(&mut self.p).ok()?;
        self.p.eat("=").then_some(())?;
        let start = self.signed_literal()?;
        self.p.eat(";").then_some(())?;
        self.p.eat(name).then_some(())?;
        let inclusive = self.p.eat("<=");
        if !inclusive {
            self.p.eat("<").then_some(())?;
        }
        let end = self.signed_literal()? + i64::from(inclusive);
        self.p.eat(";").then_some(())?;
        let prefix = self.p.eat("++");
        self.p.eat(name).then_some(())?;
        let step = if prefix || self.p.eat("++") {
            1
        } else {
            self.p.eat("+=").then_some(())?;
            self.signed_literal().filter(|&v| v >= 0)?
        };
        self.p.eat(")").then_some((name, start, end, step))
    }

    fn signed_literal(&mut self) -> Option<i64> {
        let negative = self.p.eat("-");
        let value = i64::from(self.p.decimal().ok()?);
        Some(if negative { -value } else { value })
    }

    pub(super) fn general_for(
        &mut self,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.for_active(out, ret, line, |r, out, ret| {
            let scope = r.scope();
            let (source, own) = r.for_source(depth, line)?;
            let real = r.run_loop(&source, iterations, out, ret, depth)?;
            r.close_scope(scope);
            Ok(real && own)
        })
    }

    /// Read the header of a `for` loop and run its first part. Also returns
    /// whether that part changes only variables that it declares.
    fn for_source(&mut self, depth: usize, line: usize) -> Result<(Source<'a>, bool)> {
        self.p.expect("(")?;
        let first = self.names.len();
        let header = self.p.at;
        if let Some(counter) = self.literal_counter(line)? {
            let source = Source {
                counter: Some(counter),
                trips: Some(counter.trips()),
                ..self.loop_body_source(self.p.at, line)?
            };
            let written = self.written_in(source.body..source.after);
            if !written.contains(counter.index.name) {
                return Ok((source, true));
            }
            self.p.at = header;
        }
        if !self.p.eat(";") && !self.general_local_decl(depth)? {
            self.loop_step(depth)?;
            self.p.expect(";")?;
        }
        let test = self.p.at;
        self.skip_past(";")?;
        let step = self.p.at;
        self.skip_past(")")?;
        let body = self.p.at;
        let mut source = Source {
            start: test,
            test: (step > test + 1).then_some((test, ";")),
            tail: if body > step + 1 {
                Tail::Step {
                    at: step,
                    own: self.writes_only_from(first, step..body),
                }
            } else {
                Tail::None
            },
            ..self.loop_body_source(body, line)?
        };
        source.trips = self.constant_trips(&source, depth);
        Ok((source, self.writes_only_from(first, header..test)))
    }

    pub(super) fn general_while(
        &mut self,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.p.expect("(")?;
        let test = self.p.at;
        self.skip_past(")")?;
        let source = Source {
            start: test,
            test: Some((test, ")")),
            ..self.loop_body_source(self.p.at, line)?
        };
        self.for_active(out, ret, line, |r, out, ret| {
            r.run_loop(&source, iterations, out, ret, depth)
        })
    }

    pub(super) fn general_do(
        &mut self,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        let mut source = self.loop_body_source(self.p.at, line)?;
        self.p.at = source.after;
        self.p.expect("while")?;
        self.p.expect("(")?;
        source.tail = Tail::Until(self.p.at);
        self.skip_past(")")?;
        self.p.expect(";")?;
        source.after = self.p.at;
        self.for_active(out, ret, line, |r, out, ret| {
            r.run_loop(&source, iterations, out, ret, depth)
        })
    }

    /// Describe the statement at `at` as the body of a loop without a header.
    fn loop_body_source(&mut self, at: usize, line: usize) -> Result<Source<'a>> {
        self.p.at = at;
        let braced = self.p.eat("{");
        let body = self.p.at;
        if braced {
            self.skip_braces(line)?;
        } else {
            self.skip_statement_or_block()?;
        }
        Ok(Source {
            start: at,
            counter: None,
            test: None,
            body,
            braced,
            tail: Tail::None,
            after: self.p.at,
            line,
            trips: None,
            once: false,
        })
    }

    fn below_control_flow(&self) -> bool {
        self.cf.active.is_some() || !self.path_conds.is_empty() || self.cf.in_loop
    }

    /// Plans for a loop with a known number of iterations.
    fn counted_plans(&self, source: &Source<'_>, trips: u32) -> Vec<Plan> {
        let body = &self.p.tokens[source.body..source.after];
        let jumps = body
            .iter()
            .any(|t| matches!(t.text, "break" | "continue" | "return"));
        // Long loops that may stop early gain from skipping iterations, and
        // many copies of a long body do not fit the instruction cache.
        let real = !self.below_control_flow()
            && trips >= 6
            && if jumps {
                trips > 8
            } else {
                body.len().saturating_mul(trips as usize) >= 350
            };
        let mut plans = Vec::with_capacity(3);
        if real {
            plans.push(Plan::Loop { any: false });
        }
        plans.push(Plan::Copies);
        if !real {
            plans.push(Plan::Loop { any: false });
        }
        plans.push(Plan::Loop { any: true });
        plans
    }

    /// Plans for a loop whose end may depend on run time.
    fn open_plans(&self, source: &Source<'_>) -> Vec<Plan> {
        // Counted loops arrive as `while` from SPIR-V. Copies let constant
        // math on the counter fold.
        let plain = !self.p.tokens[source.body..source.after].iter().any(|t| {
            matches!(
                t.text,
                "break"
                    | "continue"
                    | "for"
                    | "while"
                    | "do"
                    | "switch"
                    | "discard"
                    | "texture"
                    | "texture2D"
                    | "textureLod"
                    | "texelFetch"
            )
        });
        let mut plans = Vec::with_capacity(4);
        if plain || self.below_control_flow() {
            plans.push(Plan::Unroll);
        }
        plans.extend([
            Plan::Loop { any: false },
            Plan::Copies,
            Plan::Loop { any: true },
        ]);
        plans
    }

    /// Lookups, nodes, loops, carried values and copies that are in use.
    fn in_use(&self, iterations: u32) -> [usize; 5] {
        [
            self.lookups.len(),
            self.p.nodes.len(),
            self.general_loops.len(),
            self.next_lane(),
            (MAX_COPIES - iterations) as usize,
        ]
    }

    /// The first free slot for a carried value.
    fn next_lane(&self) -> usize {
        let last = self.general_loops.last();
        last.map_or(0, |l| usize::from(l.first_lane) + l.phis.len())
    }

    /// Make copies or a real loop, for threads that all reach it. Returns
    /// whether those that do not reach it keep their values, too.
    fn run_loop(
        &mut self,
        source: &Source<'a>,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<bool> {
        let mut plans = match source.trips {
            Some(trips) => self.counted_plans(source, trips),
            None => self.open_plans(source),
        };
        // Start with what fitted before, and leave out what failed although it
        // had as much room as now.
        let place = (source.body, self.real_loops);
        let in_use = self.in_use(*iterations);
        for tried in self.tried_loops.iter().filter(|t| t.place == place) {
            match tried.failed {
                None => plans.sort_by_key(|&plan| plan != tried.plan),
                Some(then) if then.iter().zip(in_use).all(|(&then, now)| then <= now) => {
                    plans.retain(|&plan| plan != tried.plan);
                }
                Some(_) => {}
            }
        }
        let saved = Snapshot::take(self, out.as_deref(), *ret, *iterations);
        let mut failure = error(source.line, TOO_MANY_COPIES);
        for plan in plans {
            let mut kept = false;
            let fits = match plan {
                Plan::Unroll | Plan::Copies => {
                    let constant = plan == Plan::Unroll;
                    match self.copies(source, constant, iterations, out.as_deref_mut(), ret, depth)
                    {
                        Ok(()) => !constant || self.run_time_nodes(saved.nodes) <= MAX_COPIED_NODES,
                        Err(e) if LIMITS.contains(&e.reason) => {
                            failure = e;
                            false
                        }
                        Err(e) => return Err(e),
                    }
                }
                Plan::Loop { any } => {
                    let mut built = Built::WrongRange;
                    for ranges in [true, false] {
                        if built == Built::WrongRange {
                            saved.restore(self, out.as_deref_mut(), ret, iterations);
                            built = self.real_loop(
                                source,
                                any,
                                ranges,
                                iterations,
                                out.as_deref_mut(),
                                ret,
                                depth,
                            );
                        }
                    }
                    if built == Built::Once {
                        saved.restore(self, out.as_deref_mut(), ret, iterations);
                        let source = Source {
                            once: true,
                            ..*source
                        };
                        let out = out.as_deref_mut();
                        self.copies(&source, false, iterations, out, ret, depth)
                            .is_ok()
                    } else {
                        kept = built == Built::Yes;
                        kept
                    }
                }
            };
            let same = |t: &Tried| {
                t.place == place && t.failed.is_none() == fits && (fits || t.plan == plan)
            };
            self.tried_loops.retain(|t| !same(t));
            self.tried_loops.push(Tried {
                place,
                plan,
                failed: (!fits).then_some(in_use),
            });
            if fits {
                self.p.at = source.after;
                return Ok(kept);
            }
            saved.restore(self, out.as_deref_mut(), ret, iterations);
        }
        Err(failure)
    }

    /// Number of iterations if the header alone decides it.
    fn constant_trips(&mut self, source: &Source<'a>, depth: usize) -> Option<u32> {
        let (test, end) = source.test?;
        let Tail::Step { at: step, .. } = source.tail else {
            return None;
        };
        let written = self.written_in(source.body..source.after);
        let reads =
            |i: usize| self.p.tokens[i - 1].text != "." && written.contains(self.p.tokens[i].text);
        if (source.start..source.body).any(reads) {
            return None;
        }
        let counters = self.header_scalars(source);
        let saved = Snapshot::take(self, None, None, 0);
        let mut trips = 0;
        let known = loop {
            let Ok(cond) = self.loop_test(test, end, depth) else {
                break None;
            };
            match self.const_bool(cond) {
                Some(false) => break Some(trips),
                Some(true) if trips > MAX_COPIES => break Some(trips),
                Some(true) => trips += 1,
                None => break None,
            }
            self.p.at = step;
            if self.loop_step(depth).is_err() || self.fold_scalars(&counters, source.line).is_err()
            {
                break None;
            }
        };
        saved.restore(self, None, &mut None, &mut 0);
        known
    }

    /// Names that `tokens` may write.
    fn written_in(&self, tokens: std::ops::Range<usize>) -> HashSet<&'a str> {
        let tokens = &self.p.tokens[tokens];
        let by_call = self.helpers.iter().any(|h| {
            h.params.iter().any(|p| p.qual != ParamQual::In)
                && tokens.iter().any(|t| t.text == h.name)
        });
        written_names(tokens, by_call)
    }

    /// Whether `tokens` write only variables that were declared after the
    /// first `first`.
    fn writes_only_from(&self, first: usize, tokens: std::ops::Range<usize>) -> bool {
        self.written_in(tokens).iter().all(|name| {
            !self.local_arrays.iter().any(|a| a.name == *name)
                && self
                    .names
                    .iter()
                    .rposition(|(n, _)| n == name)
                    .is_some_and(|i| i >= first)
        })
    }

    /// Scalar variables that the header of the loop names.
    fn header_scalars(&self, source: &Source<'_>) -> Vec<usize> {
        let header = &self.p.tokens[source.start..source.body];
        let named = |(i, (name, value)): &(usize, &(&str, Value))| {
            self.general_locals[*i] && value.len == 1 && header.iter().any(|t| t.text == *name)
        };
        let names = self.names.iter().enumerate();
        names.filter(named).map(|(i, _)| i).collect()
    }

    /// Replace constant expressions by literals, so that the next test and
    /// constant math on the variables fold as well.
    fn fold_scalars(&mut self, variables: &[usize], line: usize) -> Result<()> {
        for &i in variables {
            let value = self.names[i].1;
            let node = value.idx[0];
            if matches!(self.p.nodes[node], Expr::Literal(..)) {
                continue;
            }
            let literal = if value.class == Class::Float {
                self.const_f32(node)
                    .map(|v| Expr::Literal(Type::F32, v.to_bits()))
            } else {
                self.eval_const_u32(node, 0)
                    .map(|v| Expr::Literal(Type::U32, v))
            };
            if let Some(literal) = literal {
                self.names[i].1.idx[0] = self.p.push(literal, line)?;
            }
        }
        Ok(())
    }

    /// Nodes since `from` that are not constant.
    fn run_time_nodes(&self, from: usize) -> usize {
        let mut constant = vec![false; self.p.nodes.len()];
        for (i, &node) in self.p.nodes.iter().enumerate() {
            constant[i] = match node {
                Expr::Literal(..) => true,
                Expr::Input(..)
                | Expr::UniformLoad { .. }
                | Expr::GlobalInvocationX
                | Expr::LaneId
                | Expr::ClperOld(..) => false,
                _ => node.sources().all(|s| constant[s]),
            };
        }
        constant[from..].iter().filter(|&&c| !c).count()
    }

    /// Run the body and what follows it once. Returns true if no thread can
    /// start another iteration.
    fn iteration(
        &mut self,
        source: &Source<'a>,
        scope: (usize, usize),
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<bool> {
        self.p.at = source.body;
        if source.braced {
            self.general_block(iterations, out, ret, depth + 1)?;
        } else {
            self.general_stmt(iterations, out, ret, depth + 1)?;
        }
        self.close_scope(scope);
        // `continue` skips the rest of the body only.
        if self.cf.continued.take().is_some() {
            self.recompute_active(None, source.line)?;
        }
        if self.is_dead() {
            return Ok(true);
        }
        match source.tail {
            Tail::None => {}
            Tail::Step { at, own } => {
                self.p.at = at;
                // Threads that left cannot see a variable of the loop. It may
                // stay constant.
                let active = self.cf.active.take_if(|_| own);
                self.loop_step(depth)?;
                self.p.expect(")")?;
                self.cf.active = active.or(self.cf.active);
            }
            Tail::Until(at) => {
                let cond = self.loop_test(at, ")", depth)?;
                return self.leave_unless(cond, source.line);
            }
        }
        Ok(false)
    }

    /// End the loop for threads without `cond`. Returns true if that is all.
    fn leave_unless(&mut self, cond: usize, line: usize) -> Result<bool> {
        if let Some(more) = self.const_bool(cond) {
            return Ok(!more);
        }
        let stop = self.not_pred(cond, line)?;
        self.cf.broken = self.or_pred(self.cf.broken, stop, line)?;
        self.recompute_active(None, line)?;
        Ok(self.is_dead())
    }

    /// Repeat the body until the loop is known to end. With `constant`, give
    /// up when a thread can leave at run time.
    fn copies(
        &mut self,
        source: &Source<'a>,
        constant: bool,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        let line = source.line;
        let too_many = error(line, TOO_MANY_COPIES);
        let limit = if constant { FEW_COPIES } else { MAX_COPIES }.min(*iterations);
        if source.trips.is_some_and(|trips| trips > limit) {
            return Err(too_many);
        }
        let scope = self.scope();
        let outer = self.cf;
        let counters = self.header_scalars(source);
        self.cf.broken = None;
        self.cf.in_loop = true;
        let mut count = 0;
        while !self.is_dead() {
            if let Some((at, end)) = source.test {
                let cond = self.loop_test(at, end, depth)?;
                if source.trips.is_none() && self.leave_unless(cond, line)? {
                    break;
                }
            }
            if source.trips == Some(count) {
                break;
            }
            if count == limit || (constant && self.cf.active.is_some()) {
                return Err(too_many);
            }
            if let Some(c) = source.counter {
                let k = c.start.wrapping_add_unsigned(count.wrapping_mul(c.step));
                let mut v = Value::single(self.p.push(Expr::Literal(Type::U32, k as u32), line)?);
                v.class = Class::Sint;
                self.define(c.index, v)?;
            }
            count += 1;
            *iterations = iterations.checked_sub(1).ok_or(too_many)?;
            if self.iteration(source, scope, iterations, out.as_deref_mut(), ret, depth)?
                || source.once
            {
                break;
            }
            self.fold_scalars(&counters, line)?;
        }
        self.cf = CtrlFlow {
            returned: self.cf.returned,
            ..outer
        };
        self.recompute_active(None, line)
    }

    fn slot<'s>(
        &'s mut self,
        out: Option<&'s mut MainOutputs<'a>>,
        place: Place,
    ) -> Option<&'s mut usize> {
        Some(match place {
            Place::Local(i, lane) => &mut self.names[i].1.idx[lane],
            Place::Element(i, k, lane) => &mut self.local_arrays[i].elems[k].idx[lane],
            Place::Color(i, lane) => &mut self.outputs.entries[i].value.as_mut()?.idx[lane],
            Place::Varying(i, lane) => &mut out?.varyings_out[i].2.as_mut()?.idx[lane],
            Place::Position(lane) => &mut out?.main.as_mut()?.idx[lane],
            Place::PointSize => &mut out?.point_size.as_mut()?.idx[0],
            Place::Depth => &mut out?.frag_depth.as_mut()?.idx[0],
        })
    }

    /// Everything that `tokens` may write. An output without a value starts
    /// with zeros, because the loop may not run at all.
    fn written_places(
        &mut self,
        tokens: std::ops::Range<usize>,
        out: Option<&mut MainOutputs<'a>>,
        line: usize,
    ) -> Result<Vec<Place>> {
        let written = self.written_in(tokens);
        let mut places = Vec::new();
        for (i, &(name, value)) in self.names.iter().enumerate() {
            if self.general_locals[i]
                && written.contains(name)
                && !self.names[i + 1..].iter().any(|(n, _)| *n == name)
            {
                places.extend((0..value.len).map(|lane| Place::Local(i, lane)));
            }
        }
        for (i, array) in self.local_arrays.iter().enumerate() {
            if written.contains(array.name)
                && !self.local_arrays[i + 1..]
                    .iter()
                    .any(|a| a.name == array.name)
            {
                for (k, elem) in array.elems.iter().enumerate() {
                    places.extend((0..elem.len).map(|lane| Place::Element(i, k, lane)));
                }
            }
        }
        let Some(out) = out else {
            return Ok(places);
        };
        if self.stage == Stage::Fragment {
            if !self.language.modern()
                && written.contains("gl_FragColor")
                && !self
                    .outputs
                    .entries
                    .iter()
                    .any(|e| e.name.is_none() && e.index == 0)
            {
                let zero = self.zero_value(Class::Float, 4, 1, None, line)?;
                self.outputs.assign_builtin(Builtin::Color, 0, zero, line)?;
            }
            for i in 0..self.outputs.entries.len() {
                let e = &self.outputs.entries[i];
                let name = e.name.unwrap_or(if e.index == 0 {
                    "gl_FragColor"
                } else {
                    "gl_SecondaryFragColorEXT"
                });
                if written.contains(name) {
                    if self.outputs.entries[i].value.is_none() {
                        let zero = self.zero_value(Class::Float, 4, 1, None, line)?;
                        self.outputs.entries[i].value = Some(zero);
                    }
                    places.extend((0..4).map(|lane| Place::Color(i, lane)));
                }
            }
            if written.contains("gl_FragDepth") || written.contains("gl_FragDepthEXT") {
                if out.frag_depth.is_none() {
                    out.frag_depth = Some(self.zero_value(Class::Float, 1, 1, None, line)?);
                }
                places.push(Place::Depth);
            }
            return Ok(places);
        }
        if written.contains("gl_Position") {
            if out.main.is_none() {
                out.main = Some(self.zero_value(Class::Float, 4, 1, None, line)?);
            }
            places.extend((0..4).map(Place::Position));
        }
        if written.contains("gl_PointSize") {
            if out.point_size.is_none() {
                out.point_size = Some(self.zero_value(Class::Float, 1, 1, None, line)?);
            }
            places.push(Place::PointSize);
        }
        for i in 0..out.varyings_out.len() {
            let (decl, class, value) = out.varyings_out[i];
            if written.contains(decl.name) {
                if value.is_none() {
                    out.varyings_out[i].2 =
                        Some(self.zero_value(class, decl.width, 1, None, line)?);
                }
                places.extend((0..decl.width).map(|lane| Place::Varying(i, lane)));
            }
        }
        Ok(places)
    }

    /// A lane that is zero until the threads that set `next` leave the loop.
    fn exit_flag(
        &mut self,
        lanes: &mut Vec<Lane>,
        zero: usize,
        next: usize,
        line: usize,
    ) -> Result<usize> {
        let phi = self
            .p
            .push(Expr::Input(Type::F32, GENERAL_LOOP_PLACEHOLDER), line)?;
        lanes.push(Lane {
            place: None,
            ty: Type::F32,
            init: zero,
            phi,
            next,
        });
        Ok(lanes.len() - 1)
    }

    /// Try to make a loop that runs on the GPU. The caller restores the parser
    /// if that is not possible.
    #[allow(clippy::too_many_arguments)]
    fn real_loop(
        &mut self,
        source: &Source<'a>,
        any: bool,
        ranges: bool,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Built {
        // The enclosing loops need a place in the list as well.
        if self.general_loops.len() + self.real_loops >= MAX_GENERAL_LOOPS {
            return Built::No;
        }
        self.real_loops += 1;
        let built = self.build_loop(source, any, ranges, iterations, out, ret, depth);
        self.real_loops -= 1;
        built.unwrap_or(Built::No)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_loop(
        &mut self,
        source: &Source<'a>,
        any: bool,
        ranges: bool,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<Built> {
        let line = source.line;
        let outer = self.cf;
        let scope = self.scope();
        let places = self.written_places(source.start..source.after, out.as_deref_mut(), line)?;
        // Threads that do not reach the loop must not wait for its end.
        let guard = self.full_discard_active(None, line)?;
        if guard.is_some_and(|g| self.const_bool(g) == Some(false)) {
            return Ok(Built::Yes);
        }
        let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
        let first = match source.counter {
            Some(c) => self
                .p
                .push(Expr::Literal(Type::U32, c.start as u32), line)?,
            None => zero,
        };
        self.publish_outputs(out.as_deref());
        let before = Snapshot::take(self, out.as_deref(), *ret, *iterations);

        // From here on, nodes belong to the loop.
        let body_start = self.p.nodes.len();
        let mut lanes = Vec::with_capacity(places.len() + 1);
        if let Some(c) = source.counter {
            let phi = self
                .p
                .push(Expr::Input(Type::I32, GENERAL_LOOP_PLACEHOLDER), line)?;
            lanes.push(Lane {
                place: None,
                ty: Type::I32,
                init: first,
                phi,
                next: phi,
            });
            let mut v = Value::single(phi);
            v.class = Class::Sint;
            self.define(c.index, v)?;
        }
        for place in places {
            let Some(&mut init) = self.slot(out.as_deref_mut(), place) else {
                return Ok(Built::No);
            };
            let ty = self.p.nodes[init].ty();
            let phi = self
                .p
                .push(Expr::Input(ty, GENERAL_LOOP_PLACEHOLDER), line)?;
            lanes.push(Lane {
                place: Some(place),
                ty,
                init,
                phi,
                next: phi,
            });
            *self.slot(out.as_deref_mut(), place).unwrap() = phi;
        }
        self.publish_outputs(out.as_deref());

        self.cf = CtrlFlow {
            in_loop: true,
            ..CtrlFlow::default()
        };
        self.path_conds.clear();
        let mut test = match (source.counter, source.test) {
            (Some(c), _) => {
                let end = self.p.push(Expr::Literal(Type::U32, c.end as u32), line)?;
                Some(
                    self.p
                        .push(Expr::FCompare(FloatCmp::SGt, end, lanes[0].phi), line)?,
                )
            }
            (None, Some((at, end))) => {
                let cond = self.loop_test(at, end, depth)?;
                let mut changed = false;
                for lane in &lanes {
                    if let Some(place) = lane.place {
                        let now = self.slot(out.as_deref_mut(), place).copied();
                        changed |= now != Some(lane.phi);
                    }
                }
                if changed {
                    // What the last test changes counts as well, so it has to
                    // be a part of the body.
                    if self.leave_unless(cond, line)? {
                        return Ok(Built::No);
                    }
                    None
                } else {
                    Some(cond)
                }
            }
            (None, None) => None,
        };
        match test.and_then(|t| self.const_bool(t)) {
            Some(true) => test = None,
            Some(false) => return Ok(Built::No),
            None => {}
        }

        // Index math in the body can rely on the range of the counter.
        let mut counts = None;
        if let Some(c) = source.counter {
            self.loop_tmp_bounds
                .push((lanes[0].phi, i64::from(c.start), i64::from(c.end) - 1));
        } else if ranges
            && let Some(test) = test
            && let Expr::FCompare(FloatCmp::SGt, bound, phi) = self.p.nodes[test]
            && let Some(lane) = lanes.iter().position(|l| l.phi == phi)
            && let Expr::Literal(Type::I32 | Type::U32, start) = self.p.nodes[lanes[lane].init]
            && start as i32 >= 0
        {
            let (_, high) = crate::glsl::graphics::buffer::int_bounds_with(
                &self.p.nodes,
                bound,
                16,
                &self.loop_tmp_bounds,
            );
            let low = i64::from(start);
            if high <= 1 << 20 {
                self.loop_tmp_bounds
                    .push((phi, low, high.saturating_sub(1).max(low)));
                counts = Some(lane);
            }
        }

        let ended = self.iteration(source, scope, iterations, out.as_deref_mut(), ret, depth)?;
        self.loop_tmp_bounds.clone_from(&before.bounds);
        if ended {
            return Ok(Built::Once);
        }
        if self.lookups.len() != before.lookups && !any {
            return Ok(Built::No);
        }
        for lane in &mut lanes {
            if let Some(place) = lane.place {
                let slot = self.slot(out.as_deref_mut(), place).unwrap();
                lane.next = std::mem::replace(slot, lane.init);
            }
        }
        if let Some(c) = source.counter {
            let step = self.p.push(Expr::Literal(Type::U32, c.step), line)?;
            lanes[0].next = self.p.push(Expr::SAdd(lanes[0].phi, step), line)?;
        }
        if let Some(i) = counts
            && !only_grows(&self.p.nodes, lanes[i].next, lanes[i].phi, 12)
        {
            return Ok(Built::WrongRange);
        }

        // Threads leave through `return` and `discard` as well. Only a flag
        // tells afterwards who did.
        let mut broken = self.cf.broken;
        let mut returned = None;
        let mut result = None;
        if let Some(left) = self.cf.returned {
            broken = self.or_pred(broken, left, line)?;
            returned = Some(self.exit_flag(&mut lanes, zero, left, line)?);
            if !same_option(ret.as_ref(), before.ret.as_ref())
                && let Some(value) = *ret
            {
                let first = lanes.len();
                for (i, &next) in value.idx[..value.len].iter().enumerate() {
                    let ty = self.p.nodes[next].ty();
                    let init = match before.ret {
                        Some(old) => old.idx[i],
                        None => zero,
                    };
                    let phi = self
                        .p
                        .push(Expr::Input(ty, GENERAL_LOOP_PLACEHOLDER), line)?;
                    lanes.push(Lane {
                        place: None,
                        ty,
                        init,
                        phi,
                        next,
                    });
                }
                result = Some((value, first));
            }
        }
        let mut killed = None;
        if let Some(out) = out.as_deref_mut()
            && let Some(saved) = &before.out
            && out.discards.len() > saved.discards.len()
        {
            let i = self.exit_flag(&mut lanes, zero, zero, line)?;
            let mut any = zero;
            for d in out.discards.split_off(saved.discards.len()) {
                let hit = match d.cmp {
                    DiscardComparison::Less => self
                        .p
                        .push(Expr::FCompare(FloatCmp::Gt, d.right, d.left), line)?,
                    DiscardComparison::LessEqual => self
                        .p
                        .push(Expr::FCompare(FloatCmp::Ge, d.right, d.left), line)?,
                    DiscardComparison::Equal => self
                        .p
                        .push(Expr::FCompare(FloatCmp::Eq, d.left, d.right), line)?,
                    DiscardComparison::NotEqual => {
                        let equal = self
                            .p
                            .push(Expr::FCompare(FloatCmp::Eq, d.left, d.right), line)?;
                        self.not_pred(equal, line)?
                    }
                };
                any = self.p.push(Expr::FMax(any, hit), line)?;
            }
            lanes[i].next = any;
            killed = Some(i);
            broken = self.or_pred(broken, any, line)?;
        }
        // With every known place back at its start, a difference is something
        // that has no placeholder.
        if !before.matches(self, out.as_deref()) {
            return Ok(Built::No);
        }
        // Such a loop never ends.
        if test.is_none() && broken.is_none() {
            return Ok(Built::No);
        }

        // Give the changed lanes their final slots, and resolve placeholders
        // that turned out constant.
        let first_lane = self.next_lane();
        let mut resolved: Vec<usize> = (0..self.p.nodes.len()).collect();
        let mut kept = Vec::with_capacity(lanes.len());
        for (i, lane) in lanes.iter().enumerate() {
            if lane.next == lane.phi {
                resolved[lane.phi] = lane.init;
            } else {
                kept.push(i);
            }
        }
        if kept.is_empty()
            || kept.len() > FEW_LANES && !any
            || first_lane + kept.len() > MAX_LOOP_LANES
        {
            return Ok(Built::No);
        }
        let first_lane = first_lane as u8;
        for (j, &i) in kept.iter().enumerate() {
            self.p.nodes[lanes[i].phi] =
                Expr::Input(lanes[i].ty, GENERAL_LOOP_VAR_BASE + first_lane + j as u8);
        }
        for node in &mut self.p.nodes[body_start..] {
            *node = node.remap(&resolved);
        }
        for lookup in &mut self.lookups[before.lookups..] {
            lookup.map_sources(|s| resolved[s]);
        }
        for nested in &mut self.general_loops[before.loops..] {
            nested.replace(&resolved);
        }
        for (_, argument, _) in &mut self.trig_ops[before.trig_ops..] {
            *argument = resolved[*argument];
        }
        let cond = match (guard, test.map(|t| resolved[t])) {
            (None, None) => self
                .p
                .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
            (Some(guard), None) => guard,
            (None, Some(test)) => test,
            (Some(guard), Some(test)) => self.p.push(Expr::FMin(guard, test), line)?,
        };
        let mut outs = Vec::with_capacity(kept.len());
        let mut out_of = vec![None; lanes.len()];
        for (j, &i) in kept.iter().enumerate() {
            let slot = GENERAL_LOOP_OUT_BASE + first_lane + j as u8;
            let node = self.p.push(Expr::Input(lanes[i].ty, slot), line)?;
            outs.push(node);
            out_of[i] = Some(node);
            if let Some(place) = lanes[i].place {
                *self.slot(out.as_deref_mut(), place).unwrap() = node;
            }
        }
        self.general_loops.push(GeneralLoop {
            init: kept.iter().map(|&i| lanes[i].init).collect(),
            phis: kept.iter().map(|&i| lanes[i].phi).collect(),
            cond,
            next: kept.iter().map(|&i| resolved[lanes[i].next]).collect(),
            broken: broken.map(|b| resolved[b]),
            early_break: false,
            outs,
            first_lane,
            line,
        });

        self.path_conds.clone_from(&before.path_conds);
        self.cf = outer;
        self.publish_outputs(out.as_deref());
        if let Some((mut value, first)) = result {
            for (i, lane) in value.idx[..value.len].iter_mut().enumerate() {
                *lane = out_of[first + i].unwrap_or(lanes[first + i].init);
            }
            *ret = Some(value);
        }
        if let Some(left) = returned.and_then(|i| out_of[i]) {
            self.cf.returned = self.or_pred(outer.returned, left, line)?;
            self.recompute_active(outer.active, line)?;
        }
        if let (Some(right), Some(out)) = (killed.and_then(|i| out_of[i]), out) {
            out.discards.push(Predicate {
                cmp: DiscardComparison::Less,
                left: zero,
                right,
            });
        }
        self.p.at = source.after;
        Ok(Built::Yes)
    }
}
