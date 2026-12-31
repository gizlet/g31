//! The control flow of SPIR-V, written as statements of GLSL.
//!
//! A region of blocks runs from a label to the label where the statement
//! around it goes on. A branch to any other place leaves a loop or a `switch`.
use super::*;

/// The blocks that the text can have. Some of them come several times.
const MAX_BLOCKS: usize = 1 << 14;
/// More than what the compiler takes, but nothing that needs a large stack.
const MAX_INDENT: usize = 4 * 80;

/// Where `break` and `continue` lead.
pub(super) enum Frame {
    Loop {
        header: u32,
        merge: u32,
        /// The target of `continue`, or None while that part itself is written.
        next: Option<u32>,
        /// Whether anything goes there before the end of the body.
        continued: bool,
        /// A variable for what leaves the loop from inside of a `switch`.
        left: Option<String>,
    },
    /// A `switch` in the text. Most of them become a chain of `if`.
    Switch {
        merge: u32,
        /// Whether something in it leaves the loop around it.
        leaves: bool,
    },
}

/// A way out of all the statements up to a loop or a `switch`.
enum Exit {
    Break {
        /// Statements with `switch` that are inside of the loop.
        switches: usize,
    },
    Continue,
}

impl<'a> Ctx<'a> {
    fn block(&self, label: u32) -> Option<&'a Block> {
        Some(&self.f.blocks[*self.f.block_idx.get(&label)?])
    }

    fn exit(&self, label: u32) -> Option<Exit> {
        let mut switches = 0;
        for frame in self.frames.iter().rev() {
            match *frame {
                Frame::Switch { merge, .. } if merge == label && switches == 0 => {
                    return Some(Exit::Break { switches });
                }
                Frame::Switch { .. } => switches += 1,
                Frame::Loop { merge, .. } if merge == label => {
                    return Some(Exit::Break { switches });
                }
                Frame::Loop { next, .. } => {
                    return (next == Some(label)).then_some(Exit::Continue);
                }
            }
        }
        None
    }

    /// The labels where the statements around the present place go on.
    fn outside(&self) -> HashSet<u32> {
        let mut labels = HashSet::new();
        for frame in &self.frames {
            match *frame {
                Frame::Switch { merge, .. } => {
                    labels.insert(merge);
                }
                Frame::Loop {
                    header,
                    merge,
                    next,
                    ..
                } => {
                    labels.extend([header, merge]);
                    labels.extend(next);
                }
            }
        }
        labels
    }

    /// Whether a block that `found` accepts can follow on `from` before `end`.
    fn reaches(
        &self,
        from: impl IntoIterator<Item = u32>,
        end: u32,
        found: impl Fn(&Block) -> bool,
    ) -> bool {
        let mut seen = self.outside();
        seen.insert(end);
        let mut work: Vec<u32> = from.into_iter().collect();
        while let Some(label) = work.pop() {
            if !seen.insert(label) {
                continue;
            }
            let Some(blk) = self.block(label) else {
                continue;
            };
            if found(blk) {
                return true;
            }
            work.extend(successors(blk));
        }
        false
    }

    /// Whether a part of a `switch` leaves it only at its end, and neither
    /// from inside of another statement nor into one of the other `starts`.
    fn ends_in_order(&self, start: u32, merge: u32, starts: &[u32]) -> bool {
        let leaves = |blk: &Block| successors(blk).contains(&merge);
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(label) = work.pop() {
            if label == merge || self.exit(label).is_some() || !seen.insert(label) {
                continue;
            }
            if label != start && starts.contains(&label) {
                return false;
            }
            let Some(blk) = self.block(label) else {
                continue;
            };
            match (blk.merge_loop, blk.merge_sel, &blk.term) {
                (Some((after, _)), ..) => work.push(after),
                (_, Some(after), _) => {
                    if leaves(blk) || self.reaches(successors(blk), after, leaves) {
                        return false;
                    }
                    work.push(after);
                }
                (.., Term::Switch { .. }) => return false,
                _ => work.extend(successors(blk)),
            }
        }
        true
    }
}

pub(super) fn successors(blk: &Block) -> Vec<u32> {
    match &blk.term {
        Term::Branch(next) => vec![*next],
        Term::BranchCond(_, yes, no) => vec![*yes, *no],
        Term::Switch {
            default, targets, ..
        } => {
            let targets = targets.iter().map(|&(_, to)| to);
            targets.chain([*default]).collect()
        }
        _ => Vec::new(),
    }
}

/// A loop of a function.
pub(super) struct Loop {
    pub header: u32,
    /// All of its blocks but the header.
    pub inside: HashSet<u32>,
}

impl Function {
    pub(super) fn loops(&self) -> Vec<Loop> {
        let mut loops = Vec::new();
        for blk in &self.blocks {
            let Some((merge, _)) = blk.merge_loop else {
                continue;
            };
            let mut inside = HashSet::new();
            let mut work = successors(blk);
            while let Some(label) = work.pop() {
                if label != merge
                    && label != blk.label
                    && inside.insert(label)
                    && let Some(&at) = self.block_idx.get(&label)
                {
                    work.extend(successors(&self.blocks[at]));
                }
            }
            loops.push(Loop {
                header: blk.label,
                inside,
            });
        }
        loops
    }

    /// Whether it returns only where its blocks end.
    pub(super) fn returns_at_end(&self) -> bool {
        let mut label = self.entry_label;
        for _ in 0..self.blocks.len() {
            let Some(&at) = self.block_idx.get(&label) else {
                return false;
            };
            let blk = &self.blocks[at];
            label = match (blk.merge_loop, blk.merge_sel, &blk.term) {
                (Some((merge, _)), ..) | (_, Some(merge), _) => merge,
                (.., Term::Branch(next)) => *next,
                (.., Term::Return | Term::ReturnVal(_)) => return self.ret_count == 1,
                _ => return false,
            };
        }
        false
    }
}

impl<'a> Emitter<'a> {
    /// Write the blocks from `label` until `stop`. With `last`, the function
    /// ends after them.
    pub(super) fn emit_region(
        &mut self,
        ctx: &mut Ctx<'a>,
        mut label: u32,
        stop: Option<u32>,
        last: bool,
        indent: &str,
    ) -> Result<()> {
        if indent.len() > MAX_INDENT {
            return Err(error(1, "SPIR-V statement nesting limit"));
        }
        while Some(label) != stop {
            if let Some(exit) = ctx.exit(label) {
                self.emit_exit(ctx, exit, indent);
                return Ok(());
            }
            self.blocks += 1;
            if self.blocks > MAX_BLOCKS {
                return Err(error(1, "SPIR-V control flow limit exceeded"));
            }
            let blk = ctx
                .block(label)
                .ok_or_else(|| error(1, "missing SPIR-V block label"))?;
            let next = if let Some((merge, next)) = blk.merge_loop {
                self.emit_loop(ctx, blk, merge, next, indent)?;
                self.go_on(ctx, blk, merge, true, stop, last, indent)?
            } else {
                self.emit_block_insns(ctx, blk, indent)?;
                self.emit_end(ctx, blk, stop, last, indent)?
            };
            match next {
                Some(next) => label = next,
                None => return Ok(()),
            }
        }
        Ok(())
    }

    /// Write what follows on the branch from `from` to `to`.
    fn emit_arm(
        &mut self,
        ctx: &mut Ctx<'a>,
        [from, to]: [u32; 2],
        stop: Option<u32>,
        last: bool,
        indent: &str,
    ) -> Result<()> {
        self.emit_phi_edge(ctx, from, to, indent)?;
        self.emit_region(ctx, to, stop, last, indent)
    }

    fn emit_exit(&mut self, ctx: &mut Ctx<'a>, exit: Exit, indent: &str) {
        let is_loop = |f: &Frame| matches!(f, Frame::Loop { .. });
        let at = ctx.frames.iter().rposition(is_loop);
        let (outer, inner) = ctx.frames.split_at_mut(at.map_or(0, |at| at + 1));
        let statement = match (exit, outer.last_mut()) {
            (Exit::Continue, Some(Frame::Loop { continued, .. })) => {
                *continued = true;
                "continue"
            }
            (Exit::Break { switches: 1.. }, Some(Frame::Loop { left, .. })) => {
                // `break` leaves only the innermost `switch`.
                let name = left.get_or_insert_with(|| {
                    let name = self.fresh_tmp("out");
                    let _ = writeln!(self.local_decls, "    bool {name};");
                    name
                });
                let _ = writeln!(self.body, "{indent}{name} = true;");
                for frame in inner {
                    if let Frame::Switch { leaves, .. } = frame {
                        *leaves = true;
                    }
                }
                "break"
            }
            _ => "break",
        };
        let _ = writeln!(self.body, "{indent}{statement};");
    }

    /// Write how a block ends. Returns the label where the region goes on.
    fn emit_end(
        &mut self,
        ctx: &mut Ctx<'a>,
        blk: &'a Block,
        stop: Option<u32>,
        last: bool,
        indent: &str,
    ) -> Result<Option<u32>> {
        let from = blk.label;
        let inner = format!("{indent}    ");
        match &blk.term {
            &Term::Branch(next) => {
                self.emit_phi_edge(ctx, from, next, indent)?;
                return Ok(Some(next));
            }
            &Term::BranchCond(cond, yes, no) => {
                let (cond, _) = self.val_expr(cond, &ctx.env)?;
                if blk.merge_sel.is_none() {
                    // Leave first, and go on without another level.
                    let leaves = |to| Some(to) != stop && ctx.exit(to).is_some();
                    let (cond, out, next) = match (leaves(yes), leaves(no)) {
                        (true, _) => (cond, yes, Some(no)),
                        (_, true) => (format!("!({cond})"), no, Some(yes)),
                        _ => (cond, yes, None),
                    };
                    let _ = writeln!(self.body, "{indent}if ({cond}) {{");
                    self.emit_arm(ctx, [from, out], stop, last, &inner)?;
                    if next.is_none() {
                        let _ = writeln!(self.body, "{indent}}} else {{");
                        self.emit_arm(ctx, [from, no], stop, last, &inner)?;
                    }
                    let _ = writeln!(self.body, "{indent}}}");
                    if let Some(next) = next {
                        self.emit_phi_edge(ctx, from, next, indent)?;
                    }
                    return Ok(next);
                }
                let _ = writeln!(self.body, "{indent}if ({cond}) {{");
                self.emit_arm(ctx, [from, yes], blk.merge_sel, false, &inner)?;
                if Some(no) != blk.merge_sel || ctx.has_phi_edge(from, no) {
                    let _ = writeln!(self.body, "{indent}}} else {{");
                    self.emit_arm(ctx, [from, no], blk.merge_sel, false, &inner)?;
                }
                let _ = writeln!(self.body, "{indent}}}");
            }
            Term::Switch {
                selector,
                default,
                targets,
            } => {
                let arms = (*selector, *default, &targets[..]);
                let framed = self.emit_switch(ctx, blk, arms, stop, last, indent)?;
                let Some(merge) = blk.merge_sel else {
                    return Ok(None);
                };
                return self.go_on(ctx, blk, merge, framed, stop, last, indent);
            }
            Term::Kill => {
                let _ = writeln!(self.body, "{indent}discard;");
                if let Some(Frame::Switch { .. }) = ctx.frames.last() {
                    let _ = writeln!(self.body, "{indent}break;");
                }
                return Ok(None);
            }
            Term::Return | Term::ReturnVal(_) => {
                if let Term::ReturnVal(value) = blk.term
                    && let Some(slot) = &ctx.ret_slot
                {
                    let (value, _) = self.val_expr(value, &ctx.env)?;
                    let _ = writeln!(self.body, "{indent}{slot} = {value};");
                }
                if !last {
                    self.emit_return(ctx, indent);
                }
                return Ok(None);
            }
            Term::Unreachable => return Ok(None),
        }
        let merge = blk.merge_sel.unwrap();
        self.go_on(ctx, blk, merge, false, stop, last, indent)
    }

    /// Leave the function from the middle of it.
    fn emit_return(&mut self, ctx: &Ctx<'a>, indent: &str) {
        if ctx.f.id == self.m.entry_id {
            if self.m.stage == Stage::Vertex {
                let _ = writeln!(self.body, "{indent}{POSITION}");
            }
            let _ = writeln!(self.body, "{indent}return;");
            return;
        }
        // This is no function in the text, but stands where it is called.
        if let Some(flag) = &ctx.ret_flag {
            let _ = writeln!(self.body, "{indent}{flag} = true;");
        }
        if !ctx.frames.is_empty() {
            let _ = writeln!(self.body, "{indent}break;");
        }
    }

    /// Go on at `merge` after the statement that begins with `blk`. What
    /// has returned in it must skip the rest. `framed` says that `break` ends
    /// the statement.
    #[allow(clippy::too_many_arguments)]
    fn go_on(
        &mut self,
        ctx: &mut Ctx<'a>,
        blk: &'a Block,
        merge: u32,
        framed: bool,
        stop: Option<u32>,
        last: bool,
        indent: &str,
    ) -> Result<Option<u32>> {
        let returns = |b: &Block| matches!(b.term, Term::Return | Term::ReturnVal(_));
        let Some(flag) = ctx.ret_flag.clone() else {
            return Ok(Some(merge));
        };
        if !ctx.reaches([blk.label], merge, returns) {
            return Ok(Some(merge));
        }
        if !ctx.frames.is_empty() {
            // Without a frame of its own, the `break` in the statement has
            // left the one around it.
            if framed {
                let _ = writeln!(self.body, "{indent}if ({flag}) {{");
                let _ = writeln!(self.body, "{indent}    break;");
                let _ = writeln!(self.body, "{indent}}}");
            }
            return Ok(Some(merge));
        }
        let nothing = |b: &Block| b.insns.is_empty() && matches!(b.term, Term::Unreachable);
        if Some(merge) == stop || ctx.block(merge).is_some_and(nothing) {
            return Ok(None);
        }
        let _ = writeln!(self.body, "{indent}if (!{flag}) {{");
        self.emit_region(ctx, merge, stop, last, &format!("{indent}    "))?;
        let _ = writeln!(self.body, "{indent}}}");
        Ok(None)
    }

    /// Returns whether `break` ends it, which is not so in a chain of `if`.
    fn emit_switch(
        &mut self,
        ctx: &mut Ctx<'a>,
        blk: &'a Block,
        (selector, default, targets): (u32, u32, &[(u32, u32)]),
        stop: Option<u32>,
        last: bool,
        indent: &str,
    ) -> Result<bool> {
        let (selector, ty) = self.val_expr(selector, &ctx.env)?;
        let unsigned = self.m.is_int_or_ivec(ty) == Some(false);
        let label = |value: u32| match unsigned {
            true => format!("{value}u"),
            false => fmt_i32(value as i32),
        };
        let mut parts: Vec<(u32, Vec<String>)> = Vec::new();
        for &(value, to) in targets.iter().filter(|&&(_, to)| to != default) {
            match parts.iter_mut().find(|(start, _)| *start == to) {
                Some((_, labels)) => labels.push(label(value)),
                None => parts.push((to, vec![label(value)])),
            }
        }
        let from = blk.label;
        if let Some(merge) = blk.merge_sel {
            let starts = parts.iter().map(|part| part.0);
            let starts: Vec<u32> = starts.chain([default]).collect();
            if !starts
                .iter()
                .all(|&to| ctx.ends_in_order(to, merge, &starts))
            {
                parts.push((default, Vec::new()));
                self.emit_sections(ctx, [from, merge], &selector, parts, indent)?;
                return Ok(true);
            }
        }
        let (stop, last) = match blk.merge_sel {
            Some(merge) => (Some(merge), false),
            None => (stop, last),
        };
        if parts.is_empty() {
            self.emit_arm(ctx, [from, default], stop, last, indent)?;
            return Ok(false);
        }
        let inner = format!("{indent}    ");
        for (i, (to, labels)) in parts.iter().enumerate() {
            let hit = |label| format!("({selector} == {label})");
            let hits: Vec<_> = labels.iter().map(hit).collect();
            let hits = hits.join(" || ");
            let start = if i == 0 { "" } else { "} else " };
            let _ = writeln!(self.body, "{indent}{start}if ({hits}) {{");
            self.emit_arm(ctx, [from, *to], stop, last, &inner)?;
        }
        if Some(default) != stop || ctx.has_phi_edge(from, default) {
            let _ = writeln!(self.body, "{indent}}} else {{");
            self.emit_arm(ctx, [from, default], stop, last, &inner)?;
        }
        let _ = writeln!(self.body, "{indent}}}");
        Ok(false)
    }

    /// Write a real `switch`. The part without a label is for `default`.
    fn emit_sections(
        &mut self,
        ctx: &mut Ctx<'a>,
        [from, merge]: [u32; 2],
        selector: &str,
        mut parts: Vec<(u32, Vec<String>)>,
        indent: &str,
    ) -> Result<()> {
        // A section that goes on with the next one has other values for it.
        for (to, _) in &parts {
            self.emit_phi_edge(ctx, from, *to, indent)?;
        }
        parts.sort_by_key(|(to, _)| ctx.f.block_idx.get(to).copied());
        let before = std::mem::take(&mut self.body);
        ctx.frames.push(Frame::Switch {
            merge,
            leaves: false,
        });
        let _ = writeln!(self.body, "{indent}switch ({selector}) {{");
        for (i, (to, labels)) in parts.iter().enumerate() {
            for label in labels {
                let _ = writeln!(self.body, "{indent}case {label}:");
            }
            if labels.is_empty() {
                let _ = writeln!(self.body, "{indent}default:");
            }
            let _ = writeln!(self.body, "{indent}{{");
            let next = parts.get(i + 1).map_or(merge, |part| part.0);
            self.emit_region(ctx, *to, Some(next), false, &format!("{indent}    "))?;
            let _ = writeln!(self.body, "{indent}}}");
        }
        let _ = writeln!(self.body, "{indent}}}");
        let text = std::mem::replace(&mut self.body, before);
        let leaves = ctx.frames.pop();
        let left = ctx.frames.iter().rev().find_map(|f| match f {
            Frame::Loop { left, .. } => Some(left.clone()),
            Frame::Switch { .. } => None,
        });
        match (leaves, left.flatten()) {
            (Some(Frame::Switch { leaves: true, .. }), Some(left)) => {
                let _ = writeln!(self.body, "{indent}{left} = false;");
                self.body.push_str(&text);
                let _ = writeln!(self.body, "{indent}if ({left}) {{");
                let _ = writeln!(self.body, "{indent}    break;");
                let _ = writeln!(self.body, "{indent}}}");
            }
            _ => self.body.push_str(&text),
        }
        Ok(())
    }

    fn emit_loop(
        &mut self,
        ctx: &mut Ctx<'a>,
        header: &'a Block,
        merge: u32,
        next: u32,
        indent: &str,
    ) -> Result<()> {
        let test = self.loop_test(ctx, header, merge, next)?;
        let condition = test.as_ref().map_or("true", |t| &t.condition);
        let _ = writeln!(self.body, "{indent}while ({condition}) {{");
        let inner = format!("{indent}    ");
        for decl in ctx.phis.get(&Some(header.label)).into_iter().flatten() {
            let _ = writeln!(self.body, "{inner}{decl};");
        }
        let sunk = self.sink_locals(ctx, [header.label, merge], &inner)?;
        ctx.frames.push(Frame::Loop {
            header: header.label,
            merge,
            next: Some(next),
            continued: false,
            left: None,
        });
        let start = match test {
            Some(test) => Some(test.start),
            None => {
                self.emit_block_insns(ctx, header, &inner)?;
                self.emit_end(ctx, header, Some(next), false, &inner)?
            }
        };
        if let Some(start) = start {
            self.emit_region(ctx, start, Some(next), false, &inner)?;
        }
        // What runs before the next iteration.
        if next != header.label {
            if let Some(Frame::Loop {
                next, continued, ..
            }) = ctx.frames.last_mut()
            {
                *next = None;
                if *continued {
                    let _ = writeln!(self.body, "{inner}continue:");
                }
            }
            self.emit_region(ctx, next, Some(header.label), false, &inner)?;
        }
        ctx.frames.pop();
        for (id, before) in sunk {
            ctx.env.insert(id, before);
        }
        let _ = writeln!(self.body, "{indent}}}");
        Ok(())
    }

    /// The test in front of the body, if nothing else comes with it.
    fn loop_test(
        &mut self,
        ctx: &Ctx<'a>,
        header: &'a Block,
        merge: u32,
        next: u32,
    ) -> Result<Option<Test>> {
        // It is in the header, or in the block behind an empty one.
        let blk = match header.term {
            Term::Branch(to) if ctx.is_empty(header, to) && to != next => ctx.block(to),
            Term::BranchCond(..) => Some(header),
            _ => None,
        };
        let Some(blk) = blk.filter(|b| b.label == header.label || b.merge_loop.is_none()) else {
            return Ok(None);
        };
        let Term::BranchCond(cond, yes, no) = blk.term else {
            return Ok(None);
        };
        let (out, start) = match blk.merge_sel {
            Some(after) if no == after && ctx.jumps_to(yes, merge) => (yes, no),
            Some(after) if yes == after && ctx.jumps_to(no, merge) => (no, yes),
            None if yes == merge => (yes, no),
            None if no == merge => (no, yes),
            _ => return Ok(None),
        };
        if start == header.label
            || ctx.has_phi_edge(blk.label, yes)
            || ctx.has_phi_edge(blk.label, no)
            || !is_pure_cond_block(blk)
            || !cond_block_results_only_local(ctx.f, blk)
        {
            return Ok(None);
        }
        let condition = self.try_emit_pure_cond(ctx, blk, cond, out == yes)?;
        Ok(condition.map(|condition| Test { condition, start }))
    }

    /// Declare the variables in a loop that no iteration gets anything from,
    /// and nothing behind the loop. Returns what stood for them before.
    fn sink_locals(
        &mut self,
        ctx: &mut Ctx<'a>,
        [header, merge]: [u32; 2],
        indent: &str,
    ) -> Result<Vec<(u32, Val)>> {
        let mut sunk = Vec::new();
        let this = ctx.loops.iter().find(|l| l.header == header);
        let (Some(this), Some(live)) = (this, &ctx.live) else {
            return Ok(sunk);
        };
        let mut inside = this.inside.clone();
        inside.insert(header);
        for (i, &(pointee, id, _)) in ctx.f.locals.iter().enumerate() {
            if live.is_of(i, id, ctx.f, &inside, [header, merge])
                && let Some(before) = ctx.env.get(&id).cloned()
            {
                let name = self.fresh_tmp("sl");
                let decl = self.m.glsl_var_decl(pointee, &name, &mut self.structs)?;
                let _ = writeln!(self.body, "{indent}{decl};");
                ctx.env.insert(id, Val::Addr(Addr::Expr(name, pointee)));
                sunk.push((id, before));
            }
        }
        Ok(sunk)
    }

    fn try_emit_pure_cond(
        &mut self,
        ctx: &Ctx<'a>,
        blk: &Block,
        cid: u32,
        negate: bool,
    ) -> Result<Option<String>> {
        let mut local: HashMap<u32, (String, u32)> = HashMap::new();
        let mut load_var = |id: u32, local: &HashMap<u32, (String, u32)>| -> Option<String> {
            if let Some((s, _)) = local.get(&id) {
                return Some(s.clone());
            }
            if let Some(Val::Expr(e, _)) = ctx.env.get(&id) {
                return Some(e.clone());
            }
            if self.m.consts.contains_key(&id) {
                return self.m.const_expr(id, &mut self.structs).ok();
            }
            None
        };
        let mut last_cmp: Option<(u32, u16, String, String)> = None;
        let mut last_not: Option<(u32, u32)> = None;
        for ins in &blk.insns {
            match ins.op {
                245 => {} // OpPhi in loop header
                61 if ins.words.len() >= 3 => {
                    let Some(Val::Addr(Addr::Expr(name, _))) = ctx.env.get(&ins.words[2]) else {
                        return Ok(None);
                    };
                    local.insert(ins.words[1], (name.clone(), ins.words[0]));
                }
                168 if ins.words.len() == 3 => {
                    let Some(x) = load_var(ins.words[2], &local) else {
                        return Ok(None);
                    };
                    last_not = Some((ins.words[1], ins.words[2]));
                    local.insert(ins.words[1], (format!("(!({x}))"), ins.words[0]));
                }
                170..=191 if ins.words.len() == 4 => {
                    if (172..=179).contains(&ins.op) {
                        let want_signed = matches!(ins.op, 173 | 175 | 177 | 179);
                        let lhs_ty = local
                            .get(&ins.words[2])
                            .map(|(_, t)| *t)
                            .or_else(|| {
                                ctx.env.get(&ins.words[2]).and_then(|v| match v {
                                    Val::Expr(_, t) => Some(*t),
                                    _ => None,
                                })
                            })
                            .or_else(|| self.m.consts.get(&ins.words[2]).map(|(t, _)| *t));
                        let rhs_ty = local
                            .get(&ins.words[3])
                            .map(|(_, t)| *t)
                            .or_else(|| {
                                ctx.env.get(&ins.words[3]).and_then(|v| match v {
                                    Val::Expr(_, t) => Some(*t),
                                    _ => None,
                                })
                            })
                            .or_else(|| self.m.consts.get(&ins.words[3]).map(|(t, _)| *t));
                        if lhs_ty.and_then(|t| self.m.is_int_or_ivec(t)) != Some(want_signed)
                            || rhs_ty.and_then(|t| self.m.is_int_or_ivec(t)) != Some(want_signed)
                        {
                            return Ok(None);
                        }
                    }
                    let (Some(a), Some(b)) = (
                        load_var(ins.words[2], &local),
                        load_var(ins.words[3], &local),
                    ) else {
                        return Ok(None);
                    };
                    if let Some(sym) = cmp_sym(ins.op) {
                        local.insert(ins.words[1], (format!("({a} {sym} {b})"), ins.words[0]));
                        last_cmp = Some((ins.words[1], ins.op, a, b));
                    } else {
                        return Ok(None);
                    }
                }
                _ => return Ok(None),
            }
        }
        if !negate {
            return Ok(load_var(cid, &local));
        }
        // `exit_cond = !(keep_cond)` -> return `keep_cond` directly!
        if let Some((nid, inner)) = last_not
            && nid == cid
            && let Some(keep) = load_var(inner, &local)
        {
            return Ok(Some(keep));
        }
        // `exit_cond = (a >= b)` -> return `(a < b)` directly!
        if let Some((cmp_id, op, a, b)) = last_cmp
            && cmp_id == cid
            && let Some(inv) = inv_cmp_sym(op)
        {
            return Ok(Some(format!("({a} {inv} {b})")));
        }
        Ok(load_var(cid, &local).map(|s| format!("(!({s}))")))
    }
}

/// The condition of `while`.
struct Test {
    condition: String,
    /// The first block of the body.
    start: u32,
}

impl Ctx<'_> {
    /// Whether nothing happens in `blk` and on the way from it to `next`.
    fn is_empty(&self, blk: &Block, next: u32) -> bool {
        blk.insns.iter().all(|ins| ins.op == 245) && !self.has_phi_edge(blk.label, next)
    }

    /// Whether empty blocks lead from `label` to `end`.
    fn jumps_to(&self, mut label: u32, end: u32) -> bool {
        for _ in 0..8 {
            if label == end {
                return true;
            }
            let Some(blk) = self.block(label) else {
                return false;
            };
            match blk.term {
                Term::Branch(next)
                    if blk.insns.is_empty()
                        && blk.merge_sel.is_none()
                        && blk.merge_loop.is_none()
                        && !self.has_phi_edge(label, next) =>
                {
                    label = next;
                }
                _ => return false,
            }
        }
        false
    }
}

fn is_pure_cond_block(b: &Block) -> bool {
    b.insns.iter().all(|ins| {
        !matches!(
            ins.op,
            57 | 62 | 63 | 87..=98 | 105 | 149..=152 | 207..=215 | 252 | 4416 | 5380
        ) && !has_two_results(ins)
    })
}

fn cond_block_results_only_local(f: &Function, cond_blk: &Block) -> bool {
    let defs: HashSet<u32> = cond_blk
        .insns
        .iter()
        .filter(|i| i.op != 245 && i.words.len() >= 2)
        .map(|i| i.words[1])
        .collect();
    if defs.is_empty() {
        return true;
    }
    for b in &f.blocks {
        if b.label == cond_blk.label {
            continue;
        }
        for ins in &b.insns {
            if ins.words.iter().any(|w| defs.contains(w)) {
                return false;
            }
        }
        match &b.term {
            Term::BranchCond(c, _, _) if defs.contains(c) => return false,
            Term::Switch { selector, .. } if defs.contains(selector) => return false,
            Term::ReturnVal(v) if defs.contains(v) => return false,
            _ => {}
        }
    }
    true
}

fn inv_cmp_sym(op: u16) -> Option<&'static str> {
    Some(match op {
        170 | 180 => "!=",
        171 | 182 => "==",
        172 | 173 | 186 => "<=",
        174 | 175 | 190 => "<",
        176 | 177 | 184 => ">=",
        178 | 179 | 188 => ">",
        _ => return None,
    })
}

/// The type, the name with its dimensions, and the rest of a declaration.
fn declaration(line: &str) -> Option<(&str, &str, &str)> {
    let (ty, rest) = line.split_once(' ')?;
    let name = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '[' | ']');
    if !rest.starts_with('_') || !ty.chars().all(name) {
        return None;
    }
    let end = rest.find([' ', ';'])?;
    Some((ty, &rest[..end], &rest[end..]))
}

/// The parts of `text` that can be names of variables from here.
fn names(text: &str) -> impl Iterator<Item = &str> {
    let words = text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
    words.filter(|w| w.starts_with('_'))
}

/// What a block computes is for all the blocks that it dominates, even where
/// the braces around its text are closed. Declare such variables in front of
/// everything else.
pub(super) fn widen_scopes(body: &mut String, declarations: &mut String) {
    // Whether each pair of braces is open, and where the names belong to.
    let mut open = vec![true];
    let mut stack = vec![0];
    let mut scopes: HashMap<&str, usize> = HashMap::new();
    let mut wide: BTreeSet<&str> = BTreeSet::new();
    for line in body.lines().map(str::trim_start) {
        if line.starts_with('}')
            && let Some(closed) = stack.pop()
        {
            open[closed] = false;
        }
        let declared = declaration(line);
        for name in names(declared.map_or(line, |d| d.2)) {
            if scopes.get(name).is_some_and(|&scope| !open[scope]) {
                wide.insert(name);
            }
        }
        if let Some((_, name, _)) = declared {
            let name = name.split('[').next().unwrap_or(name);
            scopes.insert(name, *stack.last().unwrap_or(&0));
        }
        if line.ends_with('{') {
            stack.push(open.len());
            open.push(true);
        }
    }
    if wide.is_empty() {
        return;
    }
    let mut text = String::with_capacity(body.len());
    let mut done: HashSet<&str> = HashSet::new();
    for line in body.lines() {
        let start = line.trim_start();
        let Some((ty, decl, rest)) = declaration(start) else {
            let _ = writeln!(text, "{line}");
            continue;
        };
        let name = decl.split('[').next().unwrap_or(decl);
        if !wide.contains(name) {
            let _ = writeln!(text, "{line}");
            continue;
        }
        if done.insert(name) {
            let _ = writeln!(declarations, "    {ty} {decl};");
        }
        if rest.starts_with(" =") {
            let _ = writeln!(text, "{}{name}{rest}", &line[..line.len() - start.len()]);
        }
    }
    *body = text;
}
