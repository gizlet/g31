//! Assignments to variables, or to parts of them that fields, subscripts and
//! a swizzle select.
use super::*;

/// The list that holds a variable, and its index there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Root {
    Name(usize),
    Array(usize),
}

/// What holds the value that an assignment changes.
#[derive(Clone, Debug)]
enum Base {
    Variable(Root),
    Memory(Box<memory::Reference>),
}

/// The left side of an assignment.
#[derive(Clone, Debug)]
pub(super) struct Target {
    base: Base,
    /// The type of a part, before the swizzle.
    ty: Ty,
    /// The first scalar of the part. With subscripts that are only known at
    /// run time there are several, each with the condition for it.
    parts: Vec<(Option<usize>, usize)>,
    swizzle: Option<Swizzle>,
}

/// Components in the order in which they are named.
#[derive(Clone, Copy, Debug)]
pub(super) struct Swizzle {
    lanes: [usize; 4],
    len: usize,
}
impl Swizzle {
    /// Components of a vector with `width` of them.
    pub(super) fn parse(name: Token<'_>, width: usize) -> Result<Self> {
        let alphabet = ["xyzw", "rgba", "stpq"]
            .into_iter()
            .find(|set| name.text.chars().all(|c| set.contains(c)))
            .ok_or(error(name.line, "invalid swizzle"))?;
        let len = name.text.len();
        if len > 4 || width == 1 {
            return Err(error(name.line, "invalid swizzle size"));
        }
        let mut lanes = [0; 4];
        for (lane, c) in lanes.iter_mut().zip(name.text.chars()) {
            *lane = alphabet.find(c).unwrap();
            if *lane >= width {
                return Err(error(name.line, "swizzle out of range"));
            }
        }
        Ok(Self { lanes, len })
    }
    pub(super) fn lanes(&self) -> &[usize] {
        &self.lanes[..self.len]
    }
    pub(super) fn of(&self, v: &Value) -> Value {
        if let [lane] = *self.lanes() {
            return v.part(lane, Ty::plain(v.class, 1, 1));
        }
        let mut out = Value::of(Ty::plain(v.class, self.len, 1));
        for (dst, &lane) in out.idx.iter_mut().zip(self.lanes()) {
            *dst = v.idx[lane];
        }
        out
    }
}

/// A subscript.
pub(super) enum Subscript {
    Constant(usize),
    /// A node with an integer that is known at run time.
    Node(usize),
}

pub(super) fn assigns(operator: &str) -> bool {
    matches!(
        operator,
        "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
    )
}

/// The token behind the fields, swizzles and subscripts of the name at `at`.
pub(super) fn path_end(tokens: &[Token<'_>], at: usize) -> usize {
    let text = |i: usize| tokens.get(i).map_or("", |t| t.text);
    let mut next = at + 1;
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
            _ => return next,
        }
    }
}

impl<'a> Reader<'a> {
    /// The innermost variable of this name, unless it is in memory.
    pub(super) fn variable(&self, name: &str) -> Option<Root> {
        if self.private(name).is_some() {
            return None;
        }
        let array = self.local_arrays.iter().rposition(|a| a.name == name);
        let plain = self.names.iter().rposition(|(n, _)| *n == name);
        match (plain, array) {
            (Some(i), Some(k)) if self.local_arrays[k].after <= i => Some(Root::Name(i)),
            (_, Some(k)) => Some(Root::Array(k)),
            (Some(i), None) => Some(Root::Name(i)),
            (None, None) => None,
        }
    }

    fn is_mutable(&self, root: Root) -> bool {
        match root {
            Root::Name(i) => self.general_locals[i],
            Root::Array(k) => !self.local_arrays[k].constant,
        }
    }

    /// Read `index]`. `count` is the number of elements to choose from.
    pub(super) fn subscript(&mut self, count: usize, depth: usize) -> Result<Subscript> {
        let line = self.p.current().line;
        let first = self.p.current();
        let end = self.p.at + 1;
        let index = self.general_expr(0, depth + 1)?;
        // Only a number is an error if it is too large. Others are the result
        // of a loop or of a call, and can be in code that never runs.
        let digit = first
            .text
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit);
        let number = digit && self.p.at == end;
        self.p.expect("]")?;
        if index.len != 1 || !index.class.is_integer() || index.is_array() {
            return Err(error(line, "subscript must be a scalar integer"));
        }
        match self.p.nodes[index.idx[0]] {
            Expr::Literal(_, k) if (k as usize) < count => Ok(Subscript::Constant(k as usize)),
            Expr::Literal(..) if number => Err(error(line, "subscript out of range")),
            _ => Ok(Subscript::Node(index.idx[0])),
        }
    }

    /// The condition that `node` is `k`.
    fn is_element(&mut self, node: usize, k: usize, line: usize) -> Result<usize> {
        let k = self.p.push(Expr::Literal(Type::U32, k as u32), line)?;
        self.p.push(Expr::FCompare(FloatCmp::IEq, node, k), line)
    }

    /// Note that a subscript chooses from variables in registers. In memory they would take
    /// one access.
    fn choose_from(&mut self, scalars: usize) {
        if self.private_from == usize::MAX {
            self.choices += scalars << (3 * self.real_loops.min(3));
        }
    }

    /// The element of `elements` that a subscript names. The first one stands
    /// for all numbers that are out of range.
    pub(super) fn element(
        &mut self,
        elements: impl ExactSizeIterator<Item = Value>,
        node: usize,
        line: usize,
    ) -> Result<Value> {
        let count = elements.len();
        let mut elements = elements.enumerate();
        let (_, mut chosen) = elements.next().ok_or(error(line, "empty array"))?;
        self.choose_from(count * chosen.len);
        for (k, element) in elements {
            let hit = self.is_element(node, k, line)?;
            chosen = self.merge_value(hit, element, chosen, line)?;
        }
        Ok(chosen)
    }

    pub(super) fn field(&self, id: u16, name: Token<'_>) -> Result<StructField<'a>> {
        let fields = &self.structs[usize::from(id)].fields;
        let field = fields.iter().find(|f| f.name == name.text);
        field
            .cloned()
            .ok_or(error(name.line, "unknown struct field"))
    }

    /// Read a name with its fields, subscripts and swizzle if it is a variable
    /// that the shader may change.
    pub(super) fn target(&mut self, depth: usize) -> Result<Option<Target>> {
        let name = self.p.current();
        let Some(root) = self.variable(name.text).filter(|&r| self.is_mutable(r)) else {
            return self.memory_target(depth);
        };
        self.p.take()?;
        let ty = match root {
            Root::Name(i) => self.names[i].1.ty(),
            Root::Array(k) => self.local_arrays[k].ty(),
        };
        let mut target = Target {
            base: Base::Variable(root),
            ty,
            parts: vec![(None, 0)],
            swizzle: None,
        };
        loop {
            let line = self.p.current().line;
            if target.swizzle.is_some() {
                break;
            }
            if self.p.eat("[") {
                let (count, part) = target
                    .ty
                    .parts()
                    .ok_or(error(line, "subscript of a value without elements"))?;
                match self.subscript(count, depth)? {
                    Subscript::Constant(k) => {
                        for (_, first) in &mut target.parts {
                            *first += k * part.lanes();
                        }
                    }
                    Subscript::Node(node) => {
                        self.choose_from(target.ty.lanes());
                        let outer = std::mem::take(&mut target.parts);
                        for k in 0..count {
                            let hit = self.is_element(node, k, line)?;
                            for &(cond, first) in &outer {
                                let cond = self.and_pred(cond, Some(hit), line)?;
                                target.parts.push((cond, first + k * part.lanes()));
                            }
                        }
                    }
                }
                target.ty = part;
            } else if self.p.eat(".") {
                let name = self.p.take()?;
                match target.ty.struct_id {
                    Some(id) if !target.ty.is_array() => {
                        let field = self.field(id, name)?;
                        for (_, first) in &mut target.parts {
                            *first += field.offset;
                        }
                        target.ty = field.ty;
                    }
                    _ if target.ty.columns != 1 || target.ty.is_array() => {
                        return Err(error(name.line, "invalid swizzle size"));
                    }
                    _ => target.swizzle = Some(Self::written(name, target.ty)?),
                }
            } else {
                break;
            }
        }
        Ok(Some(target))
    }

    /// Components that are assigned to.
    fn written(name: Token<'_>, ty: Ty) -> Result<Swizzle> {
        let swizzle = Swizzle::parse(name, ty.width)?;
        let lanes = swizzle.lanes();
        if (1..lanes.len()).any(|i| lanes[..i].contains(&lanes[i])) {
            return Err(error(name.line, "duplicate component in assignment"));
        }
        Ok(swizzle)
    }

    /// The same as `target` for memory that other threads see.
    fn memory_target(&mut self, depth: usize) -> Result<Option<Target>> {
        let line = self.p.current().line;
        let Some(reference) = self.reference(depth)? else {
            return Ok(None);
        };
        let ty = self.referred(&reference, line)?;
        let plain = ty.struct_id.is_none() && ty.columns == 1 && !ty.is_array();
        let swizzle = if self.p.current().text == "." {
            self.p.take()?;
            let name = self.p.take()?;
            if !plain {
                return Err(error(name.line, "invalid swizzle size"));
            }
            Some(Self::written(name, ty)?)
        } else {
            None
        };
        Ok(Some(Target {
            base: Base::Memory(Box::new(reference)),
            ty,
            parts: Vec::new(),
            swizzle,
        }))
    }

    fn part(&self, root: Root, target: &Target, first: usize) -> Value {
        let elems = match root {
            Root::Name(i) => std::slice::from_ref(&self.names[i].1),
            Root::Array(k) => &self.local_arrays[k].elems[..],
        };
        let lanes = elems[0].len;
        let mut part = Value::of(target.ty);
        for (at, dst) in (first..).zip(&mut part.idx[..target.ty.lanes()]) {
            *dst = elems[at / lanes].idx[at % lanes];
        }
        if part.len == 1 {
            part.idx = Lanes::all(part.idx[0]);
        }
        part
    }

    fn set_part(&mut self, root: Root, target: &Target, first: usize, value: Value) {
        let elems = match root {
            Root::Name(i) => std::slice::from_mut(&mut self.names[i].1),
            Root::Array(k) => &mut self.local_arrays[k].elems[..],
        };
        let lanes = elems[0].len;
        for (at, &src) in (first..).zip(&value.idx[..target.ty.lanes()]) {
            let element = &mut elems[at / lanes];
            if lanes == 1 {
                // The scalar of a variable is repeated.
                element.idx = Lanes::all(src);
            } else {
                element.idx[at % lanes] = src;
            }
        }
    }

    /// The present value of a target.
    pub(super) fn target_value(&mut self, target: &Target, line: usize) -> Result<Value> {
        target.ty.value(line)?;
        let value = match &target.base {
            Base::Memory(reference) => self.load(reference, line)?,
            &Base::Variable(root) => {
                let mut parts = target.parts.iter();
                let mut value = self.part(root, target, parts.next().unwrap().1);
                for &(cond, first) in parts {
                    let part = self.part(root, target, first);
                    value = self.merge_value(cond.unwrap(), part, value, line)?;
                }
                value
            }
        };
        Ok(match target.swizzle {
            Some(swizzle) => swizzle.of(&value),
            None => value,
        })
    }

    /// Change every part of a target, for the threads that mean it and are
    /// active. Returns the new value of the only part. With `reads`, the update
    /// needs the old value and not only its type.
    fn change(
        &mut self,
        target: &Target,
        reads: bool,
        line: usize,
        mut update: impl FnMut(&mut Self, Value) -> Result<Value>,
    ) -> Result<Option<Value>> {
        let root = match &target.base {
            Base::Memory(reference) => {
                let old = match reads {
                    true => self.load(reference, line)?,
                    false => self.undefined_value(target.ty),
                };
                let new = update(self, old.clone())?;
                self.store_changes(reference, &old, &new, line)?;
                return Ok(Some(new));
            }
            &Base::Variable(root) => root,
        };
        let mut only = None;
        for &(cond, first) in &target.parts {
            let old = self.part(root, target, first);
            let new = update(self, old.clone())?;
            let active = self.cf.active;
            self.cf.active = self.and_pred(active, cond, line)?;
            let kept = self.predicate_value(old, new.clone(), line);
            self.cf.active = active;
            self.set_part(root, target, first, kept?);
            only = (target.parts.len() == 1).then_some(new);
        }
        Ok(only)
    }

    /// Store a value of the type of the target.
    pub(super) fn store(&mut self, target: &Target, value: Value, line: usize) -> Result<()> {
        self.operate(target, "=", value, line).map(|_| ())
    }

    fn operate(
        &mut self,
        target: &Target,
        operator: &str,
        value: Value,
        line: usize,
    ) -> Result<Option<Value>> {
        let swizzle = target.swizzle;
        self.change(target, operator != "=", line, |r, old| {
            if old.struct_id.is_some() || old.is_array() {
                if operator != "=" {
                    return Err(error(line, "unsupported operator for this type"));
                }
                return r.coerce_value(value.clone(), old.ty(), line);
            }
            let now = swizzle.map_or(old.clone(), |s| s.of(&old));
            let new = match operator.strip_suffix('=') {
                Some("") | None => value.clone(),
                Some(operator) => r.general_arith(operator, now.clone(), value.clone(), line)?,
            };
            let new = r.coerce_value(new, now.ty(), line)?;
            let Some(swizzle) = swizzle else {
                return Ok(new);
            };
            let mut next = old;
            for (&lane, &scalar) in swizzle.lanes().iter().zip(&new.idx) {
                next.idx[lane] = scalar;
            }
            Ok(next)
        })
    }

    /// `target = value`, or with another operator. Returns the value of the
    /// expression, or None if this is no assignment to a variable.
    pub(super) fn assignment(&mut self, depth: usize) -> Result<Option<Value>> {
        let operator = self.p.tokens.get(path_end(&self.p.tokens, self.p.at));
        if !operator.is_some_and(|t| assigns(t.text)) {
            return Ok(None);
        }
        let Some(target) = self.target(depth)? else {
            return Ok(None);
        };
        let operator = self.p.take()?;
        let line = operator.line;
        let value = self.general_expr(0, depth + 1)?;
        let new = self.operate(&target, operator.text, value.clone(), line)?;
        Ok(Some(match (new, target.swizzle) {
            (Some(new), Some(swizzle)) => swizzle.of(&new),
            (Some(new), None) => new,
            (None, _) if operator.text == "=" => value,
            (None, _) => self.target_value(&target, line)?,
        }))
    }

    /// `++target`, `target++` and the like, or None if there is no such thing.
    pub(super) fn step(&mut self, depth: usize) -> Result<Option<Value>> {
        let token = self.p.current().text;
        let before = matches!(token, "++" | "--");
        let end = path_end(&self.p.tokens, self.p.at);
        let behind = self.p.tokens.get(end);
        let named = token.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
        if !before && !(named && behind.is_some_and(|t| matches!(t.text, "++" | "--"))) {
            return Ok(None);
        }
        let line = self.p.current().line;
        let operator = before.then(|| self.p.take()).transpose()?;
        let target = self
            .target(depth)?
            .ok_or(error(line, "++/-- requires a mutable local"))?;
        let operator = operator.map_or_else(|| self.p.take(), Ok)?;
        let up = operator.text == "++";
        let old = (!before).then(|| self.target_value(&target, line));
        let old = old.transpose()?;
        let swizzle = target.swizzle;
        let new = self.change(&target, true, line, |r, part| match swizzle {
            Some(swizzle) => {
                let stepped = r.stepped(swizzle.of(&part), up, line)?;
                let mut next = part;
                for (i, &lane) in swizzle.lanes().iter().enumerate() {
                    next.idx[lane] = stepped.idx[i];
                }
                Ok(next)
            }
            None => r.stepped(part, up, line),
        })?;
        Ok(Some(match (old, new, swizzle) {
            (Some(old), ..) => old,
            (None, Some(new), Some(swizzle)) => swizzle.of(&new),
            (None, Some(new), None) => new,
            (None, None, _) => self.target_value(&target, line)?,
        }))
    }

    fn stepped(&mut self, value: Value, up: bool, line: usize) -> Result<Value> {
        let one = match value.class {
            Class::Float => Expr::Literal(Type::F32, 1.0f32.to_bits()),
            _ => Expr::Literal(Type::U32, 1),
        };
        let one = Value {
            class: value.class,
            ..Value::single(self.p.push(one, line)?)
        };
        self.general_arith(if up { "+" } else { "-" }, value, one, line)
    }

    /// `T[n](a, b)` or `T[](a, b)`. The elements can be arrays, too.
    pub(super) fn array_constructor(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.take()?;
        let ty = self
            .resolve_type(t.text)
            .ok_or(error(t.line, "unsupported element type"))?;
        let ty = self.array_of(ty, Lengths::NONE, t.line)?;
        let (count, mut element) = (ty.array.outer(), ty.element());
        self.p.expect("(")?;
        let mut elements = Vec::new();
        loop {
            let value = self.general_expr(0, depth + 1)?;
            element = element.closed(&value);
            elements.push(self.coerce_value(value, element, t.line)?);
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        if count != 0 && count != elements.len() {
            return Err(error(t.line, "wrong number of array elements"));
        }
        self.join(element, &elements, t.line)
    }

    /// All that is in brackets here, such as `[3][]`.
    pub(super) fn lengths(&mut self) -> Result<Lengths> {
        let line = self.p.current().line;
        let mut lengths = Lengths::NONE;
        while let Some(length) = self.length_up_to(MAX_ARRAY)? {
            let more = Lengths::one(length).within(lengths);
            lengths = more.ok_or(error(line, "too many arrays in arrays"))?;
        }
        Ok(lengths)
    }

    /// The type of a name, whose own lengths follow. Those behind the type are
    /// `shared`: `float[2] a[3]` is an array of three arrays.
    pub(super) fn array_of(&mut self, ty: Ty, shared: Lengths, line: usize) -> Result<Ty> {
        let array = shared.within(self.lengths()?);
        let array = array.ok_or(error(line, "too many arrays in arrays"))?;
        let nested = array.list().len() > 1;
        let modern = matches!(
            self.language,
            Language::Es(310..) | Language::Desktop(430..)
        );
        if nested && !modern && !self.translated {
            return Err(error(line, "an array of arrays in this language"));
        }
        Ok(Ty { array, ..ty })
    }

    /// `[n]` as the length, `[]` as 0, or None if there is neither.
    pub(super) fn length_up_to(&mut self, most: u32) -> Result<Option<usize>> {
        if !self.p.eat("[") {
            return Ok(None);
        }
        if self.p.eat("]") {
            return Ok(Some(0));
        }
        let line = self.p.current().line;
        let length = self.general_expr(0, 0)?;
        self.p.expect("]")?;
        let bad = error(line, "array length must be a positive integer constant");
        if length.len != 1 || !length.class.is_integer() {
            return Err(bad);
        }
        match self.eval_const_u32(length.idx[0], 0) {
            Some(n) if (1..=most).contains(&n) => Ok(Some(n as usize)),
            _ => Err(bad),
        }
    }

    /// The variables behind a type, up to the semicolon.
    pub(super) fn declare_variables(
        &mut self,
        ty: Ty,
        constant: bool,
        line: usize,
        depth: usize,
    ) -> Result<()> {
        if self.has_opaque(ty) {
            return Err(error(
                line,
                "only uniforms and parameters can have this type",
            ));
        }
        let shared = self.lengths()?;
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let ty = self.array_of(ty, shared, line)?;
            if ty.is_array() {
                let value = if self.p.eat("=") {
                    let value = self.general_expr(0, depth + 1)?;
                    let ty = ty.closed(&value);
                    Some(self.coerce_value(value, ty, line)?)
                } else if constant || ty.array.is_open() {
                    return Err(error(line, "array requires an initializer"));
                } else {
                    None
                };
                let whole = value.as_ref().map_or(ty, Value::ty);
                if !constant && self.private_variable(name, whole, value.as_ref(), line)? {
                    if !self.p.eat(",") {
                        return self.p.expect(";");
                    }
                    continue;
                }
                let elems = match value {
                    Some(value) => split(&value),
                    None => vec![self.zero_value(ty.element(), line)?; ty.array.outer()],
                };
                self.local_arrays.push(LocalArray {
                    name,
                    elems,
                    after: self.names.len(),
                    constant,
                });
            } else {
                let value = if self.p.eat("=") {
                    let value = self.general_expr(0, depth + 1)?;
                    Some(self.coerce_value(value, ty, line)?)
                } else if constant {
                    return Err(error(line, "const local requires initializer"));
                } else {
                    None
                };
                if !constant && self.private_variable(name, ty, value.as_ref(), line)? {
                    if !self.p.eat(",") {
                        return self.p.expect(";");
                    }
                    continue;
                }
                let value = match value {
                    Some(value) => value,
                    None => self.zero_value(ty, line)?,
                };
                self.define(
                    Decl {
                        interpolation: Interpolation::Implicit,
                        name,
                        width: ty.width,
                        line,
                    },
                    value.clone(),
                )?;
                self.general_locals[self.names.len() - 1] = !constant;
                if constant && value.len == 1 && value.class.is_integer() {
                    let number = self.eval_const_u32(value.idx[0], 0);
                    self.blocks.constant(name, number);
                }
            }
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
        }
    }
}

/// The elements of an array value.
pub(super) fn split(value: &Value) -> Vec<Value> {
    let element = value.ty().element();
    (0..value.array.outer())
        .map(|k| value.part(k * element.lanes(), element))
        .collect()
}
