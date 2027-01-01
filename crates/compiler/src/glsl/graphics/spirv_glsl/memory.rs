//! Buffers and the memory that a workgroup shares.
//!
//! The text has each of them as an array of words. A module says at which byte
//! everything is, so accesses name the bytes, too: `words.f3[16u * i][32]` are
//! three floats, 32 bytes behind the element `i`.
use super::*;

/// A place in memory.
#[derive(Clone, Debug)]
pub(super) struct Place {
    /// The array of words.
    words: String,
    pub(super) ty: u32,
    bytes: u32,
    /// Further bytes that are known at run time only.
    moving: Vec<String>,
    /// How the matrices there are stored.
    matrix: Option<MatLayout>,
    /// Bytes from one component of a vector to the next.
    to_next: u32,
}

/// A buffer that a compute shader reads or changes. The number of its block in
/// the program is that of its place in a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvBuffer {
    pub set: u32,
    pub binding: u32,
    /// Whether the shader takes it as a uniform buffer.
    pub uniform: bool,
}

/// The memory that a shader uses.
#[derive(Default)]
pub(super) struct Memory {
    pub(super) buffers: Vec<SpirvBuffer>,
    /// A bit for each of them that the shader uses.
    pub(super) used: u64,
    /// Set and binding of uniform buffers that other stages than compute shaders read here.
    pub(super) far: HashSet<(u32, u32)>,
    /// Where the variables of a workgroup are, and the bytes of all of them.
    shared: HashMap<u32, u32>,
    pub(super) shared_bytes: u32,
    /// Those that are zero at first.
    cleared: bool,
}

const SHARED: &str = "_shared";

impl SpvModule {
    /// The size of what is in memory, which has a layout from the module or no
    /// gaps at all.
    fn bytes_of(&self, ty: u32, matrix: Option<MatLayout>) -> Result<u32> {
        let bytes = match self.types.get(&ty) {
            Some(Ty::Scalar(ScalarTy::Bool | ScalarTy::Int(32, _) | ScalarTy::Float(32))) => {
                Some(4)
            }
            Some(&Ty::Vec(scalar, n)) => self.bytes_of(scalar, None)?.checked_mul(n),
            Some(&Ty::Mat(column, columns)) => {
                let layout = self.matrix_layout(column, matrix);
                let rows = self.vec_len(column);
                layout
                    .stride
                    .checked_mul(if layout.row_major { rows } else { columns })
            }
            Some(&Ty::Array { len, .. }) => self.stride_of(ty, matrix)?.checked_mul(len),
            Some(Ty::Struct(fields)) => {
                let mut end = 0u32;
                for i in 0..fields.len() as u32 {
                    end = end.max(self.end_of_field(ty, i)?);
                }
                Some(end)
            }
            _ => return Err(error(1, "unsupported SPIR-V type in memory")),
        };
        bytes.ok_or_else(|| error(1, "SPIR-V type is too large"))
    }

    fn end_of_field(&self, ty: u32, i: u32) -> Result<u32> {
        let Some(Ty::Struct(fields)) = self.types.get(&ty) else {
            return Err(error(1, "missing SPIR-V structure"));
        };
        // Only a buffer ends with an array that has no length.
        if let Some(Ty::Open(_)) = self.types.get(&fields[i as usize]) {
            return self.offset_of(ty, i);
        }
        let bytes = self.bytes_of(fields[i as usize], self.member_mat_layout(ty, i))?;
        let end = self.offset_of(ty, i)?.checked_add(bytes);
        end.ok_or_else(|| error(1, "SPIR-V type is too large"))
    }

    fn offset_of(&self, ty: u32, i: u32) -> Result<u32> {
        match self.dec(ty).and_then(|d| d.member_offset.get(&i)) {
            Some(&offset) => Ok(offset),
            None if i == 0 => Ok(0),
            None => self.end_of_field(ty, i - 1),
        }
    }

    /// Bytes between the elements of an array.
    fn stride_of(&self, ty: u32, matrix: Option<MatLayout>) -> Result<u32> {
        match (
            self.dec(ty).and_then(|d| d.array_stride),
            self.types.get(&ty),
        ) {
            (Some(stride), _) => Ok(stride),
            (None, Some(&(Ty::Array { elem, .. } | Ty::Open(elem)))) => self.bytes_of(elem, matrix),
            _ => Err(error(1, "missing SPIR-V array")),
        }
    }

    fn matrix_layout(&self, column: u32, given: Option<MatLayout>) -> MatLayout {
        given.unwrap_or(MatLayout {
            row_major: false,
            stride: 4 * self.vec_len(column),
        })
    }

    /// The block of a buffer, for a variable that is one.
    pub(super) fn is_buffer(&self, g: &GlobalVar) -> bool {
        g.sc == 12 || g.sc == 2 && self.dec(g.pointee).is_some_and(|d| d.buffer)
    }
}

impl Place {
    fn at(&self, ty: u32, bytes: u32) -> Self {
        Self {
            ty,
            bytes: self.bytes + bytes,
            to_next: 4,
            ..self.clone()
        }
    }

    /// The text for `n` scalars that follow each other.
    fn scalars(&self, kind: ScalarTy, n: u32) -> Result<String> {
        let letter = match kind {
            ScalarTy::Float(32) => 'f',
            ScalarTy::Int(32, true) => 'i',
            // Memory has integers for booleans.
            ScalarTy::Int(32, false) | ScalarTy::Bool => 'u',
            _ => return Err(error(1, "unsupported SPIR-V type in memory")),
        };
        let mut text = format!("{}.{letter}{n}", self.words);
        for bytes in &self.moving {
            let _ = write!(text, "[{bytes}]");
        }
        if self.bytes != 0 || self.moving.is_empty() {
            let _ = write!(text, "[{}]", self.bytes);
        }
        Ok(text)
    }
}

impl<'a> Emitter<'a> {
    /// The memory of a global variable, if it is in one that compute shaders
    /// can change, or in a uniform buffer. Other stages have another way to the latter.
    pub(super) fn memory_of(&mut self, g: &GlobalVar) -> Result<Option<Place>> {
        let place = |words, bytes| Place {
            words,
            ty: g.pointee,
            bytes,
            moving: Vec::new(),
            matrix: None,
            to_next: 4,
        };
        if self.m.stage != Stage::Compute && !self.m.is_buffer(g) && !self.is_far(g) {
            return Ok(None);
        }
        if g.sc == 4 {
            let bytes = match self.memory.shared.get(&g.id) {
                Some(&bytes) => bytes,
                None => {
                    // Whole vectors are loaded and stored at once.
                    let start = self.memory.shared_bytes.next_multiple_of(16);
                    let end = start.checked_add(self.m.bytes_of(g.pointee, None)?);
                    let end = end.filter(|&end| end <= super::super::general::MAX_SHARED);
                    self.memory.shared_bytes =
                        end.ok_or_else(|| error(1, "too much memory of a workgroup"))?;
                    self.memory.shared.insert(g.id, start);
                    match g.init.map(|id| self.m.consts.get(&id)) {
                        None => {}
                        Some(Some((_, ConstVal::Null))) => self.memory.cleared = true,
                        Some(_) => return Err(error(1, "unsupported start of shared memory")),
                    }
                    start
                }
            };
            return Ok(Some(place(SHARED.into(), bytes)));
        }
        if !matches!(g.sc, 2 | 12) {
            return Ok(None);
        }
        if !matches!(self.m.types.get(&g.pointee), Some(Ty::Struct(_))) {
            return Err(error(1, "a buffer without a structure"));
        }
        let d = self.m.dec(g.id).cloned().unwrap_or_default();
        let buffer = SpirvBuffer {
            set: d.set.unwrap_or(0),
            binding: d.binding.unwrap_or(0),
            uniform: !self.m.is_buffer(g),
        };
        let k = match self.memory.buffers.iter().position(|b| *b == buffer) {
            Some(k) => k,
            None => {
                self.memory.buffers.push(buffer);
                self.memory.buffers.len() - 1
            }
        };
        if k >= super::super::blocks::TRANSLATED_BUFFERS as usize {
            return Err(error(1, "too many buffers"));
        }
        self.memory.used |= 1 << k;
        Ok(Some(place(format!("_b{k}"), 0)))
    }

    fn is_far(&self, g: &GlobalVar) -> bool {
        let place = |d: &Decs| (d.set.unwrap_or(0), d.binding.unwrap_or(0));
        g.sc == 2
            && self
                .m
                .dec(g.id)
                .is_some_and(|d| self.memory.far.contains(&place(d)))
    }

    /// The part of a place that an index leads to.
    pub(super) fn step_into(
        &mut self,
        place: &Place,
        index: u32,
        env: &HashMap<u32, Val>,
    ) -> Result<Place> {
        let known = self.m.const_u32(index);
        let (mut next, stride) = match self.m.types.get(&place.ty) {
            Some(Ty::Struct(fields)) => {
                let i = known.ok_or_else(|| error(1, "non-const struct index"))?;
                let &ty = fields
                    .get(i as usize)
                    .ok_or_else(|| error(1, "struct index out of bounds"))?;
                let mut next = place.at(ty, self.m.offset_of(place.ty, i)?);
                next.matrix = self.m.member_mat_layout(place.ty, i);
                return Ok(next);
            }
            Some(&(Ty::Array { elem, .. } | Ty::Open(elem))) => {
                let stride = self.m.stride_of(place.ty, place.matrix)?;
                (place.at(elem, 0), stride)
            }
            Some(&Ty::Mat(column, _)) => {
                let layout = self.m.matrix_layout(column, place.matrix);
                let mut next = place.at(column, 0);
                next.matrix = None;
                if layout.row_major {
                    next.to_next = layout.stride;
                    (next, 4)
                } else {
                    (next, layout.stride)
                }
            }
            Some(&Ty::Vec(scalar, _)) => (place.at(scalar, 0), place.to_next),
            _ => return Err(error(1, "unsupported SPIR-V index into memory")),
        };
        let bytes = known.and_then(|i| i.checked_mul(stride)?.checked_add(next.bytes));
        match bytes.filter(|&bytes| bytes < 1 << 31) {
            Some(bytes) => next.bytes = bytes,
            None => {
                let index = self.integers(index, false, env)?;
                next.moving.push(format!("({index} * {stride}u)"));
            }
        }
        Ok(next)
    }

    /// The parts of what is at a place: components that do not follow each
    /// other, columns, elements or fields. None if it is loaded at once.
    fn parts_of(&self, place: &Place) -> Result<Option<Vec<Place>>> {
        let same = |ty, count, stride| {
            let parts = (0..count).map(|i| place.at(ty, i * stride));
            Some(parts.collect::<Vec<_>>())
        };
        Ok(match self.m.types.get(&place.ty) {
            Some(Ty::Scalar(_)) => None,
            Some(Ty::Vec(..)) if place.to_next == 4 => None,
            Some(&Ty::Vec(scalar, n)) => same(scalar, n, place.to_next),
            Some(&Ty::Mat(column, columns)) => {
                let layout = self.m.matrix_layout(column, place.matrix);
                let stride = if layout.row_major { 4 } else { layout.stride };
                let mut parts = same(column, columns, stride);
                for part in parts.iter_mut().flatten() {
                    part.matrix = None;
                    part.to_next = if layout.row_major { layout.stride } else { 4 };
                }
                parts
            }
            Some(&Ty::Array { elem, len }) => {
                let stride = self.m.stride_of(place.ty, place.matrix)?;
                same(elem, len, stride)
            }
            Some(Ty::Struct(fields)) => {
                let mut parts = Vec::with_capacity(fields.len());
                for (i, &ty) in (0..).zip(fields) {
                    let mut part = place.at(ty, self.m.offset_of(place.ty, i)?);
                    part.matrix = self.m.member_mat_layout(place.ty, i);
                    parts.push(part);
                }
                Some(parts)
            }
            _ => return Err(error(1, "unsupported SPIR-V type in memory")),
        })
    }

    pub(super) fn load_memory(&mut self, place: &Place) -> Result<String> {
        let Some(parts) = self.parts_of(place)? else {
            let n = self.m.vec_len(place.ty);
            let kind = self.m.lane_type(place.ty).map(|(_, kind)| kind);
            let kind = kind.ok_or_else(|| error(1, "unsupported SPIR-V type in memory"))?;
            let text = place.scalars(kind, n)?;
            return Ok(match (kind, n) {
                (ScalarTy::Bool, 1) => format!("({text} != 0u)"),
                (ScalarTy::Bool, n) => format!("notEqual({text}, uvec{n}(0u))"),
                _ => text,
            });
        };
        let parts = parts.iter().map(|part| self.load_memory(part));
        let parts = parts.collect::<Result<Vec<_>>>()?.join(", ");
        let ty = self.m.glsl_type(place.ty, &mut self.structs)?;
        Ok(format!("{ty}({parts})"))
    }

    pub(super) fn store_memory(&mut self, place: &Place, value: &str, indent: &str) -> Result<()> {
        let Some(parts) = self.parts_of(place)? else {
            let n = self.m.vec_len(place.ty);
            let kind = self.m.lane_type(place.ty).map(|(_, kind)| kind);
            let kind = kind.ok_or_else(|| error(1, "unsupported SPIR-V type in memory"))?;
            let text = place.scalars(kind, n)?;
            let value = match (kind, n) {
                (ScalarTy::Bool, 1) => format!("uint({value})"),
                (ScalarTy::Bool, n) => format!("uvec{n}({value})"),
                _ => value.into(),
            };
            let _ = writeln!(self.body, "{indent}{text} = {value};");
            return Ok(());
        };
        // Every part needs the value.
        let name = self.fresh_tmp("t");
        let decl = self.m.glsl_var_decl(place.ty, &name, &mut self.structs)?;
        let _ = writeln!(self.body, "{indent}{decl} = {value};");
        let ty = self.m.types.get(&place.ty).cloned();
        for (i, part) in parts.iter().enumerate() {
            let value = match ty {
                Some(Ty::Vec(..)) => format!("{name}.{}", COMP_CHARS[i]),
                Some(Ty::Struct(_)) => format!("{name}._m{i}"),
                _ => format!("{name}[{i}]"),
            };
            self.store_memory(part, &value, indent)?;
        }
        Ok(())
    }

    /// OpArrayLength of the array without a length at the end of a block.
    pub(super) fn array_length(&mut self, block: &Place, field: u32) -> Result<String> {
        let Some(Ty::Struct(fields)) = self.m.types.get(&block.ty) else {
            return Err(error(1, "OpArrayLength needs a block"));
        };
        let array = fields.get(field as usize);
        let &array = array.ok_or_else(|| error(1, "struct index out of bounds"))?;
        let start = self.m.offset_of(block.ty, field)?;
        let stride = self.m.stride_of(array, None)?.max(1);
        let bytes = format!("{}.length() * 4 - {start}", block.words);
        Ok(format!("(uint(max({bytes}, 0)) / {stride}u)"))
    }

    /// The instructions 227 to 242.
    pub(super) fn emit_atomic(
        &mut self,
        ins: &Insn,
        ctx: &mut Ctx<'a>,
        indent: &str,
    ) -> Result<()> {
        // OpAtomicStore has no result.
        let (result, operands) = match ins.op {
            228 => (None, &ins.words[..]),
            _ => (Some((ins.words[0], ins.words[1])), &ins.words[2..]),
        };
        let missing = || error(1, "missing operand of an atomic instruction");
        let (&pointer, rest) = operands.split_first().ok_or_else(missing)?;
        let (_scope, rest) = rest.split_first().ok_or_else(missing)?;
        let (&semantics, rest) = rest.split_first().ok_or_else(missing)?;
        let wants_sign = match ins.op {
            236 | 238 => Some(true),
            237 | 239 => Some(false),
            _ => None,
        };
        let (word, class) = match self.resolve_val(pointer, &ctx.env)? {
            Val::Addr(Addr::Memory(place)) => {
                let own = self.m.is_int_or_ivec(place.ty) == Some(true);
                let signed = wants_sign.unwrap_or(own);
                let word = place.scalars(ScalarTy::Int(32, signed), 1)?;
                let class = match signed {
                    true => TexelClass::Sint,
                    false => TexelClass::Uint,
                };
                (images::Word::Memory(word), class)
            }
            Val::Addr(Addr::Texel(texel)) => {
                let word = images::Word::of(&self.images, texel);
                let images::Word::Image(_, class) = word else {
                    unreachable!()
                };
                // The type of the image says how GLSL compares.
                if wants_sign.is_some_and(|signed| signed != (class == TexelClass::Sint)) {
                    return Err(error(1, "an atomic instruction with another sign"));
                }
                (word, class)
            }
            _ => return Err(error(1, "unsupported pointer of an atomic instruction")),
        };
        let signed = class == TexelClass::Sint;
        let mut operand = |i: usize| {
            let &id = rest.get(i).ok_or_else(missing)?;
            match class {
                TexelClass::Float => Ok(self.val_expr(id, &ctx.env)?.0),
                _ => self.integers(id, signed, &ctx.env),
            }
        };
        let minus = if signed { "(-1)" } else { "4294967295u" };
        let text = match ins.op {
            227 => word.load(),
            228 => word.store(&operand(0)?),
            229 => word.change("Exchange", &operand(0)?),
            // Another semantics is in front of the value and what to compare with.
            230 => word.change("CompSwap", &format!("{}, {}", operand(2)?, operand(1)?)),
            232 => word.change("Add", if signed { "1" } else { "1u" }),
            233 => word.change("Add", minus),
            235 => word.change("Add", &format!("(-{})", operand(0)?)),
            234 | 236..=242 => {
                let name = match ins.op {
                    234 => "Add",
                    236 | 237 => "Min",
                    238 | 239 => "Max",
                    240 => "And",
                    241 => "Or",
                    _ => "Xor",
                };
                word.change(name, &operand(0)?)
            }
            _ => return Err(error(1, "unsupported atomic instruction")),
        };
        // Release, and acquire. Both are in the others as well.
        let semantics = self.m.const_u32(semantics).unwrap_or(u32::MAX);
        if semantics & 0x1c != 0 {
            let _ = writeln!(self.body, "{indent}memoryBarrier();");
        }
        match result {
            Some((ty, id)) => {
                let text = match class {
                    TexelClass::Float => text,
                    _ => self.to_integers(text, signed, ty),
                };
                let name = format!("_e{}_{id}", ctx.call_id);
                let ty_name = self.m.glsl_type(ty, &mut self.structs)?;
                let _ = writeln!(self.body, "{indent}{ty_name} {name} = {text};");
                ctx.env.insert(id, Val::Expr(name, ty));
            }
            None => {
                let _ = writeln!(self.body, "{indent}{text};");
            }
        }
        if semantics & 0x1a != 0 {
            let _ = writeln!(self.body, "{indent}memoryBarrier();");
        }
        Ok(())
    }

    /// OpControlBarrier (224) and OpMemoryBarrier (225).
    pub(super) fn emit_barrier(&mut self, ins: &Insn, indent: &str) -> Result<()> {
        let word = |i: usize| ins.words.get(i).and_then(|&id| self.m.const_u32(id));
        let text = match (ins.op, word(0)) {
            // Threads wait for each other in a workgroup, or not at all.
            (224, Some(2)) => "barrier();",
            (225, _) | (224, Some(4)) => "memoryBarrier();",
            _ => return Err(error(1, "unsupported scope of a barrier")),
        };
        let _ = writeln!(self.body, "{indent}{text}");
        Ok(())
    }

    /// The declarations of all of it.
    pub(super) fn declare_memory(&self, out: &mut String) {
        for (k, buffer) in self.memory.buffers.iter().enumerate() {
            // Only compute shaders write to memory.
            let changes = self.m.stage == Stage::Compute && !buffer.uniform;
            let access = if changes { "" } else { "readonly " };
            let _ = writeln!(
                out,
                "layout(std430, binding = {k}) {access}buffer _B{k} {{ uint _b{k}[]; }};"
            );
        }
        if self.memory.shared_bytes > 0 {
            let words = self.memory.shared_bytes.div_ceil(4);
            let _ = writeln!(out, "shared uint {SHARED}[{words}];");
        }
    }

    /// The statements that clear the shared variables, if one of them wants it.
    pub(super) fn clear_memory(&self, threads: u32, out: &mut String) {
        if !self.memory.cleared {
            return;
        }
        let bytes = self.memory.shared_bytes;
        let _ = write!(
            out,
            "    for (uint _i = 4u * gl_LocalInvocationIndex; _i < {bytes}u; _i += {}u) {{
        {SHARED}.u1[_i] = 0u;
    }}
    barrier();
",
            4 * threads
        );
    }
}
