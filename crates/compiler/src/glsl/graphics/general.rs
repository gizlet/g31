//! General-purpose GLSL ES 1.00 / 3.00+ / Desktop 3.30 graphics frontend.
//!
//! Handles structs, local arrays, overloaded helper functions with `in`/`out`/`inout`
//! parameters, compile-time constant branch pruning, runtime predicated `if`/`else`,
//! `break`/`continue`/`return`, bounded `for`/`while` unrolling, short-circuit
//! `&&`/`||` and ternary `? :` (`FSelect`), inline assignment expressions,
//! 32-bit signed/unsigned arithmetic & comparisons (`FCompare` + `FSelect`),
//! `gl_FragCoord`, `gl_VertexID`, `gl_InstanceID`, uniform arrays and FAU push
//! overflow via `Expr::UniformLoad`, vertex attributes, smooth/flat float & integer
//! varyings, and `sampler2D` lookups.
use super::*;
use crate::glsl::Token;
use g31_bifrost::isa::{Bitwise, DiscardComparison, FloatCmp};
use std::borrow::Cow;

mod acts;
mod builtins;
mod constructors;
mod counters;
mod exchange;
mod images;
mod integers;
mod interface;
mod loops;
mod members;
mod memory;
mod outputs;
mod places;
mod private;
mod qualifiers;
mod textures;
pub(super) use acts::{Act, Deed, GENERAL_ACT_BASE};
pub(super) use builtins::EXACT;
pub(super) use counters::FIRST as FIRST_COUNTERS;
pub use counters::{COUNTER_BUFFERS, COUNTER_BYTES, Counter, CounterBuffer, MAX_COUNTERS};
pub(super) use exchange::Exchange;
pub use images::{IMAGE, Image, ImageFormat, ImageShape, ImageWord, MAX_IMAGES};
pub(super) use loops::Tried;
pub(super) use memory::{Compute, GENERAL_THREAD_BASE};
pub use memory::{MAX_GROUPS, MAX_LOCAL, MAX_SHARED, MAX_THREADS, STORAGE, WORKGROUPS};
pub(super) use outputs::OutputVariable;
use places::{Subscript, Swizzle, Target, assigns, path_end, split};
pub(super) use private::{ATTEMPTS, Private};
#[cfg(test)]
pub(super) mod tests;
mod values;
pub(super) use values::Scope;

/// Raised node budget for complex unrolled/predicated general shaders.
pub(super) const MAX_GENERAL_NODES: usize = 16384;

/// Disjoint Fragment/Vertex `Expr::Input` slot ranges in `Profile::General`.
// Fragment inputs begin immediately after push uniforms. Vertex attributes
// live in a distinct stage and do not consume fragment lookup slots.
pub(super) const GENERAL_VARYING_BASE: u16 = 4 + MAX_GENERAL_FS_PUSH_WORDS as u16;
pub(super) const GENERAL_LOOKUP_BASE: u16 = GENERAL_VARYING_BASE + MAX_GENERAL_INTERFACE as u16 * 4;
pub(super) const MAX_GENERAL_LOOKUPS: usize = 128;
const TOO_MANY_LOOKUPS: &str = "too many unique texture lookups";
pub(super) const GENERAL_LOOKUP_END: u16 = GENERAL_LOOKUP_BASE + (MAX_GENERAL_LOOKUPS as u16) * 4;
pub(super) const GENERAL_FRAG_COORD_X: u16 = GENERAL_LOOKUP_END;
pub(super) const GENERAL_FRAG_COORD_Y: u16 = GENERAL_LOOKUP_END + 1;
pub(super) const GENERAL_FRAG_COORD_Z: u16 = GENERAL_LOOKUP_END + 2;
pub(super) const GENERAL_FRAG_COORD_W: u16 = GENERAL_LOOKUP_END + 3;
/// An integer that is zero for front faces.
pub(super) const GENERAL_FACING: u16 = GENERAL_LOOKUP_END + 4;
pub(super) const GENERAL_POINT_COORD: u16 = GENERAL_LOOKUP_END + 5;
pub(super) const GENERAL_INSTANCE_ID: u16 = GENERAL_LOOKUP_END + 7;
/// 1, or -1 where the rows of the target run down. Fragments only, which have
/// no instances.
pub(super) const GENERAL_ROW_SIGN: u16 = GENERAL_INSTANCE_ID;
pub(super) const GENERAL_TILE_BASE: u16 = GENERAL_LOOKUP_END + 8;
pub(super) const MAX_GENERAL_LOOPS: usize = 64;
/// Values that all loops of a shader together carry from one iteration to the
/// next. Each one has a slot in the loop and a slot for its final value.
pub(super) const MAX_LOOP_LANES: usize = 1024;
/// The samples of the pixel that the primitive covers, in the lower half. Fragments only.
pub(super) const GENERAL_COVERAGE: u16 = GENERAL_TILE_BASE + 4;
pub(super) const GENERAL_LOOP_VAR_BASE: u16 = GENERAL_COVERAGE + 1;
pub(super) const GENERAL_LOOP_OUT_BASE: u16 = GENERAL_LOOP_VAR_BASE + MAX_LOOP_LANES as u16;
/// Any carried value of a loop that is still being parsed.
pub(super) const GENERAL_LOOP_PLACEHOLDER: u16 = GENERAL_LOOP_OUT_BASE + MAX_LOOP_LANES as u16;
/// One bit for each texture lookup of a shader.
pub(super) type Lookups = u128;
const _: () = assert!(MAX_GENERAL_LOOKUPS <= Lookups::BITS as usize);

#[derive(Clone, Debug)]
pub(super) struct GeneralLoop {
    pub init: Vec<usize>,
    pub phis: Vec<usize>,
    pub cond: usize,
    pub next: Vec<usize>,
    pub broken: Option<usize>,
    pub early_break: bool,
    pub outs: Vec<usize>,
    /// Number of its first slot. The loops are in the order of their slots.
    pub first_lane: u16,
    /// What the body does to memory, with the loops in it.
    pub acts: std::ops::Range<usize>,
    pub line: usize,
}
/// The attribute that carries the vertex number. The number of the hardware is
/// of no use, because the draw paths renumber vertices.
pub const VERTEX_ID: &str = "gl_VertexID";
/// Stands in for the attributes of a vertex shader that reads none.
pub const NO_ATTRIBUTE: &str = "gl_";
/// With the name of a sampler behind it, a uniform for width, height and depth
/// of its texture.
pub const TEXTURE_SIZE: &str = "gl_TextureSize.";
/// Samplers in use by both shaders of a program together.
pub const MAX_SAMPLERS: usize = 16;
const MAX_DECLARED_SAMPLERS: usize = 64;
/// Vectors that a vertex shader reads.
pub const MAX_ATTRIBUTES: usize = 16;
/// Vectors that it can declare. Those without a use do not count.
pub(super) const MAX_DECLARED_ATTRIBUTES: usize = 48;
pub(super) const ATTRIBUTE_END: u16 = super::ATTRIBUTE_BASE + 4 * MAX_DECLARED_ATTRIBUTES as u16;
const _: () = assert!(ATTRIBUTE_END <= GENERAL_LOOKUP_BASE);
/// Four-lane slots between the stages. Several varyings can share one.
pub const MAX_VARYINGS: usize = 16;
/// Names that a stage can declare for them.
const MAX_GENERAL_INTERFACE: usize = 4 * MAX_VARYINGS;
/// Tag bit in `Expr::UniformLoad::base_word` distinguishing UBO block members
/// (`GENERAL_UBO_TAG + member_idx`) from default uniform-array / overflow entries.
pub(super) const GENERAL_UBO_TAG: u16 = 0x8000;

/// Per-stage FAU push uniform word budgets (leaving room for viewport/depth,
/// fragcoord Y-flip, and uniform buffer lo/hi; literals use embedded clause
/// constants in `general::encode`).
const MAX_GENERAL_VS_PUSH_WORDS: usize = 56;
const MAX_GENERAL_FS_PUSH_WORDS: usize = 56;
/// The driver has much to say about buffers, too.
const MAX_GENERAL_CS_PUSH_WORDS: usize = 40;

#[derive(Clone, Debug)]
pub(super) struct GeneralUniform<'a> {
    /// With fields and subscripts for a part of a structure.
    pub name: Cow<'a, str>,
    pub width: usize,
    pub columns: usize,
    /// Elements that are no arrays, or 1.
    pub array_len: usize,
    pub lengths: Lengths,
    pub line: usize,
    pub class: Class,
    /// `Some(slot)` in `4..58` when carried in FAU push, `None` when loaded
    /// from the draw's uniform buffer (`Expr::UniformLoad`).
    pub push_slot: Option<u8>,
    /// The words that it starts with if the shader names a value, else none.
    pub initial: Vec<u32>,
    /// Where the shader wants it, or its first element.
    pub location: Option<u16>,
}

/// A sampler, or an element of an array of them.
#[derive(Clone, Debug)]
pub(super) struct GeneralSampler<'a> {
    pub name: Cow<'a, str>,
    pub kind: SamplerKind,
    pub texels: TexelClass,
    pub location: Option<u16>,
    /// The texture unit that it starts with.
    pub unit: Option<u8>,
}
/// Locations of uniforms.
pub const MAX_UNIFORM_LOCATIONS: u32 = 1024;
/// Texture units that a shader can name.
const MAX_UNITS: u32 = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParamQual {
    In,
    Out,
    InOut,
}

/// How long an array is, and then the arrays in it. An array that has as many
/// elements as somebody gives it later has the length 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lengths {
    of: [u16; Self::MOST],
    count: u8,
}
impl Lengths {
    const MOST: usize = 8;
    /// Of what is no array.
    pub const NONE: Self = Self {
        of: [0; Self::MOST],
        count: 0,
    };
    pub const fn one(length: usize) -> Self {
        let mut lengths = Self::NONE;
        lengths.of[0] = length as u16;
        lengths.count = 1;
        lengths
    }
    pub fn list(&self) -> &[u16] {
        &self.of[..usize::from(self.count)]
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Elements of the array, whatever they are.
    pub fn outer(&self) -> usize {
        self.of[0].into()
    }
    /// The lengths of such an element.
    pub fn inner(&self) -> Self {
        let mut inner = Self::NONE;
        for &length in self.list().iter().skip(1) {
            inner.of[usize::from(inner.count)] = length;
            inner.count += 1;
        }
        inner
    }
    /// Those of all arrays but the innermost ones.
    pub fn around(mut self) -> Self {
        if let Some(last) = self.count.checked_sub(1) {
            self.of[usize::from(last)] = 0;
            self.count = last;
        }
        self
    }
    /// Elements that are no arrays. One of what is no array itself.
    pub fn all(&self) -> usize {
        self.list()
            .iter()
            .map(|&length| usize::from(length))
            .product()
    }
    fn is_open(&self) -> bool {
        self.list().contains(&0)
    }
    /// The lengths of an array of these arrays. None if there are too many.
    pub fn within(&self, outer: Self) -> Option<Self> {
        let mut both = outer;
        for &length in self.list() {
            *both.of.get_mut(usize::from(both.count))? = length;
            both.count += 1;
        }
        Some(both)
    }
    /// The subscripts of the element with the number `k` of all.
    pub fn subscripts(&self, mut k: usize) -> String {
        let mut text = String::new();
        for &length in self.list().iter().rev() {
            text.insert_str(0, &format!("[{}]", k % usize::from(length)));
            k /= usize::from(length);
        }
        text
    }
}

/// The type of a variable, a member or a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ty {
    pub class: Class,
    /// Scalars of one element.
    pub width: usize,
    pub columns: usize,
    pub struct_id: Option<u16>,
    pub array: Lengths,
}
impl Ty {
    fn plain(class: Class, width: usize, columns: usize) -> Self {
        Self {
            class,
            width,
            columns,
            struct_id: None,
            array: Lengths::NONE,
        }
    }
    pub(super) fn is_array(&self) -> bool {
        !self.array.is_empty()
    }
    pub(super) fn lanes(self) -> usize {
        self.width * self.array.all()
    }
    fn element(self) -> Self {
        Self {
            array: self.array.inner(),
            ..self
        }
    }
    /// This type with the lengths of `value` where it leaves them open.
    fn closed(mut self, value: &Value) -> Self {
        if self.array.count == value.array.count {
            let lengths = self.array.of.iter_mut().zip(value.array.of);
            for (own, length) in lengths.filter(|(own, _)| **own == 0) {
                *own = length;
            }
        }
        self
    }
    /// Elements that a subscript selects from, and their type.
    fn parts(self) -> Option<(usize, Self)> {
        let rows = self.width / self.columns;
        if self.is_array() {
            Some((self.array.outer(), self.element()))
        } else if self.struct_id.is_some() {
            None
        } else if self.columns > 1 {
            Some((self.columns, Self::plain(self.class, rows, 1)))
        } else if self.width > 1 {
            Some((self.width, Self::plain(self.class, 1, 1)))
        } else {
            None
        }
    }
    /// The type of a value of this type, which holds a limited number of
    /// scalars. Uniform blocks can have larger members.
    fn value(self, line: usize) -> Result<Self> {
        if self.lanes() > MAX_LANES {
            return Err(error(line, "a value with too many components"));
        }
        Ok(self)
    }
}

/// A vector from the buffers of the application. A matrix has one for each of
/// its columns.
#[derive(Clone, Copy, Debug)]
pub(super) struct Attribute<'a> {
    /// The variable, but with the width of the vector.
    pub decl: Decl<'a>,
    pub class: Class,
    /// Number of the column, of so many.
    pub part: u8,
    pub columns: u8,
    /// Where the shader wants this column.
    pub location: Option<u8>,
}

impl Attribute<'_> {
    /// Whether integers come in this vector, and if so, whether they have a
    /// sign. The number of a vertex comes as a float.
    pub fn sign(&self) -> Option<bool> {
        match self.class {
            _ if matches!(self.decl.name, VERTEX_ID | NO_ATTRIBUTE) => None,
            Class::Sint => Some(true),
            Class::Uint => Some(false),
            Class::Float | Class::Bool | Class::Sampler(..) | Class::Counter => None,
        }
    }
}

/// A vector that one stage gives to the next. A variable of another type is
/// taken apart, and its vectors follow each other.
#[derive(Clone, Debug)]
pub(super) struct Varying<'a> {
    /// The variable, but with the width of the vector.
    pub decl: Decl<'a>,
    /// The interface block it is in, or an empty name.
    pub block: &'a str,
    pub class: Class,
    /// Number of the vector in the variable.
    pub part: u8,
    pub location: Option<u8>,
    /// A fragment shader wants no more than the medium precision, for which 16
    /// bits are enough.
    pub coarse: bool,
    /// What a vertex shader leaves here at the end of `main`, and whether it has written
    /// any of it.
    pub value: Option<Value>,
    pub written: bool,
}

/// A vector inside of a value.
#[derive(Clone, Copy, Debug)]
struct VectorPart {
    /// Its first scalar.
    first: usize,
    ty: Ty,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct HelperParam<'a> {
    pub name: &'a str,
    pub qual: ParamQual,
    pub ty: Ty,
}

#[derive(Clone, Debug)]
pub(super) struct HelperFunc<'a> {
    pub name: &'a str,
    /// None for `void`.
    pub ret: Option<Ty>,
    pub params: Vec<HelperParam<'a>>,
    pub body_start: usize,
    pub body_end: usize,
    /// Names of the global variables that a call can change.
    pub changes: Vec<&'a str>,
}

#[derive(Clone, Debug)]
pub(super) struct StructField<'a> {
    pub name: &'a str,
    pub ty: Ty,
    pub offset: usize,
}

#[derive(Clone, Debug)]
pub(super) struct StructDef<'a> {
    pub name: &'a str,
    pub total_lanes: usize,
    pub fields: Vec<StructField<'a>>,
}

#[derive(Clone, Debug)]
pub(super) struct LocalArray<'a> {
    pub name: &'a str,
    pub elems: Vec<Value>,
    /// Number of plain variables that were declared before it.
    pub after: usize,
    pub constant: bool,
}
impl LocalArray<'_> {
    fn ty(&self) -> Ty {
        let element = self.elems[0].ty();
        let array = element.array.within(Lengths::one(self.elems.len()));
        Ty {
            array: array.expect("checked when it was declared"),
            ..element
        }
    }
}
/// Longest array that a shader can declare.
const MAX_ARRAY: u32 = 1024;

/// Predicated SSA control-flow state for `break`, `continue`, `return`,
/// `if`/`else`, `while`, and short-circuit `&&`/`||`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CtrlFlow {
    /// Active execution predicate (`None` = unconditionally active `1.0`).
    pub active: Option<usize>,
    /// Inside a loop: predicate for threads that executed `break` (`1.0` = broken).
    pub broken: Option<usize>,
    /// Inside a loop: predicate for threads that executed `continue` (`1.0` = continued).
    pub continued: Option<usize>,
    /// Inside a function / main: predicate for threads that executed `return` (`1.0` = returned).
    pub returned: Option<usize>,
    /// True inside a loop body.
    pub in_loop: bool,
    /// True inside a `switch`, where `broken` belongs to that statement.
    pub in_switch: bool,
}

/// Compile a vertex or fragment shader with the general GLSL frontend.
pub fn compile_general_shader(stage: Stage, source: &str) -> Result<Shader<'_>> {
    compile(stage, source, false)
}

/// The same for the text that the translator of SPIR-V writes. It has a name
/// for every value, and statements that GLSL does not have.
pub(super) fn compile_translated(stage: Stage, source: &str) -> Result<Shader<'_>> {
    compile(stage, source, true)
}

fn compile(stage: Stage, source: &str, translated: bool) -> Result<Shader<'_>> {
    let first = compile_once(stage, source, translated, 0);
    match first {
        Err(e) if loops::LIMITS.contains(&e.reason) => {
            let more = (1..ATTEMPTS.len()).map(|n| compile_once(stage, source, translated, n));
            more.flatten().next().ok_or(e)
        }
        first => first,
    }
}

impl<'a> Shader<'a> {
    /// Whether subscripts choose from so many elements that it is worth a try to have these
    /// in memory. There is an instruction for each of them, unless it is known after all.
    pub(super) fn chooses_often(&self) -> bool {
        self.choices > 1000
    }

    /// The size of its variables in memory.
    pub(super) fn private_bytes(&self) -> u32 {
        self.compute.private_bytes
    }

    /// Whether all of its variables are in memory. That only makes sense if nothing else
    /// does.
    pub(super) fn is_last_try(&self) -> bool {
        self.attempt + 1 == ATTEMPTS.len()
    }

    /// The same shader with more of its variables in memory, if that is possible.
    pub(super) fn in_memory(&self) -> Option<Self> {
        let more = (self.attempt + 1..ATTEMPTS.len()).filter(|_| self.general);
        let more = more.flat_map(|n| compile_once(self.stage, self.source, self.translated, n));
        let more = more.map(|shader| Shader {
            mesh_alu: self.mesh_alu,
            fast_opt: self.fast_opt,
            disable_fp16_blend: self.disable_fp16_blend || shader.disable_fp16_blend,
            fixed_function_mrt: self.fixed_function_mrt,
            fragment_alu: self.fragment_alu,
            sample_alu: self.sample_alu,
            alpha_test: self.alpha_test,
            trig: self.trig.clone(),
            ..shader
        });
        more.fuse().next()
    }
}

fn compile_once(
    stage: Stage,
    source: &str,
    translated: bool,
    attempt: usize,
) -> Result<Shader<'_>> {
    let max_names = if translated { 8192 } else { 1024 };
    let (p, language, extensions) = preamble_tokens(stage, lex(source)?, true)?;
    let default_precision = !matches!(language, Language::Es(_)) || stage != Stage::Fragment;
    let mut blocks = blocks::Declarations::new(stage, language, 72);
    if translated {
        blocks.most_storage = blocks::TRANSLATED_BUFFERS;
    }
    let shader = Reader {
        p,
        stage,
        language,
        translated,
        default_precision,
        names: names::Names::default(),
        uniforms: Vec::new(),
        blocks,
        block_nodes: Vec::new(),
        tables: Vec::new(),
        integer: Default::default(),
        input: None,
        output: None,
        extra: Vec::new(),
        outputs: Outputs::default(),
        uniform_words: 0,
        profile: Profile::General,
        compat_fragment: false,
        sampler: None,
        second_sampler: None,
        lookups: Vec::new(),
        buffer_sampler: None,
        sampler_precisions: [false; 3],
        sizes: Default::default(),
        fetch: None,
        sampled: false,
        sample_point: false,
        uv: None,
        color: None,
        color_varying: None,
        locations: [None; 3],
        attributes: Vec::new(),
        trig_ops: Vec::new(),
        general_attrs: Vec::new(),
        general_varyings_in: Vec::new(),
        general_varyings_out: Vec::new(),
        exchange: Default::default(),
        general_outputs: Vec::new(),
        undefined: [usize::MAX; 2],
        discards: Vec::new(),
        general_samplers: Vec::new(),
        general_uniforms: Vec::new(),
        uniform_locations: false,
        next_uniform: [None; 2],
        general_ubo_slices: Vec::new(),
        general_loops: Vec::new(),
        compute: Default::default(),
        helpers: Vec::new(),
        structs: Vec::new(),
        local_arrays: Vec::new(),
        general_locals: vec![false; max_names],
        returns: None,
        cf: CtrlFlow::default(),
        path_conds: Vec::new(),
        loop_tmp_bounds: Vec::new(),
        real_loops: 0,
        tried_loops: Vec::new(),
        loop_effort: 0,
        globals: Scope::default(),
        private_from: ATTEMPTS[attempt],
        choices: 0,
        privates: Vec::new(),
        private_top: 0,
        extensions,
    }
    .parse_general()?;
    Ok(Shader {
        source,
        attempt,
        ..shader
    })
}

/// Columns and rows of a matrix type.
fn matrix(ty: &str) -> Option<(usize, usize)> {
    let digit = |b: u8| (b'2'..=b'4').contains(&b).then(|| usize::from(b - b'0'));
    match *ty.strip_prefix("mat")?.as_bytes() {
        [n] => Some((digit(n)?, digit(n)?)),
        [c, b'x', r] => Some((digit(c)?, digit(r)?)),
        _ => None,
    }
}
fn parse_type_spec(ty: &str) -> Option<(Class, usize, usize)> {
    if let Some((columns, rows)) = matrix(ty) {
        return Some((Class::Float, columns * rows, columns));
    }
    match ty {
        "float" => Some((Class::Float, 1, 1)),
        "vec2" => Some((Class::Float, 2, 1)),
        "vec3" => Some((Class::Float, 3, 1)),
        "vec4" => Some((Class::Float, 4, 1)),
        "bool" => Some((Class::Bool, 1, 1)),
        "bvec2" => Some((Class::Bool, 2, 1)),
        "bvec3" => Some((Class::Bool, 3, 1)),
        "bvec4" => Some((Class::Bool, 4, 1)),
        "int" => Some((Class::Sint, 1, 1)),
        "uint" => Some((Class::Uint, 1, 1)),
        "ivec2" => Some((Class::Sint, 2, 1)),
        "ivec3" => Some((Class::Sint, 3, 1)),
        "ivec4" => Some((Class::Sint, 4, 1)),
        "uvec2" => Some((Class::Uint, 2, 1)),
        "uvec3" => Some((Class::Uint, 3, 1)),
        "uvec4" => Some((Class::Uint, 4, 1)),
        _ => None,
    }
}

impl<'a> Reader<'a> {
    fn resolve_type(&self, ty: &str) -> Option<Ty> {
        if let Some((class, width, columns)) = parse_type_spec(ty) {
            return Some(Ty::plain(class, width, columns));
        }
        if let Some(class) = interface::sampler(ty, self.language)
            && (self.has_texture_buffers()
                || !matches!(class, Class::Sampler(SamplerKind::Buffer, _)))
        {
            return Some(Ty::plain(class, 1, 1));
        }
        if ty == "atomic_uint" && self.stage == Stage::Compute {
            return Some(Ty::plain(Class::Counter, 2, 1));
        }
        let id = self.structs.iter().rposition(|s| s.name == ty)?;
        Some(Ty {
            struct_id: Some(id as u16),
            ..Ty::plain(Class::Float, self.structs[id].total_lanes, 1)
        })
    }

    /// The classes of all scalars that a value of this type has.
    fn classes(&self, ty: Ty, out: &mut Vec<Class>) {
        for _ in 0..ty.array.all() {
            match ty.struct_id {
                Some(id) => {
                    for f in &self.structs[usize::from(id)].fields {
                        self.classes(f.ty, out);
                    }
                }
                None => out.extend(std::iter::repeat_n(ty.class, ty.width)),
            }
        }
    }

    /// The vectors that a value of this type consists of.
    fn vectors(&self, ty: Ty, first: usize, out: &mut Vec<VectorPart>) {
        if ty.is_array() {
            let element = ty.element();
            for k in 0..ty.array.outer() {
                self.vectors(element, first + k * element.lanes(), out);
            }
        } else if let Some(id) = ty.struct_id {
            for f in &self.structs[usize::from(id)].fields {
                self.vectors(f.ty, first + f.offset, out);
            }
        } else {
            let rows = ty.width / ty.columns;
            out.extend((0..ty.columns).map(|c| VectorPart {
                first: first + c * rows,
                ty: Ty::plain(ty.class, rows, 1),
            }));
        }
    }

    fn zero_value(&mut self, ty: Ty, line: usize) -> Result<Value> {
        let mut v = Value::of(ty.value(line)?);
        let mut classes = Vec::new();
        self.classes(ty, &mut classes);
        for (dst, class) in v.idx.iter_mut().zip(classes) {
            *dst = self.p.push(Expr::Literal(class.node(), 0), line)?;
        }
        Ok(v)
    }

    /// Define a variable that is no array.
    fn define_variable(
        &mut self,
        name: &'a str,
        value: Value,
        mutable: bool,
        line: usize,
    ) -> Result<()> {
        let decl = Decl {
            interpolation: Interpolation::Implicit,
            name,
            width: value.len,
            line,
        };
        self.define(decl, value)?;
        self.general_locals[self.names.len() - 1] = mutable;
        Ok(())
    }

    fn leaf_with_class(
        &mut self,
        d: Decl<'a>,
        columns: usize,
        base: usize,
        class: Class,
    ) -> Result<Value> {
        let mut v = Value::of(Ty::plain(class, d.width, columns));
        for (i, dst) in v.idx.iter_mut().enumerate().take(d.width) {
            *dst = self
                .p
                .push(Expr::Input(class.node(), (base + i) as u16), d.line)?;
        }
        self.define(d, v.clone())?;
        Ok(v)
    }

    /// Index of an attribute that the shader does not declare.
    fn hidden_attribute(&mut self, name: &'a str, line: usize) -> Result<usize> {
        if let Some(k) = self.general_attrs.iter().position(|a| a.decl.name == name) {
            return Ok(k);
        }
        if self.general_attrs.len() >= MAX_DECLARED_ATTRIBUTES {
            return Err(error(line, "too many vertex attributes"));
        }
        let decl = Decl {
            interpolation: Interpolation::Implicit,
            name,
            width: 1,
            line,
        };
        self.general_attrs.push(Attribute {
            decl,
            class: Class::Sint,
            part: 0,
            columns: 1,
            location: None,
        });
        Ok(self.general_attrs.len() - 1)
    }

    fn vertex_id(&mut self, line: usize) -> Result<usize> {
        let k = self.hidden_attribute(VERTEX_ID, line)?;
        let slot = ATTRIBUTE_BASE + 4 * k as u16;
        let input = self.p.push(Expr::Input(Type::F32, slot), line)?;
        self.p.push(
            Expr::FloatToInt {
                input,
                signed: true,
            },
            line,
        )
    }

    // ---- Predicated control-flow helpers ----

    pub(super) fn const_bool(&self, node: usize) -> Option<bool> {
        self.eval_const_bool(node, 0)
    }

    fn eval_const_u32(&self, node: usize, depth: u8) -> Option<u32> {
        if depth >= 48 {
            return None;
        }
        match self.p.nodes[node] {
            Expr::Literal(Type::U32 | Type::I32, bits) => Some(bits),
            Expr::FloatToInt { input, signed } => {
                let v = self.const_f32(input)?;
                Some(if signed { v as i32 as u32 } else { v as u32 })
            }
            Expr::FSelect { cond, yes, no } => {
                let taken = self.eval_const_bool(cond, depth + 1)?;
                self.eval_const_u32(if taken { yes } else { no }, depth + 1)
            }
            Expr::ToSigned(a) | Expr::ToUnsigned(a) => self.eval_const_u32(a, depth + 1),
            Expr::IAdd(a, b) | Expr::SAdd(a, b) => Some(
                self.eval_const_u32(a, depth + 1)?
                    .wrapping_add(self.eval_const_u32(b, depth + 1)?),
            ),
            Expr::ISub(a, b) | Expr::SSub(a, b) => Some(
                self.eval_const_u32(a, depth + 1)?
                    .wrapping_sub(self.eval_const_u32(b, depth + 1)?),
            ),
            Expr::IMul(a, b) | Expr::SMul(a, b) => Some(
                self.eval_const_u32(a, depth + 1)?
                    .wrapping_mul(self.eval_const_u32(b, depth + 1)?),
            ),
            Expr::Bitwise(op, a, b) => {
                let x = self.eval_const_u32(a, depth + 1)?;
                let y = self.eval_const_u32(b, depth + 1)?;
                Some(match op {
                    Bitwise::And => x & y,
                    Bitwise::Or => x | y,
                    Bitwise::Xor => x ^ y,
                    Bitwise::Shl => x.wrapping_shl(y & 31),
                    Bitwise::Shr => x.wrapping_shr(y & 31),
                    Bitwise::AShr => (x as i32).wrapping_shr(y & 31) as u32,
                })
            }
            _ => None,
        }
    }

    fn eval_const_bool(&self, node: usize, depth: u8) -> Option<bool> {
        if depth >= 48 {
            return None;
        }
        match self.p.nodes[node] {
            Expr::Literal(Type::F32, bits) => Some(f32::from_bits(bits) > 0.0),
            Expr::FSub(one, inner) => {
                if let Expr::Literal(Type::F32, bits) = self.p.nodes[one]
                    && f32::from_bits(bits) == 1.0
                {
                    return Some(!self.eval_const_bool(inner, depth + 1)?);
                }
                None
            }
            Expr::FCompare(cmp, a, b) => {
                if matches!(
                    cmp,
                    FloatCmp::IEq | FloatCmp::SGt | FloatCmp::SGe | FloatCmp::UGt | FloatCmp::UGe
                ) {
                    let x = self.eval_const_u32(a, depth + 1)?;
                    let y = self.eval_const_u32(b, depth + 1)?;
                    return Some(match cmp {
                        FloatCmp::IEq => x == y,
                        FloatCmp::SGt => (x as i32) > (y as i32),
                        FloatCmp::SGe => (x as i32) >= (y as i32),
                        FloatCmp::UGt => x > y,
                        FloatCmp::UGe => x >= y,
                        _ => unreachable!(),
                    });
                }
                let (a, b) = (self.const_f32(a)?, self.const_f32(b)?);
                Some(match cmp {
                    FloatCmp::Eq => a == b,
                    FloatCmp::Gt => a > b,
                    _ => a >= b,
                })
            }
            _ => None,
        }
    }

    fn is_dead(&self) -> bool {
        self.cf
            .active
            .is_some_and(|p| self.const_bool(p) == Some(false))
    }

    fn not_pred(&mut self, p: usize, line: usize) -> Result<usize> {
        if let Some(b) = self.const_bool(p) {
            let bits = if b { 0.0f32 } else { 1.0f32 }.to_bits();
            return self.p.push(Expr::Literal(Type::F32, bits), line);
        }
        let one = self
            .p
            .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?;
        self.p.push(Expr::FSub(one, p), line)
    }

    pub(super) fn and_pred(
        &mut self,
        a: Option<usize>,
        b: Option<usize>,
        line: usize,
    ) -> Result<Option<usize>> {
        match (a, b) {
            (None, x) | (x, None) => Ok(x),
            (Some(x), Some(y)) => {
                if x == y {
                    return Ok(Some(x));
                }
                if let Some(xv) = self.const_bool(x) {
                    return Ok(if xv {
                        Some(y)
                    } else {
                        Some(self.p.push(Expr::Literal(Type::F32, 0), line)?)
                    });
                }
                if let Some(yv) = self.const_bool(y) {
                    return Ok(if yv {
                        Some(x)
                    } else {
                        Some(self.p.push(Expr::Literal(Type::F32, 0), line)?)
                    });
                }
                Ok(Some(self.p.push(Expr::FMin(x, y), line)?))
            }
        }
    }

    fn or_pred(&mut self, a: Option<usize>, b: usize, line: usize) -> Result<Option<usize>> {
        let Some(x) = a else {
            return Ok(Some(b));
        };
        if x == b {
            return Ok(Some(x));
        }
        if let Some(xv) = self.const_bool(x) {
            return Ok(if xv { Some(x) } else { Some(b) });
        }
        if let Some(bv) = self.const_bool(b) {
            return Ok(if bv { Some(b) } else { Some(x) });
        }
        Ok(Some(self.p.push(Expr::FMax(x, b), line)?))
    }

    fn merge_opt_pred(
        &mut self,
        cond: usize,
        then_p: Option<usize>,
        else_p: Option<usize>,
        line: usize,
    ) -> Result<Option<usize>> {
        match (then_p, else_p) {
            (None, None) => Ok(None),
            (Some(a), Some(b)) if a == b => Ok(Some(a)),
            (a, b) => {
                let z = self.p.push(Expr::Literal(Type::F32, 0), line)?;
                let av = a.unwrap_or(z);
                let bv = b.unwrap_or(z);
                if av == bv {
                    return Ok(Some(av));
                }
                if self.const_bool(av) == Some(true) && self.const_bool(bv) == Some(false) {
                    return Ok(Some(cond));
                }
                if self.const_bool(av) == Some(false) && self.const_bool(bv) == Some(true) {
                    return Ok(Some(self.not_pred(cond, line)?));
                }
                Ok(Some(self.p.push(
                    Expr::FSelect {
                        cond,
                        yes: av,
                        no: bv,
                    },
                    line,
                )?))
            }
        }
    }

    fn full_discard_active(&mut self, extra: Option<usize>, line: usize) -> Result<Option<usize>> {
        let mut act = self.and_pred(self.cf.active, extra, line)?;
        let conds = self.path_conds.clone();
        for (c, polarity) in conds {
            let term = if polarity { c } else { self.not_pred(c, line)? };
            act = self.and_pred(act, Some(term), line)?;
        }
        Ok(act)
    }

    fn recompute_active(&mut self, base_active: Option<usize>, line: usize) -> Result<()> {
        let mut act = base_active;
        for exit in [self.cf.broken, self.cf.continued, self.cf.returned]
            .into_iter()
            .flatten()
        {
            let not_e = self.not_pred(exit, line)?;
            act = self.and_pred(act, Some(not_e), line)?;
        }
        self.cf.active = act;
        Ok(())
    }

    /// Predicate a value update against `self.cf.active` (handles float, int, uint, and structs).
    pub(super) fn predicate_value(&mut self, old: Value, new: Value, line: usize) -> Result<Value> {
        let Some(act) = self.cf.active else {
            return Ok(new);
        };
        if let Some(b) = self.const_bool(act) {
            return Ok(if b { new } else { old });
        }
        self.merge_value(act, new, old, line)
    }

    /// `cond ? yes : no`, for values of one type.
    fn merge_value(&mut self, cond: usize, yes: Value, no: Value, line: usize) -> Result<Value> {
        let mut merged = yes.clone();
        for lane in 0..yes.len {
            let (yes, no) = (yes.idx[lane], no.idx[lane]);
            if yes == no || self.is_undefined(no) {
                continue;
            }
            merged.idx[lane] = if self.is_undefined(yes) {
                no
            } else {
                self.p.push(Expr::FSelect { cond, yes, no }, line)?
            };
        }
        Ok(merged)
    }

    fn parse_general(mut self) -> Result<Shader<'a>> {
        let vertex = self.stage == Stage::Vertex;
        let fragment = self.stage == Stage::Fragment;
        self.arrange_qualifiers()?;
        self.builtin_outputs()?;

        // `main` can call functions that follow it.
        let mut main = None;
        while !self.p.current().text.is_empty() {
            let next = self.p.tokens.get(self.p.at + 1);
            if self.p.current().text == "void" && next.is_some_and(|t| t.text == "main") {
                let line = self.p.current().line;
                self.p.at += 2;
                self.p.expect("(")?;
                self.p.eat("void");
                self.p.expect(")")?;
                if self.p.eat(";") {
                    continue;
                }
                self.p.expect("{")?;
                if main.replace(self.p.at).is_some() {
                    return Err(error(line, "more than one main"));
                }
                self.skip_braces(line)?;
                continue;
            }
            if self.p.current().text == "precision" {
                self.parse_general_precision()?;
                continue;
            }
            if self.p.eat("const") {
                self.parse_general_const()?;
                continue;
            }
            if self.memory_declaration()? {
                continue;
            }
            if self.interface_follows() {
                if !self.blocks.declaration(&mut self.p)? {
                    self.interface_declaration()?;
                }
                continue;
            }
            if self.p.eat(";") {
                continue;
            }
            if self.function_follows() {
                self.parse_general_helper()?;
                continue;
            }
            let line = self.p.current().line;
            self.eat_precision();
            let ty = self
                .type_name()?
                .ok_or(error(line, "expected top-level declaration or function"))?;
            if !self.p.eat(";") {
                self.declare_variables(ty, false, line, 0)?;
            }
        }

        if fragment && matches!(self.language, Language::Es(_)) {
            self.outputs
                .validate_es(self.extensions.has(Feature::SecondColor))?;
        }
        self.globals = self.scope();
        self.find_changes();

        let tail = self.p.current();
        self.p.at = main.ok_or(error(tail.line, "main"))?;
        let mut iterations = loops::MAX_COPIES;
        self.general_block(&mut iterations, &mut None, 0)?;
        self.close_scope(self.globals);

        // A counter that only its declaration names is of no use.
        let named = |name: &str| self.p.tokens.iter().filter(|t| t.text == name).count() > 1;
        self.compute.counters.keep(named);
        if self.stage == Stage::Compute {
            let named = |name: &&str| self.p.tokens.iter().any(|t| t.text == *name);
            self.compute.inputs = memory::THREAD_INPUTS.into_iter().filter(named).collect();
        }

        let finished = self.finish_outputs(tail.line)?;
        if fragment && self.outputs.values().next().is_none() {
            let zero = self.p.push(Expr::Literal(Type::F32, 0), tail.line)?;
            let mut black = Value::floats(4, 1);
            black.idx[..4].fill(zero);
            self.outputs.without_color(black, tail.line)?;
        }
        let main = match finished
            .position
            .or_else(|| self.outputs.values().next().cloned())
        {
            Some(value) => value,
            None if self.stage == Stage::Compute => Value::floats(0, 1),
            // Such vertices are somewhere, and nothing useful can be drawn.
            None => self.zero_value(Ty::plain(Class::Float, 4, 1), tail.line)?,
        };
        if vertex && self.general_attrs.is_empty() {
            // The draw paths fetch at least one attribute.
            self.hidden_attribute(NO_ATTRIBUTE, tail.line)?;
        }

        let first_attr = self.general_attrs.first().map(|a| a.decl);
        // Half floats have no room for the bits of an integer.
        let integers = self.outputs.values().any(|color| color.class.is_integer());

        Ok(Shader {
            stage: self.stage,
            language: self.language,
            translated: self.translated,
            source: "",
            attempt: 0,
            choices: self.choices,
            uniforms: Vec::new(),
            blocks: self.blocks,
            block_nodes: Vec::new(),
            tables: Vec::new(),
            integer: Default::default(),
            input: first_attr,
            output: self.general_varyings_out.first().map(|v| v.decl),
            extra: Vec::new(),
            outputs: self.outputs,
            nodes: self.p.nodes,
            lines: self.p.lines,
            main,
            discards: self.discards,
            staged_discard: false,
            staged_tint: false,
            mesh_alu: false,
            fast_opt: true,
            uniform_guard_specs: Vec::new(),
            vs_const_specs: Vec::new(),
            disable_fp16_blend: integers,
            fixed_function_mrt: false,
            fragment_alu: FragmentAlu::default(),
            sample_alu: SampleAlu::default(),
            alpha_test: None,
            trig: None,
            trig_ops: self.trig_ops,
            point_size: finished.point_size,
            frag_depth: finished.frag_depth,
            sample_mask: finished.sample_mask,
            sample_point: self.sample_point,
            varying: None,
            sampler: None,
            second_sampler: None,
            lookups: self.lookups,
            buffer_sampler: None,
            fetch: None,
            sampled_binding: None,
            uv: None,
            color: None,
            color_varying: None,
            locations: [None; 3],
            attributes: Vec::new(),
            clip: [None; 8],
            clip_count: 0,
            general: true,
            general_attrs: self.general_attrs,
            general_varyings_in: self.general_varyings_in,
            general_varyings_out: self.general_varyings_out,
            exchange: self.exchange.finish(self.structs),
            general_samplers: self.general_samplers,
            general_uniforms: self.general_uniforms,
            uniform_locations: self.uniform_locations,
            general_ubo_slices: self.general_ubo_slices,
            general_loops: self.general_loops,
            compute: self.compute,
        })
    }

    /// The name of a type, or a structure that is declared right here.
    fn type_name(&mut self) -> Result<Option<Ty>> {
        let name = self.p.take()?;
        if name.text != "struct" {
            return Ok(self.resolve_type(name.text));
        }
        // Uniform blocks have their own description of the same type. If they
        // cannot use it, a block that does so will be refused.
        let at = self.p.at;
        let named = self.p.current().text != "{";
        if named {
            self.p.at -= 1;
            let _ = self.blocks.structure(&mut self.p);
            self.p.at = at;
        }
        let name = if named {
            self.language.identifier(&mut self.p)?
        } else {
            ""
        };
        let fields = self.struct_fields(false)?;
        let fields = fields.into_iter().map(|(field, _)| field).collect();
        Ok(Some(self.add_struct(name, fields)))
    }

    fn add_struct(&mut self, name: &'a str, fields: Vec<StructField<'a>>) -> Ty {
        let last = fields.last().unwrap();
        let total_lanes = last.offset + last.ty.lanes();
        self.structs.push(StructDef {
            name,
            total_lanes,
            fields,
        });
        Ty {
            struct_id: Some(self.structs.len() as u16 - 1),
            ..Ty::plain(Class::Float, total_lanes, 1)
        }
    }

    /// `{ float a, b[2]; vec3 c; }` Members of interface blocks can have
    /// qualifiers.
    fn struct_fields(&mut self, block: bool) -> Result<Vec<(StructField<'a>, Interpolation)>> {
        let line = self.p.current().line;
        self.p.expect("{")?;
        let mut fields = Vec::new();
        let mut offset = 0usize;
        while !self.p.eat("}") {
            let mut interpolation = Interpolation::Implicit;
            while block
                && matches!(
                    self.p.current().text,
                    "flat" | "smooth" | "in" | "out" | "centroid" | "invariant"
                )
            {
                if matches!(self.p.current().text, "flat" | "smooth") {
                    interpolation = Interpolation::parse(&mut self.p);
                } else {
                    self.p.take()?;
                }
            }
            self.eat_precision();
            let line = self.p.current().line;
            let ty = self
                .type_name()?
                .ok_or(error(line, "unsupported struct field type"))?;
            let shared = self.lengths()?;
            loop {
                let name = self.language.identifier(&mut self.p)?;
                let ty = self.array_of(ty, shared, line)?;
                if ty.array.is_open() {
                    return Err(error(line, "struct field without array length"));
                }
                fields.push((StructField { name, ty, offset }, interpolation));
                offset += ty.lanes();
                if !self.p.eat(",") {
                    break;
                }
            }
            self.p.expect(";")?;
        }
        if fields.is_empty() {
            return Err(error(line, "empty struct unsupported"));
        }
        Ok(fields)
    }

    /// Whether a function starts here, and no variable: `type name(`.
    fn function_follows(&self) -> bool {
        let text = |i: usize| self.p.tokens.get(self.p.at + i).map_or("", |t| t.text);
        let first = usize::from(matches!(text(0), "highp" | "mediump" | "lowp"));
        let mut name = first + 1;
        while text(name) == "[" {
            while !matches!(text(name), "]" | "") {
                name += 1;
            }
            name += 1;
        }
        text(name + 1) == "("
    }

    fn parse_general_precision(&mut self) -> Result<()> {
        let line = self.p.current().line;
        self.p.expect("precision")?;
        let qual = self.p.take()?;
        if !matches!(qual.text, "lowp" | "mediump" | "highp") {
            return Err(error(line, "expected precision qualifier"));
        }
        let ty = self.p.take()?;
        if ty.text == "float" {
            self.default_precision = true;
        }
        self.blocks.set_precision(ty.text, qual.text);
        self.p.expect(";")
    }

    fn parse_general_const(&mut self) -> Result<()> {
        self.eat_precision();
        let line = self.p.current().line;
        let ty = self
            .type_name()?
            .ok_or(error(line, "unsupported const type"))?;
        self.declare_variables(ty, true, line, 0)
    }

    fn eat_precision(&mut self) -> bool {
        self.p.eat("highp") || self.p.eat("mediump") || self.p.eat("lowp")
    }

    fn parse_general_helper(&mut self) -> Result<()> {
        let line = self.p.current().line;
        self.eat_precision();
        let t = self.p.take()?;
        let ret = if t.text == "void" {
            None
        } else {
            let ty = self
                .resolve_type(t.text)
                .ok_or(error(line, "expected top-level declaration or function"))?;
            Some(self.array_of(ty, Lengths::NONE, line)?.value(line)?)
        };
        let name = self.language.identifier(&mut self.p)?;
        self.p.expect("(")?;
        let mut params = Vec::new();
        if !self.p.eat(")") {
            loop {
                if self.p.eat("void") {
                    self.p.expect(")")?;
                    break;
                }
                self.p.eat("const");
                let qual = if self.p.eat("inout") {
                    ParamQual::InOut
                } else if self.p.eat("out") {
                    ParamQual::Out
                } else {
                    self.p.eat("in");
                    ParamQual::In
                };
                self.eat_precision();
                let t = self.p.take()?;
                let ty = self
                    .resolve_type(t.text)
                    .ok_or(error(t.line, "unsupported param type"))?;
                let shared = self.lengths()?;
                // A prototype does not need names.
                let name = match self.p.current().text {
                    "," | ")" | "[" => "",
                    _ => self.language.identifier(&mut self.p)?,
                };
                let ty = self.array_of(ty, shared, t.line)?.value(t.line)?;
                params.push(HelperParam { name, qual, ty });
                if !self.p.eat(",") {
                    self.p.expect(")")?;
                    break;
                }
            }
        }
        if self.p.eat(";") {
            // Calls look for the function when its body is known.
            return Ok(());
        }
        self.p.expect("{")?;
        let body_start = self.p.at;
        self.skip_braces(line)?;
        self.helpers.push(HelperFunc {
            name,
            ret,
            params,
            body_start,
            body_end: self.p.at,
            changes: Vec::new(),
        });
        Ok(())
    }

    /// Find out which global variables every function can change, also through
    /// the functions that it calls.
    fn find_changes(&mut self) {
        let names = (0..self.globals.names).filter(|&i| self.general_locals[i]);
        let mut globals: Vec<&'a str> = names.map(|i| self.names[i].0).collect();
        let arrays = self.local_arrays.iter().filter(|a| !a.constant);
        globals.extend(arrays.map(|a| a.name));
        let bodies: Vec<_> = self
            .helpers
            .iter()
            .map(|h| h.body_start..h.body_end)
            .collect();
        for (i, body) in bodies.iter().enumerate() {
            let written = loops::written_names(&self.p.tokens[body.clone()], true);
            self.helpers[i].changes = globals
                .iter()
                .copied()
                .filter(|name| written.contains(name))
                .collect();
        }
        loop {
            let mut found = false;
            for (i, body) in bodies.iter().enumerate() {
                for k in 0..self.helpers.len() {
                    let name = self.helpers[k].name;
                    let more = self.helpers[k].changes.iter().copied();
                    let more: Vec<_> = more
                        .filter(|change| !self.helpers[i].changes.contains(change))
                        .collect();
                    let mut tokens = self.p.tokens[body.clone()].iter();
                    if !more.is_empty() && tokens.any(|t| t.text == name) {
                        self.helpers[i].changes.extend(more);
                        found = true;
                    }
                }
            }
            if !found {
                return;
            }
        }
    }

    fn skip_braces(&mut self, open_line: usize) -> Result<()> {
        let mut depth = 1usize;
        while depth > 0 {
            let t = self
                .p
                .take()
                .map_err(|_| error(open_line, "unterminated block"))?;
            match t.text {
                "{" => depth += 1,
                "}" => depth -= 1,
                _ => {}
            }
        }
        Ok(())
    }

    fn skip_statement_or_block(&mut self) -> Result<()> {
        let line = self.p.current().line;
        if self.p.eat("{") {
            return self.skip_braces(line);
        }
        if self.p.eat("if") {
            self.p.expect("(")?;
            self.skip_past(")")?;
            self.skip_statement_or_block()?;
            if self.p.eat("else") {
                self.skip_statement_or_block()?;
            }
            return Ok(());
        }
        if self.p.eat("for") || self.p.eat("while") {
            self.p.expect("(")?;
            self.skip_past(")")?;
            return self.skip_statement_or_block();
        }
        if self.p.eat("switch") {
            self.p.expect("(")?;
            self.skip_past(")")?;
            self.p.expect("{")?;
            return self.skip_braces(line);
        }
        if self.p.eat("do") {
            self.skip_statement_or_block()?;
            self.p.expect("while")?;
        }
        while self.p.take()?.text != ";" {}
        Ok(())
    }

    fn coerce_value(&mut self, val: Value, ty: Ty, line: usize) -> Result<Value> {
        let plain = |t: Ty| t.struct_id.is_none() && !t.is_array();
        let mut val = val;
        if plain(ty) && plain(val.ty()) && self.becomes(val.class, ty.class) {
            val = self.convert(val, ty.class, line)?;
        }
        if val.ty() != ty {
            return Err(error(line, "type mismatch"));
        }
        Ok(val)
    }

    fn general_block(
        &mut self,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        while !self.p.eat("}") {
            if self.is_dead() && !self.at_continued() {
                // Current branch has statically exited via unconditional break/continue/return.
                self.skip_statement_or_block()?;
                continue;
            }
            self.general_stmt(iterations, ret, depth)?;
        }
        Ok(())
    }

    /// Whether `continue:` is next, the label where a translated loop goes on
    /// after `continue;`. It is directly in the body of the loop.
    fn at_continued(&self) -> bool {
        let next = self.p.tokens.get(self.p.at + 1);
        self.translated
            && self.p.current().text == "continue"
            && next.is_some_and(|t| t.text == ":")
    }

    fn general_stmt(
        &mut self,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        if depth >= MAX_DEPTH {
            return Err(error(self.p.current().line, "statement nesting limit"));
        }
        let t = self.p.current();
        if self.p.eat(";") {
            return Ok(());
        }
        if self.p.eat("{") {
            let scope = self.scope();
            self.general_block(iterations, ret, depth + 1)?;
            self.close_scope(scope);
            return Ok(());
        }
        if self.p.eat("break") {
            if !self.cf.in_loop && !self.cf.in_switch {
                return Err(error(t.line, "break outside loop or switch"));
            }
            self.p.expect(";")?;
            let act = match self.cf.active {
                Some(p) => p,
                None => self
                    .p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?,
            };
            self.cf.broken = self.or_pred(self.cf.broken, act, t.line)?;
            self.cf.active = Some(self.p.push(Expr::Literal(Type::F32, 0), t.line)?);
            return Ok(());
        }
        let continued = self.at_continued();
        if self.p.eat("continue") {
            if !self.cf.in_loop {
                return Err(error(t.line, "continue outside loop"));
            }
            if continued {
                self.p.expect(":")?;
                self.cf.continued = None;
                return self.recompute_active(None, t.line);
            }
            self.p.expect(";")?;
            let act = match self.cf.active {
                Some(p) => p,
                None => self
                    .p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?,
            };
            self.cf.continued = self.or_pred(self.cf.continued, act, t.line)?;
            self.cf.active = Some(self.p.push(Expr::Literal(Type::F32, 0), t.line)?);
            return Ok(());
        }
        if self.p.eat("return") {
            if !self.p.eat(";") {
                let ty = self
                    .returns
                    .ok_or(error(t.line, "return with an unexpected value"))?;
                let v = self.general_expr(0, depth + 1)?;
                let v = self.coerce_value(v, ty, t.line)?;
                self.p.expect(";")?;
                *ret = Some(match ret.take() {
                    None => v,
                    Some(prev) => self.predicate_value(prev, v, t.line)?,
                });
            }
            let act = match self.cf.active {
                Some(p) => p,
                None => self
                    .p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?,
            };
            self.cf.returned = self.or_pred(self.cf.returned, act, t.line)?;
            self.cf.active = Some(self.p.push(Expr::Literal(Type::F32, 0), t.line)?);
            return Ok(());
        }
        if self.p.eat("discard") {
            if self.stage != Stage::Fragment {
                return Err(error(t.line, "discard requires a fragment shader"));
            }
            self.p.expect(";")?;
            let zero = self.p.push(Expr::Literal(Type::F32, 0), t.line)?;
            if let Some(act) = self.full_discard_active(None, t.line)? {
                self.discards.push(Predicate {
                    cmp: DiscardComparison::Less,
                    left: zero,
                    right: act,
                });
            } else {
                self.discards.push(Predicate {
                    cmp: DiscardComparison::Equal,
                    left: zero,
                    right: zero,
                });
            }
            return Ok(());
        }
        if self.p.eat("for") {
            return self.general_for(iterations, ret, depth, t.line);
        }
        if self.p.eat("while") {
            return self.general_while(iterations, ret, depth, t.line);
        }
        if self.p.eat("do") {
            return self.general_do(iterations, ret, depth, t.line);
        }
        if self.p.eat("switch") {
            return self.general_switch(iterations, ret, depth, t.line);
        }
        if self.p.eat("if") {
            return self.general_if(iterations, ret, depth, t.line);
        }
        if self.general_local_decl(depth)? {
            return Ok(());
        }
        if t.text == "precision" {
            return self.parse_general_precision();
        }
        self.general_exprs(depth)?;
        self.p.expect(";")
    }

    fn general_local_decl(&mut self, depth: usize) -> Result<bool> {
        let saved = self.p.at;
        let is_const = self.p.eat("const");
        self.eat_precision();
        let t = self.p.current();
        if t.text != "struct" {
            // A constructor starts an expression.
            let next = self.p.tokens.get(path_end(&self.p.tokens, self.p.at));
            if self.resolve_type(t.text).is_none() || next.is_some_and(|t| t.text == "(") {
                self.p.at = saved;
                return Ok(false);
            }
        }
        let ty = self
            .type_name()?
            .ok_or(error(t.line, "unsupported declaration type"))?;
        if !self.p.eat(";") {
            self.declare_variables(ty, is_const, t.line, depth)?;
        }
        Ok(true)
    }

    /// Labels only select where to enter the statements: a section without
    /// `break` continues with the next one.
    fn general_switch(
        &mut self,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.p.expect("(")?;
        let selector = self.general_exprs(depth)?;
        self.p.expect(")")?;
        if selector.len != 1 || !selector.class.is_integer() {
            return Err(error(line, "switch requires a scalar integer"));
        }
        self.p.expect("{")?;
        let open = self.p.at;
        self.skip_braces(line)?;
        let after = self.p.at;

        // `default` needs to know that no other label matches.
        let mut labels: Vec<(usize, Option<usize>)> = Vec::new();
        let mut matched = None;
        self.p.at = open;
        while self.p.at < after - 1 {
            let t = self.p.current();
            if self.p.eat("case") {
                let value = self.general_expr(0, depth + 1)?;
                self.p.expect(":")?;
                let hit = self
                    .general_compare("==", selector.clone(), value, t.line)?
                    .idx[0];
                matched = self.or_pred(matched, hit, t.line)?;
                labels.push((self.p.at, Some(hit)));
            } else if self.p.eat("default") {
                self.p.expect(":")?;
                labels.push((self.p.at, None));
            } else {
                self.skip_statement_or_block()?;
            }
        }
        let none = match matched {
            Some(hit) => self.not_pred(hit, line)?,
            None => self
                .p
                .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
        };

        let outer = self.cf;
        let scope = self.scope();
        self.cf.broken = None;
        self.cf.in_switch = true;
        let mut entered = None;
        for (at, hit) in labels {
            entered = self.or_pred(entered, hit.unwrap_or(none), line)?;
            let base = self.and_pred(outer.active, entered, line)?;
            self.recompute_active(base, line)?;
            self.p.at = at;
            while !matches!(self.p.current().text, "case" | "default" | "}") {
                if self.is_dead() {
                    self.skip_statement_or_block()?;
                } else {
                    self.general_stmt(iterations, ret, depth + 1)?;
                }
            }
        }
        self.close_scope(scope);
        self.p.at = after;
        self.cf = CtrlFlow {
            continued: self.cf.continued,
            returned: self.cf.returned,
            ..outer
        };
        self.recompute_active(outer.active, line)
    }

    fn general_if(
        &mut self,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.p.expect("(")?;
        let cond = self.general_exprs(depth)?;
        self.p.expect(")")?;
        if cond.len != 1 || cond.class != Class::Bool {
            return Err(error(line, "if condition must be a scalar boolean"));
        }

        // Compile-time constant condition folding: skip dead branch completely.
        if let Some(taken) = self.const_bool(cond.idx[0]) {
            if taken {
                self.exec_branch(iterations, ret, depth + 1)?;
                if self.p.eat("else") {
                    self.skip_statement_or_block()?;
                }
            } else {
                self.skip_statement_or_block()?;
                if self.p.eat("else") {
                    self.exec_branch(iterations, ret, depth + 1)?;
                }
            }
            return Ok(());
        }

        // Fast-path `if (cond) discard;` / `if (cond) { discard; }` when no `else`.
        if self.stage == Stage::Fragment && self.peek_only_discard() {
            let braced = self.p.eat("{");
            self.p.expect("discard")?;
            self.p.expect(";")?;
            if braced {
                self.p.expect("}")?;
            }
            let has_else = self.p.eat("else");
            let eff = self.full_discard_active(Some(cond.idx[0]), line)?;
            let pred_node = eff.unwrap_or(cond.idx[0]);
            let pred = match self.p.nodes[pred_node] {
                Expr::FCompare(FloatCmp::Gt, a, b) => Predicate {
                    cmp: DiscardComparison::Less,
                    left: b,
                    right: a,
                },
                Expr::FCompare(FloatCmp::Ge, a, b) => Predicate {
                    cmp: DiscardComparison::LessEqual,
                    left: b,
                    right: a,
                },
                Expr::FCompare(FloatCmp::Eq, a, b) => Predicate {
                    cmp: DiscardComparison::Equal,
                    left: a,
                    right: b,
                },
                _ => {
                    let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
                    Predicate {
                        cmp: DiscardComparison::Less,
                        left: zero,
                        right: pred_node,
                    }
                }
            };
            self.discards.push(pred);
            if !has_else {
                return Ok(());
            }
            // If there is an `else`, fall back cleanly by running the else branch under `!cond`.
            let before_cf = self.cf;
            let not_c = self.not_pred(cond.idx[0], line)?;
            self.cf.active = self.and_pred(before_cf.active, Some(not_c), line)?;
            self.exec_branch(iterations, ret, depth + 1)?;
            // Threads can have left through the `else` branch.
            self.recompute_active(before_cf.active, line)?;
            return Ok(());
        }

        self.both_arms(cond.idx[0], iterations, ret, depth, line)
    }

    fn merge_opt_value(
        &mut self,
        cond_id: usize,
        then_v: Option<Value>,
        else_v: Option<Value>,
        line: usize,
    ) -> Result<Option<Value>> {
        match (then_v, else_v) {
            (None, None) => Ok(None),
            (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
            (Some(tv), Some(ev)) => self.merge_value(cond_id, tv, ev, line).map(Some),
        }
    }

    fn exec_branch(
        &mut self,
        iterations: &mut u32,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        let scope = self.scope();
        if self.p.eat("{") {
            self.general_block(iterations, ret, depth)?;
        } else {
            self.general_stmt(iterations, ret, depth)?;
        }
        self.close_scope(scope);
        Ok(())
    }

    fn peek_only_discard(&self) -> bool {
        let a = &self.p.tokens[self.p.at..];
        (a.len() >= 2 && a[0].text == "discard" && a[1].text == ";")
            || (a.len() >= 4
                && a[0].text == "{"
                && a[1].text == "discard"
                && a[2].text == ";"
                && a[3].text == "}")
    }

    /// Expressions with commas between them. The value is that of the last.
    pub(super) fn general_exprs(&mut self, depth: usize) -> Result<Value> {
        loop {
            let value = self.general_expr(0, depth + 1)?;
            if !self.p.eat(",") {
                return Ok(value);
            }
        }
    }

    pub(super) fn general_expr(&mut self, minimum: u8, depth: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(error(self.p.current().line, "expression nesting limit"));
        }
        if minimum == 0
            && let Some(assigned) = self.assignment(depth)?
        {
            return Ok(assigned);
        }
        let mut lhs = self.general_unary(depth)?;
        loop {
            let op = self.p.current();
            let prec = match op.text {
                "||" => 1,
                "^^" => 2,
                "&&" => 3,
                "|" => 4,
                "^" => 5,
                "&" => 6,
                "==" | "!=" => 7,
                "<" | "<=" | ">" | ">=" => 8,
                "<<" | ">>" => 9,
                "+" | "-" => 10,
                "*" | "/" | "%" => 11,
                _ => break,
            };
            if prec < minimum {
                break;
            }
            self.p.take()?;
            if matches!(op.text, "&&" | "||") {
                if lhs.len != 1 || lhs.class != Class::Bool {
                    return Err(error(op.line, "logical operator expects scalar boolean"));
                }
                let prev_act = self.cf.active;
                let rhs_cond = if op.text == "&&" {
                    lhs.idx[0]
                } else {
                    self.not_pred(lhs.idx[0], op.line)?
                };
                self.cf.active = self.and_pred(prev_act, Some(rhs_cond), op.line)?;
                let rhs = self.general_expr(prec + 1, depth + 1)?;
                self.cf.active = prev_act;
                lhs = if op.text == "&&" {
                    self.general_logical_and(lhs, rhs, op.line)?
                } else {
                    self.general_logical_or(lhs, rhs, op.line)?
                };
                continue;
            }
            let rhs = self.general_expr(prec + 1, depth + 1)?;
            lhs = match op.text {
                "==" | "!=" => self.equality(op.text, lhs, rhs, op.line)?,
                "<" | "<=" | ">" | ">=" => self.general_compare(op.text, lhs, rhs, op.line)?,
                "^^" => {
                    if lhs.class != Class::Bool || rhs.class != Class::Bool {
                        return Err(error(op.line, "logical operator expects scalar boolean"));
                    }
                    self.equality("!=", lhs, rhs, op.line)?
                }
                _ => self.general_arith(op.text, lhs, rhs, op.line)?,
            };
        }
        if minimum == 0 && self.p.eat("?") {
            let line = self.p.current().line;
            if lhs.len != 1 || lhs.class != Class::Bool {
                return Err(error(line, "ternary condition must be scalar boolean"));
            }
            let prev_act = self.cf.active;
            self.cf.active = self.and_pred(prev_act, Some(lhs.idx[0]), line)?;
            let yes = self.general_expr(0, depth + 1)?;
            self.p.expect(":")?;
            let not_c = self.not_pred(lhs.idx[0], line)?;
            self.cf.active = self.and_pred(prev_act, Some(not_c), line)?;
            let no = self.general_expr(0, depth + 1)?;
            self.cf.active = prev_act;
            let (yes, no) = self.alike(yes, no, line)?;
            if yes.ty() != no.ty() {
                return Err(error(line, "type mismatch"));
            }
            if let Some(taken) = self.const_bool(lhs.idx[0]) {
                return Ok(if taken { yes } else { no });
            }
            lhs = self.merge_value(lhs.idx[0], yes, no, line)?;
        }
        Ok(lhs)
    }

    fn general_unary(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.current();
        if depth >= MAX_DEPTH {
            return Err(error(t.line, "expression nesting limit"));
        }
        let mut val = if t.text == "!" {
            self.p.take()?;
            let v = self.general_unary(depth + 1)?;
            if v.len != 1 || v.class != Class::Bool {
                return Err(error(t.line, "! expects scalar boolean"));
            }
            Value::boolean(self.not_pred(v.idx[0], t.line)?)
        } else if t.text == "~" {
            self.p.take()?;
            let v = self.general_unary(depth + 1)?;
            if !v.class.is_integer() || v.is_array() {
                return Err(error(t.line, "~ expects integer operand"));
            }
            let all_ones = self.p.push(Expr::Literal(Type::U32, u32::MAX), t.line)?;
            let mut out = v;
            for lane in &mut out.idx[..out.len] {
                *lane = self.p.push(
                    Expr::Bitwise(Bitwise::Xor, *lane, all_ones).fold(&self.p.nodes),
                    t.line,
                )?;
            }
            out
        } else if let Some(v) = self.step(depth)? {
            v
        } else if t.text == "+" {
            self.p.take()?;
            self.general_unary(depth + 1)?
        } else if t.text == "-" {
            self.p.take()?;
            let v = self.general_unary(depth + 1)?;
            if v.struct_id.is_some() || v.is_array() {
                return Err(error(t.line, "unsupported operator for this type"));
            }
            if v.class != Class::Float {
                let mut zero = Value::single(self.p.push(Expr::Literal(Type::U32, 0), t.line)?);
                zero.class = v.class;
                self.integer_binary("-", zero, v, t.line)?
            } else {
                let mut result = v.clone();
                let minus_one = self
                    .p
                    .push(Expr::Literal(Type::F32, (-1.0f32).to_bits()), t.line)?;
                for i in 0..v.len {
                    result.idx[i] = match self.p.nodes[v.idx[i]] {
                        Expr::Literal(Type::F32, bits) => self
                            .p
                            .push(Expr::Literal(Type::F32, bits ^ 0x8000_0000), t.line)?,
                        _ => self.p.push(Expr::FMul(v.idx[i], minus_one), t.line)?,
                    };
                }
                result
            }
        } else if t.text == "(" {
            self.p.take()?;
            let v = self.general_exprs(depth)?;
            self.p.expect(")")?;
            v
        } else {
            self.general_primary(depth)?
        };
        // Fields, swizzles and subscripts.
        loop {
            if self.p.eat("[") {
                let line = self.p.current().line;
                let (count, part) = val
                    .ty()
                    .parts()
                    .ok_or(error(line, "subscript of a value without elements"))?;
                let element = |k: usize| val.part(k * part.lanes(), part);
                val = match self.subscript(count, depth)? {
                    Subscript::Constant(k) => element(k),
                    Subscript::Node(node) => self.element((0..count).map(element), node, line)?,
                };
                continue;
            }
            if val.is_array() && self.eat_length() {
                let line = self.p.current().line;
                val = self.signed_number(val.array.outer(), line)?;
                continue;
            }
            if !self.p.eat(".") {
                break;
            }
            let name = self.p.take()?;
            val = match val.struct_id {
                Some(id) if !val.is_array() => {
                    let field = self.field(id, name)?;
                    val.part(field.offset, field.ty)
                }
                _ if val.columns != 1 || val.is_array() => {
                    return Err(error(name.line, "invalid swizzle size"));
                }
                _ => Swizzle::parse(name, val.len)?.of(&val),
            };
        }
        Ok(val)
    }

    /// Numbers that `glGetIntegerv` returns as well.
    fn limit_constant(&self, name: &str) -> Option<&'static [i32]> {
        let old = self.language == Language::Es(100);
        if let Some(limit) = memory::limit(name) {
            let known = matches!(self.language, Language::Es(310..));
            return known.then_some(limit);
        }
        let single: &[i32; 1] = match name {
            "gl_MaxVertexAttribs" => &[16],
            "gl_MaxVertexUniformVectors" | "gl_MaxFragmentUniformVectors" => &[1024],
            "gl_MaxVertexUniformComponents" | "gl_MaxFragmentUniformComponents" => &[4096],
            "gl_MaxVaryingVectors" => &[15],
            "gl_MaxVertexOutputVectors" if !old => &[16],
            "gl_MaxFragmentInputVectors" if !old => &[15],
            "gl_MaxVertexTextureImageUnits" | "gl_MaxTextureImageUnits" => &[16],
            "gl_MaxCombinedTextureImageUnits" if matches!(self.language, Language::Es(_)) => &[48],
            "gl_MaxCombinedTextureImageUnits" => &[32],
            "gl_MinProgramTexelOffset" if !old => &[-8],
            "gl_MaxProgramTexelOffset" if !old => &[7],
            "gl_MaxDrawBuffers" => &[8],
            _ => return None,
        };
        Some(single)
    }

    /// Skip `.length()`.
    fn eat_length(&mut self) -> bool {
        let next = self.p.tokens[self.p.at..].iter().map(|t| t.text);
        let found = next.take(4).eq([".", "length", "(", ")"]);
        if found {
            self.p.at += 4;
        }
        found
    }

    fn signed_number(&mut self, n: usize, line: usize) -> Result<Value> {
        let mut v = Value::single(self.p.push(Expr::Literal(Type::U32, n as u32), line)?);
        v.class = Class::Sint;
        Ok(v)
    }

    #[inline(never)]
    fn general_primary(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.current();
        let next = self.p.tokens.get(self.p.at + 1);
        if next.is_some_and(|n| n.text == "(") {
            // A function of the shader can have the name of a builtin one.
            if self.helper_follows() {
                self.p.take()?;
                return self.call_helper(t.text, depth, t.line);
            }
            if math::builtin(t.text) {
                self.p.take()?;
                return self.math_call(t.text, depth, t.line);
            }
            if let Some(value) = self.builtin(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.integer_builtin(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.texture_call(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.memory_call(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.counter_call(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.image_call(depth)? {
                return Ok(value);
            }
        }
        // Struct constructor `Acc(v, w)`
        if let Some(sid) = self.structs.iter().rposition(|s| s.name == t.text)
            && self
                .p
                .tokens
                .get(self.p.at + 1)
                .is_some_and(|n| n.text == "(")
        {
            self.p.take()?;
            let ty = self.resolve_type(t.text).unwrap();
            return self.struct_constructor(sid as u16, ty, depth, t.line);
        }
        // An array constructor.
        if self
            .p
            .tokens
            .get(self.p.at + 1)
            .is_some_and(|n| n.text == "[")
            && self.resolve_type(t.text).is_some()
        {
            return self.array_constructor(depth);
        }
        let variable = self.variable(t.text);
        if let Some(places::Root::Array(k)) = variable {
            self.p.take()?;
            if self.eat_length() {
                return self.signed_number(self.local_arrays[k].elems.len(), t.line);
            }
            if !self.p.eat("[") {
                let array = self.local_arrays[k].clone();
                return self.join(array.ty().element(), &array.elems, t.line);
            }
            let count = self.local_arrays[k].elems.len();
            return match self.subscript(count, depth)? {
                Subscript::Constant(i) => Ok(self.local_arrays[k].elems[i].clone()),
                Subscript::Node(node) => {
                    let elems = self.local_arrays[k].elems.clone();
                    self.element(elems.into_iter(), node, t.line)
                }
            };
        }
        // Variables hide all that follows, also those in memory.
        if variable.is_none() {
            if self.private(t.text).is_some()
                && let Some(value) = self.memory_value(depth)?
            {
                return Ok(value);
            }
            if let Some(value) = self.uniform_array(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.block_member(depth)? {
                return Ok(value);
            }
            if let Some(value) = self.memory_value(depth)? {
                return Ok(value);
            }
        }
        let t = self.p.take()?;
        if let Some(value) = self.thread_number(t.text, t.line)? {
            return Ok(value);
        }
        Ok(match t.text {
            "true" => Value::boolean(
                self.p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?,
            ),
            "false" => Value::boolean(self.p.push(Expr::Literal(Type::F32, 0), t.line)?),
            "gl_FragCoord" if self.stage == Stage::Fragment => {
                let mut v = Value::floats(4, 1);
                v.idx[0] = self
                    .p
                    .push(Expr::Input(Type::F32, GENERAL_FRAG_COORD_X), t.line)?;
                v.idx[1] = self
                    .p
                    .push(Expr::Input(Type::F32, GENERAL_FRAG_COORD_Y), t.line)?;
                v.idx[2] = self
                    .p
                    .push(Expr::Input(Type::F32, GENERAL_FRAG_COORD_Z), t.line)?;
                v.idx[3] = self
                    .p
                    .push(Expr::Input(Type::F32, GENERAL_FRAG_COORD_W), t.line)?;
                v
            }
            "gl_FrontFacing" if self.stage == Stage::Fragment => {
                let facing = self
                    .p
                    .push(Expr::Input(Type::U32, GENERAL_FACING), t.line)?;
                let zero = self.p.push(Expr::Literal(Type::U32, 0), t.line)?;
                Value::boolean(
                    self.p
                        .push(Expr::FCompare(FloatCmp::IEq, facing, zero), t.line)?,
                )
            }
            // A pixel beside the primitive, which is there for derivatives.
            "gl_HelperInvocation"
                if self.stage == Stage::Fragment
                    && matches!(self.language, Language::Es(310..) | Language::Spirv) =>
            {
                let covered = Expr::Input(Type::U32, GENERAL_COVERAGE);
                let covered = self.p.push(covered, t.line)?;
                let low = self.p.push(Expr::Literal(Type::U32, 0xffff), t.line)?;
                let covered = self
                    .p
                    .push(Expr::Bitwise(Bitwise::And, covered, low), t.line)?;
                let zero = self.p.push(Expr::Literal(Type::U32, 0), t.line)?;
                Value::boolean(
                    self.p
                        .push(Expr::FCompare(FloatCmp::IEq, covered, zero), t.line)?,
                )
            }
            VERTEX_ID if self.stage == Stage::Vertex => {
                let mut v = Value::single(self.vertex_id(t.line)?);
                v.class = Class::Sint;
                v
            }
            "gl_InstanceID" | "gl_InstanceIDEXT" if self.stage == Stage::Vertex => {
                let mut v = Value::single(
                    self.p
                        .push(Expr::Input(Type::U32, GENERAL_INSTANCE_ID), t.line)?,
                );
                v.class = Class::Sint;
                v
            }
            name if self.limit_constant(name).is_some() => {
                let limit = self.limit_constant(name).unwrap_or_default();
                let mut v = Value::of(Ty::plain(Class::Sint, limit.len(), 1));
                for (lane, &number) in v.idx.iter_mut().zip(limit) {
                    // Only the lower 32 bits count, also of a negative one.
                    *lane = self.signed_number(number as usize, t.line)?.idx[0];
                }
                v
            }
            "gl_LastFragData" if self.stage == Stage::Fragment && !self.language.modern() => {
                self.p.expect("[")?;
                let idx_val = self.general_expr(0, depth + 1)?;
                self.p.expect("]")?;
                match self.p.nodes[idx_val.idx[0]] {
                    Expr::Literal(Type::U32 | Type::I32, 0) => {}
                    _ => return Err(error(t.line, "gl_LastFragData only supports index 0")),
                }
                let mut v = Value::floats(4, 1);
                for (lane, dst) in v.idx.iter_mut().enumerate().take(4) {
                    *dst = self.p.push(
                        Expr::Input(Type::F32, GENERAL_TILE_BASE + lane as u16),
                        t.line,
                    )?;
                }
                v
            }
            "gl_PointCoord" if self.stage == Stage::Fragment => match self.lookup(t.text) {
                Some(v) => v,
                None => self.leaf(
                    Decl {
                        interpolation: Interpolation::Implicit,
                        name: t.text,
                        width: 2,
                        line: t.line,
                    },
                    usize::from(GENERAL_POINT_COORD),
                )?,
            },
            "(" => {
                let v = self.general_expr(0, depth + 1)?;
                self.p.expect(")")?;
                v
            }
            name if matrix(name).is_some() => {
                self.matrix_constructor(matrix(name).unwrap(), depth, t.line)?
            }
            ty if parse_type_spec(ty).is_some() => {
                let (class, width, _) = parse_type_spec(ty).unwrap();
                self.vector_constructor(class, width, depth, t.line)?
            }
            s if Self::is_float_literal(s) => {
                let clean = s.strip_suffix(['f', 'F']).unwrap_or(s);
                let value: f32 = clean
                    .parse()
                    .map_err(|_| error(t.line, "invalid float literal"))?;
                if !value.is_finite() {
                    return Err(error(t.line, "float out of range"));
                }
                Value::single(
                    self.p
                        .push(Expr::Literal(Type::F32, value.to_bits()), t.line)?,
                )
            }
            s if s.as_bytes().first().is_some_and(u8::is_ascii_digit) => {
                self.integer_literal(s, t.line)?
            }
            name => self.lookup(name).ok_or(error(
                t.line,
                "undeclared variable or unsupported expression",
            ))?,
        })
    }

    fn is_float_literal(s: &str) -> bool {
        if s == "." || s.starts_with("0x") || s.starts_with("0X") {
            return false;
        }
        let starts_num = s
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_digit() || *c == b'.');
        starts_num && (s.contains('.') || s.contains(['e', 'E']))
    }

    /// An array as a value.
    fn join(&self, ty: Ty, elements: &[Value], line: usize) -> Result<Value> {
        let array = ty.array.within(Lengths::one(elements.len()));
        let array = array.ok_or(error(line, "too many arrays in arrays"))?;
        let mut all = Value::of(Ty { array, ..ty }.value(line)?);
        for (k, element) in elements.iter().enumerate() {
            let first = k * ty.lanes();
            all.idx[first..first + ty.lanes()].copy_from_slice(&element.idx[..ty.lanes()]);
        }
        Ok(all)
    }

    /// Whether a call of a function of this shader is next. One of the same
    /// name with other parameters hides nothing.
    fn helper_follows(&self) -> bool {
        let tokens = &self.p.tokens[self.p.at..];
        let mut nesting = 0;
        let mut args = usize::from(tokens.get(2).is_some_and(|t| t.text != ")"));
        for t in &tokens[1..] {
            match t.text {
                "(" | "[" => nesting += 1,
                ")" | "]" => nesting -= 1,
                "," if nesting == 1 => args += 1,
                _ => {}
            }
            if nesting == 0 {
                break;
            }
        }
        let mut helpers = self.helpers.iter().filter(|h| h.name == tokens[0].text);
        if math::builtin(tokens[0].text) {
            helpers.any(|h| h.params.len() == args)
        } else {
            helpers.next().is_some()
        }
    }

    fn call_helper(&mut self, name: &str, depth: usize, line: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(error(line, "helper call depth limit"));
        }
        self.p.expect("(")?;
        // An argument for an `out` parameter is a variable or a part of one.
        let mut args: Vec<(Value, Option<Target>)> = Vec::new();
        if !self.p.eat(")") {
            loop {
                let end = path_end(&self.p.tokens, self.p.at);
                let changes = self.helpers.iter().any(|h| {
                    let param = h.params.get(args.len());
                    h.name == name && param.is_some_and(|p| p.qual != ParamQual::In)
                });
                let whole = changes
                    && self
                        .p
                        .tokens
                        .get(end)
                        .is_some_and(|t| matches!(t.text, "," | ")"));
                let target = if whole { self.target(depth)? } else { None };
                let value = match &target {
                    Some(target) => self.target_value(target, line)?,
                    None => self.general_expr(0, depth + 1)?,
                };
                args.push((value, target));
                if !self.p.eat(",") {
                    self.p.expect(")")?;
                    break;
                }
            }
        }

        // The function with these types comes first, then one that the arguments can
        // be turned into.
        let fits = |h: &HelperFunc<'a>, exact: bool| {
            h.name == name
                && h.params.len() == args.len()
                && h.params.iter().zip(&args).all(|(p, (v, _))| {
                    let ty = v.ty();
                    let class = p.ty.class;
                    p.ty == ty
                        || !exact
                            && p.qual == ParamQual::In
                            && !ty.is_array()
                            && self.becomes(ty.class, class)
                            && p.ty == Ty { class, ..ty }
                })
        };
        let helper = self
            .helpers
            .iter()
            .find(|h| fits(h, true))
            .or_else(|| self.helpers.iter().find(|h| fits(h, false)))
            .cloned()
            .ok_or(error(line, "no matching overload for helper function"))?;

        let mut values = Vec::with_capacity(helper.params.len());
        let mut targets = Vec::new();
        for (param, (value, target)) in helper.params.iter().zip(args) {
            values.push(match param.qual {
                ParamQual::Out => self.zero_value(param.ty, line)?,
                _ => self.coerce_value(value, param.ty, line)?,
            });
            targets.push(match param.qual {
                ParamQual::In => None,
                _ => Some(target.ok_or(error(line, "out parameter requires a variable"))?),
            });
        }

        let saved_at = self.p.at;
        let saved_names = std::mem::take(&mut self.names);
        let saved_locals = self.general_locals.clone();
        let saved_arrays = std::mem::take(&mut self.local_arrays);
        let saved_privates = self.privates.clone();
        let private_top = self.private_top;
        let saved_cf = self.cf;
        let saved_returns = self.returns;
        let globals = self.globals;

        self.names.append(&saved_names[..globals.names]);
        self.local_arrays
            .extend_from_slice(&saved_arrays[..globals.arrays]);
        self.privates.truncate(globals.privates);
        self.general_locals[globals.names..].fill(false);
        // A loop in the helper must know which threads do not call it.
        self.path_conds
            .extend(saved_cf.active.map(|active| (active, true)));
        self.cf = CtrlFlow::default();
        self.returns = helper.ret;
        let mut places = Vec::new();
        for (param, value) in helper.params.iter().zip(values) {
            if param.ty.is_array() {
                places.push(places::Root::Array(self.local_arrays.len()));
                self.local_arrays.push(LocalArray {
                    name: param.name,
                    elems: split(&value),
                    after: self.names.len(),
                    constant: false,
                });
                continue;
            }
            places.push(places::Root::Name(self.names.len()));
            self.define(
                Decl {
                    interpolation: Interpolation::Implicit,
                    name: param.name,
                    width: param.ty.width,
                    line,
                },
                value,
            )?;
            self.general_locals[self.names.len() - 1] = true;
        }
        self.p.at = helper.body_start;
        let mut iter_budget = loops::MAX_COPIES;
        let mut ret = None;
        let done = self.general_block(&mut iter_budget, &mut ret, depth + 1);

        let names = std::mem::replace(&mut self.names, saved_names);
        let arrays = std::mem::replace(&mut self.local_arrays, saved_arrays);
        self.general_locals = saved_locals;
        self.privates = saved_privates;
        self.private_top = private_top;
        self.cf = saved_cf;
        self.returns = saved_returns;
        if saved_cf.active.is_some() {
            self.path_conds.pop();
        }
        self.p.at = saved_at;
        done?;

        // What the function left in global variables, for threads that called it.
        for i in (0..globals.names)
            .filter(|&i| self.general_locals[i])
            .collect::<Vec<_>>()
        {
            let old = self.names[i].1.clone();
            self.names[i].1 = self.predicate_value(old, names[i].1.clone(), line)?;
        }
        for (k, array) in arrays[..globals.arrays].iter().enumerate() {
            for (e, new) in array.elems.iter().enumerate() {
                let old = self.local_arrays[k].elems[e].clone();
                self.local_arrays[k].elems[e] = self.predicate_value(old, new.clone(), line)?;
            }
        }
        for (target, place) in targets.iter().zip(places) {
            let Some(target) = target else {
                continue;
            };
            let value = match place {
                places::Root::Name(i) => names[i].1.clone(),
                places::Root::Array(k) => {
                    let array = &arrays[k];
                    self.join(array.ty().element(), &array.elems, line)?
                }
            };
            self.store(target, value, line)?;
        }

        let Some(ty) = helper.ret else {
            return Ok(Value::floats(0, 1));
        };
        match ret {
            Some(value) => Ok(value),
            // Every thread left through `discard`, or the shader is wrong.
            None => self.zero_value(ty, line),
        }
    }

    fn const_f32(&self, node: usize) -> Option<f32> {
        self.eval_const_f32(node, &mut 64)
    }

    /// `fuel` bounds the work on expressions that share their operands.
    fn eval_const_f32(&self, node: usize, fuel: &mut u32) -> Option<f32> {
        *fuel = fuel.checked_sub(1)?;
        Some(match self.p.nodes[node] {
            Expr::Literal(Type::F32, b) => f32::from_bits(b),
            Expr::FSub(a, b) => self.eval_const_f32(a, fuel)? - self.eval_const_f32(b, fuel)?,
            Expr::FAdd(a, b) => self.eval_const_f32(a, fuel)? + self.eval_const_f32(b, fuel)?,
            Expr::FMul(a, b) => self.eval_const_f32(a, fuel)? * self.eval_const_f32(b, fuel)?,
            Expr::FAbs(a) => self.eval_const_f32(a, fuel)?.abs(),
            Expr::FMin(a, b) => {
                let a = self.eval_const_f32(a, fuel)?;
                a.min(self.eval_const_f32(b, fuel)?)
            }
            Expr::FMax(a, b) => {
                let a = self.eval_const_f32(a, fuel)?;
                a.max(self.eval_const_f32(b, fuel)?)
            }
            Expr::Floor(a) => self.eval_const_f32(a, fuel)?.floor(),
            Expr::RoundEven(a) => self.eval_const_f32(a, fuel)?.round_ties_even(),
            Expr::FCompare(..) => f32::from(self.eval_const_bool(node, 32)?),
            Expr::FSelect { cond, yes, no } => {
                let taken = self.eval_const_bool(cond, 32)?;
                self.eval_const_f32(if taken { yes } else { no }, fuel)?
            }
            // The hardware reciprocal is exact for powers of two only.
            Expr::Reciprocal(a) => {
                let v = self.eval_const_f32(a, fuel)?;
                (v.is_normal() && v.to_bits() << 9 == 0).then_some(v.recip())?
            }
            Expr::IntegerToFloat { input, signed } => {
                let v = self.eval_const_u32(input, 0)?;
                if signed { v as i32 as f32 } else { v as f32 }
            }
            _ => return None,
        })
    }

    fn general_logical_and(&mut self, a: Value, b: Value, line: usize) -> Result<Value> {
        if a.len != 1 || b.len != 1 || a.class != Class::Bool || b.class != Class::Bool {
            return Err(error(line, "&& requires scalar booleans"));
        }
        if let Some(av) = self.const_bool(a.idx[0]) {
            return Ok(if av {
                b
            } else {
                Value::boolean(self.p.push(Expr::Literal(Type::F32, 0), line)?)
            });
        }
        if let Some(bv) = self.const_bool(b.idx[0]) {
            return Ok(if bv {
                a
            } else {
                Value::boolean(self.p.push(Expr::Literal(Type::F32, 0), line)?)
            });
        }
        if self.cf.in_loop {
            let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
            return Ok(Value::boolean(self.p.push(
                Expr::FSelect {
                    cond: a.idx[0],
                    yes: b.idx[0],
                    no: zero,
                },
                line,
            )?));
        }
        Ok(Value::boolean(
            self.p.push(Expr::FMin(a.idx[0], b.idx[0]), line)?,
        ))
    }

    fn general_logical_or(&mut self, a: Value, b: Value, line: usize) -> Result<Value> {
        if a.len != 1 || b.len != 1 || a.class != Class::Bool || b.class != Class::Bool {
            return Err(error(line, "|| requires scalar booleans"));
        }
        if let Some(av) = self.const_bool(a.idx[0]) {
            return Ok(if av {
                Value::boolean(
                    self.p
                        .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
                )
            } else {
                b
            });
        }
        if let Some(bv) = self.const_bool(b.idx[0]) {
            return Ok(if bv {
                Value::boolean(
                    self.p
                        .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
                )
            } else {
                a
            });
        }
        Ok(Value::boolean(
            self.p.push(Expr::FMax(a.idx[0], b.idx[0]), line)?,
        ))
    }

    pub(super) fn general_compare(
        &mut self,
        op: &str,
        a: Value,
        b: Value,
        line: usize,
    ) -> Result<Value> {
        if a.len != 1 || b.len != 1 || a.columns != 1 || b.columns != 1 {
            return Err(error(line, "comparisons require scalar operands"));
        }
        let (a, b) = self.alike(a, b, line)?;
        if a.class == Class::Bool || b.class == Class::Bool {
            if a.class != b.class || !matches!(op, "==" | "!=") {
                return Err(error(line, "unsupported comparison of a boolean"));
            }
            for (known, other) in [(a.clone(), b.clone()), (b.clone(), a.clone())] {
                if let Some(known) = self.const_bool(known.idx[0]) {
                    return Ok(if known == (op == "==") {
                        other
                    } else {
                        Value::boolean(self.not_pred(other.idx[0], line)?)
                    });
                }
            }
        }
        let number = |mut v: Value| {
            if v.class == Class::Bool {
                v.class = Class::Float;
            }
            v
        };
        let (a, b) = (number(a), number(b));
        // Exact 32-bit signed/unsigned integer comparison via CSEL.{i32,s32,u32}.
        if a.class.is_integer() && b.class.is_integer() {
            if a.class != b.class {
                return Err(error(line, "signed/unsigned comparison mismatch"));
            }
            if let (Expr::Literal(_, aw), Expr::Literal(_, bw)) =
                (self.p.nodes[a.idx[0]], self.p.nodes[b.idx[0]])
            {
                let res = if a.class == Class::Sint {
                    let (x, y) = (aw as i32, bw as i32);
                    match op {
                        "==" => x == y,
                        "!=" => x != y,
                        "<" => x < y,
                        "<=" => x <= y,
                        ">" => x > y,
                        _ => x >= y,
                    }
                } else {
                    match op {
                        "==" => aw == bw,
                        "!=" => aw != bw,
                        "<" => aw < bw,
                        "<=" => aw <= bw,
                        ">" => aw > bw,
                        _ => aw >= bw,
                    }
                };
                let bits = if res { 1.0f32 } else { 0.0f32 }.to_bits();
                return Ok(Value::boolean(
                    self.p.push(Expr::Literal(Type::F32, bits), line)?,
                ));
            }
            let (x, y) = (a.idx[0], b.idx[0]);
            let (gt, ge) = if a.class == Class::Sint {
                (FloatCmp::SGt, FloatCmp::SGe)
            } else {
                (FloatCmp::UGt, FloatCmp::UGe)
            };
            let id = match op {
                "==" => self.p.push(Expr::FCompare(FloatCmp::IEq, x, y), line)?,
                "!=" => {
                    let eq = self.p.push(Expr::FCompare(FloatCmp::IEq, x, y), line)?;
                    self.not_pred(eq, line)?
                }
                ">" => self.p.push(Expr::FCompare(gt, x, y), line)?,
                ">=" => self.p.push(Expr::FCompare(ge, x, y), line)?,
                "<" => self.p.push(Expr::FCompare(gt, y, x), line)?,
                _ => self.p.push(Expr::FCompare(ge, y, x), line)?,
            };
            return Ok(Value::boolean(id));
        }
        let a = self.float_operand(a, line)?;
        let b = self.float_operand(b, line)?;
        if let (Expr::Literal(Type::F32, ab), Expr::Literal(Type::F32, bb)) =
            (self.p.nodes[a.idx[0]], self.p.nodes[b.idx[0]])
        {
            let (x, y) = (f32::from_bits(ab), f32::from_bits(bb));
            let res = match op {
                "==" => x == y,
                "!=" => x != y,
                "<" => x < y,
                "<=" => x <= y,
                ">" => x > y,
                _ => x >= y,
            };
            let bits = if res { 1.0f32 } else { 0.0f32 }.to_bits();
            return Ok(Value::boolean(
                self.p.push(Expr::Literal(Type::F32, bits), line)?,
            ));
        }
        let (x, y) = (a.idx[0], b.idx[0]);
        let id = match op {
            "==" => self.p.push(Expr::FCompare(FloatCmp::Eq, x, y), line)?,
            "!=" => {
                let eq = self.p.push(Expr::FCompare(FloatCmp::Eq, x, y), line)?;
                self.not_pred(eq, line)?
            }
            ">" => self.p.push(Expr::FCompare(FloatCmp::Gt, x, y), line)?,
            ">=" => self.p.push(Expr::FCompare(FloatCmp::Ge, x, y), line)?,
            "<" => self.p.push(Expr::FCompare(FloatCmp::Gt, y, x), line)?,
            _ => self.p.push(Expr::FCompare(FloatCmp::Ge, y, x), line)?,
        };
        Ok(Value::boolean(id))
    }

    fn general_arith(
        &mut self,
        op: &str,
        mut lhs: Value,
        mut rhs: Value,
        line: usize,
    ) -> Result<Value> {
        if [lhs.clone(), rhs.clone()]
            .iter()
            .any(|v| v.struct_id.is_some() || v.is_array())
        {
            return Err(error(line, "unsupported operator for this type"));
        }
        // Each operand of a shift has its own sign.
        if !matches!(op, "<<" | ">>") {
            (lhs, rhs) = self.alike(lhs, rhs, line)?;
        }
        if lhs.class.is_integer() && rhs.class.is_integer() {
            return self.integer_binary(op, lhs, rhs, line);
        }
        if !matches!(op, "+" | "-" | "*" | "/") {
            return Err(error(
                line,
                "bitwise/modulo operators require integer operands",
            ));
        }
        lhs = self.float_operand(lhs, line)?;
        rhs = self.float_operand(rhs, line)?;
        if op == "*" && (lhs.columns > 1 || rhs.columns > 1) && lhs.len != 1 && rhs.len != 1 {
            return self.multiply(lhs, rhs, line);
        }
        if lhs.len != 1 && rhs.len != 1 && (lhs.len, lhs.columns) != (rhs.len, rhs.columns) {
            return Err(error(line, "incompatible vector widths"));
        }
        let left = lhs.clone();
        lhs.len = left.len.max(rhs.len);
        lhs.columns = left.columns.max(rhs.columns);
        for i in 0..lhs.len {
            let (a, b) = (left.component(i), rhs.component(i));
            let n = match op {
                "+" => Expr::FAdd(a, b),
                "-" => Expr::FSub(a, b),
                "/" => Expr::FMul(a, self.p.push(Expr::Reciprocal(b), line)?),
                _ => Expr::FMul(a, b),
            };
            lhs.idx[i] = self.p.push(n, line)?;
        }
        Ok(lhs)
    }
}
