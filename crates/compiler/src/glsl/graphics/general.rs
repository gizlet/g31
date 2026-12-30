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

mod loops;
mod members;
mod places;
pub(super) use loops::Tried;
use places::{Subscript, Swizzle, Target, assigns, path_end, split};
#[cfg(test)]
pub(super) mod tests;
mod values;

/// Raised node budget for complex unrolled/predicated general shaders.
pub(super) const MAX_GENERAL_NODES: usize = 16384;

/// Disjoint Fragment/Vertex `Expr::Input` slot ranges in `Profile::General`.
// Fragment inputs begin immediately after push uniforms. Vertex attributes
// live in a distinct stage and do not consume fragment lookup slots.
pub(super) const GENERAL_VARYING_BASE: u8 = 4 + MAX_GENERAL_FS_PUSH_WORDS as u8;
pub(super) const GENERAL_LOOKUP_BASE: u8 = GENERAL_VARYING_BASE + MAX_GENERAL_FS_VARYINGS as u8 * 4;
pub(super) const MAX_GENERAL_LOOKUPS: usize = 22;
const TOO_MANY_LOOKUPS: &str = "too many unique texture lookups";
pub(super) const GENERAL_LOOKUP_END: u8 = GENERAL_LOOKUP_BASE + (MAX_GENERAL_LOOKUPS as u8) * 4;
pub(super) const GENERAL_FRAG_COORD_X: u8 = GENERAL_LOOKUP_END;
pub(super) const GENERAL_FRAG_COORD_Y: u8 = GENERAL_LOOKUP_END + 1;
pub(super) const GENERAL_INSTANCE_ID: u8 = GENERAL_LOOKUP_END + 2;
pub(super) const GENERAL_TILE_BASE: u8 = GENERAL_LOOKUP_END + 3;
pub(super) const MAX_GENERAL_LOOPS: usize = 8;
/// Values that all loops of a shader together carry from one iteration to the
/// next. Each one has a slot in the loop and a slot for its final value.
pub(super) const MAX_LOOP_LANES: usize = 36;
pub(super) const GENERAL_LOOP_VAR_BASE: u8 = GENERAL_TILE_BASE + 4;
pub(super) const GENERAL_LOOP_OUT_BASE: u8 = GENERAL_LOOP_VAR_BASE + MAX_LOOP_LANES as u8;
/// Any carried value of a loop that is still being parsed.
pub(super) const GENERAL_LOOP_PLACEHOLDER: u8 = GENERAL_LOOP_OUT_BASE + MAX_LOOP_LANES as u8;
const _: () = assert!(MAX_GENERAL_LOOKUPS <= u32::BITS as usize);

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
    pub first_lane: u8,
    pub line: usize,
}
/// The attribute that carries the vertex number. The number of the hardware is
/// of no use, because the draw paths renumber vertices.
pub const VERTEX_ID: &str = "gl_VertexID";
/// Stands in for the attributes of a vertex shader that reads none.
pub const NO_ATTRIBUTE: &str = "gl_";
pub(super) const MAX_GENERAL_SAMPLERS: usize = 8;
pub(super) const MAX_GENERAL_VS_ATTRS: usize = 8;
pub(super) const MAX_GENERAL_FS_VARYINGS: usize = 5;
/// Tag bit in `Expr::UniformLoad::base_word` distinguishing UBO block members
/// (`GENERAL_UBO_TAG + member_idx`) from default uniform-array / overflow entries.
pub(super) const GENERAL_UBO_TAG: u16 = 0x8000;

/// Per-stage FAU push uniform word budgets (leaving room for viewport/depth,
/// fragcoord Y-flip, and uniform buffer lo/hi; literals use embedded clause
/// constants in `general::encode`).
const MAX_GENERAL_VS_PUSH_WORDS: usize = 56;
const MAX_GENERAL_FS_PUSH_WORDS: usize = 56;

#[derive(Clone, Copy, Debug)]
pub(super) struct GeneralUniform<'a> {
    pub name: &'a str,
    pub width: usize,
    pub columns: usize,
    pub array_len: usize,
    pub line: usize,
    pub class: Class,
    /// `Some(slot)` in `4..58` when carried in FAU push, `None` when loaded
    /// from the draw's uniform buffer (`Expr::UniformLoad`).
    pub push_slot: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParamQual {
    In,
    Out,
    InOut,
}

/// The type of a variable, a member or a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ty {
    pub class: Class,
    /// Scalars of one element.
    pub width: usize,
    pub columns: usize,
    pub struct_id: Option<u16>,
    /// Number of elements, or 0 for a type that is not an array.
    pub array: usize,
}
impl Ty {
    fn plain(class: Class, width: usize, columns: usize) -> Self {
        Self {
            class,
            width,
            columns,
            struct_id: None,
            array: 0,
        }
    }
    pub(super) fn lanes(self) -> usize {
        self.width * self.array.max(1)
    }
    fn element(self) -> Self {
        Self { array: 0, ..self }
    }
    /// Elements that a subscript selects from, and their type.
    fn parts(self) -> Option<(usize, Self)> {
        let rows = self.width / self.columns;
        if self.array > 0 {
            Some((self.array, self.element()))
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
            return Err(error(line, "value exceeds 32 scalar components"));
        }
        Ok(self)
    }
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
    pub line: usize,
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
        Ty {
            array: self.elems.len(),
            ..self.elems[0].ty()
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

/// One name of a declaration outside of all functions.
struct Interface<'a> {
    decl: Decl<'a>,
    class: Class,
    columns: usize,
    array_len: usize,
    is_in: bool,
    is_out: bool,
    is_inout: bool,
    location: Option<u32>,
    index: u8,
}

/// Compile a vertex or fragment shader with the general GLSL frontend.
pub fn compile_general_shader(stage: Stage, source: &str) -> Result<Shader<'_>> {
    compile_tokens(stage, lex(source)?, 1024)
}

/// The SPIR-V translator names individual SSA values and snapshots loads.
/// Keep public source and macro budgets unchanged while admitting this
/// larger internal representation under the same general SSA node bound.
pub(super) fn compile_translated(stage: Stage, source: &str) -> Result<Shader<'_>> {
    let tokens = super::super::lex_bounded(source, 512 * 1024, 128 * 1024)?;
    compile_tokens(stage, tokens, 8192)
}

fn compile_tokens<'a>(
    stage: Stage,
    tokens: Vec<super::super::Token<'a>>,
    max_names: usize,
) -> Result<Shader<'a>> {
    let (p, language, ext_blend_func_extended) = preamble_tokens(stage, tokens, true)?;
    let default_precision = !matches!(language, Language::Es(_)) || stage == Stage::Vertex;
    Reader {
        p,
        stage,
        language,
        default_precision,
        names: reserve(MAX_NAMES).map_err(|_| error(1, "out of memory"))?,
        uniforms: Vec::new(),
        blocks: blocks::Declarations::new(stage, language, 72),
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
        general_out_values: Vec::new(),
        general_samplers: Vec::new(),
        general_uniforms: Vec::new(),
        general_ubo_slices: Vec::new(),
        general_loops: Vec::new(),
        helpers: Vec::new(),
        structs: Vec::new(),
        local_arrays: Vec::new(),
        general_locals: vec![false; max_names],
        cf: CtrlFlow::default(),
        path_conds: Vec::new(),
        loop_tmp_bounds: Vec::new(),
        real_loops: 0,
        tried_loops: Vec::new(),
        globals: (0, 0),
        ext_blend_func_extended,
    }
    .parse_general()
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
        "bool" => Some((Class::Float, 1, 1)),
        "bvec2" => Some((Class::Float, 2, 1)),
        "bvec3" => Some((Class::Float, 3, 1)),
        "bvec4" => Some((Class::Float, 4, 1)),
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

#[derive(Clone)]
struct MainOutputs<'a> {
    main: Option<Value>,
    point_size: Option<Value>,
    frag_depth: Option<Value>,
    discards: Vec<Predicate>,
    varyings_out: Vec<(Decl<'a>, Class, Option<Value>)>,
}

impl<'a> Reader<'a> {
    fn resolve_type(&self, ty: &str) -> Option<Ty> {
        if let Some((class, width, columns)) = parse_type_spec(ty) {
            return Some(Ty::plain(class, width, columns));
        }
        let id = self.structs.iter().position(|s| s.name == ty)?;
        Some(Ty {
            struct_id: Some(id as u16),
            ..Ty::plain(Class::Float, self.structs[id].total_lanes, 1)
        })
    }

    /// The classes of all scalars that a value of this type has.
    fn classes(&self, ty: Ty, out: &mut Vec<Class>) {
        for _ in 0..ty.array.max(1) {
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

    fn zero_value(&mut self, ty: Ty, line: usize) -> Result<Value> {
        let mut v = Value::of(ty.value(line)?);
        let mut classes = Vec::new();
        self.classes(ty, &mut classes);
        for (dst, class) in v.idx.iter_mut().zip(classes) {
            let zero = if class == Class::Float {
                Type::F32
            } else {
                Type::U32
            };
            *dst = self.p.push(Expr::Literal(zero, 0), line)?;
        }
        Ok(v)
    }

    fn leaf_with_class(
        &mut self,
        d: Decl<'a>,
        columns: usize,
        base: usize,
        class: Class,
    ) -> Result<Value> {
        let ty = if class == Class::Float {
            Type::F32
        } else {
            Type::U32
        };
        let mut v = Value::of(Ty::plain(class, d.width, columns));
        for (i, dst) in v.idx.iter_mut().enumerate().take(d.width) {
            *dst = self.p.push(Expr::Input(ty, (base + i) as u8), d.line)?;
        }
        self.define(d, v)?;
        Ok(v)
    }

    /// Index of an attribute that the shader does not declare.
    fn hidden_attribute(&mut self, name: &'a str, line: usize) -> Result<usize> {
        if let Some(k) = self.general_attrs.iter().position(|(d, _)| d.name == name) {
            return Ok(k);
        }
        if self.general_attrs.len() >= MAX_GENERAL_VS_ATTRS {
            return Err(error(line, "too many vertex attributes"));
        }
        let decl = Decl {
            interpolation: Interpolation::Implicit,
            name,
            width: 1,
            line,
        };
        self.general_attrs.push((decl, None));
        Ok(self.general_attrs.len() - 1)
    }

    fn vertex_id(&mut self, line: usize) -> Result<usize> {
        let k = self.hidden_attribute(VERTEX_ID, line)?;
        let slot = ATTRIBUTE_BASE + 4 * k as u8;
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
        let mut out = new;
        for lane in 0..new.len {
            if old.idx[lane] != new.idx[lane] {
                out.idx[lane] = self.p.push(
                    Expr::FSelect {
                        cond: act,
                        yes: new.idx[lane],
                        no: old.idx[lane],
                    },
                    line,
                )?;
            }
        }
        Ok(out)
    }

    fn merge_value(
        &mut self,
        cond_id: usize,
        tv: Value,
        ev: Value,
        line: usize,
    ) -> Result<(Value, bool)> {
        let mut merged = tv;
        let mut diff = false;
        for lane in 0..tv.len {
            if tv.idx[lane] != ev.idx[lane] {
                diff = true;
                merged.idx[lane] = self.p.push(
                    Expr::FSelect {
                        cond: cond_id,
                        yes: tv.idx[lane],
                        no: ev.idx[lane],
                    },
                    line,
                )?;
            }
        }
        Ok((merged, diff))
    }

    fn parse_general(mut self) -> Result<Shader<'a>> {
        let modern = self.language.modern();
        let vertex = self.stage == Stage::Vertex;

        while !self.p.current().text.is_empty() {
            if self.p.current().text == "void"
                && self
                    .p
                    .tokens
                    .get(self.p.at + 1)
                    .is_some_and(|t| t.text == "main")
            {
                break;
            }
            if self.p.current().text == "precision" {
                self.parse_general_precision()?;
                continue;
            }
            if self.p.eat("const") {
                self.parse_general_const()?;
                continue;
            }
            if self.p.current().text == "struct" {
                self.parse_general_struct()?;
                continue;
            }
            if self.looks_like_storage_or_layout() {
                if self.blocks.declaration(&mut self.p)? {
                    continue;
                }
                let (location, index) = self.layout()?;
                self.parse_general_decl(location, index, modern, vertex)?;
                continue;
            }
            if self.function_follows() {
                self.parse_general_helper()?;
                continue;
            }
            let t = self.p.current();
            self.eat_precision();
            let name = self.p.take()?.text;
            let ty = self
                .resolve_type(name)
                .ok_or(error(t.line, "expected top-level declaration or function"))?;
            self.declare_variables(ty, false, t.line, 0)?;
        }

        if !vertex && matches!(self.language, Language::Es(_)) {
            self.outputs.validate_es(self.ext_blend_func_extended)?;
        }
        self.globals = self.scope();

        self.p.expect("void")?;
        self.p.expect("main")?;
        self.p.expect("(")?;
        self.p.eat("void");
        self.p.expect(")")?;
        self.p.expect("{")?;

        let mut iterations = loops::MAX_COPIES;
        let varyings_out = std::mem::take(&mut self.general_varyings_out);
        let mut out = MainOutputs {
            main: None,
            point_size: None,
            frag_depth: None,
            discards: Vec::new(),
            varyings_out,
        };
        let mut ret = None;
        self.general_block(&mut iterations, Some(&mut out), &mut ret, 0)?;

        let tail = self.p.current();
        if !tail.text.is_empty() {
            return Err(error(tail.line, "extra tokens after main"));
        }

        if !vertex && self.outputs.values().next().is_none() {
            let zero = self.p.push(Expr::Literal(Type::F32, 0), tail.line)?;
            let mut black = Value::floats(4, 1);
            black.idx[..4].fill(zero);
            self.outputs.without_color(black, tail.line)?;
        }
        let main = out
            .main
            .or_else(|| self.outputs.values().next())
            .ok_or(error(tail.line, "missing shader output"))?;
        if vertex && self.general_attrs.is_empty() {
            // The draw paths fetch at least one attribute.
            self.hidden_attribute(NO_ATTRIBUTE, tail.line)?;
        }

        let first_attr = self.general_attrs.first().map(|(d, _)| *d);
        let first_sampler = self.general_samplers.first().map(|(n, _)| *n);
        let second_sampler = self.general_samplers.get(1).map(|(n, _)| *n);

        Ok(Shader {
            stage: self.stage,
            language: self.language,
            uniforms: Vec::new(),
            blocks: self.blocks,
            block_nodes: Vec::new(),
            tables: Vec::new(),
            integer: Default::default(),
            input: first_attr,
            output: out.varyings_out.first().map(|(d, _, _)| *d),
            extra: Vec::new(),
            outputs: self.outputs,
            nodes: self.p.nodes,
            lines: self.p.lines,
            main,
            discards: out.discards,
            staged_discard: false,
            staged_tint: false,
            mesh_alu: false,
            fast_opt: true,
            uniform_guard_specs: Vec::new(),
            vs_const_specs: Vec::new(),
            disable_fp16_blend: false,
            fixed_function_mrt: false,
            fragment_alu: FragmentAlu::default(),
            sample_alu: SampleAlu::default(),
            alpha_test: None,
            trig: None,
            trig_ops: self.trig_ops,
            point_size: out.point_size.map(|v| v.idx[0]),
            frag_depth: out.frag_depth.map(|v| v.idx[0]),
            sample_point: self.sample_point,
            varying: None,
            sampler: first_sampler,
            second_sampler,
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
            general_varyings_out: out.varyings_out,
            general_samplers: self.general_samplers,
            general_uniforms: self.general_uniforms,
            general_ubo_slices: self.general_ubo_slices,
            general_loops: self.general_loops,
        })
    }

    fn parse_general_struct(&mut self) -> Result<()> {
        // Uniform blocks have their own description of the same type. If they
        // cannot use it, a block that does so will be refused.
        let start = self.p.at;
        let _ = self.blocks.declaration(&mut self.p);
        self.p.at = start;

        let line = self.p.current().line;
        self.p.expect("struct")?;
        let name = self.language.identifier(&mut self.p)?;
        if self.structs.iter().any(|s| s.name == name) {
            return Err(error(line, "duplicate struct declaration"));
        }
        self.p.expect("{")?;
        let mut fields = Vec::new();
        let mut offset = 0usize;
        while !self.p.eat("}") {
            self.eat_precision();
            let t = self.p.take()?;
            let ty = self
                .resolve_type(t.text)
                .ok_or(error(t.line, "unsupported struct field type"))?;
            let shared = self.array_length()?;
            loop {
                let name = self.language.identifier(&mut self.p)?;
                let own = self.array_length()?;
                if shared.is_some() && own.is_some() {
                    return Err(error(t.line, "arrays of arrays unsupported"));
                }
                let array = shared.or(own);
                if array == Some(0) {
                    return Err(error(t.line, "struct field without array length"));
                }
                let array = array.unwrap_or(0);
                let ty = Ty { array, ..ty };
                fields.push(StructField { name, ty, offset });
                offset += ty.lanes();
                if !self.p.eat(",") {
                    break;
                }
            }
            self.p.expect(";")?;
        }
        self.p.expect(";")?;
        if fields.is_empty() {
            return Err(error(line, "empty struct unsupported"));
        }
        self.structs.push(StructDef {
            name,
            total_lanes: offset,
            fields,
        });
        Ok(())
    }

    /// Whether a function starts here, and no variable: `type name(`.
    fn function_follows(&self) -> bool {
        let text = |i: usize| self.p.tokens.get(self.p.at + i).map_or("", |t| t.text);
        let first = usize::from(matches!(text(0), "highp" | "mediump" | "lowp"));
        let mut name = first + 1;
        if text(name) == "[" {
            while !matches!(text(name), "]" | "") {
                name += 1;
            }
            name += 1;
        }
        text(name + 1) == "("
    }

    fn looks_like_storage_or_layout(&self) -> bool {
        let t = self.p.current().text;
        matches!(
            t,
            "layout"
                | "flat"
                | "smooth"
                | "in"
                | "out"
                | "inout"
                | "attribute"
                | "varying"
                | "uniform"
        )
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
        let t = self.p.take()?;
        let ty = self
            .resolve_type(t.text)
            .ok_or(error(t.line, "unsupported const type"))?;
        self.declare_variables(ty, true, t.line, 0)
    }

    fn eat_precision(&mut self) -> bool {
        self.p.eat("highp") || self.p.eat("mediump") || self.p.eat("lowp")
    }

    fn parse_general_decl(
        &mut self,
        location: Option<u32>,
        index: u8,
        modern: bool,
        vertex: bool,
    ) -> Result<()> {
        let mut interpolation = Interpolation::parse(&mut self.p);
        let storage = self.p.take()?;
        if matches!(self.language, Language::Es(310..)) && interpolation == Interpolation::Implicit
        {
            interpolation = Interpolation::parse(&mut self.p);
        }
        let line = storage.line;
        let (is_in, is_out, is_inout) = match storage.text {
            "attribute" if vertex && !modern => (true, false, false),
            "varying" if !modern => (!vertex, vertex, false),
            "in" if modern => (true, false, false),
            "out" if modern => (false, true, false),
            "inout" if !vertex && modern => (false, true, true),
            "uniform" => (false, false, false),
            _ => return Err(error(line, "invalid storage qualifier for this language")),
        };
        let prec = self.eat_precision();
        let ty = self.p.take()?;
        if let Some(kind) = match ty.text {
            "sampler2D" => Some(SamplerKind::Tex2D),
            "sampler2DArray" => Some(SamplerKind::Tex2DArray),
            "sampler3D" if modern => Some(SamplerKind::Tex3D),
            "sampler2DShadow" if modern => Some(SamplerKind::Tex2DShadow),
            "samplerCube" => Some(SamplerKind::Cube),
            _ => None,
        } {
            if is_in || is_out {
                return Err(error(line, "sampler must be uniform"));
            }
            loop {
                let name = self.language.identifier(&mut self.p)?;
                if self.general_samplers.len() >= MAX_GENERAL_SAMPLERS {
                    return Err(error(line, "too many sampler uniforms"));
                }
                if self.general_samplers.iter().any(|(n, _)| *n == name)
                    || self.lookup(name).is_some()
                {
                    return Err(error(line, "duplicate sampler declaration"));
                }
                self.general_samplers.push((name, kind));
                if !self.p.eat(",") {
                    return self.p.expect(";");
                }
            }
        }
        let Some((class, width, columns)) = parse_type_spec(ty.text) else {
            return Err(error(line, "unsupported declaration type"));
        };
        if !prec && !self.default_precision && class == Class::Float {
            return Err(error(line, "expected explicit floating-point precision"));
        }
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let array_len = if self.p.eat("[") {
                let n = self.p.decimal()? as usize;
                if n == 0 || n > 4096 {
                    return Err(error(line, "unsupported uniform array length"));
                }
                self.p.expect("]")?;
                n
            } else {
                1
            };
            let item = Interface {
                decl: Decl {
                    interpolation,
                    name,
                    width,
                    line,
                },
                class,
                columns,
                array_len,
                is_in,
                is_out,
                is_inout,
                location,
                index,
            };
            self.general_interface(item, vertex)?;
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
            if location.is_some() {
                return Err(error(line, "one location for several names"));
            }
        }
    }

    fn general_interface(&mut self, item: Interface<'a>, vertex: bool) -> Result<()> {
        let Interface {
            decl,
            class,
            columns,
            array_len,
            is_in,
            is_out,
            is_inout,
            location,
            index,
        } = item;
        let Decl {
            interpolation,
            name,
            width,
            line,
        } = decl;
        if !is_in && !is_out {
            if self.general_uniforms.iter().any(|u| u.name == name)
                || self.general_samplers.iter().any(|(n, _)| *n == name)
            {
                return Err(error(line, "duplicate uniform declaration"));
            }
            let max_push = if vertex {
                MAX_GENERAL_VS_PUSH_WORDS
            } else {
                MAX_GENERAL_FS_PUSH_WORDS
            };
            let u_idx = self.general_uniforms.len();
            if array_len == 1 && self.uniform_words + width <= max_push {
                let first_slot = (4 + self.uniform_words) as u8;
                self.general_uniforms.push(GeneralUniform {
                    name,
                    width,
                    columns,
                    array_len: 1,
                    line,
                    class,
                    push_slot: Some(first_slot),
                });
                self.uniform_words += width;
                self.leaf_with_class(decl, columns, usize::from(first_slot), class)?;
            } else {
                self.general_uniforms.push(GeneralUniform {
                    name,
                    width,
                    columns,
                    array_len,
                    line,
                    class,
                    push_slot: None,
                });
                if array_len == 1 {
                    let mut v = Value::of(Ty::plain(class, width, columns));
                    for (lane, dst) in v.idx.iter_mut().enumerate().take(width) {
                        *dst = self.p.push(
                            Expr::UniformLoad {
                                base_word: u_idx as u16,
                                dynamic_index: None,
                                stride_words: 0,
                                lane: lane as u8,
                                array_len: 1,
                            },
                            line,
                        )?;
                    }
                    self.define(decl, v)?;
                }
            }
            return Ok(());
        }
        if array_len != 1 || width > 4 {
            return Err(error(line, "array or matrix stage interface unsupported"));
        }
        if vertex && is_in {
            let k = self.general_attrs.len();
            if k >= MAX_GENERAL_VS_ATTRS {
                return Err(error(line, "too many vertex attributes"));
            }
            let loc = location.map(|n| n as u8);
            if let Some(s) = location
                && (!self.language.locations() || s >= 16)
            {
                return Err(error(line, "unsupported vertex attribute location"));
            }
            self.general_attrs.push((decl, loc));
            self.leaf_with_class(decl, 1, usize::from(ATTRIBUTE_BASE) + 4 * k, class)?;
            return Ok(());
        }
        if vertex && is_out {
            if class != Class::Float && interpolation != Interpolation::Flat {
                return Err(error(line, "integer vertex outputs must be flat"));
            }
            if self.general_varyings_out.len() >= 8 {
                return Err(error(line, "too many vertex outputs"));
            }
            self.general_varyings_out.push((decl, class, None));
            return Ok(());
        }
        if !vertex && is_in {
            if class != Class::Float && interpolation != Interpolation::Flat {
                return Err(error(line, "integer fragment inputs must be flat"));
            }
            let k = self.general_varyings_in.len();
            if k >= MAX_GENERAL_FS_VARYINGS {
                return Err(error(line, "too many fragment varyings"));
            }
            self.general_varyings_in.push((decl, class));
            self.leaf_with_class(decl, 1, usize::from(GENERAL_VARYING_BASE) + 4 * k, class)?;
            return Ok(());
        }
        // !vertex && is_out
        if class != Class::Float {
            return Err(error(line, "integer fragment outputs unsupported"));
        }
        self.outputs.declare(decl, location, index)?;
        if is_inout {
            if location.unwrap_or(0) != 0 || index != 0 {
                return Err(error(line, "framebuffer fetch requires location 0"));
            }
            if width != 4 {
                return Err(error(line, "framebuffer fetch inout requires vec4"));
            }
            let tile = self.leaf(decl, usize::from(GENERAL_TILE_BASE))?;
            if let Some(entry) = self
                .outputs
                .entries
                .iter_mut()
                .find(|e| e.name == Some(name))
            {
                entry.value = Some(tile);
            }
        }
        Ok(())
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
            let array = self.array_length()?.unwrap_or(0);
            Some(Ty { array, ..ty }.value(line)?)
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
                let shared = self.array_length()?;
                // A prototype does not need names.
                let name = match self.p.current().text {
                    "," | ")" | "[" => "",
                    _ => self.language.identifier(&mut self.p)?,
                };
                let array = shared.or(self.array_length()?).unwrap_or(0);
                let ty = Ty { array, ..ty }.value(t.line)?;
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
            line,
        });
        Ok(())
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
        let plain = |t: Ty| t.struct_id.is_none() && t.array == 0;
        let mut val = val;
        if plain(ty) && plain(val.ty()) && ty.class == Class::Float && val.class != Class::Float {
            val = self.float_operand(val, line)?;
        }
        if val.ty() != ty {
            return Err(error(line, "type mismatch"));
        }
        Ok(val)
    }

    fn general_block(
        &mut self,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        while !self.p.eat("}") {
            if self.is_dead() {
                // Current branch has statically exited via unconditional break/continue/return.
                self.skip_statement_or_block()?;
                continue;
            }
            self.general_stmt(iterations, out.as_deref_mut(), ret, depth)?;
        }
        Ok(())
    }

    fn general_stmt(
        &mut self,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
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
            self.general_block(iterations, out, ret, depth + 1)?;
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
        if self.p.eat("continue") {
            if !self.cf.in_loop {
                return Err(error(t.line, "continue outside loop"));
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
                if out.is_some() {
                    return Err(error(t.line, "main cannot return a value"));
                }
                let v = self.general_expr(0, depth + 1)?;
                self.p.expect(";")?;
                *ret = Some(match *ret {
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
            let Some(out) = out else {
                return Err(error(t.line, "discard outside fragment main"));
            };
            if self.stage != Stage::Fragment {
                return Err(error(t.line, "discard requires a fragment shader"));
            }
            self.p.expect(";")?;
            let zero = self.p.push(Expr::Literal(Type::F32, 0), t.line)?;
            if let Some(act) = self.full_discard_active(None, t.line)? {
                out.discards.push(Predicate {
                    cmp: DiscardComparison::Less,
                    left: zero,
                    right: act,
                });
            } else {
                out.discards.push(Predicate {
                    cmp: DiscardComparison::Equal,
                    left: zero,
                    right: zero,
                });
            }
            return Ok(());
        }
        if self.p.eat("for") {
            return self.general_for(iterations, out, ret, depth, t.line);
        }
        if self.p.eat("while") {
            return self.general_while(iterations, out, ret, depth, t.line);
        }
        if self.p.eat("do") {
            return self.general_do(iterations, out, ret, depth, t.line);
        }
        if self.p.eat("switch") {
            return self.general_switch(iterations, out, ret, depth, t.line);
        }
        if self.p.eat("if") {
            return self.general_if(iterations, out, ret, depth, t.line);
        }
        if self.general_local_decl(depth)? {
            return Ok(());
        }
        // An assignment to a variable, a step or a call.
        let next = self.p.tokens.get(self.p.at + 1).map_or("", |t| t.text);
        if matches!(t.text, "++" | "--") || next == "(" || self.writable(t.text) {
            self.general_exprs(depth)?;
            return self.p.expect(";");
        }

        // Output assignment (main only)
        let Some(out) = out else {
            return Err(error(t.line, "unexpected statement in helper function"));
        };
        let target = self.p.take()?;
        let mut swizzle_lanes = [0usize; 4];
        let mut swizzle_len = 0usize;
        if self.p.eat(".") {
            let sw = self.p.take()?;
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|set| sw.text.chars().all(|c| set.contains(c)))
                .ok_or(error(sw.line, "invalid output swizzle"))?;
            for c in sw.text.chars() {
                swizzle_lanes[swizzle_len] = alphabet.find(c).unwrap();
                swizzle_len += 1;
            }
        }
        let op = self.p.take()?;
        if !matches!(op.text, "=" | "+=" | "-=" | "*=" | "/=") {
            return Err(error(op.line, "expected output assignment"));
        }
        let rhs = self.general_expr(0, depth + 1)?;
        self.p.expect(";")?;

        if self.stage == Stage::Fragment {
            let rhs = self.float_operand(rhs, target.line)?;
            if target.text == "gl_FragDepth"
                || (target.text == "gl_FragDepthEXT" && !self.language.modern())
            {
                if swizzle_len > 0 || op.text != "=" {
                    return Err(error(target.line, "fragment output requires plain ="));
                }
                if rhs.len != 1 || rhs.columns != 1 {
                    return Err(error(target.line, "gl_FragDepth must be float"));
                }
                out.frag_depth = Some(match out.frag_depth {
                    None => rhs,
                    Some(prev) => self.predicate_value(prev, rhs, target.line)?,
                });
                return Ok(());
            }
            let new_val = if swizzle_len == 0 && op.text == "=" {
                rhs
            } else {
                let existing = self
                    .outputs
                    .entries
                    .iter()
                    .find(|e| {
                        e.name == Some(target.text)
                            || (target.text == "gl_FragColor"
                                && !self.language.modern()
                                && e.name.is_none()
                                && e.index == 0)
                            || (target.text == "gl_SecondaryFragColorEXT"
                                && !self.language.modern()
                                && e.name.is_none()
                                && e.index == 1)
                    })
                    .and_then(|e| Some(e.declared(e.value?)));
                let cur = if let Some(v) = existing {
                    v
                } else if op.text == "="
                    && swizzle_len > 0
                    && ((matches!(target.text, "gl_FragColor" | "gl_SecondaryFragColorEXT")
                        && !self.language.modern())
                        || self
                            .outputs
                            .entries
                            .iter()
                            .any(|e| e.name == Some(target.text)))
                {
                    let z = self.p.push(Expr::Literal(Type::F32, 0), target.line)?;
                    let one = self
                        .p
                        .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), target.line)?;
                    let mut v = Value::floats(4, 1);
                    v.idx[..4].copy_from_slice(&[z, z, z, one]);
                    let output = self.outputs.entries.iter();
                    let mut named = output.filter(|e| e.name == Some(target.text));
                    named.next().map_or(v, |e| e.declared(v))
                } else {
                    return Err(error(
                        target.line,
                        "fragment output modified before assignment",
                    ));
                };
                self.apply_assign_op(cur, &swizzle_lanes[..swizzle_len], op.text, rhs, op.line)?
            };
            self.assign_general_fragment_output(target.text, new_val, target.line)?;
            return Ok(());
        }

        // Vertex stage output assignment
        let (slot, expected, out_class) = if target.text == "gl_Position" {
            (&mut out.main, 4, Class::Float)
        } else if target.text == "gl_PointSize" {
            (&mut out.point_size, 1, Class::Float)
        } else if let Some((d, cls, v)) = out
            .varyings_out
            .iter_mut()
            .find(|(d, _, _)| d.name == target.text)
        {
            (v, d.width, *cls)
        } else {
            return Err(error(target.line, "assignment to undeclared shader output"));
        };
        let rhs = if out_class == Class::Float {
            self.float_operand(rhs, target.line)?
        } else {
            if rhs.class != out_class {
                return Err(error(
                    target.line,
                    "integer varying assignment type mismatch",
                ));
            }
            rhs
        };
        let new_val = if swizzle_len == 0 && op.text == "=" {
            if rhs.columns != 1 || rhs.len != expected {
                return Err(error(target.line, "vertex output width mismatch"));
            }
            rhs
        } else {
            let cur = slot.ok_or(error(target.line, "output modified before assignment"))?;
            self.apply_assign_op(cur, &swizzle_lanes[..swizzle_len], op.text, rhs, op.line)?
        };
        let merged = match *slot {
            None => new_val,
            Some(old) => self.predicate_value(old, new_val, target.line)?,
        };
        *slot = Some(merged);
        if let Some((_, v)) = self
            .general_out_values
            .iter_mut()
            .find(|(n, _)| *n == target.text)
        {
            *v = merged;
        } else {
            self.general_out_values.push((target.text, merged));
        }
        Ok(())
    }

    fn assign_general_fragment_output(
        &mut self,
        name: &str,
        rhs: Value,
        line: usize,
    ) -> Result<()> {
        let mut rhs = rhs;
        let declared = self.outputs.entries.iter().find(|e| e.name == Some(name));
        if rhs.columns != 1 || rhs.len != declared.map_or(4, |e| e.width) {
            return Err(error(line, "fragment output has a different type"));
        }
        // Components that the shader does not have read as (0, 0, 0, 1).
        for lane in rhs.len..4 {
            let missing = if lane == 3 { 1.0f32 } else { 0.0 };
            rhs.idx[lane] = self
                .p
                .push(Expr::Literal(Type::F32, missing.to_bits()), line)?;
        }
        rhs.len = 4;
        if name == "gl_FragColor" && !self.language.modern() {
            if let Some(idx) = self
                .outputs
                .entries
                .iter()
                .position(|e| e.name.is_none() && e.index == 0)
            {
                let old = self.outputs.entries[idx].value;
                let merged = match old {
                    None => rhs,
                    Some(prev) => self.predicate_value(prev, rhs, line)?,
                };
                self.outputs.entries[idx].value = Some(merged);
            } else {
                self.outputs.assign_builtin(Builtin::Color, 0, rhs, line)?;
            }
            return Ok(());
        }
        if name == "gl_SecondaryFragColorEXT" && !self.language.modern() {
            if let Some(idx) = self
                .outputs
                .entries
                .iter()
                .position(|e| e.name.is_none() && e.index == 1)
            {
                let old = self.outputs.entries[idx].value;
                let merged = match old {
                    None => rhs,
                    Some(prev) => self.predicate_value(prev, rhs, line)?,
                };
                self.outputs.entries[idx].value = Some(merged);
            } else {
                self.outputs.assign_secondary_builtin(rhs, line)?;
            }
            return Ok(());
        }
        let Some(idx) = self
            .outputs
            .entries
            .iter()
            .position(|e| e.name == Some(name))
        else {
            return Err(error(line, "assignment to undeclared fragment output"));
        };
        let old = self.outputs.entries[idx].value;
        let merged = match old {
            None => rhs,
            Some(prev) => self.predicate_value(prev, rhs, line)?,
        };
        self.outputs.entries[idx].value = Some(merged);
        if let Some(pos) = self.names.iter().rposition(|(n, _)| *n == name) {
            self.names[pos].1 = merged;
        }
        Ok(())
    }

    fn general_local_decl(&mut self, depth: usize) -> Result<bool> {
        let saved = self.p.at;
        let is_const = self.p.eat("const");
        self.eat_precision();
        let t = self.p.current();
        let Some(ty) = self.resolve_type(t.text) else {
            self.p.at = saved;
            return Ok(false);
        };
        // A constructor starts an expression.
        let next = self.p.tokens.get(path_end(&self.p.tokens, self.p.at));
        if next.is_some_and(|t| t.text == "(") {
            self.p.at = saved;
            return Ok(false);
        }
        self.p.take()?;
        self.declare_variables(ty, is_const, t.line, depth)?;
        Ok(true)
    }

    /// Labels only select where to enter the statements: a section without
    /// `break` continues with the next one.
    fn general_switch(
        &mut self,
        iterations: &mut u32,
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.p.expect("(")?;
        let selector = self.general_expr(0, depth + 1)?;
        self.p.expect(")")?;
        if selector.len != 1 || selector.class == Class::Float {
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
                let hit = self.general_compare("==", selector, value, t.line)?.idx[0];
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
                    self.general_stmt(iterations, out.as_deref_mut(), ret, depth + 1)?;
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
        mut out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
        line: usize,
    ) -> Result<()> {
        self.p.expect("(")?;
        let cond = self.general_expr(0, depth + 1)?;
        self.p.expect(")")?;
        if cond.len != 1 || cond.columns != 1 || cond.class != Class::Float {
            return Err(error(line, "if condition must be a scalar boolean"));
        }

        // Compile-time constant condition folding: skip dead branch completely.
        if let Some(taken) = self.const_bool(cond.idx[0]) {
            if taken {
                self.exec_branch(iterations, out.as_deref_mut(), ret, depth + 1)?;
                if self.p.eat("else") {
                    self.skip_statement_or_block()?;
                }
            } else {
                self.skip_statement_or_block()?;
                if self.p.eat("else") {
                    self.exec_branch(iterations, out, ret, depth + 1)?;
                }
            }
            return Ok(());
        }

        // Fast-path `if (cond) discard;` / `if (cond) { discard; }` when no `else`.
        if self.stage == Stage::Fragment && self.peek_only_discard() {
            let Some(out) = out else {
                return Err(error(line, "discard outside fragment main"));
            };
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
            out.discards.push(pred);
            if !has_else {
                return Ok(());
            }
            // If there is an `else`, fall back cleanly by running the else branch under `!cond`.
            let before_cf = self.cf;
            let not_c = self.not_pred(cond.idx[0], line)?;
            self.cf.active = self.and_pred(before_cf.active, Some(not_c), line)?;
            self.exec_branch(iterations, Some(out), ret, depth + 1)?;
            // Threads can have left through the `else` branch.
            self.recompute_active(before_cf.active, line)?;
            return Ok(());
        }

        self.both_arms(cond.idx[0], iterations, out, ret, depth, line)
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
            (Some(tv), Some(ev)) => {
                let (merged, _) = self.merge_value(cond_id, tv, ev, line)?;
                Ok(Some(merged))
            }
        }
    }

    fn exec_branch(
        &mut self,
        iterations: &mut u32,
        out: Option<&mut MainOutputs<'a>>,
        ret: &mut Option<Value>,
        depth: usize,
    ) -> Result<()> {
        if self.p.eat("{") {
            let scope = self.scope();
            self.general_block(iterations, out, ret, depth)?;
            self.close_scope(scope);
            Ok(())
        } else {
            self.general_stmt(iterations, out, ret, depth)
        }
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
                "&&" => 2,
                "|" => 3,
                "^" => 4,
                "&" => 5,
                "==" | "!=" => 6,
                "<" | "<=" | ">" | ">=" => 7,
                "<<" | ">>" => 8,
                "+" | "-" => 9,
                "*" | "/" | "%" => 10,
                _ => break,
            };
            if prec < minimum {
                break;
            }
            self.p.take()?;
            if matches!(op.text, "&&" | "||") {
                if lhs.len != 1 || lhs.columns != 1 || lhs.class != Class::Float {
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
                "==" | "!=" | "<" | "<=" | ">" | ">=" => {
                    self.general_compare(op.text, lhs, rhs, op.line)?
                }
                _ => self.general_arith(op.text, prec, lhs, rhs, op.line)?,
            };
        }
        if minimum == 0 && self.p.eat("?") {
            let line = self.p.current().line;
            if lhs.len != 1 || lhs.columns != 1 || lhs.class != Class::Float {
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
            if yes.ty() != no.ty() {
                return Err(error(line, "ternary branch types differ"));
            }
            if let Some(taken) = self.const_bool(lhs.idx[0]) {
                return Ok(if taken { yes } else { no });
            }
            let (out, _) = self.merge_value(lhs.idx[0], yes, no, line)?;
            lhs = out;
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
            if v.len != 1 || v.columns != 1 || v.class != Class::Float {
                return Err(error(t.line, "! expects scalar boolean"));
            }
            Value::single(self.not_pred(v.idx[0], t.line)?)
        } else if t.text == "~" {
            self.p.take()?;
            let v = self.general_unary(depth + 1)?;
            if v.class == Class::Float || v.columns != 1 {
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
            if v.class != Class::Float {
                let mut zero = Value::single(self.p.push(Expr::Literal(Type::U32, 0), t.line)?);
                zero.class = v.class;
                self.integer_binary("-", zero, v, t.line)?
            } else {
                let mut result = v;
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
            if val.array > 0 && self.eat_length() {
                let line = self.p.current().line;
                val = self.signed_number(val.array, line)?;
                continue;
            }
            if !self.p.eat(".") {
                break;
            }
            let name = self.p.take()?;
            val = match val.struct_id {
                Some(id) if val.array == 0 => {
                    let field = self.field(id, name)?;
                    val.part(field.offset, field.ty)
                }
                _ if val.columns != 1 || val.array > 0 => {
                    return Err(error(name.line, "invalid swizzle size"));
                }
                _ => Swizzle::parse(name, val.len)?.of(&val),
            };
        }
        Ok(val)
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

    fn matrix_constructor(
        &mut self,
        (columns, rows): (usize, usize),
        depth: usize,
        line: usize,
    ) -> Result<Value> {
        self.p.expect("(")?;
        let mut args = Vec::new();
        loop {
            args.push(self.general_expr(0, depth + 1)?);
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        let total = columns * rows;
        let mut out = Value::floats(total, columns);
        // From a matrix, take the part that both have. A scalar becomes the
        // diagonal. Everything else comes from the identity matrix.
        if let [arg] = args[..]
            && (arg.columns > 1 || arg.len == 1)
        {
            let source = self.cast_float(arg, line)?;
            let source_rows = source.len / source.columns;
            let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
            let one = if source.columns > 1 {
                self.p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?
            } else {
                source.idx[0]
            };
            for col in 0..columns {
                for row in 0..rows {
                    let copied = source.columns > 1 && col < source.columns && row < source_rows;
                    out.idx[col * rows + row] = if copied {
                        source.idx[col * source_rows + row]
                    } else if col == row {
                        one
                    } else {
                        zero
                    };
                }
            }
            return Ok(out);
        }
        // Concatenate scalar/vector column components.
        let mut filled = 0usize;
        for arg in args {
            let a = self.cast_float(arg, line)?;
            if a.columns != 1 {
                return Err(error(line, "unexpected matrix in component constructor"));
            }
            let take = a.len.min(total - filled);
            out.idx[filled..filled + take].copy_from_slice(&a.idx[..take]);
            filled += take;
        }
        if filled != total {
            return Err(error(line, "wrong component count in matrix constructor"));
        }
        Ok(out)
    }

    #[inline(never)]
    fn general_primary(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.current();
        if math::builtin(t.text)
            && self
                .p
                .tokens
                .get(self.p.at + 1)
                .is_some_and(|n| n.text == "(")
        {
            self.p.take()?;
            return self.math_call(t.text, depth, t.line);
        }
        if self.helpers.iter().any(|h| h.name == t.text)
            && self
                .p
                .tokens
                .get(self.p.at + 1)
                .is_some_and(|n| n.text == "(")
        {
            self.p.take()?;
            return self.call_helper(t.text, depth, t.line);
        }
        // Struct constructor `Acc(v, w)`
        if let Some(sid) = self.structs.iter().position(|s| s.name == t.text)
            && self
                .p
                .tokens
                .get(self.p.at + 1)
                .is_some_and(|n| n.text == "(")
        {
            self.p.take()?;
            self.p.expect("(")?;
            let id = sid as u16;
            let ty = self.resolve_type(t.text).unwrap().value(t.line)?;
            let mut out = Value::of(ty);
            for (i, f) in self.structs[usize::from(id)]
                .fields
                .clone()
                .into_iter()
                .enumerate()
            {
                if i != 0 {
                    self.p.expect(",")?;
                }
                let raw = self.general_expr(0, depth + 1)?;
                let value = self.coerce_value(raw, f.ty, t.line)?;
                out.idx[f.offset..f.offset + value.len].copy_from_slice(&value.idx[..value.len]);
            }
            self.p.expect(")")?;
            return Ok(out);
        }
        // An array constructor.
        if self
            .p
            .tokens
            .get(self.p.at + 1)
            .is_some_and(|n| n.text == "[")
            && self.resolve_type(t.text).is_some()
        {
            let (ty, elements) = self.array_constructor(depth)?;
            return self.join(ty, &elements, t.line);
        }
        if matches!(
            t.text,
            "texture" | "texture2D" | "textureCube" | "textureLod" | "textureGrad" | "texelFetch"
        ) && self
            .p
            .tokens
            .get(self.p.at + 1)
            .is_some_and(|n| n.text == "(")
        {
            self.p.take()?;
            return self.general_texture_call(t.text, t.line, depth);
        }
        if let Some(places::Root::Array(k)) = self.variable(t.text) {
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
                Subscript::Constant(i) => Ok(self.local_arrays[k].elems[i]),
                Subscript::Node(node) => {
                    let elems = self.local_arrays[k].elems.clone();
                    self.element(elems, node, t.line)
                }
            };
        }
        // Uniform array read (`uData[i]`)
        if let Some((u_idx, u)) = self
            .general_uniforms
            .iter()
            .enumerate()
            .find(|(_, u)| u.name == t.text && u.array_len > 1)
            .map(|(i, u)| (i, *u))
            .filter(|_| self.variable(t.text).is_none())
        {
            self.p.take()?;
            self.p.expect("[")?;
            let idx_val = self.general_expr(0, depth + 1)?;
            self.p.expect("]")?;
            if idx_val.len != 1 || idx_val.columns != 1 || idx_val.class == Class::Float {
                return Err(error(t.line, "array index must be scalar integer"));
            }
            let mut out = Value::of(Ty::plain(u.class, u.width, u.columns));
            for (lane, dst) in out.idx.iter_mut().enumerate().take(u.width) {
                *dst = self.p.push(
                    Expr::UniformLoad {
                        base_word: u_idx as u16,
                        dynamic_index: Some(idx_val.idx[0]),
                        stride_words: u.width as u8,
                        lane: lane as u8,
                        array_len: u.array_len as u16,
                    },
                    t.line,
                )?;
            }
            return Ok(out);
        }
        if let Some(value) = self.block_member(depth)? {
            return Ok(value);
        }
        let t = self.p.take()?;
        Ok(match t.text {
            "true" => Value::single(
                self.p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?,
            ),
            "false" => Value::single(self.p.push(Expr::Literal(Type::F32, 0), t.line)?),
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
                    .push(Expr::Literal(Type::F32, 0.5f32.to_bits()), t.line)?;
                v.idx[3] = self
                    .p
                    .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), t.line)?;
                v
            }
            VERTEX_ID if self.stage == Stage::Vertex => {
                let mut v = Value::single(self.vertex_id(t.line)?);
                v.class = Class::Sint;
                v
            }
            "gl_InstanceID" if self.stage == Stage::Vertex => {
                let mut v = Value::single(
                    self.p
                        .push(Expr::Input(Type::U32, GENERAL_INSTANCE_ID), t.line)?,
                );
                v.class = Class::Sint;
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
                        Expr::Input(Type::F32, GENERAL_TILE_BASE + lane as u8),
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
                    usize::from(POINT_INPUT),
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
            "bool" => self.constructor(1, depth, t.line, Class::Float)?,
            "bvec2" => self.constructor(2, depth, t.line, Class::Float)?,
            "bvec3" => self.constructor(3, depth, t.line, Class::Float)?,
            "bvec4" => self.constructor(4, depth, t.line, Class::Float)?,
            ty if width(ty).is_some() => {
                self.constructor(width(ty).unwrap(), depth, t.line, Class::Float)?
            }
            ty if buffer::integer_type(ty).is_some() => {
                let (class, n) = buffer::integer_type(ty).unwrap();
                self.constructor(n, depth, t.line, class)?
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
            name => self
                .lookup(name)
                .or_else(|| {
                    if self.stage == Stage::Vertex {
                        self.general_out_values
                            .iter()
                            .rev()
                            .find_map(|&(n, v)| (n == name).then_some(v))
                    } else {
                        self.outputs
                            .entries
                            .iter()
                            .find(|e| {
                                e.name == Some(name)
                                    || (name == "gl_FragColor"
                                        && !self.language.modern()
                                        && e.name.is_none()
                                        && e.index == 0)
                                    || (name == "gl_SecondaryFragColorEXT"
                                        && !self.language.modern()
                                        && e.name.is_none()
                                        && e.index == 1)
                            })
                            .and_then(|e| Some(e.declared(e.value?)))
                    }
                })
                .ok_or(error(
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

    /// An array of up to 32 scalars as a value.
    fn join(&self, ty: Ty, elements: &[Value], line: usize) -> Result<Value> {
        let array = elements.len();
        let mut all = Value::of(Ty { array, ..ty }.value(line)?);
        for (k, element) in elements.iter().enumerate() {
            let first = k * ty.lanes();
            all.idx[first..first + ty.lanes()].copy_from_slice(&element.idx[..ty.lanes()]);
        }
        Ok(all)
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
                let whole = self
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

        // Resolve overloaded helper by exact argument type signature first, then float coercion.
        let fits = |h: &HelperFunc<'a>, exact: bool| {
            h.name == name
                && h.params.len() == args.len()
                && h.params.iter().zip(&args).all(|(p, (v, _))| {
                    let ty = v.ty();
                    p.ty == ty
                        || !exact
                            && p.qual == ParamQual::In
                            && p.ty.class == Class::Float
                            && p.ty
                                == Ty {
                                    class: Class::Float,
                                    ..ty
                                }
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
        let saved_cf = self.cf;
        let globals = self.globals;

        self.names.extend_from_slice(&saved_names[..globals.0]);
        self.local_arrays
            .extend_from_slice(&saved_arrays[..globals.1]);
        self.general_locals[globals.0..].fill(false);
        // A loop in the helper must know which threads do not call it.
        self.path_conds
            .extend(saved_cf.active.map(|active| (active, true)));
        self.cf = CtrlFlow::default();
        let mut places = Vec::new();
        for (param, value) in helper.params.iter().zip(values) {
            if param.ty.array > 0 {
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
        let done = self.general_block(&mut iter_budget, None, &mut ret, depth + 1);

        let names = std::mem::replace(&mut self.names, saved_names);
        let arrays = std::mem::replace(&mut self.local_arrays, saved_arrays);
        self.general_locals = saved_locals;
        self.cf = saved_cf;
        if saved_cf.active.is_some() {
            self.path_conds.pop();
        }
        self.p.at = saved_at;
        done?;

        // What the function left in global variables, for threads that called it.
        for i in (0..globals.0)
            .filter(|&i| self.general_locals[i])
            .collect::<Vec<_>>()
        {
            self.names[i].1 = self.predicate_value(self.names[i].1, names[i].1, line)?;
        }
        for (k, array) in arrays[..globals.1].iter().enumerate() {
            for (e, &new) in array.elems.iter().enumerate() {
                let old = self.local_arrays[k].elems[e];
                self.local_arrays[k].elems[e] = self.predicate_value(old, new, line)?;
            }
        }
        for (target, place) in targets.iter().zip(places) {
            let Some(target) = target else {
                continue;
            };
            let value = match place {
                places::Root::Name(i) => names[i].1,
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
        let value = ret.ok_or(error(helper.line, "helper function missing return value"))?;
        self.coerce_value(value, ty, line)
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

    fn project_cube_coords(&mut self, dir: [usize; 3], line: usize) -> Result<([usize; 2], usize)> {
        if let (Some(x), Some(y), Some(z)) = (
            self.const_f32(dir[0]),
            self.const_f32(dir[1]),
            self.const_f32(dir[2]),
        ) {
            let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
            let (face, sc, tc, ma) = if ax >= ay && ax >= az {
                if x >= 0.0 {
                    (0.0f32, -z, -y, ax)
                } else {
                    (1.0f32, z, -y, ax)
                }
            } else if ay >= az {
                if y >= 0.0 {
                    (2.0f32, x, z, ay)
                } else {
                    (3.0f32, x, -z, ay)
                }
            } else if z >= 0.0 {
                (4.0f32, x, -y, az)
            } else {
                (5.0f32, -x, -y, az)
            };
            let inv = if ma > 0.0 { 0.5 / ma } else { 0.0 };
            let u = self
                .p
                .push(Expr::Literal(Type::F32, (sc * inv + 0.5).to_bits()), line)?;
            let v = self
                .p
                .push(Expr::Literal(Type::F32, (tc * inv + 0.5).to_bits()), line)?;
            let f = self
                .p
                .push(Expr::Literal(Type::F32, face.to_bits()), line)?;
            return Ok(([u, v], f));
        }
        let [x, y, z] = dir;
        let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
        let neg_x = self.p.push(Expr::FSub(zero, x), line)?;
        let neg_y = self.p.push(Expr::FSub(zero, y), line)?;
        let neg_z = self.p.push(Expr::FSub(zero, z), line)?;
        let ax = self.p.push(Expr::FAbs(x), line)?;
        let ay = self.p.push(Expr::FAbs(y), line)?;
        let az = self.p.push(Expr::FAbs(z), line)?;

        let f0 = self
            .p
            .push(Expr::Literal(Type::F32, 0.0f32.to_bits()), line)?;
        let f1 = self
            .p
            .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?;
        let f2 = self
            .p
            .push(Expr::Literal(Type::F32, 2.0f32.to_bits()), line)?;
        let f3 = self
            .p
            .push(Expr::Literal(Type::F32, 3.0f32.to_bits()), line)?;
        let f4 = self
            .p
            .push(Expr::Literal(Type::F32, 4.0f32.to_bits()), line)?;
        let f5 = self
            .p
            .push(Expr::Literal(Type::F32, 5.0f32.to_bits()), line)?;

        let pos_x = self.p.push(Expr::FCompare(FloatCmp::Ge, x, zero), line)?;
        let pos_y = self.p.push(Expr::FCompare(FloatCmp::Ge, y, zero), line)?;
        let pos_z = self.p.push(Expr::FCompare(FloatCmp::Ge, z, zero), line)?;

        let x_face = self.p.push(
            Expr::FSelect {
                cond: pos_x,
                yes: f0,
                no: f1,
            },
            line,
        )?;
        let x_sc = self.p.push(
            Expr::FSelect {
                cond: pos_x,
                yes: neg_z,
                no: z,
            },
            line,
        )?;
        let x_tc = neg_y;

        let y_face = self.p.push(
            Expr::FSelect {
                cond: pos_y,
                yes: f2,
                no: f3,
            },
            line,
        )?;
        let y_sc = x;
        let y_tc = self.p.push(
            Expr::FSelect {
                cond: pos_y,
                yes: z,
                no: neg_z,
            },
            line,
        )?;

        let z_face = self.p.push(
            Expr::FSelect {
                cond: pos_z,
                yes: f4,
                no: f5,
            },
            line,
        )?;
        let z_sc = self.p.push(
            Expr::FSelect {
                cond: pos_z,
                yes: x,
                no: neg_x,
            },
            line,
        )?;
        let z_tc = neg_y;

        let y_ge_z = self.p.push(Expr::FCompare(FloatCmp::Ge, ay, az), line)?;
        let yz_face = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_face,
                no: z_face,
            },
            line,
        )?;
        let yz_sc = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_sc,
                no: z_sc,
            },
            line,
        )?;
        let yz_tc = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: y_tc,
                no: z_tc,
            },
            line,
        )?;
        let yz_ma = self.p.push(
            Expr::FSelect {
                cond: y_ge_z,
                yes: ay,
                no: az,
            },
            line,
        )?;

        let x_ge_yz = self.p.push(Expr::FCompare(FloatCmp::Ge, ax, yz_ma), line)?;
        let face = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_face,
                no: yz_face,
            },
            line,
        )?;
        let sc = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_sc,
                no: yz_sc,
            },
            line,
        )?;
        let tc = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: x_tc,
                no: yz_tc,
            },
            line,
        )?;
        let ma = self.p.push(
            Expr::FSelect {
                cond: x_ge_yz,
                yes: ax,
                no: yz_ma,
            },
            line,
        )?;

        let eps = self
            .p
            .push(Expr::Literal(Type::F32, 1e-12f32.to_bits()), line)?;
        let safe_ma = self.p.push(Expr::FMax(ma, eps), line)?;
        let rcp_ma = self.p.push(Expr::Reciprocal(safe_ma), line)?;
        let half = self
            .p
            .push(Expr::Literal(Type::F32, 0.5f32.to_bits()), line)?;
        let scale = self.p.push(Expr::FMul(half, rcp_ma), line)?;
        let u = self.p.push(Expr::Fma(sc, scale, half), line)?;
        let v = self.p.push(Expr::Fma(tc, scale, half), line)?;
        Ok(([u, v], face))
    }

    fn emit_general_lookup(
        &mut self,
        unit: u8,
        uv: [usize; 2],
        kind: lookups::LookupKind,
        line: usize,
    ) -> Result<Value> {
        if let Some(existing_idx) = self
            .lookups
            .iter()
            .position(|l| l.unit == unit && l.uv == uv && l.kind == kind)
        {
            let base = GENERAL_LOOKUP_BASE + 4 * existing_idx as u8;
            let mut out = Value::floats(4, 1);
            for (lane, dst) in out.idx.iter_mut().enumerate().take(4) {
                *dst = self
                    .p
                    .push(Expr::Input(Type::F32, base + lane as u8), line)?;
            }
            return Ok(out);
        }
        let idx = self.lookups.len();
        if idx >= MAX_GENERAL_LOOKUPS {
            return Err(error(line, TOO_MANY_LOOKUPS));
        }
        let base = GENERAL_LOOKUP_BASE + 4 * idx as u8;
        let first = self.p.nodes.len();
        let mut out = Value::floats(4, 1);
        for (lane, dst) in out.idx.iter_mut().enumerate().take(4) {
            *dst = self
                .p
                .push(Expr::Input(Type::F32, base + lane as u8), line)?;
        }
        self.lookups.push(lookups::Lookup {
            unit,
            uv,
            kind,
            first,
            line,
        });
        self.sampled = true;
        Ok(out)
    }

    fn general_texture_call(&mut self, func: &str, line: usize, depth: usize) -> Result<Value> {
        if self.stage != Stage::Fragment {
            return Err(error(line, "texture sampling requires fragment stage"));
        }
        match func {
            "texture" | "textureLod" | "textureGrad" | "texelFetch" if !self.language.modern() => {
                return Err(error(
                    line,
                    "texture function does not match declared version",
                ));
            }
            "texture2D" | "textureCube" if self.language.modern() => {
                return Err(error(
                    line,
                    "texture function does not match declared version",
                ));
            }
            _ => {}
        }
        self.p.expect("(")?;
        let name = self.language.identifier(&mut self.p)?;
        let (unit, skind) = self
            .general_samplers
            .iter()
            .enumerate()
            .find(|(_, (s, _))| *s == name)
            .map(|(i, (_, k))| (i as u8, *k))
            .ok_or(error(line, "unknown sampler"))?;
        self.p.expect(",")?;

        match func {
            "texelFetch" => {
                let coords = self.general_expr(0, depth + 1)?;
                self.p.expect(",")?;
                let lod = self.general_expr(0, depth + 1)?;
                self.p.expect(")")?;
                if lod.len != 1 || lod.columns != 1 || lod.class == Class::Float {
                    return Err(error(line, "texelFetch expects scalar integer lod"));
                }
                match skind {
                    SamplerKind::Tex2D => {
                        if coords.len != 2 || coords.columns != 1 || coords.class == Class::Float {
                            return Err(error(line, "texelFetch expects ivec2 coordinates"));
                        }
                        self.emit_general_lookup(
                            unit,
                            [coords.idx[0], coords.idx[1]],
                            lookups::LookupKind::Fetch {
                                lod: lod.idx[0],
                                layer: None,
                            },
                            line,
                        )
                    }
                    SamplerKind::Tex2DArray => {
                        if coords.len != 3 || coords.columns != 1 || coords.class == Class::Float {
                            return Err(error(
                                line,
                                "texelFetch(sampler2DArray, ...) expects ivec3 coordinates",
                            ));
                        }
                        self.emit_general_lookup(
                            unit,
                            [coords.idx[0], coords.idx[1]],
                            lookups::LookupKind::Fetch {
                                lod: lod.idx[0],
                                layer: Some(coords.idx[2]),
                            },
                            line,
                        )
                    }
                    _ => Err(error(
                        line,
                        "texelFetch expects sampler2D or sampler2DArray",
                    )),
                }
            }
            "textureLod" => {
                let coords = self.general_expr(0, depth + 1)?;
                self.p.expect(",")?;
                let lod = self.general_expr(0, depth + 1)?;
                self.p.expect(")")?;
                let coords = self.float_operand(coords, line)?;
                let lod = self.float_operand(lod, line)?;
                if lod.len != 1 || lod.columns != 1 {
                    return Err(error(line, "textureLod expects scalar float lod"));
                }
                match skind {
                    SamplerKind::Tex2D => {
                        if coords.len != 2 || coords.columns != 1 {
                            return Err(error(line, "textureLod expects (sampler2D, vec2, float)"));
                        }
                        self.emit_general_lookup(
                            unit,
                            [coords.idx[0], coords.idx[1]],
                            lookups::LookupKind::Lod { lod: lod.idx[0] },
                            line,
                        )
                    }
                    SamplerKind::Tex2DArray => {
                        if coords.len != 3 || coords.columns != 1 {
                            return Err(error(
                                line,
                                "textureLod expects (sampler2DArray, vec3, float)",
                            ));
                        }
                        let array_lod = match self.p.nodes[lod.idx[0]] {
                            Expr::Literal(Type::F32, bits) if f32::from_bits(bits) == 0.0 => {
                                lookups::ArrayLod::Zero
                            }
                            _ => lookups::ArrayLod::Explicit(lod.idx[0]),
                        };
                        self.emit_general_lookup(
                            unit,
                            [coords.idx[0], coords.idx[1]],
                            lookups::LookupKind::Array {
                                layer: coords.idx[2],
                                lod: array_lod,
                            },
                            line,
                        )
                    }
                    _ => Err(error(
                        line,
                        "textureLod expects sampler2D or sampler2DArray",
                    )),
                }
            }
            "textureGrad" => {
                if skind != SamplerKind::Tex2D {
                    return Err(error(line, "textureGrad expects sampler2D"));
                }
                let coords = self.general_expr(0, depth + 1)?;
                self.p.expect(",")?;
                let ddx = self.general_expr(0, depth + 1)?;
                self.p.expect(",")?;
                let ddy = self.general_expr(0, depth + 1)?;
                self.p.expect(")")?;
                let coords = self.float_operand(coords, line)?;
                let ddx = self.float_operand(ddx, line)?;
                let ddy = self.float_operand(ddy, line)?;
                if coords.len != 2
                    || coords.columns != 1
                    || ddx.len != 2
                    || ddx.columns != 1
                    || ddy.len != 2
                    || ddy.columns != 1
                {
                    return Err(error(
                        line,
                        "textureGrad expects (sampler2D, vec2, vec2, vec2)",
                    ));
                }
                self.emit_general_lookup(
                    unit,
                    [coords.idx[0], coords.idx[1]],
                    lookups::LookupKind::Grad {
                        ddx: [ddx.idx[0], ddx.idx[1]],
                        ddy: [ddy.idx[0], ddy.idx[1]],
                    },
                    line,
                )
            }
            "textureCube" => {
                if skind != SamplerKind::Cube {
                    return Err(error(line, "textureCube expects samplerCube"));
                }
                let dir = self.general_expr(0, depth + 1)?;
                if self.p.eat(",") {
                    let _bias = self.general_expr(0, depth + 1)?;
                }
                self.p.expect(")")?;
                let dir = self.float_operand(dir, line)?;
                if dir.len != 3 || dir.columns != 1 {
                    return Err(error(line, "textureCube expects vec3 coordinates"));
                }
                let (uv, face) =
                    self.project_cube_coords([dir.idx[0], dir.idx[1], dir.idx[2]], line)?;
                self.emit_general_lookup(
                    unit,
                    uv,
                    lookups::LookupKind::Array {
                        layer: face,
                        lod: lookups::ArrayLod::Zero,
                    },
                    line,
                )
            }
            _ => {
                // "texture" | "texture2D"
                let coords = self.general_expr(0, depth + 1)?;
                let bias = if self.p.eat(",") {
                    Some(self.general_expr(0, depth + 1)?)
                } else {
                    None
                };
                self.p.expect(")")?;
                let coords = self.float_operand(coords, line)?;
                match skind {
                    SamplerKind::Tex2D => {
                        if coords.len != 2 || coords.columns != 1 {
                            return Err(error(line, "texture() expects vec2 coordinates"));
                        }
                        let kind = if let Some(b) = bias {
                            let b = self.float_operand(b, line)?;
                            if b.len != 1 || b.columns != 1 {
                                return Err(error(line, "texture() bias must be scalar float"));
                            }
                            lookups::LookupKind::Bias { bias: b.idx[0] }
                        } else {
                            lookups::LookupKind::Sample2D
                        };
                        self.emit_general_lookup(unit, [coords.idx[0], coords.idx[1]], kind, line)
                    }
                    SamplerKind::Tex3D | SamplerKind::Tex2DShadow => {
                        if coords.len != 3 || coords.columns != 1 || bias.is_some() {
                            return Err(error(
                                line,
                                "volume and shadow lookups expect vec3 coordinates without bias",
                            ));
                        }
                        let uv = [coords.idx[0], coords.idx[1]];
                        if skind == SamplerKind::Tex3D {
                            self.emit_general_lookup(
                                unit,
                                uv,
                                lookups::LookupKind::Volume { z: coords.idx[2] },
                                line,
                            )
                        } else {
                            let kind = lookups::LookupKind::Shadow {
                                reference: coords.idx[2],
                            };
                            let result = self.emit_general_lookup(unit, uv, kind, line)?;
                            Ok(Value::single(result.idx[0]))
                        }
                    }
                    SamplerKind::Tex2DArray => {
                        if coords.len != 3 || coords.columns != 1 {
                            return Err(error(
                                line,
                                "texture(sampler2DArray, ...) expects vec3 coordinates",
                            ));
                        }
                        let array_lod = if let Some(b) = bias {
                            let b = self.float_operand(b, line)?;
                            if b.len != 1 || b.columns != 1 {
                                return Err(error(line, "texture() bias must be scalar float"));
                            }
                            lookups::ArrayLod::Bias(b.idx[0])
                        } else {
                            lookups::ArrayLod::Implicit
                        };
                        self.emit_general_lookup(
                            unit,
                            [coords.idx[0], coords.idx[1]],
                            lookups::LookupKind::Array {
                                layer: coords.idx[2],
                                lod: array_lod,
                            },
                            line,
                        )
                    }
                    SamplerKind::Cube => {
                        if coords.len != 3 || coords.columns != 1 {
                            return Err(error(
                                line,
                                "texture(samplerCube, ...) expects vec3 coordinates",
                            ));
                        }
                        let (uv, face) = self.project_cube_coords(
                            [coords.idx[0], coords.idx[1], coords.idx[2]],
                            line,
                        )?;
                        self.emit_general_lookup(
                            unit,
                            uv,
                            lookups::LookupKind::Array {
                                layer: face,
                                lod: lookups::ArrayLod::Zero,
                            },
                            line,
                        )
                    }
                }
            }
        }
    }

    fn general_logical_and(&mut self, a: Value, b: Value, line: usize) -> Result<Value> {
        if a.len != 1 || b.len != 1 || a.class != Class::Float || b.class != Class::Float {
            return Err(error(line, "&& requires scalar booleans"));
        }
        if let Some(av) = self.const_bool(a.idx[0]) {
            return Ok(if av {
                b
            } else {
                Value::single(self.p.push(Expr::Literal(Type::F32, 0), line)?)
            });
        }
        if let Some(bv) = self.const_bool(b.idx[0]) {
            return Ok(if bv {
                a
            } else {
                Value::single(self.p.push(Expr::Literal(Type::F32, 0), line)?)
            });
        }
        if self.cf.in_loop {
            let zero = self.p.push(Expr::Literal(Type::F32, 0), line)?;
            return Ok(Value::single(self.p.push(
                Expr::FSelect {
                    cond: a.idx[0],
                    yes: b.idx[0],
                    no: zero,
                },
                line,
            )?));
        }
        Ok(Value::single(
            self.p.push(Expr::FMin(a.idx[0], b.idx[0]), line)?,
        ))
    }

    fn general_logical_or(&mut self, a: Value, b: Value, line: usize) -> Result<Value> {
        if a.len != 1 || b.len != 1 || a.class != Class::Float || b.class != Class::Float {
            return Err(error(line, "|| requires scalar booleans"));
        }
        if let Some(av) = self.const_bool(a.idx[0]) {
            return Ok(if av {
                Value::single(
                    self.p
                        .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
                )
            } else {
                b
            });
        }
        if let Some(bv) = self.const_bool(b.idx[0]) {
            return Ok(if bv {
                Value::single(
                    self.p
                        .push(Expr::Literal(Type::F32, 1.0f32.to_bits()), line)?,
                )
            } else {
                a
            });
        }
        Ok(Value::single(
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
        // Exact 32-bit signed/unsigned integer comparison via CSEL.{i32,s32,u32}.
        if a.class != Class::Float && b.class != Class::Float {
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
                return Ok(Value::single(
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
            return Ok(Value::single(id));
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
            return Ok(Value::single(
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
        Ok(Value::single(id))
    }

    fn general_arith(
        &mut self,
        op: &str,
        prec: u8,
        mut lhs: Value,
        mut rhs: Value,
        line: usize,
    ) -> Result<Value> {
        if lhs.class != Class::Float && rhs.class != Class::Float {
            return self.integer_binary(op, lhs, rhs, line);
        }
        if prec < 9 || op == "%" {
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
        let left = lhs;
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
