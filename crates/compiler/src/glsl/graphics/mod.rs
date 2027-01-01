//! Floating-point shader pairs with up to eight color exports. Smooth varyings occupy
//! RGBA32F records and matrices are column-major. Unsupported constructs
//! produce source-line diagnostics before a job is assembled.
pub mod blocks;
mod buffer;
mod directives;
mod discard;
mod emit;
mod extensions;
mod general;
mod integer;
mod keywords;
mod lookups;
mod loops;
mod math;
mod opt;
mod separate;
mod size;
use g31_bifrost::texel::Class as TexelClass;
mod spirv;
mod spirv_glsl;
mod targets;
mod terms;
mod variables;
pub use blocks::{STAGE_BUFFERS, TRANSLATED_BUFFERS};
pub use emit::{
    AlphaTest, Attribute, DrawParameters, DriverWord, FeedbackOutput, FeedbackProgram,
    FeedbackVarying, Kernel, PolygonProgram, Program, Uniform, UniformGuard, VsSpecUniform,
    clear_target, copy_target, depth_only_restore, depth_only_restore_uv, depth_restore,
    depth_restore_uv, link, link_compute, link_evaluation, link_geometry, link_with_broadcast,
    link_with_clip_distances, link_with_feedback, link_with_indexed_targets, link_with_targets,
};
pub use extensions::extensions;
use extensions::{Extensions, Feature};
pub use general::{
    COUNTER_BUFFERS, COUNTER_BYTES, Counter, CounterBuffer, Image, ImageFormat, ImageShape,
    ImageWord, MAX_ATTRIBUTES, MAX_COUNTERS, MAX_GROUPS, MAX_IMAGES, MAX_LOCAL, MAX_SAMPLERS,
    MAX_SHARED, MAX_THREADS, MAX_VARYINGS, NO_ATTRIBUTE, TEXTURE_SIZE, VERTEX_ID,
    compile_general_shader,
};
pub use separate::{link_alone, stage_and_name};
pub use spirv::{link_spirv, link_spirv_with_draw_parameters};
pub use spirv_glsl::{
    NEXT_ELEMENT, PUSH_SET, SpirvBuffer, SpirvImage, SpirvKernel, SpirvProgram, SpirvSampler,
    SpirvTextureSize, SpirvUniformCopy, StageBuffer, UNIFORM_BUFFERS, VERTEX_INDEX,
    link_spirv_compute, link_spirv_general,
};
use targets::{Builtin, Outputs};
pub use variables::StageVariable;
use variables::scalar_of;

use super::{MAX_DEPTH, MAX_NODES, Parser, Result, error, lex, reserve};
use crate::{Expr, Type};

const MAX_NAMES: usize = 256;

/// What the bits of a value mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Float,
    Sint,
    Uint,
    /// One of the floating-point numbers 0 and 1. Only the general front end
    /// tells booleans from other numbers.
    Bool,
    /// The number of a sampler, which is always constant. Its texels are of the
    /// class.
    Sampler(SamplerKind, TexelClass),
    /// The number of a buffer, which is always constant, and the offset of an
    /// atomic counter there.
    Counter,
}
impl Class {
    /// The type of the nodes of such a value.
    fn node(self) -> Type {
        match self {
            Self::Float | Self::Bool => Type::F32,
            Self::Sint | Self::Uint | Self::Sampler(..) | Self::Counter => Type::U32,
        }
    }
    /// Whether it stands for something outside of the shader.
    fn is_opaque(self) -> bool {
        matches!(self, Self::Sampler(..) | Self::Counter)
    }
    fn is_integer(self) -> bool {
        matches!(self, Self::Sint | Self::Uint)
    }
}
impl From<TexelClass> for Class {
    fn from(class: TexelClass) -> Self {
        match class {
            TexelClass::Float => Self::Float,
            TexelClass::Sint => Self::Sint,
            TexelClass::Uint => Self::Uint,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    /// Only the general front end knows it.
    Compute,
}

#[derive(Debug, Clone, Copy)]
enum Fetch {
    Literal(u32),
    Block(usize),
    Flat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    Es(u16),
    Desktop(u16),
    Spirv,
}

impl Language {
    fn modern(self) -> bool {
        matches!(self, Self::Es(300..) | Self::Desktop(130..))
    }
    fn locations(self) -> bool {
        matches!(self, Self::Es(300..) | Self::Desktop(330))
    }
    /// Whether it has the functions that came with GLSL ES 3.10.
    fn es310(self) -> bool {
        matches!(self, Self::Es(310..) | Self::Desktop(400..))
    }
}

/// The nodes of the scalars that a value consists of. There are always as many
/// as a matrix can have. Those of a scalar are all the same.
#[derive(Clone, Debug)]
struct Lanes {
    few: [usize; Self::FEW],
    /// All of them, if a structure or an array has more.
    many: Vec<usize>,
}

impl Lanes {
    const FEW: usize = 16;
    fn all(node: usize) -> Self {
        Self {
            few: [node; Self::FEW],
            many: Vec::new(),
        }
    }
    fn room_for(count: usize) -> Self {
        let many = match count {
            0..=Self::FEW => Vec::new(),
            _ => vec![0; count],
        };
        Self {
            many,
            ..Self::all(0)
        }
    }
}

impl std::ops::Deref for Lanes {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        if self.many.is_empty() {
            &self.few
        } else {
            &self.many
        }
    }
}

impl std::ops::DerefMut for Lanes {
    fn deref_mut(&mut self) -> &mut [usize] {
        if self.many.is_empty() {
            &mut self.few
        } else {
            &mut self.many
        }
    }
}

impl<'l> IntoIterator for &'l Lanes {
    type Item = &'l usize;
    type IntoIter = std::slice::Iter<'l, usize>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Debug)]
struct Value {
    // A raw integer texel can be swizzled or named, but must reach a
    // legal float conversion before any floating-point arithmetic.
    class: Class,
    idx: Lanes,
    len: usize,
    // One column for scalars and vectors. A mat2 and a vec4 both have
    // four scalar nodes, so length alone cannot describe an operand.
    columns: usize,
    struct_id: Option<u16>,
    array: general::Lengths,
}

/// Scalars that one value can have.
const MAX_LANES: usize = 4096;

impl Value {
    /// Stands for an argument that is not there.
    const NONE: Self = Self {
        class: Class::Float,
        idx: Lanes {
            few: [0; Lanes::FEW],
            many: Vec::new(),
        },
        len: 0,
        columns: 1,
        struct_id: None,
        array: general::Lengths::NONE,
    };
    fn boolean(i: usize) -> Self {
        Self {
            class: Class::Bool,
            ..Self::single(i)
        }
    }
    fn floats(len: usize, columns: usize) -> Self {
        Self {
            class: Class::Float,
            idx: Lanes::room_for(len),
            len,
            columns,
            struct_id: None,
            array: general::Lengths::NONE,
        }
    }
    fn single(i: usize) -> Self {
        Self {
            class: Class::Float,
            idx: Lanes::all(i),
            len: 1,
            columns: 1,
            struct_id: None,
            array: general::Lengths::NONE,
        }
    }
    /// A value of the type, without its scalars.
    fn of(ty: general::Ty) -> Self {
        Self {
            class: ty.class,
            struct_id: ty.struct_id,
            array: ty.array,
            ..Self::floats(ty.lanes(), ty.columns)
        }
    }
    fn ty(&self) -> general::Ty {
        general::Ty {
            class: self.class,
            width: self.len / self.array.all().max(1),
            columns: self.columns,
            struct_id: self.struct_id,
            array: self.array,
        }
    }
    /// The part of type `ty` that starts at scalar `first`.
    fn part(&self, first: usize, ty: general::Ty) -> Self {
        let mut part = Self::of(ty);
        part.idx[..part.len].copy_from_slice(&self.idx[first..first + part.len]);
        part
    }
    fn is_array(&self) -> bool {
        !self.array.is_empty()
    }
    fn component(&self, lane: usize) -> usize {
        self.idx[if self.len == 1 { 0 } else { lane }]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Interpolation {
    #[default]
    Implicit,
    Smooth,
    Flat,
}
impl Interpolation {
    fn parse(p: &mut Parser<'_>) -> Self {
        if p.eat("flat") {
            Self::Flat
        } else if p.eat("smooth") {
            Self::Smooth
        } else {
            Self::Implicit
        }
    }
    fn matches(self, other: Self, language: Language) -> bool {
        // ESSL 3.20 §9.2 compares the resulting qualification. Desktop
        // GLSL 3.30 §4.3.9 also requires matching qualifier presence.
        match language {
            Language::Es(_) => (self == Self::Flat) == (other == Self::Flat),
            _ => self == other,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Decl<'a> {
    interpolation: Interpolation,
    name: &'a str,
    width: usize,
    line: usize,
}

#[derive(Clone, Copy, Debug)]
struct Predicate {
    cmp: g31_bifrost::isa::DiscardComparison,
    left: usize,
    right: usize,
}

/// Dimensionality of a declared GLSL sampler uniform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SamplerKind {
    #[default]
    Tex2D,
    Tex2DArray,
    Cube,
    Tex3D,
    Tex2DShadow,
    Tex2DArrayShadow,
    CubeShadow,
    CubeArray,
    CubeArrayShadow,
    /// Several samples for each texel. The driver has them as the layers of an
    /// array.
    Tex2DMS,
    /// The same for each layer: first all samples of the first one.
    Tex2DMSArray,
    /// A row of texels in a buffer.
    Buffer,
}
impl SamplerKind {
    /// Whether a lookup compares a depth with those in the texture.
    pub fn compares(self) -> bool {
        matches!(
            self,
            Self::Tex2DShadow | Self::Tex2DArrayShadow | Self::CubeShadow | Self::CubeArrayShadow
        )
    }
    /// Whether directions lead to the texels.
    pub fn is_cube(self) -> bool {
        matches!(
            self,
            Self::Cube | Self::CubeShadow | Self::CubeArray | Self::CubeArrayShadow
        )
    }
    /// Which of the coordinates is the number of the layer.
    fn layer(self) -> Option<usize> {
        match self {
            Self::Tex2DArray | Self::Tex2DArrayShadow | Self::Tex2DMSArray => Some(2),
            Self::CubeArray | Self::CubeArrayShadow => Some(3),
            _ => None,
        }
    }
    /// Numbers that say where a lookup is, without that depth.
    fn coordinates(self) -> usize {
        match self {
            Self::Buffer => 1,
            Self::Tex2D | Self::Tex2DShadow | Self::Tex2DMS => 2,
            Self::CubeArray | Self::CubeArrayShadow => 4,
            _ => 3,
        }
    }
}

/// Independent opt-ins for pure GLSL fragment arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentAlu {
    pub dual_alu: bool,
    pub fau_pairs: bool,
    pub const_fold: bool,
    pub uniform_alu: bool,
    pub trig_share: bool,
    pub reuse_literals: bool,
    pub port_schedule: bool,
    pub port_constants: bool,
}

/// Independent FP32 optimizations for normalized GLSL texture lookups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleAlu {
    pub reuse: bool,
    pub direct_export: bool,
}

/// Raw [sin, cos] FP32 bits, in low-six-bit phase order, measured on
/// the render device. An absent table keeps all lookups on the GPU.
pub type TrigTable = std::sync::Arc<[[u32; 2]; 64]>;

#[derive(Clone, Debug)]
pub struct Shader<'a> {
    stage: Stage,
    language: Language,
    /// The text comes from SPIR-V, whose stages match in another way.
    translated: bool,
    /// The text of a general shader, and how often it has been compiled.
    source: &'a str,
    attempt: usize,
    /// Scalars that its subscripts choose from, more often in loops.
    choices: usize,
    uniforms: Vec<Decl<'a>>,
    blocks: blocks::Declarations,
    block_nodes: Vec<usize>,
    tables: Vec<Table>,
    integer: integer::Interface<'a>,
    input: Option<Decl<'a>>,
    output: Option<Decl<'a>>,
    extra: Vec<(Decl<'a>, Option<Value>)>,
    outputs: Outputs<'a>,
    nodes: Vec<Expr>,
    lines: Vec<usize>,
    main: Value,
    /// An ordered scalar comparison evaluated before any fragment export.
    discards: Vec<Predicate>,
    staged_discard: bool,
    staged_tint: bool,
    mesh_alu: bool,
    fast_opt: bool,
    uniform_guard_specs: Vec<(UniformGuard, bool)>,
    vs_const_specs: Vec<(u16, bool, u32)>,
    disable_fp16_blend: bool,
    fixed_function_mrt: bool,
    fragment_alu: FragmentAlu,
    sample_alu: SampleAlu,
    alpha_test: Option<AlphaTest>,
    trig: Option<TrigTable>,
    trig_ops: Vec<(usize, usize, bool)>,
    point_size: Option<usize>,
    frag_depth: Option<usize>,
    /// The samples of its pixel that a fragment keeps, if the shader says it.
    sample_mask: Option<usize>,
    sample_point: bool,
    varying: Option<Value>,
    sampler: Option<&'a str>,
    second_sampler: Option<&'a str>,
    lookups: Vec<lookups::Lookup>,
    buffer_sampler: Option<TexelClass>,
    fetch: Option<Fetch>,
    sampled_binding: Option<(u32, u32)>,
    uv: Option<Decl<'a>>,
    color: Option<Decl<'a>>,
    color_varying: Option<Decl<'a>>,
    locations: [Option<u8>; 3],
    attributes: Vec<(Decl<'a>, Option<u8>)>,
    clip: [Option<usize>; 8],
    clip_count: u8,
    general: bool,
    general_attrs: Vec<general::Attribute<'a>>,
    general_varyings_in: Vec<general::Varying<'a>>,
    general_varyings_out: Vec<general::Varying<'a>>,
    exchange: general::Exchange<'a>,
    general_samplers: Vec<general::GeneralSampler<'a>>,
    general_uniforms: Vec<general::GeneralUniform<'a>>,
    /// The shader names a location for some uniform.
    uniform_locations: bool,
    general_ubo_slices: Vec<blocks::Slice>,
    general_loops: Vec<general::GeneralLoop>,
    compute: general::Compute<'a>,
}

impl Shader<'_> {
    /// Select the normalized-target compatibility test for a desktop FS.
    pub fn set_alpha_test(&mut self, test: Option<AlphaTest>) {
        if self.stage == Stage::Fragment && matches!(self.language, Language::Desktop(_)) {
            self.alpha_test = test;
        }
    }
    pub fn set_trig_table(&mut self, table: Option<TrigTable>) {
        if self.stage == Stage::Fragment && self.language != Language::Spirv {
            self.trig = table;
        }
    }
    /// Try sharing vertex expressions across both four-attribute exports.
    pub fn enable_mesh_alu(&mut self) {
        self.mesh_alu = self.stage == Stage::Vertex && self.attributes.len() == 4;
    }

    /// Enable spec-compliant SSA optimization (FMA contraction, constant folding,
    /// fast shared Bifrost trig, unified joint emission, and general 1..8-tuple scheduling).
    pub fn enable_fast_opt(&mut self) {
        if self.language != Language::Spirv {
            self.fast_opt = true;
        }
    }

    /// Pin canonical uniform comparison nodes `(slot, cmp, rhs_bits, rhs_on_left)`
    /// to constant `1.0` (`taken == true`) or `0.0` before re-optimizing in `link_general`.
    pub fn set_uniform_guard_specs(&mut self, specs: Vec<(u8, u8, u32, bool, bool)>) {
        self.uniform_guard_specs = specs
            .into_iter()
            .map(|(slot, cmp, rhs_bits, rhs_on_left, taken)| {
                (
                    UniformGuard {
                        word: 0,
                        slot,
                        cmp,
                        rhs_bits,
                        rhs_on_left,
                        input: emit::GuardInput::Raw,
                    },
                    taken,
                )
            })
            .collect();
    }

    /// Preserve the exact transformed source expression for each comparison.
    pub fn set_guard_outcomes(&mut self, guards: &[UniformGuard], mask: u8) {
        self.uniform_guard_specs = guards
            .iter()
            .take(8)
            .enumerate()
            .map(|(i, &g)| (g, mask & (1 << i) != 0))
            .collect();
    }

    /// Pin scalar integer vertex uniforms `(vs_uniform_idx, unsigned, bits)`
    /// to exact constants before re-optimizing in `link_general`.
    pub fn set_vs_const_specs(&mut self, specs: Vec<(u16, bool, u32)>) {
        self.vs_const_specs = specs;
    }

    /// Opt in to single-tuple FP32 forwarding for pure GLSL fragments.
    pub fn enable_dual_alu(&mut self) {
        self.set_fragment_alu(FragmentAlu {
            dual_alu: true,
            ..self.fragment_alu
        });
    }

    pub fn set_fragment_alu(&mut self, options: FragmentAlu) {
        if self.stage == Stage::Fragment && self.language != Language::Spirv {
            self.fragment_alu = options;
        }
    }

    pub fn set_sample_alu(&mut self, options: SampleAlu) {
        if self.stage == Stage::Fragment && self.language != Language::Spirv {
            self.sample_alu = options;
        }
    }

    /// Disable FP16 fixed-function blend output (required when a draw uses a blend shader).
    pub fn require_fp32_blend(&mut self) {
        self.disable_fp16_blend = true;
        self.fixed_function_mrt = false;
    }

    /// Allow fixed-function MRT exports to preserve unchanged literal lanes in `r0..r3`
    /// across consecutive `BlendTarget` messages (safe whenever no blend shader runs).
    pub fn allow_fixed_function_mrt(&mut self) {
        if self.stage == Stage::Fragment && !self.disable_fp16_blend {
            self.fixed_function_mrt = true;
        }
    }

    /// Compare against the full fragment staging path on the next link.
    pub fn require_staged_discard(&mut self) {
        self.staged_discard = true;
    }
    /// Route texture modulation through general expression staging at link time.
    pub fn require_staged_tint(&mut self) {
        self.staged_tint = true;
    }
    pub fn language(&self) -> Language {
        self.language
    }
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn is_general(&self) -> bool {
        self.general
    }
    pub fn clip_outputs(&self) -> u8 {
        self.clip
            .iter()
            .enumerate()
            .fold(0, |mask, (i, id)| mask | (u8::from(id.is_some()) << i))
    }
}

fn width(s: &str) -> Option<usize> {
    match s {
        "float" => Some(1),
        "vec2" => Some(2),
        "vec3" => Some(3),
        "vec4" => Some(4),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Plain,
    PackedUv,
    WidePosition,
    Compatibility,
    SeparateAttributes,
    FourAttributes,
    Sampled,
    General,
}

/// Conventional vertex and state uniform exposed only by the desktop
/// compatibility frontend. The caller supplies both at draw time.
pub const COMPAT_VERTEX: &str = "gl_Vertex";
pub const COMPAT_MVP: &str = "gl_ModelViewProjectionMatrix";

// Uniform inputs occupy slots 4..60. Fragment inputs 0..4 denote the
// primary interpolant or sampled texel. Keep separate dependency bits for
// the secondary interpolant and hardware point-coordinate system value.
const COLOR_INPUT: u16 = 60;
const POINT_INPUT: u16 = 64;
const PRIMITIVE_INPUT: u16 = 66;
const DRAW_INPUT: u16 = 67;
// One dependency bit for all block loads. The node identity, not a
// truncated shader input number, identifies each logical block word.
const BLOCK_INPUT: u16 = 70;
// These are not extra physical uniform slots. All candidates precede
// their selector node, allowing the ordinary backward liveness pass to
// mark just the lanes which survive swizzles and unused outputs.
const TABLE_INPUT: u16 = 71;
// GL numbers instances from zero within a draw. This is separate from
// SPIR-V InstanceIndex and from the Vulkan draw parameter input slots.
const INSTANCE_INPUT: u16 = 72;
const SIZE_INPUT: u16 = 73;
// Four vertex attributes use disjoint liveness bits, never FAU slots.
const ATTRIBUTE_BASE: u16 = 80;
const ATTRIBUTE_WIDTHS: [usize; 4] = [3, 3, 4, 4];
#[derive(Clone, Debug)]
struct Table {
    output: usize,
    index: usize,
    candidates: Vec<usize>,
}

struct Reader<'a> {
    p: Parser<'a>,
    stage: Stage,
    language: Language,
    /// The source is not from an application, but made of SPIR-V.
    translated: bool,
    default_precision: bool,
    names: Vec<(&'a str, Value)>,
    uniforms: Vec<Decl<'a>>,
    blocks: blocks::Declarations,
    block_nodes: Vec<usize>,
    tables: Vec<Table>,
    integer: integer::Interface<'a>,
    input: Option<Decl<'a>>,
    output: Option<Decl<'a>>,
    extra: Vec<(Decl<'a>, Option<Value>)>,
    outputs: Outputs<'a>,
    uniform_words: usize,
    profile: Profile,
    compat_fragment: bool,
    sampler: Option<&'a str>,
    second_sampler: Option<&'a str>,
    lookups: Vec<lookups::Lookup>,
    buffer_sampler: Option<TexelClass>,
    sampler_precisions: [bool; 3],
    sizes: size::Sizes<'a>,
    fetch: Option<Fetch>,
    sampled: bool,
    sample_point: bool,
    uv: Option<Decl<'a>>,
    color: Option<Decl<'a>>,
    color_varying: Option<Decl<'a>>,
    locations: [Option<u8>; 3],
    attributes: Vec<(Decl<'a>, Option<u8>)>,
    trig_ops: Vec<(usize, usize, bool)>,
    general_attrs: Vec<general::Attribute<'a>>,
    general_varyings_in: Vec<general::Varying<'a>>,
    general_varyings_out: Vec<general::Varying<'a>>,
    exchange: general::Exchange<'a>,
    /// Variables of outputs, and the nodes of those without a value.
    general_outputs: Vec<general::OutputVariable>,
    undefined: [usize; 2],
    discards: Vec<Predicate>,
    general_samplers: Vec<general::GeneralSampler<'a>>,
    general_uniforms: Vec<general::GeneralUniform<'a>>,
    uniform_locations: bool,
    /// Location and texture unit of the next uniform, if the shader names them.
    next_uniform: [Option<u32>; 2],
    general_ubo_slices: Vec<blocks::Slice>,
    general_loops: Vec<general::GeneralLoop>,
    compute: general::Compute<'a>,
    helpers: Vec<general::HelperFunc<'a>>,
    structs: Vec<general::StructDef<'a>>,
    local_arrays: Vec<general::LocalArray<'a>>,
    general_locals: Vec<bool>,
    /// What the function has to return that is being read.
    returns: Option<general::Ty>,
    cf: general::CtrlFlow,
    path_conds: Vec<(usize, bool)>,
    /// Ranges of the counters of loops that are being parsed, by node.
    loop_tmp_bounds: Vec<(usize, i64, i64)>,
    /// How many real loops the parser is in.
    real_loops: usize,
    tried_loops: Vec<general::Tried>,
    /// Tokens that trials of loops have read.
    loop_effort: usize,
    /// Variables and arrays that all functions see.
    globals: general::Scope,
    /// Variables with so many scalars or more are in memory.
    private_from: usize,
    /// Scalars that subscripts have chosen from.
    choices: usize,
    privates: Vec<general::Private<'a>>,
    /// The first byte behind them.
    private_top: u32,
    extensions: Extensions,
}

impl<'a> Reader<'a> {
    fn has_texture_buffers(&self) -> bool {
        matches!(
            self.language,
            Language::Es(320) | Language::Desktop(140..) | Language::Spirv
        ) || self.extensions.has(Feature::TextureBuffers)
    }

    /// Whether `layout(blend_support_...) out;` is allowed.
    fn has_blend_equations(&self) -> bool {
        self.stage == Stage::Fragment
            && (self.language == Language::Es(320) || self.extensions.has(Feature::BlendEquations))
    }

    fn blend_declaration(&mut self) -> Result<()> {
        if !self.has_blend_equations() {
            return Err(error(
                self.p.current().line,
                "advanced blending needs GLSL ES 3.20 or its extension",
            ));
        }
        while self.p.eat("layout") {
            self.p.expect("(")?;
            loop {
                let qualifier = self.p.take()?;
                self.outputs.advanced.add(qualifier.text, qualifier.line)?;
                if !self.p.eat(",") {
                    break;
                }
            }
            self.p.expect(")")?;
        }
        self.p.expect("out")?;
        self.p.expect(";")
    }

    fn layout(&mut self) -> Result<(Option<u32>, u8)> {
        if !self.p.eat("layout") {
            return Ok((None, 0));
        }
        self.p.expect("(")?;
        let mut location = None;
        let mut index = None;
        let mut noncoherent = false;
        loop {
            let token = self.p.take()?;
            if token.text == "noncoherent"
                && self.stage == Stage::Fragment
                && matches!(self.language, Language::Es(300..))
            {
                noncoherent = true;
                if !self.p.eat(",") {
                    break;
                }
                continue;
            }
            let slot = match token.text {
                "location" => &mut location,
                "index"
                    if self.stage == Stage::Fragment
                        && (self.language == Language::Desktop(330)
                            || (matches!(self.language, Language::Es(300..))
                                && self.extensions.has(Feature::SecondColor))) =>
                {
                    &mut index
                }
                _ => return Err(error(token.line, "unsupported layout qualifier")),
            };
            self.p.expect("=")?;
            if slot.replace(self.p.decimal()?).is_some() {
                return Err(error(token.line, "repeated layout qualifier"));
            }
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        if (location.is_none() && !noncoherent) || index.is_some_and(|i| i > 1) {
            return Err(error(
                self.p.current().line,
                "fragment index requires a location and index 0 or 1",
            ));
        }
        Ok((location, index.unwrap_or(0) as u8))
    }

    fn declaration(&mut self, location: Option<u32>, index: u8) -> Result<()> {
        let mut interpolation = Interpolation::parse(&mut self.p);
        let storage = self.p.take()?;
        if matches!(self.language, Language::Es(310..)) && interpolation == Interpolation::Implicit
        {
            interpolation = Interpolation::parse(&mut self.p);
        }
        let line = storage.line;
        let modern = self.language.modern();
        let vertex = self.stage == Stage::Vertex;
        let compatibility = self.profile == Profile::Compatibility || self.compat_fragment;
        let (input, output) = match storage.text {
            "attribute" if vertex && (!modern || compatibility) => (true, false),
            "varying" if !modern || compatibility => (!vertex, vertex),
            "in" if modern => (true, false),
            "out" if modern => (false, true),
            "uniform" => (false, false),
            _ => return Err(error(line, "invalid storage qualifier for this language")),
        };
        if interpolation != Interpolation::Implicit
            && !(modern && matches!((vertex, storage.text), (true, "out") | (false, "in")))
        {
            return Err(error(
                line,
                "interpolation qualifier requires a vertex out or fragment in",
            ));
        }
        if self.integer_declaration(storage.text, interpolation, location, line)? {
            return Ok(());
        }
        let separate = self.profile == Profile::SeparateAttributes;
        let uv = self.profile == Profile::PackedUv
            && input
            && (location == Some(1) || (location.is_none() && self.input.is_some()));
        if let Some(slot) = location
            && (!self.language.locations()
                || !(vertex && input || !vertex && output)
                || slot >= 16
                || (vertex
                    && slot != 0
                    && !uv
                    && !separate
                    && self.profile != Profile::FourAttributes
                    && self.profile != Profile::WidePosition))
        {
            return Err(error(line, "unsupported shader location"));
        }
        let mut decl = self.typed_name()?;
        decl.interpolation = interpolation;
        self.p.expect(";")?;
        if input || output {
            self.blocks.global(decl.name, line)?;
        } else {
            self.blocks.default_uniform(decl.name, line)?;
        }
        if (input || output) && decl.width == 16 {
            return Err(error(line, "matrix stage interfaces are unsupported"));
        }
        if !vertex && output {
            return self.outputs.declare(decl, location, index);
        }
        if self.profile == Profile::Sampled {
            match (input, output, decl.width) {
                (true, false, 2) if self.input.is_none() => {
                    self.input = Some(decl);
                    self.leaf(decl, usize::from(lookups::UV))?;
                }
                (true, false, 4) if self.color_varying.is_none() => {
                    self.color_varying = Some(decl);
                    self.leaf(decl, usize::from(COLOR_INPUT))?;
                }
                (false, false, 0) if self.sampler.is_none() => self.sampler = Some(decl.name),
                (false, false, 0)
                    if self.second_sampler.is_none() && self.buffer_sampler.is_none() =>
                {
                    self.second_sampler = Some(decl.name);
                }
                (false, false, 1..=4) => {
                    self.uniform(decl)?;
                }
                _ => return Err(error(line, "unsupported sampled interface")),
            }
            return Ok(());
        }
        if self.profile == Profile::FourAttributes && input {
            let k = self.attributes.len();
            if ATTRIBUTE_WIDTHS.get(k) != Some(&decl.width) {
                return Err(error(line, "unsupported four-attribute layout"));
            }
            if k == 0 {
                self.input = Some(decl);
            }
            let loc = location.map(|x| x as u8);
            if loc.is_some() && self.attributes.iter().any(|(_, old)| *old == loc) {
                return Err(error(line, "overlapping vertex locations"));
            }
            self.attributes
                .try_reserve(1)
                .map_err(|_| error(line, "out of memory"))?;
            self.attributes.push((decl, loc));
            self.leaf(decl, usize::from(ATTRIBUTE_BASE) + 4 * k)?;
        } else if !vertex && input && self.profile == Profile::Plain && self.input.is_some() {
            let first = self.input.unwrap();
            if !self.extra.is_empty()
                || !matches!((first.width, decl.width), (3, 1) | (1, 3))
                || first.interpolation == Interpolation::Flat
                || decl.interpolation == Interpolation::Flat
            {
                return Err(error(line, "unsupported packed interpolants"));
            }
            self.extra
                .try_reserve(1)
                .map_err(|_| error(line, "out of memory"))?;
            self.extra.push((decl, None));
            self.leaf(decl, first.width)?;
        } else if separate && input {
            // Logical roles are determined by type and validated by the
            // output assignments. GL locations never select GPU indices.
            let (slot, dest) = match decl.width {
                3 => (0, &mut self.input),
                2 => (1, &mut self.uv),
                4 => (2, &mut self.color),
                _ => return Err(error(line, "unsupported vertex input type")),
            };
            if dest.replace(decl).is_some() {
                return Err(error(line, "duplicate vertex input type"));
            }
            self.locations[slot] = location.map(|n| n as u8);
            if slot == 0 {
                self.leaf(decl, 0)?;
            }
        } else if separate && output {
            let dest = match decl.width {
                2 => &mut self.output,
                4 => &mut self.color_varying,
                _ => return Err(error(line, "expected UV or color varying")),
            };
            if dest.replace(decl).is_some() {
                return Err(error(line, "duplicate varying type"));
            }
        } else if input {
            if vertex {
                self.locations[usize::from(uv)] = location.map(|n| n as u8);
            }
            let dest = if uv { &mut self.uv } else { &mut self.input };
            let valid_position = match self.profile {
                Profile::WidePosition => matches!(decl.width, 3 | 4),
                Profile::Compatibility => matches!(decl.width, 2..=4),
                _ => decl.width == 2,
            };
            if (vertex && !valid_position) || dest.replace(decl).is_some() {
                return Err(error(line, "unexpected input type or duplicate input"));
            }
            self.leaf(decl, if uv { 2 } else { 0 })?;
        } else if output {
            if self.output.is_none() {
                self.output = Some(decl);
            } else {
                if self.extra.len() >= 15 {
                    return Err(error(line, "too many vertex outputs"));
                }
                self.extra
                    .try_reserve(1)
                    .map_err(|_| error(line, "out of memory"))?;
                self.extra.push((decl, None));
            }
        } else {
            self.uniform(decl)?;
        }
        Ok(())
    }

    fn uniform(&mut self, d: Decl<'a>) -> Result<Value> {
        if self.uniform_words + d.width > 56 {
            return Err(error(d.line, "uniform word limit"));
        }
        let value = self.leaf(d, self.uniform_words + 4)?;
        self.uniforms.push(d);
        self.uniform_words += d.width;
        Ok(value)
    }

    fn lookup(&self, name: &str) -> Option<Value> {
        self.names
            .iter()
            .rev()
            .find_map(|(s, v)| (name == *s).then(|| v.clone()))
    }

    fn define(&mut self, d: Decl<'a>, value: Value) -> Result<()> {
        if self.names.len() >= self.general_locals.len().max(MAX_NAMES) {
            return Err(error(d.line, "too many declarations"));
        }
        self.names.push((d.name, value));
        Ok(())
    }

    fn leaf(&mut self, d: Decl<'a>, first: usize) -> Result<Value> {
        let mut v = Value::floats(d.width, if d.width == 16 { 4 } else { 1 });
        for lane in 0..v.len {
            v.idx[lane] = self
                .p
                .push(Expr::Input(Type::F32, (first + lane) as u16), d.line)?;
        }
        self.define(d, v.clone())?;
        Ok(v)
    }

    fn typed_name(&mut self) -> Result<Decl<'a>> {
        let line = self.p.current().line;
        let precision = self.p.eat("highp")
            || ((self.profile != Profile::Plain || self.stage == Stage::Fragment)
                && (self.p.eat("mediump") || self.p.eat("lowp")));
        if precision && matches!(self.language, Language::Desktop(110 | 120)) {
            return Err(error(line, "precision not supported in this version"));
        }
        let ty = self.p.take()?;
        let width = if self.profile == Profile::Sampled && ty.text == "sampler2D" {
            0
        } else if self.profile == Profile::Sampled
            && let Some(class) = buffer::sampler_type(ty.text)
            && matches!(self.language, Language::Desktop(140..) | Language::Es(320))
        {
            if !precision
                && matches!(self.language, Language::Es(_))
                && !self.sampler_precisions[class as usize]
            {
                return Err(error(line, "buffer sampler requires a precision qualifier"));
            }
            self.buffer_sampler = Some(class);
            0
        } else if !precision && !self.default_precision {
            return Err(error(line, "expected explicit floating-point precision"));
        } else if ty.text == "mat4" {
            16
        } else {
            width(ty.text).ok_or(error(line, "expected float, vector or mat4"))?
        };
        let name = self.language.identifier(&mut self.p)?;
        if self.names.len() + self.sizes.names.len() >= MAX_NAMES || self.declares(name) {
            return Err(error(line, "duplicate or excessive declarations"));
        }
        Ok(Decl {
            name,
            width,
            line,
            interpolation: Interpolation::Implicit,
        })
    }

    fn declares(&self, name: &str) -> bool {
        self.sizes.names.contains(&name)
            || self.names.iter().any(|(s, _)| *s == name)
            || [
                self.input,
                self.output,
                self.uv,
                self.color,
                self.color_varying,
            ]
            .into_iter()
            .flatten()
            .any(|d| d.name == name)
            || self.extra.iter().any(|(d, _)| d.name == name)
            || self.outputs.entries.iter().any(|d| d.name == Some(name))
            || self.sampler == Some(name)
            || self.second_sampler == Some(name)
            || self.integer.declares(name)
            || name == "texelFetch"
            || (self.profile == Profile::Compatibility && name == "ftransform")
            || (self.profile == Profile::Sampled && matches!(name, "texture" | "texture2D"))
    }

    fn buffer_fetch(&mut self, line: usize) -> Result<Value> {
        if self.buffer_sampler.is_none() || self.sampled {
            return Err(error(line, "expected one samplerBuffer fetch"));
        }
        self.p.expect("(")?;
        if Some(self.language.identifier(&mut self.p)?) != self.sampler {
            return Err(error(line, "unknown buffer sampler"));
        }
        self.p.expect(",")?;
        let root = self.p.current();
        self.fetch = Some(if self.integer.varying == Some(root.text) {
            self.p.take()?;
            Fetch::Flat
        } else if self.lookup(root.text).is_none()
            && let Some(index) = self.blocks.operand(&mut self.p)?
        {
            if index.shape.scalar != blocks::Scalar::Int || index.slots.len() != 1 {
                return Err(error(line, "expected a signed integer texel index"));
            }
            Fetch::Block(self.block_node(index.slots[0], line)?)
        } else {
            let neg = self.p.eat("-");
            let n = self.p.decimal()?;
            if n > i32::MAX as u32 + u32::from(neg) {
                return Err(error(line, "texel index out of range"));
            }
            Fetch::Literal(if neg { n.wrapping_neg() } else { n })
        });
        self.p.expect(")")?;
        self.texel(line)
    }

    fn texel(&mut self, line: usize) -> Result<Value> {
        self.sampled = true;
        let mut value = Value::floats(4, 1);
        value.class = self.buffer_sampler.map_or(Class::Float, Class::from);
        let ty = value.class.node();
        for (i, node) in value.idx[..4].iter_mut().enumerate() {
            *node = self.p.push(Expr::Input(ty, i as u16), line)?;
        }
        Ok(value)
    }

    // Create the state uniform once at first use, after all explicit
    // uniforms. Its linked word offset follows ordinary liveness rules.
    fn compat_matrix(&mut self, line: usize) -> Result<Value> {
        if let Some(value) = self.lookup(COMPAT_MVP) {
            return Ok(value);
        }
        self.uniform(Decl {
            interpolation: Interpolation::Implicit,
            name: COMPAT_MVP,
            width: 16,
            line,
        })
    }

    fn expr(&mut self, minimum: u8, depth: usize) -> Result<Value> {
        if self.profile == Profile::General {
            return self.general_expr(minimum, depth);
        }
        if depth >= MAX_DEPTH {
            return Err(error(self.p.current().line, "expression nesting limit"));
        }
        let t = self.p.current();
        let mut lhs = if self.blocks.has_blocks()
            && self.lookup(t.text).is_none()
            && let Some((selection, index)) = self.blocks.read(&mut self.p, &|root| {
                !self.names.iter().any(|(s, _)| *s == root)
            })? {
            self.block_value(selection, index, t.line)?
        } else if math::builtin(t.text)
            && self
                .p
                .tokens
                .get(self.p.at + 1)
                .is_some_and(|t| t.text == "(")
        {
            // Parse nested calls without retaining a primary expression
            // frame per argument at the expression depth limit.
            self.p.take()?;
            self.math_call(t.text, depth, t.line)?
        } else if t.text == "(" {
            self.p.take()?;
            let v = self.expr(0, depth + 1)?;
            self.p.expect(")")?;
            v
        } else if t.text == "-" {
            self.p.take()?;
            if self.integer_texels() && self.p.eat("2147483648") {
                let mut literal = Value::single(
                    self.p
                        .push(Expr::Literal(Type::U32, i32::MIN as u32), t.line)?,
                );
                literal.class = Class::Sint;
                literal
            } else {
                let v = self.expr(7, depth + 1)?;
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
            }
        } else {
            self.primary(depth)?
        };
        while self.p.eat(".") {
            let sw = self.p.take()?;
            let alphabet = ["xyzw", "rgba", "stpq"]
                .into_iter()
                .find(|set| sw.text.chars().all(|c| set.contains(c)));
            let alphabet = alphabet.ok_or(error(sw.line, "invalid swizzle"))?;
            if sw.text.len() > 4 || lhs.len == 1 || lhs.columns != 1 {
                return Err(error(sw.line, "invalid swizzle size"));
            }
            let before = lhs.clone();
            lhs.len = sw.text.len();
            for (i, c) in sw.text.chars().enumerate() {
                let lane = alphabet.find(c).unwrap();
                if lane >= before.len {
                    return Err(error(sw.line, "swizzle out of range"));
                }
                lhs.idx[i] = before.idx[lane];
            }
        }
        loop {
            let op = self.p.current();
            let precedence = match op.text {
                "|" => 1,
                "^" => 2,
                "&" => 3,
                "<<" | ">>" => 4,
                "+" | "-" => 5,
                "*" | "/" => 6,
                _ => break,
            };
            if precedence < minimum {
                break;
            }
            self.p.take()?;
            let mut rhs = self.expr(precedence + 1, depth + 1)?;
            if lhs.class != Class::Float && rhs.class != Class::Float {
                lhs = self.integer_binary(op.text, lhs, rhs, op.line)?;
                continue;
            }
            if precedence < 5 {
                return Err(error(op.line, "bitwise operators require integer input"));
            }
            lhs = self.float_operand(lhs, op.line)?;
            rhs = self.float_operand(rhs, op.line)?;
            if op.text == "*"
                && (lhs.columns > 1 || rhs.columns > 1)
                && lhs.len != 1
                && rhs.len != 1
            {
                lhs = self.multiply(lhs, rhs, op.line)?;
                continue;
            }
            if lhs.len != 1 && rhs.len != 1 && (lhs.len, lhs.columns) != (rhs.len, rhs.columns) {
                return Err(error(op.line, "incompatible vector widths"));
            }
            let left = lhs.clone();
            lhs.len = left.len.max(rhs.len);
            lhs.columns = left.columns.max(rhs.columns);
            for i in 0..lhs.len {
                let (a, b) = (left.component(i), rhs.component(i));
                let n = match op.text {
                    "+" => Expr::FAdd(a, b),
                    "-" => Expr::FSub(a, b),
                    "/" => Expr::FMul(a, self.p.push(Expr::Reciprocal(b), op.line)?),
                    _ => Expr::FMul(a, b),
                };
                lhs.idx[i] = self.p.push(n, op.line)?;
            }
        }
        Ok(lhs)
    }

    fn block_node(&mut self, slot: usize, line: usize) -> Result<usize> {
        if slot == self.block_nodes.len() {
            let id = self.p.push(Expr::Input(Type::F32, BLOCK_INPUT), line)?;
            self.block_nodes.push(id);
        }
        self.block_nodes
            .get(slot)
            .copied()
            .ok_or(error(line, "invalid block input"))
    }

    fn block_value(
        &mut self,
        selection: blocks::Selection,
        index: Option<usize>,
        line: usize,
    ) -> Result<Value> {
        if selection.shape.scalar != blocks::Scalar::Float {
            return Err(error(
                line,
                "uniform block reads require floating-point values",
            ));
        }
        let mut value = Value::floats(
            usize::from(selection.shape.rows) * usize::from(selection.shape.columns),
            usize::from(selection.shape.columns),
        );
        if let Some(slot) = index {
            let index = self.block_node(slot, line)?;
            let mut ids = selection.slots;
            for id in &mut ids {
                *id = self.block_node(*id, line)?;
            }
            for lane in 0..value.len {
                let output = self.p.push(Expr::Input(Type::F32, TABLE_INPUT), line)?;
                let mut candidates = reserve(ids.len() / value.len)
                    .map_err(|_| error(line, "uniform table allocation failed"))?;
                candidates.extend(ids[lane..].iter().step_by(value.len).copied());
                self.tables.push(Table {
                    output,
                    index,
                    candidates,
                });
                value.idx[lane] = output;
            }
        } else {
            for (dest, slot) in value.idx.iter_mut().zip(selection.slots) {
                *dest = self.block_node(slot, line)?;
            }
        }
        Ok(value)
    }

    #[inline(never)]
    fn primary(&mut self, depth: usize) -> Result<Value> {
        let t = self.p.take()?;
        Ok(match t.text {
            "gl_PointCoord"
                if self.stage == Stage::Fragment && self.language != Language::Desktop(110) =>
            {
                match self.lookup(t.text) {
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
                }
            }
            COMPAT_MVP if self.profile == Profile::Compatibility => self.compat_matrix(t.line)?,
            "ftransform" if self.profile == Profile::Compatibility => {
                self.p.expect("(")?;
                self.p.expect(")")?;
                let vertex = self
                    .lookup(COMPAT_VERTEX)
                    .ok_or(error(t.line, "ftransform requires the conventional vertex"))?;
                let matrix = self.compat_matrix(t.line)?;
                self.multiply(matrix, vertex, t.line)?
            }
            "texelFetch" if self.profile == Profile::Sampled => self.buffer_fetch(t.line)?,
            "texture" | "texture2D" if self.profile == Profile::Sampled => {
                self.sample(t.line, t.text == "texture", depth)?
            }
            ty if width(ty).is_some() => {
                self.constructor(width(ty).unwrap(), depth, t.line, Class::Float)?
            }
            ty if self.integer_texels() && buffer::integer_type(ty).is_some() => {
                let (class, n) = buffer::integer_type(ty).unwrap();
                self.constructor(n, depth, t.line, class)?
            }
            s if self.integer_texels() && s.as_bytes()[0].is_ascii_digit() && !s.contains('.') => {
                self.integer_literal(s, t.line)?
            }
            "fma" if self.language == Language::Es(320) => {
                self.p.expect("(")?;
                let x = self.expr(0, depth + 1)?;
                self.p.expect(",")?;
                let y = self.expr(0, depth + 1)?;
                self.p.expect(",")?;
                let z = self.expr(0, depth + 1)?;
                self.p.expect(")")?;
                if [x.clone(), y.clone(), z.clone()]
                    .iter()
                    .any(|v| v.class != Class::Float)
                    || x.columns != 1
                    || y.columns != 1
                    || z.columns != 1
                    || x.len != y.len
                    || y.len != z.len
                {
                    return Err(error(t.line, "fma argument widths differ"));
                }
                let mut result = x.clone();
                for i in 0..x.len {
                    result.idx[i] = self
                        .p
                        .push(Expr::Fma(x.idx[i], y.idx[i], z.idx[i]), t.line)?;
                }
                result
            }
            s if s.contains('.') && s != "." => {
                let value: f32 = s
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
            name => self.lookup(name).ok_or(error(
                t.line,
                "undeclared variable or unsupported expression",
            ))?,
        })
    }

    /// A vector on the left is a row vector, on the right a column.
    /// Emit individual products and sums with no implicit contraction.
    fn multiply(&mut self, lhs: Value, rhs: Value, line: usize) -> Result<Value> {
        let rows = if lhs.columns > 1 {
            lhs.len / lhs.columns
        } else {
            1
        };
        let columns = rhs.columns;
        let inner = lhs.len / rows;
        if inner != rhs.len / columns {
            return Err(error(line, "incompatible matrix dimensions"));
        }
        let mut result = Value::floats(rows * columns, if rows == 1 { 1 } else { columns });
        for col in 0..columns {
            for row in 0..rows {
                let mut sum = None;
                for k in 0..inner {
                    let a = lhs.idx[rows * k + row];
                    let b = rhs.idx[col * inner + k];
                    let term = self.p.push(Expr::FMul(a, b), line)?;
                    sum = Some(if let Some(acc) = sum {
                        self.p.push(Expr::FAdd(acc, term), line)?
                    } else {
                        term
                    });
                }
                result.idx[col * rows + row] = sum.unwrap();
            }
        }
        Ok(result)
    }

    fn constructor(&mut self, n: usize, depth: usize, line: usize, class: Class) -> Result<Value> {
        self.p.expect("(")?;
        if class == Class::Float
            && n == 1
            && let Some(size) = self.size_cast(line)?
        {
            return Ok(size);
        }
        if self.profile != Profile::General
            && class == Class::Float
            && n == 1
            && self.p.eat("gl_InstanceID")
        {
            if self.stage != Stage::Vertex
                || !matches!(
                    self.language,
                    Language::Desktop(140..) | Language::Es(300..)
                )
            {
                return Err(error(
                    line,
                    "gl_InstanceID requires a GLSL 140 or ES 300 vertex shader",
                ));
            }
            self.p.expect(")")?;
            return Ok(Value::single(
                self.p.push(Expr::Input(Type::F32, INSTANCE_INPUT), line)?,
            ));
        }
        // Without a geometry stage one submitted primitive has a single
        // ID. Accept only the explicit conversion to this IR's float type,
        // leaving unsupported integer expressions to normal diagnostics.
        if class == Class::Float && n == 1 && self.p.eat("gl_PrimitiveID") {
            if self.stage != Stage::Fragment
                || !matches!(self.language, Language::Desktop(330) | Language::Es(320))
            {
                return Err(error(
                    line,
                    "gl_PrimitiveID requires GLSL 330 or ES 320 fragment input",
                ));
            }
            self.p.expect(")")?;
            return Ok(Value::single(
                self.p.push(Expr::Input(Type::F32, PRIMITIVE_INPUT), line)?,
            ));
        }
        let mut v = Value::floats(0, 1);
        v.class = class;
        loop {
            if v.len == n {
                return Err(error(line, "extra constructor argument"));
            }
            let arg = self.expr(0, depth + 1)?;
            let arg = if class == Class::Float {
                self.cast_float(arg, line)?
            } else if arg.class == Class::Float {
                if self.profile == Profile::General {
                    let signed = class == Class::Sint;
                    let mut conv = arg;
                    conv.class = class;
                    for lane in &mut conv.idx[..conv.len] {
                        if let Expr::Literal(Type::F32, bits) = self.p.nodes[*lane] {
                            let f = f32::from_bits(bits);
                            let w = if signed { f as i32 as u32 } else { f as u32 };
                            *lane = self.p.push(Expr::Literal(Type::U32, w), line)?;
                        } else {
                            *lane = self.p.push(
                                Expr::FloatToInt {
                                    input: *lane,
                                    signed,
                                },
                                line,
                            )?;
                        }
                    }
                    conv
                } else {
                    return Err(error(line, "float to integer constructor unsupported"));
                }
            } else {
                // Integer constructors retain the low 32 bits of each component.
                arg
            };
            if arg.columns != 1 {
                return Err(error(line, "matrix conversion unsupported"));
            }
            let count = arg.len.min(n - v.len);
            v.idx[v.len..v.len + count].copy_from_slice(&arg.idx[..count]);
            v.len += count;
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        if v.len == 1 {
            v.idx = Lanes::all(v.idx[0]);
            v.len = n;
        }
        if v.len != n {
            return Err(error(line, "not enough constructor components"));
        }
        Ok(v)
    }

    fn parse(mut self) -> Result<Shader<'a>> {
        let separate = self.profile == Profile::SeparateAttributes;
        let clip_supported = !separate
            && self.stage == Stage::Vertex
            && matches!(self.language, Language::Desktop(130..));
        let mut bound = None;
        let mut clip = [None; 8];
        while self.p.current().text != "void" {
            let ahead = &self.p.tokens[self.p.at..];
            if matches!(ahead,[layout,open,first,..] if layout.text=="layout" && open.text=="(" && first.text.starts_with("blend_support_"))
            {
                self.blend_declaration()?;
                continue;
            }
            if clip_supported
                && ahead.len() >= 3
                && ahead[0].text == "out"
                && ahead[1].text == "float"
                && ahead[2].text == "gl_ClipDistance"
            {
                let line = ahead[0].line;
                for t in ["out", "float", "gl_ClipDistance", "["] {
                    self.p.expect(t)?;
                }
                let n = self.p.decimal()?;
                if !(1..=8).contains(&n) || bound.replace(n).is_some() {
                    return Err(error(line, "invalid clip distance array"));
                }
                self.p.expect("]")?;
                self.p.expect(";")?;
                continue;
            }
            if self.p.current().text == "precision" {
                if matches!(self.language, Language::Desktop(110 | 120)) {
                    return Err(error(self.p.current().line, "precision not supported"));
                }
                if let [_, precision, ty, end, ..] = ahead
                    && let Some(class) = buffer::sampler_type(ty.text)
                {
                    if !matches!(self.language, Language::Desktop(140..) | Language::Es(320))
                        || !matches!(precision.text, "lowp" | "mediump" | "highp")
                        || end.text != ";"
                    {
                        return Err(error(ty.line, "invalid default sampler precision"));
                    }
                    self.sampler_precisions[class as usize] = true;
                    self.p.at += 4;
                    continue;
                }
                self.default_precision |= ahead.get(2).is_some_and(|t| t.text == "float");
            }
            if self.blocks.declaration(&mut self.p)? {
                continue;
            }
            let (location, index) = self.layout()?;
            self.declaration(location, index)?;
        }
        if self.stage == Stage::Fragment && matches!(self.language, Language::Es(_)) {
            self.outputs
                .validate_es(self.extensions.has(Feature::SecondColor))?;
        }
        if self.profile == Profile::Compatibility && self.input.is_none() {
            // Conventional input aliases hardware position index zero.
            // Do not expose it in the explicit-position subset.
            let vertex = Decl {
                interpolation: Interpolation::Implicit,
                name: COMPAT_VERTEX,
                width: 4,
                line: self.p.current().line,
            };
            self.input = Some(vertex);
            self.leaf(vertex, 0)?;
        }
        if separate
            && (self.input.is_none()
                || self.uv.is_none()
                || self.color.is_none()
                || self.output.is_none()
                || self.color_varying.is_none())
        {
            return Err(error(
                self.p.current().line,
                "expected position, UV and color with both varying outputs",
            ));
        }
        self.p.expect("void")?;
        self.p.expect("main")?;
        self.p.expect("(")?;
        self.p.eat("void");
        self.p.expect(")")?;
        self.p.expect("{")?;
        let mut main = None;
        let mut point_size = None;
        let mut varying = None;
        let mut discards = Vec::new();
        let mut forwarded = [false; 2];
        // Only explicitly declared, initialized locals can be reassigned.
        // Builtins and shader inputs share names[] but remain read-only.
        let mut locals = [false; MAX_NAMES];
        let mut iterations = 64u32;
        while !self.p.eat("}") {
            let t = self.p.current();
            if self.p.eat("for") {
                self.unroll(&mut locals, &mut iterations, t.line)?;
                continue;
            }
            if matches!(t.text, "if" | "discard") {
                self.discard_statement(&mut discards)?;
                continue;
            }
            if self.texel_local()? || self.size_local()? {
                self.p.expect(";")?;
                continue;
            }
            if self.fragment_local(false)? {
                locals[self.names.len() - 1] = true;
                self.p.expect(";")?;
                continue;
            }
            if self.assign_local(&locals)? {
                self.p.expect(";")?;
                continue;
            }
            if self.stage == Stage::Vertex && self.integer.varying == Some(t.text) {
                self.assign_integer(t.line)?;
            } else if t.text == "gl_ClipDistance" {
                if !clip_supported {
                    return Err(error(
                        t.line,
                        "clip distance not supported for this language or stage",
                    ));
                }
                self.p.take()?;
                self.p.expect("[")?;
                let index = self.p.decimal()?;
                if index >= bound.unwrap_or(8) {
                    return Err(error(t.line, "clip distance index out of range"));
                }
                self.p.expect("]")?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                if value.len != 1 || clip[index as usize].replace(value.idx[0]).is_some() {
                    return Err(error(
                        t.line,
                        "expected one scalar assignment to clip distance",
                    ));
                }
            } else if separate
                && [self.output, self.color_varying]
                    .into_iter()
                    .flatten()
                    .any(|d| d.name == t.text)
            {
                // A separate attribute is available only while its own
                // varying is exported. Reject any cross-input expression.
                let index = usize::from(self.color_varying.is_some_and(|d| d.name == t.text));
                let input = [self.uv, self.color][index];
                self.p.take()?;
                self.p.expect("=")?;
                if forwarded[index]
                    || Some(self.language.identifier(&mut self.p)?) != input.map(|d| d.name)
                {
                    return Err(error(t.line, "expected matching varying passthrough"));
                }
                forwarded[index] = true;
            } else if matches!(t.text, "highp" | "mediump" | "lowp" | "mat4")
                || width(t.text).is_some()
            {
                let d = self.typed_name()?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                if d.width == 0 || value.len != d.width || value.columns > 1 && d.width != 16 {
                    return Err(error(t.line, "local variable type mismatch"));
                }
                let value = self.float_operand(value, t.line)?;
                self.define(d, value)?;
                locals[self.names.len() - 1] = true;
            } else if self.stage == Stage::Fragment {
                let target = self.p.take()?;
                let builtin = match target.text {
                    "gl_FragColor" if !self.language.modern() || self.compat_fragment => {
                        Some((Builtin::Color, 0))
                    }
                    "gl_FragData" if self.compat_fragment => {
                        self.p.expect("[")?;
                        let index = self.p.decimal()?;
                        self.p.expect("]")?;
                        Some((Builtin::Data, index))
                    }
                    _ => None,
                };
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                let value = self.float_operand(value, target.line)?;
                if let Some((kind, index)) = builtin {
                    self.outputs
                        .assign_builtin(kind, index, value, target.line)?;
                } else {
                    self.outputs.assign(target.text, value, target.line)?;
                }
            } else {
                let target = self.p.take()?;
                self.p.expect("=")?;
                let value = self.expr(0, 0)?;
                let (slot, expected) = if target.text == "gl_Position" {
                    (&mut main, 4)
                } else if target.text == "gl_PointSize" {
                    (&mut point_size, 1)
                } else if let Some(d) = self.output.filter(|d| d.name == target.text) {
                    (&mut varying, d.width)
                } else if let Some((d, v)) =
                    self.extra.iter_mut().find(|(d, _)| d.name == target.text)
                {
                    (v, d.width)
                } else {
                    return Err(error(t.line, "assignment to undeclared shader output"));
                };
                if value.columns != 1
                    || value.len != expected
                    || slot.replace(value.clone()).is_some()
                {
                    return Err(error(t.line, "invalid or repeated output assignment"));
                }
                if target.text == "gl_PointSize" {
                    self.define(
                        Decl {
                            interpolation: Interpolation::Implicit,
                            name: target.text,
                            width: 1,
                            line: t.line,
                        },
                        value,
                    )?;
                }
            }
            self.p.expect(";")?;
        }
        let tail = self.p.current();
        if !tail.text.is_empty() {
            return Err(error(tail.line, "extra tokens after main"));
        }
        let main = main
            .or_else(|| self.outputs.values().next().cloned())
            // Coverage is observable through depth and stencil even if
            // there is no color export. Keep the value empty.
            .or_else(|| (!discards.is_empty()).then_some(Value::floats(0, 1)))
            // A transform-feedback-only shader need not write gl_Position.
            // Leave the result empty so ordinary linking and explicit
            // gl_Position capture can both reject an undefined position.
            .or_else(|| {
                (self.stage == Stage::Vertex
                    && (varying.is_some()
                        || point_size.is_some()
                        || clip.iter().any(Option::is_some)))
                .then_some(Value::floats(0, 1))
            })
            .ok_or(error(tail.line, "missing shader output"))?;
        if self.stage == Stage::Vertex {
            if self.input.is_none() {
                return Err(error(tail.line, "missing vertex position attribute"));
            }
            if (separate && forwarded != [true; 2])
                || (!separate && self.output.is_some() && varying.is_none())
            {
                return Err(error(tail.line, "missing varying assignment"));
            }
        }
        let mut shader = Shader {
            stage: self.stage,
            language: self.language,
            translated: false,
            source: "",
            attempt: 0,
            choices: 0,
            uniforms: self.uniforms,
            blocks: self.blocks,
            block_nodes: self.block_nodes,
            tables: self.tables,
            integer: self.integer,
            input: self.input,
            output: self.output,
            extra: self.extra,
            outputs: self.outputs,
            nodes: self.p.nodes,
            lines: self.p.lines,
            main,
            discards,
            staged_discard: false,
            staged_tint: false,
            mesh_alu: false,
            fast_opt: false,
            uniform_guard_specs: Vec::new(),
            vs_const_specs: Vec::new(),
            disable_fp16_blend: false,
            fixed_function_mrt: false,
            fragment_alu: FragmentAlu::default(),
            sample_alu: SampleAlu::default(),
            alpha_test: None,
            trig: None,
            trig_ops: self.trig_ops,
            point_size: point_size.map(|v| v.idx[0]),
            frag_depth: None,
            sample_mask: None,
            sample_point: self.sample_point,
            varying,
            sampler: self.sampler,
            second_sampler: self.second_sampler,
            lookups: self.lookups,
            buffer_sampler: self.buffer_sampler,
            fetch: self.fetch,
            sampled_binding: None,
            uv: self.uv,
            color: self.color,
            color_varying: self.color_varying,
            locations: self.locations,
            attributes: self.attributes,
            clip,
            clip_count: bound.map_or_else(
                || {
                    clip.iter()
                        .rposition(Option::is_some)
                        .map_or(0, |i| i as u8 + 1)
                },
                |n| n as u8,
            ),
            general: false,
            general_attrs: Vec::new(),
            general_varyings_in: Vec::new(),
            general_varyings_out: Vec::new(),
            exchange: Default::default(),
            general_samplers: Vec::new(),
            general_uniforms: Vec::new(),
            uniform_locations: false,
            general_ubo_slices: Vec::new(),
            general_loops: Vec::new(),
            compute: Default::default(),
        };
        shader.check_integer(tail.line)?;
        if self.profile == Profile::Sampled {
            if self.buffer_sampler.is_some()
                && (self.input.is_some() || self.color_varying.is_some())
            {
                return Err(error(tail.line, "buffer texture with varyings unsupported"));
            }
            let live = emit::live_inputs(&shader, None);
            let size_live = live & (1u128 << SIZE_INPUT) != 0;
            if (!self.sampled || live & lookups::ALL == 0) && !size_live {
                return Err(error(tail.line, "expected live texture lookup"));
            }
            if shader.integer.active() && live & 15 == 0 {
                return Err(error(tail.line, "expected live integer texel coordinate"));
            }
            shader.finish_lookups(live, tail.line)?;
            if (live >> COLOR_INPUT) & 15 == 0 {
                shader.color_varying = None;
            }
        }
        Ok(shader)
    }
}

fn preamble(
    stage: Stage,
    source: &str,
    allow_numeric: bool,
) -> Result<(Parser<'_>, Language, Extensions)> {
    preamble_tokens(stage, lex(source)?, allow_numeric)
}

fn preamble_tokens<'a>(
    stage: Stage,
    tokens: Vec<super::Token<'a>>,
    allow_numeric: bool,
) -> Result<(Parser<'a>, Language, Extensions)> {
    let max_nodes = if allow_numeric {
        general::MAX_GENERAL_NODES
    } else {
        MAX_NODES
    };
    let mut p = Parser {
        tokens,
        at: 0,
        version: 0,
        names: Vec::new(),
        nodes: reserve(MAX_NODES).map_err(|_| error(1, "out of memory"))?,
        lines: reserve(MAX_NODES).map_err(|_| error(1, "out of memory"))?,
        max_nodes,
    };
    let first = p.current().line;
    p.expect("#")?;
    p.expect("version")?;
    let version = p.decimal()?;
    let language = match version {
        100 => Language::Es(100),
        300 | 310 | 320 => {
            p.expect("es")?;
            Language::Es(version as u16)
        }
        110 | 120 | 130 | 140 | 150 | 330 => {
            if version >= 150 {
                p.eat("core");
            }
            Language::Desktop(version as u16)
        }
        _ => return Err(error(first, "unsupported graphics language version")),
    };
    if p.tokens[p.at - 1].line != first || p.current().line == first {
        return Err(error(first, "malformed version directive"));
    }
    let _ = allow_numeric;
    let (is_es, ver_num) = match language {
        Language::Es(v) => (true, v),
        Language::Desktop(v) => (false, v),
        Language::Spirv => (false, 310),
    };
    let extensions = directives::apply(&mut p, ver_num, is_es, stage == Stage::Fragment && is_es)?;
    Ok((p, language, extensions))
}

pub fn compile_shader(stage: Stage, source: &str) -> Result<Shader<'_>> {
    compile_inputs(stage, source, Profile::Plain)
}

/// Desktop GLSL 1.10 through 1.40 with conventional vertex state.
/// Neither the core nor the ES compiler installs these builtins.
pub fn compile_compat_vertex(source: &str) -> Result<Shader<'_>> {
    compile_inputs(Stage::Vertex, source, Profile::Compatibility)
}

/// Desktop compatibility fragment entry point, including fixed-location
/// gl_FragData elements. Core and ES do not acquire these built-ins.
pub fn compile_compat_fragment(source: &str) -> Result<Shader<'_>> {
    compile_inputs(Stage::Fragment, source, Profile::Compatibility)
}

/// Packed vec2 position / vec2 UV, or vec3 position with optional
/// independent UV and color. GL locations are reflected separately.
pub fn compile_uv_vertex(source: &str) -> Result<Shader<'_>> {
    compile_inputs(Stage::Vertex, source, Profile::PackedUv)
}

/// Normalized UV lookups use linked sampler indices. Expression sampling
/// has an independent per-stage register and instruction budget.
pub fn compile_sampled_fragment(source: &str) -> Result<Shader<'_>> {
    compile_inputs(Stage::Fragment, source, Profile::Sampled)
}

fn compile_inputs(stage: Stage, source: &str, mut profile: Profile) -> Result<Shader<'_>> {
    let (p, language, extensions) = preamble(stage, source, false)?;
    let compat_fragment = stage == Stage::Fragment && profile == Profile::Compatibility;
    if profile == Profile::Compatibility {
        if !matches!(language, Language::Desktop(110 | 120 | 130 | 140)) {
            return Err(error(1, "unsupported desktop compatibility version"));
        }
        if compat_fragment {
            profile = if p.tokens[p.at..]
                .iter()
                .take_while(|t| t.text != "void")
                .any(|t| {
                    t.text == "sampler2D"
                        || (language == Language::Desktop(140)
                            && buffer::sampler_type(t.text).is_some())
                }) {
                Profile::Sampled
            } else {
                Profile::Plain
            };
        }
    } else if stage == Stage::Vertex {
        let storage = if language.modern() { "in" } else { "attribute" };
        let mut declarations = p.tokens[p.at..].iter().take_while(|t| t.text != "void");
        let mut inputs = 0;
        let mut wide = false;
        while let Some(t) = declarations.next() {
            if t.text == storage {
                inputs += 1;
                let ty = declarations.find(|t| !matches!(t.text, "highp" | "mediump" | "lowp"));
                wide |= ty.is_some_and(|ty| matches!(ty.text, "vec3" | "vec4"));
            }
        }
        if wide {
            if inputs == 1 {
                profile = Profile::WidePosition;
            } else if inputs == 4 && language.modern() {
                profile = Profile::FourAttributes;
            } else if profile == Profile::PackedUv {
                profile = Profile::SeparateAttributes;
            }
        }
    }
    let default_precision = !matches!(language, Language::Es(_)) || stage == Stage::Vertex;
    Reader {
        p,
        stage,
        language,
        translated: false,
        default_precision,
        names: reserve(MAX_NAMES).map_err(|_| error(1, "out of memory"))?,
        uniforms: reserve(56).map_err(|_| error(1, "out of memory"))?,
        blocks: blocks::Declarations::new(stage, language, 72),
        block_nodes: Vec::new(),
        tables: Vec::new(),
        integer: Default::default(),
        input: None,
        output: None,
        extra: Vec::new(),
        outputs: Outputs::default(),
        uniform_words: 0,
        profile,
        compat_fragment,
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
        general_locals: Vec::new(),
        returns: None,
        cf: general::CtrlFlow::default(),
        path_conds: Vec::new(),
        loop_tmp_bounds: Vec::new(),
        real_loops: 0,
        tried_loops: Vec::new(),
        loop_effort: 0,
        globals: general::Scope::default(),
        private_from: usize::MAX,
        choices: 0,
        privates: Vec::new(),
        private_top: 0,
        extensions,
    }
    .parse()
}
