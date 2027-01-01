//! Single-entry Vulkan graphics modules. Interface matching uses decorations,
//! not debug names. The supported straight-line operations lower directly
//! to floating-point graph nodes shared with the Bifrost graphics backend.
//! Diagnostics report SPIR-V word offsets in the line field.
mod body;

use super::{
    DRAW_INPUT, Decl, Expr, Language, MAX_NODES, Program, Result, Shader, Stage, Type, Value,
    error, link, reserve,
};
use crate::spirv::{LogicalModel, MAX_WORDS, string_prefix};

const UNIFORM_CONSTANT: u32 = 0;
const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const FUNCTION: u32 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Void,
    Signature,
    Int(bool),
    Float(usize),
    Image2D,
    Combined,
    Array,
    PerVertex(usize),
    Pointer(u32, u32),
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum Place {
    Input,
    Draw(u8),
    Lane(usize),
    Output,
    Position,
    Block(usize),
    Sampler,
    Local(Option<Value>),
}

#[derive(Clone)]
enum Def {
    Empty,
    Glsl450,
    Type(Ty),
    Index(u32),
    Draw(u8),
    SampledImage,
    Data {
        ty: u32,
        value: Value,
        constant: bool,
    },
    Pointer {
        ty: u32,
        place: Place,
    },
    Function,
    Label,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Decoration {
    Block,
    Draw(u8),
    LocationZero,
    Position,
}

#[derive(Clone, Copy, Default)]
struct Metadata {
    decoration: Option<Decoration>,
    set: Option<u32>,
    binding: Option<u32>,
    // The only block in this profile is gl_PerVertex. Built-ins can
    // appear in any order, and only Position may be accessed.
    builtins: [Option<u32>; 4],
    member_names: u8,
    named: bool,
}

#[derive(Clone)]
struct Id {
    def: Def,
    metadata: Metadata,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Capability,
    Imports,
    Entry,
    Mode,
    Debug,
    Annotations,
    Declarations,
    Label,
    Locals,
    Body,
    Return,
    Done,
}

struct Module<'a> {
    stage: Stage,
    version: u32,
    model: LogicalModel,
    draw_enabled: bool,
    draw_capability: bool,
    draw_extension: bool,
    draw_mask: u8,
    phase: Phase,
    ids: Vec<Id>,
    entry_id: u32,
    interfaces: &'a [u32],
    globals: usize,
    at: usize,
    nodes: Vec<Expr>,
    lines: Vec<usize>,
    input: Option<Value>,
    sampled_binding: Option<(u32, u32)>,
    texel: Option<Value>,
    output_declared: bool,
    position_declared: bool,
    position: Option<Value>,
    output: Option<Value>,
}

impl<'a> Module<'a> {
    fn define(&mut self, id: u32, def: Def) -> Option<()> {
        let slot = self.ids.get_mut(id as usize)?;
        if id == 0
            || !matches!(slot.def, Def::Empty)
            || slot.metadata.decoration.is_some()
            || slot.metadata.set.is_some()
            || slot.metadata.binding.is_some()
            || slot.metadata.member_names != 0
            || slot.metadata.builtins.iter().any(Option::is_some)
        {
            return None;
        }
        slot.def = def;
        Some(())
    }

    fn def(&self, id: u32) -> Option<Def> {
        Some(self.ids.get(id as usize)?.def.clone())
    }

    fn ty(&self, id: u32) -> Option<Ty> {
        let Def::Type(t) = self.def(id)? else {
            return None;
        };
        Some(t)
    }

    fn width(&self, id: u32) -> Option<usize> {
        let Ty::Float(n) = self.ty(id)? else {
            return None;
        };
        Some(n)
    }

    fn index(&self, id: u32) -> Option<u32> {
        let Def::Index(i) = self.def(id)? else {
            return None;
        };
        Some(i)
    }

    fn push(&mut self, expr: Expr) -> Option<usize> {
        if self.nodes.len() >= MAX_NODES {
            return None;
        }
        self.nodes.push(expr);
        self.lines.push(self.at);
        Some(self.nodes.len() - 1)
    }

    fn decorate(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let (&target, args) = args.split_first()?;
        let m = &mut self.ids.get_mut(target as usize)?.metadata;
        if target == 0 {
            return None;
        }
        match (op, args) {
            (71, [2]) if m.decoration.is_none() => m.decoration = Some(Decoration::Block),
            (71, [30, 0]) if m.decoration.is_none() => {
                m.decoration = Some(Decoration::LocationZero)
            }
            (71, [11, n @ 4424..=4426])
                if m.decoration.is_none()
                    && self.stage == Stage::Vertex
                    && self.draw_capability =>
            {
                m.decoration = Some(Decoration::Draw((*n - 4424) as u8));
            }
            (71, [11, 0]) if m.decoration.is_none() => m.decoration = Some(Decoration::Position),
            (71, [33, binding]) if m.binding.is_none() => m.binding = Some(*binding),
            (71, [34, set]) if m.set.is_none() => m.set = Some(*set),
            (72, [index, 11, kind @ (0 | 1 | 3 | 4)]) if !m.builtins.contains(&Some(*kind)) => {
                if m.builtins
                    .get_mut(*index as usize)?
                    .replace(*kind)
                    .is_some()
                {
                    return None;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn block(&mut self, id: u32, fields: &[u32]) -> Option<Ty> {
        let m = self.ids.get(id as usize)?.metadata;
        if self.stage != Stage::Vertex
            || m.decoration != Some(Decoration::Block)
            || m.set.is_some()
            || m.binding.is_some()
            || !(1..=4).contains(&fields.len())
            || m.member_names >> fields.len() != 0
            || m.builtins[fields.len()..].iter().any(Option::is_some)
        {
            return None;
        }
        let mut position = None;
        for (i, &field) in fields.iter().enumerate() {
            match (m.builtins[i]?, self.ty(field)?) {
                (0, Ty::Float(4)) => position = Some(i),
                (1, Ty::Float(1)) | (3 | 4, Ty::Array) => (),
                _ => return None,
            }
        }
        self.ids[id as usize].metadata = Metadata::default();
        Some(Ty::PerVertex(position?))
    }

    fn declare_type(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let (&id, args) = args.split_first()?;
        let ty = match (op, args) {
            (19, []) => Ty::Void,
            (21, [32, signed @ 0..=1]) => Ty::Int(*signed == 1),
            (22, [32]) => Ty::Float(1),
            (23, [component, n @ 2..=4]) if self.width(*component)? == 1 => Ty::Float(*n as usize),
            // Float, 2D, no depth comparison, array or MSAA. A sampled
            // image has Unknown format and no access qualifier.
            (25, [component, 1, 0, 0, 0, 1, 0])
                if self.stage == Stage::Fragment && self.width(*component)? == 1 =>
            {
                Ty::Image2D
            }
            (27, [image]) if self.ty(*image)? == Ty::Image2D => Ty::Combined,
            (32, [UNIFORM_CONSTANT, data]) if self.ty(*data)? == Ty::Combined => {
                Ty::Pointer(UNIFORM_CONSTANT, *data)
            }
            (28, [component, len])
                if self.width(*component)? == 1 && (1..=8).contains(&self.index(*len)?) =>
            {
                Ty::Array
            }
            (30, fields) => self.block(id, fields)?,
            (32, [class @ (INPUT | OUTPUT | FUNCTION), data]) => {
                match self.ty(*data)? {
                    Ty::Float(_) => (),
                    Ty::Int(true)
                        if *class == INPUT
                            && self.stage == Stage::Vertex
                            && self.draw_capability => {}
                    Ty::PerVertex(_) if *class == OUTPUT => (),
                    _ => return None,
                }
                Ty::Pointer(*class, *data)
            }
            (33, [ret]) if self.ty(*ret)? == Ty::Void => Ty::Signature,
            _ => return None,
        };
        // No duplicate non-aggregate type declarations. In particular this
        // makes float/vector shape comparisons equivalent to ID checks.
        if !matches!(ty, Ty::Array | Ty::PerVertex(_))
            && self
                .ids
                .iter()
                .any(|s| matches!(s.def,Def::Type(t) if t==ty))
        {
            return None;
        }
        self.define(id, Def::Type(ty))
    }

    fn global(&mut self, ptr: u32, id: u32, class: u32) -> Option<()> {
        let Ty::Pointer(storage, ty) = self.ty(ptr)? else {
            return None;
        };
        // Before SPIR-V 1.4 the interface list only includes stage I/O.
        // A used descriptor must also be listed in 1.4 and later.
        let listed = class != UNIFORM_CONSTANT || self.version >= 0x10400;
        if storage != class || self.interfaces.contains(&id) != listed {
            return None;
        }
        let decoration = self.ids.get_mut(id as usize)?.metadata.decoration.take();
        let place = match (class, self.ty(ty)?, decoration) {
            (UNIFORM_CONSTANT, Ty::Combined, None) if self.sampled_binding.is_none() => {
                let m = &mut self.ids[id as usize].metadata;
                self.sampled_binding = Some((m.set.take()?, m.binding.take()?));
                Place::Sampler
            }
            (INPUT, Ty::Int(true), Some(Decoration::Draw(n))) if self.draw_mask & (1 << n) == 0 => {
                self.draw_mask |= 1 << n;
                Place::Draw(n)
            }
            (INPUT, Ty::Float(n), Some(Decoration::LocationZero))
                if self.input.is_none() && (n == 2 || self.stage == Stage::Fragment && n >= 2) =>
            {
                let mut value = Value::floats(n, 1);
                for (i, node) in value.idx[..n].iter_mut().enumerate() {
                    *node = self.push(Expr::Input(Type::F32, i as u16))?;
                }
                self.input = Some(value);
                Place::Input
            }
            (OUTPUT, Ty::Float(n), Some(Decoration::LocationZero))
                if !self.output_declared && (n == 4 || self.stage == Stage::Vertex && n >= 2) =>
            {
                self.output_declared = true;
                Place::Output
            }
            (OUTPUT, Ty::PerVertex(member), None) if !self.position_declared => {
                self.position_declared = true;
                Place::Block(member)
            }
            (OUTPUT, Ty::Float(4), Some(Decoration::Position))
                if self.stage == Stage::Vertex && !self.position_declared =>
            {
                self.position_declared = true;
                Place::Position
            }
            _ => return None,
        };
        self.globals += usize::from(listed);
        self.define(id, Def::Pointer { ty, place })
    }

    fn declaration(&mut self, op: u16, args: &[u32]) -> Option<()> {
        match (op, args) {
            (19..=33, _) => self.declare_type(op, args),
            (43, [ty, id, word]) => match self.ty(*ty)? {
                Ty::Int(_) => self.define(*id, Def::Index(*word)),
                Ty::Float(1) => {
                    let value = Value::single(self.push(Expr::Literal(Type::F32, *word))?);
                    self.define(
                        *id,
                        Def::Data {
                            ty: *ty,
                            value,
                            constant: true,
                        },
                    )
                }
                _ => None,
            },
            (44, [ty, id, parts @ ..]) => self.construct(*ty, *id, parts, true),
            (46, [ty, id]) => {
                let len = self.width(*ty)?;
                let mut value = Value::single(self.push(Expr::Literal(Type::F32, 0))?);
                value.len = len;
                self.define(
                    *id,
                    Def::Data {
                        ty: *ty,
                        value,
                        constant: true,
                    },
                )
            }
            (59, [ty, id, class]) => self.global(*ty, *id, *class),
            _ => None,
        }
    }

    fn debug(&mut self, op: u16, args: &[u32]) -> Option<()> {
        match (op, args) {
            (3, [_, _]) => Some(()),
            (4 | 330, text) => string(text),
            (5, [id, text @ ..]) if *id != 0 => {
                self.ids.get_mut(*id as usize)?.metadata.named = true;
                string(text)
            }
            (6, [id, member, text @ ..]) if *id != 0 && *member < 4 => {
                self.ids.get_mut(*id as usize)?.metadata.member_names |= 1 << member;
                string(text)
            }
            _ => None,
        }
    }

    fn instruction(&mut self, op: u16, args: &'a [u32], entry: &str) -> Option<()> {
        use Phase::*;
        match (self.phase, op, args) {
            (Capability, 17, [4427])
                if self.draw_enabled
                    && self.stage == Stage::Vertex
                    && !self.draw_capability
                    && !self.draw_extension =>
            {
                self.draw_capability = true
            }
            (Capability, 10, name)
                if self.draw_capability
                    && !self.draw_extension
                    && string_prefix(name, "SPV_KHR_shader_draw_parameters") == Some(&[]) =>
            {
                self.draw_extension = true
            }
            (Capability, 17 | 10, _) if op != 17 || !self.draw_extension => {
                self.model.declare(op, args)?
            }
            (Capability | Imports, 11, [id, name @ ..])
                if string_prefix(name, "GLSL.std.450") == Some(&[]) =>
            {
                self.phase = Imports;
                self.define(*id, Def::Glsl450)?;
            }
            (Capability | Imports, 14, [0, model])
                if self.model.accepts(self.version, *model)
                    && (!self.draw_capability
                        || self.draw_extension
                        || self.version >= 0x10300) =>
            {
                self.phase = Entry
            }
            (Entry, 15, [model, id, rest @ ..]) => {
                if (*model, self.stage) != (0, Stage::Vertex)
                    && (*model, self.stage) != (4, Stage::Fragment)
                {
                    return None;
                }
                self.entry_id = *id;
                self.interfaces = string_prefix(rest, entry)?;
                if self.interfaces.len() > (if self.draw_capability { 6 } else { 3 })
                    || self.interfaces.iter().enumerate().any(|(i, &var)| {
                        var == 0
                            || var as usize >= self.ids.len()
                            || self.interfaces[..i].contains(&var)
                    })
                {
                    return None;
                }
                self.phase = if self.stage == Stage::Fragment {
                    Mode
                } else {
                    Debug
                };
            }
            (Mode, 16, [target, 7]) if *target == self.entry_id => self.phase = Debug,
            (Debug, 3..=6 | 330, _) => self.debug(op, args)?,
            (Debug | Annotations, 71 | 72, _) => {
                self.phase = Annotations;
                self.decorate(op, args)?;
            }
            (Debug | Annotations | Declarations, 54, [ret, id, 0, sig])
                if *id == self.entry_id
                    && self.ty(*ret)? == Ty::Void
                    && self.ty(*sig)? == Ty::Signature =>
            {
                self.define(*id, Def::Function)?;
                self.phase = Label;
            }
            (Debug | Annotations | Declarations, 19..=59, _) => {
                self.phase = Declarations;
                self.declaration(op, args)?;
            }
            (Label, 248, [id]) => {
                self.define(*id, Def::Label)?;
                self.phase = Locals;
            }
            (Locals, 59, [ptr, id, FUNCTION]) => {
                let Ty::Pointer(FUNCTION, ty) = self.ty(*ptr)? else {
                    return None;
                };
                self.define(
                    *id,
                    Def::Pointer {
                        ty,
                        place: Place::Local(None),
                    },
                )?;
            }
            (Locals | Body, 253, []) => self.phase = Return,
            (Locals | Body, _, _) => {
                self.phase = Body;
                self.body(op, args)?;
            }
            (Return, 56, []) => self.phase = Done,
            _ => return None,
        }
        Some(())
    }

    fn finish(mut self) -> Result<Shader<'static>> {
        if self.phase != Phase::Done
            || self.globals != self.interfaces.len()
            || self.ids.iter().any(|id| {
                let m = &id.metadata;
                m.decoration.is_some()
                    || m.binding.is_some()
                    || m.set.is_some()
                    || m.builtins.iter().any(Option::is_some)
                    || m.member_names != 0
                    || (m.named && matches!(id.def, Def::Empty))
            })
        {
            return Err(error(
                self.at,
                "SPIR-V incomplete entry or unbound interface",
            ));
        }
        let vertex = self.stage == Stage::Vertex;
        if !vertex && !self.valid_sampling() {
            return Err(error(
                self.at,
                "SPIR-V fragment requires a single live sampler2D lookup with unmodified vec2 coordinates",
            ));
        }
        if vertex && self.input.is_none() || self.output_declared != self.output.is_some() {
            return Err(error(
                self.at,
                "SPIR-V missing stage input or output assignment",
            ));
        }
        let main = if vertex {
            let position = self.position.clone();
            let mut position = position.ok_or(error(self.at, "SPIR-V missing Position"))?;
            // Vulkan clip Z is [0,W]. The existing viewport maps [-W,W].
            // Preserve both Y and W, including non-unit homogeneous W.
            let z = position.idx[2];
            let doubled = self
                .push(Expr::FAdd(z, z))
                .ok_or(error(self.at, "SPIR-V node limit"))?;
            position.idx[2] = self
                .push(Expr::FSub(doubled, position.idx[3]))
                .ok_or(error(self.at, "SPIR-V node limit"))?;
            position
        } else {
            let color = self.output.clone();
            color.ok_or(error(self.at, "SPIR-V missing fragment output"))?
        };
        // Location 0 is the sole supported interface on each boundary.
        // OpName is debug information and does not participate in linking.
        let decl = |width| Decl {
            interpolation: Default::default(),
            name: "location0",
            width,
            line: 1,
        };
        let mut outputs = super::Outputs::default();
        if !vertex {
            outputs.declare(decl(4), Some(0), 0)?;
            outputs.assign("location0", main.clone(), 1)?;
        }
        Ok(Shader {
            stage: self.stage,
            outputs,
            language: Language::Spirv,
            translated: false,
            source: "",
            attempt: 0,
            choices: 0,
            uniforms: Vec::new(),
            blocks: super::blocks::Declarations::new(self.stage, Language::Spirv, 0),
            block_nodes: Vec::new(),
            tables: Vec::new(),
            integer: Default::default(),
            input: self.input.map(|v| decl(v.len)),
            output: self.output.clone().map(|v| decl(v.len)),
            extra: Vec::new(),
            clip_count: 0,
            point_size: None,
            frag_depth: None,
            sample_mask: None,
            sample_point: false,
            nodes: self.nodes,
            lines: self.lines,
            main,
            discards: Vec::new(),
            staged_discard: false,
            staged_tint: false,
            mesh_alu: false,
            fast_opt: false,
            uniform_guard_specs: Vec::new(),
            vs_const_specs: Vec::new(),
            disable_fp16_blend: false,
            fixed_function_mrt: false,
            fragment_alu: super::FragmentAlu::default(),
            sample_alu: super::SampleAlu::default(),
            alpha_test: None,
            trig: None,
            trig_ops: Vec::new(),
            varying: if vertex { self.output } else { None },
            sampler: self.sampled_binding.map(|_| "combined_image"),
            second_sampler: None,
            lookups: Vec::new(),
            buffer_sampler: None,
            fetch: None,
            sampled_binding: self.sampled_binding,
            uv: None,
            color: None,
            color_varying: None,
            attributes: Vec::new(),
            locations: [vertex.then_some(0), None, None],
            clip: [None; 8],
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
        })
    }
}

fn string(words: &[u32]) -> Option<()> {
    let mut bytes = reserve(words.len() * 4).ok()?;
    bytes.extend(words.iter().flat_map(|n| n.to_le_bytes()));
    let len = bytes.iter().position(|&c| c == 0)?;
    if bytes.len() - len > 4 || bytes[len..].iter().any(|&c| c != 0) {
        return None;
    }
    std::str::from_utf8(&bytes[..len]).ok().map(|_| ())
}

fn lower(stage: Stage, words: &[u32], entry: &str, draw_enabled: bool) -> Result<Shader<'static>> {
    let [0x0723_0203, version, _, bound, 0, ..] = words else {
        return Err(error(0, "invalid SPIR-V header"));
    };
    if words.len() > MAX_WORDS
        || entry.len() > 256
        || !(2..=MAX_NODES as u32).contains(bound)
        || !(0x10000..=0x10600).contains(version)
        || version & 255 != 0
    {
        return Err(error(0, "unsupported SPIR-V version or module size"));
    }
    let oom = |_| error(0, "out of memory");
    let mut ids = reserve(*bound as usize).map_err(oom)?;
    ids.resize(
        *bound as usize,
        Id {
            def: Def::Empty,
            metadata: Metadata::default(),
        },
    );
    let mut module = Module {
        stage,
        version: *version,
        model: LogicalModel::default(),
        draw_enabled,
        draw_capability: false,
        draw_extension: false,
        draw_mask: 0,
        phase: Phase::Capability,
        ids,
        entry_id: 0,
        interfaces: &[],
        globals: 0,
        at: 5,
        nodes: reserve(MAX_NODES).map_err(oom)?,
        lines: reserve(MAX_NODES).map_err(oom)?,
        input: None,
        sampled_binding: None,
        texel: None,
        output_declared: false,
        position_declared: false,
        position: None,
        output: None,
    };
    while module.at < words.len() {
        let at = module.at;
        let n = (words[at] >> 16) as usize;
        if n == 0 || at + n > words.len() {
            return Err(error(at, "invalid SPIR-V instruction length"));
        }
        let op = words[at] as u16;
        module
            .instruction(op, &words[at + 1..at + n], entry)
            .ok_or_else(|| {
                error(
                    at,
                    match op {
                        15 | 16 => "invalid SPIR-V entry point or execution mode",
                        71 | 72 => "unsupported SPIR-V interface decoration",
                        19..=59 => "invalid SPIR-V type, declaration or result ID",
                        61 | 62 | 65 => "invalid SPIR-V load, store or access chain",
                        87 => "unsupported SPIR-V implicit-LOD image sample",
                        _ => "invalid or unsupported SPIR-V graphics instruction",
                    },
                )
            })?;
        module.at += n;
    }
    module.finish()
}

/// Compile and link a Vulkan 1.x graphics pair from native SPIR-V words.
/// This profile accepts a single straight-line entry per stage and one
/// optional smooth float vector, including a vec2 for an implicit-LOD
/// sampler2D lookup. The ICD checks maintenance4 before permitting a
/// shorter fragment input. Diagnostic locations are word offsets.
pub fn link_spirv(
    vertex: &[u32],
    vertex_entry: &str,
    fragment: &[u32],
    fragment_entry: &str,
) -> Result<Program> {
    link_pair(vertex, vertex_entry, fragment, fragment_entry, false)
}
/// The caller must negotiate shaderDrawParameters before using this entry.
/// Per-draw values are supplied later, separate from the compiled cache key.
pub fn link_spirv_with_draw_parameters(
    vertex: &[u32],
    vertex_entry: &str,
    fragment: &[u32],
    fragment_entry: &str,
) -> Result<Program> {
    link_pair(vertex, vertex_entry, fragment, fragment_entry, true)
}
fn link_pair(
    vertex: &[u32],
    vertex_entry: &str,
    fragment: &[u32],
    fragment_entry: &str,
    draw: bool,
) -> Result<Program> {
    let mut vs = lower(Stage::Vertex, vertex, vertex_entry, draw)?;
    let fs = lower(Stage::Fragment, fragment, fragment_entry, false)?;
    // Both entries have a single location and their component types
    // are already known to be f32. Match the prefix before liveness
    // analysis so unused trailing components need no registers.
    if let (Some(output), Some(value), Some(input)) = (&mut vs.output, &mut vs.varying, fs.input)
        && output.width > input.width
    {
        output.width = input.width;
        value.len = input.width;
    }
    link(&vs, &fs)
}
