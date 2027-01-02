//! Shared shader namespace and per-context executable snapshots. A failed
//! relink invalidates the link status without revoking code already installed
//! on a context. Uniform words are copied before recording work.
use super::{Locations, MAX_INPUTS, MAX_SAMPLERS, SamplerUnits, compute::ComputeProgram};
use g31_compiler::glsl::compile_compute_stage;
pub(super) mod blocks;
pub(super) mod library;
mod patches;
pub(super) mod pipelines;
pub(super) mod repeat;
pub(super) mod uniforms;
use g31_compiler::glsl::tessellation;
use g31_compiler::graphics::{self, Language, Program, Stage};
pub(super) use patches::Patches;
use std::hash::{BuildHasher, RandomState};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
pub(super) use uniforms::lookup as uniform_lookup;

pub const INVALID_VALUE: u32 = 0x501;
pub const INVALID_OPERATION: u32 = 0x502;
pub const OUT_OF_MEMORY: u32 = 0x505;
pub type Result<T> = std::result::Result<T, u32>;
pub trait LockTarget {
    type Guard<'a>
    where
        Self: 'a;
    fn acquire(&self) -> Self::Guard<'_>;
}
impl<T> LockTarget for Mutex<T> {
    type Guard<'a>
        = MutexGuard<'a, T>
    where
        T: 'a;
    #[inline]
    fn acquire(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|p| p.into_inner())
    }
}
impl<T: LockTarget + ?Sized> LockTarget for Arc<T> {
    type Guard<'a>
        = T::Guard<'a>
    where
        T: 'a;
    #[inline]
    fn acquire(&self) -> T::Guard<'_> {
        (**self).acquire()
    }
}
impl<T: LockTarget + ?Sized> LockTarget for &T {
    type Guard<'a>
        = T::Guard<'a>
    where
        Self: 'a;
    #[inline]
    fn acquire(&self) -> T::Guard<'_> {
        (**self).acquire()
    }
}
#[inline]
pub fn lock<M: LockTarget + ?Sized>(v: &M) -> M::Guard<'_> {
    v.acquire()
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Client {
    Es,
    Desktop,
}

/// The words behind `#version`, if the source starts with it.
fn version(source: &str) -> Option<&str> {
    let bytes = source.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c => i += 1,
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            }
            _ => break,
        }
    }
    let line = source.get(i..)?.strip_prefix('#')?.lines().next()?;
    let words = line
        .trim_start_matches([' ', '\t'])
        .strip_prefix("version")?;
    let ends = |c: char| !(c.is_ascii_alphanumeric() || c == '_');
    words.chars().next().is_none_or(ends).then_some(words)
}

/// Whether several attributes of a vertex shader can have one location. The
/// shader then uses no more than one of them in any path through it. Later
/// languages than GLSL ES 1.00 forbid it, or allow to refuse it.
fn shares_locations(source: &str) -> bool {
    version(source).is_some_and(|words| words.trim() == "100")
}

fn effective_graphics_source(source: &Arc<str>, client: Client) -> Arc<str> {
    if version(source).is_some() {
        return source.clone();
    }
    let header = match client {
        Client::Es => "#version 100\n",
        Client::Desktop => "#version 110\n",
    };
    let mut combined = String::with_capacity(header.len() + source.len());
    combined.push_str(header);
    combined.push_str(source);
    Arc::from(combined)
}

fn compile_stage(
    stage: Stage,
    source: &str,
    compatibility: bool,
) -> std::result::Result<graphics::Shader<'_>, g31_compiler::glsl::Diagnostic> {
    graphics::compile_shader(stage, source)
        .or_else(|initial| match stage {
            Stage::Vertex if compatibility => graphics::compile_uv_vertex(source)
                .or_else(|_| graphics::compile_compat_vertex(source)),
            Stage::Vertex => graphics::compile_uv_vertex(source).map_err(|_| initial),
            Stage::Fragment if compatibility => graphics::compile_compat_fragment(source)
                .or_else(|_| graphics::compile_sampled_fragment(source))
                .map_err(|_| initial),
            Stage::Fragment => graphics::compile_sampled_fragment(source).map_err(|_| initial),
            Stage::Compute => Err(initial),
        })
        .or_else(|initial| {
            graphics::compile_general_shader(stage, source).map_err(|gen_err| {
                // Keep the plain-profile diagnostic when general compilation fails
                // on an earlier or identical line (e.g. `#version` / preprocessor),
                // otherwise surface the general compiler's actual reason.
                if gen_err.line >= initial.line {
                    gen_err
                } else {
                    initial
                }
            })
        })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ShaderKind {
    Control,
    Evaluation,
    Geometry,
    Graphics(Stage),
    Compute,
}
pub struct Shader {
    pub stage: ShaderKind,
    pub source: Arc<str>,
    compiled: Option<Arc<str>>,
    geometry: Option<Arc<g31_compiler::glsl::geometry::Shader>>,
    control: Option<Arc<tessellation::Control>>,
    evaluation: Option<Arc<tessellation::Evaluation>>,
    refs: usize,
    pub deleted: bool,
    pub log: String,
}
impl Shader {
    pub fn compiled(&self) -> bool {
        self.compiled.is_some()
    }
    pub fn compile(&mut self, client: Client) {
        self.compile_profile(client, false);
    }
    pub(super) fn compile_profile(&mut self, client: Client, compatibility: bool) {
        self.compiled = None;
        self.geometry = None;
        self.control = None;
        self.evaluation = None;
        self.log.clear();
        if matches!(self.stage, ShaderKind::Control | ShaderKind::Evaluation) {
            if client != Client::Es {
                self.log.push_str("tessellation requires GLSL ES 320");
                return;
            }
            let result = if self.stage == ShaderKind::Control {
                tessellation::control(&self.source)
                    .map(|shader| self.control = Some(Arc::new(shader)))
            } else {
                tessellation::evaluation(&self.source)
                    .map(|shader| self.evaluation = Some(Arc::new(shader)))
            };
            match result {
                Ok(()) => self.compiled = Some(self.source.clone()),
                Err(e) => self.log = e.to_string(),
            }
            return;
        }
        if self.stage == ShaderKind::Geometry {
            match g31_compiler::glsl::geometry::compile(&self.source) {
                Ok(gs)
                    if matches!(
                        (client, gs.version),
                        (Client::Es, 320) | (Client::Desktop, 330)
                    ) && !compatibility =>
                {
                    self.compiled = Some(self.source.clone());
                    self.geometry = Some(Arc::new(gs));
                }
                Ok(_) => self
                    .log
                    .push_str("geometry shader language or context mismatch"),
                Err(e) => self.log = e.to_string(),
            }
            return;
        }
        let ShaderKind::Graphics(stage) = self.stage else {
            if client != Client::Es {
                self.log.push_str("compute requires a GLES context");
                return;
            }
            let general = graphics::compile_general_shader(Stage::Compute, &self.source);
            match general.map(drop) {
                Err(e) if compile_compute_stage(&self.source).is_err() => self.log = e.to_string(),
                _ => self.compiled = Some(self.source.clone()),
            }
            return;
        };
        let effective = effective_graphics_source(&self.source, client);
        let compatibility = compatibility && client == Client::Desktop;
        let key = stage_key(client, compatibility, stage, &effective);
        if lock(&STAGES).contains(&key) {
            self.compiled = Some(effective);
            return;
        }
        match compile_stage(stage, &effective, compatibility) {
            Ok(shader) if speaks(client, shader.language()) => {
                remember_stage(client, compatibility, stage, &effective);
                self.compiled = Some(effective);
            }
            Ok(_) => self
                .log
                .push_str("shader language does not match the client API"),
            Err(e) => self.log = e.to_string(),
        }
    }
}
pub(super) struct Geometry {
    pub shader: Option<Arc<g31_compiler::glsl::geometry::Shader>>,
    pub patches: Option<Patches>,
    pub vertex: Program,
}
impl Geometry {
    pub fn output_vertices(&self) -> u32 {
        if let Some(gs) = &self.shader {
            gs.output_vertices
        } else {
            g31_compiler::tessellation::primitive_width(
                self.patches.as_ref().unwrap().evaluation.mode,
            )
        }
    }
    pub fn writes_point_size(&self) -> bool {
        if let Some(gs) = &self.shader {
            gs.writes_point_size
        } else {
            self.patches.as_ref().unwrap().evaluation.writes_point_size
        }
    }
    pub fn output_class(&self) -> u32 {
        match self.output_vertices() {
            1 => 0,
            2 => 1,
            _ => 4,
        }
    }
}
struct Stages {
    program: Arc<Program>,
    sources: [Arc<str>; 2],
    geometry: Option<Arc<Geometry>>,
}
#[derive(Clone, Copy)]
struct FastUniform {
    word: u16,
    array_len: u16,
    /// Only these take several elements at once.
    array: bool,
    components: u8,
    columns: u8,
    scalar: g31_compiler::graphics::blocks::Scalar,
    builtin: bool,
}

static NEXT_EXEC_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) struct Executable {
    id: u64,
    /// The only stage that the program has.
    alone: Option<Stage>,
    /// The stages come from the programs of a pipeline.
    pair: Option<pipelines::Pair>,
    geometry: Option<Arc<Geometry>>,
    program: Arc<Program>,
    uniform_fast: Box<[FastUniform]>,
    places: uniforms::Places,
    texture_sizes: Box<[uniforms::TextureSize]>,
    sampler_count: usize,
    builtin_mvp: Option<usize>,
    needs_compatibility: bool,
    staged_discard: bool,
    staged_tint: bool,
    mesh_alu: bool,
    fast_opt: bool,
    fragment_alu: graphics::FragmentAlu,
    sample_alu: graphics::SampleAlu,
    trig: Option<graphics::TrigTable>,
    locations: [u8; 4],
    all_locations: Locations,
    // A variant belongs to the last successful link, not to the current
    // attachment list. Shader objects can be deleted immediately after link.
    sources: [Arc<str>; 2],
    variants: Mutex<Vec<(VariantKey, Arc<Program>)>>,
    spec_variants: Mutex<Vec<SpecEntry>>,
    gather: Vec<blocks::Gather>,
    values: Mutex<Values>,
}
/// Outcomes of the guards of a program, and the values of up to one uniform
/// of each stage that its code depends on.
type SpecKey = (u8, u32, u32);
type SpecEntry = (SpecKey, Option<SpecVariant>);
type SpecMruEntry = (u64, SpecKey, Option<SpecVariant>);
const SPEC_MRU_SLOTS: usize = 16;
const SPEC_VARIANTS_CAP: usize = 64;
const VARIANTS_CAP: usize = 32;
const PROGRAM_MEMO_CAP: usize = 256;

/// Two hashes, with other secrets in each process, of all that the code of a
/// program depends on.
type ProgramKey = [u64; 2];
type ProgramMemoEntry = (ProgramKey, Arc<Program>);

static PROGRAM_MEMO: std::sync::LazyLock<Mutex<Vec<ProgramMemoEntry>>> =
    std::sync::LazyLock::new(|| Mutex::new(Vec::new()));

fn program_memo_get(key: ProgramKey) -> Option<Arc<Program>> {
    let mut memo = lock(&*PROGRAM_MEMO);
    let idx = memo.iter().position(|(k, _)| *k == key)?;
    let entry = memo.remove(idx);
    let hit = entry.1.clone();
    memo.push(entry);
    Some(hit)
}

fn program_memo_insert(key: ProgramKey, program: Arc<Program>) {
    let mut memo = lock(&*PROGRAM_MEMO);
    if let Some(idx) = memo.iter().position(|(k, _)| *k == key) {
        memo.remove(idx);
    } else if memo.len() >= PROGRAM_MEMO_CAP {
        memo.remove(0);
    }
    memo.push((key, program));
}

/// How a context compiles, besides the sources of a program.
#[derive(Clone)]
struct Options {
    client: Client,
    compatibility: bool,
    staged_discard: bool,
    staged_tint: bool,
    mesh_alu: bool,
    fast_opt: bool,
    fragment_alu: graphics::FragmentAlu,
    sample_alu: graphics::SampleAlu,
    trig: Option<graphics::TrigTable>,
    full_texel_extent: bool,
}

impl Options {
    fn of(c: &Binding) -> Self {
        Self {
            client: c.client,
            compatibility: c.compatibility,
            staged_discard: c.staged_discard,
            staged_tint: c.staged_tint,
            mesh_alu: c.mesh_alu,
            fast_opt: c.fast_opt,
            fragment_alu: c.fragment_alu,
            sample_alu: c.sample_alu,
            trig: c.trig.clone(),
            full_texel_extent: std::env::var_os("G31_GL_TEXEL_EXTENT").as_deref()
                == Some(std::ffi::OsStr::new("full")),
        }
    }

    fn flags(&self) -> u32 {
        [
            self.client == Client::Desktop,
            self.compatibility,
            self.staged_discard,
            self.staged_tint,
            self.mesh_alu,
            self.fast_opt,
            self.fragment_alu.dual_alu,
            self.fragment_alu.fau_pairs,
            self.fragment_alu.const_fold,
            self.sample_alu.reuse,
            self.sample_alu.direct_export,
            self.full_texel_extent,
            self.trig.is_some(),
        ]
        .into_iter()
        .rev()
        .fold(0, |flags, on| flags << 1 | u32::from(on))
    }

    fn same(&self, other: &Self) -> bool {
        self.flags() == other.flags() && self.trig.is_none()
    }

    fn cache_key(
        &self,
        sources: [&str; 2],
        outputs: &[(&str, u32, u32)],
        feedback: &[&str],
        [separate, apart]: [bool; 2],
    ) -> ProgramKey {
        let mut outputs = outputs.to_vec();
        outputs.sort_unstable();
        let how = (self.flags(), separate, apart);
        hash_twice(&(how, sources, outputs, feedback))
    }

    fn key(&self, source: &library::Source) -> ProgramKey {
        let [vertex, fragment] = &source.stages;
        let how = [false, source.apart];
        self.cache_key([vertex, fragment], &source.requests(), &[], how)
    }

    /// A program without transform feedback, for which others may have done the
    /// work already. The stages are `apart` if they come from two programs.
    fn shared(
        &self,
        sources: &[Arc<str>; 2],
        outputs: &[(&str, u32, u32)],
        apart: bool,
    ) -> std::result::Result<Arc<Program>, String> {
        let stages = sources.each_ref().map(|s| &**s);
        let key = self.cache_key(stages, outputs, &[], [false, apart]);
        let link = || {
            self.link(stages, outputs, &[], [false, apart])
                .map(Arc::new)
        };
        let program = match library::Turn::take(key, library::PATIENCE) {
            Some(turn) => {
                let program = link()?;
                turn.finish(program.clone());
                program
            }
            None => program_memo_get(key).map_or_else(link, Ok)?,
        };
        let outputs = outputs.iter().map(|o| (o.0.to_owned(), o.1, o.2));
        library::keep(self, key, || library::Source {
            stages: sources.clone(),
            outputs: outputs.collect(),
            apart,
        });
        Ok(program)
    }

    fn stage<'a>(
        &self,
        stage: Stage,
        source: &'a str,
    ) -> std::result::Result<graphics::Shader<'a>, String> {
        let shader = compile_stage(stage, source, self.compatibility);
        let mut s = shader.map_err(|d| d.to_string())?;
        if self.staged_discard && stage == Stage::Fragment {
            s.require_staged_discard();
        }
        if self.staged_tint && stage == Stage::Fragment {
            s.require_staged_tint();
        }
        s.set_fragment_alu(self.fragment_alu);
        s.set_sample_alu(self.sample_alu);
        s.set_trig_table(self.trig.clone());
        if self.mesh_alu {
            s.enable_mesh_alu();
        }
        if self.fast_opt {
            s.enable_fast_opt();
        }
        if stage == Stage::Fragment {
            s.allow_fixed_function_mrt();
        }
        if self.speaks(s.language()) {
            remember_stage(self.client, self.compatibility, stage, source);
        }
        Ok(s)
    }

    fn speaks(&self, language: Language) -> bool {
        speaks(self.client, language)
    }

    /// A program with a vertex stage and most often a fragment stage. An empty
    /// source stands for one that is missing.
    fn link(
        &self,
        [a, b]: [&str; 2],
        outputs: &[(&str, u32, u32)],
        feedback: &[&str],
        [separate, apart]: [bool; 2],
    ) -> std::result::Result<Program, String> {
        let lone = a.is_empty() || b.is_empty();
        if apart || lone && (feedback.is_empty() || self.client == Client::Es) {
            return self.link_separate([a, b], outputs, feedback, !separate);
        }
        let vertex = self.stage(Stage::Vertex, a)?;
        if lone && vertex.is_general() {
            return self.link_separate([a, b], outputs, feedback, !separate);
        }
        let fragment = (!b.is_empty())
            .then(|| self.stage(Stage::Fragment, b))
            .transpose()?;
        let general = |fragment: &graphics::Shader<'_>| {
            // A small front end leaves out what the general linker needs.
            let compile = |stage, source| {
                let mut shader = graphics::compile_general_shader(stage, source)?;
                shader.allow_fixed_function_mrt();
                Ok(shader)
            };
            let v = (!vertex.is_general())
                .then(|| compile(Stage::Vertex, a))
                .transpose()?;
            let f = (!fragment.is_general())
                .then(|| compile(Stage::Fragment, b))
                .transpose()?;
            let v = v.as_ref().unwrap_or(&vertex);
            let f = f.as_ref().unwrap_or(fragment);
            graphics::link_with_feedback(v, Some(f), 0, outputs, 1, feedback, !separate)
        };
        let linked = match &fragment {
            Some(f) if feedback.is_empty() && (vertex.is_general() || f.is_general()) => general(f),
            _ => {
                let small = graphics::link_with_feedback(
                    &vertex,
                    fragment.as_ref(),
                    0,
                    outputs,
                    1,
                    feedback,
                    !separate,
                );
                match &fragment {
                    // Only a few of these programs can draw many triangles
                    // with one job. Desktop GL captures strips and indices,
                    // which only the small ones can do.
                    Some(f)
                        if (feedback.is_empty() || self.client == Client::Es || small.is_err())
                            && small.as_ref().map_or(true, |p| {
                                !super::vertex::audited() && !g31_linux::is_packable_program(p)
                            }) =>
                    {
                        general(f).or(small)
                    }
                    _ => small,
                }
            }
        };
        let mut program = linked.map_err(|d| d.to_string())?;
        if program.size_only() && self.full_texel_extent {
            program.require_texel_storage();
        }
        Ok(program)
    }

    /// The only stage of a program, or the stages of two programs.
    fn link_separate(
        &self,
        [a, b]: [&str; 2],
        outputs: &[(&str, u32, u32)],
        feedback: &[&str],
        interleaved: bool,
    ) -> std::result::Result<Program, String> {
        type Compiled<'a> = std::result::Result<graphics::Shader<'a>, String>;
        fn compile(stage: Stage, source: &str) -> Compiled<'_> {
            let shader = graphics::compile_general_shader(stage, source);
            let mut shader = shader.map_err(|d| d.to_string())?;
            shader.allow_fixed_function_mrt();
            Ok(shader)
        }
        let linked = if b.is_empty() {
            let vertex = compile(Stage::Vertex, a)?;
            graphics::link_alone(&vertex, &[], feedback, interleaved)
        } else if a.is_empty() {
            let fragment = compile(Stage::Fragment, b)?;
            graphics::link_alone(&fragment, outputs, feedback, interleaved)
        } else {
            let vertex = compile(Stage::Vertex, a)?;
            let mut fragment = compile(Stage::Fragment, b)?;
            fragment.keep_apart(&vertex);
            let fragment = Some(&fragment);
            graphics::link_with_feedback(&vertex, fragment, 0, outputs, 1, feedback, interleaved)
        };
        linked.map_err(|d| d.to_string())
    }
}

fn speaks(client: Client, language: Language) -> bool {
    matches!(
        (client, language),
        (Client::Desktop, Language::Desktop(_)) | (Client::Es, Language::Es(_))
    )
}

/// With secrets of this process.
fn hash_twice(value: &impl std::hash::Hash) -> [u64; 2] {
    static HASHERS: std::sync::LazyLock<[RandomState; 2]> =
        std::sync::LazyLock::new(Default::default);
    HASHERS.each_ref().map(|h| h.hash_one(value))
}

/// Stages that have been compiled without an error. Many programs have the
/// same vertex stage, and those of the library are here before the application
/// comes to them.
static STAGES: Mutex<Vec<[u64; 2]>> = Mutex::new(Vec::new());
const MAX_STAGES: usize = 1024;

fn stage_key(client: Client, compatibility: bool, stage: Stage, source: &str) -> [u64; 2] {
    let kind = (
        client == Client::Desktop,
        compatibility,
        stage == Stage::Vertex,
    );
    hash_twice(&(kind, source))
}

fn remember_stage(client: Client, compatibility: bool, stage: Stage, source: &str) {
    let key = stage_key(client, compatibility, stage, source);
    let mut stages = lock(&STAGES);
    if !stages.contains(&key) {
        if stages.len() == MAX_STAGES {
            stages.clear();
        }
        stages.push(key);
    }
}

#[inline]
fn spec_mru_slot(exec_id: u64, key: (u8, u32, u32)) -> usize {
    ((exec_id as usize).wrapping_mul(0x9e37_79b9)
        ^ (key.0 as usize)
        ^ (key.1 as usize).wrapping_mul(0x517c_c1b7)
        ^ (key.2 as usize).wrapping_mul(0x27d4_eb2d))
        & (SPEC_MRU_SLOTS - 1)
}
#[derive(Clone)]
struct SpecVariant {
    program: Arc<Program>,
    word_len: usize,
    word_runs: Arc<[(u16, u16)]>,
    sampler_map: [u8; MAX_SAMPLERS],
    locations: [u8; 4],
    all_locations: Locations,
}
impl SpecVariant {
    /// The uniforms that this variant still has.
    fn values(&self, src: &mut Values) -> Result<SmallValues> {
        let all = self.word_runs.len() == 1
            && self.word_runs[0] == (0, self.word_len as u16)
            && self.word_len == src.numeric.len();
        if all {
            src.capture_shared(self.word_len)
        } else {
            SmallValues::gather_from_runs(&src.numeric, self.word_len, &self.word_runs)
        }
    }
    fn units(&self, all: &SamplerUnits) -> SamplerUnits {
        let mut units = [0; MAX_SAMPLERS];
        let count = self.program.sampler_count();
        for (unit, &from) in units[..count].iter_mut().zip(&self.sampler_map) {
            *unit = all[usize::from(from)];
        }
        units
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct VariantKey {
    clip: u8,
    broadcast: u8,
    alpha: Option<graphics::AlphaTest>,
    fp32_blend: bool,
}
impl Executable {
    /// A linked program with its first uniform values.
    fn new(
        c: &Binding,
        program: Arc<Program>,
        sources: [Arc<str>; 2],
        geometry: Option<Arc<Geometry>>,
        all_locations: Locations,
        pair: Option<pipelines::Pair>,
    ) -> Result<Self> {
        let gather = blocks::Gather::plan(&program)?;
        let mut bindings = [0; blocks::COMBINED];
        for (dst, b) in bindings.iter_mut().zip(&program.blocks().blocks) {
            *dst = b.binding;
        }
        let default_words = program.uniform_words() - program.blocks().words.len();
        let mut numeric = Vec::new();
        numeric
            .try_reserve_exact(default_words)
            .map_err(|_| OUT_OF_MEMORY)?;
        numeric.resize(default_words, 0.);
        for u in program.uniforms() {
            let own = &mut numeric[usize::from(u.word)..];
            for (value, &word) in own.iter_mut().zip(&u.initial) {
                *value = f32::from_bits(word);
            }
        }
        let uniforms = program.public_uniforms().iter();
        let builtin_mvp = uniforms
            .clone()
            .find(|u| u.name == graphics::COMPAT_MVP)
            .map(|u| usize::from(u.word));
        let refuses = |stage: Stage, i: usize| compile_stage(stage, &sources[i], false).is_err();
        let needs_compatibility = builtin_mvp.is_some()
            || program.active_attribute() == Some(graphics::COMPAT_VERTEX)
            || (c.compatibility
                && (refuses(Stage::Vertex, 0)
                    || (!program.vertex_only() && refuses(Stage::Fragment, 1))));
        let uniform_fast = uniforms.map(|u| FastUniform {
            word: u.word,
            array_len: u.array_len,
            array: u.array,
            components: u.components,
            columns: u.columns,
            scalar: u.scalar,
            builtin: u.name.starts_with("gl_"),
        });
        let alone = match sources.each_ref().map(|s| s.is_empty()) {
            _ if program.kernel().is_some() => Some(Stage::Compute),
            [true, _] => Some(Stage::Fragment),
            [_, true] if !program.vertex_only() => Some(Stage::Vertex),
            _ => None,
        };
        Ok(Self {
            id: NEXT_EXEC_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            alone,
            pair,
            geometry,
            builtin_mvp,
            needs_compatibility: needs_compatibility && alone.is_none(),
            staged_discard: c.staged_discard,
            staged_tint: c.staged_tint,
            mesh_alu: c.mesh_alu,
            fast_opt: c.fast_opt,
            fragment_alu: c.fragment_alu,
            sample_alu: c.sample_alu,
            trig: c.trig.clone(),
            uniform_fast: uniform_fast.collect(),
            places: uniforms::Places::new(&program),
            texture_sizes: uniforms::texture_sizes(&program),
            sampler_count: program.sampler_count(),
            locations: std::array::from_fn(|i| all_locations[i]),
            all_locations,
            sources,
            variants: Mutex::default(),
            spec_variants: Mutex::default(),
            gather,
            values: Mutex::new(Values {
                bindings,
                numeric,
                samplers: std::array::from_fn(|i| {
                    i32::from(program.sampler_place(i).unit.unwrap_or(0))
                }),
                snapshot: None,
                draws_since_change: 0,
                changes: 0,
                seen: [None; 2],
            }),
            program,
        })
    }

    fn variant(&self, mask: u8, enabled: u8) -> Result<Arc<Program>> {
        self.variant_with_options(mask, enabled, None, false)
    }
    fn variant_with_options(
        &self,
        mask: u8,
        enabled: u8,
        alpha: Option<graphics::AlphaTest>,
        fp32_blend: bool,
    ) -> Result<Arc<Program>> {
        let broadcast = if self.program.broadcast_color() {
            enabled.max(1)
        } else {
            1
        };
        if self.program.vertex_only()
            || (mask == 0
                && broadcast == 1
                && alpha.is_none()
                && (!fp32_blend
                    || (!self.program.fragment_config().fp16_blend
                        && !self.program.mrt_preserves_regs())))
        {
            return Ok(self.program.clone());
        }
        if self.geometry.is_some() {
            return Err(INVALID_OPERATION);
        }
        let key = VariantKey {
            clip: mask,
            broadcast,
            alpha,
            fp32_blend,
        };
        let mut v = lock(&self.variants);
        if let Some(idx) = v.iter().position(|(m, _)| *m == key) {
            let entry = v.remove(idx);
            let program = entry.1.clone();
            v.push(entry);
            return Ok(program);
        }
        let mut vs = compile_stage(Stage::Vertex, &self.sources[0], self.needs_compatibility)
            .map_err(|_| INVALID_OPERATION)?;
        if self.mesh_alu {
            vs.enable_mesh_alu();
        }
        if self.fast_opt {
            vs.enable_fast_opt();
        }
        let mut fs = compile_stage(Stage::Fragment, &self.sources[1], self.needs_compatibility)
            .map_err(|_| INVALID_OPERATION)?;
        if self.staged_discard {
            fs.require_staged_discard();
        }
        if self.staged_tint {
            fs.require_staged_tint();
        }
        if self.fast_opt {
            fs.enable_fast_opt();
        }
        if fp32_blend {
            fs.require_fp32_blend();
        } else {
            fs.allow_fixed_function_mrt();
        }
        fs.set_fragment_alu(self.fragment_alu);
        fs.set_sample_alu(self.sample_alu);
        fs.set_alpha_test(alpha);
        fs.set_trig_table(self.trig.clone());
        // Freeze the active locations from the installed executable. New
        // bindings, even a failed relink, do not affect these variants.
        let mut slots = [("", 0, 0); 8];
        for (dest, (slot, index, name)) in slots.iter_mut().zip(self.program.indexed_targets()) {
            *dest = (name, u32::from(slot), u32::from(index));
        }
        let capture = self.program.feedback();
        let names: Vec<_> = capture
            .into_iter()
            .flat_map(|f| f.varyings().iter().map(|v| v.name.as_str()))
            .collect();
        let mut compiled = if self.program.is_general() {
            let mut gvs = graphics::compile_general_shader(Stage::Vertex, &self.sources[0])
                .map_err(|_| INVALID_OPERATION)?;
            let mut gfs = graphics::compile_general_shader(Stage::Fragment, &self.sources[1])
                .map_err(|_| INVALID_OPERATION)?;
            if self.pair.is_some() {
                gfs.keep_apart(&gvs);
            }
            if self.fast_opt {
                gvs.enable_fast_opt();
                gfs.enable_fast_opt();
            }
            if fp32_blend {
                gfs.require_fp32_blend();
            } else {
                gfs.allow_fixed_function_mrt();
            }
            graphics::link_with_indexed_targets(
                &gvs,
                &gfs,
                mask,
                &slots[..self.program.indexed_targets().len()],
                broadcast,
            )
            .map_err(|_| INVALID_OPERATION)?
        } else {
            graphics::link_with_feedback(
                &vs,
                Some(&fs),
                mask,
                &slots[..self.program.indexed_targets().len()],
                broadcast,
                &names,
                capture.is_none_or(|f| f.interleaved()),
            )
            .map_err(|_| INVALID_OPERATION)?
        };
        // Variants retain the capture policy of their linked generation.
        if self.program.texel_count_slot().is_some() {
            compiled.require_texel_storage();
        }
        if compiled.uniforms() != self.program.uniforms()
            || compiled.blocks() != self.program.blocks()
            || compiled.sampler() != self.program.sampler()
            || compiled.second_sampler() != self.program.second_sampler()
            || compiled.sampler_count() != self.program.sampler_count()
            || compiled.buffer_sampler_type() != self.program.buffer_sampler_type()
            || compiled.size_only() != self.program.size_only()
            || compiled.flat_integer_attribute() != self.program.flat_integer_attribute()
            || compiled.flat_integer_location() != self.program.flat_integer_location()
            || compiled.four_attributes() != self.program.four_attributes()
            || compiled.general_attributes() != self.program.general_attributes()
            || compiled.uniform_words()
                != self.program.uniform_words() + usize::from(alpha.is_some())
            || !compiled
                .indexed_targets()
                .eq(self.program.indexed_targets())
        {
            return Err(INVALID_OPERATION);
        }
        let compiled = Arc::new(compiled);
        // Bound cached code independently of the number of outstanding draws.
        if v.len() >= VARIANTS_CAP {
            v.remove(0);
        }
        v.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        v.push((key, compiled.clone()));
        Ok(compiled)
    }
}
impl Executable {
    pub(super) fn reads_textures(&self) -> bool {
        self.sampler_count != 0
    }
    /// The images of a compute shader.
    pub(super) fn images(&self) -> &[graphics::Image] {
        super::interface::images(&self.program)
    }
    /// The form of the program for these uniforms. None if one of them is not
    /// a value that code can depend on.
    fn specialization(&self, numeric: &[f32]) -> Option<SpecKey> {
        let mut mask = 0u8;
        for (i, guard) in self.program.uniform_guards().iter().enumerate() {
            let value = *numeric.get(usize::from(guard.word))?;
            mask |= u8::from(guard.try_eval(value)?) << i;
        }
        let [vertex, fragment] = [
            self.program.vs_spec_uniform(),
            self.program.fs_spec_uniform(),
        ]
        .map(|spec| match spec {
            Some(spec) => numeric.get(usize::from(spec.word)).map(|v| v.to_bits()),
            None => Some(0),
        });
        Some((mask, vertex?, fragment?))
    }
    fn try_cached_specialize(&self, key: SpecKey) -> Option<Option<SpecVariant>> {
        let mut cache = lock(&self.spec_variants);
        let idx = cache.iter().position(|(k, _)| *k == key)?;
        let entry = cache.remove(idx);
        let result = entry.1.clone();
        cache.push(entry);
        Some(result)
    }
    fn specialize(&self, key: SpecKey) -> Option<SpecVariant> {
        {
            let mut cache = lock(&self.spec_variants);
            if let Some(idx) = cache.iter().position(|(k, _)| *k == key) {
                let entry = cache.remove(idx);
                let result = entry.1.clone();
                cache.push(entry);
                return result;
            }
        }
        let (spec_mask, vs_bits, fs_bits) = key;
        let guards = self.program.uniform_guards();
        let mut gvs = graphics::compile_general_shader(Stage::Vertex, &self.sources[0]).ok()?;
        let mut gfs = graphics::compile_general_shader(Stage::Fragment, &self.sources[1]).ok()?;
        if self.pair.is_some() {
            gfs.keep_apart(&gvs);
        }
        gvs.enable_fast_opt();
        gfs.enable_fast_opt();
        if !guards.is_empty() {
            gfs.set_guard_outcomes(guards, spec_mask);
        }
        if let Some(vs_spec) = self.program.vs_spec_uniform() {
            gvs.set_vs_const_specs(vec![(vs_spec.vs_uniform_idx, vs_spec.unsigned, vs_bits)]);
        }
        if let Some(fs_spec) = self.program.fs_spec_uniform() {
            gfs.set_vs_const_specs(vec![(fs_spec.vs_uniform_idx, fs_spec.unsigned, fs_bits)]);
        }
        let mut slots = [("", 0, 0); 8];
        for (dest, (slot, index, name)) in slots.iter_mut().zip(self.program.indexed_targets()) {
            *dest = (name, u32::from(slot), u32::from(index));
        }
        let compiled = graphics::link_with_indexed_targets(
            &gvs,
            &gfs,
            0,
            &slots[..self.program.indexed_targets().len()],
            1,
        )
        .ok()?;
        let build = || -> Option<SpecVariant> {
            if !compiled.blocks().blocks.is_empty()
                || compiled.sampler_count() > MAX_SAMPLERS
                || !compiled
                    .indexed_targets()
                    .eq(self.program.indexed_targets())
            {
                return None;
            }
            if compiled.uniform_words() > 0 && self.program.uniform_words() == 0 {
                return None;
            }
            let mut word_map = vec![0u16; compiled.uniform_words()];
            for cu in compiled.uniforms() {
                let bu = self.program.uniforms().iter().find(|u| u.name == cu.name)?;
                let len = usize::from(cu.components) * usize::from(cu.array_len);
                let blen = usize::from(bu.components) * usize::from(bu.array_len);
                if len != blen
                    || usize::from(cu.word) + len > word_map.len()
                    || usize::from(bu.word) + len > self.program.uniform_words()
                {
                    return None;
                }
                for k in 0..len {
                    word_map[usize::from(cu.word) + k] = bu.word + k as u16;
                }
            }
            let mut sampler_map = [0; MAX_SAMPLERS];
            for (si, slot) in sampler_map
                .iter_mut()
                .enumerate()
                .take(compiled.sampler_count())
            {
                let sname = compiled.sampler_at(si)?;
                let bi = (0..self.program.sampler_count())
                    .find(|&j| self.program.sampler_at(j) == Some(sname))?;
                *slot = bi as u8;
            }
            let mut all_locations = [0; MAX_INPUTS];
            let base_attrs = self.program.general_attributes();
            for (ai, a) in compiled.general_attributes().iter().enumerate() {
                let same = |b: &graphics::Attribute| b.name == a.name && b.column == a.column;
                let bi = base_attrs.iter().position(same)?;
                all_locations[ai] = self.all_locations[bi];
            }
            let locations = [
                all_locations[0],
                all_locations[1],
                all_locations[2],
                all_locations[3],
            ];
            let word_len = word_map.len();
            let mut word_runs: Vec<(u16, u16)> = Vec::new();
            for &w in &word_map {
                if let Some(last) = word_runs.last_mut()
                    && last.0.checked_add(last.1) == Some(w)
                    && last.1 < u16::MAX
                {
                    last.1 += 1;
                } else {
                    word_runs.push((w, 1));
                }
            }
            Some(SpecVariant {
                program: Arc::new(compiled),
                word_len,
                word_runs: Arc::from(word_runs),
                sampler_map,
                locations,
                all_locations,
            })
        };
        let built = build();
        let mut cache = lock(&self.spec_variants);
        if let Some(idx) = cache.iter().position(|(k, _)| *k == key) {
            let entry = cache.remove(idx);
            let result = entry.1.clone();
            cache.push(entry);
            return result;
        }
        if cache.len() >= SPEC_VARIANTS_CAP {
            cache.remove(0);
        }
        cache.push((key, built.clone()));
        built
    }
}

struct Values {
    bindings: [u32; blocks::COMBINED],
    numeric: Vec<f32>,
    samplers: SamplerUnits,
    snapshot: Option<Arc<[f32]>>,
    draws_since_change: u8,
    /// Counts all changes, for the programs of pipelines that have the values
    /// of this one too.
    changes: u32,
    /// The changes of the programs that these values come from.
    seen: [Option<u32>; 2],
}
#[inline]
fn f32_slices_bits_eq(a: &[f32], b: &[f32]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return true;
    }
    if a[0].to_bits() != b[0].to_bits() {
        return false;
    }
    let bytes = std::mem::size_of_val(a);
    // SAFETY: `f32` has no padding bytes and `a.len() == b.len()`.
    unsafe {
        std::slice::from_raw_parts(a.as_ptr().cast::<u8>(), bytes)
            == std::slice::from_raw_parts(b.as_ptr().cast::<u8>(), bytes)
    }
}

impl Values {
    #[inline]
    fn mark_dirty(&mut self) {
        self.snapshot = None;
        self.draws_since_change = 0;
        self.changes = self.changes.wrapping_add(1);
    }
    #[inline]
    /// `grows` if the caller adds more words.
    fn capture(&mut self, needed: usize, grows: bool) -> Result<SmallValues> {
        if grows {
            SmallValues::from_slice_cap(&self.numeric, needed)
        } else {
            self.capture_shared(needed)
        }
    }
    #[inline]
    fn capture_shared(&mut self, needed: usize) -> Result<SmallValues> {
        let len = self.numeric.len();
        if needed <= 8 && len <= 8 {
            return SmallValues::from_slice_cap(&self.numeric, needed);
        }
        if needed == len {
            if let Some(snap) = &self.snapshot {
                return Ok(SmallValues::Shared(snap.clone()));
            }
            if self.draws_since_change >= 1 {
                let snap: Arc<[f32]> = Arc::from(self.numeric.as_slice());
                self.snapshot = Some(snap.clone());
                return Ok(SmallValues::Shared(snap));
            }
            self.draws_since_change = 1;
        }
        SmallValues::from_slice_cap(&self.numeric, needed)
    }
}
#[derive(Clone)]
pub(super) enum Installed {
    Linked(Arc<Executable>),
    /// A form of compute shader that the general compiler does not know.
    Special(Arc<ComputeProgram>),
}
/// The program that another one has replaced for a moment.
pub(super) struct ProgramInUse(Option<(u32, Installed)>);
impl Installed {
    fn linked(&self) -> Result<&Executable> {
        match self {
            Self::Linked(bin) => Ok(bin),
            Self::Special(_) => Err(INVALID_OPERATION),
        }
    }
    /// The same for draws.
    fn graphics(&self) -> Result<&Executable> {
        let drawing = |bin: &&Executable| bin.program.kernel().is_none();
        self.linked().ok().filter(drawing).ok_or(INVALID_OPERATION)
    }
    pub(super) fn local_size(&self) -> Option<[u32; 3]> {
        match self {
            Self::Linked(bin) => bin.program.kernel().map(|kernel| kernel.local_size),
            Self::Special(bin) => Some(bin.local),
        }
    }
}
#[derive(Default)]
pub struct Link {
    attached: Vec<u32>,
    // A binding request affects future links only. Installed programs and
    // their pending draws retain the resolved slots of their own generation.
    bindings: super::interface::Bindings,
    outputs: super::fragment::Bindings,
    feedback: super::feedback_program::Request,
    pub(super) feedback_separate: bool,
    active_feedback: Arc<AtomicUsize>,
    pub(super) validated: bool,
    /// Hints of the application, which it can read back.
    pub(super) retrievable: bool,
    pub(super) separable: bool,
    installed: usize,
    pub deleted: bool,
    pub log: String,
    executable: Option<Installed>,
}
impl Link {
    fn expired(&self) -> bool {
        self.deleted && self.installed == 0 && self.active_feedback.load(Ordering::Acquire) == 0
    }
    pub fn linked(&self) -> bool {
        self.executable.is_some()
    }
    pub fn shaders(&self) -> &[u32] {
        &self.attached
    }
    fn generation(&self) -> Option<&Geometry> {
        self.executable
            .as_ref()?
            .graphics()
            .ok()?
            .geometry
            .as_deref()
    }
    pub(super) fn patches(&self) -> Option<&Patches> {
        self.generation()?.patches.as_ref()
    }
    pub(super) fn geometry_shader(&self) -> Option<&g31_compiler::glsl::geometry::Shader> {
        self.generation()?.shader.as_deref()
    }
    pub(super) fn geometry_parameter(&self, pname: u32) -> Result<i32> {
        let gs = self.geometry_shader().ok_or(INVALID_OPERATION)?;
        Ok(match pname {
            0x8916 => gs.max_vertices as i32,
            0x8917 => match gs.input_vertices {
                1 => 0,
                2 => 1,
                _ => 4,
            },
            0x8918 => match gs.output_vertices {
                1 => 0,
                2 => 3,
                _ => 5,
            },
            0x887f => gs.invocations as i32,
            _ => return Err(INVALID_OPERATION),
        })
    }
    pub fn binary(&self) -> Result<&Program> {
        Ok(&self
            .executable
            .as_ref()
            .ok_or(INVALID_OPERATION)?
            .linked()?
            .program)
    }
    /// A compute shader of a form that only the driver knows.
    pub(super) fn special(&self) -> Option<&ComputeProgram> {
        match &self.executable {
            Some(Installed::Special(bin)) => Some(bin),
            _ => None,
        }
    }
    /// What the program has if it is one of a compute shader.
    pub(super) fn kernel(&self) -> Option<&graphics::Kernel> {
        self.binary().ok()?.kernel()
    }
    pub(super) fn local_size(&self) -> Option<[u32; 3]> {
        self.executable.as_ref()?.local_size()
    }
    /// The only stage of a program that has one for draws.
    pub(super) fn alone(&self) -> Option<Stage> {
        match self.executable.as_ref()? {
            Installed::Linked(bin) => bin.alone,
            Installed::Special(_) => None,
        }
    }
    pub fn attribute(&self, name: &[u8]) -> Result<Option<i32>> {
        if self.local_size().is_some() {
            return Ok(None);
        }
        let executable = self
            .executable
            .as_ref()
            .ok_or(INVALID_OPERATION)?
            .linked()?;
        Ok(super::interface::attributes(&executable.program)
            .find(|a| a.name.as_bytes() == name)
            .map(|a| {
                // The first column of a matrix may be unused.
                let attributes = executable.program.general_attributes();
                let column = attributes.get(a.index).map_or(0, |a| a.column);
                (executable.all_locations[a.index] - column) as i32
            })
            .filter(|&slot| slot != super::VERTEX_NUMBER as i32))
    }
    pub(super) fn uniform_value(&self, location: i32) -> Result<UniformValue> {
        let binary = self.executable.as_ref().ok_or(INVALID_OPERATION)?;
        if let Installed::Special(bin) = binary {
            return bin.value(location);
        }
        let bin = binary.linked()?;
        let location = bin.places.own(location).ok_or(INVALID_OPERATION)?;
        if location < 0 {
            return Err(INVALID_OPERATION);
        }
        let elem = ((location as u32) >> 16) as usize;
        let index = ((location as u32) & 0xffff) as usize;
        let values = lock(&bin.values);
        if elem == 0
            && let Some(ordinal) = index.checked_sub(bin.uniform_fast.len())
            && ordinal < bin.program.sampler_count()
        {
            return Ok(UniformValue::Sampler(values.samplers[ordinal]));
        }
        let images = super::interface::images(&bin.program);
        let image = index.checked_sub(bin.uniform_fast.len() + bin.program.sampler_count());
        if let Some(image) = image.and_then(|i| images.get(i))
            && elem == 0
        {
            return Ok(UniformValue::Sampler(image.binding as i32));
        }
        let u = bin.program.public_uniforms().get(index);
        let u = u.ok_or(INVALID_OPERATION)?;
        if u.name.starts_with("gl_") || elem >= usize::from(u.array_len) {
            return Err(INVALID_OPERATION);
        }
        let count = usize::from(u.components);
        let start = usize::from(u.word) + elem * count;
        if count == 1 {
            match u.scalar {
                g31_compiler::graphics::blocks::Scalar::Int => {
                    return Ok(UniformValue::Int(values.numeric[start].to_bits() as i32));
                }
                g31_compiler::graphics::blocks::Scalar::Uint => {
                    return Ok(UniformValue::Uint(values.numeric[start].to_bits()));
                }
                _ => {}
            }
        }
        let mut out = [0.; 16];
        out[..count].copy_from_slice(&values.numeric[start..start + count]);
        use g31_compiler::graphics::blocks::Scalar;
        if matches!(u.scalar, Scalar::Int | Scalar::Uint) {
            let signed = u.scalar == Scalar::Int;
            for v in &mut out[..count] {
                let word = v.to_bits();
                *v = if signed {
                    word as i32 as f32
                } else {
                    word as f32
                };
            }
        }
        Ok(UniformValue::Numeric(out, count))
    }
}

pub(super) enum UniformValue {
    Numeric([f32; 16], usize),
    Sampler(i32),
    Int(i32),
    Uint(u32),
}

#[derive(Default)]
pub struct Objects {
    pub(super) labels: super::debug::Labels,
    pub(super) lists: super::legacy::Lists,
    pub(super) buffers: super::vertex::Names,
    pub(super) textures: super::texture::Names,
    pub(super) renderbuffers: super::framebuffer::Buffers,
    sweep_pending: Arc<AtomicBool>,
    last: u32,
    shaders: super::FastMap<Shader>,
    programs: super::FastMap<Link>,
}
// An active object can be paused and unbound. Keep the program name and
// its attached shaders alive in that case, even across shared contexts.
pub(super) struct FeedbackHold {
    group: Weak<Mutex<Objects>>,
    active: Arc<AtomicUsize>,
    pending: Arc<AtomicBool>,
    name: u32,
}
impl Drop for FeedbackHold {
    fn drop(&mut self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1
            && let Some(group) = self.group.upgrade()
        {
            if let Ok(mut table) = group.try_lock() {
                table.collect(self.name);
            } else {
                // Object teardown may itself hold the table. A zero-count
                // deleted name is invisible immediately and swept on allocation.
                self.pending.store(true, Ordering::Release);
            }
        }
    }
}
static PROGRAM_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Objects {
    fn name(&mut self) -> Result<u32> {
        if self.sweep_pending.swap(false, Ordering::AcqRel) {
            while let Some(name) = self
                .programs
                .iter()
                .find_map(|(&id, p)| p.expired().then_some(id))
            {
                self.collect(name);
            }
        }
        self.last = self.last.checked_add(1).ok_or(OUT_OF_MEMORY)?;
        Ok(self.last)
    }
    pub fn shader(&self, name: u32) -> Result<&Shader> {
        self.shaders.get(&name).ok_or_else(|| {
            if self.programs.contains_key(&name) {
                INVALID_OPERATION
            } else {
                INVALID_VALUE
            }
        })
    }
    pub fn shader_mut(&mut self, name: u32) -> Result<&mut Shader> {
        self.shaders.get_mut(&name).ok_or_else(|| {
            if self.programs.contains_key(&name) {
                INVALID_OPERATION
            } else {
                INVALID_VALUE
            }
        })
    }
    pub fn program(&self, name: u32) -> Result<&Link> {
        self.programs
            .get(&name)
            .filter(|p| !p.expired())
            .ok_or_else(|| {
                if self.shaders.contains_key(&name) {
                    INVALID_OPERATION
                } else {
                    INVALID_VALUE
                }
            })
    }
    pub(super) fn program_mut(&mut self, name: u32) -> Result<&mut Link> {
        self.program(name)?;
        self.programs.get_mut(&name).ok_or(INVALID_VALUE)
    }
    pub fn new_shader(&mut self, stage: Stage) -> Result<u32> {
        self.create_shader(ShaderKind::Graphics(stage))
    }
    pub(super) fn create_shader(&mut self, stage: ShaderKind) -> Result<u32> {
        self.shaders.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        let id = self.name()?;
        self.shaders.insert(
            id,
            Shader {
                stage,
                source: Arc::from(""),
                compiled: None,
                geometry: None,
                control: None,
                evaluation: None,
                refs: 0,
                deleted: false,
                log: String::new(),
            },
        );
        Ok(id)
    }
    pub fn new_program(&mut self) -> Result<u32> {
        self.programs.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        let id = self.name()?;
        self.programs.insert(id, Link::default());
        Ok(id)
    }
    pub fn bind_attribute(&mut self, p: u32, index: u32, name: &[u8]) -> Result<()> {
        self.program(p)?;
        self.programs
            .get_mut(&p)
            .unwrap()
            .bindings
            .bind(index, name)
    }
    pub(super) fn bind_output(&mut self, p: u32, slot: u32, index: u32, name: &[u8]) -> Result<()> {
        self.program(p)?;
        self.programs
            .get_mut(&p)
            .unwrap()
            .outputs
            .bind(slot, index, name)
    }
    pub(super) fn feedback_request(
        &mut self,
        p: u32,
        request: super::feedback_program::Request,
    ) -> Result<()> {
        self.program(p)?;
        self.programs.get_mut(&p).unwrap().feedback = request;
        Ok(())
    }
    pub(super) fn validate(&mut self, name: u32) -> Result<()> {
        self.program(name)?;
        let p = self.programs.get_mut(&name).unwrap();
        // A pair consists only of normalized sampler2D uniforms. The two
        // uniforms may name the same unit, but both units must exist.
        p.validated = false;
        p.log.clear();
        if p.special().is_some() {
            p.validated = true;
        } else if let Some(Installed::Linked(bin)) = &p.executable {
            if lock(&bin.values).samplers[..bin.program.sampler_count()]
                .iter()
                .any(|&unit| unit as usize >= super::texture::UNITS)
            {
                p.log
                    .push_str("sampler refers to an unavailable texture unit");
            } else {
                p.validated = true;
            }
        } else {
            p.log.push_str("program has no linked executable");
        }
        Ok(())
    }
    pub fn attach(&mut self, p: u32, s: u32, client: Client) -> Result<()> {
        let attached = &self.program(p)?.attached;
        let stage = self.shader(s)?.stage;
        if attached.contains(&s)
            || (client == Client::Es && attached.iter().any(|id| self.shaders[id].stage == stage))
        {
            return Err(INVALID_OPERATION);
        }
        let list = &mut self.programs.get_mut(&p).unwrap().attached;
        list.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        list.push(s);
        self.shaders.get_mut(&s).unwrap().refs += 1;
        Ok(())
    }
    pub fn detach(&mut self, p: u32, s: u32) -> Result<()> {
        self.shader(s)?;
        let pos = self
            .program(p)?
            .attached
            .iter()
            .position(|&id| id == s)
            .ok_or(INVALID_OPERATION)?;
        self.programs.get_mut(&p).unwrap().attached.remove(pos);
        self.release_shader(s);
        Ok(())
    }
    fn release_shader(&mut self, s: u32) {
        let Some(shader) = self.shaders.get_mut(&s) else {
            return;
        };
        shader.refs -= 1;
        if shader.refs == 0 && shader.deleted {
            self.shaders.remove(&s);
        }
    }
    pub fn delete_shader(&mut self, s: u32) -> Result<()> {
        if s != 0 {
            let sh = self.shader_mut(s)?;
            sh.deleted = true;
            if sh.refs == 0 {
                self.shaders.remove(&s);
            }
        }
        Ok(())
    }
    pub fn delete_program(&mut self, p: u32) -> Result<()> {
        if p != 0 {
            self.program(p)?;
            self.programs.get_mut(&p).unwrap().deleted = true;
            PROGRAM_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            self.collect(p)
        }
        Ok(())
    }
    fn collect(&mut self, p: u32) {
        if self.programs.get(&p).is_some_and(Link::expired)
            && let Some(program) = self.programs.remove(&p)
        {
            for s in program.attached {
                self.release_shader(s)
            }
        }
    }
    fn link_stages(&self, p: u32, options: &Binding) -> std::result::Result<Stages, String> {
        let options = Options::of(options);
        let ids = &self.programs[&p].attached;
        let feedback = &self.programs[&p].feedback;
        let gs = ids
            .iter()
            .map(|s| &self.shaders[s])
            .find(|s| s.stage == ShaderKind::Geometry);
        let patches = ids.iter().any(|id| {
            matches!(
                self.shaders[id].stage,
                ShaderKind::Control | ShaderKind::Evaluation
            )
        });
        if patches && ids.len() != 4 + usize::from(gs.is_some()) {
            return Err(
                "tessellation requires vertex, control, evaluation and fragment stages".into(),
            );
        }
        if !patches && gs.is_some() && ids.len() != 3 {
            return Err("geometry programs need vertex, geometry and fragment stages".into());
        }
        let separable = self.programs[&p].separable;
        let incomplete = ids.len() != 1 || feedback.empty() && !separable;
        if !patches && gs.is_none() && ids.len() != 2 && incomplete {
            return Err("expected one vertex and one fragment shader".into());
        }
        let source = |stage| {
            let shader = ids
                .iter()
                .map(|s| &self.shaders[s])
                .find(|s| s.stage == ShaderKind::Graphics(stage))
                .ok_or_else(|| format!("missing {stage:?} shader"))?;
            let source = shader.compiled.clone();
            source.ok_or_else(|| format!("{stage:?} shader is not compiled"))
        };
        let only = (ids.len() == 1).then(|| self.shaders[&ids[0]].stage);
        let a = match only {
            Some(ShaderKind::Graphics(Stage::Fragment)) if separable => Arc::from(""),
            _ => source(Stage::Vertex)?,
        };
        if patches || gs.is_some() {
            let vertex = options.stage(Stage::Vertex, &a)?;
            let shader = gs
                .map(|g| {
                    g.geometry
                        .clone()
                        .ok_or_else(|| "geometry shader is not compiled".to_owned())
                })
                .transpose()?;
            let patches = if patches {
                let control = ids
                    .iter()
                    .find_map(|id| self.shaders[id].control.clone())
                    .ok_or("missing compiled tessellation control shader")?;
                let evaluation = ids
                    .iter()
                    .find_map(|id| self.shaders[id].evaluation.clone())
                    .ok_or("missing compiled tessellation evaluation shader")?;
                Some(Patches::link(control, evaluation, shader.as_deref())?)
            } else {
                None
            };
            let b = source(Stage::Fragment)?;
            let fragment = options.stage(Stage::Fragment, &b)?;
            let bindings = self.programs[&p].outputs.requests()?;
            let names = feedback.names()?;
            let (vertex, program) = if let Some(gs) = &shader {
                graphics::link_geometry(
                    &vertex,
                    gs,
                    &fragment,
                    &bindings,
                    &names,
                    !feedback.separate,
                )
            } else {
                let tess = patches.as_ref().ok_or("no post-vertex stage")?;
                graphics::link_evaluation(
                    &vertex,
                    &tess.evaluation,
                    &fragment,
                    &bindings,
                    &names,
                    !feedback.separate,
                )
            }
            .map_err(|d| d.to_string())?;
            return Ok(Stages {
                program: Arc::new(program),
                sources: [a, b],
                geometry: Some(Arc::new(Geometry {
                    shader,
                    patches,
                    vertex,
                })),
            });
        }
        let outputs = self.programs[&p].outputs.requests()?;
        let names = feedback.names()?;
        let b = match only {
            Some(_) if !a.is_empty() => Arc::from(""),
            _ => source(Stage::Fragment)?,
        };
        let sources = [a, b];
        let program = if names.is_empty() && self.programs[&p].executable.is_none() {
            options.shared(&sources, &outputs, false)?
        } else {
            let how = [feedback.separate, false];
            Arc::new(options.link(sources.each_ref().map(|s| &**s), &outputs, &names, how)?)
        };
        Ok(Stages {
            program,
            sources,
            geometry: None,
        })
    }
}
pub type Group = Arc<Mutex<Objects>>;
pub struct Binding {
    pub(super) owner: super::vertex::handoff::others::Owner,
    pub(super) legacy: super::legacy::State,
    pub(super) compatibility: bool,
    pub(super) batch_encoder: Option<g31_linux::BatchEncoder>,
    pub(super) batch_pool: Option<g31_linux::BatchPool>,
    /// How its own passes use the device.
    pub(super) pass_views: g31_linux::PassViews,
    pub(super) fbo_worker_pools: [Option<g31_linux::BatchPool>; 4],
    pub(super) fbo_large_lane: u8,
    pub(super) clear_pool: bool,
    pub(super) clear_work: bool,
    pub(super) clip_budget: bool,
    pub(super) corner_budget: bool,
    pub(super) adapt_budget: bool,
    pub(super) general_ubo_gather: bool,
    pub(super) staged_discard: bool,
    pub(super) staged_tint: bool,
    pub(super) mesh_alu: bool,
    pub(super) fast_opt: bool,
    pub(super) fragment_alu: graphics::FragmentAlu,
    pub(super) sample_alu: graphics::SampleAlu,
    pub(super) probe_trig: bool,
    pub(super) trig: Option<graphics::TrigTable>,
    pub(super) packed_triangles: bool,
    pub(super) packed_arrays: bool,
    pub(super) mesh_lists: bool,
    pub(super) indexed_lists: bool,
    pub(super) trace_lists: bool,
    pub(super) forward_pixels: bool,
    pub(super) force_tile_rows: bool,
    pub(super) tile_row_limit: Option<std::num::NonZeroU32>,
    pub(super) retain_passes: bool,
    pub(super) continue_passes: bool,
    pub(super) band_passes: bool,
    pub(super) fbo_handoff: super::vertex::handoff::Mode,
    pub(super) prune_atomic_copies: bool,
    pub(super) inputs: super::vertex::Inputs,
    pub(super) textures: super::texture::Units,
    pub(super) pack: super::pack::Pack,
    pub(super) frames: super::framebuffer::Bindings,
    pub(super) raster: super::raster::State,
    pub(super) clip_mask: u8,
    pub(super) clear_color: [f32; 4],
    pub(super) hints: super::queries::Hints,
    pub(super) debug: super::debug::State,
    /// `GL_CONTEXT_FLAGS`
    pub(super) flags: u32,
    /// Whether `glGetGraphicsResetStatus` says that the context is lost.
    pub(super) reports_resets: bool,
    pub objects: Group,
    pub client: Client,
    pub(super) patch_vertices: u32,
    /// The program in use, or with the number zero what the bound pipeline
    /// draws with.
    bound: Option<(u32, Installed)>,
    bound_epoch: u64,
    pub(super) pipelines: pipelines::Pipelines,
    pub(super) gl_pinned_non_irq: Option<bool>,
    spec_mru: std::cell::RefCell<Option<Box<[Option<SpecMruEntry>; SPEC_MRU_SLOTS]>>>,
    pub(super) repeat: repeat::Repeat,
}
static VALUES_POOL: std::sync::LazyLock<Mutex<Vec<Vec<f32>>>> =
    std::sync::LazyLock::new(|| Mutex::new(Vec::new()));

#[derive(Clone, Debug)]
pub enum SmallValues {
    Inline { buf: [f32; 8], len: u8 },
    Heap(Vec<f32>),
    Shared(Arc<[f32]>),
}

impl Default for SmallValues {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallValues {
    #[inline]
    pub fn gather_from_runs(src: &[f32], total_len: usize, runs: &[(u16, u16)]) -> Result<Self> {
        if total_len <= 8 {
            let mut buf = [0.0f32; 8];
            let mut pos = 0usize;
            for &(start, len) in runs {
                let s = usize::from(start);
                let l = usize::from(len);
                buf[pos..pos + l].copy_from_slice(&src[s..s + l]);
                pos += l;
            }
            return Ok(Self::Inline {
                buf,
                len: total_len as u8,
            });
        }
        let mut v = take_values_vec(total_len)?;
        for &(start, len) in runs {
            let s = usize::from(start);
            let l = usize::from(len);
            v.extend_from_slice(&src[s..s + l]);
        }
        Ok(Self::Heap(v))
    }

    #[inline]
    pub fn from_slice_cap(src: &[f32], needed: usize) -> Result<Self> {
        let cap = needed.max(src.len());
        if cap <= 8 {
            let mut buf = [0.0f32; 8];
            buf[..src.len()].copy_from_slice(src);
            return Ok(Self::Inline {
                buf,
                len: src.len() as u8,
            });
        }
        let mut v = take_values_vec(cap)?;
        v.extend_from_slice(src);
        Ok(Self::Heap(v))
    }

    #[inline]
    pub const fn new() -> Self {
        Self::Inline {
            buf: [0.0; 8],
            len: 0,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
            Self::Shared(a) => a,
        }
    }

    /// Whether these are the same bits.
    #[inline]
    pub fn same(&self, other: &Self) -> bool {
        if let (Self::Shared(a), Self::Shared(b)) = (self, other)
            && Arc::ptr_eq(a, b)
        {
            return true;
        }
        let (a, b) = (self.as_slice(), other.as_slice());
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if let Self::Shared(a) = self {
            let v = a.to_vec();
            *self = Self::Heap(v);
        }
        match self {
            Self::Inline { buf, len } => &mut buf[..usize::from(*len)],
            Self::Heap(v) => v.as_mut_slice(),
            Self::Shared(_) => unreachable!(),
        }
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => v.capacity().saturating_mul(std::mem::size_of::<f32>()),
            Self::Shared(a) => a.len().saturating_mul(std::mem::size_of::<f32>()),
        }
    }

    #[inline]
    pub fn push(&mut self, value: f32) {
        if let Self::Shared(a) = self {
            let mut v = Vec::with_capacity(a.len() + 1);
            v.extend_from_slice(a);
            v.push(value);
            *self = Self::Heap(v);
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < buf.len() {
                    buf[n] = value;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(32);
                    v.extend_from_slice(buf);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
            Self::Shared(_) => unreachable!(),
        }
    }

    #[inline]
    pub fn extend_from_slice(&mut self, values: &[f32]) {
        if let Self::Shared(a) = self {
            let mut v = Vec::with_capacity(a.len() + values.len());
            v.extend_from_slice(a);
            v.extend_from_slice(values);
            *self = Self::Heap(v);
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n + values.len() <= buf.len() {
                    buf[n..n + values.len()].copy_from_slice(values);
                    *len = (n + values.len()) as u8;
                } else {
                    let mut v = Vec::with_capacity(n + values.len());
                    v.extend_from_slice(&buf[..n]);
                    v.extend_from_slice(values);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.extend_from_slice(values),
            Self::Shared(_) => unreachable!(),
        }
    }

    pub fn resize(&mut self, new_len: usize, value: f32) {
        if let Self::Shared(a) = self {
            let mut v = a.to_vec();
            v.resize(new_len, value);
            *self = Self::Heap(v);
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if new_len <= buf.len() {
                    if new_len > n {
                        buf[n..new_len].fill(value);
                    }
                    *len = new_len as u8;
                } else {
                    let mut v = Vec::with_capacity(new_len);
                    v.extend_from_slice(&buf[..n]);
                    v.resize(new_len, value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.resize(new_len, value),
            Self::Shared(_) => unreachable!(),
        }
    }
}

impl std::ops::Deref for SmallValues {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for SmallValues {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a SmallValues {
    type Item = &'a f32;
    type IntoIter = std::slice::Iter<'a, f32>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl PartialEq for SmallValues {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> PartialEq<[f32; N]> for SmallValues {
    fn eq(&self, other: &[f32; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<&[f32]> for SmallValues {
    fn eq(&self, other: &&[f32]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<f32>> for SmallValues {
    fn eq(&self, other: &Vec<f32>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<SmallValues> for [f32] {
    fn eq(&self, other: &SmallValues) -> bool {
        self == other.as_slice()
    }
}

impl From<Vec<f32>> for SmallValues {
    fn from(v: Vec<f32>) -> Self {
        if v.len() <= 8 {
            let mut s = Self::new();
            s.extend_from_slice(&v);
            s
        } else {
            Self::Heap(v)
        }
    }
}

std::thread_local! {
    static TLS_VALUES_POOL: std::cell::RefCell<Vec<Vec<f32>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn take_values_vec(needed: usize) -> Result<Vec<f32>> {
    if needed <= 4096 {
        let hit = TLS_VALUES_POOL
            .try_with(|cell| {
                let mut tls = cell.borrow_mut();
                if let Some(pos) = tls.iter().rposition(|v| v.capacity() >= needed) {
                    let mut v = tls.swap_remove(pos);
                    v.clear();
                    return Some(v);
                }
                if tls.len() < 128
                    && let Ok(mut pool) = VALUES_POOL.try_lock()
                    && !pool.is_empty()
                {
                    let take = pool.len().min(128 - tls.len());
                    let start = pool.len() - take;
                    tls.extend(pool.drain(start..));
                    drop(pool);
                    if let Some(pos) = tls.iter().rposition(|v| v.capacity() >= needed) {
                        let mut v = tls.swap_remove(pos);
                        v.clear();
                        return Some(v);
                    }
                }
                None
            })
            .ok()
            .flatten();
        if let Some(v) = hit {
            return Ok(v);
        }
    }
    let alloc_cap = if needed <= 128 { 128 } else { needed };
    let mut v = Vec::new();
    v.try_reserve_exact(alloc_cap).map_err(|_| OUT_OF_MEMORY)?;
    Ok(v)
}

fn take_values_buf(needed: usize) -> Result<SmallValues> {
    if needed <= 8 {
        return Ok(SmallValues::new());
    }
    Ok(SmallValues::Heap(take_values_vec(needed)?))
}

/// Program and textures of a draw. Later draws share them as long as nothing
/// changes that they come from.
pub struct Source {
    pub program: Arc<Program>,
    pub(super) locations: [u8; 4],
    pub(super) all_locations: Locations,
    pub(super) texture: Option<super::texture::Sample>,
    pub(super) second_texture: Option<Box<super::texture::Sample>>,
    pub(super) extra_textures: Vec<super::texture::Sample>,
    // Count-only samplerBuffer programs require no sampled image.
    pub(super) texel_extent: Option<u32>,
}

impl Source {
    pub(super) fn textures(&self) -> impl Iterator<Item = &super::texture::Sample> {
        let second = self.second_texture.as_deref();
        self.texture
            .iter()
            .chain(second)
            .chain(&self.extra_textures)
    }
    pub(super) fn hash(&self) -> usize {
        let program = Arc::as_ptr(&self.program) as usize >> 4;
        self.textures().fold(program, |h, sample| {
            h.wrapping_mul(0x9e37_79b1) ^ sample.address() >> 4
        })
    }
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.program, &other.program)
            && self.locations == other.locations
            && self.all_locations == other.all_locations
            && self.texel_extent == other.texel_extent
            && self.textures().count() == other.textures().count()
            && self
                .textures()
                .zip(other.textures())
                .all(|(a, b)| a.address() == b.address())
    }
}

pub struct Recorded {
    pub(super) source: Arc<Source>,
    pub values: SmallValues,
}

impl Recorded {
    pub(super) fn new(source: Source, values: SmallValues) -> Self {
        Self {
            source: Arc::new(source),
            values,
        }
    }
}

impl std::ops::Deref for Recorded {
    type Target = Source;
    #[inline]
    fn deref(&self) -> &Source {
        &self.source
    }
}

impl Drop for Recorded {
    fn drop(&mut self) {
        if let SmallValues::Heap(v) = &mut self.values
            && v.capacity() > 0
            && v.capacity() <= 4096
        {
            let mut recycled = std::mem::take(v);
            recycled.clear();
            let spilled = TLS_VALUES_POOL
                .try_with(|cell| {
                    let mut tls = cell.borrow_mut();
                    tls.push(recycled);
                    if tls.len() >= 64
                        && let Ok(mut pool) = VALUES_POOL.try_lock()
                    {
                        let room = 1024usize.saturating_sub(pool.len());
                        let mv = room.min(48).min(tls.len());
                        if mv > 0 {
                            let start = tls.len() - mv;
                            pool.extend(tls.drain(start..));
                        } else if tls.len() > 128 {
                            tls.truncate(128);
                        }
                    }
                })
                .is_err();
            if spilled {
                // Thread exiting: nothing to retain.
            }
        }
    }
}
impl Binding {
    pub fn new(client: Client, objects: Group) -> Self {
        Self {
            owner: super::vertex::handoff::others::Owner::new(),
            legacy: Default::default(),
            compatibility: false,
            batch_encoder: None,
            batch_pool: None,
            pass_views: Default::default(),
            fbo_worker_pools: [None, None, None, None],
            fbo_large_lane: 0,
            clear_pool: false,
            clear_work: false,
            clip_budget: false,
            corner_budget: false,
            adapt_budget: false,
            general_ubo_gather: false,
            staged_discard: false,
            staged_tint: false,
            mesh_alu: false,
            fast_opt: false,
            fragment_alu: graphics::FragmentAlu::default(),
            sample_alu: graphics::SampleAlu::default(),
            probe_trig: false,
            trig: None,
            packed_triangles: true,
            packed_arrays: false,
            mesh_lists: false,
            indexed_lists: false,
            trace_lists: false,
            forward_pixels: false,
            force_tile_rows: false,
            tile_row_limit: None,
            retain_passes: false,
            continue_passes: false,
            band_passes: false,
            fbo_handoff: super::vertex::handoff::Mode::Off,
            prune_atomic_copies: false,
            inputs: Default::default(),
            textures: Default::default(),
            pack: Default::default(),
            frames: Default::default(),
            raster: Default::default(),
            clip_mask: 0,
            clear_color: [0.; 4],
            hints: Default::default(),
            debug: Default::default(),
            flags: 0,
            reports_resets: false,
            patch_vertices: 3,
            client,
            objects,
            bound: None,
            bound_epoch: 0,
            pipelines: Default::default(),
            gl_pinned_non_irq: None,
            spec_mru: std::cell::RefCell::new(None),
            repeat: Default::default(),
        }
    }
    pub fn current(&self) -> u32 {
        self.bound.as_ref().map_or(0, |v| v.0)
    }
    #[inline]
    pub(super) fn has_geometry(&self) -> bool {
        self.bound
            .as_ref()
            .and_then(|(_, b)| b.graphics().ok())
            .is_some_and(|b| b.geometry.is_some())
    }
    pub(super) fn geometry(&self) -> Option<Arc<Geometry>> {
        self.bound.as_ref()?.1.graphics().ok()?.geometry.clone()
    }
    /// The program that a dispatch runs.
    pub(super) fn compute_program(&self) -> Result<Installed> {
        let found = match &self.bound {
            None | Some((0, _)) => self.pipeline_compute()?,
            Some((_, bin)) => bin.clone(),
        };
        found.local_size().ok_or(INVALID_OPERATION)?;
        Ok(found)
    }
    /// Uniforms and textures for a dispatch, without the words that belong to
    /// the driver.
    pub(super) fn record_dispatch(&self, bin: &Executable) -> Result<Recorded> {
        self.capture_of(bin, true)
    }
    pub(super) fn feedback_program(&self) -> Result<Arc<Program>> {
        let (_, bin) = self.bound.as_ref().ok_or(INVALID_OPERATION)?;
        let p = &bin.graphics()?.program;
        p.feedback().ok_or(INVALID_OPERATION)?;
        Ok(p.clone())
    }
    pub(super) fn hold_feedback(&self) -> Result<FeedbackHold> {
        self.feedback_program()?;
        let name = self.vertex_program();
        let table = lock(&self.objects);
        let active = table.program(name)?.active_feedback.clone();
        active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .map_err(|_| OUT_OF_MEMORY)?;
        Ok(FeedbackHold {
            group: Arc::downgrade(&self.objects),
            active,
            pending: table.sweep_pending.clone(),
            name,
        })
    }
    pub fn link(&mut self, name: u32) -> Result<()> {
        let mut table = lock(&self.objects);
        let link = table.program(name)?;
        if self.inputs.feedback_uses(name) || link.active_feedback.load(Ordering::Acquire) != 0 {
            return Err(INVALID_OPERATION);
        }
        let attached = link.shaders();
        if let Some(compute) = attached
            .iter()
            .map(|s| &table.shaders[s])
            .find(|s| s.stage == ShaderKind::Compute)
        {
            let result = if !link.feedback.empty() {
                Err("transform feedback requires a vertex stage".to_owned())
            } else if attached.len() != 1 || self.client != Client::Es {
                Err("a compute stage must be linked by itself in GLES".to_owned())
            } else {
                compute
                    .compiled
                    .as_ref()
                    .ok_or_else(|| "compute shader is not compiled".to_owned())
                    .and_then(|source| self.link_compute(source))
            };
            let link = table.programs.get_mut(&name).unwrap();
            link.validated = false;
            let epoch = PROGRAM_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
            match result {
                Ok(binary) => {
                    link.feedback_separate = link.feedback.separate;
                    link.log.clear();
                    link.executable = Some(binary.clone());
                    drop(table);
                    self.relink_pipelines(name, &binary);
                    if self.current() == name {
                        self.bound = Some((name, binary));
                        self.bound_epoch = epoch;
                    }
                }
                Err(message) => {
                    link.log = message;
                    link.executable = None;
                }
            }
            return Ok(());
        }
        let result = table.link_stages(name, self).and_then(|stages| {
            let program = &stages.program;
            // GLES 3.2 §7.3 requires both stages in a non-separable
            // graphics program even if rasterization will be discarded.
            let separable = table.programs[&name].separable;
            if self.client == Client::Es && stages.sources[1].is_empty() && !separable {
                return Err("GLES graphics program lacks a fragment shader".into());
            }
            let layout = program.blocks();
            let limit = super::vertex::uniform_binding_limit(self.client);
            if layout.blocks.len() > blocks::COMBINED
                || layout.blocks.iter().any(|b| b.binding >= limit)
                || layout.words.len() > program.uniform_words()
            {
                return Err("invalid uniform block interface or binding".into());
            }
            let shared = shares_locations(&stages.sources[0]);
            let locations = table.programs[&name].bindings.resolve(program, shared)?;
            Ok((stages, locations))
        });
        let link = table.programs.get_mut(&name).unwrap();
        link.validated = false;
        match result {
            Ok((
                Stages {
                    program,
                    sources,
                    geometry,
                },
                locations,
            )) => {
                link.feedback_separate = link.feedback.separate;
                let bin = Executable::new(self, program, sources, geometry, locations, None)?;
                let binary = Installed::Linked(Arc::new(bin));
                link.log.clear();
                link.executable = Some(binary.clone());
                drop(table);
                self.relink_pipelines(name, &binary);
                let epoch = PROGRAM_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
                if self.current() == name {
                    self.bound = Some((name, binary));
                    self.bound_epoch = epoch;
                }
            }
            Err(message) => {
                link.log = message;
                link.executable = None;
                PROGRAM_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        Ok(())
    }
    fn link_compute(&self, source: &Arc<str>) -> std::result::Result<Installed, String> {
        let shader = graphics::compile_general_shader(Stage::Compute, source);
        let general = shader.and_then(|shader| graphics::link_compute(&shader));
        let program = match general {
            Ok(program) => program,
            Err(error) => {
                let special = ComputeProgram::link(source).map_err(|_| error.to_string());
                return special.map(|bin| Installed::Special(Arc::new(bin)));
            }
        };
        let limit = super::vertex::uniform_binding_limit(self.client);
        if program.blocks().blocks.iter().any(|b| b.binding >= limit) {
            return Err("invalid uniform block binding".into());
        }
        let buffers = program.kernel().map_or(&[][..], |kernel| &kernel.buffers);
        let limit = super::vertex::MAX_BINDINGS as u32;
        if buffers.iter().any(|b| b.binding >= limit) {
            return Err("storage block binding exceeds the device limit".into());
        }
        let mut images = super::interface::images(&program).iter();
        if images.any(|image| image.binding >= super::texture::image::LIMIT) {
            return Err("image unit exceeds the device limit".into());
        }
        let sources = [source.clone(), Arc::from("")];
        let locations = [0; MAX_INPUTS];
        let bin = Executable::new(self, Arc::new(program), sources, None, locations, None);
        let bin = bin.map_err(|_| "out of memory")?;
        Ok(Installed::Linked(Arc::new(bin)))
    }
    pub fn use_program(&mut self, p: u32) -> Result<()> {
        if self.inputs.feedback_running() {
            return Err(INVALID_OPERATION);
        }
        let epoch = PROGRAM_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        if p != 0
            && self.bound_epoch == epoch
            && self.bound.as_ref().is_some_and(|(old, _)| *old == p)
        {
            return Ok(());
        }
        let mut table = lock(&self.objects);
        let new = if p == 0 {
            None
        } else {
            let binary = table
                .program(p)?
                .executable
                .as_ref()
                .ok_or(INVALID_OPERATION)?
                .clone();
            if matches!(&binary, Installed::Linked(bin) if bin.needs_compatibility && !self.compatibility)
                || binary.local_size().is_some() && self.client != Client::Es
            {
                return Err(INVALID_OPERATION);
            }
            table.programs.get_mut(&p).unwrap().installed += 1;
            Some((p, binary))
        };
        if let Some((old, _)) = std::mem::replace(&mut self.bound, new)
            && old != 0
        {
            table.programs.get_mut(&old).unwrap().installed -= 1;
            table.collect(old);
        }
        drop(table);
        self.pipelines.stale = false;
        self.restart_pipeline();
        self.bound_epoch = PROGRAM_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        Ok(())
    }
    /// Take `program` for the one in use, until `restore_program`. Nothing but
    /// commands that set uniforms may come in between.
    pub(super) fn exchange_program(&mut self, program: u32) -> Result<ProgramInUse> {
        let binary = lock(&self.objects).program(program)?.executable.clone();
        let binary = binary.ok_or(INVALID_OPERATION)?;
        Ok(ProgramInUse(self.bound.replace((program, binary))))
    }
    pub(super) fn restore_program(&mut self, before: ProgramInUse) {
        self.bound = before.0;
    }
    pub fn uniform(&self, location: i32, values: &[f32]) -> Result<()> {
        self.uniform_array(location, values.len(), 1, values)
    }

    /// Single-lookup fused validation and upload for `glUniform{1..4}fv`,
    /// preserving GL error precedence (`INVALID_OPERATION` before `INVALID_VALUE`
    /// on a null pointer).
    ///
    /// # Safety
    /// When `value` is non-null, it must point to at least `count * width` readable `f32`s.
    #[inline]
    pub unsafe fn uniform_array_ptr(
        &self,
        location: i32,
        width: usize,
        count: usize,
        value: *const f32,
    ) -> Result<()> {
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        if location < 0 {
            return Err(INVALID_OPERATION);
        }
        if let Installed::Special(program) = bin {
            if !(1..=4).contains(&width) || count != 1 {
                return Err(INVALID_OPERATION);
            }
            if value.is_null() {
                return Err(INVALID_VALUE);
            }
            let mut data = [0.0; 4];
            for (index, out) in data[..width].iter_mut().enumerate() {
                // SAFETY: caller guarantees one vector of `width` floats.
                *out = unsafe { value.add(index).read_unaligned() };
            }
            return program.set_float(location, &data[..width]);
        }
        let bin = bin.linked()?;
        let Some(location) = bin.places.own(location) else {
            return Ok(());
        };
        let elem = ((location as u32) >> 16) as usize;
        let idx = ((location as u32) & 0xffff) as usize;
        let u = bin.uniform_fast.get(idx).ok_or(INVALID_OPERATION)?;
        if u.scalar == g31_compiler::graphics::blocks::Scalar::Bool && !value.is_null() {
            // SAFETY: caller guarantees `count * width` readable floats.
            let values = unsafe { std::slice::from_raw_parts(value, count * width) };
            return self.set_booleans(bin, location, width, values);
        }
        if u.builtin
            || u.scalar != g31_compiler::graphics::blocks::Scalar::Float
            || u.columns != 1
            || width != usize::from(u.components)
            || elem >= usize::from(u.array_len)
            || (!u.array && count != 1)
        {
            return Err(INVALID_OPERATION);
        }
        if value.is_null() {
            return Err(INVALID_VALUE);
        }
        let write_elems = count.min(usize::from(u.array_len) - elem);
        let start = usize::from(u.word) + elem * width;
        let n = write_elems * width;
        // SAFETY: caller guarantees `count * width >= n` readable floats.
        let values = unsafe { std::slice::from_raw_parts(value, n) };
        let mut guard = lock(&bin.values);
        let check_eq = guard.snapshot.is_some() || (guard.draws_since_change != 0 && n <= 16);
        let dst = &mut guard.numeric[start..start + n];
        if !check_eq || !f32_slices_bits_eq(dst, values) {
            dst.copy_from_slice(values);
            guard.mark_dirty();
        }
        Ok(())
    }

    /// Direct upload for `glUniformMatrix4fv` (`count >= 1`) avoiding an
    /// intermediate stack copy in the common non-transposed case.
    ///
    /// # Safety
    /// `data` must be non-null and point to `16 * count` readable `f32` values.
    pub unsafe fn uniform_matrix4_ptr(
        &self,
        location: i32,
        count: usize,
        transpose: bool,
        data: *const f32,
    ) -> Result<()> {
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        if location < 0 {
            return Err(INVALID_OPERATION);
        }
        let bin = bin.linked()?;
        let Some(location) = bin.places.own(location) else {
            return Ok(());
        };
        let elem = ((location as u32) >> 16) as usize;
        let idx = ((location as u32) & 0xffff) as usize;
        let u = bin.uniform_fast.get(idx).ok_or(INVALID_OPERATION)?;
        if u.builtin
            || u.scalar != g31_compiler::graphics::blocks::Scalar::Float
            || u.components != 16
            || (!u.array && count > 1)
            || elem >= usize::from(u.array_len)
        {
            return Err(INVALID_OPERATION);
        }
        let write_elems = count.min(usize::from(u.array_len) - elem);
        let start = usize::from(u.word) + elem * 16;
        let mut guard = lock(&bin.values);
        let check_eq =
            guard.snapshot.is_some() || (guard.draws_since_change != 0 && write_elems == 1);
        let dst = &mut guard.numeric[start..start + write_elems * 16];
        if !transpose {
            // SAFETY: caller verified `data` has `16 * count` readable `f32`s.
            let src = unsafe { std::slice::from_raw_parts(data, write_elems * 16) };
            if !check_eq || !f32_slices_bits_eq(dst, src) {
                dst.copy_from_slice(src);
                guard.mark_dirty();
            }
        } else {
            let mut changed = !check_eq;
            for k in 0..write_elems {
                // SAFETY: caller verified `data` has `16 * count` readable `f32`s.
                let mut value = unsafe { data.add(k * 16).cast::<[f32; 16]>().read_unaligned() };
                for i in 0..4 {
                    for j in 0..i {
                        value.swap(i * 4 + j, j * 4 + i);
                    }
                }
                let slot = &mut dst[k * 16..(k + 1) * 16];
                if changed || !f32_slices_bits_eq(slot, &value) {
                    slot.copy_from_slice(&value);
                    changed = true;
                }
            }
            if changed {
                guard.mark_dirty();
            }
        }
        Ok(())
    }

    pub fn uniform_array(
        &self,
        location: i32,
        width: usize,
        count: usize,
        values: &[f32],
    ) -> Result<()> {
        self.uniform_array_inner(location, width, count, values)
    }

    fn uniform_array_inner(
        &self,
        location: i32,
        width: usize,
        count: usize,
        values: &[f32],
    ) -> Result<()> {
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        if location < 0 {
            return Err(INVALID_OPERATION);
        }
        if let Installed::Special(program) = bin {
            if count != 1 || values.len() != width {
                return Err(INVALID_OPERATION);
            }
            return program.set_float(location, values);
        }
        let bin = bin.linked()?;
        let Some(location) = bin.places.own(location) else {
            return Ok(());
        };
        let elem = ((location as u32) >> 16) as usize;
        let idx = ((location as u32) & 0xffff) as usize;
        let u = bin.uniform_fast.get(idx).ok_or(INVALID_OPERATION)?;
        if u.scalar == g31_compiler::graphics::blocks::Scalar::Bool {
            return self.set_booleans(bin, location, width, values);
        }
        if u.builtin
            || u.scalar != g31_compiler::graphics::blocks::Scalar::Float
            || u.columns != 1
            || width != usize::from(u.components)
            || elem >= usize::from(u.array_len)
            || (!u.array && count != 1)
        {
            return Err(INVALID_OPERATION);
        }
        let write_elems = count.min(usize::from(u.array_len) - elem);
        let start = usize::from(u.word) + elem * width;
        let n = write_elems * width;
        let mut guard = lock(&bin.values);
        let check_eq = guard.snapshot.is_some() || (guard.draws_since_change != 0 && n <= 16);
        let dst = &mut guard.numeric[start..start + n];
        if !check_eq || !f32_slices_bits_eq(dst, &values[..n]) {
            dst.copy_from_slice(&values[..n]);
            guard.mark_dirty();
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn sampler(&self, location: i32, value: i32) -> Result<()> {
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        let bin = bin.linked()?;
        let ordinal = (location as usize)
            .checked_sub(bin.uniform_fast.len())
            .filter(|&i| i < bin.program.sampler_count())
            .ok_or(INVALID_OPERATION)?;
        let mut values = lock(&bin.values);
        values.samplers[ordinal] = value;
        values.changes += 1;
        Ok(())
    }
    /// Blend declarations belong to the installed executable. A failed
    /// relink and later changes to shader objects must not affect old draws.
    pub(super) fn validate_blend(&self) -> Result<()> {
        if self.client == Client::Es
            && self.raster.any_advanced_blend()
            && let Some(mode) = self.raster.advanced_blend(self.frames.selected_slots())?
        {
            let (_, installed) = self.bound.as_ref().ok_or(INVALID_OPERATION)?;
            if !installed.graphics()?.program.supports_blend(mode) {
                return Err(INVALID_OPERATION);
            }
        }
        Ok(())
    }
    pub fn record(&self) -> Result<Recorded> {
        self.capture(false)
    }
    pub(super) fn record_discard(&self) -> Result<Recorded> {
        self.capture(true)
    }
    /// The texture of a unit for one of the samplers of a program.
    fn capture_unit(
        &self,
        unit: i32,
        program: &Program,
        sampler: usize,
    ) -> Result<super::texture::Sample> {
        use super::vertex::handoff;
        let kind = program.sampler_kind(sampler);
        let texels = program.sampler_texels(sampler);
        if kind == g31_compiler::graphics::SamplerKind::Buffer {
            // Lookups without a buffer find nothing, but are no errors.
            return match super::texture::capture_texels(self, unit, texels) {
                Err(INVALID_OPERATION) if self.client == Client::Es => {
                    self.textures.missing(kind, texels, None)
                }
                sample => Ok(sample?.in_a_row()),
            };
        }
        let sample = if kind == g31_compiler::graphics::SamplerKind::Tex2D {
            let pending = handoff::pending(self);
            match self.textures.capture_tex2d_or_sync(unit, texels, pending)? {
                Some(sample) => sample,
                None => {
                    handoff::wait_mip_sync(self)?;
                    self.textures.capture_kind(unit, kind, texels)?
                }
            }
        } else {
            handoff::before_sample(self, unit, kind)?;
            self.textures.capture_kind(unit, kind, texels)?
        };
        handoff::before_depth_sample(self, &sample)?;
        Ok(sample)
    }
    fn capture(&self, discard: bool) -> Result<Recorded> {
        let (_, bin) = self.bound.as_ref().ok_or(INVALID_OPERATION)?;
        self.capture_of(bin.graphics()?, discard)
    }
    fn capture_of(&self, bin: &Executable, discard: bool) -> Result<Recorded> {
        bin.refresh();
        if !bin.texture_sizes.is_empty() {
            self.update_texture_sizes(bin)?;
        }
        let alpha = if self.compatibility && !discard && !bin.program.vertex_only() {
            self.legacy.alpha.select()
        } else {
            None
        };
        let raster_fp32 = !discard && self.raster.needs_fp32_blend();
        let fp32_blend = raster_fp32
            && (bin.program.fragment_config().fp16_blend || bin.program.mrt_preserves_regs());
        let can_spec = bin.program.has_specializations()
            && !discard
            && bin.fast_opt
            && bin.geometry.is_none()
            && alpha.is_none()
            && !raster_fp32
            && self.clip_mask == 0
            && !bin.program.broadcast_color()
            && bin.gather.is_empty()
            && !bin.program.vertex_only()
            && bin.builtin_mvp.is_none();
        // Fast path for ordinary single-RT draws without specialization,
        // legacy alpha test, UBO/SSBO gathers, or fixed-function MVP.
        if !discard
            && !can_spec
            && alpha.is_none()
            && !fp32_blend
            && self.clip_mask == 0
            && !bin.program.broadcast_color()
            && bin.gather.is_empty()
            && bin.builtin_mvp.is_none()
        {
            let program = bin.program.clone();
            let uwords = program.uniform_words();
            let scount = program.sampler_count();
            let (values, samplers) = if uwords == 0 && scount == 0 {
                (SmallValues::new(), [0; MAX_SAMPLERS])
            } else {
                let mut src = lock(&bin.values);
                let v = if uwords == 0 {
                    SmallValues::new()
                } else {
                    src.capture_shared(uwords)?
                };
                (v, src.samplers)
            };
            let (texture, texel_extent) = if scount == 0 {
                (None, None)
            } else if program.size_only() {
                let class = program.buffer_sampler_class().ok_or(INVALID_OPERATION)?;
                (
                    None,
                    Some(super::texture::texel_extent(self, samplers[0], class)?),
                )
            } else if program.needs_sampled_image() {
                let image = if program.buffer_sampler() {
                    let class = program.buffer_sampler_class().ok_or(INVALID_OPERATION)?;
                    super::texture::capture_texels(self, samplers[0], class)?
                } else {
                    self.capture_unit(samplers[0], &program, 0)?
                };
                (Some(image), None)
            } else {
                return Err(INVALID_OPERATION);
            };
            let second_texture = if scount >= 2 {
                Some(Box::new(self.capture_unit(samplers[1], &program, 1)?))
            } else {
                None
            };
            let mut extra_textures = Vec::new();
            if scount > 2 {
                extra_textures
                    .try_reserve_exact(scount - 2)
                    .map_err(|_| OUT_OF_MEMORY)?;
                for (offset, &unit) in samplers[2..scount].iter().enumerate() {
                    extra_textures.push(self.capture_unit(unit, &program, 2 + offset)?);
                }
            }
            let source = Source {
                program,
                locations: bin.locations,
                all_locations: bin.all_locations,
                texture,
                second_texture,
                extra_textures,
                texel_extent,
            };
            return Ok(Recorded {
                source: self.inputs.share_source(source),
                values,
            });
        }
        let mut program = if can_spec {
            None
        } else if discard
            || (self.clip_mask == 0
                && alpha.is_none()
                && !fp32_blend
                && !bin.program.broadcast_color())
        {
            Some(bin.program.clone())
        } else {
            let slots = if bin.program.broadcast_color() {
                self.frames.draw_slots()
            } else {
                1
            };
            Some(if alpha.is_some() || fp32_blend {
                bin.variant_with_options(self.clip_mask, slots, alpha, fp32_blend)?
            } else {
                bin.variant(self.clip_mask, slots)?
            })
        };
        let base_prog = program.as_deref().unwrap_or(&bin.program);
        let mut locations = bin.locations;
        let mut all_locations = bin.all_locations;
        let (mut values, samplers, bindings) = if base_prog.uniform_words() == 0
            && base_prog.sampler_count() == 0
            && bin.gather.is_empty()
            && alpha.is_none()
        {
            (take_values_buf(0)?, Default::default(), None)
        } else {
            enum SpecCapture {
                Ready {
                    vals: SmallValues,
                    samplers: SamplerUnits,
                    bindings: Option<[u32; 24]>,
                    program: Arc<Program>,
                    locations: [u8; 4],
                    all_locations: Locations,
                },
                Raw(
                    SmallValues,
                    SamplerUnits,
                    Option<[u32; 24]>,
                    Option<(u8, u32, u32)>,
                ),
            }
            let captured = {
                let mut src = lock(&bin.values);
                let spec_key = if can_spec {
                    // A variant can drop every use of a sampler. The linked
                    // executable still determines which unit values are legal.
                    let active = &src.samplers[..bin.program.sampler_count()];
                    let kind = |i| (bin.program.sampler_kind(i), bin.program.sampler_texels(i));
                    for (i, &unit) in active.iter().enumerate() {
                        if unit as usize >= super::texture::UNITS
                            || active[..i]
                                .iter()
                                .enumerate()
                                .any(|(j, &other)| unit == other && kind(i) != kind(j))
                        {
                            return Err(INVALID_OPERATION);
                        }
                    }
                    bin.specialization(&src.numeric)
                } else {
                    None
                };
                let mut mru_hit: Option<SpecCapture> = None;
                if let Some(key) = spec_key {
                    let slot = spec_mru_slot(bin.id, key);
                    let mru = self.spec_mru.borrow();
                    if let Some(table) = mru.as_deref()
                        && let Some((cached_id, cached_key, cached_sv)) = table[slot].as_ref()
                        && *cached_id == bin.id
                        && *cached_key == key
                    {
                        mru_hit = Some(match cached_sv {
                            Some(sv) => SpecCapture::Ready {
                                vals: sv.values(&mut src)?,
                                samplers: sv.units(&src.samplers),
                                bindings: (!bin.gather.is_empty()).then(|| src.bindings),
                                program: sv.program.clone(),
                                locations: sv.locations,
                                all_locations: sv.all_locations,
                            },
                            None => {
                                let v = if alpha.is_none()
                                    && bin.gather.is_empty()
                                    && bin.builtin_mvp.is_none()
                                {
                                    src.capture_shared(base_prog.uniform_words())?
                                } else {
                                    SmallValues::from_slice_cap(
                                        &src.numeric,
                                        base_prog.uniform_words(),
                                    )?
                                };
                                SpecCapture::Raw(
                                    v,
                                    src.samplers,
                                    (!bin.gather.is_empty()).then(|| src.bindings),
                                    None,
                                )
                            }
                        });
                    }
                }
                if let Some(hit) = mru_hit {
                    hit
                } else if let Some(key) = spec_key
                    && let Some(cached) = bin.try_cached_specialize(key)
                {
                    let res = match &cached {
                        Some(sv) => SpecCapture::Ready {
                            vals: sv.values(&mut src)?,
                            samplers: sv.units(&src.samplers),
                            bindings: (!bin.gather.is_empty()).then(|| src.bindings),
                            program: sv.program.clone(),
                            locations: sv.locations,
                            all_locations: sv.all_locations,
                        },
                        None => {
                            let v = SmallValues::from_slice_cap(
                                &src.numeric,
                                base_prog.uniform_words(),
                            )?;
                            SpecCapture::Raw(
                                v,
                                src.samplers,
                                (!bin.gather.is_empty()).then(|| src.bindings),
                                None,
                            )
                        }
                    };
                    let slot = spec_mru_slot(bin.id, key);
                    let mut mru = self.spec_mru.borrow_mut();
                    let table = mru.get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
                    table[slot] = Some((bin.id, key, cached));
                    res
                } else {
                    let mut v = if alpha.is_none()
                        && bin.gather.is_empty()
                        && bin.builtin_mvp.is_none()
                        && spec_key.is_none()
                    {
                        src.capture_shared(base_prog.uniform_words())?
                    } else {
                        SmallValues::from_slice_cap(&src.numeric, base_prog.uniform_words())?
                    };
                    if alpha.is_some() {
                        v.push(self.legacy.alpha.reference);
                    }
                    SpecCapture::Raw(
                        v,
                        src.samplers,
                        (!bin.gather.is_empty()).then(|| src.bindings),
                        spec_key,
                    )
                }
            };
            match captured {
                SpecCapture::Ready {
                    vals,
                    samplers: mapped_samplers,
                    bindings: raw_bindings,
                    program: sv_prog,
                    locations: sv_locs,
                    all_locations: sv_all_locs,
                } => {
                    locations = sv_locs;
                    all_locations = sv_all_locs;
                    program = Some(sv_prog);
                    (vals, mapped_samplers, raw_bindings)
                }
                SpecCapture::Raw(raw_values, raw_samplers, raw_bindings, spec_mask) => {
                    if let Some(m) = spec_mask
                        && let Some(sv) = bin.specialize(m)
                    {
                        let sv_vals =
                            SmallValues::gather_from_runs(&raw_values, sv.word_len, &sv.word_runs)?;
                        let mapped_samplers = sv.units(&raw_samplers);
                        locations = sv.locations;
                        all_locations = sv.all_locations;
                        program = Some(sv.program.clone());
                        let slot = spec_mru_slot(bin.id, m);
                        let mut mru = self.spec_mru.borrow_mut();
                        let table =
                            mru.get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
                        table[slot] = Some((bin.id, m, Some(sv)));
                        (sv_vals, mapped_samplers, raw_bindings)
                    } else {
                        (raw_values, raw_samplers, raw_bindings)
                    }
                }
            }
        };
        let program = program.unwrap_or_else(|| bin.program.clone());
        let sampler = samplers[0];
        let other = samplers[1];
        // Never wait on an SSBO producer or texture while holding a
        // shared program lock. The installed executable pins this layout.
        if let Some(bindings) = bindings {
            let base = values.len();
            values.resize(program.uniform_words(), 0.);
            blocks::Gather::fill(&bin.gather, self, &program, &bindings, &mut values[base..])?;
        }
        if let Some(word) = bin.builtin_mvp {
            // Fixed-function matrices are per-context. Save the current
            // value in this packet without mutating shared program uniforms.
            values
                .get_mut(word..word + 16)
                .ok_or(INVALID_OPERATION)?
                .copy_from_slice(&self.legacy.model_view_projection());
        }
        // What is not drawn needs no textures, unless vertices for transform
        // feedback or a dispatch read them.
        let sampled = !discard
            || program.kernel().is_some()
            || self.inputs.feedback_running()
                && program
                    .feedback()
                    .and_then(|form| form.stage())
                    .is_some_and(|stage| stage.samples);
        let (texture, texel_extent) = if !sampled || program.sampler().is_none() {
            (None, None)
        } else if program.size_only() {
            let class = program.buffer_sampler_class().ok_or(INVALID_OPERATION)?;
            (
                None,
                Some(super::texture::texel_extent(self, sampler, class)?),
            )
        } else if program.needs_sampled_image() {
            let image = if program.buffer_sampler() {
                let class = program.buffer_sampler_class().ok_or(INVALID_OPERATION)?;
                super::texture::capture_texels(self, sampler, class)?
            } else {
                self.capture_unit(sampler, &program, 0)?
            };
            (Some(image), None)
        } else {
            return Err(INVALID_OPERATION);
        };
        // Capture both levels and sampler parameters at the same draw
        // boundary. Later active-unit and uniform changes cannot redirect it.
        let second_texture = if sampled && program.sampler_count() >= 2 {
            Some(Box::new(self.capture_unit(other, &program, 1)?))
        } else {
            None
        };
        let mut extra_textures = Vec::new();
        if sampled && program.sampler_count() > 2 {
            for (offset, &unit) in samplers[2..program.sampler_count()].iter().enumerate() {
                extra_textures.push(self.capture_unit(unit, &program, 2 + offset)?);
            }
        }
        let source = Source {
            second_texture,
            extra_textures,
            program,
            locations,
            all_locations,
            texture,
            texel_extent,
        };
        Ok(Recorded {
            source: self.inputs.share_source(source),
            values,
        })
    }
}
impl Drop for Binding {
    fn drop(&mut self) {
        self.drop_pipelines();
        if let Some((name, _)) = self.bound.take()
            && name != 0
        {
            let mut table = lock(&self.objects);
            table.programs.get_mut(&name).unwrap().installed -= 1;
            table.collect(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipping_uses_the_installed_program_not_newly_attached_sources() {
        let mut gl = Binding::new(Client::Desktop, Group::default());
        let mut t = lock(&gl.objects);
        let p = t.new_program().unwrap();
        for (stage, text) in [
            (
                Stage::Vertex,
                include_str!("../../../compiler/tests/shaders/clip.vert"),
            ),
            (
                Stage::Fragment,
                include_str!("../../../compiler/tests/shaders/clip.frag"),
            ),
        ] {
            let id = t.new_shader(stage).unwrap();
            let shader = t.shader_mut(id).unwrap();
            shader.source = Arc::from(text);
            shader.compile(Client::Desktop);
            t.attach(p, id, Client::Desktop).unwrap();
            t.delete_shader(id).unwrap();
        }
        drop(t);
        gl.link(p).unwrap();
        gl.use_program(p).unwrap();
        let ordinary = gl.record().unwrap();
        let mut t = lock(&gl.objects);
        for id in t.program(p).unwrap().shaders().to_vec() {
            t.detach(p, id).unwrap();
        }
        drop(t);
        gl.clip_mask = 0x81;
        let clipped = gl.record().unwrap();
        assert_eq!(clipped.program.clip_distance_mask(), 0x81);
        assert_eq!(ordinary.program.clip_distance_mask(), 0);
        assert!(Arc::ptr_eq(&gl.record().unwrap().program, &clipped.program));
        gl.clip_mask = 0;
        assert!(Arc::ptr_eq(
            &gl.record().unwrap().program,
            &ordinary.program
        ));
    }

    #[test]
    fn sample_alu_is_frozen_at_link_across_contexts_and_relinks() {
        let shared = Group::default();
        let mut owner = Binding::new(Client::Es, shared.clone());
        let mut peer = Binding::new(Client::Es, shared.clone());
        let mut t = lock(&shared);
        let p = t.new_program().unwrap();
        for (stage, source) in [
            (
                Stage::Vertex,
                "#version 300 es\nin vec2 p;in vec2 a;out vec2 u;void main(){u=a;gl_Position=vec4(p,0.,1.);}",
            ),
            (
                Stage::Fragment,
                "#version 300 es\nprecision highp float;in vec2 u;uniform sampler2D s;uniform vec4 k;out vec4 o;void main(){vec2 f=u*k.xy;vec4 c=texture(s,f+k.zw)+texture(s,f+k.wz);o=vec4(c.rgb*0.5,1.);}",
            ),
        ] {
            let id = t.new_shader(stage).unwrap();
            let shader = t.shader_mut(id).unwrap();
            shader.source = Arc::from(source);
            shader.compile(Client::Es);
            assert!(shader.compiled(), "{}", shader.log);
            t.attach(p, id, Client::Es).unwrap();
        }
        drop(t);
        owner.link(p).unwrap();
        peer.use_program(p).unwrap();
        let old = peer
            .bound
            .as_ref()
            .unwrap()
            .1
            .graphics()
            .unwrap()
            .program
            .clone();
        assert_eq!(old.saved_sample_words(), 0);
        owner.sample_alu = graphics::SampleAlu {
            reuse: true,
            direct_export: true,
        };
        owner.link(p).unwrap();
        assert!(Arc::ptr_eq(
            &old,
            &peer.bound.as_ref().unwrap().1.graphics().unwrap().program
        ));
        peer.use_program(p).unwrap();
        let new = peer
            .bound
            .as_ref()
            .unwrap()
            .1
            .graphics()
            .unwrap()
            .program
            .clone();
        assert!(new.saved_sample_words() > 0);
        assert_eq!(
            new.fragment_tuples() + new.saved_sample_words(),
            old.fragment_tuples()
        );
        peer.link(p).unwrap();
        assert_eq!(
            old.code(),
            peer.bound
                .as_ref()
                .unwrap()
                .1
                .graphics()
                .unwrap()
                .program
                .code()
        );
        assert!(new.saved_sample_words() > 0);
    }

    #[test]
    fn a_link_keeps_its_fragment_schedule_across_shared_clip_variants() {
        let shared = Group::default();
        let mut normal = Binding::new(Client::Desktop, shared.clone());
        let mut opt_in = Binding::new(Client::Desktop, shared.clone());
        opt_in.fragment_alu = graphics::FragmentAlu {
            dual_alu: true,
            fau_pairs: true,
            const_fold: true,
            ..Default::default()
        };
        let mut t = lock(&shared);
        let p = t.new_program().unwrap();
        for (stage, source) in [
            (
                Stage::Vertex,
                "#version 330 core\nin vec2 pos;out vec2 field;out float gl_ClipDistance[1];void main(){field=pos;gl_Position=vec4(pos,0.0,1.0);gl_ClipDistance[0]=pos.x;}",
            ),
            (
                Stage::Fragment,
                "#version 330 core\nin vec2 field;uniform vec4 params;out vec4 result;void main(){
                vec2 grad=vec2(0.0);float a=0.8;float total=0.0;
                for(int i=3;i<27;i++){
                    float f=float(i);vec2 axis=vec2(cos(f),sin(f));
                    float angle=dot(axis,field)*f+params.x;
                    grad+=axis*(a*f*cos(angle));total+=a*sin(angle);a*=params.y;
                }
                vec3 n=normalize(vec3(grad,1.0));result=vec4(n.xy,pow(n.z,12.0),total);
            }",
            ),
        ] {
            let id = t.new_shader(stage).unwrap();
            let shader = t.shader_mut(id).unwrap();
            shader.source = Arc::from(source);
            shader.compile(Client::Desktop);
            assert!(shader.compiled(), "{}", shader.log);
            t.attach(p, id, Client::Desktop).unwrap();
        }
        drop(t);
        normal.link(p).unwrap();
        opt_in.use_program(p).unwrap();
        let mut linking = Binding::new(Client::Desktop, shared);
        let scalar = opt_in.bound.as_ref().unwrap().1.graphics().unwrap();
        for flags in 1..8 {
            let [dual_alu, fau_pairs, const_fold] = [1, 2, 4].map(|bit| flags & bit != 0);
            linking.fragment_alu = graphics::FragmentAlu {
                dual_alu,
                fau_pairs,
                const_fold,
                ..Default::default()
            };
            linking.link(p).unwrap();
            normal.use_program(p).unwrap();
            let paired = normal.bound.as_ref().unwrap().1.graphics().unwrap();
            for mask in [0, 1] {
                let a = scalar.variant(mask, 1).unwrap();
                let b = paired.variant(mask, 1).unwrap();
                assert!(b.code().len() < a.code().len());
                assert_eq!(a.fragment_entry(), b.fragment_entry());
                assert_eq!(a.uniforms(), b.uniforms());
                let has_pairs = |p: &Program| {
                    p.code()[p.fragment_entry()..]
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .any(|word| u128::from_le_bytes(*word) >> 43 & 0x7fffff == 0x160)
                };
                assert!(!has_pairs(&a));
                assert_eq!(has_pairs(&b), fau_pairs);
                let casts = b.code()[b.fragment_entry()..]
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .filter(|word| {
                        let raw = u128::from_le_bytes(**word);
                        (((raw >> 66) & 0x1ffff) | ((raw & 7) << 17)) & !7 == 0x3cbc0
                    })
                    .count();
                assert_eq!(casts, if const_fold { 0 } else { 24 });
                assert!(Arc::ptr_eq(&a, &scalar.variant(mask, 1).unwrap()));
                assert!(Arc::ptr_eq(&b, &paired.variant(mask, 1).unwrap()));
            }
            normal.use_program(0).unwrap();
        }
    }
    #[test]
    fn later_clip_variants_keep_the_discard_mode_of_their_link() {
        let shared = Group::default();
        let mut fast = Binding::new(Client::Desktop, shared.clone());
        let mut staged = Binding::new(Client::Desktop, shared.clone());
        staged.staged_discard = true;
        let mut table = lock(&shared);
        let p = table.new_program().unwrap();
        for (stage, source) in [
            (
                Stage::Vertex,
                "#version 330 core\nin vec2 pos;out vec2 uv;out float gl_ClipDistance[1];void main(){uv=pos;gl_Position=vec4(pos,0.0,1.0);gl_ClipDistance[0]=pos.x;}",
            ),
            (
                Stage::Fragment,
                "#version 330 core\nin vec2 uv;uniform sampler2D tex;uniform float cutoff;out vec4 c;void main(){vec4 t=texture(tex,uv);if(t.a<cutoff)discard;c=t;}",
            ),
        ] {
            let id = table.new_shader(stage).unwrap();
            let shader = table.shader_mut(id).unwrap();
            shader.source = Arc::from(source);
            shader.compile(Client::Desktop);
            assert!(shader.compiled(), "{}", shader.log);
            table.attach(p, id, Client::Desktop).unwrap();
        }
        drop(table);
        fast.link(p).unwrap();
        staged.use_program(p).unwrap();
        let mut relink = Binding::new(Client::Desktop, shared);
        relink.staged_discard = true;
        relink.link(p).unwrap();
        fast.use_program(p).unwrap();
        // Each drawing context now has the opposite preference to its
        // installed executable. Both request a fresh clip variant.
        for (owner, expected) in [(&fast, 15), (&staged, 6)] {
            let exe = owner.bound.as_ref().unwrap().1.graphics().unwrap();
            for mask in [0, 1] {
                let shader = exe.variant(mask, 1).unwrap();
                assert!(shader.may_discard());
                assert_eq!(
                    (shader.code().len() - shader.fragment_entry() - 112) / 16,
                    expected + 2 * usize::from(mask)
                );
            }
        }
    }
    const VS: &str = include_str!("../../../compiler/tests/shaders/gradient.vert");
    const FS: &str = include_str!("../../../compiler/tests/shaders/gradient.frag");

    fn installed() -> (Binding, u32, u32, u32) {
        let mut context = Binding::new(Client::Es, Group::default());
        let mut objects = lock(&context.objects);
        let program = objects.new_program().unwrap();
        let [vs, fs] = [(Stage::Vertex, VS), (Stage::Fragment, FS)].map(|(stage, source)| {
            let id = objects.new_shader(stage).unwrap();
            let shader = objects.shader_mut(id).unwrap();
            shader.source = Arc::from(source);
            shader.compile(Client::Es);
            assert!(shader.compiled(), "{}", shader.log);
            objects.attach(program, id, Client::Es).unwrap();
            id
        });
        drop(objects);
        context.link(program).unwrap();
        context.use_program(program).unwrap();
        (context, program, vs, fs)
    }

    #[test]
    fn successful_relink_replaces_current_executable_and_resets_uniforms() {
        let (mut c, p, _, fs) = installed();
        c.uniform(0, &[1., 0.5]).unwrap();
        c.uniform(1, &[0.5, 0.25, 1., 1.]).unwrap();
        let before = c.record().unwrap();
        assert_eq!(before.values, [1., 0.5, 0.5, 0.25, 1., 1.]);
        {
            let mut table = lock(&c.objects);
            let sh = table.shader_mut(fs).unwrap();
            sh.source = Arc::from(FS.replace("tint.bgra * gain", "vec4(1.0)"));
            sh.compile(Client::Es);
            assert!(sh.compiled());
        }
        // Compiling an attached stage cannot replace a linked binary.
        assert!(Arc::ptr_eq(&before.program, &c.record().unwrap().program));
        c.link(p).unwrap();
        assert_eq!(c.current(), p);
        let after = c.record().unwrap();
        assert!(!Arc::ptr_eq(&before.program, &after.program));
        assert_ne!(before.program.code(), after.program.code());
        assert_eq!(before.program.uniforms().len(), 2);
        assert_eq!(before.values, [1., 0.5, 0.5, 0.25, 1., 1.]);
        assert_eq!(after.program.uniforms().len(), 1);
        assert_eq!(after.values, [0., 0.]);
        assert_eq!(c.uniform(1, &[1.; 4]), Err(INVALID_OPERATION));
        assert_eq!(lock(&c.objects).program(p).unwrap().installed, 1);
        let mut shared = Binding::new(Client::Es, c.objects.clone());
        shared.use_program(p).unwrap();
        shared.uniform(0, &[0.125, 1.]).unwrap();
        assert_eq!(c.record().unwrap().values, [0.125, 1.]);
        assert_eq!(after.values, [0., 0.]);
    }

    #[test]
    fn deferred_delete_waits_for_every_context_and_every_attachment() {
        let (mut c, p, vs, fs) = installed();
        let group = c.objects.clone();
        let mut peer = Binding::new(Client::Es, group.clone());
        peer.use_program(p).unwrap();
        peer.use_program(p).unwrap();
        let captured = peer.record().unwrap();
        let other = {
            let mut t = lock(&group);
            assert_eq!(t.program(p).unwrap().installed, 2);
            let other = t.new_program().unwrap();
            t.attach(other, vs, Client::Es).unwrap();
            t.delete_shader(vs).unwrap();
            t.delete_shader(fs).unwrap();
            t.delete_program(p).unwrap();
            other
        };
        c.use_program(0).unwrap();
        {
            let table = lock(&group);
            let pending = table.program(p).unwrap();
            assert!(pending.deleted);
            assert_eq!(pending.installed, 1);
            assert!(table.shader(vs).unwrap().deleted);
            assert!(table.shader(fs).unwrap().deleted);
        }
        // Dropping a current context must release its program exactly once.
        drop(peer);
        let mut table = lock(&group);
        assert_eq!(table.program(p).err(), Some(INVALID_VALUE));
        assert_eq!(table.shader(fs).err(), Some(INVALID_VALUE));
        assert_eq!(table.shader(vs).unwrap().refs, 1);
        table.detach(other, vs).unwrap();
        assert_eq!(table.shader(vs).err(), Some(INVALID_VALUE));
        table.delete_program(other).unwrap();
        assert!(table.shaders.is_empty() && table.programs.is_empty());
        assert!(!captured.program.code().is_empty());
    }
    #[test]
    fn changes_to_sources_and_uniforms_do_not_rewrite_old_draws() {
        let mut c = Binding::new(Client::Es, Group::default());
        let mut table = lock(&c.objects);
        let p = table.new_program().unwrap();
        let mut attached = vec![];
        for (stage, src) in [(Stage::Vertex, VS), (Stage::Fragment, FS)] {
            let s = table.new_shader(stage).unwrap();
            let sh = table.shader_mut(s).unwrap();
            sh.source = Arc::from(src);
            sh.compile(Client::Es);
            assert!(sh.compiled());
            table.attach(p, s, Client::Es).unwrap();
            assert_eq!(table.attach(p, s, Client::Es), Err(INVALID_OPERATION));
            table.delete_shader(s).unwrap();
            attached.push(s)
        }
        drop(table);
        c.link(p).unwrap();
        c.use_program(p).unwrap();
        let first = c.record().unwrap();
        let i = first
            .program
            .uniforms()
            .iter()
            .position(|v| v.name == "scale")
            .unwrap() as i32;
        c.uniform(i, &[0.75, 0.5]).unwrap();
        let next = c.record().unwrap();
        assert!(first.values.iter().all(|v| *v == 0.));
        assert!(next.values.contains(&0.75));
        assert!(Arc::ptr_eq(&first.program, &next.program));
        lock(&c.objects).detach(p, attached[1]).unwrap();
        c.link(p).unwrap();
        assert!(!lock(&c.objects).program(p).unwrap().linked());
        assert_eq!(c.use_program(p), Err(INVALID_OPERATION));
        assert_eq!(c.record().unwrap().values, next.values);
        lock(&c.objects).delete_program(p).unwrap();
        assert!(lock(&c.objects).program(p).unwrap().deleted);
        c.use_program(0).unwrap();
        let table = lock(&c.objects);
        assert!(table.program(p).is_err() && attached.iter().all(|s| table.shader(*s).is_err()));
        assert!(!first.program.code().is_empty());
    }
    #[test]
    fn distinct_dialect_and_deleted_name_rules() {
        let mut t = Objects::default();
        let s = t.new_shader(Stage::Vertex).unwrap();
        let shader = t.shader_mut(s).unwrap();
        shader.source = Arc::from(VS);
        shader.compile(Client::Desktop);
        assert!(!shader.compiled());
        let p = t.new_program().unwrap();
        assert_eq!(t.shader(p).err(), Some(INVALID_OPERATION));
        assert_eq!(t.program(s).err(), Some(INVALID_OPERATION));
        t.delete_shader(s).unwrap();
        t.delete_program(p).unwrap();
        assert_eq!(t.shader(s).err(), Some(INVALID_VALUE));
    }

    #[test]
    fn fast_uniform_table_and_gather_from_runs_match_expected() {
        let src: Vec<f32> = (0..16).map(|i| i as f32 + 0.25).collect();
        let inline = SmallValues::gather_from_runs(&src, 5, &[(1, 2), (10, 3)]).unwrap();
        assert!(matches!(inline, SmallValues::Inline { len: 5, .. }));
        assert_eq!(inline.as_slice(), &[1.25, 2.25, 10.25, 11.25, 12.25]);
        let heap = SmallValues::gather_from_runs(&src, 10, &[(0, 4), (8, 6)]).unwrap();
        assert!(matches!(heap, SmallValues::Heap(_)));
        assert_eq!(
            heap.as_slice(),
            &[
                0.25, 1.25, 2.25, 3.25, 8.25, 9.25, 10.25, 11.25, 12.25, 13.25
            ]
        );

        let (c, _p, _vs, _fs) = installed();
        let rec = c.record().unwrap();
        let scale_loc = rec
            .program
            .uniforms()
            .iter()
            .position(|u| u.name == "scale")
            .unwrap() as i32;
        c.uniform(scale_loc, &[0.5, 0.25]).unwrap();
        assert_eq!(c.uniform(scale_loc, &[0.5]), Err(INVALID_OPERATION));
        assert_eq!(
            c.uniform(scale_loc + 99, &[0.5, 0.25]),
            Err(INVALID_OPERATION)
        );
        assert_eq!(c.uniform(-1, &[0.5, 0.25]), Ok(()));
        assert_eq!(&c.record().unwrap().values.as_slice()[..2], &[0.5, 0.25]);
    }

    #[test]
    fn spec_mru_slot_in_bounds_and_exec_ids_are_monotonic() {
        for exec_id in [1u64, 2, 7, 1024] {
            for k0 in [0u8, 1, 3, 255] {
                let slot = spec_mru_slot(exec_id, (k0, 0x3f80_0000, 0x4000_0000));
                assert!(slot < SPEC_MRU_SLOTS);
            }
        }
        let (c1, _, _, _) = installed();
        let (c2, _, _, _) = installed();
        let id1 = c1.bound.as_ref().unwrap().1.graphics().unwrap().id;
        let id2 = c2.bound.as_ref().unwrap().1.graphics().unwrap().id;
        assert_ne!(id1, id2);
    }

    #[test]
    fn attributes_of_old_shaders_can_share_a_location() {
        for (head, input, allowed) in [
            ("", "attribute", true),
            ("#version 100\n", "attribute", true),
            ("#version 300 es\n", "in", false),
            ("#version 310 es\n", "in", false),
        ] {
            let mut gl = Binding::new(Client::Es, Group::default());
            let mut table = lock(&gl.objects);
            let p = table.new_program().unwrap();
            let vertex = format!(
                "{head}{input} vec4 a; {input} mat2 b; uniform bool one;
                void main() {{ if (one) gl_Position = a; else gl_Position = b[1].xyxy; }}"
            );
            let fragment = format!("{head}void main() {{}}");
            for (stage, source) in [(Stage::Vertex, vertex), (Stage::Fragment, fragment)] {
                let id = table.new_shader(stage).unwrap();
                let shader = table.shader_mut(id).unwrap();
                shader.source = Arc::from(source);
                shader.compile(Client::Es);
                assert!(shader.compiled(), "{}", shader.log);
                table.attach(p, id, Client::Es).unwrap();
            }
            let link = table.programs.get_mut(&p).unwrap();
            link.bindings.bind(4, b"a").unwrap();
            link.bindings.bind(3, b"b").unwrap();
            drop(table);
            gl.link(p).unwrap();
            let table = lock(&gl.objects);
            let link = table.program(p).unwrap();
            assert_eq!(link.linked(), allowed, "{head}: {}", link.log);
            if allowed {
                assert_eq!(link.attribute(b"a"), Ok(Some(4)));
                assert_eq!(link.attribute(b"b"), Ok(Some(3)));
            } else {
                assert!(link.log.contains("overlap"), "{}", link.log);
            }
        }
    }

    #[test]
    fn default_version_header_and_shared_uniform_cow_invalidation() {
        assert_eq!(version("void main() {}"), None);
        assert_eq!(version("  /* c */ #version 300 es\nvoid"), Some(" 300 es"));
        assert_eq!(version("//\n# \tversion\n"), Some(""));
        for other in [
            "",
            "#",
            "#versions 100",
            "#define version",
            "/* #version 100",
        ] {
            assert_eq!(version(other), None, "{other}");
        }
        assert!(
            effective_graphics_source(&Arc::from("void main() {}"), Client::Es)
                .starts_with("#version 100\n")
        );
        assert!(
            effective_graphics_source(&Arc::from("void main() {}"), Client::Desktop)
                .starts_with("#version 110\n")
        );

        let mut c = Binding::new(Client::Es, Group::default());
        let mut t = lock(&c.objects);
        let p = t.new_program().unwrap();
        for (stage, src) in [
            (
                Stage::Vertex,
                "attribute vec2 p; uniform vec4 u[4]; void main() { gl_Position = vec4(p, u[0].x, u[3].w); }",
            ),
            (
                Stage::Fragment,
                "precision mediump float; uniform vec4 u[4]; void main() { gl_FragColor = u[1] + u[2]; }",
            ),
        ] {
            let id = t.new_shader(stage).unwrap();
            let s = t.shader_mut(id).unwrap();
            s.source = Arc::from(src);
            s.compile(Client::Es);
            assert!(s.compiled(), "{}", s.log);
            t.attach(p, id, Client::Es).unwrap();
            t.delete_shader(id).unwrap();
        }
        drop(t);
        c.link(p).unwrap();
        c.use_program(p).unwrap();

        let r0 = c.record().unwrap();
        assert!(matches!(r0.values, SmallValues::Heap(_)));
        let r1 = c.record().unwrap();
        let SmallValues::Shared(s1) = &r1.values else {
            panic!("second unchanged draw must share uniform snapshot");
        };
        // Bit-identical uniform upload must preserve the shared snapshot.
        let loc = 0;
        let zeros = [0.0f32; 16];
        // SAFETY: `zeros` holds 16 readable floats.
        unsafe { c.uniform_array_ptr(loc, 4, 4, zeros.as_ptr()).unwrap() };
        let r2 = c.record().unwrap();
        let SmallValues::Shared(s2) = &r2.values else {
            panic!("bit-identical upload must not invalidate shared snapshot");
        };
        assert!(Arc::ptr_eq(s1, s2));

        // Signed-zero change (-0.0 vs +0.0) must invalidate the snapshot.
        let mut neg_zero = zeros;
        neg_zero[0] = -0.0;
        // SAFETY: `neg_zero` holds 16 readable floats.
        unsafe { c.uniform_array_ptr(loc, 4, 4, neg_zero.as_ptr()).unwrap() };
        let r3 = c.record().unwrap();
        assert!(matches!(r3.values, SmallValues::Heap(_)));
        assert_eq!(r3.values.as_slice()[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(r1.values.as_slice()[0].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn program_memo_reuses_identical_compiled_program_across_links() {
        let mut c = Binding::new(Client::Es, Group::default());
        let make = |c: &mut Binding| -> (u32, Arc<Program>) {
            let mut t = lock(&c.objects);
            let p = t.new_program().unwrap();
            for (stage, src) in [(Stage::Vertex, VS), (Stage::Fragment, FS)] {
                let s = t.new_shader(stage).unwrap();
                let sh = t.shader_mut(s).unwrap();
                sh.source = Arc::from(src);
                sh.compile(Client::Es);
                assert!(sh.compiled());
                t.attach(p, s, Client::Es).unwrap();
                t.delete_shader(s).unwrap();
            }
            drop(t);
            c.link(p).unwrap();
            c.use_program(p).unwrap();
            let prog = c.record().unwrap().program.clone();
            (p, prog)
        };
        let (_p1, prog1) = make(&mut c);
        let (_p2, prog2) = make(&mut c);
        assert!(Arc::ptr_eq(&prog1, &prog2));
        assert_eq!(prog1.code(), prog2.code());
    }

    #[test]
    fn spec_variants_cap_is_64_with_lru_eviction() {
        assert_eq!(SPEC_VARIANTS_CAP, 64);
        assert_eq!(VARIANTS_CAP, 32);
        let (c, _, _, _) = installed();
        let exe = c.bound.as_ref().unwrap().1.graphics().unwrap();
        {
            let mut cache = lock(&exe.spec_variants);
            for i in 0..SPEC_VARIANTS_CAP as u32 {
                cache.push(((0, i, 0), None));
            }
        }
        // Touch key 0 so it becomes MRU; key 1 is now LRU.
        assert!(exe.try_cached_specialize((0, 0, 0)).is_some());
        {
            let mut cache = lock(&exe.spec_variants);
            assert_eq!(cache.len(), SPEC_VARIANTS_CAP);
            assert_eq!(cache.first().unwrap().0, (0, 1, 0));
            assert_eq!(cache.last().unwrap().0, (0, 0, 0));
            cache.remove(0);
            cache.push(((0, 999, 0), None));
        }
        assert!(exe.try_cached_specialize((0, 1, 0)).is_none());
        assert!(exe.try_cached_specialize((0, 0, 0)).is_some());
        assert!(exe.try_cached_specialize((0, 999, 0)).is_some());
    }
}
