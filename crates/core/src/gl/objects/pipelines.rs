//! Program pipelines. The stages of a draw come from different programs there,
//! and can change one by one. The GPU needs them in one program, so the first
//! draw with two stages links them. Each program keeps uniforms of its own, from
//! which the next draw takes what has changed.
use super::*;
use crate::gl::dispatch::{current, string_output, within};
use std::ffi::{c_char, c_void};

#[cfg(test)]
mod tests;

const INVALID_ENUM: u32 = 0x500;
/// Bit and name of each stage. Only the first three can come from different
/// programs.
const STAGES: [(u32, u32); 6] = [
    (0x01, 0x8b31),
    (0x02, 0x8b30),
    (0x20, crate::gl::compute::SHADER),
    (0x04, 0x8dd9),
    (0x08, 0x8e88),
    (0x10, 0x8e87),
];
const VERTEX: usize = 0;
const FRAGMENT: usize = 1;
const COMPUTE: usize = 2;
/// Programs of two stages that a context remembers.
const MAX_PAIRS: usize = 64;

/// A program that a pipeline uses. It stays as long as the pipeline does so.
#[derive(Clone)]
struct Part {
    name: u32,
    binary: Installed,
}

impl Part {
    fn same(&self, other: &Self) -> bool {
        self.name == other.name && self.binary.same(&other.binary)
    }
}

#[derive(Default)]
struct Pipeline {
    stages: [Option<Part>; STAGES.len()],
    /// Commands without the name of a program set the uniforms of this one.
    active: Option<Part>,
    /// What the stages draw with, once a draw has asked for it.
    linked: Option<Arc<Executable>>,
    /// The programs are those of this time.
    epoch: u64,
    validated: bool,
    log: String,
}

#[derive(Default)]
pub(in crate::gl) struct Pipelines {
    /// None until the first command that uses the name.
    objects: crate::gl::FastMap<Option<Box<Pipeline>>>,
    last: u32,
    pub(in crate::gl) bound: u32,
    /// `Binding::bound` is not yet what the bound pipeline needs.
    pub(super) stale: bool,
    /// The last used one is at the end.
    pairs: Vec<Arc<Executable>>,
}

impl Installed {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Linked(one), Self::Linked(other)) => Arc::ptr_eq(one, other),
            (Self::Special(one), Self::Special(other)) => Arc::ptr_eq(one, other),
            _ => false,
        }
    }

    /// Whether the program has this stage.
    fn has(&self, stage: usize) -> bool {
        match self {
            Self::Special(_) => stage == COMPUTE,
            Self::Linked(bin) => match (stage, bin.alone) {
                (_, Some(Stage::Compute)) => stage == COMPUTE,
                (VERTEX, alone) => alone != Some(Stage::Fragment),
                (FRAGMENT, alone) => alone != Some(Stage::Vertex) && !bin.program.vertex_only(),
                (COMPUTE, _) => false,
                (3, _) => bin.geometry.as_ref().is_some_and(|g| g.shader.is_some()),
                _ => bin.geometry.as_ref().is_some_and(|g| g.patches.is_some()),
            },
        }
    }
}

impl Pipeline {
    /// The program of a stage, for draws.
    fn stage(&self, stage: usize) -> Option<&Arc<Executable>> {
        match &self.stages[stage].as_ref()?.binary {
            Installed::Linked(bin) => Some(bin),
            Installed::Special(_) => None,
        }
    }

    /// Why nothing can be drawn with these stages.
    fn problem(&self) -> Option<String> {
        for part in self.stages.iter().flatten() {
            let missing = |(stage, used): (usize, &Option<Part>)| {
                part.binary.has(stage) && used.as_ref().is_none_or(|used| used.name != part.name)
            };
            if self.stages.iter().enumerate().any(missing) {
                return Some(format!("program {} has more stages", part.name));
            }
        }
        if self.stages.iter().all(Option::is_none) {
            return Some("the pipeline has no stages".into());
        }
        None
    }
}

impl Pipelines {
    /// A pipeline for a command that uses it, and so brings it into being.
    fn used(&mut self, name: u32) -> Result<&mut Pipeline> {
        let pipeline = self.objects.get_mut(&name).ok_or(INVALID_OPERATION)?;
        Ok(pipeline.get_or_insert_default())
    }

    fn bound(&self) -> Option<&Pipeline> {
        self.objects.get(&self.bound)?.as_deref()
    }
}

/// Take a program out of a pipeline, or a pipeline out of the world.
fn release(table: &mut Objects, parts: impl IntoIterator<Item = Option<Part>>) {
    for part in parts.into_iter().flatten() {
        if let Some(link) = table.programs.get_mut(&part.name) {
            link.installed -= 1;
            table.collect(part.name);
        }
    }
}

impl Binding {
    /// The program whose uniforms commands without the name of one set.
    #[inline]
    pub(super) fn settable(&self) -> Result<&Installed> {
        match &self.bound {
            Some((name, program)) if *name != 0 => Ok(program),
            _ => {
                let active = self.pipelines.bound().and_then(|p| p.active.as_ref());
                Ok(&active.ok_or(INVALID_OPERATION)?.binary)
            }
        }
    }

    /// Whether such commands have a program.
    #[inline]
    pub(in crate::gl) fn takes_uniforms(&self) -> Result<()> {
        self.settable().map(drop)
    }

    /// Find out what draws and dispatches use when no program is in use.
    pub(super) fn restart_pipeline(&mut self) {
        if self.current() == 0 {
            self.bound = None;
            self.pipelines.stale = self.pipelines.bound != 0;
        }
    }

    /// Whether draws have all of their stages. Nothing comes of those that do
    /// not, but they are no errors.
    #[inline]
    pub(in crate::gl) fn has_stages(&mut self) -> Result<bool> {
        if self.pipelines.stale && !self.install_pipeline()? {
            return Ok(false);
        }
        Ok(match &self.bound {
            // Draws with a compute shader are errors.
            Some((_, Installed::Linked(bin))) => matches!(bin.alone, None | Some(Stage::Compute)),
            _ => true,
        })
    }

    /// Whether draws have a use without a fragment stage: transform feedback captures
    /// what comes out of the vertex stage.
    pub(in crate::gl) fn only_captures(&self) -> bool {
        let captures =
            |bin: &Executable| bin.alone == Some(Stage::Vertex) && bin.program.feedback().is_some();
        self.inputs.feedback_running()
            && matches!(&self.bound, Some((_, Installed::Linked(bin))) if captures(bin))
    }

    /// Take the stages of the bound pipeline for the program in use. False if there
    /// are not enough of them for draws.
    pub(super) fn install_pipeline(&mut self) -> Result<bool> {
        let pipeline = self.pipelines.bound().ok_or(INVALID_OPERATION)?;
        let bin = match &pipeline.linked {
            Some(bin) => bin.clone(),
            None => {
                let Some(bin) = self.link_pipeline()? else {
                    return Ok(false);
                };
                let bound = self.pipelines.bound;
                self.pipelines.used(bound)?.linked = Some(bin.clone());
                bin
            }
        };
        self.bound = Some((0, Installed::Linked(bin)));
        self.pipelines.stale = false;
        Ok(true)
    }

    fn link_pipeline(&mut self) -> Result<Option<Arc<Executable>>> {
        let pipeline = self.pipelines.bound().ok_or(INVALID_OPERATION)?;
        if pipeline.problem().is_some() {
            return Err(INVALID_OPERATION);
        }
        Ok(match (pipeline.stage(VERTEX), pipeline.stage(FRAGMENT)) {
            (Some(vertex), Some(fragment)) if Arc::ptr_eq(vertex, fragment) => Some(vertex.clone()),
            (Some(vertex), Some(fragment)) => {
                let (vertex, fragment) = (vertex.clone(), fragment.clone());
                let linked = self.pair(vertex, fragment);
                Some(linked.map_err(|_| INVALID_OPERATION)?)
            }
            (Some(vertex), None) if vertex.program.feedback().is_some() => Some(vertex.clone()),
            _ => None,
        })
    }

    /// The compute stage of the bound pipeline.
    pub(super) fn pipeline_compute(&self) -> Result<Installed> {
        let pipeline = self.pipelines.bound().ok_or(INVALID_OPERATION)?;
        let part = pipeline.stages[COMPUTE].as_ref();
        Ok(part.ok_or(INVALID_OPERATION)?.binary.clone())
    }

    /// The name of the program that vertices come from.
    pub(super) fn vertex_program(&self) -> u32 {
        let pipeline = self.pipelines.bound().filter(|_| self.current() == 0);
        let part = pipeline.and_then(|pipeline| pipeline.stages[VERTEX].as_ref());
        part.map_or(self.current(), |part| part.name)
    }

    /// Both stages in one program.
    fn pair(
        &mut self,
        vertex: Arc<Executable>,
        fragment: Arc<Executable>,
    ) -> std::result::Result<Arc<Executable>, String> {
        let same = |known: &Arc<Executable>| {
            let from = known.pair.as_ref().map(|pair| &pair.from);
            from.is_some_and(|[v, f]| Arc::ptr_eq(v, &vertex) && Arc::ptr_eq(f, &fragment))
        };
        let pairs = &mut self.pipelines.pairs;
        if let Some(at) = pairs.iter().position(same) {
            pairs[at..].rotate_left(1);
            return Ok(pairs[pairs.len() - 1].clone());
        }
        if vertex.alone != Some(Stage::Vertex) || fragment.alone != Some(Stage::Fragment) {
            return Err("the programs have more stages than the pipeline uses".into());
        }
        let sources = [vertex.sources[0].clone(), fragment.sources[1].clone()];
        let targets = fragment.program.indexed_targets();
        let outputs = targets.map(|(slot, index, name)| (name, slot.into(), index.into()));
        let outputs: Vec<_> = outputs.collect();
        let options = Options::of(self);
        let program = match vertex.program.feedback() {
            None => options.shared(&sources, &outputs, true)?,
            Some(form) => {
                let names = form.varyings().iter().map(|v| v.name.as_str());
                let names: Vec<_> = names.collect();
                let how = [!form.interleaved(), true];
                let sources = sources.each_ref().map(|s| &**s);
                Arc::new(options.link(sources, &outputs, &names, how)?)
            }
        };
        // The application has asked for the locations by the names there.
        let mut locations = [0; MAX_INPUTS];
        let known = vertex.program.general_attributes();
        for (slot, wanted) in locations.iter_mut().zip(program.general_attributes()) {
            let same = |a: &graphics::Attribute| a.name == wanted.name && a.column == wanted.column;
            let at = known.iter().position(same).ok_or("unknown attribute")?;
            *slot = vertex.all_locations[at];
        }
        let from = [vertex, fragment];
        let copies = Copies::plan(&program, &from).ok_or("unknown uniform")?;
        let pair = Some(Pair { from, copies });
        let bin = Executable::new(self, program, sources, None, locations, pair);
        let bin = Arc::new(bin.map_err(|_| "out of memory")?);
        let pairs = &mut self.pipelines.pairs;
        if pairs.len() == MAX_PAIRS {
            pairs.remove(0);
        }
        pairs.push(bin.clone());
        Ok(bin)
    }

    /// The program with this name has another executable now.
    pub(super) fn relink_pipelines(&mut self, name: u32, binary: &Installed) {
        let mut any = false;
        for pipeline in self.pipelines.objects.values_mut().flatten() {
            let parts = pipeline.stages.iter_mut().chain([&mut pipeline.active]);
            for part in parts.flatten().filter(|part| part.name == name) {
                part.binary = binary.clone();
                pipeline.linked = None;
                any = true;
            }
        }
        if any {
            self.restart_pipeline();
        }
    }
}

/// Where a program for a pipeline has its uniforms from.
pub(super) struct Pair {
    /// The programs of the vertex and of the fragment stage.
    from: [Arc<Executable>; 2],
    copies: [Copies; 2],
}

#[derive(Default)]
struct Copies {
    /// The first word here, the first one there, and how many.
    words: Vec<[u16; 3]>,
    /// Numbers of a sampler here and there.
    samplers: Vec<[u8; 2]>,
    /// Numbers of a uniform block here and there.
    blocks: Vec<[u8; 2]>,
}

impl Copies {
    fn plan(program: &Program, from: &[Arc<Executable>; 2]) -> Option<[Self; 2]> {
        let mut all = [Self::default(), Self::default()];
        let place = |name| {
            let (stage, name) = graphics::stage_and_name(name);
            (usize::from(stage == Stage::Fragment), name)
        };
        // The driver sets the others itself.
        let own = |u: &&graphics::Uniform| !u.name.starts_with("gl_");
        for here in program.uniforms().iter().filter(own) {
            let (stage, name) = place(&here.name);
            let there = from[stage].program.uniforms();
            let there = there.iter().find(|u| u.name == name)?;
            let [length, known] = [here, there].map(|u| u16::from(u.components) * u.array_len);
            if length != known {
                return None;
            }
            all[stage].words.push([here.word, there.word, length]);
        }
        for here in 0..program.sampler_count() {
            let (stage, name) = place(program.sampler_at(here)?);
            let there = &from[stage].program;
            let there =
                (0..there.sampler_count()).find(|&i| there.sampler_at(i) == Some(&*name))?;
            all[stage].samplers.push([here as u8, there as u8]);
        }
        for (here, block) in program.blocks().blocks.iter().enumerate() {
            let (stage, name) = place(&block.name);
            let there = &from[stage].program.blocks().blocks;
            let there = there.iter().position(|b| b.name == name)?;
            all[stage].blocks.push([here as u8, there as u8]);
        }
        Some(all)
    }
}

impl Executable {
    /// Take over what the programs of a pipeline have got since the last draw.
    #[inline]
    pub(super) fn refresh(&self) {
        if let Some(pair) = &self.pair {
            self.refresh_from(pair);
        }
    }

    fn refresh_from(&self, pair: &Pair) {
        for (stage, (from, copies)) in pair.from.iter().zip(&pair.copies).enumerate() {
            let from = lock(&from.values);
            let mut here = lock(&self.values);
            if here.seen[stage] == Some(from.changes) {
                continue;
            }
            for copy in &copies.words {
                let [to, at, length] = copy.map(usize::from);
                here.numeric[to..][..length].copy_from_slice(&from.numeric[at..][..length]);
            }
            for copy in &copies.samplers {
                let [to, at] = copy.map(usize::from);
                here.samplers[to] = from.samplers[at];
            }
            for copy in &copies.blocks {
                let [to, at] = copy.map(usize::from);
                here.bindings[to] = from.bindings[at];
            }
            here.seen[stage] = Some(from.changes);
            here.mark_dirty();
        }
    }
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        // `Binding` has given the programs back.
        debug_assert!(self.objects.values().flatten().count() == 0);
    }
}

impl Binding {
    /// Give all programs back that pipelines use.
    pub(super) fn drop_pipelines(&mut self) {
        let mut table = lock(&self.objects);
        for pipeline in std::mem::take(&mut self.pipelines.objects)
            .into_values()
            .flatten()
        {
            release(&mut table, pipeline.stages);
            release(&mut table, [pipeline.active]);
        }
    }
}

fn command<T: Default>(call: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    current(|c| outside(c, call))
}

/// The same for commands that give draws another program and nothing else.
fn exchange<T: Default>(call: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    within(|c| outside(c, call))
}

fn outside<T>(c: &mut Binding, call: impl FnOnce(&mut Binding) -> Result<T>) -> Result<T> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    call(c)
}

unsafe extern "C" fn generate(count: i32, names: *mut u32) {
    command(|c| {
        if count < 0 || count > 0 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        let all = &mut c.pipelines;
        all.objects
            .try_reserve(count as usize)
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..count as usize {
            all.last = all.last.checked_add(1).ok_or(OUT_OF_MEMORY)?;
            all.objects.insert(all.last, None);
            // SAFETY: the caller has room for so many names.
            unsafe { names.add(i).write_unaligned(all.last) };
        }
        Ok(())
    })
}

unsafe extern "C" fn delete(count: i32, names: *const u32) {
    command(|c| {
        if count < 0 || count > 0 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        for i in 0..count as usize {
            // SAFETY: the caller has so many names.
            let name = unsafe { names.add(i).read_unaligned() };
            let Some(pipeline) = c.pipelines.objects.remove(&name) else {
                continue;
            };
            if let Some(pipeline) = pipeline {
                let mut table = lock(&c.objects);
                release(&mut table, pipeline.stages);
                release(&mut table, [pipeline.active]);
            }
            if c.pipelines.bound == name {
                c.pipelines.bound = 0;
                c.restart_pipeline();
            }
        }
        Ok(())
    })
}

extern "C" fn is_pipeline(name: u32) -> u8 {
    command(|c| Ok(matches!(c.pipelines.objects.get(&name), Some(Some(_))).into()))
}

extern "C" fn bind(name: u32) {
    exchange(|c| {
        if c.inputs.feedback_running() {
            return Err(INVALID_OPERATION);
        }
        if name != 0 {
            let pipeline = c.pipelines.used(name)?;
            let now = PROGRAM_EPOCH.load(Ordering::Acquire);
            if pipeline.epoch != now {
                // Another context can have linked the programs again.
                let table = lock(&c.objects);
                let parts = pipeline.stages.iter_mut().chain([&mut pipeline.active]);
                for part in parts.flatten() {
                    let link = table.programs.get(&part.name);
                    let binary = link.and_then(|link| link.executable.as_ref());
                    if let Some(new) = binary.filter(|new| !new.same(&part.binary)) {
                        part.binary = new.clone();
                        pipeline.linked = None;
                    }
                }
                pipeline.epoch = now;
            }
        }
        if name != c.pipelines.bound || c.pipelines.stale {
            c.pipelines.bound = name;
            c.restart_pipeline();
        }
        Ok(())
    })
}

/// A program that is ready to be used.
fn part(table: &mut Objects, name: u32) -> Result<Option<Part>> {
    if name == 0 {
        return Ok(None);
    }
    let link = table.program_mut(name)?;
    let binary = link.executable.clone().ok_or(INVALID_OPERATION)?;
    Ok(Some(Part { name, binary }))
}

/// Give a pipeline another program in one place. False if it is the same.
fn replace(table: &mut Objects, place: &mut Option<Part>, new: Option<&Part>) -> bool {
    let same = match (&*place, new) {
        (None, None) => true,
        (Some(old), Some(new)) => old.same(new),
        _ => false,
    };
    if !same {
        if let Some(link) = new.and_then(|new| table.programs.get_mut(&new.name)) {
            link.installed += 1;
        }
        release(table, [std::mem::replace(place, new.cloned())]);
    }
    !same
}

extern "C" fn use_stages(name: u32, stages: u32, program: u32) {
    exchange(|c| {
        if c.pipelines.bound == name && c.inputs.feedback_running() {
            return Err(INVALID_OPERATION);
        }
        let pipeline = c.pipelines.used(name)?;
        let known = STAGES.iter().fold(0, |all, (bit, _)| all | bit);
        if stages != u32::MAX && stages & !known != 0 {
            return Err(INVALID_VALUE);
        }
        let mut table = lock(&c.objects);
        let part = part(&mut table, program)?;
        if program != 0 && !table.program(program)?.separable {
            return Err(INVALID_OPERATION);
        }
        pipeline.validated = false;
        let mut changed = false;
        for (stage, (bit, _)) in STAGES.iter().enumerate() {
            if stages & bit != 0 {
                let new = part.as_ref().filter(|part| part.binary.has(stage));
                changed |= replace(&mut table, &mut pipeline.stages[stage], new);
            }
        }
        drop(table);
        if changed {
            pipeline.linked = None;
            if c.pipelines.bound == name {
                c.restart_pipeline();
            }
        }
        Ok(())
    })
}

extern "C" fn activate(name: u32, program: u32) {
    exchange(|c| {
        let mut table = lock(&c.objects);
        let part = part(&mut table, program)?;
        let pipeline = c.pipelines.used(name)?;
        replace(&mut table, &mut pipeline.active, part.as_ref());
        Ok(())
    })
}

extern "C" fn validate(name: u32) {
    command(|c| {
        let pipeline = c.pipelines.used(name)?;
        let mut problem = pipeline.problem();
        if problem.is_none()
            && let (Some(vertex), Some(fragment)) =
                (pipeline.stage(VERTEX), pipeline.stage(FRAGMENT))
            && !Arc::ptr_eq(vertex, fragment)
        {
            let (vertex, fragment) = (vertex.clone(), fragment.clone());
            problem = c.pair(vertex, fragment).err();
        }
        let pipeline = c.pipelines.used(name)?;
        pipeline.validated = problem.is_none();
        pipeline.log = problem.unwrap_or_default();
        Ok(())
    })
}

unsafe extern "C" fn parameter(name: u32, key: u32, out: *mut i32) {
    command(|c| {
        let pipeline = c.pipelines.used(name)?;
        let name = |part: &Option<Part>| part.as_ref().map_or(0, |part| part.name as i32);
        let value = match key {
            0x8259 => name(&pipeline.active),
            0x8b83 => pipeline.validated.into(),
            0x8b84 if pipeline.log.is_empty() => 0,
            0x8b84 => pipeline.log.len() as i32 + 1,
            _ => {
                let stage = STAGES.iter().position(|&(_, stage)| stage == key);
                name(&pipeline.stages[stage.ok_or(INVALID_ENUM)?])
            }
        };
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: one integer of the caller.
        unsafe { out.write_unaligned(value) };
        Ok(())
    })
}

unsafe extern "C" fn log(name: u32, size: i32, length: *mut i32, out: *mut c_char) {
    command(|c| {
        let pipeline = c.pipelines.objects.get(&name).ok_or(INVALID_VALUE)?;
        let log = pipeline.as_ref().map_or("", |pipeline| &pipeline.log);
        string_output(log, size, length, out)
    })
}

pub(in crate::gl) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenProgramPipelines" => generate as _,
        b"glDeleteProgramPipelines" => delete as _,
        b"glIsProgramPipeline" => is_pipeline as _,
        b"glBindProgramPipeline" => bind as _,
        b"glUseProgramStages" => use_stages as _,
        b"glActiveShaderProgram" => activate as _,
        b"glValidateProgramPipeline" => validate as _,
        b"glGetProgramPipelineiv" => parameter as _,
        b"glGetProgramPipelineInfoLog" => log as _,
        _ => std::ptr::null(),
    }
}
