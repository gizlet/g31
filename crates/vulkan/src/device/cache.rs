//! Device-scoped immutable SPIR-V executables. Only shader inputs, including
//! specialization data, enter the compiler. Fixed state and layout compatibility
//! are validated by the pipeline builders on every hit. Application data can
//! prime the cache but can never be treated as trusted machine code.
use super::*;
use g31_abi::Handle as Token;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, ffi::CString, sync::OnceLock};

const LIMIT: usize = 8 << 20;
const CAPACITY: usize = 128;

mod disk;
mod implicit;
mod vk_fast;
pub(super) use implicit::Programs;
pub(super) use vk_fast::{VkFastCache, VkFastKey};

/// Hash application and engine metadata while the instance creation
/// strings are still borrowed. The filesystem layer also separates processes
/// running different executables, regardless of the names they report.
pub(crate) unsafe fn application(info: *const vk::ApplicationInfo<'_>) -> [u8; 32] {
    let Some(app) = (unsafe { info.as_ref() }) else {
        return [0; 32];
    };
    let mut sum = Sha256::new();
    for (name, version) in [
        (app.p_application_name, app.application_version),
        (app.p_engine_name, app.engine_version),
    ] {
        if !name.is_null() {
            sum.update(unsafe { CStr::from_ptr(name) }.to_bytes());
        }
        sum.update([0]);
        sum.update(version.to_le_bytes());
    }
    sum.update(app.api_version.to_le_bytes());
    sum.finalize().into()
}

pub(crate) fn uuid(gpu: u32, revision: u32) -> [u8; 16] {
    let mut digest = Sha256::new();
    digest.update(b"g31:v7:spirv-cache-v2:compute-v3:graphics-v2");
    digest.update(gpu.to_le_bytes());
    digest.update(revision.to_le_bytes());
    digest.update(env!("G31_VK_COMPILER").as_bytes());
    digest.update(env!("CARGO_PKG_VERSION").as_bytes());
    digest.finalize()[..16].try_into().unwrap()
}

#[derive(Clone, Copy)]
pub(super) enum Profile {
    Standard,
    CompactUniform,
    DrawParameters,
    Dot(g31_abi::DotInfo),
    Atomic(g31_abi::AtomicInfo),
    Scatter(g31_abi::ScatterInfo),
    Vector(g31_abi::VectorInfo, &'static g31_abi::ComputeVector),
    Workgroup(g31_abi::WorkgroupInfo),
    Address(g31_abi::AddressInfo),
    Visibility(g31_abi::VisibilityInfo),
    Subgroup(g31_abi::SubgroupInfo),
    Ballot(g31_abi::BallotInfo),
}
pub(super) struct Executable {
    pub(super) profile: Profile,
    pub(super) raw: Token,
    destroy: unsafe extern "C" fn(Token),
}
// SAFETY: The core exposes immutable programs. All clients retain an Arc
// until after the last query, submission or cache reference.
unsafe impl Send for Executable {}
unsafe impl Sync for Executable {}
impl Drop for Executable {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.destroy)(self.raw) }
        }
    }
}

#[derive(Clone, Copy)]
struct Compiler {
    compute: &'static g31_abi::Compute,
    layout: Option<&'static g31_abi::ComputeLayout>,
    dots: Option<&'static g31_abi::ComputeDot>,
    atomic: Option<&'static g31_abi::ComputeAtomic>,
    scatter: Option<&'static g31_abi::ComputeScatter>,
    vector: Option<&'static g31_abi::ComputeVector>,
    workgroup: Option<&'static g31_abi::ComputeWorkgroup>,
    arithmetic: arithmetic::Enabled,
    graphics: Option<&'static g31_abi::Graphics>,
    draw: Option<&'static g31_abi::GraphicsParameters>,
    address: Option<&'static g31_abi::ComputeAddress>,
    ballots: Option<&'static g31_abi::ComputeBallot>,
    ballot_mask: u32,
    subgroups: Option<&'static g31_abi::ComputeSubgroup>,
    memory_model: Option<&'static g31_abi::ComputeVisibility>,
    device_scope: bool,
    maintenance4: bool,
}
impl Compiler {
    fn check(self, profile: Profile) -> Result {
        match profile {
            Profile::DrawParameters if self.draw.is_none() => Err(UNSUPPORTED),
            Profile::CompactUniform if !self.arithmetic.standard_layout => Err(UNSUPPORTED),
            Profile::Vector(info, table) => {
                if !self.vector.is_some_and(|v| ptr::eq(v, table)) {
                    return Err(UNSUPPORTED);
                }
                let [x, y] = info.local;
                if !(1..=64).contains(&x)
                    || !(1..=64).contains(&y)
                    || x * y > 64
                    || info.shared_bytes > 1024
                    || !info.shared_bytes.is_multiple_of(16)
                    || info.flags & !(g31_abi::VECTOR_UNIFORM | g31_abi::VECTOR_IMAGE) != 0
                    || [info.storage, info.uniform, info.image]
                        .iter()
                        .any(|s| s[0] as usize >= pipeline::MAX_SETS)
                    || info.flags & g31_abi::VECTOR_UNIFORM == 0 && info.uniform != [0; 2]
                    || info.flags & g31_abi::VECTOR_IMAGE == 0 && info.image != [0; 2]
                {
                    return Err(INVALID);
                }
                Ok(())
            }
            Profile::Scatter(info) => {
                if self.scatter.is_none() || info.maintenance4 == 1 && !self.maintenance4 {
                    return Err(UNSUPPORTED);
                }
                if info.set as usize >= pipeline::MAX_SETS
                    || info.maintenance4 > 1
                    || info.push_bytes > 64
                    || !info.push_bytes.is_multiple_of(4)
                    || info.push_mask >> (info.push_bytes / 4) != 0
                    || !(4..=4096).contains(&info.required_bytes)
                    || !info.required_bytes.is_multiple_of(4)
                {
                    return Err(INVALID);
                }
                Ok(())
            }
            Profile::Atomic(info) => {
                if self.atomic.is_none() {
                    return Err(UNSUPPORTED);
                }
                if !(1..=subgroup::MAX_LOCAL).contains(&info.local_x)
                    || info.set as usize >= pipeline::MAX_SETS
                    || !info.push_bytes.is_multiple_of(4)
                    || info.push_bytes as usize > pipeline::MAX_PUSH
                    || info.return_values > 1
                    || info.reserved != 0
                    || info.push_mask >> (info.push_bytes / 4) != 0
                {
                    return Err(INVALID);
                }
                Ok(())
            }
            Profile::Workgroup(info) => {
                if self.workgroup.is_none() || info.maintenance4 != 0 && !self.maintenance4 {
                    return Err(UNSUPPORTED);
                }
                if info.maintenance4 > 1 || !(1..=subgroup::MAX_LOCAL).contains(&info.local_x) {
                    return Err(INVALID);
                }
                Ok(())
            }
            Profile::Dot(info) => self
                .arithmetic
                .dot_bytes(info, self.maintenance4)
                .map(|_| ()),
            _ => Ok(()),
        }
    }
    fn from_device(d: &Logical) -> Self {
        Self {
            compute: d.compute,
            vector: d.vector_ops(),
            scatter: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_scatter() }),
            atomic: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_atomic() }),
            layout: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_layout() }),
            workgroup: d
                .queue
                .backend
                .render
                .as_ref()
                .filter(|_| d.zero_workgroup)
                .and_then(|r| unsafe { r.api.compute_workgroup() }),
            dots: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_dot() }),
            arithmetic: d.arithmetic,
            ballot_mask: d.ballot_mask,
            ballots: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_ballot() }),
            // SAFETY: Render owns a negotiated, process-lifetime root.
            subgroups: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| unsafe { r.api.compute_subgroup() }),
            memory_model: d.memory_model,
            device_scope: d.device_scope,
            address: d.addresses.as_ref().map(|a| a.ops),
            draw: d
                .queue
                .backend
                .render
                .as_ref()
                .filter(|_| d.draw_parameters)
                .and_then(|r| unsafe { r.api.graphics_parameters() }),
            graphics: d
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| graphics::table(r)),
            maintenance4: d.maintenance4,
        }
    }
}

#[derive(PartialEq, Eq)]
struct Stage {
    requirements: Requirements,
    words: Vec<u32>,
    name: CString,
}
impl Stage {
    fn new(words: &[u32], entry: &CStr) -> Result<Self> {
        if !(5..=32768).contains(&words.len())
            || words[0] != 0x07230203
            || !(1..=256).contains(&entry.to_bytes().len())
        {
            return Err(INVALID);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(words.len()).map_err(|_| OOM)?;
        data.extend_from_slice(words);
        Ok(Self {
            requirements: Requirements::parse(words),
            words: data,
            name: entry.to_owned(),
        })
    }
    fn bytes(&self) -> usize {
        self.words.len() * 4 + self.name.as_bytes().len() + 8
    }
}

#[derive(Default, PartialEq, Eq)]
struct Requirements {
    dot: bool,
    workgroup: bool,
    draw: bool,
    byte_vectors: bool,
    short_vectors: bool,
    physical: bool,
    vulkan: bool,
    device: bool,
    local_size_id: bool,
    atomic_add: bool,
    atomic: bool,
    scatter: bool,
    vector: bool,
    subgroup: bool,
    ballot: Option<u32>,
}

impl Requirements {
    fn parse(words: &[u32]) -> Self {
        // Only classify features here. The compiler independently checks
        // every type, memory operation, scope, instruction and operand.
        let mut req = Requirements::default();
        let (mut logical, mut compute) = (false, false);
        let (mut stores, mut locals, mut selection) = (0, false, false);
        // Track type declarations, not shader names or entry-point IDs.
        // A runtime array of four FP32 components has a distinct backend.
        let mut types = [0u8; 4096];
        let mut code = &words[5..];
        while let Some(&word) = code.first() {
            let n = (word >> 16) as usize;
            if n == 0 || n > code.len() {
                break;
            }
            match (word & 0xffff, &code[1..n]) {
                (22, [id @ 1..=4095, 32]) => types[*id as usize] = 1,
                (23, [id @ 1..=4095, t @ 1..=4095, 4]) if types[*t as usize] == 1 => {
                    types[*id as usize] = 2
                }
                (29, [_, t @ 1..=4095]) if logical && compute && types[*t as usize] == 2 => {
                    req.vector = true
                }
                // OpVariable in Workgroup storage. Route even an unused
                // declaration through the compiler that checks its initializer.
                (59, [_, _, 4, ..]) => req.workgroup = true,
                (59, [_, _, 7, ..]) => locals = true, // Function
                (62, _) => stores += 1,
                (247, _) => selection = true,    // OpSelectionMerge
                (17, [4427]) => req.draw = true, // OpCapability DrawParameters
                (17, [6016..=6019]) => req.dot = true,
                (17, [39]) => req.byte_vectors = true,
                (17, [22]) => req.short_vectors = true,
                (17, [61]) => req.subgroup = true, // GroupNonUniform
                (17, [64]) if req.ballot.is_none() => {
                    // GroupNonUniformBallot
                    req.subgroup = true;
                    req.ballot = Some(ballot::requirements(words));
                }
                (17, [5345]) => req.vulkan = true,
                (17, [5346]) => {
                    req.vulkan = true;
                    req.device = true;
                }
                (14, [address, model]) => {
                    req.physical = *address == 5348;
                    req.vulkan |= *model == 3;
                    logical = (*address, *model) == (0, 1); // Logical GLSL450
                }
                (15, [5, ..]) => compute = true,
                (331, [_, 38, ..]) => req.local_size_id = true,
                (234, _) if req.vulkan => req.atomic_add = true, // visibility producer
                (229 | 230 | 234 | 236..=242, _) if logical && compute && !req.vulkan => {
                    req.atomic = true;
                }
                (54, _) if req.physical || !(req.vulkan || logical && compute) => break,
                _ => (),
            }
            code = &code[n..];
        }
        // Ordinary scalar programs may store repeatedly to function
        // variables but have one terminal storage write and no branch.
        // Filter unambiguous multi-write producers on older cores before
        // an unsupported key could invalidate unrelated cache entries.
        req.scatter = !req.vector
            && logical
            && compute
            && !req.vulkan
            && !req.workgroup
            && !req.atomic
            && !req.dot
            && !req.subgroup
            && (selection || (!locals && stores > 1));
        req
    }

    fn supported(&self, device: Compiler) -> bool {
        (device.maintenance4 || !self.local_size_id)
            && (!self.atomic || device.atomic.is_some())
            && (!self.scatter || device.scatter.is_some())
            && (!self.vector || device.vector.is_some())
            && (!self.workgroup || self.vector || device.workgroup.is_some())
            && (!self.dot
                || device.dots.is_some()
                    && device.arithmetic.dot
                    && (!self.byte_vectors || device.arithmetic.int8)
                    && (!self.short_vectors || device.arithmetic.int16))
            && (device.address.is_some() || !self.physical)
            && (device.subgroups.is_some() || !self.subgroup)
            && self
                .ballot
                .is_none_or(|mask| device.ballots.is_some() && mask & !device.ballot_mask == 0)
            && (device.memory_model.is_some() || !self.vulkan)
            && (device.device_scope || !self.device)
    }
}

#[derive(PartialEq, Eq)]
enum Input {
    Compute(Stage, Vec<[u32; 2]>),
    Graphics(Stage, Stage),
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Key(Arc<Input>);
impl Key {
    pub(super) fn compute(words: &[u32], entry: &CStr, specs: &[[u32; 2]]) -> Result<Self> {
        if specs.len() > 62 {
            return Err(INVALID);
        }
        let mut values = specs.to_vec();
        values.sort_unstable();
        if values.windows(2).any(|p| p[0][0] == p[1][0]) {
            return Err(INVALID);
        }
        Ok(Self(Arc::new(Input::Compute(
            Stage::new(words, entry)?,
            values,
        ))))
    }
    pub(super) fn graphics(v: &[u32], vs: &CStr, f: &[u32], fs: &CStr) -> Result<Self> {
        Ok(Self(Arc::new(Input::Graphics(
            Stage::new(v, vs)?,
            Stage::new(f, fs)?,
        ))))
    }
    fn bytes(&self) -> usize {
        1 + match &*self.0 {
            Input::Compute(s, specs) => s.bytes() + 4 + specs.len() * 8,
            Input::Graphics(v, f) => v.bytes() + f.bytes(),
        }
    }
    fn supported(&self, device: Compiler) -> bool {
        match &*self.0 {
            Input::Compute(s, _) => !s.requirements.draw && s.requirements.supported(device),
            Input::Graphics(v, f) => {
                (!v.requirements.draw || device.draw.is_some())
                    && !f.requirements.draw
                    && !v.requirements.workgroup
                    && !f.requirements.workgroup
                    && !v.requirements.atomic
                    && !f.requirements.atomic
                    && !v.requirements.dot
                    && !f.requirements.dot
                    && !v.requirements.subgroup
                    && !f.requirements.subgroup
                    && v.requirements.supported(device)
                    && f.requirements.supported(device)
                    && (device.maintenance4 || !pipeline::needs_maintenance4(&v.words, &f.words))
            }
        }
    }
    fn build(&self, device: Compiler) -> Result<Arc<Executable>> {
        // SAFETY: keys own the complete aligned input and NUL-terminated
        // entry names. Every resulting token uses its originating table.
        let program = unsafe {
            match &*self.0 {
                Input::Compute(s, specs) if s.requirements.vector => {
                    let ops = device.vector.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::VectorInfo::default();
                    let raw = (ops.compile_vector)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Vector(info, ops),
                        raw,
                        destroy: ops.destroy_vector,
                    }
                }
                Input::Compute(s, specs) if s.requirements.workgroup => {
                    let ops = device.workgroup.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::WorkgroupInfo::default();
                    let raw = (ops.compile_workgroup)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Workgroup(info),
                        raw,
                        destroy: ops.destroy_workgroup,
                    }
                }
                Input::Compute(s, specs) if s.requirements.dot => {
                    let ops = device.dots.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::DotInfo::default();
                    let raw = (ops.compile_dot)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Dot(info),
                        raw,
                        destroy: ops.destroy_dot,
                    }
                }
                Input::Compute(s, specs) if s.requirements.ballot.is_some() => {
                    let ops = device.ballots.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::BallotInfo::default();
                    let raw = (ops.compile_ballot)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    let program = Executable {
                        profile: Profile::Ballot(info),
                        raw,
                        destroy: ops.destroy_ballot,
                    };
                    if info.requires & !device.ballot_mask != 0 {
                        return Err(UNSUPPORTED);
                    }
                    program
                }
                Input::Compute(s, specs) if s.requirements.subgroup => {
                    let ops = device.subgroups.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::SubgroupInfo::default();
                    let raw = (ops.compile_subgroup)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Subgroup(info),
                        raw,
                        destroy: ops.destroy_subgroup,
                    }
                }
                Input::Compute(s, specs)
                    if s.requirements.vulkan
                        && !s.requirements.physical
                        && s.requirements.atomic_add =>
                {
                    let ops = device.memory_model.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::VisibilityInfo::default();
                    let raw = (ops.compile_visibility)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    let result = Executable {
                        profile: Profile::Visibility(info),
                        raw,
                        destroy: ops.destroy_visibility,
                    };
                    if info.device_scope != 0 && !device.device_scope {
                        return Err(UNSUPPORTED);
                    }
                    result
                }
                Input::Compute(s, specs) if s.requirements.physical => {
                    let ops = device.address.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::AddressInfo::default();
                    let raw = (ops.compile_address)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Address(info),
                        raw,
                        destroy: ops.destroy_address,
                    }
                }
                Input::Compute(s, specs) if s.requirements.atomic => {
                    let ops = device.atomic.ok_or(UNSUPPORTED)?;
                    let mut info = g31_abi::AtomicInfo::default();
                    let raw = (ops.compile_atomic)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut info,
                    );
                    Executable {
                        profile: Profile::Atomic(info),
                        raw,
                        destroy: ops.destroy_atomic,
                    }
                }
                Input::Compute(s, specs) if device.layout.is_some() => {
                    let ops = device.layout.unwrap();
                    let mut compact = 0;
                    let raw = (ops.compile_layout)(
                        s.words.as_ptr(),
                        s.words.len(),
                        s.name.as_ptr(),
                        specs.as_ptr().cast(),
                        specs.len(),
                        &mut compact,
                    );
                    if raw.is_null()
                        && let Some(scatter) = device.scatter
                    {
                        let mut info = g31_abi::ScatterInfo::default();
                        let raw = (scatter.compile_scatter)(
                            s.words.as_ptr(),
                            s.words.len(),
                            s.name.as_ptr(),
                            specs.as_ptr().cast(),
                            specs.len(),
                            &mut info,
                        );
                        let executable = Executable {
                            profile: Profile::Scatter(info),
                            raw,
                            destroy: scatter.destroy_scatter,
                        };
                        if raw.is_null() {
                            return Err(INVALID);
                        }
                        device.check(executable.profile)?;
                        return Ok(Arc::new(executable));
                    }
                    let program = Executable {
                        profile: if compact == 0 {
                            Profile::Standard
                        } else {
                            Profile::CompactUniform
                        },
                        raw,
                        destroy: device.compute.destroy,
                    };
                    if compact > 1 {
                        return Err(INVALID);
                    }
                    program
                }
                Input::Compute(s, specs) => {
                    let ops = device.compute;
                    Executable {
                        profile: Profile::Standard,
                        raw: (ops.compile)(
                            s.words.as_ptr(),
                            s.words.len(),
                            s.name.as_ptr(),
                            specs.as_ptr().cast(),
                            specs.len(),
                        ),
                        destroy: ops.destroy,
                    }
                }
                Input::Graphics(v, f) => {
                    let ops = device.graphics.ok_or(UNSUPPORTED)?;
                    let (profile, compile) = if v.requirements.draw {
                        (
                            Profile::DrawParameters,
                            device.draw.ok_or(UNSUPPORTED)?.compile_draw,
                        )
                    } else {
                        (Profile::Standard, ops.compile)
                    };
                    Executable {
                        profile,
                        raw: compile(
                            v.words.as_ptr(),
                            v.words.len(),
                            v.name.as_ptr(),
                            f.words.as_ptr(),
                            f.words.len(),
                            f.name.as_ptr(),
                        ),
                        destroy: ops.destroy,
                    }
                }
            }
        };
        if program.raw.is_null() {
            return Err(if matches!(&*self.0, Input::Compute(..)) {
                INVALID
            } else {
                UNSUPPORTED
            });
        }
        // Some layouts can only be classified after the compiler has
        // validated the entire declared type graph. Never cache a token
        // requiring a feature disabled on the receiving logical device.
        device.check(program.profile)?;
        Ok(Arc::new(program))
    }
}

type Program = Result<Arc<Executable>>;
type Flight = Arc<OnceLock<Program>>;
#[derive(Default)]
struct Entries {
    ready: VecDeque<(Key, Arc<Executable>)>,
    active: Vec<(Key, Flight)>,
    bytes: usize,
}
#[derive(Default)]
pub(super) struct Store(Mutex<Entries>);
pub(super) struct Cache {
    pub(super) device: vk::Device,
    entries: Store,
}
impl Object for vk::PipelineCache {
    type Data = Cache;
}

pub(super) unsafe fn resolve<'a>(
    device: vk::Device,
    handle: vk::PipelineCache,
) -> Result<Option<&'a Cache>> {
    if handle == vk::PipelineCache::null() {
        return Ok(None);
    }
    let cache = unsafe { handle.get()? };
    if cache.device != device {
        return Err(INVALID);
    }
    Ok(Some(cache))
}

impl Entries {
    fn insert(&mut self, key: Key, value: Arc<Executable>) -> Result {
        if self.ready.iter().any(|(k, _)| *k == key) {
            return Ok(());
        }
        self.ready.try_reserve(1).map_err(|_| OOM)?;
        let bytes = key.bytes();
        while self.ready.len() >= CAPACITY || self.bytes + bytes > LIMIT {
            let Some((old, _)) = self.ready.pop_front() else {
                return Err(OOM);
            };
            self.bytes -= old.bytes();
        }
        self.ready.push_back((key, value));
        self.bytes += bytes;
        Ok(())
    }
}

impl Store {
    fn lookup(
        &self,
        key: Key,
        fail: bool,
        build: impl FnOnce() -> Program,
    ) -> Result<(Arc<Executable>, bool)> {
        let slot = {
            let mut table = self.0.lock().unwrap();
            if let Some(i) = table.ready.iter().position(|(k, _)| *k == key) {
                let pair = table.ready.remove(i).unwrap();
                let hit = pair.1.clone();
                table.ready.push_back(pair);
                return Ok((hit, true));
            }
            if fail {
                return Err(vk::Result::PIPELINE_COMPILE_REQUIRED);
            }
            if let Some((_, slot)) = table.active.iter().find(|(k, _)| *k == key) {
                slot.clone()
            } else {
                if table.active.len() >= CAPACITY {
                    return Err(OOM);
                }
                table.active.try_reserve(1).map_err(|_| OOM)?;
                let slot = Arc::new(OnceLock::new());
                table.active.push((key.clone(), slot.clone()));
                slot
            }
        };
        // Only a caller with the same complete key waits on this cell.
        // No compiler or user callbacks execute under the table lock.
        let result = slot.get_or_init(build).clone();
        let mut table = self.0.lock().unwrap();
        if let Some(i) = table.active.iter().position(|(_, v)| Arc::ptr_eq(v, &slot)) {
            table.active.swap_remove(i);
            if let Ok(program) = &result {
                // A failed optional insertion must not discard a valid result.
                let _ = table.insert(key, program.clone());
            }
        }
        result.map(|p| (p, false))
    }
}

pub(super) fn obtain(
    logical: &Logical,
    cache: Option<&Cache>,
    key: Key,
    flags: vk::PipelineCreateFlags,
) -> Result<(Arc<Executable>, bool)> {
    let compiler = Compiler::from_device(logical);
    if !key.supported(compiler) {
        return Err(UNSUPPORTED);
    }
    let fail = flags.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
    let store = cache.map_or_else(|| logical.programs.store(), |c| &c.entries);
    let (program, hit) = store.lookup(key.clone(), fail, || key.build(compiler))?;
    compiler.check(program.profile)?;
    Ok((program, hit && cache.is_some()))
}

mod blob;
#[cfg(test)]
mod tests;

unsafe extern "system" fn create_cache(
    device: vk::Device,
    input: *const vk::PipelineCacheCreateInfo<'_>,
    allocator: Alloc<'_>,
    out: *mut vk::PipelineCache,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::PipelineCache::null());
        let info = &items(input, 1)?[0];
        if info.s_type != vk::StructureType::PIPELINE_CACHE_CREATE_INFO || !info.p_next.is_null() {
            return Err(INVALID);
        }
        let d = device.get()?;
        if !vk::PipelineCacheCreateFlags::EXTERNALLY_SYNCHRONIZED.contains(info.flags)
            || !info.flags.is_empty() && !d.cache_control
        {
            return Err(UNSUPPORTED);
        }
        let mut entries = Store::default();
        if info.initial_data_size > 0 {
            if info.p_initial_data.is_null() {
                return Err(INVALID);
            }
            if info.initial_data_size <= blob::MAX {
                // A damaged or incompatible cache is treated as empty.
                // Check all lengths and the digest before compilation. The
                // normal compiler and feature gates remain authoritative.
                let data = std::slice::from_raw_parts(
                    info.p_initial_data.cast::<u8>(),
                    info.initial_data_size,
                );
                let compiler = Compiler::from_device(d);
                if let Some(keys) = blob::for_device(d.gpu_id, d.revision, data, compiler) {
                    let table = entries.0.get_mut().unwrap();
                    for k in keys.into_iter().rev() {
                        if !k.supported(compiler) {
                            continue;
                        }
                        let p = match k.build(compiler) {
                            Ok(p) => p,
                            Err(UNSUPPORTED) if matches!(&*k.0, Input::Compute(..)) => continue,
                            Err(_) => {
                                *table = Entries::default();
                                break;
                            }
                        };
                        table.insert(k, p)?;
                    }
                }
            }
        }
        create(out, allocator, Cache { device, entries })
    })
}

unsafe extern "system" fn get_data(
    device: vk::Device,
    cache: vk::PipelineCache,
    size: *mut usize,
    out: *mut c_void,
) -> vk::Result {
    status(|| unsafe {
        if size.is_null() || !size.is_aligned() {
            return Err(INVALID);
        }
        let d = device.get()?;
        let c = resolve(device, cache)?.ok_or(INVALID)?;
        let table = c.entries.0.lock().unwrap();
        let required = table.size();
        if out.is_null() {
            size.write(required);
            return Ok(());
        }
        let part = table.write(d.gpu_id, d.revision, size.read())?;
        if !part.is_empty() {
            ptr::copy_nonoverlapping(part.as_ptr(), out.cast(), part.len())
        }
        size.write(part.len());
        if part.len() < required {
            return Err(vk::Result::INCOMPLETE);
        }
        Ok(())
    })
}

unsafe extern "system" fn merge(
    device: vk::Device,
    destination: vk::PipelineCache,
    count: u32,
    sources: *const vk::PipelineCache,
) -> vk::Result {
    status(|| unsafe {
        let dst = resolve(device, destination)?.ok_or(INVALID)?;
        if count == 0 {
            return Err(INVALID);
        }
        let inputs = items(sources, count)?;
        for &src in inputs {
            if src == destination || resolve(device, src)?.is_none() {
                return Err(INVALID);
            }
        }
        for &src in inputs {
            // Snapshot one source at a time. Never nest source and
            // destination locks, even when called from other threads.
            let entries = {
                let c = src.get()?;
                let table = c.entries.0.lock().unwrap();
                let mut copy = Vec::new();
                copy.try_reserve_exact(table.ready.len()).map_err(|_| OOM)?;
                copy.extend(table.ready.iter().cloned());
                copy
            };
            let mut table = dst.entries.0.lock().unwrap();
            for (key, program) in entries {
                table.insert(key, program)?
            }
        }
        Ok(())
    })
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreatePipelineCache" => entry!(create_cache, vk::PFN_vkCreatePipelineCache),
        b"vkDestroyPipelineCache" => {
            entry!(destroy::<vk::PipelineCache>, vk::PFN_vkDestroyPipelineCache)
        }
        b"vkGetPipelineCacheData" => entry!(get_data, vk::PFN_vkGetPipelineCacheData),
        b"vkMergePipelineCaches" => entry!(merge, vk::PFN_vkMergePipelineCaches),
        _ => None,
    }
}
