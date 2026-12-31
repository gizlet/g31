//! SPIR-V compilation is performed by the single linked core. Only the
//! reflected descriptors and resolved scalar inputs reach execution.
use super::{
    binding::{Bound, Layout},
    memory::View,
    *,
};

#[cfg(test)]
mod atomic_tests;
#[cfg(test)]
mod ballot_tests;
pub(super) mod creation;
#[cfg(test)]
mod dot_tests;
pub(crate) mod general;
#[cfg(test)]
mod indexed;
mod interface;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod scatter_tests;
pub(super) mod specializations;
#[cfg(test)]
mod subgroup_tests;
mod uniforms;
mod vector;
#[cfg(test)]
mod visibility_tests;
pub(super) use interface::needs_maintenance4;

pub(super) const MAX_PUSH: usize = 62 * 4;
pub(super) const MAX_SETS: usize = 8;
pub(super) struct Module {
    pub device: vk::Device,
    pub words: Vec<u32>,
}
impl Object for vk::ShaderModule {
    type Data = Module;
}

#[derive(PartialEq, Eq)]
pub(super) struct PipelineLayout {
    pub robust: bool,
    pub device: vk::Device,
    pub sets: Vec<Arc<Layout>>,
    /// The end of the range for compute shaders, and its words.
    pub push: usize,
    pub push_words: u64,
    /// The words that the stages of a graphics pipeline can read.
    pub graphics_push: u64,
}
impl PipelineLayout {
    // The compute profile admits a single contiguous range. Comparing
    // its first and end word is equivalent to comparing the whole mask.
    pub(super) fn push_range(&self) -> [u8; 2] {
        [
            self.push_words.trailing_zeros() as u8,
            (self.push / 4) as u8,
        ]
    }
    pub(super) fn covers_prefix(&self, bytes: usize) -> bool {
        bytes == 0 || bytes <= self.push && self.push_words & 1 != 0
    }
}
impl Object for vk::PipelineLayout {
    type Data = Arc<PipelineLayout>;
}

pub(super) struct Kernel {
    pub layout: Arc<PipelineLayout>,
    pub set: usize,
    pub bytes: usize,
    uniforms: Vec<g31_abi::UniformWord>,
    buffer_words: usize,
    pub local_x: u32,
    pub indexed: bool,
    program: Arc<cache::Executable>,
    ops: &'static g31_abi::Compute,
}
#[derive(Clone)]
pub(super) enum Pipeline {
    General(Arc<general::Kernel>),
    Compute(Arc<Kernel>),
    Address(Arc<address::Kernel>),
    Graphics(Arc<super::graphics::Pipeline>),
    VkGraphics(Arc<super::graphics::vk_fast::VkPipeline>),
}
impl Object for vk::Pipeline {
    type Data = Pipeline;
}
impl Pipeline {
    /// The device of a compute pipeline.
    pub(super) fn for_dispatches(&self) -> Option<vk::Device> {
        Some(match self {
            Self::General(k) => k.layout.device,
            Self::Compute(k) => k.layout.device,
            Self::Address(k) => k.layout.device,
            Self::Graphics(_) | Self::VkGraphics(_) => return None,
        })
    }
}

pub(crate) struct Recorded {
    pub(super) kernel: Arc<Kernel>,
    pub(super) push: Vec<u8>,
    pub(super) binding: Bound,
    pub(super) inputs: Vec<(usize, Bound)>,
    // Zero is exclusively the deferred size of an indirect dispatch. A
    // direct zero-work command never reaches the execution queue.
    pub(super) groups_x: u32,
    pub(super) groups_y: u32,
    pub(super) indirect: Option<(std::sync::Weak<memory::Backing>, u64)>,
}

pub(crate) struct Invocation {
    kernel: Arc<Kernel>,
    pub(crate) push: Vec<u8>,
    reads: Vec<(usize, View)>,
    output: View,
    pub(crate) groups_x: u32,
    pub(crate) groups_y: u32,
    pub(crate) storage_image: Option<Arc<image::Binding>>,
    indirect: Option<(Arc<memory::Allocation>, u64)>,
}

impl Kernel {
    pub(super) fn supports_indirect(&self) -> bool {
        !matches!(
            self.program.profile,
            cache::Profile::Scatter(_) | cache::Profile::Vector(..)
        )
    }
    pub(super) fn capture_push(&self, bytes: &[u8; MAX_PUSH]) -> Result<Vec<u8>> {
        let mut push = Vec::new();
        push.try_reserve_exact(self.bytes).map_err(|_| OOM)?;
        push.extend_from_slice(&bytes[..self.bytes]);
        if let cache::Profile::Atomic(_) | cache::Profile::Scatter(_) = self.program.profile {
            for (i, word) in push.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if self.push_mask() & (1 << i) == 0 {
                    word.fill(0);
                }
            }
        }
        if let cache::Profile::Ballot(info) = self.program.profile {
            // A fixed source can leave the first word entirely outside the
            // declared push range. Do not pass unrelated bytes into the core.
            if info.push_mask & 1 == 0 {
                push[..4].fill(0);
            } else if u32::from_ne_bytes(push[..4].try_into().unwrap()) >= g31_abi::SUBGROUP_SIZE {
                return Err(INVALID);
            }
        }
        Ok(push)
    }
    pub(super) fn push_mask(&self) -> u64 {
        match self.program.profile {
            cache::Profile::Ballot(info) => info.push_mask.into(),
            cache::Profile::Atomic(info) => info.push_mask,
            cache::Profile::Scatter(info) => info.push_mask.into(),
            _ => (1u64 << (self.bytes / 4)) - 1,
        }
    }
    fn required(&self, x: u32) -> std::result::Result<u64, Error> {
        if let cache::Profile::Scatter(info) = self.program.profile {
            return if x == 1 {
                Ok(u64::from(info.required_bytes))
            } else {
                Err(Error::InvalidRange)
            };
        }
        match (self.indexed, x) {
            (false, 1) => Ok(4),
            (true, 1..=65535) => {
                let stride = match self.program.profile {
                    cache::Profile::Visibility(_) => 16,
                    cache::Profile::Subgroup(_) => g31_abi::SUBGROUP_STRIDE,
                    cache::Profile::Ballot(info) => u64::from(info.stride),
                    cache::Profile::Standard | cache::Profile::CompactUniform => 4,
                    cache::Profile::Dot(_) => g31_abi::DOT_STRIDE,
                    cache::Profile::Atomic(info) => {
                        // Every invocation updates word zero, even when its
                        // optional previous value goes outside a robust range.
                        let words = 1 + u64::from(info.return_values)
                            * u64::from(x)
                            * u64::from(self.local_x);
                        return Ok(4 * words);
                    }
                    cache::Profile::Workgroup(_) => g31_abi::WORKGROUP_STRIDE,
                    cache::Profile::DrawParameters
                    | cache::Profile::Vector(..)
                    | cache::Profile::Address(_)
                    | cache::Profile::Scatter(_) => {
                        return Err(Error::InvalidRange);
                    }
                };
                Ok(u64::from(x) * u64::from(self.local_x) * stride)
            }
            _ => Err(Error::InvalidRange),
        }
    }
}

impl Recorded {
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn seal(&self, h: &mut sha2::Sha256) -> Option<()> {
        use sha2::Digest;
        let (indirect, at) = self.indirect.as_ref()?;
        h.update(indirect.as_ptr().addr().to_le_bytes());
        h.update(at.to_le_bytes());
        h.update(Arc::as_ptr(&self.kernel).addr().to_le_bytes());
        h.update(self.groups_x.to_le_bytes());
        h.update(self.groups_y.to_le_bytes());
        h.update(self.push.len().to_le_bytes());
        h.update(&self.push);
        self.binding.seal(h)?;
        h.update(self.inputs.len().to_le_bytes());
        for (index, input) in &self.inputs {
            h.update(index.to_le_bytes());
            input.seal(h)?;
        }
        Some(())
    }

    pub(crate) fn live(&self) -> bool {
        self.indirect
            .as_ref()
            .is_none_or(|(commands, _)| commands.upgrade().is_some_and(|b| b.memory.live()))
            && self.binding.live(&self.kernel.layout, self.kernel.set)
            && self.check_inputs().is_ok()
    }

    fn output(&self) -> std::result::Result<View, Error> {
        let output = self
            .binding
            .resolve(&self.kernel.layout, self.kernel.set)
            .map_err(|_| Error::StaleObject)?;
        // A valid descriptor can be captured before an earlier transfer
        // has written the indirect command. Validate its final span at start.
        let scatter = !self.kernel.supports_indirect();
        let bytes = if self.indirect.is_some() {
            if scatter {
                return Err(Error::InvalidRange);
            }
            // Even a non-robust 1..3 byte descriptor is valid when no
            // work executes. The helper rejects an unsafe positive count.
            1
        } else {
            self.kernel.required_xy(self.groups_x, self.groups_y)?
        };
        if output.range == 0
            || self.kernel.vector() && !output.offset.is_multiple_of(16)
            || (bytes > output.range && (scatter || !self.kernel.layout.robust))
        {
            return Err(Error::InvalidRange);
        }
        Ok(output)
    }

    pub(super) fn preflight(&self) -> Result {
        if !self.kernel.layout.sets[self.kernel.set].late {
            self.output().map_err(error)?;
        }
        self.check_inputs()
    }

    pub(crate) fn resolve(&self) -> std::result::Result<Invocation, Error> {
        // Late descriptors are resolved for each executable instance. A
        // later update cannot change an already accepted BO or byte range.
        let output = self.output()?;
        let indirect = match &self.indirect {
            Some((binding, offset)) => {
                let object = binding
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                Some((object.memory.clone(), *offset))
            }
            None => None,
        };
        let storage_image = self.image().map_err(|_| Error::StaleObject)?;
        if storage_image
            .as_ref()
            .is_some_and(|i| Arc::ptr_eq(&i.backing.memory, &output.memory))
        {
            return Err(Error::InvalidRange);
        }
        let uniforms::Parameters { push, reads } = self.inputs()?;
        Ok(Invocation {
            kernel: self.kernel.clone(),
            push,
            reads,
            output,
            groups_x: self.groups_x,
            groups_y: self.groups_y,
            storage_image,
            indirect,
        })
    }
}

impl Invocation {
    pub(crate) fn belongs_to(&self, render: &Arc<crate::queue::Render>) -> bool {
        self.output
            .memory
            .render
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, render))
            && self.storage_image.as_ref().is_none_or(|image| {
                image
                    .backing
                    .memory
                    .render
                    .as_ref()
                    .is_some_and(|owner| Arc::ptr_eq(owner, render))
            })
            && self.reads.iter().all(|(_, v)| {
                v.memory
                    .render
                    .as_ref()
                    .is_some_and(|owner| Arc::ptr_eq(owner, render))
            })
            && self.indirect.as_ref().is_none_or(|(mem, _)| {
                mem.render
                    .as_ref()
                    .is_some_and(|owner| Arc::ptr_eq(owner, render))
            })
    }

    pub(crate) fn start(
        &self,
    ) -> std::result::Result<Option<(&'static g31_abi::Api, g31_abi::Handle)>, Error> {
        let mem = &self.output.memory;
        let render = mem.render.as_ref().ok_or(Error::DeviceLost)?;
        if !self.belongs_to(render) {
            return Err(Error::ForeignFile);
        }
        let mut data = [0u8; MAX_PUSH];
        let constants = self.constants(render, &mut data)?;
        if self.kernel.vector() {
            return self
                .start_vector(render, constants)
                .map(|f| Some((render.api, f)));
        }
        // Preserve the live argument BO and exact 12-byte offset. No host
        // count is read or cached, even on a replay or a zero dispatch.
        if let Some((commands, offset)) = &self.indirect {
            let command = g31_abi::IndirectDispatch {
                arguments: commands.bo,
                offset: *offset,
                robust: self.kernel.layout.robust.into(),
                reserved: 0,
            };
            // SAFETY: all tokens remain pinned through acceptance. A
            // separate typed callback is selected for each compiler.
            let fence = unsafe {
                let ops = render.api.compute_indirect().ok_or(Error::DeviceLost)?;
                let submit = match self.kernel.program.profile {
                    cache::Profile::Standard | cache::Profile::CompactUniform => ops.standard,
                    cache::Profile::Visibility(_) => ops.visibility,
                    cache::Profile::Subgroup(_) => ops.subgroup,
                    cache::Profile::Ballot(_) => ops.ballot,
                    cache::Profile::Dot(_) => ops.dot,
                    cache::Profile::Atomic(_) => {
                        render
                            .api
                            .compute_atomic()
                            .ok_or(Error::DeviceLost)?
                            .submit_atomic_indirect
                    }
                    cache::Profile::Workgroup(_) => ops.workgroup,
                    cache::Profile::DrawParameters
                    | cache::Profile::Vector(..)
                    | cache::Profile::Address(_)
                    | cache::Profile::Scatter(_) => {
                        return Err(Error::InvalidRange);
                    }
                };
                submit(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    self.output.range,
                    &command,
                )
            };
            return if fence.is_null() {
                Err(Error::DeviceLost)
            } else {
                Ok(Some((render.api, fence)))
            };
        }
        let groups_x = self.groups_x;
        let short = self.kernel.required(groups_x)? > self.output.range;
        if self.output.range == 0
            || short
                && (!self.kernel.layout.robust
                    || matches!(self.kernel.program.profile, cache::Profile::Scatter(_)))
        {
            return Err(Error::InvalidRange);
        }
        // SAFETY: private immutable ownership covers the executable, bytes,
        // writable BO and validated 4-byte offset through the core call.
        let fence = unsafe {
            if let Some(submit) = match self.kernel.program.profile {
                cache::Profile::Scatter(_) => Some(
                    render
                        .api
                        .compute_scatter()
                        .ok_or(Error::DeviceLost)?
                        .submit_scatter,
                ),
                cache::Profile::Workgroup(_) => Some(
                    render
                        .api
                        .compute_workgroup()
                        .ok_or(Error::DeviceLost)?
                        .submit_workgroup,
                ),
                cache::Profile::Atomic(_) => Some(
                    render
                        .api
                        .compute_atomic()
                        .ok_or(Error::DeviceLost)?
                        .submit_atomic,
                ),
                _ => None,
            } {
                // Short ranges already required robustBufferAccess above.
                // Preserve the full grid for barriers and atomic side effects.
                submit(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if self.kernel.layout.robust {
                // Only enabled logical devices can take this path. BDA
                // dispatches use a separate address and lifetime contract.
                let robust = render.api.compute_robust().ok_or(Error::DeviceLost)?;
                let submit = match self.kernel.program.profile {
                    cache::Profile::Standard | cache::Profile::CompactUniform => robust.standard,
                    cache::Profile::Subgroup(_) => robust.subgroup,
                    cache::Profile::Ballot(_) => robust.ballot,
                    cache::Profile::Dot(_) => robust.dot,
                    cache::Profile::Visibility(_) => robust.visibility,
                    cache::Profile::DrawParameters
                    | cache::Profile::Vector(..)
                    | cache::Profile::Address(_)
                    | cache::Profile::Atomic(_)
                    | cache::Profile::Scatter(_)
                    | cache::Profile::Workgroup(_) => {
                        return Err(Error::InvalidRange);
                    }
                };
                submit(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if matches!(self.kernel.program.profile, cache::Profile::Dot(_)) {
                let ops = render.api.compute_dot().ok_or(Error::DeviceLost)?;
                (ops.submit_dot)(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if matches!(self.kernel.program.profile, cache::Profile::Ballot(_)) {
                let ops = render.api.compute_ballot().ok_or(Error::DeviceLost)?;
                (ops.submit_ballot)(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if matches!(self.kernel.program.profile, cache::Profile::Subgroup(_)) {
                let ops = render.api.compute_subgroup().ok_or(Error::DeviceLost)?;
                (ops.submit_subgroup)(
                    render.device,
                    self.kernel.program.raw,
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if matches!(self.kernel.program.profile, cache::Profile::Visibility(_)) {
                let ops = render.api.compute_visibility().ok_or(Error::DeviceLost)?;
                (ops.submit_visibility)(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else if self.kernel.indexed {
                (self.kernel.ops.submit_1d)(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else {
                (self.kernel.ops.submit)(
                    render.device,
                    self.kernel.program.raw,
                    constants.as_ptr(),
                    constants.len(),
                    mem.bo,
                    self.output.offset,
                )
            }
        };
        Ok(Some((render.api, fence)))
    }

    #[cfg(test)]
    pub(crate) fn offset(&self) -> u64 {
        self.output.offset
    }
}

/// The words of a range of push constants, one bit for each.
pub(super) fn push_words_of(offset: u32, size: u32) -> Option<u64> {
    let end = offset.checked_add(size)?;
    let whole = offset.is_multiple_of(4) && size.is_multiple_of(4);
    (whole && size != 0 && end as usize <= MAX_PUSH)
        .then(|| ((1u64 << (size / 4)) - 1) << (offset / 4))
}

unsafe extern "system" fn layout(
    device: vk::Device,
    info: *const vk::PipelineLayoutCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::PipelineLayout,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if !info.flags.is_empty() || info.set_layout_count as usize > MAX_SETS {
            return Err(UNSUPPORTED);
        }
        let mut sets = Vec::new();
        sets.try_reserve_exact(info.set_layout_count as usize)
            .map_err(|_| OOM)?;
        for layout in items(info.p_set_layouts, info.set_layout_count)? {
            let layout = layout.get()?;
            if layout.device != device {
                return Err(INVALID);
            }
            sets.push(layout.clone());
        }
        binding::validate_layouts(device.get()?, sets.iter().map(Arc::as_ref))?;
        let (mut push, mut push_words, mut graphics_push) = (0, 0, 0);
        for range in items(info.p_push_constant_ranges, info.push_constant_range_count)? {
            let words = push_words_of(range.offset, range.size).ok_or(UNSUPPORTED)?;
            if range.stage_flags.contains(vk::ShaderStageFlags::COMPUTE) {
                // No two ranges may name the same stage.
                if push != 0 {
                    return Err(INVALID);
                }
                push = (range.offset + range.size) as usize;
                push_words = words;
            }
            if range
                .stage_flags
                .intersects(vk::ShaderStageFlags::ALL_GRAPHICS)
            {
                graphics_push |= words;
            }
        }
        create(
            out,
            alloc,
            Arc::new(PipelineLayout {
                robust: device.get()?.robust,
                device,
                sets,
                push,
                push_words,
                graphics_push,
            }),
        )
    })
}

unsafe extern "system" fn shader(
    device: vk::Device,
    info: *const vk::ShaderModuleCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::ShaderModule,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        // Match compile_vk's bounded general-graphics input. The structured
        // compute and cache paths retain their own smaller stage limits.
        let max_words = if device.get()?.vk_fast { 65536 } else { 32768 };
        if !info.flags.is_empty()
            || !(20..=max_words * 4).contains(&info.code_size)
            || !info.code_size.is_multiple_of(4)
        {
            return Err(INVALID);
        }
        let source = items(info.p_code, (info.code_size / 4) as u32)?;
        if source[0] != 0x07230203 {
            return Err(INVALID);
        }
        let mut words = Vec::new();
        words.try_reserve_exact(source.len()).map_err(|_| OOM)?;
        words.extend_from_slice(source);
        create(out, alloc, Module { device, words })
    })
}

impl creation::Description for vk::ComputePipelineCreateInfo<'_> {
    const STAGES: u32 = 1;
    fn parameters(&self) -> (vk::PipelineCreateFlags, *const c_void) {
        (self.flags, self.p_next)
    }
    unsafe fn build(&self, request: &mut creation::Request<'_>) -> Result<Pipeline> {
        unsafe { compile(self, request) }
    }
}

unsafe fn compile(
    info: &vk::ComputePipelineCreateInfo<'_>,
    request: &mut creation::Request<'_>,
) -> Result<Pipeline> {
    let device = request.device;
    let ops = request.logical.compute;
    let stage = &info.stage;
    if info.s_type != vk::StructureType::COMPUTE_PIPELINE_CREATE_INFO
        || stage.s_type != vk::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO
        || stage.p_name.is_null()
    {
        return Err(INVALID);
    }
    if stage.stage != vk::ShaderStageFlags::COMPUTE {
        return Err(UNSUPPORTED);
    }
    let launch = unsafe { subgroup::Launch::stage(request.logical, stage)? };
    let layout = unsafe { info.layout.get()? }.clone();
    let shader = unsafe { stage.module.get()? };
    if shader.device != device || layout.device != device {
        return Err(INVALID);
    }
    let specs = unsafe { specializations::collect(&shader.words, stage.p_specialization_info)? };
    if let Some(ops) = request.logical.kernels
        && stage.flags.is_empty()
    {
        let entry = unsafe { CStr::from_ptr(stage.p_name) };
        let key = cache::VkFastKey::new(&[(&shader.words, entry, &specs)])?;
        let cache = &request.logical.vk_fast_cache;
        let kernel = cache.get_or_compile(key, |k| k.compile(None, Some(ops)));
        let kernel = kernel.and_then(|(program, _)| match program {
            cache::Compiled::Compute(program) => general::Kernel::new(program, layout.clone()),
            cache::Compiled::Graphics(_) => Err(INVALID),
        });
        // One of the compilers for special forms may know the others.
        match kernel {
            Err(UNSUPPORTED) => {}
            kernel => return kernel.map(|k| Pipeline::General(Arc::new(k))),
        }
    }
    let key = cache::Key::compute(
        &shader.words,
        unsafe { CStr::from_ptr(stage.p_name) },
        &specs,
    )?;
    let program = request.executable(key)?;
    if let cache::Profile::Vector(info, _) = program.profile {
        launch.check(info.local[0])?;
        return vector::pipeline(program, info, ops, layout);
    }
    if let cache::Profile::Address(info) = program.profile {
        launch.check(info.local_x)?;
        let space = request.logical.addresses.as_ref().ok_or(UNSUPPORTED)?;
        return Ok(Pipeline::Address(address::Kernel::new(
            space, program, info, layout,
        )?));
    }
    let storage = match program.profile {
        cache::Profile::Scatter(info) => {
            Some((1, info.set, info.binding, info.push_bytes as usize))
        }
        cache::Profile::Atomic(info) => Some((
            info.local_x,
            info.set,
            info.binding,
            info.push_bytes as usize,
        )),
        cache::Profile::Workgroup(info) => {
            if !request.logical.zero_workgroup
                || info.maintenance4 != 0 && !request.logical.maintenance4
            {
                return Err(UNSUPPORTED);
            }
            Some((info.local_x, info.set, info.binding, 4))
        }
        cache::Profile::Dot(info) => {
            let size = request
                .logical
                .arithmetic
                .dot_bytes(info, request.logical.maintenance4)?;
            Some((info.local_x, info.set, info.binding, size))
        }
        cache::Profile::Ballot(info) => {
            ballot::validate(request.logical, info)?;
            Some((
                info.local_x,
                info.set,
                info.binding,
                info.push_bytes as usize,
            ))
        }
        cache::Profile::Subgroup(info) => Some((info.local_x, info.set, info.binding, 0)),
        cache::Profile::Visibility(info) => {
            if request.logical.memory_model.is_none()
                || info.device_scope != 0 && !request.logical.device_scope
            {
                return Err(UNSUPPORTED);
            }
            if info.device_scope > 1 || info.producer > 1 {
                return Err(INVALID);
            }
            Some((
                info.local_x,
                info.set,
                info.binding,
                info.producer as usize * 12,
            ))
        }
        _ => None,
    };
    if let Some((local_x, set, binding, bytes)) = storage {
        launch.check(local_x)?;
        let set = set as usize;
        let covered = match program.profile {
            cache::Profile::Scatter(info) => u64::from(info.push_mask) & !layout.push_words == 0,
            cache::Profile::Atomic(info) => info.push_mask & !layout.push_words == 0,
            cache::Profile::Ballot(info) => {
                u64::from(info.declared_push_mask) & !layout.push_words == 0
            }
            _ => layout.covers_prefix(bytes),
        };
        if !covered
            || layout
                .sets
                .get(set)
                .is_none_or(|s| s.sampled || s.binding != Some(binding))
        {
            return Err(INVALID);
        }
        let indexed = !matches!(program.profile, cache::Profile::Scatter(_));
        return Ok(Pipeline::Compute(Arc::new(Kernel {
            program,
            ops,
            layout,
            set,
            bytes,
            uniforms: Vec::new(),
            buffer_words: 0,
            local_x,
            indexed,
        })));
    }
    let raw = program.raw;
    let mut kernel = Kernel {
        program,
        ops,
        layout,
        set: 0,
        bytes: 0,
        uniforms: Vec::new(),
        buffer_words: 0,
        local_x: 0,
        indexed: false,
    };
    let mut indexed = 0;
    let (mut set, mut binding, mut size) = (0, 0, 0);
    if !unsafe { (ops.reflect)(raw, &mut set, &mut binding, &mut size) }
        || !unsafe { (ops.grid)(raw, &mut kernel.local_x, &mut indexed) }
        || indexed > 1
        || (indexed == 0 && kernel.local_x != 1)
        || !size.is_multiple_of(4)
        || !kernel.layout.covers_prefix(size as usize)
        || kernel
            .layout
            .sets
            .get(set as usize)
            .is_none_or(|s| s.sampled || s.binding != Some(binding))
    {
        return Err(INVALID);
    }
    launch.check(kernel.local_x)?;
    kernel.set = set as usize;
    kernel.bytes = size as usize;
    kernel.uniforms = uniforms::reflect(request.logical, raw, &kernel.layout, kernel.bytes)?;
    kernel.buffer_words = kernel
        .uniforms
        .iter()
        .filter(|w| {
            kernel.layout.sets[w.set as usize]
                .descriptor(w.binding)
                .is_some_and(|(ty, ..)| ty != vk::DescriptorType::INLINE_UNIFORM_BLOCK)
        })
        .count();
    kernel.indexed = indexed != 0;
    Ok(Pipeline::Compute(Arc::new(kernel)))
}

unsafe extern "system" fn pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    unsafe { creation::batch(device, cache, count, infos, alloc, out) }
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkCreatePipelineLayout" => entry!(layout, vk::PFN_vkCreatePipelineLayout),
        b"vkDestroyPipelineLayout" => entry!(
            destroy::<vk::PipelineLayout>,
            vk::PFN_vkDestroyPipelineLayout
        ),
        b"vkCreateShaderModule" => entry!(shader, vk::PFN_vkCreateShaderModule),
        b"vkDestroyShaderModule" => {
            entry!(destroy::<vk::ShaderModule>, vk::PFN_vkDestroyShaderModule)
        }
        b"vkCreateComputePipelines" => entry!(pipelines, vk::PFN_vkCreateComputePipelines),
        b"vkDestroyPipeline" => entry!(destroy::<vk::Pipeline>, vk::PFN_vkDestroyPipeline),
        _ => None,
    }
}
