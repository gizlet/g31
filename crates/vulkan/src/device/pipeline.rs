//! SPIR-V compilation is performed by the single linked core. Only the
//! reflected descriptors and resolved scalar inputs reach execution.
use super::{
    binding::{Bound, Layout},
    memory::View,
    *,
};

pub(super) mod creation;
#[cfg(test)]
mod indexed;
mod interface;
#[cfg(test)]
mod subgroup_tests;
mod uniforms;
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
    pub device: vk::Device,
    pub sets: Vec<Layout>,
    pub push: usize,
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
pub(super) enum Pipeline {
    Compute(Arc<Kernel>),
    Address(Arc<address::Kernel>),
    Graphics(Arc<super::graphics::Pipeline>),
}
impl Object for vk::Pipeline {
    type Data = Pipeline;
}

pub(crate) struct Recorded {
    pub(super) kernel: Arc<Kernel>,
    pub(super) push: Vec<u8>,
    pub(super) binding: Bound,
    pub(super) inputs: Vec<(usize, Bound)>,
    // Zero is exclusively the deferred size of an indirect dispatch. A
    // direct zero-work command never reaches the execution queue.
    pub(super) groups_x: u32,
    pub(super) indirect: Option<(std::sync::Weak<memory::Backing>, u64)>,
}

pub(crate) struct Invocation {
    kernel: Arc<Kernel>,
    pub(crate) push: Vec<u8>,
    reads: Vec<(usize, View)>,
    output: View,
    pub(crate) groups_x: u32,
    indirect: Option<(Arc<memory::Allocation>, u64)>,
}

impl Kernel {
    fn required(&self, x: u32) -> std::result::Result<u64, Error> {
        match (self.indexed, x) {
            (false, 1) => Ok(4),
            (true, 1..=65535) => {
                let stride = match self.program.profile {
                    cache::Profile::Visibility(_) => 16,
                    cache::Profile::Subgroup(_) => g31_abi::SUBGROUP_STRIDE,
                    cache::Profile::Standard => 4,
                    cache::Profile::Address(_) => return Err(Error::InvalidRange),
                };
                Ok(u64::from(x) * u64::from(self.local_x) * stride)
            }
            _ => Err(Error::InvalidRange),
        }
    }
}

impl Recorded {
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
        let bytes = if self.indirect.is_some() {
            4
        } else {
            self.kernel.required(self.groups_x)?
        };
        if bytes > output.range {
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
        let uniforms::Parameters { push, reads } = self.inputs()?;
        Ok(Invocation {
            kernel: self.kernel.clone(),
            push,
            reads,
            output,
            groups_x: self.groups_x,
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
        // Called by the queue worker only after earlier work has retired.
        // Resubmitting an executable reads its current indirect parameters.
        let groups_x = if let Some((commands, offset)) = &self.indirect {
            let mut groups = [0; 3];
            // SAFETY: both allocations and the validated 12-byte input
            // range are held through the read. No client map is replaced.
            if !self.belongs_to(render)
                || !unsafe {
                    (self.kernel.ops.read_dispatch)(
                        render.device,
                        commands.bo,
                        *offset,
                        groups.as_mut_ptr(),
                    )
                }
            {
                return Err(Error::DeviceLost);
            }
            if groups[0] > 65535 || groups[1] > 1 || groups[2] > 1 {
                return Err(Error::InvalidRange);
            }
            if groups.contains(&0) {
                return Ok(None);
            }
            groups[0]
        } else {
            self.groups_x
        };
        if self.kernel.required(groups_x)? > self.output.range {
            return Err(Error::InvalidRange);
        }
        if !self.belongs_to(render) {
            return Err(Error::ForeignFile);
        }
        let mut data = [0u8; MAX_PUSH];
        let constants = self.constants(render, &mut data)?;
        // SAFETY: private immutable ownership covers the executable, bytes,
        // writable BO and validated 4-byte offset through the core call.
        let fence = unsafe {
            if matches!(self.kernel.program.profile, cache::Profile::Subgroup(_)) {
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

unsafe extern "system" fn layout(
    device: vk::Device,
    info: *const vk::PipelineLayoutCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::PipelineLayout,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if !info.flags.is_empty()
            || info.set_layout_count as usize > MAX_SETS
            || info.push_constant_range_count > 1
        {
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
            sets.push(**layout);
        }
        binding::validate_layouts(&sets)?;
        let push = if let Some(range) =
            items(info.p_push_constant_ranges, info.push_constant_range_count)?.first()
        {
            if range.stage_flags != vk::ShaderStageFlags::COMPUTE
                || range.offset != 0
                || !range.size.is_multiple_of(4)
                || !(4..=MAX_PUSH).contains(&(range.size as usize))
            {
                return Err(UNSUPPORTED);
            }
            range.size as usize
        } else {
            0
        };
        create(out, alloc, Arc::new(PipelineLayout { device, sets, push }))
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
        if !info.flags.is_empty()
            || !(20..=32768 * 4).contains(&info.code_size)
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
    let mut specs = Vec::<[u32; 2]>::new();
    if !stage.p_specialization_info.is_null() {
        let spec = &unsafe { items(stage.p_specialization_info, 1)? }[0];
        if spec.map_entry_count > 62 {
            return Err(UNSUPPORTED);
        }
        specs
            .try_reserve_exact(spec.map_entry_count as usize)
            .map_err(|_| OOM)?;
        for entry in unsafe { items(spec.p_map_entries, spec.map_entry_count)? } {
            let offset = entry.offset as usize;
            if entry.size != 4
                || spec.p_data.is_null()
                || offset.checked_add(4).is_none_or(|n| n > spec.data_size)
            {
                return Err(INVALID);
            }
            let value = unsafe {
                spec.p_data
                    .cast::<u8>()
                    .add(offset)
                    .cast::<u32>()
                    .read_unaligned()
            };
            specs.push([entry.constant_id, value]);
        }
    }
    let layout = unsafe { info.layout.get()? }.clone();
    let shader = unsafe { stage.module.get()? };
    if shader.device != device || layout.device != device {
        return Err(INVALID);
    }
    let key = cache::Key::compute(
        &shader.words,
        unsafe { CStr::from_ptr(stage.p_name) },
        &specs,
    )?;
    let program = request.executable(key)?;
    if let cache::Profile::Address(info) = program.profile {
        launch.check(info.local_x)?;
        let space = request.logical.addresses.as_ref().ok_or(UNSUPPORTED)?;
        return Ok(Pipeline::Address(address::Kernel::new(
            space, program, info, layout,
        )?));
    }
    let storage = match program.profile {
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
        if layout.push < bytes
            || layout
                .sets
                .get(set)
                .is_none_or(|s| s.sampled || s.binding != Some(binding))
        {
            return Err(INVALID);
        }
        return Ok(Pipeline::Compute(Arc::new(Kernel {
            program,
            ops,
            layout,
            set,
            bytes,
            uniforms: Vec::new(),
            buffer_words: 0,
            local_x,
            indexed: true,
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
        || size as usize > kernel.layout.push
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
