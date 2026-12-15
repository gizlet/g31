//! SPIR-V compilation is performed by the single linked core. Only the
//! reflected storage descriptor and copied scalar push bytes reach execution.
use super::{
    binding::{Bound, Layout},
    memory::View,
    *,
};

#[cfg(test)]
mod indexed;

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
    pub local_x: u32,
    pub indexed: bool,
    raw: g31_abi::Handle,
    ops: &'static g31_abi::Compute,
}
// SAFETY: the core's compiled executable is immutable. Arc keeps the owning
// reference live through every recording and execution that can use it.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { (self.ops.destroy)(self.raw) }
    }
}
pub(super) enum Pipeline {
    Compute(Arc<Kernel>),
    Graphics(Arc<super::graphics::Pipeline>),
}
impl Object for vk::Pipeline {
    type Data = Pipeline;
}

pub(crate) struct Recorded {
    pub(super) kernel: Arc<Kernel>,
    pub(super) push: Vec<u8>,
    pub(super) binding: Bound,
    // Zero is exclusively the deferred size of an indirect dispatch. A
    // direct zero-work command never reaches the execution queue.
    pub(super) groups_x: u32,
    pub(super) indirect: Option<(std::sync::Weak<memory::Backing>, u64)>,
}

pub(crate) struct Invocation {
    kernel: Arc<Kernel>,
    pub(crate) push: Vec<u8>,
    output: View,
    pub(crate) groups_x: u32,
    indirect: Option<(Arc<memory::Allocation>, u64)>,
}

impl Kernel {
    fn required(&self, x: u32) -> std::result::Result<u64, Error> {
        match (self.indexed, x) {
            (false, 1) => Ok(4),
            (true, 1..=65535) => Ok(u64::from(x) * u64::from(self.local_x) * 4),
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
        Ok(())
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
        let mut push = Vec::new();
        push.try_reserve_exact(self.push.len())
            .map_err(|_| Error::OutOfMemory)?;
        push.extend_from_slice(&self.push);
        Ok(Invocation {
            kernel: self.kernel.clone(),
            push,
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
        // SAFETY: private immutable ownership covers the executable, bytes,
        // writable BO and validated 4-byte offset through the core call.
        let fence = unsafe {
            if self.kernel.indexed {
                (self.kernel.ops.submit_1d)(
                    render.device,
                    self.kernel.raw,
                    self.push.as_ptr(),
                    self.push.len(),
                    mem.bo,
                    self.output.offset,
                    groups_x,
                    self.output.range,
                )
            } else {
                (self.kernel.ops.submit)(
                    render.device,
                    self.kernel.raw,
                    self.push.as_ptr(),
                    self.push.len(),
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
            sets.push(*layout);
        }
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

unsafe fn compile(
    device: vk::Device,
    info: &vk::ComputePipelineCreateInfo<'_>,
    ops: &'static g31_abi::Compute,
) -> Result<Arc<Kernel>> {
    let stage = &info.stage;
    if !info.flags.is_empty()
        || !stage.flags.is_empty()
        || stage.stage != vk::ShaderStageFlags::COMPUTE
        || stage.p_name.is_null()
    {
        return Err(UNSUPPORTED);
    }
    let mut specs = Vec::<[u32; 2]>::new();
    if let Some(spec) = unsafe { stage.p_specialization_info.as_ref() } {
        if spec.map_entry_count > 62 {
            return Err(UNSUPPORTED);
        }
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
    let words = &shader.words;
    let raw = unsafe {
        (ops.compile)(
            words.as_ptr(),
            words.len(),
            stage.p_name,
            specs.as_ptr().cast(),
            specs.len(),
        )
    };
    if raw.is_null() {
        return Err(INVALID);
    }
    let mut kernel = Kernel {
        raw,
        ops,
        layout,
        set: 0,
        bytes: 0,
        local_x: 0,
        indexed: false,
    };
    let mut indexed = 0;
    let (mut set, mut binding, mut size) = (0, 0, 0);
    if !unsafe { (ops.reflect)(raw, &mut set, &mut binding, &mut size) }
        || !unsafe { (ops.grid)(raw, &mut kernel.local_x, &mut indexed) }
        || indexed > 1
        || !(1..=64).contains(&kernel.local_x)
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
    kernel.set = set as usize;
    kernel.bytes = size as usize;
    kernel.indexed = indexed != 0;
    Ok(Arc::new(kernel))
}

unsafe extern "system" fn pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() || count == 0 {
            return Err(INVALID);
        }
        ptr::write_bytes(out, 0, count as usize);
        if cache != vk::PipelineCache::null() {
            return Err(UNSUPPORTED);
        }
        let ops = device.get()?.compute;
        let mut failure = None;
        for (index, info) in items(infos, count)?.iter().enumerate() {
            let result = compile(device, info, ops)
                .and_then(|k| create(out.add(index), alloc, Pipeline::Compute(k)));
            if let Err(e) = result {
                failure = Some(e);
            }
        }
        failure.map_or(Ok(()), Err)
    })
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
