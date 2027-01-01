use super::{
    binding::Bound,
    pipeline::{MAX_PUSH, MAX_SETS, Pipeline},
    *,
};
use g31_abi::vk::MAX_KERNEL_GROUPS as MAX_GROUPS;

#[cfg(test)]
mod binding_tests;

pub(super) struct Commands {
    pub(super) device: vk::Device,
    synchronization2: bool,
    allocator: Allocator,
    pool: Mutex<queue::Pool>,
    children: Mutex<Vec<vk::CommandBuffer>>,
}

impl Object for vk::CommandPool {
    type Data = Commands;
}

impl Drop for Commands {
    fn drop(&mut self) {
        for h in self.children.get_mut().unwrap().drain(..) {
            unsafe { h.release() };
        }
    }
}

struct Bindings {
    graphics: graphics::State,
    scope: Option<rendering::Scope>,
    /// What a secondary command buffer records for a pass that it is in.
    continued: Option<rendering::Inside>,
    /// The pipeline for dispatches.
    compute: Option<Pipeline>,
    sets: [Option<Bound>; MAX_SETS],
    bytes: [u8; MAX_PUSH],
    written: u64,
    // Updating one push range leaves every other word undisturbed.
    push_ranges: [[u8; 2]; MAX_PUSH / 4],
    error: Option<vk::Result>,
}
impl Default for Bindings {
    fn default() -> Self {
        Self {
            graphics: graphics::State::default(),
            scope: None,
            continued: None,
            compute: None,
            sets: std::array::from_fn(|_| None),
            bytes: [0; MAX_PUSH],
            written: 0,
            push_ranges: [[0; 2]; MAX_PUSH / 4],
            error: None,
        }
    }
}

pub(super) struct Command {
    pub(super) device: vk::Device,
    pub(super) synchronization2: bool,
    pub(super) dynamic_rendering: bool,
    pub stream: Arc<queue::Buffer>,
    state: Mutex<Bindings>,
    /// The commands of a secondary command buffer that continues a pass.
    part: Mutex<Option<Arc<rendering::Inside>>>,
}
impl Command {
    fn forget(&self) {
        *self.state.lock().unwrap() = Bindings::default();
        *self.part.lock().unwrap() = None;
    }
}
impl Object for vk::CommandBuffer {
    type Data = Command;
}

unsafe extern "system" fn pool(
    device: vk::Device,
    info: *const vk::CommandPoolCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::CommandPool,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if info.queue_family_index != 0 {
            return Err(UNSUPPORTED);
        }
        let pool = device
            .get()?
            .queue
            .backend
            .pool(info.flags)
            .map_err(error)?;
        create(
            out,
            alloc,
            Commands {
                device,
                synchronization2: device.get()?.synchronization2,
                pool: Mutex::new(pool),
                allocator: Allocator::copy(alloc)?,
                children: Mutex::default(),
            },
        )
    })
}

unsafe extern "system" fn allocate(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        if out.is_null() {
            return Err(INVALID);
        }
        let count = info.command_buffer_count as usize;
        ptr::write_bytes(out, 0, count);
        let owner = info.command_pool.get()?;
        if owner.device != device {
            return Err(INVALID);
        }
        let mut pool = owner.pool.lock().unwrap();
        let mut list = owner.children.lock().unwrap();
        list.try_reserve(count).map_err(|_| OOM)?;
        let old = list.len();
        for _ in 0..count {
            let result = pool.allocate(info.level).map_err(error).and_then(|stream| {
                vk::CommandBuffer::new_handle(
                    Command {
                        device,
                        dynamic_rendering: device.get()?.dynamic_rendering,
                        synchronization2: owner.synchronization2,
                        stream,
                        state: Mutex::default(),
                        part: Mutex::default(),
                    },
                    owner.allocator,
                    vk::SystemAllocationScope::OBJECT,
                )
            });
            match result {
                Ok(cmd) => list.push(cmd),
                Err(e) => {
                    for cmd in list.drain(old..) {
                        cmd.release();
                    }
                    return Err(e);
                }
            }
        }
        ptr::copy_nonoverlapping(list[old..].as_ptr(), out, count);
        Ok(())
    })
}

unsafe extern "system" fn free(
    _: vk::Device,
    pool: vk::CommandPool,
    count: u32,
    commands: *const vk::CommandBuffer,
) {
    unsafe {
        let (Ok(owner), Ok(commands)) = (pool.get(), items(commands, count)) else {
            return;
        };
        let mut pool = owner.pool.lock().unwrap();
        let mut list = owner.children.lock().unwrap();
        for &cmd in commands {
            if let Some(index) = list.iter().position(|h| *h == cmd)
                && let Ok(data) = cmd.get()
                && pool.free(&data.stream).is_ok()
            {
                list.swap_remove(index);
                cmd.release();
            }
        }
    }
}

unsafe extern "system" fn reset_pool(
    _: vk::Device,
    pool: vk::CommandPool,
    _: vk::CommandPoolResetFlags,
) -> vk::Result {
    status(|| unsafe {
        let owner = pool.get()?;
        owner.pool.lock().unwrap().reset().map_err(error)?;
        for handle in owner.children.lock().unwrap().iter() {
            handle.get()?.forget();
        }
        Ok(())
    })
}

unsafe extern "system" fn begin(
    cmd: vk::CommandBuffer,
    info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    status(|| unsafe {
        let cmd = cmd.get()?;
        let info = info.as_ref().ok_or(INVALID)?;
        let continues = info
            .flags
            .contains(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE);
        let continued = if continues && !cmd.stream.primary() {
            Some(rendering::continued(cmd.device, info.p_inheritance_info)?)
        } else {
            None
        };
        cmd.stream.begin(info.flags).map_err(error)?;
        cmd.forget();
        cmd.state.lock().unwrap().continued = continued;
        Ok(())
    })
}

unsafe extern "system" fn end(cmd: vk::CommandBuffer) -> vk::Result {
    status(|| unsafe {
        let cmd = cmd.get()?;
        let state = std::mem::take(&mut *cmd.state.lock().unwrap());
        let open = state.scope.is_some() || state.graphics.query.is_some();
        if let Some(e) = state.error.or_else(|| open.then_some(INVALID)) {
            cmd.stream.invalidate_recording();
            return Err(e);
        }
        cmd.stream.end().map_err(error)?;
        *cmd.part.lock().unwrap() = state.continued.map(Arc::new);
        #[cfg(all(test, target_os = "linux"))]
        if !cmd.stream.primary() {
            crate::queue::sealed::observe(&cmd.stream);
        }
        Ok(())
    })
}

unsafe extern "system" fn reset(
    cmd: vk::CommandBuffer,
    _: vk::CommandBufferResetFlags,
) -> vk::Result {
    status(|| unsafe {
        let cmd = cmd.get()?;
        cmd.stream.reset().map_err(error)?;
        cmd.forget();
        Ok(())
    })
}

unsafe fn record(cmd: vk::CommandBuffer, f: impl FnOnce(&queue::Buffer, &mut Bindings) -> Result) {
    let Ok(cmd) = (unsafe { cmd.get() }) else {
        return;
    };
    let mut state = cmd.state.lock().unwrap();
    if state.error.is_none() {
        state.error = f(&cmd.stream, &mut state).err();
    }
}

pub(super) unsafe fn record_op(
    cmd: vk::CommandBuffer,
    f: impl FnOnce(&queue::Buffer, bool) -> Result,
) {
    unsafe {
        record(cmd, |stream, state| {
            if state.in_pass() {
                return Err(UNSUPPORTED);
            }
            f(stream, cmd.get()?.synchronization2)
        })
    }
}

/// A command that may change the state of the next draws.
pub(super) unsafe fn record_graphics(
    cmd: vk::CommandBuffer,
    f: impl FnOnce(&queue::Buffer, &mut graphics::State, Option<rendering::Place<'_>>) -> Result,
) {
    unsafe {
        record_draw(cmd, |stream, state, place| {
            state.changes.state += 1;
            f(stream, state, place)
        })
    }
}

/// A command that leaves the state of the next draws as it is.
pub(super) unsafe fn record_draw(
    cmd: vk::CommandBuffer,
    f: impl FnOnce(&queue::Buffer, &mut graphics::State, Option<rendering::Place<'_>>) -> Result,
) {
    unsafe {
        record(cmd, |stream, state| {
            if !stream.is_recording() {
                return Err(INVALID);
            }
            let place = match (&mut state.scope, &mut state.continued) {
                (Some(scope), _) => Some(rendering::Place::Pass(scope)),
                (None, Some(inside)) => Some(rendering::Place::Any(inside)),
                (None, None) => None,
            };
            f(stream, &mut state.graphics, place)
        })
    }
}
pub(super) unsafe fn begin_render(cmd: vk::CommandBuffer, scope: Result<rendering::Scope>) {
    unsafe {
        record(cmd, |stream, state| {
            if state.scope.is_some() || !stream.primary() {
                return Err(INVALID);
            }
            let mut scope = scope?;
            scope.begin_load(stream, cmd.get()?.device.get()?)?;
            state.scope = Some(scope);
            Ok(())
        })
    }
}
fn finish_subpass(
    stream: &queue::Buffer,
    state: &graphics::State,
    mut scope: rendering::Scope,
) -> Result {
    if state.query.as_ref().is_some_and(|query| query.in_pass) {
        return Err(INVALID);
    }
    if let Some(vk_scope) = scope.vk.take().filter(|v| v.should_emit()) {
        for pass in vk_scope.finish()? {
            stream.vk_pass(pass).map_err(error)?;
        }
    } else {
        // Also retain empty LOAD passes for object lifetime validation.
        stream
            .graphics(graphics::Recorded::finish(&scope)?)
            .map_err(error)?;
    }
    scope.end(stream)
}

pub(super) unsafe fn next_subpass(cmd: vk::CommandBuffer, contents: vk::SubpassContents) {
    unsafe {
        record(cmd, |stream, state| {
            rendering::known(contents)?;
            let mut scope = state.scope.take().ok_or(INVALID)?;
            let mut next = scope.remaining.pop_front().ok_or(INVALID)?;
            next.remaining = std::mem::take(&mut scope.remaining);
            finish_subpass(stream, &state.graphics, scope)?;
            next.begin_load(stream, cmd.get()?.device.get()?)?;
            state.scope = Some(next);
            Ok(())
        })
    }
}

pub(super) unsafe fn end_render(cmd: vk::CommandBuffer, dynamic: bool) {
    unsafe {
        record(cmd, |stream, state| {
            let scope = state.scope.take().ok_or(INVALID)?;
            if scope.dynamic != dynamic || !scope.remaining.is_empty() {
                return Err(INVALID);
            }
            finish_subpass(stream, &state.graphics, scope)
        })
    }
}

unsafe extern "system" fn bind_pipeline(
    cmd: vk::CommandBuffer,
    point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    unsafe {
        record(cmd, |_, state| {
            let d = cmd.get()?.device;
            let pipeline = pipeline.get()?;
            state.graphics.changes.state += 1;
            match (point, pipeline) {
                (vk::PipelineBindPoint::COMPUTE, _) if pipeline.for_dispatches() == Some(d) => {
                    state.compute = Some(pipeline.clone());
                }
                (vk::PipelineBindPoint::GRAPHICS, Pipeline::Graphics(p)) if p.device == d => {
                    state.graphics.bind(p)
                }
                (vk::PipelineBindPoint::GRAPHICS, Pipeline::VkGraphics(p)) if p.device == d => {
                    state.graphics.bind_vk(p)
                }
                _ => return Err(INVALID),
            };
            Ok(())
        })
    }
}

unsafe extern "system" fn bind_sets(
    cmd: vk::CommandBuffer,
    point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first: u32,
    count: u32,
    sets: *const vk::DescriptorSet,
    dynamic_count: u32,
    dynamic_offsets: *const u32,
) {
    unsafe {
        record(cmd, |_, state| {
            let layout = layout.get()?;
            let first = first as usize;
            let bindings = match point {
                vk::PipelineBindPoint::COMPUTE => &mut state.sets,
                vk::PipelineBindPoint::GRAPHICS => {
                    state.graphics.changes.sets += 1;
                    &mut state.graphics.sets
                }
                _ => return Err(UNSUPPORTED),
            };
            if layout.device != cmd.get()?.device
                || first
                    .checked_add(count as usize)
                    .is_none_or(|end| end > layout.sets.len() || end > bindings.len())
            {
                return Err(INVALID);
            }
            let mut offsets = items(dynamic_offsets, dynamic_count)?;
            for (i, &set) in items(sets, count)?.iter().enumerate() {
                let index = first + i;
                Bound::capture(set, layout, index, &mut offsets)?.install(bindings, index);
            }
            if !offsets.is_empty() {
                return Err(INVALID);
            }
            Ok(())
        })
    }
}

unsafe extern "system" fn push(
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stage: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    values: *const c_void,
) {
    unsafe {
        record(cmd, |_, state| {
            let layout = layout.get()?;
            let mask = pipeline::push_words_of(offset, size).ok_or(INVALID)?;
            let compute = stage.contains(vk::ShaderStageFlags::COMPUTE);
            let graphics = stage.intersects(vk::ShaderStageFlags::ALL_GRAPHICS);
            if layout.device != cmd.get()?.device
                || !(compute || graphics)
                || compute && mask & !layout.push_words != 0
                || graphics && mask & !layout.graphics_push != 0
            {
                return Err(INVALID);
            }
            let start = offset as usize;
            let end = start + size as usize;
            let values = items(values.cast(), size)?;
            if compute {
                state.push_ranges[start / 4..end / 4].fill(layout.push_range());
                state.bytes[start..end].copy_from_slice(values);
                state.written |= mask;
            }
            if graphics {
                state.graphics.push.write(start, values);
            }
            Ok(())
        })
    }
}

impl Bindings {
    fn in_pass(&self) -> bool {
        self.scope.is_some() || self.continued.is_some()
    }
    fn check_push(
        &self,
        layout: &pipeline::PipelineLayout,
        required: u64,
        maintenance4: bool,
    ) -> Result {
        if !maintenance4 && self.written & required != required {
            return Err(INVALID);
        }
        let mut used = self.written & required;
        let range = layout.push_range();
        while used != 0 {
            if self.push_ranges[used.trailing_zeros() as usize] != range {
                return Err(INVALID);
            }
            used &= used - 1;
        }
        Ok(())
    }
    fn record_dispatch(
        &self,
        stream: &queue::Buffer,
        groups: [u32; 3],
        maintenance4: bool,
        indirect: Option<(std::sync::Weak<memory::Backing>, u64)>,
    ) -> Result {
        if self.in_pass() {
            return Err(INVALID);
        }
        match self.compute.as_ref().ok_or(INVALID)? {
            Pipeline::General(k) => stream
                .vk_dispatch(k.record(&self.sets, &self.bytes, groups, indirect)?)
                .map_err(error),
            Pipeline::Address(k) => {
                self.check_push(&k.layout, k.push_mask(), maintenance4)?;
                if groups[1..] != [1, 1] {
                    return Err(UNSUPPORTED);
                }
                let packet =
                    k.record(groups[0], indirect, &self.bytes, self.written, maintenance4)?;
                stream.address(packet).map_err(error)
            }
            _ => stream
                .dispatch(self.capture_compute(groups, maintenance4, indirect)?)
                .map_err(error),
        }
    }
    fn capture_compute(
        &self,
        [groups_x, groups_y, groups_z]: [u32; 3],
        maintenance4: bool,
        indirect: Option<(std::sync::Weak<memory::Backing>, u64)>,
    ) -> Result<Recorded> {
        if self.in_pass() {
            return Err(INVALID);
        }
        let Some(Pipeline::Compute(kernel)) = self.compute.clone() else {
            return Err(INVALID);
        };
        if groups_x > MAX_GROUPS
            || groups_z != 1
            || groups_y > 1 && !kernel.vector()
            || !(1..=512).contains(&groups_y)
            || !kernel.indexed && groups_x > 1
            || indirect.is_some() && !kernel.supports_indirect()
        {
            return Err(UNSUPPORTED);
        }
        self.check_push(&kernel.layout, kernel.push_mask(), maintenance4)?;
        let binding = self.sets[kernel.set]
            .as_ref()
            .filter(|bound| bound.valid_for(&kernel.layout, kernel.set))
            .ok_or(INVALID)?
            .clone();
        let push = kernel.capture_push(&self.bytes)?;
        let packet = Recorded {
            inputs: kernel.capture_uniforms(&self.sets)?,
            kernel,
            binding,
            push,
            groups_x,
            groups_y,
            indirect,
        };
        packet.preflight()?;
        Ok(packet)
    }
}

unsafe extern "system" fn dispatch(cmd: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    unsafe {
        record(cmd, |stream, state| {
            if state.in_pass() {
                return Err(INVALID);
            }
            let groups = [x, y, z];
            if groups.contains(&0) && groups.iter().all(|&n| n <= MAX_GROUPS) {
                return Ok(());
            }
            state.record_dispatch(stream, groups, cmd.get()?.device.get()?.maintenance4, None)
        })
    }
}

unsafe extern "system" fn dispatch_indirect(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
) {
    // SAFETY: public handles are validated before borrowing their backing.
    unsafe {
        record(cmd, |stream, state| {
            let source = buffer.get()?;
            let binding =
                source.backing(cmd.get()?.device, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
            if !offset.is_multiple_of(4)
                || offset.checked_add(12).is_none_or(|end| end > source.size)
            {
                return Err(INVALID);
            }
            let start = binding.offset.checked_add(offset).ok_or(INVALID)?;
            if let Some(render) = binding.memory.render.as_ref()
                && render.api.compute_indirect().is_none()
            {
                return Err(UNSUPPORTED);
            }
            let indirect = (Arc::downgrade(binding), start);
            state.record_dispatch(
                stream,
                [0, 1, 1],
                cmd.get()?.device.get()?.maintenance4,
                Some(indirect),
            )
        })
    }
}

unsafe extern "system" fn execute(
    cmd: vk::CommandBuffer,
    count: u32,
    secondary: *const vk::CommandBuffer,
) {
    unsafe {
        record(cmd, |stream, state| {
            // No feature lets secondary buffers count for a query out here.
            if state.graphics.query.is_some() {
                return Err(UNSUPPORTED);
            }
            for s in items(secondary, count)? {
                let other = s.get()?;
                let part = other.part.lock().unwrap().clone();
                match (&mut state.scope, part) {
                    (None, None) => {}
                    (Some(scope), Some(part)) => {
                        let (inside, area) = rendering::Place::Pass(scope).open()?;
                        inside.execute(&part, area)?;
                    }
                    _ => return Err(INVALID),
                }
                // It has no other commands then, but it must not change.
                stream.execute(&other.stream).map_err(error)?;
            }
            // The state is undefined now. The pass goes on.
            *state = Bindings {
                scope: state.scope.take(),
                ..Bindings::default()
            };
            Ok(())
        })
    }
}

// Pipeline barriers and event waits have the same legacy public fields,
// but only a pipeline barrier can record an immediate layout operation.
pub(super) unsafe fn validate_legacy(
    device: vk::Device,
    sync2: bool,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    memory: &[vk::MemoryBarrier<'_>],
    buffers: &[vk::BufferMemoryBarrier<'_>],
    images: &[vk::ImageMemoryBarrier<'_>],
) -> Result {
    if !sync2 && (src.is_empty() || dst.is_empty()) {
        return Err(INVALID);
    }
    let source = vk::PipelineStageFlags2::from_raw(u64::from(src.as_raw()));
    let target = vk::PipelineStageFlags2::from_raw(u64::from(dst.as_raw()));
    let scopes = |read: vk::AccessFlags, write: vk::AccessFlags| {
        sync::barrier_scope(source, vk::AccessFlags2::from_raw(u64::from(read.as_raw())))?;
        sync::barrier_scope(
            target,
            vk::AccessFlags2::from_raw(u64::from(write.as_raw())),
        )
    };
    scopes(vk::AccessFlags::empty(), vk::AccessFlags::empty())?;
    for m in memory {
        if m.s_type != vk::StructureType::MEMORY_BARRIER {
            return Err(INVALID);
        }
        scopes(m.src_access_mask, m.dst_access_mask)?;
    }
    for m in buffers {
        if m.s_type != vk::StructureType::BUFFER_MEMORY_BARRIER {
            return Err(INVALID);
        }
        scopes(m.src_access_mask, m.dst_access_mask)?;
        sync::family(m.src_queue_family_index, m.dst_queue_family_index)?;
        let buffer = unsafe { m.buffer.get()? };
        if buffer.device != device {
            return Err(INVALID);
        }
        buffer.validate_barrier(m.offset, m.size)?;
    }
    for m in images {
        if m.s_type != vk::StructureType::IMAGE_MEMORY_BARRIER {
            return Err(INVALID);
        }
        scopes(m.src_access_mask, m.dst_access_mask)?;
        sync::family(m.src_queue_family_index, m.dst_queue_family_index)?;
    }
    Ok(())
}

pub(super) unsafe extern "system" fn barrier(
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags,
    dst: vk::PipelineStageFlags,
    flags: vk::DependencyFlags,
    n: u32,
    mem: *const vk::MemoryBarrier<'_>,
    b: u32,
    buffers: *const vk::BufferMemoryBarrier<'_>,
    img: u32,
    images: *const vk::ImageMemoryBarrier<'_>,
) {
    // The queue retires each job before it submits the next one. Both
    // barrier APIs share validation for the scopes actually implemented.
    unsafe {
        record(cmd, |stream, state| {
            if !stream.is_recording() {
                return Err(INVALID);
            }
            if !vk::DependencyFlags::BY_REGION.contains(flags) {
                return Err(UNSUPPORTED);
            }
            let (device, sync2) = {
                let cmd = cmd.get()?;
                (cmd.device, cmd.synchronization2)
            };
            let barriers = items(images, img)?;
            validate_legacy(
                device,
                sync2,
                src,
                dst,
                items(mem, n)?,
                items(buffers, b)?,
                barriers,
            )?;
            for m in barriers {
                image_ops::transition(device, m.image, m.subresource_range)?;
            }
            // Inside of a pass what shaders read can be what it has drawn.
            let scope = state.scope.as_mut().and_then(|scope| scope.vk.as_mut());
            let inside = scope.map(|scope| &mut scope.inside);
            if let Some(inside) = inside.or(state.continued.as_mut()) {
                inside.split();
            }
            Ok(())
        })
    }
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkCreateCommandPool" => entry!(pool, vk::PFN_vkCreateCommandPool),
        b"vkDestroyCommandPool" => entry!(destroy::<vk::CommandPool>, vk::PFN_vkDestroyCommandPool),
        b"vkResetCommandPool" => entry!(reset_pool, vk::PFN_vkResetCommandPool),
        b"vkAllocateCommandBuffers" => entry!(allocate, vk::PFN_vkAllocateCommandBuffers),
        b"vkFreeCommandBuffers" => entry!(free, vk::PFN_vkFreeCommandBuffers),
        b"vkBeginCommandBuffer" => entry!(begin, vk::PFN_vkBeginCommandBuffer),
        b"vkEndCommandBuffer" => entry!(end, vk::PFN_vkEndCommandBuffer),
        b"vkResetCommandBuffer" => entry!(reset, vk::PFN_vkResetCommandBuffer),
        b"vkCmdBindPipeline" => entry!(bind_pipeline, vk::PFN_vkCmdBindPipeline),
        b"vkCmdBindDescriptorSets" => entry!(bind_sets, vk::PFN_vkCmdBindDescriptorSets),
        b"vkCmdPushConstants" => entry!(push, vk::PFN_vkCmdPushConstants),
        b"vkCmdDispatch" => entry!(dispatch, vk::PFN_vkCmdDispatch),
        b"vkCmdDispatchIndirect" => entry!(dispatch_indirect, vk::PFN_vkCmdDispatchIndirect),
        b"vkCmdExecuteCommands" => entry!(execute, vk::PFN_vkCmdExecuteCommands),
        b"vkCmdPipelineBarrier" => entry!(barrier, vk::PFN_vkCmdPipelineBarrier),
        _ => None,
    }
}
