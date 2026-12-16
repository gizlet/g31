//! Event execution is ordered by the queue. Host signals must exist when
//! the application submits the corresponding device wait.
use super::*;
use std::sync::Weak;
use vk::{PipelineStageFlags as Stages, PipelineStageFlags2 as Stage};

mod order;
use order::{Action, Signal, State};
pub(crate) use order::{Invocation, Recorded};

pub(crate) struct Event {
    device_only: bool,
    state: Mutex<State>,
}
impl Object for vk::Event {
    type Data = Owned<Arc<Event>>;
}

unsafe extern "system" fn make(
    d: vk::Device,
    info: *const vk::EventCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Event,
) -> vk::Result {
    status(|| unsafe {
        let device = d.get()?;
        device.queue.check_live()?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::EVENT_CREATE_INFO {
            return Err(INVALID);
        }
        let device_only = info.flags.contains(vk::EventCreateFlags::DEVICE_ONLY);
        if !info.p_next.is_null()
            || !vk::EventCreateFlags::DEVICE_ONLY.contains(info.flags)
            || device_only && !device.synchronization2
        {
            return Err(UNSUPPORTED);
        }
        let event = Arc::new(Event {
            device_only,
            state: Mutex::default(),
        });
        create(out, alloc, Owned::new(&device.queue, event))
    })
}

unsafe fn host(d: vk::Device, event: vk::Event, set: Option<bool>) -> vk::Result {
    status(|| unsafe {
        let queue = &d.get()?.queue;
        queue.check_live()?;
        let event = event.get()?.on(queue)?;
        if event.device_only {
            return Err(INVALID);
        }
        let mut state = event.state.lock().unwrap();
        match set {
            Some(v) => state.host(v),
            None if state.is_set() => Err(vk::Result::EVENT_SET),
            None => Err(vk::Result::EVENT_RESET),
        }
    })
}
unsafe extern "system" fn set(d: vk::Device, event: vk::Event) -> vk::Result {
    unsafe { host(d, event, Some(true)) }
}
unsafe extern "system" fn reset(d: vk::Device, event: vk::Event) -> vk::Result {
    unsafe { host(d, event, Some(false)) }
}
unsafe extern "system" fn get(d: vk::Device, event: vk::Event) -> vk::Result {
    unsafe { host(d, event, None) }
}

// Preserve every valid field, including resource offsets, for exact matching.
// Keep a stable binding identity even if an application destroys a buffer
// and the allocator recycles the numeric handle before submitting a wait.
struct Resource<T>(Weak<T>);
impl<T> PartialEq for Resource<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}
impl<T> Eq for Resource<T> {}

#[derive(PartialEq, Eq)]
enum Barrier {
    Memory,
    Buffer(Resource<memory::Backing>, u64, u64, u32, u32),
    Image(images::ImageScope),
}

mod images;
mod legacy;

#[derive(PartialEq, Eq)]
struct Scope {
    src: Stage,
    read: vk::AccessFlags2,
    dst: Stage,
    write: vk::AccessFlags2,
    resource: Barrier,
}

#[derive(PartialEq, Eq)]
struct Dependency(Vec<Scope>);
impl Dependency {
    fn bytes(&self) -> usize {
        self.0.capacity() * size_of::<Scope>()
    }
    fn host_only(&self) -> bool {
        self.0.iter().fold(Stage::empty(), |mask, s| mask | s.src) == Stage::HOST
    }
    unsafe fn copy(
        device: vk::Device,
        info: &vk::DependencyInfo<'_>,
        setter: bool,
        remaining: usize,
    ) -> Result<Self> {
        if !info.dependency_flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        let count = info.memory_barrier_count as usize
            + info.buffer_memory_barrier_count as usize
            + info.image_memory_barrier_count as usize;
        if count > remaining / size_of::<Scope>() {
            return Err(OOM);
        }
        let mut scopes = Vec::new();
        // SAFETY: only copy the declared public arrays; no pointer fields or
        // pNext nodes survive recording.
        unsafe {
            barrier::validate(device, info)?;
            let mem = items(info.p_memory_barriers, info.memory_barrier_count)?;
            let bufs = items(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count,
            )?;
            scopes.try_reserve_exact(count).map_err(|_| OOM)?;
            for m in mem {
                scopes.push(Scope {
                    src: m.src_stage_mask,
                    read: m.src_access_mask,
                    dst: m.dst_stage_mask,
                    write: m.dst_access_mask,
                    resource: Barrier::Memory,
                });
            }
            for b in bufs {
                let binding = b
                    .buffer
                    .get()?
                    .backing(device, vk::BufferUsageFlags::empty())?;
                scopes.push(Scope {
                    src: b.src_stage_mask,
                    read: b.src_access_mask,
                    dst: b.dst_stage_mask,
                    write: b.dst_access_mask,
                    resource: Barrier::Buffer(
                        Resource(Arc::downgrade(binding)),
                        b.offset,
                        b.size,
                        b.src_queue_family_index,
                        b.dst_queue_family_index,
                    ),
                });
            }
            let mut seen = images::Overlaps::default();
            let mut remaining_mips = queue::MAX_OPS - 1;
            for b in items(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count,
            )? {
                let image = images::ImageScope::copy(device, b, true)?;
                remaining_mips = remaining_mips.checked_sub(image.levels()).ok_or(OOM)?;
                seen.unique(&image).map_err(error)?;
                scopes.push(Scope {
                    src: b.src_stage_mask,
                    read: b.src_access_mask,
                    dst: b.dst_stage_mask,
                    write: b.dst_access_mask,
                    resource: Barrier::Image(image),
                });
            }
        }
        if setter && scopes.iter().any(|s| (s.src | s.dst).contains(Stage::HOST)) {
            return Err(INVALID);
        }
        Ok(Self(scopes))
    }
}

unsafe fn record(
    cmd: vk::CommandBuffer,
    count: u32,
    handles: *const vk::Event,
    modern: bool,
    action: impl FnOnce(vk::Device, bool) -> Result<Action>,
) {
    // SAFETY: all handles are borrowed from the recording call. A sealed
    // stream holds weak references until each submission captures its pins.
    unsafe {
        command::record_op(cmd, |stream, sync2| {
            if modern && !sync2 {
                return Err(UNSUPPORTED);
            }
            if count == 0 || stream.state() != queue::State::Recording {
                return Err(INVALID);
            }
            if count as usize > queue::MAX_OPS {
                return Err(OOM);
            }
            let d = cmd.get()?.device;
            let queue = &d.get()?.queue;
            let handles = items(handles, count)?;
            let mut events = Vec::new();
            events.try_reserve_exact(handles.len()).map_err(|_| OOM)?;
            for h in handles {
                events.push(Arc::downgrade(h.get()?.on(queue)?));
            }
            stream
                .event(Recorded {
                    events,
                    action: action(d, sync2)?,
                })
                .map_err(error)
        });
    }
}

fn wide(stages: Stages) -> Stage {
    Stage::from_raw(stages.as_raw().into())
}
fn device_stage(stage: Stage, sync2: bool) -> Result {
    if !sync2 && stage.is_empty() {
        return Err(INVALID);
    }
    barrier::queue_stages(stage)
}

unsafe extern "system" fn cmd_set(cmd: vk::CommandBuffer, event: vk::Event, stage: Stages) {
    unsafe {
        record(cmd, 1, &event, false, |_, sync2| {
            device_stage(wide(stage), sync2)?;
            Ok(Action::Set(Signal::Legacy(wide(stage))))
        })
    }
}
unsafe extern "system" fn cmd_set2(
    cmd: vk::CommandBuffer,
    event: vk::Event,
    info: *const vk::DependencyInfo<'_>,
) {
    unsafe {
        record(cmd, 1, &event, true, |d, _| {
            Ok(Action::Set(Signal::Modern(Arc::new(Dependency::copy(
                d,
                &items(info, 1)?[0],
                true,
                queue::INLINE_LIMIT,
            )?))))
        })
    }
}
unsafe extern "system" fn cmd_reset(cmd: vk::CommandBuffer, event: vk::Event, stage: Stages) {
    unsafe {
        record(cmd, 1, &event, false, |_, sync2| {
            device_stage(wide(stage), sync2)?;
            Ok(Action::Reset)
        })
    }
}
unsafe extern "system" fn cmd_reset2(cmd: vk::CommandBuffer, event: vk::Event, stage: Stage) {
    unsafe {
        record(cmd, 1, &event, true, |_, sync2| {
            device_stage(stage, sync2)?;
            Ok(Action::Reset)
        })
    }
}

unsafe extern "system" fn cmd_wait(
    cmd: vk::CommandBuffer,
    count: u32,
    events: *const vk::Event,
    src: Stages,
    dst: Stages,
    n: u32,
    mem: *const vk::MemoryBarrier<'_>,
    b: u32,
    buffers: *const vk::BufferMemoryBarrier<'_>,
    images: u32,
    image: *const vk::ImageMemoryBarrier<'_>,
) {
    // A legacy wait carries one dependency shared by every event. Do
    // not emit a pipeline barrier before validating the ordered signals.
    unsafe {
        record(cmd, count, events, false, |d, sync2| {
            let scopes = n as usize + b as usize + images as usize;
            if scopes > queue::INLINE_LIMIT / size_of::<Scope>() {
                return Err(OOM);
            }
            let deps = legacy::copy(
                d,
                sync2,
                src,
                dst,
                items(mem, n)?,
                items(buffers, b)?,
                items(image, images)?,
            )?;
            Ok(Action::LegacyWait(wide(src), deps))
        })
    }
}
unsafe extern "system" fn cmd_wait2(
    cmd: vk::CommandBuffer,
    count: u32,
    events: *const vk::Event,
    deps: *const vk::DependencyInfo<'_>,
) {
    unsafe {
        record(cmd, count, events, true, |d, _| {
            let mut owned = Vec::new();
            owned.try_reserve_exact(count as usize).map_err(|_| OOM)?;
            let mut remaining = queue::INLINE_LIMIT
                .checked_sub(count as usize * (size_of::<Weak<Event>>() + size_of::<Dependency>()))
                .ok_or(OOM)?;
            for dep in items(deps, count)? {
                let dep = Dependency::copy(d, dep, false, remaining)?;
                remaining = remaining.checked_sub(dep.bytes()).ok_or(OOM)?;
                owned.push(dep);
            }
            Ok(Action::ModernWait(owned))
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateEvent" => entry!(make, vk::PFN_vkCreateEvent),
        b"vkDestroyEvent" => entry!(destroy::<vk::Event>, vk::PFN_vkDestroyEvent),
        b"vkGetEventStatus" => entry!(get, vk::PFN_vkGetEventStatus),
        b"vkSetEvent" => entry!(set, vk::PFN_vkSetEvent),
        b"vkResetEvent" => entry!(reset, vk::PFN_vkResetEvent),
        b"vkCmdSetEvent" => entry!(cmd_set, vk::PFN_vkCmdSetEvent),
        b"vkCmdSetEvent2" => entry!(cmd_set2, vk::PFN_vkCmdSetEvent2),
        b"vkCmdResetEvent" => entry!(cmd_reset, vk::PFN_vkCmdResetEvent),
        b"vkCmdResetEvent2" => entry!(cmd_reset2, vk::PFN_vkCmdResetEvent2),
        b"vkCmdWaitEvents" => entry!(cmd_wait, vk::PFN_vkCmdWaitEvents),
        b"vkCmdWaitEvents2" => entry!(cmd_wait2, vk::PFN_vkCmdWaitEvents2),
        _ => None,
    }
}
