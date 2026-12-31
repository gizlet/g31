//! Resolve parent identities without dereferencing an arbitrary handle. Only
//! devices that enabled privateData publish a table, once their address is
//! stable. A child holds the table until its Slot is retired, never its parent.
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

struct Device {
    handle: u64,
    queue: usize,
    state: State,
}

static DEVICES: Mutex<Vec<Device>> = Mutex::new(Vec::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);

impl State {
    fn child(kind: Kind, handle: u64, matches: impl Fn(&Device) -> bool) -> Result<Self> {
        if !ACTIVE.load(Ordering::Acquire) {
            return Ok(Self::default());
        }
        let state = DEVICES
            .lock()
            .unwrap()
            .iter()
            .find(|d| matches(d))
            .map(|d| d.state.clone());
        let Some(state) = state else {
            return Ok(Self::default());
        };
        {
            let mut table = state.table()?;
            table.objects.try_reserve(1).map_err(|_| OOM)?;
            if kind == Kind::PRIVATE_DATA_SLOT {
                table.slots.try_reserve(1).map_err(|_| OOM)?;
                table.slots.insert(handle, HashMap::new());
            }
            table.add(kind, handle);
        }
        Ok(state)
    }

    pub(in crate::device) fn retire(&self, kind: Kind, handle: u64) {
        if let Some(table) = &self.0 {
            if kind == Kind::DEVICE {
                let mut devices = DEVICES.lock().unwrap();
                devices.retain(|d| d.handle != handle);
                ACTIVE.store(!devices.is_empty(), Ordering::Release);
            } else {
                table.lock().unwrap().remove(kind, handle);
            }
        }
    }
}

// Making this a supertrait ensures each new ICD object explicitly defines
// its owner. These are the same identifiers checked by the object's API.
pub(in crate::device) trait Register {
    fn register(value: &<Self as Object>::Data, raw: u64) -> Result<State>
    where
        Self: Object;
}

impl Register for vk::Device {
    fn register(value: &Logical, raw: u64) -> Result<State> {
        let state = &value.private;
        if state.0.is_none() {
            return Ok(State::default());
        }
        let queue = ptr::from_ref(&value.queue).addr();
        {
            let mut table = state.table()?;
            table.objects.try_reserve(2).map_err(|_| OOM)?;
            table.add(Kind::DEVICE, raw);
            table.add(Kind::QUEUE, queue as u64);
        }
        let mut devices = DEVICES.lock().unwrap();
        devices.try_reserve(1).map_err(|_| OOM)?;
        devices.push(Device {
            handle: raw,
            queue,
            state: state.clone(),
        });
        ACTIVE.store(true, Ordering::Release);
        Ok(state.clone())
    }
}

impl Register for vk::SurfaceKHR {
    // A surface is an instance object.
    fn register(_: &<Self as Object>::Data, _: u64) -> Result<State> {
        Ok(State::default())
    }
}

macro_rules! child {
    ($handle:ident, $v:ident, $device:expr) => {
        impl Register for vk::$handle {
            fn register($v: &<Self as Object>::Data, raw: u64) -> Result<State> {
                let device = $device;
                State::child(Self::TYPE, raw, |d| d.handle == device.as_raw())
            }
        }
    };
}
child!(DeviceMemory, v, v.device);
child!(Buffer, v, v.device);
child!(BufferView, v, v.device);
child!(Image, v, v.device);
child!(ImageView, v, v.device);
child!(Sampler, v, v.device);
child!(ShaderModule, v, v.device);
child!(CommandPool, v, v.device);
child!(CommandBuffer, v, v.device);
child!(Framebuffer, v, v.device);
child!(RenderPass, v, v.device);
child!(SwapchainKHR, v, v.device);
child!(DescriptorSetLayout, v, v.device);
child!(DescriptorUpdateTemplate, v, v.device);
child!(DescriptorPool, v, v.device);
child!(DescriptorSet, v, v.layout.device);
child!(PipelineLayout, v, v.device);
child!(PipelineCache, v, v.device);
child!(PrivateDataSlot, v, v.0);
child!(
    Pipeline,
    v,
    match v {
        pipeline::Pipeline::General(k) => k.layout.device,
        pipeline::Pipeline::Compute(k) => k.layout.device,
        pipeline::Pipeline::Address(k) => k.layout.device,
        pipeline::Pipeline::Graphics(p) => p.device,
        pipeline::Pipeline::VkGraphics(p) => p.device,
    }
);

macro_rules! sync_child {
    ($handle:ident) => {
        impl Register for vk::$handle {
            fn register(value: &<Self as Object>::Data, raw: u64) -> Result<State> {
                State::child(Self::TYPE, raw, |d| d.queue == value.owner)
            }
        }
    };
}

sync_child!(Semaphore);
sync_child!(Event);
sync_child!(QueryPool);
sync_child!(Fence);
