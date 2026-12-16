//! Shared dispatch, synchronization and guard checks for the G31 loader
//! recorder, an isolated software ICD and explicitly opted-in hardware.
use super::storage::{GUARD, Storage};
use super::*;
use vk::{BufferUsageFlags as Usage, DescriptorType as Descriptor, ShaderStageFlags as Stages};
pub(super) mod atomic_reference;
pub(super) mod dots;
pub(super) mod layouts;
mod reference;
pub(super) mod robust;
mod runner;
pub(super) mod signed;
pub(super) mod workgroup;
use runner::Runner;

#[derive(Clone, Copy)]
pub(super) struct Target<'a> {
    pub device: &'a ash::Device,
    pub coherent: u32,
    pub uniform_align: u64,
    pub storage_align: u64,
    pub recorder: bool,
}
impl<'a> Target<'a> {
    pub fn diagnostic(device: &'a ash::Device, recorder: bool) -> Self {
        Self {
            device,
            coherent: 1,
            uniform_align: 4,
            storage_align: 4,
            recorder,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Input {
    Buffer,
    Dynamic,
    Inline,
    Push(u32),
}
impl Input {
    fn binding(self) -> Option<(Descriptor, u32)> {
        match self {
            Self::Buffer => Some((Descriptor::UNIFORM_BUFFER, 1)),
            Self::Dynamic => Some((Descriptor::UNIFORM_BUFFER_DYNAMIC, 1)),
            Self::Inline => Some((Descriptor::INLINE_UNIFORM_BLOCK, 128)),
            Self::Push(_) => None,
        }
    }
}
