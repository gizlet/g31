//! Compute shaders of the general compiler, with any buffers, textures and
//! control flow. Their dispatches are in flight beside the passes of a session.
//! The other kernels are for what this compiler does not have.
use super::*;
use crate::{
    device::graphics::vk_fast::{Session, Sets, Stored, Texture, used_sets},
    queue::Render,
};
use g31_abi::{GraphicsVkKernels, Handle as Token, vk as abi};
use std::sync::Weak;
use vk::DescriptorType as Ty;

pub(in crate::device) struct Program {
    ops: &'static GraphicsVkKernels,
    raw: Token,
    info: abi::KernelInfo,
}

// SAFETY: nobody changes a compiled shader, and the core allows any thread.
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: the only reference.
        unsafe { (self.ops.destroy_vk_kernel)(self.raw) };
    }
}

impl Program {
    pub(in crate::device) fn compile(
        ops: &'static GraphicsVkKernels,
        words: &[u32],
        entry: &CStr,
    ) -> Result<Arc<Self>> {
        // SAFETY: the core borrows the words and the name for the call.
        let raw = unsafe { (ops.compile_vk_kernel)(words.as_ptr(), words.len(), entry.as_ptr()) };
        if raw.is_null() {
            return Err(UNSUPPORTED);
        }
        let info = abi::KernelInfo::default();
        let mut program = Self { ops, raw, info };
        // SAFETY: the shader is live, and there is room for what it uses.
        let known = unsafe { (ops.vk_kernel_info)(raw, &mut program.info) };
        let fits = program.info.buffer_count as usize <= abi::MAX_KERNEL_BUFFERS
            && program.info.image_count as usize <= abi::MAX_KERNEL_IMAGES
            && program.info.sampler_count as usize <= abi::MAX_SAMPLERS
            && program.info.push_bytes as usize <= MAX_PUSH;
        (known && fits)
            .then(|| Arc::new(program))
            .ok_or(UNSUPPORTED)
    }

    fn buffers(&self) -> &[abi::KernelBuffer] {
        &self.info.buffers[..self.info.buffer_count as usize]
    }

    fn images(&self) -> &[abi::KernelImage] {
        &self.info.images[..self.info.image_count as usize]
    }

    fn samplers(&self) -> &[abi::SamplerBinding] {
        &self.info.samplers[..self.info.sampler_count as usize]
    }
}

pub(in crate::device) struct Kernel {
    pub(in crate::device) layout: Arc<PipelineLayout>,
    program: Arc<Program>,
    /// The sets that the shader reads, one bit for each.
    sets: u32,
}

impl Kernel {
    pub(super) fn new(program: Arc<Program>, layout: Arc<PipelineLayout>) -> Result<Self> {
        let kind = |set: u32, binding| {
            let set = layout.sets.get(set as usize).ok_or(INVALID)?;
            set.descriptor(binding).map(|(ty, ..)| ty).ok_or(INVALID)
        };
        for b in program.buffers() {
            let uniform = match kind(b.set, b.binding)? {
                Ty::UNIFORM_BUFFER | Ty::UNIFORM_BUFFER_DYNAMIC => true,
                Ty::STORAGE_BUFFER | Ty::STORAGE_BUFFER_DYNAMIC => false,
                // There is no buffer that the GPU could read.
                Ty::INLINE_UNIFORM_BLOCK => return Err(UNSUPPORTED),
                _ => return Err(INVALID),
            };
            if uniform != (b.uniform != 0) {
                return Err(INVALID);
            }
        }
        for i in program.images() {
            let expected = match i.buffer {
                0 => Ty::STORAGE_IMAGE,
                _ => Ty::STORAGE_TEXEL_BUFFER,
            };
            if kind(i.set, i.binding)? != expected {
                return Err(INVALID);
            }
        }
        for s in program.samplers() {
            let image = match kind(s.img_set, s.img_binding)? {
                Ty::UNIFORM_TEXEL_BUFFER => s.kind == abi::KIND_TEXEL_BUFFER,
                Ty::SAMPLED_IMAGE | Ty::COMBINED_IMAGE_SAMPLER => {
                    !matches!(s.kind, abi::KIND_TEXEL_BUFFER | abi::KIND_INPUT_ATTACHMENT)
                }
                _ => false,
            };
            let sampler = s.has_sampler == 0
                || matches!(
                    kind(s.smp_set, s.smp_binding)?,
                    Ty::SAMPLER | Ty::COMBINED_IMAGE_SAMPLER
                );
            if !image || !sampler {
                return Err(INVALID);
            }
        }
        let buffers = program.buffers().iter().map(|b| b.set);
        let images = program.images().iter().map(|i| i.set);
        Ok(Self {
            sets: used_sets(buffers.chain(images), program.samplers())?,
            layout,
            program,
        })
    }

    /// Record a dispatch with the state of a command buffer.
    pub(in crate::device) fn record(
        self: &Arc<Self>,
        bound: &[Option<Bound>; MAX_SETS],
        push: &[u8; MAX_PUSH],
        groups: [u32; 3],
        arguments: Option<(Weak<memory::Backing>, u64)>,
    ) -> Result<Recorded> {
        if groups.iter().any(|&n| n > abi::MAX_KERNEL_GROUPS) {
            return Err(INVALID);
        }
        let used = bound.iter().enumerate();
        let used = used.filter(|(i, _)| self.sets & 1 << i != 0);
        let sets = used.map(|(i, set)| {
            let set = set.as_ref().filter(|b| b.valid_for(&self.layout, i));
            Ok((i, set.ok_or(INVALID)?.clone()))
        });
        Ok(Recorded {
            kernel: self.clone(),
            sets: sets.collect::<Result<_>>()?,
            push: push[..self.program.info.push_bytes as usize].into(),
            groups,
            arguments,
        })
    }
}

/// A dispatch as a command buffer holds it.
pub(crate) struct Recorded {
    kernel: Arc<Kernel>,
    sets: Vec<(usize, Bound)>,
    push: Arc<[u8]>,
    groups: [u32; 3],
    /// The memory that has the numbers of workgroups.
    arguments: Option<(Weak<memory::Backing>, u64)>,
}

impl Recorded {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.push.len() + self.sets.capacity() * size_of::<(usize, Bound)>()
    }

    /// What the descriptors hold now.
    pub(crate) fn resolve(&self) -> std::result::Result<Resolved, Error> {
        let kernel = &self.kernel;
        let bound = |i| self.sets.iter().find(|(set, _)| *set == i).map(|(_, b)| b);
        let mut sets = Sets::lock(kernel.sets, &kernel.layout, bound)?;
        let buffers = kernel.program.buffers().iter();
        let buffers = buffers.map(|b| sets.buffer(b.set, b.binding, b.uniform != 0));
        let buffers = buffers.collect::<std::result::Result<_, _>>()?;
        let images = kernel.program.images().iter().map(|i| sets.stored(i));
        let images = images.collect::<std::result::Result<_, _>>()?;
        let textures = kernel.program.samplers().iter();
        let textures = textures.map(|s| sets.texture(s, |_| Err(Error::InvalidRange)));
        let textures = textures.collect::<std::result::Result<_, _>>()?;
        let arguments = match &self.arguments {
            Some((backing, at)) => {
                let backing = backing.upgrade().filter(|b| b.memory.live());
                Some((backing.ok_or(Error::StaleObject)?.memory.clone(), *at))
            }
            None => None,
        };
        Ok(Resolved {
            kernel: kernel.clone(),
            push: self.push.clone(),
            groups: self.groups,
            buffers,
            images,
            textures,
            arguments,
        })
    }
}

/// A dispatch on its way to the core. It holds the memory that it uses.
pub(crate) struct Resolved {
    kernel: Arc<Kernel>,
    push: Arc<[u8]>,
    groups: [u32; 3],
    buffers: Vec<View>,
    images: Vec<Stored>,
    textures: Vec<Texture>,
    arguments: Option<(Arc<memory::Allocation>, u64)>,
}

impl Resolved {
    /// Whether the core has to look into a buffer for the numbers of workgroups.
    pub(crate) fn is_indirect(&self) -> bool {
        self.arguments.is_some()
    }

    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let owned = |m: &Arc<memory::Allocation>| {
            let owner = m.render.as_ref();
            owner.is_some_and(|owner| Arc::ptr_eq(owner, render))
        };
        self.buffers.iter().all(|b| owned(&b.memory))
            && self.images.iter().all(|i| owned(&i.memory))
            && self.textures.iter().all(|t| owned(t.memory()))
            && self.arguments.iter().all(|(memory, _)| owned(memory))
    }

    /// Run dispatches one after the other.
    pub(crate) fn execute(all: &[&Self], session: &Session) -> std::result::Result<(), Error> {
        Self::describe(all, |dispatches| session.dispatch(dispatches))
    }

    fn describe<T>(
        all: &[&Self],
        submit: impl FnOnce(&[abi::DispatchDesc]) -> std::result::Result<T, Error>,
    ) -> std::result::Result<T, Error> {
        let bound = |view: &View| abi::BoundBuffer {
            bo: view.memory.bo,
            offset: view.offset,
            range: view.range,
        };
        let buffers = all.iter().flat_map(|d| &d.buffers).map(bound);
        let buffers: Vec<_> = buffers.collect();
        let images = all.iter().flat_map(|d| &d.images);
        let images: Vec<_> = images.map(|image| image.bound).collect();
        let mut textures = Vec::new();
        for dispatch in all {
            for texture in &dispatch.textures {
                textures.push(texture.describe()?);
            }
            let used = dispatch.images.iter().zip(dispatch.kernel.program.images());
            used.filter(|(_, image)| image.changed != 0)
                .for_each(|(stored, _)| stored.written());
        }
        let mut next_buffer = &buffers[..];
        let mut next_image = &images[..];
        let mut next_texture = &textures[..];
        let dispatches: Vec<_> = all
            .iter()
            .map(|d| {
                let (buffers, rest) = next_buffer.split_at(d.buffers.len());
                next_buffer = rest;
                let (images, rest) = next_image.split_at(d.images.len());
                next_image = rest;
                let (textures, rest) = next_texture.split_at(d.textures.len());
                next_texture = rest;
                let (arguments, arguments_offset) = match &d.arguments {
                    Some((memory, at)) => (memory.bo, *at),
                    None => (ptr::null_mut(), 0),
                };
                abi::DispatchDesc {
                    kernel: d.kernel.program.raw,
                    groups: d.groups,
                    push_bytes: d.push.len() as u32,
                    push: d.push.as_ptr(),
                    arguments,
                    arguments_offset,
                    buffers: buffers.as_ptr(),
                    images: images.as_ptr(),
                    textures: textures.as_ptr(),
                    buffer_count: buffers.len() as u32,
                    image_count: images.len() as u32,
                    texture_count: textures.len() as u32,
                }
            })
            .collect();
        submit(&dispatches)
    }
}

#[cfg(test)]
mod tests;
