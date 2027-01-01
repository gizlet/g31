//! A compute-only executable is one linked generation. Its immutable code
//! and reflection survive detaching shaders, recompilation and failed links.
//! Shared uniforms are sampled once before any buffer lock or fence wait.
use super::{dispatch::current, objects::*, vertex};
use g31_compiler::{ScalarKernel, Type, glsl};
use std::{ffi::c_void, sync::Mutex};

#[cfg(test)]
mod tests;

pub(super) const SHADER: u32 = 0x91b9;
pub(super) const WORK_GROUP_SIZE: u32 = 0x8267;
pub(super) const MAX_GROUPS: [u32; 3] = [g31_compiler::graphics::MAX_GROUPS; 3];
pub(super) use g31_compiler::graphics::{MAX_LOCAL, MAX_SHARED, MAX_THREADS};
const IMAGE_2D: u32 = 0x904d;
const UINT_IMAGE_2D: u32 = 0x9063;
const INT_IMAGE_2D: u32 = 0x9058;

pub(super) struct Uniform {
    pub name: String,
    pub location: u8,
    pub ty: u32,
}
pub(super) fn gl_type(ty: Type) -> u32 {
    match ty {
        Type::I32 => 0x1404,
        Type::U32 => 0x1405,
        Type::F32 => 0x1406,
    }
}

enum BufferKernel {
    Store(Box<ScalarKernel>),
    Atomic(glsl::AtomicKernel),
}
pub(super) struct Storage {
    pub block: String,
    pub member: String,
    pub member_type: u32,
    pub indexed: bool,
}

/// The device path never inspects indirect command words on the CPU.
#[derive(Clone, Copy)]
pub(super) enum Dispatch {
    Direct([u32; 3]),
    Indirect(isize),
}

impl Storage {
    fn new(
        block: &str,
        instance: Option<&str>,
        member: &str,
        member_type: u32,
        indexed: bool,
    ) -> Self {
        let mut name = if instance.is_some() {
            format!("{block}.{member}")
        } else {
            member.to_owned()
        };
        if indexed {
            name.push_str("[0]");
        }
        Self {
            block: block.to_owned(),
            member: name,
            member_type,
            indexed,
        }
    }
}
// Signedness belongs to the image view, even when the backing mip
// has the same byte width but a different storage format.
#[derive(Clone, Copy)]
pub(super) struct WordTarget {
    pub unit: u32,
    pub xy: [i32; 2],
    pub signed: bool,
}

enum Output {
    Buffer(BufferKernel, Storage),
    Vector {
        kernel: g31_linux::VectorKernel,
        storage: Storage,
        image: Option<u32>,
    },
    Word {
        kernel: Option<glsl::AtomicKernel>,
        unit: u32,
        xy: glsl::WordCoordinates,
        signed: bool,
        stream: Option<Storage>,
    },
    Image {
        kernel: g31_linux::ImageStoreKernel,
        source_unit: Option<u32>,
    },
}

pub(super) struct ComputeProgram {
    output: Output,
    pub uniforms: Vec<Uniform>,
    pub local: [u32; 3],
    pub slot: u32,
    words: Mutex<[u32; 62]>,
}
impl ComputeProgram {
    pub fn storage(&self) -> Option<&Storage> {
        match &self.output {
            Output::Buffer(_, b) | Output::Vector { storage: b, .. } => Some(b),
            Output::Word { stream, .. } => stream.as_ref(),
            Output::Image { .. } => None,
        }
    }

    pub(super) fn link(source: &str) -> std::result::Result<Self, String> {
        let module = glsl::compile_compute_stage(source).map_err(|e| e.to_string())?;
        let scalar = |v: glsl::Uniform<'_>| Uniform {
            name: v.name.to_owned(),
            location: v.location,
            ty: gl_type(v.ty),
        };
        let mut words = [0; 62];
        let (slot, local, uniforms, output) = match module {
            glsl::ComputeStage::Vector(m) => {
                if m.binding >= 8
                    || m.image
                        .is_some_and(|u| u.binding >= super::texture::image::LIMIT)
                {
                    return Err("vector storage or image binding exceeds device limits".into());
                }
                let storage = Storage::new(m.block, m.instance, m.member, 0x8b52, true);
                let mut uniforms = m
                    .uniforms
                    .into_iter()
                    .map(|u| Uniform {
                        name: u.name.to_owned(),
                        location: u.location,
                        ty: if u.width == 1 {
                            0x1406
                        } else {
                            0x8b50 + u32::from(u.width - 2)
                        },
                    })
                    .collect::<Vec<_>>();
                if let Some(u) = m.image {
                    words[usize::from(u.location)] = u.binding;
                    uniforms.push(Uniform {
                        name: u.name.to_owned(),
                        location: u.location,
                        ty: IMAGE_2D,
                    });
                }
                (
                    m.binding,
                    m.local_size,
                    uniforms,
                    Output::Vector {
                        kernel: m.kernel.into(),
                        storage,
                        image: m.image.map(|u| u.binding),
                    },
                )
            }
            glsl::ComputeStage::Storage(m) => {
                if m.binding >= 8 {
                    return Err("storage block binding exceeds the device limit".into());
                }
                if m.kernel.stats().input_words > 62 || m.uniforms.iter().any(|v| v.location >= 62)
                {
                    return Err("compute uniform layout exceeds the push-word budget".into());
                }
                let storage = Storage::new(
                    m.block,
                    m.instance,
                    m.member,
                    gl_type(m.member_type),
                    m.indexed,
                );
                (
                    m.binding,
                    m.local_size,
                    m.uniforms.into_iter().map(scalar).collect(),
                    Output::Buffer(BufferKernel::Store(Box::new(m.kernel)), storage),
                )
            }
            glsl::ComputeStage::Atomic(m) => {
                if m.binding >= 8 || m.uniforms.iter().any(|u| u.location >= 62) {
                    return Err("atomic block binding or location exceeds device limits".into());
                }
                let storage = Storage::new(m.block, m.instance, m.member, gl_type(m.ty), m.indexed);
                (
                    m.binding,
                    m.local_size,
                    m.uniforms.into_iter().map(scalar).collect(),
                    Output::Buffer(BufferKernel::Atomic(m.kernel), storage),
                )
            }
            glsl::ComputeStage::Word(m) => {
                let image = m.image;
                if image.binding >= super::texture::image::LIMIT
                    || m.stream.as_ref().is_some_and(|s| s.binding >= 8)
                {
                    return Err("image or result binding exceeds the device limit".into());
                }
                let mut uniforms = m.uniforms.into_iter().map(scalar).collect::<Vec<_>>();
                let signed = m.ty == Type::I32;
                words[usize::from(image.location)] = image.binding;
                uniforms.push(Uniform {
                    name: image.name.to_owned(),
                    location: image.location,
                    ty: if signed { INT_IMAGE_2D } else { UINT_IMAGE_2D },
                });
                let slot = m.stream.as_ref().map_or(0, |s| s.binding);
                let stream = m
                    .stream
                    .map(|s| Storage::new(s.block, s.instance, s.member, gl_type(m.ty), true));
                (
                    slot,
                    m.local_size,
                    uniforms,
                    Output::Word {
                        kernel: m.kernel,
                        unit: image.binding,
                        xy: m.xy,
                        signed,
                        stream,
                    },
                )
            }
            glsl::ComputeStage::Image(m) => {
                if m.binding >= super::texture::image::LIMIT
                    || m.source
                        .is_some_and(|u| u.binding >= super::texture::image::LIMIT)
                    || (m.kernel.reads_image() && m.source.is_none())
                    || m.uniforms.len() != m.kernel.input_words()
                {
                    return Err("invalid image unit or color inputs".into());
                }
                let mut uniforms = m.uniforms.into_iter().map(scalar).collect::<Vec<_>>();
                // Both linked image units are immutable. Their locations can be
                // sparse and never double as hardware scalar input positions.
                let source = m.source.filter(|_| m.kernel.reads_image());
                if let Some(input) = source {
                    words[usize::from(input.location)] = input.binding;
                    uniforms.push(Uniform {
                        name: input.name.to_owned(),
                        location: input.location,
                        ty: IMAGE_2D,
                    });
                }
                words[usize::from(m.location)] = m.binding;
                uniforms.push(Uniform {
                    name: m.name.to_owned(),
                    location: m.location,
                    ty: IMAGE_2D,
                });
                (
                    m.binding,
                    m.local_size,
                    uniforms,
                    Output::Image {
                        kernel: m.kernel,
                        source_unit: source.map(|u| u.binding),
                    },
                )
            }
        };
        Ok(Self {
            output,
            uniforms,
            slot,
            local,
            words: Mutex::new(words),
        })
    }
    pub fn location(&self, name: &[u8]) -> Option<i32> {
        self.uniforms
            .iter()
            .find(|v| v.name.as_bytes() == name)
            .map(|v| i32::from(v.location))
    }
    fn uniform(&self, location: i32) -> Result<&Uniform> {
        self.uniforms
            .iter()
            .find(|u| i32::from(u.location) == location)
            .ok_or(INVALID_OPERATION)
    }
    pub fn set(&self, location: i32, ty: Type, word: u32) -> Result<()> {
        if location == -1 {
            return Ok(());
        }
        let u = self.uniform(location)?;
        if gl_type(ty) != u.ty {
            return Err(INVALID_OPERATION);
        }
        lock(&self.words)[usize::from(u.location)] = word;
        Ok(())
    }
    pub fn set_float(&self, location: i32, values: &[f32]) -> Result<()> {
        let u = self.uniform(location)?;
        let width = match u.ty {
            0x1406 => 1,
            0x8b50..=0x8b52 => (u.ty - 0x8b50 + 2) as usize,
            _ => return Err(INVALID_OPERATION),
        };
        if width != values.len() {
            return Err(INVALID_OPERATION);
        }
        let start = usize::from(u.location);
        let mut words = lock(&self.words);
        for (dst, v) in words[start..start + width].iter_mut().zip(values) {
            *dst = v.to_bits();
        }
        Ok(())
    }
    pub fn value(&self, location: i32) -> Result<UniformValue> {
        let u = self.uniform(location)?;
        let words = lock(&self.words);
        let word = words[usize::from(u.location)];
        match u.ty {
            IMAGE_2D | UINT_IMAGE_2D | INT_IMAGE_2D => Ok(UniformValue::Sampler(word as i32)),
            0x1404 => Ok(UniformValue::Int(word as i32)),
            0x1405 => Ok(UniformValue::Uint(word)),
            0x1406 | 0x8b50..=0x8b52 => {
                let mut data = [0.; 16];
                let width = if u.ty == 0x1406 {
                    1
                } else {
                    (u.ty - 0x8b50 + 2) as usize
                };
                let start = usize::from(u.location);
                for (dst, &bits) in data.iter_mut().zip(&words[start..start + width]) {
                    *dst = f32::from_bits(bits);
                }
                Ok(UniformValue::Numeric(data, width))
            }
            _ => Err(INVALID_OPERATION),
        }
    }

    fn dispatch(&self, c: &mut Binding, request: Dispatch) -> Result<()> {
        if let Dispatch::Direct(groups) = request {
            if groups.iter().zip(MAX_GROUPS).any(|(&n, max)| n > max) {
                return Err(INVALID_VALUE);
            }
            if groups.contains(&0) {
                return Ok(());
            }
        }
        // Keep the same linked uniform snapshot through command capture and
        // any wait for a previous GPU producer.
        let words = *lock(&self.words);
        match &self.output {
            Output::Vector { kernel, image, .. } => {
                let Dispatch::Direct([x, y, 1]) = request else {
                    return Err(INVALID_OPERATION);
                };
                let grid = g31_linux::ImageStoreGrid::new([x, y], kernel.local())
                    .map_err(|_| INVALID_OPERATION)?;
                vertex::dispatch_vector(
                    c,
                    self.slot,
                    kernel,
                    grid,
                    *image,
                    &words[..kernel.input_words()],
                )
            }
            Output::Word {
                kernel,
                unit,
                xy,
                signed,
                ..
            } => {
                let target = WordTarget {
                    unit: *unit,
                    xy: xy.resolve(&words).ok_or(INVALID_OPERATION)?,
                    signed: *signed,
                };
                let program = match kernel {
                    Some(k) => {
                        g31_linux::ImageWord::Atomic(k.resolve(&words).ok_or(INVALID_OPERATION)?)
                    }
                    None => g31_linux::ImageWord::Load,
                };
                vertex::dispatch_word(c, self.slot, program, target, self.local[0], request)
            }
            Output::Buffer(buffer, b) => {
                let kernel = match buffer {
                    BufferKernel::Store(k) => k,
                    BufferKernel::Atomic(k) => {
                        let program = k.resolve(&words).ok_or(INVALID_OPERATION)?;
                        return vertex::dispatch_atomic(
                            c,
                            self.slot,
                            program,
                            self.local[0],
                            request,
                        );
                    }
                };
                let inputs = &words[..usize::from(kernel.stats().input_words)];
                match request {
                    Dispatch::Direct(groups) => {
                        if groups[1] != 1 || !b.indexed && groups != [1; 3] {
                            return Err(INVALID_OPERATION);
                        }
                        vertex::dispatch(
                            c, self.slot, kernel, inputs, self.local, groups, b.indexed,
                        )
                    }
                    Dispatch::Indirect(offset) => {
                        vertex::dispatch_indirect(c, self.slot, kernel, inputs, self.local, offset)
                    }
                }
            }
            Output::Image {
                kernel,
                source_unit,
            } => {
                let mut inputs = [0u32; 62];
                for (dst, src) in inputs[..kernel.input_words()]
                    .iter_mut()
                    .zip(&self.uniforms)
                {
                    *dst = words[usize::from(src.location)];
                }
                vertex::dispatch_image(
                    c,
                    self.slot,
                    *source_unit,
                    kernel,
                    [self.local[0], self.local[1]],
                    request,
                    &inputs[..kernel.input_words()],
                )
            }
        }
    }
}

fn check(c: &mut Binding) -> Result<()> {
    if c.client != Client::Es || c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    // Honor every imported server wait before any compute job is queued, and
    // keep earlier passes ahead of it on the kernel queues.
    vertex::drain_server_waits(c)?;
    vertex::handoff::queue_before_dispatch(c)
}
impl Installed {
    fn dispatch(&self, c: &mut Binding, request: Dispatch) -> Result<()> {
        let bin = match self {
            Self::Special(program) => {
                vertex::handoff::pace_dispatches(c)?;
                return program.dispatch(c, request);
            }
            Self::Linked(bin) => bin,
        };
        let groups = match request {
            Dispatch::Direct(groups) => groups,
            Dispatch::Indirect(offset) => vertex::indirect_groups(c, offset)?,
        };
        if groups.iter().zip(MAX_GROUPS).any(|(&n, most)| n > most) {
            return Err(INVALID_VALUE);
        }
        if groups.contains(&0) {
            return Ok(());
        }
        if bin.reads_textures() || bin.images().iter().any(|image| image.used) {
            vertex::finish_draws(c)?;
        }
        // Textures move to other memory if the shader changes them.
        let images = vertex::find_images(c, bin.images())?;
        let state = c.record_dispatch(bin)?;
        vertex::dispatch_kernel(c, &state, groups, &images)
    }
}
extern "C" fn dispatch(x: u32, y: u32, z: u32) {
    current(|c| {
        check(c)?;
        c.compute_program()?
            .dispatch(c, Dispatch::Direct([x, y, z]))
    })
}
extern "C" fn indirect(offset: isize) {
    current(|c| {
        check(c)?;
        let program = c.compute_program()?;
        if c.frames.device.is_none() && matches!(program, Installed::Special(_)) {
            // A headless context can validate CPU-only calls but never
            // executes a nonempty dispatch. Do not route a GPU BO here.
            let groups = vertex::indirect(c, offset)?;
            return program.dispatch(c, Dispatch::Direct(groups));
        }
        program.dispatch(c, Dispatch::Indirect(offset))
    })
}
unsafe extern "C" fn get_uint(program: u32, location: i32, out: *mut u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let value = lock(&c.objects).program(program)?.uniform_value(location)?;
        // SAFETY: the client supplies space for the entire queried value.
        unsafe {
            match value {
                UniformValue::Uint(v) => out.write_unaligned(v),
                UniformValue::Int(v) | UniformValue::Sampler(v) => out.write_unaligned(v as u32),
                UniformValue::Numeric(data, n) => {
                    for (i, v) in data[..n].iter().enumerate() {
                        out.add(i).write_unaligned(v.round() as u32)
                    }
                }
            }
        }
        Ok(())
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glDispatchCompute" => dispatch as _,
        b"glDispatchComputeIndirect" => indirect as _,
        b"glGetUniformuiv" => get_uint as _,
        _ => super::resources::lookup(name),
    }
}
