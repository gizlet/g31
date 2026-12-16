//! A compute-only executable is one linked generation. Its immutable code
//! and reflection survive detaching shaders, recompilation and failed links.
//! Shared uniforms are sampled once before any buffer lock or fence wait.
use super::{
    dispatch::{current, record_error},
    objects::*,
    vertex,
};
use g31_compiler::{ScalarKernel, Type, glsl};
use std::{ffi::c_void, sync::Mutex};

#[cfg(test)]
mod tests;

pub(super) const SHADER: u32 = 0x91b9;
pub(super) const WORK_GROUP_SIZE: u32 = 0x8267;
const MAX_GROUPS: [u32; 3] = [65535, 1, 1];
pub(super) struct Uniform {
    pub name: String,
    pub location: u8,
    pub ty: Type,
}
pub(super) fn gl_type(ty: Type) -> u32 {
    match ty {
        Type::U32 => 0x1405,
        Type::F32 => 0x1406,
    }
}

pub(super) struct ComputeProgram {
    pub kernel: ScalarKernel,
    pub uniforms: Vec<Uniform>,
    pub block: String,
    pub member: String,
    pub member_type: Type,
    pub local: [u32; 3],
    pub indexed: bool,
    pub slot: u32,
    words: Mutex<[u32; 62]>,
}
impl ComputeProgram {
    pub(super) fn link(source: &str) -> std::result::Result<Self, String> {
        let module = glsl::compile_compute(source).map_err(|e| e.to_string())?;
        if module.binding >= 8 {
            return Err("storage block binding exceeds the device limit".into());
        }
        if module.kernel.stats().input_words > 62
            || module.uniforms.iter().any(|v| v.location >= 62)
        {
            return Err("compute uniform layout exceeds the push-word budget".into());
        }
        let mut member = if module.instance.is_some() {
            format!("{}.{}", module.block, module.member)
        } else {
            module.member.to_owned()
        };
        if module.indexed {
            member.push_str("[0]")
        }
        Ok(Self {
            kernel: module.kernel,
            uniforms: module
                .uniforms
                .into_iter()
                .map(|v| Uniform {
                    name: v.name.to_owned(),
                    location: v.location,
                    ty: v.ty,
                })
                .collect(),
            block: module.block.to_owned(),
            member,
            member_type: module.member_type,
            local: module.local_size,
            indexed: module.indexed,
            slot: module.binding,
            words: Mutex::new([0; 62]),
        })
    }
    pub fn location(&self, name: &[u8]) -> Option<i32> {
        self.uniforms
            .iter()
            .find(|v| v.name.as_bytes() == name)
            .map(|v| v.location as i32)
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
        if ty != u.ty {
            return Err(INVALID_OPERATION);
        }
        lock(&self.words)[usize::from(u.location)] = word;
        Ok(())
    }
    pub fn value(&self, location: i32) -> Result<UniformValue> {
        let u = self.uniform(location)?;
        let word = lock(&self.words)[usize::from(u.location)];
        match u.ty {
            Type::U32 => Ok(UniformValue::Uint(word)),
            Type::F32 => {
                let mut data = [0.; 16];
                data[0] = f32::from_bits(word);
                Ok(UniformValue::Numeric(data, 1))
            }
        }
    }
    fn dispatch(&self, c: &mut Binding, groups: [u32; 3]) -> Result<()> {
        if groups.iter().zip(MAX_GROUPS).any(|(&n, max)| n > max) {
            return Err(INVALID_VALUE);
        }
        if groups.contains(&0) {
            return Ok(());
        }
        if !self.indexed && groups != [1, 1, 1] {
            return Err(INVALID_OPERATION);
        }
        let words = *lock(&self.words);
        vertex::dispatch(
            c,
            self.slot,
            &self.kernel,
            &words[..usize::from(self.kernel.stats().input_words)],
            self.local,
            groups,
            self.indexed,
        )
    }
}

fn check(c: &Binding) -> Result<()> {
    if c.client != Client::Es || c.legacy.in_begin() || vertex::pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    Ok(())
}
extern "C" fn dispatch(x: u32, y: u32, z: u32) {
    current(|c| {
        check(c)?;
        c.compute_program()?.dispatch(c, [x, y, z])
    })
}
extern "C" fn indirect(offset: isize) {
    current(|c| {
        check(c)?;
        let program = c.compute_program()?;
        if c.frames.device.is_none() {
            // A headless context can validate CPU-only calls but never
            // executes a nonempty dispatch. Do not route a GPU BO here.
            let groups = vertex::indirect(c, offset)?;
            return program.dispatch(c, groups);
        }
        let words = *lock(&program.words);
        vertex::dispatch_indirect(
            c,
            program.slot,
            &program.kernel,
            &words[..usize::from(program.kernel.stats().input_words)],
            program.local,
            offset,
        )
    })
}
extern "C" fn set_uint(location: i32, value: u32) {
    current(|c| {
        if c.legacy.in_begin() || c.current() == 0 {
            return Err(INVALID_OPERATION);
        }
        if location == -1 {
            return Ok(());
        }
        c.compute_program()?.set(location, Type::U32, value)
    })
}
unsafe extern "C" fn set_uints(location: i32, n: i32, p: *const u32) {
    if n < 0 {
        return record_error(INVALID_VALUE);
    }
    if n == 0 || location == -1 {
        return;
    }
    if n != 1 {
        return record_error(INVALID_OPERATION);
    }
    if p.is_null() {
        return record_error(INVALID_VALUE);
    }
    // SAFETY: a single uint is copied before the caller may change it.
    set_uint(location, unsafe { p.read_unaligned() })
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
                UniformValue::Sampler(v) => out.write_unaligned(v as u32),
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
        b"glUniform1ui" => set_uint as _,
        b"glUniform1uiv" => set_uints as _,
        b"glGetUniformuiv" => get_uint as _,
        _ => super::resources::lookup(name),
    }
}
