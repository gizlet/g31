//! GLES program interfaces. Enumeration uses compact resource indices.
//! Locations and SSBO binding points belong to a particular link and can
//! have holes. SSBO members use a block prefix only for an instanced
//! block, never the instance name (ES 3.2 §7.3).
mod uniform;
use super::{
    dispatch::{current, string_output},
    interface::{self, Variable},
    objects::*,
};
use g31_compiler::graphics::{
    CounterBuffer, Stage, StageVariable,
    blocks::{Buffer, BufferVariable},
};
use std::{
    ffi::{CStr, c_char, c_void},
    ops::Range,
};

const INVALID_ENUM: u32 = 0x500;
const UNIFORM: u32 = 0x92e1;
const UNIFORM_BLOCK: u32 = 0x92e2;
const INPUT: u32 = 0x92e3;
const OUTPUT: u32 = 0x92e4;
const MEMBER: u32 = 0x92e5;
const BLOCK: u32 = 0x92e6;
const FEEDBACK: u32 = 0x92f4;
const ATOMIC: u32 = 0x92c0;

struct Interface<'a> {
    link: &'a Link,
    kind: u32,
}
impl<'a> Interface<'a> {
    fn new(link: &'a Link, kind: u32) -> Result<Self> {
        if !matches!(
            kind,
            UNIFORM | UNIFORM_BLOCK | INPUT | OUTPUT | MEMBER | BLOCK | FEEDBACK | ATOMIC
        ) {
            return Err(INVALID_ENUM);
        }
        Ok(Self { link, kind })
    }
    fn counter(&self) -> Option<&'a g31_compiler::glsl::geometry::Counter> {
        self.link
            .patches()
            .and_then(|p| p.control.counter.as_ref())
            .or_else(|| self.link.geometry_shader()?.counter.as_ref())
    }
    /// The buffers of a compute shader, unless it has a form of its own.
    fn buffers(&self) -> &'a [Buffer] {
        self.link.kernel().map_or(&[], |kernel| &kernel.buffers)
    }
    /// The buffers with atomic counters.
    fn counters(&self) -> &'a [CounterBuffer] {
        self.link.kernel().map_or(&[], |kernel| &kernel.counters)
    }
    /// The parts of these buffers. An array of blocks has only one set.
    fn parts(&self) -> impl Iterator<Item = &'a BufferVariable> {
        self.buffers()
            .iter()
            .enumerate()
            .flat_map(|(index, buffer)| {
                let own = move |v: &&BufferVariable| v.inner.block == index;
                buffer.variables.iter().filter(own)
            })
    }
    /// The numbers of the parts of a buffer.
    fn parts_of(&self, buffer: usize) -> Range<usize> {
        let variables = &self.buffers()[buffer].variables;
        let block = variables.first().map(|v| v.inner.block);
        let same = |v: &&BufferVariable| Some(v.inner.block) == block;
        let start = self.parts().take_while(|v| !same(v)).count();
        start..start + self.parts().filter(same).count()
    }
    /// The outputs of a program, or the inputs that are no attributes.
    fn stage_variables(&self) -> &'a [StageVariable] {
        match (self.link.binary().ok(), self.kind) {
            (Some(program), OUTPUT) => program.outputs(),
            (Some(program), INPUT) if self.first_stage() != Stage::Vertex => program.inputs(),
            _ => &[],
        }
    }
    fn first_stage(&self) -> Stage {
        self.link.alone().unwrap_or(Stage::Vertex)
    }
    fn last_stage(&self) -> Stage {
        self.link.alone().unwrap_or(Stage::Fragment)
    }
    fn variables(&self) -> impl Iterator<Item = Variable<'a>> {
        let link = self.link;
        let graphics = link.binary().ok();
        let compute = link.special();
        let buffers = (self.kind == BLOCK).then_some(self.buffers());
        let buffers = buffers.into_iter().flatten();
        let buffers = buffers.enumerate().map(|(index, buffer)| Variable {
            name: (&buffer.name).into(),
            ty: 0,
            index,
        });
        let counters = (self.kind == ATOMIC).then_some(self.counters());
        let counters = counters.into_iter().flatten().enumerate();
        let counters = counters.map(|(index, _)| Variable {
            name: "".into(),
            ty: 0,
            index,
        });
        let parts = (self.kind == MEMBER).then(|| self.parts());
        let parts = parts.into_iter().flatten();
        let parts = parts.enumerate().map(|(index, part)| {
            let mut name = part.inner.name.clone();
            if part.inner.array_stride != 0 {
                name.push_str(if name.ends_with("[0]") { "" } else { "[0]" });
            }
            Variable {
                name: name.into(),
                ty: interface::block_type(part.inner.shape),
                index,
            }
        });
        let uniforms = (self.kind == UNIFORM)
            .then_some(link)
            .into_iter()
            .flat_map(interface::linked_uniforms);
        let blocks = (self.kind == UNIFORM_BLOCK)
            .then_some(link.blocks())
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(index, b)| Variable {
                name: (&b.name).into(),
                ty: 0,
                index,
            });
        let inputs = graphics
            .filter(|_| self.kind == INPUT && self.first_stage() == Stage::Vertex)
            .into_iter()
            .flat_map(interface::attributes);
        let exchanged = interface::exchanged(self.stage_variables());
        let storage = compute
            .and_then(|p| p.storage())
            .map(|p| (&p.block, &p.member, p.member_type))
            .or_else(|| {
                self.counter()
                    .map(|counter| (&counter.block, &counter.name, 0x1405))
            })
            .and_then(|(block, member, ty)| match self.kind {
                BLOCK => Some(Variable {
                    name: block.into(),
                    ty: 0,
                    index: 0,
                }),
                MEMBER => Some(Variable {
                    name: member.into(),
                    ty,
                    index: 0,
                }),
                _ => None,
            });
        let feedback = (self.kind == FEEDBACK)
            .then_some(link)
            .into_iter()
            .flat_map(super::feedback_program::varyings)
            .enumerate()
            .map(|(index, v)| Variable {
                name: (&v.name).into(),
                ty: super::feedback_program::ty(v),
                index,
            });
        uniforms
            .chain(blocks)
            .chain(inputs)
            .chain(exchanged)
            .chain(storage)
            .chain(buffers)
            .chain(counters)
            .chain(parts)
            .chain(feedback)
    }
    fn resource(&self, index: u32) -> Result<Variable<'a>> {
        if self.kind == UNIFORM {
            return interface::uniform_at(self.link, index);
        }
        self.variables().nth(index as usize).ok_or(INVALID_VALUE)
    }
    fn find(&self, name: &[u8]) -> Result<Option<(usize, Variable<'a>)>> {
        if self.kind == ATOMIC {
            return Err(INVALID_ENUM);
        }
        Ok(self.variables().enumerate().find(|(_, v)| {
            // ES 3.2 §7.3.1: only an exact active name or its final
            // [0] suffix omitted. Block arrays have distinct resources,
            // whereas a primitive member array has just one entry.
            let key = v.name.as_bytes();
            key == name || (self.kind != FEEDBACK && key.strip_suffix(b"[0]") == Some(name))
        }))
    }
    fn location(&self, var: &Variable<'_>) -> Result<i32> {
        match self.kind {
            INPUT | OUTPUT if !self.stage_variables().is_empty() => {
                let location = self.stage_variables()[var.index].location;
                Ok(location.map_or(-1, i32::from))
            }
            // The built-in ones have none.
            INPUT => Ok(self.link.attribute(var.name.as_bytes())?.unwrap_or(-1)),
            UNIFORM if self.link.member(var.index).is_some() => Ok(-1),
            UNIFORM if interface::counter_at(self.link, var).is_some() => Ok(-1),
            UNIFORM => Ok(self.link.public_location(var.index as i32)),
            _ => Err(INVALID_OPERATION),
        }
    }
    fn interface_property(&self, key: u32) -> Result<i32> {
        match key {
            0x92f5 => Ok(self.variables().count() as i32),
            0x92f6 if self.kind == ATOMIC => Err(INVALID_OPERATION),
            0x92f6 => Ok(interface::max_name(self.variables())),
            0x92f7 => match self.kind {
                BLOCK if !self.buffers().is_empty() => {
                    let counts = (0..self.buffers().len()).map(|i| self.parts_of(i).len());
                    Ok(counts.max().unwrap_or(0) as i32)
                }
                BLOCK => Ok(self.variables().next().is_some().into()),
                UNIFORM_BLOCK => Ok(self
                    .link
                    .blocks()
                    .iter()
                    .map(|b| b.members.len() as i32)
                    .max()
                    .unwrap_or(0)),
                ATOMIC => {
                    let counts = self.counters().iter().map(|b| b.counters.len());
                    Ok(counts.max().unwrap_or(0) as i32)
                }
                _ => Err(INVALID_OPERATION),
            },
            _ => Err(INVALID_ENUM),
        }
    }
    /// What a shader says about one of its buffers, or a part of one.
    fn storage_property(&self, index: usize, key: u32) -> Option<i32> {
        if self.kind == ATOMIC {
            let buffer = self.counters().get(index)?;
            return Some(match key {
                0x9302 => buffer.binding as i32,
                0x9303 => buffer.size as i32,
                0x9304 => buffer.counters.len() as i32,
                _ => return None,
            });
        }
        if self.kind == BLOCK {
            let buffer = self.buffers().get(index)?;
            return Some(match key {
                0x9302 => buffer.binding as i32,
                0x9303 => buffer.size as i32,
                0x9304 => self.parts_of(index).len() as i32,
                _ => return None,
            });
        }
        let part = self.parts().nth(index).filter(|_| self.kind == MEMBER)?;
        let inner = &part.inner;
        Some(match key {
            0x92fb => inner.array_size as i32,
            0x92fc => inner.offset as i32,
            0x92fd => inner.block as i32,
            0x92fe => inner.array_stride as i32,
            0x92ff => inner.matrix_stride as i32,
            0x9300 => inner.row_major.into(),
            0x930c => part.outer_size as i32,
            0x930d => part.outer_stride as i32,
            _ => return None,
        })
    }
    fn property(&self, var: &Variable<'_>, key: u32) -> Result<i32> {
        let kind = self.kind;
        if let Some(value) = self.storage_property(var.index, key) {
            return Ok(value);
        }
        let computes = self.link.local_size().is_some();
        let compute = self.link.special();
        let element_bytes = if compute
            .and_then(|p| p.storage())
            .is_some_and(|s| s.member_type == 0x8b52)
        {
            16
        } else {
            4
        };
        let array = kind == MEMBER && compute.and_then(|p| p.storage()).is_some_and(|p| p.indexed);
        let value = match key {
            0x92f9..=0x92fb if kind == ATOMIC => return Err(INVALID_OPERATION),
            0x92f9 => var.name.len() as i32 + 1,
            0x92fa if !matches!(kind, BLOCK | UNIFORM_BLOCK) => var.ty as i32,
            0x92fb if kind == UNIFORM => uniform::property(self.link, var, 0x8a38)?,
            0x92fb if kind == FEEDBACK => super::feedback_program::varyings(self.link)[var.index]
                .size
                .into(),
            0x92fb if matches!(kind, INPUT | OUTPUT) => self
                .stage_variables()
                .get(var.index)
                .map_or(1, |v| v.count.into()),
            0x92fb if !matches!(kind, BLOCK | UNIFORM_BLOCK) => i32::from(!array),
            0x92fc if kind == UNIFORM => uniform::property(self.link, var, 0x8a3b)?,
            0x92fd if kind == UNIFORM => uniform::property(self.link, var, 0x8a3a)?,
            0x92fe..=0x9300 if kind == UNIFORM => {
                uniform::property(self.link, var, 0x8a3c + key - 0x92fe)?
            }
            0x9301 if kind == UNIFORM => {
                interface::counter_at(self.link, var).map_or(-1, |(buffer, _)| buffer as i32)
            }
            0x92fc | 0x92fd | 0x92ff if kind == MEMBER => 0,
            0x92fe if kind == MEMBER => {
                if array {
                    element_bytes
                } else {
                    0
                }
            }
            0x9300 if kind == MEMBER => 0,
            0x9302 if kind == UNIFORM_BLOCK => self.link.block_binding(var.index)? as i32,
            0x9303 if kind == UNIFORM_BLOCK => self.link.blocks()[var.index].size as i32,
            0x9304 if kind == UNIFORM_BLOCK => self.link.blocks()[var.index].members.len() as i32,
            0x9302 if kind == BLOCK => compute
                .map(|p| p.slot)
                .or_else(|| self.counter().map(|c| c.binding))
                .ok_or(INVALID_OPERATION)? as i32,
            // Minimum std430 storage reserves one element of a trailing
            // runtime-sized array.
            0x9303 if kind == BLOCK => element_bytes,
            0x9304 if kind == BLOCK => 1,
            0x9305 if kind == BLOCK => 0,
            0x9306..=0x930b if kind != FEEDBACK => match (key, kind) {
                (0x9307, MEMBER | BLOCK) => self
                    .link
                    .patches()
                    .is_some_and(|p| p.control.counter.is_some())
                    .into(),
                (0x9309, MEMBER | BLOCK) => self
                    .link
                    .geometry_shader()
                    .is_some_and(|s| s.counter.is_some())
                    .into(),
                (0x930b, _) => computes.into(),
                (0x9306 | 0x930a, UNIFORM_BLOCK) if computes => 0,
                (0x9306, INPUT) => (self.first_stage() == Stage::Vertex).into(),
                (0x930a, INPUT) => (self.first_stage() == Stage::Fragment).into(),
                (0x9306, OUTPUT) => (self.last_stage() == Stage::Vertex).into(),
                (0x930a, OUTPUT) => (self.last_stage() == Stage::Fragment).into(),
                (0x9306, UNIFORM_BLOCK) => self.link.blocks()[var.index].vertex.into(),
                (0x930a, UNIFORM_BLOCK) => self.link.blocks()[var.index].fragment.into(),
                (0x9306 | 0x930a, UNIFORM) if !computes => {
                    let stage = if key == 0x9306 {
                        Stage::Vertex
                    } else {
                        Stage::Fragment
                    };
                    uniform::referenced(self.link, stage, var.index)?.into()
                }
                _ => 0,
            },
            // None of our block members are arrays of aggregate types.
            0x930c if kind == MEMBER => 1,
            0x930d if kind == MEMBER => 0,
            0x930e => self.location(var)?,
            _ if (0x92f9..=0x930e).contains(&key) => return Err(INVALID_OPERATION),
            _ => return Err(INVALID_ENUM),
        };
        Ok(value)
    }
}

fn query<T: Default>(program: u32, kind: u32, call: impl FnOnce(Interface<'_>) -> Result<T>) -> T {
    current(|c| {
        if c.client != Client::Es || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let table = lock(&c.objects);
        call(Interface::new(table.program(program)?, kind)?)
    })
}

unsafe extern "C" fn interface_iv(p: u32, kind: u32, key: u32, out: *mut i32) {
    query(p, kind, |list| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let value = list.interface_property(key)?;
        // SAFETY: out is a required single GLint.
        unsafe { out.write_unaligned(value) };
        Ok(())
    })
}
unsafe extern "C" fn resource_index(p: u32, kind: u32, name: *const c_char) -> u32 {
    query(p, kind, |list| {
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the caller provides a NUL-terminated resource name.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        Ok(list.find(name)?.map(|(i, _)| i as u32))
    })
    .unwrap_or(u32::MAX)
}
unsafe extern "C" fn resource_location(p: u32, kind: u32, name: *const c_char) -> i32 {
    query(p, kind, |list| {
        if !matches!(kind, INPUT | OUTPUT | UNIFORM) {
            return Err(INVALID_ENUM);
        }
        if !list.link.linked() {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: a non-null name remains valid through this call.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        if name.starts_with(b"gl_") {
            return Ok(None);
        }
        // An element of an array has a location, but is no resource of its own.
        let text = std::str::from_utf8(name).unwrap_or("");
        let element = list.stage_variables().iter().find_map(|v| {
            let element = v.element(text)?;
            Some((v.location?, element))
        });
        if let Some((first, element)) = element {
            return Ok(Some(i32::from(first) + i32::from(element)));
        }
        if kind == UNIFORM && list.link.special().is_none() {
            return super::dispatch::uniform_location_of(list.link, name);
        }
        list.find(name)?.map(|(_, v)| list.location(&v)).transpose()
    })
    .unwrap_or(-1)
}
unsafe extern "C" fn resource_name(
    p: u32,
    kind: u32,
    index: u32,
    size: i32,
    len: *mut i32,
    out: *mut c_char,
) {
    query(p, kind, |list| {
        if kind == ATOMIC {
            return Err(INVALID_ENUM);
        }
        string_output(&list.resource(index)?.name, size, len, out)
    })
}
unsafe extern "C" fn resource_iv(
    p: u32,
    kind: u32,
    index: u32,
    count: i32,
    props: *const u32,
    capacity: i32,
    len: *mut i32,
    out: *mut i32,
) {
    query(p, kind, |list| {
        if count <= 0 || props.is_null() || capacity < 0 || (capacity > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let var = list.resource(index)?;
        let capacity = capacity as usize;
        let mut values = Vec::new();
        values
            .try_reserve_exact(capacity.min(count as usize))
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..count as usize {
            // SAFETY: props contains count input enums. Validate the full
            // list before publishing any output, even when it is truncated.
            let key = unsafe { props.add(i).read_unaligned() };
            let parts = match kind {
                UNIFORM_BLOCK => Some(uniform::indices(list.link, var.index)?),
                BLOCK if !list.buffers().is_empty() => Some(list.parts_of(var.index)),
                ATOMIC => Some(interface::counters_of(list.link, var.index)),
                _ => None,
            };
            if let Some(ids) = parts.filter(|_| key == 0x9305) {
                let n = ids.len().min(capacity - values.len());
                values.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
                values.extend(ids.take(n).map(|i| i as i32));
            } else {
                let value = list.property(&var, key)?;
                if values.len() < capacity {
                    values.push(value);
                }
            }
        }
        let written = values.len();
        // SAFETY: capacity counts GLint words. A non-null length points to
        // one GLsizei. No input pointer is used after the first write.
        unsafe {
            for (i, v) in values.into_iter().enumerate() {
                out.add(i).write_unaligned(v);
            }
            if !len.is_null() {
                len.write_unaligned(written as i32);
            }
        }
        Ok(())
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGetProgramInterfaceiv" => interface_iv as _,
        b"glGetProgramResourceIndex" => resource_index as _,
        b"glGetProgramResourceLocation" => resource_location as _,
        b"glGetProgramResourceName" => resource_name as _,
        b"glGetProgramResourceiv" => resource_iv as _,
        _ => uniform::lookup(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn program(shaders: &[(ShaderKind, &str)]) -> u32 {
        current(|c| {
            let mut table = lock(&c.objects);
            let p = table.new_program()?;
            if shaders.len() == 2 {
                table.bind_attribute(p, 4, b"pos")?;
            }
            for &(kind, source) in shaders {
                let s = table.create_shader(kind)?;
                let shader = table.shader_mut(s)?;
                shader.source = source.into();
                shader.compile(Client::Es);
                assert!(shader.compiled(), "{}", shader.log);
                table.attach(p, s, c.client)?;
                table.delete_shader(s)?;
            }
            drop(table);
            c.link(p)?;
            let table = lock(&c.objects);
            let link = table.program(p)?;
            assert!(link.linked(), "{}", link.log);
            Ok(p)
        })
    }
    pub(super) fn bound(f: impl FnOnce()) {
        // SAFETY: one newly allocated context, retired on this thread.
        unsafe {
            let api = &*crate::gl::table();
            let ctx = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!ctx.is_null() && (api.bind)(ctx));
            f();
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }
    pub(super) fn values<const N: usize>(
        p: u32,
        kind: u32,
        index: u32,
        keys: [u32; N],
    ) -> [i32; N] {
        let mut result = [-1; N];
        let mut used = -1;
        // SAFETY: counts match the two fixed-size arrays.
        unsafe {
            resource_iv(
                p,
                kind,
                index,
                N as i32,
                keys.as_ptr(),
                N as i32,
                &mut used,
                result.as_mut_ptr(),
            )
        };
        assert_eq!(used, N as i32);
        result
    }
    #[test]
    fn sparse_fragment_locations_have_dense_resource_indices() {
        bound(|| {
            let p = program(&[
                (
                    ShaderKind::Graphics(Stage::Vertex),
                    "#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
                ),
                (
                    ShaderKind::Graphics(Stage::Fragment),
                    "#version 300 es
                    precision highp float;
                    layout(location=7) out vec4 last;
                    layout(location=4) out vec4 inactive;
                    layout(location=2) out vec4 first;
                    void main(){last=vec4(0.75);first=vec4(0.5);}",
                ),
            ]);
            // SAFETY: terminated names and one writable scalar for each query.
            unsafe {
                let mut n = -1;
                interface_iv(p, OUTPUT, 0x92f5, &mut n);
                assert_eq!(n, 2);
                interface_iv(p, OUTPUT, 0x92f6, &mut n);
                assert_eq!(n, 6);
                for (i, (name, slot)) in [(c"first", 2), (c"last", 7)].into_iter().enumerate() {
                    assert_eq!(resource_index(p, OUTPUT, name.as_ptr()), i as u32);
                    assert_eq!(resource_location(p, OUTPUT, name.as_ptr()), slot);
                    assert_eq!(
                        values(
                            p,
                            OUTPUT,
                            i as u32,
                            [0x930e, 0x92fa, 0x92fb, 0x9306, 0x930a]
                        ),
                        [slot, 0x8b52, 1, 0, 1]
                    );
                    let mut out = [0u8; 8];
                    resource_name(p, OUTPUT, i as u32, 8, &mut n, out.as_mut_ptr().cast());
                    assert_eq!(&out[..n as usize], name.to_bytes());
                }
                assert_eq!(resource_index(p, OUTPUT, c"inactive".as_ptr()), u32::MAX);
                assert_eq!(resource_location(p, OUTPUT, c"inactive".as_ptr()), -1);
            }
        })
    }

    #[test]
    fn vector_storage_reports_vec4_stride_and_minimum_binding_size() {
        bound(|| {
            let shader = "#version 310 es
            layout(local_size_x=2,local_size_y=4) in;
            layout(binding=5,std430) buffer Out { vec4 values[]; } dst;
            uniform vec4 inputColor;
            void main(){ dst.values[gl_GlobalInvocationID.x]=inputColor; }";
            let p = program(&[(ShaderKind::Compute, shader)]);
            assert_eq!(
                values(p, MEMBER, 0, [0x92fa, 0x92fc, 0x92fe, 0x930b]),
                [0x8b52, 0, 16, 1]
            );
            assert_eq!(
                values(p, BLOCK, 0, [0x9302, 0x9303, 0x9304, 0x930b]),
                [5, 16, 1, 1]
            );
            assert_eq!(
                values(p, UNIFORM, 0, [0x92fa, 0x930e, 0x930b]),
                [0x8b52, 0, 1]
            );
        });
    }

    #[test]
    fn atomic_counters_are_uniforms_in_buffers_of_their_own() {
        bound(|| {
            let shader = "#version 310 es
                layout(local_size_x = 1) in;
                uniform uint step;
                layout(std140, binding = 2) uniform Block { uint inside; };
                layout(std430, binding = 0) buffer Out { uint result; };
                layout(binding = 5, offset = 4) uniform atomic_uint list[3], single;
                layout(binding = 1) uniform atomic_uint other;
                void main() {
                    result = atomicCounterIncrement(list[step]) + atomicCounter(single) + inside
                        + atomicCounterDecrement(other);
                }";
            let p = program(&[(ShaderKind::Compute, shader)]);
            // Type, elements, offset, block, bytes between elements, buffer.
            let keys = [
                0x92fa, 0x92fb, 0x92fc, 0x92fd, 0x92fe, 0x9301, 0x930b, 0x930e,
            ];
            let find = |name: &CStr| {
                // SAFETY: a terminated name.
                let index = unsafe { resource_index(p, UNIFORM, name.as_ptr()) };
                (index, values(p, UNIFORM, index, keys))
            };
            let (first, list) = find(c"list");
            assert_eq!(list, [0x92db, 3, 4, -1, 4, 1, 1, -1]);
            assert_eq!(find(c"list[0]").0, first);
            let (single, properties) = find(c"single");
            assert_eq!(properties, [0x92db, 1, 16, -1, 0, 1, 1, -1]);
            let (other, properties) = find(c"other");
            assert_eq!(properties, [0x92db, 1, 0, -1, 0, 0, 1, -1]);
            assert_eq!(find(c"step").1[5], -1);
            assert_eq!(find(c"inside").1[..5], [0x1405, 1, 0, 0, 0]);

            // SAFETY: one writable integer for each query, or room for all.
            unsafe {
                let mut n = -1;
                for (kind, key, expected) in [
                    (ATOMIC, 0x92f5, 2),
                    (ATOMIC, 0x92f7, 2),
                    (BLOCK, 0x92f5, 1),
                    (UNIFORM, 0x92f5, 5),
                ] {
                    interface_iv(p, kind, key, &mut n);
                    assert_eq!(n, expected, "{kind:#x} {key:#x}");
                }
                let buffer = [0x9302, 0x9303, 0x9304, 0x930b];
                assert_eq!(values(p, ATOMIC, 0, buffer), [1, 4, 1, 1]);
                assert_eq!(values(p, ATOMIC, 1, buffer), [5, 20, 2, 1]);
                let active = 0x9305;
                let mut found = [-1; 3];
                resource_iv(p, ATOMIC, 1, 1, &active, 3, &mut n, found.as_mut_ptr());
                assert_eq!((n, found), (2, [first as i32, single as i32, -1]));
                resource_iv(p, ATOMIC, 0, 1, &active, 3, &mut n, found.as_mut_ptr());
                assert_eq!((n, found[0]), (1, other as i32));
            }
        })
    }

    #[test]
    fn signed_atomic_resources_report_storage_and_image_types_separately() {
        bound(|| {
            let template = "#version 320 es
                layout(local_size_x=7)in;
                layout(std430,binding=2) buffer Results{int old[];} dst;
                layout(binding=3,location=61,r32i)uniform highp iimage2D img;
                layout(location=4)uniform int step;
                void main(){dst.old[gl_GlobalInvocationID.x]=imageAtomicMin(img,ivec2(2,1),step);}";
            for signed in [true, false] {
                let source = if signed {
                    template.to_string()
                } else {
                    template
                        .replace("int old", "uint old")
                        .replace("int step", "uint step")
                        .replace("r32i", "r32ui")
                        .replace("iimage2D", "uimage2D")
                };
                let p = program(&[(ShaderKind::Compute, &source)]);
                let ty = if signed { 0x1404 } else { 0x1405 };
                // SAFETY: all uniform and block names are terminated.
                unsafe {
                    let image = resource_index(p, UNIFORM, c"img".as_ptr());
                    let step = resource_index(p, UNIFORM, c"step".as_ptr());
                    assert!(image < 2 && step < 2 && image != step);
                    assert_eq!(
                        values(p, UNIFORM, image, [0x92fa, 0x930e, 0x930b]),
                        [if signed { 0x9058 } else { 0x9063 }, 61, 1]
                    );
                    assert_eq!(
                        values(p, UNIFORM, step, [0x92fa, 0x930e, 0x930b]),
                        [ty, 4, 1]
                    );
                    assert_eq!(resource_index(p, MEMBER, c"Results.old[0]".as_ptr()), 0);
                    assert_eq!(
                        values(p, MEMBER, 0, [0x92fa, 0x92fc, 0x92fe, 0x930b]),
                        [ty, 0, 4, 1]
                    );
                    assert_eq!(
                        values(p, BLOCK, 0, [0x9302, 0x9303, 0x9304, 0x930b]),
                        [2, 4, 1, 1]
                    );
                }
            }
        })
    }
    #[test]
    fn block_instance_and_dense_uniform_indices() {
        bound(|| {
            let p = program(&[(
                ShaderKind::Compute,
                include_str!("../../../compiler/tests/shaders/indexed-es.comp"),
            )]);
            // SAFETY: all names are C strings. Output buffers remain live and
            // have at least the specified number of words or bytes.
            unsafe {
                let mut size = -1;
                interface_iv(p, BLOCK, 0x92f7, &mut size);
                assert_eq!(size, 1);
                interface_iv(p, UNIFORM, 0x92f5, &mut size);
                assert_eq!(size, 2);
                interface_iv(p, MEMBER, 0x92f6, &mut size);
                assert_eq!(size, c"Output.value[0]".to_bytes_with_nul().len() as i32);
                let idx = resource_index(p, UNIFORM, c"bias".as_ptr());
                assert!(idx < 2);
                assert_eq!(resource_location(p, UNIFORM, c"bias".as_ptr()), 4);
                assert_eq!(
                    values(p, UNIFORM, idx, [0x92fa, 0x930e, 0x92fd, 0x9306, 0x930b]),
                    [0x1405, 4, -1, 0, 1]
                );
                assert_eq!(resource_index(p, BLOCK, c"Output".as_ptr()), 0);
                assert_eq!(
                    values(p, BLOCK, 0, [0x9302, 0x9303, 0x9304, 0x9305, 0x930b]),
                    [2, 4, 1, 0, 1]
                );
                assert_eq!(resource_index(p, MEMBER, c"dst.value".as_ptr()), u32::MAX);
                assert_eq!(resource_index(p, MEMBER, c"Output.value[0]".as_ptr()), 0);
                assert_eq!(resource_index(p, MEMBER, c"Output.value".as_ptr()), 0);
                assert_eq!(
                    values(
                        p,
                        MEMBER,
                        0,
                        [
                            0x92fa, 0x92fb, 0x92fc, 0x92fd, 0x92fe, 0x930b, 0x930c, 0x930d
                        ]
                    ),
                    [0x1405, 0, 0, 0, 4, 1, 1, 0]
                );
                let mut name = [33u8; 6];
                resource_name(p, MEMBER, 0, 5, &mut size, name.as_mut_ptr().cast());
                assert_eq!((size, name), (4, *b"Outp\0!"));
            }
        })
    }
    #[test]
    fn short_output_and_invalid_property_leave_sentinels() {
        bound(|| {
            let p = program(&[(
                ShaderKind::Compute,
                include_str!("../../../compiler/tests/shaders/indexed-fma-es.comp"),
            )]);
            // SAFETY: all queries fit their arrays. The two-word caller
            // deliberately only authorizes writing its first slot.
            unsafe {
                let mut out = [71; 2];
                let mut len = -1;
                assert_eq!(resource_index(p, MEMBER, c"pixels".as_ptr()), 0);
                resource_iv(
                    p,
                    MEMBER,
                    0,
                    2,
                    [0x92fa, 0x930e].as_ptr(),
                    1,
                    &mut len,
                    out.as_mut_ptr(),
                );
                assert_eq!((len, out), (-1, [71, 71]));
                let api = &*crate::gl::table();
                let get_error = std::mem::transmute::<*const c_void, extern "C" fn() -> u32>((api
                    .get_proc)(
                    c"glGetError".as_ptr(),
                ));
                assert_eq!(get_error(), INVALID_OPERATION);
                resource_iv(
                    p,
                    MEMBER,
                    0,
                    2,
                    [0x92fa, 0x92fb].as_ptr(),
                    1,
                    &mut len,
                    out.as_mut_ptr(),
                );
                assert_eq!((len, out), (1, [0x1406, 71]));
                resource_name(p, BLOCK, 1, 0, &mut len, std::ptr::null_mut());
                assert_eq!(get_error(), INVALID_VALUE);
                assert_eq!(resource_location(p, BLOCK, c"Results".as_ptr()), -1);
                assert_eq!(get_error(), INVALID_ENUM);
                assert_eq!(get_error(), 0);
            }
        })
    }
    #[test]
    fn graphics_resources_report_resolved_slots_and_stage_use() {
        bound(|| {
            let p = program(&[
                (
                    ShaderKind::Graphics(Stage::Vertex),
                    "#version 300 es\nin vec2 pos; void main(){gl_Position=vec4(pos,0.0,1.0);}",
                ),
                (
                    ShaderKind::Graphics(Stage::Fragment),
                    "#version 300 es\nprecision highp float; uniform vec4 gain; layout(location=0) out vec4 color; void main(){color=gain;}",
                ),
            ]);
            assert_eq!(values(p, INPUT, 0, [0x930e, 0x9306, 0x930a]), [4, 1, 0]);
            assert_eq!(values(p, OUTPUT, 0, [0x930e, 0x9306, 0x930a]), [0, 0, 1]);
            assert_eq!(values(p, UNIFORM, 0, [0x9306, 0x930a, 0x930b]), [0, 1, 0]);
        })
    }

    #[test]
    fn geometry_counter_uses_the_anonymous_member_name_and_actual_stage() {
        bound(|| {
            const VS: &str =
                "#version 320 es\nlayout(location=0) in vec4 p;void main(){gl_Position=p;}";
            const FS: &str = "#version 320 es\nprecision highp float;in vec4 shade;out vec4 result;void main(){result=shade;}";
            const GS: &str = "#version 320 es
                layout(points) in; layout(points,max_vertices=1) out;
                layout(binding=0,std430) buffer Measurements { highp uint visits; };
                out vec4 shade;
                void main(){
                    atomicAdd(visits,1u);
                    gl_Position=gl_in[0].gl_Position;
                    shade=vec4(1.0);
                    EmitVertex();
                }";
            let linked = |gs: &str| {
                program(&[
                    (ShaderKind::Graphics(Stage::Vertex), VS),
                    (ShaderKind::Geometry, gs),
                    (ShaderKind::Graphics(Stage::Fragment), FS),
                ])
            };
            let p = linked(GS);
            let plain = linked(
                &GS.replace(
                    "layout(binding=0,std430) buffer Measurements { highp uint visits; };",
                    "",
                )
                .replace("atomicAdd(visits,1u);", ""),
            );
            // SAFETY: property outputs are live scalar words and the name
            // query has room for the complete string including its NUL.
            unsafe {
                for (kind, name) in [(BLOCK, c"Measurements"), (MEMBER, c"visits")] {
                    let mut n = -1;
                    interface_iv(p, kind, 0x92f5, &mut n);
                    assert_eq!(n, 1);
                    interface_iv(p, kind, 0x92f6, &mut n);
                    assert_eq!(n, name.to_bytes_with_nul().len() as i32);
                    assert_eq!(resource_index(p, kind, name.as_ptr()), 0);
                    let mut buf = [0u8; 32];
                    resource_name(
                        p,
                        kind,
                        0,
                        buf.len() as i32,
                        &mut n,
                        buf.as_mut_ptr().cast(),
                    );
                    assert_eq!(n, name.to_bytes().len() as i32);
                    assert_eq!(CStr::from_bytes_until_nul(&buf).unwrap(), name);
                    assert_eq!(
                        values(p, kind, 0, [0x9306, 0x9307, 0x9308, 0x9309, 0x930a, 0x930b]),
                        [0, 0, 0, 1, 0, 0]
                    );
                    interface_iv(plain, kind, 0x92f5, &mut n);
                    assert_eq!(n, 0);
                    assert_eq!(resource_index(plain, kind, name.as_ptr()), u32::MAX);
                }
                let mut n = -1;
                interface_iv(p, BLOCK, 0x92f7, &mut n);
                assert_eq!(n, 1);
                interface_iv(plain, BLOCK, 0x92f7, &mut n);
                assert_eq!(n, 0);
                for kind in [UNIFORM, ATOMIC] {
                    interface_iv(p, kind, 0x92f5, &mut n);
                    assert_eq!(n, 0);
                }
                assert_eq!(
                    resource_index(p, MEMBER, c"Measurements.visits".as_ptr()),
                    u32::MAX
                );
            }
            assert_eq!(
                values(p, BLOCK, 0, [0x9302, 0x9303, 0x9304, 0x9305]),
                [0, 4, 1, 0]
            );
            assert_eq!(
                values(
                    p,
                    MEMBER,
                    0,
                    [
                        0x92fa, 0x92fb, 0x92fc, 0x92fd, 0x92fe, 0x92ff, 0x9300, 0x930c, 0x930d
                    ]
                ),
                [0x1405, 1, 0, 0, 0, 0, 0, 1, 0]
            );
            assert_eq!(values(p, INPUT, 0, [0x9306, 0x9309]), [1, 0]);
            assert_eq!(values(p, OUTPUT, 0, [0x9309, 0x930a]), [0, 1]);
        })
    }
}
