//! Active uniform enumeration shared by desktop GL and GLES. A resource
//! index addresses a linked variable, never a scalar slot in a draw.
use super::*;
use std::{borrow::Cow, ops::Range};

#[cfg(test)]
mod tests;

pub(super) fn referenced(link: &Link, stage: Stage, index: usize) -> Result<bool> {
    let program = link.binary()?;
    let Some(member) = link.member(index) else {
        return Ok(program.uses_uniform(stage, index));
    };
    let local = index - link.member_base();
    let interface = program.blocks();
    // Instances of a block array share one set of reflected members.
    // Padding contains no live word. The next member bounds this member
    // even for a strided matrix, nested record or array.
    let first = &interface.blocks[member.block];
    if program.is_general() {
        // These programs know no more than which blocks a stage uses.
        let mut same = interface
            .blocks
            .iter()
            .filter(|b| b.members == first.members);
        return Ok(same.any(|block| match stage {
            Stage::Fragment => block.fragment,
            _ => block.vertex,
        }));
    }
    let end = if local + 1 < first.members.end {
        interface.uniforms[local + 1].offset
    } else {
        first.size
    };
    Ok(interface.slots(stage).iter().any(|&i| {
        let w = interface.words[i];
        interface.blocks[w.block].members.contains(&local)
            && (member.offset..end).contains(&w.offset)
    }))
}

fn with_link<T: Default>(program: u32, f: impl FnOnce(&Link, &Binding) -> Result<T>) -> T {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let objects = lock(&c.objects);
        f(objects.program(program)?, c)
    })
}

pub(super) fn indices(link: &Link, index: usize) -> Result<Range<usize>> {
    let members = &link.blocks().get(index).ok_or(INVALID_VALUE)?.members;
    let first = interface::first_member(link);
    Ok(first + members.start..first + members.end)
}

pub(super) fn property(link: &Link, var: &Variable<'_>, pname: u32) -> Result<i32> {
    let member = link.member(var.index);
    if let Some((_, counter)) = interface::counter_at(link, var) {
        return Ok(match pname {
            0x8a37 => var.ty as i32,
            0x8a38 => counter.array.unwrap_or(1) as i32,
            0x8a39 => var.name.len() as i32 + 1,
            0x8a3a => -1,
            0x8a3b => counter.offset as i32,
            0x8a3c => counter.array.map_or(0, |_| 4),
            0x8a3d | 0x8a3e => 0,
            _ => return Err(INVALID_ENUM),
        });
    }
    Ok(match pname {
        0x8a37 => var.ty as i32,
        0x8a38 => match member {
            Some(m) => m.array_size as i32,
            None => interface::array_size(link, var),
        },
        0x8a39 => var.name.len() as i32 + 1,
        0x8a3a => member.map_or(-1, |m| m.block as i32),
        0x8a3b => member.map_or(-1, |m| m.offset as i32),
        0x8a3c => member.map_or(-1, |m| m.array_stride as i32),
        0x8a3d => member.map_or(-1, |m| m.matrix_stride as i32),
        0x8a3e => i32::from(member.is_some_and(|m| m.row_major)),
        _ => return Err(INVALID_ENUM),
    })
}

unsafe extern "C" fn get_indices(p: u32, count: i32, names: *const *const c_char, out: *mut u32) {
    with_link(p, |link, _| {
        if count < 0 || count > 0 && (names.is_null() || out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let list = Interface::new(link, UNIFORM)?;
        let mut results = Vec::new();
        results
            .try_reserve_exact(count as usize)
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..count as usize {
            // SAFETY: GL supplies count name pointers to terminated strings.
            let ptr = unsafe { names.add(i).read_unaligned() };
            if ptr.is_null() {
                return Err(INVALID_VALUE);
            }
            let name = unsafe { CStr::from_ptr(ptr) }.to_bytes();
            results.push(list.find(name)?.map_or(u32::MAX, |(index, _)| index as u32));
        }
        for (i, value) in results.into_iter().enumerate() {
            // SAFETY: disjoint scalar destinations. All inputs were consumed.
            unsafe { out.add(i).write_unaligned(value) }
        }
        Ok(())
    });
}

unsafe extern "C" fn get_values(p: u32, count: i32, indices: *const u32, key: u32, out: *mut i32) {
    with_link(p, |link, _| {
        if count < 0 || count > 0 && (indices.is_null() || out.is_null()) {
            return Err(INVALID_VALUE);
        }
        if !(0x8a37..=0x8a3e).contains(&key) {
            return Err(INVALID_ENUM);
        }
        let mut results = Vec::new();
        results
            .try_reserve_exact(count as usize)
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..count as usize {
            // SAFETY: the caller provides count readable uniform indices.
            let idx = unsafe { indices.add(i).read_unaligned() };
            let var = interface::uniform_at(link, idx)?;
            results.push(property(link, &var, key)?);
        }
        for (i, value) in results.into_iter().enumerate() {
            // SAFETY: one output per validated index.
            unsafe { out.add(i).write_unaligned(value) }
        }
        Ok(())
    })
}

unsafe extern "C" fn get_name<const BLOCK: bool>(
    p: u32,
    index: u32,
    size: i32,
    len: *mut i32,
    name: *mut c_char,
) {
    with_link(p, |link, c| {
        let text = if BLOCK {
            Cow::from(&link.blocks().get(index as usize).ok_or(INVALID_VALUE)?.name)
        } else {
            if c.client == Client::Es {
                return Err(INVALID_OPERATION);
            }
            interface::uniform_at(link, index)?.name
        };
        string_output(&text, size, len, name)
    })
}

unsafe extern "C" fn get_block(p: u32, name: *const c_char) -> u32 {
    with_link(p, |link, _| {
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: GL supplies a NUL-terminated block name.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        Ok(Interface::new(link, UNIFORM_BLOCK)?
            .find(name)?
            .map(|(i, _)| i as u32))
    })
    .unwrap_or(u32::MAX)
}

unsafe extern "C" fn block_values(p: u32, index: u32, key: u32, out: *mut i32) {
    with_link(p, |link, c| {
        let index = index as usize;
        let block = link.blocks().get(index).ok_or(INVALID_VALUE)?;
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let value = match key {
            0x8a3f => link.block_binding(index)? as i32,
            0x8a40 => block.size as i32,
            0x8a41 => block.name.len() as i32 + 1,
            0x8a42 => block.members.len() as i32,
            0x8a43 => {
                for (i, member) in indices(link, index)?.enumerate() {
                    // SAFETY: caller supplies ACTIVE_UNIFORMS entries for this block.
                    unsafe { out.add(i).write_unaligned(member as i32) }
                }
                return Ok(());
            }
            0x8a44 => block.vertex.into(),
            // ES 3.2 table 7.7 exposes vertex and fragment through
            // this command. The other stage flags are resource queries.
            0x8a45 if c.client == Client::Desktop && !c.compatibility => 0,
            0x8a46 => block.fragment.into(),
            _ => return Err(INVALID_ENUM),
        };
        // SAFETY: remaining queries have one scalar output.
        unsafe { out.write_unaligned(value) }
        Ok(())
    })
}

extern "C" fn assign(p: u32, index: u32, binding: u32) {
    with_link(p, |link, c| link.assign(index, binding, c.client))
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGetUniformIndices" => get_indices as _,
        b"glGetActiveUniformsiv" => get_values as _,
        b"glGetActiveUniformName" => get_name::<false> as _,
        b"glGetUniformBlockIndex" => get_block as _,
        b"glGetActiveUniformBlockiv" => block_values as _,
        b"glGetActiveUniformBlockName" => get_name::<true> as _,
        b"glUniformBlockBinding" => assign as _,
        _ => std::ptr::null(),
    }
}
