//! A texture and a generic buffer can both be bound to TEXTURE_BUFFER.
//! The former keeps a reference to its explicitly attached store. Changes
//! to the latter only affect buffer operations.
use super::*;
use crate::gl::vertex::TextureStore;

pub(super) const TARGET: u32 = 0x8c2a;
pub(in crate::gl) const TEXELS: usize = 65_536;
pub(super) const ALIGNMENT: usize = 64;
const FLOAT: u32 = 0x1406;
const INT: u32 = 0x1404;
const UINT: u32 = 0x1405;
const UNORM: u32 = 0x8c17;

#[derive(Clone, Copy)]
struct Format {
    token: u32,
    components: u32,
    bits: u32,
    kind: u32,
}
impl Format {
    // Desktop 3.1/3.3 table 3.15 and ES 3.2 table 8.18.
    fn new(client: Client, token: u32) -> Result<Self> {
        let (components, bits, kind) = match token {
            R8 => (1, 8, UNORM),
            RG8 => (2, 8, UNORM),
            RGBA8 => (4, 8, UNORM),
            0x822a if client == Client::Desktop => (1, 16, UNORM),
            0x822c if client == Client::Desktop => (2, 16, UNORM),
            0x805b if client == Client::Desktop => (4, 16, UNORM),
            0x822d => (1, 16, FLOAT),
            0x822e => (1, 32, FLOAT),
            0x822f => (2, 16, FLOAT),
            0x8230 => (2, 32, FLOAT),
            0x881a => (4, 16, FLOAT),
            0x8814 => (4, 32, FLOAT),
            0x8231..=0x823c => {
                // R then RG, each has 8/16/32-bit signed/unsigned pairs.
                let k = token - 0x8231;
                (
                    1 + k / 6,
                    8 << ((k % 6) / 2),
                    if k.is_multiple_of(2) { INT } else { UINT },
                )
            }
            0x8d8e => (4, 8, INT),
            0x8d88 => (4, 16, INT),
            0x8d82 => (4, 32, INT),
            0x8d7c => (4, 8, UINT),
            0x8d76 => (4, 16, UINT),
            0x8d70 => (4, 32, UINT),
            0x8815 if client == Client::Es => (3, 32, FLOAT),
            0x8d83 if client == Client::Es => (3, 32, INT),
            0x8d71 if client == Client::Es => (3, 32, UINT),
            _ => return Err(INVALID_ENUM),
        };
        Ok(Self {
            token,
            components,
            bits,
            kind,
        })
    }
    fn stride(self) -> usize {
        (self.components * self.bits / 8) as usize
    }
}

#[derive(Clone)]
struct View {
    store: TextureStore,
    // A whole-buffer binding follows BufferData. A range preserves the
    // supplied bytes independently of subsequent replacements.
    range: Option<(usize, usize)>,
}

#[derive(Clone, Default)]
pub(super) struct State {
    format: Option<Format>,
    view: Option<View>,
}
/// A buffer, and the part of it that has the texels if it is not the whole one.
pub(in crate::gl) type Part = (TextureStore, Option<std::ops::Range<usize>>);
impl State {
    /// Where the texels are. None if they have another size.
    pub(super) fn part(&self, texel: usize) -> Option<Part> {
        self.format.filter(|format| format.stride() == texel)?;
        let View { store, range } = self.view.as_ref()?;
        let range = range.map(|(at, size)| at..at + size);
        Some((store.clone(), range))
    }
}
impl Units {
    fn buffer(&self, index: usize) -> &Slot {
        self.buffers[index].as_ref().unwrap_or_else(|| {
            self.default_buffer.get_or_init(|| {
                Arc::new(Mutex::new(Texture {
                    buffer: Some(State::default()),
                    ..Default::default()
                }))
            })
        })
    }
}

fn define(
    c: &Binding,
    target: u32,
    internal: u32,
    name: u32,
    range: Option<(isize, isize)>,
) -> Result<()> {
    if c.legacy.in_begin() || range.is_some() && c.client != Client::Es {
        return Err(INVALID_OPERATION);
    }
    if target != TARGET {
        return Err(INVALID_ENUM);
    }
    let format = Format::new(c.client, internal)?;
    let view = if name == 0 {
        None
    } else {
        // Generated names without a first BindBuffer are still reservations.
        let store = lock(&c.objects).buffers.texture_store(name)?;
        let range = if let Some((offset, size)) = range {
            let offset = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
            let size = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
            if size == 0
                || !offset.is_multiple_of(ALIGNMENT)
                || offset
                    .checked_add(size)
                    .is_none_or(|end| end > store.info().1)
            {
                return Err(INVALID_VALUE);
            }
            Some((offset, size))
        } else {
            None
        };
        Some(View { store, range })
    };
    *lock(c.textures.buffer(c.textures.active))
        .buffer
        .as_mut()
        .ok_or(INVALID_OPERATION)? = State {
        format: Some(format),
        view,
    };
    Ok(())
}

pub(super) extern "C" fn attach(target: u32, internal: u32, name: u32) {
    current(|c| define(c, target, internal, name, None))
}
pub(super) extern "C" fn range(target: u32, internal: u32, name: u32, offset: isize, size: isize) {
    current(|c| define(c, target, internal, name, Some((offset, size))))
}
pub(super) fn level(c: &Binding, level: i32, key: u32) -> Result<i32> {
    if level != 0 {
        return Err(INVALID_VALUE);
    }
    let state = lock(c.textures.buffer(c.textures.active))
        .buffer
        .clone()
        .ok_or(INVALID_OPERATION)?;
    let (name, offset, size) = if let Some(v) = &state.view {
        let (name, capacity) = v.store.info();
        // These are attachment queries. Recording checks the live
        // store extent again before reading any range after BufferData.
        let (offset, size) = v.range.unwrap_or((0, capacity));
        (name, offset, size)
    } else {
        (0, 0, 0)
    };
    let initial = if c.compatibility { 0x8040 } else { R8 };
    // Detach retains the last internal format but removes all channels.
    // A live buffer of zero bytes still describes its full component types.
    let format = state.format.filter(|_| state.view.is_some());
    Ok(match key {
        0x8c2d => name as i32,
        0x919d if c.client == Client::Es => offset as i32,
        0x919e if c.client == Client::Es => size as i32,
        0x1000 => format.map_or(0, |v| (size / v.stride()).min(TEXELS)) as i32,
        0x1001 | 0x8071 => i32::from(name != 0),
        0x1003 => state.format.map_or(initial, |v| v.token) as i32,
        0x805c..=0x805f => format
            .filter(|v| key - 0x805c < v.components)
            .map_or(0, |v| v.bits as i32),
        0x8c10..=0x8c13 => format
            .filter(|v| key - 0x8c10 < v.components)
            .map_or(0, |v| v.kind as i32),
        0x86a1 | 0x884a | 0x88f1 | 0x8c16 | 0x8c3f | 0x9106 => 0,
        0x8c14 | 0x8c15 | 0x8060 | 0x8061 | 0x1005 if c.compatibility => 0,
        0x9107 => 1,
        0x86a0 if c.client == Client::Desktop => return Err(INVALID_OPERATION),
        _ => return Err(INVALID_ENUM),
    })
}

mod capture;
#[cfg(test)]
mod tests;
pub(in crate::gl) use capture::{TexelCache, capture_texels, texel_extent};
