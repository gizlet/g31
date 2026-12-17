//! Link only the blend programs reached by the recorded draws. Each
//! descriptor gets its own continuation, even when several callers share
//! the same immutable blend code.
use super::*;
use g31_bifrost::{
    blend::{BlendLink, Links},
    isa::{PREFETCH_PADDING, blend},
    raster::ColorState,
};
use std::collections::{HashMap, HashSet};

pub(in crate::triangle) const LIMIT: usize = 8 << 20;
// Worst-case load/clear preamble: eight copy and eight clear shaders,
// plus the packed Z/S restore. Test the size bound against generated code.
const AUXILIARY: usize = 17 * 4096;
const CLAUSE: usize = 16;
const _: () = assert!(PREFETCH_PADDING == 112);

#[cfg(test)]
#[test]
fn auxiliary_allowance_covers_all_eight_copies_clears_and_depth_restore() {
    use g31_compiler::graphics::{clear_target, copy_target, depth_restore};
    let mut total = depth_restore().unwrap().code().len();
    for slot in 0..8 {
        total += clear_target(slot).unwrap().code().len() + copy_target(slot).unwrap().code().len();
    }
    assert!(total <= AUXILIARY);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    slot: u8,
    color: ColorState,
    multisample: bool,
    alpha_one: bool,
}
impl Key {
    fn new(slot: usize, color: ColorState, state: &RasterState, mode: SampleMode) -> Self {
        let multisample = mode != SampleMode::Single && state.multisample;
        Self {
            slot: slot as u8,
            color,
            multisample,
            alpha_one: multisample && state.alpha_to_one,
        }
    }
    fn compile(self) -> io::Result<Vec<u8>> {
        let bytes = blend::compile(self.slot, self.color, self.alpha_one, self.multisample)
            .map_err(io::Error::other)?;
        if bytes.len() > blend::MAX_BYTES
            || bytes.len() < PREFETCH_PADDING + CLAUSE
            || !bytes.len().is_multiple_of(CLAUSE)
            || bytes[bytes.len() - PREFETCH_PADDING..]
                .iter()
                .any(|&b| b != 0)
        {
            return Err(invalid("invalid blend shader size or prefetch tail"));
        }
        Ok(bytes)
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::triangle) struct Binary {
    pub offset: u32,
    pub bytes: u32,
}
pub(in crate::triangle) type Calls = [Option<Binary>; 8];

#[derive(Default)]
pub(super) struct Library {
    kernels: HashMap<Key, Binary>,
}
impl Library {
    pub(super) fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }
}

pub(in crate::triangle) fn single(state: &RasterState) -> [Option<ColorState>; 8] {
    let mut out = [None; 8];
    out[0] = Some(ColorState {
        blend: state.blend,
        mask: state.color_mask,
    });
    out
}

pub(in crate::triangle) fn indexed(
    program: &Program,
    active: u8,
    masks: [u8; 8],
    blend: &[crate::BlendMode; 8],
) -> [Option<ColorState>; 8] {
    let writes = active & program.output_mask();
    std::array::from_fn(|i| {
        (writes & (1 << i) != 0).then_some(ColorState {
            blend: blend[i],
            mask: masks[i],
        })
    })
}

pub(in crate::triangle) fn validate(
    program: &Program,
    colors: &[Option<ColorState>; 8],
    active: u8,
) -> io::Result<()> {
    let mut worst = program.code().len();
    for (slot, entry) in colors.iter().enumerate() {
        let Some(color) = *entry else {
            continue;
        };
        if color.mask > 15 {
            return Err(invalid("invalid blend write mask"));
        }
        if !color.needs_shader() {
            continue;
        }
        worst = worst
            .checked_add(blend::MAX_BYTES)
            .ok_or(invalid("shader size overflow"))?;
        if let crate::BlendMode::Arithmetic(a) = color.blend {
            a.validate()
                .map_err(|_| invalid("invalid blend constant"))?;
        }
        // ES 3.2 §15.1.5.3: only draw buffer zero can receive an
        // advanced blend. A linked shader may still declare other outputs.
        if let crate::BlendMode::Advanced(mode) = color.blend
            && (slot != 0 || active != 1 || !program.supports_blend(mode))
        {
            return Err(invalid(
                "advanced blending requires one active target and a matching shader qualifier",
            ));
        }
        if color.blend.uses_src1() && (slot != 0 || active & !1 != 0 || !program.dual_source()) {
            return Err(invalid(
                "secondary blend input requires one dual-source output at slot zero",
            ));
        }
        if program.output_mask() & (1 << slot) == 0 {
            return Err(invalid("missing fragment output for blend shader"));
        }
        let offset = program.blend_return(slot);
        let later = u16::from(program.output_mask()) >> (slot + 1);
        if (later == 0) != (offset == 0)
            || offset != 0
                && (!offset.is_multiple_of(CLAUSE)
                    || offset <= program.fragment_entry()
                    || offset
                        .checked_add(CLAUSE + PREFETCH_PADDING)
                        .is_none_or(|n| n > program.code().len()))
        {
            return Err(invalid("blend continuation outside fragment instructions"));
        }
    }
    if worst > LIMIT - AUXILIARY {
        return Err(invalid("one draw exceeds the executable BO limit"));
    }
    Ok(())
}

// This budget is discarded when a draw does not fit. Never split within
// one application's vertex/fragment/BLEND call sequence.
#[derive(Default)]
pub(in crate::triangle) struct CodeBudget {
    shaders: HashSet<*const Program>,
    blends: HashSet<Key>,
    bytes: usize,
}
impl CodeBudget {
    pub fn admit(
        &mut self,
        draw: &RasterDraw<'_>,
        colors: [Option<ColorState>; 8],
        mode: SampleMode,
    ) -> io::Result<bool> {
        self.shaders
            .try_reserve(1)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        if self.shaders.insert(std::ptr::from_ref(draw.draw.program)) {
            self.bytes += draw.draw.program.code().len();
        }
        for (slot, entry) in colors.into_iter().enumerate() {
            let Some(color) = entry.filter(|c| c.needs_shader()) else {
                continue;
            };
            self.blends
                .try_reserve(1)
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            if self.blends.insert(Key::new(slot, color, &draw.state, mode)) {
                self.bytes += blend::MAX_BYTES;
            }
        }
        Ok(self.bytes <= LIMIT - AUXILIARY)
    }
}

impl Plan<'_> {
    fn colors(&self, index: usize) -> io::Result<[Option<ColorState>; 8]> {
        match self.mrt {
            None => Ok(single(&self.states[index])),
            Some(mrt) => mrt
                .routes
                .get(index)
                .copied()
                .ok_or(invalid("missing MRT routes")),
        }
    }

    pub(super) fn link_blends(&mut self) -> io::Result<()> {
        for (i, item) in self.draws.iter().enumerate() {
            let colors = self.colors(i)?;
            let active = colors.iter().enumerate().fold(0, |bits, (slot, color)| {
                bits | (u8::from(color.is_some_and(|c| c.mask != 0)) << slot)
            });
            validate(item.program, &colors, active)?;
            for (slot, entry) in colors.into_iter().enumerate() {
                let Some(color) = entry.filter(|c| c.needs_shader()) else {
                    continue;
                };
                let key = Key::new(slot, color, &self.states[i], self.mode);
                if self.blends.kernels.contains_key(&key) {
                    continue;
                }
                let bytes = key.compile()?;
                let start = self.code.len();
                if !start.is_multiple_of(CLAUSE) || start + bytes.len() > LIMIT {
                    return Err(invalid("blend programs exceed the executable BO limit"));
                }
                self.code
                    .try_reserve(bytes.len())
                    .map_err(io::Error::other)?;
                self.blends
                    .kernels
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                self.code.extend_from_slice(&bytes);
                self.blends.kernels.insert(
                    key,
                    Binary {
                        offset: start as u32,
                        bytes: bytes.len() as u32,
                    },
                );
            }
        }
        Ok(())
    }

    pub(super) fn links(&self, index: usize, base: u64) -> io::Result<(Links, Calls)> {
        let program = self.draws[index].program;
        let colors = self.colors(index)?;
        let mut links = [None; 8];
        let mut calls = [None; 8];
        let pointer = |offset: u64| base.checked_add(offset).ok_or(invalid("blend PC overflow"));
        for (slot, entry) in colors.into_iter().enumerate() {
            let Some(color) = entry.filter(|c| c.needs_shader()) else {
                continue;
            };
            let key = Key::new(slot, color, &self.states[index], self.mode);
            let binary = *self
                .blends
                .kernels
                .get(&key)
                .ok_or(invalid("missing linked blend shader"))?;
            let next = program.blend_return(slot);
            let return_pc = if next == 0 {
                0
            } else {
                let off = self.offsets[index]
                    .checked_add(next as u64)
                    .ok_or(invalid("blend return overflow"))?;
                pointer(off)?
            };
            links[slot] = Some(BlendLink {
                pc: pointer(binary.offset.into())?,
                return_pc,
            });
            calls[slot] = Some(binary);
        }
        Ok((links, calls))
    }

    /// Verify the exact image which will be uploaded, not only its base
    /// pointer. Re-encode each unique key once for this check, including
    /// embedded constants and all trailing prefetch bytes.
    pub(super) fn verify_code(&self, bo: Mapping) -> io::Result<()> {
        bo.executable(0, self.code.len() as u64)
            .map_err(io::Error::other)?;
        let mut end = 0;
        for (draw, &offset) in self.draws.iter().zip(&self.offsets) {
            let bytes = draw.program.code();
            let start = usize::try_from(offset).map_err(io::Error::other)?;
            let stop = start
                .checked_add(bytes.len())
                .ok_or(invalid("program end overflow"))?;
            if start > end
                || !start.is_multiple_of(CLAUSE)
                || self.code.get(start..stop) != Some(bytes)
            {
                return Err(invalid("invalid uploaded program"));
            }
            end = end.max(stop);
        }
        let mut kernels = Vec::new();
        kernels
            .try_reserve_exact(self.blends.kernels.len())
            .map_err(io::Error::other)?;
        kernels.extend(self.blends.kernels.iter());
        kernels.sort_unstable_by_key(|(_, program)| program.offset);
        for (key, binary) in kernels {
            let bytes = key.compile()?;
            if end != binary.offset as usize
                || bytes.len() != binary.bytes as usize
                || self.code.get(end..end + bytes.len()) != Some(bytes.as_slice())
            {
                return Err(invalid("invalid blend instructions or suballocation"));
            }
            end += bytes.len();
        }
        if end != self.code.len() {
            return Err(invalid("unaccounted executable bytes"));
        }
        Ok(())
    }
}
