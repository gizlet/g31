//! Link only the blend programs reached by the recorded draws. Each
//! descriptor gets its own continuation, even when several callers share
//! the same immutable blend code.
use super::*;
use g31_bifrost::{
    blend::{BlendLink, Links},
    isa::{PREFETCH_PADDING, blend},
    raster::{ColorState, TargetFormat},
};
use std::collections::HashMap;

pub(in crate::triangle) const LIMIT: usize = 8 << 20;
// Worst-case load/clear preamble: eight copy and eight clear shaders,
// plus the packed Z/S restore. Test the size bound against generated code.
const AUXILIARY: usize = 17 * 4096;
const CLAUSE: usize = 16;
const _: () = assert!(PREFETCH_PADDING == 112);

#[cfg(test)]
#[test]
fn auxiliary_allowance_covers_all_eight_copies_clears_and_depth_restore() {
    use g31_compiler::graphics::{clear_target, copy_target, depth_only_restore, depth_restore};
    assert!(depth_only_restore().unwrap().code().len() <= depth_restore().unwrap().code().len());
    let mut total = depth_restore().unwrap().code().len();
    for slot in 0..8 {
        total += clear_target(slot).unwrap().code().len() + copy_target(slot).unwrap().code().len();
    }
    assert!(total <= AUXILIARY);
}

#[cfg(test)]
#[test]
fn compile_single_slot0_caches_id_and_bytes() {
    let a = ColorState {
        blend: crate::BlendMode::Logic(g31_bifrost::blend::LogicOp::Xor),
        mask: 0xf,
    };
    let b = ColorState {
        blend: crate::BlendMode::Logic(g31_bifrost::blend::LogicOp::And),
        mask: 0xf,
    };
    let (id1, bytes1) = compile_single_slot0(a, TargetFormat::Rgba8).unwrap();
    let (id2, bytes2) = compile_single_slot0(a, TargetFormat::Rgba8).unwrap();
    let (id3, bytes3) = compile_single_slot0(b, TargetFormat::Rgba8).unwrap();
    assert_eq!(id1, id2);
    assert!(std::sync::Arc::ptr_eq(&bytes1, &bytes2));
    assert_ne!(id1, id3);
    assert_ne!(bytes1.as_ref(), bytes3.as_ref());
    // Evict past the 4-entry TLS ring and confirm global cache still returns the same entry.
    for op in [
        g31_bifrost::blend::LogicOp::Or,
        g31_bifrost::blend::LogicOp::Nor,
        g31_bifrost::blend::LogicOp::Nand,
        g31_bifrost::blend::LogicOp::Equiv,
        g31_bifrost::blend::LogicOp::CopyInverted,
    ] {
        let _ = compile_single_slot0(
            ColorState {
                blend: crate::BlendMode::Logic(op),
                mask: 0xf,
            },
            TargetFormat::Rgba8,
        )
        .unwrap();
    }
    // The tiles of targets with other formats hold other bits.
    let (ten, _) = compile_single_slot0(a, TargetFormat::Rgb10A2).unwrap();
    assert_ne!(ten, id1);
    let (id4, bytes4) = compile_single_slot0(a, TargetFormat::Rgba8).unwrap();
    assert_eq!(id1, id4);
    assert!(std::sync::Arc::ptr_eq(&bytes1, &bytes4));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    slot: u8,
    color: ColorState,
    format: TargetFormat,
    multisample: bool,
    alpha_one: bool,
}
impl Key {
    fn new(
        slot: usize,
        color: ColorState,
        format: TargetFormat,
        state: &RasterState,
        mode: SampleMode,
    ) -> Self {
        let multisample = mode != SampleMode::Single && state.multisample;
        Self {
            slot: slot as u8,
            color,
            format,
            multisample,
            alpha_one: multisample && state.alpha_to_one,
        }
    }
    fn compile_with_id(self) -> io::Result<(u64, std::sync::Arc<[u8]>)> {
        use std::sync::atomic::{AtomicU64, Ordering};
        type CacheEntry = (u64, std::sync::Arc<[u8]>);
        type BlendCache = std::sync::Mutex<HashMap<Key, CacheEntry>>;
        static NEXT_ID: AtomicU64 = AtomicU64::new(1u64 << 62);
        static CACHE: std::sync::OnceLock<BlendCache> = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some(hit) = guard.get(&self)
        {
            return Ok((hit.0, hit.1.clone()));
        }
        let (slot, color, format) = (self.slot, self.color, self.format);
        let bytes = blend::compile(slot, color, format, self.alpha_one, self.multisample)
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
        let arc: std::sync::Arc<[u8]> = bytes.into();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 512 {
                guard.clear();
            }
            let entry = guard.entry(self).or_insert_with(|| (id, arc.clone()));
            return Ok((entry.0, entry.1.clone()));
        }
        Ok((id, arc))
    }
    fn compile(self) -> io::Result<std::sync::Arc<[u8]>> {
        self.compile_with_id().map(|(_, bytes)| bytes)
    }
}

/// The shader that does `color` for a target, and its identity.
pub(super) fn compile(
    slot: usize,
    color: ColorState,
    format: TargetFormat,
    state: &RasterState,
    mode: SampleMode,
) -> io::Result<(u64, std::sync::Arc<[u8]>)> {
    if slot == 0 && mode == SampleMode::Single {
        return compile_single_slot0(color, format);
    }
    Key::new(slot, color, format, state, mode).compile_with_id()
}

pub(super) fn compile_single_slot0(
    color: ColorState,
    format: TargetFormat,
) -> io::Result<(u64, std::sync::Arc<[u8]>)> {
    type TlsSlot = Option<((ColorState, TargetFormat), u64, std::sync::Arc<[u8]>)>;
    std::thread_local! {
        static TLS_CACHE: std::cell::RefCell<([TlsSlot; 4], usize)> =
            const { std::cell::RefCell::new(([None, None, None, None], 0)) };
    }
    if let Ok(Some(hit)) = TLS_CACHE.try_with(|cell| {
        let cache = cell.borrow();
        cache
            .0
            .iter()
            .flatten()
            .find_map(|(c, id, bytes)| (*c == (color, format)).then(|| (*id, bytes.clone())))
    }) {
        return Ok(hit);
    }
    let res = Key {
        slot: 0,
        color,
        format,
        multisample: false,
        alpha_one: false,
    }
    .compile_with_id()?;
    let _ = TLS_CACHE.try_with(|cell| {
        let mut cache = cell.borrow_mut();
        let next = cache.1;
        cache.0[next] = Some(((color, format), res.0, res.1.clone()));
        cache.1 = (next + 1) & 3;
    });
    Ok(res)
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
            .ok_or_else(|| invalid("shader size overflow"))?;
        if let crate::BlendMode::Arithmetic(a) = color.blend {
            // Its range depends on the target. The compiler knows that one.
            a.validate(true)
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
pub(in crate::triangle) struct CodeBudget {
    shaders_inline: [*const Program; 16],
    shaders_len: usize,
    shaders_extra: Vec<*const Program>,
    blends: Vec<Key>,
    bytes: usize,
}
impl Default for CodeBudget {
    fn default() -> Self {
        Self {
            shaders_inline: [std::ptr::null(); 16],
            shaders_len: 0,
            shaders_extra: Vec::new(),
            blends: Vec::new(),
            bytes: 0,
        }
    }
}
impl CodeBudget {
    pub fn admit_program(&mut self, program: &Program) -> io::Result<bool> {
        let ptr = std::ptr::from_ref(program);
        let seen = self.shaders_inline[..self.shaders_len].contains(&ptr)
            || self.shaders_extra.contains(&ptr);
        if !seen {
            if self.shaders_len < self.shaders_inline.len() {
                self.shaders_inline[self.shaders_len] = ptr;
                self.shaders_len += 1;
            } else {
                self.shaders_extra
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                self.shaders_extra.push(ptr);
            }
            self.bytes += program.code().len();
        }
        Ok(self.bytes <= LIMIT - AUXILIARY)
    }

    pub fn admit(
        &mut self,
        draw: &RasterDraw<'_>,
        colors: [Option<ColorState>; 8],
        mode: SampleMode,
    ) -> io::Result<bool> {
        if !self.admit_program(draw.draw.program)? {
            return Ok(false);
        }
        for (slot, entry) in colors.into_iter().enumerate() {
            let Some(color) = entry.filter(|c| c.needs_shader()) else {
                continue;
            };
            // Each target has one format, which makes no difference for the size.
            let key = Key::new(slot, color, TargetFormat::Rgba8, &draw.state, mode);
            if !self.blends.contains(&key) {
                self.blends
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                self.blends.push(key);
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
                .ok_or_else(|| invalid("missing MRT routes")),
        }
    }

    pub(super) fn link_blends(&mut self) -> io::Result<()> {
        let strict = super::strict_audit();
        if !strict && self.mrt.is_none() {
            for (i, item) in self.draws.iter().enumerate() {
                let st = self.states[i];
                let color = ColorState {
                    blend: st.blend,
                    mask: st.color_mask,
                };
                if !color.needs_shader() {
                    continue;
                }
                let colors = single(&st);
                let active = u8::from(color.mask != 0);
                validate(item.program, &colors, active)?;
                let key = Key::new(0, color, self.target_formats[0], &st, self.mode);
                if self.blends.kernels.contains_key(&key) {
                    continue;
                }
                let (blend_id, bytes) = key.compile_with_id()?;
                let start = self.code_bytes;
                if !start.is_multiple_of(CLAUSE) || start + bytes.len() > LIMIT {
                    return Err(invalid("blend programs exceed the executable BO limit"));
                }
                self.code_blends
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                self.code_ids
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                self.blends
                    .kernels
                    .try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                let blen = bytes.len();
                self.code_blends.push(bytes);
                self.code_ids.push(blend_id);
                self.code_bytes = start + blen;
                self.blends.kernels.insert(
                    key,
                    Binary {
                        offset: start as u32,
                        bytes: blen as u32,
                    },
                );
            }
            return Ok(());
        }
        for (i, item) in self.draws.iter().enumerate() {
            let colors = self.colors(i)?;
            if strict || self.mrt.is_some() {
                let active = colors.iter().enumerate().fold(0, |bits, (slot, color)| {
                    bits | (u8::from(color.is_some_and(|c| c.mask != 0)) << slot)
                });
                validate(item.program, &colors, active)?;
            }
            for (slot, entry) in colors.into_iter().enumerate() {
                let Some(color) = entry.filter(|c| c.needs_shader()) else {
                    continue;
                };
                if !strict && self.mrt.is_none() {
                    let active = u8::from(color.mask != 0);
                    validate(item.program, &colors, active)?;
                }
                let format = self.target_formats[slot];
                let key = Key::new(slot, color, format, &self.states[i], self.mode);
                if self.blends.kernels.contains_key(&key) {
                    continue;
                }
                if !strict && self.code.is_empty() {
                    let (blend_id, bytes) = key.compile_with_id()?;
                    let start = self.code_bytes;
                    if !start.is_multiple_of(CLAUSE) || start + bytes.len() > LIMIT {
                        return Err(invalid("blend programs exceed the executable BO limit"));
                    }
                    self.code_blends
                        .try_reserve(1)
                        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                    self.code_ids
                        .try_reserve(1)
                        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                    self.blends
                        .kernels
                        .try_reserve(1)
                        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                    let blen = bytes.len();
                    self.code_blends.push(bytes);
                    self.code_ids.push(blend_id);
                    self.code_bytes = start + blen;
                    self.blends.kernels.insert(
                        key,
                        Binary {
                            offset: start as u32,
                            bytes: blen as u32,
                        },
                    );
                } else {
                    self.materialize_code()?;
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
                    self.code_bytes = self.code.len();
                    self.blends.kernels.insert(
                        key,
                        Binary {
                            offset: start as u32,
                            bytes: bytes.len() as u32,
                        },
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn links(&self, index: usize, base: u64) -> io::Result<(Links, Calls)> {
        let program = self.draws[index].program;
        let colors = self.colors(index)?;
        let mut links = [None; 8];
        let mut calls = [None; 8];
        let pointer = |offset: u64| {
            base.checked_add(offset)
                .ok_or_else(|| invalid("blend PC overflow"))
        };
        for (slot, entry) in colors.into_iter().enumerate() {
            let Some(color) = entry.filter(|c| c.needs_shader()) else {
                continue;
            };
            let format = self.target_formats[slot];
            let key = Key::new(slot, color, format, &self.states[index], self.mode);
            let binary = *self
                .blends
                .kernels
                .get(&key)
                .ok_or_else(|| invalid("missing linked blend shader"))?;
            let next = program.blend_return(slot);
            let return_pc = if next == 0 {
                0
            } else {
                let off = self.offsets[index]
                    .checked_add(next as u64)
                    .ok_or_else(|| invalid("blend return overflow"))?;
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
        // The programs do not have to be in the order of the draws.
        let mut programs = Vec::new();
        programs
            .try_reserve_exact(self.draws.len())
            .map_err(io::Error::other)?;
        for (draw, &offset) in self.draws.iter().zip(&self.offsets) {
            let bytes = draw.program.code();
            let start = usize::try_from(offset).map_err(io::Error::other)?;
            let stop = start
                .checked_add(bytes.len())
                .ok_or_else(|| invalid("program end overflow"))?;
            if programs.last() == Some(&(start, stop)) {
                continue;
            }
            if !start.is_multiple_of(CLAUSE) || self.code.get(start..stop) != Some(bytes) {
                return Err(invalid("invalid uploaded program"));
            }
            programs.push((start, stop));
        }
        programs.sort_unstable();
        let mut end = 0;
        for (start, stop) in programs {
            if start > end {
                return Err(invalid("a gap between the uploaded programs"));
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
                || self.code.get(end..end + bytes.len()) != Some(bytes.as_ref())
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
