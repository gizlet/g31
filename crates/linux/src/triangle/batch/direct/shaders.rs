//! The descriptors of shaders in a certain state. Draws share them, and so do all passes.
use super::*;
use crate::{BlendMode, TargetFormat};
use g31_bifrost::blend::{BlendLink, Links};
use g31_bifrost::raster::{ForwardPixels, StencilTest};
use std::hash::{Hash, Hasher};

const VERTEX_STATE: usize = 64;
/// A state and what each color target does with the color.
const FRAGMENT_STATE: usize = 64 + 16 * 8;
/// Formats of the position, which has to be exact, and of the size of a point.
const SNAP4: u32 = 94 << 22;
const R16F: u32 = 199 << 22;

/// The shaders of a draw in the state that it asks for.
#[derive(Clone, Copy)]
pub(super) struct Shaders<'a> {
    pub program: &'a Program,
    pub state: &'a RasterState,
    pub route: Option<Route<'a>>,
    /// Shade vertices when the tiler asks for them.
    pub indexed: bool,
    /// Inputs of the vertex shader.
    pub attributes: u8,
    /// Counts of the textures and the samplers of both shaders.
    pub textures: u32,
}

/// What the jobs of a draw have to know of its shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::triangle::batch) struct Placed {
    /// The addresses of the descriptors.
    pub vertex: u64,
    pub fragment: u64,
    pub varyings: u64,
    /// Bytes that the vertex shader stores of each vertex: the position, all
    /// varyings and the size of a point.
    pub strides: [u16; 3],
    /// Vectors between the stages.
    pub count: u8,
}

/// The addresses of the code and of the blend shaders, and what the hardware may leave out.
pub(super) struct Linked {
    pub code: u64,
    pub blends: [Option<u64>; 8],
    pub policy: ForwardPixels,
}

/// The descriptors, before they have a place.
pub(in crate::triangle::batch) struct Descriptors {
    vertex: [u8; VERTEX_STATE],
    fragment: [u8; FRAGMENT_STATE],
    fragment_bytes: usize,
    varyings: [u8; 8 * (2 + MAX_VARYINGS)],
    varying_bytes: usize,
    strides: [u16; 3],
    count: u8,
}

impl Descriptors {
    /// The memory that they take, on lines of the cache.
    pub fn bytes(&self) -> usize {
        VERTEX_STATE
            + self.fragment_bytes.next_multiple_of(64)
            + self.varying_bytes.next_multiple_of(64)
    }

    /// `memory` has as many bytes, and starts on a line of the cache.
    pub fn write(&self, memory: &mut Memory<'_>) -> Placed {
        Placed {
            vertex: memory.put(&self.vertex, 64),
            fragment: memory.put(&self.fragment[..self.fragment_bytes], 64),
            varyings: memory.put(&self.varyings[..self.varying_bytes], 64),
            strides: self.strides,
            count: self.count,
        }
    }
}

/// What a target does with the color of a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Output {
    format: TargetFormat,
    /// It has no alpha.
    opaque: bool,
    mask: u8,
    blend: BlendMode,
}

/// All that decides on the descriptors of shaders, in any pass of a device.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::triangle::batch) struct Key {
    /// Of all that follows.
    hash: u64,
    program: u64,
    words: [u32; 9],
    first: Option<Output>,
    /// Those of the other targets, if the pass has several.
    others: Option<Box<[Option<Output>]>>,
}

impl Eq for Key {}

#[cfg(test)]
impl Key {
    /// One that is different from that with another number.
    pub fn fixture(number: u64) -> Self {
        Self {
            hash: number % 2,
            program: number,
            words: [0; 9],
            first: None,
            others: None,
        }
    }
}

#[cfg(test)]
impl Descriptors {
    pub fn fixture(byte: u8) -> Self {
        Self {
            vertex: [byte; VERTEX_STATE],
            fragment: [byte; FRAGMENT_STATE],
            fragment_bytes: 80,
            varyings: [byte; 8 * (2 + MAX_VARYINGS)],
            varying_bytes: 8,
            strides: [16, 4, 0],
            count: 1,
        }
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// Mixes words that are often small. The same words give the same number.
#[derive(Default)]
pub(in crate::triangle::batch) struct Mix(u64);

impl Mix {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.add(u64::from_le_bytes(word));
        }
    }
    fn write_u8(&mut self, n: u8) {
        self.add(n.into());
    }
    fn write_u16(&mut self, n: u16) {
        self.add(n.into());
    }
    fn write_u32(&mut self, n: u32) {
        self.add(n.into());
    }
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
    fn write_isize(&mut self, n: isize) {
        self.add(n as u64);
    }
    fn finish(&self) -> u64 {
        // The upper bits depend on all words, the lower ones do not.
        self.0 ^ self.0 >> 32
    }
}

/// What the vertex shader stores: the position, varyings and the size of a point.
fn outputs(program: &Program) -> usize {
    1 + program.interpolator_count() + usize::from(program.writes_point_size())
}

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_address(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn stencil_words(test: StencilTest) -> [u32; 2] {
    let StencilTest {
        compare,
        reference,
        compare_mask,
        write_mask,
        fail,
        depth_fail,
        pass,
    } = test;
    let numbers = [reference, compare_mask, write_mask, 0];
    let steps = [fail, depth_fail, pass].map(|step| step as u32);
    let [fail, depth_fail, pass] = steps;
    [
        u32::from_le_bytes(numbers),
        1 << 31 | compare as u32 | fail << 4 | depth_fail << 8 | pass << 12,
    ]
}

impl Shaders<'_> {
    /// Whether another draw refers to the very same things.
    pub fn is(&self, other: &Self) -> bool {
        std::ptr::eq(self.program, other.program)
            && std::ptr::eq(self.state, other.state)
            && self.textures == other.textures
            && self.indexed == other.indexed
            && self.attributes == other.attributes
            && same_route(&self.route, &other.route)
    }

    /// All that decides on the descriptors in a pass with this frame, where the hardware may
    /// leave out pixels that are hidden.
    pub fn key(&self, frame: &Frame<'_>, forward_pixels: bool) -> Key {
        let RasterState {
            primitive,
            point_coord_lower_left,
            flip_y,
            rectangular_lines,
            depth_bias,
            blend,
            color_mask,
            sample_mask,
            alpha_to_coverage,
            alpha_to_one,
            multisample,
            depth,
            stencil,
            stencil_back,
            // The jobs of a draw have these.
            primitive_id: _,
            instance_id: _,
            primitive_size: _,
            programmable_point_size: _,
            first_provoking: _,
            viewport: _,
            front_ccw: _,
            cull_front: _,
            cull_back: _,
            scissor: _,
            depth_range: _,
            counter: _,
            // And these belong to other encoders.
            flat_integer: _,
            texel_extent: _,
            position_z: _,
            position_w: _,
            uv: _,
            colors: _,
        } = *self.state;
        let output = |slot: usize, blend: BlendMode, mask: u8| {
            let (format, opaque) = frame.image(slot)?;
            Some(Output {
                format,
                opaque,
                mask,
                blend,
            })
        };
        let of = |slot: usize| match self.route {
            Some(route) => output(slot, route.blend[slot], route.masks[slot]),
            None if slot == 0 => output(slot, blend, color_mask),
            None => output(slot, BlendMode::Replace, 0),
        };
        let bit = |at: u32, is: bool| u32::from(is) << at;
        let origin = primitive == Primitive::Points && point_coord_lower_left == flip_y;
        let facts = primitive as u32
            | bit(4, origin)
            | bit(5, rectangular_lines)
            | bit(6, alpha_to_coverage)
            | bit(7, alpha_to_one)
            | bit(8, multisample)
            | bit(9, self.indexed)
            | bit(10, frame.mode != SampleMode::Single)
            | bit(11, forward_pixels)
            | bit(12, depth_bias.is_some())
            | u32::from(self.attributes) << 16
            | (frame.count() as u32) << 24;
        let depth = depth.map_or(0, |z| 1 | (z.compare as u32) << 1 | bit(4, z.write));
        let bias = depth_bias.unwrap_or_default();
        let [front, back] = [stencil, stencil_back].map(|s| s.map_or([0; 2], stencil_words));
        let mut key = Key {
            hash: 0,
            program: self.program.id(),
            words: [
                facts,
                self.textures,
                depth | u32::from(sample_mask) << 16,
                front[0],
                front[1] | back[1].rotate_left(16),
                back[0],
                bias.factor.to_bits(),
                bias.units.to_bits(),
                bias.clamp.to_bits(),
            ],
            first: of(0),
            others: match frame.count() {
                0 | 1 => None,
                count => Some((1..count).map(of).collect()),
            },
        };
        let mut mix = Mix::default();
        mix.add(key.program);
        for word in key.words {
            mix.add(word.into());
        }
        key.first.hash(&mut mix);
        if let Some(others) = &key.others {
            others.hash(&mut mix);
        }
        key.hash = mix.finish();
        key
    }

    /// The descriptors, built by the functions that encode whole records. The state has the
    /// blending of a single target.
    pub fn encode(
        &self,
        frame: &Frame<'_>,
        state: &RasterState,
        colors: &[Option<ColorState>; 8],
        linked: &Linked,
        features: u64,
    ) -> io::Result<Descriptors> {
        // Any address and any heap that the functions accept. Nothing here keeps them.
        const GEOMETRY: u64 = 32 << 20;
        const HEAP: u32 = 1 << 20;
        let program = self.program;
        let mut record = [0u8; GEOMETRY_BYTES];
        let zeros = [0u32; 64];
        let entry = linked.code;
        Triangle {
            size: frame.size,
            stride: 0,
            points: [[0.; 2]; 3],
            color: [0; 4],
            clear: Default::default(),
        }
        .encode_linked_geometry_into_opt(
            &mut record,
            Addresses {
                geometry: GEOMETRY,
                fragment: 0,
                code: entry,
                heap: 0,
                target: 0,
            },
            features,
            triangle::Stages {
                code: program.code(),
                fragment_entry: program.fragment_entry(),
                vertex_push: &zeros[..2 * program.vertex_push_pairs() as usize],
                fragment_push: &zeros[..2 * program.fragment_push_pairs() as usize],
                varying: false,
            },
            frame.mode,
            HEAP,
            true,
            false,
        )
        .map_err(io::Error::other)?;
        // Where the context of the tiler has its sample pattern.
        if frame.mode != SampleMode::Single {
            put(&mut record, triangle::CONTEXT + 8, 2 << 13);
        }
        if program.may_discard() {
            triangle::apply_discard_in_place(&mut record);
        }
        let mut links: Links = [None; 8];
        for (slot, blend) in linked.blends.iter().enumerate() {
            if let Some(blend) = blend {
                let next = program.blend_return(slot) as u64;
                links[slot] = Some(BlendLink {
                    pc: *blend,
                    return_pc: if next == 0 { 0 } else { entry + next },
                });
            }
        }
        // The rest of the window belongs to a draw, as do the sizes of points.
        let whole = state;
        let state = RasterState {
            viewport: None,
            scissor: None,
            programmable_point_size: false,
            ..*state
        };
        let has_depth = frame.depth.is_some();
        let targets = frame.targets(program);
        if targets == 1 && colors[0].is_some() {
            state.apply_linked_trusted_target_format(
                &mut record,
                frame.size,
                has_depth,
                &links,
                frame.format(0),
            )
        } else {
            state.apply_mrt_linked_target_formats(
                &mut record,
                frame.size,
                has_depth,
                &colors[..targets],
                &links,
                &frame.formats(),
            )
        }
        .map_err(io::Error::other)?;
        if program.restores_depth() {
            RasterState::apply_depth_restore(&mut record);
        }
        forward::apply(linked.policy, whole, &mut record, program, frame.format(0))?;
        program.fragment_config().apply(&mut record);

        let (vs, fs) = (triangle::VS, triangle::FS);
        let varyings = program.interpolator_count() as u32;
        let outputs = varyings + 1 + u32::from(program.writes_point_size());
        put(&mut record, fs + 8, self.textures);
        put(&mut record, fs + 12, varyings << 16);
        let inputs = u32::from(self.attributes);
        if program.samples_in_vertices() {
            put(&mut record, vs + 8, self.textures);
        }
        put(&mut record, vs + 12, (outputs << 16) | inputs);
        if self.indexed
            && let Some((position, varying)) = program.idvs_entries()
        {
            // The first shader computes positions and the second one the
            // rest. Each has registers of its own.
            let (wide, varying_wide) = program.idvs_wide();
            let registers = |wide: bool| if wide { 0 } else { 2u32 };
            put_address(&mut record, vs, entry + position as u64);
            let modes = (registers(wide) << 12) | (registers(varying_wide) << 14);
            put(&mut record, vs + 16, modes);
            let preload = record[vs + 48..vs + 52].try_into().unwrap();
            let preload = u32::from_le_bytes(preload);
            put(&mut record, vs + 48, preload | (3 << 10));
            put(&mut record, vs + 52, preload);
            put_address(&mut record, vs + 56, entry + varying as u64);
        }
        use g31_bifrost::raster::{leave_out_shader, needs_color};
        let more = program.may_discard() || program.writes_depth() || program.restores_depth();
        if !more && !needs_color(&record, targets) {
            leave_out_shader(&mut record, targets);
        }
        let count = program.interpolator_count();
        // Positions, varyings of a vertex side by side, sizes of points.
        let mut outputs = [[0u32; 2]; 2 + MAX_VARYINGS];
        outputs[0][0] = SNAP4;
        for (i, output) in outputs[1..=count].iter_mut().enumerate() {
            let varying = program.stored_varying(i);
            *output = [varying.format() | 1, varying.offset.into()];
        }
        outputs[1 + count][0] = R16F | 2;
        let outputs = &outputs[..self::outputs(program)];
        let words = outputs.iter().flatten().flat_map(|word| word.to_le_bytes());
        let mut varyings = [0; 8 * (2 + MAX_VARYINGS)];
        for (out, byte) in varyings.iter_mut().zip(words) {
            *out = byte;
        }
        let mut new = Descriptors {
            vertex: [0; VERTEX_STATE],
            fragment: [0; FRAGMENT_STATE],
            fragment_bytes: 64 + 16 * targets,
            varyings,
            varying_bytes: 8 * outputs.len(),
            strides: [
                encode::VECTOR as u16,
                program.varying_bytes() as u16,
                2 * u16::from(program.writes_point_size()),
            ],
            count: count as u8,
        };
        new.vertex.copy_from_slice(&record[vs..vs + VERTEX_STATE]);
        new.fragment
            .copy_from_slice(&record[fs..fs + FRAGMENT_STATE]);
        Ok(new)
    }
}

const MAX_VARYINGS: usize = g31_compiler::graphics::MAX_VARYINGS;
