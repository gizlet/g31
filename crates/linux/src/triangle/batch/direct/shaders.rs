//! The descriptors of shaders in a certain state. Draws share them.
use super::*;
use g31_bifrost::blend::{BlendLink, Links};
use g31_bifrost::raster::ForwardPixels;
use memory::Later;

const VERTEX_STATE: usize = 64;
/// A state and what each color target does with the color.
const FRAGMENT_STATE: usize = 64 + 16 * 8;
/// Formats of the position, which has to be exact, and of the size of a point.
const SNAP4: u32 = 94 << 22;
const R16F: u32 = 199 << 22;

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
    pub policy: ForwardPixels,
    pub code: u64,
    /// First the identities of the blend shaders, then their places.
    pub blends: [Option<u64>; 8],
    /// Bytes that the vertex shader stores of each vertex: the position, all
    /// varyings and the size of a point.
    pub strides: [u16; 3],
    /// Vectors between the stages.
    pub varyings: u8,
}

/// Where the descriptors are. Their contents need the address of the code, which
/// is known only when all shaders of a pass are.
#[derive(Clone, Copy)]
pub(super) struct Placed {
    pub vertex: Later,
    pub fragment: Later,
    pub varyings: Later,
}

impl Placed {
    /// For a program that describes this many targets.
    pub fn take(memory: &mut Memory<'_>, program: &Program, targets: usize) -> Self {
        Self {
            vertex: memory.leave(VERTEX_STATE, 64),
            fragment: memory.leave(fragment_bytes(targets), 64),
            varyings: memory.leave(8 * outputs(program), 64),
        }
    }
}

/// What the vertex shader stores: the position, varyings and the size of a point.
fn outputs(program: &Program) -> usize {
    1 + program.interpolator_count() + usize::from(program.writes_point_size())
}

/// Room for the descriptors of one program that describe this many targets.
pub(super) fn bytes(program: &Program, targets: usize) -> usize {
    let varyings = 8 * outputs(program);
    VERTEX_STATE + fragment_bytes(targets).next_multiple_of(64) + varyings.next_multiple_of(64)
}

fn fragment_bytes(targets: usize) -> usize {
    64 + 16 * targets
}

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_address(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

impl<'a> Shaders<'a> {
    pub fn new(program: &'a Program, state: &'a RasterState, route: Option<Route<'a>>) -> Self {
        Self {
            program,
            state,
            route,
            indexed: false,
            attributes: 0,
            textures: 0,
            policy: ForwardPixels::Disabled,
            code: 0,
            blends: [None; 8],
            strides: [
                encode::VECTOR as u16,
                program.varying_bytes() as u16,
                2 * u16::from(program.writes_point_size()),
            ],
            varyings: program.interpolator_count() as u8,
        }
    }

    /// Whether another draw can use these descriptors.
    pub fn same(&self, other: &Self) -> bool {
        let (a, b) = (self.state, other.state);
        let targets = match (&self.route, &other.route) {
            (None, None) => a.blend == b.blend && a.color_mask == b.color_mask,
            (Some(a), Some(b)) => {
                a.masks == b.masks && (std::ptr::eq(a.blend, b.blend) || a.blend == b.blend)
            }
            _ => false,
        };
        let origin = |s: &RasterState| {
            s.primitive == Primitive::Points && s.point_coord_lower_left == s.flip_y
        };
        self.program.id() == other.program.id()
            && targets
            && self.indexed == other.indexed
            && a.depth == b.depth
            && a.stencil == b.stencil
            && a.stencil_back == b.stencil_back
            && a.depth_bias == b.depth_bias
            && a.sample_mask == b.sample_mask
            && a.alpha_to_coverage == b.alpha_to_coverage
            && a.alpha_to_one == b.alpha_to_one
            && a.multisample == b.multisample
            && a.primitive == b.primitive
            && origin(a) == origin(b)
    }

    /// Both descriptors, built by the functions that encode whole records.
    fn encode(&self, pass: &Whole<'_>) -> io::Result<([u8; VERTEX_STATE], [u8; FRAGMENT_STATE])> {
        // Any address that the functions accept. Nothing here keeps it.
        const GEOMETRY: u64 = 32 << 20;
        let Self { program, state, .. } = *self;
        let &Whole { frame, code, .. } = pass;
        let mut record = [0u8; GEOMETRY_BYTES];
        let zeros = [0u32; 64];
        let entry = code + self.code;
        Triangle {
            size: frame.size,
            stride: 0,
            points: [[0.; 2]; 3],
            color: [0; 4],
            clear: ClearColor::default(),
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
            pass.features,
            triangle::Stages {
                code: program.code(),
                fragment_entry: program.fragment_entry(),
                vertex_push: &zeros[..2 * program.vertex_push_pairs() as usize],
                fragment_push: &zeros[..2 * program.fragment_push_pairs() as usize],
                varying: false,
            },
            frame.mode,
            pass.heap_bytes,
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
        for (slot, blend) in self.blends.iter().enumerate() {
            if let Some(blend) = blend {
                let next = program.blend_return(slot) as u64;
                links[slot] = Some(BlendLink {
                    pc: code + blend,
                    return_pc: if next == 0 { 0 } else { entry + next },
                });
            }
        }
        // The rest of the window belongs to a draw, as do the sizes of points.
        let state = RasterState {
            viewport: None,
            scissor: None,
            programmable_point_size: false,
            ..*state
        };
        let has_depth = frame.depth.is_some();
        let colors = frame.colors(self);
        let targets = frame.targets(program);
        if targets == 1 && self.route.is_none() && colors[0].is_some() {
            state.apply_linked_trusted_target_format(
                &mut record,
                frame.size,
                has_depth,
                &links,
                frame.formats[0],
            )
        } else {
            state.apply_mrt_linked_target_formats(
                &mut record,
                frame.size,
                has_depth,
                &colors[..targets],
                &links,
                &frame.formats,
            )
        }
        .map_err(io::Error::other)?;
        if program.restores_depth() {
            RasterState::apply_depth_restore(&mut record);
        }
        forward::apply(
            self.policy,
            self.state,
            &mut record,
            program,
            frame.formats[0],
        )?;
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
        let mut out = ([0; VERTEX_STATE], [0; FRAGMENT_STATE]);
        out.0.copy_from_slice(&record[vs..vs + VERTEX_STATE]);
        out.1.copy_from_slice(&record[fs..fs + FRAGMENT_STATE]);
        Ok(out)
    }

    /// Write the descriptors to their place.
    ///
    /// # Safety
    /// The memory is still there, and no job reads it yet.
    pub unsafe fn write(&self, to: &Placed, pass: &Whole<'_>) -> io::Result<()> {
        let (vertex, fragment) = self.encode(pass)?;
        let count = self.program.interpolator_count();
        let targets = pass.frame.targets(self.program);
        // Positions, varyings of a vertex side by side, sizes of points.
        let mut outputs = [[0u32; 2]; 2 + MAX_VARYINGS];
        outputs[0][0] = SNAP4;
        for (i, output) in outputs[1..=count].iter_mut().enumerate() {
            let varying = self.program.stored_varying(i);
            *output = [varying.format() | 1, varying.offset.into()];
        }
        outputs[1 + count][0] = R16F | 2;
        let outputs = &outputs[..self::outputs(self.program)];
        let words = outputs.iter().flatten().flat_map(|word| word.to_le_bytes());
        let mut bytes = [0; 8 * (2 + MAX_VARYINGS)];
        for (out, byte) in bytes.iter_mut().zip(words) {
            *out = byte;
        }
        // SAFETY: as the caller promises.
        unsafe {
            to.vertex.write(&vertex);
            to.fragment.write(&fragment[..fragment_bytes(targets)]);
            to.varyings.write(&bytes[..8 * outputs.len()]);
        }
        Ok(())
    }
}

/// What the descriptors take from the pass.
pub(super) struct Whole<'p> {
    pub frame: &'p Frame,
    pub features: u64,
    pub heap_bytes: u32,
    /// The address of all code.
    pub code: u64,
}

const MAX_VARYINGS: usize = g31_compiler::graphics::MAX_VARYINGS;
