//! Write a draw.
use super::*;
use crate::memory::Later;
use crate::submit::chain;
use draw::{
    DEPENDENCIES, Draw, INDEXED_JOB_BYTES, Invocation, JOB_PAIR_BYTES, NEXT, VERTEX_JOB_BYTES,
};
use std::sync::OnceLock;
use vertices::Placed;

const CONTEXT_BYTES: usize = triangle::VS_PUSH - triangle::CONTEXT;
pub(super) const STORAGE_BYTES: usize = 64;
/// Bytes of four numbers.
pub(super) const VECTOR: usize = 16;

/// Room for what is in front of the draws.
pub(super) const FIXED: usize =
    CONTEXT_BYTES + STORAGE_BYTES + frame::MAX_BYTES + FLUSH_BYTES + chain::END_BYTES;
const FLUSH_BYTES: usize = 64;
/// Jobs of a draw.
pub(super) const JOBS: usize = 2;
/// Room for the table of outputs and the jobs of a draw.
pub(super) const DRAW_BYTES: usize = 64 + JOB_PAIR_BYTES + 64;
/// Room for its window, and what can be in front of that and of the constants
/// of both stages.
pub(super) const STATE_BYTES: usize = size_of::<Window>() + 3 * 32;

/// What the draws of a pass have in common, in front of all of them. Its
/// contents are known at the end.
pub(super) struct Start {
    /// The context of the tiler.
    pub tiler: Later,
    /// Where threads have memory of their own.
    pub storage: Later,
    pub frame: Later,
    /// Room for a job behind that of the frame.
    pub flush: Later,
    /// And for those that say that all of it has ended, if the thread is going to wait for that.
    pub end: Option<Later>,
}

impl Start {
    pub fn take(memory: &mut Memory<'_>, frame: usize) -> Self {
        Self {
            tiler: memory.leave(CONTEXT_BYTES, 64),
            storage: memory.leave(STORAGE_BYTES, 64),
            frame: memory.leave(frame, 64),
            flush: memory.leave(FLUSH_BYTES, 64),
            end: crate::OwnJobs::kept_here().then(|| memory.leave(chain::END_BYTES, 64)),
        }
    }
}

/// Where a tiler job says which one comes before it.
pub(super) struct Before {
    place: Later,
    /// What is in the other half of the word, and the place of the number.
    word: u32,
    shift: u32,
}

impl Before {
    /// # Safety
    /// The memory is still there, and the GPU does not have the job yet.
    pub unsafe fn write(&self, number: u32) {
        let word = self.word | number << self.shift;
        // SAFETY: as the caller promises.
        unsafe { self.place.write(&word.to_le_bytes()) };
    }
}

/// What a draw leaves for others that have something in common with it.
pub(super) struct Last<'a> {
    call: Call<'a>,
    facts: Facts<'a>,
    /// Shade vertices when the tiler asks for them.
    indexed: bool,
    /// Inputs of the vertex shader.
    attributes: u8,
    shaders: u16,
    textures: textures::Found,
    window: Window,
    viewport: u64,
    /// The constants of the vertex shader and of the fragment shader.
    push: [u64; 2],
    /// Constants in memory, and where they are.
    loaded: Option<(&'a [f32], u64)>,
    stream: Placed<'a>,
}

/// Whether two draws have the same constants. Only a few take less time to
/// compare than to write.
fn same_constants(a: &[f32], b: &[f32]) -> bool {
    const FEW: usize = 32;
    a.len() == b.len()
        && (std::ptr::eq(a, b)
            || a.len() <= FEW && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()))
}

fn scissor_of(call: &Call<'_>) -> Option<[i32; 4]> {
    call.place.map_or(call.state.scissor, |place| place.scissor)
}

/// The number of the next shader among the code of programs. None of them has it.
pub(super) const PICTURE: u64 = u64::MAX - 1;

/// What the hardware can draw in front of a tile: a picture of an image that is as large as the
/// target.
pub(super) fn picture_shader() -> io::Result<&'static g31_bifrost::PreFrameColorShader> {
    static SHADER: OnceLock<g31_bifrost::PreFrameColorShader> = OnceLock::new();
    if let Some(shader) = SHADER.get() {
        return Ok(shader);
    }
    let made = g31_bifrost::pre_frame_color_shader().map_err(io::Error::other)?;
    Ok(SHADER.get_or_init(|| made))
}

/// Bytes that all vertices of a draw store: positions, varyings and sizes.
fn outputs(shape: &Shape, strides: [u16; 3]) -> [usize; 3] {
    let vertices = shape.stored as usize;
    strides.map(|stride| (vertices * usize::from(stride)).next_multiple_of(64))
}

/// The window and the constants of a draw.
struct State<'a> {
    window: Window,
    viewport: u64,
    push: [u64; 2],
    loaded: Option<(&'a [f32], u64)>,
}

impl<'a, S: Supply> Encoder<'_, 'a, S> {
    /// Write a draw. False if it needs another path, and the pass with it.
    pub fn draw(&mut self, call: &Call<'a>) -> io::Result<bool> {
        let Call {
            program,
            state,
            image,
            ..
        } = *call;
        let before = self.last.as_ref().map(|last| &last.facts);
        let facts = match before.filter(|facts| std::ptr::eq(facts.program, program)) {
            Some(facts) => *facts,
            None => match self.facts(program) {
                Some(facts) => facts,
                None => return Ok(false),
            },
        };
        let Some(primitives) = call.vertices.primitives(&facts, state) else {
            return Ok(false);
        };
        self.primitives += primitives;
        if self.pass.waits.is_some() {
            self.measure(call, primitives);
        }
        if facts.long != 0 {
            let size = self.pass.frame.size;
            let scissor = scissor_of(call);
            self.long.add(size, scissor, primitives, facts.long);
        }
        if call.uniforms.len() != facts.words {
            return Ok(false);
        }
        if call.place.is_some_and(|place| !place.is_valid()) {
            return Err(invalid("invalid viewport or scissor"));
        }

        let (shape, stream) = self.stream(call, &facts)?;
        let indexed = in_halves(program, state, &shape);
        let known = self.last.as_ref().filter(|last| {
            address(last.call.image) == address(image) && std::ptr::eq(last.call.program, program)
        });
        let textures = match known {
            Some(last) => last.textures,
            None => match self.textures(program, image)? {
                Some(found) => found,
                None => return Ok(false),
            },
        };
        let like = self.last.as_ref().filter(|last| {
            std::ptr::eq(last.call.program, program)
                && std::ptr::eq(last.call.state, state)
                && last.textures.counts == textures.counts
                && (last.indexed, last.attributes) == (indexed, shape.inputs)
                && same_route(&last.call.route, &call.route)
        });
        let (shaders, repeats) = match like {
            Some(last) => {
                let repeats = last.call.place == call.place
                    && same_constants(last.call.uniforms, call.uniforms);
                (last.shaders, repeats)
            }
            None => match self.shaders(call, indexed, shape.inputs, textures.counts)? {
                Some(shaders) => (shaders, false),
                None => return Ok(false),
            },
        };

        self.reserve(DRAW_BYTES + facts.room)?;
        if !repeats {
            let State {
                window,
                viewport,
                push,
                loaded,
            } = self.state(call, &facts)?;
            let last = match &mut self.last {
                Some(last) => last,
                last => last.insert(Last {
                    call: *call,
                    facts,
                    indexed,
                    attributes: shape.inputs,
                    shaders,
                    textures,
                    window,
                    viewport,
                    push,
                    loaded,
                    stream,
                }),
            };
            (last.window, last.viewport, last.push, last.loaded) = (window, viewport, push, loaded);
        }
        let Some(last) = &mut self.last else {
            return Err(invalid("a draw without its state"));
        };
        (last.call, last.facts, last.indexed) = (*call, facts, indexed);
        (last.attributes, last.shaders) = (shape.inputs, shaders);
        (last.textures, last.stream) = (textures, stream);
        self.write_jobs(&shape)?;
        Ok(true)
    }

    /// Add what a draw takes of a heap, and of the time of the GPU if its shader has no branch.
    fn measure(&mut self, call: &Call<'a>, primitives: usize) {
        let scissor = scissor_of(call);
        self.load.add(scissor, primitives);
        let all = self.pass.frame.area();
        let area = scissor.map_or(all, |[_, _, w, h]| {
            all.min(w.max(0) as u64 * h.max(0) as u64)
        });
        self.work += area * call.program.fragment_tuples() as u64;
    }

    /// Have the hardware draw what the only target has, in front of each tile that a draw
    /// reaches.
    pub(super) fn load_picture(
        &mut self,
        program: &'a Program,
        image: &'a SampledImage,
    ) -> io::Result<()> {
        use g31_bifrost::PRE_FRAME_BYTES;
        let shader = picture_shader()?;
        let found = self.textures(program, Some(image))?;
        let Some(textures::Found {
            tables: [texture, sampler],
            ..
        }) = found
        else {
            return Err(invalid("a picture for another program"));
        };
        let code = self.code(PICTURE, &shader.bytes)?;
        self.reserve(PRE_FRAME_BYTES + 64)?;
        let Frame { size, .. } = self.pass.frame;
        let format = self.pass.frame.format(0);
        let mut draw = [0; PRE_FRAME_BYTES];
        let place = self.memory.leave(PRE_FRAME_BYTES, 64);
        g31_bifrost::encode_pre_frame_color(
            &mut draw,
            place.gpu,
            size,
            code,
            shader.wait_6,
            shader.wait_7,
            texture,
            sampler,
            format,
        )
        .map_err(io::Error::other)?;
        // SAFETY: the supply has the memory until the pass is submitted.
        unsafe { place.write(&draw) };
        self.preload = Some(place.gpu);
        Ok(())
    }

    /// Write the window and the constants of a draw, as far as the one before does not have
    /// them.
    fn state(&mut self, call: &Call<'a>, facts: &Facts<'a>) -> io::Result<State<'a>> {
        let &Call {
            program,
            uniforms,
            state,
            place,
            ..
        } = call;
        let memory = &mut self.memory;
        let size = self.pass.frame.size;
        let before = self.last.as_ref();
        let (window, viewport) = match before {
            Some(last) if std::ptr::eq(last.call.state, state) && last.call.place == place => {
                (last.window, last.viewport)
            }
            _ => {
                let window = match place {
                    Some(at) => state.window_at(size, at.viewport, at.scissor, at.depth_range),
                    None => state.window(size),
                };
                let known = before.filter(|last| last.window.descriptor == window.descriptor);
                let viewport = match known {
                    Some(last) => last.viewport,
                    None => memory.words(&window.descriptor, 32),
                };
                (window, viewport)
            }
        };
        let mut loaded = before.and_then(|last| last.loaded);
        let mut buffer = 0;
        if facts.loads {
            buffer = match loaded {
                Some((old, at)) if std::ptr::eq(old, uniforms) => at,
                _ => {
                    // SAFETY: floats are words of the same size.
                    let words = unsafe {
                        std::slice::from_raw_parts(uniforms.as_ptr().cast(), uniforms.len())
                    };
                    memory.words(words, 16)
                }
            };
            loaded = Some((uniforms, buffer));
        }
        let mut constants = [0u32; 64];
        let n = program
            .push_into_with_ubuf_for_instance(
                ShaderStage::Vertex,
                size,
                uniforms,
                buffer,
                state.instance_id,
                &mut constants,
            )
            .map_err(io::Error::other)?;
        if n >= 6 {
            constants[..6].copy_from_slice(&window.transform);
        }
        let vertex = memory.words(&constants[..n], 32);
        let stage = ShaderStage::Fragment;
        let n = program
            .push_into_with_ubuf(stage, size, uniforms, buffer, &mut constants)
            .map_err(io::Error::other)?;
        program
            .fragment_config()
            .patch_fs_push(&mut constants[..n], size[1], state.flip_y);
        let fragment = if n == 0 {
            0
        } else {
            memory.words(&constants[..n], 32)
        };
        Ok(State {
            window,
            viewport,
            push: [vertex, fragment],
            loaded,
        })
    }

    /// The jobs of the draw that `last` describes.
    fn write_jobs(&mut self, shape: &Shape) -> io::Result<()> {
        let Some(last) = &self.last else {
            return Err(invalid("a draw without its state"));
        };
        let placed = self.shaders[usize::from(last.shaders)].placed;
        let strides = placed.strides;
        // Descriptors name the second and the third buffer by their numbers, so
        // that one without any use is an empty buffer.
        let bytes = outputs(shape, strides);
        let mut at = self.outputs(bytes.iter().sum())?;
        let Some(last) = &self.last else {
            return Err(invalid("a draw without its state"));
        };
        let Call { program, state, .. } = last.call;
        let mut starts = [0u64; 3];
        let mut buffers = [0u64; 8];
        for i in 0..3 {
            if bytes[i] != 0 {
                starts[i] = at;
                buffers[2 * i] = at | 1;
                buffers[2 * i + 1] = u64::from(strides[i]) | (bytes[i] as u64) << 32;
                at += bytes[i] as u64;
            }
        }
        let [position, _, sizes] = starts;
        let memory = &mut self.memory;
        let (out, varying_buffers) = memory.lines();
        draw::line(out, buffers);

        let [textures, samplers] = last.textures.tables;
        let for_vertices = |table: u64| {
            if program.samples_in_vertices() {
                table
            } else {
                0
            }
        };
        let vectors = placed.count != 0;
        let line = state.primitive == Primitive::Lines;
        let counts = if state.counter == 0 {
            0
        } else {
            g31_bifrost::occlusion::MASK
        };
        let [vertex_push, fragment_push] = last.push;
        let Shape {
            vertices, indices, ..
        } = *shape;
        let storage = self.pass.start.storage.gpu;
        let draw = Draw {
            invocation: Invocation::new(vertices, shape.instances),
            vertices,
            primitive: state.primitive as u32
                | u32::from(shape.index_type.hw_code()) << 8
                | u32::from(state.programmable_point_size) << 12
                | u32::from(line || state.first_provoking) << 15,
            count: if indices != 0 { indices } else { vertices },
            indices: shape.index_address(last.stream.gpu),
            index_bias: shape.index_bias,
            size: if state.programmable_point_size {
                sizes
            } else {
                state.primitive_size.to_bits().into()
            },
            tiler: self.pass.start.tiler.gpu,
            vertex: draw::Stage {
                flags: shape.instance_flags,
                first: (shape.first - last.stream.low) as u32,
                push: vertex_push,
                renderer: placed.vertex,
                attribute_buffers: last.stream.buffers,
                attributes: last.stream.inputs,
                textures: for_vertices(textures),
                samplers: for_vertices(samplers),
                varying_buffers,
                varyings: placed.varyings,
                storage,
                ..Default::default()
            },
            fragment: draw::Stage {
                // Which end of a line has the flat values.
                flags: shape.instance_flags
                    | last.window.flags
                    | counts
                    | u32::from(line && state.first_provoking) << 8,
                position,
                textures,
                samplers,
                push: fragment_push,
                renderer: placed.fragment,
                varying_buffers: if vectors { varying_buffers } else { 0 },
                varyings: if vectors { placed.varyings + 8 } else { 0 },
                viewport: last.viewport,
                occlusion: state.counter,
                storage,
                ..Default::default()
            },
        };
        // SAFETY: the supply has the memory until the pass is submitted, and
        // this is the only place that writes it.
        let (job, tiler) = if last.indexed {
            let job = memory.leave(INDEXED_JOB_BYTES, 64);
            draw.indexed(unsafe { job.first() }, &mut self.chain);
            (job, 0)
        } else {
            let job = memory.leave(JOB_PAIR_BYTES, 64);
            draw.pair(unsafe { job.first() }, &mut self.chain, job.gpu);
            (job, VERTEX_JOB_BYTES)
        };
        self.first.get_or_insert_with(|| Before {
            place: job.from(tiler + DEPENDENCIES, 4),
            word: if tiler == 0 { 0 } else { self.chain.last() - 1 },
            shift: if tiler == 0 { 0 } else { 16 },
        });
        // SAFETY: as above.
        unsafe { self.jobs.add(job, tiler + NEXT) };
        Ok(())
    }
}
