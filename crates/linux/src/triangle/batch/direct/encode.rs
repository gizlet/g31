//! Fill the memory of a pass.
use super::*;
use g31_bifrost::draw::{self, Draw, INDEXED_JOB_BYTES, Invocation, JOB_PAIR_BYTES};
use vertices::Placed;

const CONTEXT_BYTES: usize = triangle::VS_PUSH - triangle::CONTEXT;
/// The context of the tiler, and the storage of threads without any.
pub(super) const START: usize = CONTEXT_BYTES + 64;
/// Bytes of four numbers.
pub(super) const VECTOR: usize = 16;

/// Room for the table of outputs and the jobs of a draw.
pub(super) const DRAW_BYTES: usize = 64 + JOB_PAIR_BYTES + 64;
/// Room for its window, and what can be in front of that and of the constants
/// of both stages.
pub(super) const STATE_BYTES: usize = size_of::<Window>() + 3 * 32;

/// Memory of the pass, filled from the front.
pub(super) struct Memory<'m> {
    bytes: &'m mut [u8],
    gpu: u64,
    at: usize,
}

impl<'m> Memory<'m> {
    pub fn new(bytes: &'m mut [u8], gpu: u64) -> Self {
        Self { bytes, gpu, at: 0 }
    }
    /// Like `put`, with the offset as well.
    pub fn place(&mut self, data: &[u8], align: usize) -> (usize, u64) {
        let gpu = self.put(data, align);
        (self.at - data.len(), gpu)
    }
    /// Change an address that is already there.
    pub fn link(&mut self, at: usize, address: u64) {
        put_address(self.bytes, at, address);
    }
    fn take(&mut self, bytes: usize, align: usize) -> (usize, u64) {
        let at = self.at.next_multiple_of(align);
        self.at = at + bytes;
        (at, self.gpu + at as u64)
    }
    pub fn put(&mut self, data: &[u8], align: usize) -> u64 {
        let (at, gpu) = self.take(data.len(), align);
        self.bytes[at..at + data.len()].copy_from_slice(data);
        gpu
    }
    /// The next lines of the cache, to be filled in place.
    fn lines<const N: usize>(&mut self) -> (&mut [u8; N], usize, u64) {
        let (at, gpu) = self.take(N, 64);
        let out = self.bytes[at..].first_chunk_mut();
        (
            out.expect("the pass has room for all of its draws"),
            at,
            gpu,
        )
    }
    pub fn words(&mut self, data: &[u32], align: usize) -> u64 {
        // SAFETY: any words are bytes, and both targets are little-endian.
        self.put(
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data)) },
            align,
        )
    }
}

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_address(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// Addresses that a draw takes over from the pass.
struct Places {
    shaders: shaders::Placed,
    textures: [u64; 2],
    stream: Placed,
    outputs: u64,
    storage: u64,
    tiler: u64,
}

/// What a draw leaves for others that are like it.
struct State<'a> {
    of: &'a RasterState,
    place: Option<&'a DrawPlace>,
    window: Window,
    viewport: u64,
    /// The constants of the vertex shader and of the fragment shader.
    push: [u64; 2],
    /// Constants in memory, and where they are.
    uniforms: Option<(&'a [f32], u64)>,
}

impl DirectPass<'_> {
    /// Addresses of the textures and of the samplers of each table.
    fn place_textures(&self, memory: &mut Memory<'_>) -> io::Result<Vec<[u64; 2]>> {
        let mut placed = Vec::with_capacity(self.textures.len());
        for image in &self.textures {
            if image.view_count() == 1 {
                // An image comes with descriptors of its own.
                let pair = image.info.plane().is_some_and(|p| p.depth_pair);
                let program = self.programs.iter().find(|p| pair && p.restores_depth());
                let table = crate::triangle::TextureTable::new(pair, program.copied());
                placed.push(table.addresses(image.info.mapping.gpu_va));
                continue;
            }
            let views: Vec<_> = image.views().map(|v| v.info).collect();
            let descriptors = pair::multi_descriptors(&views, self.texture_features)?;
            let bytes = TEXTURE * descriptors.len();
            let (at, gpu) = memory.take(2 * bytes, 32);
            for (i, d) in descriptors.iter().enumerate() {
                let at = at + TEXTURE * i;
                memory.bytes[at..at + TEXTURE].copy_from_slice(&d[..TEXTURE]);
                let at = at + bytes;
                memory.bytes[at..at + TEXTURE].copy_from_slice(&d[TEXTURE..2 * TEXTURE]);
            }
            placed.push([gpu, gpu + bytes as u64]);
        }
        Ok(placed)
    }

    /// Fill the memory of the pass. Returns the address of its first job.
    /// `meshes` has the addresses of vertices that are in other buffers, and
    /// `pieces` those of the memory for outputs.
    pub(super) fn encode(
        &self,
        bytes: &mut [u8],
        addresses: Addresses,
        meshes: &[u64],
        pieces: &[u64],
        scratch: Option<[u8; 32]>,
    ) -> io::Result<u64> {
        let gpu = addresses.geometry;
        let tiler = g31_bifrost::Tiler {
            extent: self.frame.size,
            samples: self.frame.mode.samples(),
            features: self.features,
            heap_gpu: addresses.heap,
            heap_bytes: self.heap_bytes,
        }
        .encode(gpu)
        .map_err(io::Error::other)?;
        bytes[..CONTEXT_BYTES].copy_from_slice(&tiler);
        let mut storage = [0u8; 64];
        match scratch {
            Some(words) => storage[..32].copy_from_slice(&words),
            None => put(&mut storage, 4, 31),
        }
        bytes[CONTEXT_BYTES..START].copy_from_slice(&storage);
        let storage = gpu + CONTEXT_BYTES as u64;
        let mut memory = Memory {
            bytes,
            gpu,
            at: START,
        };
        let mut shaders = Vec::with_capacity(self.shaders.len());
        for s in &self.shaders {
            shaders.push(s.place(self, &mut memory, addresses.code)?);
        }
        let textures = self.place_textures(&mut memory)?;

        let mut streams = Vec::with_capacity(self.streams.len());
        for (stream, &mesh) in self.streams.iter().zip(meshes) {
            let inline = stream.vertices.inline();
            let place = if inline {
                gpu + stream.inputs as u64
            } else {
                mesh
            };
            streams.push(stream.place(place, &mut memory)?);
        }

        let mut chain = draw::Chain::default();
        // Where the job before has the address of the next one.
        let mut link: Option<usize> = None;
        let mut first = 0;
        let mut state: Option<State<'_>> = None;
        for item in &self.items {
            let now = match state.take() {
                Some(state) if item.repeats => state,
                before => self.state_of(item, before, &mut memory)?,
            };
            let place = Places {
                shaders: shaders[usize::from(item.shaders)],
                textures: item.textures.map_or([0; 2], |t| textures[usize::from(t)]),
                stream: streams[item.stream as usize],
                outputs: pieces.get(item.outputs.0 as usize).unwrap_or(&gpu)
                    + item.outputs.1 as u64,
                storage,
                tiler: gpu,
            };
            let (job, last) = self.encode_draw(item, &now, &place, &mut memory, &mut chain);
            match link {
                Some(at) => put_address(memory.bytes, at + draw::NEXT, job),
                None => first = job,
            }
            link = Some(last);
            state = Some(now);
        }
        // Everything behind belongs to vertices.
        let inputs = self.streams.first().map_or(self.bytes, |s| s.inputs);
        if memory.at > inputs {
            return Err(invalid("the descriptors of a pass take too much room"));
        }
        for stream in &self.streams {
            let end = stream.inputs + stream.input_bytes();
            if end != stream.inputs {
                let out = &mut memory.bytes[stream.inputs..end];
                stream.vertices.write(out)?;
            }
        }
        Ok(first)
    }

    /// Write the window and the constants of a draw, as far as `before` does not
    /// have them.
    fn state_of<'a>(
        &self,
        item: &Item<'a>,
        before: Option<State<'a>>,
        memory: &mut Memory<'_>,
    ) -> io::Result<State<'a>> {
        let Item {
            program,
            state,
            place,
            uniforms,
            ..
        } = *item;
        let size = self.frame.size;
        let (window, viewport) = match &before {
            Some(before) if std::ptr::eq(before.of, state) && before.place == place => {
                (before.window, before.viewport)
            }
            _ => {
                let window = match place {
                    Some(place) => place.with(state).window(size),
                    None => state.window(size),
                };
                let viewport = match &before {
                    Some(before) if before.window.descriptor == window.descriptor => {
                        before.viewport
                    }
                    _ => memory.words(&window.descriptor, 32),
                };
                (window, viewport)
            }
        };
        let mut in_memory = before.and_then(|before| before.uniforms);
        let mut buffer = 0;
        if program.uses_uniform_buffer() {
            buffer = match in_memory {
                Some((old, at)) if std::ptr::eq(old, uniforms) => at,
                _ => {
                    // SAFETY: floats are words of the same size.
                    let words = unsafe {
                        std::slice::from_raw_parts(uniforms.as_ptr().cast(), uniforms.len())
                    };
                    memory.words(words, 16)
                }
            };
            in_memory = Some((uniforms, buffer));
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
            of: state,
            place,
            window,
            viewport,
            push: [vertex, fragment],
            uniforms: in_memory,
        })
    }

    /// The jobs of one draw. Returns the address of the first and the offset
    /// of the last one.
    fn encode_draw(
        &self,
        item: &Item<'_>,
        now: &State<'_>,
        place: &Places,
        memory: &mut Memory<'_>,
        chain: &mut draw::Chain,
    ) -> (u64, usize) {
        let Item {
            program,
            state,
            shape,
            ..
        } = item;
        let shaders = &self.shaders[usize::from(item.shaders)];
        // Descriptors name the second and the third buffer by their numbers, so
        // that one without any use is an empty buffer.
        let bytes = outputs(shape, shaders);
        let mut starts = [0u64; 3];
        let mut buffers = [0u64; 8];
        let mut at = place.outputs;
        for i in 0..3 {
            if bytes[i] != 0 {
                starts[i] = at;
                buffers[2 * i] = at | 1;
                buffers[2 * i + 1] = u64::from(shaders.strides[i]) | (bytes[i] as u64) << 32;
                at += bytes[i] as u64;
            }
        }
        let [position, _, sizes] = starts;
        let (out, _, varying_buffers) = memory.lines();
        draw::line(out, buffers);

        let [textures, samplers] = place.textures;
        let for_vertices = |table: u64| {
            if program.samples_in_vertices() {
                table
            } else {
                0
            }
        };
        let vectors = shaders.varyings != 0;
        let line = state.primitive == Primitive::Lines;
        let counts = if state.counter == 0 {
            0
        } else {
            g31_bifrost::occlusion::MASK
        };
        let [vertex_push, fragment_push] = now.push;
        let Shape {
            vertices, indices, ..
        } = *shape;
        let draw = Draw {
            invocation: Invocation::new(vertices, shape.instances),
            vertices,
            primitive: state.primitive as u32
                | u32::from(shape.index_type.hw_code()) << 8
                | u32::from(state.programmable_point_size) << 12
                | u32::from(line || state.first_provoking) << 15,
            count: if indices != 0 { indices } else { vertices },
            indices: shape.index_address(place.stream.gpu),
            index_bias: shape.index_bias,
            size: if state.programmable_point_size {
                sizes
            } else {
                state.primitive_size.to_bits().into()
            },
            tiler: place.tiler,
            vertex: draw::Stage {
                flags: shape.instance_flags,
                first: (shape.first - place.stream.low) as u32,
                push: vertex_push,
                renderer: place.shaders.vertex,
                attribute_buffers: place.stream.buffers,
                attributes: place.stream.inputs,
                textures: for_vertices(textures),
                samplers: for_vertices(samplers),
                varying_buffers,
                varyings: place.shaders.varyings,
                storage: place.storage,
                ..Default::default()
            },
            fragment: draw::Stage {
                // Which end of a line has the flat values.
                flags: shape.instance_flags
                    | now.window.flags
                    | counts
                    | u32::from(line && state.first_provoking) << 8,
                position,
                textures,
                samplers,
                push: fragment_push,
                renderer: place.shaders.fragment,
                varying_buffers: if vectors { varying_buffers } else { 0 },
                varyings: if vectors {
                    place.shaders.varyings + 8
                } else {
                    0
                },
                viewport: now.viewport,
                occlusion: state.counter,
                storage: place.storage,
                ..Default::default()
            },
        };
        if item.indexed {
            let (out, at, gpu) = memory.lines::<INDEXED_JOB_BYTES>();
            draw.indexed(out, chain);
            (gpu, at)
        } else {
            let (out, at, gpu) = memory.lines::<JOB_PAIR_BYTES>();
            draw.pair(out, chain, gpu);
            (gpu, at + draw::VERTEX_JOB_BYTES)
        }
    }
}
