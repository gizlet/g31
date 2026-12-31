//! Fill the memory of a pass.
use super::*;
use g31_bifrost::draw::{self, Draw, INDEXED_JOB_BYTES, Invocation, JOB_PAIR_BYTES};

const CONTEXT_BYTES: usize = triangle::VS_PUSH - triangle::CONTEXT;
/// The context of the tiler, and the storage of threads without any.
pub(super) const START: usize = CONTEXT_BYTES + 64;
/// Position, varyings, sizes of points and the end of the table.
const OUTPUT_BUFFERS: usize = 64;
/// Bytes of four numbers.
pub(super) const VECTOR: usize = 16;

/// Room for all that belongs to a draw alone, except for its constants. Each
/// part can start later than the one before ends.
pub(super) fn draw_bytes(layout: &GeneralMeshLayout) -> usize {
    JOB_PAIR_BYTES
        + size_of::<Window>()
        + MAX_INPUT_BUFFERS_BYTES
        + 8 * usize::from(layout.attrs)
        + OUTPUT_BUFFERS
        + 6 * 32
}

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
    inputs: u64,
    outputs: u64,
    viewport: u64,
    storage: u64,
    tiler: u64,
    uniforms: u64,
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

        let mut chain = draw::Chain::default();
        // Where the job before has the address of the next one.
        let mut link: Option<usize> = None;
        let mut first = 0;
        let mut window: Option<(&RasterState, Window, u64)> = None;
        let mut uniforms: Option<(*const f32, u64)> = None;
        for (item, &mesh) in self.items.iter().zip(meshes) {
            let (now, viewport) = match window {
                Some((state, now, at)) if std::ptr::eq(state, item.state) => (now, at),
                _ => {
                    let now = item.state.window(self.frame.size);
                    let at = match window {
                        Some((_, old, at)) if old.descriptor == now.descriptor => at,
                        _ => memory.words(&now.descriptor, 32),
                    };
                    window = Some((item.state, now, at));
                    (now, at)
                }
            };
            let buffer = if item.program.uses_uniform_buffer() {
                match uniforms {
                    Some((old, at)) if old == item.uniforms.as_ptr() => at,
                    _ => {
                        // SAFETY: floats are words of the same size.
                        let words = unsafe {
                            std::slice::from_raw_parts(
                                item.uniforms.as_ptr().cast::<u32>(),
                                item.uniforms.len(),
                            )
                        };
                        let at = memory.words(words, 16);
                        uniforms = Some((item.uniforms.as_ptr(), at));
                        at
                    }
                }
            } else {
                0
            };
            let place = Places {
                shaders: shaders[usize::from(item.shaders)],
                textures: item.textures.map_or([0; 2], |t| textures[usize::from(t)]),
                inputs: if item.vertices.inline() {
                    gpu + item.inputs as u64
                } else {
                    mesh
                },
                outputs: pieces.get(item.outputs.0).unwrap_or(&gpu) + item.outputs.1 as u64,
                viewport,
                storage,
                tiler: gpu,
                uniforms: buffer,
            };
            let (job, last) = self.encode_draw(item, &now, &place, &mut memory, &mut chain)?;
            match link {
                Some(at) => put_address(memory.bytes, at + draw::NEXT, job),
                None => first = job,
            }
            link = Some(last);
        }
        // Everything behind belongs to vertices.
        let inputs = self.items.first().map_or(self.bytes, |item| item.inputs);
        if memory.at > inputs {
            return Err(invalid("the descriptors of a pass take too much room"));
        }
        for item in self.items.iter().filter(|item| item.vertices.inline()) {
            let end = item.inputs + item.layout.input_bytes();
            item.vertices.write(&mut memory.bytes[item.inputs..end])?;
        }
        Ok(first)
    }

    /// The jobs of one draw. Returns the address of the first and the offset
    /// of the last one.
    fn encode_draw(
        &self,
        item: &Item<'_>,
        window: &Window,
        place: &Places,
        memory: &mut Memory<'_>,
        chain: &mut draw::Chain,
    ) -> io::Result<(u64, usize)> {
        let Item {
            program,
            state,
            layout,
            ..
        } = item;
        let size = self.frame.size;
        let mut constants = [0u32; 64];
        let n = program
            .push_into_with_ubuf_for_instance(
                ShaderStage::Vertex,
                size,
                item.uniforms,
                place.uniforms,
                state.instance_id,
                &mut constants,
            )
            .map_err(io::Error::other)?;
        if n >= 6 {
            constants[..6].copy_from_slice(&window.transform);
        }
        let vertex_push = memory.words(&constants[..n], 32);
        let n = program
            .push_into_with_ubuf(
                ShaderStage::Fragment,
                size,
                item.uniforms,
                place.uniforms,
                &mut constants,
            )
            .map_err(io::Error::other)?;
        program
            .fragment_config()
            .patch_fs_push(&mut constants[..n], size[1], state.flip_y);
        let fragment_push = if n == 0 {
            0
        } else {
            memory.words(&constants[..n], 32)
        };

        let mut buffers = [0u8; MAX_INPUT_BUFFERS_BYTES];
        let mut inputs = [0u8; 8 * MAX_ATTRIBUTES];
        let n = layout.write_inputs(place.inputs, &mut buffers, &mut inputs);
        let attribute_buffers = memory.put(&buffers[..n], 32);
        // Descriptors name the second and the third one by their numbers, so
        // that one without any use is an empty buffer.
        let vectors = program.interpolator_count();
        let mut stored = [0u8; OUTPUT_BUFFERS];
        let mut starts = [0u64; 3];
        let strides = [VECTOR, program.varying_bytes(), 2];
        let mut at = place.outputs;
        for (i, bytes) in outputs(layout, program).into_iter().enumerate() {
            if bytes != 0 {
                put_address(&mut stored, 16 * i, at | 1);
                put(&mut stored, 16 * i + 8, strides[i] as u32);
                put(&mut stored, 16 * i + 12, bytes as u32);
                starts[i] = at;
                at += bytes as u64;
            }
        }
        let [position, _, sizes] = starts;
        let varying_buffers = memory.put(&stored, 32);
        let attributes = memory.put(&inputs[..8 * usize::from(layout.attrs)], 8);

        let [textures, samplers] = place.textures;
        let for_vertices = |table: u64| {
            if program.samples_in_vertices() {
                table
            } else {
                0
            }
        };
        let instance = layout.instance_flags();
        let line = state.primitive == Primitive::Lines;
        let counts = if state.counter == 0 {
            0
        } else {
            g31_bifrost::occlusion::MASK
        };
        let draw = Draw {
            invocation: Invocation::new(layout.vertices as u32, layout.instances as u32),
            vertices: layout.vertices as u32,
            primitive: state.primitive as u32
                | u32::from(layout.index_type.hw_code()) << 8
                | u32::from(state.programmable_point_size) << 12
                | u32::from(line || state.first_provoking) << 15,
            count: if layout.indices > 0 {
                layout.indices
            } else {
                layout.vertices
            } as u32,
            indices: layout.index_address(place.inputs),
            index_bias: layout.index_bias(),
            size: if state.programmable_point_size {
                sizes
            } else {
                state.primitive_size.to_bits().into()
            },
            tiler: place.tiler,
            vertex: draw::Stage {
                flags: instance,
                push: vertex_push,
                renderer: place.shaders.vertex,
                attribute_buffers,
                attributes,
                textures: for_vertices(textures),
                samplers: for_vertices(samplers),
                varying_buffers,
                varyings: place.shaders.varyings,
                storage: place.storage,
                ..Default::default()
            },
            fragment: draw::Stage {
                // Which end of a line has the flat values.
                flags: instance
                    | window.flags
                    | counts
                    | u32::from(line && state.first_provoking) << 8,
                position,
                textures,
                samplers,
                push: fragment_push,
                renderer: place.shaders.fragment,
                varying_buffers: if vectors == 0 { 0 } else { varying_buffers },
                varyings: if vectors == 0 {
                    0
                } else {
                    place.shaders.varyings + 8
                },
                viewport: place.viewport,
                occlusion: state.counter,
                storage: place.storage,
                ..Default::default()
            },
        };
        if item.indexed {
            let mut job = [0u8; INDEXED_JOB_BYTES];
            draw.indexed(&mut job, chain);
            let (at, gpu) = memory.take(job.len(), 64);
            memory.bytes[at..at + job.len()].copy_from_slice(&job);
            Ok((gpu, at))
        } else {
            let mut jobs = [0u8; JOB_PAIR_BYTES];
            let (at, gpu) = memory.take(jobs.len(), 64);
            draw.pair(&mut jobs, chain, gpu);
            memory.bytes[at..at + jobs.len()].copy_from_slice(&jobs);
            Ok((gpu, at + 192))
        }
    }
}
