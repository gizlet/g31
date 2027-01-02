//! Where the vertices of a draw come from.
use super::*;
use packed::{GeneralMesh, IndexedMesh, TriangleArrays};

/// The vertices of a draw, as far as they are its own.
#[derive(Clone, Copy)]
pub(in crate::triangle::batch) struct Shape {
    pub vertices: u32,
    pub instances: u32,
    /// Vertices that the shader stores something for, those between the
    /// instances included.
    pub stored: u32,
    /// The number of vertices of an instance, as the flags of a draw have it.
    pub instance_flags: u32,
    pub indices: u32,
    pub index_type: packed::IndexType,
    /// What the hardware adds to each index.
    pub index_bias: i32,
    /// The address of the first index, or its place behind the vertices.
    index_at: u64,
    in_place: bool,
    /// Inputs of the vertex shader.
    pub inputs: u8,
    /// The first vertex, counted from that of the stream.
    pub first: i32,
}

impl Shape {
    /// All vertices of a layout.
    pub fn whole(layout: &GeneralMeshLayout) -> Self {
        Self {
            vertices: layout.vertices as u32,
            instances: layout.instances as u32,
            stored: layout.stored_vertices() as u32,
            instance_flags: layout.instance_flags(),
            indices: layout.indices as u32,
            index_type: layout.index_type,
            index_bias: layout.index_bias(),
            index_at: layout.index_address(0),
            in_place: layout.direct.is_some_and(|d| d.absolute_va),
            inputs: layout.attrs,
            first: 0,
        }
    }
    /// Vertices that the GPU reads in place.
    fn of(mesh: &GeneralMesh, place: &packed::InBuffers<'_>) -> Self {
        let (vertices, instances) = (mesh.vertices() as u32, mesh.instances() as u32);
        let (stored, instance_flags) = if instances == 1 {
            (vertices, 0)
        } else {
            let layout = place.layout;
            (layout.stored_vertices() as u32, layout.instance_flags())
        };
        Self {
            vertices,
            instances,
            stored,
            instance_flags,
            indices: mesh.indices_len() as u32,
            index_type: mesh.index_type(),
            index_bias: place.index_bias,
            index_at: place.index_address,
            in_place: true,
            inputs: mesh.attrs(),
            first: place.first,
        }
    }
    /// The address of the first index. `inputs` is that of the vertices.
    pub fn index_address(&self, inputs: u64) -> u64 {
        if self.indices == 0 {
            0
        } else if self.in_place {
            self.index_at
        } else {
            inputs + self.index_at
        }
    }
}

/// Where the tables are through which the vertex shader reads its inputs. Draws
/// often read one part of the same buffers after the other, and all of these
/// have the same tables.
#[derive(Clone, Copy)]
pub(super) struct Placed<'a> {
    /// The mesh that has the buffers. None if no other draw can use them.
    of: Option<&'a GeneralMesh>,
    integers: packed::Integers,
    /// The address of vertices that the pass has itself.
    pub gpu: u64,
    pub buffers: u64,
    pub inputs: u64,
    /// The first vertex in the buffers, counted like that of a draw.
    pub low: i32,
}

/// Room for both tables, with what can be in front of each.
const TABLES: usize = MAX_INPUT_BUFFERS_BYTES + 8 * MAX_ATTRIBUTES + 2 * 32;

impl<'a, S: Supply> Encoder<'a, S> {
    /// What the hardware has to know of the vertices of a draw. The shaders can
    /// read them, as `primitives` says.
    pub(super) fn stream(
        &mut self,
        call: &Call<'a>,
        facts: &Facts<'a>,
    ) -> io::Result<(Shape, Placed<'a>)> {
        let inputs = facts.inputs;
        let integers = inputs.integers();
        let layout = match call.vertices {
            Vertices::Mesh(mesh) => {
                if let Some(place) = mesh.in_buffers().filter(|_| inputs != Inputs::Quad) {
                    return self.in_place(mesh, &place, integers);
                }
                let layout = mesh.draw_layout(inputs)?;
                if mesh.is_inline() && layout.input_bytes() > mesh.bytes() {
                    return Err(invalid("a mesh without all of its vertices"));
                }
                layout
            }
            Vertices::Arrays(a) => {
                let primitive = call.state.primitive;
                let count = a.points.len() * primitive.vertices();
                let layout = GeneralMeshLayout::rows(primitive, count, inputs.count() as u8);
                layout.map_err(io::Error::other)?
            }
            Vertices::Pairs(mesh) => GeneralMeshLayout::pairs(mesh.layout()),
        };
        let gpu = match call.vertices {
            Vertices::Mesh(mesh) if !mesh.is_inline() => {
                let (buffer, offset) = mesh.gpu_slice(self.device)?;
                let gpu = buffer.gpu_va() + offset;
                self.vertices.push(buffer);
                gpu
            }
            vertices => {
                let bytes = layout.input_bytes();
                self.reserve(bytes + 64)?;
                let (out, gpu) = self.memory.fill(bytes, 64);
                vertices.write(inputs, out)?;
                gpu
            }
        };
        let tables = self.tables(&layout.reading(integers), gpu)?;
        let placed = Placed {
            of: None,
            integers,
            gpu,
            buffers: tables[0],
            inputs: tables[1],
            low: 0,
        };
        Ok((Shape::whole(&layout), placed))
    }

    /// The same for vertices that the GPU reads in place.
    fn in_place(
        &mut self,
        mesh: &'a GeneralMesh,
        place: &packed::InBuffers<'a>,
        integers: packed::Integers,
    ) -> io::Result<(Shape, Placed<'a>)> {
        let shape = Shape::of(mesh, place);
        // Programs take turns between a few.
        const FEW: usize = 4;
        let mut last = self.streams.iter().rev().take(FEW);
        if let Some(known) = last.find(|known| known.serves(place.of, integers)) {
            return Ok((shape, *known));
        }
        // Whatever part of the buffers other draws read, the tables have it.
        let reach = place.reach();
        let whole = 0..place.layout.vertices as i64;
        let (layout, low) = match i32::try_from(reach.start) {
            Ok(low) if reach != whole => {
                let part = place.layout.part(low, (reach.end - reach.start) as usize);
                (
                    part.ok_or_else(|| invalid("vertices behind the end of a buffer"))?,
                    low,
                )
            }
            _ => (*place.layout, 0),
        };
        let (buffer, _) = mesh.gpu_slice(self.device)?;
        self.vertices.push(buffer);
        self.vertices
            .extend(mesh.extra_gpu_bos().iter().flatten().cloned());
        let tables = self.tables(&layout.reading(integers), 0)?;
        let placed = Placed {
            of: Some(place.of),
            integers,
            gpu: 0,
            buffers: tables[0],
            inputs: tables[1],
            low,
        };
        self.streams.push(placed);
        Ok((shape, placed))
    }

    /// Write the buffers and the inputs, and return their addresses. `gpu` is that of the
    /// vertices if the layout does not have it.
    fn tables(&mut self, layout: &GeneralMeshLayout, gpu: u64) -> io::Result<[u64; 2]> {
        self.reserve(TABLES)?;
        let mut buffers = [0u8; MAX_INPUT_BUFFERS_BYTES];
        let mut inputs = [0u8; 8 * MAX_ATTRIBUTES];
        let n = layout.write_inputs(gpu, &mut buffers, &mut inputs);
        let inputs = &inputs[..8 * usize::from(layout.attrs)];
        Ok([
            self.memory.put(&buffers[..n], 32),
            self.memory.put(inputs, 8),
        ])
    }
}

impl<'a> Placed<'a> {
    /// Whether draws with these buffers can use the tables.
    pub fn serves(&self, of: &GeneralMesh, integers: packed::Integers) -> bool {
        self.of.is_some_and(|known| std::ptr::eq(known, of)) && self.integers == integers
    }
}

#[derive(Clone, Copy)]
pub(super) enum Vertices<'a> {
    Mesh(&'a GeneralMesh),
    /// Pairs of vectors for each vertex and each instance, with indices.
    Pairs(&'a IndexedMesh),
    /// Primitives with separate vertices, which the pass stores as vectors.
    Arrays(&'a TriangleArrays<'a>),
}

impl Vertices<'_> {
    /// The number of primitives if the shaders can read them this way.
    pub fn primitives(self, facts: &Facts<'_>, state: &RasterState) -> Option<usize> {
        match self {
            Self::Mesh(mesh) => (mesh.fits(facts.program)
                && state.primitive == mesh.primitive()
                && mesh.primitives() != 0)
                .then(|| mesh.primitives()),
            Self::Arrays(a) => {
                let inputs = facts.inputs;
                let rows = 1 + if a.extra.is_some() { 3 } else { 0 };
                let separate = matches!(inputs, Inputs::Four | Inputs::General { .. });
                (a.valid_shape() && (!separate || inputs.count() <= rows)).then_some(a.points.len())
            }
            Self::Pairs(mesh) => (facts.inputs == Inputs::Four
                && state.primitive == Primitive::Triangles)
                .then(|| mesh.triangles()),
        }
    }

    /// Vertices of all instances, without those between them.
    pub fn count(self) -> usize {
        match self {
            Self::Mesh(mesh) => mesh.vertices() * mesh.instances(),
            Self::Arrays(a) => a.points.len() * a.state.primitive.vertices(),
            Self::Pairs(mesh) => {
                let layout = GeneralMeshLayout::pairs(mesh.layout());
                layout.stored_vertices()
            }
        }
    }

    /// About as many bytes of them go to the memory of the pass.
    pub fn inline_bytes(self) -> usize {
        match self {
            Self::Mesh(mesh) if mesh.is_inline() => mesh.bytes() + 64,
            Self::Mesh(_) => 0,
            Self::Arrays(_) => 4 * encode::VECTOR * self.count() + 64,
            Self::Pairs(mesh) => mesh.staged_ref().len() + 64,
        }
    }

    /// Write those that the pass has itself.
    fn write(self, inputs: Inputs, out: &mut [u8]) -> io::Result<()> {
        let a = match self {
            Self::Mesh(mesh) => return mesh.write_payload_into(out),
            Self::Pairs(mesh) => {
                out.copy_from_slice(mesh.staged_ref());
                return Ok(());
            }
            Self::Arrays(a) => a,
        };
        let corners = a.state.primitive.vertices();
        let mut vectors = out.as_chunks_mut::<{ encode::VECTOR }>().0.iter_mut();
        let mut put = |vector: [f32; 4]| {
            if let Some(out) = vectors.next() {
                for (out, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(vector) {
                    *out = v.to_le_bytes();
                }
            }
        };
        for (i, points) in a.points.iter().enumerate() {
            for v in 0..corners {
                let [x, y] = points[v];
                let position = [x, y, a.z.map_or(0., |z| z[i][v]), 1.];
                let [s, t] = a.uv.map_or([0.; 2], |uv| uv[i][v]);
                match inputs {
                    Inputs::Quad => put([x, y, s, t]),
                    Inputs::Position => put(position),
                    Inputs::Color => {
                        put(position);
                        put([s, t, 0., 1.]);
                        put(a.colors.map_or([1.; 4], |c| c[i][v]));
                    }
                    Inputs::Four | Inputs::General { .. } => {
                        put(position);
                        let more = a.extra.map_or(&[][..], |extra| &extra[i][..]);
                        for rows in &more[..more.len().min(inputs.count() - 1)] {
                            put(rows[v]);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
