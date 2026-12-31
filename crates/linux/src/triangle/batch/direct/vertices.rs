//! Where the vertices of a draw come from.
use super::*;
use packed::{GeneralMesh, IndexedMesh, Inputs, TriangleArrays};
use std::borrow::Cow;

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

/// Buffers with vertices, and the inputs of the shader in them. Draws often read
/// one part of the same buffers after the other. The GPU finds all of these
/// through the same tables.
pub(super) struct Stream<'a> {
    pub vertices: Vertices<'a>,
    /// The mesh that has the buffers.
    of: Option<&'a GeneralMesh>,
    layout: Cow<'a, GeneralMeshLayout>,
    integers: packed::Integers,
    /// The first vertex that some draw reads, and the end of the last one.
    range: [i32; 2],
    /// Where the pass has the vertices if they are nowhere else.
    pub inputs: usize,
}

impl<'a> Stream<'a> {
    pub fn new(
        draw: &'a ListDraw<'a>,
        program: &Program,
        state: &RasterState,
    ) -> io::Result<(Self, Shape)> {
        let inputs =
            Inputs::of(program).ok_or_else(|| invalid("shaders for another kind of vertices"))?;
        let vertices = Vertices::of(draw, inputs);
        let mut of = None;
        let layout = match vertices {
            Vertices::Mesh(mesh) => {
                if usize::from(mesh.attrs()) != inputs.count() && inputs != Inputs::Quad {
                    return Err(invalid("a mesh that does not match its shaders"));
                }
                match mesh.in_buffers().filter(|_| inputs != Inputs::Quad) {
                    Some(place) => {
                        of = Some(place.of);
                        Cow::Borrowed(place.layout)
                    }
                    None => {
                        let layout = mesh.draw_layout(inputs)?;
                        if mesh.is_inline() && layout.input_bytes() > mesh.bytes() {
                            return Err(invalid("a mesh without all of its vertices"));
                        }
                        Cow::Owned(layout)
                    }
                }
            }
            Vertices::Arrays(a, _) => {
                let count = a.points.len() * state.primitive.vertices();
                let layout = GeneralMeshLayout::rows(state.primitive, count, inputs.count() as u8);
                Cow::Owned(layout.map_err(io::Error::other)?)
            }
            Vertices::Pairs(mesh) => Cow::Owned(GeneralMeshLayout::pairs(mesh.layout())),
        };
        let shape = match vertices {
            Vertices::Mesh(mesh) if of.is_some() => mesh.in_buffers().map(|p| Shape::of(mesh, &p)),
            _ => None,
        };
        let shape = shape.unwrap_or_else(|| Shape::whole(&layout));
        let stream = Self {
            vertices,
            of,
            layout,
            integers: inputs.integers(),
            range: [shape.first, shape.first + shape.vertices as i32],
            inputs: 0,
        };
        Ok((stream, shape))
    }

    /// The vertices of `draw`, if they are in the same buffers. The program has
    /// to be the same as well.
    pub fn add(&mut self, draw: &ListDraw<'_>) -> Option<Shape> {
        let ListDraw::GeneralMesh { mesh, .. } = draw else {
            return None;
        };
        let place = mesh.in_buffers()?;
        if !std::ptr::eq(self.of?, place.of) {
            return None;
        }
        let shape = Shape::of(mesh, &place);
        let end = shape.first + shape.vertices as i32;
        self.range = [self.range[0].min(shape.first), self.range[1].max(end)];
        Some(shape)
    }

    /// Room for both tables, with what can be in front of each.
    pub fn bytes(&self) -> usize {
        MAX_INPUT_BUFFERS_BYTES + 8 * usize::from(self.layout.attrs) + 2 * 32
    }

    /// Bytes of vertices that the pass has to store.
    pub fn input_bytes(&self) -> usize {
        if self.vertices.inline() {
            self.layout.input_bytes()
        } else {
            0
        }
    }

    /// Write the buffers and the inputs. `gpu` is the address of the vertices if
    /// the layout does not have it.
    pub fn place(&self, gpu: u64, memory: &mut encode::Memory<'_>) -> io::Result<Placed> {
        let [low, high] = self.range;
        let mut layout = self.layout.reading(self.integers);
        if low != 0 || high != layout.vertices as i32 {
            let part = layout.part(low, (high - low) as usize);
            layout = part.ok_or_else(|| invalid("vertices behind the end of a buffer"))?;
        }
        let mut buffers = [0u8; MAX_INPUT_BUFFERS_BYTES];
        let mut inputs = [0u8; 8 * MAX_ATTRIBUTES];
        let n = layout.write_inputs(gpu, &mut buffers, &mut inputs);
        Ok(Placed {
            gpu,
            buffers: memory.put(&buffers[..n], 32),
            inputs: memory.put(&inputs[..8 * usize::from(layout.attrs)], 8),
            low,
        })
    }
}

/// Where the tables of a stream are.
#[derive(Clone, Copy)]
pub(super) struct Placed {
    pub gpu: u64,
    pub buffers: u64,
    pub inputs: u64,
    /// The first vertex in the buffers, counted like that of a draw.
    pub low: i32,
}

#[derive(Clone, Copy)]
pub(super) enum Vertices<'a> {
    Mesh(&'a GeneralMesh),
    /// Pairs of vectors for each vertex and each instance, with indices.
    Pairs(&'a IndexedMesh),
    /// Primitives with separate vertices, which the pass stores as vectors.
    Arrays(&'a TriangleArrays<'a>, Inputs),
}

impl<'a> Vertices<'a> {
    /// The number of primitives if the shaders can read them this way.
    pub fn accepted(draw: &ListDraw<'_>, program: &Program, state: &RasterState) -> Option<usize> {
        match draw {
            ListDraw::GeneralMesh { mesh, .. } => (mesh.fits(program)
                && state.primitive == mesh.primitive()
                && mesh.primitives() != 0)
                .then(|| mesh.primitives()),
            ListDraw::Arrays(a) => {
                let inputs = Inputs::of(program)?;
                let rows = 1 + if a.extra.is_some() { 3 } else { 0 };
                let separate = matches!(inputs, Inputs::Four | Inputs::General { .. });
                (a.valid_shape() && (!separate || inputs.count() <= rows)).then_some(a.points.len())
            }
            ListDraw::Indexed { mesh, .. } => (Inputs::of(program) == Some(Inputs::Four)
                && state.primitive == Primitive::Triangles)
                .then(|| mesh.triangles()),
        }
    }

    fn of(draw: &'a ListDraw<'a>, inputs: Inputs) -> Self {
        match draw {
            ListDraw::GeneralMesh { mesh, .. } => Self::Mesh(mesh),
            ListDraw::Arrays(a) => Self::Arrays(a, inputs),
            ListDraw::Indexed { mesh, .. } => Self::Pairs(mesh),
        }
    }

    /// They are in front of what the shader stores, not in another buffer.
    pub fn inline(self) -> bool {
        match self {
            Self::Mesh(mesh) => mesh.is_inline(),
            Self::Pairs(_) | Self::Arrays(..) => true,
        }
    }

    /// Write those that are inline.
    pub fn write(self, out: &mut [u8]) -> io::Result<()> {
        let (a, inputs) = match self {
            Self::Mesh(mesh) => return mesh.write_payload_into(out),
            Self::Pairs(mesh) => {
                out.copy_from_slice(mesh.staged_ref());
                return Ok(());
            }
            Self::Arrays(a, inputs) => (a, inputs),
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
