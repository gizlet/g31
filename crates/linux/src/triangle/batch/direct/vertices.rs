//! Where the vertices of a draw come from.
use super::*;
use packed::{GeneralMesh, IndexedMesh, Inputs, TriangleArrays};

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

    pub fn of(
        draw: &'a ListDraw<'a>,
        program: &Program,
        state: &RasterState,
    ) -> io::Result<(Self, GeneralMeshLayout)> {
        let inputs =
            Inputs::of(program).ok_or_else(|| invalid("shaders for another kind of vertices"))?;
        match draw {
            ListDraw::GeneralMesh { mesh, .. } => {
                let layout = mesh.draw_layout(inputs)?;
                if layout.attrs as usize != inputs.count()
                    || mesh.is_inline() && layout.input_bytes() > mesh.bytes()
                {
                    return Err(invalid("a mesh that does not match its shaders"));
                }
                Ok((Self::Mesh(mesh), layout))
            }
            ListDraw::Arrays(a) => {
                let vertices = a.points.len() * state.primitive.vertices();
                let layout =
                    GeneralMeshLayout::rows(state.primitive, vertices, inputs.count() as u8)
                        .map_err(io::Error::other)?
                        .reading(inputs.integers());
                Ok((Self::Arrays(a, inputs), layout))
            }
            ListDraw::Indexed { mesh, .. } => {
                Ok((Self::Pairs(mesh), GeneralMeshLayout::pairs(mesh.layout())))
            }
        }
    }

    /// They are in front of what the shader stores, not in another buffer.
    pub fn inline(self) -> bool {
        match self {
            Self::Mesh(mesh) => mesh.is_inline(),
            Self::Pairs(_) | Self::Arrays(..) => true,
        }
    }

    pub fn primitives(self) -> usize {
        match self {
            Self::Mesh(mesh) => mesh.primitives(),
            Self::Pairs(mesh) => mesh.triangles(),
            Self::Arrays(a, _) => a.points.len(),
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
