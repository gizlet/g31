//! Frozen dense geometry. Each submitted draw owns an immutable snapshot.
//! A new VBO generation or VAO change cannot redirect a pending draw.
use super::*;
use crate::ClearColor;
use std::sync::Arc;
use triangle::native::Layout as Native;

type Row = [[f32; 4]; 2];

/// Two XYZ1 words per unique vertex, two vec4s per instance and zero-based
/// triangle indices. Index order includes any provoking-vertex rotation.
/// IDs are ineligible because the caller may densely renumber the vertices.
#[derive(Debug)]
pub struct IndexedMesh {
    vertices: Vec<Row>,
    instances: Vec<Row>,
    indices: Vec<u16>,
    staged: Arc<[u8]>,
    layout: Native,
    // Template bindings use the first original triangle. The encoded
    // attribute tables are redirected to the private arrays before submit.
    first: [[[f32; 4]; 3]; 3],
}

impl IndexedMesh {
    pub fn new(vertices: Vec<Row>, instances: Vec<Row>, indices: Vec<u16>) -> io::Result<Self> {
        let layout = Native::new(vertices.len(), indices.len(), instances.len())
            .map_err(io::Error::other)?;
        if indices.len() / 3 * instances.len() < 2
            || vertices.iter().any(|v| v[0][3] != 1. || v[1][3] != 1.)
            || vertices
                .iter()
                .chain(&instances)
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err(invalid("invalid indexed vertex data"));
        }
        // Refuse sparse rows. They can never be fetched without changing
        // the set of shader invocations relative to the source geometry.
        let mut seen = Vec::new();
        seen.try_reserve_exact(vertices.len())
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        seen.resize(vertices.len(), false);
        for &i in &indices {
            let Some(row) = seen.get_mut(usize::from(i)) else {
                return Err(invalid("indexed vertex out of range"));
            };
            *row = true;
        }
        if seen.contains(&false) {
            return Err(invalid("unreferenced indexed vertex"));
        }
        let first = [
            std::array::from_fn(|i| vertices[usize::from(indices[i])][1]),
            [instances[0][0]; 3],
            [instances[0][1]; 3],
        ];
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(layout.input_bytes())
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        staged.resize(layout.input_bytes(), 0);
        layout
            .write_inputs(&mut staged, &vertices, &instances, &indices)
            .map_err(io::Error::other)?;
        Ok(Self {
            vertices,
            instances,
            indices,
            staged: Arc::from(staged),
            layout,
            first,
        })
    }
    pub fn vertices(&self) -> &[Row] {
        &self.vertices
    }
    pub fn instances(&self) -> &[Row] {
        &self.instances
    }
    pub fn indices(&self) -> &[u16] {
        &self.indices
    }
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3 * self.instances.len()
    }
    /// GPU output bytes `(positions + varyings)` required per draw invocation.
    pub fn output_bytes(&self) -> usize {
        self.layout.output_bytes()
    }
    /// Unpadded input bytes. Excludes writable results and job headers.
    pub fn bytes(&self) -> usize {
        size_of_val(self.vertices()) + size_of_val(self.instances()) + size_of_val(self.indices())
    }
    pub(in crate::triangle::batch) fn layout(&self) -> Native {
        self.layout
    }
    pub(in crate::triangle::batch) fn first_extra(&self) -> &[[[f32; 4]; 3]; 3] {
        &self.first
    }
    pub(in crate::triangle::batch) fn first_points(&self) -> ([[f32; 2]; 3], [f32; 3]) {
        let v: [_; 3] = std::array::from_fn(|i| self.vertices[usize::from(self.indices[i])][0]);
        (v.map(|p| [p[0], p[1]]), v.map(|p| p[2]))
    }
    pub(super) fn staged_arc(&self) -> Arc<[u8]> {
        self.staged.clone()
    }
    pub(in crate::triangle::batch) fn staged_ref(&self) -> &Arc<[u8]> {
        &self.staged
    }
    pub(super) fn write(&self, dst: &mut [u8]) -> io::Result<()> {
        if dst.len() < self.staged.len() {
            return Err(invalid("truncated staged mesh destination"));
        }
        dst[..self.staged.len()].copy_from_slice(&self.staged);
        Ok(())
    }
}

#[derive(Clone)]
/// One draw in application order. The indexed path accepts no hidden
/// attributes, mutable user pointers or per-draw shader side effects.
pub enum ListDraw<'a> {
    /// Rare, and larger than the others.
    Arrays(Box<TriangleArrays<'a>>),
    Indexed {
        mesh: &'a IndexedMesh,
        program: &'a Program,
        uniforms: &'a [f32],
        state: DrawState<'a>,
    },
    GeneralMesh {
        mesh: &'a GeneralMesh,
        program: &'a Program,
        uniforms: &'a [f32],
        texture: Option<&'a crate::SampledImage>,
        state: DrawState<'a>,
    },
}

impl<'a> ListDraw<'a> {
    pub fn arrays(draw: TriangleArrays<'a>) -> Self {
        Self::Arrays(Box::new(draw))
    }

    /// Its place, if the state does not have it.
    pub(in crate::triangle::batch) fn place(&self) -> Option<&DrawPlace> {
        match self {
            Self::Arrays(a) => a.state.place(),
            Self::Indexed { state, .. } | Self::GeneralMesh { state, .. } => state.place(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Indexed<'s, 'a> {
    pub(super) mesh: &'a IndexedMesh,
    pub(super) program: &'a Program,
    pub(super) uniforms: &'a [f32],
    pub(super) state: &'s RasterState,
}
impl<'a> Indexed<'_, 'a> {
    pub(super) fn head(self, size: [u32; 2], stride: u32) -> RasterDraw<'a> {
        let v: [_; 3] =
            std::array::from_fn(|i| self.mesh.vertices[usize::from(self.mesh.indices[i])][0]);
        RasterDraw {
            texture: None,
            occlusion: None,
            extra: Some(&self.mesh.first),
            draw: BatchDraw {
                program: self.program,
                uniforms: self.uniforms,
                triangle: Triangle {
                    size,
                    stride,
                    points: v.map(|p| [p[0], p[1]]),
                    color: [0; 4],
                    clear: ClearColor::default(),
                },
            },
            state: RasterState {
                position_z: Some(v.map(|p| p[2])),
                ..*self.state
            },
        }
    }
}
impl<'a> PreparedLists<'a> {
    pub fn prepare_draws(
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[ListDraw<'a>],
        depth: bool,
    ) -> io::Result<Option<Self>> {
        if draws.is_empty()
            || draws.len() > max_packed_draws()
            || draws.iter().any(|draw| draw.place().is_some())
        {
            return Ok(None);
        }
        const STACK_DRAWS: usize = 128;
        let mut counts_stack: [std::mem::MaybeUninit<usize>; STACK_DRAWS] =
            [const { std::mem::MaybeUninit::uninit() }; STACK_DRAWS];
        let mut groups_stack: [std::mem::MaybeUninit<Group<'_, 'a>>; STACK_DRAWS] =
            [const { std::mem::MaybeUninit::uninit() }; STACK_DRAWS];
        let use_stack = draws.len() <= STACK_DRAWS;
        let mut counts_vec: Vec<usize> = Vec::new();
        let mut groups_vec: Vec<Group<'_, 'a>> = Vec::new();
        if !use_stack {
            counts_vec
                .try_reserve_exact(draws.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            groups_vec
                .try_reserve_exact(draws.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        }
        let strict = super::super::strict_audit();
        let mut last_gm_prog: Option<(*const Program, u8)> = None;
        for (i, draw) in draws.iter().enumerate() {
            let (group, count) = match draw {
                ListDraw::Arrays(a) => {
                    if !a.valid_shape() {
                        return Err(invalid("inconsistent packed attribute arrays"));
                    }
                    (Group::Arrays(a), a.points.len())
                }
                ListDraw::Indexed {
                    mesh,
                    program,
                    uniforms,
                    state,
                } => {
                    if !compatible(program)
                        || Inputs::for_program(program) != Some(Inputs::Four)
                        || !is_fixed(state)
                        || state.position_w.is_some()
                    {
                        return Ok(None);
                    }
                    (
                        Group::Indexed(Indexed {
                            mesh,
                            program,
                            uniforms,
                            state,
                        }),
                        mesh.triangles(),
                    )
                }
                ListDraw::GeneralMesh {
                    mesh,
                    program,
                    uniforms,
                    texture,
                    state,
                } => {
                    if strict
                        || !is_fixed_mesh(state, program)
                        || mesh.primitive() != crate::Primitive::Triangles
                    {
                        return Ok(None);
                    }
                    let p_ptr = std::ptr::from_ref(*program);
                    let m_attrs = mesh.attrs();
                    let fast_ok = last_gm_prog == Some((p_ptr, m_attrs));
                    if !fast_ok {
                        if !compatible(program) || !mesh.fits(program) {
                            return Ok(None);
                        }
                        if program.is_general() {
                            last_gm_prog = Some((p_ptr, m_attrs));
                        }
                    }
                    (
                        Group::GeneralMesh(general::GeneralDraw {
                            mesh,
                            program,
                            uniforms,
                            texture: *texture,
                            state,
                        }),
                        mesh.primitives(),
                    )
                }
            };
            if use_stack {
                groups_stack[i].write(group);
                counts_stack[i].write(count);
            } else {
                groups_vec.push(group);
                counts_vec.push(count);
            }
        }
        // SAFETY: `Group` and `usize` are Copy and when `use_stack`, the first `draws.len()` entries were initialized above.
        let (groups, counts) = if use_stack {
            unsafe {
                (
                    std::slice::from_raw_parts(
                        groups_stack.as_ptr().cast::<Group<'_, 'a>>(),
                        draws.len(),
                    ),
                    std::slice::from_raw_parts(counts_stack.as_ptr().cast::<usize>(), draws.len()),
                )
            }
        } else {
            (groups_vec.as_slice(), counts_vec.as_slice())
        };
        Ok(
            pack(size, stride, clear, groups, counts, depth)?.map(|(draws, lists)| Self {
                draws,
                lists,
                size,
                stride,
                depth,
            }),
        )
    }
}
