//! Compact immutable attribute arrays. Only a list head needs a fully
//! assembled raster state. Ordinary row-based clients share the same
//! admission checks, layout, resource proof and command encoder.
use super::*;
use crate::ClearColor;
use crate::SampledImage;

/// The raster state of a draw. Draws with the same one can refer to it, and
/// the encoder then does not look at it again.
#[derive(Clone, Debug)]
pub enum DrawState<'a> {
    Shared(&'a RasterState),
    Own(Box<RasterState>),
    /// A state without its place. Only the encoder for whole passes takes these.
    At(&'a RasterState, &'a DrawPlace),
}

/// Where a draw goes in its images, for draws that have all the rest of their
/// state in common.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawPlace {
    pub viewport: Option<[i32; 4]>,
    pub scissor: Option<[i32; 4]>,
    pub depth_range: [f32; 2],
}

impl DrawPlace {
    /// Whether the GPU can have a window like that.
    pub(in crate::triangle::batch) fn is_valid(&self) -> bool {
        let sides = self.viewport.iter().flat_map(|v| &v[2..]);
        self.depth_range.iter().all(|z| (0.0..=1.0).contains(z))
            && sides.into_iter().all(|n| (0..=65536).contains(n))
            && self.scissor.is_none_or(|r| r[2] >= 0 && r[3] >= 0)
    }

    /// The same state at this place.
    pub fn with(&self, state: &RasterState) -> RasterState {
        RasterState {
            viewport: self.viewport,
            scissor: self.scissor,
            depth_range: self.depth_range,
            ..*state
        }
    }
}

impl DrawState<'_> {
    /// The place of a draw whose state does not have it.
    pub(in crate::triangle::batch) fn place(&self) -> Option<&DrawPlace> {
        match self {
            Self::At(_, place) => Some(place),
            _ => None,
        }
    }
}

impl std::ops::Deref for DrawState<'_> {
    type Target = RasterState;
    #[inline]
    fn deref(&self) -> &RasterState {
        match self {
            Self::Shared(state) | Self::At(state, _) => state,
            Self::Own(state) => state,
        }
    }
}

impl std::ops::DerefMut for DrawState<'_> {
    fn deref_mut(&mut self) -> &mut RasterState {
        match self {
            Self::Shared(state) => *self = Self::Own(Box::new(**state)),
            Self::At(state, place) => *self = Self::Own(Box::new(place.with(state))),
            Self::Own(_) => (),
        }
        match self {
            Self::Own(state) => state,
            _ => unreachable!(),
        }
    }
}

impl Default for DrawState<'_> {
    fn default() -> Self {
        RasterState::default().into()
    }
}

impl From<RasterState> for DrawState<'_> {
    fn from(state: RasterState) -> Self {
        Self::Own(Box::new(state))
    }
}

impl<'a> From<&'a RasterState> for DrawState<'a> {
    fn from(state: &'a RasterState) -> Self {
        Self::Shared(state)
    }
}

/// One original draw after index assembly and divisor resolution. Attribute
/// slices follow primitive order. The common state contains no vertex data.
#[derive(Clone)]
pub struct TriangleArrays<'a> {
    pub program: &'a Program,
    pub uniforms: &'a [f32],
    pub texture: Option<&'a SampledImage>,
    pub state: DrawState<'a>,
    pub per_instance: usize,
    pub points: &'a [[[f32; 2]; 3]],
    pub z: Option<&'a [[f32; 3]]>,
    pub uv: Option<&'a [[[f32; 2]; 3]]>,
    pub colors: Option<&'a [[[f32; 4]; 3]]>,
    pub extra: Option<&'a [[[[f32; 4]; 3]; 3]]>,
}

impl<'a> TriangleArrays<'a> {
    pub(in crate::triangle::batch) fn valid_shape(&self) -> bool {
        let n = self.points.len();
        let min_tris = if super::super::strict_audit() { 2 } else { 1 };
        (min_tris..=MAX_MESH_PASS_TRIANGLES).contains(&n)
            && self.per_instance != 0
            && n.is_multiple_of(self.per_instance)
            && (self.extra.is_some() || self.per_instance == n)
            && is_fixed(&self.state)
            && self.z.is_none_or(|z| z.len() == n)
            && self.uv.is_none_or(|uv| uv.len() == n)
            && self.colors.is_none_or(|c| c.len() == n)
            && self.extra.is_none_or(|e| e.len() == n)
    }

    fn head(&self, at: usize, size: [u32; 2], stride: u32) -> RasterDraw<'a> {
        RasterDraw {
            draw: BatchDraw {
                program: self.program,
                uniforms: self.uniforms,
                triangle: Triangle {
                    size,
                    stride,
                    points: self.points[at],
                    color: [0; 4],
                    clear: ClearColor::default(),
                },
            },
            state: RasterState {
                position_z: self.z.map(|rows| rows[at]),
                uv: self.uv.map(|rows| rows[at]),
                colors: self.colors.map(|rows| rows[at]),
                ..*self.state
            },
            texture: self.texture,
            extra: self.extra.map(|e| &e[at]),
            occlusion: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Group<'s, 'a> {
    Rows(&'s [RenderOp<'a>]),
    Indexed(indexed::Indexed<'s, 'a>),
    Arrays(&'s TriangleArrays<'a>),
    GeneralMesh(general::GeneralDraw<'s, 'a>),
}
impl<'a> Group<'_, 'a> {
    pub(super) fn indexed(self) -> Option<&'a IndexedMesh> {
        match self {
            Self::Indexed(d) => Some(d.mesh),
            _ => None,
        }
    }
    pub(super) fn general_mesh(self) -> Option<&'a GeneralMesh> {
        match self {
            Self::GeneralMesh(d) => Some(d.mesh),
            _ => None,
        }
    }
    pub(super) fn jobs(self, n: usize) -> usize {
        if self.indexed().is_some() || self.general_mesh().is_some() {
            1
        } else {
            n.div_ceil(LIST_LIMIT)
        }
    }
    #[inline]
    pub(super) fn head(self, index: usize, size: [u32; 2], stride: u32) -> Option<RasterDraw<'a>> {
        match self {
            Self::Rows(rows) => match rows.get(index)? {
                RenderOp::Draw(d) => Some(*d),
                _ => None,
            },
            Self::Arrays(a) => Some(a.head(index, size, stride)),
            Self::Indexed(d) => (index == 0).then(|| d.head(size, stride)),
            Self::GeneralMesh(d) => (index == 0).then(|| d.head(size, stride)),
        }
    }

    pub(super) fn check(
        self,
        first: &RasterDraw<'_>,
        size: [u32; 2],
        stride: u32,
        inputs: Inputs,
    ) -> io::Result<bool> {
        let validate = |item: &RasterDraw<'_>| -> io::Result<bool> {
            let t = item.draw.triangle;
            if t.size != size
                || t.stride != stride
                || item.draw.uniforms.len() != item.draw.program.uniform_words()
                || !inputs.integers().contains(0)
                    && t.points.iter().flatten().any(|x| !x.is_finite())
            {
                return Err(invalid("invalid packed vertex or draw bindings"));
            }
            vertex_bindings(item.draw.program, &item.state)?;
            item.validate_extra()?;
            Ok(matches!(inputs, Inputs::General { .. })
                || !item
                    .extra
                    .is_some_and(|attrs| attrs[0].iter().any(|normal| normal[3] != 1.)))
        };
        let Self::Rows(rows) = self else {
            // Lengths and shared state have been checked. The list writer
            // checks every component for finiteness, including the last row.
            if !matches!(inputs, Inputs::General { .. })
                && let Self::Arrays(array) = self
                && array
                    .extra
                    .is_some_and(|attrs| attrs.iter().any(|a| a[0].iter().any(|v| v[3] != 1.)))
            {
                return Ok(false);
            }
            return validate(first);
        };
        let per = if inputs == Inputs::Four {
            rows.iter()
                .position(|op| matches!(op,RenderOp::Draw(d) if d.state.instance_id!=0))
                .unwrap_or(rows.len())
        } else {
            rows.len()
        };
        if per == 0 || !rows.len().is_multiple_of(per) {
            return Ok(false);
        }
        for (index, op) in rows.iter().enumerate() {
            let RenderOp::Draw(item) = op else {
                return Ok(false);
            };
            if !matches(first, item, index, per) || !validate(item)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn write(
        self,
        index: usize,
        layout: Layout,
        inputs: Inputs,
        vpp: usize,
        dst: &mut [u8],
        slot: usize,
    ) -> io::Result<()> {
        let (points, z, uv, colors, extra) = match self {
            Self::Rows(rows) => {
                let RenderOp::Draw(item) = &rows[index] else {
                    return Err(invalid("missing packed vertices"));
                };
                (
                    item.draw.triangle.points,
                    item.state.position_z,
                    item.state.uv,
                    item.state.colors,
                    item.extra,
                )
            }
            Self::Indexed(_) | Self::GeneralMesh(_) => {
                return Err(invalid("indexed draw in linear writer"));
            }
            Self::Arrays(a) => (
                a.points[index],
                a.z.map(|v| v[index]),
                a.uv.map(|v| v[index]),
                a.colors.map(|v| v[index]),
                a.extra.map(|v| &v[index]),
            ),
        };
        let fast_stage = !super::super::strict_audit();
        let position = |j: usize| [points[j][0], points[j][1], z.map_or(0., |v| v[j]), 1.];
        if let Inputs::General {
            attrs, integers, ..
        } = inputs
        {
            let mut rows = [[[0.0f32; 4]; 3]; 4];
            for (j, slot) in rows[0].iter_mut().enumerate().take(vpp) {
                *slot = position(j);
            }
            if let Some(ex) = extra {
                let count = usize::from(attrs);
                rows[1..count].copy_from_slice(&ex[..(count - 1)]);
            }
            if fast_stage {
                if matches!(self, Self::Rows(_))
                    && (0..usize::from(attrs))
                        .filter(|&slot| !integers.contains(slot))
                        .any(|slot| {
                            rows[slot]
                                .iter()
                                .take(vpp)
                                .flatten()
                                .any(|v| !v.is_finite())
                        })
                {
                    return Err(invalid("nonfinite general triangle vertex"));
                }
                layout.write_general_prim_fast(dst, slot, vpp, &rows[..usize::from(attrs)])
            } else {
                layout.write_general_triangle(dst, slot, &rows[..usize::from(attrs)])
            }
        } else if let Some(attrs) = extra {
            let rows =
                std::array::from_fn(|j| [position(j), attrs[0][j], attrs[1][j], attrs[2][j]]);
            if fast_stage {
                if matches!(self, Self::Rows(_))
                    && rows
                        .iter()
                        .take(vpp)
                        .flatten()
                        .flatten()
                        .any(|v| !v.is_finite())
                {
                    return Err(invalid("nonfinite four-attribute vertex"));
                }
                layout.write_four_prim_fast(dst, slot, vpp, rows)
            } else {
                layout.write_four_triangle(dst, slot, rows)
            }
        } else {
            let vertices = std::array::from_fn(|j| Vertex {
                position: position(j),
                uv: uv.map_or([0.; 2], |v| v[j]),
                color: colors.map_or([1.; 4], |v| v[j]),
            });
            if fast_stage {
                if matches!(self, Self::Rows(_))
                    && vertices.iter().take(vpp).any(|v| {
                        v.position
                            .iter()
                            .chain(&v.uv)
                            .chain(&v.color)
                            .any(|n| !n.is_finite())
                    })
                {
                    return Err(invalid("nonfinite triangle vertex"));
                }
                layout.write_prim_fast(dst, slot, vpp, vertices)
            } else {
                layout.write_triangle(dst, slot, vertices)
            }
        }
        .map_err(io::Error::other)
    }
}

/// A fully checked, immutable pass. No ioctl has been issued yet.
pub struct PreparedLists<'a> {
    pub(super) draws: Vec<RasterDraw<'a>>,
    pub(super) lists: Lists<'a>,
    pub(super) size: [u32; 2],
    pub(super) stride: u32,
    pub(super) depth: bool,
}

impl<'a> PreparedLists<'a> {
    #[cfg(test)]
    pub(in crate::triangle::batch) fn into_parts(self) -> (Vec<RasterDraw<'a>>, Lists<'a>) {
        (self.draws, self.lists)
    }

    /// Prepare a cleared, single-sample RGBA8 pass. Only an admission
    /// decline returns None. A malformed array never submits a prefix.
    pub fn prepare(
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        arrays: &[TriangleArrays<'a>],
        depth: bool,
    ) -> io::Result<Option<Self>> {
        if arrays.is_empty() || arrays.len() > max_packed_draws() {
            return Ok(None);
        }
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(arrays.len())
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        let mut counts = [0; MAX_PACKED_DRAWS];
        for (a, n) in arrays.iter().zip(&mut counts) {
            if !a.valid_shape() {
                return Err(invalid("inconsistent packed attribute arrays"));
            }
            *n = a.points.len();
            groups.push(Group::Arrays(a));
        }
        Ok(
            pack(size, stride, clear, &groups, &counts[..arrays.len()], depth)?.map(
                |(draws, lists)| Self {
                    draws,
                    lists,
                    size,
                    stride,
                    depth,
                },
            ),
        )
    }
}
