//! Passes with several targets or samples, and the draws that they start with.
use super::*;
use crate::triangle::{mrt, pass};
use crate::{Arithmetic, BlendMode, ColorLoad, RectClear, StorageLayout};
use std::sync::OnceLock;

/// The images that a pass draws into, at the locations of the outputs.
#[derive(Clone, Copy)]
pub struct DrawTargets<'a> {
    pub colors: &'a [Option<MrtColor<'a>>],
    pub depth: Option<DepthStencil<'a>>,
    /// Keep the depth and the stencil that are there.
    pub restore: bool,
    /// Zero or four.
    pub samples: u32,
}

/// Something that a pass does, in order.
pub enum PassOp<'a> {
    Draw {
        draw: ListDraw<'a>,
        /// For each target. The state of the draw does not decide on them.
        blend: &'a [BlendMode; 8],
        masks: [u8; 8],
    },
    /// Its own mask of colors has no meaning.
    Clear { clear: RectClear, masks: [u8; 8] },
}

/// One triangle that covers the whole target.
const POINTS: [[[f32; 2]; 3]; 1] = [[[-1., -1.], [3., -1.], [-1., 3.]]];
const COORDINATES: [[[f32; 2]; 3]; 1] = [[[0., 0.], [2., 0.], [0., 2.]]];
const REPLACE: [BlendMode; 8] = [BlendMode::Replace; 8];
/// The same by a shader, which can leave out channels of any format.
const BY_SHADER: [BlendMode; 8] = [BlendMode::Arithmetic(Arithmetic::REPLACE); 8];

/// Programs that write a texture or a constant to one of the outputs.
fn program(slot: usize, copy: bool) -> io::Result<&'static Program> {
    use g31_compiler::graphics::{
        compile_general_shader, compile_sampled_fragment, compile_uv_vertex, link_with_targets,
    };
    static PROGRAMS: [[OnceLock<Program>; 8]; 2] = [const { [const { OnceLock::new() }; 8] }; 2];
    let cell = &PROGRAMS[usize::from(copy)][slot];
    if let Some(program) = cell.get() {
        return Ok(program);
    }
    let shaders = if copy {
        compile_uv_vertex(pass::COPY_VERTEX)
            .and_then(|v| Ok((v, compile_sampled_fragment(pass::COPY_FRAGMENT)?)))
    } else {
        compile_general_shader(ShaderStage::Vertex, pass::CLEAR_VERTEX).and_then(|v| {
            let mut fragment = compile_general_shader(ShaderStage::Fragment, pass::CLEAR_FRAGMENT)?;
            fragment.require_fp32_blend();
            Ok((v, fragment))
        })
    };
    let (mut vertex, mut fragment) = shaders.map_err(io::Error::other)?;
    vertex.enable_fast_opt();
    fragment.enable_fast_opt();
    let program = link_with_targets(&vertex, &fragment, 0, &[("color", slot as u32)])
        .map_err(io::Error::other)?;
    Ok(cell.get_or_init(|| program))
}

/// Brings what an image has into the tiles.
struct Load {
    program: &'static Program,
    image: SampledImage,
    state: RasterState,
    masks: [u8; 8],
}

impl DrawTargets<'_> {
    /// Whether draws can bring what the images have into the tiles.
    fn loads_directly(&self) -> bool {
        let one = self.samples == 0;
        let planes = |buffer: &Buffer| one || buffer.storage_layout() == StorageLayout::Linear;
        self.colors.iter().flatten().all(|c| match c.load {
            ColorLoad::Clear(_) => true,
            ColorLoad::Keep => planes(c.target.buffer),
            ColorLoad::From(_) | ColorLoad::FromAt(..) => false,
        }) && self.depth.is_none_or(|z| !self.restore || planes(z.buffer))
    }
}

/// What a pass has to read before its first draw, in order.
fn loads(device: &Device, targets: &DrawTargets<'_>, frame: &Frame) -> io::Result<Vec<Load>> {
    let mut loads = Vec::new();
    // Each sample has a plane of its own. A fragment reads the very pixel that
    // it writes, and the tile is stored later.
    let planes = frame.mode.color_planes();
    let sample = |state: RasterState, plane: u32| RasterState {
        sample_mask: if planes == 1 { u16::MAX } else { 1 << plane },
        ..state
    };
    for (slot, color) in targets.colors.iter().enumerate() {
        let Some(color) = color else {
            continue;
        };
        match color.load {
            ColorLoad::Clear(_) => {}
            ColorLoad::Keep => {
                let target = color.target;
                let format = frame.formats[slot];
                let step = if planes == 1 {
                    0
                } else {
                    pass::plane_bytes(target.size, target.stride, format.bytes_per_pixel())?
                };
                let program = match format {
                    crate::TargetFormat::Raw(raw) => pass::raw_copy(slot, raw.class())?,
                    _ => program(slot, true)?,
                };
                for plane in 0..planes {
                    let at = color.offset as u32 + plane * step;
                    loads.push(Load {
                        program,
                        image: target.load_view_target_format(device, at, format)?,
                        state: sample(RasterState::default(), plane),
                        masks: [15; 8],
                    });
                }
            }
            ColorLoad::From(_) | ColorLoad::FromAt(..) => {
                return Err(invalid("a color from another image"));
            }
        }
    }
    if targets.restore {
        let depth = targets
            .depth
            .ok_or_else(|| invalid("missing MRT depth attachment"))?;
        let step = pass::plane_bytes(frame.size, depth.stride, depth.format.bytes())?;
        for plane in 0..planes {
            let offset = depth.offset + plane * step;
            let depth = DepthStencil { offset, ..depth };
            // Some of these programs have a color as well.
            let all = device.depth_loads(&depth, frame.size, true)?.into_iter();
            loads.extend(all.map(|load| Load {
                program: load.program,
                image: load.image,
                state: sample(load.state, plane),
                masks: [0; 8],
            }));
        }
    }
    Ok(loads)
}

fn cover<'a>(
    program: &'a Program,
    uniforms: &'a [f32],
    texture: Option<&'a SampledImage>,
    state: RasterState,
) -> ListDraw<'a> {
    ListDraw::arrays(packed::TriangleArrays {
        program,
        uniforms,
        texture,
        state: state.into(),
        per_instance: 1,
        points: &POINTS,
        z: None,
        uv: texture.map(|_| &COORDINATES[..]),
        colors: None,
        extra: None,
    })
}

/// A draw without any effect. The frame clears its targets, but only a chain
/// of jobs makes the list of what is in the tiles.
pub(super) fn nothing() -> io::Result<ListDraw<'static>> {
    let state = RasterState {
        color_mask: 0,
        ..Default::default()
    };
    Ok(cover(program(0, false)?, &[0.; 4], None, state))
}

/// A draw of the driver in a pass with several targets.
struct Cover<'a> {
    draw: ListDraw<'a>,
    blend: &'static [BlendMode; 8],
    masks: [u8; 8],
}

impl<'a> Cover<'a> {
    fn call(&'a self) -> Call<'a> {
        Call::new(&self.draw).to(self.blend, self.masks)
    }

    /// One draw for each target that a clear writes, as a shader writes the
    /// color to one of them. The first one takes care of depth and stencil.
    fn clear(
        frame: &Frame,
        clear: &RectClear,
        masks: [u8; 8],
        color: &'a [f32; 4],
        all: &mut Vec<Self>,
    ) -> io::Result<()> {
        let mut clear = RectClear {
            color_mask: 15,
            ..*clear
        };
        let has_depth = frame.depth.is_some();
        for slot in (0..frame.count).filter(|&slot| frame.writes(slot, masks[slot])) {
            all.push(Self {
                draw: cover(program(slot, false)?, color, None, clear.state(has_depth)?),
                blend: match clear.blend(slot, masks[slot]) {
                    BlendMode::Replace => &REPLACE,
                    _ => &BY_SHADER,
                },
                masks,
            });
            (clear.depth, clear.stencil) = (None, None);
        }
        if clear.depth.is_some() || clear.stencil.is_some() {
            all.push(Self {
                draw: cover(program(0, false)?, color, None, clear.state(true)?),
                blend: &REPLACE,
                masks: [0; 8],
            });
        }
        Ok(())
    }
}

impl Device {
    /// Whether `submit_ops` can do `ops` with `targets`.
    pub fn accepts_ops(&self, targets: &DrawTargets<'_>, ops: &[PassOp<'_>]) -> bool {
        self.direct()
            && targets.loads_directly()
            && accepts(ops.iter().filter_map(|op| match op {
                PassOp::Draw { draw, .. } => Some(Call::new(draw)),
                PassOp::Clear { .. } => None,
            }))
    }

    /// Do `ops`, which `accepts_ops` has seen, with `targets`.
    pub fn submit_ops(
        &self,
        targets: &DrawTargets<'_>,
        ops: &[PassOp<'_>],
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let found = self.try_submit_ops(targets, ops, waits)?;
        found.ok_or_else(|| invalid("operations for another encoder"))
    }

    /// The same for some that nobody has looked at. None if they need another
    /// path.
    pub fn try_submit_ops(
        &self,
        targets: &DrawTargets<'_>,
        ops: &[PassOp<'_>],
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        if !self.direct() || !targets.loads_directly() {
            return Ok(None);
        }
        let checked = mrt::Pass::new(
            self,
            targets.colors,
            targets.depth,
            targets.restore,
            targets.samples,
            &[],
        )?;
        let frame = Frame::several(&checked);
        let loads = loads(self, targets, &frame)?;
        let colors: Vec<[f32; 4]> = ops
            .iter()
            .filter_map(|op| match op {
                PassOp::Clear { clear, .. } => Some(clear.color.to_floats()),
                PassOp::Draw { .. } => None,
            })
            .collect();
        let mut start = Vec::with_capacity(loads.len());
        for load in &loads {
            start.push(Cover {
                draw: cover(load.program, &[], Some(&load.image), load.state),
                blend: &REPLACE,
                masks: load.masks,
            });
        }
        // The draws of all clears, and how many each of them has.
        let (mut clears, mut ends) = (Vec::new(), Vec::new());
        let each = ops.iter().filter_map(|op| match op {
            PassOp::Clear { clear, masks } => Some((clear, *masks)),
            PassOp::Draw { .. } => None,
        });
        for ((clear, masks), color) in each.zip(&colors) {
            Cover::clear(&frame, clear, masks, color, &mut clears)?;
            ends.push(clears.len());
        }
        let nothing = Cover {
            draw: nothing()?,
            blend: &REPLACE,
            masks: [0; 8],
        };
        let all = || {
            let mut from = 0;
            let mut ends = ends.iter();
            let (clears, start) = (&clears, &start);
            let ops = ops.iter().flat_map(move |op| {
                let (draw, of_clear) = match op {
                    PassOp::Draw { draw, blend, masks } => {
                        (Some(Call::new(draw).to(blend, *masks)), 0..0)
                    }
                    PassOp::Clear { .. } => {
                        let end = ends.next().copied().unwrap_or(from);
                        (None, std::mem::replace(&mut from, end)..end)
                    }
                };
                let of_clear = clears[of_clear].iter().map(Cover::call);
                draw.into_iter().chain(of_clear)
            });
            start.iter().map(Cover::call).chain(ops)
        };
        let empty = all().next().is_none();
        let all = || all().chain(empty.then(|| nothing.call()));
        let room = expected(all());
        let mut pass = Encoder::new(self, frame, waits.queries, room, Pooled::new(self))?;
        for call in all() {
            if !pass.draw(&call)? {
                return Ok(None);
            }
        }
        let colors = targets.colors.iter().flatten().map(|c| c.target.buffer);
        let written: Vec<&Buffer> = colors.chain(targets.depth.map(|z| z.buffer)).collect();
        pass.submit(&written, None, waits).map(Some)
    }
}
