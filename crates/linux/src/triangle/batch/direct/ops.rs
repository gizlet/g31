//! The images that a pass draws into, and the draws of the driver that it starts with.
use super::*;
use crate::triangle::pass;
use crate::{Arithmetic, BlendMode, ColorLoad, RectClear, StorageLayout};
use std::sync::OnceLock;

/// The images that a pass draws into, at the locations of the outputs.
#[derive(Clone, Copy, Default)]
pub struct DrawTargets<'a> {
    pub size: [u32; 2],
    pub colors: &'a [Option<MrtColor<'a>>],
    pub depth: Option<DepthStencil<'a>>,
    /// Keep the depth and the stencil that are there.
    pub restore: bool,
    /// Nobody asks for the stencil beside a depth that is kept.
    pub only_depth: bool,
    /// The only pixels whose depth some draw looks at, if the pass does not store it.
    pub depth_area: Option<[i32; 4]>,
    /// Zero or four.
    pub samples: u32,
    /// Where the mean of the four samples of the only color goes. Neither they nor the depth are
    /// in memory afterwards.
    pub resolve: Option<(ColorAttachment<'a>, u64)>,
    pub opts: packed::ListSubmitOpts,
}

/// A draw that says for each target what happens to the color. Its state does
/// not decide on that.
pub struct RoutedDraw<'a> {
    pub draw: ListDraw<'a>,
    pub blend: &'a [BlendMode; 8],
    pub masks: [u8; 8],
}

impl Calls for [RoutedDraw<'_>] {
    fn count(&self) -> usize {
        self.len()
    }
    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        let draws = self[range].iter();
        draws.map(|draw| Call::new(&draw.draw).to(draw.blend, draw.masks))
    }
}

/// A clear between the draws of a pass.
pub struct PassClear {
    /// The number of draws in front of it.
    pub behind: usize,
    /// Its own mask of colors has no meaning.
    pub clear: RectClear,
    pub masks: [u8; 8],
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

impl Load {
    fn cover(&self) -> Cover<'_> {
        Cover {
            draw: cover(self.program, &[], Some(&self.image), self.state),
            blend: &REPLACE,
            masks: self.masks,
        }
    }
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
fn loads(device: &Device, targets: &DrawTargets<'_>, frame: &Frame<'_>) -> io::Result<Vec<Load>> {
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
                let step = if planes == 1 {
                    0
                } else {
                    let texel = color.format.bytes_per_pixel();
                    pass::plane_bytes(target.size, target.stride, texel)?
                };
                let program = match color.format {
                    crate::TargetFormat::Raw(raw) => pass::raw_copy(slot, raw.class())?,
                    _ => program(slot, true)?,
                };
                for plane in 0..planes {
                    let at = color.offset as u32 + plane * step;
                    loads.push(Load {
                        program,
                        image: target.load_view_target_format(device, at, color.format)?,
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
    // An area without any pixel has no place either.
    let area = targets.depth_area.filter(|_| !targets.opts.store_zs);
    if targets.restore && area != Some([0; 4]) {
        let depth = targets
            .depth
            .ok_or_else(|| invalid("a pass without the depth that it restores"))?;
        let step = pass::plane_bytes(frame.size, depth.stride, depth.format.bytes())?;
        for plane in 0..planes {
            let offset = depth.offset + plane * step;
            let depth = DepthStencil { offset, ..depth };
            // Some of these programs have a color as well.
            let all = device.depth_loads(&depth, frame.size, !targets.only_depth)?;
            let all = all.into_iter();
            loads.extend(all.map(|load| Load {
                program: load.program,
                image: load.image,
                state: RasterState {
                    scissor: area,
                    ..sample(load.state, plane)
                },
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

/// A draw of the driver.
struct Cover<'a> {
    draw: ListDraw<'a>,
    blend: &'static [BlendMode; 8],
    masks: [u8; 8],
}

impl<'a> Cover<'a> {
    fn call(&self) -> Call<'_> {
        Call::new(&self.draw).to(self.blend, self.masks)
    }

    /// One draw for each target that a clear writes, as a shader writes the
    /// color to one of them. The first one takes care of depth and stencil.
    fn clear(
        frame: &Frame<'_>,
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
        let written = (0..frame.count()).filter(|&slot| frame.writes(slot, masks[slot]) != 0);
        for slot in written {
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

/// The draws and the clears of a pass in their order.
struct Ops<'a, C: ?Sized> {
    /// The clears with their places among all.
    clears: Vec<(usize, Cover<'a>)>,
    draws: &'a C,
}

impl<'a, C: Calls + ?Sized> Ops<'a, C> {
    /// `colors` are those of the clears.
    fn new(
        frame: &Frame<'_>,
        draws: &'a C,
        clears: &[PassClear],
        colors: &'a [[f32; 4]],
    ) -> io::Result<Self> {
        let mut covers = Vec::with_capacity(clears.len());
        let mut places = Vec::with_capacity(clears.len());
        for (clear, color) in clears.iter().zip(colors) {
            let PassClear { behind, .. } = *clear;
            Cover::clear(frame, &clear.clear, clear.masks, color, &mut covers)?;
            places.extend(places.len() + behind..covers.len() + behind);
        }
        Ok(Self {
            clears: places.into_iter().zip(covers).collect(),
            draws,
        })
    }

    /// Ranges of them that are not too large for a pass each, if such a pass has so many other
    /// draws. None if the encoder has no form for one of them.
    fn cut(&self, others: usize) -> Option<Vec<Range<usize>>> {
        let most = MAX_DRAWS - others;
        let count = self.count();
        let mut parts = Vec::new();
        let (mut start, mut primitives) = (0, others);
        let mut last: Option<Facts<'_>> = None;
        for (at, call) in self.range(0..count).enumerate() {
            let facts = match last.filter(|f| std::ptr::eq(f.program, call.program)) {
                Some(facts) => facts,
                None => Facts::of(call.program)?,
            };
            last = Some(facts);
            let own = call.vertices.primitives(&facts, call.state)?;
            let full = at - start == most || primitives + own > packed::MAX_MESH_PASS_TRIANGLES;
            if full && at != start {
                parts.push(start..at);
                (start, primitives) = (at, others);
            }
            primitives += own;
        }
        parts.push(start..count);
        Some(parts)
    }
}

impl<C: Calls + ?Sized> Calls for Ops<'_, C> {
    fn count(&self) -> usize {
        self.clears.len() + self.draws.count()
    }

    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        let in_front = |place| self.clears.partition_point(|(at, _)| *at < place);
        let [from, to] = [range.start, range.end].map(in_front);
        let mut clears = self.clears[from..to].iter().peekable();
        let mut draws = self.draws.range(range.start - from..range.end - to);
        range.filter_map(move |place| match clears.next_if(|(at, _)| *at == place) {
            Some((_, clear)) => Some(clear.call()),
            None => draws.next(),
        })
    }
}

/// Some of them that follow each other, behind what brings the images into the tiles.
struct Part<'a, C: ?Sized> {
    loads: &'a [Cover<'a>],
    ops: &'a Ops<'a, C>,
    range: Range<usize>,
}

impl<C: Calls + ?Sized> Calls for Part<'_, C> {
    fn count(&self) -> usize {
        self.loads.len() + self.range.len()
    }

    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        let loads = self.loads.len();
        let first = &self.loads[range.start.min(loads)..range.end.min(loads)];
        let behind = |at: usize| self.range.start + at.saturating_sub(loads);
        let others = self.ops.range(behind(range.start)..behind(range.end));
        first.iter().map(Cover::call).chain(others)
    }
}

/// Whether the picture that the only target has can come into the tiles without a draw. The
/// hardware reads it then in each tile that a draw reaches, before all of them. That is best as
/// long as none of them hides it. What a draw brings can be hidden, and is not read then.
fn loads_by_frame<C: Calls + ?Sized>(targets: &DrawTargets<'_>, draws: &C) -> bool {
    /// It takes time to look at more of them.
    const MOST: usize = 16;
    let hides = |call: Call<'_>| {
        let s = call.state;
        let (blend, mask) = match &call.route {
            Some(route) => (route.blend[0], route.masks[0]),
            None => (s.blend, s.color_mask),
        };
        mask == 15
            && blend == BlendMode::Replace
            && !(s.alpha_to_coverage || s.alpha_to_one)
            && s.sample_mask == u16::MAX
            && !call.program.may_discard()
    };
    let [Some(color)] = targets.colors else {
        return false;
    };
    let count = draws.count();
    color.load.is_keep()
        && targets.samples == 0
        && targets.depth.is_none()
        && !matches!(color.format, crate::TargetFormat::Raw(_))
        && (1..=MOST).contains(&count)
        && !draws.range(0..count).any(hides)
}

impl Device {
    /// Whether OpenGL uses this encoder in the process, and it can do these draws with `targets`.
    pub fn accepts_ops<C: Calls + ?Sized>(&self, targets: &DrawTargets<'_>, draws: &C) -> bool {
        self.direct() && targets.loads_directly() && accepts(draws.range(0..draws.count()))
    }

    /// Do `draws`, which `accepts_ops` has seen.
    pub fn submit_ops<C: Calls + ?Sized>(
        &self,
        targets: &DrawTargets<'_>,
        draws: &C,
        clears: &[PassClear],
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let fence = self.try_submit_ops(targets, draws, clears, waits)?;
        fence.ok_or_else(|| invalid("operations for another encoder"))
    }

    /// Do `draws` with `targets`. The `clears` between them are in their order. None if they need
    /// another path, which is the only answer where the images cannot be resolved this way.
    pub fn try_submit_ops<C: Calls + ?Sized>(
        &self,
        targets: &DrawTargets<'_>,
        draws: &C,
        clears: &[PassClear],
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        if self.1.trace.is_some() || !targets.loads_directly() {
            return Ok(None);
        }
        let frame = Frame::new(self, targets)?;
        let colors = clears.iter().map(|c| c.clear.color.to_floats());
        let colors: Vec<[f32; 4]> = colors.collect();
        let ops = Ops::new(&frame, draws, clears, &colors)?;
        let all = 0..ops.count();
        Ok(match self.submit_part(targets, frame, &ops, all, waits)? {
            Tried::Done(fence) => Some(fence),
            Tried::Refused => None,
            // Nobody else can go on with samples that are not in memory.
            Tried::TooLarge if targets.resolve.is_some() => None,
            Tried::TooLarge => self.submit_in_parts(targets, &ops, waits)?,
        })
    }

    /// Do those of the range.
    fn submit_part<C: Calls + ?Sized>(
        &self,
        targets: &DrawTargets<'_>,
        frame: Frame<'_>,
        ops: &Ops<'_, C>,
        range: Range<usize>,
        waits: PassWaits<'_>,
    ) -> io::Result<Tried<Fence>> {
        let mut loads = loads(self, targets, &frame)?;
        let part = Part {
            loads: &[],
            ops,
            range,
        };
        let preload = match loads_by_frame(targets, &part) {
            true => loads.pop(),
            false => None,
        };
        let covers: Vec<Cover<'_>> = loads.iter().map(Load::cover).collect();
        let only_draws = covers.is_empty() && ops.clears.is_empty();
        let checksums = frame.checksums().filter(|_| only_draws);
        let part = Part {
            loads: &covers,
            ..part
        };
        let preload = preload.as_ref().map(|load| (load.program, &load.image));
        self.submit_calls(frame, preload, &part, checksums, waits)
    }

    /// Do the same with several passes, each of which goes on with what the one before leaves.
    fn submit_in_parts<C: Calls + ?Sized>(
        &self,
        targets: &DrawTargets<'_>,
        ops: &Ops<'_, C>,
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        /// The draws that bring all images into the tiles, each sample by its own.
        const LOADS: usize = 64;
        const TIME: std::time::Duration = std::time::Duration::from_secs(5);
        let Some(ranges) = ops.cut(LOADS) else {
            return Ok(None);
        };
        let mut kept = targets.colors.to_vec();
        for color in kept.iter_mut().flatten() {
            if !color.target.buffer.is_unseen() {
                color.load = ColorLoad::Keep;
            }
        }
        let count = ranges.len();
        let mut last: Option<Fence> = None;
        for (i, range) in ranges.into_iter().enumerate() {
            let opts = packed::ListSubmitOpts {
                store_zs: i + 1 < count || targets.opts.store_zs,
                allow_crc: false,
                ..targets.opts
            };
            let mut targets = DrawTargets { opts, ..*targets };
            let before: Vec<&Fence> = last.iter().collect();
            let mut waits = waits;
            if !before.is_empty() {
                (targets.colors, targets.restore) = (&kept, targets.depth.is_some());
                (targets.only_depth, targets.depth_area) = (false, None);
                (waits.fragment, waits.deferred) = (&before, None);
            }
            let frame = Frame::new(self, &targets);
            let done = frame.and_then(|f| self.submit_part(&targets, f, ops, range, waits));
            let failed = match done {
                Ok(Tried::Done(fence)) => {
                    last = Some(fence);
                    continue;
                }
                Ok(_) => None,
                Err(e) => Some(e),
            };
            // Who gets no fence takes the images for free.
            return match (last, failed) {
                (Some(last), failed) => {
                    last.wait(TIME)?;
                    Err(failed.unwrap_or_else(|| invalid("a part of a pass was refused")))
                }
                (None, Some(e)) => Err(e),
                (None, None) => Ok(None),
            };
        }
        Ok(last)
    }
}
