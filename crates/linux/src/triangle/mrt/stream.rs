//! Validate the full stream before taking a snapshot. Each split is an
//! operation boundary and preserves every live color and depth sample.
use super::super::batch::blends;
use super::super::pass::stream::{Identity, Kind, Position, StreamCursor};
use super::*;
use frame::Plane;

#[derive(Clone, Copy)]
struct Budget {
    active: u8,
    opaque: u8,
    depth: bool,
    first: usize,
    next: usize,
    mode: SampleMode,
}
const _: () = assert!(MAX_BATCH_DRAWS >= 2 * (4 * (8 + depths::MOST) + 8));

// Each JS1 patch handles 64 consecutive compacted GS primitives. Bound
// the number of commands without merging across changes to any of the
// ten VS push words used by batch::indirect::Schedule. The final four
// words are constant. A scissor can change the depth of points and lines.
const PATCH_LANES: usize = 64;
const _: () = assert!(MAX_GS_PATCHES < 32);

#[derive(Default)]
struct Patches<'a> {
    last: Option<(&'a crate::Expanded<'a>, u32, &'a RasterState)>,
    lanes: usize,
    count: usize,
}
impl<'a> Patches<'a> {
    fn admit(&mut self, op: &'a MrtOp<'a>) -> bool {
        let prior = self.last.take();
        let MrtOp::Expanded {
            draw,
            source,
            triangle,
            ..
        } = op
        else {
            return true;
        };
        if source.indirect().is_none() {
            return true;
        }
        let state = &draw.state;
        let consecutive = self.lanes < PATCH_LANES
            && prior.is_some_and(|(old, index, prev)| {
                std::ptr::eq(old,*source) && index.checked_add(1)==Some(*triangle)
                // The hardware scheduler compares its vertex offsets as f32.
                && *triangle <= (1 << 24) / state.primitive.vertices() as u32
                && state.viewport==prev.viewport && state.flip_y==prev.flip_y
                && state.scissor==prev.scissor
                && state.depth_range.map(f32::to_bits)==prev.depth_range.map(f32::to_bits)
            });
        if !consecutive {
            if self.count == MAX_GS_PATCHES {
                return false;
            }
            self.count += 1;
            self.lanes = 0;
        }
        self.last = Some((*source, *triangle, state));
        self.lanes += 1;
        true
    }
}

fn written(masks: [u8; 8]) -> u8 {
    masks
        .into_iter()
        .enumerate()
        .fold(0, |bits, (i, m)| bits | (u8::from(m != 0) << i))
}

impl Budget {
    fn draws(self, op: &MrtOp<'_>) -> io::Result<usize> {
        let masks = match op {
            MrtOp::Draw { masks, .. }
            | MrtOp::Expanded { masks, .. }
            | MrtOp::Clear { masks, .. } => *masks,
        };
        if masks.iter().any(|m| *m > 15) {
            return Err(invalid("invalid indexed color mask"));
        }
        let masks = writable(masks, self.opaque);
        match op {
            MrtOp::Draw { blend, .. } | MrtOp::Expanded { blend, .. } => {
                let draw = op.raster()?;
                let active = self.active & written(masks);
                let colors = blends::indexed(draw.draw.program, active, masks, blend);
                blends::validate(draw.draw.program, &colors, active)?;
                draw.state
                    .validate_raster(draw.draw.triangle.size, self.depth)
                    .map_err(|_| invalid("invalid MRT draw raster state"))?;
                Ok(op.slots())
            }
            MrtOp::Clear { clear, .. } => {
                clear.state(self.depth)?;
                let zs = clear.depth.is_some() || clear.stencil.is_some();
                let writes = (written(masks) & self.active).count_ones() as usize;
                Ok(2 * writes.max(usize::from(zs)))
            }
        }
    }
    fn validate(self, ops: &[MrtOp<'_>], barriers: &[usize]) -> io::Result<()> {
        // The first send can already publish snapshot copies and write
        // all attachments. Reject an invalid tail before any such work.
        let total = ops.len();
        if barriers.last().is_some_and(|&end| end > total)
            || barriers.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid("invalid MRT blend barrier order or range"));
        }
        for op in ops {
            self.draws(op)?;
        }
        Ok(())
    }

    fn cut(
        self,
        ops: &[MrtOp<'_>],
        barriers: &[usize],
        continued: bool,
        pos: &mut Position,
        stepping: bool,
    ) -> io::Result<(std::ops::Range<usize>, usize)> {
        let mut draws = if continued { self.next } else { self.first };
        let mut end = 0;
        let mut code = blends::CodeBudget::default();
        let mut patches = Patches::default();
        // A leading barrier at zero submits the initial load alone.
        // Track its consumption separately from the operation index.
        let start = pos.at;
        let stop = barriers.get(pos.barrier).copied().unwrap_or(ops.len());
        if stop < start || stop > ops.len() || continued && stop == start {
            return Err(invalid("invalid MRT continuation boundary"));
        }
        let limit = stop - start;
        for op in &ops[start..stop] {
            let cost = self.draws(op)?;
            if draws + cost > MAX_BATCH_DRAWS || stepping && !patches.admit(op) {
                break;
            }
            if let MrtOp::Draw { blend, masks, .. } | MrtOp::Expanded { blend, masks, .. } = op {
                let draw = op.raster()?;
                if !code.admit(
                    &draw,
                    blends::indexed(
                        draw.draw.program,
                        self.active,
                        writable(*masks, self.opaque),
                        blend,
                    ),
                    self.mode,
                )? {
                    break;
                }
            }
            draws += cost;
            end += 1;
            // Keep temporary uniforms bounded even on colorless clears.
            if end == MAX_BATCH_DRAWS {
                break;
            }
        }
        if end == 0 && limit != 0 {
            return Err(invalid("insufficient MRT batch space"));
        }

        if end == limit && pos.barrier < barriers.len() {
            pos.barrier += 1;
        }
        pos.at += end;
        Ok((start..pos.at, draws))
    }

    fn run<F>(
        self,
        ops: &[MrtOp<'_>],
        inputs: &[&F],
        barriers: &[usize],
        mut wait: impl FnMut(&F) -> io::Result<()>,
        mut send: impl FnMut(&[MrtOp<'_>], bool, usize, &[&F]) -> io::Result<F>,
    ) -> io::Result<F> {
        self.validate(ops, barriers)?;
        let mut prior = None;
        let mut position = Position::default();
        loop {
            let (range, draws) = self.cut(ops, barriers, prior.is_some(), &mut position, false)?;
            let batch = &ops[range];
            let ready = if let Some(previous) = &prior {
                wait(previous)?;
                send(batch, true, draws, &[previous])?
            } else {
                send(batch, false, draws, inputs)?
            };
            if position.at == ops.len() {
                return Ok(ready);
            }
            prior = Some(ready);
        }
    }
}

pub(in crate::triangle) struct Pass<'a> {
    pub colors: &'a [Option<MrtColor<'a>>],
    pub primary: MrtColor<'a>,
    pub depth: Option<DepthStencil<'a>>,
    pub mode: SampleMode,
    pub frame: Frame,
    budget: Budget,
}
/// What a pass draws into, or what one of its images takes up.
pub(in crate::triangle) struct Span<'a> {
    buffer: &'a Buffer,
    bytes: std::ops::Range<u64>,
}
impl Span<'_> {
    /// Images can share a buffer, but none of its bytes.
    pub fn meets(&self, other: &Self) -> bool {
        let [a, b] = [self.buffer, other.buffer];
        if a.handle() != b.handle() {
            return a.shares_image(b);
        }
        // A compressed image takes up the whole buffer.
        a.is_afbc() || self.bytes.start < other.bytes.end && other.bytes.start < self.bytes.end
    }
}

fn aliases_attachment(
    colors: &[Option<MrtColor<'_>>],
    depth: Option<DepthStencil<'_>>,
    bo: &Buffer,
) -> bool {
    colors
        .iter()
        .flatten()
        .any(|c| c.target.buffer.handle() == bo.handle())
        || depth.is_some_and(|z| z.buffer.handle() == bo.handle())
}

/// Check where an image of a pass is.
pub(in crate::triangle) fn check<'a>(
    device: &Device,
    target: ColorAttachment<'a>,
    at: u64,
    bytes_per_pixel: u32,
    mode: SampleMode,
) -> io::Result<Span<'a>> {
    let offset = u32::try_from(at).map_err(io::Error::other)?;
    target.validate_texels(device, offset, bytes_per_pixel)?;
    let plane_bytes = if target.buffer.is_afbc() {
        g31_bifrost::afbc_tiled_layout(target.size, bytes_per_pixel)
            .map_err(io::Error::other)?
            .total_bytes
    } else {
        crate::triangle::pass::plane_bytes(target.stored(), target.stride, bytes_per_pixel)?
    };
    let bytes = plane_bytes
        .checked_mul(mode.color_planes())
        .ok_or_else(|| invalid("MRT plane exceeds the GPU address space"))?;
    let end = at + u64::from(bytes);
    let known = target.buffer.transfer_data() || target.buffer.is_unseen();
    if !known || end > target.buffer.size() {
        return Err(invalid("invalid MRT storage"));
    }
    Ok(Span {
        buffer: target.buffer,
        bytes: at..end,
    })
}

impl<'a> Pass<'a> {
    /// Check the images that a pass draws into, and `ops`.
    pub(in crate::triangle) fn new(
        device: &Device,
        colors: &'a [Option<MrtColor<'a>>],
        depth: Option<DepthStencil<'a>>,
        restore: bool,
        samples: u32,
        ops: &[MrtOp<'_>],
    ) -> io::Result<Self> {
        if colors.len() > 8 || restore && depth.is_none() {
            return Err(invalid("invalid MRT restore or slot count"));
        }
        let mode = match samples {
            0 => SampleMode::Single,
            4 => SampleMode::Layered4,
            _ => return Err(invalid("unsupported MRT sample count")),
        };
        let n = mode.color_planes() as usize;
        let primary = colors
            .iter()
            .flatten()
            .next()
            .copied()
            .ok_or_else(|| invalid("MRT requires a color attachment"))?;
        let size = primary.target.size;
        let mut frame = Frame {
            extent: size,
            count: colors.len(),
            slots: [None; 8],
        };
        let feedback = |bo: &Buffer| aliases_attachment(colors, depth, bo);
        let mut spans: Vec<Span<'_>> = Vec::with_capacity(9);
        let mut add = |span: Span<'a>| {
            if spans.iter().any(|old| old.meets(&span)) {
                return Err(invalid("images of a pass overlap"));
            }
            spans.push(span);
            Ok(())
        };
        let mut seeds = n * usize::from(restore);
        for (i, slot) in colors.iter().copied().enumerate() {
            let Some(MrtColor {
                target,
                offset,
                opaque,
                format,
                load,
            }) = slot
            else {
                continue;
            };
            let texel = format.bytes_per_pixel();
            add(check(device, target, offset, texel, mode)?)?;
            if target.size != size {
                return Err(invalid("images of a pass differ in size"));
            }
            let clear = match load {
                ColorLoad::Clear(value) => value,
                ColorLoad::Keep => {
                    seeds += n;
                    ClearColor::default()
                }
                ColorLoad::From(src) | ColorLoad::FromAt(src, _) => {
                    let at = if let ColorLoad::FromAt(_, at) = load {
                        at
                    } else {
                        0
                    };
                    let texel = src.buffer.target_format().bytes_per_pixel();
                    check(device, src, u64::from(at), texel, SampleMode::Single)?;
                    if src.size != size || feedback(src.buffer) {
                        return Err(invalid("MRT import feedback or extent"));
                    }
                    seeds += 1;
                    ClearColor::default()
                }
            };
            frame.slots[i] = Some(Plane {
                mapping: target.buffer.mapping(),
                offset: offset as u32,
                stride: target.stride,
                bgra: target.bgra,
                opaque,
                format,
                layout: target.buffer.storage_layout(),
                clear,
            });
        }
        if let Some(z) = depth {
            if !(0.0..=1.0).contains(&z.clear_depth) {
                return Err(invalid("invalid MRT depth clear"));
            }
            if z.format != crate::DepthFormat::D24S8 {
                depths::validate(device, z, size)?;
                if ops.iter().any(|op| match op {
                    MrtOp::Draw { draw, .. } | MrtOp::Expanded { draw, .. } => {
                        !depths::valid_draw(z.format, draw)
                    }
                    MrtOp::Clear { clear, .. } => {
                        clear.stencil.is_some() && !z.format.has_stencil()
                    }
                }) {
                    return Err(invalid("invalid MRT depth or stencil operation"));
                }
            }
            let plane = ColorAttachment {
                buffer: z.buffer,
                stride: z.stride,
                size,
                bgra: false,
            };
            add(check(
                device,
                plane,
                z.offset.into(),
                z.format.bytes(),
                mode,
            )?)?;
        }
        let active = frame.active();
        let budget = Budget {
            active,
            opaque: frame.opaque(),
            mode,
            depth: depth.is_some(),
            first: 2 * seeds,
            next: 2
                * n
                * (active.count_ones() as usize + depth.map_or(0, |z| depths::loads(z.format))),
        };
        let mut pass = Self {
            colors,
            primary,
            depth,
            mode,
            frame,
            budget,
        };
        pass.validate_ops(device, ops)?;
        Ok(pass)
    }
    fn validate_ops(&mut self, device: &Device, ops: &[MrtOp<'_>]) -> io::Result<()> {
        let frame = &mut self.frame;
        let size = frame.extent;
        let primary = self.primary;
        let colors = self.colors;
        let depth = self.depth;
        let feedback = |bo: &Buffer| aliases_attachment(colors, depth, bo);
        for op in ops {
            if let MrtOp::Expanded { source, .. } = op {
                source.check_device(device)?;
            }
            if !matches!(op, MrtOp::Clear { .. }) {
                let draw = op.raster()?;
                draw.check_query(device)?;
                let d = draw.draw;
                let t = d.triangle;
                if t.size != size
                    || t.stride != primary.target.stride
                    || !d.program.is_general() && t.points.iter().flatten().any(|v| !v.is_finite())
                    || d.program.uniform_words() != d.uniforms.len()
                    || !super::super::raster::pair::matches_views(
                        d.program,
                        draw.texture.map_or(0, |image| image.view_count()),
                    )
                    || !super::super::texel::matches_image(
                        d.program,
                        draw.texture.map(|image| image.info),
                    )
                    || d.program.restores_depth()
                {
                    return Err(invalid("incompatible MRT geometry or shader"));
                }
                draw.validate_extra()?;
                vertex_bindings(d.program, &draw.state)?;
                if let Some(image) = draw.texture {
                    image.validate(device)?;
                    if image.views().any(|view| {
                        feedback(&view.buffer) || view.source.as_ref().is_some_and(feedback)
                    }) {
                        return Err(invalid("MRT attachment sampled by the same draw pass"));
                    }
                }
                // A shader can still export an unbound trailing location.
                // Allocate its disabled RSD slot and corresponding FBD hole.
                frame.count = frame
                    .count
                    .max(8 - d.program.output_mask().leading_zeros() as usize);
            }
        }
        Ok(())
    }
}

impl Device {
    /// Render up to eight logical RGBA outputs in a single geometry pass.
    /// Slots retain their physical indices, including leading holes. A Keep
    /// load preserves every layer while From/FromAt import one single plane.
    /// Pass samples=0 for single-sample storage or 4 for layered attachments.
    ///
    /// Keep sources stable and all outputs exclusive until the final fence.
    /// An error can follow an accepted prefix. Do not replay the stream.
    pub fn render_pass_streamed_mrt(
        &self,
        colors: &[Option<MrtColor<'_>>],
        ops: &[MrtOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        samples: u32,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_streamed_mrt_ordered(colors, ops, depth, restore, samples, inputs, &[])
    }

    /// Separate dependent blends at strictly increasing operation indices.
    /// Zero seals the initial load and clear. A trailing position equal to
    /// ops.len() uses the existing final fence and emits no empty tail.
    #[allow(
        clippy::too_many_arguments,
        reason = "Same MRT contract with explicit blend barriers"
    )]
    pub fn render_pass_streamed_mrt_ordered(
        &self,
        colors: &[Option<MrtColor<'_>>],
        ops: &[MrtOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        samples: u32,
        inputs: &[&Fence],
        barriers: &[usize],
    ) -> io::Result<Fence> {
        self.render_pass_streamed_mrt_ordered_chained(
            colors,
            ops,
            depth,
            restore,
            samples,
            inputs,
            barriers,
            &[],
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_pass_streamed_mrt_ordered_chained(
        &self,
        colors: &[Option<MrtColor<'_>>],
        ops: &[MrtOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        samples: u32,
        inputs: &[&Fence],
        barriers: &[usize],
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.render_pass_streamed_mrt_ordered_chained_deferred(
            colors,
            ops,
            depth,
            restore,
            samples,
            inputs,
            barriers,
            fs_waits,
            None,
            owned_writes,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_pass_streamed_mrt_ordered_chained_deferred(
        &self,
        colors: &[Option<MrtColor<'_>>],
        ops: &[MrtOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        samples: u32,
        inputs: &[&Fence],
        barriers: &[usize],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
    ) -> io::Result<Fence> {
        let pass = Pass::new(self, colors, depth, restore, samples, ops)?;
        pass.budget.run(
            ops,
            inputs,
            barriers,
            |f| f.wait(Duration::from_secs(5)),
            |ops, continued, count, deps| {
                let waits: &[&Fence] = if continued { &[] } else { fs_waits };
                let wait_fn = if continued { None } else { fs_wait_fn };
                pass.submit(
                    self,
                    ops,
                    continued,
                    restore || continued && depth.is_some(),
                    count,
                    deps,
                    waits,
                    wait_fn,
                    owned_writes,
                    deferred_owned,
                )
            },
        )
    }
    /// Submit one ordered MRT segment. Supply the original operations
    /// and barriers on each call. Keep all attachments exclusive until
    /// the final fence succeeds and this returns None.
    #[allow(
        clippy::too_many_arguments,
        reason = "Same MRT contract with explicit continuation state"
    )]
    pub fn render_pass_step_mrt_ordered(
        &self,
        colors: &[Option<MrtColor<'_>>],
        ops: &[MrtOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        samples: u32,
        barriers: &[usize],
        cursor: &mut StreamCursor,
        previous: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        let kind = Kind::Mrt {
            samples,
            barriers: barriers.len(),
        };
        let key = Identity::new(self, kind, colors, depth, restore, ops.len());
        cursor.advance(key, previous, |pos, deps| {
            let continued = !deps.is_empty();
            let mut pass = Pass::new(
                self,
                colors,
                depth,
                restore,
                samples,
                if continued { &[] } else { ops },
            )?;
            if !continued {
                pass.budget.validate(ops, barriers)?;
                pos.slots = pass.frame.count;
            }
            let (range, count) = pass.budget.cut(ops, barriers, continued, pos, true)?;
            let batch = &ops[range];
            if continued {
                // Validate every rebuilt active draw. Preserve disabled
                // trailing exports first observed elsewhere in the pass.
                pass.validate_ops(self, batch)?;
                if pass.frame.count > pos.slots {
                    return Err(invalid("changed MRT export slots"));
                }
                pass.frame.count = pos.slots;
            }
            pass.submit(
                self,
                batch,
                continued,
                restore || continued && depth.is_some(),
                count,
                deps,
                &[],
                None,
                &[],
                None,
            )
        })
    }
}

#[cfg(test)]
mod steps;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BatchDraw, triangle::INPUT};
    fn operation(p: &Program) -> MrtOp<'_> {
        MrtOp::Draw {
            draw: RasterDraw {
                extra: None,
                occlusion: None,
                draw: BatchDraw {
                    program: p,
                    uniforms: &[0.; 4],
                    triangle: INPUT,
                },
                state: Default::default(),
                texture: None,
            },
            blend: &[BlendMode::Replace; 8],
            masks: [15; 8],
        }
    }
    #[test]
    fn images_of_a_pass_can_share_a_buffer_but_none_of_its_bytes() {
        use crate::{DepthFormat, MemoryKind, TargetFormat as Format, submit::faults};
        let device = faults::fixture();
        let buffer = |id| Buffer::batch_fixture(&device, id, MemoryKind::Data, 1 << 16);
        let (whole, other) = (buffer(10), buffer(11));
        // What the buffer remembers is that of the last image.
        whole.set_target_format(Format::Rg8);
        let color = |buffer, format: Format, offset| {
            Some(MrtColor {
                target: ColorAttachment {
                    buffer,
                    size: [64, 32],
                    stride: 64 * format.bytes_per_pixel(),
                    bgra: false,
                },
                opaque: false,
                format,
                offset,
                load: ColorLoad::Clear([9; 4].into()),
            })
        };
        let depth = |buffer, format: DepthFormat, offset| DepthStencil {
            buffer,
            format,
            offset,
            stride: 64 * format.bytes(),
            clear_depth: 1.,
            clear_stencil: 0,
        };
        let new = |colors: &[Option<MrtColor<'_>>], depth| {
            let pass = Pass::new(&device, colors, depth, false, 0, &[])?;
            Ok::<_, io::Error>((
                pass.frame.formats(),
                pass.frame.slots.map(|s| s.map(|p| p.offset)),
            ))
        };
        let (wide, one, two) = (Format::Rgba16Float, Format::R8, Format::Rgba8);
        // 16 KiB, 2 KiB and 8 KiB, one right behind the other.
        let colors = [
            color(&whole, wide, 64),
            None,
            color(&whole, one, 64 + 16384),
            color(&whole, two, 64 + 18432),
        ];
        for (format, bytes) in [(DepthFormat::D24S8, 8192), (DepthFormat::D16, 4096)] {
            let end = 64 + 26624;
            let (formats, offsets) = new(&colors, Some(depth(&whole, format, end))).unwrap();
            assert_eq!(formats[..4], [wide, two, one, two]);
            assert_eq!(offsets[..4], [Some(64), None, Some(16448), Some(18496)]);
            for (at, fits) in [
                (end - 64, false),
                (0, false),
                (16448, false),
                ((1 << 16) - bytes, true),
                ((1 << 16) - bytes + 64, false),
            ] {
                assert_eq!(
                    new(&colors, Some(depth(&whole, format, at))).is_ok(),
                    fits,
                    "{at}"
                );
                let elsewhere = at + bytes <= 1 << 16;
                let result = new(&colors, Some(depth(&other, format, at)));
                assert_eq!(result.is_ok(), elsewhere, "{at}");
            }
        }
        for (format, at, fits) in [
            (one, 64 + 26624, true),
            (one, 64 + 26560, false),
            (one, 0, false),
            (two, 64, false),
            (two, 1 << 15, true),
        ] {
            let mut colors = colors;
            colors[1] = color(&whole, format, at);
            assert_eq!(new(&colors, None).is_ok(), fits, "{format:?} at {at}");
            colors[1] = color(&other, format, at);
            assert!(new(&colors, None).is_ok());
        }
    }
    #[test]
    fn expanded_packets_split_at_whole_triangles_and_keep_barrier_positions() {
        use crate::{Expanded, Primitive, Status, submit::faults, triangle::polygon::Streams};
        use g31_compiler::graphics::{self, Stage};
        let device = faults::fixture();
        let vs = graphics::compile_shader(
            Stage::Vertex,
            include_str!("../../../../compiler/tests/shaders/clip.vert"),
        )
        .unwrap();
        let fs = graphics::compile_shader(
            Stage::Fragment,
            include_str!("../../../../compiler/tests/shaders/clip.frag"),
        )
        .unwrap();
        let program = graphics::link_with_clip_distances(&vs, &fs, 255).unwrap();
        let source = Expanded::fixture(&device, &program, Primitive::Lines, Status::Success);
        source.wait(Duration::ZERO).unwrap();
        source.check_device(&device).unwrap();
        assert!(source.check_device(&faults::fixture()).is_err());
        let failed = Expanded::fixture(
            &device,
            &program,
            Primitive::Lines,
            Status::Failed(libc::EIO),
        );
        assert!(failed.wait(Duration::ZERO).is_err());
        assert!(failed.check_device(&device).is_err());
        let other = graphics::link_with_clip_distances(&vs, &fs, 255).unwrap();
        let draw = RasterDraw {
            extra: None,
            occlusion: None,
            draw: BatchDraw {
                program: &program,
                uniforms: &[0., 1.],
                triangle: INPUT,
            },
            state: RasterState {
                primitive: Primitive::Lines,
                position_z: Some([3.; 3]),
                ..Default::default()
            },
            texture: None,
        };
        let op = MrtOp::Expanded {
            draw,
            blend: &[BlendMode::Replace; 8],
            masks: [15; 8],
            source: &source,
            triangle: 0,
        };
        let raster = op.raster().unwrap();
        assert!(std::ptr::eq(
            raster.draw.program,
            program.polygon().unwrap().raster()
        ));
        assert!(raster.state.position_z.is_none());
        let budget = Budget {
            active: 255,
            opaque: 0,
            depth: true,
            mode: SampleMode::Layered4,
            first: 0,
            next: 72,
        };
        let mut ops = vec![op; 174];
        for (id, op) in ops.iter_mut().enumerate() {
            let MrtOp::Expanded { draw, .. } = op else {
                unreachable!()
            };
            draw.state.primitive_id = 1000 + id as u32;
        }
        let mut next_id = 1000;
        let mut lengths = vec![];
        let mut waited = vec![];
        budget
            .run(
                &ops,
                &[] as &[&usize],
                &[61, 174],
                |id| {
                    waited.push(*id);
                    Ok(())
                },
                |ops, keep, draws, _| {
                    let mut commands = vec![draw; if keep { 72 } else { 0 }];
                    let mut streams = Streams::default();
                    for op in ops {
                        let at = commands.len();
                        op.append_draw(INPUT.clear, &mut commands, &mut streams)?;
                        assert_eq!(commands.len() - at, 17);
                        assert!(
                            commands[at..]
                                .iter()
                                .all(|r| r.state.primitive_id == next_id)
                        );
                        next_id += 1;
                    }
                    assert_eq!(streams.fences().count(), 1);
                    assert_eq!(streams.buffers().count(), 1);
                    assert_eq!(streams.fetches.len(), draws);
                    assert_eq!(streams.fetches.iter().flatten().count(), 17 * ops.len());
                    assert_eq!(commands.len(), draws);
                    lengths.push(ops.len());
                    Ok(lengths.len())
                },
            )
            .unwrap();
        assert_eq!(lengths, [60, 1, 56, 56, 1]);
        assert_eq!(next_id, 1174);
        assert_eq!(waited, [1, 2, 3, 4]);
        let mut invalid = ops.clone();
        let MrtOp::Expanded { draw, triangle, .. } = invalid.last_mut().unwrap() else {
            unreachable!()
        };
        draw.draw.program = &other;
        assert!(source.raster(*draw, 0).is_err());
        draw.draw.program = &program;
        draw.state.primitive = Primitive::Points;
        assert!(source.raster(*draw, 0).is_err());
        draw.state.primitive = Primitive::Lines;
        draw.state.depth_range = [0.5, 1.];
        assert!(source.raster(*draw, 0).is_err());
        draw.state.depth_range = [0., 1.];
        *triangle = 1;
        assert!(
            budget
                .run(
                    &invalid,
                    &[] as &[&usize],
                    &[],
                    |_| Ok(()),
                    |_, _, _, _| panic!("submitted an invalid tail")
                )
                .is_err()
        );
    }

    #[test]
    fn unique_blend_kernels_limit_executable_size_while_shared_ones_reuse_storage() {
        use g31_compiler::graphics::{self, Stage};
        let vs = graphics::compile_shader(
            Stage::Vertex,
            "#version 120\nattribute vec2 position;void main(){gl_Position=vec4(position,0.,1.);}",
        )
        .unwrap();
        let fs = graphics::compile_compat_fragment(
            "#version 120\nvoid main(){gl_FragColor=vec4(0.25);}",
        )
        .unwrap();
        let p = graphics::link_with_broadcast(&vs, &fs, 0, &[], 255).unwrap();
        assert_eq!(p.output_mask(), 255);
        let budget = Budget {
            active: 255,
            opaque: 0,
            mode: SampleMode::Layered4,
            depth: true,
            first: 0,
            next: 72,
        };
        let equations = (0..1024)
            .map(|i| {
                [BlendMode::Arithmetic(crate::Arithmetic {
                    rgb: crate::Channel {
                        src: crate::Factor::ConstantColor,
                        ..Default::default()
                    },
                    constant: [(i as f32 / 1024.).to_bits(); 4],
                    ..Default::default()
                }); 8]
            })
            .collect::<Vec<_>>();
        let ops = equations
            .iter()
            .map(|blend| MrtOp::Draw {
                draw: RasterDraw {
                    extra: None,
                    occlusion: None,
                    draw: BatchDraw {
                        program: &p,
                        uniforms: &[],
                        triangle: INPUT,
                    },
                    state: Default::default(),
                    texture: None,
                },
                blend,
                masks: [15; 8],
            })
            .collect::<Vec<_>>();
        let trace = |ops: &[MrtOp<'_>]| {
            let mut batches = Vec::new();
            budget
                .run(
                    ops,
                    &[] as &[&usize],
                    &[],
                    |_| Ok(()),
                    |batch, keep, draws, _| {
                        assert_eq!(draws, batch.len() + if keep { 72 } else { 0 });
                        batches.push(batch.len());
                        Ok(batches.len())
                    },
                )
                .unwrap();
            batches
        };
        assert_eq!(trace(&vec![ops[0]; 1024]), [1024]);
        let sizes = trace(&ops);
        assert_eq!(sizes.iter().sum::<usize>(), 1024);
        assert!(sizes.len() > 1);
        for n in sizes {
            assert!(n * 8 * g31_bifrost::isa::blend::MAX_BYTES + p.code().len() <= blends::LIMIT);
        }
    }

    #[test]
    fn blend_boundaries_preserve_each_sample_and_depth_across_capacity_splits() {
        use std::cell::Cell;
        let p = g31_compiler::graphics::clear_target(0).unwrap();
        let ops = vec![operation(&p); 2100];
        let budget = Budget {
            active: 1,
            opaque: 0,
            depth: true,
            mode: SampleMode::Layered4,
            first: 0,
            next: 16,
        };
        let trace = |n: usize, barriers: &[usize]| {
            let completed = Cell::new(0usize);
            let mut processed = 0;
            let mut lengths = Vec::new();
            let final_id = budget
                .run(
                    &ops[..n],
                    &[&42usize],
                    barriers,
                    |id| {
                        assert_eq!(*id, completed.get() + 1);
                        completed.set(*id);
                        Ok(())
                    },
                    |batch, restore, draws, deps| {
                        assert_eq!(completed.get(), lengths.len());
                        assert_eq!(restore, !lengths.is_empty());
                        assert_eq!(deps, [&if restore { completed.get() } else { 42 }]);
                        assert_eq!(draws, batch.len() + if restore { 16 } else { 0 });
                        assert!(draws <= MAX_BATCH_DRAWS);
                        assert!(std::ptr::eq(
                            batch,
                            &ops[processed..processed + batch.len()]
                        ));
                        processed += batch.len();
                        lengths.push(batch.len());
                        Ok(lengths.len())
                    },
                )
                .unwrap();
            assert_eq!(processed, n);
            assert_eq!(final_id, lengths.len());
            assert_eq!(completed.get() + 1, final_id);
            lengths
        };
        assert_eq!(trace(0, &[]), [0]);
        assert_eq!(trace(0, &[0]), [0]);
        assert_eq!(trace(3, &[0, 1, 2, 3]), [0, 1, 1, 1]);
        assert_eq!(trace(1024, &[1024]), [1024]);
        assert_eq!(trace(1025, &[1024, 1025]), [1024, 1]);
        assert_eq!(trace(2100, &[1023, 1025, 2035]), [1023, 2, 1008, 2, 65]);
        assert_eq!(
            trace(2100, &[0, 1007, 1008, 2015, 2100]),
            [0, 1007, 1, 1007, 85]
        );
        let clear = MrtOp::Clear {
            clear: RectClear {
                depth: Some(0.25),
                ..Default::default()
            },
            masks: [1; 8],
        };
        let mut seen = Vec::new();
        budget
            .run(
                &[clear, ops[0], clear],
                &[] as &[&usize],
                &[1, 2],
                |_| Ok(()),
                |_, _, draws, _| {
                    seen.push(draws);
                    Ok(seen.len())
                },
            )
            .unwrap();
        assert_eq!(seen, [2, 17, 18]);
    }

    #[test]
    fn malformed_blend_barriers_and_failed_prior_fences_never_publish_extra_batches() {
        let budget = Budget {
            active: 1,
            opaque: 0,
            depth: false,
            mode: SampleMode::Single,
            first: 0,
            next: 2,
        };
        let p = g31_compiler::graphics::clear_target(0).unwrap();
        let ops = [operation(&p); 3];
        for barriers in [&[0, 0][..], &[2, 1], &[1, 2, 2], &[4], &[2, usize::MAX]] {
            let result = budget.run(
                &ops,
                &[] as &[&u32],
                barriers,
                |_| unreachable!(),
                |_, _, _, _| unreachable!(),
            );
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
        let mut calls = 0;
        let result = budget.run(
            &ops,
            &[] as &[&u32],
            &[0, 2],
            |_| Err(io::ErrorKind::TimedOut.into()),
            |batch, continued, _, _| {
                assert!(batch.is_empty() && !continued);
                calls += 1;
                Ok(calls)
            },
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert_eq!(calls, 1);
    }

    #[test]
    fn unsupported_equation_after_a_barrier_prevents_the_initial_clear() {
        let p = g31_compiler::graphics::clear_target(0).unwrap();
        let mut ops = vec![operation(&p); MAX_BATCH_DRAWS + 2];
        let bad = [BlendMode::Advanced(crate::Advanced::Multiply); 8];
        let MrtOp::Draw { blend, .. } = ops.last_mut().unwrap() else {
            unreachable!()
        };
        *blend = &bad;
        let budget = Budget {
            active: 1,
            opaque: 0,
            depth: true,
            mode: SampleMode::Layered4,
            first: 0,
            next: 16,
        };
        let result = budget.run(
            &ops,
            &[] as &[&u32],
            &[0, 1, 1024],
            |_| unreachable!(),
            |_, _, _, _| panic!("invalid tail submitted work"),
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn opaque_alpha_only_clears_do_not_consume_draw_slots_or_duplicate_zs() {
        let budget = Budget {
            active: 3,
            opaque: 1,
            depth: true,
            mode: SampleMode::Layered4,
            first: 0,
            next: 24,
        };
        let cost = |first, second, depth| {
            budget
                .draws(&MrtOp::Clear {
                    clear: RectClear {
                        depth,
                        ..Default::default()
                    },
                    masks: [first, second, 0, 0, 0, 0, 0, 0],
                })
                .unwrap()
        };
        assert_eq!(cost(8, 0, None), 0);
        assert_eq!(cost(8, 0, Some(0.25)), 2);
        assert_eq!(cost(8, 8, Some(0.25)), 2);
        assert_eq!(cost(9, 8, Some(0.25)), 4);
    }

    #[test]
    fn invalid_tail_never_publishes_a_prefix_or_starts_a_restore() {
        let budget = Budget {
            active: 255,
            opaque: 0,
            mode: SampleMode::Layered4,
            depth: true,
            first: 0,
            next: 72,
        };
        let program = g31_compiler::graphics::clear_target(7).unwrap();
        let valid = operation(&program);
        let mut ops = vec![valid; MAX_BATCH_DRAWS + 1];
        for state in [
            RasterState {
                viewport: Some([0, 0, -1, 16]),
                ..Default::default()
            },
            RasterState {
                viewport: Some([0, 0, 16, 65537]),
                ..Default::default()
            },
            RasterState {
                scissor: Some([0, 0, 16, -1]),
                ..Default::default()
            },
            RasterState {
                depth_range: [0., f32::NAN],
                ..Default::default()
            },
            RasterState {
                depth_range: [-0.2, 1.],
                ..Default::default()
            },
            RasterState {
                color_mask: 16,
                ..Default::default()
            },
        ] {
            let MrtOp::Draw { draw, .. } = &mut ops[MAX_BATCH_DRAWS] else {
                unreachable!()
            };
            draw.state = state;
            for first in [0, 72] {
                let result = Budget { first, ..budget }.run(
                    &ops,
                    &[&123u32],
                    &[],
                    |_| panic!("unexpected wait"),
                    |_, _, _, _| panic!("prefix accepted before tail validation"),
                );
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
            }
        }
    }

    #[test]
    fn continuations_fit_all_nine_four_sample_restores_and_whole_masked_clears() {
        let budget = Budget {
            active: 255,
            opaque: 0,
            mode: SampleMode::Layered4,
            depth: true,
            first: 0,
            next: 72,
        };
        let p = g31_compiler::graphics::clear_target(3).unwrap();
        let op = operation(&p);
        let clear = MrtOp::Clear {
            clear: RectClear {
                depth: Some(0.25),
                stencil: Some((0xaa, 0xf)),
                ..Default::default()
            },
            masks: [7; 8],
        };
        let mut ops = vec![op; 1010];
        ops.push(clear);
        ops.extend(std::iter::repeat_n(op, 937));
        let mut seen = Vec::new();
        let mut waited = Vec::new();
        budget
            .run(
                &ops,
                &[&99],
                &[],
                |f| {
                    waited.push(*f);
                    Ok(())
                },
                |batch, keep, n, deps| {
                    let previous = seen.len();
                    assert_eq!(keep, previous != 0);
                    assert_eq!(deps, [&if previous == 0 { 99 } else { previous }]);
                    seen.push((batch.len(), n));
                    Ok(previous + 1)
                },
            )
            .unwrap();
        assert_eq!(seen, [(1010, 1010), (937, 1024), (1, 73)]);
        assert_eq!(waited, [1, 2]);
        assert_eq!(budget.draws(&clear).unwrap(), 16);
        let sparse = Budget {
            active: 0x84,
            ..budget
        };
        assert_eq!(sparse.draws(&clear).unwrap(), 4);
        let zs = MrtOp::Clear {
            clear: RectClear {
                depth: Some(0.5),
                ..Default::default()
            },
            masks: [0; 8],
        };
        assert_eq!(sparse.draws(&zs).unwrap(), 2);
        assert!(
            Budget {
                depth: false,
                ..sparse
            }
            .draws(&zs)
            .is_err()
        );
        assert!(
            sparse
                .draws(&MrtOp::Clear {
                    clear: RectClear::default(),
                    masks: [16; 8]
                })
                .is_err()
        );
        let mut calls = 0;
        let failed = budget.run(
            &ops,
            &[] as &[&usize],
            &[],
            |_| Err(io::ErrorKind::TimedOut.into()),
            |_, _, _, _| {
                calls += 1;
                Ok(calls)
            },
        );
        assert_eq!(failed.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert_eq!(calls, 1);
    }
}
