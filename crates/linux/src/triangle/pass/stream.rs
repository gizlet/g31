//! Split only between operations. The caller retains the original command
//! slice, while all temporary command copies are bounded by one JM batch.
use super::super::batch::blends;
use super::{
    ColorAttachment, ColorLoad, DepthStencil, Device, Fence, MAX_BATCH_DRAWS, RenderOp, SampleMode,
    invalid,
};
use std::{io, time::Duration};

// A continuation can need a color copy, a depth restore and a whole
// two-triangle clear. It must always be able to make forward progress.
const _: () = assert!(MAX_BATCH_DRAWS >= 2 * (4 + 4 + 1));

/// One ordered color/depth pass. Rebuild the same operations and barriers
/// for every call, retaining the resources for the entire stream. The
/// cursor borrows no command data and cannot be cloned to replay a prefix.
#[derive(Default, Debug)]
pub struct StreamCursor {
    waiting: Option<(Identity, u64)>,
    closed: bool,
    next: Position,
}

#[derive(Default, Debug)]
pub(in crate::triangle) struct Position {
    pub at: usize,
    pub barrier: usize,
    pub slots: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::triangle) enum Kind {
    Single,
    Layered,
    Mrt { samples: u32, barriers: usize },
}

#[derive(Debug, PartialEq, Eq)]
struct Plane {
    generation: u64,
    size: [u32; 2],
    stride: u32,
    offset: u64,
    bgra: bool,
    opaque: bool,
    format: crate::TargetFormat,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::triangle) struct Identity {
    file: u64,
    kind: Kind,
    slots: usize,
    colors: [Option<Plane>; 8],
    depth: Option<(u64, u32, u32, crate::DepthFormat)>,
    restore: bool,
    len: usize,
}

impl Identity {
    pub(in crate::triangle) fn new(
        device: &Device,
        kind: Kind,
        colors: &[Option<crate::MrtColor<'_>>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        len: usize,
    ) -> Self {
        Self {
            file: device.id(),
            kind,
            slots: colors.len(),
            colors: std::array::from_fn(|i| {
                let c = colors.get(i).copied().flatten()?;
                Some(Plane {
                    generation: c.target.buffer.generation(),
                    size: c.target.size,
                    stride: c.target.stride,
                    offset: c.offset,
                    bgra: c.target.bgra,
                    opaque: c.opaque,
                    format: c.format,
                })
            }),
            depth: depth.map(|z| (z.buffer.generation(), z.stride, z.offset, z.format)),
            restore,
            len,
        }
    }
}

impl StreamCursor {
    pub fn new() -> Self {
        Self::default()
    }

    // The final fence needs a turn too. A failed predecessor or a failed
    // submit poisons this cursor, even when only a snapshot was accepted.
    pub(in crate::triangle) fn advance(
        &mut self,
        identity: Identity,
        previous: Option<&Fence>,
        submit: impl FnOnce(&mut Position, &[&Fence]) -> io::Result<Fence>,
    ) -> io::Result<Option<Fence>> {
        if self.closed {
            return Err(invalid("render stream already stopped"));
        }
        match (&self.waiting, previous) {
            (None, None) => (),
            (Some((key, id)), Some(f)) if *key == identity && f.id() == *id => {
                let status = f.status();
                if status == crate::Status::Active {
                    return Err(io::ErrorKind::WouldBlock.into());
                }
                self.closed = true;
                status.result()?;
                if self.next.at == identity.len {
                    return Ok(None);
                }
            }
            _ => return Err(invalid("render stream or predecessor mismatch")),
        }
        self.closed = true;
        let fence = submit(&mut self.next, previous.as_slice())?;
        self.waiting = Some((identity, fence.id()));
        self.closed = false;
        Ok(Some(fence))
    }
}

#[derive(Clone, Copy)]
struct Pass {
    size: [u32; 2],
    stride: u32,
    depth: bool,
    restore: bool,
    mode: SampleMode,
}

impl Pass {
    fn validate(&self, ops: &[RenderOp<'_>]) -> io::Result<()> {
        if self.restore && !self.depth {
            return Err(invalid("cannot restore a missing depth attachment"));
        }
        // Check the whole command stream before any snapshot or write.
        // Full descriptor and address validation still happens per batch.
        for op in ops {
            op.triangles(self.depth)?;
            if let RenderOp::Draw(r) = op {
                r.validate_extra()?;
                let t = r.draw.triangle;
                let p = r.draw.program;
                if t.size != self.size
                    || t.stride != self.stride
                    || !p.is_general() && t.points.iter().flatten().any(|v| !v.is_finite())
                    || r.draw.uniforms.len() != p.uniform_words()
                    || !super::super::texel::matches_image(p, r.texture.map(|image| image.info))
                {
                    return Err(invalid("invalid streamed triangle bindings"));
                }
            }
        }
        Ok(())
    }

    fn cut<'a>(
        self,
        load: ColorLoad<'a>,
        ops: &[RenderOp<'_>],
        continued: bool,
    ) -> io::Result<(ColorLoad<'a>, usize, bool)> {
        let load = if continued { ColorLoad::Keep } else { load };
        let restore = if continued { self.depth } else { self.restore };
        // Keep loads each sample with a distinct mask. An initial
        // single-sample import can cover the entire pixel in one quad.
        let seeds = match load {
            ColorLoad::Clear(_) => 0,
            ColorLoad::Keep => self.mode.color_planes() as usize,
            ColorLoad::From(_) | ColorLoad::FromAt(..) => 1,
        };
        let mut draws = 2 * (seeds + usize::from(restore) * self.mode.samples() as usize);
        let mut end = 0;
        let mut code = blends::CodeBudget::default();
        for op in ops {
            draws += op.triangles(self.depth)?;
            if draws > MAX_BATCH_DRAWS {
                break;
            }
            if let RenderOp::Draw(draw) = op
                && !code.admit(draw, blends::single(&draw.state), self.mode)?
            {
                break;
            }
            end += 1;
        }
        if end == 0 && !ops.is_empty() {
            return Err(invalid("draw exceeds batch capacity"));
        }

        Ok((load, end, restore))
    }

    fn run<'a, F>(
        self,
        load: ColorLoad<'a>,
        mut ops: &[RenderOp<'_>],
        inputs: &[&F],
        mut wait: impl FnMut(&F) -> io::Result<()>,
        mut submit: impl FnMut(ColorLoad<'a>, &[RenderOp<'_>], bool, &[&F]) -> io::Result<F>,
    ) -> io::Result<F> {
        self.validate(ops)?;
        let mut previous = None;
        loop {
            let (load, end, restore) = self.cut(load, ops, previous.is_some())?;
            // One clear consumes two triangles, which must stay together.
            let (batch, tail) = ops.split_at(end);
            let done = match previous.as_ref() {
                None => submit(load, batch, restore, inputs)?,
                Some(fence) => {
                    // Backpressure at a complete color + depth boundary.
                    // Even after the wait, explicitly order the next copy
                    // after the preceding JS0 writer on the DRM timeline.
                    wait(fence)?;
                    submit(load, batch, restore, &[fence])?
                }
            };
            if tail.is_empty() {
                return Ok(done);
            }
            previous = Some(done);
            ops = tail;
        }
    }
}

pub(super) fn attachment_offset(offset: u64) -> io::Result<u32> {
    u32::try_from(offset)
        .ok()
        .filter(|n| n.is_multiple_of(64))
        .ok_or_else(|| invalid("invalid streamed color plane offset"))
}

fn query_preflight(device: &Device, ops: &[RenderOp<'_>]) -> io::Result<()> {
    for op in ops {
        if let RenderOp::Draw(draw) = op {
            draw.check_query(device)?;
        }
    }
    Ok(())
}

struct Target<'a> {
    device: &'a Device,
    dst: ColorAttachment<'a>,
    offset: u64,
    depth: Option<DepthStencil<'a>>,
    restore: bool,
    mode: SampleMode,
    fs_waits: &'a [&'a Fence],
    owned_writes: &'a [crate::ImageWrite],
}

impl Target<'_> {
    fn pass(&self) -> Pass {
        Pass {
            size: self.dst.size,
            stride: self.dst.stride,
            depth: self.depth.is_some(),
            restore: self.restore,
            mode: self.mode,
        }
    }

    fn check(&self, load: ColorLoad<'_>, ops: &[RenderOp<'_>]) -> io::Result<u32> {
        query_preflight(self.device, ops)?;
        let offset = attachment_offset(self.offset)?;
        if self.mode == SampleMode::Single {
            self.dst.validate(self.device, offset)?;
            if let Some(z) = self.depth.filter(|z| z.format != crate::DepthFormat::D24S8) {
                super::depths::validate(self.device, z, self.dst.size)?;
                if !z.disjoint_from_color(self.dst, offset)?
                    || ops.iter().any(|op| match op {
                        RenderOp::Draw(draw) => !super::depths::valid_draw(z.format, draw),
                        RenderOp::Clear(clear) => {
                            clear.stencil.is_some() && !z.format.has_stencil()
                        }
                    })
                {
                    return Err(invalid("invalid streamed depth or stencil operation"));
                }
            }
        } else {
            super::msaa::validate(self.device, self.dst, offset, load, ops, self.depth)?;
        }
        Ok(offset)
    }

    fn submit(
        &self,
        offset: u32,
        load: ColorLoad<'_>,
        batch: &[RenderOp<'_>],
        restore: bool,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.mode == SampleMode::Layered4 {
            super::msaa::submit(
                self.device,
                self.dst,
                offset,
                load,
                batch,
                self.depth,
                restore,
                deps,
                None,
                self.owned_writes,
            )
        } else if restore {
            let zs = self
                .depth
                .ok_or_else(|| invalid("cannot restore a missing depth attachment"))?;
            let waits: &[&Fence] = if deps.is_empty() { self.fs_waits } else { &[] };
            self.device.render_pass_keep_depth_chained(
                self.dst,
                offset,
                load,
                batch,
                zs,
                deps,
                waits,
                self.owned_writes,
            )
        } else {
            let waits: &[&Fence] = if deps.is_empty() { self.fs_waits } else { &[] };
            self.device.render_pass_at_chained(
                self.dst,
                offset,
                load,
                batch,
                self.depth,
                deps,
                waits,
                self.owned_writes,
            )
        }
    }

    fn run(
        &self,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        let offset = self.check(load, ops)?;
        self.pass().run(
            load,
            ops,
            inputs,
            |f| f.wait(Duration::from_secs(5)),
            |load, batch, restore, deps| self.submit(offset, load, batch, restore, deps),
        )
    }

    fn step(
        &self,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        cursor: &mut StreamCursor,
        previous: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        self.step_with(
            load,
            ops,
            cursor,
            previous,
            |offset, load, batch, restore, deps| self.submit(offset, load, batch, restore, deps),
        )
    }
    fn step_with(
        &self,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        cursor: &mut StreamCursor,
        previous: Option<&Fence>,
        submit: impl FnOnce(u32, ColorLoad<'_>, &[RenderOp<'_>], bool, &[&Fence]) -> io::Result<Fence>,
    ) -> io::Result<Option<Fence>> {
        let kind = if self.mode == SampleMode::Single {
            Kind::Single
        } else {
            Kind::Layered
        };
        let color = crate::MrtColor {
            target: self.dst,
            opaque: false,
            format: self.dst.buffer.target_format(),
            offset: self.offset,
            load,
        };
        let key = Identity::new(
            self.device,
            kind,
            &[Some(color)],
            self.depth,
            self.restore,
            ops.len(),
        );
        cursor.advance(key, previous, |position, deps| {
            let pass = self.pass();
            let validate = |load, ops| {
                let offset = self.check(load, ops)?;
                pass.validate(ops)?;
                Ok::<_, io::Error>(offset)
            };
            let first = deps.is_empty().then(|| validate(load, ops)).transpose()?;
            let remaining = &ops[position.at..];
            let (load, len, restore) = pass.cut(load, remaining, !deps.is_empty())?;
            let batch = &remaining[..len];
            let offset = match first {
                Some(offset) => offset,
                None => validate(load, batch)?,
            };
            position.at += len;
            submit(offset, load, batch, restore, deps)
        })
    }
}
impl Device {
    /// Submit in original order, keeping the previous color and depth
    /// results across batch boundaries. Only the last batch remains
    /// asynchronous. The input fences are dependencies of the first batch.
    ///
    /// An error can follow a partial submission. Stop using the target as
    /// a completed frame and do not replay the stream. The per-device
    /// retirement queue retains the BOs and fences of every accepted job,
    /// including snapshots and a JS1 job whose JS0 submission failed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches the streamed color and depth attachment contract"
    )]
    pub fn render_pass_streamed(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_streamed_chained(dst, offset, load, ops, depth, restore, inputs, &[], &[])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_pass_streamed_chained(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        Target {
            device: self,
            dst,
            offset,
            depth,
            restore,
            mode: SampleMode::Single,
            fs_waits,
            owned_writes,
        }
        .run(load, ops, inputs)
    }
    /// Render into four consecutive linear color and optional D24S8 planes.
    /// One plane occupies stride × height bytes. Keep and restore preserve
    /// the four individual samples. From/FromAt seed all samples from one
    /// single-sample image. Both attachments can have aligned offsets.
    ///
    /// As with render_pass_streamed, retain exclusive access to the outputs
    /// through the final fence. A partial submission cannot be replayed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches the streamed color and depth attachment contract"
    )]
    pub fn render_pass_streamed_msaa4(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_pass_streamed_msaa4_chained(dst, offset, load, ops, depth, restore, inputs, &[])
    }

    /// As for `render_pass_streamed_msaa4`, with render-to-texture leases
    /// held through retirement. Wait before the first job, since a LOAD may
    /// read a previous writer from a JS1 snapshot before the fragment job.
    #[allow(clippy::too_many_arguments)]
    pub fn render_pass_streamed_msaa4_chained(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        Target {
            device: self,
            dst,
            offset,
            depth,
            restore,
            mode: SampleMode::Layered4,
            fs_waits: &[],
            owned_writes,
        }
        .run(load, ops, inputs)
    }

    /// Submit at most one segment without waiting. Start with a fresh cursor
    /// and no fence, then supply the preceding successful fence. The call
    /// after the final fence returns None. Do not replay a failed stream.
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches the streamed color and depth attachment contract"
    )]
    pub fn render_pass_step(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        cursor: &mut StreamCursor,
        previous: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        Target {
            device: self,
            dst,
            offset,
            depth,
            restore,
            mode: SampleMode::Single,
            fs_waits: &[],
            owned_writes: &[],
        }
        .step(load, ops, cursor, previous)
    }

    /// As render_pass_step, preserving all four samples of each attachment.
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches the streamed color and depth attachment contract"
    )]
    pub fn render_pass_step_msaa4(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        cursor: &mut StreamCursor,
        previous: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        Target {
            device: self,
            dst,
            offset,
            depth,
            restore,
            mode: SampleMode::Layered4,
            fs_waits: &[],
            owned_writes: &[],
        }
        .step(load, ops, cursor, previous)
    }
}

#[cfg(test)]
mod steps;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BatchDraw, RasterDraw, RasterState, RectClear,
        triangle::{INPUT, gradient},
    };
    use std::cell::Cell;

    const ZS: Pass = Pass {
        size: INPUT.size,
        stride: INPUT.stride,
        depth: true,
        restore: true,
        mode: SampleMode::Single,
    };
    const PLAIN: Pass = Pass {
        depth: false,
        restore: false,
        ..ZS
    };
    const CLEAR: ColorLoad<'static> = ColorLoad::Clear(crate::ClearColor::unorm([9, 8, 7, 6]));

    fn draw(program: &super::super::Program) -> RenderOp<'_> {
        RenderOp::Draw(RasterDraw {
            extra: None,
            occlusion: None,
            draw: BatchDraw {
                triangle: INPUT,
                program,
                uniforms: &[1.; 6],
            },
            texture: None,
            state: RasterState::default(),
        })
    }

    // Run the real splitter and verify borrowed slices, dependencies and
    // restoration choices independently of GPU allocation and ioctls.
    fn trace(pass: Pass, load: ColorLoad<'_>, ops: &[RenderOp<'_>]) -> Vec<usize> {
        let mut used = 0;
        let mut counts = vec![];
        let waited = Cell::new(0);
        let done = pass
            .run(
                load,
                ops,
                &[&997, &998],
                |&n| {
                    assert_eq!(n, waited.get() + 1);
                    waited.set(n);
                    Ok(())
                },
                |next, batch, zs, deps| {
                    assert!(std::ptr::eq(batch, &ops[used..used + batch.len()]));
                    used += batch.len();
                    if counts.is_empty() {
                        assert_eq!(deps, &[&997, &998]);
                        assert_eq!(zs, pass.restore);
                        assert_eq!(
                            matches!(next, ColorLoad::Keep),
                            matches!(load, ColorLoad::Keep)
                        );
                    } else {
                        assert_eq!(deps, &[&counts.len()]);
                        assert_eq!(zs, pass.depth);
                        assert!(matches!(next, ColorLoad::Keep));
                    }
                    assert_eq!(waited.get(), counts.len());
                    let seed = !matches!(next, ColorLoad::Clear(_));
                    let draws = super::super::pass_count(batch, seed, pass.depth)?;
                    let color_extra = usize::from(seed) * (pass.mode.color_planes() as usize - 1);
                    let depth_extra = usize::from(zs) * pass.mode.samples() as usize;
                    assert!(draws + 2 * (color_extra + depth_extra) <= MAX_BATCH_DRAWS);
                    counts.push(batch.len());
                    Ok(counts.len())
                },
            )
            .unwrap();
        assert_eq!(done, counts.len());
        assert_eq!(waited.get() + 1, done);
        assert_eq!(used, ops.len());
        counts
    }

    #[test]
    fn streamed_triangle_limits_account_for_both_initial_and_continuation_loads() {
        let program = gradient().unwrap();
        let ops = vec![draw(&program); 4096];
        assert_eq!(trace(ZS, ColorLoad::Keep, &ops[..1020]), [1020]);
        assert_eq!(trace(ZS, ColorLoad::Keep, &ops[..1021]), [1020, 1]);
        assert_eq!(
            trace(ZS, ColorLoad::Keep, &ops),
            [1020, 1020, 1020, 1020, 16]
        );
        assert_eq!(trace(ZS, CLEAR, &ops), [1022, 1020, 1020, 1020, 14]);
        assert_eq!(
            trace(
                Pass {
                    restore: false,
                    ..ZS
                },
                CLEAR,
                &ops
            ),
            [1024, 1020, 1020, 1020, 12]
        );
        assert_eq!(trace(PLAIN, CLEAR, &ops), [1024, 1022, 1022, 1022, 6]);
        assert_eq!(
            trace(PLAIN, ColorLoad::Keep, &ops),
            [1022, 1022, 1022, 1022, 8]
        );
        // An empty stream still has the initial load or clear to execute.
        assert_eq!(trace(PLAIN, CLEAR, &[]), [0]);
        assert_eq!(trace(ZS, ColorLoad::Keep, &[]), [0]);
    }

    #[test]
    fn four_sample_continuations_reserve_all_eight_restore_quads() {
        let p = gradient().unwrap();
        let d = draw(&p);
        let ops = vec![d; 2049];
        let layered = Pass {
            mode: SampleMode::Layered4,
            ..ZS
        };
        assert_eq!(trace(layered, ColorLoad::Keep, &ops), [1008, 1008, 33]);
        assert_eq!(trace(layered, CLEAR, &ops), [1016, 1008, 25]);
        assert_eq!(
            trace(
                Pass {
                    restore: false,
                    ..layered
                },
                CLEAR,
                &ops
            ),
            [1024, 1008, 17]
        );
        assert_eq!(
            trace(
                Pass {
                    mode: SampleMode::Layered4,
                    ..PLAIN
                },
                CLEAR,
                &ops
            ),
            [1024, 1016, 9]
        );
        let mut mixed = vec![d; 1007];
        mixed.extend([
            RenderOp::Clear(RectClear {
                scissor: Some([1, 1, 17, 21]),
                color_mask: 5,
                depth: Some(0.25),
                stencil: Some((19, 0xf0)),
                ..Default::default()
            }),
            d,
        ]);
        assert_eq!(trace(layered, ColorLoad::Keep, &mixed), [1007, 2]);
    }

    #[test]
    fn adjacent_masked_clears_are_not_split_when_one_draw_slot_remains() {
        let program = gradient().unwrap();
        let triangle = draw(&program);
        let clear = |v| {
            RenderOp::Clear(RectClear {
                color: [v; 4].into(),
                color_mask: 5,
                depth: Some(0.25),
                stencil: Some((v, 0xf0)),
                ..Default::default()
            })
        };
        let mut ops = vec![triangle; 1019];
        ops.extend([clear(11), clear(22)]);
        ops.extend(std::iter::repeat_n(triangle, 1017));
        ops.extend([clear(33), triangle]);
        assert_eq!(trace(ZS, ColorLoad::Keep, &ops), [1019, 1018, 3]);
        let mut ops = vec![triangle; 1018];
        ops.extend([clear(44), clear(55), triangle]);
        assert_eq!(trace(ZS, ColorLoad::Keep, &ops), [1019, 2]);
    }

    #[test]
    fn invalid_attribute_arrays_in_a_later_batch_prevent_any_submission() {
        use g31_compiler::graphics::{Stage, compile_shader, link};
        let vs = compile_shader(
            Stage::Vertex,
            include_str!("../../../../compiler/tests/shaders/four.vert"),
        )
        .unwrap();
        let fs = compile_shader(
            Stage::Fragment,
            include_str!("../../../../compiler/tests/shaders/four.frag"),
        )
        .unwrap();
        let p = link(&vs, &fs).unwrap();
        let uniforms = vec![0.; p.uniform_words()];
        let good = [[[1f32; 4]; 3]; 3];
        let mut bad = good;
        bad[2][2][3] = f32::NAN;
        let RenderOp::Draw(mut r) = draw(&p) else {
            unreachable!()
        };
        r.state.position_z = Some([0.; 3]);
        r.draw.uniforms = &uniforms;
        r.extra = Some(&good);
        let mut ops = vec![RenderOp::Draw(r); MAX_BATCH_DRAWS + 1];
        assert_eq!(trace(PLAIN, CLEAR, &ops), [MAX_BATCH_DRAWS, 1]);
        for extra in [None, Some(&bad)] {
            r.extra = extra;
            ops[MAX_BATCH_DRAWS] = RenderOp::Draw(r);
            let mut submitted = 0;
            let result = PLAIN.run(
                CLEAR,
                &ops,
                &[],
                |_| Ok(()),
                |_, _, _, _| {
                    submitted += 1;
                    Ok(())
                },
            );
            assert_eq!(submitted, 0);
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
        let gradient = gradient().unwrap();
        let RenderOp::Draw(mut r) = draw(&gradient) else {
            unreachable!()
        };
        r.extra = Some(&good);
        assert!(PLAIN.validate(&[RenderOp::Draw(r)]).is_err());
    }

    #[test]
    fn invalid_tail_and_restore_errors_are_detected_before_submission() {
        let program = gradient().unwrap();
        let mut ops = vec![draw(&program); 2049];
        let reject = |pass: Pass, ops: &[RenderOp<'_>]| {
            let error = pass
                .run(
                    CLEAR,
                    ops,
                    &[] as &[&u32],
                    |_| unreachable!(),
                    |_, _, _, _| unreachable!(),
                )
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        };
        reject(
            Pass {
                restore: true,
                ..PLAIN
            },
            &ops,
        );
        if let RenderOp::Draw(r) = &mut ops[2048] {
            r.draw.triangle.stride += 64;
        }
        reject(ZS, &ops);
        for clear in [
            RectClear {
                depth: Some(0.5),
                ..Default::default()
            },
            RectClear {
                stencil: Some((1, 0xff)),
                ..Default::default()
            },
            RectClear {
                color_mask: 16,
                ..Default::default()
            },
        ] {
            ops[2048] = RenderOp::Clear(clear);
            reject(PLAIN, &ops);
        }
        assert_eq!(attachment_offset(256).unwrap(), 256);
        for bad in [1, 63, 65, 1 << 32, u64::MAX] {
            assert!(attachment_offset(bad).is_err());
        }
    }

    #[test]
    fn primitive_boundaries_and_invalid_tail_state_precede_any_snapshot() {
        use crate::{DepthBias, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive};
        let p = gradient().unwrap();
        let mut ops: Vec<_> = (0..1040)
            .map(|i| {
                let RenderOp::Draw(mut r) = draw(&p) else {
                    unreachable!()
                };
                r.state.primitive = if i % 2 == 0 {
                    Primitive::Points
                } else {
                    Primitive::Lines
                };
                RenderOp::Draw(r)
            })
            .collect();
        // Cost is one VT record per assembled point or line, independent
        // of width and sample count. A Keep restore is two triangles/layer.
        let pass = Pass {
            mode: SampleMode::Layered4,
            ..ZS
        };
        assert_eq!(trace(pass, ColorLoad::Keep, &ops), [1008, 32]);
        for state in [
            RasterState {
                primitive: Primitive::Points,
                programmable_point_size: true,
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Points,
                primitive_size: MAX_POINT_SIZE + 1.,
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Lines,
                primitive_size: MAX_LINE_WIDTH + 1.,
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Lines,
                primitive_size: 0.,
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Points,
                primitive_size: f32::NAN,
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Lines,
                depth_bias: Some(DepthBias::default()),
                ..Default::default()
            },
            RasterState {
                depth_bias: Some(DepthBias {
                    factor: f32::INFINITY,
                    units: 0.,
                    clamp: 0.,
                }),
                ..Default::default()
            },
            RasterState {
                depth_bias: Some(DepthBias {
                    factor: 0.,
                    units: f32::MAX,
                    clamp: 0.,
                }),
                ..Default::default()
            },
        ] {
            let Some(RenderOp::Draw(last)) = ops.last_mut() else {
                unreachable!()
            };
            last.state = state;
            let result = pass.run(
                ColorLoad::Keep,
                &ops,
                &[] as &[&u32],
                |_| unreachable!(),
                |_, _, _, _| panic!("published invalid prefix"),
            );
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[test]
    fn no_replay_after_timeout_or_partial_submit() {
        let p = gradient().unwrap();
        let ops = vec![draw(&p); 4096];
        for timeout in [true, false] {
            let mut submitted = 0;
            let mut waited = 0;
            let result = ZS.run(
                ColorLoad::Keep,
                &ops,
                &[],
                |&id| {
                    waited += 1;
                    assert_eq!(id, waited);
                    if timeout && waited == 2 {
                        return Err(io::ErrorKind::TimedOut.into());
                    }
                    Ok(())
                },
                |_, batch, _, _| {
                    assert_eq!(batch.as_ptr(), ops[submitted * 1020..].as_ptr());
                    submitted += 1;
                    if submitted == 3 {
                        return Err(io::Error::from_raw_os_error(libc::EIO));
                    }
                    Ok(submitted)
                },
            );
            let error = result.unwrap_err();
            assert_eq!(waited, 2);
            if timeout {
                assert_eq!(submitted, 2);
                assert_eq!(error.kind(), io::ErrorKind::TimedOut);
            } else {
                assert_eq!(submitted, 3);
                assert_eq!(error.raw_os_error(), Some(libc::EIO));
            }
        }
    }
}
