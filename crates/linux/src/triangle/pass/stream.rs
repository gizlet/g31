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
                let t = r.draw.triangle;
                let p = r.draw.program;
                if t.size != self.size
                    || t.stride != self.stride
                    || t.points.iter().flatten().any(|v| !v.is_finite())
                    || r.draw.uniforms.len() != p.uniform_words()
                    || !super::super::texel::matches_image(p, r.texture.map(|image| image.info))
                {
                    return Err(invalid("invalid streamed triangle bindings"));
                }
            }
        }
        Ok(())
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
            let load = if previous.is_some() {
                ColorLoad::Keep
            } else {
                load
            };
            let restore = if previous.is_some() {
                self.depth
            } else {
                self.restore
            };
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
            // One clear consumes two triangles, which must stay together.
            let (batch, tail) = ops.split_at(end);
            let done = match previous.as_ref() {
                None => submit(load, batch, restore, inputs)?,
                Some(fence) => {
                    // Backpressure at a complete color + D24S8 boundary.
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
        .ok_or(invalid("invalid streamed color plane offset"))
}

impl Device {
    /// Submit in original order, keeping the previous color and D24S8
    /// results across batch boundaries. Only the last batch remains
    /// asynchronous. The input fences are dependencies of the first batch.
    ///
    /// An error can follow a partial submission. Stop using the target as
    /// a completed frame and do not replay the stream. The per-device
    /// retirement queue retains the BOs and fences of every accepted job,
    /// including snapshots and a JS1 job whose JS0 submission failed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Same attachment and dependency contract as render_pass_at, plus the initial D24S8 load mode"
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
        let offset = attachment_offset(offset)?;
        dst.validate(self, offset)?;
        let pass = Pass {
            size: dst.size,
            stride: dst.stride,
            depth: depth.is_some(),
            restore,
            mode: SampleMode::Single,
        };
        pass.run(
            load,
            ops,
            inputs,
            |prev| prev.wait(Duration::from_secs(5)),
            |load, batch, keep_zs, deps| {
                if keep_zs {
                    let zs = depth.ok_or(invalid("cannot restore a missing depth attachment"))?;
                    self.render_pass_keep_depth(dst, offset, load, batch, zs, deps)
                } else {
                    self.render_pass_at(dst, offset, load, batch, depth, deps)
                }
            },
        )
    }

    /// Render into four consecutive linear color and optional D24S8 planes.
    /// One plane occupies stride × height bytes. Keep and restore preserve
    /// the four individual samples. From/FromAt seed all samples from one
    /// single-sample image. Depth storage starts at offset zero.
    ///
    /// As with render_pass_streamed, retain exclusive access to the outputs
    /// through the final fence. A partial submission cannot be replayed.
    #[allow(clippy::too_many_arguments, reason = "Matches render_pass_streamed")]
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
        let offset = attachment_offset(offset)?;
        super::msaa::validate(self, dst, offset, load, ops, depth)?;
        Pass {
            size: dst.size,
            stride: dst.stride,
            depth: depth.is_some(),
            restore,
            mode: SampleMode::Layered4,
        }
        .run(
            load,
            ops,
            inputs,
            |prev| prev.wait(Duration::from_secs(5)),
            |load, batch, keep_zs, deps| {
                super::msaa::submit(self, dst, offset, load, batch, depth, keep_zs, deps, None)
            },
        )
    }
}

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
    const CLEAR: ColorLoad<'static> = ColorLoad::Clear([9, 8, 7, 6]);

    fn draw(program: &super::super::Program) -> RenderOp<'_> {
        RenderOp::Draw(RasterDraw {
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
                color: [v; 4],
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
                }),
                ..Default::default()
            },
            RasterState {
                depth_bias: Some(DepthBias {
                    factor: 0.,
                    units: f32::MAX,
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
