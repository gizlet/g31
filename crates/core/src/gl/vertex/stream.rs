//! A context can continue recording while a query flush runs. The
//! completion path only owns frozen draw inputs and Linux resources. The
//! vendor keeps the default attachment pinned until it observes retirement.
use super::super::{
    framebuffer::{Colors, Plane},
    texture::Prepared,
};
use super::*;
use g31_abi::{OCCLUSION_PENDING as PENDING, OCCLUSION_RETRY as RETRY};
use g31_linux::ClearColor;
use g31_linux::{Device, Fence};
use std::{io, time::Duration};

#[derive(Clone, Copy, Default)]
pub(super) struct Preload<'a> {
    pub(super) color_geometry: Option<&'a crate::preload::Geometry>,
    pub(super) color: Option<&'a g31_linux::SampledImage>,
    pub(super) color_scissor: Option<[i32; 4]>,
    pub(super) depth_only: Option<&'a g31_linux::SampledImage>,
    /// The pass stores them again.
    pub(super) depth_full: bool,
    /// Their image has no stencil.
    pub(super) only_depths: bool,
}

const TIMEOUT: Duration = Duration::from_secs(5);

/// Conservative storage-space bounding box covering every pixel where a draw
/// in `packets` reads depth or stencil. Safe only when `store_zs == false`.
/// Returns `None` for the full target, or `Some([0, 0, 0, 0])` when nothing
/// reads depth/stencil.
pub(super) fn depth_read_bbox(
    size: [u32; 2],
    packets: &[Packet],
    rasters: &Rasters,
) -> Option<[i32; 4]> {
    let w = size[0] as i32;
    let h = size[1] as i32;
    let full = [0, 0, w, h];
    let mut ux0 = i32::MAX;
    let mut uy0 = i32::MAX;
    let mut ux1 = i32::MIN;
    let mut uy1 = i32::MIN;
    for (idx, packet) in packets.iter().enumerate() {
        let state = rasters.get(idx);
        if state.stencil.is_none()
            && state.depth.is_none_or(|d| {
                matches!(
                    d.compare,
                    g31_linux::Compare::Always | g31_linux::Compare::Never
                )
            })
        {
            continue;
        }
        let vp = state.viewport.unwrap_or(full);
        let sc = state.scissor.unwrap_or(full);
        let cx0 = vp[0].max(sc[0]).max(0);
        let cy0 = vp[1].max(sc[1]).max(0);
        let cx1 = vp[0]
            .saturating_add(vp[2])
            .min(sc[0].saturating_add(sc[2]))
            .min(w);
        let cy1 = vp[1]
            .saturating_add(vp[3])
            .min(sc[1].saturating_add(sc[3]))
            .min(h);
        if cx0 >= cx1 || cy0 >= cy1 {
            continue;
        }
        let mut bx = [cx0, cy0, cx1, cy1];
        if state.primitive == g31_linux::Primitive::Triangles
            && packet.indexed.is_none()
            && packet.generated.is_none()
        {
            let sx = vp[2] as f32 * 0.5;
            let sy_mag = vp[3] as f32 * 0.5;
            let sy = if state.flip_y { -sy_mag } else { sy_mag };
            let tx = vp[0] as f32 + sx;
            let ty = vp[1] as f32 + sy_mag;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut push_ndc = |nx: f32, ny: f32| -> bool {
                let wx = nx * sx + tx;
                let wy = ny * sy + ty;
                if !wx.is_finite() || !wy.is_finite() {
                    return false;
                }
                min_x = min_x.min(wx);
                min_y = min_y.min(wy);
                max_x = max_x.max(wx);
                max_y = max_y.max(wy);
                true
            };
            let prog = &packet.state.program;
            let ok = if prog.direct_clip_xy() {
                tiles::direct_xy(packet, 64, &mut push_ndc)
            } else if let Some(aff) = prog.affine_pos2d() {
                if let Some(gm) = &packet.general_mesh {
                    gm.for_each_xyz(usize::from(aff.attr), 64, |[x, y, _]| {
                        aff.eval([x, y], &packet.state.values)
                            .is_some_and(|[nx, ny]| push_ndc(nx, ny))
                    })
                } else if aff.attr == 0
                    && !packet.vertices.is_empty()
                    && packet.vertices.len() <= 64
                    && packet.position_w.is_none()
                {
                    packet.vertices.iter().all(|t| {
                        t.iter().all(|&xy| {
                            aff.eval(xy, &packet.state.values)
                                .is_some_and(|[nx, ny]| push_ndc(nx, ny))
                        })
                    })
                } else {
                    false
                }
            } else if let Some(lin) = prog.linear_pos3d() {
                if let Some(gm) = &packet.general_mesh {
                    gm.for_each_xyz(usize::from(lin.attr), 64, |xyz| {
                        lin.eval_ndc(xyz, &packet.state.values)
                            .is_some_and(|[nx, ny, _]| push_ndc(nx, ny))
                    })
                } else if lin.attr == 0
                    && !packet.vertices.is_empty()
                    && packet.vertices.len() <= 64
                    && packet.position_w.is_none()
                {
                    let zs = packet.position_z.as_deref();
                    packet.vertices.iter().enumerate().all(|(ti, t)| {
                        t.iter().enumerate().all(|(k, &[x, y])| {
                            let z = zs.and_then(|v| v.get(ti)).map_or(0.0, |tz| tz[k]);
                            lin.eval_ndc([x, y, z], &packet.state.values)
                                .is_some_and(|[nx, ny, _]| push_ndc(nx, ny))
                        })
                    })
                } else {
                    false
                }
            } else {
                false
            };
            if ok && min_x <= max_x && min_y <= max_y {
                bx[0] = (min_x.floor() as i32).max(cx0);
                bx[1] = (min_y.floor() as i32).max(cy0);
                bx[2] = (max_x.ceil() as i32).min(cx1);
                bx[3] = (max_y.ceil() as i32).min(cy1);
                if bx[0] >= bx[2] || bx[1] >= bx[3] {
                    continue;
                }
            }
        }
        ux0 = ux0.min(bx[0]);
        uy0 = uy0.min(bx[1]);
        ux1 = ux1.max(bx[2]);
        uy1 = uy1.max(bx[3]);
        if ux0 <= 0 && uy0 <= 0 && ux1 >= w && uy1 >= h {
            return None;
        }
    }
    if ux0 >= ux1 || uy0 >= uy1 {
        Some([0, 0, 0, 0])
    } else {
        Some([ux0, uy0, ux1 - ux0, uy1 - uy0])
    }
}

mod rasters;
mod tiles;
pub(super) use rasters::Rasters;

/// Conservative 16×16 tile execution range for a `ColorLoad::Keep` pass with no
/// FBD color/depth clear and no mid-pass clears. Returns `(aligned_scissor,
/// [min_tx, min_ty, max_tx, max_ty])` when strictly smaller than the full FBO.
pub(super) fn pass_tile_bounds(
    size: [u32; 2],
    packets: &[Packet],
    rasters: &Rasters,
) -> Option<([i32; 4], [u32; 4])> {
    if packets.is_empty() || size[0] == 0 || size[1] == 0 {
        return None;
    }
    let w = size[0] as i32;
    let h = size[1] as i32;
    let full = [0, 0, w, h];
    if packets.len() >= 2 {
        for (idx, packet) in packets.iter().enumerate() {
            let state = rasters.get(idx);
            let sc = state.scissor.unwrap_or(full);
            let (cx0, cy0, cx1, cy1) = if state.primitive == g31_linux::Primitive::Triangles {
                let vp = state.viewport.unwrap_or(full);
                (
                    vp[0].max(sc[0]).max(0),
                    vp[1].max(sc[1]).max(0),
                    vp[0]
                        .saturating_add(vp[2])
                        .min(sc[0].saturating_add(sc[2]))
                        .min(w),
                    vp[1]
                        .saturating_add(vp[3])
                        .min(sc[1].saturating_add(sc[3]))
                        .min(h),
                )
            } else {
                (
                    sc[0].max(0),
                    sc[1].max(0),
                    sc[0].saturating_add(sc[2]).min(w),
                    sc[1].saturating_add(sc[3]).min(h),
                )
            };
            if cx0 <= 0 && cy0 <= 0 && cx1 >= w && cy1 >= h {
                let prog = &packet.state.program;
                let can_bound = state.primitive == g31_linux::Primitive::Triangles
                    && packet.indexed.is_none()
                    && packet.generated.is_none()
                    && if let Some(gm) = &packet.general_mesh {
                        (gm.mesh.is_small() && prog.positions().is_some())
                            || (prog.direct_clip_xy() && gm.mesh.xyuv_bounds().is_some())
                            || (gm.mesh.primitives() <= 128
                                && (prog.affine_pos2d().is_some()
                                    || prog.linear_pos3d().is_some()
                                    || prog.tile_position().is_some()))
                    } else {
                        packet.vertices.len() <= 128
                            && (prog.direct_clip_xy()
                                || prog.affine_pos2d().is_some()
                                || prog.linear_pos3d().is_some()
                                || prog.tile_position().is_some())
                    };
                if !can_bound {
                    return None;
                }
            }
        }
    }
    let mut ux0 = i32::MAX;
    let mut uy0 = i32::MAX;
    let mut ux1 = i32::MIN;
    let mut uy1 = i32::MIN;
    for (idx, packet) in packets.iter().enumerate() {
        let state = rasters.get(idx);
        let sc = state.scissor.unwrap_or(full);
        let (cx0, cy0, cx1, cy1) = if state.primitive == g31_linux::Primitive::Triangles {
            let vp = state.viewport.unwrap_or(full);
            (
                vp[0].max(sc[0]).max(0),
                vp[1].max(sc[1]).max(0),
                vp[0]
                    .saturating_add(vp[2])
                    .min(sc[0].saturating_add(sc[2]))
                    .min(w),
                vp[1]
                    .saturating_add(vp[3])
                    .min(sc[1].saturating_add(sc[3]))
                    .min(h),
            )
        } else {
            (
                sc[0].max(0),
                sc[1].max(0),
                sc[0].saturating_add(sc[2]).min(w),
                sc[1].saturating_add(sc[3]).min(h),
            )
        };
        if cx0 >= cx1 || cy0 >= cy1 {
            continue;
        }
        let mut bx = [cx0, cy0, cx1, cy1];
        if state.primitive == g31_linux::Primitive::Triangles
            && packet.indexed.is_none()
            && packet.generated.is_none()
        {
            let vp = state.viewport.unwrap_or(full);
            let sx = vp[2] as f32 * 0.5;
            let sy_mag = vp[3] as f32 * 0.5;
            let sy = if state.flip_y { -sy_mag } else { sy_mag };
            let tx = vp[0] as f32 + sx;
            let ty = vp[1] as f32 + sy_mag;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut push_ndc = |nx: f32, ny: f32| -> bool {
                let wx = nx * sx + tx;
                let wy = ny * sy + ty;
                if !wx.is_finite() || !wy.is_finite() {
                    return false;
                }
                min_x = min_x.min(wx);
                min_y = min_y.min(wy);
                max_x = max_x.max(wx);
                max_y = max_y.max(wy);
                true
            };
            let prog = &packet.state.program;
            let values = &packet.state.values;
            let mesh = packet.general_mesh.as_ref();
            let small = mesh.and_then(|gm| gm.mesh.bounds(prog, values, |_| false));
            let ok = if let Some([left, top, right, bottom]) = small {
                push_ndc(left, top) && push_ndc(right, bottom)
            } else if prog.direct_clip_xy() {
                tiles::direct_xy(packet, 128, &mut push_ndc)
            } else if let Some(aff) = prog.affine_pos2d() {
                if let Some(gm) = &packet.general_mesh {
                    gm.for_each_xyz(usize::from(aff.attr), 128, |[x, y, _]| {
                        aff.eval([x, y], &packet.state.values)
                            .is_some_and(|[nx, ny]| push_ndc(nx, ny))
                    })
                } else if aff.attr == 0
                    && !packet.vertices.is_empty()
                    && packet.vertices.len() <= 128
                    && packet.position_w.is_none()
                {
                    packet.vertices.iter().all(|t| {
                        t.iter().all(|&xy| {
                            aff.eval(xy, &packet.state.values)
                                .is_some_and(|[nx, ny]| push_ndc(nx, ny))
                        })
                    })
                } else {
                    false
                }
            } else if let Some(lin) = prog.linear_pos3d() {
                if let Some(gm) = &packet.general_mesh {
                    gm.for_each_xyz(usize::from(lin.attr), 128, |xyz| {
                        lin.eval_ndc(xyz, &packet.state.values)
                            .is_some_and(|[nx, ny, _]| push_ndc(nx, ny))
                    })
                } else if lin.attr == 0
                    && !packet.vertices.is_empty()
                    && packet.vertices.len() <= 128
                    && packet.position_w.is_none()
                {
                    let zs = packet.position_z.as_deref();
                    packet.vertices.iter().enumerate().all(|(ti, t)| {
                        t.iter().enumerate().all(|(k, &[x, y])| {
                            let z = zs.and_then(|v| v.get(ti)).map_or(0.0, |tz| tz[k]);
                            lin.eval_ndc([x, y, z], &packet.state.values)
                                .is_some_and(|[nx, ny, _]| push_ndc(nx, ny))
                        })
                    })
                } else {
                    false
                }
            } else {
                false
            };
            if ok && min_x <= max_x && min_y <= max_y {
                bx[0] = (min_x.floor() as i32 - 1).max(cx0);
                bx[1] = (min_y.floor() as i32 - 1).max(cy0);
                bx[2] = (max_x.ceil() as i32 + 1).min(cx1);
                bx[3] = (max_y.ceil() as i32 + 1).min(cy1);
                if bx[0] >= bx[2] || bx[1] >= bx[3] {
                    continue;
                }
            } else if let Some(bounds) = tiles::narrow(packet, vp, state.flip_y, bx) {
                bx = bounds;
            }
        }
        ux0 = ux0.min(bx[0]);
        uy0 = uy0.min(bx[1]);
        ux1 = ux1.max(bx[2]);
        uy1 = uy1.max(bx[3]);
        if ux0 <= 0 && uy0 <= 0 && ux1 >= w && uy1 >= h {
            return None;
        }
    }
    if ux0 >= ux1 || uy0 >= uy1 {
        return None;
    }
    let last_x = (size[0] - 1) >> 4;
    let last_y = (size[1] - 1) >> 4;
    let tx0 = ((ux0 as u32) >> 4) & !1;
    let ty0 = ((uy0 as u32) >> 4) & !1;
    let tx1 = ((((ux1 as u32) - 1) >> 4) | 1).min(last_x);
    let ty1 = ((((uy1 as u32) - 1) >> 4) | 1).min(last_y);
    if tx0 == 0 && ty0 == 0 && tx1 == last_x && ty1 == last_y {
        return None;
    }
    let sx0 = (tx0 * 16) as i32;
    let sy0 = (ty0 * 16) as i32;
    let sw = (((tx1 - tx0 + 1) * 16) as i32).min(w - sx0);
    let sh = (((ty1 - ty0 + 1) * 16) as i32).min(h - sy0);
    Some(([sx0, sy0, sw, sh], [tx0, ty0, tx1, ty1]))
}

pub(super) struct Flight {
    token: running::Running,
    // Retain one reference per run until the vendor regains its target.
    // Otherwise a very fast completion could skip the final poll.
    generations: Vec<query::Occlusion>,
}

impl Inputs {
    /// Whether no draw of the pass has to come apart.
    pub(super) fn draws_whole(&self) -> bool {
        self.barriers.is_empty()
            && self.pending.iter().all(|p| {
                p.generated.is_none()
                    && !p.raster.expands()
                    && p.raster.passes() == 1
                    && g31_linux::is_packable_program(&p.state.program)
            })
    }
}

fn generations(i: &Inputs) -> Result<Vec<query::Occlusion>> {
    let mut set = Vec::<query::Occlusion>::new();
    set.try_reserve_exact(i.pending.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for q in i.pending.iter().filter_map(|p| p.occlusion.as_ref()) {
        if !set.last().is_some_and(|x| x.ptr_eq(q)) {
            set.push(q.clone());
        }
    }
    Ok(set)
}

impl Flight {
    fn retire(&self, wait: bool) -> io::Result<bool> {
        if wait {
            self.token.wait(TIMEOUT).map(|()| true)
        } else {
            self.token.poll()
        }
    }
}

#[track_caller]
fn fail(c: &mut Binding) -> i32 {
    if let Some(old) = c.inputs.flight.take() {
        for q in old.generations {
            q.mark_failed();
        }
    }
    lose(c);
    -1
}

pub(super) fn before_bound(c: &mut Binding, wait: bool) -> Option<i32> {
    if lost(c) {
        return Some(fail(c));
    }
    // Even a nonblocking query poll must give recorded batches a chance
    // to progress. Ordinary CPU recording only polls completed fences.
    if wait && super::drain_server_waits(c).is_err() {
        return Some(fail(c));
    }
    if handoff::dispatch_batches(c).is_err() {
        return Some(fail(c));
    }
    match handoff::ready(c, wait) {
        Ok(true) => (),
        // An earlier user FBO is still completing. The current target has
        // not submitted anything, so it must not acquire a depth/owner pin.
        Ok(false) => return Some(RETRY),
        Err(_) => return Some(fail(c)),
    }
    if let Some(flight) = &c.inputs.flight {
        match flight.retire(wait) {
            Ok(false) => return Some(PENDING),
            Err(_) => return Some(fail(c)),
            Ok(true) => {
                c.inputs.flight = None;
                // Report this batch's result to the surface before
                // accepting a subsequent batch with its own depth state.
                if !wait {
                    return Some(0);
                }
            }
        }
    }
    if c.inputs.copy_target.is_some()
        && let Err(e) = super::flush_copy_target(c, false)
    {
        if e == 0x507 {
            return Some(fail(c));
        }
        super::super::dispatch::record_error(e);
        return Some(if e == OUT_OF_MEMORY {
            g31_abi::NO_MEMORY
        } else {
            g31_abi::INVALID_LAYOUT
        });
    }
    if !has_work(c) {
        return Some(0);
    }
    if !wait {
        match storage::raster_ready(c) {
            Ok(false) => return Some(RETRY),
            Err(_) => return Some(fail(c)),
            Ok(true) => (),
        }
    }
    None
}

pub(in crate::gl) fn before_flush(wait: bool) -> Option<i32> {
    within(|c| Ok(Some(before_bound(c, wait)))).unwrap_or(Some(0))
}

pub(super) fn launch(device: &Device, colors: &Colors, depth: Option<&Plane>, flip_y: bool) -> i32 {
    let result = within(|c| {
        let ready = generations(&c.inputs).and_then(|generations| {
            // Tests let another thread wait for one job after the other.
            let apart = super::audited();
            let token = match submit_bound(c, device, colors, depth, flip_y, apart)? {
                Flush::Streaming(run) => run,
                Flush::Rejected(g31_abi::BUSY) => return Ok(RETRY),
                Flush::Rejected(code) => return Ok(code),
                Flush::Active {
                    fence,
                    write,
                    held,
                    _reads,
                } => {
                    let (token, done) = running::Running::pair_completion();
                    fence.on_complete(move |ok| {
                        drop(_reads);
                        if ok {
                            for lease in write.into_iter().chain(held) {
                                lease.complete();
                            }
                        } else {
                            drop((write, held));
                        }
                        done.complete(ok);
                    });
                    token
                }
            };
            c.inputs.flight = Some(Flight { token, generations });
            Ok(PENDING)
        });
        Ok(Some(ready))
    });
    match result {
        Some(Ok(code)) => code,
        Some(Err(e)) => {
            super::super::dispatch::record_error(e);
            match e {
                OUT_OF_MEMORY => g31_abi::NO_MEMORY,
                0x507 => -1,
                _ => g31_abi::INVALID_LAYOUT,
            }
        }
        None => g31_abi::INVALID_LAYOUT,
    }
}

pub(super) type Clear = (usize, super::super::raster::State, u32, ClearColor);

#[derive(Clone, Copy)]
pub(super) struct PreparedClear {
    index: usize,
    rgba: [f32; 4],
    state: g31_linux::RasterState,
}
use g31_linux::{
    BatchDraw, ColorAttachment, ColorLoad, MrtColor, MrtOp, RasterDraw, RenderOp, Triangle,
};

/// Every property used to turn a packet into fragments is frozen before
/// handing the pass to the device. No callback reads a current binding.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub multi: bool,
    /// The only color target has no alpha.
    pub opaque: bool,
    pub flip_y: bool,
    pub attached: bool,
    pub has_depth: bool,
    pub has_stencil: bool,
    pub operations: usize,
}

pub(super) struct Commands<'a> {
    pub ops: Vec<RenderOp<'a>>,
    pub mrt: Vec<MrtOp<'a>>,
}
/// The draws of a pass with several targets or samples, and the clears between them.
#[derive(Default)]
pub(super) struct Ops<'a> {
    pub draws: Vec<g31_linux::RoutedDraw<'a>>,
    pub clears: Vec<g31_linux::PassClear>,
}

impl Layout {
    #[inline]
    pub(super) fn raster(
        &self,
        packet: &Packet,
        height: u32,
        samples: u32,
    ) -> Result<g31_linux::RasterState> {
        let mut state = packet.raster.resolve(height, self.flip_y, self.attached)?;
        packet.raster.samples.apply(&mut state, samples);
        if !self.has_depth {
            state.depth_bias = None;
            state.depth = None;
        }
        if !self.has_stencil {
            state.stencil = None;
            state.stencil_back = None;
        }
        if self.opaque && !self.multi {
            state.blend = state.blend.for_opaque_target();
        }
        Ok(state)
    }

    // Bind each captured program, uniform bank, texture and raster state
    // once. The Linux list writer consumes the already assembled slices
    // directly and validates all columns, including the last instance.
    #[cfg(test)]
    pub(super) fn lists<'a>(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        packets: &'a [Packet],
        images: &'a [Option<Prepared>],
        rasters: &'a Rasters,
    ) -> Result<Option<g31_linux::PreparedLists<'a>>> {
        let images = ImageList::Slice(images);
        let draws = self.list_draws(size, packets, &[], images, rasters, Preload::default())?;
        let Some(draws) = draws else {
            return Ok(None);
        };
        self.lists_of(size, stride, clear, &draws)
    }

    pub(super) fn prepare_clears(
        &self,
        height: u32,
        clears: &[Clear],
    ) -> Result<Vec<PreparedClear>> {
        let mut out = Vec::new();
        if clears.is_empty() {
            return Ok(out);
        }
        out.try_reserve_exact(clears.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for &(index, ref rstate, mask, color) in clears {
            let patch = rstate.rect_clear(height, self.flip_y, self.attached, mask, color)?;
            if patch.color_mask == 0 && patch.depth.is_none() && patch.stencil.is_none() {
                continue;
            }
            if patch.scissor.is_some_and(|r| r[2] == 0 || r[3] == 0) {
                continue;
            }
            let state = patch.state(self.attached).map_err(|_| INVALID_OPERATION)?;
            out.push(PreparedClear {
                index,
                rgba: color.to_floats(),
                state,
            });
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ImageList<'a> {
    /// So many draws without any.
    None(usize),
    Slice(&'a [Option<Prepared>]),
    Unique(&'a [Prepared], &'a [Option<usize>]),
}

impl<'a> ImageList<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::None(draws) => draws,
            Self::Slice(s) => s.len(),
            Self::Unique(_, m) => m.len(),
        }
    }

    #[inline]
    pub(super) fn get(self, idx: usize) -> Option<&'a g31_linux::SampledImage> {
        match self {
            Self::None(_) => None,
            Self::Slice(s) => s[idx].as_ref().map(|t| &t.image),
            Self::Unique(items, m) => m[idx].map(|i| &items[i].image),
        }
    }
}

#[inline]
fn mesh_draw<'a>(
    packet: &'a Packet,
    state: &'a g31_linux::RasterState,
    image: Option<&'a g31_linux::SampledImage>,
) -> Option<g31_linux::ListDraw<'a>> {
    let mesh = &*packet.general_mesh.as_ref()?.mesh;
    let Recorded { source, values } = &packet.state;
    Some(g31_linux::ListDraw::GeneralMesh {
        mesh,
        program: &source.program,
        uniforms: values,
        texture: image,
        state: state.into(),
    })
}

impl Layout {
    /// A packet as one draw with all of its vertices. None if another job has
    /// to make them.
    pub(super) fn list_draw<'a>(
        &self,
        packet: &'a Packet,
        state: &'a g31_linux::RasterState,
        image: Option<&'a g31_linux::SampledImage>,
        size: [u32; 2],
    ) -> Result<Option<g31_linux::ListDraw<'a>>> {
        if let Some(draw) = mesh_draw(packet, state, image) {
            return Ok(Some(draw));
        }
        let program = &packet.state.program;
        let uniforms = &packet.state.values;
        let (mut state, external) = polygon::state_for(packet, *state, 0, 0, size, self.has_depth)?;
        if external {
            return Ok(None);
        }
        state.uv = None;
        state.colors = None;
        state.position_z = None;
        if let Some(indexed) = &packet.indexed {
            if image.is_some() {
                return Err(INVALID_OPERATION);
            }
            return Ok(Some(g31_linux::ListDraw::Indexed {
                mesh: &indexed.mesh,
                program,
                uniforms,
                state: state.into(),
            }));
        }
        Ok(Some(g31_linux::ListDraw::arrays(
            g31_linux::TriangleArrays {
                program,
                uniforms,
                texture: image,
                state: state.into(),
                per_instance: packet.per_instance,
                points: &packet.vertices,
                z: packet.position_z.as_deref(),
                uv: packet.uv.as_deref(),
                colors: packet.colors.as_deref(),
                extra: packet.extra.as_deref(),
            },
        )))
    }

    /// All draws of a pass with a single target, in order. Optional fullscreen
    /// preload quads come before those of the program, and clears of a part or
    /// with a mask between them, so that `ColorLoad::Keep`, depth-restore and
    /// mid-pass clear passes stay packed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn list_draws<'a>(
        &self,
        size: [u32; 2],
        packets: &'a [Packet],
        clear_ops: &'a [PreparedClear],
        images: ImageList<'a>,
        rasters: &'a Rasters,
        preload: Preload<'a>,
    ) -> Result<Option<Vec<g31_linux::ListDraw<'a>>>> {
        let extra = usize::from(preload.color.is_some())
            + usize::from(preload.depth_only.is_some())
            + clear_ops.len();
        if self.multi || images.len() != packets.len() {
            return Err(INVALID_OPERATION);
        }
        const FULL_TRI_PTS: [[[f32; 2]; 3]; 1] = [[[-1., -1.], [3., -1.], [-1., 3.]]];
        const FULL_TRI_UV: [[[f32; 2]; 3]; 1] = [[[0., 0.], [2., 0.], [0., 2.]]];
        const FULL_QUAD_PTS: [[[f32; 2]; 3]; 2] = [
            [[-1., -1.], [1., -1.], [-1., 1.]],
            [[1., -1.], [1., 1.], [-1., 1.]],
        ];
        const FULL_QUAD_UV: [[[f32; 2]; 3]; 2] = [
            [[0., 0.], [1., 0.], [0., 1.]],
            [[1., 0.], [1., 1.], [0., 1.]],
        ];
        type TriSlice = &'static [[[f32; 2]; 3]];
        let (full_pts, full_uv): (TriSlice, TriSlice) = if cfg!(any(test, debug_assertions)) {
            (&FULL_QUAD_PTS, &FULL_QUAD_UV)
        } else {
            (&FULL_TRI_PTS, &FULL_TRI_UV)
        };
        let cover = |program: &'a g31_compiler::graphics::Program,
                     uniforms: &'a [f32],
                     texture: Option<&'a g31_linux::SampledImage>,
                     state: g31_linux::RasterState| {
            g31_linux::TriangleArrays {
                program,
                uniforms,
                texture,
                state: state.into(),
                per_instance: full_pts.len(),
                points: full_pts,
                z: None,
                uv: texture.map(|_| full_uv),
                colors: None,
                extra: None,
            }
        };
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(packets.len() + extra)
            .map_err(|_| OUT_OF_MEMORY)?;
        if let Some(color_view) = preload.color {
            let program = g31_linux::color_preload_program().map_err(|_| INVALID_OPERATION)?;
            let state = g31_linux::RasterState {
                scissor: preload.color_scissor,
                ..Default::default()
            };
            let mut draw = cover(program, &[], Some(color_view), state);
            if let Some(geometry) = preload.color_geometry {
                draw.points = &geometry.points;
                draw.uv = Some(&geometry.uv);
                draw.per_instance = geometry.points.len();
            }
            draws.push(g31_linux::ListDraw::arrays(draw));
        }
        if let Some(depth_view) = preload.depth_only {
            let depth_scissor = if preload.depth_full {
                preload.color_scissor
            } else if cfg!(any(test, debug_assertions)) {
                None
            } else {
                depth_read_bbox(size, packets, rasters)
            };
            if depth_scissor != Some([0, 0, 0, 0]) {
                let (program, state) = if preload.depth_full && !preload.only_depths {
                    (
                        g31_linux::depth_restore_program(),
                        g31_linux::RasterState::depth_restore(),
                    )
                } else {
                    (
                        g31_linux::depth_only_restore_program(),
                        g31_linux::RasterState::depth_only_restore(),
                    )
                };
                let program = program.map_err(|_| INVALID_OPERATION)?;
                let state = g31_linux::RasterState {
                    scissor: depth_scissor,
                    ..state
                };
                let draw = cover(program, &[], Some(depth_view), state);
                draws.push(g31_linux::ListDraw::arrays(draw));
            }
        }
        let mut clears = clear_ops.iter().peekable();
        for idx in 0..=packets.len() {
            while let Some(c) = clears.next_if(|c| c.index == idx) {
                let program = g31_linux::clear_quad_program().map_err(|_| INVALID_OPERATION)?;
                let draw = cover(program, &c.rgba, None, c.state);
                draws.push(g31_linux::ListDraw::arrays(draw));
            }
            let Some(packet) = packets.get(idx) else {
                break;
            };
            let (state, image) = (rasters.get(idx), images.get(idx));
            // Most draws are meshes. Do not move them more than once.
            if let Some(draw) = mesh_draw(packet, state, image) {
                draws.push(draw);
                continue;
            }
            let Some(draw) = self.list_draw(packet, state, image, size)? else {
                return Ok(None);
            };
            draws.push(draw);
        }
        Ok(Some(draws))
    }

    /// The draws and clears of a pass with several targets or samples. None if
    /// some of them have to be drawn one primitive at a time.
    pub(super) fn ops<'a>(
        &self,
        dst: &Plane,
        packets: &'a [Packet],
        clears: &[Clear],
        images: ImageList<'a>,
        rasters: &'a Rasters,
    ) -> Result<Option<Ops<'a>>> {
        let height = dst.size[1];
        let mut ops = Ops::default();
        ops.draws
            .try_reserve_exact(packets.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for (behind, state, mask, color) in clears {
            ops.clears.push(g31_linux::PassClear {
                behind: *behind,
                clear: state.rect_clear(height, self.flip_y, self.attached, *mask, *color)?,
                masks: state.masks(),
            });
        }
        for (idx, packet) in packets.iter().enumerate() {
            if packet.raster.passes() != 1 {
                return Ok(None);
            }
            let state = rasters.get(idx);
            let Some(draw) = self.list_draw(packet, state, images.get(idx), dst.size)? else {
                return Ok(None);
            };
            ops.draws.push(g31_linux::RoutedDraw {
                draw,
                blend: packet.blends(),
                masks: packet.raster.masks(),
            });
        }
        Ok(Some(ops))
    }

    /// Lists for the general path, if it can draw all of them.
    pub(super) fn lists_of<'a>(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[g31_linux::ListDraw<'a>],
    ) -> Result<Option<g31_linux::PreparedLists<'a>>> {
        g31_linux::PreparedLists::prepare_draws(size, stride, clear, draws, self.attached).map_err(
            |e| {
                if e.kind() == io::ErrorKind::OutOfMemory {
                    OUT_OF_MEMORY
                } else {
                    INVALID_OPERATION
                }
            },
        )
    }

    pub(super) fn commands<'a>(
        &self,
        dst: &Plane,
        packets: &'a [Packet],
        clears: &[Clear],
        images: ImageList<'a>,
        expanded: &'a polygon::Prepared,
    ) -> Result<Commands<'a>> {
        let Self {
            multi,
            flip_y,
            attached,
            has_depth,
            operations,
            ..
        } = *self;
        // Each primitive becomes a command of its own.
        if operations > MAX_TRIANGLES {
            return Err(OUT_OF_MEMORY);
        }
        let height = dst.size[1];
        let mut ops = Vec::new();
        let mut mrt = Vec::new();
        if multi {
            mrt.try_reserve_exact(operations)
        } else {
            ops.try_reserve_exact(operations)
        }
        .map_err(|_| OUT_OF_MEMORY)?;
        let mut clears = clears.iter().peekable();
        for index in 0..=images.len() {
            while clears.peek().is_some_and(|v| v.0 == index) {
                let Some((_, state, mask, color)) = clears.next() else {
                    break;
                };
                let patch = state.rect_clear(height, flip_y, attached, *mask, *color)?;
                if multi {
                    mrt.push(MrtOp::Clear {
                        clear: patch,
                        masks: state.masks(),
                    })
                } else {
                    ops.push(RenderOp::Clear(patch))
                }
            }
            let Some(packet) = packets.get(index) else {
                break;
            };
            let image = images.get(index);
            let state = self.raster(packet, height, dst.samples)?;
            let extra = packet.fallback_extra()?;
            for v in 0..packet.primitives() {
                let (points, z) = packet.fallback_points(v);
                for side in 0..packet.raster.passes() {
                    let (mut native, external) =
                        polygon::state_for(packet, state, v, side, dst.size, has_depth)?;
                    if let Some(z) = z {
                        native.position_z = Some(z);
                    }
                    if let Some(w) = packet.fallback_position_w(v) {
                        native.position_w = Some(w);
                    }
                    if let Some(uv) = packet.fallback_uv(v) {
                        native.uv = Some(uv);
                    }
                    if let Some(colors) = packet.fallback_colors(v) {
                        native.colors = Some(colors);
                    }
                    let draw = RasterDraw {
                        extra: extra.map(|rows| &rows[v]),
                        occlusion: packet
                            .occlusion
                            .as_ref()
                            .map(query::Occlusion::allocated)
                            .transpose()?,
                        state: native,
                        texture: image,
                        draw: BatchDraw {
                            program: &packet.state.program,
                            uniforms: &packet.state.values,
                            triangle: Triangle {
                                size: dst.size,
                                stride: dst.stride,
                                points,
                                clear: ClearColor::default(),
                                color: [0; 4],
                            },
                        },
                    };
                    if external {
                        let (source, triangle) = expanded.get(side, index, v)?;
                        mrt.push(MrtOp::Expanded {
                            draw,
                            source,
                            triangle,
                            blend: packet.blends(),
                            masks: packet.raster.masks(),
                        });
                    } else if multi {
                        mrt.push(MrtOp::Draw {
                            draw,
                            blend: packet.blends(),
                            masks: packet.raster.masks(),
                        })
                    } else {
                        ops.push(RenderOp::Draw(draw))
                    }
                }
            }
        }

        Ok(Commands { ops, mrt })
    }
}

struct Batch {
    device: Device,
    colors: Colors,
    depth: Option<Plane>,
    count: usize,
    layout: Layout,
    clear: Option<ClearColor>,
    zs: (f32, u8),
    restore: bool,
    packets: Vec<Packet>,
    clears: Vec<Clear>,
    barriers: Vec<usize>,
    expanded: polygon::Prepared,
    images: handoff::PreparedReads,
    cursor: g31_linux::StreamCursor,
    raster: bool,
}

fn invalid(code: u32) -> io::Error {
    io::Error::other(format!(
        "deferred raster command failed with GL error {code:x}"
    ))
}

impl Batch {
    fn step(&mut self, previous: Option<&Fence>) -> io::Result<Option<Fence>> {
        // Polygon expansion is an independent JS1 chain. Never feed its
        // fence into the raster cursor as if it had written the target.
        let previous = if self.raster {
            previous
        } else {
            if let Some(next) = self
                .expanded
                .issue(&self.device, &self.packets)
                .map_err(invalid)?
            {
                return Ok(Some(next));
            }
            self.raster = true;
            None
        };
        let dst = self
            .colors
            .iter()
            .flatten()
            .next()
            .ok_or_else(|| invalid(INVALID_OPERATION))?;
        let Commands { ops, mrt } = self
            .layout
            .commands(
                dst,
                &self.packets,
                &self.clears,
                self.images.as_list(),
                &self.expanded,
            )
            .map_err(invalid)?;
        let ds = self.depth.as_ref().map(|z| z.as_depth(self.zs));
        let load = self.clear.map_or(ColorLoad::Keep, ColorLoad::Clear);
        let cursor = &mut self.cursor;
        let device = &self.device;
        if self.layout.multi {
            let targets = self.colors.each_ref().map(|p| {
                p.as_ref().map(|plane| MrtColor {
                    opaque: plane.opaque(),
                    format: plane.target_format(),
                    target: color(plane),
                    offset: u64::from(plane.offset),
                    load,
                })
            });
            device.render_pass_step_mrt_ordered(
                &targets[..self.count],
                &mrt,
                ds,
                self.restore,
                dst.samples,
                &self.barriers,
                cursor,
                previous,
            )
        } else if dst.samples == 4 {
            device.render_pass_step_msaa4(
                color(dst),
                u64::from(dst.offset),
                load,
                &ops,
                ds,
                self.restore,
                cursor,
                previous,
            )
        } else {
            device.render_pass_step(
                color(dst),
                u64::from(dst.offset),
                load,
                &ops,
                ds,
                self.restore,
                cursor,
                previous,
            )
        }
    }
}

pub(super) fn color(plane: &Plane) -> ColorAttachment<'_> {
    ColorAttachment {
        buffer: &plane.buffer,
        size: plane.size,
        stride: plane.stride,
        bgra: plane.bgra(),
    }
}

pub(super) struct Submission {
    pub permit: g31_linux::StreamPermit,
    pub expanded: polygon::Prepared,
    pub images: handoff::PreparedReads,
    pub write: Vec<g31_linux::ImageWrite>,
    pub colors: Colors,
    pub depth: Option<Plane>,
    pub depth_state: Option<(
        Arc<super::super::framebuffer::DepthState>,
        super::super::framebuffer::DepthPublish,
        bool,
    )>,
    pub zs: (f32, u8),
    pub count: usize,
    pub layout: Layout,
    pub restore: bool,
}

impl Submission {
    pub(super) fn start(self, device: &Device, i: &mut Inputs) -> Flush {
        let Self {
            permit,
            expanded,
            images,
            write,
            colors,
            depth,
            depth_state,
            zs,
            count,
            layout,
            restore,
        } = self;
        let mut stream = Batch {
            device: device.clone(),
            colors,
            depth,
            count,
            layout,
            restore,
            images,
            expanded,
            clear: i.clear,
            zs,
            packets: std::mem::take(&mut i.pending),
            clears: std::mem::take(&mut i.clears),
            barriers: std::mem::take(&mut i.barriers),
            cursor: Default::default(),
            raster: false,
        };
        let (token, finish) = running::Running::pair();
        let accepted = permit.start(
            TIMEOUT,
            move |prior| stream.step(prior),
            move |ok| {
                if ok {
                    for lease in write {
                        lease.complete();
                    }
                } else {
                    drop(write);
                }
                finish(ok);
            },
        );
        i.submitted(accepted.is_ok());
        if accepted.is_err() {
            return Flush::Rejected(-1);
        }
        if let Some((z, state, stencil)) = depth_state {
            z.publish(state, stencil);
        }
        Flush::Streaming(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::dispatch::table;
    const ANY: u32 = 0x8c2f;
    const AVAILABLE: u32 = 0x8867;

    fn observe(name: u32, error: extern "C" fn() -> u32, expected: u32) -> u32 {
        let mut ready = 0xcafe;
        // SAFETY: the resident table returns the matching scalar signature.
        unsafe {
            let function = ((*table()).get_proc)(c"glGetQueryObjectuiv".as_ptr());
            assert!(!function.is_null());
            let result: unsafe extern "C" fn(u32, u32, *mut u32) = std::mem::transmute(function);
            result(name, AVAILABLE, &mut ready);
        }
        assert_eq!(error(), expected);
        ready
    }
    fn poll() -> i32 {
        // SAFETY: none of these polls needs a new default target.
        unsafe {
            poll_occlusion(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
                false,
            )
        }
    }

    fn start() -> impl FnOnce(bool) + Send + 'static {
        let (token, notify) = running::Running::mock();
        current(|c| {
            let generations = generations(&c.inputs)?;
            assert_eq!(generations.len(), 1);
            c.inputs.submitted(true);
            c.inputs.flight = Some(Flight { token, generations });
            Ok(())
        });
        notify
    }

    fn draw() {
        // SAFETY: only disabled arrays with constant generic attributes.
        unsafe {
            arrays(TRIANGLES, 0, 3);
        }
    }

    fn operations() -> (u32, extern "C" fn(u32, u32), extern "C" fn(u32)) {
        // SAFETY: use the resident table's GL prototypes and a valid name slot.
        unsafe {
            let get = (*table()).get_proc;
            let names: unsafe extern "C" fn(i32, *mut u32) =
                std::mem::transmute(get(c"glGenQueries".as_ptr()));
            let begin: extern "C" fn(u32, u32) = std::mem::transmute(get(c"glBeginQuery".as_ptr()));
            let end: extern "C" fn(u32) = std::mem::transmute(get(c"glEndQuery".as_ptr()));
            let mut id = 0;
            names(1, &mut id);
            assert_ne!(id, 0);
            (id, begin, end)
        }
    }

    #[test]
    fn packed_draws_use_their_own_four_sample_coverage() {
        let (_ctx, error) = capture::open([0, 1, 3]);
        for mask in [0x5, 0xa] {
            current(|c| {
                *c.raster.samples.flag(c.client, 0x8e51)? = true;
                *c.raster.samples.flag(c.client, 0x809e)? = mask == 0xa;
                c.raster.samples.mask = mask;
                Ok(())
            });
            draw();
        }
        assert_eq!(error(), 0);
        assert!(current(|c| {
            let layout = Layout {
                multi: false,
                opaque: false,
                flip_y: false,
                attached: true,
                has_depth: true,
                has_stencil: false,
                operations: 2,
            };
            let mut rasters = Rasters::new(&layout, &c.inputs.pending, 96, 4)?;
            rasters.repeat();
            let [first, second, third] = [0, 1, 2].map(|i| rasters.get(i));
            assert_eq!((first.sample_mask, first.alpha_to_coverage), (5, false));
            assert_eq!((second.sample_mask, second.alpha_to_coverage), (10, true));
            assert!(std::ptr::eq(second, third));
            let mut more = Rasters::new(&layout, &c.inputs.pending[..1], 96, 0)?;
            let alone = *more.get(0);
            assert_eq!(alone, layout.raster(&c.inputs.pending[0], 96, 0)?);
            let second = *second;
            rasters.append(&mut more);
            assert_eq!([2, 3].map(|i| *rasters.get(i)), [second, alone]);
            Ok(true)
        }));
    }

    #[test]
    fn full_clear_cannot_erase_queried_packets_or_count_as_a_draw() {
        let (_ctx, error) = capture::open([0, 1, 3]);
        let (id, begin_query, end_query) = operations();
        draw();
        begin_query(ANY, id);
        draw();
        assert_eq!(clear_mask(0x4000, 0x11223344), 0);
        draw();
        end_query(ANY);
        draw();
        assert_eq!(error(), 0);
        assert_eq!(clear_mask(0x4000, 0x55667788), 0);
        assert_eq!(observe(id, error, 0), 0);
        assert!(query::occlusion_pending(id, false, false));
        begin(0);
        assert_eq!(error(), INVALID_OPERATION);
        current(|c| {
            let i = &c.inputs;
            assert_eq!(i.pending.len(), 4);
            assert_eq!(i.clears.iter().map(|v| v.0).collect::<Vec<_>>(), [2, 4]);
            assert!(i.pending[0].occlusion.is_none() && i.pending[3].occlusion.is_none());
            assert!(
                i.pending[1]
                    .occlusion
                    .as_ref()
                    .unwrap()
                    .ptr_eq(i.pending[2].occlusion.as_ref().unwrap())
            );
            Ok(())
        });
        let done = start();
        for _ in 0..128 {
            assert_eq!(poll(), PENDING);
            assert_eq!(observe(id, error, 0), 0);
            assert!(pending());
        }
        done(true);
        assert!(query::occlusion_pending(id, false, false));
        assert_eq!(poll(), 0);
        assert!(!pending());
        assert_eq!(observe(id, error, 0), 1);
        assert_eq!(poll(), 0);
    }

    #[test]
    fn retire_only_the_submitted_generation_after_name_reuse() {
        let (_ctx, error) = capture::open([0, 1, 3]);
        let (id, begin_query, end_query) = operations();
        begin_query(ANY, id);
        draw();
        end_query(ANY);
        let done = start();
        begin_query(ANY, id);
        draw();
        end_query(ANY);
        assert_eq!(error(), 0);
        current(|c| {
            let first = &c.inputs.flight.as_ref().unwrap().generations[0];
            assert!(!first.ptr_eq(c.inputs.pending[0].occlusion.as_ref().unwrap()));
            Ok(())
        });
        assert_eq!(poll(), PENDING);
        done(true);
        assert_eq!(poll(), 0);
        assert!(pending());
        assert_eq!(observe(id, error, 0), 0);
        assert_eq!(poll(), -1); // no destination supplied to start the new pass
        assert!(query::occlusion_pending(id, false, false));
        assert_eq!(observe(id, error, 0), 0);
        let second = start();
        second(true);
        assert_eq!(before_flush(true), Some(0));
        assert_eq!(observe(id, error, 0), 1);
    }

    #[test]
    fn failed_jobs_leave_the_output_untouched_and_never_report_idle() {
        for wait in [false, true] {
            let (_ctx, error) = capture::open([0, 1, 3]);
            let (id, begin_query, end_query) = operations();
            begin_query(ANY, id);
            draw();
            end_query(ANY);
            assert_eq!(error(), 0);
            let done = start();
            done(false);
            assert_eq!(before_flush(wait), Some(-1));
            assert!(pending());
            assert_eq!(observe(id, error, 0x507), 0xcafe);
            assert_eq!(before_flush(!wait), Some(-1));
        }
    }

    #[test]
    fn end_without_raster_work_never_allocates_a_report() {
        let (_ctx, error) = capture::open([0, 1, 3]);
        let (id, begin_query, end_query) = operations();
        begin_query(ANY, id);
        // SAFETY: no attributes are fetched by a zero-count draw.
        unsafe { arrays(TRIANGLES, 0, 0) };
        assert_eq!(clear_mask(0x4000, 0x11223344), 0);
        end_query(ANY);
        assert_eq!(error(), 0);
        assert!(!query::occlusion_pending(id, false, false));
        assert_eq!(observe(id, error, 0), 1);
        assert!(pending());
    }
}
