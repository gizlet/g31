//! A context can continue recording while a query flush runs. The
//! completion path only owns frozen draw inputs and Linux resources. The
//! vendor keeps the default attachment pinned until it observes retirement.
use super::super::{
    framebuffer::{Colors, Plane},
    texture::Prepared,
};
use super::*;
use g31_abi::{OCCLUSION_PENDING as PENDING, OCCLUSION_RETRY as RETRY};
use g31_linux::{Device, Fence};
use std::{io, time::Duration};

const TIMEOUT: Duration = Duration::from_secs(5);

pub(super) struct Flight {
    token: gpu_draw::Running,
    // Retain one reference per run until the vendor regains its target.
    // Otherwise a very fast completion could skip the final poll.
    generations: Vec<query::Occlusion>,
}

fn generations(i: &Inputs) -> Result<Vec<query::Occlusion>> {
    let mut set = Vec::<query::Occlusion>::new();
    set.try_reserve_exact(i.pending.len() + usize::from(i.gpu_draw.is_some()))
        .map_err(|_| OUT_OF_MEMORY)?;
    for q in i
        .pending
        .iter()
        .filter_map(|p| p.occlusion.as_ref())
        .chain(i.gpu_draw.as_deref().and_then(gpu_draw::Packet::occlusion))
    {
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

fn fail(c: &mut Binding) -> i32 {
    if let Some(old) = c.inputs.flight.take() {
        for q in old.generations {
            q.mark_failed();
        }
    }
    c.inputs.submission_failed = true;
    -1
}

pub(super) fn before_bound(c: &mut Binding, wait: bool) -> Option<i32> {
    if lost(c) {
        return Some(fail(c));
    }
    // Even a nonblocking query poll must give recorded batches a chance
    // to progress. Ordinary CPU recording only polls completed fences.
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
    current(|c| Ok(Some(before_bound(c, wait)))).unwrap_or(Some(0))
}

pub(super) fn launch(device: &Device, colors: &Colors, depth: Option<&Plane>, flip_y: bool) -> i32 {
    let result = current(|c| {
        let ready = generations(&c.inputs).and_then(|generations| {
            let run = match submit_bound(c, device, colors, depth, flip_y, true)? {
                Flush::Streaming(run) => Ok(run),
                Flush::Indirect(job) => job.start(),
                Flush::Rejected(g31_abi::BUSY) => return Ok(RETRY),
                Flush::Rejected(code) => return Ok(code),
                Flush::Active { .. } => unreachable!("deferred pass exported a synchronous fence"),
            };
            let Ok(token) = run else {
                for q in generations {
                    q.mark_failed();
                }
                return Ok(fail(c));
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

type Clear = (usize, super::super::raster::State, u32, [u8; 4]);
use g31_linux::{
    BatchDraw, ColorAttachment, ColorLoad, MrtColor, MrtOp, RasterDraw, RenderOp, Triangle,
};

/// Every property used to turn a packet into fragments is frozen before
/// handing the pass to the device. No callback reads a current binding.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub multi: bool,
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
impl Layout {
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
        }
        Ok(state)
    }

    // Bind each captured program, uniform bank, texture and raster state
    // once. The Linux list writer consumes the already assembled slices
    // directly and validates all columns, including the last instance.
    pub(super) fn lists<'a>(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: [u8; 4],
        packets: &'a [Packet],
        images: &'a [Option<Prepared>],
    ) -> Result<Option<g31_linux::PreparedLists<'a>>> {
        self.lists_with_rasters(size, stride, clear, packets, images, None)
    }

    pub(super) fn lists_with_rasters<'a>(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: [u8; 4],
        packets: &'a [Packet],
        images: &'a [Option<Prepared>],
        precomputed: Option<&[g31_linux::RasterState]>,
    ) -> Result<Option<g31_linux::PreparedLists<'a>>> {
        if self.multi
            || images.len() != packets.len()
            || packets.len() > g31_linux::MAX_PACKED_DRAWS
        {
            return Err(INVALID_OPERATION);
        }
        let mut arrays = Vec::new();
        arrays
            .try_reserve_exact(packets.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for (idx, (packet, image)) in packets.iter().zip(images).enumerate() {
            let mut state = if let Some(rs) = precomputed {
                rs[idx]
            } else {
                self.raster(packet, size[1], 0)?
            };
            if let Some(gm) = &packet.general_mesh {
                state.uv = None;
                state.colors = None;
                state.position_z = None;
                arrays.push(g31_linux::ListDraw::GeneralMesh {
                    mesh: &gm.mesh,
                    program: &packet.state.program,
                    uniforms: &packet.state.values,
                    texture: image.as_ref().map(|t| &t.image),
                    state,
                });
                continue;
            }
            let (mut state, external) =
                polygon::state_for(packet, state, 0, 0, size, self.has_depth)?;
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
                arrays.push(g31_linux::ListDraw::Indexed {
                    mesh: &indexed.mesh,
                    program: &packet.state.program,
                    uniforms: &packet.state.values,
                    state,
                });
                continue;
            }
            arrays.push(g31_linux::ListDraw::Arrays(g31_linux::TriangleArrays {
                program: &packet.state.program,
                uniforms: &packet.state.values,
                texture: image.as_ref().map(|t| &t.image),
                state,
                per_instance: packet.per_instance,
                points: &packet.vertices,
                z: packet.position_z.as_deref(),
                uv: packet.uv.as_deref(),
                colors: packet.colors.as_deref(),
                extra: packet.extra.as_deref(),
            }));
        }
        g31_linux::PreparedLists::prepare_draws(size, stride, clear, &arrays, self.attached)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::OutOfMemory {
                    OUT_OF_MEMORY
                } else {
                    INVALID_OPERATION
                }
            })
    }

    pub(super) fn commands<'a>(
        &self,
        dst: &Plane,
        packets: &'a [Packet],
        clears: &[Clear],
        images: &'a [Option<Prepared>],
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
        for (index, image) in images
            .iter()
            .map(|prepared| prepared.as_ref().map(|p| &p.image))
            .chain(std::iter::once(None))
            .enumerate()
        {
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
                                clear: [0; 4],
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
                            blend: &packet.blends,
                            masks: packet.raster.masks(),
                        });
                    } else if multi {
                        mrt.push(MrtOp::Draw {
                            draw,
                            blend: &packet.blends,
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
    clear: Option<u32>,
    zs: (f32, u8),
    restore: bool,
    packets: Vec<Packet>,
    clears: Vec<Clear>,
    barriers: Vec<usize>,
    expanded: polygon::Prepared,
    images: Vec<Option<Prepared>>,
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
                &self.images,
                &self.expanded,
            )
            .map_err(invalid)?;
        let ds = self.depth.as_ref().map(|z| g31_linux::DepthStencil {
            buffer: &z.buffer,
            stride: z.stride,
            clear_depth: self.zs.0,
            clear_stencil: self.zs.1,
        });
        let load = self
            .clear
            .map_or(ColorLoad::Keep, |v| ColorLoad::Clear(v.to_le_bytes()));
        let cursor = &mut self.cursor;
        let device = &self.device;
        if self.layout.multi {
            let targets = self.colors.each_ref().map(|p| {
                p.as_ref().map(|plane| MrtColor {
                    opaque: plane.opaque(),
                    rg16f: plane.rg16f(),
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
    pub images: Vec<Option<Prepared>>,
    pub write: Vec<g31_linux::ImageWrite>,
    pub colors: Colors,
    pub depth: Option<Plane>,
    pub depth_state: Option<(
        Arc<super::super::framebuffer::DepthState>,
        super::super::framebuffer::DepthPublish,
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
        let (token, finish) = gpu_draw::Running::pair();
        let accepted = permit.start(
            TIMEOUT,
            move |prior| stream.step(prior),
            move |ok| {
                if ok {
                    if let Some((z, state)) = depth_state {
                        z.publish(state);
                    }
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
            Flush::Rejected(-1)
        } else {
            Flush::Streaming(token)
        }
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
        let (token, notify) = gpu_draw::Running::mock();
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
