//! Fullscreen copies and masked clears are ordinary linked, slot-addressed
//! draws. No caller geometry is replayed per color target.
use super::*;
use stream::Pass;

const REPLACE: [BlendMode; 8] = [BlendMode::Replace; 8];

/// The one that loads an image with this format.
fn copy(slot: usize, format: crate::TargetFormat) -> io::Result<&'static Program> {
    match format {
        crate::TargetFormat::Raw(raw) => pass::raw_copy(slot, raw.class()),
        _ => program(slot, true),
    }
}

fn program(slot: usize, copy: bool) -> io::Result<&'static Program> {
    static COPY: [OnceLock<Program>; 8] = [const { OnceLock::new() }; 8];
    static CLEAR: [OnceLock<Program>; 8] = [const { OnceLock::new() }; 8];
    let cache = if copy { &COPY[slot] } else { &CLEAR[slot] };
    if let Some(p) = cache.get() {
        return Ok(p);
    }
    let shader = if copy {
        g31_compiler::graphics::copy_target(slot as u8)
    } else {
        g31_compiler::graphics::clear_target(slot as u8)
    }
    .map_err(io::Error::other)?;
    Ok(cache.get_or_init(|| shader))
}

struct Seed {
    program: &'static Program,
    image: SampledImage,
    raster: RasterState,
}
struct Loads<'a> {
    device: &'a Device,
    mode: SampleMode,
    inputs: &'a [&'a Fence],
    previous: Option<Fence>,
    seeds: Vec<Seed>,
}
impl Loads<'_> {
    fn restore(
        &mut self,
        slot: Option<usize>,
        src: ColorAttachment<'_>,
        offset: u32,
        format: crate::TargetFormat,
    ) -> io::Result<()> {
        let layers = self.mode.color_planes();
        if self.mode == SampleMode::Single && !super::super::batch::strict_audit() {
            let (program, image, raster) = if let Some(index) = slot {
                let view = src.load_view_target_format(self.device, offset, format)?;
                (copy(index, format)?, view, RasterState::default())
            } else {
                (
                    restore_shader()?,
                    self.device
                        .depth_pair(src.buffer, offset, src.size, src.stride)?,
                    RasterState::depth_restore(),
                )
            };
            self.seeds.push(Seed {
                program,
                image,
                raster,
            });
            return Ok(());
        }
        let step = if src.buffer.is_afbc() {
            g31_bifrost::afbc_tiled_layout(src.size, 4)
                .map_err(io::Error::other)?
                .total_bytes
        } else {
            crate::triangle::pass::plane_bytes(src.size, src.stride, format.bytes_per_pixel())?
        };
        let bytes = step
            .checked_mul(layers)
            .ok_or_else(|| invalid("MRT snapshot overflow"))?;
        let parent;
        let waits = if let Some(ready) = &self.previous {
            parent = [ready];
            &parent[..]
        } else {
            self.inputs
        };
        let (kept, ready) = self
            .device
            .snapshot_writeback(src.buffer, offset, bytes, waits, None)?;
        self.previous = Some(ready);
        let snapshot = ColorAttachment {
            buffer: &kept,
            ..src
        };
        for layer in 0..layers {
            let offset = layer * step;
            let (program, image, mut raster) = if let Some(index) = slot {
                let view = snapshot.load_view_target_format(self.device, offset, format)?;
                (copy(index, format)?, view, RasterState::default())
            } else {
                (
                    restore_shader()?,
                    self.device
                        .depth_pair(&kept, offset, src.size, src.stride)?,
                    RasterState::depth_restore(),
                )
            };
            if layers == 4 {
                raster.sample_mask = 1 << layer;
            }
            self.seeds.push(Seed {
                program,
                image,
                raster,
            });
        }
        Ok(())
    }
}

impl Loads<'_> {
    /// Bring depths besides the packed ones back from a copy, plane by plane.
    fn restore_depth(&mut self, depth: DepthStencil<'_>, size: [u32; 2]) -> io::Result<()> {
        let planes = self.mode.color_planes();
        let step = pass::plane_bytes(size, depth.stride, depth.format.bytes())?;
        for plane in 0..planes {
            let parent;
            let waits = if let Some(ready) = &self.previous {
                parent = [ready];
                &parent[..]
            } else {
                self.inputs
            };
            let depth = DepthStencil {
                offset: depth.offset + plane * step,
                ..depth
            };
            let (all, ready) = depths::restore(self.device, depth, size, waits)?;
            self.previous = Some(ready);
            for load in all {
                let mut raster = load.state;
                if planes == 4 {
                    raster.sample_mask = 1 << plane;
                }
                self.seeds.push(Seed {
                    program: load.program,
                    image: load.image,
                    raster,
                });
            }
        }
        Ok(())
    }
}

impl Pass<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit(
        &self,
        d: &Device,
        ops: &[MrtOp<'_>],
        continued: bool,
        restore: bool,
        count: usize,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
    ) -> io::Result<Fence> {
        let dst = self.primary.target;
        let mut frame = self.frame;
        let needs_snapshot = self.mode != SampleMode::Single
            || super::super::batch::strict_audit()
            || (restore
                && self
                    .depth
                    .is_some_and(|z| z.format != crate::DepthFormat::D24S8));
        let resolved_snap;
        let mut snap_inputs = Vec::new();
        let mut active_wait_fn = fs_wait_fn;
        if needs_snapshot && (!fs_waits.is_empty() || active_wait_fn.is_some()) {
            snap_inputs.extend_from_slice(inputs);
            snap_inputs.extend_from_slice(fs_waits);
            if let Some(resolve) = active_wait_fn.take() {
                resolved_snap = resolve()?;
                snap_inputs.extend(resolved_snap.iter());
            }
        }
        let load_inputs: &[&Fence] = if !snap_inputs.is_empty() {
            &snap_inputs
        } else {
            inputs
        };
        let mut loads = Loads {
            device: d,
            inputs: load_inputs,
            mode: self.mode,
            previous: None,
            seeds: Vec::new(),
        };
        loads
            .seeds
            .try_reserve_exact(4 * (8 + depths::MOST))
            .map_err(io::Error::other)?;
        let mut extra = Vec::new();
        extra.try_reserve_exact(7).map_err(io::Error::other)?;
        for (slot, c) in self.colors.iter().enumerate() {
            let Some(color) = c else {
                continue;
            };
            let buffer = color.target.buffer;
            let mut known = extra.iter().copied().chain([dst.buffer]);
            if !known.any(|old: &Buffer| old.handle() == buffer.handle()) {
                extra.push(buffer);
            }
            let load = if continued {
                if let Some(plane) = &mut frame.slots[slot] {
                    plane.clear = ClearColor::default();
                }
                ColorLoad::Keep
            } else {
                color.load
            };
            match load {
                ColorLoad::Clear(_) => (),
                ColorLoad::Keep => {
                    loads.restore(Some(slot), color.target, color.offset as u32, color.format)?
                }
                ColorLoad::From(src) | ColorLoad::FromAt(src, _) => {
                    let at = if let ColorLoad::FromAt(_, at) = load {
                        at
                    } else {
                        0
                    };
                    let format = src.buffer.target_format();
                    let image = src.load_view_target_format(d, at, format)?;
                    loads.seeds.push(Seed {
                        program: copy(slot, format)?,
                        image,
                        raster: RasterState::default(),
                    });
                }
            }
        }
        if restore {
            let z = self
                .depth
                .ok_or_else(|| invalid("missing MRT depth attachment"))?;
            if z.format != crate::DepthFormat::D24S8 {
                loads.restore_depth(z, dst.size)?;
            } else {
                loads.restore(
                    None,
                    ColorAttachment {
                        buffer: z.buffer,
                        size: dst.size,
                        stride: z.stride,
                        bgra: false,
                    },
                    z.offset,
                    crate::TargetFormat::Rgba8,
                )?;
            }
        }
        let initial = frame
            .slots
            .iter()
            .flatten()
            .next()
            .ok_or_else(|| invalid("no MRT color"))?
            .clear_color();
        let mut uniforms = Vec::new();
        uniforms
            .try_reserve_exact(ops.len())
            .map_err(io::Error::other)?;
        uniforms.extend(ops.iter().map(|op| match op {
            MrtOp::Clear { clear, .. } => clear.color.to_floats(),
            _ => [0.; 4],
        }));
        let mut draws = Vec::new();
        let mut routes = Vec::new();
        let mut polygons = crate::triangle::polygon::Streams::default();
        draws
            .try_reserve_exact(count.max(2))
            .map_err(io::Error::other)?;
        routes
            .try_reserve_exact(count.max(2))
            .map_err(io::Error::other)?;
        for seed in &loads.seeds {
            draws.extend(quad(
                dst,
                initial,
                seed.program,
                &[],
                Some(&seed.image),
                seed.raster,
            ));
            routes.extend(
                [frame.routes(
                    seed.program.output_mask(),
                    [seed.raster.color_mask; 8],
                    REPLACE,
                ); 2],
            );
        }
        for (op, rgba) in ops.iter().zip(&uniforms) {
            match op {
                MrtOp::Draw { blend, masks, .. } | MrtOp::Expanded { blend, masks, .. } => {
                    let writes = op.append_draw(initial, &mut draws, &mut polygons)?;
                    let route = frame.routes(writes, *masks, **blend);
                    routes.extend(std::iter::repeat_n(route, op.slots()));
                }
                MrtOp::Clear { clear, masks } => {
                    let masks = writable(*masks, frame.opaque());
                    let mut patch = *clear;
                    let mut emitted = false;
                    for (slot, mask) in masks.iter().copied().enumerate() {
                        if frame.slots[slot].is_none() || mask == 0 {
                            continue;
                        }
                        patch.color_mask = mask;
                        let shader = program(slot, false)?;
                        draws.extend(quad(
                            dst,
                            initial,
                            shader,
                            rgba,
                            None,
                            patch.state(self.depth.is_some())?,
                        ));
                        let blend = std::array::from_fn(|i| clear.blend(i, masks[i]));
                        routes.extend([frame.routes(shader.output_mask(), masks, blend); 2]);
                        // A clear affects depth/stencil once, irrespective of
                        // how many outputs need a color-mask equation.
                        patch.depth = None;
                        patch.stencil = None;
                        emitted = true;
                    }
                    if !emitted && (patch.depth.is_some() || patch.stencil.is_some()) {
                        patch.color_mask = 0;
                        draws.extend(quad(
                            dst,
                            initial,
                            program(0, false)?,
                            rgba,
                            None,
                            patch.state(true)?,
                        ));
                        routes.extend([[None; 8]; 2]);
                    }
                }
            }
        }
        if draws.len() != count {
            return Err(invalid("MRT draw budget does not match the job stream"));
        }
        if draws.is_empty() {
            // Native clears are in the FBD. Geometry must still produce a
            // valid tiler chain, without any secondary color or Z/S writes.
            draws.extend(quad(
                dst,
                initial,
                program(0, false)?,
                &[0.; 4],
                None,
                RasterState {
                    color_mask: 0,
                    ..Default::default()
                },
            ));
            routes.extend([[None; 8]; 2]);
        }
        let batch = Batch {
            frame,
            routes,
            extra,
            polygons,
        };
        type WaitFn<'b> = Option<&'b dyn Fn() -> io::Result<Vec<Fence>>>;
        let wait;
        let (deps, pass_fs_waits, pass_wait_fn): (&[&Fence], &[&Fence], WaitFn<'_>) =
            if let Some(f) = &loads.previous {
                wait = [f];
                (&wait[..], &[], None)
            } else {
                (inputs, fs_waits, active_wait_fn)
            };
        d.submit_raster_at_chained_deferred(
            &draws,
            dst.buffer,
            self.primary.offset as u32,
            dst.bgra,
            self.depth,
            deps,
            None,
            self.mode,
            Some(&batch),
            Default::default(),
            pass_fs_waits,
            pass_wait_fn,
            owned_writes,
            deferred_owned,
        )
        .map(|s| s.finish)
    }
}
