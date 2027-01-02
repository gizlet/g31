//! A recorded pass that goes to the GPU as a whole.
//!
//! The encoder takes the draws from where they were recorded, and brings what the images have
//! into the tiles itself. What it has no form for is up to `try_submit_bound`.
use super::super::framebuffer::{self, Colors, DepthPublish, Plane};
use super::super::texture::Others;
use super::*;
use g31_linux::{Call, Calls, ColorLoad, DepthStencil, DrawTargets, ListDraw, MrtColor, PassClear};
use std::io::{self, ErrorKind};
use std::ops::Range;

/// The draws of a pass in the form that the encoder takes.
struct Draws<'a> {
    packets: &'a [Packet],
    rasters: &'a stream::Rasters,
    images: stream::ImageList<'a>,
    /// Those that are no meshes, with their numbers.
    others: Vec<(usize, ListDraw<'a>)>,
    /// Each target takes the colors in its own way.
    routed: bool,
}

impl<'a> Draws<'a> {
    /// None if another job has to make the vertices of one of them.
    fn new(
        layout: &stream::Layout,
        size: [u32; 2],
        packets: &'a [Packet],
        rasters: &'a stream::Rasters,
        images: stream::ImageList<'a>,
    ) -> Result<Option<Self>> {
        let mut others = Vec::new();
        for (at, packet) in packets.iter().enumerate() {
            if packet.general_mesh.is_some() {
                continue;
            }
            let (state, image) = (rasters.get(at), images.get(at));
            match layout.list_draw(packet, state, image, size)? {
                Some(draw) => others.push((at, draw)),
                None => return Ok(None),
            }
        }
        Ok(Some(Self {
            packets,
            rasters,
            images,
            others,
            routed: false,
        }))
    }
}

impl Calls for Draws<'_> {
    fn count(&self) -> usize {
        self.packets.len()
    }

    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        let first = self.others.partition_point(|(at, _)| *at < range.start);
        let mut others = self.others[first..].iter();
        range.filter_map(move |at| {
            let packet = &self.packets[at];
            let call = match &packet.general_mesh {
                Some(general) => {
                    let Recorded { source, values } = &packet.state;
                    let (image, state) = (self.images.get(at), self.rasters.get(at));
                    Call::mesh(&general.mesh, &source.program, values, image, state, None)
                }
                None => Call::new(&others.next()?.1),
            };
            Some(match self.routed {
                true => call.to(packet.blends(), packet.raster.masks()),
                false => call,
            })
        })
    }
}

/// What a pass does with the depth and the stencil of its framebuffer.
struct Zs<'a> {
    plane: Option<&'a Plane>,
    /// The pass goes without them.
    left_out: bool,
    /// What they are everywhere at the start, if that is known.
    known: Option<(f32, u8)>,
    /// The pass goes on with what is in memory,
    keeps: bool,
    /// and does not change it.
    only_reads: bool,
    dirties_stencil: bool,
}

impl<'a> Zs<'a> {
    /// `left_out` is what the caller has decided already.
    fn new(
        c: &Binding,
        plane: Option<&'a Plane>,
        window: bool,
        samples: u32,
        left_out: Option<bool>,
    ) -> Self {
        let i = &c.inputs;
        let known = match plane {
            _ if i.reset_zs => Some((i.depth, i.stencil)),
            _ if window => c.frames.default_zs_clear,
            plane => plane.and_then(|z| z.initialized.uniform_clear()),
        };
        let left_out = left_out.unwrap_or_else(|| i.leaves_out_zs(samples, plane, known.is_some()));
        let in_memory = plane.is_some_and(|z| z.initialized.is_materialized());
        let keeps = in_memory && !left_out && known.is_none();
        let changes = |p: &Packet| p.raster.writes_zs() || p.raster.uses_stencil();
        Self {
            plane,
            left_out,
            known,
            keeps,
            only_reads: keeps
                && !i.clears.iter().any(|(_, _, mask, _)| mask & 0x500 != 0)
                && !i.pending.iter().any(changes),
            dirties_stencil: i.dirties_stencil(),
        }
    }

    fn used(&self) -> Option<&'a Plane> {
        self.plane.filter(|_| !self.left_out)
    }

    /// The images for the pass. `recorded` is what the context has for a clear.
    fn target(&self, recorded: (f32, u8)) -> Option<DepthStencil<'a>> {
        let start = match self.keeps {
            true => (1., 0),
            false => self.known.unwrap_or(recorded),
        };
        self.used().map(|z| z.as_depth(start))
    }

    /// Tell those who come later what the pass leaves.
    fn publish(&self, frames: &mut framebuffer::Bindings, window: bool) {
        let leaves = match self.known {
            _ if !self.left_out => DepthPublish::Materialized,
            Some((depth, stencil)) => DepthPublish::UniformClear(depth, stencil),
            None => DepthPublish::Keep,
        };
        if let Some(z) = self.plane {
            z.initialized.publish(leaves, self.dirties_stencil);
        }
        match (self.left_out, self.known) {
            (true, Some(known)) if window => frames.default_zs_clear = Some(known),
            (false, _) if window && self.plane.is_some() => frames.default_zs_clear = None,
            _ => {}
        }
    }
}

/// The commands are still recorded, so that the caller can try again.
fn rejected(e: &io::Error) -> Flush {
    Flush::Rejected(match e.kind() {
        ErrorKind::WouldBlock => g31_abi::BUSY,
        ErrorKind::OutOfMemory => g31_abi::NO_MEMORY,
        _ => g31_abi::INVALID_LAYOUT,
    })
}

/// Submit what is recorded, if the encoder has a form for all of it. None if that is up to
/// another path. Nothing has happened then.
pub(super) fn submit(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &Colors,
    depth: Option<&Plane>,
    leave_out_zs: Option<bool>,
    flip_y: bool,
    chained: &mut Option<ChainedWrite>,
) -> Result<Option<Flush>> {
    let dst = colors.iter().flatten().next().ok_or(INVALID_OPERATION)?;
    let attached = match flip_y {
        true => c.frames.default_zs,
        false => depth.is_some(),
    };
    if audited()
        || c.trace_lists
        || c.force_tile_rows
        || !c.inputs.barriers.is_empty()
        || attached && depth.is_none()
    {
        return Ok(None);
    }
    let made_first = |p: &Packet| p.generated.is_some() || p.raster.expands();
    if c.inputs.any(Fact::Apart) && c.inputs.pending.iter().any(made_first) {
        return Ok(None);
    }
    let server_waits = active_server_waits(c, device.id())?;
    if c.inputs.submission_failed {
        return Ok(Some(Flush::Rejected(-1)));
    }
    let plane = depth.filter(|_| attached);
    let zs = Zs::new(c, plane, flip_y, dst.samples, leave_out_zs);
    let used = zs.used();
    let (has_depth, has_stencil) = match used {
        Some(_) => c.frames.aspects(),
        None => (false, false),
    };
    let only_depth = zs.only_reads || zs.keeps && c.frames.has_only_depths();
    let count = colors
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |last| last + 1);
    let i = &mut c.inputs;
    // An image that only ignores its alpha has one there for everyone who reads it. Draws that
    // need to know that say it for each target, as do those with several.
    let multi = count > 1 || dst.raw() || dst.opaque() && i.any(Fact::Blended) || {
        let outputs = |p: &Packet| p.state.program.output_mask();
        i.any(Fact::Apart) && i.pending.iter().any(|p| outputs(p) & !1 != 0)
    };
    // Without a pass of this context in flight, what is in the way belongs to another one.
    let alone = i.detached.is_empty();
    let targets = || {
        let colors = colors.iter().flatten();
        colors.chain(used).map(|plane| &plane.buffer)
    };
    let owned_writes = chained.as_ref().map_or(&[][..], ChainedWrite::owned_writes);
    // A pass can sample an image that it also writes, such as another level of the same
    // texture. The lease that it takes for writing covers that.
    let mut covered = handoff::SmallIds::new();
    let sampled = i.any(Fact::Sampled);
    if sampled || handoff::others::listed() {
        let earlier = chained.as_ref();
        let earlier = earlier.map_or(&[][..], ChainedWrite::deferred_skip_ids);
        covered.extend_from_slice(earlier);
        for buffer in targets() {
            covered.push(buffer.mapping().reservation);
        }
    }
    if handoff::others::listed() {
        let reads = i.pending.iter().flat_map(|p| p.state.textures());
        let reads = reads.filter_map(super::super::texture::Sample::gpu_reservation);
        let reads: Vec<u64> = reads.collect();
        handoff::others::settle(Some(c.owner), &reads, &covered);
    }
    if i.observed() {
        for generation in i.pending.iter().filter_map(|p| p.occlusion.as_ref()) {
            match generation.report(device) {
                Ok(_) => {}
                Err(0x507) => {
                    i.lose();
                    return Ok(Some(Flush::Rejected(-1)));
                }
                Err(code) => return Err(code),
            }
        }
    }
    let images = match sampled {
        true => {
            let others = match alone {
                true => Others::Join,
                false => Others::Report,
            };
            handoff::PreparedReads::new(device, &i.pending, owned_writes, &covered, others)
        }
        false => Ok(handoff::PreparedReads::none(i.pending.len())),
    };
    let images = match images {
        Ok(images) => images,
        Err(e) => return Ok(Some(rejected(&e))),
    };

    let layout = stream::Layout {
        multi,
        opaque: dst.lacks_alpha(),
        flip_y,
        attached: used.is_some(),
        has_depth,
        has_stencil,
        operations: 0,
    };
    let height = dst.size[1];
    let mut rasters = std::mem::take(&mut i.rasters);
    rasters.fill(&layout, &i.pending, height, dst.samples)?;
    let draws = Draws::new(&layout, dst.size, &i.pending, &rasters, images.as_list())?;
    let Some(draws) = draws else {
        return Ok(None);
    };
    let draws = Draws {
        routed: multi || dst.samples != 0,
        ..draws
    };
    let mut clears = Vec::with_capacity(i.clears.len());
    for (behind, state, mask, color) in &i.clears {
        clears.push(PassClear {
            behind: *behind,
            clear: state.rect_clear(height, flip_y, layout.attached, *mask, *color)?,
            masks: match mask & 0x4000 {
                0 => [0; 8],
                _ => state.masks(),
            },
        });
    }

    let load = match i.clear {
        Some(color) if !multi && dst.opaque() => ColorLoad::Clear(color.opaque()),
        Some(color) => ColorLoad::Clear(color),
        None => ColorLoad::Keep,
    };
    let color = |plane| MrtColor {
        opaque: multi && Plane::opaque(plane),
        format: plane.target_format(),
        target: stream::color(plane),
        offset: plane.offset.into(),
        load,
    };
    let (one, all);
    let colors = match colors {
        [Some(only), ..] if count == 1 => {
            one = [Some(color(only))];
            &one[..]
        }
        _ => {
            all = colors.each_ref().map(|plane| plane.as_ref().map(color));
            &all[..count]
        }
    };
    // Tiles that no draw reaches keep what they have, if nothing else changes them.
    let keeps = (i.clear.is_none() || dst.buffer.is_unseen())
        && (used.is_none() || zs.keeps)
        && clears.is_empty();
    let tiles = match keeps {
        true => stream::pass_tile_bounds(dst.size, &i.pending, &rasters),
        false => None,
    };
    let targets_of_pass = DrawTargets {
        size: dst.size,
        colors,
        depth: zs.target((i.depth, i.stencil)),
        restore: zs.keeps,
        only_depth,
        depth_area: match zs.only_reads {
            true => stream::depth_read_bbox(dst.size, &i.pending, &rasters),
            false => None,
        },
        samples: dst.samples,
        opts: g31_linux::ListSubmitOpts {
            store_zs: !(zs.only_reads || i.discard_zs),
            allow_crc: true,
            tile_bounds: tiles.map(|(_, tiles)| tiles),
        },
        ..Default::default()
    };

    let has_leases = chained
        .as_ref()
        .is_some_and(ChainedWrite::has_target_leases);
    // Take them only after the images that the pass samples. What is busy fails without a wait
    // for it under the lock of the context.
    let write = match has_leases {
        true => Ok(Vec::new()),
        false if alone => framebuffer::acquire_writes_waiting(targets()),
        false => framebuffer::acquire_writes(targets()),
    };
    let write = match write {
        Ok(write) => write,
        Err(e) => return Ok(Some(rejected(&e))),
    };
    let server_waits: Vec<&g31_linux::Fence> = server_waits.iter().collect();
    let earlier = Earlier::new(chained.as_ref());
    let resolve = || earlier.resolve();
    let queries = i.queries_in_pass()?;
    let waits = g31_linux::PassWaits {
        inputs: &server_waits,
        fragment: &earlier.ready,
        deferred: earlier.unresolved().then_some(&resolve as _),
        writes: chained.as_ref().map_or(&[], ChainedWrite::owned_writes),
        reads: earlier.deferred().map(|prev| &prev.deferred_owned),
        queries: &queries,
        buffers: &[],
    };
    // Each pass is a whole one of its own, so that submissions through other views of the same
    // file stay independent.
    let view = c
        .pass_views
        .of(device, c.batch_pool.as_ref(), c.forward_pixels);
    let fence = match view.try_submit_ops(&targets_of_pass, &draws, &clears, waits) {
        Ok(Some(fence)) => fence,
        Ok(None) => {
            for lease in write {
                lease.complete();
            }
            return Ok(None);
        }
        // What may have been submitted must never come again.
        Err(e) => return Ok(Some(i.leave_out(device, &e, write, chained.take()))),
    };
    i.submitted(true);
    if rasters.is_worth_keeping() {
        i.rasters = rasters;
    }
    if !flip_y {
        i.record_fbo_output(dst.buffer.mapping().reservation);
        if let Some(z) = depth {
            i.record_fbo_output(z.buffer.mapping().reservation);
        }
    }
    zs.publish(&mut c.frames, flip_y);
    let (mut write, mut held) = (write, Vec::new());
    if let Some(mut earlier) = chained.take() {
        write.extend(earlier.take_target_leases());
        held.extend(earlier.take_read_leases());
    }
    Ok(Some(Flush::Active {
        fence,
        write,
        held,
        _reads: images,
    }))
}
