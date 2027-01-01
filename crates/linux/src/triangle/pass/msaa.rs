//! Native four-sample storage, continuation and explicit resolves.
//! Each plane is a complete linear image. A restore samples four immutable
//! views of a GPU snapshot. Each full-screen pair writes exactly one sample.
pub(in crate::triangle) mod average;
mod region;
use super::{
    ColorAttachment, ColorLoad, DepthStencil, Device, Fence, MemoryKind, RasterState, RenderOp,
    SampleMode, SampledImage, copy_shader, footprint, invalid, quad, restore_shader,
    stream::attachment_offset,
};
use crate::ClearColor;
use crate::{submit::RenderWrite, triangle::vertices::External};
use g31_execution::Mapping;
pub use region::ResolveRegion;
use std::{io, sync::Arc};

const LAYERS: u32 = 4;
const RESTORE_DRAWS: usize = 2 * LAYERS as usize;

fn storage_bytes(size: [u32; 2], stride: u32) -> io::Result<u32> {
    footprint(size, stride)?
        .checked_mul(LAYERS)
        .ok_or_else(|| invalid("four-sample storage overflow"))
}

fn layer_offsets(size: [u32; 2], stride: u32, offset: u32, capacity: u64) -> io::Result<[u32; 4]> {
    let bytes = storage_bytes(size, stride)?;
    if !offset.is_multiple_of(64)
        || offset
            .checked_add(bytes)
            .is_none_or(|end| u64::from(end) > capacity)
    {
        return Err(invalid("four-sample attachment outside BO"));
    }
    Ok(std::array::from_fn(|i| {
        offset + i as u32 * (bytes / LAYERS)
    }))
}

fn checked(device: &Device, dst: ColorAttachment<'_>, offset: u32) -> io::Result<[u32; 4]> {
    if !dst.buffer.transfer_data() || dst.buffer.file_id() != device.id() {
        return Err(invalid("invalid four-sample render storage"));
    }
    layer_offsets(dst.size, dst.stride, offset, dst.buffer.size())
}

pub(in crate::triangle) fn validate(
    device: &Device,
    dst: ColorAttachment<'_>,
    offset: u32,
    load: ColorLoad<'_>,
    ops: &[RenderOp<'_>],
    depth: Option<DepthStencil<'_>>,
) -> io::Result<()> {
    checked(device, dst, offset)?;
    if let Some(zs) = depth {
        if zs.format != crate::DepthFormat::D24S8
            || zs.buffer.handle() == dst.buffer.handle()
            || !(0.0..=1.0).contains(&zs.clear_depth)
        {
            return Err(invalid("aliased or invalid four-sample depth attachment"));
        }
        checked(
            device,
            ColorAttachment {
                buffer: zs.buffer,
                size: dst.size,
                stride: zs.stride,
                bgra: false,
            },
            zs.offset,
        )?;
    }
    let feedback = |bo: &crate::Buffer| {
        bo.handle() == dst.buffer.handle()
            || depth.is_some_and(|zs| bo.handle() == zs.buffer.handle())
    };
    if let ColorLoad::From(src) | ColorLoad::FromAt(src, _) = load {
        let at = if let ColorLoad::FromAt(_, at) = load {
            at
        } else {
            0
        };
        src.validate(device, at)?;
        if !src.buffer.transfer_data() || feedback(src.buffer) || src.size != dst.size {
            return Err(invalid("invalid color import into four-sample storage"));
        }
    }
    // Check the entire stream, including the tail, before an earlier
    // batch could start modifying its attachments.
    for op in ops {
        if let RenderOp::Draw(draw) = op
            && let Some(view) = draw.texture
        {
            view.validate(device)?;
            let from = u64::from(offset);
            let range = from..from + u64::from(storage_bytes(dst.size, dst.stride)?);
            if feedback(&view.buffer)
                || view.source.as_ref().is_some_and(feedback)
                    && !view.info.separated(dst.buffer.mapping(), range)?
            {
                return Err(invalid("four-sample render feedback"));
            }
        }
    }
    Ok(())
}

type Views = [SampledImage; 4];
fn views(device: &Device, src: ColorAttachment<'_>, offset: u32, depth: bool) -> io::Result<Views> {
    let [a, b, c, d] = checked(device, src, offset)?;
    let view = |at| {
        if depth {
            device.depth_pair(src.buffer, at, src.size, src.stride)
        } else {
            src.load_view(device, at)
        }
    };
    Ok([view(a)?, view(b)?, view(c)?, view(d)?])
}

fn snapshot(
    device: &Device,
    src: ColorAttachment<'_>,
    offset: u32,
    depth: bool,
    inputs: &[&Fence],
    pin: Option<Arc<RenderWrite>>,
) -> io::Result<(Views, Fence)> {
    let bytes = storage_bytes(src.size, src.stride)?;
    let (copy, ready) = device.snapshot_writeback(src.buffer, offset, bytes, inputs, pin)?;
    // Each view retains the same backing BO. Nothing maps or rewrites it
    // between JS1's raw copy and the texture fetches in the next pass.
    Ok((
        views(
            device,
            ColorAttachment {
                buffer: &copy,
                ..src
            },
            0,
            depth,
        )?,
        ready,
    ))
}

pub(in crate::triangle) fn layer_state(sample: usize, depth: bool) -> RasterState {
    RasterState {
        sample_mask: 1 << sample,
        ..if depth {
            RasterState::depth_restore()
        } else {
            RasterState::default()
        }
    }
}

fn append<'a>(
    ops: &mut Vec<RenderOp<'a>>,
    dst: ColorAttachment<'_>,
    layers: &'a Views,
    depth: bool,
) -> io::Result<()> {
    let shader = if depth {
        restore_shader()?
    } else {
        copy_shader()?
    };
    ops.try_reserve(RESTORE_DRAWS).map_err(io::Error::other)?;
    for (i, image) in layers.iter().enumerate() {
        let draw = quad(
            dst,
            ClearColor::default(),
            shader,
            &[],
            Some(image),
            layer_state(i, depth),
        );
        ops.extend(draw.map(RenderOp::Draw));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Matches render_pass_streamed_msaa4"
)]
pub(in crate::triangle) fn submit(
    device: &Device,
    dst: ColorAttachment<'_>,
    offset: u32,
    mut load: ColorLoad<'_>,
    ops: &[RenderOp<'_>],
    depth: Option<DepthStencil<'_>>,
    restore: bool,
    inputs: &[&Fence],
    external: Option<External<'_>>,
    owned_writes: &[crate::ImageWrite],
) -> io::Result<Fence> {
    let pin = if matches!(load, ColorLoad::Keep) {
        external.as_ref().and_then(|e| e.writer.clone())
    } else {
        None
    };
    let draw = |load, batch: &[RenderOp<'_>], deps: &[&Fence]| {
        device.issue_pass_chained(
            dst,
            offset,
            load,
            batch,
            depth,
            deps,
            external,
            SampleMode::Layered4,
            super::Work::Ordinary,
            &[],
            owned_writes,
        )
    };
    if !matches!(load, ColorLoad::Keep) && !restore {
        return draw(load, ops, inputs);
    }
    let mut combined = Vec::new();
    combined
        .try_reserve_exact(ops.len() + 2 * RESTORE_DRAWS)
        .map_err(io::Error::other)?;
    let color;
    let zs;
    let mut deps = inputs;
    let color_wait;
    let depth_wait;
    if matches!(load, ColorLoad::Keep) {
        color = snapshot(device, dst, offset, false, deps, pin)?;
        append(&mut combined, dst, &color.0, false)?;
        load = ColorLoad::Clear(ClearColor::default());
        color_wait = [&color.1];
        deps = &color_wait;
    }
    if restore {
        let d = depth.ok_or_else(|| invalid("cannot restore missing four-sample depth"))?;
        let raw = ColorAttachment {
            buffer: d.buffer,
            size: dst.size,
            stride: d.stride,
            bgra: false,
        };
        zs = snapshot(device, raw, d.offset, true, deps, None)?;
        append(&mut combined, dst, &zs.0, true)?;
        depth_wait = [&zs.1];
        deps = &depth_wait;
    }
    combined.extend_from_slice(ops);
    draw(load, &combined, deps)
}

// Return true only when one live BO backs both disjoint subresources.
// In that case sampling must use a private snapshot of the four layers.
fn resolve_alias(
    (src, from, n): (Mapping, u32, u32),
    (dst, to, m): (Mapping, u32, u32),
) -> io::Result<bool> {
    let end = u64::from(from) + u64::from(n);
    let stop = u64::from(to) + u64::from(m);
    if src.file != dst.file || end > src.size || stop > dst.size || n == 0 || m == 0 {
        return Err(invalid("invalid resolve ranges"));
    }
    if src.handle != dst.handle {
        if src.reservation == dst.reservation {
            return Err(invalid("ambiguous resolve alias"));
        }
        return Ok(false);
    }
    if src != dst || u64::from(from) < stop && u64::from(to) < end {
        return Err(invalid("overlapping or stale resolve images"));
    }
    Ok(true)
}

impl Device {
    /// Four linear RGBA8, BGRA8 or D24S8 planes. Consecutive sample
    /// addresses differ by the returned row stride times the image height.
    pub fn allocate_color_msaa4(&self, size: [u32; 2]) -> io::Result<(crate::Buffer, u32)> {
        let [width, height] = size;
        if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
            return Err(invalid("invalid four-sample extent"));
        }
        let stride = (width * 4).next_multiple_of(64);
        Ok((
            self.allocate(storage_bytes(size, stride)?, MemoryKind::Data)?,
            stride,
        ))
    }

    /// Resolve a layered color image to a separate single-sample target.
    /// Both may have independent pitches, channel orders and aligned offsets.
    /// Keep the source stable and destination exclusive through the fence.
    pub fn resolve_msaa4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.store_msaa4(
            src,
            src_offset,
            dst,
            dst_offset,
            inputs,
            SampleMode::Resolve4,
            false,
        )
    }

    /// Resolve a complete four-plane image, reserving both resources
    /// through retirement. Formats and dimensions must match. Disjoint
    /// suballocations of one BO take a single exclusive reservation.
    pub fn resolve_msaa4_owned(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.store_msaa4(
            src,
            src_offset,
            dst,
            dst_offset,
            inputs,
            SampleMode::Resolve4,
            true,
        )
    }

    /// Copy the four individual samples without a resolve or scaling.
    /// As for resolve_msaa4, source and destination must be distinct BOs.
    pub fn copy_msaa4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.store_msaa4(
            src,
            src_offset,
            dst,
            dst_offset,
            inputs,
            SampleMode::Layered4,
            false,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The caller either owns both leases or requests retirement-owned resources"
    )]
    fn store_msaa4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
        mode: SampleMode,
        owned: bool,
    ) -> io::Result<Fence> {
        let src_offset = attachment_offset(src_offset)?;
        let dst_offset = attachment_offset(dst_offset)?;
        if src.size != dst.size
            || owned && src.bgra != dst.bgra
            || !owned && src.buffer.handle() == dst.buffer.handle()
            || !dst.buffer.transfer_data()
        {
            return Err(invalid("invalid four-sample transfer target"));
        }
        if mode.resolve() {
            dst.validate(self, dst_offset)?;
        } else {
            checked(self, dst, dst_offset)?;
        }
        checked(self, src, src_offset)?;
        let mut alias = false;
        let external = if owned {
            alias = resolve_alias(
                (
                    src.buffer.mapping(),
                    src_offset,
                    storage_bytes(src.size, src.stride)?,
                ),
                (
                    dst.buffer.mapping(),
                    dst_offset,
                    footprint(dst.size, dst.stride)?,
                ),
            )?;
            Some(External {
                input: None,
                writer: Some(RenderWrite::resolve(src.buffer, dst.buffer, alias)?),
            })
        } else {
            None
        };
        let copied;
        let wait;
        let source;
        let (views, deps) = if alias {
            let pin = external.as_ref().and_then(|e| e.writer.clone());
            copied = snapshot(self, src, src_offset, false, inputs, pin)?;
            wait = [&copied.1];
            (&copied.0, &wait[..])
        } else {
            source = views(self, src, src_offset, false)?;
            (&source, inputs)
        };
        let mut draws = Vec::new();
        append(&mut draws, dst, views, false)?;
        self.render_pass_inner(
            dst,
            dst_offset,
            ColorLoad::Clear(ClearColor::default()),
            &draws,
            None,
            deps,
            external,
            mode,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_resolve_checks_full_four_sample_span_and_live_generation() {
        let src = Mapping {
            file: 1,
            gpu_va: 0x02000000,
            handle: 1,
            generation: 7,
            size: 8192,
            reservation: 7,
            bda: false,
        };
        let dst = Mapping {
            gpu_va: 0x03000000,
            handle: 2,
            generation: 8,
            reservation: 8,
            ..src
        };
        let all = (src, 1024, 4096);
        assert!(!resolve_alias(all, (dst, 1024, 1024)).unwrap());
        assert!(resolve_alias(all, (src, 0, 1024)).unwrap());
        assert!(resolve_alias(all, (src, 5120, 1024)).unwrap());
        for output in [
            (src, 64, 1024),
            (src, 5056, 1024),
            (src, 4096, 1024),
            (src, 8192, 1),
            (
                Mapping {
                    generation: 9,
                    ..src
                },
                5120,
                1024,
            ),
            (
                Mapping {
                    reservation: src.reservation,
                    ..dst
                },
                0,
                1024,
            ),
            (Mapping { file: 2, ..dst }, 0, 1024),
        ] {
            assert!(resolve_alias(all, output).is_err());
        }
        assert!(resolve_alias((src, 4160, 4096), (dst, 0, 1024)).is_err());
    }

    #[test]
    fn padded_layers_cover_exactly_the_checked_subrange() {
        let n = 192 * 23;
        let end = 128 + 4 * n;
        assert_eq!(
            layer_offsets([37, 23], 192, 128, end).unwrap(),
            [128, 4544, 8960, 13376]
        );
        assert!(layer_offsets([37, 23], 192, 128, end - 1).is_err());
        assert!(layer_offsets([37, 23], 192, 129, end + 1).is_err());
        assert!(layer_offsets([37, 23], 128, 0, end).is_err());
        assert!(layer_offsets([37, 23], 192, u32::MAX - 63, u64::MAX).is_err());
        assert!(storage_bytes([16384, 16384], 65536).is_err());
        assert!(storage_bytes([0, 1], 64).is_err());
    }
}
