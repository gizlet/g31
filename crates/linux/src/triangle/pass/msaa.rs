//! Native four-sample storage, continuation and explicit resolves.
//! Each plane is a complete linear image. A restore samples four immutable
//! views of a GPU snapshot. Each full-screen pair writes exactly one sample.
use super::{
    ColorAttachment, ColorLoad, DepthStencil, Device, Fence, MemoryKind, RasterState, RenderOp,
    SampleMode, SampledImage, Sampler, copy_shader, footprint, invalid, quad, restore_shader,
    stream::attachment_offset,
};
use std::io;

const LAYERS: u32 = 4;
const RESTORE_DRAWS: usize = 2 * LAYERS as usize;

fn storage_bytes(size: [u32; 2], stride: u32) -> io::Result<u32> {
    footprint(size, stride)?
        .checked_mul(LAYERS)
        .ok_or(invalid("four-sample storage overflow"))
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

pub(super) fn validate(
    device: &Device,
    dst: ColorAttachment<'_>,
    offset: u32,
    load: ColorLoad<'_>,
    ops: &[RenderOp<'_>],
    depth: Option<DepthStencil<'_>>,
) -> io::Result<()> {
    checked(device, dst, offset)?;
    if let Some(zs) = depth {
        if zs.buffer.handle() == dst.buffer.handle() || !(0.0..=1.0).contains(&zs.clear_depth) {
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
            0,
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
            if feedback(&view.buffer) || view.source.as_ref().is_some_and(feedback) {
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
            src.sample_at(device, at, Sampler::NEAREST)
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
) -> io::Result<(Views, Fence)> {
    let bytes = storage_bytes(src.size, src.stride)?;
    let (copy, ready) = device.snapshot_writeback(src.buffer, offset, bytes, inputs)?;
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
        let draw = quad(dst, [0; 4], shader, &[], Some(image), layer_state(i, depth));
        ops.extend(draw.map(RenderOp::Draw));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Matches render_pass_streamed_msaa4"
)]
pub(super) fn submit(
    device: &Device,
    dst: ColorAttachment<'_>,
    offset: u32,
    mut load: ColorLoad<'_>,
    ops: &[RenderOp<'_>],
    depth: Option<DepthStencil<'_>>,
    restore: bool,
    inputs: &[&Fence],
) -> io::Result<Fence> {
    let draw = |load, batch: &[RenderOp<'_>], deps: &[&Fence]| {
        device.render_pass_inner(
            dst,
            offset,
            load,
            batch,
            depth,
            deps,
            None,
            SampleMode::Layered4,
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
        color = snapshot(device, dst, offset, false, deps)?;
        append(&mut combined, dst, &color.0, false)?;
        load = ColorLoad::Clear([0; 4]);
        color_wait = [&color.1];
        deps = &color_wait;
    }
    if restore {
        let d = depth.ok_or(invalid("cannot restore missing four-sample depth"))?;
        let raw = ColorAttachment {
            buffer: d.buffer,
            size: dst.size,
            stride: d.stride,
            bgra: false,
        };
        zs = snapshot(device, raw, 0, true, deps)?;
        append(&mut combined, dst, &zs.0, true)?;
        depth_wait = [&zs.1];
        deps = &depth_wait;
    }
    combined.extend_from_slice(ops);
    draw(load, &combined, deps)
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
        )
    }

    fn store_msaa4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
        mode: SampleMode,
    ) -> io::Result<Fence> {
        let src_offset = attachment_offset(src_offset)?;
        let dst_offset = attachment_offset(dst_offset)?;
        if src.size != dst.size
            || src.buffer.handle() == dst.buffer.handle()
            || !dst.buffer.transfer_data()
        {
            return Err(invalid("invalid four-sample transfer target"));
        }
        if mode.resolve() {
            dst.validate(self, dst_offset)?;
        } else {
            checked(self, dst, dst_offset)?;
        }
        let source = views(self, src, src_offset, false)?;
        let mut draws = Vec::new();
        append(&mut draws, dst, &source, false)?;
        self.render_pass_inner(
            dst,
            dst_offset,
            ColorLoad::Clear([0; 4]),
            &draws,
            None,
            inputs,
            None,
            mode,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
