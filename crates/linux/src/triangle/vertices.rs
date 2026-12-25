//! A non-indexed triangle list sourced from one live RG32F vertex BO.
//! Each JS1 record points at its own three strided elements. JS0 only
//! consumes the GPU-produced positions and interpolators.
use super::{
    Buffer, Device, Fence, GEOMETRY_BYTES, Mapping, Program, SampleMode, Triangle, invalid,
    pass::msaa, ptr,
};
use crate::{
    BatchDraw, ColorAttachment, ColorLoad, IndirectBatch, MAX_BATCH_DRAWS, RasterDraw, RasterState,
    RenderOp, SampledImage, submit::RenderWrite,
};
use g31_bifrost::draw_indirect::{SCRATCH_BYTES, STREAM_OFFSET};
use g31_compiler::graphics::DrawParameters;
use std::{io, sync::Arc};
mod blit;
mod group;
pub use group::{PreparedIndirectGroup, validate_gles_indirect};

#[derive(Clone, Copy)]
pub struct VertexBatch<'a> {
    pub program: &'a Program,
    /// Original command values, independent of the physical vertex offset or
    /// a split into multiple submissions. Only live shader inputs need these.
    pub draw: Option<DrawParameters>,
    pub buffer: &'a Buffer,
    pub offset: u64,
    pub stride: u32,
    pub count: u32,
}

pub(super) fn validate_shader(p: &Program) -> io::Result<()> {
    if p.position_components() != 2
        || p.reads_instance_id()
        || p.flat_integer_attribute().is_some()
        || p.attribute_locations() != [Some(0), None, None]
        || p.uniform_words() != 0
        || p.second_sampler().is_some()
        || p.sampler().is_some() != p.sampled_binding().is_some()
        || p.sampler().is_some() && p.interpolator_count() != 1
        || p.clip_distance_mask() != 0
        || p.writes_point_size()
        || p.reads_point_coord()
        || p.restores_depth()
        || p.writes_depth()
        || p.reads_tile()
        || p.interpolator_count() > 1
        || p.color_attribute().is_some()
        || p.uv_attribute().is_some()
    {
        return Err(invalid(
            "expected a vec2 vertex program without external state",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Stream {
    mapping: Mapping,
    offset: u64,
    stride: u32,
    first: usize,
    pub draw: Option<DrawParameters>,
    triangles: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Fetch {
    pub mapping: Mapping,
    pub start: u64,
    pub size: u64,
    stride: u32,
    skip: u32,
}

impl Stream {
    #[cfg(test)]
    pub fn new(
        mapping: Mapping,
        target: Mapping,
        offset: u64,
        stride: u32,
        count: u32,
        keep: bool,
    ) -> io::Result<Self> {
        Self::with_mode(
            mapping,
            target,
            offset,
            stride,
            count,
            keep,
            SampleMode::Single,
        )
    }
    #[cfg(test)]
    pub fn with_mode(
        mapping: Mapping,
        target: Mapping,
        offset: u64,
        stride: u32,
        count: u32,
        keep: bool,
        mode: SampleMode,
    ) -> io::Result<Self> {
        Self::checked(mapping, target, offset, stride, count, keep, mode, None)
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "The active output subrange is required when sharing one allocation"
    )]
    pub(in crate::triangle) fn checked(
        mapping: Mapping,
        target: Mapping,
        offset: u64,
        stride: u32,
        count: u32,
        keep: bool,
        mode: SampleMode,
        output: Option<std::ops::Range<u64>>,
    ) -> io::Result<Self> {
        let first = if keep {
            2 * mode.color_planes() as usize
        } else {
            0
        };
        if mapping.file != target.file
            || !mapping.gpu_va.is_multiple_of(64)
            || !offset.is_multiple_of(4)
            || !stride.is_multiple_of(4)
            || stride > 2048
            || count == 0
            || !count.is_multiple_of(3)
            || count as usize / 3 > MAX_BATCH_DRAWS - first
        {
            return Err(invalid("invalid external vertex binding"));
        }
        let len = u64::from(count - 1) * u64::from(stride) + 8;
        if offset.checked_add(len).is_none_or(|end| end > mapping.size)
            || mapping
                .gpu_va
                .checked_add(mapping.size)
                .is_none_or(|end| end > 1 << 32)
        {
            return Err(invalid("external vertex range outside BO"));
        }
        if (mapping.handle == target.handle || mapping.reservation == target.reservation)
            && (mapping != target
                || output.is_none_or(|span| {
                    span.start >= span.end
                        || span.end > target.size
                        || (offset < span.end && span.start < offset + len)
                }))
        {
            return Err(invalid("overlapping or stale vertex suballocation"));
        }
        Ok(Self {
            mapping,
            offset,
            stride,
            first,
            draw: None,
            triangles: count as usize / 3,
        })
    }

    pub fn fetch(self, i: usize) -> Option<Fetch> {
        let index = i.checked_sub(self.first)?;
        if index >= self.triangles {
            return None;
        }
        let offset = self.offset + 3 * index as u64 * u64::from(self.stride);
        let start = offset & !63;
        let skip = (offset - start) as u32;
        let size = u64::from(skip) + 2 * u64::from(self.stride) + 8;
        Some(Fetch {
            mapping: self.mapping,
            start,
            size,
            stride: self.stride,
            skip,
        })
    }

    pub fn covers(self, records: usize) -> bool {
        self.first + self.triangles == records
    }

    pub fn first_application_draw(self) -> usize {
        self.first
    }
}

impl Fetch {
    // V7: buffer 0, enable byte offset, RG32F with RGB1 component
    // order (the absent B lane reads zero). Buffer type 1D.
    const ATTR: u64 = (175 << 22) | (16 << 10) | (1 << 9);
    pub fn encode(self, g: &mut [u8; GEOMETRY_BYTES]) {
        let base = self.mapping.gpu_va + self.start;
        g[768..776].copy_from_slice(&(base | 1).to_le_bytes());
        g[776..780].copy_from_slice(&self.stride.to_le_bytes());
        g[780..784].copy_from_slice(&(self.size as u32).to_le_bytes());
        g[832..840].copy_from_slice(&(Self::ATTR | u64::from(self.skip) << 32).to_le_bytes());
        // Drop unused local XY records. No client pointer or host vertex
        // copy survives in this job's immutable geometry image.
        g[960..1008].fill(0);
    }
    pub fn validate(self, g: &[u8; GEOMETRY_BYTES]) -> io::Result<()> {
        if (ptr(g, 456) >> 32) & 0xffff != 1
            || ptr(g, 768) & 63 != 1
            || ptr(g, 776) != (self.size << 32 | u64::from(self.stride))
            || g[784..800].iter().any(|&v| v != 0)
            || ptr(g, 832) != (Self::ATTR | u64::from(self.skip) << 32)
        {
            return Err(invalid("invalid external vertex descriptor"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Source<'a> {
    pub buffer: &'a Buffer,
    pub stream: Stream,
    pub indirect: Option<IndirectBatch<'a>>,
    owner: Option<&'a Arc<RenderWrite>>,
}

struct Slice<'a> {
    occlusion: Option<&'a crate::Occlusion>,
    draw: IndirectBatch<'a>,
    owner: Option<&'a Arc<RenderWrite>>,
}
// Hold the destination exclusively from before an optional Keep copy until
// JS0 retires. Pre-submit errors leave it unchanged. A successful enqueue
// transfers the guard to the kernel submission's retirement record.
pub(super) struct External<'a> {
    pub input: Option<Source<'a>>,
    pub writer: Option<Arc<RenderWrite>>,
}

fn output_span(
    dst: ColorAttachment<'_>,
    offset: u32,
    mode: SampleMode,
) -> io::Result<std::ops::Range<u64>> {
    let start = u64::from(offset);
    let bytes = super::pass::plane_bytes(
        dst.size,
        dst.stride,
        dst.buffer.target_format().bytes_per_pixel(),
    )?;
    let end = start + u64::from(bytes) * u64::from(mode.color_planes());
    if end > dst.buffer.size() {
        return Err(invalid("vertex draw writeback exceeds destination"));
    }
    Ok(start..end)
}

impl Device {
    /// Clear one rectangle on the active linear color attachment. A
    /// partial operation holds a write lease through the GPU snapshot,
    /// restoration of all samples and the two scissored clear triangles.
    pub fn clear_attachment_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        op: g31_abi::AttachmentClear,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        if !dst.buffer.transfer_data() || !op.fits(dst.size) {
            return Err(invalid("invalid color attachment clear"));
        }
        let mode = if op.samples == 4 {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        if op.rect == [0, 0, dst.size[0], dst.size[1]] {
            return self.owned_pass(
                dst,
                offset,
                ColorLoad::Clear(op.color),
                &[],
                mode,
                None,
                inputs,
            );
        }
        let clear = crate::RectClear {
            color: op.color,
            color_mask: 15,
            // validate() bounds the attachment and hence this rectangle to 16384.
            scissor: Some(op.rect.map(|x| x as i32)),
            ..Default::default()
        };
        self.owned_pass(
            dst,
            offset,
            ColorLoad::Keep,
            &[RenderOp::Clear(clear)],
            mode,
            None,
            inputs,
        )
    }

    /// Prepare a private triangle stream from one GPU-resident command.
    /// The fence covers the helper's status audit and both raster slots.
    /// Its binary syncobj can be exported once JS0 has entered the kernel.
    pub fn render_indirect_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        coverage: Option<(u16, bool)>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if draw.indices.is_some_and(|(_, _, _, width)| width == 1) {
            return Err(invalid("unsupported Vulkan index width"));
        }
        let mode = if coverage.is_some() {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        let (mask, alpha) = coverage.map_or((u16::MAX, false), |(mask, alpha)| (mask & 15, alpha));
        self.render_indirect(
            dst,
            offset,
            clear,
            draw,
            mode,
            inputs,
            RasterState {
                sample_mask: mask,
                alpha_to_coverage: alpha,
                first_provoking: true,
                ..Default::default()
            },
            None,
            None,
        )
    }

    /// GLES triangle list without primitive restart or per-instance data.
    /// The caller resolves viewport and scissor to storage coordinates
    /// first. flip_y then changes the VS scale, never the rectangle again.
    #[allow(
        clippy::too_many_arguments,
        reason = "One resolved GLES draw and its ordered color destination"
    )]
    pub fn render_indirect_state_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        samples4: bool,
        inputs: &[&Fence],
        state: RasterState,
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let mode = if samples4 {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        draw.validate_gles(dst.size, mode, state)?;
        self.render_indirect(dst, offset, clear, draw, mode, inputs, state, None, None)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The same private helper and stream serve both graphics APIs"
    )]
    fn render_indirect(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        mode: SampleMode,
        inputs: &[&Fence],
        state: RasterState,
        owner: Option<&Arc<RenderWrite>>,
        occlusion: Option<&crate::Occlusion>,
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        validate_shader(draw.program)?;
        draw.validate(
            self,
            dst.buffer,
            output_span(dst, offset, mode)?,
            clear.is_none(),
            mode,
        )?;
        let scratch = self.allocate(SCRATCH_BYTES as u32, crate::MemoryKind::Data)?;
        let vertices = VertexBatch {
            program: draw.program,
            draw: Some(DrawParameters {
                base_vertex: 0,
                base_instance: 0,
                draw_index: draw.draw_index,
            }),
            buffer: &scratch,
            offset: STREAM_OFFSET,
            stride: 8,
            count: draw.count,
        };
        self.render_stream_at(
            dst,
            offset,
            clear,
            Some(vertices),
            None,
            Some(Slice {
                draw,
                owner,
                occlusion,
            }),
            inputs,
            mode,
            state,
        )
    }

    /// Execute one linear color pass using a GPU-resident vertex array.
    /// Missing clear means preserve color. A pass without vertices must
    /// explicitly clear. The returned fence covers both JM slots.
    pub fn render_vertices_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        vertices: Option<VertexBatch<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_stream_at(
            dst,
            offset,
            clear,
            vertices,
            None,
            None,
            inputs,
            SampleMode::Single,
            RasterState {
                first_provoking: true,
                ..Default::default()
            },
        )
    }

    /// Render a GPU-resident triangle list to four separate sample planes.
    /// The initial clear or full sample restore is independent of draw
    /// coverage. JS1 retires the VBO, JS0 the exclusive destination lease.
    #[allow(
        clippy::too_many_arguments,
        reason = "Draw coverage extends render_vertices_at"
    )]
    pub fn render_vertices_msaa4_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        vertices: Option<VertexBatch<'_>>,
        sample_mask: u16,
        alpha_to_coverage: bool,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.render_stream_at(
            dst,
            offset,
            clear,
            vertices,
            None,
            None,
            inputs,
            SampleMode::Layered4,
            RasterState {
                first_provoking: true,
                sample_mask: sample_mask & 15,
                alpha_to_coverage,
                ..Default::default()
            },
        )
    }

    /// Keep the attachment load and sample restoration full size.
    /// Only the application's primitives inherit this framebuffer scissor.
    #[allow(
        clippy::too_many_arguments,
        reason = "One color target and its bounded raster state"
    )]
    pub fn render_scissored_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        vertices: VertexBatch<'_>,
        sample: Option<&SampledImage>,
        coverage: Option<(u16, bool)>,
        rect: [u32; 4],
    ) -> io::Result<Fence> {
        if !g31_abi::rect_fits(rect, dst.size) || rect.iter().any(|&v| v > i32::MAX as u32) {
            return Err(invalid("invalid draw scissor"));
        }
        let mode = if coverage.is_some() {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        let (mask, alpha) = coverage.unwrap_or((u16::MAX, false));
        self.render_stream_at(
            dst,
            offset,
            clear,
            Some(vertices),
            sample,
            None,
            &[],
            mode,
            RasterState {
                scissor: Some(rect.map(|x| x as i32)),
                sample_mask: mask,
                alpha_to_coverage: alpha,
                first_provoking: true,
                ..Default::default()
            },
        )
    }

    /// Draw from a shared vertex BO with one sampled image. The typed
    /// subresources may share a device-memory allocation but every read
    /// must stay outside the target's complete writeback footprint.
    pub fn render_sampled_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        vertices: VertexBatch<'_>,
        sample: &SampledImage,
        coverage: Option<(u16, bool)>,
    ) -> io::Result<Fence> {
        let mode = if coverage.is_some() {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        let (mask, alpha) = coverage.unwrap_or((u16::MAX, false));
        self.render_stream_at(
            dst,
            offset,
            clear,
            Some(vertices),
            Some(sample),
            None,
            &[],
            mode,
            RasterState {
                sample_mask: mask,
                alpha_to_coverage: alpha,
                first_provoking: true,
                ..Default::default()
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared single and layered draw validation"
    )]
    fn render_stream_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        vertices: Option<VertexBatch<'_>>,
        texture: Option<&super::raster::SampledImage>,
        indirect: Option<Slice<'_>>,
        inputs: &[&Fence],
        mode: SampleMode,
        state: RasterState,
    ) -> io::Result<Fence> {
        dst.validate(self, offset)?;
        if !dst.buffer.transfer_data() || vertices.is_none() && clear.is_none() {
            return Err(invalid("invalid linear graphics pass"));
        }
        let mut draws = Vec::new();
        let input = if let Some(v) = vertices {
            validate_shader(v.program)?;
            if !v.buffer.transfer_data()
                || (v.draw.is_none() && v.program.draw_slots() != [None; 3])
                || v.program.second_sampler().is_some()
                || texture.is_some_and(|t| t.second.is_some())
                || v.program.sampler().is_some() != texture.is_some()
                || (v.buffer.shares_image(dst.buffer) && v.buffer.mapping() != dst.buffer.mapping())
            {
                return Err(invalid("ineligible vertex BO"));
            }
            // A shared VBO is covered by the same exclusive writer as
            // the output through both slots, including any Keep copy.
            let output = match texture {
                Some(image) => self.validate_source(dst, offset, image, mode)?,
                None => output_span(dst, offset, mode)?,
            };
            let mut stream = Stream::checked(
                v.buffer.mapping(),
                dst.buffer.mapping(),
                v.offset,
                v.stride,
                v.count,
                clear.is_none(),
                mode,
                Some(output),
            )?;
            stream.draw = v.draw;
            draws
                .try_reserve_exact(stream.triangles)
                .map_err(io::Error::other)?;
            draws.resize(
                stream.triangles,
                RenderOp::Draw(RasterDraw {
                    extra: None,
                    occlusion: indirect.as_ref().and_then(|s| s.occlusion),
                    draw: BatchDraw {
                        program: v.program,
                        uniforms: &[],
                        triangle: Triangle {
                            size: dst.size,
                            stride: dst.stride,
                            // Only the frame dimensions are used. The JS1
                            // attribute pointer is supplied by stream.fetch.
                            points: [[0.; 2]; 3],
                            color: [0; 4],
                            clear: [0; 4],
                        },
                    },
                    texture,
                    state,
                }),
            );
            Some(Source {
                buffer: v.buffer,
                stream,
                indirect: indirect.as_ref().map(|s| s.draw),
                owner: indirect.and_then(|s| s.owner),
            })
        } else {
            None
        };
        let load = clear.map_or(ColorLoad::Keep, ColorLoad::Clear);
        self.owned_pass(dst, offset, load, &draws, mode, input, inputs)
    }

    fn validate_source(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        image: &SampledImage,
        mode: SampleMode,
    ) -> io::Result<std::ops::Range<u64>> {
        image.validate(self)?;
        let span = output_span(dst, offset, mode)?;
        if image.second.is_some()
            || image.buffer.shares_image(dst.buffer)
            || image
                .source
                .as_ref()
                .is_some_and(|b| b.shares_image(dst.buffer))
                && !image.info.separated(dst.buffer.mapping(), span.clone())?
        {
            return Err(invalid("sampled image overlaps writeback"));
        }
        Ok(span)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "One attachment lease covers the optional snapshot and final draw"
    )]
    fn owned_pass(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        load: ColorLoad<'_>,
        draws: &[RenderOp<'_>],
        mode: SampleMode,
        input: Option<Source<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if mode == SampleMode::Layered4 {
            msaa::validate(self, dst, offset, load, draws, None)?;
        }
        let pass = External {
            input,
            writer: Some(match input.and_then(|src| src.owner) {
                Some(writer) => writer.clone(),
                None => RenderWrite::reserve(dst.buffer)?,
            }),
        };
        if mode == SampleMode::Layered4 {
            return msaa::submit(
                self,
                dst,
                offset,
                load,
                draws,
                None,
                false,
                inputs,
                Some(pass),
                &[],
            );
        }
        if matches!(load, ColorLoad::Keep) {
            // Keep takes an exact private snapshot, just like a layered
            // continuation. A failed later dispatch must not release the
            // original image while JS1 is still copying it.
            let bytes = dst
                .stride
                .checked_mul(dst.size[1])
                .ok_or(invalid("invalid snapshot span"))?;
            let (copy, ready) =
                self.snapshot_writeback(dst.buffer, offset, bytes, inputs, pass.writer.clone())?;
            let prior = ColorAttachment {
                buffer: &copy,
                ..dst
            };
            return self.render_pass_inner(
                dst,
                offset,
                ColorLoad::From(prior),
                draws,
                None,
                &[&ready],
                Some(pass),
                mode,
            );
        }
        self.render_pass_inner(dst, offset, load, draws, None, inputs, Some(pass), mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_clear_checks_all_sample_planes_and_the_exclusive_lease_before_work() {
        let d = crate::submit::faults::fixture();
        let bo = Buffer::batch_fixture(&d, 2, crate::MemoryKind::Data, 4096);
        let target = ColorAttachment {
            buffer: &bo,
            size: [17, 3],
            stride: 128,
            bgra: true,
        };
        // A live reader must block an otherwise valid clear before any
        // copy, allocation, submission or change to image validity.
        let pin = bo.image_read().unwrap();
        let run = |rect, samples, offset| {
            d.clear_attachment_at(
                target,
                offset,
                g31_abi::AttachmentClear {
                    rect,
                    color: [0, 1, 2, 3],
                    samples,
                },
                &[],
            )
            .unwrap_err()
            .kind()
        };
        for samples in [1, 4] {
            let boundary = 4096 - 128 * 3 * samples;
            for rect in [[0, 0, 17, 3], [16, 2, 1, 1]] {
                assert_eq!(run(rect, samples, boundary), io::ErrorKind::WouldBlock);
                assert_eq!(
                    run(rect, samples, boundary + 64),
                    io::ErrorKind::InvalidInput
                );
                assert_eq!(run(rect, samples, 4), io::ErrorKind::InvalidInput);
            }
            for bad in [
                [0, 0, 0, 1],
                [17, 2, 1, 1],
                [16, 2, 2, 1],
                [16, 2, 1, 2],
                [u32::MAX, 0, 1, 1],
            ] {
                assert_eq!(run(bad, samples, 0), io::ErrorKind::InvalidInput);
            }
        }
        assert_eq!(run([0, 0, 1, 1], 2, 0), io::ErrorKind::InvalidInput);
        drop(pin);
        bo.begin_image_write(None).unwrap().complete();
        let code = Buffer::batch_fixture(&d, 3, crate::MemoryKind::Code, 4096);
        let op = g31_abi::AttachmentClear {
            rect: [0, 0, 17, 3],
            color: [0; 4],
            samples: 1,
        };
        let executable = ColorAttachment {
            buffer: &code,
            ..target
        };
        assert_eq!(
            d.clear_attachment_at(executable, 0, op, &[])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
    fn mapping(handle: u32) -> Mapping {
        Mapping {
            file: 1,
            generation: 1,
            handle,
            reservation: handle.into(),
            gpu_va: u64::from(handle + 1) << 24,
            size: 168,
            bda: false,
        }
    }

    #[test]
    fn shared_storage_accounts_for_every_color_plane_and_the_final_vec2() {
        let d = crate::submit::faults::fixture();
        let bo = Buffer::retirement_fixture(&d);
        let target = ColorAttachment {
            buffer: &bo,
            size: [11, 8],
            stride: 64,
            bgra: false,
        };
        for mode in [SampleMode::Single, SampleMode::Layered4] {
            let end = 1024 + 512 * u64::from(mode.color_planes());
            let span = output_span(target, 1024, mode).unwrap();
            assert_eq!(span, 1024..end);
            let m = bo.mapping();
            let check =
                |input, at| Stream::checked(input, m, at, 8, 3, false, mode, Some(span.clone()));
            assert!(check(m, 1000).is_ok());
            assert!(check(m, 1004).is_err());
            assert!(check(m, end - 4).is_err());
            assert!(check(m, end).is_ok());
            assert!(
                check(
                    Mapping {
                        generation: m.generation + 1,
                        ..m
                    },
                    end
                )
                .is_err()
            );
            assert!(check(Mapping { handle: 2, ..m }, end).is_err());
            assert!(
                check(
                    Mapping {
                        file: m.file + 1,
                        ..m
                    },
                    end
                )
                .is_err()
            );
        }
        assert!(output_span(target, 2112, SampleMode::Single).is_ok());
        assert!(output_span(target, 2112, SampleMode::Layered4).is_err());
        // Once the write lease failed, the very same disjoint inputs
        // cannot resurrect either the vertex or the color allocation.
        drop(bo.begin_image_write(None).unwrap());
        assert!(
            d.render_vertices_at(target, 1024, Some([0; 4]), None, &[])
                .is_err()
        );
    }

    #[test]
    fn layered_keeps_reserve_eight_restore_records_before_external_positions() {
        let src = Mapping {
            size: 1 << 24,
            ..mapping(1)
        };
        let dst = mapping(2);
        let stream = |n, keep| Stream::with_mode(src, dst, 60, 20, n, keep, SampleMode::Layered4);
        let kept = stream(3048, true).unwrap();
        assert!(kept.covers(1024));
        assert!((0..8).all(|i| kept.fetch(i).is_none()));
        let first = kept.fetch(8).unwrap();
        assert_eq!((first.start, first.skip, first.size), (0, 60, 108));
        let last = kept.fetch(1023).unwrap();
        assert_eq!(last.start + u64::from(last.skip), 60 + 3045 * 20);
        assert!(stream(3051, true).is_err());
        assert!(stream(3072, false).unwrap().covers(1024));
        assert!(stream(3075, false).is_err());
    }

    #[test]
    fn exact_last_vec2_and_full_stride_ranges() {
        let v = mapping(1);
        let t = mapping(2);
        let p = Stream::new(v, t, 60, 20, 6, true).unwrap();
        assert!(p.fetch(0).is_none() && p.fetch(1).is_none() && p.fetch(4).is_none());
        assert!(p.covers(4) && !p.covers(3) && !p.covers(5));
        let a = p.fetch(2).unwrap();
        let b = p.fetch(3).unwrap();
        assert_eq!((a.start, a.skip, a.size), (0, 60, 108));
        assert_eq!((b.start, b.skip, b.size), (64, 56, 104));
        let big = Mapping { size: 8 << 20, ..v };
        for (keep, count) in [(false, 3072), (true, 3066)] {
            let p = Stream::new(big, t, 0, 2048, count, keep).unwrap();
            assert_eq!(p.fetch(1023).unwrap().size, 4104);
            assert!(Stream::new(big, t, 0, 2048, count + 3, keep).is_err());
        }
        let repeated = Stream::new(v, t, 160, 0, 3072, false).unwrap();
        for i in [0, 23, 1023] {
            let f = repeated.fetch(i).unwrap();
            assert_eq!((f.start, f.skip, f.size), (128, 32, 40));
        }
    }

    #[test]
    fn reject_aliases_foreign_and_truncated_vertex_spans() {
        let v = mapping(1);
        let t = mapping(2);
        for bad in [
            t,
            Mapping { file: 2, ..v },
            Mapping { size: 167, ..v },
            Mapping {
                gpu_va: u64::MAX - 63,
                ..v
            },
            Mapping {
                gpu_va: v.gpu_va + 4,
                ..v
            },
        ] {
            assert!(Stream::new(bad, t, 60, 20, 6, false).is_err());
        }
        for (offset, stride, count) in [
            (0, 8, 0),
            (0, 8, 4),
            (0, 8, 3075),
            (2, 8, 3),
            (0, 7, 3),
            (0, 2052, 3),
            (u64::MAX - 3, 0, 3),
            (0, 8, u32::MAX),
        ] {
            assert!(Stream::new(v, t, offset, stride, count, false).is_err());
        }
    }
}
