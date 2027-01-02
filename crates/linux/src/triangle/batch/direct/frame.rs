//! What a pass draws into.
use super::*;
use crate::triangle::mrt;
use crate::{ColorLoad, MrtColor, TargetFormat};
use g31_bifrost::raster::ForwardPixels;
use g31_bifrost::{Color, MrtPass, Surface, Target};

pub(super) const MAX_BYTES: usize = g31_bifrost::MAX_CLEAR_BYTES;
const SLOTS: usize = 8;

/// The images of a pass, once they have been checked.
pub(super) struct Frame<'a> {
    targets: &'a DrawTargets<'a>,
    pub size: [u32; 2],
    pub mode: SampleMode,
    pub depth: Option<DepthInfo>,
}

impl<'a> Frame<'a> {
    pub fn new(device: &Device, targets: &'a DrawTargets<'a>) -> io::Result<Self> {
        let DrawTargets {
            size,
            colors,
            depth,
            ..
        } = *targets;
        let mode = match targets.samples {
            0 => SampleMode::Single,
            4 => SampleMode::Layered4,
            _ => return Err(invalid("a pass with so many samples")),
        };
        let side = 1..=16384;
        if !size.iter().all(|n| side.contains(n))
            || colors.len() > SLOTS
            || targets.restore && depth.is_none()
        {
            return Err(invalid("a pass with images that it cannot have"));
        }
        // They can share a buffer, but none of its bytes.
        let mut known = [const { None::<mrt::Span<'_>> }; SLOTS + 2];
        let mut count = 0;
        let mut add = |span: mrt::Span<'a>| {
            if known.iter().flatten().any(|old| old.meets(&span)) {
                return Err(invalid("images of a pass overlap"));
            }
            known[count] = Some(span);
            count += 1;
            Ok(())
        };
        for color in colors.iter().flatten() {
            if color.target.size != size {
                return Err(invalid("images of a pass differ in size"));
            }
            let texel = color.format.bytes_per_pixel();
            add(mrt::check(device, color.target, color.offset, texel, mode)?)?;
        }
        if let Some(z) = depth {
            if !(0.0..=1.0).contains(&z.clear_depth) {
                return Err(invalid("a depth outside of its range"));
            }
            if z.format != crate::DepthFormat::D24S8 {
                crate::triangle::pass::depths::validate(device, z, size)?;
            }
            let plane = ColorAttachment {
                buffer: z.buffer,
                stride: z.stride,
                size,
                bgra: false,
            };
            add(mrt::check(
                device,
                plane,
                z.offset.into(),
                z.format.bytes(),
                mode,
            )?)?;
        }
        if let Some((target, offset)) = targets.resolve {
            let fits = matches!(colors, [Some(c)] if c.format == TargetFormat::Rgba8);
            if !fits || mode == SampleMode::Single || target.size != size {
                return Err(invalid("samples that the tiles cannot resolve"));
            }
            add(mrt::check(device, target, offset, 4, SampleMode::Single)?)?;
        }
        Ok(Self {
            targets,
            size,
            mode,
            depth: depth.map(DepthInfo::from),
        })
    }

    fn target(&self, slot: usize) -> Option<&'a MrtColor<'a>> {
        self.targets.colors.get(slot)?.as_ref()
    }

    /// The only image, if the pass has a single one with one sample.
    fn single(&self) -> Option<&'a MrtColor<'a>> {
        match self.targets.colors {
            [Some(color)] if self.mode == SampleMode::Single => Some(color),
            _ => None,
        }
    }

    /// Slots for colors, those without an image included.
    pub fn count(&self) -> usize {
        self.targets.colors.len()
    }

    /// Fail if a draw with this program and this state cannot go here.
    pub fn check(&self, program: &Program, state: &RasterState) -> io::Result<()> {
        let stencil = state.stencil.or(state.stencil_back).is_some();
        let format = self.depth.map(|z| z.format);
        let packed = format == Some(crate::DepthFormat::D24S8);
        if program.restores_depth() && !packed
            || stencil && format.is_some_and(|format| !format.has_stencil())
        {
            return Err(invalid("a draw for other targets"));
        }
        Ok(())
    }

    /// Targets that the state of a fragment shader has to describe. It looks
    /// at the description of all its outputs.
    pub fn targets(&self, program: &Program) -> usize {
        let outputs = SLOTS - program.output_mask().leading_zeros() as usize;
        self.count().max(outputs).max(1)
    }

    /// What a target has, and whether that is without alpha. None if there is none.
    pub fn image(&self, slot: usize) -> Option<(TargetFormat, bool)> {
        self.target(slot).map(|c| (c.format, c.opaque))
    }

    pub fn format(&self, slot: usize) -> TargetFormat {
        self.target(slot).map_or(TargetFormat::Rgba8, |c| c.format)
    }

    pub fn formats(&self) -> [TargetFormat; SLOTS] {
        std::array::from_fn(|slot| self.format(slot))
    }

    /// The channels of a color with this mask that get into the target.
    pub fn writes(&self, slot: usize, mask: u8) -> u8 {
        match self.target(slot) {
            Some(color) if color.opaque => mask & 7,
            Some(_) => mask,
            None => 0,
        }
    }

    /// What the targets do with the colors of a draw.
    pub fn colors(&self, s: &Shaders<'_>) -> [Option<ColorState>; SLOTS] {
        let outputs = s.program.output_mask();
        std::array::from_fn(|slot| {
            let (blend, mask) = match s.route {
                Some(route) => (route.blend[slot], route.masks[slot]),
                None if slot == 0 => (s.state.blend, s.state.color_mask),
                None => return None,
            };
            let mask = self.writes(slot, mask);
            (outputs >> slot & 1 != 0 && mask != 0).then_some(ColorState { blend, mask })
        })
    }

    /// Whether pixels that later ones hide can go without their shader.
    pub fn policy(&self, enabled: bool, program: &Program, state: &RasterState) -> ForwardPixels {
        use TargetFormat::{R8, Rg8, Rgb565, Rgba8, Srgb8Alpha8};
        let knows = |c: &MrtColor<'_>| matches!(c.format, Rgba8 | Srgb8Alpha8 | R8 | Rg8 | Rgb565);
        let fits = self.single().is_some_and(knows);
        forward::forward_pixels_single(enabled && fits, program, state, false)
    }

    /// All images that the pass writes.
    pub fn images(&self) -> impl Iterator<Item = &'a Buffer> {
        let resolved = self.targets.resolve.map(|(target, _)| target.buffer);
        let colors = self.targets.colors.iter().flatten();
        let colors = colors.map(|c| c.target.buffer);
        let colors = colors.filter(move |b| resolved.is_none() && !b.is_unseen());
        let depth = self.targets.depth.filter(|_| self.stores_depth());
        colors.chain(depth.map(|z| z.buffer)).chain(resolved)
    }

    /// Whether no other process or device looks at what the pass draws. They would only see
    /// what the kernel knows.
    pub fn is_private(&self) -> bool {
        self.images().all(Buffer::private_image)
    }

    /// Addresses of colors without memory.
    pub fn unseen(&self) -> impl Iterator<Item = &'a Buffer> {
        let colors = self.targets.colors.iter().flatten();
        let colors = colors.map(|c| c.target.buffer);
        colors.filter(|b| b.is_unseen())
    }

    /// The tiles that the pass goes through: the first and the last in each direction.
    pub fn tiles(&self) -> [u32; 4] {
        let [right, bottom] = self.size.map(|n| (n - 1) / 16);
        let tiles = self.targets.opts.tile_bounds;
        tiles.unwrap_or([0, 0, right, bottom])
    }

    /// Pixels in these tiles.
    pub fn area(&self) -> u64 {
        let [width, height] = self.size.map(u64::from);
        let [left, top, right, bottom] = self.tiles();
        let side = |from: u32, to: u32| 16 * u64::from((to + 1).saturating_sub(from));
        (side(left, right) * side(top, bottom)).min(width * height)
    }

    /// The depth is in memory afterwards.
    fn stores_depth(&self) -> bool {
        let DrawTargets { opts, resolve, .. } = self.targets;
        self.depth.is_some() && opts.store_zs && resolve.is_none()
    }

    pub fn bytes(&self) -> usize {
        CLEAR_BYTES + 64 * (usize::from(self.stores_depth()) + self.count().max(1) - 1)
    }

    /// Write the job that will be at `job`, for what the tiler with the context at `tiler` leaves.
    /// It goes only through these `rows` of tiles if there are some.
    pub fn encode(
        &self,
        job: u64,
        tiler: u64,
        rows: Option<[u32; 2]>,
        out: &mut [u8],
    ) -> io::Result<()> {
        let size = self.size;
        let mut colors = [None; SLOTS];
        for (slot, color) in self.targets.colors.iter().enumerate() {
            let Some(color) = color else {
                continue;
            };
            let clear = match color.load {
                ColorLoad::Clear(value) if color.opaque => value.opaque(),
                ColorLoad::Clear(value) => value,
                _ => Default::default(),
            };
            let (target, offset, planes) = match self.targets.resolve {
                Some((target, offset)) => (target, offset, 1),
                None => (color.target, color.offset, self.mode.color_planes()),
            };
            let layout = target.buffer.storage_layout();
            let bytes = match layout.is_afbc() {
                true => {
                    let layout = g31_bifrost::afbc_tiled_layout(size, 4);
                    layout.map_err(io::Error::other)?.total_bytes.into()
                }
                false => {
                    let [_, rows] = target.stored();
                    u64::from(target.stride) * u64::from(rows) * u64::from(planes)
                }
            };
            colors[slot] = Some(Target {
                surface: Surface {
                    gpu: target.buffer.gpu_va() + offset,
                    bytes,
                    layout: layout.to_bifrost(target.stride),
                },
                clear: Color::of(color.format, target.bgra, clear),
                resolve: self.targets.resolve.is_some(),
            });
        }
        let pass = MrtPass {
            extent: size,
            samples: self.mode.samples(),
            colors: &colors[..self.count()],
            depth: self.depth.map(DepthInfo::attachment).transpose()?,
        };
        let stored = self.stores_depth() || self.depth.is_none();
        let bytes = match stored {
            true => pass.encode_for_tiler(job, tiler, out),
            false => pass.encode_for_tiler_transient_depth(job, tiler, out),
        };
        if bytes.map_err(io::Error::other)? != out.len() {
            return Err(invalid("a frame of another size"));
        }
        if rows.is_some() || self.targets.opts.tile_bounds.is_some() {
            let [left, top, right, bottom] = self.tiles();
            let [top, bottom] = rows.unwrap_or([top, bottom]);
            g31_bifrost::set_fragment_tile_bounds(out, size, [left, top], [right, bottom])
                .map_err(io::Error::other)?;
        }
        if self.unseen().next().is_some() {
            g31_bifrost::leave_out_colors(out).map_err(io::Error::other)?;
        }
        Ok(())
    }

    /// Checksums of tiles, if this pass can use and leave some.
    pub fn checksums(&self) -> Option<Checksums> {
        let color = self.single()?;
        let opts = self.targets.opts;
        let ColorLoad::Clear(clear) = color.load else {
            return None;
        };
        if !opts.allow_crc
            || opts.tile_bounds.is_some()
            || !self.stores_depth()
            || self.targets.restore
            || color.target.bgra
            || color.target.buffer.is_unseen()
            || !crc_enabled()
        {
            return None;
        }
        let offset = u32::try_from(color.offset).ok()?;
        Checksums::new(color.target, color.format, offset, clear)
    }
}
