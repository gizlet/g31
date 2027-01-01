//! What a pass draws into.
use super::*;
use crate::ClearColor;
use crate::triangle::mrt;
use g31_bifrost::raster::ForwardPixels;

pub(super) const MAX_BYTES: usize = g31_bifrost::MAX_CLEAR_BYTES;

pub(super) struct Frame {
    pub size: [u32; 2],
    pub mode: SampleMode,
    /// Color targets, those without an image included.
    pub count: usize,
    pub formats: [crate::TargetFormat; 8],
    pub depth: Option<DepthInfo>,
    opts: packed::ListSubmitOpts,
    /// Where the first color is in its buffer.
    offset: u32,
    /// Nobody stores the color, see `MemoryKind::Unseen`.
    unseen: bool,
    kind: Kind,
}

enum Kind {
    One {
        stride: u32,
        clear: ClearColor,
        order: StoreOrder,
        layout: crate::StorageLayout,
        bytes: u64,
    },
    Several(Box<mrt::Frame>),
}

impl Frame {
    pub fn one(device: &Device, target: &DrawTarget<'_>) -> io::Result<Self> {
        let color = target.color;
        let size = color.size;
        let offset =
            u32::try_from(target.offset).map_err(|_| invalid("packed color offset overflow"))?;
        color.validate(device, offset)?;
        if let Some(d) = target.depth {
            fast_pass::check_depth(device, color, offset, size, d)?;
        }
        let layout = color.buffer.storage_layout();
        let bytes = if layout.is_afbc() {
            let layout = g31_bifrost::afbc_tiled_layout(size, 4).map_err(io::Error::other)?;
            u64::from(layout.total_bytes)
        } else {
            u64::from(color.stride) * u64::from(size[1])
        };
        if u64::from(offset)
            .checked_add(bytes)
            .is_none_or(|end| end > color.buffer.size())
        {
            return Err(invalid("invalid triangle destination"));
        }
        Ok(Self {
            size,
            mode: SampleMode::Single,
            count: 1,
            formats: [color.buffer.target_format(); 8],
            depth: target.depth.map(DepthInfo::from),
            opts: target.opts,
            offset,
            unseen: color.buffer.is_unseen(),
            kind: Kind::One {
                stride: color.stride,
                clear: target.clear,
                order: if color.bgra {
                    StoreOrder::Bgra
                } else {
                    StoreOrder::Rgba
                },
                layout,
                bytes,
            },
        })
    }

    pub fn several(pass: &mrt::Pass<'_>) -> Self {
        Self {
            size: pass.frame.extent,
            mode: pass.mode,
            count: pass.frame.count,
            formats: pass.frame.formats(),
            depth: pass.depth.map(DepthInfo::from),
            opts: packed::ListSubmitOpts {
                allow_crc: false,
                ..Default::default()
            },
            offset: pass.primary.offset as u32,
            unseen: pass.primary.target.buffer.is_unseen(),
            kind: Kind::Several(Box::new(pass.frame)),
        }
    }

    /// Fail if a draw with this program and this state cannot go here.
    pub fn check(&self, program: &Program, state: &RasterState, routed: bool) -> io::Result<()> {
        let stencil = state.stencil.or(state.stencil_back).is_some();
        let format = self.depth.map(|z| z.format);
        let packed = format == Some(crate::DepthFormat::D24S8);
        if routed != matches!(self.kind, Kind::Several(_))
            || program.restores_depth() && !packed
            || stencil && format.is_some_and(|format| !format.has_stencil())
        {
            return Err(invalid("a draw for other targets"));
        }
        Ok(())
    }

    /// Targets that the state of a fragment shader has to describe. It looks
    /// at the description of all its outputs.
    pub fn targets(&self, program: &Program) -> usize {
        let outputs = 8 - program.output_mask().leading_zeros() as usize;
        self.count.max(outputs)
    }

    pub fn format(&self, slot: usize) -> crate::TargetFormat {
        self.formats[slot]
    }

    /// What the targets do with the colors of a draw.
    pub fn colors(&self, s: &Shaders<'_>) -> [Option<ColorState>; 8] {
        match (&self.kind, s.route) {
            (Kind::Several(frame), Some(route)) => {
                frame.routes(s.program.output_mask(), route.masks, *route.blend)
            }
            _ if s.program.output_mask() & 1 == 0 => [None; 8],
            _ => blends::single(s.state),
        }
    }

    /// Whether anything of a color with this mask gets into the target.
    pub fn writes(&self, slot: usize, mask: u8) -> bool {
        match &self.kind {
            Kind::One { .. } => slot == 0 && mask != 0,
            Kind::Several(frame) => frame.writes(slot, mask),
        }
    }

    pub fn policy(&self, enabled: bool, s: &Shaders<'_>) -> ForwardPixels {
        let one = matches!(self.kind, Kind::One { .. });
        forward::forward_pixels_single(enabled && one, s.program, s.state, false)
    }

    pub fn bytes(&self) -> usize {
        let depth = self.depth.is_some() && self.opts.store_zs;
        CLEAR_BYTES + 64 * (usize::from(depth) + self.count - 1)
    }

    pub fn encode(&self, addresses: Addresses, out: &mut [u8]) -> io::Result<()> {
        self.encode_all(addresses, out)?;
        if self.unseen {
            g31_bifrost::leave_out_colors(out).map_err(io::Error::other)?;
        }
        Ok(())
    }

    fn encode_all(&self, addresses: Addresses, out: &mut [u8]) -> io::Result<()> {
        // These functions look for the context of the tiler inside a record.
        let addresses = Addresses {
            geometry: addresses.geometry.wrapping_sub(triangle::CONTEXT as u64),
            target: addresses.target + u64::from(self.offset),
            ..addresses
        };
        let Kind::One {
            stride,
            clear,
            order,
            layout,
            bytes,
        } = self.kind
        else {
            let Kind::Several(frame) = &self.kind else {
                unreachable!()
            };
            return frame.encode(addresses, self.depth, self.mode, out);
        };
        let whole = Triangle {
            size: self.size,
            stride,
            points: [[0.; 2]; 3],
            color: [0; 4],
            clear,
        };
        let format = self.formats[0];
        if let Some(depth) = self.depth {
            depth.frame_with_store_bytes_format(
                whole,
                order,
                self.mode,
                layout,
                format,
                bytes,
                addresses,
                out,
                self.opts.store_zs,
            )?;
        } else {
            raster::encode_color_frame_bytes_format(
                whole, order, self.mode, layout, format, bytes, addresses, out,
            )?;
        }
        if let Some([left, top, right, bottom]) = self.opts.tile_bounds {
            g31_bifrost::set_fragment_tile_bounds(out, self.size, [left, top], [right, bottom])
                .map_err(io::Error::other)?;
        }
        Ok(())
    }

    /// Checksums of tiles, if this pass can use and leave some.
    pub fn checksums(&self, color: ColorAttachment<'_>) -> Option<Checksums> {
        let Kind::One { clear, order, .. } = self.kind else {
            return None;
        };
        if !crc_enabled()
            || self.depth.is_none()
            || !self.opts.allow_crc
            || self.opts.tile_bounds.is_some()
            || !self.opts.store_zs
            || self.unseen
            || order != StoreOrder::Rgba
        {
            return None;
        }
        Checksums::new(color, self.formats[0], self.offset, clear)
    }
}
