//! Vulkan Standard Buffer Layout for the supported 32-bit scalar types.
//! Summarize each declaration once in SPIR-V dependency order. Array
//! lengths and repeated nested types never cause recursive expansion.
use super::{Id, Kind, Offsets, id, reserve};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    align: u32,
    // Includes required tail padding for records and arrays. A direct
    // three-component vector can share its fourth word with a scalar.
    size: u32,
    // A parent must respect the padded size above for layout validation.
    // The descriptor only needs to account for the declared data extent.
    pub(super) occupied: u32,
    // Valid starts modulo 16 in four-byte steps. A relaxed direct vector
    // member must not straddle 16 bytes, including inside arrays of structs.
    starts: u8,
    standard: bool,
}

impl Layout {
    fn element(ids: &[Id<'_>], ty: u32) -> Option<Self> {
        let d = ids.get(ty as usize)?.decorations;
        if d.block || d.buffer_block || d.unreadable_member {
            return None;
        }
        match id(ids, ty)? {
            Kind::Scalar(_) => Some(Self {
                align: 4,
                size: 4,
                occupied: 4,
                starts: 15,
                standard: false,
            }),
            Kind::Vector(_, width @ 2..=4) => Some(Self {
                align: if width == 2 { 8 } else { 16 },
                size: width * 4,
                occupied: width * 4,
                starts: (1 << (5 - width)) - 1,
                standard: false,
            }),
            Kind::Struct(_, Some(layout)) | Kind::Array(_, _, layout) => Some(layout),
            _ => None,
        }
    }

    // Project this member's permitted starts onto its parent's 16-byte
    // period. Offsets have already been checked for four-byte alignment.
    fn starts_at(self, offset: u32) -> u8 {
        let words = (offset % 16) / 4;
        ((self.starts | self.starts << 4) >> words) & 15
    }

    pub(super) fn array(ids: &[Id<'_>], elem: u32, n: u32, stride: u32) -> Option<Self> {
        let item = Self::element(ids, elem)?;
        let align = item.align;
        if !stride.is_multiple_of(align) || stride < item.size {
            return None;
        }
        let last = n.checked_sub(1)?.checked_mul(stride)?;
        let size = last
            .checked_add(item.size)?
            .checked_next_multiple_of(align)?;
        let mut starts = 15;
        // Every possible residue occurs among the first four elements.
        for i in 0..n.min(4) {
            starts &= item.starts_at(i * stride);
        }
        Some(Self {
            align,
            size,
            occupied: last.checked_add(item.occupied)?,
            starts,
            standard: item.standard || !stride.is_multiple_of(16),
        })
    }

    pub(super) fn record(
        ids: &[Id<'_>],
        offsets: &Offsets,
        ty: u32,
        fields: &[u32],
    ) -> Option<Self> {
        let mut align = 4;
        let mut starts = 15;
        let mut standard = false;
        let mut occupied = 0;
        let mut positions = reserve(fields.len()).ok()?;
        for (index, &field) in fields.iter().enumerate() {
            let start = offsets.get(ty, index)?;
            let child = Self::element(ids, field)?;
            occupied = occupied.max(start.checked_add(child.occupied)?);
            align = align.max(child.align);
            starts &= child.starts_at(start);
            standard |= child.standard;
            // Direct vector members may use scalar alignment under core
            // Vulkan 1.1 relaxed block layout. Composite members cannot.
            let aggregate = matches!(id(ids, field)?, Kind::Array(..) | Kind::Struct(..));
            if aggregate {
                if !start.is_multiple_of(child.align) {
                    return None;
                }
                standard |= !start.is_multiple_of(16);
            }
            positions.push((start, start.checked_add(child.size)?, aggregate));
        }
        // Offset decorations need not follow member declaration order.
        positions.sort_unstable();
        for pair in positions.windows(2) {
            let (_, end, aggregate) = pair[0];
            let next = pair[1].0;
            if end > next {
                return None;
            }
            if aggregate && end.checked_next_multiple_of(16).is_none_or(|n| n > next) {
                standard = true;
            }
        }
        let size = positions.last()?.1.checked_next_multiple_of(align)?;
        Some(Self {
            align,
            size,
            occupied,
            starts,
            standard,
        })
    }

    pub(super) fn requires_standard(self) -> Option<bool> {
        // A Uniform block starts on a 16-byte boundary relative to the
        // descriptor. Reject layouts requiring scalarBlockLayout.
        (self.starts & 1 != 0).then_some(self.standard)
    }
}
