//! Logical aliasing, visibility and physical reservations are different
//! dependencies. Query these using the final bindings of each execution.

use crate::Error;
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Host,
    Transfer,
    Vertex,
    Fragment,
    Compute,
    Indirect,
    ColorOutput,
    DepthStencil,
    Present,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImageRange {
    /// Same image storage and indexing. Different aliases may interpret
    /// overlapping bytes with different mip or layer numbering.
    pub image: u64,
    pub aspects: u32,
    pub mips: Range<u32>,
    pub layers: Range<u32>,
    pub layout: u32,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Access {
    /// Canonical backing allocation shared by all of its handles and views.
    pub allocation: u64,
    /// Distinct allocations may still share a kernel reservation.
    pub reservation: u64,
    /// Byte range relative to the allocation, including the binding offset.
    pub bytes: Range<u64>,
    pub image: Option<ImageRange>,
    pub stage: Stage,
    pub mode: Mode,
    /// None for concurrent sharing.
    pub owner: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hazard {
    pub execution: bool,
    pub memory: bool,
    pub ownership: bool,
    pub layout: bool,
    pub implicit_reservation: bool,
}

fn overlaps<T: Ord>(a: &Range<T>, b: &Range<T>) -> bool {
    a.start < b.end && b.start < a.end
}

impl Access {
    pub fn validate(&self) -> Result<(), Error> {
        if self.bytes.is_empty()
            || self
                .image
                .as_ref()
                .is_some_and(|i| i.aspects == 0 || i.mips.is_empty() || i.layers.is_empty())
        {
            return Err(Error::InvalidRange);
        }
        Ok(())
    }

    /// GL can infer implicit dependencies here. For Vulkan the caller also
    /// needs the original stages and declared barrier scopes.
    pub fn before(&self, next: &Self) -> Hazard {
        let mut hazard = Hazard {
            implicit_reservation: self.reservation == next.reservation,
            ..Hazard::default()
        };
        if self.allocation != next.allocation || !overlaps(&self.bytes, &next.bytes) {
            return hazard;
        }
        if let (Some(a), Some(b)) = (&self.image, &next.image)
            && a.image == b.image
        {
            if a.aspects & b.aspects == 0
                || !overlaps(&a.mips, &b.mips)
                || !overlaps(&a.layers, &b.layers)
            {
                return hazard;
            }
            hazard.layout = a.layout != b.layout;
        }
        hazard.ownership = matches!((self.owner,next.owner),(Some(a),Some(b)) if a != b);
        hazard.memory = self.mode != Mode::Read || hazard.layout || hazard.ownership;
        hazard.execution = hazard.memory || next.mode != Mode::Read;
        hazard
    }
}
