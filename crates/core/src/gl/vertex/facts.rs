//! What the recorded draws of a pass do. Most of them do nothing special, and
//! later steps should not have to look at each one again to find that out.
use super::*;

/// Something that only some draws do.
#[derive(Clone, Copy, Debug)]
pub(super) enum Fact {
    /// Its program has more than four inputs.
    Wide,
    /// It is a mesh.
    Mesh,
    /// A query counts its samples.
    Counted,
    /// A logic operation or an advanced equation makes its colors.
    Blended,
    DepthOrStencil,
    Stencil,
    /// One target and the triangles as they are recorded are not enough.
    Apart,
    /// It samples an image that a pass can draw to.
    Drawn,
    /// It samples any image.
    Sampled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Facts {
    bits: u16,
    /// Color outputs that are written.
    pub written: u8,
}

impl Facts {
    /// Whether any draw does this.
    #[inline]
    pub fn any(self, fact: Fact) -> bool {
        self.bits & 1 << fact as u8 != 0
    }
    /// Those of two draws or lists of draws.
    #[inline]
    pub fn and(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
            written: self.written | other.written,
        }
    }
}

impl Packet {
    pub(super) fn facts(&self) -> Facts {
        use g31_linux::BlendMode::{Advanced, Logic};
        let source = &*self.state.source;
        let raster = &self.raster;
        let outputs = source.program.output_mask();
        let facts = [
            (Fact::Wide, self.is_wide()),
            (Fact::Mesh, self.mesh()),
            (Fact::Counted, self.occlusion.is_some()),
            (
                Fact::Blended,
                matches!(self.blend0(), Logic(_) | Advanced(_)),
            ),
            (Fact::DepthOrStencil, raster.uses_zs()),
            (Fact::Stencil, raster.uses_stencil()),
            (
                Fact::Apart,
                self.generated.is_some() || raster.expands() || outputs & !1 != 0,
            ),
            (
                Fact::Drawn,
                source.textures().any(|t| t.gpu_buffer().is_some()),
            ),
            (Fact::Sampled, source.texture.is_some()),
        ];
        let bits = facts.iter().fold(0, |bits, (fact, does)| {
            bits | u16::from(*does) << *fact as u8
        });
        Facts {
            bits,
            written: raster.written(),
        }
    }
}

impl Inputs {
    /// Whether any recorded draw does this.
    #[inline]
    pub(super) fn any(&self, fact: Fact) -> bool {
        debug_assert_eq!(self.facts, self.facts.and(self.found_facts()));
        self.facts.any(fact)
    }
    fn found_facts(&self) -> Facts {
        let facts = self.pending.iter().map(Packet::facts);
        facts.fold(Facts::default(), Facts::and)
    }
    /// Look at all draws again, once some of them are gone or new.
    pub(super) fn find_facts(&mut self) {
        self.facts = self.found_facts();
    }
}
