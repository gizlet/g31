//! What the GPU reads of a view besides its texels: the descriptors of the
//! texture and of its sampler, and the table of its surfaces. Every view has
//! them in a buffer of its own. Passes put a copy beside their own descriptors,
//! because the kernel takes some time for each buffer that a job names.
use super::*;
use g31_bifrost::texture::{HEAD_BYTES, SURFACE_BYTES};

/// Bytes of a texture or of a sampler in a table of several.
pub(in crate::triangle) const DESCRIPTOR: usize = HEAD_BYTES / 2;
/// Where the descriptor of a texture has the address of its surfaces.
const TABLE: usize = 16;
/// The GPU reads surfaces from such addresses.
const ALIGN: usize = 64;

#[derive(Debug)]
pub(in crate::triangle) struct Tables {
    /// The render file of the view.
    pub(super) file: u64,
    /// Both descriptors, and the surfaces as far as there is room.
    bytes: [u8; TEXTURE_BYTES],
    /// Bytes of the surfaces that go along with the descriptors. None if the
    /// GPU has to look into the buffer of the view.
    surfaces: Option<u16>,
}

impl Tables {
    pub(super) fn of(view: &ImageView, device: &Device) -> io::Result<Self> {
        let info = view.info;
        let mut bytes = info.descriptor_with_features(device.info().texture_features)?;
        let apart = view.source.is_some() && !info.plane().is_some_and(|p| p.depth_pair);
        let surfaces = match info.source {
            _ if !apart => None,
            TextureSource::Texels(..) => None,
            TextureSource::Placed(..) if info.surfaces() > MAX_MIPS => None,
            TextureSource::Placed(_, images, _) => {
                let table = info.surface_table(images)?;
                bytes[HEAD_BYTES..][..table.len()].copy_from_slice(&table);
                Some(table.len())
            }
            // They are in front of the texels.
            TextureSource::Images(..) | TextureSource::Rows(..) => Some(0),
            _ => Some(SURFACE_BYTES * info.surfaces()),
        };
        Ok(Self {
            file: device.id(),
            bytes,
            surfaces: surfaces.map(|bytes| bytes as u16),
        })
    }

    /// Whether the GPU reads nothing from the buffer of the view if it finds
    /// a copy of all this.
    pub fn can_move(&self) -> bool {
        self.surfaces.is_some()
    }

    /// The surfaces that go along.
    fn surfaces(&self) -> &[u8] {
        &self.bytes[HEAD_BYTES..][..self.surfaces.unwrap_or(0).into()]
    }

    /// Room for the surfaces.
    pub fn room(&self) -> usize {
        self.surfaces().len().next_multiple_of(ALIGN)
    }

    /// Put the surfaces at the start of `surfaces`, which has the address
    /// `gpu`, and return the descriptors of the texture and of its sampler.
    pub fn place(&self, surfaces: &mut [u8], gpu: u64) -> [[u8; DESCRIPTOR]; 2] {
        let mut descriptors = [[0; DESCRIPTOR]; 2];
        descriptors[0].copy_from_slice(&self.bytes[..DESCRIPTOR]);
        descriptors[1].copy_from_slice(&self.bytes[DESCRIPTOR..HEAD_BYTES]);
        let own = self.surfaces();
        if !own.is_empty() {
            surfaces[..own.len()].copy_from_slice(own);
            descriptors[0][TABLE..TABLE + 8].copy_from_slice(&gpu.to_le_bytes());
        }
        descriptors
    }
}
