//! GL and GLES share core object lifetimes, while each client validates its own language.
const MAX_ATTRIBS: usize = 16;
/// The location inside the driver of the attributes that a shader does not
/// declare. They have the number of the vertex as their value.
const VERTEX_NUMBER: usize = MAX_ATTRIBS;
/// Vectors that a program can read for each vertex.
const MAX_INPUTS: usize = g31_linux::MAX_ATTRIBUTES;
/// For each of them, the number of the array that it comes from.
type Locations = [u8; MAX_INPUTS];
/// The arrays of the first inputs of a program that has no others.
fn locations<const N: usize>(first: [u8; N]) -> Locations {
    std::array::from_fn(|i| *first.get(i).unwrap_or(&0))
}
/// Samplers of a program.
const MAX_SAMPLERS: usize = g31_compiler::graphics::MAX_SAMPLERS;
/// For each of them, the unit of its texture.
type SamplerUnits = [i32; MAX_SAMPLERS];

#[derive(Default)]
pub(in crate::gl) struct U32Hasher(u64);
impl std::hash::Hasher for U32Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(b);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}
/// Zeros that take up memory only once something else is written there.
pub(in crate::gl) fn untouched(n: usize) -> Option<Vec<u8>> {
    let layout = std::alloc::Layout::array::<u8>(n).ok()?;
    if n == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the layout has a size. A vector may own what the allocator of the
    // program gives out for as many bytes as the vector has room for.
    unsafe {
        let bytes = std::alloc::alloc_zeroed(layout);
        (!bytes.is_null()).then(|| Vec::from_raw_parts(bytes, n, n))
    }
}

pub(in crate::gl) type U32BuildHasher = std::hash::BuildHasherDefault<U32Hasher>;
pub(in crate::gl) type FastMap<V> = std::collections::HashMap<u32, V, U32BuildHasher>;

mod compute;
mod debug;
mod dispatch;
mod extensions;
mod feedback_program;
mod fragment;
mod framebuffer;
mod interface;
mod legacy;
mod legacy_draw;
pub mod objects;
mod pack;
mod queries;
mod raster;
mod resources;
mod robust;
mod texture;
mod vertex;
pub use dispatch::table;
pub(crate) use vertex::{WaitSource, push_server_wait, snapshot_current_fences};
