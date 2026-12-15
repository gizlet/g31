//! A linked vertex/tiler submission and a separate dependent fragment
//! submission. A draw instance owns all writable state including its heap.
use super::{Buffer, Device, Fence, MemoryKind, Stage, invalid, probe};
use g31_bifrost::{
    CLEAR_BYTES, JobHeader, JobType,
    isa::{FRAGMENT_ENTRY, GRAPHICS_CODE_BYTES},
    triangle::{self, Addresses, GEOMETRY_BYTES, HEAP_BYTES, POSITIONS, TILER_JOB, Triangle},
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

const INPUT: Triangle = Triangle {
    size: [64, 64],
    stride: 256,
    points: [[-0.75, -0.75], [0.75, -0.75], [-0.75, 0.25]],
    color: [255, 128, 51, 255],
    clear: [9, 19, 27, 255],
};

fn ptr(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn graph(
    [geom, frag, code, heap, dst]: [Mapping; 5],
    image: &triangle::Jobs,
    output_bytes: u64,
) -> io::Result<(AddressSpace, Chain, Chain)> {
    let g = &image.geometry;
    let f = &image.fragment;
    let v = JobHeader::decode(g).map_err(io::Error::other)?;
    let t = JobHeader::decode(&g[TILER_JOB..]).map_err(io::Error::other)?;
    let p = JobHeader::decode(f).map_err(io::Error::other)?;
    if v.kind != JobType::Vertex
        || t.kind != JobType::Tiler
        || p.kind != JobType::Fragment
        || v.index != 1
        || t.index != 2
        || t.dependencies != [1, 0]
        || p.index != 1
        || t.next != 0
        || p.next != 0
        || ![v, t, p].into_iter().all(probe::fresh)
    {
        return Err(invalid("bad G31 draw header"));
    }
    let mut space = AddressSpace::new(geom.file);
    let a = space.insert(geom).map_err(io::Error::other)?;
    let b = space.insert(frag).map_err(io::Error::other)?;
    let c = space.insert(code).map_err(io::Error::other)?;
    let d = space.insert(heap).map_err(io::Error::other)?;
    let e = space.insert(dst).map_err(io::Error::other)?;
    let geo = |at, len| Address::new(a, at, len);
    let pixel = |at, len| Address::new(b, at, len);
    let shader = |at| Address::new(c, at, FRAGMENT_ENTRY as u64);
    let arena = Address::new(d, 0, u64::from(HEAP_BYTES));
    let vertex = geo(0, 192);
    let tiler = geo(192, 256);
    let draw = geo(512, 80);
    let storage = geo(640, 32);
    let context = geo(1088, 192);
    let cursor = geo(1280, 32);
    let positions = geo(1024, 48);
    let mut first = Chain::new(vertex);
    first.reference(vertex, tiler, v.next);
    for (field, target) in [
        (112, geo(864, 16)),
        (120, geo(448, 64)),
        (128, geo(768, 32)),
        (136, geo(832, 8)),
        (144, geo(800, 32)),
        (152, geo(840, 8)),
        (176, storage),
    ] {
        first.reference(vertex, target, ptr(g, field));
    }
    first.reference(geo(448, 64), shader(0), ptr(g, 448));
    if ptr(g, 768) & 63 != 1 || ptr(g, 800) & 63 != 1 {
        return Err(invalid("invalid attribute buffer type"));
    }
    first.reference(geo(768, 32), geo(960, 48), ptr(g, 768) & !63);
    first.reference(geo(800, 32), positions, ptr(g, 800) & !63);
    for (field, target) in [
        (264, context),
        (336, positions),
        (368, geo(896, 16)),
        (376, draw),
        (416, geo(704, 32)),
        (432, storage),
    ] {
        first.reference(tiler, target, ptr(g, field));
    }
    let fragment = pixel(0, 64);
    let fb = pixel(64, 192);
    let mut second = Chain::new(fragment);
    if ptr(f, 40) & 63 != 1 {
        return Err(invalid("invalid FBD tag"));
    }
    second.reference(fragment, fb, ptr(f, 40) & !63);
    second.reference(fb, pixel(256, 256), ptr(f, 80));
    second.reference(fb, context, ptr(f, 120));
    second.reference(fb, Address::new(e, 0, output_bytes), ptr(f, 224));
    // The tiler creates polygon lists in the heap. Their draw references
    // are GPU-generated and remain live for the fragment chain.
    for target in [draw, storage, positions, geo(704, 32), geo(896, 16)] {
        second.indirect(arena, target);
    }
    let heap_top = heap
        .gpu_va
        .checked_add(u64::from(HEAP_BYTES))
        .ok_or(invalid("heap address overflow"))?;
    if ptr(g, 1304) != heap_top {
        return Err(invalid("tiler heap end mismatch"));
    }
    for chain in [&mut first, &mut second] {
        chain.reference(context, cursor, ptr(g, 1112));
        chain.reference(cursor, arena, ptr(g, 1288));
        chain.reference(cursor, arena, ptr(g, 1296));
        chain.reference(draw, shader(FRAGMENT_ENTRY as u64), ptr(g, 512));
    }
    code.executable(0, GRAPHICS_CODE_BYTES as u64)
        .map_err(io::Error::other)?;
    Ok((space, first, second))
}

struct Submitted {
    geometry: Buffer,
    fragment: Buffer,
    finish: Fence,
}

impl Device {
    fn submit_triangle(
        &self,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Submitted> {
        let output_bytes = u64::from(draw.stride) * u64::from(draw.size[1]);
        if dst.is_heap() || dst.file_id() != self.id() || dst.size() < output_bytes {
            return Err(invalid("invalid triangle destination"));
        }
        let geometry = self.allocate(GEOMETRY_BYTES as u32, MemoryKind::Data)?;
        let fragment = self.allocate(CLEAR_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(GRAPHICS_CODE_BYTES as u32, MemoryKind::Code)?;
        let heap = self.allocate(HEAP_BYTES, MemoryKind::TilerHeap)?;
        let addresses = Addresses {
            geometry: geometry.gpu_va(),
            fragment: fragment.gpu_va(),
            code: code.gpu_va(),
            heap: heap.gpu_va(),
            target: dst.gpu_va(),
        };
        let image = draw
            .encode(addresses, self.info().tiler_features)
            .map_err(io::Error::other)?;
        let mappings = [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping);
        let (space, first, second) = graph(mappings, &image, output_bytes)?;
        let vt = space.check(&first).map_err(io::Error::other)?;
        let fs = space.check(&second).map_err(io::Error::other)?;
        geometry.write(0, &image.geometry)?;
        fragment.write(0, &image.fragment)?;
        code.write(0, &image.code)?;
        let produced = self.submit(&vt, &[&geometry, &code, &heap], inputs, Stage::VertexTiler)?;
        let finish = self.submit(
            &fs,
            &[&geometry, &fragment, &code, &heap, dst],
            &[&produced],
            Stage::Fragment,
        )?;
        Ok(Submitted {
            geometry,
            fragment,
            finish,
        })
    }

    /// Clear a linear RGBA8 image and draw one opaque triangle, retaining
    /// the graphics resources in each submission until actual retirement.
    pub fn draw_triangle(
        &self,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_triangle(draw, dst, inputs).map(|s| s.finish)
    }

    /// Verify the transformed vertices in addition to all pixels and the
    /// three JM headers. Return the number of covered pixel centers.
    pub fn probe_triangle(&self, timeout: Duration) -> io::Result<u32> {
        let dst = self.allocate(64 * 64 * 4 + 64, MemoryKind::Data)?;
        let mut pixels = [0x39; 64 * 64 * 4 + 64];
        dst.write(0, &pixels)?;
        let submitted = self.submit_triangle(INPUT, &dst, &[])?;
        submitted.finish.wait(timeout)?;
        probe::completed(&submitted.geometry)?;
        probe::completed(&submitted.fragment)?;
        let mut header = [0; 32];
        submitted.geometry.read(TILER_JOB as u64, &mut header)?;
        if JobHeader::decode(&header)
            .map_err(io::Error::other)?
            .exception_status
            != 1
        {
            return Err(invalid("G31 tiler job did not complete"));
        }
        let mut positions = [0; 48];
        submitted.geometry.read(POSITIONS as u64, &mut positions)?;
        for (vertex, coord) in [[8f32, 8.], [56., 8.], [8., 40.]].into_iter().enumerate() {
            for (index, expected) in [coord[0], coord[1], 0.5, 1.0].into_iter().enumerate() {
                let offset = vertex * 16 + index * 4;
                if positions[offset..offset + 4] != expected.to_le_bytes() {
                    return Err(io::Error::other(format!(
                        "G31 transformed vertex {vertex} component {index} mismatch"
                    )));
                }
            }
        }
        dst.read(0, &mut pixels)?;
        if pixels[64 * 64 * 4..] != [0x39; 64] {
            return Err(invalid("G31 triangle output overrun"));
        }
        check_pixels(&pixels[..64 * 64 * 4])
    }
}

fn check_pixels(bytes: &[u8]) -> io::Result<u32> {
    if bytes.len() != 64 * 64 * 4 {
        return Err(invalid("wrong triangle image size"));
    }
    let mut count = 0;
    for (i, actual) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let x = i % 64;
        let y = i / 64;
        // Half-integer centers. The diagonal 2x + 3y = 136 cannot
        // contain a center, so the result is independent of edge tie rules.
        let inside = x >= 8 && y >= 8 && 2 * (2 * x + 1) + 3 * (2 * y + 1) < 272;
        let expected = if inside {
            count += 1;
            INPUT.color
        } else {
            INPUT.clear
        };
        if *actual != expected {
            return Err(io::Error::other(format!(
                "G31 triangle ({x},{y}) got {actual:?}, expected {expected:?}"
            )));
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: Addresses = Addresses {
        geometry: 0x02000000,
        fragment: 0x03000000,
        code: 0x04000000,
        heap: 0x05000000,
        target: 0x06000000,
    };
    fn map() -> [Mapping; 5] {
        let va = [
            BASE.geometry,
            BASE.fragment,
            BASE.code,
            BASE.heap,
            BASE.target,
        ];
        let sizes = [4096, 4096, 4096, 2 << 20, 64 * 64 * 4];
        std::array::from_fn(|i| Mapping {
            file: 1,
            handle: i as u32 + 1,
            generation: i as u64 + 1,
            gpu_va: va[i],
            size: sizes[i],
            reservation: i as u64 + 1,
            bda: false,
        })
    }

    #[test]
    fn verify_every_prepared_reference_in_each_slot() {
        let image = INPUT.encode(BASE, 0x809).unwrap();
        let (space, a, b) = graph(map(), &image, 64 * 64 * 4).unwrap();
        assert_eq!(space.check(&a).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(space.check(&b).unwrap().handles(), &[1, 2, 3, 4, 5]);
        let accepts = |image: &triangle::Jobs| {
            graph(map(), image, 64 * 64 * 4)
                .is_ok_and(|(s, x, y)| s.check(&x).is_ok() && s.check(&y).is_ok())
        };
        for field in [
            24, 112, 120, 128, 136, 144, 152, 176, 264, 336, 368, 376, 416, 432, 448, 512, 768,
            800, 1112, 1288, 1296, 1304,
        ] {
            let mut wrong = INPUT.encode(BASE, 0x809).unwrap();
            wrong.geometry[field] ^= 64;
            assert!(!accepts(&wrong), "geometry {field}");
        }
        for field in [40, 80, 120, 224] {
            let mut wrong = INPUT.encode(BASE, 0x809).unwrap();
            wrong.fragment[field] ^= 64;
            assert!(!accepts(&wrong), "fragment {field}");
        }
    }

    #[test]
    fn independent_area_reference_and_negative_controls() {
        let mut image = [INPUT.clear; 4096];
        assert!(check_pixels(image.as_flattened()).is_err());
        for y in 8..40 {
            for x in 8..56 {
                let w = (x as f32 - 7.5) / 48.0 + (y as f32 - 7.5) / 32.0;
                if w < 1.0 {
                    image[y * 64 + x] = INPUT.color;
                }
            }
        }
        assert_eq!(check_pixels(image.as_flattened()).unwrap(), 768);
        image[8 * 64 + 8] = INPUT.clear;
        assert!(check_pixels(image.as_flattened()).is_err());
    }
}
